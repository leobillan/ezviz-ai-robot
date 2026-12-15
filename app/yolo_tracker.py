from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .cam_speaker import MacMicWorker, speak_on_ezviz_camera
from .capture import AutoCapture
from .config import AppConfig
from .ptz import PTZController

logger = logging.getLogger("ezviz.robot_vision")


@dataclass
class ReferenceTarget:
    name: str
    thumb_jpg: bytes
    raw_jpg: bytes


@dataclass
class SubjectGallery:
    track_id: int
    name: str
    frames_jpg: Deque[bytes] = field(default_factory=lambda: deque(maxlen=8))
    last_crop_ts: float = 0.0
    last_seen_ts: float = 0.0


@dataclass
class PersonBox:
    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cx: float
    cy: float
    location: str = "room"
    waving: bool = False
    matched_name: str = ""


class YoloFollower:
    """Friendly Gemini Vision AI Robot: explores around, detects people/waves, listens on camera mic, and speaks gently on camera speaker."""

    def __init__(self, cfg: AppConfig, ptz: PTZController) -> None:
        self.cfg = cfg
        self.ptz = ptz
        self._lock = threading.Lock()
        self.target_track_id: Optional[int] = None
        self.target_name: str = "Friend"
        self.auto_follow: bool = True
        self.follow_speed: float = 0.85
        self.deadzone: float = 0.06
        self.digital_zoom: float = 2.6
        self.main_zoom: float = 1.0
        self.zoom_cx: float = 0.5
        self.zoom_cy: float = 0.5
        self.zoom_scale: float = 1.0
        self.latest_follow_jpg: Optional[bytes] = None
        self.latest_follow_ts: float = 0.0
        self._latest_frame: Optional[np.ndarray] = None
        self.capture = AutoCapture()

        self.detections: List[PersonBox] = []
        self._gemini_boxes: List[Dict[str, Any]] = []
        self._gemini_boxes_ts: float = 0.0
        self.mode: str = "EXPLORING"
        self._last_ts: float = time.monotonic()
        self._fps: float = 0.0

        self.ref_targets: Dict[str, ReferenceTarget] = {}
        self.subjects: Dict[int, SubjectGallery] = {}

        # Robot personality & autonomous movement
        self.roam_enabled: bool = True
        self._last_roam_ts: float = 0.0
        self._roam_idx: int = 0
        self._last_wave_reply_ts: float = 0.0
        self._last_person_greet_ts: float = 0.0
        self._had_person: bool = False

        self.ai_summary: str = "Looking around gently..."
        self.last_heard: str = ""
        self.last_reply: str = ""
        self.window_desc: str = "Friendly robot camera looking around"
        self.gemini_speak_mode: str = "always"
        self.gemini_api_key: str = cfg.gemini_api_key
        self._last_gemini_ts: float = 0.0
        self._gemini_busy: bool = False
        self.alerts: Deque[Dict[str, Any]] = deque(maxlen=25)

        # Always-on Mac hardware mic listener -> responds on EZVIZ camera speaker
        self.mac_mic = MacMicWorker(
            self.handle_camera_audio,
            self._speak_reply_on_camera,
        )

    def add_reference_photo(self, name: str, img_bytes: bytes) -> Tuple[bool, str]:
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False, "Invalid image file"
        thumb = cv2.resize(img, (160, 200))
        ok_t, t_buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        ok_r, r_buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        clean_name = (name or "Friend").strip()[:24] or "Friend"
        with self._lock:
            self.ref_targets[clean_name] = ReferenceTarget(
                name=clean_name,
                thumb_jpg=t_buf.tobytes() if ok_t else img_bytes,
                raw_jpg=r_buf.tobytes() if ok_r else img_bytes,
            )
            self.target_name = clean_name
        return True, f"Loaded reference photo '{clean_name}'"

    def remove_reference(self, name: str) -> bool:
        with self._lock:
            return self.ref_targets.pop(name, None) is not None

    def list_references(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [{"name": k, "url": f"/api/targets/thumb/{k}"} for k in self.ref_targets.keys()]

    def get_reference_thumb(self, name: str) -> Optional[bytes]:
        with self._lock:
            t = self.ref_targets.get(name)
            return t.thumb_jpg if t else None

    def get_subject_frame_bytes(self, track_id: int, idx: int) -> Optional[bytes]:
        with self._lock:
            g = self.subjects.get(track_id)
            if not g or idx < 0 or idx >= len(g.frames_jpg):
                return None
            return list(g.frames_jpg)[idx]

    def select_at(self, norm_x: float, norm_y: float) -> Optional[int]:
        best: Optional[PersonBox] = None
        best_d = 999.0
        for p in self.detections:
            d = math.hypot(p.cx - norm_x, p.cy - norm_y)
            if d < best_d:
                best_d = d
                best = p
        if best and best_d < 0.35:
            self.target_track_id = best.track_id
            return best.track_id
        return None

    def select_track(self, tid: int) -> bool:
        for p in self.detections:
            if p.track_id == tid:
                self.target_track_id = tid
                return True
        return False

    def unlock(self) -> None:
        self.target_track_id = None
        self.mode = "EXPLORING"
        self.ptz.stop_motion()

    def _speak_reply_on_camera(self, reply: str) -> None:
        if self.ptz._cloud_client and self.ptz._cloud_serial:
            speak_on_ezviz_camera(self.ptz._cloud_client, self.ptz._cloud_serial, reply, lang="en")

    def ask_robot_text(self, user_text: str) -> str:
        """Handles a typed or spoken conversation turn with live vision + Google Search grounding."""
        key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            return "Please add your Gemini API key first."
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=key)
            contents: List[Any] = [
                "You are a friendly, curious AI camera robot. You can see through your camera AND search the web. "
                "Answer in 1-2 natural, gentle spoken sentences. If asked what you see, describe the window/room/people clearly. "
                f"User asks: {user_text}"
            ]
            with self._lock:
                frm = self._latest_frame.copy() if self._latest_frame is not None else None
            if frm is not None:
                ok, buf = cv2.imencode(".jpg", frm, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))

            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    max_output_tokens=160,
                    temperature=0.5,
                ),
            )
            reply = (resp.text or "").strip() or "I am looking right now!"
            self.last_heard = user_text
            self.last_reply = reply
            self.ptz.perform_gesture("nod")
            if self.ptz._cloud_client and self.ptz._cloud_serial:
                speak_on_ezviz_camera(self.ptz._cloud_client, self.ptz._cloud_serial, reply, lang="en")
            return reply
        except Exception as exc:
            return f"Error: {str(exc)[:80]}"

    def handle_camera_audio(self, wav_bytes: bytes) -> Optional[str]:
        """Handles speech heard from the camera's built-in mic using Gemini Vision + Web Search."""
        key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            return None
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=key)
            contents: List[Any] = [
                "You are a gentle, friendly AI camera robot with live vision and Google Search. "
                "Listen to this audio from your built-in camera microphone. "
                "If it is only background noise or silence, reply with exactly: [SILENCE]. "
                "Otherwise answer warmly in 1-2 short spoken sentences (e.g. describe what you see in the window/room, answer 'Is my light on?', or answer general questions). "
                "If they say look or ask about something, you may include [LOOK] at the end.",
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            ]
            with self._lock:
                frm = self._latest_frame.copy() if self._latest_frame is not None else None
            if frm is not None:
                ok, buf = cv2.imencode(".jpg", frm, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))

            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    max_output_tokens=150,
                    temperature=0.5,
                ),
            )
            reply = (resp.text or "").strip()
            if not reply or "[SILENCE]" in reply.upper():
                return None

            move = "curious" if "[LOOK]" in reply.upper() else "nod"
            reply = reply.replace("[LOOK]", "").replace("[look]", "").strip()
            self.last_heard = "(camera mic)"
            self.last_reply = reply
            self.alerts.appendleft({"ts": datetime.now().strftime("%H:%M:%S"), "reason": f"Mic -> {reply}"})
            self.ptz.perform_gesture(move)
            return reply
        except Exception as exc:
            logger.debug("Camera mic Gemini error: %s", exc)
            return None

    def _trigger_gemini_vision(self, frame: np.ndarray) -> None:
        key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            self.ai_summary = "Add Gemini API key so the robot can see & wave back"
            return
        if self._gemini_busy or (time.monotonic() - self._last_gemini_ts < 4.5):
            return

        self._gemini_busy = True
        self._last_gemini_ts = time.monotonic()
        frame_copy = frame.copy()
        refs = list(self.ref_targets.values())
        speak_mode = self.gemini_speak_mode

        def _run():
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=key)
                ok, buf = cv2.imencode(".jpg", frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    return

                prompt = (
                    "You are a friendly, curious little AI robot camera. "
                    "Detect ONLY real human PEOPLE anywhere in the view (never cars or objects). "
                    "Also check if any person is WAVING their hand at you. "
                    "Return ONLY valid JSON: "
                    '{"people":[{"name":"Friend or matched name","box_2d":[ymin,xmin,ymax,xmax],"location":"near|yard|road","waving":false,"matched":false}],'
                    '"summary":"1 friendly short sentence of what you see","say":"optional gentle greeting if someone is waving, else empty"}. '
                    "box_2d must be integers 0..1000."
                )
                contents: List[Any] = [prompt, types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg")]
                for r in refs[:2]:
                    contents.append(f"Reference person '{r.name}' (set matched=true and name='{r.name}' if seen):")
                    contents.append(types.Part.from_bytes(data=r.raw_jpg, mime_type="image/jpeg"))

                resp = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents,
                    config=types.GenerateContentConfig(response_mime_type="application/json", max_output_tokens=260, temperature=0.2),
                )
                data = json.loads((resp.text or "{}").strip())
                people = data.get("people") or []
                summary = (data.get("summary") or "").strip()
                say_line = (data.get("say") or "").strip()

                with self._lock:
                    self._gemini_boxes = people
                    self._gemini_boxes_ts = time.monotonic()
                    if summary:
                        self.ai_summary = summary

                waving_now = any(bool(p.get("waving")) for p in people)
                has_person = len(people) > 0
                if has_person and (not self._had_person) and (time.monotonic() - self._last_person_greet_ts > 18.0):
                    self._last_person_greet_ts = time.monotonic()
                    self.ptz.perform_gesture("nod")
                    greet = "Hello, how are you?"
                    self.last_reply = greet
                    self.alerts.appendleft({"ts": datetime.now().strftime("%H:%M:%S"), "reason": f"Found person -> {greet}"})
                    if speak_mode != "off" and self.ptz._cloud_client and self.ptz._cloud_serial:
                        speak_on_ezviz_camera(self.ptz._cloud_client, self.ptz._cloud_serial, greet, lang="en")
                elif waving_now and (time.monotonic() - self._last_wave_reply_ts > 10.0):
                    self._last_wave_reply_ts = time.monotonic()
                    self.ptz.perform_gesture("wave")
                    greet = say_line or "Hello there! Nice to see you waving!"
                    self.last_reply = greet
                    self.alerts.appendleft({"ts": datetime.now().strftime("%H:%M:%S"), "reason": f"Saw wave -> {greet}"})
                    if speak_mode != "off" and self.ptz._cloud_client and self.ptz._cloud_serial:
                        speak_on_ezviz_camera(self.ptz._cloud_client, self.ptz._cloud_serial, greet, lang="en")
                self._had_person = has_person
            except Exception as exc:
                if "429" in str(exc):
                    self._last_gemini_ts = time.monotonic() + 10.0
                self.ai_summary = f"Gemini: {str(exc)[:70]}"
            finally:
                self._gemini_busy = False

        threading.Thread(target=_run, daemon=True).start()

    def _build_zoom_frame(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = max(1.0, self.zoom_scale)
        if scale <= 1.03:
            return frame.copy()
        cw, ch = int(w / scale), int(h / scale)
        cx_px, cy_px = int(self.zoom_cx * w), int(self.zoom_cy * h)
        x1 = max(0, min(w - cw, cx_px - cw // 2))
        y1 = max(0, min(h - ch, cy_px - ch // 2))
        crop = frame[y1 : y1 + ch, x1 : x1 + cw]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        now = time.monotonic()
        dt = max(0.001, now - self._last_ts)
        self._last_ts = now
        self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)

        with self._lock:
            self._latest_frame = frame.copy()

        h, w = frame.shape[:2]
        self._trigger_gemini_vision(frame)

        with self._lock:
            raw_people = list(self._gemini_boxes) if (now - self._gemini_boxes_ts <= 3.0) else []

        boxes_out: List[PersonBox] = []
        for idx, p in enumerate(raw_people):
            b = p.get("box_2d")
            if not isinstance(b, list) or len(b) != 4:
                continue
            ymin, xmin, ymax, xmax = [max(0, min(1000, int(v))) for v in b]
            x1, y1 = int((xmin / 1000.0) * w), int((ymin / 1000.0) * h)
            x2, y2 = int((xmax / 1000.0) * w), int((ymax / 1000.0) * h)
            if x2 <= x1 + 4 or y2 <= y1 + 4:
                continue

            tid_int = idx + 1
            pname = str(p.get("name") or f"Friend #{tid_int}")
            matched_name = pname if p.get("matched") else ""
            waving = bool(p.get("waving"))
            loc = str(p.get("location") or "room")

            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                with self._lock:
                    gal = self.subjects.get(tid_int)
                    if gal is None:
                        gal = SubjectGallery(track_id=tid_int, name=matched_name or pname)
                        self.subjects[tid_int] = gal
                    gal.last_seen_ts = now
                    gal.name = matched_name or pname
                    if now - gal.last_crop_ts >= 0.6:
                        gal.last_crop_ts = now
                        thumb = cv2.resize(crop, (128, 168))
                        ok_c, c_buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ok_c:
                            gal.frames_jpg.append(c_buf.tobytes())

            boxes_out.append(
                PersonBox(
                    track_id=tid_int,
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    conf=0.95,
                    cx=((x1 + x2) * 0.5) / w,
                    cy=((y1 + y2) * 0.5) / h,
                    location=loc,
                    waving=waving,
                    matched_name=matched_name,
                )
            )

        self.detections = boxes_out

        locked: Optional[PersonBox] = None
        matched_boxes = [p for p in boxes_out if p.matched_name]
        if matched_boxes:
            locked = matched_boxes[0]
            self.target_track_id = locked.track_id
            self.target_name = locked.matched_name
        elif self.target_track_id is not None:
            for p in boxes_out:
                if p.track_id == self.target_track_id:
                    locked = p
                    break
        if locked is None and self.auto_follow and boxes_out:
            locked = max(boxes_out, key=lambda p: (p.x2 - p.x1) * (p.y2 - p.y1))
            self.target_track_id = locked.track_id

        pan_cmd, tilt_cmd = 0.0, 0.0
        if locked is not None:
            self.mode = "WAVING" if locked.waving else "FOLLOWING"
            target_zoom = 3.6 if ((locked.y2 - locked.y1) / max(1, h) < 0.14) else self.digital_zoom
            self.zoom_cx += (locked.cx - self.zoom_cx) * 0.35
            self.zoom_cy += (locked.cy - self.zoom_cy) * 0.35
            self.zoom_scale += (target_zoom - self.zoom_scale) * 0.25
            err_x = locked.cx - 0.5
            err_y = 0.5 - locked.cy
            if abs(err_x) > self.deadzone:
                pan_cmd = math.copysign(min(self.follow_speed, abs(err_x) * 2.0), err_x)
            if abs(err_y) > self.deadzone:
                tilt_cmd = math.copysign(min(self.follow_speed, abs(err_y) * 1.8), err_y)
            self.ptz.set_velocity(pan_cmd, tilt_cmd, 0.0)
        else:
            self.mode = "EXPLORING" if self.roam_enabled else "IDLE"
            self.zoom_cx += (0.5 - self.zoom_cx) * 0.12
            self.zoom_cy += (0.5 - self.zoom_cy) * 0.12
            self.zoom_scale += (1.0 - self.zoom_scale) * 0.15
            self.ptz.set_velocity(0.0, 0.0, 0.0)
            # Autonomous robot looking all around
            if self.roam_enabled and (now - self._last_roam_ts >= 4.5):
                self._last_roam_ts = now
                roam_moves = ["look_left", "curious", "look_right", "nod"]
                mv = roam_moves[self._roam_idx % len(roam_moves)]
                self._roam_idx += 1
                self.ptz.perform_gesture(mv)

        zoom_frame = self._build_zoom_frame(frame)
        if boxes_out:
            snapped = self.capture.snap_photos(frame, zoom_frame, self.target_name, cooldown=2.5)
            if snapped:
                ok_f, buf_f = cv2.imencode(".jpg", zoom_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok_f:
                    self.latest_follow_jpg = buf_f.tobytes()
                    self.latest_follow_ts = now
            self.capture.ensure_video(frame, self.target_name)
        self.capture.push_frame(frame, bool(boxes_out))

        hud = frame.copy()
        if self.main_zoom > 1.03:
            cw, ch = int(w / self.main_zoom), int(h / self.main_zoom)
            cx_px, cy_px = int(self.zoom_cx * w), int(self.zoom_cy * h)
            zx = max(0, min(w - cw, cx_px - cw // 2))
            zy = max(0, min(h - ch, cy_px - ch // 2))
            hud = cv2.resize(hud[zy : zy + ch, zx : zx + cw], (w, h), interpolation=cv2.INTER_LINEAR)

        for p in boxes_out:
            is_target = locked is not None and p.track_id == locked.track_id
            color = (56, 189, 248) if p.waving else ((0, 220, 120) if is_target else (140, 180, 220))
            cv2.rectangle(hud, (p.x1, p.y1), (p.x2, p.y2), color, 3 if is_target else 2)
            label = f"WAVING! {p.matched_name or 'Friend'}" if p.waving else (p.matched_name or f"Friend #{p.track_id}")
            cv2.rectangle(hud, (p.x1, max(0, p.y1 - 26)), (p.x1 + len(label) * 9 + 12, p.y1), color, -1)
            cv2.putText(hud, label, (p.x1 + 6, max(18, p.y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 15, 25), 2)

        status_txt = f"AI ROBOT: {self.mode} | PTZ({pan_cmd:+.2f},{tilt_cmd:+.2f})"
        cv2.rectangle(hud, (10, 10), (min(w - 10, 18 + len(status_txt) * 10), 42), (12, 16, 24), -1)
        cv2.putText(hud, status_txt, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (56, 189, 248), 2)

        with self._lock:
            subj_list = [
                {
                    "track_id": g.track_id,
                    "name": g.name,
                    "frame_count": len(g.frames_jpg),
                    "frames": [f"/api/subjects/{g.track_id}/frame/{i}" for i in range(len(g.frames_jpg))],
                }
                for g in sorted(self.subjects.values(), key=lambda x: x.last_seen_ts, reverse=True)[:6]
            ]

        return hud, zoom_frame, {
            "mode": self.mode,
            "fps": round(self._fps, 1),
            "target_name": self.target_name,
            "target_track_id": self.target_track_id,
            "roam_enabled": self.roam_enabled,
            "cam_mic_enabled": self.mac_mic.enabled,
            "last_heard": self.last_heard,
            "last_reply": self.last_reply,
            "zoom": round(self.zoom_scale, 2),
            "main_zoom": round(self.main_zoom, 2),
            "follow_photo_ts": round(self.latest_follow_ts, 2),
            "ai_summary": self.ai_summary,
            "alerts": list(self.alerts)[:8],
            "subjects": subj_list,
            "ptz_cmd": {"pan": round(pan_cmd, 2), "tilt": round(tilt_cmd, 2)},
            "detections": [
                {
                    "track_id": p.track_id,
                    "conf": p.conf,
                    "matched_name": p.matched_name,
                    "waving": p.waving,
                    "locked": locked is not None and p.track_id == locked.track_id,
                }
                for p in boxes_out
            ],
        }
