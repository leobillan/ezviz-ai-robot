from __future__ import annotations

import logging
import math
import os
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .cam_speaker import speak_on_ezviz_camera
from .capture import AutoCapture
from .config import AppConfig
from .ptz import PTZController

logger = logging.getLogger("ezviz.yolo")


def _extract_person_sig(crop: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extracts upper-body and lower-body HSV histograms for target recognition."""
    if crop is None or crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 16:
        return None
    h, w = crop.shape[:2]
    upper = crop[int(h * 0.08) : int(h * 0.52), int(w * 0.15) : int(w * 0.85)]
    lower = crop[int(h * 0.50) : int(h * 0.92), int(w * 0.15) : int(w * 0.85)]
    if upper.size == 0 or lower.size == 0:
        return None
    h_up = cv2.calcHist([cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)], [0, 1], None, [24, 16], [0, 180, 0, 256])
    h_lo = cv2.calcHist([cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(h_up, h_up, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(h_lo, h_lo, 0, 1, cv2.NORM_MINMAX)
    return h_up, h_lo


def _match_sig(sig1: Optional[Tuple[np.ndarray, np.ndarray]], sig2: Optional[Tuple[np.ndarray, np.ndarray]]) -> float:
    if not sig1 or not sig2:
        return 0.0
    s1 = (float(cv2.compareHist(sig1[0], sig2[0], cv2.HISTCMP_CORREL)) + 1.0) * 0.5
    s2 = (float(cv2.compareHist(sig1[1], sig2[1], cv2.HISTCMP_CORREL)) + 1.0) * 0.5
    return max(0.0, min(1.0, 0.6 * s1 + 0.4 * s2))


@dataclass
class ReferenceTarget:
    name: str
    sig: Tuple[np.ndarray, np.ndarray]
    thumb_jpg: bytes
    raw_jpg: bytes


@dataclass
class SubjectGallery:
    track_id: int
    name: str
    frames_jpg: Deque[bytes] = field(default_factory=lambda: deque(maxlen=6))
    last_crop_ts: float = 0.0
    match_score: float = 0.0
    matched_name: str = ""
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
    matched_name: str = ""
    match_score: float = 0.0


class YoloFollower:
    """YOLOv8 + ByteTrack person identifier, reference photo matcher, multi-frame gallery, and PARTEZ alarm."""

    def __init__(self, cfg: AppConfig, ptz: PTZController) -> None:
        self.cfg = cfg
        self.ptz = ptz
        self._lock = threading.Lock()
        self._model = None
        self.target_track_id: Optional[int] = None
        self.target_name: str = "TARGET"
        self.auto_follow: bool = True
        self.follow_speed: float = 0.9
        self.deadzone: float = 0.05
        self.digital_zoom: float = 3.6
        self.main_zoom: float = 1.0
        self.road_scan_enabled: bool = True
        self.zoom_cx: float = 0.5
        self.zoom_cy: float = 0.5
        self.zoom_scale: float = 1.0
        self.latest_follow_jpg: Optional[bytes] = None
        self.latest_follow_ts: float = 0.0
        self.capture = AutoCapture()
        self.detections: List[PersonBox] = []
        self.mode: str = "IDLE"
        self._last_ts: float = time.monotonic()
        self._fps: float = 0.0

        # Uploaded reference targets & multi-frame subject galleries
        self.ref_targets: Dict[str, ReferenceTarget] = {}
        self.subjects: Dict[int, SubjectGallery] = {}

        # Window Alarm + 7 AM Watch + Gemini AI
        self.alarm_armed: bool = True
        self.until_7am: bool = True
        self.watch_zone_enabled: bool = False
        self.watch_zone: List[float] = [0.10, 0.08, 0.90, 0.92]
        self.alarm_active_ts: float = 0.0
        self.last_alarm_reason: str = ""
        self.ai_summary: str = ""
        self.window_desc: str = "Glass windows in the center of the view"
        self.gemini_speak_mode: str = "close"  # always | close | matched | off
        self._last_gemini_ts: float = 0.0
        self._gemini_busy: bool = False
        self.gemini_api_key: str = cfg.gemini_api_key
        self.alerts: Deque[Dict[str, Any]] = deque(maxlen=25)

    def _ensure_model(self):
        if self._model is None:
            import torch
            from ultralytics import YOLO

            self._device = "mps" if torch.backends.mps.is_available() else "cpu"
            logger.info("Loading YOLOv8n on %s...", self._device)
            self._model = YOLO("yolov8n.pt")
        return self._model

    def add_reference_photo(self, name: str, img_bytes: bytes) -> Tuple[bool, str]:
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return False, "Invalid image file"

        # Use YOLO to crop the person from the uploaded photo if detected
        model = self._ensure_model()
        res = model.predict(img, classes=[0], conf=0.35, verbose=False)
        crop = img
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            boxes = res[0].boxes.xyxy.cpu().numpy()
            # Pick largest person box
            best_b = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            x1, y1, x2, y2 = [max(0, int(v)) for v in best_b]
            crop = img[y1:y2, x1:x2]

        sig = _extract_person_sig(crop)
        if sig is None:
            return False, "Image too small or no person signature extracted"

        thumb = cv2.resize(crop, (160, 200))
        ok_t, t_buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        ok_r, r_buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        clean_name = (name or "TARGET").strip()[:24] or "TARGET"
        with self._lock:
            self.ref_targets[clean_name] = ReferenceTarget(
                name=clean_name,
                sig=sig,
                thumb_jpg=t_buf.tobytes() if ok_t else img_bytes,
                raw_jpg=r_buf.tobytes() if ok_r else img_bytes,
            )
            self.target_name = clean_name
        return True, f"Loaded reference target '{clean_name}'"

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

    def get_subject_frames(self, track_id: int) -> List[str]:
        with self._lock:
            g = self.subjects.get(track_id)
            if not g:
                return []
            return [f"/api/subjects/{track_id}/frame/{i}" for i in range(len(g.frames_jpg))]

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
        self.mode = "IDLE"
        self.ptz.stop_motion()

    def _is_armed_now(self) -> bool:
        if not self.alarm_armed:
            return False
        if not self.until_7am:
            return True
        # Armed during evening/night until 07:00 AM (or anytime if user clicked Arm)
        hour = datetime.now().hour
        return hour >= 18 or hour < 7

    def trigger_partez_alarm(self, reason: str, frame: Optional[np.ndarray] = None) -> None:
        now = time.monotonic()
        if now - self.alarm_active_ts < 5.0:
            return
        self.alarm_active_ts = now
        self.last_alarm_reason = reason
        self.alerts.appendleft({"ts": datetime.now().strftime("%H:%M:%S"), "reason": reason})

        # Speak directly out of the little EZVIZ camera speaker (NOT the computer)
        def _sound():
            client = self.ptz._cloud_client
            serial = self.ptz._cloud_serial
            phrase = reason.split("(")[0].strip() or "COME OUT! COME OUT!"
            lang = "fr" if "PARTEZ" in phrase.upper() else "en"
            if client and serial:
                speak_on_ezviz_camera(client, serial, phrase, lang=lang)
                try:
                    client.sound_alarm(serial)
                except Exception:
                    pass

        threading.Thread(target=_sound, daemon=True).start()

    def _maybe_gemini_analyze(self, frame: np.ndarray, locked: Optional[PersonBox], is_close: bool) -> None:
        key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key or self._gemini_busy or (time.monotonic() - self._last_gemini_ts < 6.0):
            return
        self._gemini_busy = True
        self._last_gemini_ts = time.monotonic()
        frame_copy = frame.copy()
        refs = list(self.ref_targets.values())
        win_desc = self.window_desc
        speak_mode = self.gemini_speak_mode
        has_match = bool(locked and locked.matched_name)

        def _run():
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=key)
                ok, buf = cv2.imencode(".jpg", frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    return
                contents: List[Any] = [
                    f"Security camera monitoring windows ({win_desc}). "
                    "In 1 short sentence describe what you see (and if anyone matches a reference photo). "
                    "If they are near the window, also add on a new line: SAY: <short 3-5 word warning>.",
                    types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"),
                ]
                for r in refs[:2]:
                    contents.append(f"Reference person '{r.name}':")
                    contents.append(types.Part.from_bytes(data=r.raw_jpg, mime_type="image/jpeg"))

                resp = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents,
                    config=types.GenerateContentConfig(max_output_tokens=90, temperature=0.3),
                )
                txt = (resp.text or "").strip()
                say_line = ""
                if "SAY:" in txt:
                    parts = txt.split("SAY:", 1)
                    self.ai_summary = parts[0].strip()
                    say_line = parts[1].strip()
                else:
                    self.ai_summary = txt

                can_speak = (
                    (speak_mode == "always")
                    or (speak_mode == "close" and is_close)
                    or (speak_mode == "matched" and has_match)
                )
                if can_speak and say_line and self.ptz._cloud_client and self.ptz._cloud_serial:
                    speak_on_ezviz_camera(self.ptz._cloud_client, self.ptz._cloud_serial, say_line, lang="en")
            except Exception as exc:
                self.ai_summary = f"Gemini: {str(exc)[:60]}"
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

        h, w = frame.shape[:2]
        model = self._ensure_model()
        res = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], conf=0.30, imgsz=640, device=self._device, verbose=False)

        raw_dets: List[Tuple[int, int, int, int, float, int]] = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            xyxy = res[0].boxes.xyxy.cpu().numpy()
            confs = res[0].boxes.conf.cpu().numpy()
            ids = res[0].boxes.id.cpu().numpy() if res[0].boxes.id is not None else np.arange(len(xyxy))
            for b, c, tid in zip(xyxy, confs, ids):
                raw_dets.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(c), int(tid)))

        # Multi-scale zoomed scan on the distant road across the lawn (past the white car)
        if self.road_scan_enabled and w >= 960:
            rx1, ry1 = int(w * 0.16), int(h * 0.42)
            rx2, ry2 = int(w * 0.88), int(h * 0.63)
            road_crop = frame[ry1:ry2, rx1:rx2]
            if road_crop.size > 0:
                r_res = model.predict(road_crop, classes=[0], conf=0.24, imgsz=640, device=self._device, verbose=False)
                if r_res and r_res[0].boxes is not None and len(r_res[0].boxes) > 0:
                    for idx, (b, c) in enumerate(zip(r_res[0].boxes.xyxy.cpu().numpy(), r_res[0].boxes.conf.cpu().numpy())):
                        gx1, gy1 = rx1 + int(b[0]), ry1 + int(b[1])
                        gx2, gy2 = rx1 + int(b[2]), ry1 + int(b[3])
                        # Skip if already overlapping a full-frame detection
                        dup = any(
                            abs(((d[0] + d[2]) * 0.5) - ((gx1 + gx2) * 0.5)) < 30
                            and abs(((d[1] + d[3]) * 0.5) - ((gy1 + gy2) * 0.5)) < 30
                            for d in raw_dets
                        )
                        if not dup:
                            raw_dets.append((gx1, gy1, gx2, gy2, float(c), 900 + idx))

        boxes_out: List[PersonBox] = []
        with self._lock:
            refs = list(self.ref_targets.values())

        for x1, y1, x2, y2, c, tid_int in raw_dets:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = frame[y1:y2, x1:x2]

            # Match against uploaded reference photos
            matched_name, best_score = "", 0.0
            if refs and crop.size > 0:
                sig = _extract_person_sig(crop)
                for ref in refs:
                    sc = _match_sig(sig, ref.sig)
                    if sc > best_score:
                        best_score = sc
                        matched_name = ref.name
                if best_score < 0.55:
                    matched_name = ""

            # Store multiple frames for each detected subject
            if crop.size > 0:
                with self._lock:
                    gal = self.subjects.get(tid_int)
                    if gal is None:
                        gal = SubjectGallery(track_id=tid_int, name=matched_name or f"Subject #{tid_int}")
                        self.subjects[tid_int] = gal
                    gal.last_seen_ts = now
                    if matched_name:
                        gal.matched_name = matched_name
                        gal.match_score = best_score
                        gal.name = matched_name
                    if now - gal.last_crop_ts >= 0.45:
                        gal.last_crop_ts = now
                        thumb = cv2.resize(crop, (128, 168))
                        ok_c, c_buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 82])
                        if ok_c:
                            gal.frames_jpg.append(c_buf.tobytes())

            boxes_out.append(
                PersonBox(
                    track_id=tid_int,
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    conf=float(c),
                    cx=((x1 + x2) * 0.5) / w,
                    cy=((y1 + y2) * 0.5) / h,
                    matched_name=matched_name,
                    match_score=best_score,
                )
            )

        self.detections = boxes_out

        # Target priority: 1) matched reference photo, 2) locked track_id, 3) auto-follow largest person
        locked: Optional[PersonBox] = None
        matched_boxes = [p for p in boxes_out if p.matched_name]
        if matched_boxes:
            locked = max(matched_boxes, key=lambda p: p.match_score)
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

        # Check proximity & Window Alarm ("COME OUT! COME OUT!" when close, "PARTEZ! PARTEZ!" in hallway)
        in_window = False
        is_close = False
        for p in boxes_out:
            if (p.y2 - p.y1) / max(1, h) >= 0.40:
                is_close = True
            if not self.watch_zone_enabled:
                in_window = True
            else:
                zx1, zy1, zx2, zy2 = self.watch_zone
                if zx1 <= p.cx <= zx2 and zy1 <= p.cy <= zy2:
                    in_window = True

        if boxes_out and in_window:
            self._maybe_gemini_analyze(frame, locked, is_close)
            if self._is_armed_now():
                who = locked.matched_name if (locked and locked.matched_name) else "Person"
                phrase = "COME OUT! COME OUT!" if is_close else "PARTEZ! PARTEZ!"
                self.trigger_partez_alarm(f"{phrase} ({who})", frame)

        pan_cmd, tilt_cmd = 0.0, 0.0
        if locked is not None:
            self.mode = "FOLLOWING"
            target_zoom = 4.5 if ((locked.y2 - locked.y1) / max(1, h) < 0.14) else self.digital_zoom
            self.zoom_cx += (locked.cx - self.zoom_cx) * 0.35
            self.zoom_cy += (locked.cy - self.zoom_cy) * 0.35
            self.zoom_scale += (target_zoom - self.zoom_scale) * 0.25
            err_x = locked.cx - 0.5
            err_y = 0.5 - locked.cy
            if abs(err_x) > self.deadzone:
                pan_cmd = math.copysign(min(self.follow_speed, abs(err_x) * 2.2), err_x)
            if abs(err_y) > self.deadzone:
                tilt_cmd = math.copysign(min(self.follow_speed, abs(err_y) * 2.0), err_y)
            self.ptz.set_velocity(pan_cmd, tilt_cmd, 0.0)
        else:
            self.mode = "SEARCHING" if self.target_track_id is not None else "IDLE"
            self.zoom_cx += (0.5 - self.zoom_cx) * 0.12
            self.zoom_cy += (0.5 - self.zoom_cy) * 0.12
            self.zoom_scale += (1.0 - self.zoom_scale) * 0.15
            self.ptz.set_velocity(0.0, 0.0, 0.0)

        zoom_frame = self._build_zoom_frame(frame)
        if boxes_out:
            snapped = self.capture.snap_photos(frame, zoom_frame, self.target_name, cooldown=1.2 if is_close else 3.0)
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
        if self.watch_zone_enabled:
            zx1, zy1, zx2, zy2 = self.watch_zone
            cv2.rectangle(hud, (int(zx1 * w), int(zy1 * h)), (int(zx2 * w), int(zy2 * h)), (0, 200, 255), 2)
            cv2.putText(hud, "WINDOW ALARM ZONE", (int(zx1 * w) + 8, int(zy1 * h) + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)

        for p in boxes_out:
            is_target = locked is not None and p.track_id == locked.track_id
            color = (0, 45, 255) if is_target else (0, 220, 120)
            cv2.rectangle(hud, (p.x1, p.y1), (p.x2, p.y2), color, 3 if is_target else 2)
            if p.matched_name:
                label = f"MATCH: {p.matched_name} ({p.match_score:.0%})"
            elif is_target:
                label = f"{self.target_name} #{p.track_id}"
            else:
                label = f"Person #{p.track_id} {p.conf:.0%}"
            cv2.rectangle(hud, (p.x1, max(0, p.y1 - 26)), (p.x1 + len(label) * 9 + 12, p.y1), color, -1)
            cv2.putText(hud, label, (p.x1 + 6, max(18, p.y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        alarm_banner = " | ALARM: PARTEZ!" if (now - self.alarm_active_ts < 4.0) else ""
        status_txt = f"YOLO {self.mode} | {self.target_name} | PTZ({pan_cmd:+.2f},{tilt_cmd:+.2f}){alarm_banner}"
        cv2.rectangle(hud, (10, 10), (min(w - 10, 18 + len(status_txt) * 10), 42), (12, 16, 24), -1)
        cv2.putText(hud, status_txt, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 60, 255) if alarm_banner else (56, 189, 248), 2)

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
            "alarm_triggered": (now - self.alarm_active_ts < 4.0),
            "last_alarm_reason": self.last_alarm_reason,
            "is_close": is_close,
            "zoom": round(self.zoom_scale, 2),
            "main_zoom": round(self.main_zoom, 2),
            "follow_photo_ts": round(self.latest_follow_ts, 2),
            "alarm_armed": self._is_armed_now(),
            "until_7am": self.until_7am,
            "ai_summary": self.ai_summary,
            "alerts": list(self.alerts)[:8],
            "subjects": subj_list,
            "ptz_cmd": {"pan": round(pan_cmd, 2), "tilt": round(tilt_cmd, 2)},
            "detections": [
                {
                    "track_id": p.track_id,
                    "conf": round(p.conf, 2),
                    "matched_name": p.matched_name,
                    "locked": locked is not None and p.track_id == locked.track_id,
                }
                for p in boxes_out
            ],
        }
