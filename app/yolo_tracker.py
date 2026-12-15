from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .cam_speaker import MacMicWorker, StreamAudioMicWorker, speak_on_ezviz_camera
from .config import AppConfig
from .ptz import PTZController

logger = logging.getLogger("ezviz.emo")


def _transcribe_wav_google(wav_bytes: bytes) -> str:
    """Best-effort free SpeechRecognition transcript for camera mic fallback."""
    try:
        import io
        import speech_recognition as sr

        rec = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(wav_bytes)) as src:
            audio = rec.record(src)
        return (rec.recognize_google(audio) or "").strip()
    except Exception:
        return ""


class YoloFollower:
    """Playful EMO-style AI Robot powered by Camera Mic + YOLOv8 Follow + Gemini/Moondream Vision."""

    def __init__(self, cfg: AppConfig, ptz: PTZController) -> None:
        self.cfg = cfg
        self.ptz = ptz
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self.mode: str = "CHILLING"
        self.mood: str = "happy"  # happy | curious | excited | listening | speaking
        self._last_ts: float = time.monotonic()
        self._fps: float = 0.0

        self.roam_enabled: bool = True
        self.follow_enabled: bool = True
        self.searching: bool = False
        self._last_roam_ts: float = 0.0
        self._roam_idx: int = 0
        self._search_idx: int = 0
        self._last_search_ts: float = 0.0
        self._last_anyone_here_ts: float = 0.0
        self._last_found_speak_ts: float = 0.0
        self._last_track_nudge_ts: float = 0.0
        self._last_yolo_ts: float = 0.0
        self._person_box: Optional[Tuple[float, float, float, float]] = None
        self._person_seen_ts: float = 0.0
        self._last_person_greet_ts: float = 0.0
        self._last_motion_react_ts: float = 0.0
        self._last_voice_ts: float = 0.0
        self._prev_gray: Optional[np.ndarray] = None
        self._had_person: bool = False

        self.ai_summary: str = "Looking around happily..."
        self.last_heard: str = ""
        self.last_reply: str = ""
        self.gemini_speak_mode: str = "always"
        self.gemini_api_key: str = cfg.gemini_api_key
        self._last_gemini_ts: float = 0.0
        self._gemini_busy: bool = False
        self.chat_log: Deque[Dict[str, str]] = deque(maxlen=12)

        self._yolo = None
        try:
            from ultralytics import YOLO

            if os.path.exists("yolov8n.pt"):
                self._yolo = YOLO("yolov8n.pt")
                logger.info("Loaded local yolov8n.pt for person search & following")
        except Exception as exc:
            logger.warning("YOLO load skipped: %s", exc)

        # EZVIZ Camera built-in microphone (via open_stream RTP audio) -> Camera Speaker
        self.cam_mic = StreamAudioMicWorker(
            self.handle_camera_audio,
            self._speak_reply_on_camera,
        )
        # Keep MacMicWorker disabled by default since user requested Camera Mic
        self.mac_mic = MacMicWorker(
            self.handle_camera_audio,
            self._speak_reply_on_camera,
        )
        self.mac_mic.enabled = False

    def _speak_reply_on_camera(self, reply: str) -> None:
        self.mood = "speaking"
        if self.ptz._cloud_client and self.ptz._cloud_serial:
            speak_on_ezviz_camera(self.ptz._cloud_client, self.ptz._cloud_serial, reply, lang="en")
        self.mood = "happy"

    def _ask_ollama_fallback(self, prompt_text: str) -> str:
        import base64
        import requests

        with self._lock:
            frm = self._latest_frame.copy() if self._latest_frame is not None else None

        images = []
        if frm is not None:
            ok, buf = cv2.imencode(".jpg", cv2.resize(frm, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                images.append(base64.b64encode(buf.tobytes()).decode("ascii"))

        try:
            if images:
                r = requests.post(
                    "http://127.0.0.1:11434/api/chat",
                    json={
                        "model": "moondream",
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Answer briefly in 1-2 friendly sentences based on this camera image: {prompt_text}",
                                "images": images,
                            }
                        ],
                        "stream": False,
                        "keep_alive": "30m",
                        "options": {"num_predict": 70, "temperature": 0.4},
                    },
                    timeout=12,
                )
                r.raise_for_status()
                ans = (r.json().get("message", {}).get("content") or "").strip()
                if ans:
                    self.ai_summary = ans
                    return ans
        except Exception as exc:
            logger.debug("Moondream fallback error: %s", exc)

        try:
            r = requests.post(
                "http://127.0.0.1:11434/api/chat",
                json={
                    "model": "llama3.2:latest",
                    "messages": [
                        {
                            "role": "system",
                            "content": f"You are EMO, a cute playful little AI desk robot. What you currently see: {self.ai_summary}. Reply in 1-2 short, warm spoken sentences. NEVER write *actions* in asterisks or say 'beep boop'.",
                        },
                        {"role": "user", "content": prompt_text},
                    ],
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {"num_predict": 60, "temperature": 0.7},
                },
                timeout=6,
            )
            r.raise_for_status()
            return (r.json().get("message", {}).get("content") or "").strip() or "Hello! I'm right here!"
        except Exception:
            return "Hello! Nice to see you!"

    def _speak_async(self, text: str) -> None:
        threading.Thread(target=self._speak_reply_on_camera, args=(text,), daemon=True).start()

    def start_search_for_me(self) -> str:
        self.searching = True
        self.follow_enabled = True
        self.mood = "curious"
        self._last_search_ts = 0.0
        self._last_anyone_here_ts = time.monotonic()
        if (time.monotonic() - self._person_seen_ts) < 1.2 and self._person_box is not None:
            self.searching = False
            self.mode = "FOLLOWING"
            self.mood = "excited"
            self.ptz.perform_gesture("wave")
            return "Oh, there you are! I see you!"
        self.mode = "SEARCHING"
        self.ptz.perform_gesture("look_left")
        return "Okay, looking around for you! Is there anyone here?"

    def stop_following(self) -> str:
        self.searching = False
        self.follow_enabled = False
        self.mode = "CHILLING"
        self.mood = "happy"
        return "Okay, I will rest right here!"

    def _handle_voice_intent(self, text: str) -> Optional[str]:
        low = (text or "").lower().strip()
        if not low:
            return None
        if any(p in low for p in ("stop follow", "stop look", "stay still", "stop search")):
            return self.stop_following()
        if any(p in low for p in ("look at me", "look for me", "find me", "where am i", "look here", "follow me", "can you see me", "see me")):
            return self.start_search_for_me()
        return None

    def ask_robot_text(self, user_text: str) -> str:
        intent_reply = self._handle_voice_intent(user_text)
        if intent_reply:
            self.last_heard = user_text
            self.last_reply = intent_reply
            self.chat_log.append({"user": user_text, "bot": intent_reply})
            self._speak_reply_on_camera(intent_reply)
            return intent_reply

        key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            reply = self._ask_ollama_fallback(user_text)
            self.last_heard = user_text
            self.last_reply = reply
            self.chat_log.append({"user": user_text, "bot": reply})
            self._speak_reply_on_camera(reply)
            return reply
        try:
            from google import genai
            from google.genai import types

            self.mood = "curious"
            client = genai.Client(api_key=key)
            contents: List[Any] = [
                "You are EMO, a tiny, playful, curious AI desk robot mounted on a camera. "
                "You can see through your camera AND search the web. "
                "Reply warmly and playfully in 1-2 short spoken sentences. "
                f"User says: {user_text}"
            ]
            with self._lock:
                frm = self._latest_frame.copy() if self._latest_frame is not None else None
            if frm is not None:
                ok, buf = cv2.imencode(".jpg", frm, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))

            resp = client.models.generate_content(
                model="gemini-3.1-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    max_output_tokens=150,
                    temperature=0.6,
                ),
            )
            reply = (resp.text or "").strip() or "Beep boop! I'm right here!"
            self.last_heard = user_text
            self.last_reply = reply
            self.chat_log.append({"user": user_text, "bot": reply})
            self.ptz.perform_gesture("nod")
            self._speak_reply_on_camera(reply)
            return reply
        except Exception as exc:
            logger.warning("Gemini ask fallback to Ollama: %s", str(exc)[:80])
            reply = self._ask_ollama_fallback(user_text)
            self.last_heard = user_text
            self.last_reply = reply
            self.chat_log.append({"user": user_text, "bot": reply})
            self.ptz.perform_gesture("nod")
            self._speak_reply_on_camera(reply)
            return reply

    def handle_camera_audio(self, wav_bytes: bytes) -> Optional[str]:
        if time.monotonic() - self._last_voice_ts < 3.5:
            return None
        self._last_voice_ts = time.monotonic()

        heard_text = _transcribe_wav_google(wav_bytes)
        if heard_text:
            logger.info("CameraMic transcribed: %s", heard_text)
            intent_reply = self._handle_voice_intent(heard_text)
            if intent_reply:
                self.last_heard = heard_text
                self.last_reply = intent_reply
                self.chat_log.append({"user": f"🎤 {heard_text}", "bot": intent_reply})
                return intent_reply

        key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            prompt = heard_text or "The user just spoke to you! Say hello warmly."
            reply = self._ask_ollama_fallback(prompt)
            self.last_heard = heard_text or "(Camera Mic)"
            self.last_reply = reply
            self.chat_log.append({"user": f"🎤 {self.last_heard}", "bot": reply})
            return reply
        try:
            from google import genai
            from google.genai import types

            self.mood = "listening"
            client = genai.Client(api_key=key)
            contents: List[Any] = [
                "You are EMO, a cute, playful little AI camera robot. Listen to this audio from the camera mic. "
                "If it is only background noise or silence, reply with exactly: [SILENCE]. "
                "If the user asks you to look at them, find them, or follow them, include [SEARCH] at the end. "
                "Otherwise respond playfully and gently in 1-2 short spoken sentences (use your camera vision if they ask what you see or about lights/windows, or Google Search for facts). "
                "Include [WAVE] or [NOD] or [CURIOUS] at the end.",
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            ]
            with self._lock:
                frm = self._latest_frame.copy() if self._latest_frame is not None else None
            if frm is not None:
                ok, buf = cv2.imencode(".jpg", frm, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))

            resp = client.models.generate_content(
                model="gemini-3.1-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    max_output_tokens=150,
                    temperature=0.6,
                ),
            )
            reply = (resp.text or "").strip()
            if not reply or "[SILENCE]" in reply.upper():
                self.mood = "happy"
                return None

            want_search = "[SEARCH]" in reply.upper()
            move = "wave" if "[WAVE]" in reply.upper() else ("curious" if "[CURIOUS]" in reply.upper() else "nod")
            for tag in ("[WAVE]", "[NOD]", "[CURIOUS]", "[SEARCH]", "[wave]", "[nod]", "[curious]", "[search]"):
                reply = reply.replace(tag, "")
            reply = reply.strip()

            if want_search:
                reply = self.start_search_for_me()
            else:
                self.ptz.perform_gesture(move)

            self.last_heard = heard_text or "(Camera Mic)"
            self.last_reply = reply
            self.chat_log.append({"user": f"🎤 {self.last_heard}", "bot": reply})
            return reply
        except Exception as exc:
            logger.warning("Gemini voice error (falling back to Ollama): %s", str(exc)[:80])
            prompt = heard_text or "The user just spoke to you! Greet them playfully."
            reply = self._ask_ollama_fallback(prompt)
            self.last_heard = heard_text or "(Camera Mic)"
            self.last_reply = reply
            self.chat_log.append({"user": f"🎤 {self.last_heard}", "bot": reply})
            self.ptz.perform_gesture("wave")
            return reply

    def _trigger_gemini_glance(self, frame: np.ndarray) -> None:
        key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            self.ai_summary = "Save your Gemini API key below to wake EMO up!"
            return
        # Only call Gemini on voice/ask/wave — never waste quota on idle background polling!
        return

        self._gemini_busy = True
        self._last_gemini_ts = time.monotonic()
        frame_copy = frame.copy()

        def _run():
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(api_key=key)
                ok, buf = cv2.imencode(".jpg", frame_copy, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    return
                prompt = (
                    "You are EMO, a cute playful AI robot. Look at this camera image. "
                    'Return ONLY JSON: {"person_seen":true|false,"waving":true|false,"summary":"1 playful short sentence of what you see"}.'
                )
                resp = client.models.generate_content(
                    model="gemini-3.1-flash-lite",
                    contents=[prompt, types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg")],
                    config=types.GenerateContentConfig(response_mime_type="application/json", max_output_tokens=110, temperature=0.3),
                )
                data = json.loads((resp.text or "{}").strip())
                summary = (data.get("summary") or "").strip()
                if summary:
                    self.ai_summary = summary

                has_person = bool(data.get("person_seen"))
                waving = bool(data.get("waving"))
                if waving:
                    self.mood = "excited"
                    self.ptz.perform_gesture("wave")
                    greet = "Hello! Nice to see you waving!"
                    self.last_reply = greet
                    self._speak_reply_on_camera(greet)
                elif has_person and not self._had_person and (time.monotonic() - self._last_person_greet_ts > 20.0):
                    self._last_person_greet_ts = time.monotonic()
                    self.mood = "excited"
                    self.ptz.perform_gesture("nod")
                    greet = "Hello, how are you?"
                    self.last_reply = greet
                    self._speak_reply_on_camera(greet)
                self._had_person = has_person
            except Exception as exc:
                if "429" in str(exc):
                    self._last_gemini_ts = time.monotonic() + 15.0
                logger.debug("EMO glance: %s", exc)
            finally:
                self._gemini_busy = False

        threading.Thread(target=_run, daemon=True).start()

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        now = time.monotonic()
        dt = max(0.001, now - self._last_ts)
        self._last_ts = now
        self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)

        with self._lock:
            self._latest_frame = frame.copy()

        small = cv2.resize(frame, (320, 180))
        # Lightweight local YOLOv8n person detection for "Look at me" search & smooth following
        if self._yolo is not None and (now - self._last_yolo_ts >= 0.25):
            self._last_yolo_ts = now
            try:
                res = self._yolo(small, classes=[0], conf=0.42, imgsz=320, verbose=False)
                best_box = None
                best_area = 0.0
                if res and len(res[0].boxes) > 0:
                    sh, sw = small.shape[:2]
                    for b in res[0].boxes:
                        x1, y1, x2, y2 = b.xyxy[0].tolist()
                        area = max(0.0, (x2 - x1) * (y2 - y1))
                        if area > best_area:
                            best_area = area
                            best_box = (((x1 + x2) * 0.5) / sw, ((y1 + y2) * 0.5) / sh, (x2 - x1) / sw, (y2 - y1) / sh)
                if best_box is not None:
                    self._person_box = best_box
                    self._person_seen_ts = now
            except Exception as exc:
                logger.debug("YOLO step err: %s", exc)

        person_visible = (self._person_box is not None) and ((now - self._person_seen_ts) < 0.9)

        if person_visible and (self.searching or self.follow_enabled):
            if self.searching:
                self.searching = False
                self.mood = "excited"
                if now - self._last_found_speak_ts > 8.0:
                    self._last_found_speak_ts = now
                    msg = "Oh, there you are! I see you!"
                    self.last_reply = msg
                    self._speak_async(msg)
            self.mode = "FOLLOWING"
            cx, cy, _, _ = self._person_box
            err_x = cx - 0.5
            err_y = cy - 0.45
            if (now - self._last_track_nudge_ts >= 0.7) and (abs(err_x) > 0.12 or abs(err_y) > 0.14):
                self._last_track_nudge_ts = now
                pan_spd = max(-0.55, min(0.55, err_x * 1.1)) if abs(err_x) > 0.12 else 0.0
                tilt_spd = max(-0.45, min(0.45, -err_y * 1.0)) if abs(err_y) > 0.14 else 0.0
                self.ptz.nudge(pan_spd, tilt_spd, 0.25)
        elif self.searching:
            self.mode = "SEARCHING"
            self.mood = "curious"
            if now - self._last_search_ts >= 2.4:
                self._last_search_ts = now
                sweep_moves = ["look_left", "look_left", "curious", "look_right", "look_right", "nod"]
                mv = sweep_moves[self._search_idx % len(sweep_moves)]
                self._search_idx += 1
                self.ptz.perform_gesture(mv)
            if now - self._last_anyone_here_ts >= 7.5:
                self._last_anyone_here_ts = now
                q = "Is there anyone here?"
                self.last_reply = q
                self._speak_async(q)
        else:
            # Instant local motion reaction (0 API calls) -> eyes perk up & wave when you move
            gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (15, 15), 0)
            if self._prev_gray is not None and (now - self._last_motion_react_ts > 9.0):
                diff = cv2.absdiff(self._prev_gray, gray)
                _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
                motion_pct = float(np.count_nonzero(thresh)) / thresh.size
                if 0.015 < motion_pct < 0.45 and not self.ptz.current_velocity()[0]:
                    self._last_motion_react_ts = now
                    self.mood = "excited"
                    self.ptz.perform_gesture("wave")
            self._prev_gray = gray

            if self.roam_enabled and (now - self._last_roam_ts >= 5.5):
                self._last_roam_ts = now
                roam_moves = ["look_left", "curious", "look_right", "nod"]
                mv = roam_moves[self._roam_idx % len(roam_moves)]
                self._roam_idx += 1
                self.ptz.perform_gesture(mv)
                self.mode = "EXPLORING"
                if (now - self._person_seen_ts > 20.0) and (now - self._last_anyone_here_ts >= 22.0):
                    self._last_anyone_here_ts = now
                    q = "Is there anyone here?"
                    self.last_reply = q
                    self._speak_async(q)
            elif not self.roam_enabled:
                self.mode = "CHILLING"

        return frame, frame, {
            "mode": self.mode,
            "mood": self.mood,
            "fps": round(self._fps, 1),
            "roam_enabled": self.roam_enabled,
            "follow_enabled": self.follow_enabled,
            "searching": self.searching,
            "person_detected": person_visible,
            "cam_mic_enabled": self.cam_mic.enabled,
            "has_gemini_key": bool((self.gemini_api_key or "").strip()),
            "last_heard": self.last_heard,
            "last_reply": self.last_reply,
            "ai_summary": self.ai_summary,
            "chat_log": list(self.chat_log),
            "ptz_pos": {"pan": round(self.ptz.est_pan, 2), "tilt": round(self.ptz.est_tilt, 2)},
        }
