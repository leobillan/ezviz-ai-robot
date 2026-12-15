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

from .cam_speaker import MacMicWorker, speak_on_ezviz_camera
from .config import AppConfig
from .ptz import PTZController

logger = logging.getLogger("ezviz.emo")


class YoloFollower:
    """Playful EMO-style AI Robot powered by Gemini Vision + Google Search + Mac Mic -> Camera Speaker."""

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
        self._last_roam_ts: float = 0.0
        self._roam_idx: int = 0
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

        # Always-on Mac hardware mic -> responds gently on EZVIZ camera speaker
        self.mac_mic = MacMicWorker(
            self.handle_camera_audio,
            self._speak_reply_on_camera,
        )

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
                    "http://127.0.0.1:11434/api/generate",
                    json={
                        "model": "moondream",
                        "prompt": (
                            "You are EMO, a cute little AI camera robot. Look at this image from your camera and answer the user directly in 1-2 short, warm sentences. "
                            "Do NOT say beep boop or use asterisks.\n"
                            f"User: {prompt_text}\nEMO:"
                        ),
                        "images": images,
                        "stream": False,
                        "keep_alive": "30m",
                        "options": {"num_predict": 65, "temperature": 0.4},
                    },
                    timeout=10,
                )
                r.raise_for_status()
                ans = (r.json().get("response") or "").strip()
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

    def ask_robot_text(self, user_text: str) -> str:
        key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            return "Please enter and save your Gemini API key!"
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
        if time.monotonic() - self._last_voice_ts < 4.0:
            return None
        self._last_voice_ts = time.monotonic()
        key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            return self._ask_ollama_fallback("The user just spoke to you! Say hello warmly.")
        try:
            from google import genai
            from google.genai import types

            self.mood = "listening"
            client = genai.Client(api_key=key)
            contents: List[Any] = [
                "You are EMO, a cute, playful little AI camera robot. Listen to this audio from the Mac mic. "
                "If it is only background noise or silence, reply with exactly: [SILENCE]. "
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

            move = "wave" if "[WAVE]" in reply.upper() else ("curious" if "[CURIOUS]" in reply.upper() else "nod")
            for tag in ("[WAVE]", "[NOD]", "[CURIOUS]", "[wave]", "[nod]", "[curious]"):
                reply = reply.replace(tag, "")
            reply = reply.strip()

            self.last_heard = "(Mac Mic)"
            self.last_reply = reply
            self.chat_log.append({"user": "🎤 Voice", "bot": reply})
            self.ptz.perform_gesture(move)
            return reply
        except Exception as exc:
            logger.warning("Gemini voice error (falling back to Ollama): %s", str(exc)[:80])
            reply = self._ask_ollama_fallback("The user just spoke to you! Greet them playfully.")
            self.last_heard = "(Mac Mic)"
            self.last_reply = reply
            self.chat_log.append({"user": "🎤 Voice", "bot": reply})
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

        # Instant local motion reaction (0 API calls) -> eyes perk up & wave/greet when you move
        small = cv2.resize(frame, (320, 180))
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

        self._trigger_gemini_glance(frame)

        if self.roam_enabled and (now - self._last_roam_ts >= 5.5):
            self._last_roam_ts = now
            roam_moves = ["look_left", "curious", "look_right", "nod"]
            mv = roam_moves[self._roam_idx % len(roam_moves)]
            self._roam_idx += 1
            self.ptz.perform_gesture(mv)
            self.mode = "EXPLORING"
        elif not self.roam_enabled:
            self.mode = "CHILLING"

        return frame, frame, {
            "mode": self.mode,
            "mood": self.mood,
            "fps": round(self._fps, 1),
            "roam_enabled": self.roam_enabled,
            "cam_mic_enabled": self.mac_mic.enabled,
            "has_gemini_key": bool((self.gemini_api_key or "").strip()),
            "last_heard": self.last_heard,
            "last_reply": self.last_reply,
            "ai_summary": self.ai_summary,
            "chat_log": list(self.chat_log),
            "ptz_pos": {"pan": round(self.ptz.est_pan, 2), "tilt": round(self.ptz.est_tilt, 2)},
        }
