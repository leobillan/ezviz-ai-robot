from __future__ import annotations

import io
import logging
import os
import re
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from .cam_speaker import play_on_camera_speaker
from .config import AppConfig
from .ptz import PTZController

logger = logging.getLogger("ezviz.robot")

ACTION_RE = re.compile(r"\[?\b(WAVE|NOD|SHAKE|CURIOUS|EXCITED|LOOK_LEFT|LOOK_RIGHT)\b\]?")

SYSTEM_PROMPT = (
    "You are a lively, expressive little AI robot mounted on a pan-tilt camera. "
    "You are having a real-time, fluid voice conversation with the user. "
    "Reply in 1 to 2 short, natural spoken sentences (no markdown, no emojis, no bullet points). "
    "At the very end of your reply, include exactly one movement tag from: "
    "[WAVE], [NOD], [SHAKE], [CURIOUS], [EXCITED], [LOOK_LEFT], [LOOK_RIGHT] "
    "matching the emotion of your reply (use [WAVE] for greetings)."
)


def _extract_action(text: str) -> Tuple[str, str]:
    m = ACTION_RE.search(text)
    action = m.group(1).lower() if m else "nod"
    clean = ACTION_RE.sub("", text).strip()
    return clean, action


class RobotCompanion:
    """Sub-second fluid conversational AI robot (Ollama local + Gemini cloud)."""

    def __init__(self, ptz: PTZController) -> None:
        self.ptz = ptz
        self.history: Deque[Dict[str, str]] = deque(maxlen=14)
        self.last_reply: str = ""
        self.last_heard: str = ""

    def clear_history(self) -> None:
        self.history.clear()

    def talk(
        self,
        user_text: str,
        frame: Optional[np.ndarray],
        cfg: AppConfig,
    ) -> Dict[str, Any]:
        text = (user_text or "").strip()
        if not text:
            return {"ok": False, "reply": "I didn't catch that.", "action": "curious", "latency_ms": 0}

        t0 = time.monotonic()
        self.last_heard = text
        self.history.append({"role": "user", "content": text})

        if cfg.ai_provider == "ollama":
            raw_reply, ok, provider = self._ask_ollama(cfg)
            # Automatic fallback to Gemini if Ollama isn't reachable and Gemini key is set
            if not ok and (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY")):
                raw_reply, ok, provider = self._ask_gemini(text, frame, cfg)
        else:
            raw_reply, ok, provider = self._ask_gemini(text, frame, cfg)

        clean_reply, action = _extract_action(raw_reply)
        if not clean_reply:
            clean_reply = "Hello! I'm right here!"
        self.history.append({"role": "assistant", "content": clean_reply})
        self.last_reply = clean_reply

        # Trigger physical camera movement immediately
        self.ptz.perform_gesture(action)

        # Play real voice on local camera speaker (not cloud) if connected
        cam_speaker_ok, cam_speaker_msg = False, "disabled"
        if cfg.camera_ip.strip():
            cam_speaker_ok, cam_speaker_msg = play_on_camera_speaker(clean_reply, cfg)

        latency_ms = int((time.monotonic() - t0) * 1000)

        return {
            "ok": ok,
            "reply": clean_reply,
            "action": action,
            "wave": action == "wave",
            "latency_ms": latency_ms,
            "provider": provider,
            "cam_speaker_ok": cam_speaker_ok,
            "cam_speaker_msg": cam_speaker_msg,
        }

    def _ask_ollama(self, cfg: AppConfig) -> Tuple[str, bool, str]:
        url = f"{cfg.ollama_url.rstrip('/')}/api/chat"
        messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(list(self.history))
        try:
            resp = requests.post(
                url,
                json={
                    "model": cfg.ollama_model or "llama3.2:latest",
                    "messages": messages,
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {"num_predict": 60, "temperature": 0.7},
                },
                timeout=8,
            )
            resp.raise_for_status()
            data = resp.json()
            reply = (data.get("message", {}).get("content") or "").strip()
            return reply or "Hello! [WAVE]", True, f"ollama/{cfg.ollama_model}"
        except Exception as exc:
            logger.warning("Ollama error: %s", exc)
            return f"Local model unavailable. Please start Ollama or switch to Gemini in Settings. [CURIOUS]", False, "ollama-error"

    def _ask_gemini(self, latest_text: str, frame: Optional[np.ndarray], cfg: AppConfig) -> Tuple[str, bool, str]:
        api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not api_key:
            return "Hello! Add your Gemini API key in Settings or select Ollama local model. [WAVE]", False, "no-key"
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            convo = "\n".join(f"{m['role']}: {m['content']}" for m in list(self.history)[-8:])
            contents: List[Any] = [convo or latest_text]
            if frame is not None:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))

            resp = client.models.generate_content(
                model=cfg.gemini_model or "gemini-2.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.7,
                    max_output_tokens=90,
                ),
            )
            reply = (resp.text or "").strip()
            return reply or "Hello! [WAVE]", True, f"gemini/{cfg.gemini_model}"
        except Exception as exc:
            logger.warning("Gemini error: %s", exc)
            return f"AI connection error: {str(exc)[:60]} [CURIOUS]", False, "gemini-error"

    def talk_audio(self, wav_bytes: bytes, frame: Optional[np.ndarray], cfg: AppConfig) -> Dict[str, Any]:
        api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not api_key:
            return {"ok": False, "silence": True, "reply": ""}
        try:
            from google import genai
            from google.genai import types

            t0 = time.monotonic()
            client = genai.Client(api_key=api_key)
            contents: List[Any] = [
                "Listen to the camera mic audio. If silent or noise, reply exactly [SILENCE]. Otherwise reply naturally.",
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            ]
            if frame is not None:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))

            resp = client.models.generate_content(
                model=cfg.gemini_model or "gemini-2.5-flash-lite",
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, max_output_tokens=90),
            )
            raw = (resp.text or "").strip()
            if not raw or "[SILENCE]" in raw.upper():
                return {"ok": True, "silence": True, "reply": ""}
            clean, action = _extract_action(raw)
            self.ptz.perform_gesture(action)
            self.last_reply = clean
            return {
                "ok": True,
                "silence": False,
                "reply": clean,
                "action": action,
                "latency_ms": int((time.monotonic() - t0) * 1000),
            }
        except Exception as exc:
            logger.warning("Gemini audio error: %s", exc)
            return {"ok": False, "silence": True, "reply": ""}

    def synthesize_mp3(self, text: str) -> bytes:
        from gtts import gTTS

        buf = io.BytesIO()
        tts = gTTS(text=text or "Hello!", lang="en")
        tts.write_to_fp(buf)
        return buf.getvalue()
