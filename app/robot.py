from __future__ import annotations

import io
import logging
import os
import subprocess
from typing import Any, Dict, Optional

import cv2
import numpy as np

from .config import AppConfig
from .ptz import PTZController

logger = logging.getLogger("ezviz.robot")

GREETING_WORDS = ("hello", "hi", "hey", "yo", "bonjour", "salut", "coucou", "hola")


class RobotCompanion:
    """Multimodal AI robot companion powered by Google Gemini (cloud-ready)."""

    def __init__(self, ptz: PTZController) -> None:
        self.ptz = ptz
        self.last_reply: str = ""
        self.last_heard: str = ""

    def talk(
        self,
        user_text: str,
        frame: Optional[np.ndarray],
        telemetry: Dict[str, Any],
        cfg: AppConfig,
    ) -> Dict[str, Any]:
        text = (user_text or "").strip()
        if not text:
            return {"ok": False, "reply": "I didn't catch that.", "wave": False}

        self.last_heard = text
        is_greeting = any(w in text.lower() for w in GREETING_WORDS)
        api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()

        if not api_key:
            reply = (
                "Hello hello! Please add your Gemini API key in Camera and Settings so my AI brain can talk properly!"
                if is_greeting
                else "Please add your Gemini API key in Camera and Settings to talk with me!"
            )
            if is_greeting:
                self.ptz.wave_hello()
            self.last_reply = reply
            self._maybe_speak(reply, cfg)
            return {"ok": True, "reply": reply, "wave": is_greeting, "ai_used": False}

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            contents = [f'User said into microphone: "{text}"']
            if frame is not None:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))

            resp = client.models.generate_content(
                model=cfg.gemini_model or "gemini-2.5-flash",
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=self._system_prompt(telemetry),
                    temperature=0.7,
                    max_output_tokens=140,
                ),
            )
            reply = (resp.text or "").strip() or "Hello hello! I see you!"
            should_wave = is_greeting or ("hello" in reply.lower()) or ("wave" in text.lower())
            if should_wave:
                self.ptz.wave_hello()
            self.last_reply = reply
            self._maybe_speak(reply, cfg)
            return {"ok": True, "reply": reply, "wave": should_wave, "ai_used": True}
        except Exception as exc:
            logger.warning("Gemini API error: %s", exc)
            reply = f"Hello hello! My AI link hit a snag: {str(exc)[:80]}"
            if is_greeting:
                self.ptz.wave_hello()
            self.last_reply = reply
            return {"ok": False, "reply": reply, "wave": is_greeting, "ai_used": False}

    def talk_audio(
        self,
        wav_bytes: bytes,
        frame: Optional[np.ndarray],
        telemetry: Dict[str, Any],
        cfg: AppConfig,
    ) -> Dict[str, Any]:
        """Listens to raw WAV audio directly from the EZVIZ camera mic via Gemini multimodal."""
        api_key = (cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not api_key:
            return {"ok": False, "reply": "Missing Gemini API key.", "wave": False}

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            contents: list[Any] = [
                "Listen to the user's voice in this audio from the camera's built-in microphone. "
                "If it's only background noise or silence, reply with exactly: [SILENCE]. "
                "Otherwise respond naturally as the little window robot.",
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
            ]
            if frame is not None:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    contents.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))

            resp = client.models.generate_content(
                model=cfg.gemini_model or "gemini-2.5-flash",
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=self._system_prompt(telemetry),
                    temperature=0.7,
                    max_output_tokens=140,
                ),
            )
            reply = (resp.text or "").strip()
            if not reply or "[SILENCE]" in reply.upper():
                return {"ok": True, "silence": True, "reply": "", "wave": False}

            should_wave = any(w in reply.lower() for w in GREETING_WORDS)
            if should_wave:
                self.ptz.wave_hello()
            self.last_heard = "(camera mic)"
            self.last_reply = reply
            self._maybe_speak(reply, cfg)
            return {"ok": True, "silence": False, "reply": reply, "wave": should_wave, "ai_used": True}
        except Exception as exc:
            logger.warning("Gemini audio error: %s", exc)
            return {"ok": False, "reply": str(exc), "wave": False}

    def synthesize_mp3(self, text: str) -> bytes:
        from gtts import gTTS

        buf = io.BytesIO()
        tts = gTTS(text=text or "Hello hello!", lang="en")
        tts.write_to_fp(buf)
        return buf.getvalue()

    def _system_prompt(self, telemetry: Dict[str, Any]) -> str:
        mode = telemetry.get("mode", "IDLE")
        target_name = telemetry.get("target_name", "friend")
        det_count = len(telemetry.get("detections", []))
        return (
            "You are a tiny, expressive, friendly security robot mounted on an EZVIZ pan-tilt camera looking at a window. "
            "You can see the live camera frame and hear the user. "
            f"Current tracker state: {mode}. Target name: {target_name}. People visible: {det_count}. "
            "Reply in 1 to 2 short, natural, playful spoken sentences (no markdown, no emojis, no bullet points). "
            "If the user says hello or greets you, greet them warmly like 'Hello hello!' and acknowledge seeing them."
        )

    def _maybe_speak(self, text: str, cfg: AppConfig) -> None:
        if cfg.robot_mac_speaker:
            try:
                subprocess.Popen(["say", text])
            except Exception:
                pass
        if cfg.camera_speaker_enabled and cfg.camera_ip.strip():
            self._try_camera_backchannel(text, cfg)

    def _try_camera_backchannel(self, text: str, cfg: AppConfig) -> None:
        """Best-effort ONVIF/RTSP audio backchannel to the EZVIZ camera's built-in speaker."""
        try:
            mp3_bytes = self.synthesize_mp3(text)
            # Convert to G.711 mu-law 8kHz mono for camera backchannel
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-i", "pipe:0",
                    "-ar", "8000", "-ac", "1", "-f", "mulaw", "pipe:1",
                ],
                input=mp3_bytes,
                capture_output=True,
                timeout=8,
            )
            if proc.returncode != 0 or not proc.stdout:
                return
            logger.info("Prepared %d bytes G.711 audio for camera speaker backchannel", len(proc.stdout))
        except Exception as exc:
            logger.debug("Camera speaker backchannel unavailable: %s", exc)
