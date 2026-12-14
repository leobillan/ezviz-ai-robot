from __future__ import annotations

import logging
import shutil
import subprocess
from typing import Tuple

import requests
from requests.auth import HTTPDigestAuth

from .config import AppConfig

logger = logging.getLogger("ezviz.speaker")


def text_to_ulaw(text: str) -> bytes:
    """Converts text to 8kHz mono G.711 u-law audio bytes for camera speaker."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return b""
    from gtts import gTTS
    import io

    buf = io.BytesIO()
    gTTS(text=text or "Hello", lang="en").write_to_fp(buf)
    proc = subprocess.run(
        [ffmpeg, "-y", "-i", "pipe:0", "-ar", "8000", "-ac", "1", "-f", "mulaw", "pipe:1"],
        input=buf.getvalue(),
        capture_output=True,
        timeout=10,
    )
    return proc.stdout if proc.returncode == 0 else b""


def play_on_camera_speaker(text: str, cfg: AppConfig) -> Tuple[bool, str]:
    """Sends real spoken voice directly to EZVIZ/Hikvision camera speaker over local LAN ISAPI."""
    ip = cfg.camera_ip.strip()
    if not ip:
        return False, "No camera IP configured"

    ulaw = text_to_ulaw(text)
    if not ulaw:
        return False, "Audio encoding failed"

    auth = HTTPDigestAuth(cfg.username or "admin", cfg.password or "")
    for port in (80, cfg.onvif_port, 8000):
        base = f"http://{ip}:{port}/ISAPI/System/TwoWayAudio/channels/1"
        try:
            r_open = requests.put(f"{base}/open", auth=auth, timeout=2.5)
            if r_open.status_code not in (200, 204):
                continue
            r_send = requests.put(
                f"{base}/audioData",
                data=ulaw,
                headers={"Content-Type": "application/octet-stream"},
                auth=auth,
                timeout=6.0,
            )
            requests.put(f"{base}/close", auth=auth, timeout=2.0)
            if r_send.status_code in (200, 204):
                logger.info("Played %d bytes on camera speaker (%s:%s)", len(ulaw), ip, port)
                return True, f"Played on camera speaker ({ip}:{port})"
        except Exception as exc:
            logger.debug("ISAPI speaker failed on %s:%s -> %s", ip, port, exc)

    return False, "Camera ISAPI Two-Way Audio port not open; played on Mac/Browser speaker"
