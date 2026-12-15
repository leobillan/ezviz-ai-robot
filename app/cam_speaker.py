from __future__ import annotations

import io
import logging
import shutil
import subprocess
import threading
import time
from typing import List, Tuple

from gtts import gTTS

logger = logging.getLogger("ezviz.cam_speaker")
_SPEAK_LOCK = threading.Lock()


def _text_to_adts_frames(text: str, lang: str = "en") -> List[bytes]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    buf = io.BytesIO()
    gTTS(text=text, lang=lang).write_to_fp(buf)
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", "pipe:0",
            "-ar", "16000", "-ac", "1", "-c:a", "aac", "-b:a", "32k", "-f", "adts", "pipe:1",
        ],
        input=buf.getvalue(),
        capture_output=True,
        timeout=10,
    )
    if proc.returncode != 0 or not proc.stdout:
        return []
    adts = proc.stdout
    frames: List[bytes] = []
    i = 0
    while i + 7 <= len(adts):
        if adts[i] == 0xFF and (adts[i + 1] & 0xF0) == 0xF0:
            flen = ((adts[i + 3] & 0x03) << 11) | (adts[i + 4] << 3) | ((adts[i + 5] & 0xE0) >> 5)
            if flen >= 7 and i + flen <= len(adts):
                frames.append(adts[i : i + flen])
                i += flen
                continue
        i += 1
    return frames


def speak_on_ezviz_camera(client, serial: str, text: str, lang: str = "en") -> Tuple[bool, str]:
    """Speaks text directly out of the EZVIZ camera's built-in speaker via pyezvizapi open_talk."""
    if not client or not serial:
        return False, "EZVIZ Cloud not connected"
    if not _SPEAK_LOCK.acquire(blocking=False):
        return False, "Camera speaker busy"
    try:
        from pyezvizapi.streaming.talk import open_talk

        frames = _text_to_adts_frames(text, lang=lang)
        if not frames:
            return False, "Failed to encode AAC audio"
        with open_talk(client, route="relay", serial=serial, allow_legacy_relay=True, timeout=6.0) as sess:
            for fr in frames:
                sess.send_audio(fr, timeout=2.0)
                time.sleep(0.055)
        logger.info("Spoke '%s' (%d AAC frames) on EZVIZ camera %s", text, len(frames), serial)
        return True, f"Spoke on camera {serial}"
    except Exception as exc:
        logger.warning("Camera speaker error: %s", exc)
        return False, str(exc)
    finally:
        _SPEAK_LOCK.release()
