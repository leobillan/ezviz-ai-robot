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


def _parse_adts(adts: bytes) -> List[bytes]:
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


def _text_to_adts_frames(text: str, lang: str = "en") -> List[bytes]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    buf = io.BytesIO()
    gTTS(text=text, lang=lang).write_to_fp(buf)
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", "pipe:0",
            "-af", "volume=10dB,alimiter=limit=0.98",
            "-ar", "16000", "-ac", "1", "-c:a", "aac", "-b:a", "32k", "-f", "adts", "pipe:1",
        ],
        input=buf.getvalue(),
        capture_output=True,
        timeout=10,
    )
    return _parse_adts(proc.stdout) if (proc.returncode == 0 and proc.stdout) else []


def _super_fire_alarm_frames(phrase: str = "COME OUT! COME OUT!") -> List[bytes]:
    """Generates a max-volume piercing fire-alarm klaxon + shouted COME OUT! COME OUT! in 16kHz ADTS AAC."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    buf = io.BytesIO()
    gTTS(text=phrase, lang="en").write_to_fp(buf)

    # 2.4s piercing dual-tone fire-alarm siren (920Hz / 1450Hz alternating) + loud boosted voice
    filter_complex = (
        "[0:a]aresample=16000,volume=14dB,alimiter=limit=0.99[v];"
        "aevalsrc='0.95*sin(2*PI*(920+530*(mod(floor(t*4),2)))*t)+0.4*sin(2*PI*(1840+900*(mod(floor(t*4),2)))*t)':s=16000:d=2.2[siren];"
        "[siren][v][siren]concat=n=3:v=0:a=1,alimiter=limit=0.99[out]"
    )
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", "pipe:0",
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-ar", "16000", "-ac", "1", "-c:a", "aac", "-b:a", "32k", "-f", "adts", "pipe:1",
        ],
        input=buf.getvalue(),
        capture_output=True,
        timeout=12,
    )
    if proc.returncode == 0 and proc.stdout:
        return _parse_adts(proc.stdout)
    return _text_to_adts_frames(phrase, lang="en")


def speak_on_ezviz_camera(client, serial: str, text: str, lang: str = "en", fire_alarm: bool = False) -> Tuple[bool, str]:
    """Sends super-loud fire alarm + voice directly out of the EZVIZ camera speaker."""
    if not client or not serial:
        return False, "EZVIZ Cloud not connected"
    if not _SPEAK_LOCK.acquire(blocking=False):
        return False, "Camera speaker busy"
    try:
        from pyezvizapi.streaming.talk import open_talk

        frames = _super_fire_alarm_frames(text) if fire_alarm else _text_to_adts_frames(text, lang=lang)
        if not frames:
            return False, "Failed to encode AAC audio"
        with open_talk(client, route="relay", serial=serial, allow_legacy_relay=True, timeout=8.0) as sess:
            for fr in frames:
                sess.send_audio(fr, timeout=2.0)
                time.sleep(0.055)
        logger.info("Played %s (%d AAC frames) on EZVIZ camera %s", "SUPER FIRE ALARM" if fire_alarm else text, len(frames), serial)
        return True, f"Played on camera {serial}"
    except Exception as exc:
        logger.warning("Camera speaker error: %s", exc)
        return False, str(exc)
    finally:
        _SPEAK_LOCK.release()
