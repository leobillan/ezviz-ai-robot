from __future__ import annotations

import io
import logging
import shutil
import subprocess
import threading
import time
import wave
from typing import Callable, List, Optional, Tuple

import numpy as np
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


def _text_to_gentle_adts(text: str, lang: str = "en") -> List[bytes]:
    """Converts text to gentle, soft-volume 16kHz ADTS AAC frames for the camera speaker."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    buf = io.BytesIO()
    gTTS(text=text or "Hello!", lang=lang).write_to_fp(buf)
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", "pipe:0",
            "-af", "volume=-4dB",
            "-ar", "16000", "-ac", "1", "-c:a", "aac", "-b:a", "32k", "-f", "adts", "pipe:1",
        ],
        input=buf.getvalue(),
        capture_output=True,
        timeout=10,
    )
    return _parse_adts(proc.stdout) if (proc.returncode == 0 and proc.stdout) else []


def _decode_adts_to_pcm16(adts_bytes: bytes) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not adts_bytes:
        return np.array([], dtype=np.int16)
    proc = subprocess.run(
        [ffmpeg, "-y", "-f", "aac", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
        input=adts_bytes,
        capture_output=True,
        timeout=6,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.array([], dtype=np.int16)
    return np.frombuffer(proc.stdout, dtype=np.int16)


def speak_on_ezviz_camera(client, serial: str, text: str, lang: str = "en", **_kwargs) -> Tuple[bool, str]:
    """Speaks gently out of the EZVIZ camera's built-in speaker (not PC)."""
    if not client or not serial:
        return False, "EZVIZ Cloud not connected"
    if not _SPEAK_LOCK.acquire(blocking=False):
        return False, "Camera speaker busy"
    try:
        from pyezvizapi.streaming.talk import open_talk

        frames = _text_to_gentle_adts(text, lang=lang)
        if not frames:
            return False, "Failed to encode AAC audio"
        with open_talk(client, route="relay", serial=serial, allow_legacy_relay=True, timeout=8.0) as sess:
            for fr in frames:
                sess.send_audio(fr, timeout=2.0)
                time.sleep(0.055)
        logger.info("Gently spoke '%s' (%d AAC frames) on camera %s", text, len(frames), serial)
        return True, f"Spoke gently on camera {serial}"
    except Exception as exc:
        logger.warning("Camera speaker error: %s", exc)
        return False, str(exc)
    finally:
        _SPEAK_LOCK.release()


class CameraMicWorker:
    """Continuously listens to the EZVIZ camera's built-in mic (no PC mic) and replies on the camera speaker."""

    def __init__(self, get_client_serial: Callable[[], Tuple[object, str]], on_speech: Callable[[bytes], Optional[str]]) -> None:
        self._get_cs = get_client_serial
        self._on_speech = on_speech
        self.enabled: bool = True
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        from pyezvizapi.streaming.talk import open_talk

        while not self._stop.is_set():
            client, serial = self._get_cs()
            if not self.enabled or not client or not serial:
                time.sleep(0.6)
                continue

            if _SPEAK_LOCK.locked():
                time.sleep(0.2)
                continue

            try:
                with open_talk(client, route="relay", serial=serial, allow_legacy_relay=True, timeout=18.0) as sess:
                    adts_buf = bytearray()
                    chunk_pkts = 0
                    speech_pcm: List[np.ndarray] = []
                    silent_windows = 0
                    in_speech = False

                    while self.enabled and not self._stop.is_set():
                        pkt = sess.receive_audio(timeout=3.5)
                        if pkt is None:
                            break
                        adts_buf.extend(pkt)
                        chunk_pkts += 1

                        # Every ~0.45s (approx 7 AAC packets) check RMS energy
                        if chunk_pkts >= 7:
                            pcm = _decode_adts_to_pcm16(bytes(adts_buf))
                            adts_buf.clear()
                            chunk_pkts = 0
                            if pcm.size == 0:
                                continue
                            rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))

                            if rms > 420.0:
                                in_speech = True
                                silent_windows = 0
                                speech_pcm.append(pcm)
                            elif in_speech:
                                speech_pcm.append(pcm)
                                silent_windows += 1
                                if silent_windows >= 2 or len(speech_pcm) >= 12:
                                    full_pcm = np.concatenate(speech_pcm)
                                    speech_pcm.clear()
                                    silent_windows = 0
                                    in_speech = False
                                    if full_pcm.size >= 6400:  # >= 0.4s
                                        wav_io = io.BytesIO()
                                        with wave.open(wav_io, "wb") as wf:
                                            wf.setnchannels(1)
                                            wf.setsampwidth(2)
                                            wf.setframerate(16000)
                                            wf.writeframes(full_pcm.tobytes())
                                        reply = self._on_speech(wav_io.getvalue())
                                        if reply:
                                            with _SPEAK_LOCK:
                                                for fr in _text_to_gentle_adts(reply):
                                                    sess.send_audio(fr, timeout=2.0)
                                                    time.sleep(0.055)
            except Exception as exc:
                logger.debug("CameraMicWorker cycle: %s", exc)
                time.sleep(1.5)

    def shutdown(self) -> None:
        self._stop.set()
