from __future__ import annotations

import io
import logging
import re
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
_SPEAK_COOLDOWN_UNTIL = 0.0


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


def _clean_tts_text(text: str) -> str:
    # Remove *stage directions* and "beep boop" text so gTTS never reads them aloud
    cleaned = re.sub(r"\*[^*]+\*", " ", text or "")
    cleaned = re.sub(r"\b(beep|boop|bweep|whirs?|chirps?)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or "Hello there!"


def _text_to_gentle_adts(text: str, lang: str = "en") -> List[bytes]:
    """Converts text to a cute, pitched-up, softly muffled EMO-style little voice in 16kHz ADTS AAC."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    buf = io.BytesIO()
    gTTS(text=_clean_tts_text(text), lang=lang).write_to_fp(buf)
    # Cute little chirp + pitched-up warm muffled voice (asetrate*1.28, atempo=0.84, lowpass=2400Hz)
    filter_complex = (
        "aevalsrc='0.12*sin(2*PI*(520+280*t*4)*t)*exp(-4*t)':s=16000:d=0.14[chirp];"
        "[0:a]aresample=16000,asetrate=16000*1.28,aresample=16000,atempo=0.84,lowpass=f=2400,volume=-14dB[voice];"
        "[chirp][voice]concat=n=2:v=0:a=1[out]"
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
        global _SPEAK_COOLDOWN_UNTIL
        _SPEAK_COOLDOWN_UNTIL = time.monotonic() + 2.8
        _SPEAK_LOCK.release()


def _decode_g711_to_pcm16(raw_bytes: bytes, codec: str = "mulaw", in_rate: int = 8000) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not raw_bytes:
        return np.array([], dtype=np.int16)
    proc = subprocess.run(
        [ffmpeg, "-y", "-f", codec, "-ar", str(in_rate), "-ac", "1", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"],
        input=raw_bytes,
        capture_output=True,
        timeout=6,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.array([], dtype=np.int16)
    return np.frombuffer(proc.stdout, dtype=np.int16)


class StreamAudioMicWorker:
    """Listens to the EZVIZ camera's built-in microphone via live open_stream RTP audio packets."""

    def __init__(self, on_speech: Callable[[bytes], Optional[str]], on_reply: Callable[[str], None]) -> None:
        self._on_speech = on_speech
        self._on_reply = on_reply
        self.enabled: bool = True
        self.media_key: str = ""
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._rtp_queue: List[object] = []
        self._logged_pt: bool = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def push_rtp_packet(self, rtp_pkt: object) -> None:
        if not self.enabled or self._stop.is_set():
            return
        with self._lock:
            if len(self._rtp_queue) < 400:
                self._rtp_queue.append(rtp_pkt)

    def _decode_batch(self, pkts: List[object]) -> np.ndarray:
        if not pkts:
            return np.array([], dtype=np.int16)
        from pyezvizapi.streaming.media.rtp import decrypt_idmx_aac_packets

        if not self._logged_pt:
            pts = sorted({getattr(p, "payload_type", -1) for p in pkts})
            logger.info("Camera Mic RTP audio payload types seen: %s (first len=%d)", pts, len(getattr(pkts[0], "payload", b"")))
            self._logged_pt = True

        # 1. Try IDMX AAC (clear first, then with media_key if provided)
        for decrypt_flag in ((False, True) if self.media_key else (False,)):
            try:
                aac = decrypt_idmx_aac_packets(
                    pkts,
                    media_key=self.media_key,
                    audio_metadata=(16000, 1),
                    require_contiguous=False,
                    decrypt_audio=decrypt_flag,
                    allow_timestamp_jitter=True,
                    preserve_clear_timestamps=not decrypt_flag,
                )
                if aac and aac.adts:
                    pcm = _decode_adts_to_pcm16(aac.adts)
                    if pcm.size > 0:
                        return pcm
            except Exception:
                pass

        # 2. Try raw ADTS/AAC payloads or G.711 PCMU (pt=0) / PCMA (pt=8)
        pt0 = getattr(pkts[0], "payload_type", -1)
        raw = b"".join(getattr(p, "payload", b"") for p in pkts)
        if not raw:
            return np.array([], dtype=np.int16)
        if pt0 == 0:
            return _decode_g711_to_pcm16(raw, codec="mulaw", in_rate=8000)
        if pt0 == 8:
            return _decode_g711_to_pcm16(raw, codec="alaw", in_rate=8000)
        if raw[:2] in (b"\xff\xf1", b"\xff\xf9"):
            return _decode_adts_to_pcm16(raw)
        return np.array([], dtype=np.int16)

    def _loop(self) -> None:
        sr = 16000
        speech_pcm: List[np.ndarray] = []
        silent_windows = 0
        in_speech = False

        while not self._stop.is_set():
            time.sleep(0.32)
            with self._lock:
                if not self._rtp_queue:
                    continue
                batch = self._rtp_queue[:]
                self._rtp_queue.clear()

            if not self.enabled or _SPEAK_LOCK.locked() or time.monotonic() < _SPEAK_COOLDOWN_UNTIL:
                speech_pcm.clear()
                silent_windows = 0
                in_speech = False
                continue

            pcm = self._decode_batch(batch)
            if pcm.size == 0:
                continue

            rms = float(np.sqrt(np.mean(pcm.astype(np.float32) ** 2)))
            if rms > 380.0:
                in_speech = True
                silent_windows = 0
                speech_pcm.append(pcm)
            elif in_speech:
                speech_pcm.append(pcm)
                silent_windows += 1
                if silent_windows >= 2 or len(speech_pcm) >= 14:
                    full_pcm = np.concatenate(speech_pcm)
                    speech_pcm.clear()
                    silent_windows = 0
                    in_speech = False
                    if full_pcm.size >= 6400:  # >= 0.4s
                        overall_rms = float(np.sqrt(np.mean(full_pcm.astype(np.float32) ** 2)))
                        if overall_rms > 260.0:
                            logger.info("CameraMic captured %d samples speech (rms=%.0f)", full_pcm.size, overall_rms)
                            wav_io = io.BytesIO()
                            with wave.open(wav_io, "wb") as wf:
                                wf.setnchannels(1)
                                wf.setsampwidth(2)
                                wf.setframerate(sr)
                                wf.writeframes(full_pcm.tobytes())
                            reply = self._on_speech(wav_io.getvalue())
                            if reply:
                                self._on_reply(reply)

    def shutdown(self) -> None:
        self._stop.set()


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


def _find_macbook_mic_index() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return "0"
    try:
        r = subprocess.run(
            [ffmpeg, "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=4,
        )
        in_audio = False
        for line in (r.stderr or "").splitlines():
            if "AVFoundation audio devices" in line:
                in_audio = True
                continue
            if in_audio and "MacBook" in line and "[" in line:
                # e.g. [AVFoundation indev @ ...] [2] Micro MacBook Pro
                idx = line.split("[")[-1].split("]")[0].strip()
                if idx.isdigit():
                    return idx
    except Exception:
        pass
    return "0"


class MacMicWorker:
    """Always-on macOS hardware microphone listener (AVFoundation) that responds on the EZVIZ camera speaker."""

    def __init__(self, on_speech: Callable[[bytes], Optional[str]], on_reply: Callable[[str], None]) -> None:
        self._on_speech = on_speech
        self._on_reply = on_reply
        self.enabled: bool = True
        self.device_idx: str = _find_macbook_mic_index()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return
        sr = 16000
        chunk_bytes = sr * 2 // 4  # 0.25s 16-bit mono

        while not self._stop.is_set():
            if not self.enabled:
                time.sleep(0.5)
                continue

            proc = None
            try:
                proc = subprocess.Popen(
                    [
                        ffmpeg, "-y", "-f", "avfoundation", "-i", f":{self.device_idx}",
                        "-ar", str(sr), "-ac", "1", "-f", "s16le", "pipe:1",
                    ],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
                logger.info("Started Mac hardware mic listener (avfoundation :%s)", self.device_idx)
                speech_buf = bytearray()
                silent_chunks = 0
                in_speech = False

                while self.enabled and not self._stop.is_set():
                    if not proc.stdout:
                        break
                    data = proc.stdout.read(chunk_bytes)
                    if not data:
                        break
                    if _SPEAK_LOCK.locked() or time.monotonic() < _SPEAK_COOLDOWN_UNTIL:
                        speech_buf.clear()
                        in_speech = False
                        continue

                    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                    rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0

                    if rms > 520.0:
                        in_speech = True
                        silent_chunks = 0
                        speech_buf.extend(data)
                    elif in_speech:
                        speech_buf.extend(data)
                        silent_chunks += 1
                        if silent_chunks >= 3 or len(speech_buf) > sr * 2 * 7:
                            if len(speech_buf) >= sr:  # >= 0.5s
                                full_pcm = np.frombuffer(bytes(speech_buf), dtype=np.int16).astype(np.float32)
                                overall_rms = float(np.sqrt(np.mean(full_pcm * full_pcm)))
                                if overall_rms > 350.0:
                                    logger.info("MacMic captured %d bytes speech (rms=%.0f)", len(speech_buf), overall_rms)
                                    wav_io = io.BytesIO()
                                    with wave.open(wav_io, "wb") as wf:
                                        wf.setnchannels(1)
                                        wf.setsampwidth(2)
                                        wf.setframerate(sr)
                                        wf.writeframes(bytes(speech_buf))
                                    reply = self._on_speech(wav_io.getvalue())
                                    if reply:
                                        self._on_reply(reply)
                            speech_buf.clear()
                            silent_chunks = 0
                            in_speech = False
            except Exception as exc:
                logger.warning("MacMicWorker error: %s", exc)
                time.sleep(2.0)
            finally:
                if proc:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def shutdown(self) -> None:
        self._stop.set()
