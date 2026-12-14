from __future__ import annotations

import io
import logging
import shutil
import subprocess
import threading
import time
import wave
from typing import Callable, Optional

import numpy as np

from .config import AppConfig

logger = logging.getLogger("ezviz.cam_audio")


class CameraMicListener:
    """Listens to the EZVIZ camera's built-in microphone over RTSP and triggers AI Robot replies."""

    def __init__(self, on_speech: Callable[[bytes], None]) -> None:
        self._on_speech = on_speech
        self._cfg: Optional[AppConfig] = None
        self._stop = threading.Event()
        self._restart = threading.Event()
        self._ffmpeg = shutil.which("ffmpeg")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def apply_config(self, cfg: AppConfig) -> None:
        self._cfg = cfg
        self._restart.set()

    def _loop(self) -> None:
        sample_rate = 16000
        chunk_bytes = sample_rate * 2 // 4  # 0.25s of 16-bit mono PCM
        proc: Optional[subprocess.Popen] = None

        while not self._stop.is_set():
            if self._restart.is_set():
                self._restart.clear()
                if proc is not None:
                    proc.kill()
                    proc = None

            cfg = self._cfg
            if not cfg or not cfg.camera_mic_enabled or cfg.source_mode != "rtsp" or not cfg.camera_ip.strip() or not self._ffmpeg:
                time.sleep(0.5)
                continue

            if proc is None:
                url = cfg.rtsp_url()
                cmd = [
                    self._ffmpeg,
                    "-rtsp_transport", "tcp",
                    "-i", url,
                    "-vn",
                    "-acodec", "pcm_s16le",
                    "-ar", str(sample_rate),
                    "-ac", "1",
                    "-f", "s16le",
                    "pipe:1",
                ]
                try:
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    logger.info("Started camera RTSP mic listener")
                except Exception as exc:
                    logger.warning("Failed to start RTSP mic listener: %s", exc)
                    time.sleep(3.0)
                    continue

            speech_buf = bytearray()
            silent_chunks = 0
            in_speech = False

            while not self._stop.is_set() and not self._restart.is_set():
                if not proc.stdout:
                    break
                data = proc.stdout.read(chunk_bytes)
                if not data:
                    proc.kill()
                    proc = None
                    time.sleep(2.0)
                    break

                samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0

                if rms > 650.0:
                    in_speech = True
                    silent_chunks = 0
                    speech_buf.extend(data)
                elif in_speech:
                    speech_buf.extend(data)
                    silent_chunks += 1
                    if silent_chunks >= 4 or len(speech_buf) > sample_rate * 2 * 6:
                        if len(speech_buf) >= sample_rate:  # >= 0.5s
                            wav_io = io.BytesIO()
                            with wave.open(wav_io, "wb") as wf:
                                wf.setnchannels(1)
                                wf.setsampwidth(2)
                                wf.setframerate(sample_rate)
                                wf.writeframes(bytes(speech_buf))
                            try:
                                self._on_speech(wav_io.getvalue())
                            except Exception as exc:
                                logger.warning("Speech handler error: %s", exc)
                        speech_buf.clear()
                        silent_chunks = 0
                        in_speech = False

        if proc is not None:
            proc.kill()

    def shutdown(self) -> None:
        self._stop.set()
