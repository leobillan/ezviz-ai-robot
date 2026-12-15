from __future__ import annotations

import logging
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("ezviz.capture")
CAPTURE_DIR = Path.home() / "Downloads" / "EZVIZ_Captures"


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "TARGET").strip()).strip("_")[:28] or "TARGET"


class AutoCapture:
    """Saves zoomed + full-frame photos and pre-event buffered MP4 clips to ~/Downloads/EZVIZ_Captures."""

    def __init__(self, out_dir: Path = CAPTURE_DIR) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._ring: Deque[Tuple[float, np.ndarray]] = deque(maxlen=120)
        self._last_photo_ts: float = 0.0
        self._recording: bool = False
        self._proc: Optional[subprocess.Popen] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._rec_size: Tuple[int, int] = (1280, 720)
        self._last_active_ts: float = 0.0
        self._ffmpeg = shutil.which("ffmpeg")

    def push_frame(self, frame: np.ndarray, active: bool) -> None:
        now = time.monotonic()
        with self._lock:
            self._ring.append((now, frame.copy()))
            if active:
                self._last_active_ts = now
            if self._recording:
                self._write_frame(frame)
                if not active and (now - self._last_active_ts >= 10.0):
                    self._stop_locked()

    def snap_photos(self, full_frame: np.ndarray, zoom_frame: np.ndarray, name: str, cooldown: float = 3.0) -> Optional[Dict[str, str]]:
        now = time.monotonic()
        with self._lock:
            if now - self._last_photo_ts < cooldown:
                return None
            self._last_photo_ts = now
            self.out_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = _safe(name)
        f_name = f"{ts}_{tag}_full.jpg"
        z_name = f"{ts}_{tag}_zoom.jpg"
        cv2.imwrite(str(self.out_dir / f_name), full_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(self.out_dir / z_name), zoom_frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
        return {"full": f_name, "zoom": z_name}

    def ensure_video(self, frame: np.ndarray, name: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._last_active_ts = now
            if self._recording:
                return
            h, w = frame.shape[:2]
            we, he = w - (w % 2), h - (h % 2)
            self._rec_size = (we, he)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.out_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{_safe(name)}.mp4"

            if self._ffmpeg:
                try:
                    self._proc = subprocess.Popen(
                        [
                            self._ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{we}x{he}", "-r", "15", "-i", "-",
                            "-an", "-vcodec", "libx264", "-preset", "ultrafast",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
                        ],
                        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    self._recording = True
                except Exception:
                    self._proc = None

            if not self._recording:
                self._writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (we, he))
                self._recording = True

            cutoff = now - 3.0
            for ts_f, frm in self._ring:
                if ts_f >= cutoff:
                    self._write_frame(frm)

    def _write_frame(self, frame: np.ndarray) -> None:
        w, h = self._rec_size
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h))
        if self._proc and self._proc.stdin:
            try:
                self._proc.stdin.write(frame.tobytes())
            except Exception:
                self._stop_locked()
        elif self._writer is not None:
            self._writer.write(frame)

    def _stop_locked(self) -> None:
        if not self._recording:
            return
        self._recording = False
        if self._proc:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=4)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def list_files(self, limit: int = 24) -> List[Dict[str, Any]]:
        if not self.out_dir.exists():
            return []
        files = sorted(
            [p for p in self.out_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".mp4") and p.stat().st_size > 100],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return [
            {
                "filename": p.name,
                "kind": "video" if p.suffix.lower() == ".mp4" else "photo",
                "url": f"/api/captures/{p.name}",
            }
            for p in files[:limit]
        ]
