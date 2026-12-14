from __future__ import annotations

import logging
import os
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

logger = logging.getLogger("ezviz.recorder")


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "TARGET").strip())
    return cleaned.strip("_")[:32] or "TARGET"


class MediaRecorder:
    """Buffers pre-event frames and saves zoomed photos + H.264 MP4 clips directly to Mac."""

    def __init__(self, capture_dir: Path, pre_event_seconds: float = 3.0, post_event_seconds: float = 4.0) -> None:
        self.capture_dir = capture_dir
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.pre_event_seconds = pre_event_seconds
        self.post_event_seconds = post_event_seconds

        self._lock = threading.Lock()
        self._ring: Deque[Tuple[float, np.ndarray]] = deque(maxlen=90)
        self._last_photo_ts: float = 0.0
        self._photo_cooldown: float = 4.0

        # Active video recording state
        self._recording: bool = False
        self._rec_proc: Optional[subprocess.Popen] = None
        self._rec_writer: Optional[cv2.VideoWriter] = None
        self._rec_path: Optional[Path] = None
        self._rec_size: Tuple[int, int] = (1280, 720)
        self._last_active_ts: float = 0.0
        self._rec_target_name: str = "TARGET"
        self._ffmpeg_path = shutil.which("ffmpeg")

    def update_settings(self, capture_dir: Path, pre_event_seconds: float, post_event_seconds: float) -> None:
        with self._lock:
            self.capture_dir = capture_dir
            self.capture_dir.mkdir(parents=True, exist_ok=True)
            self.pre_event_seconds = max(0.5, pre_event_seconds)
            self.post_event_seconds = max(1.0, post_event_seconds)

    def push_frame(self, frame: np.ndarray, is_target_active: bool) -> None:
        now = time.monotonic()
        with self._lock:
            self._ring.append((now, frame.copy()))
            if is_target_active:
                self._last_active_ts = now

            if self._recording:
                self._write_video_frame(frame)
                if not is_target_active and (now - self._last_active_ts >= self.post_event_seconds):
                    self._stop_video_locked()

    def capture_photo(
        self,
        full_frame: np.ndarray,
        zoom_frame: Optional[np.ndarray],
        target_name: str,
        force: bool = False,
    ) -> Optional[Dict[str, str]]:
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._last_photo_ts < self._photo_cooldown):
                return None
            self._last_photo_ts = now
            cap_dir = self.capture_dir
            cap_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = _sanitize_name(target_name)
        full_name = f"{ts}_{safe}_full.jpg"
        full_path = cap_dir / full_name
        cv2.imwrite(str(full_path), full_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

        result = {"full": full_name}
        if zoom_frame is not None and zoom_frame.size > 0:
            zoom_name = f"{ts}_{safe}_zoom.jpg"
            zoom_path = cap_dir / zoom_name
            cv2.imwrite(str(zoom_path), zoom_frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
            result["zoom"] = zoom_name

        logger.info("Saved capture photo(s): %s", result)
        return result

    def ensure_video_recording(self, frame: np.ndarray, target_name: str) -> Optional[str]:
        now = time.monotonic()
        with self._lock:
            self._last_active_ts = now
            if self._recording:
                return self._rec_path.name if self._rec_path else None

            h, w = frame.shape[:2]
            # Ensure even dimensions for H.264
            w_even = w - (w % 2)
            h_even = h - (h % 2)
            self._rec_size = (w_even, h_even)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe = _sanitize_name(target_name)
            self._rec_target_name = safe
            self.capture_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.capture_dir / f"{ts}_{safe}_track.mp4"
            self._rec_path = out_path

            if self._ffmpeg_path:
                cmd = [
                    self._ffmpeg_path,
                    "-y",
                    "-f", "rawvideo",
                    "-vcodec", "rawvideo",
                    "-pix_fmt", "bgr24",
                    "-s", f"{w_even}x{h_even}",
                    "-r", "15",
                    "-i", "-",
                    "-an",
                    "-vcodec", "libx264",
                    "-preset", "ultrafast",
                    "-tune", "zerolatency",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(out_path),
                ]
                try:
                    self._rec_proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    self._recording = True
                except Exception as exc:
                    logger.warning("ffmpeg start failed, falling back to OpenCV VideoWriter: %s", exc)
                    self._rec_proc = None

            if not self._recording:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._rec_writer = cv2.VideoWriter(str(out_path), fourcc, 15.0, (w_even, h_even))
                self._recording = True

            # Flush pre-event buffer
            cutoff = now - self.pre_event_seconds
            for ts_f, buffered in self._ring:
                if ts_f >= cutoff:
                    self._write_video_frame(buffered)

            logger.info("Started tracking video recording: %s", out_path.name)
            return out_path.name

    def stop_recording(self) -> None:
        with self._lock:
            self._stop_video_locked()

    def _write_video_frame(self, frame: np.ndarray) -> None:
        w, h = self._rec_size
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h))
        if self._rec_proc and self._rec_proc.stdin:
            try:
                self._rec_proc.stdin.write(frame.tobytes())
            except Exception:
                self._stop_video_locked()
        elif self._rec_writer is not None:
            self._rec_writer.write(frame)

    def _stop_video_locked(self) -> None:
        if not self._recording:
            return
        self._recording = False
        if self._rec_proc:
            try:
                if self._rec_proc.stdin:
                    self._rec_proc.stdin.close()
                self._rec_proc.wait(timeout=4)
            except Exception:
                try:
                    self._rec_proc.kill()
                except Exception:
                    pass
            self._rec_proc = None
        if self._rec_writer is not None:
            try:
                self._rec_writer.release()
            except Exception:
                pass
            self._rec_writer = None
        if self._rec_path:
            logger.info("Finalized tracking video: %s", self._rec_path.name)
        self._rec_path = None

    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def list_captures(self, limit: int = 40) -> List[Dict]:
        if not self.capture_dir.exists():
            return []
        items: List[Dict] = []
        files = sorted(
            [p for p in self.capture_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".mp4")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in files[:limit]:
            stat = p.stat()
            if stat.st_size < 100:
                continue
            kind = "video" if p.suffix.lower() == ".mp4" else "photo"
            items.append(
                {
                    "filename": p.name,
                    "kind": kind,
                    "url": f"/api/captures/{p.name}",
                    "size_bytes": stat.st_size,
                    "mtime": stat.st_mtime,
                }
            )
        return items
