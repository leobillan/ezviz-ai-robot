from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

from .config import AppConfig
from .ptz import PTZController

logger = logging.getLogger("ezviz.camera")

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")


class VideoEngine:
    """Lightweight live camera stream (EZVIZ RTSP, Webcam, or Robot Simulator)."""

    def __init__(self, cfg: AppConfig, ptz: PTZController) -> None:
        self.cfg = cfg
        self.ptz = ptz
        self._lock = threading.Lock()
        self._source_status: str = "Initializing..."
        self._main_jpg: Optional[bytes] = None
        self._latest_raw: Optional[np.ndarray] = None
        self._fps: float = 0.0
        self._last_ts: float = time.monotonic()

        self._restart_flag = threading.Event()
        self._stop_flag = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def apply_config(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._restart_flag.set()

    def get_main_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._main_jpg

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._latest_raw.copy() if self._latest_raw is not None else None

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "fps": round(self._fps, 1),
                "source_mode": self.cfg.source_mode,
                "source_status": self._source_status,
                "ptz_connected": self.ptz.connected or self.ptz.cloud_connected,
                "ptz_pos": {"pan": round(self.ptz.est_pan, 2), "tilt": round(self.ptz.est_tilt, 2)},
                "ai_provider": self.cfg.ai_provider,
            }

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if self.cfg.source_mode == "simulator":
            self._source_status = "Robot Camera Simulator"
            return None

        if self.cfg.source_mode == "webcam":
            cap = cv2.VideoCapture(self.cfg.webcam_index)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
                self._source_status = f"Webcam #{self.cfg.webcam_index}"
                return cap
            self._source_status = f"Webcam #{self.cfg.webcam_index} unavailable"
            return None

        if not self.cfg.camera_ip.strip():
            self._source_status = "No EZVIZ IP configured"
            return None

        paths = [self.cfg.rtsp_path]
        for fallback in ("/h264_stream", "/ch1/main/av_stream", "/Streaming/Channels/101"):
            if fallback not in paths:
                paths.append(fallback)

        for p in paths:
            self.cfg.rtsp_path = p
            cap = cv2.VideoCapture(self.cfg.rtsp_url(), cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    self._source_status = f"EZVIZ RTSP ({self.cfg.camera_ip}{p})"
                    return cap
            cap.release()

        self._source_status = f"RTSP failed ({self.cfg.camera_ip}:{self.cfg.rtsp_port})"
        return None

    def _generate_sim_frame(self, t: float) -> np.ndarray:
        w, h = 640, 360
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (18, 24, 34)
        cam_x = self.ptz.est_pan * 180.0
        cam_y = -self.ptz.est_tilt * 110.0

        cx = int(w // 2 - cam_x)
        cy = int(h // 2 - cam_y)
        cv2.rectangle(frame, (cx - 180, cy - 110), (cx + 180, cy + 110), (38, 52, 74), 4)
        # Friendly person silhouette in view
        px = int(cx + math.sin(t * 0.8) * 30)
        py = int(cy + 10)
        cv2.circle(frame, (px, py - 45), 18, (200, 180, 165), -1)
        cv2.rectangle(frame, (px - 22, py - 24), (px + 22, py + 45), (50, 110, 200), -1)
        cv2.putText(frame, f"PTZ ({self.ptz.est_pan:+.2f}, {self.ptz.est_tilt:+.2f})", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 2)
        return frame

    def _run_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        last_open = 0.0
        self._restart_flag.set()

        while not self._stop_flag.is_set():
            if self._restart_flag.is_set():
                self._restart_flag.clear()
                if cap is not None:
                    cap.release()
                    cap = None
                cap = self._open_capture()
                last_open = time.monotonic()

            frame: Optional[np.ndarray] = None
            if self.cfg.source_mode == "simulator":
                frame = self._generate_sim_frame(time.monotonic())
                time.sleep(0.04)
            else:
                if cap is None or not cap.isOpened():
                    if time.monotonic() - last_open >= 3.0:
                        cap = self._open_capture()
                        last_open = time.monotonic()
                    if cap is None:
                        frame = self._placeholder(self._source_status)
                        time.sleep(0.2)
                else:
                    ok, grabbed = cap.read()
                    if not ok or grabbed is None:
                        self._source_status = "Stream lost, reconnecting..."
                        cap.release()
                        cap = None
                        frame = self._placeholder(self._source_status)
                        time.sleep(0.2)
                    else:
                        frame = grabbed

            if frame is None:
                continue

            now = time.monotonic()
            dt = max(0.001, now - self._last_ts)
            self._last_ts = now
            self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)

            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self._lock:
                self._latest_raw = frame
                if ok:
                    self._main_jpg = buf.tobytes()

        if cap is not None:
            cap.release()

    def _placeholder(self, msg: str) -> np.ndarray:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (14, 18, 26)
        cv2.putText(img, msg, (28, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (56, 189, 248), 2)
        return img

    def shutdown(self) -> None:
        self._stop_flag.set()
