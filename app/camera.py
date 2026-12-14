from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from .config import AppConfig
from .ptz import PTZController
from .tracker import HunterTracker

logger = logging.getLogger("ezviz.camera")

# Low-latency RTSP flags for OpenCV FFmpeg backend
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")


class VideoEngine:
    """Background capture + YOLO tracking + MJPEG encoding loop."""

    def __init__(self, cfg: AppConfig, ptz: PTZController, tracker: HunterTracker) -> None:
        self.cfg = cfg
        self.ptz = ptz
        self.tracker = tracker

        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._source_status: str = "Initializing..."
        self._main_jpg: Optional[bytes] = None
        self._zoom_jpg: Optional[bytes] = None
        self._latest_raw: Optional[np.ndarray] = None
        self._latest_zoom: Optional[np.ndarray] = None
        self._telemetry: Dict[str, Any] = {"mode": "IDLE", "fps": 0.0, "detections": []}

        self._restart_flag = threading.Event()
        self._stop_flag = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def apply_config(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.tracker.update_config(cfg)
        self._restart_flag.set()

    def get_main_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._main_jpg

    def get_zoom_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._zoom_jpg

    def get_latest_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        with self._lock:
            raw = self._latest_raw.copy() if self._latest_raw is not None else None
            zm = self._latest_zoom.copy() if self._latest_zoom is not None else None
            return raw, zm

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            data = dict(self._telemetry)
            data["source_mode"] = self.cfg.source_mode
            data["source_status"] = self._source_status
            return data

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if self.cfg.source_mode == "simulator":
            self._source_status = "Simulator (Window View)"
            return None

        if self.cfg.source_mode == "webcam":
            cap = cv2.VideoCapture(self.cfg.webcam_index)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                self._source_status = f"Mac Webcam #{self.cfg.webcam_index}"
                return cap
            self._source_status = f"Webcam #{self.cfg.webcam_index} unavailable"
            return None

        # RTSP mode (EZVIZ C6 / H6c)
        if not self.cfg.camera_ip.strip():
            self._source_status = "No EZVIZ IP configured"
            return None

        paths = [self.cfg.rtsp_path]
        for fallback in ("/h264_stream", "/ch1/main/av_stream", "/Streaming/Channels/101"):
            if fallback not in paths:
                paths.append(fallback)

        for p in paths:
            self.cfg.rtsp_path = p
            url = self.cfg.rtsp_url()
            logger.info("Connecting RTSP: %s", url.replace(self.cfg.password, "***") if self.cfg.password else url)
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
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
        """Generates a window-view scene with a walking person that responds to PTZ pan/tilt."""
        w, h = 960, 540
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # Pan/tilt offset from virtual PTZ camera
        cam_x = self.ptz.est_pan * 360.0
        cam_y = -self.ptz.est_tilt * 180.0

        # Sky & outdoor backdrop
        frame[:] = (52, 46, 40)
        horizon_y = int(260 - cam_y * 0.4)
        cv2.rectangle(frame, (0, 0), (w, max(0, horizon_y)), (92, 74, 58), -1)
        cv2.rectangle(frame, (0, max(0, horizon_y)), (w, h), (38, 44, 36), -1)

        # Window frame in world coordinates
        win_cx = int(w // 2 - cam_x)
        win_cy = int(h // 2 - cam_y * 0.5)
        cv2.rectangle(frame, (win_cx - 320, win_cy - 190), (win_cx + 320, win_cy + 190), (26, 26, 30), 14)
        cv2.line(frame, (win_cx, win_cy - 190), (win_cx, win_cy + 190), (26, 26, 30), 8)

        # Moving person in world space (occasionally dashes out of frame to trigger AI recovery)
        world_x = math.sin(t * 0.75) * 340.0 + math.sin(t * 1.9) * 90.0
        world_y = 20.0 + math.sin(t * 1.1) * 25.0
        px = int(w // 2 + world_x - cam_x)
        py = int(h // 2 + world_y - cam_y * 0.5)

        if -80 < px < w + 80:
            # Draw realistic-proportioned person silhouette so YOLOv8n detects 'person' reliably
            cv2.circle(frame, (px, py - 78), 18, (205, 185, 170), -1)  # head
            cv2.rectangle(frame, (px - 22, py - 58), (px + 22, py + 18), (40, 95, 185), -1)  # jacket/torso
            # Legs (walking stride)
            stride = int(math.sin(t * 6.0) * 14)
            cv2.line(frame, (px - 10, py + 18), (px - 12 - stride, py + 92), (35, 35, 55), 14)
            cv2.line(frame, (px + 10, py + 18), (px + 12 + stride, py + 92), (35, 35, 55), 14)
            # Arms
            cv2.line(frame, (px - 22, py - 48), (px - 32 + stride // 2, py + 4), (40, 95, 185), 10)
            cv2.line(frame, (px + 22, py - 48), (px + 32 - stride // 2, py + 4), (40, 95, 185), 10)

        cv2.putText(
            frame,
            "SIMULATOR MODE (Enter EZVIZ IP in Settings to switch to live camera)",
            (14, h - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (160, 175, 190),
            1,
            cv2.LINE_AA,
        )
        return frame

    def _run_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        last_open_attempt = 0.0
        self._restart_flag.set()

        while not self._stop_flag.is_set():
            if self._restart_flag.is_set():
                self._restart_flag.clear()
                if cap is not None:
                    cap.release()
                    cap = None
                cap = self._open_capture()
                last_open_attempt = time.monotonic()

            frame: Optional[np.ndarray] = None
            if self.cfg.source_mode == "simulator":
                frame = self._generate_sim_frame(time.monotonic())
                time.sleep(0.03)
            else:
                if cap is None or not cap.isOpened():
                    if time.monotonic() - last_open_attempt >= 3.0:
                        cap = self._open_capture()
                        last_open_attempt = time.monotonic()
                    if cap is None:
                        frame = self._placeholder_frame(self._source_status)
                        time.sleep(0.15)
                else:
                    ok, grabbed = cap.read()
                    if not ok or grabbed is None:
                        self._source_status = "Stream lost, reconnecting..."
                        cap.release()
                        cap = None
                        frame = self._placeholder_frame(self._source_status)
                        time.sleep(0.2)
                    else:
                        frame = grabbed

            if frame is None:
                continue

            main_hud, zoom_frame, telemetry = self.tracker.process_frame(frame)

            ok1, buf1 = cv2.imencode(".jpg", main_hud, [cv2.IMWRITE_JPEG_QUALITY, 82])
            ok2, buf2 = cv2.imencode(".jpg", zoom_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

            with self._lock:
                self._latest_raw = frame
                self._latest_zoom = zoom_frame
                if ok1:
                    self._main_jpg = buf1.tobytes()
                if ok2:
                    self._zoom_jpg = buf2.tobytes()
                self._telemetry = telemetry

        if cap is not None:
            cap.release()

    def _placeholder_frame(self, message: str) -> np.ndarray:
        img = np.zeros((540, 960, 3), dtype=np.uint8)
        img[:] = (16, 20, 26)
        cv2.putText(img, message, (48, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 180, 255), 2, cv2.LINE_AA)
        cv2.putText(
            img,
            "Check EZVIZ IP, Verification Code, and LAN Live View in EZVIZ App",
            (48, 305),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (150, 165, 180),
            1,
            cv2.LINE_AA,
        )
        return img

    def shutdown(self) -> None:
        self._stop_flag.set()
