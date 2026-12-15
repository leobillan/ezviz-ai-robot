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
from .yolo_tracker import YoloFollower

logger = logging.getLogger("ezviz.camera")

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")


class VideoEngine:
    """Live camera stream + YOLOv8 person detection & EZVIZ PTZ following."""

    def __init__(self, cfg: AppConfig, ptz: PTZController, yolo: YoloFollower) -> None:
        self.cfg = cfg
        self.ptz = ptz
        self.yolo = yolo
        self._lock = threading.Lock()
        self._source_status: str = "Initializing..."
        self._main_jpg: Optional[bytes] = None
        self._zoom_jpg: Optional[bytes] = None
        self._last_ts: float = time.monotonic()
        self._fps: float = 0.0
        self._telemetry: Dict[str, Any] = {"mode": "IDLE", "fps": 0.0, "detections": []}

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

    def get_zoom_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._zoom_jpg

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            data = dict(self._telemetry)
            data["source_mode"] = self.cfg.source_mode
            data["source_status"] = self._source_status
            data["ptz_connected"] = self.ptz.connected or self.ptz.cloud_connected
            data["ezviz_cloud_connected"] = self.ptz.cloud_connected
            data["ptz_pos"] = {"pan": round(self.ptz.est_pan, 2), "tilt": round(self.ptz.est_tilt, 2)}
            return data

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if self.cfg.source_mode == "simulator":
            self._source_status = "Simulator (Demo)"
            return None

        if self.cfg.source_mode == "webcam":
            cap = cv2.VideoCapture(self.cfg.webcam_index)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
                self._source_status = f"Mac Webcam #{self.cfg.webcam_index}"
                return cap
            self._source_status = f"Webcam #{self.cfg.webcam_index} unavailable"
            return None

        if not self.cfg.camera_ip.strip():
            self._source_status = "No Camera IP configured"
            return None

        paths = [self.cfg.rtsp_path]
        for fallback in (
            "/h264/ch1/main/av_stream",
            "/h264/ch1/sub/av_stream",
            "/ch1/main/av_stream",
            "/h264_stream",
            "/ch1/main",
            "/h264",
            "/Streaming/Channels/101",
        ):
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

        self._source_status = f"RTSP 404/Blocked ({self.cfg.camera_ip}:{self.cfg.rtsp_port})"
        return None

    def _generate_sim_frame(self, t: float) -> np.ndarray:
        w, h = 640, 360
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (22, 28, 38)
        cam_x = self.ptz.est_pan * 180.0
        cam_y = -self.ptz.est_tilt * 110.0

        world_x = math.sin(t * 0.7) * 200.0
        px = int(w // 2 + world_x - cam_x)
        py = int(h // 2 + 10 - cam_y * 0.5)
        cv2.circle(frame, (px, py - 48), 18, (200, 180, 165), -1)
        cv2.rectangle(frame, (px - 22, py - 28), (px + 22, py + 48), (45, 105, 195), -1)
        stride = int(math.sin(t * 5.0) * 10)
        cv2.line(frame, (px - 10, py + 48), (px - 12 - stride, py + 105), (35, 35, 55), 12)
        cv2.line(frame, (px + 10, py + 48), (px + 12 + stride, py + 105), (35, 35, 55), 12)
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
                time.sleep(0.03)
            elif self.cfg.source_mode == "ezviz_cloud":
                self._run_ezviz_live_stream()
                continue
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

            hud, zm, tel = self.yolo.process_frame(frame)
            ok, buf = cv2.imencode(".jpg", hud, [cv2.IMWRITE_JPEG_QUALITY, 88])
            ok_z, buf_z = cv2.imencode(".jpg", zm, [cv2.IMWRITE_JPEG_QUALITY, 88])
            with self._lock:
                if ok:
                    self._main_jpg = buf.tobytes()
                if ok_z:
                    self._zoom_jpg = buf_z.tobytes()
                self._telemetry = tel

        if cap is not None:
            cap.release()

    def _run_ezviz_live_stream(self) -> None:
        """Streams 24-30 FPS live H.264/HEVC video via pyezvizapi open_stream + ffmpeg."""
        import shutil
        import subprocess
        from pyezvizapi.streaming.media.rtp import RtpVideoDepacketizer, detect_rtp_video_codec, parse_rtp_packet

        client = self.ptz._cloud_client
        serial = self.ptz._cloud_serial
        ffmpeg_bin = shutil.which("ffmpeg")
        if not client or not serial or not ffmpeg_bin:
            self._source_status = "Login to EZVIZ API first"
            hud, zm, tel = self.yolo.process_frame(self._placeholder(self._source_status))
            ok, buf = cv2.imencode(".jpg", hud)
            ok_z, buf_z = cv2.imencode(".jpg", zm)
            with self._lock:
                if ok:
                    self._main_jpg = buf.tobytes()
                if ok_z:
                    self._zoom_jpg = buf_z.tobytes()
                self._telemetry = tel
            time.sleep(0.5)
            return

        w_out, h_out = 1920, 1080
        frame_bytes = w_out * h_out * 3
        self._source_status = f"EZVIZ Live Stream ({serial})"
        logger.info("Starting EZVIZ live stream for %s", serial)

        try:
            with client.open_stream(serial) as stream:
                dep = None
                proc = None
                latest_lock = threading.Lock()
                latest_box: Dict[str, Optional[np.ndarray]] = {"frame": None}
                stream_alive = threading.Event()
                stream_alive.set()

                def _reader(p: subprocess.Popen) -> None:
                    while stream_alive.is_set() and not self._stop_flag.is_set() and not self._restart_flag.is_set():
                        raw = p.stdout.read(frame_bytes)
                        if len(raw) != frame_bytes:
                            break
                        frm = np.frombuffer(raw, dtype=np.uint8).reshape((h_out, w_out, 3)).copy()
                        with latest_lock:
                            latest_box["frame"] = frm
                    stream_alive.clear()

                def _yolo_worker() -> None:
                    while stream_alive.is_set() and not self._stop_flag.is_set() and not self._restart_flag.is_set():
                        with latest_lock:
                            frm = latest_box["frame"]
                            latest_box["frame"] = None
                        if frm is None:
                            time.sleep(0.01)
                            continue
                        now = time.monotonic()
                        dt = max(0.001, now - self._last_ts)
                        self._last_ts = now
                        self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)
                        hud, zm, tel = self.yolo.process_frame(frm)
                        ok, buf = cv2.imencode(".jpg", hud, [cv2.IMWRITE_JPEG_QUALITY, 86])
                        ok_z, buf_z = cv2.imencode(".jpg", zm, [cv2.IMWRITE_JPEG_QUALITY, 86])
                        with self._lock:
                            if ok:
                                self._main_jpg = buf.tobytes()
                            if ok_z:
                                self._zoom_jpg = buf_z.tobytes()
                            self._telemetry = tel

                reader_thread = None
                for pkt in stream.iter_media_packets():
                    if self._stop_flag.is_set() or self._restart_flag.is_set() or self.cfg.source_mode != "ezviz_cloud":
                        break
                    r = parse_rtp_packet(pkt.body)
                    if not r:
                        continue
                    if r.payload_type != 96:
                        self.yolo.cam_mic.push_rtp_packet(r)
                        continue
                    if dep is None:
                        codec = detect_rtp_video_codec([r]) or "h264"
                        dep = RtpVideoDepacketizer(codec)
                        proc = subprocess.Popen(
                            [
                                ffmpeg_bin, "-fflags", "nobuffer", "-flags", "low_delay",
                                "-f", str(codec), "-i", "pipe:0",
                                "-vf", f"scale={w_out}:{h_out}",
                                "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
                            ],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        )
                        reader_thread = threading.Thread(target=_reader, args=(proc,), daemon=True)
                        reader_thread.start()
                        threading.Thread(target=_yolo_worker, daemon=True).start()
                    for nal in dep.push(r):
                        if proc and proc.stdin:
                            proc.stdin.write(b"\x00\x00\x00\x01" + nal)
                            proc.stdin.flush()

                stream_alive.clear()
                if proc:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        except Exception as exc:
            self._source_status = f"EZVIZ stream error: {str(exc)[:60]}"
            logger.warning("EZVIZ live stream error: %s", exc)
            time.sleep(1.5)

    def _grab_ezviz_cloud_frame(self) -> Optional[np.ndarray]:
        client = self.ptz._cloud_client
        serial = self.ptz._cloud_serial
        if not client or not serial:
            self._source_status = "Login to EZVIZ API first for Cloud Feed"
            return None
        try:
            import urllib.request
            res = client.capture_picture(serial, 1)
            url = None
            if isinstance(res, dict):
                url = (
                    (res.get("captureInfo") or {}).get("picUrl")
                    or res.get("picUrl")
                    or (res.get("data") or {}).get("picUrl")
                )
            if not url:
                self._source_status = f"Cloud snapshot returned no URL ({serial})"
                return None
            raw_bytes = urllib.request.urlopen(url, timeout=5).read()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                self._source_status = f"EZVIZ Cloud Feed ({serial})"
                return img
        except Exception as exc:
            self._source_status = f"Cloud Feed error: {str(exc)[:60]}"
        return None

    def _placeholder(self, msg: str) -> np.ndarray:
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        img[:] = (14, 18, 26)
        cv2.putText(img, msg, (28, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 2)
        cv2.putText(img, "Switch to Mac Webcam or enable RTSP in EZVIZ app", (28, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 165, 180), 1)
        return img

    def shutdown(self) -> None:
        self._stop_flag.set()
