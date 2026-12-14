from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Literal
from pydantic import BaseModel, Field

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.local.json"
DEFAULT_CAPTURE_DIR = str(Path.home() / "Downloads" / "EZVIZ_Captures")


class AppConfig(BaseModel):
    # Connection
    source_mode: Literal["rtsp", "webcam", "simulator"] = "simulator"
    camera_ip: str = ""
    rtsp_port: int = 554
    rtsp_path: str = "/h264_stream"
    onvif_port: int = 8000
    username: str = "admin"
    password: str = ""  # 6-char EZVIZ verification code
    webcam_index: int = 0

    # Target & YOLO
    target_name: str = "TARGET-01"
    auto_lock: bool = True
    yolo_model: str = "yolov8n.pt"
    yolo_conf: float = 0.40

    # High-Speed Pursuit & Digital Zoom
    aggressive_mode: bool = True
    ptz_enabled: bool = True
    ptz_gain: float = 1.75
    ptz_max_speed: float = 1.0
    ptz_deadzone: float = 0.04
    ptz_invert_pan: bool = False
    ptz_invert_tilt: bool = False
    digital_zoom: float = 2.4

    # AI Lost-Target Recovery
    recovery_enabled: bool = True
    predictive_seconds: float = 2.5
    search_seconds: float = 6.5
    reid_threshold: float = 0.45

    # Window Watch Zone (normalized 0..1)
    watch_zone_enabled: bool = False
    watch_zone: List[float] = Field(default_factory=lambda: [0.12, 0.08, 0.88, 0.92])

    # Local Mac Captures
    capture_dir: str = DEFAULT_CAPTURE_DIR
    auto_capture_photo: bool = True
    auto_capture_video: bool = True
    pre_event_seconds: float = 3.0
    post_event_seconds: float = 4.0

    # AI Robot Companion (Gemini)
    robot_enabled: bool = True
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    robot_mac_speaker: bool = False
    camera_mic_enabled: bool = False
    camera_speaker_enabled: bool = False

    # EZVIZ Cloud PTZ (works 100km away without port forwarding)
    ezviz_cloud_email: str = ""
    ezviz_cloud_password: str = ""
    ezviz_cloud_region: str = "apiieu.ezvizlife.com"
    ezviz_device_serial: str = ""

    def rtsp_url(self) -> str:
        path = self.rtsp_path if self.rtsp_path.startswith("/") else f"/{self.rtsp_path}"
        if self.password:
            return f"rtsp://{self.username}:{self.password}@{self.camera_ip}:{self.rtsp_port}{path}"
        return f"rtsp://{self.username}@{self.camera_ip}:{self.rtsp_port}{path}"

    def ensure_capture_dir(self) -> Path:
        p = Path(os.path.expanduser(self.capture_dir))
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config() -> AppConfig:
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            cfg = AppConfig(**data)
            cfg.ensure_capture_dir()
            return cfg
        except Exception:
            pass
    cfg = AppConfig()
    cfg.ensure_capture_dir()
    return cfg


def save_config(cfg: AppConfig) -> AppConfig:
    cfg.ensure_capture_dir()
    CONFIG_PATH.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    return cfg
