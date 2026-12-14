from __future__ import annotations

import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.local.json"


class AppConfig(BaseModel):
    # Camera Connection
    source_mode: Literal["rtsp", "ezviz_cloud", "webcam", "simulator"] = "simulator"
    camera_ip: str = ""
    rtsp_port: int = 554
    rtsp_path: str = "/h264_stream"
    onvif_port: int = 8000
    username: str = "admin"
    password: str = ""
    webcam_index: int = 0

    # EZVIZ Cloud PTZ (for 100km cloud control)
    ezviz_cloud_email: str = ""
    ezviz_cloud_password: str = ""
    ezviz_cloud_region: str = "apiieu.ezvizlife.com"
    ezviz_device_serial: str = ""

    # Fluid AI Brain (<1s)
    ai_provider: Literal["ollama", "gemini"] = "ollama"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:latest"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash-lite"

    # Camera Audio
    camera_mic_enabled: bool = False
    camera_speaker_enabled: bool = False

    def rtsp_url(self) -> str:
        path = self.rtsp_path if self.rtsp_path.startswith("/") else f"/{self.rtsp_path}"
        if self.password:
            return f"rtsp://{self.username}:{self.password}@{self.camera_ip}:{self.rtsp_port}{path}"
        return f"rtsp://{self.username}@{self.camera_ip}:{self.rtsp_port}{path}"


def load_config() -> AppConfig:
    if CONFIG_PATH.exists():
        try:
            return AppConfig(**json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    return AppConfig()


def save_config(cfg: AppConfig) -> AppConfig:
    CONFIG_PATH.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    return cfg
