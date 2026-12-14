from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .camera import VideoEngine
from .camera_audio import CameraMicListener
from .config import AppConfig, load_config, save_config
from .discovery import discover_cameras
from .ptz import PTZController
from .robot import RobotCompanion

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

cfg = load_config()
ptz = PTZController()
engine = VideoEngine(cfg, ptz)
robot = RobotCompanion(ptz)


def _handle_camera_speech(wav_bytes: bytes) -> None:
    robot.talk_audio(wav_bytes, engine.get_latest_frame(), cfg)


cam_mic = CameraMicListener(_handle_camera_speech)
cam_mic.apply_config(cfg)

if cfg.source_mode == "rtsp" and cfg.camera_ip.strip():
    ptz.connect(cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)
if cfg.ezviz_cloud_email.strip() and cfg.ezviz_cloud_password and cfg.ezviz_device_serial.strip():
    ptz.connect_cloud(cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, cfg.ezviz_cloud_region, cfg.ezviz_device_serial)

app = FastAPI(title="EZVIZ AI Robot Companion")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ConnectAutoReq(BaseModel):
    ip: str
    password: str = ""
    username: str = "admin"
    rtsp_port: int = 554
    onvif_port: int = 8000


class RobotTalkReq(BaseModel):
    text: str


class NudgeReq(BaseModel):
    pan: float = 0.0
    tilt: float = 0.0
    duration: float = 0.25


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
async def get_config() -> AppConfig:
    return cfg


@app.post("/api/config")
async def update_config(new_cfg: AppConfig) -> Dict[str, Any]:
    global cfg
    old_source = (cfg.source_mode, cfg.camera_ip, cfg.rtsp_port, cfg.rtsp_path, cfg.username, cfg.password, cfg.webcam_index)
    old_onvif = (cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)

    cfg = save_config(new_cfg)
    cam_mic.apply_config(cfg)

    new_source = (cfg.source_mode, cfg.camera_ip, cfg.rtsp_port, cfg.rtsp_path, cfg.username, cfg.password, cfg.webcam_index)
    new_onvif = (cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)

    if new_source != old_source:
        engine.apply_config(cfg)

    ptz_msg = "unchanged"
    if cfg.source_mode == "rtsp" and new_onvif != old_onvif:
        _, ptz_msg = ptz.connect(cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)
    elif cfg.source_mode != "rtsp":
        ptz.disconnect()
        ptz_msg = "simulator/webcam"

    if cfg.ezviz_cloud_email.strip() and cfg.ezviz_cloud_password and cfg.ezviz_device_serial.strip():
        _, cloud_msg = ptz.connect_cloud(
            cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, cfg.ezviz_cloud_region, cfg.ezviz_device_serial
        )
        ptz_msg = f"{ptz_msg} | {cloud_msg}"

    return {"ok": True, "config": cfg.model_dump(), "ptz_status": ptz_msg}


@app.get("/api/discover")
async def api_discover() -> Dict[str, Any]:
    cams = await asyncio.to_thread(discover_cameras)
    return {"ok": True, "cameras": cams}


@app.post("/api/connect_auto")
async def api_connect_auto(req: ConnectAutoReq) -> Dict[str, Any]:
    global cfg
    cfg.source_mode = "rtsp"
    cfg.camera_ip = req.ip.strip()
    cfg.password = req.password
    cfg.username = req.username or "admin"
    cfg.rtsp_port = req.rtsp_port
    cfg.onvif_port = req.onvif_port
    cfg.camera_speaker_enabled = True
    save_config(cfg)
    engine.apply_config(cfg)
    cam_mic.apply_config(cfg)
    ok, ptz_msg = await asyncio.to_thread(ptz.connect, cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)
    return {"ok": ok, "ptz_message": ptz_msg, "ip": cfg.camera_ip}


@app.post("/api/robot/talk")
async def robot_talk(req: RobotTalkReq) -> Dict[str, Any]:
    raw = engine.get_latest_frame()
    return await asyncio.to_thread(robot.talk, req.text, raw, cfg)


@app.post("/api/robot/reset")
async def robot_reset() -> Dict[str, Any]:
    robot.clear_history()
    return {"ok": True}


@app.post("/api/robot/gesture/{name}")
async def robot_gesture(name: str) -> Dict[str, Any]:
    ptz.perform_gesture(name)
    return {"ok": True, "gesture": name}


@app.get("/api/robot/tts")
async def robot_tts(text: str = "Hello!") -> Response:
    mp3 = await asyncio.to_thread(robot.synthesize_mp3, text)
    return Response(content=mp3, media_type="audio/mpeg")


@app.post("/api/ptz/nudge")
async def ptz_nudge(req: NudgeReq) -> Dict[str, Any]:
    ptz.nudge(req.pan, req.tilt, req.duration)
    return {"ok": True}


@app.post("/api/ptz/home")
async def ptz_home() -> Dict[str, Any]:
    ok, msg = ptz.go_home()
    return {"ok": ok, "message": msg}


async def _mjpeg_generator():
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    while True:
        jpg = engine.get_main_jpeg()
        if jpg:
            yield boundary + jpg + b"\r\n"
        await asyncio.sleep(0.04)


@app.get("/api/stream/main")
async def stream_main() -> StreamingResponse:
    return StreamingResponse(_mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            data = engine.get_telemetry()
            data["last_heard"] = robot.last_heard
            data["last_reply"] = robot.last_reply
            await ws.send_json(data)
            await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@app.on_event("shutdown")
def on_shutdown() -> None:
    cam_mic.shutdown()
    engine.shutdown()
    ptz.shutdown()
