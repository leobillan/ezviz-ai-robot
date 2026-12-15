from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .camera import VideoEngine
from .config import AppConfig, load_config, save_config
from .ptz import PTZController
from .yolo_tracker import YoloFollower

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

cfg = load_config()
ptz = PTZController()
yolo = YoloFollower(cfg, ptz)
engine = VideoEngine(cfg, ptz, yolo)

if cfg.ezviz_cloud_email.strip() and cfg.ezviz_cloud_password and cfg.ezviz_device_serial.strip():
    ptz.connect_cloud(cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, cfg.ezviz_cloud_region, cfg.ezviz_device_serial)

app = FastAPI(title="EMO // Playful EZVIZ AI Robot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class EzvizLoginReq(BaseModel):
    email: str
    password: str
    region: str = "apiieu.ezvizlife.com"
    serial: str = ""


class RobotSettingsReq(BaseModel):
    roam_enabled: Optional[bool] = None
    follow_enabled: Optional[bool] = None
    cam_mic_enabled: Optional[bool] = None
    gemini_api_key: Optional[str] = None


class RobotAskReq(BaseModel):
    text: str


class NudgeReq(BaseModel):
    pan: float = 0.0
    tilt: float = 0.0
    duration: float = 0.25


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
async def get_config() -> Dict[str, Any]:
    return {
        "has_gemini_key": bool((cfg.gemini_api_key or "").strip()),
        "ezviz_cloud_email": cfg.ezviz_cloud_email,
        "ezviz_device_serial": cfg.ezviz_device_serial,
        "roam_enabled": yolo.roam_enabled,
        "follow_enabled": yolo.follow_enabled,
        "cam_mic_enabled": yolo.cam_mic.enabled,
    }


@app.post("/api/ezviz/login")
async def ezviz_login(req: EzvizLoginReq) -> Dict[str, Any]:
    global cfg
    cfg.ezviz_cloud_email = req.email.strip()
    cfg.ezviz_cloud_password = req.password
    cfg.ezviz_cloud_region = req.region.strip() or "apiieu.ezvizlife.com"

    def _login():
        from pyezvizapi import EzvizClient

        client = EzvizClient(cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, url=cfg.ezviz_cloud_region)
        client.login()
        cams = client.load_cameras()
        return [
            {"serial": s, "name": info.get("name", s)}
            for s, info in (cams or {}).items()
        ]

    try:
        devices = await asyncio.to_thread(_login)
        chosen = req.serial.strip().upper() or (devices[0]["serial"] if devices else "")
        if chosen:
            cfg.ezviz_device_serial = chosen
            cfg.source_mode = "ezviz_cloud"
            save_config(cfg)
            await asyncio.to_thread(
                ptz.connect_cloud, cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, cfg.ezviz_cloud_region, chosen
            )
            engine.apply_config(cfg)
        return {"ok": True, "devices": devices, "connected_serial": chosen}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "devices": []}


@app.post("/api/alarm/settings")
async def robot_settings(req: RobotSettingsReq) -> Dict[str, Any]:
    global cfg
    if req.roam_enabled is not None:
        yolo.roam_enabled = req.roam_enabled
    if req.follow_enabled is not None:
        yolo.follow_enabled = req.follow_enabled
    if req.cam_mic_enabled is not None:
        yolo.cam_mic.enabled = req.cam_mic_enabled
    if req.gemini_api_key is not None and req.gemini_api_key.strip():
        yolo.gemini_api_key = req.gemini_api_key.strip()
        cfg.gemini_api_key = yolo.gemini_api_key
        save_config(cfg)
    return {"ok": True, "has_gemini_key": bool((cfg.gemini_api_key or "").strip())}


@app.post("/api/robot/ask")
async def robot_ask(req: RobotAskReq) -> Dict[str, Any]:
    reply = await asyncio.to_thread(yolo.ask_robot_text, req.text)
    return {"ok": True, "reply": reply}


@app.post("/api/robot/greet")
async def robot_greet() -> Dict[str, Any]:
    from .cam_speaker import speak_on_ezviz_camera

    ptz.perform_gesture("wave")
    if ptz._cloud_client and ptz._cloud_serial:
        await asyncio.to_thread(speak_on_ezviz_camera, ptz._cloud_client, ptz._cloud_serial, "Hello! Nice to see you!")
    return {"ok": True}


@app.post("/api/robot/search")
async def robot_search() -> Dict[str, Any]:
    reply = await asyncio.to_thread(yolo.start_search_for_me)
    if ptz._cloud_client and ptz._cloud_serial:
        from .cam_speaker import speak_on_ezviz_camera
        asyncio.create_task(asyncio.to_thread(speak_on_ezviz_camera, ptz._cloud_client, ptz._cloud_serial, reply))
    return {"ok": True, "reply": reply}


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
            await ws.send_json(engine.get_telemetry())
            await asyncio.sleep(0.15)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@app.on_event("shutdown")
def on_shutdown() -> None:
    yolo.cam_mic.shutdown()
    yolo.mac_mic.shutdown()
    engine.shutdown()
    ptz.shutdown()
