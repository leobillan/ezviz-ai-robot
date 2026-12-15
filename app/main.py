from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .camera import VideoEngine
from .config import AppConfig, load_config, save_config
from .discovery import discover_cameras
from .ptz import PTZController
from .yolo_tracker import YoloFollower

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

cfg = load_config()
ptz = PTZController()
yolo = YoloFollower(cfg, ptz)
engine = VideoEngine(cfg, ptz, yolo)

if cfg.source_mode == "rtsp" and cfg.camera_ip.strip():
    ptz.connect(cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)
if cfg.ezviz_cloud_email.strip() and cfg.ezviz_cloud_password and cfg.ezviz_device_serial.strip():
    ptz.connect_cloud(cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, cfg.ezviz_cloud_region, cfg.ezviz_device_serial)

app = FastAPI(title="EZVIZ API + YOLO Person Tracker")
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


class ConnectAutoReq(BaseModel):
    source_mode: str = "rtsp"
    ip: str = ""
    password: str = ""
    username: str = "admin"
    rtsp_port: int = 554
    onvif_port: int = 8000


class SelectTargetReq(BaseModel):
    norm_x: Optional[float] = None
    norm_y: Optional[float] = None
    track_id: Optional[int] = None


class TargetSettingsReq(BaseModel):
    target_name: Optional[str] = None
    auto_follow: Optional[bool] = None
    follow_speed: Optional[float] = None
    main_zoom: Optional[float] = None


class AlarmSettingsReq(BaseModel):
    roam_enabled: Optional[bool] = None
    cam_mic_enabled: Optional[bool] = None
    gemini_api_key: Optional[str] = None
    gemini_speak_mode: Optional[str] = None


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


@app.get("/api/discover")
async def api_discover() -> Dict[str, Any]:
    cams = await asyncio.to_thread(discover_cameras)
    return {"ok": True, "cameras": cams}


@app.post("/api/ezviz/login")
async def ezviz_login(req: EzvizLoginReq) -> Dict[str, Any]:
    """Logs into the real EZVIZ Cloud API (pyezvizapi), lists cameras, and connects PTZ."""
    global cfg
    cfg.ezviz_cloud_email = req.email.strip()
    cfg.ezviz_cloud_password = req.password
    cfg.ezviz_cloud_region = req.region.strip() or "apiieu.ezvizlife.com"

    def _login():
        from pyezvizapi import EzvizClient

        client = EzvizClient(cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, url=cfg.ezviz_cloud_region)
        client.login()
        cams = client.load_cameras()
        devices = []
        for serial, info in (cams or {}).items():
            devices.append(
                {
                    "serial": serial,
                    "name": info.get("name", serial),
                    "local_ip": info.get("local_ip", ""),
                    "status": info.get("status", 0),
                }
            )
        return devices

    try:
        devices = await asyncio.to_thread(_login)
        chosen_serial = req.serial.strip().upper() or (devices[0]["serial"] if devices else "")
        if chosen_serial:
            cfg.ezviz_device_serial = chosen_serial
            save_config(cfg)
            await asyncio.to_thread(
                ptz.connect_cloud, cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, cfg.ezviz_cloud_region, chosen_serial
            )
        return {"ok": True, "devices": devices, "connected_serial": chosen_serial}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "devices": []}


@app.post("/api/connect_auto")
async def api_connect_auto(req: ConnectAutoReq) -> Dict[str, Any]:
    global cfg
    cfg.source_mode = req.source_mode if req.source_mode in ("rtsp", "ezviz_cloud", "webcam", "simulator") else "rtsp"
    if req.ip.strip():
        cfg.camera_ip = req.ip.strip()
    if req.password:
        cfg.password = req.password
    cfg.username = req.username or "admin"
    cfg.rtsp_port = req.rtsp_port
    cfg.onvif_port = req.onvif_port
    save_config(cfg)
    engine.apply_config(cfg)
    if cfg.source_mode == "rtsp" and cfg.camera_ip:
        ok, _ = await asyncio.to_thread(ptz.connect, cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)
        msg = "ONVIF PTZ Connected" if ok else "RTSP Feed Selected"
        return {"ok": True, "ptz_message": msg, "ip": cfg.camera_ip}
    return {"ok": True, "ptz_message": f"Switched to {cfg.source_mode}", "ip": cfg.camera_ip}


@app.post("/api/target/select")
async def select_target(req: SelectTargetReq) -> Dict[str, Any]:
    if req.track_id is not None:
        return {"ok": yolo.select_track(req.track_id), "track_id": req.track_id}
    if req.norm_x is not None and req.norm_y is not None:
        tid = yolo.select_at(req.norm_x, req.norm_y)
        return {"ok": tid is not None, "track_id": tid}
    raise HTTPException(status_code=400, detail="Provide track_id or norm_x/norm_y")


@app.post("/api/target/settings")
async def target_settings(req: TargetSettingsReq) -> Dict[str, Any]:
    if req.target_name is not None:
        yolo.target_name = req.target_name.strip()[:24] or "TARGET"
    if req.auto_follow is not None:
        yolo.auto_follow = req.auto_follow
    if req.follow_speed is not None:
        yolo.follow_speed = max(0.2, min(1.0, float(req.follow_speed)))
    if req.main_zoom is not None:
        yolo.main_zoom = max(1.0, min(4.0, float(req.main_zoom)))
    return {"ok": True}


@app.post("/api/target/unlock")
async def unlock_target() -> Dict[str, Any]:
    yolo.unlock()
    return {"ok": True}


@app.post("/api/targets/upload")
async def upload_target(name: str = Form("TARGET"), file: UploadFile = File(...)) -> Dict[str, Any]:
    data = await file.read()
    ok, msg = await asyncio.to_thread(yolo.add_reference_photo, name, data)
    return {"ok": ok, "message": msg, "targets": yolo.list_references()}


@app.get("/api/targets")
async def list_targets() -> Dict[str, Any]:
    return {"targets": yolo.list_references()}


@app.delete("/api/targets/{name}")
async def delete_target(name: str) -> Dict[str, Any]:
    return {"ok": yolo.remove_reference(name), "targets": yolo.list_references()}


@app.get("/api/targets/thumb/{name}")
async def get_target_thumb(name: str) -> Response:
    jpg = yolo.get_reference_thumb(name)
    if not jpg:
        raise HTTPException(status_code=404, detail="Not found")
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/api/subjects/{track_id}/frame/{idx}")
async def get_subject_frame(track_id: int, idx: int) -> Response:
    jpg = yolo.get_subject_frame_bytes(track_id, idx)
    if not jpg:
        raise HTTPException(status_code=404, detail="Not found")
    return Response(content=jpg, media_type="image/jpeg")


@app.post("/api/alarm/settings")
async def alarm_settings(req: AlarmSettingsReq) -> Dict[str, Any]:
    global cfg
    if req.roam_enabled is not None:
        yolo.roam_enabled = req.roam_enabled
    if req.cam_mic_enabled is not None:
        yolo.cam_mic.enabled = req.cam_mic_enabled
    if req.gemini_api_key is not None:
        yolo.gemini_api_key = req.gemini_api_key.strip()
        cfg.gemini_api_key = yolo.gemini_api_key
        save_config(cfg)
    if req.gemini_speak_mode is not None:
        yolo.gemini_speak_mode = req.gemini_speak_mode
    return {"ok": True}


class RobotAskReq(BaseModel):
    text: str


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


@app.post("/api/ptz/nudge")
async def ptz_nudge(req: NudgeReq) -> Dict[str, Any]:
    ptz.nudge(req.pan, req.tilt, req.duration)
    return {"ok": True}


@app.post("/api/ptz/home")
async def ptz_home() -> Dict[str, Any]:
    ok, msg = ptz.go_home()
    return {"ok": ok, "message": msg}


async def _mjpeg_generator(zoom: bool = False):
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    while True:
        jpg = engine.get_zoom_jpeg() if zoom else engine.get_main_jpeg()
        if jpg:
            yield boundary + jpg + b"\r\n"
        await asyncio.sleep(0.04)


@app.get("/api/stream/main")
async def stream_main() -> StreamingResponse:
    return StreamingResponse(_mjpeg_generator(False), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/stream/zoom")
async def stream_zoom() -> StreamingResponse:
    return StreamingResponse(_mjpeg_generator(True), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/follow/latest.jpg")
async def follow_latest_photo() -> Response:
    jpg = yolo.latest_follow_jpg or engine.get_zoom_jpeg() or engine.get_main_jpeg()
    if not jpg:
        raise HTTPException(status_code=404, detail="No follow photo yet")
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/api/captures")
async def list_captures() -> Dict[str, Any]:
    return {"capture_dir": str(yolo.capture.out_dir), "items": yolo.capture.list_files()}


@app.get("/api/captures/{filename}")
async def get_capture(filename: str) -> FileResponse:
    p = (yolo.capture.out_dir / filename).resolve()
    if not str(p).startswith(str(yolo.capture.out_dir.resolve())) or not p.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(p)


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(engine.get_telemetry())
            await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@app.on_event("shutdown")
def on_shutdown() -> None:
    yolo.cam_mic.shutdown()
    yolo.capture.stop()
    engine.shutdown()
    ptz.shutdown()
