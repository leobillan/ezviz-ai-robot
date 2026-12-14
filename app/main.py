from __future__ import annotations

import asyncio
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .camera import VideoEngine
from .camera_audio import CameraMicListener
from .config import AppConfig, load_config, save_config
from .ptz import PTZController
from .recorder import MediaRecorder
from .robot import RobotCompanion
from .tracker import HunterTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("ezviz.main")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

cfg = load_config()
ptz = PTZController()
recorder = MediaRecorder(cfg.ensure_capture_dir(), cfg.pre_event_seconds, cfg.post_event_seconds)
tracker = HunterTracker(cfg, ptz, recorder)
engine = VideoEngine(cfg, ptz, tracker)
robot = RobotCompanion(ptz)


def _handle_camera_speech(wav_bytes: bytes) -> None:
    raw, _ = engine.get_latest_frames()
    robot.talk_audio(wav_bytes, raw, engine.get_telemetry(), cfg)


cam_mic = CameraMicListener(_handle_camera_speech)
cam_mic.apply_config(cfg)

if cfg.source_mode == "rtsp" and cfg.camera_ip.strip():
    ptz.connect(cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)
if cfg.ezviz_cloud_email.strip() and cfg.ezviz_cloud_password and cfg.ezviz_device_serial.strip():
    ptz.connect_cloud(cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, cfg.ezviz_cloud_region, cfg.ezviz_device_serial)

app = FastAPI(title="EZVIZ C6/H6c AI Hunter Tracker")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SelectTargetReq(BaseModel):
    norm_x: Optional[float] = None
    norm_y: Optional[float] = None
    track_id: Optional[int] = None


class TargetNameReq(BaseModel):
    target_name: str


class NudgeReq(BaseModel):
    pan: float = 0.0
    tilt: float = 0.0
    duration: float = 0.25


class RobotTalkReq(BaseModel):
    text: str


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
    recorder.update_settings(cfg.ensure_capture_dir(), cfg.pre_event_seconds, cfg.post_event_seconds)
    cam_mic.apply_config(cfg)

    new_source = (cfg.source_mode, cfg.camera_ip, cfg.rtsp_port, cfg.rtsp_path, cfg.username, cfg.password, cfg.webcam_index)
    new_onvif = (cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)

    if new_source != old_source:
        engine.apply_config(cfg)
    else:
        tracker.update_config(cfg)

    ptz_msg = "unchanged"
    if cfg.source_mode == "rtsp" and new_onvif != old_onvif:
        ok, ptz_msg = ptz.connect(cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)
    elif cfg.source_mode != "rtsp":
        ptz.disconnect()
        ptz_msg = "disconnected (non-RTSP mode)"

    if cfg.ezviz_cloud_email.strip() and cfg.ezviz_cloud_password and cfg.ezviz_device_serial.strip():
        _, cloud_msg = ptz.connect_cloud(
            cfg.ezviz_cloud_email, cfg.ezviz_cloud_password, cfg.ezviz_cloud_region, cfg.ezviz_device_serial
        )
        ptz_msg = f"{ptz_msg} | {cloud_msg}"

    return {"ok": True, "config": cfg.model_dump(), "ptz_status": ptz_msg}


@app.post("/api/connect")
async def test_and_connect() -> Dict[str, Any]:
    engine.apply_config(cfg)
    if cfg.source_mode == "rtsp":
        ok, msg = ptz.connect(cfg.camera_ip, cfg.onvif_port, cfg.username, cfg.password)
        return {"ok": ok, "ptz_message": msg, "ptz_port": ptz.active_port}
    return {"ok": True, "ptz_message": f"Active in {cfg.source_mode} mode"}


@app.post("/api/target/select")
async def select_target(req: SelectTargetReq) -> Dict[str, Any]:
    if req.track_id is not None:
        ok = tracker.select_track(req.track_id)
        return {"ok": ok, "track_id": req.track_id}
    if req.norm_x is not None and req.norm_y is not None:
        tid = tracker.select_at(req.norm_x, req.norm_y)
        return {"ok": tid is not None, "track_id": tid}
    raise HTTPException(status_code=400, detail="Provide track_id or norm_x/norm_y")


@app.post("/api/target/name")
async def set_target_name(req: TargetNameReq) -> Dict[str, Any]:
    tracker.set_target_name(req.target_name)
    save_config(cfg)
    return {"ok": True, "target_name": cfg.target_name}


@app.post("/api/target/unlock")
async def unlock_target() -> Dict[str, Any]:
    tracker.unlock()
    return {"ok": True}


@app.post("/api/ptz/nudge")
async def ptz_nudge(req: NudgeReq) -> Dict[str, Any]:
    ptz.nudge(req.pan, req.tilt, req.duration)
    return {"ok": True}


@app.post("/api/ptz/stop")
async def ptz_stop() -> Dict[str, Any]:
    ptz.stop_motion()
    return {"ok": True}


@app.post("/api/ptz/home")
async def ptz_home() -> Dict[str, Any]:
    ok, msg = ptz.go_home()
    return {"ok": ok, "message": msg}


@app.post("/api/ptz/set_home")
async def ptz_set_home() -> Dict[str, Any]:
    ok, msg = ptz.set_home()
    return {"ok": ok, "message": msg}


@app.post("/api/capture/snapshot")
async def manual_snapshot() -> Dict[str, Any]:
    raw, zm = engine.get_latest_frames()
    if raw is None:
        raise HTTPException(status_code=503, detail="No frame available yet")
    res = recorder.capture_photo(raw, zm, tracker.state.target_name, force=True)
    return {"ok": True, "files": res}


@app.post("/api/robot/talk")
async def robot_talk(req: RobotTalkReq) -> Dict[str, Any]:
    raw, _ = engine.get_latest_frames()
    telemetry = engine.get_telemetry()
    return await asyncio.to_thread(robot.talk, req.text, raw, telemetry, cfg)


@app.post("/api/robot/wave")
async def robot_wave() -> Dict[str, Any]:
    ptz.wave_hello()
    return {"ok": True}


@app.get("/api/robot/tts")
async def robot_tts(text: str = "Hello hello!") -> Response:
    mp3 = await asyncio.to_thread(robot.synthesize_mp3, text)
    return Response(content=mp3, media_type="audio/mpeg")


@app.get("/api/captures")
async def list_captures() -> Dict[str, Any]:
    return {"capture_dir": str(recorder.capture_dir), "items": recorder.list_captures()}


@app.get("/api/captures/{filename}")
async def get_capture_file(filename: str) -> FileResponse:
    safe_path = (recorder.capture_dir / filename).resolve()
    if not str(safe_path).startswith(str(recorder.capture_dir.resolve())) or not safe_path.is_file():
        raise HTTPException(status_code=404, detail="Capture not found")
    return FileResponse(safe_path)


@app.post("/api/captures/open_folder")
async def open_captures_folder() -> Dict[str, Any]:
    folder = str(recorder.capture_dir)
    try:
        subprocess.Popen(["open", folder])
        return {"ok": True, "folder": folder}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "folder": folder}


async def _mjpeg_generator(zoom: bool):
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


@app.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_json(engine.get_telemetry())
            await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@app.on_event("shutdown")
def on_shutdown() -> None:
    cam_mic.shutdown()
    recorder.stop_recording()
    engine.shutdown()
    ptz.shutdown()
