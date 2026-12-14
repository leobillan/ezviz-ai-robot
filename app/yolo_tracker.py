from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import AppConfig
from .ptz import PTZController

logger = logging.getLogger("ezviz.yolo")


@dataclass
class PersonBox:
    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cx: float
    cy: float


class YoloFollower:
    """YOLOv8 person identifier & high-speed EZVIZ API PTZ follower."""

    def __init__(self, cfg: AppConfig, ptz: PTZController) -> None:
        self.cfg = cfg
        self.ptz = ptz
        self._model = None
        self.target_track_id: Optional[int] = None
        self.target_name: str = "TARGET"
        self.auto_follow: bool = True
        self.follow_speed: float = 0.9
        self.deadzone: float = 0.06
        self.detections: List[PersonBox] = []
        self.mode: str = "IDLE"
        self._last_ts: float = time.monotonic()
        self._fps: float = 0.0

    def _ensure_model(self):
        if self._model is None:
            from ultralytics import YOLO

            logger.info("Loading YOLOv8n...")
            self._model = YOLO("yolov8n.pt")
        return self._model

    def select_at(self, norm_x: float, norm_y: float) -> Optional[int]:
        best: Optional[PersonBox] = None
        best_d = 999.0
        for p in self.detections:
            d = math.hypot(p.cx - norm_x, p.cy - norm_y)
            if d < best_d:
                best_d = d
                best = p
        if best and best_d < 0.35:
            self.target_track_id = best.track_id
            return best.track_id
        return None

    def select_track(self, tid: int) -> bool:
        for p in self.detections:
            if p.track_id == tid:
                self.target_track_id = tid
                return True
        return False

    def unlock(self) -> None:
        self.target_track_id = None
        self.mode = "IDLE"
        self.ptz.stop_motion()

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        now = time.monotonic()
        dt = max(0.001, now - self._last_ts)
        self._last_ts = now
        self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)

        h, w = frame.shape[:2]
        model = self._ensure_model()
        res = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], conf=0.40, verbose=False)

        boxes_out: List[PersonBox] = []
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            xyxy = res[0].boxes.xyxy.cpu().numpy()
            confs = res[0].boxes.conf.cpu().numpy()
            ids = res[0].boxes.id.cpu().numpy() if res[0].boxes.id is not None else np.arange(len(xyxy))
            for b, c, tid in zip(xyxy, confs, ids):
                x1, y1, x2, y2 = [int(v) for v in b]
                boxes_out.append(
                    PersonBox(
                        track_id=int(tid),
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        conf=float(c),
                        cx=((x1 + x2) * 0.5) / w,
                        cy=((y1 + y2) * 0.5) / h,
                    )
                )
        self.detections = boxes_out

        # Resolve target
        locked: Optional[PersonBox] = None
        if self.target_track_id is not None:
            for p in boxes_out:
                if p.track_id == self.target_track_id:
                    locked = p
                    break
        if locked is None and self.auto_follow and boxes_out:
            locked = max(boxes_out, key=lambda p: (p.x2 - p.x1) * (p.y2 - p.y1))
            self.target_track_id = locked.track_id

        pan_cmd, tilt_cmd = 0.0, 0.0
        if locked is not None:
            self.mode = "FOLLOWING"
            err_x = locked.cx - 0.5
            err_y = 0.5 - locked.cy
            if abs(err_x) > self.deadzone:
                pan_cmd = math.copysign(min(self.follow_speed, abs(err_x) * 2.2), err_x)
            if abs(err_y) > self.deadzone:
                tilt_cmd = math.copysign(min(self.follow_speed, abs(err_y) * 2.0), err_y)
            self.ptz.set_velocity(pan_cmd, tilt_cmd, 0.0)
        else:
            self.mode = "SEARCHING" if self.target_track_id is not None else "IDLE"
            self.ptz.set_velocity(0.0, 0.0, 0.0)

        hud = frame.copy()
        for p in boxes_out:
            is_target = locked is not None and p.track_id == locked.track_id
            color = (0, 50, 255) if is_target else (0, 220, 120)
            cv2.rectangle(hud, (p.x1, p.y1), (p.x2, p.y2), color, 3 if is_target else 2)
            label = f"{self.target_name} #{p.track_id}" if is_target else f"Person #{p.track_id} {p.conf:.0%}"
            cv2.rectangle(hud, (p.x1, max(0, p.y1 - 24)), (p.x1 + len(label) * 9 + 10, p.y1), color, -1)
            cv2.putText(hud, label, (p.x1 + 5, max(16, p.y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        status_txt = f"YOLO {self.mode} | {self.target_name} | PTZ({pan_cmd:+.2f},{tilt_cmd:+.2f})"
        cv2.rectangle(hud, (10, 10), (min(w - 10, 18 + len(status_txt) * 9), 38), (12, 16, 24), -1)
        cv2.putText(hud, status_txt, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (56, 189, 248), 2)

        return hud, {
            "mode": self.mode,
            "fps": round(self._fps, 1),
            "target_name": self.target_name,
            "target_track_id": self.target_track_id,
            "ptz_cmd": {"pan": round(pan_cmd, 2), "tilt": round(tilt_cmd, 2)},
            "detections": [
                {
                    "track_id": p.track_id,
                    "conf": round(p.conf, 2),
                    "locked": locked is not None and p.track_id == locked.track_id,
                }
                for p in boxes_out
            ],
        }
