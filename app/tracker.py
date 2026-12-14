from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import AppConfig
from .ptz import PTZController
from .recorder import MediaRecorder

logger = logging.getLogger("ezviz.tracker")


@dataclass
class Detection:
    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cx: float  # normalized 0..1
    cy: float  # normalized 0..1
    nw: float  # normalized width
    nh: float  # normalized height


@dataclass
class TrackState:
    mode: str = "IDLE"  # IDLE | LOCKED | PREDICTIVE_PURSUIT | SEARCH_SWEEP
    target_track_id: Optional[int] = None
    target_name: str = "TARGET-01"
    last_cx: float = 0.5
    last_cy: float = 0.5
    vx: float = 0.0
    vy: float = 0.0
    last_seen_ts: float = 0.0
    lost_since_ts: float = 0.0
    reid_hist: Optional[np.ndarray] = None
    zoom_cx: float = 0.5
    zoom_cy: float = 0.5
    zoom_scale: float = 1.0
    pred_x: float = 0.5
    pred_y: float = 0.5
    reacquired_count: int = 0
    trail: List[Tuple[int, int]] = field(default_factory=list)


def _compute_reid_hist(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Optional[np.ndarray]:
    h, w = frame.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    if x2c - x1c < 12 or y2c - y1c < 16:
        return None
    # Focus on central torso region to avoid background clutter
    bw = x2c - x1c
    bh = y2c - y1c
    rx1 = x1c + int(bw * 0.2)
    rx2 = x2c - int(bw * 0.2)
    ry1 = y1c + int(bh * 0.15)
    ry2 = y2c - int(bh * 0.15)
    crop = frame[ry1:ry2, rx1:rx2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def _compare_hist(h1: Optional[np.ndarray], h2: Optional[np.ndarray]) -> float:
    if h1 is None or h2 is None:
        return 0.0
    score = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    return max(0.0, min(1.0, (score + 1.0) * 0.5))


class HunterTracker:
    """YOLOv8 person tracker with high-speed PTZ pursuit, digital zoom, and AI lost-target recovery."""

    def __init__(self, cfg: AppConfig, ptz: PTZController, recorder: MediaRecorder) -> None:
        self.cfg = cfg
        self.ptz = ptz
        self.recorder = recorder
        self.state = TrackState(target_name=cfg.target_name)
        self._model = None
        self._loaded_model_name: str = ""
        self._last_frame_ts: float = time.monotonic()
        self._detections: List[Detection] = []
        self._fps: float = 0.0
        self._manual_unlock_until: float = 0.0

    def _ensure_model(self):
        if self._model is None or self._loaded_model_name != self.cfg.yolo_model:
            from ultralytics import YOLO

            logger.info("Loading YOLO model: %s", self.cfg.yolo_model)
            self._model = YOLO(self.cfg.yolo_model)
            self._loaded_model_name = self.cfg.yolo_model
        return self._model

    def update_config(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.state.target_name = cfg.target_name

    def set_target_name(self, name: str) -> None:
        clean = (name or "TARGET-01").strip()[:32]
        self.cfg.target_name = clean
        self.state.target_name = clean

    def select_at(self, norm_x: float, norm_y: float) -> Optional[int]:
        """Lock onto the detected person closest to normalized click (norm_x, norm_y)."""
        best: Optional[Detection] = None
        best_dist = 999.0
        for d in self._detections:
            # Prefer detections whose box contains the click
            inside = (d.cx - d.nw / 2 <= norm_x <= d.cx + d.nw / 2) and (d.cy - d.nh / 2 <= norm_y <= d.cy + d.nh / 2)
            dist = math.hypot(d.cx - norm_x, d.cy - norm_y)
            if inside:
                dist *= 0.25
            if dist < best_dist:
                best_dist = dist
                best = d
        if best and best_dist < 0.35:
            self._lock_onto(best)
            return best.track_id
        return None

    def select_track(self, track_id: int) -> bool:
        for d in self._detections:
            if d.track_id == track_id:
                self._lock_onto(d)
                return True
        return False

    def unlock(self) -> None:
        self.state.mode = "IDLE"
        self.state.target_track_id = None
        self.state.vx = 0.0
        self.state.vy = 0.0
        self.state.trail.clear()
        self.ptz.stop_motion()
        self._manual_unlock_until = time.monotonic() + 2.5

    def _lock_onto(self, det: Detection, frame: Optional[np.ndarray] = None) -> None:
        now = time.monotonic()
        self.state.mode = "LOCKED"
        self.state.target_track_id = det.track_id
        self.state.last_cx = det.cx
        self.state.last_cy = det.cy
        self.state.last_seen_ts = now
        self.state.lost_since_ts = 0.0
        self.state.vx = 0.0
        self.state.vy = 0.0
        self.state.trail.clear()
        if frame is not None:
            self.state.reid_hist = _compute_reid_hist(frame, det.x1, det.y1, det.x2, det.y2)

    def _in_watch_zone(self, det: Detection) -> bool:
        if not self.cfg.watch_zone_enabled:
            return True
        x1, y1, x2, y2 = self.cfg.watch_zone
        return (x1 <= det.cx <= x2) and (y1 <= det.cy <= y2)

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        now = time.monotonic()
        dt = max(0.001, min(0.25, now - self._last_frame_ts))
        self._last_frame_ts = now
        self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)

        h, w = frame.shape[:2]
        detections = self._run_yolo(frame, w, h)
        self._detections = detections

        locked_det = self._resolve_target(frame, detections, now, dt)

        # Control PTZ + Digital Zoom + Recording
        pan_cmd, tilt_cmd = 0.0, 0.0
        is_active = False

        if self.state.mode == "LOCKED" and locked_det is not None:
            is_active = True
            pan_cmd, tilt_cmd = self._compute_pursuit_ptz(locked_det)
            if self.cfg.ptz_enabled:
                self.ptz.set_velocity(pan_cmd, tilt_cmd, 0.0)

            # Smooth digital zoom onto target
            target_zoom = max(1.0, min(4.0, self.cfg.digital_zoom))
            self.state.zoom_cx += (locked_det.cx - self.state.zoom_cx) * 0.35
            self.state.zoom_cy += (locked_det.cy - self.state.zoom_cy) * 0.35
            self.state.zoom_scale += (target_zoom - self.state.zoom_scale) * 0.25

        elif self.state.mode == "PREDICTIVE_PURSUIT":
            is_active = True
            elapsed_lost = now - self.state.lost_since_ts
            # Extrapolate where the target went
            self.state.pred_x = max(0.0, min(1.0, self.state.last_cx + self.state.vx * elapsed_lost))
            self.state.pred_y = max(0.0, min(1.0, self.state.last_cy + self.state.vy * elapsed_lost))

            # High-speed pan/tilt in the direction the target was moving
            speed = self.cfg.ptz_max_speed
            vx_dir = self.state.vx
            vy_dir = self.state.vy
            mag = math.hypot(vx_dir, vy_dir)
            if mag > 0.02:
                pan_cmd = max(-speed, min(speed, (vx_dir / mag) * speed))
                tilt_cmd = max(-speed, min(speed, -(vy_dir / mag) * speed * 0.7))
            else:
                # Look toward the edge where they were last seen
                pan_cmd = max(-speed, min(speed, (self.state.last_cx - 0.5) * 2.0 * speed))
                tilt_cmd = max(-speed, min(speed, (0.5 - self.state.last_cy) * 1.4 * speed))

            if self.cfg.ptz_invert_pan:
                pan_cmd = -pan_cmd
            if self.cfg.ptz_invert_tilt:
                tilt_cmd = -tilt_cmd
            if self.cfg.ptz_enabled:
                self.ptz.set_velocity(pan_cmd, tilt_cmd, 0.0)

            self.state.zoom_scale += (1.35 - self.state.zoom_scale) * 0.12

            if elapsed_lost >= self.cfg.predictive_seconds:
                self.state.mode = "SEARCH_SWEEP"

        elif self.state.mode == "SEARCH_SWEEP":
            is_active = True
            elapsed_lost = now - self.state.lost_since_ts
            sweep_t = elapsed_lost - self.cfg.predictive_seconds
            # Fast oscillating sweep biased to last known exit direction
            bias = 1.0 if self.state.vx >= 0 else -1.0
            speed = self.cfg.ptz_max_speed * 0.85
            pan_cmd = math.cos(sweep_t * 2.6) * speed * bias
            tilt_cmd = math.sin(sweep_t * 1.7) * speed * 0.25
            if self.cfg.ptz_invert_pan:
                pan_cmd = -pan_cmd
            if self.cfg.ptz_invert_tilt:
                tilt_cmd = -tilt_cmd
            if self.cfg.ptz_enabled:
                self.ptz.set_velocity(pan_cmd, tilt_cmd, 0.0)

            self.state.zoom_scale += (1.15 - self.state.zoom_scale) * 0.1
            if sweep_t >= self.cfg.search_seconds:
                self.state.mode = "IDLE"
                self.state.target_track_id = None
                self.ptz.stop_motion()

        else:
            self.ptz.set_velocity(0.0, 0.0, 0.0)
            self.state.zoom_cx += (0.5 - self.state.zoom_cx) * 0.12
            self.state.zoom_cy += (0.5 - self.state.zoom_cy) * 0.12
            self.state.zoom_scale += (1.0 - self.state.zoom_scale) * 0.15

        # Build Zoomed Target Cam view
        zoom_frame = self._build_zoom_frame(frame)

        # Trigger auto-captures directly to Mac
        if self.state.mode == "LOCKED" and locked_det is not None:
            if self.cfg.auto_capture_photo:
                self.recorder.capture_photo(frame, zoom_frame, self.state.target_name)
            if self.cfg.auto_capture_video:
                self.recorder.ensure_video_recording(frame, self.state.target_name)

        self.recorder.push_frame(frame, is_active)

        # Draw tactical HUD on main frame
        main_hud = self._draw_hud(frame.copy(), detections, locked_det, pan_cmd, tilt_cmd)

        telemetry = {
            "mode": self.state.mode,
            "target_name": self.state.target_name,
            "target_track_id": self.state.target_track_id,
            "fps": round(self._fps, 1),
            "ptz_cmd": {"pan": round(pan_cmd, 2), "tilt": round(tilt_cmd, 2)},
            "ptz_pos": {"pan": round(self.ptz.est_pan, 2), "tilt": round(self.ptz.est_tilt, 2)},
            "ptz_connected": self.ptz.connected,
            "velocity": {"vx": round(self.state.vx, 3), "vy": round(self.state.vy, 3)},
            "zoom": round(self.state.zoom_scale, 2),
            "reacquired_count": self.state.reacquired_count,
            "recording": self.recorder.is_recording(),
            "detections": [
                {
                    "track_id": d.track_id,
                    "conf": round(d.conf, 2),
                    "cx": round(d.cx, 3),
                    "cy": round(d.cy, 3),
                    "locked": d.track_id == self.state.target_track_id and self.state.mode == "LOCKED",
                }
                for d in detections
            ],
        }
        return main_hud, zoom_frame, telemetry

    def _run_yolo(self, frame: np.ndarray, w: int, h: int) -> List[Detection]:
        model = self._ensure_model()
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],  # person
            conf=self.cfg.yolo_conf,
            verbose=False,
        )
        out: List[Detection] = []
        if not results:
            return out
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return out

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy() if boxes.id is not None else np.arange(len(xyxy))

        for box, conf, tid in zip(xyxy, confs, ids):
            x1, y1, x2, y2 = [int(v) for v in box]
            cx = ((x1 + x2) * 0.5) / w
            cy = ((y1 + y2) * 0.5) / h
            nw = (x2 - x1) / w
            nh = (y2 - y1) / h
            out.append(
                Detection(
                    track_id=int(tid),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    conf=float(conf),
                    cx=cx,
                    cy=cy,
                    nw=nw,
                    nh=nh,
                )
            )
        return out

    def _resolve_target(
        self, frame: np.ndarray, detections: List[Detection], now: float, dt: float
    ) -> Optional[Detection]:
        # 1. If we are LOCKED or recovering, try exact track_id match first
        if self.state.mode in ("LOCKED", "PREDICTIVE_PURSUIT", "SEARCH_SWEEP"):
            if self.state.target_track_id is not None:
                for d in detections:
                    if d.track_id == self.state.target_track_id:
                        self._update_locked_kinematics(frame, d, now, dt)
                        if self.state.mode != "LOCKED":
                            self.state.reacquired_count += 1
                            logger.info("Re-acquired target #%s (%s) by track ID!", d.track_id, self.state.target_name)
                        self.state.mode = "LOCKED"
                        return d

            # 2. AI Re-ID match against all visible people
            best_reid: Optional[Detection] = None
            best_score = 0.0
            for d in detections:
                cand_hist = _compute_reid_hist(frame, d.x1, d.y1, d.x2, d.y2)
                sim = _compare_hist(self.state.reid_hist, cand_hist)
                # Spatial proximity bonus
                dist = math.hypot(d.cx - self.state.pred_x, d.cy - self.state.pred_y)
                prox_bonus = max(0.0, 0.25 * (1.0 - min(1.0, dist / 0.5)))
                score = sim + prox_bonus
                # If only 1 person in frame during active recovery, boost confidence
                if self.state.mode in ("PREDICTIVE_PURSUIT", "SEARCH_SWEEP") and len(detections) == 1:
                    score = max(score, self.cfg.reid_threshold + 0.08)
                if score > best_score:
                    best_score = score
                    best_reid = d

            if best_reid is not None and best_score >= self.cfg.reid_threshold:
                if self.state.mode != "LOCKED":
                    self.state.reacquired_count += 1
                    logger.info(
                        "AI Re-ID recovered target '%s' as track #%s (score=%.2f)!",
                        self.state.target_name,
                        best_reid.track_id,
                        best_score,
                    )
                self.state.target_track_id = best_reid.track_id
                self.state.mode = "LOCKED"
                self._update_locked_kinematics(frame, best_reid, now, dt)
                return best_reid

            # 3. Target is missing -> enter PREDICTIVE_PURSUIT if recovery enabled
            if self.state.mode == "LOCKED":
                if self.cfg.recovery_enabled:
                    self.state.mode = "PREDICTIVE_PURSUIT"
                    self.state.lost_since_ts = now
                    logger.info(
                        "Target '%s' lost! Entering PREDICTIVE_PURSUIT (vx=%.2f, vy=%.2f)",
                        self.state.target_name,
                        self.state.vx,
                        self.state.vy,
                    )
                else:
                    self.state.mode = "IDLE"
                    self.state.target_track_id = None
            return None

        # 4. IDLE -> Auto-lock onto largest person in watch zone if enabled
        if self.cfg.auto_lock and now >= self._manual_unlock_until:
            candidates = [d for d in detections if self._in_watch_zone(d)]
            if candidates:
                best = max(candidates, key=lambda d: d.nw * d.nh)
                self._lock_onto(best, frame)
                return best
        return None

    def _update_locked_kinematics(self, frame: np.ndarray, det: Detection, now: float, dt: float) -> None:
        raw_vx = (det.cx - self.state.last_cx) / dt
        raw_vy = (det.cy - self.state.last_cy) / dt
        # Alpha-beta style smoothing for crisp velocity lead
        alpha = 0.45
        self.state.vx = (1.0 - alpha) * self.state.vx + alpha * raw_vx
        self.state.vy = (1.0 - alpha) * self.state.vy + alpha * raw_vy
        self.state.last_cx = det.cx
        self.state.last_cy = det.cy
        self.state.pred_x = det.cx
        self.state.pred_y = det.cy
        self.state.last_seen_ts = now
        self.state.lost_since_ts = 0.0

        h, w = frame.shape[:2]
        self.state.trail.append((int(det.cx * w), int(det.cy * h)))
        if len(self.state.trail) > 36:
            self.state.trail.pop(0)

        new_hist = _compute_reid_hist(frame, det.x1, det.y1, det.x2, det.y2)
        if new_hist is not None:
            if self.state.reid_hist is None:
                self.state.reid_hist = new_hist
            else:
                self.state.reid_hist = 0.8 * self.state.reid_hist + 0.2 * new_hist

    def _compute_pursuit_ptz(self, det: Detection) -> Tuple[float, float]:
        # Aim slightly above bbox center (upper torso / head)
        aim_x = det.cx + self.state.vx * 0.12
        aim_y = (det.cy - det.nh * 0.12) + self.state.vy * 0.12

        err_x = aim_x - 0.5
        err_y = 0.5 - aim_y  # positive tilt = look up

        dz = self.cfg.ptz_deadzone
        gain = self.cfg.ptz_gain * (1.35 if self.cfg.aggressive_mode else 0.85)
        max_spd = self.cfg.ptz_max_speed

        def _ctrl(err: float) -> float:
            if abs(err) < dz:
                return 0.0
            sign = 1.0 if err > 0 else -1.0
            mag = abs(err) - dz
            if self.cfg.aggressive_mode:
                # Aggressive nonlinear boost for snappy pursuit
                out = sign * min(max_spd, (mag ** 0.72) * gain * 1.4)
            else:
                out = sign * min(max_spd, mag * gain)
            return out

        pan = _ctrl(err_x)
        tilt = _ctrl(err_y)
        if self.cfg.ptz_invert_pan:
            pan = -pan
        if self.cfg.ptz_invert_tilt:
            tilt = -tilt
        return pan, tilt

    def _build_zoom_frame(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        scale = max(1.0, self.state.zoom_scale)
        if scale <= 1.03:
            return frame.copy()

        cw = int(w / scale)
        ch = int(h / scale)
        cx_px = int(self.state.zoom_cx * w)
        cy_px = int(self.state.zoom_cy * h)

        x1 = max(0, min(w - cw, cx_px - cw // 2))
        y1 = max(0, min(h - ch, cy_px - ch // 2))
        crop = frame[y1 : y1 + ch, x1 : x1 + cw]
        zoomed = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)

        # Minimal tactical label on zoomed feed
        label = f"ZOOM {scale:.1f}x | {self.state.target_name} [{self.state.mode}]"
        cv2.rectangle(zoomed, (10, 10), (10 + len(label) * 9 + 16, 38), (10, 12, 16), -1)
        color = (0, 65, 255) if self.state.mode == "LOCKED" else (0, 200, 255)
        cv2.putText(zoomed, label, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
        return zoomed

    def _draw_hud(
        self,
        img: np.ndarray,
        detections: List[Detection],
        locked_det: Optional[Detection],
        pan_cmd: float,
        tilt_cmd: float,
    ) -> np.ndarray:
        h, w = img.shape[:2]

        # Window watch zone overlay
        if self.cfg.watch_zone_enabled:
            zx1, zy1, zx2, zy2 = self.cfg.watch_zone
            p1 = (int(zx1 * w), int(zy1 * h))
            p2 = (int(zx2 * w), int(zy2 * h))
            cv2.rectangle(img, p1, p2, (255, 200, 0), 2)
            cv2.putText(img, "WINDOW WATCH ZONE", (p1[0] + 6, p1[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)

        # Center crosshair
        cx, cy = w // 2, h // 2
        cv2.line(img, (cx - 16, cy), (cx + 16, cy), (180, 180, 180), 1)
        cv2.line(img, (cx, cy - 16), (cx, cy + 16), (180, 180, 180), 1)

        # Draw detections
        for d in detections:
            is_locked = locked_det is not None and d.track_id == locked_det.track_id
            color = (0, 45, 255) if is_locked else (0, 220, 130)
            thickness = 3 if is_locked else 2
            cv2.rectangle(img, (d.x1, d.y1), (d.x2, d.y2), color, thickness)

            # Corner brackets on locked target
            if is_locked:
                blen = max(14, min(32, (d.x2 - d.x1) // 4))
                for px, py, dx, dy in (
                    (d.x1, d.y1, 1, 1),
                    (d.x2, d.y1, -1, 1),
                    (d.x1, d.y2, 1, -1),
                    (d.x2, d.y2, -1, -1),
                ):
                    cv2.line(img, (px, py), (px + dx * blen, py), (0, 255, 255), 3)
                    cv2.line(img, (px, py), (px, py + dy * blen), (0, 255, 255), 3)

            tag = f"{self.state.target_name} #{d.track_id}" if is_locked else f"PERSON #{d.track_id} {d.conf:.0%}"
            cv2.rectangle(img, (d.x1, max(0, d.y1 - 24)), (d.x1 + len(tag) * 9 + 12, d.y1), color, -1)
            cv2.putText(img, tag, (d.x1 + 6, max(16, d.y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        # Trail & velocity vector
        if len(self.state.trail) > 1:
            pts = np.array(self.state.trail, dtype=np.int32)
            cv2.polylines(img, [pts], False, (0, 140, 255), 2)

        if self.state.mode in ("PREDICTIVE_PURSUIT", "SEARCH_SWEEP"):
            px = int(self.state.pred_x * w)
            py = int(self.state.pred_y * h)
            cv2.circle(img, (px, py), 18, (0, 180, 255), 2)
            cv2.putText(img, f"AI PREDICT: {self.state.mode}", (max(12, px - 90), max(24, py - 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 2)

        # Top-left status bar
        status_color = {
            "IDLE": (140, 160, 175),
            "LOCKED": (0, 60, 255),
            "PREDICTIVE_PURSUIT": (0, 180, 255),
            "SEARCH_SWEEP": (0, 220, 255),
        }.get(self.state.mode, (200, 200, 200))
        rec_tag = " | REC" if self.recorder.is_recording() else ""
        hud_text = f"{self.state.mode} | {self.state.target_name} | PTZ({pan_cmd:+.2f},{tilt_cmd:+.2f}){rec_tag}"
        cv2.rectangle(img, (10, 10), (min(w - 10, 18 + len(hud_text) * 9), 38), (12, 14, 18), -1)
        cv2.putText(img, hud_text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 2, cv2.LINE_AA)
        return img
