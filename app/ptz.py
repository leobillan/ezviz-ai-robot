from __future__ import annotations

import importlib.util
import logging
import os
import threading
import time
from typing import Optional, Tuple

logger = logging.getLogger("ezviz.ptz")


def _find_wsdl_dir() -> Optional[str]:
    spec = importlib.util.find_spec("onvif")
    if spec and spec.origin:
        pkg_dir = os.path.dirname(spec.origin)
        for candidate in (
            os.path.join(pkg_dir, "wsdl"),
            os.path.join(os.path.dirname(pkg_dir), "wsdl"),
        ):
            if os.path.isdir(candidate):
                return candidate
    return None


class PTZController:
    """Thread-safe, non-blocking ONVIF PTZ controller for EZVIZ C6 / H6c."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cam = None
        self._ptz = None
        self._profile_token: Optional[str] = None
        self.connected: bool = False
        self.last_error: str = ""
        self.active_port: Optional[int] = None

        # EZVIZ Cloud PTZ fallback (works from cloud 100km away)
        self._cloud_client = None
        self._cloud_serial: str = ""
        self._cloud_dir: str = ""
        self.cloud_connected: bool = False

        # Desired velocity (-1.0 .. 1.0)
        self._target_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._sent_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_cmd_ts: float = 0.0
        self._nudge_until: float = 0.0

        # Estimated virtual pan/tilt (-1.0 .. 1.0) for telemetry & simulator feedback
        self.est_pan: float = 0.0
        self.est_tilt: float = 0.0
        self._last_step_ts: float = time.monotonic()

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def connect(self, ip: str, port: int, username: str, password: str) -> Tuple[bool, str]:
        if not ip.strip():
            self.disconnect()
            return False, "No camera IP configured"

        try:
            from onvif import ONVIFCamera
        except Exception as exc:
            self.last_error = f"onvif-zeep import error: {exc}"
            return False, self.last_error

        wsdl_dir = _find_wsdl_dir()
        ports_to_try = []
        for p in (port, 8000, 80, 8899):
            if p not in ports_to_try:
                ports_to_try.append(p)

        last_err = ""
        for p in ports_to_try:
            try:
                kwargs = {"wsdl_dir": wsdl_dir} if wsdl_dir else {}
                cam = ONVIFCamera(ip.strip(), p, username, password, **kwargs)
                media = cam.create_media_service()
                profiles = media.GetProfiles()
                if not profiles:
                    raise RuntimeError("No ONVIF media profiles found")
                token = profiles[0].token
                ptz = cam.create_ptz_service()

                with self._lock:
                    self._cam = cam
                    self._ptz = ptz
                    self._profile_token = token
                    self.connected = True
                    self.active_port = p
                    self.last_error = ""
                logger.info("Connected ONVIF PTZ at %s:%s (profile=%s)", ip, p, token)
                return True, f"Connected on port {p}"
            except Exception as exc:
                last_err = f"Port {p}: {exc}"
                logger.debug("ONVIF probe failed on %s:%s -> %s", ip, p, exc)

        with self._lock:
            self._cam = None
            self._ptz = None
            self._profile_token = None
            self.connected = False
            self.active_port = None
            self.last_error = last_err
        return False, last_err

    def disconnect(self) -> None:
        self.stop_motion()
        with self._lock:
            self._cam = None
            self._ptz = None
            self._profile_token = None
            self.connected = False
            self.active_port = None

    def connect_cloud(self, email: str, password: str, region: str, serial: str) -> Tuple[bool, str]:
        if not email.strip() or not password or not serial.strip():
            return False, "Missing EZVIZ Cloud email, password, or device serial"
        try:
            from pyezvizapi import EzvizClient

            client = EzvizClient(email.strip(), password, url=region.strip() or "apiieu.ezvizlife.com")
            client.login()
            with self._lock:
                self._cloud_client = client
                self._cloud_serial = serial.strip().upper()
                self.cloud_connected = True
            logger.info("Connected EZVIZ Cloud PTZ for serial %s", self._cloud_serial)
            return True, f"EZVIZ Cloud PTZ connected ({self._cloud_serial})"
        except Exception as exc:
            with self._lock:
                self._cloud_client = None
                self.cloud_connected = False
                self.last_error = str(exc)
            return False, f"EZVIZ Cloud login failed: {exc}"

    def set_velocity(self, pan: float, tilt: float, zoom: float = 0.0) -> None:
        pan = max(-1.0, min(1.0, float(pan)))
        tilt = max(-1.0, min(1.0, float(tilt)))
        zoom = max(-1.0, min(1.0, float(zoom)))
        with self._lock:
            if time.monotonic() < self._nudge_until:
                return
            self._target_vel = (pan, tilt, zoom)

    def nudge(self, pan: float, tilt: float, duration: float = 0.25) -> None:
        pan = max(-1.0, min(1.0, float(pan)))
        tilt = max(-1.0, min(1.0, float(tilt)))
        with self._lock:
            self._nudge_until = time.monotonic() + duration
            self._target_vel = (pan, tilt, 0.0)

    def stop_motion(self) -> None:
        with self._lock:
            self._nudge_until = 0.0
            self._target_vel = (0.0, 0.0, 0.0)

    def wave_hello(self) -> None:
        self.perform_gesture("wave")

    def perform_gesture(self, gesture: str) -> None:
        """Executes expressive PTZ camera movements synchronized with AI conversation."""
        gestures = {
            "wave": [(0.0, 0.7, 0.18), (0.0, -0.7, 0.18), (0.65, 0.4, 0.18), (-0.65, -0.4, 0.18)],
            "nod": [(0.0, 0.65, 0.15), (0.0, -0.65, 0.15), (0.0, 0.5, 0.12), (0.0, -0.5, 0.12)],
            "shake": [(-0.7, 0.0, 0.14), (0.7, 0.0, 0.16), (-0.7, 0.0, 0.14), (0.7, 0.0, 0.12)],
            "curious": [(0.5, 0.45, 0.22), (-0.5, -0.45, 0.22)],
            "excited": [(0.0, 0.85, 0.14), (0.6, -0.6, 0.14), (-0.6, 0.6, 0.14), (0.0, -0.85, 0.14)],
            "look_left": [(-0.75, 0.0, 0.28), (0.75, 0.0, 0.28)],
            "look_right": [(0.75, 0.0, 0.28), (-0.75, 0.0, 0.28)],
        }
        steps = gestures.get(gesture.lower(), gestures["nod"])

        def _run() -> None:
            for pan, tilt, dur in steps:
                with self._lock:
                    self._nudge_until = time.monotonic() + dur + 0.05
                    self._target_vel = (pan, tilt, 0.0)
                time.sleep(dur)
            self.stop_motion()

        threading.Thread(target=_run, daemon=True).start()

    def go_home(self) -> Tuple[bool, str]:
        self.stop_motion()
        with self._lock:
            self.est_pan = 0.0
            self.est_tilt = 0.0
            ptz = self._ptz
            token = self._profile_token
        if not ptz or not token:
            return True, "Virtual home reset"
        try:
            ptz.GotoHomePosition({"ProfileToken": token})
            return True, "Moved to ONVIF home position"
        except Exception as exc:
            return False, f"Home command failed: {exc}"

    def set_home(self) -> Tuple[bool, str]:
        with self._lock:
            self.est_pan = 0.0
            self.est_tilt = 0.0
            ptz = self._ptz
            token = self._profile_token
        if not ptz or not token:
            return True, "Virtual home set"
        try:
            ptz.SetHomePosition({"ProfileToken": token})
            return True, "ONVIF home position saved"
        except Exception as exc:
            return False, f"Set home failed: {exc}"

    def current_velocity(self) -> Tuple[float, float, float]:
        with self._lock:
            return self._target_vel

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = min(0.2, max(0.001, now - self._last_step_ts))
            self._last_step_ts = now

            with self._lock:
                if self._nudge_until and now >= self._nudge_until:
                    self._nudge_until = 0.0
                    self._target_vel = (0.0, 0.0, 0.0)
                vx, vy, vz = self._target_vel
                # Update virtual dead-reckoning pan/tilt for UI & simulator
                self.est_pan = max(-1.0, min(1.0, self.est_pan + vx * dt * 0.85))
                self.est_tilt = max(-1.0, min(1.0, self.est_tilt + vy * dt * 0.85))
                ptz = self._ptz
                token = self._profile_token
                sent = self._sent_vel
                cloud_client = self._cloud_client
                cloud_serial = self._cloud_serial

            if ptz and token and (now - self._last_cmd_ts >= 0.07):
                changed = (
                    abs(vx - sent[0]) > 0.04
                    or abs(vy - sent[1]) > 0.04
                    or abs(vz - sent[2]) > 0.04
                )
                is_moving = abs(vx) > 0.02 or abs(vy) > 0.02 or abs(vz) > 0.02
                was_moving = abs(sent[0]) > 0.02 or abs(sent[1]) > 0.02 or abs(sent[2]) > 0.02

                try:
                    if not is_moving and was_moving:
                        ptz.Stop({"ProfileToken": token, "PanTilt": True, "Zoom": True})
                        with self._lock:
                            self._sent_vel = (0.0, 0.0, 0.0)
                        self._last_cmd_ts = now
                    elif is_moving and (changed or (now - self._last_cmd_ts >= 0.45)):
                        ptz.ContinuousMove(
                            {
                                "ProfileToken": token,
                                "Velocity": {
                                    "PanTilt": {"x": vx, "y": vy},
                                    "Zoom": {"x": vz},
                                },
                            }
                        )
                        with self._lock:
                            self._sent_vel = (vx, vy, vz)
                        self._last_cmd_ts = now
                except Exception as exc:
                    logger.warning("ONVIF PTZ command error: %s", exc)
                    with self._lock:
                        self.last_error = str(exc)
                    self._last_cmd_ts = now + 0.5
            elif (not ptz) and cloud_client and cloud_serial and (now - self._last_cmd_ts >= 0.25):
                # EZVIZ Cloud PTZ: ptz_control(command, serial, action, speed)
                is_moving = abs(vx) > 0.12 or abs(vy) > 0.12
                was_moving = abs(sent[0]) > 0.12 or abs(sent[1]) > 0.12
                try:
                    if not is_moving and was_moving:
                        if self._cloud_dir:
                            cloud_client.ptz_control(self._cloud_dir, cloud_serial, "STOP", 7)
                            self._cloud_dir = ""
                        with self._lock:
                            self._sent_vel = (0.0, 0.0, 0.0)
                        self._last_cmd_ts = now
                    elif is_moving:
                        direction = (
                            ("RIGHT" if vx > 0 else "LEFT")
                            if abs(vx) >= abs(vy)
                            else ("UP" if vy > 0 else "DOWN")
                        )
                        if self._cloud_dir and self._cloud_dir != direction:
                            cloud_client.ptz_control(self._cloud_dir, cloud_serial, "STOP", 7)
                        if self._cloud_dir != direction:
                            cloud_client.ptz_control(direction, cloud_serial, "START", 7)
                            self._cloud_dir = direction
                        with self._lock:
                            self._sent_vel = (vx, vy, 0.0)
                        self._last_cmd_ts = now
                except Exception as exc:
                    logger.warning("EZVIZ Cloud PTZ error: %s", exc)
                    self._last_cmd_ts = now + 0.8

            time.sleep(0.03)

    def shutdown(self) -> None:
        self._stop_event.set()
        self.stop_motion()
