"""Low-latency threaded webcam capture with a latest-frame buffer.

Never queues stale frames: the inference consumer always receives the newest
available camera image with a monotonic timestamp.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from ..diagnostics.logger import get_logger

log = get_logger("camera.capture")


@dataclass(frozen=True, slots=True)
class CameraDeviceInfo:
    index: int
    name: str
    width: int = 0
    height: int = 0


@dataclass(slots=True)
class FramePacket:
    """Single captured frame with monotonic timestamp and sequence ID."""

    frame_id: int
    timestamp: float
    frame_bgr: np.ndarray
    width: int
    height: int
    mirrored: bool = True


def _backend_flag(backend: str) -> int:
    b = backend.lower()
    if sys.platform == "win32":
        if b == "dshow":
            return cv2.CAP_DSHOW
        if b == "msmf":
            return cv2.CAP_MSMF
    return cv2.CAP_ANY


def enumerate_cameras(max_index: int = 5, backend: str = "dshow") -> list[CameraDeviceInfo]:
    """Probe available webcam indices quickly."""
    found: list[CameraDeviceInfo] = []
    flag = _backend_flag(backend)
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, flag)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            found.append(CameraDeviceInfo(index=idx, name=f"Camera {idx} ({w}x{h})", width=w, height=h))
            cap.release()
    return found


class CameraCapture:
    """Threaded camera reader retaining only the most recent frame."""

    def __init__(
        self,
        device_index: int = 0,
        backend: str = "dshow",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
        buffer_size: int = 1,
        auto_exposure: bool = True,
        reconnect_interval_s: float = 1.5,
    ) -> None:
        self.device_index = int(device_index)
        self.backend = backend
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.mirror = bool(mirror)
        self.buffer_size = max(1, int(buffer_size))
        self.auto_exposure = bool(auto_exposure)
        self.reconnect_interval_s = float(reconnect_interval_s)

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._latest: FramePacket | None = None
        self._frame_id = 0
        self._connected = False
        self._last_error: str = ""
        self._dropped_reads = 0
        self._overwritten_frames = 0
        self._last_consumed_id = -1

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def dropped_reads(self) -> int:
        return self._dropped_reads

    @property
    def overwritten_frames(self) -> int:
        return self._overwritten_frames

    def _open_camera(self) -> cv2.VideoCapture | None:
        backends = [self.backend]
        if sys.platform == "win32" and self.backend.lower() == "dshow":
            backends.append("msmf")
        backends.append("any")

        for bname in backends:
            flag = _backend_flag(bname)
            try:
                cap = cv2.VideoCapture(self.device_index, flag)
            except Exception as exc:
                self._last_error = str(exc)
                continue
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            if self.auto_exposure:
                # 0.75 or 3 enables auto exposure on Windows backends; ignore failures
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
            # Verify a real frame can be read
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                log.info(
                    "Opened camera %d via %s (%dx%d @ target %d FPS)",
                    self.device_index,
                    bname,
                    frame.shape[1],
                    frame.shape[0],
                    self.fps,
                )
                self._last_error = ""
                return cap
            cap.release()

        self._last_error = f"Unable to open camera index {self.device_index}."
        return None

    def start(self) -> bool:
        """Start background capture thread."""
        if self._thread is not None and self._thread.is_alive():
            return self._connected
        self._stop_event.clear()
        self._cap = self._open_camera()
        self._connected = self._cap is not None
        self._thread = threading.Thread(target=self._capture_loop, name="AetherCapture", daemon=True)
        self._thread.start()
        return self._connected

    def stop(self) -> None:
        """Cleanly stop capture thread and release camera handle."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._connected = False
        log.info("Camera capture stopped.")

    def configure_device(
        self,
        device_index: int | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        mirror: bool | None = None,
    ) -> None:
        restart_needed = False
        if device_index is not None and device_index != self.device_index:
            self.device_index = int(device_index)
            restart_needed = True
        if width is not None and width != self.width:
            self.width = int(width)
            restart_needed = True
        if height is not None and height != self.height:
            self.height = int(height)
            restart_needed = True
        if fps is not None and fps != self.fps:
            self.fps = int(fps)
            restart_needed = True
        if mirror is not None:
            self.mirror = bool(mirror)

        if restart_needed and self._thread is not None:
            self.stop()
            self.start()

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            if self._cap is None or not self._cap.isOpened():
                self._connected = False
                if self._stop_event.wait(self.reconnect_interval_s):
                    break
                self._cap = self._open_camera()
                self._connected = self._cap is not None
                consecutive_failures = 0
                continue

            ok, frame = self._cap.read()
            ts = time.monotonic()
            if not ok or frame is None or frame.size == 0:
                self._dropped_reads += 1
                consecutive_failures += 1
                if consecutive_failures >= 15:
                    log.warning("Camera %d disconnected after %d failed reads; reconnecting.", self.device_index, consecutive_failures)
                    self._connected = False
                    self._last_error = "Camera stream interrupted; attempting reconnect."
                    try:
                        self._cap.release()
                    except Exception:
                        pass
                    self._cap = None
                else:
                    time.sleep(0.005)
                continue

            consecutive_failures = 0
            self._connected = True
            mirrored = self.mirror
            if mirrored:
                frame = cv2.flip(frame, 1)

            with self._cond:
                if self._latest is not None and self._latest.frame_id > self._last_consumed_id:
                    self._overwritten_frames += 1
                self._frame_id += 1
                self._latest = FramePacket(
                    frame_id=self._frame_id,
                    timestamp=ts,
                    frame_bgr=frame,
                    width=frame.shape[1],
                    height=frame.shape[0],
                    mirrored=mirrored,
                )
                self._cond.notify_all()

    def get_latest(self, last_frame_id: int = -1, timeout: float = 0.05) -> FramePacket | None:
        """Wait briefly for a frame newer than ``last_frame_id`` and return it."""
        with self._cond:
            if self._latest is None or self._latest.frame_id <= last_frame_id:
                self._cond.wait(timeout=timeout)
            pkt = self._latest
            if pkt is not None and pkt.frame_id > last_frame_id:
                self._last_consumed_id = pkt.frame_id
                return pkt
            return None
