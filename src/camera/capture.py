"""Low-latency threaded webcam capture with a latest-frame buffer.

Never queues stale frames: the inference consumer always receives the newest
available camera image with a monotonic timestamp.
"""

from __future__ import annotations

import collections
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


def enumerate_cameras(
    max_index: int = 5,
    backend: str = "dshow",
    skip_indices: set[int] | None = None,
) -> list[CameraDeviceInfo]:
    """Probe available webcam indices safely without touching active indices."""
    found: list[CameraDeviceInfo] = []
    flag = _backend_flag(backend)
    skip = skip_indices or set()
    for idx in range(max_index):
        if idx in skip:
            continue
        cap = None
        try:
            cap = cv2.VideoCapture(idx, flag)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                found.append(CameraDeviceInfo(index=idx, name=f"Camera {idx} ({w}x{h})", width=w, height=h))
        except Exception as exc:
            log.debug("Camera probe failed for index %d: %s", idx, exc)
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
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
        self._cap_lock = threading.Lock()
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
        # Sliding window of (ok: bool) outcomes for accurate recent drop ratios.
        self._recent_reads: collections.deque[bool] = collections.deque(maxlen=60)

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

    def recent_read_counts(self) -> tuple[int, int]:
        """Return ``(dropped_count, total_count)`` over the recent capture window."""
        with self._cond:
            total = len(self._recent_reads)
            dropped = sum(1 for ok in self._recent_reads if not ok)
            return dropped, max(1, total)

    def _open_camera(self) -> cv2.VideoCapture | None:
        b_low = self.backend.lower()
        backends = [b_low]
        if sys.platform == "win32":
            if b_low == "dshow":
                backends.append("msmf")
            elif b_low == "msmf":
                backends.append("dshow")
        if "any" not in backends:
            backends.append("any")

        for bname in backends:
            flag = _backend_flag(bname)
            cap = None
            try:
                cap = cv2.VideoCapture(self.device_index, flag)
            except Exception as exc:
                self._last_error = str(exc)
                continue
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
            # Negotiate MJPG when available so Windows webcams reach full 30-60 FPS
            # instead of clamping to 10-15 FPS over uncompressed YUY2.
            if self.fps >= 30:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            # 0.75 enables auto exposure on Windows DirectShow; 0.25 requests manual.
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if self.auto_exposure else 0.25)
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
        cap = self._open_camera()
        with self._cap_lock:
            self._cap = cap
        self._connected = cap is not None
        self._thread = threading.Thread(target=self._capture_loop, name="AetherCapture", daemon=True)
        self._thread.start()
        return self._connected

    def stop(self) -> None:
        """Cleanly stop capture thread and release camera handle without racing read()."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=2.5)
            if thread.is_alive():
                # Never call cap.release() concurrently while C++ cap.read() is still
                # executing in the capture thread; let the loop release it on exit.
                log.warning("Camera capture thread did not exit within 2.5s; deferring device release.")
                self._connected = False
                return
        with self._cap_lock:
            cap = self._cap
            self._cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        with self._cond:
            self._latest = None
        self._connected = False
        log.info("Camera capture stopped.")

    def configure_device(
        self,
        device_index: int | None = None,
        backend: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        mirror: bool | None = None,
        auto_exposure: bool | None = None,
    ) -> None:
        restart_needed = False
        if device_index is not None and int(device_index) != self.device_index:
            self.device_index = int(device_index)
            restart_needed = True
        if backend is not None and str(backend).lower() != self.backend.lower():
            self.backend = str(backend).lower()
            restart_needed = True
        if width is not None and int(width) != self.width:
            self.width = int(width)
            restart_needed = True
        if height is not None and int(height) != self.height:
            self.height = int(height)
            restart_needed = True
        if fps is not None and int(fps) != self.fps:
            self.fps = int(fps)
            restart_needed = True
        if auto_exposure is not None and bool(auto_exposure) != self.auto_exposure:
            self.auto_exposure = bool(auto_exposure)
            restart_needed = True
        if mirror is not None:
            self.mirror = bool(mirror)

        if restart_needed and self._thread is not None:
            self.stop()
            self.start()

    def _release_cap(self, cap: cv2.VideoCapture | None) -> None:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        try:
            while not self._stop_event.is_set():
                with self._cap_lock:
                    cap = self._cap
                if cap is None or not cap.isOpened():
                    self._connected = False
                    if self._stop_event.wait(self.reconnect_interval_s):
                        break
                    new_cap = self._open_camera()
                    with self._cap_lock:
                        if self._stop_event.is_set():
                            self._release_cap(new_cap)
                            break
                        self._cap = new_cap
                    self._connected = new_cap is not None
                    consecutive_failures = 0
                    continue

                ok, frame = cap.read()
                ts = time.monotonic()
                if not ok or frame is None or frame.size == 0:
                    self._dropped_reads += 1
                    consecutive_failures += 1
                    with self._cond:
                        self._recent_reads.append(False)
                    if consecutive_failures >= 15:
                        log.warning(
                            "Camera %d disconnected after %d failed reads; reconnecting.",
                            self.device_index,
                            consecutive_failures,
                        )
                        self._connected = False
                        self._last_error = "Camera stream interrupted; attempting reconnect."
                        with self._cap_lock:
                            if self._cap is cap:
                                self._cap = None
                        self._release_cap(cap)
                    else:
                        time.sleep(0.005)
                    continue

                consecutive_failures = 0
                self._connected = True
                mirrored = self.mirror
                if mirrored:
                    frame = cv2.flip(frame, 1)

                with self._cond:
                    self._recent_reads.append(True)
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
        finally:
            if self._stop_event.is_set():
                with self._cap_lock:
                    cap = self._cap
                    self._cap = None
                self._release_cap(cap)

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
