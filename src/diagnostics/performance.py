"""Rolling latency, FPS, dropped-frame, and memory diagnostics."""

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


@dataclass(slots=True)
class LatencySnapshot:
    """Aggregated performance metrics distinguishing each pipeline stage."""

    fps: float = 0.0
    capture_fps: float = 0.0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    gesture_ms: float = 0.0
    dispatch_ms: float = 0.0
    processing_ms: float = 0.0
    end_to_end_median_ms: float = 0.0
    end_to_end_p95_ms: float = 0.0
    dropped_frames: int = 0
    total_frames: int = 0
    memory_mb: float = 0.0


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


class PerformanceMonitor:
    """Thread-safe rolling metrics collector."""

    def __init__(self, window_size: int = 90) -> None:
        self._lock = threading.Lock()
        self._window = max(10, window_size)
        self._preprocess: collections.deque[float] = collections.deque(maxlen=self._window)
        self._inference: collections.deque[float] = collections.deque(maxlen=self._window)
        self._gesture: collections.deque[float] = collections.deque(maxlen=self._window)
        self._dispatch: collections.deque[float] = collections.deque(maxlen=self._window)
        self._processing: collections.deque[float] = collections.deque(maxlen=self._window)
        self._e2e: collections.deque[float] = collections.deque(maxlen=self._window)
        self._frame_times: collections.deque[float] = collections.deque(maxlen=self._window)
        self._capture_times: collections.deque[float] = collections.deque(maxlen=self._window)
        self._dropped_frames = 0
        self._total_frames = 0
        self._proc = psutil.Process() if psutil is not None else None
        self._last_mem_time = 0.0
        self._last_mem_mb = 0.0

    def record_capture(self, timestamp: float, dropped: bool = False) -> None:
        with self._lock:
            self._total_frames += 1
            if dropped:
                self._dropped_frames += 1
            else:
                self._capture_times.append(timestamp)

    def record_dropped(self, count: int = 1) -> None:
        with self._lock:
            self._dropped_frames += count

    def record_pipeline(
        self,
        capture_timestamp: float,
        preprocess_ms: float,
        inference_ms: float,
        gesture_ms: float,
        dispatch_ms: float,
        done_timestamp: float | None = None,
    ) -> None:
        now = time.monotonic() if done_timestamp is None else done_timestamp
        processing_ms = preprocess_ms + inference_ms + gesture_ms + dispatch_ms
        e2e_ms = max(processing_ms, (now - capture_timestamp) * 1000.0)
        with self._lock:
            self._preprocess.append(preprocess_ms)
            self._inference.append(inference_ms)
            self._gesture.append(gesture_ms)
            self._dispatch.append(dispatch_ms)
            self._processing.append(processing_ms)
            self._e2e.append(e2e_ms)
            self._frame_times.append(now)

    def _compute_fps(self, times: collections.deque[float]) -> float:
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        if span <= 1e-6:
            return 0.0
        return (len(times) - 1) / span

    def snapshot(self) -> LatencySnapshot:
        with self._lock:
            fps = self._compute_fps(self._frame_times)
            cap_fps = self._compute_fps(self._capture_times)
            pre = _median(list(self._preprocess))
            inf = _median(list(self._inference))
            ges = _median(list(self._gesture))
            dis = _median(list(self._dispatch))
            proc_ms = _median(list(self._processing))
            e2e_list = list(self._e2e)
            e2e_med = _median(e2e_list)
            e2e_p95 = _percentile(e2e_list, 95.0)
            dropped = self._dropped_frames
            total = self._total_frames

        now = time.monotonic()
        mem_mb = self._last_mem_mb
        if self._proc is not None and (now - self._last_mem_time) > 1.0:
            try:
                mem_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
                self._last_mem_mb = mem_mb
                self._last_mem_time = now
            except Exception:
                pass

        return LatencySnapshot(
            fps=fps,
            capture_fps=cap_fps,
            preprocess_ms=pre,
            inference_ms=inf,
            gesture_ms=ges,
            dispatch_ms=dis,
            processing_ms=proc_ms,
            end_to_end_median_ms=e2e_med,
            end_to_end_p95_ms=e2e_p95,
            dropped_frames=dropped,
            total_frames=total,
            memory_mb=mem_mb,
        )

    def reset(self) -> None:
        with self._lock:
            self._preprocess.clear()
            self._inference.clear()
            self._gesture.clear()
            self._dispatch.clear()
            self._processing.clear()
            self._e2e.clear()
            self._frame_times.clear()
            self._capture_times.clear()
            self._dropped_frames = 0
            self._total_frames = 0
