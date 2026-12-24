"""Benchmark AETHER preprocessing, MediaPipe inference, and gesture FSM latency.

Run with:
    .\\.venv\\Scripts\\python.exe scripts\\benchmark.py --frames 60
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera.preprocessing import FramePreprocessor
from src.camera.quality_monitor import CameraQualityMonitor
from src.gestures.gesture_engine import GestureEngine
from src.tracking.hand_tracker import HandTracker
from tests.fixtures import make_detection, make_result


def _stats(values_ms: list[float]) -> tuple[float, float, float]:
    s = sorted(values_ms)
    med = statistics.median(s)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    mean = statistics.fmean(s)
    return mean, med, p95


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark AETHER local pipeline latency.")
    parser.add_argument("--frames", type=int, default=40, help="Number of benchmark frames.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--with-webcam", action="store_true", help="Benchmark against live camera index 0.")
    args = parser.parse_args()

    print(f"AETHER Benchmark ({args.frames} frames @ {args.width}x{args.height})")
    print("-" * 64)

    # Synthetic textured frame (well-lit vs dark) for preprocessing benchmarks
    rng = np.random.default_rng(0)
    bright_frame = np.clip(rng.normal(130, 35, (args.height, args.width, 3)), 0, 255).astype(np.uint8)
    dark_frame = np.clip(rng.normal(45, 18, (args.height, args.width, 3)), 0, 255).astype(np.uint8)

    pre_adaptive = FramePreprocessor({"enabled": True, "mode": "adaptive", "gamma_correction": True})
    pre_force_all = FramePreprocessor({"enabled": True, "mode": "force", "gamma_correction": True, "denoise": True, "sharpen": True})
    qm = CameraQualityMonitor()

    # 1. Preprocessing benchmark
    for label, pre, frame in (
        ("Preprocess adaptive (bright)", pre_adaptive, bright_frame),
        ("Preprocess adaptive (dark)", pre_adaptive, dark_frame),
        ("Preprocess force all (dark)", pre_force_all, dark_frame),
    ):
        times = []
        for _ in range(args.frames):
            t0 = time.perf_counter()
            pre.process(frame)
            times.append((time.perf_counter() - t0) * 1000.0)
        mean, med, p95 = _stats(times)
        print(f"{label:32s}: mean={mean:5.2f}ms  med={med:5.2f}ms  p95={p95:5.2f}ms")

    # 2. Quality monitor benchmark
    q_times = []
    for i in range(args.frames):
        t0 = time.perf_counter()
        qm.evaluate_frame(bright_frame, timestamp=i * 0.033)
        q_times.append((time.perf_counter() - t0) * 1000.0)
    q_mean, q_med, q_p95 = _stats(q_times)
    print(f"{'Quality monitor':32s}: mean={q_mean:5.2f}ms  med={q_med:5.2f}ms  p95={q_p95:5.2f}ms")

    # 3. GestureEngine FSM benchmark (synthetic landmarks)
    eng = GestureEngine()
    g_times = []
    for i in range(max(100, args.frames)):
        t = i * 0.033
        pose = "pinch_index" if (i % 10 in (4, 5, 6)) else "point"
        res = make_result([make_detection(pose, t, center=(0.4 + 0.002 * (i % 50), 0.5))], t, frame_id=i)
        t0 = time.perf_counter()
        eng.process(res)
        g_times.append((time.perf_counter() - t0) * 1000.0)
    g_mean, g_med, g_p95 = _stats(g_times)
    print(f"{'Gesture FSM + normalization':32s}: mean={g_mean:5.3f}ms  med={g_med:5.3f}ms  p95={g_p95:5.3f}ms")

    # 4. MediaPipe HandLandmarker inference benchmark
    tracker = HandTracker({"model_path": "models/hand_landmarker.task", "running_mode": "VIDEO"})
    if not tracker.initialize():
        print(f"SKIP MediaPipe inference: {tracker.init_error}")
        return 0

    cap = None
    if args.with_webcam:
        import cv2

        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Webcam unavailable; using synthetic frame for inference benchmark.")
            cap = None

    inf_times = []
    ts = time.monotonic()
    # Warm up 3 frames
    for _ in range(3):
        if cap is not None:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            ts = time.monotonic()
        else:
            frame = bright_frame
            ts += 0.033
        tracker.process_frame(frame, ts, 0)

    for i in range(args.frames):
        if cap is not None:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            ts = time.monotonic()
        else:
            frame = bright_frame
            ts += 0.033
        r = tracker.process_frame(frame, ts, i + 1)
        inf_times.append(r.inference_ms)

    if cap is not None:
        cap.release()
    tracker.close()

    if inf_times:
        mean, med, p95 = _stats(inf_times)
        fps_est = 1000.0 / max(mean, 1e-3)
        print(f"{'MediaPipe CPU inference':32s}: mean={mean:5.2f}ms  med={med:5.2f}ms  p95={p95:5.2f}ms  (~{fps_est:.1f} FPS)")
        total_med = med + q_med + g_med
        print(f"{'Est. processing latency (med)':32s}: {total_med:5.2f}ms")

    print("-" * 64)
    print("Note: End-to-end camera latency also depends on webcam exposure/USB transfer (~15-33ms).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
