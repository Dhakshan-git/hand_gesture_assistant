"""Adaptive lightweight frame preprocessing for low-light/noisy webcams.

In ``adaptive`` mode filters only engage when frame brightness or contrast
actually requires correction, avoiding unnecessary CPU overhead and artifacts
on well-lit cameras.
"""

from __future__ import annotations

import math
import threading
from typing import Any

import cv2
import numpy as np


class FramePreprocessor:
    """Applies optional gamma correction, CLAHE, mild denoising, and sharpening."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._lock = threading.Lock()
        self._gamma_lut_cache: dict[int, np.ndarray] = {}
        self.last_applied_ops: list[str] = []
        self.last_brightness: float | None = None
        self.last_sharpness: float | None = None
        self._apply_config(config or {})

    def _apply_config(self, cfg: dict[str, Any]) -> None:
        self.enabled = bool(cfg.get("enabled", True))
        self.mode = str(cfg.get("mode", "adaptive"))  # "off", "adaptive", "force"
        self.clahe_clip_limit = float(cfg.get("clahe_clip_limit", 2.0))
        grid = int(cfg.get("clahe_tile_grid", 8))
        self.clahe_tile_grid = max(2, grid)
        self.gamma_correction = bool(cfg.get("gamma_correction", True))
        self.gamma_target_brightness = float(cfg.get("gamma_target_brightness", 115.0))
        self.denoise = bool(cfg.get("denoise", False))
        self.sharpen = bool(cfg.get("sharpen", False))
        self.sharpen_strength = float(cfg.get("sharpen_strength", 0.4))
        self.roi_enabled = bool(cfg.get("roi_enabled", False))
        self.roi_padding = float(cfg.get("roi_padding", 0.25))
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=(self.clahe_tile_grid, self.clahe_tile_grid),
        )
        self._gamma_lut_cache.clear()

    def _get_gamma_lut(self, gamma: float) -> np.ndarray:
        key = int(round(gamma * 20.0))
        lut = self._gamma_lut_cache.get(key)
        if lut is None:
            g = max(0.35, min(2.5, key / 20.0))
            inv_g = 1.0 / g
            lut = np.array([((i / 255.0) ** inv_g) * 255 for i in range(256)], dtype=np.uint8)
            self._gamma_lut_cache[key] = lut
        return lut

    def update_config(self, config: dict[str, Any]) -> None:
        with self._lock:
            self._apply_config(config)

    def _enhance_region(
        self,
        region_bgr: np.ndarray,
        brightness: float,
        sharpness: float,
        force: bool,
    ) -> tuple[np.ndarray, list[str]]:
        out = region_bgr
        ops: list[str] = []

        needs_gamma = force or (brightness < 82.0 or brightness > 195.0)
        needs_clahe = force or (brightness < 95.0 or brightness > 185.0)
        needs_denoise = self.denoise and (force or brightness < 65.0)
        needs_sharpen = self.sharpen and (force or sharpness < 55.0)

        if self.gamma_correction and needs_gamma and brightness > 1.0:
            # Compute gamma to push average luminance gently toward target
            target = max(60.0, min(180.0, self.gamma_target_brightness))
            ratio = math.log(target / 255.0) / math.log(max(5.0, min(250.0, brightness)) / 255.0)
            gamma = float(np.clip(1.0 / max(0.25, ratio), 0.55, 1.85))
            if abs(gamma - 1.0) > 0.08:
                lut = self._get_gamma_lut(gamma)
                out = cv2.LUT(out, lut)
                ops.append(f"gamma({gamma:.2f})")

        if needs_clahe:
            ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            y = self._clahe.apply(y)
            out = cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)
            ops.append("clahe")

        if needs_denoise:
            out = cv2.bilateralFilter(out, d=5, sigmaColor=32, sigmaSpace=32)
            ops.append("denoise")

        if needs_sharpen and self.sharpen_strength > 0.01:
            blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
            alpha = 1.0 + self.sharpen_strength
            out = cv2.addWeighted(out, alpha, blurred, -self.sharpen_strength, 0)
            ops.append("sharpen")

        return out, ops

    def process(
        self,
        frame_bgr: np.ndarray,
        brightness: float | None = None,
        sharpness: float | None = None,
        roi_box: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray:
        """Return processed BGR frame (may be the original reference if bypassed)."""
        with self._lock:
            self.last_applied_ops = []
            step = 4 if max(frame_bgr.shape[:2]) >= 640 else 2
            if brightness is None or sharpness is None:
                small = frame_bgr[::step, ::step]
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if brightness is None:
                    brightness = float(np.mean(gray))
                if sharpness is None:
                    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            self.last_brightness = brightness
            self.last_sharpness = sharpness

            if not self.enabled or self.mode == "off":
                return frame_bgr

            force = self.mode == "force"
            if self.roi_enabled and roi_box is not None:
                rx, ry, rw, rh = roi_box
                h, w = frame_bgr.shape[:2]
                x1 = max(0, min(w - 1, int(rx)))
                y1 = max(0, min(h - 1, int(ry)))
                x2 = max(x1 + 1, min(w, x1 + int(rw)))
                y2 = max(y1 + 1, min(h, y1 + int(rh)))
                enhanced, ops = self._enhance_region(frame_bgr[y1:y2, x1:x2], brightness, sharpness, force)
                if ops:
                    out = frame_bgr.copy()
                    out[y1:y2, x1:x2] = enhanced
                    self.last_applied_ops = ops + ["roi"]
                    return out
                return frame_bgr

            out, ops = self._enhance_region(frame_bgr, brightness, sharpness, force)
            self.last_applied_ops = ops
            return out

    @staticmethod
    def compute_roi(
        landmarks: np.ndarray,
        frame_w: int,
        frame_h: int,
        padding: float = 0.25,
    ) -> tuple[int, int, int, int]:
        """Compute clamped pixel ROI box around normalized hand landmarks."""
        xs = landmarks[:, 0] * frame_w
        ys = landmarks[:, 1] * frame_h
        x_min, x_max = float(np.min(xs)), float(np.max(xs))
        y_min, y_max = float(np.min(ys)), float(np.max(ys))
        bw = max(64.0, x_max - x_min)
        bh = max(64.0, y_max - y_min)
        pad = max(bw, bh) * padding
        rx1 = max(0, int(x_min - pad))
        ry1 = max(0, int(y_min - pad))
        rx2 = min(frame_w, int(x_max + pad))
        ry2 = min(frame_h, int(y_max + pad))
        return (rx1, ry1, max(1, rx2 - rx1), max(1, ry2 - ry1))
