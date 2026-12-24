"""Tests for One Euro Filter smoothing stability and fast-motion responsiveness."""

from __future__ import annotations

import numpy as np

from src.mathematics.one_euro_filter import OneEuroFilter, OneEuroFilter2D


def test_one_euro_reduces_stationary_jitter() -> None:
    rng = np.random.default_rng(123)
    raw = 500.0 + rng.normal(0.0, 6.0, size=120)
    filt = OneEuroFilter(min_cutoff=0.9, beta=0.03)
    out = [filt.filter(float(v), i * 0.033) for i, v in enumerate(raw)]
    assert np.std(out[20:]) < np.std(raw[20:]) * 0.55

    filt_prec = OneEuroFilter(min_cutoff=0.5, beta=0.01)
    out_prec = [filt_prec.filter(float(v), i * 0.033) for i, v in enumerate(raw)]
    assert np.std(out_prec[20:]) < np.std(raw[20:]) * 0.35


def test_one_euro_tracks_fast_step_without_excessive_lag() -> None:
    filt = OneEuroFilter2D(min_cutoff=1.1, beta=0.06)
    t = 0.0
    for _ in range(10):
        filt.filter(100.0, 100.0, t)
        t += 0.033
    # Jump swiftly to (900, 700)
    for _ in range(5):
        x, y = filt.filter(900.0, 700.0, t)
        t += 0.033
    assert x > 820.0
    assert y > 630.0


def test_one_euro_handles_large_time_gap_cleanly() -> None:
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    filt.filter(100.0, 1.0)
    val = filt.filter(400.0, 5.0)  # 4s pause gap
    assert val == 400.0
    assert filt.velocity == 0.0
