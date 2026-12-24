"""Tests for coordinate mapping, multi-monitor bounds, DPI metadata, and pinch anchor stabilization."""

from __future__ import annotations

from src.mathematics.coordinate_mapping import (
    ActiveRegion,
    CoordinateMapper,
    MonitorInfo,
)


def test_multi_monitor_virtual_desktop_mapping() -> None:
    monitors = [
        MonitorInfo(0, "Left", -1920, 0, 1920, 1080, False, 1.25),
        MonitorInfo(1, "Primary", 0, 0, 2560, 1440, True, 1.5),
    ]
    mapper = CoordinateMapper(
        monitors=monitors,
        monitor_mode="all",
        active_region=ActiveRegion(0.0, 0.0, 1.0, 1.0),
        edge_overscan=0.0,
        dead_zone_px=0.0,
        min_cutoff=100.0,
    )
    # Far left maps to negative monitor coordinate
    x0, y0 = mapper.map_point(0.0, 0.5, timestamp=1.0)
    assert x0 == -1920
    assert abs(y0 - 720) < 5

    # Far right maps close to right edge of second monitor within 50ms
    x1, _ = mapper.map_point(1.0, 0.5, timestamp=1.05)
    assert x1 >= 2540


def test_mirror_option_flips_horizontal_when_requested() -> None:
    mon = [MonitorInfo(0, "Primary", 0, 0, 1000, 1000, True, 1.0)]
    mapper = CoordinateMapper(
        monitors=mon,
        active_region=ActiveRegion(0.0, 0.0, 1.0, 1.0),
        mirror=True,
        edge_overscan=0.0,
        dead_zone_px=0.0,
        min_cutoff=100.0,
    )
    x_raw, _ = mapper.map_point(0.2, 0.5, timestamp=1.0, apply_mirror=False)
    mapper.reset()
    x_mir, _ = mapper.map_point(0.2, 0.5, timestamp=1.0, apply_mirror=True)
    assert x_raw < 300
    assert x_mir > 700


def test_dead_zone_suppresses_tiny_jitter() -> None:
    mon = [MonitorInfo(0, "Primary", 0, 0, 1920, 1080, True, 1.0)]
    mapper = CoordinateMapper(monitors=mon, dead_zone_px=3.0)
    p0 = mapper.map_point(0.5000, 0.5000, timestamp=1.0)
    p1 = mapper.map_point(0.5004, 0.5003, timestamp=1.033)
    assert p0 == p1


def test_pinch_anchor_prevents_cursor_jump_on_pinch_lunge() -> None:
    mon = [MonitorInfo(0, "Primary", 0, 0, 1920, 1080, True, 1.0)]
    mapper = CoordinateMapper(
        monitors=mon,
        active_region=ActiveRegion(0.0, 0.0, 1.0, 1.0),
        edge_overscan=0.0,
        dead_zone_px=0.0,
        min_cutoff=50.0,
        pinch_anchor_history_s=0.14,
        pinch_freeze_s=0.12,
    )
    t = 1.0
    # Steady hover near target (960, 540)
    for _ in range(5):
        mapper.map_point(0.50, 0.50, timestamp=t)
        t += 0.03
    # Last 25ms index finger lunges sharply toward thumb by +40px
    mapper.map_point(0.525, 0.518, timestamp=t)
    t += 0.015
    locked = mapper.lock_pinch_anchor(t)
    assert locked is not None
    # Anchor should restore back to the calm pre-lunge target (~960, 540)
    assert abs(locked[0] - 960) < 12
    assert abs(locked[1] - 540) < 12
    # During freeze window, further jitter does not move cursor
    frozen_pos = mapper.map_point(0.60, 0.60, timestamp=t + 0.04)
    assert frozen_pos == locked
