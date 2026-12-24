"""Configuration loading, validation, deep merging, and profile persistence."""

from __future__ import annotations

import copy
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

_log = logging.getLogger("aether.config")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _detect_resource_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return PROJECT_ROOT


def _detect_user_data_dir() -> Path:
    if getattr(sys, "frozen", False):
        if sys.platform == "win32":
            base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
            if base:
                return Path(base) / "AETHER"
        return Path.home() / ".aether"
    return PROJECT_ROOT


RESOURCE_DIR = _detect_resource_dir()
USER_DATA_DIR = _detect_user_data_dir()

CONFIG_DIR = RESOURCE_DIR / "config"
USER_CONFIG_DIR = USER_DATA_DIR / "config"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.json"
GESTURE_PROFILES_PATH = CONFIG_DIR / "gesture_profiles.json"
CAMERA_PROFILES_PATH = CONFIG_DIR / "camera_profiles.json"
USER_PROFILES_DIR = USER_CONFIG_DIR / "user_profiles"
ACTIVE_PROFILE_PATH = USER_CONFIG_DIR / "active_profile.json"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict combining ``base`` and ``override`` recursively."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file as a dictionary."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write a dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Clamp critical numeric/structural invariants so corrupt configs cannot break runtime."""
    out = copy.deepcopy(cfg)

    cam = out.setdefault("camera", {})
    if isinstance(cam, dict):
        cam["device_index"] = max(0, int(cam.get("device_index", 0)))
        cam["width"] = max(160, int(cam.get("width", 640)))
        cam["height"] = max(120, int(cam.get("height", 480)))
        cam["fps"] = max(1, min(120, int(cam.get("fps", 30))))
        cam["buffer_size"] = max(1, int(cam.get("buffer_size", 1)))

    cur = out.setdefault("cursor", {})
    if isinstance(cur, dict):
        mode = str(cur.get("mode", "absolute")).lower()
        cur["mode"] = mode if mode in ("absolute", "relative") else "absolute"
        cur["sensitivity"] = max(0.2, min(4.0, float(cur.get("sensitivity", 1.0))))
        cur["dead_zone_px"] = max(0.0, min(20.0, float(cur.get("dead_zone_px", 1.6))))
        ar = cur.get("active_region")
        if isinstance(ar, dict):
            xmin = max(0.0, min(0.9, float(ar.get("x_min", 0.14))))
            ymin = max(0.0, min(0.9, float(ar.get("y_min", 0.14))))
            xmax = max(xmin + 0.05, min(1.0, float(ar.get("x_max", 0.86))))
            ymax = max(ymin + 0.05, min(1.0, float(ar.get("y_max", 0.86))))
            cur["active_region"] = {"x_min": xmin, "y_min": ymin, "x_max": xmax, "y_max": ymax}
        sm = cur.get("smoothing")
        if isinstance(sm, dict):
            sm["min_cutoff"] = max(0.01, float(sm.get("min_cutoff", 1.1)))
            sm["beta"] = max(0.0, float(sm.get("beta", 0.045)))
            sm["d_cutoff"] = max(0.01, float(sm.get("d_cutoff", 1.0)))

    gst = out.setdefault("gestures", {})
    if isinstance(gst, dict):
        pinch = gst.get("pinch")
        if isinstance(pinch, dict):
            ia = max(0.10, min(0.70, float(pinch.get("index_activate_ratio", 0.34))))
            ir = max(ia + 0.06, min(0.90, float(pinch.get("index_release_ratio", 0.46))))
            ma = max(0.10, min(0.70, float(pinch.get("middle_activate_ratio", 0.36))))
            mr = max(ma + 0.06, min(0.90, float(pinch.get("middle_release_ratio", 0.48))))
            pinch["index_activate_ratio"] = ia
            pinch["index_release_ratio"] = ir
            pinch["middle_activate_ratio"] = ma
            pinch["middle_release_ratio"] = mr
        zoom = gst.get("zoom")
        if isinstance(zoom, dict):
            zoom["step_ratio"] = max(0.02, float(zoom.get("step_ratio", 0.06)))

    saf = out.setdefault("safety", {})
    if isinstance(saf, dict):
        saf["watchdog_timeout_s"] = max(0.2, float(saf.get("watchdog_timeout_s", 0.75)))
        saf["auto_pause_on_tracking_loss_s"] = max(0.0, float(saf.get("auto_pause_on_tracking_loss_s", 3.0)))

    return out


def save_active_override(override: dict[str, Any], path: Path | None = None) -> None:
    """Persist user overrides into ``active_profile.json`` merged with any existing overrides."""
    target = path or ACTIVE_PROFILE_PATH
    existing: dict[str, Any] = {}
    if target.exists():
        try:
            existing = load_json(target)
        except Exception as exc:
            _log.warning("Resetting unreadable active profile %s: %s", target, exc)
    merged = deep_merge(existing, override)
    save_json(target, merged)


def clear_active_override(path: Path | None = None) -> None:
    """Remove saved user override file so defaults take effect on next load."""
    target = path or ACTIVE_PROFILE_PATH
    target.unlink(missing_ok=True)


def load_config(
    config_path: Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load default config, apply active user override if present, and optional overrides."""
    path = config_path or DEFAULT_CONFIG_PATH
    cfg = load_json(path)
    if ACTIVE_PROFILE_PATH.exists() and config_path is None:
        try:
            active_override = load_json(ACTIVE_PROFILE_PATH)
            cfg = deep_merge(cfg, active_override)
        except Exception as exc:
            _log.warning("Ignoring unreadable active profile %s: %s", ACTIVE_PROFILE_PATH, exc)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return validate_config(cfg)


def load_gesture_profiles() -> dict[str, dict[str, Any]]:
    """Return named preset gesture profiles."""
    if not GESTURE_PROFILES_PATH.exists():
        return {}
    data = load_json(GESTURE_PROFILES_PATH)
    return dict(data.get("profiles", {}))


def load_camera_profiles() -> dict[str, dict[str, Any]]:
    """Return named preset camera profiles."""
    if not CAMERA_PROFILES_PATH.exists():
        return {}
    data = load_json(CAMERA_PROFILES_PATH)
    return dict(data.get("profiles", {}))


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a read-only resource path relative to RESOURCE_DIR if not already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else RESOURCE_DIR / p


def resolve_user_path(relative_or_abs: str | Path) -> Path:
    """Resolve a writable user-data path relative to USER_DATA_DIR if not already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else USER_DATA_DIR / p
