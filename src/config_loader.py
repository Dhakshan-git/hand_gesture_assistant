"""Configuration loading, deep merging, and profile persistence."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.json"
GESTURE_PROFILES_PATH = CONFIG_DIR / "gesture_profiles.json"
CAMERA_PROFILES_PATH = CONFIG_DIR / "camera_profiles.json"
USER_PROFILES_DIR = CONFIG_DIR / "user_profiles"
ACTIVE_PROFILE_PATH = CONFIG_DIR / "active_profile.json"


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
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    tmp.replace(path)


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
        except Exception:
            pass
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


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
    """Resolve a path relative to PROJECT_ROOT if not already absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
