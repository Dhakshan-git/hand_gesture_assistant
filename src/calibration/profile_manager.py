"""Save, load, list, and delete local calibration profiles."""

from __future__ import annotations

import re
from pathlib import Path

from ..config_loader import USER_PROFILES_DIR, load_json, save_json
from .hand_profile import HandCalibrationProfile


def safe_profile_stem(name: str) -> str:
    """Return the sanitized filesystem stem used to store ``name``."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "user_profile"


class ProfileManager:
    """Manages JSON calibration profiles stored strictly locally."""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory or USER_PROFILES_DIR
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, name: str) -> Path:
        return self.directory / f"{safe_profile_stem(name)}.json"

    def save(self, profile: HandCalibrationProfile) -> Path:
        path = self.path_for(profile.name)
        save_json(path, profile.to_dict())
        return path

    def load(self, name: str) -> HandCalibrationProfile:
        path = self.path_for(name)
        if not path.exists():
            raise FileNotFoundError(f"Profile '{name}' not found at {path}")
        return HandCalibrationProfile.from_dict(load_json(path))

    def list_profiles(self) -> list[str]:
        if not self.directory.exists():
            return []
        return sorted(p.stem for p in self.directory.glob("*.json"))

    def delete(self, name: str) -> bool:
        path = self.path_for(name)
        if path.exists():
            path.unlink()
            return True
        return False
