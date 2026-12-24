"""Application-aware zoom controller supporting browsers, editors, viewers, and Magnifier fallback."""

from __future__ import annotations

import ctypes
import sys

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

from ..diagnostics.logger import get_logger
from .keyboard import (
    VK_CONTROL,
    VK_LWIN,
    VK_OEM_MINUS,
    VK_OEM_PLUS,
    KeyboardController,
)
from .mouse import MouseController

log = get_logger("controllers.zoom")

# Map lowercase process executable names to their preferred zoom strategy.
_PROCESS_ZOOM_STRATEGY: dict[str, str] = {
    # Browsers — Ctrl+Wheel is ultra smooth and widely supported
    "chrome.exe": "ctrl_wheel",
    "msedge.exe": "ctrl_wheel",
    "firefox.exe": "ctrl_wheel",
    "brave.exe": "ctrl_wheel",
    "opera.exe": "ctrl_wheel",
    "vivaldi.exe": "ctrl_wheel",
    # Editors & terminals
    "code.exe": "ctrl_wheel",
    "cursor.exe": "ctrl_wheel",
    "windowsterminal.exe": "ctrl_wheel",
    "notepad++.exe": "ctrl_wheel",
    "sublime_text.exe": "ctrl_wheel",
    # PDF / document readers
    "acrord32.exe": "ctrl_wheel",
    "acrobat.exe": "ctrl_wheel",
    "sumatrapdf.exe": "ctrl_wheel",
    "foxitpdfreader.exe": "ctrl_wheel",
    "winword.exe": "ctrl_wheel",
    "excel.exe": "ctrl_wheel",
    "powerpnt.exe": "ctrl_wheel",
    # File Explorer & image viewers
    "explorer.exe": "ctrl_wheel",
    "photos.exe": "ctrl_wheel",
    "microsoft.photos.exe": "ctrl_wheel",
    "mspaint.exe": "ctrl_wheel",
    "irfanview.exe": "ctrl_plus_minus",
    "i_view64.exe": "ctrl_plus_minus",
    "i_view32.exe": "ctrl_plus_minus",
    "paintdotnet.exe": "ctrl_wheel",
    "gimp-2.10.exe": "ctrl_wheel",
    "gimp-3.exe": "ctrl_wheel",
    "gimp-3.0.exe": "ctrl_wheel",
    "blender.exe": "ctrl_wheel",
}


def get_foreground_process_name() -> str:
    """Return lowercase executable name of the active foreground window, or empty string."""
    if sys.platform != "win32" or psutil is None:
        return ""
    try:
        from ctypes import wintypes

        from ._win32 import user32

        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return ""
        return psutil.Process(pid.value).name().lower()
    except Exception:
        return ""


class ZoomController:
    """Dispatches zoom steps using the best strategy for the focused Windows app."""

    def __init__(
        self,
        keyboard: KeyboardController,
        mouse: MouseController,
        use_magnifier_fallback: bool = False,
        simulation: bool = False,
        mode: str = "shortcut",
    ) -> None:
        self.keyboard = keyboard
        self.mouse = mouse
        self.use_magnifier_fallback = bool(use_magnifier_fallback)
        self.simulation = bool(simulation)
        self.mode = str(mode or "shortcut").lower()
        self.last_strategy = "ctrl_wheel"
        self.last_process = ""

    def zoom(self, steps: int) -> str:
        """Apply integer zoom steps (+ zoom in, - zoom out). Returns strategy used."""
        if steps == 0:
            return self.last_strategy

        # Clamp single-frame burst to prevent runaway zooming
        steps = max(-5, min(5, int(steps)))
        proc = "" if self.simulation else get_foreground_process_name()
        self.last_process = proc

        if self.mode in ("ctrl_wheel", "ctrl_plus_minus", "magnifier"):
            strategy = self.mode
        else:
            strategy = _PROCESS_ZOOM_STRATEGY.get(proc)
            if strategy is None:
                strategy = "magnifier" if self.use_magnifier_fallback else "ctrl_wheel"
        self.last_strategy = strategy

        if strategy == "ctrl_plus_minus":
            vk = VK_OEM_PLUS if steps > 0 else VK_OEM_MINUS
            for _ in range(abs(steps)):
                self.keyboard.send_combo((VK_CONTROL, vk))
        elif strategy == "magnifier":
            vk = VK_OEM_PLUS if steps > 0 else VK_OEM_MINUS
            for _ in range(abs(steps)):
                self.keyboard.send_combo((VK_LWIN, vk))
        else:
            self.keyboard.send_ctrl_wheel(steps, self.mouse)

        log.debug("Zoom steps=%d proc=%s strategy=%s", steps, proc or "unknown", strategy)
        return strategy
