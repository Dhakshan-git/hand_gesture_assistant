"""Low-latency Windows SendInput keyboard controller for zoom and shortcuts."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from typing import Sequence

from ..diagnostics.logger import get_logger

log = get_logger("controllers.keyboard")

# Windows Virtual-Key codes
VK_CONTROL = 0x11
VK_SHIFT = 0x10
VK_MENU = 0x12   # Alt
VK_LWIN = 0x5B
VK_ESCAPE = 0x1B
VK_OEM_PLUS = 0xBB
VK_OEM_MINUS = 0xBD
VK_ADD = 0x6B
VK_SUBTRACT = 0x6D
VK_0 = 0x30

if sys.platform == "win32":
    from ._win32 import (
        INPUT as KBD_INPUT,
        INPUT_KEYBOARD,
        KEYBDINPUT,
        KEYEVENTF_KEYUP,
        ULONG_PTR,
        user32 as _user32,
    )


class KeyboardController:
    """Sends modifier+key chords via native SendInput with safe cleanup."""

    def __init__(self, simulation: bool = False) -> None:
        self.simulation = bool(simulation)
        self._lock = threading.Lock()
        self._held_vks: set[int] = set()
        self.events: list[tuple[str, tuple[int, ...]]] = []

    def _send_vk(self, vk: int, key_up: bool = False) -> bool:
        if self.simulation or sys.platform != "win32":
            return True
        inp = KBD_INPUT()
        inp.type = INPUT_KEYBOARD
        inp.ki.wVk = int(vk)
        inp.ki.wScan = 0
        inp.ki.dwFlags = KEYEVENTF_KEYUP if key_up else 0
        inp.ki.time = 0
        inp.ki.dwExtraInfo = 0
        sent = _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(KBD_INPUT))
        if sent != 1:
            log.debug(
                "Keyboard SendInput returned %d (vk=0x%x, up=%s, err=%d); target may be elevated/UIPI protected.",
                sent,
                vk,
                key_up,
                ctypes.get_last_error(),
            )
            return False
        return True

    def key_down(self, vk: int) -> None:
        with self._lock:
            self._send_vk(vk, key_up=False)
            self._held_vks.add(int(vk))
            if self.simulation:
                self.events.append(("key_down", (int(vk),)))

    def key_up(self, vk: int) -> None:
        with self._lock:
            self._send_vk(vk, key_up=True)
            self._held_vks.discard(int(vk))
            if self.simulation:
                self.events.append(("key_up", (int(vk),)))

    def send_combo(self, vks: Sequence[int], hold_s: float = 0.01) -> None:
        """Press keys in order, wait briefly, and release in reverse order."""
        if not vks:
            return
        with self._lock:
            if self.simulation:
                self.events.append(("combo", tuple(int(v) for v in vks)))
                log.debug("[SIM] key combo %s", vks)
                return
            try:
                for vk in vks:
                    self._send_vk(vk, key_up=False)
                    self._held_vks.add(int(vk))
                if hold_s > 0:
                    time.sleep(hold_s)
            finally:
                for vk in reversed(vks):
                    self._send_vk(vk, key_up=True)
                    self._held_vks.discard(int(vk))

    def send_ctrl_wheel(self, steps: int, mouse_controller) -> None:
        """Hold Ctrl and dispatch vertical mouse wheel steps (works in browsers/PDF/VS Code)."""
        if steps == 0:
            return
        with self._lock:
            if self.simulation:
                self.events.append(("ctrl_wheel", (int(steps),)))
                log.debug("[SIM] ctrl+wheel steps=%d", steps)
                return
            try:
                self._send_vk(VK_CONTROL, key_up=False)
                self._held_vks.add(VK_CONTROL)
                time.sleep(0.008)
                mouse_controller.scroll(0, int(steps))
                time.sleep(0.008)
            finally:
                self._send_vk(VK_CONTROL, key_up=True)
                self._held_vks.discard(VK_CONTROL)

    def release_all(self) -> None:
        with self._lock:
            held = list(self._held_vks)
            self._held_vks.clear()
            for vk in held:
                self._send_vk(vk, key_up=True)
            for mod in (VK_CONTROL, VK_SHIFT, VK_MENU, VK_LWIN):
                if mod not in held:
                    self._send_vk(mod, key_up=True)
