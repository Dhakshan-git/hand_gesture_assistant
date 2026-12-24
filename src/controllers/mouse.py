"""Low-latency Windows SendInput mouse controller with simulation/mock support."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from abc import ABC, abstractmethod

from ..diagnostics.logger import get_logger

log = get_logger("controllers.mouse")


class MouseController(ABC):
    """Abstract interface so automated tests can inject mock/recording controllers."""

    @abstractmethod
    def move_to(self, x: int, y: int) -> None: ...

    @abstractmethod
    def left_down(self) -> None: ...

    @abstractmethod
    def left_up(self) -> None: ...

    @abstractmethod
    def left_click(self) -> None: ...

    @abstractmethod
    def double_click(self) -> None: ...

    @abstractmethod
    def right_click(self) -> None: ...

    @abstractmethod
    def scroll(self, dx: int, dy: int) -> None: ...

    @abstractmethod
    def release_all(self) -> None: ...

    @abstractmethod
    def get_position(self) -> tuple[int, int]: ...


# Win32 SendInput structures (64-bit safe, shared with keyboard controller)
if sys.platform == "win32":
    from ._win32 import (
        INPUT,
        INPUT_MOUSE,
        MOUSEEVENTF_ABSOLUTE,
        MOUSEEVENTF_HWHEEL,
        MOUSEEVENTF_LEFTDOWN,
        MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_MOVE,
        MOUSEEVENTF_RIGHTDOWN,
        MOUSEEVENTF_RIGHTUP,
        MOUSEEVENTF_VIRTUALDESK,
        MOUSEEVENTF_WHEEL,
        MOUSEINPUT,
        POINT,
        SM_CXVIRTUALSCREEN,
        SM_CYVIRTUALSCREEN,
        SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN,
        ULONG_PTR,
        WHEEL_DELTA,
        _INPUT_UNION,
        user32 as _user32,
    )


class SendInputMouseController(MouseController):
    """Native Windows SendInput mouse driver with multi-monitor virtual desktop support."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._left_held = False
        self._right_held = False
        self._last_pos: tuple[int, int] | None = None
        self._virtual_cache: tuple[float, int, int, int, int] = (0.0, 0, 0, 1920, 1080)

    def _send(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> None:
        if sys.platform != "win32":
            return
        # mouseData is DWORD (unsigned 32-bit); preserve signed scroll delta via mask
        inp = INPUT()
        inp.type = INPUT_MOUSE
        inp.mi.dx = int(dx)
        inp.mi.dy = int(dy)
        inp.mi.mouseData = int(data) & 0xFFFFFFFF
        inp.mi.dwFlags = int(flags)
        inp.mi.time = 0
        inp.mi.dwExtraInfo = 0
        sent = _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent != 1:
            log.debug(
                "SendInput returned %d (flags=0x%x, err=%d); target may be elevated/UIPI protected.",
                sent,
                flags,
                ctypes.get_last_error(),
            )

    def _to_virtual_abs(self, x: int, y: int) -> tuple[int, int]:
        now = time.monotonic()
        cached_at, vx, vy, vw, vh = self._virtual_cache
        if (now - cached_at) > 2.0:
            vx = int(_user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
            vy = int(_user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
            vw = max(1, int(_user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)) - 1)
            vh = max(1, int(_user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)) - 1)
            self._virtual_cache = (now, vx, vy, vw, vh)
        nx = int(round((x - vx) * 65535.0 / vw))
        ny = int(round((y - vy) * 65535.0 / vh))
        nx = max(0, min(65535, nx))
        ny = max(0, min(65535, ny))
        return nx, ny

    def move_to(self, x: int, y: int) -> None:
        pos = (int(x), int(y))
        with self._lock:
            if pos == self._last_pos:
                return
            self._last_pos = pos
            if sys.platform != "win32":
                return
            nx, ny = self._to_virtual_abs(pos[0], pos[1])
            self._send(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, nx, ny)

    def left_down(self) -> None:
        with self._lock:
            if not self._left_held:
                self._send(MOUSEEVENTF_LEFTDOWN)
                self._left_held = True

    def left_up(self) -> None:
        with self._lock:
            if self._left_held:
                self._send(MOUSEEVENTF_LEFTUP)
                self._left_held = False

    def left_click(self) -> None:
        with self._lock:
            if self._left_held:
                log.debug("Ignoring left_click while left button is actively held (drag).")
                return
            self._send(MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.012)
            self._send(MOUSEEVENTF_LEFTUP)
            self._left_held = False

    def double_click(self) -> None:
        with self._lock:
            if self._left_held:
                log.debug("Ignoring double_click while left button is actively held (drag).")
                return
            self._send(MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.010)
            self._send(MOUSEEVENTF_LEFTUP)
            time.sleep(0.045)
            self._send(MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.010)
            self._send(MOUSEEVENTF_LEFTUP)
            self._left_held = False

    def right_click(self) -> None:
        with self._lock:
            self._send(MOUSEEVENTF_RIGHTDOWN)
            time.sleep(0.012)
            self._send(MOUSEEVENTF_RIGHTUP)
            self._right_held = False

    def scroll(self, dx: int, dy: int) -> None:
        with self._lock:
            if dy != 0:
                self._send(MOUSEEVENTF_WHEEL, data=int(dy) * WHEEL_DELTA)
            if dx != 0:
                self._send(MOUSEEVENTF_HWHEEL, data=int(dx) * WHEEL_DELTA)

    def release_all(self) -> None:
        with self._lock:
            if self._left_held:
                self._send(MOUSEEVENTF_LEFTUP)
                self._left_held = False
            if self._right_held:
                self._send(MOUSEEVENTF_RIGHTUP)
                self._right_held = False

    def get_position(self) -> tuple[int, int]:
        if sys.platform != "win32":
            return self._last_pos or (0, 0)
        pt = POINT()
        if _user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
        return self._last_pos or (0, 0)

    @property
    def left_held(self) -> bool:
        return self._left_held


class SimulationMouseController(MouseController):
    """Non-destructive controller that logs intended mouse actions without OS input."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[tuple[str, tuple]] = []
        self._pos = (960, 540)
        self._left_held = False

    def move_to(self, x: int, y: int) -> None:
        with self._lock:
            self._pos = (int(x), int(y))
            self.events.append(("move_to", self._pos))
            if len(self.events) > 200:
                self.events = self.events[-100:]

    def left_down(self) -> None:
        with self._lock:
            if not self._left_held:
                self._left_held = True
                self.events.append(("left_down", self._pos))
                log.info("[SIM] mouse left_down at %s", self._pos)

    def left_up(self) -> None:
        with self._lock:
            if self._left_held:
                self._left_held = False
                self.events.append(("left_up", self._pos))
                log.info("[SIM] mouse left_up at %s", self._pos)

    def left_click(self) -> None:
        with self._lock:
            if self._left_held:
                log.debug("[SIM] ignoring left_click while left button is held.")
                return
            self.events.append(("left_click", self._pos))
            log.info("[SIM] mouse left_click at %s", self._pos)

    def double_click(self) -> None:
        with self._lock:
            if self._left_held:
                log.debug("[SIM] ignoring double_click while left button is held.")
                return
            self.events.append(("double_click", self._pos))
            log.info("[SIM] mouse double_click at %s", self._pos)

    def right_click(self) -> None:
        with self._lock:
            self.events.append(("right_click", self._pos))
            log.info("[SIM] mouse right_click at %s", self._pos)

    def scroll(self, dx: int, dy: int) -> None:
        with self._lock:
            self.events.append(("scroll", (int(dx), int(dy))))
            log.debug("[SIM] mouse scroll dx=%d dy=%d", dx, dy)

    def release_all(self) -> None:
        with self._lock:
            if self._left_held:
                self._left_held = False
                self.events.append(("release_all", self._pos))
                log.info("[SIM] mouse release_all at %s", self._pos)

    def get_position(self) -> tuple[int, int]:
        with self._lock:
            return self._pos

    @property
    def left_held(self) -> bool:
        with self._lock:
            return self._left_held
