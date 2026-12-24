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


# Win32 SendInput structures (64-bit safe)
if sys.platform == "win32":
    from ctypes import wintypes

    INPUT_MOUSE = 0
    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_WHEEL = 0x0800
    MOUSEEVENTF_HWHEEL = 0x1000
    MOUSEEVENTF_VIRTUALDESK = 0x4000
    MOUSEEVENTF_ABSOLUTE = 0x8000
    WHEEL_DELTA = 120

    SM_XVIRTUALSCREEN = 76
    SM_YVIRTUALSCREEN = 77
    SM_CXVIRTUALSCREEN = 78
    SM_CYVIRTUALSCREEN = 79

    ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [
            ("type", wintypes.DWORD),
            ("u", _INPUT_UNION),
        ]


class SendInputMouseController(MouseController):
    """Native Windows SendInput mouse driver with multi-monitor virtual desktop support."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._left_held = False
        self._right_held = False
        self._last_pos = (0, 0)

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
        sent = ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        if sent != 1:
            log.debug("SendInput returned %d (flags=0x%x); target may be elevated/UIPI protected.", sent, flags)

    def _to_virtual_abs(self, x: int, y: int) -> tuple[int, int]:
        u32 = ctypes.windll.user32
        vx = int(u32.GetSystemMetrics(SM_XVIRTUALSCREEN))
        vy = int(u32.GetSystemMetrics(SM_YVIRTUALSCREEN))
        vw = max(1, int(u32.GetSystemMetrics(SM_CXVIRTUALSCREEN)) - 1)
        vh = max(1, int(u32.GetSystemMetrics(SM_CYVIRTUALSCREEN)) - 1)
        nx = int(round((x - vx) * 65535.0 / vw))
        ny = int(round((y - vy) * 65535.0 / vh))
        nx = max(0, min(65535, nx))
        ny = max(0, min(65535, ny))
        return nx, ny

    def move_to(self, x: int, y: int) -> None:
        with self._lock:
            self._last_pos = (int(x), int(y))
            if sys.platform != "win32":
                return
            nx, ny = self._to_virtual_abs(x, y)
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
            self._send(MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.012)
            self._send(MOUSEEVENTF_LEFTUP)
            self._left_held = False

    def double_click(self) -> None:
        with self._lock:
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
            return self._last_pos
        pt = wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return (int(pt.x), int(pt.y))
        return self._last_pos

    @property
    def left_held(self) -> bool:
        return self._left_held


class SimulationMouseController(MouseController):
    """Non-destructive controller that logs intended mouse actions without OS input."""

    def __init__(self) -> None:
        self.events: list[tuple[str, tuple]] = []
        self._pos = (960, 540)
        self._left_held = False

    def move_to(self, x: int, y: int) -> None:
        self._pos = (int(x), int(y))
        self.events.append(("move_to", self._pos))
        if len(self.events) > 200:
            self.events = self.events[-100:]

    def left_down(self) -> None:
        if not self._left_held:
            self._left_held = True
            self.events.append(("left_down", self._pos))
            log.info("[SIM] mouse left_down at %s", self._pos)

    def left_up(self) -> None:
        if self._left_held:
            self._left_held = False
            self.events.append(("left_up", self._pos))
            log.info("[SIM] mouse left_up at %s", self._pos)

    def left_click(self) -> None:
        self.events.append(("left_click", self._pos))
        log.info("[SIM] mouse left_click at %s", self._pos)

    def double_click(self) -> None:
        self.events.append(("double_click", self._pos))
        log.info("[SIM] mouse double_click at %s", self._pos)

    def right_click(self) -> None:
        self.events.append(("right_click", self._pos))
        log.info("[SIM] mouse right_click at %s", self._pos)

    def scroll(self, dx: int, dy: int) -> None:
        self.events.append(("scroll", (int(dx), int(dy))))
        log.debug("[SIM] mouse scroll dx=%d dy=%d", dx, dy)

    def release_all(self) -> None:
        if self._left_held:
            self._left_held = False
            self.events.append(("release_all", self._pos))
            log.info("[SIM] mouse release_all at %s", self._pos)

    def get_position(self) -> tuple[int, int]:
        return self._pos
