"""Non-blocking Windows clickable UI element detector.

Combines native Windows UI Automation (``IUIAutomation::ElementFromPoint``) via
pure ``ctypes`` COM calls with a fast ``IDC_HAND`` cursor fallback (for browsers,
Electron apps, and custom-drawn clickable widgets).
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from ..diagnostics.logger import get_logger

log = get_logger("controllers.hover_detector")

# Official Microsoft UIA control type IDs representing true clickable controls
# (broad row containers like ListItem/DataItem are intentionally omitted to avoid
# unwanted locks when gliding across lists, Explorer, or editors).
_CLICKABLE_CONTROL_TYPES = frozenset({
    50000,  # Button
    50002,  # CheckBox
    50003,  # ComboBox
    50005,  # Hyperlink
    50011,  # MenuItem
    50013,  # RadioButton
    50019,  # TabItem
    50024,  # TreeItem
    50031,  # SplitButton
})

_MAX_CLICKABLE_WIDTH = 560
_MAX_CLICKABLE_HEIGHT = 240
_IDC_HAND = 32649
_COINIT_MULTITHREADED = 0
_CLSCTX_INPROC_SERVER = 1


@dataclass(frozen=True, slots=True)
class HoverTarget:
    """Snapshot describing whether the cursor currently hovers a clickable element."""

    is_clickable: bool = False
    key: tuple[Any, ...] | None = None
    control_type: int = 0
    name: str = ""
    rect: tuple[int, int, int, int] | None = None
    source: str = ""  # "uia", "cursor_hand", or ""


NO_HOVER_TARGET = HoverTarget()


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _make_guid(guid_str: str) -> _GUID:
    return _GUID.from_buffer_copy(uuid.UUID(guid_str).bytes_le)


class _Win32HoverProber:
    """Thread-affine COM + Win32 cursor prober (created/used only on worker thread)."""

    def __init__(self) -> None:
        from ctypes import wintypes

        class _CURSORINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("hCursor", wintypes.HANDLE),
                ("ptScreenPos", wintypes.POINT),
            ]

        class _RECT(ctypes.Structure):
            _fields_ = [
                ("left", wintypes.LONG),
                ("top", wintypes.LONG),
                ("right", wintypes.LONG),
                ("bottom", wintypes.LONG),
            ]

        self._wintypes = wintypes
        self._CURSORINFO = _CURSORINFO
        self._RECT = _RECT

        self._u32 = ctypes.WinDLL("user32", use_last_error=True)
        self._u32.LoadCursorW.argtypes = [wintypes.HINSTANCE, ctypes.c_void_p]
        self._u32.LoadCursorW.restype = wintypes.HANDLE
        self._u32.GetCursorInfo.argtypes = [ctypes.POINTER(_CURSORINFO)]
        self._u32.GetCursorInfo.restype = wintypes.BOOL
        self._h_hand = self._u32.LoadCursorW(None, ctypes.c_void_p(_IDC_HAND))

        self._ole32 = ctypes.WinDLL("ole32")
        self._ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]
        self._ole32.CoInitializeEx.restype = ctypes.c_long
        self._ole32.CoUninitialize.argtypes = []

        self._oleaut32 = ctypes.WinDLL("oleaut32")
        self._oleaut32.SysFreeString.argtypes = [ctypes.c_void_p]

        self._com_initialized = False
        self._uia = ctypes.c_void_p()
        self._elem_from_point = None
        self._release_uia = None

    def initialize(self) -> None:
        hr_init = self._ole32.CoInitializeEx(None, _COINIT_MULTITHREADED)
        # S_OK (0) or S_FALSE (1) means we owe CoUninitialize; RPC_E_CHANGED_MODE does not.
        if hr_init in (0, 1):
            self._com_initialized = True
        try:
            clsid = _make_guid("ff48dba4-60ef-4201-aa87-54103eef594e")
            iid = _make_guid("30cbe57d-d9d0-452a-ab13-7ac5ac4825ee")
            self._ole32.CoCreateInstance.argtypes = [
                ctypes.POINTER(_GUID),
                ctypes.c_void_p,
                self._wintypes.DWORD,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._ole32.CoCreateInstance.restype = ctypes.c_long
            uia = ctypes.c_void_p()
            hr = self._ole32.CoCreateInstance(
                ctypes.byref(clsid),
                None,
                _CLSCTX_INPROC_SERVER,
                ctypes.byref(iid),
                ctypes.byref(uia),
            )
            if hr == 0 and uia.value:
                self._uia = uia
                vt = ctypes.cast(uia, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                self._release_uia = ctypes.WINFUNCTYPE(self._wintypes.ULONG, ctypes.c_void_p)(vt[2])
                self._elem_from_point = ctypes.WINFUNCTYPE(
                    ctypes.c_long,
                    ctypes.c_void_p,
                    self._wintypes.POINT,
                    ctypes.POINTER(ctypes.c_void_p),
                )(vt[7])
                log.info("UI Automation clickable-element detector initialized.")
            else:
                log.warning("UI Automation unavailable (hr=0x%x); using IDC_HAND fallback.", hr & 0xFFFFFFFF)
        except Exception as exc:
            log.warning("UI Automation init failed (%s); using IDC_HAND fallback.", exc)

    def close(self) -> None:
        if self._uia.value and self._release_uia is not None:
            try:
                self._release_uia(self._uia)
            except Exception:
                pass
            self._uia = ctypes.c_void_p()
        if self._com_initialized:
            try:
                self._ole32.CoUninitialize()
            except Exception:
                pass
            self._com_initialized = False

    def _is_hand_cursor(self) -> bool:
        if not self._h_hand:
            return False
        ci = self._CURSORINFO()
        ci.cbSize = ctypes.sizeof(self._CURSORINFO)
        if self._u32.GetCursorInfo(ctypes.byref(ci)):
            return bool(ci.hCursor == self._h_hand)
        return False

    def probe(self, x: int, y: int) -> HoverTarget:
        # 1. Inspect native UI Automation element under the cursor (works for desktop + web).
        if self._uia.value and self._elem_from_point is not None:
            elem = ctypes.c_void_p()
            try:
                hr = self._elem_from_point(
                    self._uia,
                    self._wintypes.POINT(int(x), int(y)),
                    ctypes.byref(elem),
                )
                if hr == 0 and elem.value:
                    return self._inspect_element(elem, x, y)
            except Exception:
                pass

        # 2. Fast IDC_HAND fallback (catches links/buttons in browsers & custom UI).
        if self._is_hand_cursor():
            return HoverTarget(
                is_clickable=True,
                key=("hand", int(x) // 40, int(y) // 40),
                control_type=0,
                name="Clickable item",
                source="cursor_hand",
            )
        return NO_HOVER_TARGET

    def _inspect_element(self, elem: ctypes.c_void_p, x: int, y: int) -> HoverTarget:
        evt = ctypes.cast(elem, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        release = ctypes.WINFUNCTYPE(self._wintypes.ULONG, ctypes.c_void_p)(evt[2])
        try:
            # Verified IUIAutomationElement vtable slots on Windows 10/11:
            # 21 = CurrentControlType, 23 = CurrentName, 28 = CurrentIsEnabled,
            # 38 = CurrentIsOffscreen, 43 = CurrentBoundingRectangle.
            ctype = ctypes.c_int(0)
            hr_ct = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
            )(evt[21])(elem, ctypes.byref(ctype))
            if hr_ct != 0:
                return NO_HOVER_TARGET

            ct_val = int(ctype.value)
            is_hand = self._is_hand_cursor()
            if ct_val not in _CLICKABLE_CONTROL_TYPES and not is_hand:
                return NO_HOVER_TARGET

            enabled = self._wintypes.BOOL(True)
            ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(self._wintypes.BOOL)
            )(evt[28])(elem, ctypes.byref(enabled))
            if not enabled.value:
                return NO_HOVER_TARGET

            offscreen = self._wintypes.BOOL(False)
            ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(self._wintypes.BOOL)
            )(evt[38])(elem, ctypes.byref(offscreen))
            if offscreen.value:
                return NO_HOVER_TARGET

            rect = self._RECT()
            hr_r = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(self._RECT)
            )(evt[43])(elem, ctypes.byref(rect))
            rect_tuple: tuple[int, int, int, int] | None = None
            if hr_r == 0:
                w = int(rect.right - rect.left)
                h = int(rect.bottom - rect.top)
                if w <= 0 or h <= 0:
                    return NO_HOVER_TARGET
                # Skip huge scrollable/pane containers unless cursor explicitly shows IDC_HAND.
                if not is_hand and (w > _MAX_CLICKABLE_WIDTH or h > _MAX_CLICKABLE_HEIGHT):
                    return NO_HOVER_TARGET
                rect_tuple = (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))

            name = ""
            bstr = ctypes.c_void_p()
            hr_nm = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            )(evt[23])(elem, ctypes.byref(bstr))
            if hr_nm == 0 and bstr.value:
                try:
                    name = ctypes.wstring_at(bstr.value).strip()[:48]
                finally:
                    self._oleaut32.SysFreeString(bstr)

            key = (
                ("uia", ct_val, *rect_tuple)
                if rect_tuple is not None
                else ("hand", int(x) // 40, int(y) // 40)
            )
            return HoverTarget(
                is_clickable=True,
                key=key,
                control_type=ct_val,
                name=name or ("Link" if is_hand else "Control"),
                rect=rect_tuple,
                source="uia" if ct_val in _CLICKABLE_CONTROL_TYPES else "cursor_hand",
            )
        finally:
            release(elem)


class HoverElementDetector:
    """Background worker caching the clickable element currently under the cursor."""

    def __init__(
        self,
        poll_interval_s: float = 0.065,
        probe_fn: Callable[[int, int], HoverTarget] | None = None,
    ) -> None:
        self.poll_interval_s = max(0.03, float(poll_interval_s))
        self._custom_probe = probe_fn
        self._lock = threading.Lock()
        self._cursor_px: tuple[int, int] | None = None
        self._active = False
        self._target: HoverTarget = NO_HOVER_TARGET
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def current_target(self) -> HoverTarget:
        with self._lock:
            return self._target

    def set_cursor_pos(self, pos: tuple[int, int] | None) -> None:
        with self._lock:
            self._cursor_px = pos

    def set_active(self, active: bool) -> None:
        with self._lock:
            self._active = bool(active)
            if not self._active:
                self._target = NO_HOVER_TARGET

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if sys.platform != "win32" and self._custom_probe is None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="AetherHoverProbe", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=1.5)
        with self._lock:
            self._target = NO_HOVER_TARGET

    def _loop(self) -> None:
        prober: _Win32HoverProber | None = None
        if self._custom_probe is None:
            prober = _Win32HoverProber()
            prober.initialize()
        try:
            while not self._stop_event.wait(self.poll_interval_s):
                with self._lock:
                    active = self._active
                    pos = self._cursor_px
                if not active or pos is None:
                    with self._lock:
                        self._target = NO_HOVER_TARGET
                    continue
                if self._custom_probe is not None:
                    target = self._custom_probe(pos[0], pos[1])
                else:
                    assert prober is not None
                    target = prober.probe(pos[0], pos[1])
                with self._lock:
                    self._target = target
        finally:
            if prober is not None:
                prober.close()
