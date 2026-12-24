"""Tests for mouse, keyboard, window, and zoom controllers."""

from __future__ import annotations

import ctypes
import sys

import pytest

from src.controllers.keyboard import VK_CONTROL, VK_OEM_PLUS, KeyboardController
from src.controllers.mouse import SimulationMouseController
from src.controllers.windows import WindowController
from src.controllers.zoom import ZoomController


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 SendInput struct layout check")
def test_win32_input_struct_sizes_match() -> None:
    from src.controllers._win32 import INPUT
    from src.controllers.keyboard import KBD_INPUT
    from src.controllers.mouse import INPUT as MOUSE_INPUT_STRUCT

    expected = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
    assert ctypes.sizeof(INPUT) == expected
    assert ctypes.sizeof(MOUSE_INPUT_STRUCT) == expected
    assert ctypes.sizeof(KBD_INPUT) == expected


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 ctypes signature check")
def test_win32_ctypes_handle_signatures_are_typed() -> None:
    from ctypes import wintypes

    from src.controllers._win32 import user32

    assert user32.WindowFromPoint.restype is wintypes.HWND
    assert user32.GetForegroundWindow.restype is wintypes.HWND
    assert user32.GetAncestor.restype is wintypes.HWND
    assert user32.MonitorFromPoint.restype is wintypes.HMONITOR
    assert user32.SendInput.restype is wintypes.UINT


def test_simulation_mouse_ignores_click_while_left_held() -> None:
    mouse = SimulationMouseController()
    mouse.left_down()
    assert mouse.left_held is True
    mouse.left_click()
    mouse.double_click()
    assert mouse.left_held is True
    assert [e[0] for e in mouse.events] == ["left_down"]
    mouse.release_all()
    assert mouse.left_held is False


def test_keyboard_and_zoom_controller_modes() -> None:
    mouse = SimulationMouseController()
    kb = KeyboardController(simulation=True)
    zoom = ZoomController(kb, mouse, simulation=True, mode="magnifier")
    assert zoom.zoom(2) == "magnifier"
    assert len(kb.events) == 2

    zoom_pm = ZoomController(kb, mouse, simulation=True, mode="ctrl_plus_minus")
    assert zoom_pm.zoom(1) == "ctrl_plus_minus"
    assert kb.events[-1] == ("combo", (VK_CONTROL, VK_OEM_PLUS))

    zoom_wheel = ZoomController(kb, mouse, simulation=True, mode="ctrl_wheel")
    assert zoom_wheel.zoom(-3) == "ctrl_wheel"
    assert kb.events[-1] == ("ctrl_wheel", (-3,))

    kb.release_all()


def test_zoom_process_map_includes_current_app_names() -> None:
    from src.controllers.zoom import _PROCESS_ZOOM_STRATEGY

    assert _PROCESS_ZOOM_STRATEGY["i_view64.exe"] == "ctrl_plus_minus"
    assert _PROCESS_ZOOM_STRATEGY["i_view32.exe"] == "ctrl_plus_minus"
    assert _PROCESS_ZOOM_STRATEGY["gimp-3.exe"] == "ctrl_wheel"


def test_window_maximize_not_undone_on_next_frame() -> None:
    win = WindowController(simulation=True)
    assert win.grab_at(400, 300) is True
    win.transform(0.0, -0.15, 0.0, command="maximize")
    # Subsequent frame with command=None must not overwrite maximized state or restore it.
    win.transform(0.02, 0.02, 0.0, command=None)
    assert [e[0] for e in win.events] == ["grab_start", "maximize"]
    win.release()
    assert win.events[-1][0] == "grab_end"


def test_window_release_does_not_snap_stationary_window() -> None:
    win = WindowController(simulation=True, snap_edge_px=300)
    win.grab_at(400, 300)
    win.release()
    assert [e[0] for e in win.events] == ["grab_start", "grab_end"]


def test_window_release_clamps_offscreen_window() -> None:
    win = WindowController(simulation=True)
    win.grab_at(400, 300)
    win.transform(0.0, -2.0, 0.0)
    win.release()
    assert any(e[0] in ("clamp", "snap") for e in win.events)
