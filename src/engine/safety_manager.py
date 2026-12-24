"""Global emergency-stop hotkey, pause hotkey, and stalled-pipeline watchdog."""

from __future__ import annotations

import threading
import time
from typing import Callable

from ..diagnostics.logger import get_logger

log = get_logger("engine.safety")


class SafetyManager:
    """Guarantees immediate emergency stop, safe release, and watchdog recovery."""

    def __init__(
        self,
        emergency_hotkey: str = "<ctrl>+<alt>+<esc>",
        toggle_pause_hotkey: str = "<ctrl>+<alt>+p",
        watchdog_timeout_s: float = 0.75,
        on_emergency_stop: Callable[[], None] | None = None,
        on_toggle_pause: Callable[[], None] | None = None,
        on_watchdog_trip: Callable[[float], None] | None = None,
    ) -> None:
        self.emergency_hotkey = emergency_hotkey
        self.toggle_pause_hotkey = toggle_pause_hotkey
        self.watchdog_timeout_s = max(0.2, float(watchdog_timeout_s))
        self._on_emergency_stop = on_emergency_stop
        self._on_toggle_pause = on_toggle_pause
        self._on_watchdog_trip = on_watchdog_trip

        self._state_lock = threading.Lock()
        self._hotkeys = None
        self._watchdog_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._last_heartbeat = time.monotonic()
        self._armed = False
        self._emergency_triggered = False

    @property
    def emergency_triggered(self) -> bool:
        with self._state_lock:
            return self._emergency_triggered

    def clear_emergency(self) -> None:
        with self._state_lock:
            self._emergency_triggered = False
            self._last_heartbeat = time.monotonic()

    def heartbeat(self, timestamp: float | None = None) -> None:
        with self._state_lock:
            self._last_heartbeat = time.monotonic() if timestamp is None else timestamp

    def set_armed(self, armed: bool) -> None:
        with self._state_lock:
            self._armed = bool(armed)
            if armed:
                self._last_heartbeat = time.monotonic()

    def start(self) -> None:
        """Register global hotkeys and launch watchdog monitoring thread."""
        self._stop_event.clear()
        self._last_heartbeat = time.monotonic()

        # Global hotkeys via pynput
        try:
            from pynput import keyboard as pynput_kb

            mapping: dict[str, Callable[[], None]] = {}
            if self.emergency_hotkey:
                mapping[self.emergency_hotkey] = self._handle_emergency
            if self.toggle_pause_hotkey:
                if self.toggle_pause_hotkey == self.emergency_hotkey:
                    log.warning(
                        "toggle_pause_hotkey matches emergency_hotkey (%s); keeping emergency stop.",
                        self.emergency_hotkey,
                    )
                else:
                    mapping[self.toggle_pause_hotkey] = self._handle_toggle_pause

            if mapping:
                self._hotkeys = pynput_kb.GlobalHotKeys(mapping)
                self._hotkeys.daemon = True
                self._hotkeys.start()
                log.info(
                    "Registered global hotkeys: emergency=%s pause=%s",
                    self.emergency_hotkey,
                    self.toggle_pause_hotkey,
                )
        except Exception as exc:
            log.warning("Could not register global hotkeys (%s); UI stop controls remain active.", exc)
            self._hotkeys = None

        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="AetherWatchdog",
            daemon=True,
        )
        self._watchdog_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._hotkeys is not None:
            try:
                self._hotkeys.stop()
                if hasattr(self._hotkeys, "join"):
                    self._hotkeys.join(timeout=1.0)
            except Exception:
                pass
            self._hotkeys = None
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout=1.5)
            self._watchdog_thread = None
        log.info("SafetyManager stopped.")

    def trigger_emergency_stop(self) -> None:
        self._handle_emergency()

    def _handle_emergency(self) -> None:
        log.warning("EMERGENCY STOP triggered!")
        with self._state_lock:
            self._emergency_triggered = True
            self._armed = False
        if self._on_emergency_stop is not None:
            try:
                self._on_emergency_stop()
            except Exception:
                log.exception("Error during emergency stop callback")

    def _handle_toggle_pause(self) -> None:
        log.info("Global pause/resume hotkey pressed.")
        if self._on_toggle_pause is not None:
            try:
                self._on_toggle_pause()
            except Exception:
                log.exception("Error during toggle pause callback")

    def _watchdog_loop(self) -> None:
        tripped_for_stall = False
        while not self._stop_event.wait(0.15):
            with self._state_lock:
                armed = self._armed
                last_hb = self._last_heartbeat
            if not armed:
                tripped_for_stall = False
                continue
            elapsed = time.monotonic() - last_hb
            if elapsed > self.watchdog_timeout_s:
                if not tripped_for_stall:
                    tripped_for_stall = True
                    log.warning(
                        "Input pipeline watchdog triggered (no heartbeat for %.2fs); releasing inputs.",
                        elapsed,
                    )
                    if self._on_watchdog_trip is not None:
                        try:
                            self._on_watchdog_trip(elapsed)
                        except Exception:
                            log.exception("Error during watchdog callback")
            else:
                tripped_for_stall = False
