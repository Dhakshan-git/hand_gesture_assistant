"""Main GestureEngine coordinating detectors, FSM transitions, cooldowns, and actions."""

from __future__ import annotations

from typing import Any

from ..mathematics.normalization import NormalizedHand
from ..tracking.landmark_model import HandDetection, TrackingResult
from .conflict_resolver import ConflictResolver, GestureCandidates
from .drag import DragController
from .gesture_state import (
    ALLOWED_TRANSITIONS,
    ActionType,
    GestureAction,
    GestureFrameOutput,
    GestureState,
)
from .pinch import PinchDetector
from .pointer import PointerDetector
from .scroll import ScrollDetector
from .window_gestures import WindowGestureDetector
from .zoom import ZoomDetector


class GestureEngine:
    """Explicit finite-state machine converting tracked hands into OS action intents."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.dominant_hand = str(cfg.get("dominant_hand", "Right"))
        gcfg = cfg.get("gestures", cfg)
        self.enabled = dict(gcfg.get("enabled", {
            "pointer": True,
            "left_click": True,
            "double_click": True,
            "right_click": True,
            "drag": True,
            "scroll": True,
            "zoom": True,
            "window_manipulation": True,
            "pause_resume": True,
        }))

        pinch_cfg = gcfg.get("pinch", {})
        scroll_cfg = gcfg.get("scroll", {})
        zoom_cfg = gcfg.get("zoom", {})
        window_cfg = gcfg.get("window", {})
        pr_cfg = gcfg.get("pause_resume", {})

        self.pinch = PinchDetector(pinch_cfg)
        self.pointer = PointerDetector()
        self.scroll = ScrollDetector(scroll_cfg)
        self.drag = DragController(pinch_cfg)
        self.zoom = ZoomDetector({
            **zoom_cfg,
            "pinch_activate_ratio": max(0.38, float(pinch_cfg.get("index_activate_ratio", 0.34)) + 0.06),
            "pinch_release_ratio": max(0.50, float(pinch_cfg.get("index_release_ratio", 0.46)) + 0.08),
        })
        self.window = WindowGestureDetector(window_cfg)
        self.resolver = ConflictResolver()

        self.double_click_window_s = float(pinch_cfg.get("double_click_window_s", 0.42))
        self.click_cooldown_s = float(pinch_cfg.get("click_cooldown_s", 0.12))
        self.right_click_cooldown_s = float(pinch_cfg.get("right_click_cooldown_s", 0.35))
        self.scroll_cooldown_s = float(scroll_cfg.get("cooldown_s", 0.08))
        self.zoom_cooldown_s = float(zoom_cfg.get("cooldown_s", 0.05))
        self.window_cooldown_s = float(window_cfg.get("cooldown_s", 0.20))

        self.fist_hold_s = float(pr_cfg.get("fist_hold_s", 0.45))
        self.open_palm_hold_s = float(pr_cfg.get("open_palm_hold_s", 0.70))
        self.pause_cooldown_s = float(pr_cfg.get("cooldown_s", 0.60))

        self._state = GestureState.IDLE
        self._state_entered_at = 0.0
        self._mouse_button_held = False
        self._last_click_time = -10.0
        self._last_right_click_time = -10.0
        self._pending_single_click_at: float | None = None
        self._last_pause_toggle_time = -10.0
        self._last_scroll_exit_time = -10.0
        self._last_zoom_exit_time = -10.0
        self._last_window_exit_time = -10.0
        self._fist_since: float | None = None
        self._palm_since: float | None = None
        self._last_seen_hand_time = -10.0
        self._suppress_clicks = False
        self._last_pinch_norm_pos: tuple[float, float] | None = None
        self._gesture_label = "Ready"

    @property
    def state(self) -> GestureState:
        return self._state

    @property
    def mouse_button_held(self) -> bool:
        return self._mouse_button_held

    def set_enabled_map(self, enabled: dict[str, bool]) -> None:
        self.enabled.update(enabled)

    def update_config(self, config: dict[str, Any]) -> None:
        if "dominant_hand" in config:
            self.dominant_hand = str(config["dominant_hand"])
        gcfg = config.get("gestures", config)
        if "enabled" in gcfg:
            self.enabled.update(gcfg["enabled"])
        if "pinch" in gcfg:
            pc = gcfg["pinch"]
            self.pinch.update_config(pc)
            self.drag.update_config(pc)
            self.double_click_window_s = float(pc.get("double_click_window_s", self.double_click_window_s))
            self.click_cooldown_s = float(pc.get("click_cooldown_s", self.click_cooldown_s))
            self.right_click_cooldown_s = float(pc.get("right_click_cooldown_s", self.right_click_cooldown_s))
        if "scroll" in gcfg:
            self.scroll.update_config(gcfg["scroll"])
            self.scroll_cooldown_s = float(gcfg["scroll"].get("cooldown_s", self.scroll_cooldown_s))
        if "zoom" in gcfg:
            self.zoom.update_config(gcfg["zoom"])
            self.zoom_cooldown_s = float(gcfg["zoom"].get("cooldown_s", self.zoom_cooldown_s))
        if "window" in gcfg:
            self.window.update_config(gcfg["window"])
            self.window_cooldown_s = float(gcfg["window"].get("cooldown_s", self.window_cooldown_s))
        if "pause_resume" in gcfg:
            pr = gcfg["pause_resume"]
            self.fist_hold_s = float(pr.get("fist_hold_s", self.fist_hold_s))
            self.open_palm_hold_s = float(pr.get("open_palm_hold_s", self.open_palm_hold_s))
            self.pause_cooldown_s = float(pr.get("cooldown_s", self.pause_cooldown_s))

    def force_pause(self, timestamp: float) -> list[GestureAction]:
        actions: list[GestureAction] = []
        if self._state != GestureState.PAUSED:
            actions.extend(self._transition(GestureState.PAUSED, timestamp, "Paused"))
        self._gesture_label = "Paused"
        return actions

    def force_resume(self, timestamp: float) -> list[GestureAction]:
        actions: list[GestureAction] = []
        if self._state in (GestureState.PAUSED, GestureState.TRACKING_LOST):
            actions.extend(self._transition(GestureState.IDLE, timestamp, "Resumed"))
        self._fist_since = None
        self._palm_since = None
        self._gesture_label = "Ready"
        return actions

    def reset(self, timestamp: float = 0.0) -> list[GestureAction]:
        """Reset all sub-detectors and safely release held buttons."""
        actions: list[GestureAction] = []
        if self._mouse_button_held:
            actions.append(GestureAction(ActionType.MOUSE_UP, timestamp, {"button": "left", "reason": "reset"}))
            self._mouse_button_held = False
        actions.append(GestureAction(ActionType.RELEASE_ALL, timestamp, {"reason": "reset"}))
        self.pinch.reset()
        self.scroll.reset()
        self.drag.reset()
        self.zoom.reset()
        self.window.reset()
        self._fist_since = None
        self._palm_since = None
        self._pending_single_click_at = None
        self._last_pinch_norm_pos = None
        self._state = GestureState.IDLE
        self._state_entered_at = timestamp
        self._gesture_label = "Ready"
        return actions

    def _select_dominant(self, result: TrackingResult) -> HandDetection | None:
        if not result.hands:
            return None
        dom = result.get_hand(self.dominant_hand)
        if dom is not None:
            return dom
        # Fallback cleanly to whichever single hand is visible so either hand works.
        return max(result.hands, key=lambda h: h.confidence)

    def _transition(
        self,
        new_state: GestureState,
        timestamp: float,
        reason: str = "",
    ) -> list[GestureAction]:
        old = self._state
        if new_state == old:
            return []
        allowed = ALLOWED_TRANSITIONS.get(old, frozenset())
        if new_state not in allowed:
            # Safety states always permitted via fallback cleanup
            if new_state not in (GestureState.PAUSED, GestureState.TRACKING_LOST, GestureState.IDLE):
                return []

        actions: list[GestureAction] = []
        # Exit cleanup behaviors per state
        if old == GestureState.DRAGGING and self._mouse_button_held:
            actions.append(GestureAction(ActionType.MOUSE_UP, timestamp, {"button": "left", "reason": reason or "exit_drag"}))
            self._mouse_button_held = False
            self.drag.reset()
        if old == GestureState.PINCH_PENDING:
            actions.append(GestureAction(ActionType.RELEASE_ANCHOR, timestamp))
        if old == GestureState.SCROLLING:
            self.scroll.reset()
            self._last_scroll_exit_time = timestamp
        if old == GestureState.ZOOMING:
            self.zoom.reset()
            self._last_zoom_exit_time = timestamp
        if old == GestureState.WINDOW_MANIPULATION:
            actions.append(GestureAction(ActionType.WINDOW_GRAB_END, timestamp))
            self.window.reset()
            self._last_window_exit_time = timestamp
        if new_state in (GestureState.TRACKING_LOST, GestureState.PAUSED):
            if self._mouse_button_held:
                actions.append(GestureAction(ActionType.MOUSE_UP, timestamp, {"button": "left", "reason": new_state.value}))
                self._mouse_button_held = False
            actions.append(GestureAction(ActionType.RELEASE_ANCHOR, timestamp))
            actions.append(GestureAction(ActionType.RELEASE_ALL, timestamp, {"reason": new_state.value}))
            self.pinch.reset()
            self.drag.reset()
            self.scroll.reset()
            self.zoom.reset()
            self.window.reset()
            self._pending_single_click_at = None

        self._state = new_state
        self._state_entered_at = timestamp
        actions.append(GestureAction(
            ActionType.STATE_CHANGED,
            timestamp,
            {"from": old.value, "to": new_state.value, "reason": reason},
        ))
        return actions

    def process(
        self,
        result: TrackingResult,
        quality_ok: bool = True,
        quality_warning: str = "",
    ) -> GestureFrameOutput:
        """Advance the gesture FSM by one frame and return ordered action intents."""
        ts = result.timestamp
        prev_state = self._state
        actions: list[GestureAction] = []
        self._suppress_clicks = not quality_ok

        dom_det = self._select_dominant(result)
        has_hand = dom_det is not None and dom_det.normalized is not None

        if not has_hand:
            # Brief 180ms grace period before entering TRACKING_LOST (prevents micro-flicker),
            # EXCEPT if holding a drag or low quality — release immediately for safety!
            lost_grace = 0.08 if self._mouse_button_held else 0.18
            if (ts - self._last_seen_hand_time) > lost_grace or not quality_ok:
                actions.extend(self._transition(GestureState.TRACKING_LOST, ts, "no_hand"))
                self._gesture_label = "No Hand Detected"
            return GestureFrameOutput(
                state=self._state,
                previous_state=prev_state,
                gesture_label=self._gesture_label,
                actions=actions,
                mouse_button_held=self._mouse_button_held,
                quality_warning=quality_warning or "Hand tracking lost",
                confidence=0.0,
            )

        assert dom_det is not None and dom_det.normalized is not None
        self._last_seen_hand_time = ts
        dom: NormalizedHand = dom_det.normalized
        cursor_norm = (float(dom_det.landmarks[8, 0]), float(dom_det.landmarks[8, 1]))

        # Flush delayed single click if double-click window elapsed
        if self._pending_single_click_at is not None and (ts - self._pending_single_click_at) >= self.double_click_window_s:
            if self.enabled.get("left_click", True) and not self._suppress_clicks:
                actions.append(GestureAction(ActionType.LEFT_CLICK, ts, {"count": 1}))
                self._last_click_time = ts
            self._pending_single_click_at = None

        # Evaluate two-handed candidates when two valid hands exist
        two_hands = len(result.hands) >= 2 and all(h.normalized is not None for h in result.hands[:2])
        h1_norm = result.hands[0].normalized if two_hands else None
        h2_norm = result.hands[1].normalized if two_hands else None

        wants_zoom = False
        two_hand_pinching = False
        if self.enabled.get("zoom", True) and two_hands and h1_norm and h2_norm:
            two_hand_pinching = self.zoom.both_pinching(h1_norm, h2_norm)

        wants_window = False
        window_just_started = False
        if (
            self.enabled.get("window_manipulation", True)
            and two_hands
            and h1_norm
            and h2_norm
            and self._state != GestureState.ZOOMING
            and not two_hand_pinching
        ):
            if (ts - self._last_window_exit_time) >= self.window_cooldown_s or self._state == GestureState.WINDOW_MANIPULATION:
                wants_window, window_just_started = self.window.check_activation(h1_norm, h2_norm, ts)
        else:
            self.window.reset()

        if self.enabled.get("zoom", True) and two_hands and h1_norm and h2_norm and not wants_window:
            if (ts - self._last_zoom_exit_time) >= self.zoom_cooldown_s or self._state == GestureState.ZOOMING:
                wants_zoom = self.zoom.check_activation(h1_norm, h2_norm, ts)
        elif not wants_window:
            self.zoom.reset()

        # Single-hand pause (closed fist hold) and resume (deliberate open-palm hold)
        is_dom_fist = self.pointer.is_closed_fist(dom)
        two_hand_grabbing = bool(two_hands and h1_norm and h2_norm and self.window.both_grabbing(h1_norm, h2_norm))
        is_fist_now = (not two_hands) and is_dom_fist
        wants_pause = False
        wants_resume = False
        if self.enabled.get("pause_resume", True) and not two_hands:
            can_toggle = (ts - self._last_pause_toggle_time) >= self.pause_cooldown_s
            if self._state == GestureState.PAUSED:
                if self.pointer.is_open_palm(dom):
                    if self._palm_since is None:
                        self._palm_since = ts
                    if can_toggle and (ts - self._palm_since) >= self.open_palm_hold_s:
                        wants_resume = True
                        self._last_pause_toggle_time = ts
                        self._palm_since = None
                else:
                    self._palm_since = None
            elif self._state not in (GestureState.DRAGGING, GestureState.WINDOW_MANIPULATION, GestureState.ZOOMING):
                if is_fist_now:
                    if self._fist_since is None:
                        self._fist_since = ts
                    if can_toggle and (ts - self._fist_since) >= self.fist_hold_s:
                        wants_pause = True
                        self._last_pause_toggle_time = ts
                        self._fist_since = None
                else:
                    self._fist_since = None
        else:
            self._fist_since = None
            self._palm_since = None

        # Suppress single-hand pinch/scroll updates while a two-handed gesture owns the session
        # (including during two-hand pinch confirmation so zoom never flashes a click/pinch),
        # or while holding a closed fist to pause (prevents fist-to-drag false positives).
        if (
            wants_window
            or wants_zoom
            or two_hand_pinching
            or two_hand_grabbing
            or (is_dom_fist and self._state not in (GestureState.DRAGGING,))
            or self._state in (GestureState.PAUSED, GestureState.ZOOMING, GestureState.WINDOW_MANIPULATION)
        ):
            pinch_r = None
            if not wants_zoom and not wants_window and self._state not in (GestureState.DRAGGING,):
                self.pinch.reset()
                self.drag.reset()
            wants_idx_pinch = False
            wants_mid_pinch = False
            wants_drag = self._state == GestureState.DRAGGING and dom.thumb_index_ratio() <= self.pinch.index_release_ratio
            wants_scroll = False
            wants_pointer = False
        else:
            pinch_r = self.pinch.update(dom, ts)
            # If camera quality dropped while not dragging, suppress new pinch clicks safely
            if self._suppress_clicks and self._state != GestureState.DRAGGING:
                wants_idx_pinch = False
                wants_mid_pinch = False
            else:
                wants_idx_pinch = pinch_r.index_active and (
                    self.enabled.get("left_click", True)
                    or self.enabled.get("double_click", True)
                    or self.enabled.get("drag", True)
                )
                wants_mid_pinch = pinch_r.middle_active and self.enabled.get("right_click", True)

            if pinch_r.index_just_pressed and self._state not in (GestureState.SCROLLING, GestureState.DRAGGING):
                self._last_pinch_norm_pos = cursor_norm
                self.drag.begin_pending(cursor_norm, ts)

            # Only initiate drag while the fingers are STILL pinched (prevents click-release lunge from dragging).
            wants_drag = False
            still_pinched = pinch_r.index_ratio <= self.pinch.index_release_ratio
            if (
                self.enabled.get("drag", True)
                and pinch_r.index_active
                and still_pinched
                and self._state in (GestureState.PINCH_PENDING, GestureState.DRAGGING)
            ):
                wants_drag = self.drag.should_start_drag(cursor_norm, dom.scale.reference_scale, ts)

            wants_scroll = False
            if self.enabled.get("scroll", True) and not pinch_r.index_active and not pinch_r.middle_active:
                if (ts - self._last_scroll_exit_time) >= self.scroll_cooldown_s or self._state == GestureState.SCROLLING:
                    wants_scroll = self.scroll.check_activation(dom, ts)
            else:
                if self._state != GestureState.SCROLLING:
                    self.scroll.reset()

            wants_pointer = self.enabled.get("pointer", True) and self.pointer.is_pointing(dom)

        # If camera quality drops to unreliable while tracking is present:
        # freeze movement and safely release held buttons immediately.
        if not quality_ok:
            if self._mouse_button_held:
                actions.extend(self._transition(GestureState.TRACKING_LOST, ts, "low_quality"))
            return GestureFrameOutput(
                state=self._state,
                previous_state=prev_state,
                gesture_label="Low Quality — Frozen",
                actions=actions,
                cursor_norm=None,
                pinch_ratio=pinch_r.index_ratio if pinch_r else dom.thumb_index_ratio(),
                middle_pinch_ratio=pinch_r.middle_ratio if pinch_r else dom.thumb_middle_ratio(),
                mouse_button_held=self._mouse_button_held,
                quality_warning=quality_warning or "Poor camera quality",
                confidence=dom_det.confidence,
            )

        candidates = GestureCandidates(
            tracking_ok=True,
            two_hands_visible=two_hands,
            wants_pause=wants_pause,
            wants_resume=wants_resume,
            wants_window_grab=wants_window,
            wants_zoom=wants_zoom,
            wants_drag=wants_drag,
            wants_scroll=wants_scroll,
            wants_index_pinch=wants_idx_pinch,
            wants_middle_pinch=wants_mid_pinch,
            wants_pointer=wants_pointer,
        )

        # Right-click fires on confirmed thumb-middle pinch press (single-hand, not dragging/scrolling/zooming)
        if (
            pinch_r is not None
            and pinch_r.middle_just_pressed
            and self._state in (GestureState.IDLE, GestureState.POINTER_ACTIVE)
            and not wants_window
            and not wants_zoom
            and (ts - self._last_right_click_time) >= self.right_click_cooldown_s
        ):
            actions.append(GestureAction(ActionType.RIGHT_CLICK, ts))
            self._last_right_click_time = ts
            self._gesture_label = "Right Click"

        next_state = self.resolver.resolve(self._state, candidates)

        # Detect pinch-release BEFORE leaving PINCH_PENDING to emit click / double-click
        if (
            self._state == GestureState.PINCH_PENDING
            and pinch_r is not None
            and pinch_r.index_just_released
            and not wants_window
            and not wants_zoom
        ):
            if self._pending_single_click_at is not None and (ts - self._pending_single_click_at) < self.double_click_window_s:
                if self.enabled.get("double_click", True):
                    actions.append(GestureAction(ActionType.DOUBLE_CLICK, ts))
                    self._last_click_time = ts
                    self._gesture_label = "Double Click"
                self._pending_single_click_at = None
            else:
                if (ts - self._last_click_time) >= self.click_cooldown_s:
                    if self.enabled.get("double_click", True):
                        # Wait briefly to distinguish single vs double click
                        self._pending_single_click_at = ts
                        self._gesture_label = "Left Click"
                    elif self.enabled.get("left_click", True):
                        actions.append(GestureAction(ActionType.LEFT_CLICK, ts, {"count": 1}))
                        self._last_click_time = ts
                        self._gesture_label = "Left Click"

        # Execute FSM transition with cleanup hooks
        if next_state != self._state:
            actions.extend(self._transition(next_state, ts, "gesture"))

        # Emit entry/active actions for current state
        if self._state == GestureState.POINTER_ACTIVE:
            actions.append(GestureAction(ActionType.MOVE_CURSOR, ts, {"norm": cursor_norm}))
            self._gesture_label = "Pointer"

        elif self._state == GestureState.PINCH_PENDING:
            if prev_state != GestureState.PINCH_PENDING:
                actions.append(GestureAction(ActionType.LOCK_ANCHOR, ts))
            self._gesture_label = "Pinch"

        elif self._state == GestureState.DRAGGING:
            if not self._mouse_button_held:
                actions.append(GestureAction(ActionType.RELEASE_ANCHOR, ts))
                actions.append(GestureAction(ActionType.MOUSE_DOWN, ts, {"button": "left"}))
                self._mouse_button_held = True
            actions.append(GestureAction(ActionType.MOVE_CURSOR, ts, {"norm": cursor_norm, "dragging": True}))
            self._gesture_label = "Dragging"

        elif self._state == GestureState.SCROLLING:
            hx, vy = self.scroll.compute_scroll_steps(dom)
            if hx != 0 or vy != 0:
                actions.append(GestureAction(ActionType.SCROLL, ts, {"dx": hx, "dy": vy}))
                if abs(vy) >= abs(hx):
                    self._gesture_label = "Scroll Up" if vy > 0 else "Scroll Down"
                else:
                    self._gesture_label = "Scroll Right" if hx > 0 else "Scroll Left"
            else:
                self._gesture_label = "Scroll Mode"

        elif self._state == GestureState.ZOOMING and h1_norm and h2_norm:
            steps, rel_delta = self.zoom.compute_zoom_steps(h1_norm, h2_norm)
            if steps != 0:
                actions.append(GestureAction(ActionType.ZOOM, ts, {"steps": steps, "rel_delta": rel_delta}))
                self._gesture_label = "Zoom In" if steps > 0 else "Zoom Out"
            else:
                self._gesture_label = "Zoom Ready"

        elif self._state == GestureState.WINDOW_MANIPULATION and h1_norm and h2_norm:
            if window_just_started or prev_state != GestureState.WINDOW_MANIPULATION:
                actions.append(GestureAction(ActionType.WINDOW_GRAB_START, ts))
            transform = self.window.compute_transform(h1_norm, h2_norm)
            if (
                abs(transform["dx_norm"]) > 1e-4
                or abs(transform["dy_norm"]) > 1e-4
                or abs(transform["dspan_ratio"]) > 0.004
                or transform["command"] is not None
            ):
                actions.append(GestureAction(ActionType.WINDOW_TRANSFORM, ts, transform))
            self._gesture_label = "Window Move/Resize"

        elif self._state == GestureState.PAUSED:
            self._gesture_label = "Paused (Open Palm to Resume)"

        elif self._state == GestureState.IDLE:
            if not any(a.action_type in (ActionType.LEFT_CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK) for a in actions):
                self._gesture_label = "Ready"

        return GestureFrameOutput(
            state=self._state,
            previous_state=prev_state,
            gesture_label=self._gesture_label,
            actions=actions,
            cursor_norm=cursor_norm,
            pinch_ratio=pinch_r.index_ratio if pinch_r else dom.thumb_index_ratio(),
            middle_pinch_ratio=pinch_r.middle_ratio if pinch_r else dom.thumb_middle_ratio(),
            mouse_button_held=self._mouse_button_held,
            quality_warning=quality_warning,
            confidence=dom_det.confidence,
        )
