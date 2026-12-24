"""Lightweight thread-safe publish/subscribe event bus."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Callable

from ..diagnostics.logger import get_logger

log = get_logger("engine.event_bus")
EventCallback = Callable[[str, dict[str, Any]], None]


class EventBus:
    """Decouples tracking/gesture engine from UI and diagnostic consumers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[EventCallback]] = defaultdict(list)

    def subscribe(self, topic: str, callback: EventCallback) -> None:
        with self._lock:
            if callback not in self._subscribers[topic]:
                self._subscribers[topic].append(callback)

    def unsubscribe(self, topic: str, callback: EventCallback) -> None:
        with self._lock:
            cbs = self._subscribers.get(topic)
            if cbs and callback in cbs:
                cbs.remove(callback)

    def publish(self, topic: str, payload: dict[str, Any] | None = None) -> None:
        data = payload or {}
        with self._lock:
            targets = list(self._subscribers.get(topic, ())) + list(self._subscribers.get("*", ()))
        for cb in targets:
            try:
                cb(topic, data)
            except Exception:
                log.exception("EventBus subscriber failed for topic '%s'.", topic)
