"""One Euro Filter implementation for low-latency adaptive cursor smoothing.

Reference: Casiez, Roussel, Vogel (CHI 2012) — "1€ Filter: A Simple Speed-based
Low-pass Filter for Noisy Input in Interactive Systems".
"""

from __future__ import annotations

import math


def _smoothing_factor(te: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * te
    return r / (r + 1.0)


def _exponential_smoothing(a: float, x: float, x_prev: float) -> float:
    return a * x + (1.0 - a) * x_prev


class OneEuroFilter:
    """1D One Euro Filter driven by monotonic timestamps (in seconds)."""

    def __init__(
        self,
        min_cutoff: float = 1.1,
        beta: float = 0.045,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def configure(
        self,
        min_cutoff: float | None = None,
        beta: float | None = None,
        d_cutoff: float | None = None,
    ) -> None:
        if min_cutoff is not None:
            self.min_cutoff = max(0.01, float(min_cutoff))
        if beta is not None:
            self.beta = max(0.0, float(beta))
        if d_cutoff is not None:
            self.d_cutoff = max(0.01, float(d_cutoff))

    def filter(self, x: float, timestamp: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp)
            return float(x)

        te = float(timestamp) - self._t_prev
        if te <= 1e-6:
            return self._x_prev
        # Clamp huge gaps (e.g. pause/resume) to avoid derivative spikes
        if te > 0.5:
            self._x_prev = float(x)
            self._dx_prev = 0.0
            self._t_prev = float(timestamp)
            return float(x)

        a_d = _smoothing_factor(te, self.d_cutoff)
        dx = (float(x) - self._x_prev) / te
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _smoothing_factor(te, cutoff)
        x_hat = _exponential_smoothing(a, float(x), self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(timestamp)
        return x_hat

    @property
    def velocity(self) -> float:
        return self._dx_prev


class OneEuroFilter2D:
    """2D One Euro Filter using isotropic speed magnitude for uniform smoothing."""

    def __init__(
        self,
        min_cutoff: float = 1.1,
        beta: float = 0.045,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: tuple[float, float] | None = None
        self._dx_prev: tuple[float, float] = (0.0, 0.0)
        self._t_prev: float | None = None
        self._speed: float = 0.0

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = (0.0, 0.0)
        self._t_prev = None
        self._speed = 0.0

    def configure(
        self,
        min_cutoff: float | None = None,
        beta: float | None = None,
        d_cutoff: float | None = None,
    ) -> None:
        if min_cutoff is not None:
            self.min_cutoff = max(0.01, float(min_cutoff))
        if beta is not None:
            self.beta = max(0.0, float(beta))
        if d_cutoff is not None:
            self.d_cutoff = max(0.01, float(d_cutoff))

    def filter(
        self,
        x: float,
        y: float,
        timestamp: float,
        min_cutoff_override: float | None = None,
        beta_override: float | None = None,
    ) -> tuple[float, float]:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = (float(x), float(y))
            self._dx_prev = (0.0, 0.0)
            self._t_prev = float(timestamp)
            self._speed = 0.0
            return (float(x), float(y))

        te = float(timestamp) - self._t_prev
        if te <= 1e-6:
            return self._x_prev
        if te > 0.5:
            self._x_prev = (float(x), float(y))
            self._dx_prev = (0.0, 0.0)
            self._t_prev = float(timestamp)
            self._speed = 0.0
            return (float(x), float(y))

        a_d = _smoothing_factor(te, self.d_cutoff)
        dx = (float(x) - self._x_prev[0]) / te
        dy = (float(y) - self._x_prev[1]) / te
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev[0])
        dy_hat = _exponential_smoothing(a_d, dy, self._dx_prev[1])
        speed = math.hypot(dx_hat, dy_hat)

        mc = self.min_cutoff if min_cutoff_override is None else max(0.01, float(min_cutoff_override))
        bt = self.beta if beta_override is None else max(0.0, float(beta_override))
        cutoff = mc + bt * speed
        a = _smoothing_factor(te, cutoff)
        x_hat = _exponential_smoothing(a, float(x), self._x_prev[0])
        y_hat = _exponential_smoothing(a, float(y), self._x_prev[1])

        self._x_prev = (x_hat, y_hat)
        self._dx_prev = (dx_hat, dy_hat)
        self._t_prev = float(timestamp)
        self._speed = speed
        return (x_hat, y_hat)

    def set_position(self, x: float, y: float, timestamp: float) -> None:
        """Reset filter state directly to an anchor position with zero velocity."""
        self._x_prev = (float(x), float(y))
        self._dx_prev = (0.0, 0.0)
        self._t_prev = float(timestamp)
        self._speed = 0.0

    @property
    def speed(self) -> float:
        return self._speed
