"""Tiny tweening helpers. In export mode (INSTANT) every tween jumps to its target."""
from __future__ import annotations

import time

INSTANT = False


def now() -> float:
    return time.perf_counter()


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def lerp(a, b, t):
    return a + (b - a) * t


class Tween:
    """Animated scalar (or numpy array) value."""

    def __init__(self, value=0.0, duration: float = 0.45, ease=ease_in_out):
        self.a = value
        self.b = value
        self.t0 = -1e9
        self.dur = duration
        self.ease = ease

    def set(self, target, instant: bool = False):
        cur = self.get()
        self.a = cur
        self.b = target
        self.t0 = -1e9 if (instant or INSTANT) else now()

    def get(self):
        if INSTANT:
            return self.b
        t = (now() - self.t0) / self.dur
        if t >= 1:
            return self.b
        return lerp(self.a, self.b, self.ease(t))

    @property
    def active(self) -> bool:
        return (not INSTANT) and (now() - self.t0) < self.dur

    @property
    def target(self):
        return self.b
