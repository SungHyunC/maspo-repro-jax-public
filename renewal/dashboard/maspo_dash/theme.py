"""Colours (BRIEF §5) for the light and dark themes.

Light mode uses the brief's hex values exactly. Dark mode keeps the same hues but steps a few series lighter so marks
clear 3:1 on the dark card surface (checked with the dataviz skill's validate_palette.js: MA-SPO #1F5AA6 is 2.55:1 on
#161A21, so the dark step is #4F86D3). Device colours already pass on dark and stay identical.
"""
from __future__ import annotations


def hexc(h: str, a: int | None = None):
    h = h.lstrip("#")
    c = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return c if a is None else (*c, a)


def mix(c1, c2, t: float):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1[:3], c2[:3]))


def with_alpha(c, a: int):
    return (c[0], c[1], c[2], a)


def luminance(c) -> float:
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = c[:3]
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


LIGHT = {
    "bg": "#F3F4F6", "sidebar": "#FFFFFF", "card": "#FFFFFF", "card2": "#F9FAFB", "border": "#E5E7EB",
    "ink": "#111827", "ink2": "#374151", "muted": "#6B7280", "faint": "#9CA3AF", "grid": "#E5E7EB",
    "axis": "#C9CED6", "hover": "#F3F4F6", "active": "#EAF0F8", "accent": "#1F5AA6", "accent_ink": "#FFFFFF",
    "tip_bg": "#111827", "tip_ink": "#F9FAFB", "tip_muted": "#9CA3AF", "control": "#EEF0F3", "control_on": "#FFFFFF",
    "shadow": "#111827", "good": "#0CA30C", "bad": "#D03B3B", "warn": "#B7791F", "mid": "#F0EFEC",
    "ground": "#E9EDF2", "sky": "#F7F9FC",
}
DARK = {
    "bg": "#0D1015", "sidebar": "#11151B", "card": "#161A21", "card2": "#1B2028", "border": "#262C36",
    "ink": "#F3F4F6", "ink2": "#D1D5DB", "muted": "#9CA3AF", "faint": "#6B7280", "grid": "#262C36",
    "axis": "#3A414D", "hover": "#1D232C", "active": "#1B2533", "accent": "#4F86D3", "accent_ink": "#FFFFFF",
    "tip_bg": "#F9FAFB", "tip_ink": "#111827", "tip_muted": "#6B7280", "control": "#1B2028", "control_on": "#2A313C",
    "shadow": "#000000", "good": "#0CA30C", "bad": "#E05252", "warn": "#E0A43A", "mid": "#383835",
    "ground": "#151A22", "sky": "#0F1319",
}
SERIES_LIGHT = {
    "spo": "#1F5AA6", "ppo": "#B5651D", "mars": "#2A9D8F", "fc": "#7F7F7F", "d1b": "#7B4FA0", "paper": "#111111",
    "jax": "#3B7DD8", "jsbsim": "#C2410C", "blue": "#2F6FDE", "red": "#D64545",
    "shield": "#0EA5E9", "safe": "#16A34A", "geo": "#F59E0B", "planner": "#E11D48",
    "x": "#4D7C0F", "base": "#6B7280", "base2": "#9CA3AF",
}
SERIES_DARK = {
    "spo": "#4F86D3", "ppo": "#C97A35", "mars": "#2FA898", "fc": "#8A8F98", "d1b": "#9A72C4", "paper": "#E5E7EB",
    "jax": "#5A92E0", "jsbsim": "#D9622B", "blue": "#5A8CF0", "red": "#E35D5D",
    "shield": "#0EA5E9", "safe": "#16A34A", "geo": "#F59E0B", "planner": "#E11D48",
    "x": "#7FA83A", "base": "#9CA3AF", "base2": "#6B7280",
}


class Theme:
    def __init__(self, name: str = "light"):
        self.set(name)

    def set(self, name: str):
        self.name = name
        tok = LIGHT if name == "light" else DARK
        ser = SERIES_LIGHT if name == "light" else SERIES_DARK
        self.tok = {k: hexc(v) for k, v in tok.items()}
        self.ser = {k: hexc(v) for k, v in ser.items()}

    @property
    def dark(self) -> bool:
        return self.name == "dark"

    def __getattr__(self, k):
        tok = self.__dict__.get("tok", {})
        if k in tok:
            return tok[k]
        raise AttributeError(k)

    def s(self, k):
        return self.ser[k]

    def on(self, fill):
        """Text colour (ink or white) for a label set inside a coloured fill."""
        return (255, 255, 255) if luminance(fill) < 0.36 else (17, 24, 39)

    def diverging(self, v: float):
        """v in [-1, 1]: blue (positive) - neutral grey - red (negative); for the cross-play heatmap."""
        v = max(-1.0, min(1.0, v))
        pos, neg, mid = self.s("blue"), self.s("red"), self.mid
        if self.dark:
            pos, neg = hexc("#3B6FD0"), hexc("#C84A4A")
        return mix(mid, pos, v) if v >= 0 else mix(mid, neg, -v)

    def sequential(self, v: float, hue: str = "spo"):
        v = max(0.0, min(1.0, v))
        base = self.s(hue)
        lo = mix(self.card, base, 0.10)
        return mix(lo, base, v)


T = Theme("light")
