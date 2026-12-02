"""Page base class: header (title, Korean takeaway, English subtitle), control row, chart area, source footnote."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..chart import Hits
from ..layout import (CHART_BOTTOM, CHART_Y, CHART_Y_CTRL, CTRL_Y, CW, EYEBROW_Y, FOOT_Y, SUB_Y, TAKE_Y, TITLE_Y, X0,
                      X1)
from ..theme import T


class Page:
    key = "page"
    nav = "페이지"
    nav_en = "Page"
    title = ""
    title_en = ""
    takeaway = ""
    subtitle = ""
    sources: list = []

    def __init__(self, app, num, total):
        self.app = app
        self.D = app.data
        self.num = num
        self.total = total
        self.controls = []
        self.hits = Hits()
        self.tweens = []
        self.build()

    # ------------------------------------------------------------------ to override
    def build(self):
        pass

    def static_key(self):
        return tuple(getattr(c, "value", None) for c in self.controls)

    def draw_static(self, surf, area):
        pass

    def draw_dynamic(self, surf, mouse, hover):
        pass

    def update(self, dt):
        pass

    def on_event(self, e, mouse):
        return False

    def variants(self):
        """For --export-screens: list of (suffix, setup_fn)."""
        return [("", None)]

    def table(self):
        """Optional data table twin: (title, headers, rows)."""
        return None

    def source_text(self):
        return " · ".join(self.sources)

    def live(self):
        """True when the page has continuous animation (static layer is re-rendered every frame)."""
        return False

    # ------------------------------------------------------------------ helpers
    @property
    def area(self):
        y = CHART_Y_CTRL if self.controls else CHART_Y
        return pygame.Rect(X0, y, CW, CHART_BOTTOM - y)

    def animating(self):
        """True while a data tween runs (the static layer must be re-rendered every frame)."""
        return any(t.active for t in self.tweens)

    def controls_animating(self):
        return any(getattr(c, "animating", False) for c in self.controls)

    def layout_controls(self):
        x = X0
        for c in self.controls:
            if hasattr(c, "layout") and not isinstance(c, Spacer):
                x += c.layout(x, CTRL_Y) + 36
            elif isinstance(c, Spacer):
                x += c.w

    def draw_controls(self, surf, mouse):
        for c in self.controls:
            if not isinstance(c, Spacer):
                c.draw(surf, mouse)

    def controls_event(self, e, mouse):
        for c in self.controls:
            if not isinstance(c, Spacer) and c.event(e, mouse):
                return True
        return False

    def draw_header(self, surf):
        eb = f"{self.num:02d} / {self.total:02d}   ·   {self.title_en.upper()}"
        text.draw(surf, eb, (X0, EYEBROW_Y), 14, T.muted, "semibold")
        text.draw(surf, self.title, (X0, TITLE_Y), 38, T.ink, "bold")
        fit_line(surf, self.takeaway, (X0, TAKE_Y), 23, T.ink2, "medium", X1 - X0, 18)
        fit_line(surf, self.subtitle, (X0, SUB_Y), 17, T.muted, "regular", X1 - X0, 14)

    def draw_footnote(self, surf):
        src = self.source_text()
        if not src:
            return
        lab_w = text.width("출처", 14, "semibold") + 12
        lines = text.wrap(src, 14, CW - lab_w)
        y = FOOT_Y if len(lines) == 1 else FOOT_Y - 10
        pygame.draw.line(surf, T.grid, (X0, y - 14), (X1, y - 14), 1)
        text.draw(surf, "출처", (X0, y), 14, T.muted, "semibold")
        for i, ln in enumerate(lines[:2]):
            text.draw(surf, ln, (X0 + lab_w, y + i * 20), 14, T.faint if not T.dark else T.muted)

    # chart-title helper used by most pages
    @staticmethod
    def chart_title(surf, x, y, title, sub=None, size=19):
        text.draw(surf, title, (x, y), size, T.ink, "semibold")
        if sub:
            text.draw(surf, sub, (x, y + size + 9), 14, T.muted)
        return y + size + (34 if sub else 14)

    @staticmethod
    def missing(surf, rect, what="데이터 없음"):
        rect = pygame.Rect(rect)
        gfx.fill_alpha(surf, (*T.hover, 255), rect, 12)
        text.draw(surf, "데이터 없음", rect.center, 20, T.muted, "semibold", anchor="center")
        text.draw(surf, what, (rect.centerx, rect.centery + 28), 14, T.faint, anchor="midtop")


def fit_line(surf, s, pos, size, color, weight, max_w, min_size):
    """One header line: shrink the font down to min_size to fit, then ellipsize."""
    sz = size
    while sz > min_size and text.width(s, sz, weight) > max_w:
        sz -= 1
    if text.width(s, sz, weight) > max_w:
        while s and text.width(s + "…", sz, weight) > max_w:
            s = s[:-1]
        s += "…"
    dy = (size - sz) // 2
    return text.draw(surf, s, (pos[0], pos[1] + dy), sz, color, weight)


class Spacer:
    def __init__(self, w):
        self.w = w
