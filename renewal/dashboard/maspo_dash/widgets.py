"""UI controls: segmented toggle, stepper, icon button and timeline scrubber."""
from __future__ import annotations

import pygame

from . import gfx, text
from .anim import Tween, ease_out_cubic
from .theme import T, mix


class Segmented:
    H = 40

    def __init__(self, options, value, on_change=None, label=None, size=16):
        self.options = list(options)          # [(key, label)]
        self.value = value
        self.on_change = on_change
        self.label = label
        self.size = size
        self.rects = []
        self.box = pygame.Rect(0, 0, 0, 0)
        self.pill_x = Tween(0.0, 0.28, ease_out_cubic)
        self.pill_w = Tween(0.0, 0.28, ease_out_cubic)
        self._placed = False

    def layout(self, x, y):
        lx = x
        if self.label:
            lx += text.width(self.label, 14, "medium") + 12
        cx = lx + 4
        self.rects = []
        for key, lab in self.options:
            w = text.width(lab, self.size, "medium") + 34
            self.rects.append(pygame.Rect(cx, y + 4, w, self.H - 8))
            cx += w
        self.box = pygame.Rect(lx, y, cx - lx + 4, self.H)
        self.origin = (x, y)
        i = self._index()
        if not self._placed and self.rects:
            self.pill_x.set(float(self.rects[i].x), instant=True)
            self.pill_w.set(float(self.rects[i].w), instant=True)
            self._placed = True
        return self.box.right - x

    def _index(self):
        for i, (k, _) in enumerate(self.options):
            if k == self.value:
                return i
        return 0

    def set(self, value, notify=True):
        if value == self.value:
            return
        self.value = value
        i = self._index()
        if self.rects:
            self.pill_x.set(float(self.rects[i].x))
            self.pill_w.set(float(self.rects[i].w))
        if notify and self.on_change:
            self.on_change(value)

    def draw(self, surf, mouse):
        if self.label:
            text.draw(surf, self.label, (self.origin[0], self.box.centery), 14, T.muted, "medium", anchor="midleft")
        gfx.rrect(surf, T.control, self.box, 12)
        if self.rects:
            i = self._index()
            px, pw = self.pill_x.get(), self.pill_w.get()
            pill = pygame.Rect(int(px), self.rects[i].y, int(pw), self.rects[i].h)
            if not T.dark:
                gfx.shadow(surf, pill, 9, 6, 26, 1)
            gfx.rrect(surf, T.control_on, pill, 9)
        for (key, lab), r in zip(self.options, self.rects):
            sel = key == self.value
            hov = mouse is not None and r.collidepoint(mouse)
            col = T.ink if sel else (T.ink2 if hov else T.muted)
            text.draw(surf, lab, r.center, self.size, col, "semibold" if sel else "medium", anchor="center")

    def event(self, e, mouse):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and mouse is not None:
            for (key, _), r in zip(self.options, self.rects):
                if r.collidepoint(mouse):
                    self.set(key)
                    return True
        return False

    def hover(self, mouse):
        return mouse is not None and self.box.collidepoint(mouse)

    @property
    def animating(self):
        return self.pill_x.active


class Stepper:
    """Numbered steps joined by a line; click a step to open it."""

    def __init__(self, labels, value=0, on_change=None):
        self.labels = labels
        self.value = value
        self.on_change = on_change
        self.rects = []
        self.prog = Tween(float(value), 0.35, ease_out_cubic)

    def layout(self, x, y, w):
        n = len(self.labels)
        self.x, self.y, self.w = x, y, w
        step = w / n
        self.centers = [(x + step * (i + 0.5), y + 22) for i in range(n)]
        self.rects = [pygame.Rect(int(x + step * i), y, int(step), 78) for i in range(n)]
        return 78

    def set(self, v):
        v = max(0, min(len(self.labels) - 1, v))
        if v != self.value:
            self.value = v
            self.prog.set(float(v))
            if self.on_change:
                self.on_change(v)

    def draw(self, surf, mouse):
        if not self.rects:
            return
        c0, c1 = self.centers[0], self.centers[-1]
        pygame.draw.line(surf, T.grid, (c0[0], c0[1]), (c1[0], c1[1]), 3)
        pv = self.prog.get()
        i0 = int(pv)
        frac = pv - i0
        xa = self.centers[0][0]
        xb = self.centers[min(i0, len(self.centers) - 1)][0]
        if i0 + 1 < len(self.centers):
            xb += (self.centers[i0 + 1][0] - self.centers[i0][0]) * frac
        pygame.draw.line(surf, T.accent, (xa, c0[1]), (xb, c0[1]), 3)
        for i, (c, lab, r) in enumerate(zip(self.centers, self.labels, self.rects)):
            hov = mouse is not None and r.collidepoint(mouse)
            done = i <= self.value
            cur = i == self.value
            if cur:
                gfx.dot(surf, mix(T.card, T.accent, 0.18), c, 21)
            gfx.dot(surf, T.accent if done else (T.hover if hov else T.card), c, 15, ring=T.accent if done else T.axis, ring_w=2)
            text.draw(surf, str(i + 1), c, 16, T.accent_ink if done else T.muted, "bold", anchor="center")
            col = T.ink if cur else (T.ink2 if hov else T.muted)
            text.draw(surf, lab, (c[0], c[1] + 30), 15, col, "semibold" if cur else "medium", anchor="midtop")

    def event(self, e, mouse):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and mouse is not None:
            for i, r in enumerate(self.rects):
                if r.collidepoint(mouse):
                    self.set(i)
                    return True
        return False

    @property
    def animating(self):
        return self.prog.active


class IconButton:
    def __init__(self, rect, draw_icon, on_click=None, tip=None):
        self.rect = pygame.Rect(rect)
        self.draw_icon = draw_icon
        self.on_click = on_click
        self.tip = tip

    def draw(self, surf, mouse, active=False):
        hov = mouse is not None and self.rect.collidepoint(mouse)
        gfx.rrect(surf, T.accent if active else (T.hover if hov else T.control), self.rect, 10)
        self.draw_icon(surf, T.accent_ink if active else T.ink, self.rect.center)

    def event(self, e, mouse):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and mouse is not None and self.rect.collidepoint(mouse):
            if self.on_click:
                self.on_click()
            return True
        return False


class Scrubber:
    """Timeline with event ticks and a draggable playhead."""

    def __init__(self, t0=0.0, t1=1.0, on_seek=None):
        self.t0, self.t1 = t0, t1
        self.value = t0
        self.on_seek = on_seek
        self.rect = pygame.Rect(0, 0, 10, 10)
        self.drag = False
        self.ticks = []          # (t, color, label)

    def layout(self, rect):
        self.rect = pygame.Rect(rect)

    def tx(self, t):
        span = (self.t1 - self.t0) or 1
        return self.rect.left + (t - self.t0) / span * self.rect.w

    def t_at(self, x):
        f = (x - self.rect.left) / max(1, self.rect.w)
        return self.t0 + max(0.0, min(1.0, f)) * (self.t1 - self.t0)

    def draw(self, surf, mouse):
        r = self.rect
        cy = r.centery
        gfx.rrect(surf, T.control, pygame.Rect(r.left, cy - 4, r.w, 8), 4)
        x = self.tx(self.value)
        gfx.rrect(surf, T.accent, pygame.Rect(r.left, cy - 4, max(4, x - r.left), 8), 4)
        for t, col, lab in self.ticks:
            tx = self.tx(t)
            pygame.draw.line(surf, col, (tx, cy - 14), (tx, cy - 7), 3)
        hov = mouse is not None and r.inflate(0, 20).collidepoint(mouse)
        gfx.dot(surf, T.accent, (x, cy), 10 if (hov or self.drag) else 8, ring=T.card, ring_w=3)

    def event(self, e, mouse):
        if mouse is None:
            return False
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.rect.inflate(0, 24).collidepoint(mouse):
            self.drag = True
            self._seek(mouse[0])
            return True
        if e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.drag:
            self.drag = False
            return True
        if e.type == pygame.MOUSEMOTION and self.drag:
            self._seek(mouse[0])
            return True
        return False

    def _seek(self, x):
        self.value = self.t_at(x)
        if self.on_seek:
            self.on_seek(self.value)
