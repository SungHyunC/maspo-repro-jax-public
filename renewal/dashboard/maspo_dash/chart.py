"""Scales, axes, legends, hit regions and number formatting for the charts."""
from __future__ import annotations

import math

import pygame

from . import gfx, text
from .theme import T

MINUS = "−"
SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


# ---------------------------------------------------------------- formatting
def fmt(v, d=1, sign=False):
    if v is None:
        return "–"
    if isinstance(v, str):
        return v
    s = f"{abs(v):,.{d}f}"
    if v < 0 and float(s.replace(",", "")) != 0:
        return MINUS + s
    return ("+" + s) if sign and v > 0 else s


def pct(v, d=1, sign=False):
    return "–" if v is None else fmt(v, d, sign) + "%"


def pp(v, d=1, sign=True):
    return "–" if v is None else fmt(v, d, sign) + "%p"


def sci(v, d=1):
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    ms = f"{m:.{d}f}".rstrip("0").rstrip(".")
    if ms == "1":
        return f"10{str(e).translate(SUP)}"
    return f"{ms}×10{str(e).translate(SUP)}"


def pfmt(p):
    if p is None:
        return "p 없음"
    if isinstance(p, str):
        s = p.strip()
        if s.startswith("<"):
            try:
                return "p < " + sci(float(s[1:].strip()))
            except ValueError:
                return "p " + s
        try:
            p = float(s)
        except ValueError:
            return "p " + s
    if p < 0.001:
        return "p = " + sci(p)
    if p < 0.01:
        return f"p = {p:.4f}".rstrip("0")
    return f"p = {p:.3f}".rstrip("0").rstrip(".") if p < 0.1 else f"p = {p:.2f}"


# ---------------------------------------------------------------- scales
def nice_step(span, n):
    raw = span / max(1, n)
    mag = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def ticks(lo, hi, n=5):
    if hi <= lo:
        return [lo]
    st = nice_step(hi - lo, n)
    a = math.ceil(lo / st - 1e-9) * st
    out = []
    v = a
    while v <= hi + st * 1e-6:
        out.append(round(v, 10))
        v += st
    return out


class Plot:
    """A rectangular plot area mapping data (x, y) to canvas pixels."""

    def __init__(self, rect, xd=(0, 1), yd=(0, 1), xlog=False, ylog=False):
        self.rect = pygame.Rect(rect)
        self.xd, self.yd = xd, yd
        self.xlog, self.ylog = xlog, ylog

    def _n(self, v, d, log):
        if log:
            v = math.log10(max(v, 1e-300))
            d = (math.log10(d[0]), math.log10(d[1]))
        return (v - d[0]) / (d[1] - d[0]) if d[1] != d[0] else 0.5

    def x(self, v):
        return self.rect.left + self._n(v, self.xd, self.xlog) * self.rect.w

    def y(self, v):
        return self.rect.bottom - self._n(v, self.yd, self.ylog) * self.rect.h

    def xy(self, x, y):
        return (self.x(x), self.y(y))

    def inv_x(self, px):
        t = (px - self.rect.left) / self.rect.w
        if self.xlog:
            return 10 ** (math.log10(self.xd[0]) + t * (math.log10(self.xd[1]) - math.log10(self.xd[0])))
        return self.xd[0] + t * (self.xd[1] - self.xd[0])

    # ------------------------------------------------------------ furniture
    def grid_y(self, surf, tks, f=lambda v: fmt(v, 0), size=15, labels=True, side="left", color=None, gap=12):
        for v in tks:
            yy = int(round(self.y(v)))
            pygame.draw.line(surf, color or T.grid, (self.rect.left, yy), (self.rect.right, yy), 1)
            if labels:
                if side == "left":
                    text.draw(surf, f(v), (self.rect.left - gap, yy), size, T.muted, anchor="midright", tabular=True)
                else:
                    text.draw(surf, f(v), (self.rect.right + gap, yy), size, T.muted, anchor="midleft", tabular=True)

    def grid_x(self, surf, tks, f=lambda v: fmt(v, 0), size=15, labels=True, lines=True, gap=10):
        for v in tks:
            xx = int(round(self.x(v)))
            if lines:
                pygame.draw.line(surf, T.grid, (xx, self.rect.top), (xx, self.rect.bottom), 1)
            if labels:
                text.draw(surf, f(v), (xx, self.rect.bottom + gap), size, T.muted, anchor="midtop", tabular=True)

    def baseline(self, surf, v=None, color=None):
        yy = int(round(self.y(v if v is not None else self.yd[0])))
        pygame.draw.line(surf, color or T.axis, (self.rect.left, yy), (self.rect.right, yy), 1)

    def vline(self, surf, v, color=None):
        xx = int(round(self.x(v)))
        pygame.draw.line(surf, color or T.axis, (xx, self.rect.top), (xx, self.rect.bottom), 1)

    def ylabel(self, surf, s, size=15, dx=0):
        text.draw(surf, s, (self.rect.left + dx, self.rect.top - 14), size, T.muted, anchor="bottomleft")

    def xlabel(self, surf, s, size=15, dy=40):
        text.draw(surf, s, (self.rect.centerx, self.rect.bottom + dy), size, T.muted, anchor="midtop")

    def clip(self, surf):
        surf.set_clip(self.rect.inflate(2, 2))

    def unclip(self, surf):
        surf.set_clip(None)


def log_ticks(lo, hi):
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    return [10.0 ** e for e in range(a, b + 1)]


# ---------------------------------------------------------------- legend
def legend(surf, x, y, items, size=15, gap=26, anchor="left"):
    """items: (label, color, kind) with kind in rect|line|dash|dot|diamond|hollow|band. Returns total width."""
    widths = []
    for lab, col, kind in items:
        widths.append(22 + 8 + text.width(lab, size))
    total = sum(widths) + gap * (len(items) - 1)
    cx = x - total if anchor == "right" else (x - total / 2 if anchor == "center" else x)
    for (lab, col, kind), w in zip(items, widths):
        cy = y
        if kind == "rect":
            gfx.rrect(surf, col, pygame.Rect(cx, cy - 7, 16, 14), 3)
        elif kind == "band":
            gfx.fill_alpha(surf, (*col[:3], 60), pygame.Rect(cx, cy - 7, 22, 14), 3)
        elif kind == "line":
            gfx.line(surf, col, (cx, cy), (cx + 22, cy), 3)
        elif kind == "dash":
            gfx.dashed(surf, col, [(cx, cy), (cx + 22, cy)], 2, 6, 4)
        elif kind in ("dot", "diamond", "hollow", "square", "triangle"):
            gfx.marker(surf, kind, col, (cx + 9, cy), 6)
        text.draw(surf, lab, (cx + 30, cy), size, T.ink2, anchor="midleft")
        cx += w + gap
    return total


# ---------------------------------------------------------------- hit regions + tooltips
class Hits:
    def __init__(self):
        self.items = []

    def clear(self):
        self.items.clear()

    def rect(self, rect, tip, hl=None, key=None):
        r = pygame.Rect(rect)
        self.items.append(("rect", r, tip, hl or ("rect", r), key))

    def circle(self, c, r, tip, hl=None, key=None, hit_r=None):
        self.items.append(("circle", (c, hit_r or max(12, r + 6)), tip, hl or ("circle", c, r), key))

    def find(self, pos):
        if pos is None:
            return None
        best, bd = None, 1e9
        for it in reversed(self.items):
            kind, geom = it[0], it[1]
            if kind == "rect":
                if geom.collidepoint(pos):
                    return it
            else:
                (cx, cy), r = geom
                d = math.hypot(pos[0] - cx, pos[1] - cy)
                if d <= r and d < bd:
                    best, bd = it, d
        return best


def tip(title, rows=(), note=None):
    """rows: (value, label, color|None, kind) — value leads (strong), label follows (muted)."""
    return {"title": title, "rows": list(rows), "note": note}


def draw_tooltip(surf, pos, payload, bounds):
    if not payload:
        return
    pad = 16
    tw = text.width(payload["title"], 15, "semibold") if payload.get("title") else 0
    roww = []
    for row in payload["rows"]:
        val, lab = row[0], row[1]
        roww.append(18 + text.width(val, 18, "bold", tabular=True) + 10 + text.width(lab, 14))
    w = max([tw] + roww + [180]) + 2 * pad
    note_lines = text.wrap(payload["note"], 13, min(380, max(240, w - 2 * pad))) if payload.get("note") else []
    if note_lines:
        w = max(w, min(380, max(text.width(l, 13) for l in note_lines)) + 2 * pad)
    h = pad + (26 if payload.get("title") else 0) + 28 * len(payload["rows"]) + (len(note_lines) * 19 + 8 if note_lines else 0) + pad - 4
    x, y = pos[0] + 18, pos[1] + 18
    if x + w > bounds.right - 8:
        x = pos[0] - w - 18
    if y + h > bounds.bottom - 8:
        y = pos[1] - h - 18
    x, y = max(bounds.left + 8, x), max(bounds.top + 8, y)
    r = pygame.Rect(int(x), int(y), int(w), int(h))
    gfx.shadow(surf, r, 12, 14, 50 if not T.dark else 90, 4)
    gfx.rrect(surf, T.tip_bg, r, 12)
    cy = r.y + pad
    if payload.get("title"):
        text.draw(surf, payload["title"], (r.x + pad, cy), 15, T.tip_muted, "semibold")
        cy += 26
    for row in payload["rows"]:
        val, lab = row[0], row[1]
        col = row[2] if len(row) > 2 else None
        kind = row[3] if len(row) > 3 else "line"
        if col is not None:
            if kind == "line":
                gfx.line(surf, col, (r.x + pad, cy + 12), (r.x + pad + 12, cy + 12), 3)
            else:
                gfx.marker(surf, kind, col, (r.x + pad + 6, cy + 12), 5)
        vx = r.x + pad + (18 if col is not None else 0)
        vr = text.draw(surf, val, (vx, cy + 1), 18, T.tip_ink, "bold", tabular=True)
        text.draw(surf, lab, (vr.right + 10, cy + 4), 14, T.tip_muted)
        cy += 28
    if note_lines:
        cy += 6
        for ln in note_lines:
            text.draw(surf, ln, (r.x + pad, cy), 13, T.tip_muted)
            cy += 19


def draw_highlight(surf, hl):
    if not hl:
        return
    kind = hl[0]
    col = T.ink
    if kind == "circle":
        (cx, cy), r = hl[1], hl[2]
        gfx.ring(surf, T.card, (cx, cy), r + 4, 3)
        gfx.ring(surf, col, (cx, cy), r + 6, 2)
    elif kind == "rect":
        r = pygame.Rect(hl[1]).inflate(6, 6)
        pygame.draw.rect(surf, col, r, 2, border_radius=6)
    elif kind == "line":
        gfx.polyline(surf, col, hl[1], 4)
    elif kind == "vline":
        x, y0, y1 = hl[1], hl[2], hl[3]
        pygame.draw.line(surf, T.muted, (x, y0), (x, y1), 1)


def end_labels(surf, items, min_gap=20, size=14, x_off=12, bounds=None):
    """Direct labels at line ends without overlap: items (x, y, text, weight, color). Labels that had to move get a thin
    leader line back to their point (never stacked loose)."""
    if not items:
        return
    its = sorted([list(i) for i in items], key=lambda i: i[1])
    ys = [i[1] for i in its]
    for _ in range(60):
        moved = False
        for k in range(1, len(ys)):
            if ys[k] - ys[k - 1] < min_gap:
                d = (min_gap - (ys[k] - ys[k - 1])) / 2
                ys[k - 1] -= d
                ys[k] += d
                moved = True
        if bounds is not None:
            for k in range(len(ys)):
                ys[k] = max(bounds[0], min(bounds[1], ys[k]))
        if not moved:
            break
    for it, ly in zip(its, ys):
        x, y, label = it[0], it[1], it[2]
        weight = it[3] if len(it) > 3 else "semibold"
        col = it[4] if len(it) > 4 else T.ink2
        lx = x + x_off
        if abs(ly - y) > 3:
            pygame.draw.aaline(surf, T.faint, (x + 4, y), (lx + 4, ly), 1)
            lx += 8
        text.draw(surf, label, (lx, ly), size, col, weight, anchor="midleft")
