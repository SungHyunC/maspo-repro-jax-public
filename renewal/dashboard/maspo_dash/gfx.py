"""Anti-aliased drawing primitives on top of pygame-ce 2.5 (aaline with width, filled aacircle)."""
from __future__ import annotations

import math
from functools import lru_cache

import pygame

from .theme import T


def P(p):
    return (float(p[0]), float(p[1]))


def line(surf, color, a, b, w=2):
    pygame.draw.aaline(surf, color[:3], P(a), P(b), max(1, int(round(w))))


def polyline(surf, color, pts, w=2, closed=False):
    pts = [P(p) for p in pts if p is not None]
    if len(pts) < 2:
        return
    if w <= 1:
        pygame.draw.aalines(surf, color[:3], closed, pts)
        return
    seq = pts + ([pts[0]] if closed else [])
    for a, b in zip(seq, seq[1:]):
        pygame.draw.aaline(surf, color[:3], a, b, int(round(w)))
    r = w / 2.0
    if r >= 1:
        prev = seq[0]
        for p in seq[1:-1]:
            if abs(p[0] - prev[0]) + abs(p[1] - prev[1]) > 5:
                pygame.draw.aacircle(surf, color[:3], p, r)
            prev = p


def dashed(surf, color, pts, w=2, dash=9, gap=7):
    pts = [P(p) for p in pts]
    on, rem = True, dash
    for a, b in zip(pts, pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg = math.hypot(dx, dy)
        if seg == 0:
            continue
        ux, uy = dx / seg, dy / seg
        pos = 0.0
        while pos < seg:
            step = min(rem, seg - pos)
            if on:
                p0 = (a[0] + ux * pos, a[1] + uy * pos)
                p1 = (a[0] + ux * (pos + step), a[1] + uy * (pos + step))
                pygame.draw.aaline(surf, color[:3], p0, p1, max(1, int(round(w))))
            pos += step
            rem -= step
            if rem <= 1e-6:
                on = not on
                rem = dash if on else gap


def dot(surf, color, c, r, ring=None, ring_w=2):
    if ring is not None:
        pygame.draw.aacircle(surf, ring[:3], P(c), r + ring_w)
    pygame.draw.aacircle(surf, color[:3], P(c), r)


def ring(surf, color, c, r, w=2):
    pygame.draw.aacircle(surf, color[:3], P(c), r, max(1, int(w)))


def diamond(surf, color, c, r, ring_col=None, ring_w=2):
    x, y = c
    if ring_col is not None:
        rr = r + ring_w * 1.4
        pts = [(x, y - rr), (x + rr, y), (x, y + rr), (x - rr, y)]
        pygame.draw.polygon(surf, ring_col[:3], pts)
        pygame.draw.aalines(surf, ring_col[:3], True, pts)
    rr = r * 1.25
    pts = [(x, y - rr), (x + rr, y), (x, y + rr), (x - rr, y)]
    pygame.draw.polygon(surf, color[:3], pts)
    pygame.draw.aalines(surf, color[:3], True, pts)


def square(surf, color, c, r, ring_col=None, ring_w=2):
    x, y = c
    if ring_col is not None:
        rrect(surf, ring_col, pygame.Rect(x - r - ring_w, y - r - ring_w, 2 * (r + ring_w), 2 * (r + ring_w)), 3)
    rrect(surf, color, pygame.Rect(x - r, y - r, 2 * r, 2 * r), 2)


def triangle(surf, color, c, r, ring_col=None, up=True):
    x, y = c
    s = 1 if up else -1
    pts = [(x, y - s * r * 1.2), (x + r * 1.1, y + s * r * 0.8), (x - r * 1.1, y + s * r * 0.8)]
    pygame.draw.polygon(surf, color[:3], pts)
    pygame.draw.aalines(surf, color[:3], True, pts)


def marker(surf, kind, color, c, r, ring_col=None):
    if kind == "diamond":
        diamond(surf, color, c, r, ring_col)
    elif kind == "square":
        square(surf, color, c, r, ring_col)
    elif kind == "triangle":
        triangle(surf, color, c, r, ring_col)
    elif kind == "hollow":
        if ring_col is not None:
            pygame.draw.aacircle(surf, ring_col[:3], P(c), r + 2)
        pygame.draw.aacircle(surf, color[:3], P(c), r, 2)
    else:
        dot(surf, color, c, r, ring_col)


def rrect(surf, color, rect, r=8):
    rect = pygame.Rect(rect)
    if rect.w <= 0 or rect.h <= 0:
        return
    r = int(max(0, min(r, rect.w // 2, rect.h // 2)))
    col = color[:3]
    if r < 2:
        pygame.draw.rect(surf, col, rect)
        return
    x, y, w, h = rect
    pygame.draw.rect(surf, col, (x + r, y, w - 2 * r, h))
    pygame.draw.rect(surf, col, (x, y + r, w, h - 2 * r))
    pygame.draw.aacircle(surf, col, (x + r, y + r), r, 0, draw_top_left=True)
    pygame.draw.aacircle(surf, col, (x + w - r - 1, y + r), r, 0, draw_top_right=True)
    pygame.draw.aacircle(surf, col, (x + r, y + h - r - 1), r, 0, draw_bottom_left=True)
    pygame.draw.aacircle(surf, col, (x + w - r - 1, y + h - r - 1), r, 0, draw_bottom_right=True)


def rrect_outline(surf, color, rect, r=8, w=1):
    rect = pygame.Rect(rect)
    pygame.draw.rect(surf, color[:3], rect, w, border_radius=int(r))


def alpha_layer(size):
    return pygame.Surface((max(1, int(size[0])), max(1, int(size[1]))), pygame.SRCALPHA)


def fill_alpha(surf, rgba, rect, r=0):
    rect = pygame.Rect(rect)
    if rect.w <= 0 or rect.h <= 0:
        return
    if len(rgba) < 4 or rgba[3] >= 255:
        rrect(surf, rgba, rect, r) if r else pygame.draw.rect(surf, rgba[:3], rect)
        return
    layer = alpha_layer(rect.size)
    if r:
        pygame.draw.rect(layer, rgba, layer.get_rect(), border_radius=int(r))
    else:
        layer.fill(rgba)
    surf.blit(layer, rect.topleft)


def poly_alpha(surf, rgba, pts):
    if len(pts) < 3:
        return
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0 = int(math.floor(min(xs))) - 1, int(math.floor(min(ys))) - 1
    x1, y1 = int(math.ceil(max(xs))) + 1, int(math.ceil(max(ys))) + 1
    if x1 - x0 <= 0 or y1 - y0 <= 0 or (x1 - x0) * (y1 - y0) > 4_000_000:
        return
    layer = alpha_layer((x1 - x0, y1 - y0))
    loc = [(p[0] - x0, p[1] - y0) for p in pts]
    pygame.draw.polygon(layer, rgba, loc)
    surf.blit(layer, (x0, y0))


def circle_alpha(surf, rgba, c, r):
    r = max(1, int(math.ceil(r)))
    layer = alpha_layer((2 * r + 4, 2 * r + 4))
    pygame.draw.aacircle(layer, rgba, (r + 2, r + 2), r)
    surf.blit(layer, (int(c[0]) - r - 2, int(c[1]) - r - 2))


def line_alpha(surf, rgba, a, b, w=2):
    x0, y0 = min(a[0], b[0]) - w - 2, min(a[1], b[1]) - w - 2
    x1, y1 = max(a[0], b[0]) + w + 2, max(a[1], b[1]) + w + 2
    layer = alpha_layer((x1 - x0, y1 - y0))
    pygame.draw.aaline(layer, rgba, (a[0] - x0, a[1] - y0), (b[0] - x0, b[1] - y0), max(1, int(w)))
    surf.blit(layer, (int(x0), int(y0)))


def vbar(surf, color, x0, x1, y_base, y_end, r=4):
    """Vertical bar growing from y_base to y_end; the data end is rounded, the baseline end square."""
    x0, x1 = int(round(min(x0, x1))), int(round(max(x0, x1)))
    top, bot = (y_end, y_base) if y_end < y_base else (y_base, y_end)
    rect = pygame.Rect(x0, int(round(top)), max(1, x1 - x0), max(1, int(round(bot - top))))
    rr = int(min(r, rect.w // 2, rect.h))
    if rr < 2:
        pygame.draw.rect(surf, color[:3], rect)
        return rect
    if y_end < y_base:
        pygame.draw.rect(surf, color[:3], rect, border_top_left_radius=rr, border_top_right_radius=rr)
    else:
        pygame.draw.rect(surf, color[:3], rect, border_bottom_left_radius=rr, border_bottom_right_radius=rr)
    return rect


def hbar(surf, color, y0, y1, x_base, x_end, r=4):
    y0, y1 = int(round(min(y0, y1))), int(round(max(y0, y1)))
    left, right = (x_base, x_end) if x_end >= x_base else (x_end, x_base)
    rect = pygame.Rect(int(round(left)), y0, max(1, int(round(right - left))), max(1, y1 - y0))
    rr = int(min(r, rect.h // 2, rect.w))
    if rr < 2:
        pygame.draw.rect(surf, color[:3], rect)
        return rect
    if x_end >= x_base:
        pygame.draw.rect(surf, color[:3], rect, border_top_right_radius=rr, border_bottom_right_radius=rr)
    else:
        pygame.draw.rect(surf, color[:3], rect, border_top_left_radius=rr, border_bottom_left_radius=rr)
    return rect


@lru_cache(maxsize=64)
def _shadow(w, h, r, blur, rgb, alpha):
    pad = blur * 2
    s = pygame.Surface((w + 2 * pad, h + 2 * pad), pygame.SRCALPHA)
    pygame.draw.rect(s, (*rgb, alpha), (pad, pad, w, h), border_radius=r)
    try:
        s = pygame.transform.gaussian_blur(s, blur)
    except Exception:  # noqa: BLE001
        s = pygame.transform.box_blur(s, blur)
    return s, pad


def shadow(surf, rect, r=16, blur=18, alpha=22, dy=6):
    rect = pygame.Rect(rect)
    s, pad = _shadow(rect.w, rect.h, int(r), int(blur), tuple(T.shadow), int(alpha))
    surf.blit(s, (rect.x - pad, rect.y - pad + dy))


def card(surf, rect, r=18, fill=None, border=True, elevate=True):
    rect = pygame.Rect(rect)
    if elevate:
        shadow(surf, rect, r, 20, 16 if not T.dark else 60, 6)
    if border:
        rrect(surf, T.border, rect, r)
        rrect(surf, fill or T.card, rect.inflate(-2, -2), r - 1)
    else:
        rrect(surf, fill or T.card, rect, r)


def arrow_head(surf, color, tip, angle, size=10):
    x, y = tip
    a1, a2 = angle + math.radians(152), angle - math.radians(152)
    pts = [(x, y), (x + size * math.cos(a1), y + size * math.sin(a1)), (x + size * math.cos(a2), y + size * math.sin(a2))]
    pygame.draw.polygon(surf, color[:3], pts)
    pygame.draw.aalines(surf, color[:3], True, pts)


def arrow(surf, color, a, b, w=2, head=10):
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    bb = (b[0] - math.cos(ang) * head * 0.7, b[1] - math.sin(ang) * head * 0.7)
    line(surf, color, a, bb, w)
    arrow_head(surf, color, b, ang, head)


# ---------------------------------------------------------------- vector icons (glyphs missing in Pretendard)
def icon_play(surf, color, c, s=10):
    x, y = c
    pts = [(x - s * 0.55, y - s * 0.75), (x + s * 0.8, y), (x - s * 0.55, y + s * 0.75)]
    pygame.draw.polygon(surf, color[:3], pts)
    pygame.draw.aalines(surf, color[:3], True, pts)


def icon_pause(surf, color, c, s=10):
    x, y = c
    rrect(surf, color, pygame.Rect(x - s * 0.6, y - s * 0.75, s * 0.42, s * 1.5), 2)
    rrect(surf, color, pygame.Rect(x + s * 0.18, y - s * 0.75, s * 0.42, s * 1.5), 2)


def icon_sun(surf, color, c, s=10, bg=None):
    x, y = c
    pygame.draw.aacircle(surf, color[:3], (x, y), s * 0.42)
    for i in range(8):
        a = i * math.pi / 4
        line(surf, color, (x + math.cos(a) * s * 0.65, y + math.sin(a) * s * 0.65),
             (x + math.cos(a) * s * 0.92, y + math.sin(a) * s * 0.92), 2)


def icon_moon(surf, color, c, s=10, bg=(0, 0, 0)):
    x, y = c
    pygame.draw.aacircle(surf, color[:3], (x, y), s * 0.78)
    pygame.draw.aacircle(surf, bg[:3], (x + s * 0.38, y - s * 0.3), s * 0.62)


def icon_check(surf, color, c, s=10, w=3):
    x, y = c
    polyline(surf, color, [(x - s * 0.55, y + s * 0.02), (x - s * 0.15, y + s * 0.42), (x + s * 0.6, y - s * 0.45)], w)


def icon_cross(surf, color, c, s=10, w=3):
    x, y = c
    line(surf, color, (x - s * 0.45, y - s * 0.45), (x + s * 0.45, y + s * 0.45), w)
    line(surf, color, (x - s * 0.45, y + s * 0.45), (x + s * 0.45, y - s * 0.45), w)


def icon_camera(surf, color, c, s=10):
    x, y = c
    rrect(surf, color, pygame.Rect(x - s, y - s * 0.55, 2 * s, s * 1.3), 3)
    pygame.draw.rect(surf, color[:3], (x - s * 0.35, y - s * 0.8, s * 0.7, s * 0.4))
    pygame.draw.aacircle(surf, T.card, (x, y + s * 0.1), s * 0.42)
    pygame.draw.aacircle(surf, color[:3], (x, y + s * 0.1), s * 0.26)


def jet_glyph(surf, color, c, s=12, angle=0.0):
    """Top-view delta-wing glyph (brand mark / 2-D map icon)."""
    x, y = c
    base = [(1.0, 0), (-0.15, 0.18), (-0.45, 0.85), (-0.6, 0.85), (-0.5, 0.2), (-0.85, 0.32), (-0.95, 0.32),
            (-0.8, 0), (-0.95, -0.32), (-0.85, -0.32), (-0.5, -0.2), (-0.6, -0.85), (-0.45, -0.85), (-0.15, -0.18)]
    ca, sa = math.cos(angle), math.sin(angle)
    pts = [(x + s * (px * ca - py * sa), y + s * (px * sa + py * ca)) for px, py in base]
    pygame.draw.polygon(surf, color[:3], pts)
    pygame.draw.aalines(surf, color[:3], True, pts)
