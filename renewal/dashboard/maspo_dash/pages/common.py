"""Shared drawing helpers for pages: stat tiles, notes, value labels, number columns."""
from __future__ import annotations

import pygame

from .. import gfx, text
from ..theme import T


def tile(surf, rect, label, value, sub=None, value_size=44, accent=None, value_color=None, sub2=None):
    rect = pygame.Rect(rect)
    gfx.card(surf, rect, 18)
    x = rect.x + 28
    if accent is not None:
        gfx.rrect(surf, accent, pygame.Rect(rect.x + 28, rect.y + 28, 26, 6), 3)
        y = rect.y + 46
    else:
        y = rect.y + 26
    text.draw(surf, label, (x, y), 15, T.muted, "semibold")
    vy = y + 30
    r = text.draw(surf, value, (x, vy), value_size, value_color or T.ink, "bold")
    yy = r.bottom + 8
    if sub:
        yy += text.draw_wrapped(surf, sub, (x, yy), 15, T.ink2, rect.w - 56, line_h=22)
    if sub2:
        text.draw_wrapped(surf, sub2, (x, yy + 2), 14, T.muted, rect.w - 56, line_h=20)
    return rect


def note(surf, rect, title, body, color=None, icon=None, fit=True):
    rect = pygame.Rect(rect)
    if fit:
        rect.h = min(rect.h, note_height(title, body, rect.w)) if rect.h > 0 else note_height(title, body, rect.w)
    gfx.rrect(surf, T.card2 if not T.dark else T.card2, rect, 14)
    gfx.rrect(surf, color or T.accent, pygame.Rect(rect.x, rect.y + 14, 4, rect.h - 28), 2)
    y = rect.y + 16
    if title:
        text.draw(surf, title, (rect.x + 22, y), 16, T.ink, "semibold")
        y += 28
    text.draw_wrapped(surf, body, (rect.x + 22, y), 15, T.ink2, rect.w - 44, line_h=22)


def note_height(title, body, w):
    h = 32 + (28 if title else 0) + text.wrapped_height(body, 15, w - 44, line_h=22)
    return h


def pill(surf, pos, label, fill, ink=None, size=13, anchor="topleft", pad=10, h=24):
    w = text.width(label, size, "semibold") + 2 * pad
    r = pygame.Rect(0, 0, w, h)
    setattr(r, anchor, (int(pos[0]), int(pos[1])))
    gfx.rrect(surf, fill, r, h // 2)
    text.draw(surf, label, r.center, size, ink or T.on(fill), "semibold", anchor="center")
    return r


def status_badge(surf, pos, ok=True, label=None, size=15):
    col = T.good if ok else T.bad
    x, y = pos
    gfx.dot(surf, col, (x + 11, y + 11), 11)
    if ok:
        gfx.icon_check(surf, (255, 255, 255), (x + 11, y + 11), 9, 2)
    else:
        gfx.icon_cross(surf, (255, 255, 255), (x + 11, y + 11), 8, 2)
    if label:
        return text.draw(surf, label, (x + 30, y + 11), size, T.ink, "semibold", anchor="midleft")
    return pygame.Rect(x, y, 22, 22)


def big_compare(surf, x, y, before, after, unit="%", size=46, color_after=None, label_before=None, label_after=None):
    """before → after with proportional figures."""
    r1 = text.draw(surf, before, (x, y), size, T.muted, "bold")
    ax = r1.right + 18
    gfx.arrow(surf, T.muted, (ax, r1.centery + 2), (ax + 34, r1.centery + 2), 3, 12)
    r2 = text.draw(surf, after, (ax + 52, y), size, color_after or T.ink, "bold")
    r3 = text.draw(surf, unit, (r2.right + 4, r2.bottom - int(size * 0.22)), int(size * 0.5), T.ink2, "semibold",
                   anchor="bottomleft")
    if label_before:
        text.draw(surf, label_before, (r1.x, r1.bottom + 4), 13, T.muted)
    if label_after:
        text.draw(surf, label_after, (r2.x, r2.bottom + 4), 13, T.muted)
    return pygame.Rect(x, y, r3.right - x, r1.h)


def halo_label(surf, label, pos, size=14, color=None, weight="semibold", anchor="center", bg=None, pad=4):
    """Text on a small card-coloured plate so it stays legible on top of lines."""
    w, h = text.size(label, size, weight)
    r = pygame.Rect(0, 0, w + 2 * pad, h)
    setattr(r, anchor, (int(pos[0]), int(pos[1])))
    gfx.rrect(surf, bg or T.card, r, 6)
    text.draw(surf, label, r.center, size, color or T.ink2, weight, anchor="center")
    return r
