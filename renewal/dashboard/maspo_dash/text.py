"""Pretendard text rendering with caching, anchors, wrapping and tabular figures.

Pretendard's default digits are proportional ('1' is narrower than '0'). SDL_ttf cannot switch on the OpenType 'tnum'
feature, so `tabular=True` lays every digit out in a fixed cell (the widest digit) — used for axis ticks, tables and
tooltip values so that columns of numbers line up. Large standalone numbers keep proportional figures.
"""
from __future__ import annotations

import os
from collections import OrderedDict

import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(os.path.dirname(HERE), "fonts")
FILES = {weight.lower(): f"Pretendard-{weight}.otf" for weight in ("Regular", "Medium", "SemiBold", "Bold")}

_fonts: dict = {}
_cache: OrderedDict = OrderedDict()
_CACHE_MAX = 6000
_digit_w: dict = {}
DIGITS = set("0123456789")


def font(size: int, weight: str = "regular") -> pygame.font.Font:
    key = (int(size), weight)
    f = _fonts.get(key)
    if f is None:
        path = os.path.join(FONT_DIR, FILES.get(weight, FILES["regular"]))
        try:
            f = pygame.font.Font(path, int(size))
        except (OSError, FileNotFoundError):
            f = pygame.font.SysFont("malgungothic", int(size))
        _fonts[key] = f
    return f


def _digit_width(f, key):
    w = _digit_w.get(key)
    if w is None:
        w = max(f.size(d)[0] for d in "0123456789")
        _digit_w[key] = w
    return w


def render(text: str, size: int, color, weight: str = "regular", tabular: bool = False) -> pygame.Surface:
    key = (text, int(size), weight, tuple(color), tabular)
    s = _cache.get(key)
    if s is not None:
        _cache.move_to_end(key)
        return s
    f = font(size, weight)
    col = tuple(color[:3])
    if not tabular or not any(ch in DIGITS for ch in text):
        s = f.render(text, True, col)
        if len(color) == 4 and color[3] < 255:
            s.set_alpha(color[3])
    else:
        dw = _digit_width(f, (int(size), weight))
        runs, cur, cur_digit = [], "", None
        for ch in text:
            d = ch in DIGITS
            if cur and d != cur_digit:
                runs.append((cur, cur_digit))
                cur = ""
            cur += ch
            cur_digit = d
        if cur:
            runs.append((cur, cur_digit))
        width = 0
        for r, d in runs:
            width += dw * len(r) if d else f.size(r)[0]
        h = f.get_height()
        s = pygame.Surface((max(1, width), h), pygame.SRCALPHA)
        x = 0
        for r, d in runs:
            if d:
                for ch in r:
                    g = f.render(ch, True, col)
                    s.blit(g, (x + (dw - g.get_width()) // 2, 0))
                    x += dw
            else:
                g = f.render(r, True, col)
                s.blit(g, (x, 0))
                x += g.get_width()
        if len(color) == 4 and color[3] < 255:
            s.set_alpha(color[3])
    _cache[key] = s
    if len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)
    return s


_size_cache: dict = {}


def size(text: str, size_: int, weight: str = "regular", tabular: bool = False):
    key = (text, int(size_), weight, tabular)
    v = _size_cache.get(key)
    if v is not None:
        return v
    if not tabular:
        v = font(size_, weight).size(text)
    else:
        v = render(text, size_, (0, 0, 0), weight, tabular).get_size()
    if len(_size_cache) > 20000:
        _size_cache.clear()
    _size_cache[key] = v
    return v


def width(text, size_, weight="regular", tabular=False):
    return size(text, size_, weight, tabular)[0]


def place(rect: pygame.Rect, pos, anchor: str):
    setattr(rect, anchor, (int(round(pos[0])), int(round(pos[1]))))
    return rect


def draw(surf, text, pos, size_, color, weight="regular", anchor="topleft", tabular=False, alpha=None):
    if text is None or text == "":
        return pygame.Rect(int(pos[0]), int(pos[1]), 0, 0)
    s = render(str(text), size_, color, weight, tabular)
    r = place(s.get_rect(), pos, anchor)
    if alpha is not None and alpha < 255:
        s = s.copy()
        s.set_alpha(alpha)
    surf.blit(s, r)
    return r


_wrap_cache: dict = {}


def wrap(text: str, size_: int, max_w: int, weight: str = "regular"):
    """Greedy wrap at spaces (Korean has spaces between eojeol); very long words break by characters. Cached."""
    key = (str(text), int(size_), int(max_w), weight)
    hit = _wrap_cache.get(key)
    if hit is not None:
        return list(hit)
    out = _wrap(str(text), size_, max_w, weight)
    if len(_wrap_cache) > 4000:
        _wrap_cache.clear()
    _wrap_cache[key] = tuple(out)
    return out


def _wrap(text: str, size_: int, max_w: int, weight: str = "regular"):
    f = font(size_, weight)
    out = []
    for para in str(text).split("\n"):
        words = para.split(" ")
        line = ""
        for w in words:
            cand = w if not line else line + " " + w
            if f.size(cand)[0] <= max_w:
                line = cand
                continue
            if line:
                out.append(line)
            if f.size(w)[0] <= max_w:
                line = w
            else:  # break by characters
                piece = ""
                for ch in w:
                    if f.size(piece + ch)[0] > max_w and piece:
                        out.append(piece)
                        piece = ch
                    else:
                        piece += ch
                line = piece
        out.append(line)
    return out


def draw_wrapped(surf, text, pos, size_, color, max_w, weight="regular", line_h=None, max_lines=None, anchor="topleft"):
    lines = wrap(text, size_, max_w, weight)
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip() + "…"
    lh = line_h or int(size_ * 1.45)
    x, y = pos
    for i, ln in enumerate(lines):
        if anchor == "topleft":
            draw(surf, ln, (x, y + i * lh), size_, color, weight)
        elif anchor == "midtop":
            draw(surf, ln, (x, y + i * lh), size_, color, weight, anchor="midtop")
        elif anchor == "topright":
            draw(surf, ln, (x, y + i * lh), size_, color, weight, anchor="topright")
    return len(lines) * lh


def wrapped_height(text, size_, max_w, weight="regular", line_h=None):
    return len(wrap(text, size_, max_w, weight)) * (line_h or int(size_ * 1.45))


def clear_cache():
    _cache.clear()
    _size_cache.clear()
    _wrap_cache.clear()
