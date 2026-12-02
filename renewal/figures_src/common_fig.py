# -*- coding: utf-8 -*-
"""Data access (R/data only) and bilingual text helpers shared by the figure modules."""
import functools
import json
import os

import pandas as pd

from style import DATA


@functools.lru_cache(maxsize=None)
def csv(name):
    return pd.read_csv(os.path.join(DATA, name))


@functools.lru_cache(maxsize=None)
def js(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


class Tr:
    """tr('english', '한국어') -> string of the current language"""

    def __init__(self, lang):
        self.lang = lang

    def __call__(self, en, ko):
        return ko if self.lang == "ko" else en

    def size(self, n):
        return f"{n}대{n}" if self.lang == "ko" else f"{n}v{n}"

    def pct(self, x, nd=0):
        return f"{x:.{nd}f}%" if self.lang == "en" else f"{x:.{nd}f}%"


def fmt(x, nd=1):
    """number with U+2212 minus"""
    s = f"{x:.{nd}f}"
    return s.replace("-", "−")


def sgn(x, nd=1):
    s = f"{x:+.{nd}f}"
    return s.replace("-", "−")


def r1h(x, nd=1):
    """round half up (80.25 -> 80.3), as the manuscripts print"""
    from decimal import ROUND_HALF_UP, Decimal
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(round(float(x), 9))).quantize(q, rounding=ROUND_HALF_UP))
