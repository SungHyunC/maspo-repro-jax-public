# -*- coding: utf-8 -*-
"""Shared figure style: fonts per language, the BRIEF palette, width presets, helpers, saving.

English figures: Times New Roman + STIX math. Korean figures: Noto Sans KR (R/fonts/NotoSansKR, converted to TrueType
outlines in fonts_ttf/ by otf2ttf.py so that PDF Type 42 embedding works). Slide variant: Pretendard (same conversion).
Never DejaVu Sans. Minus signs are U+2212 (axes.unicode_minus=True; every font used has the glyph).
"""
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
FIGROOT = os.path.join(R, "figures")
DATA = os.path.join(R, "data")

# widths in inches (name -> inches). col = one column of a two-column Korean conference layout (KCC) ~3.3 in
WIDTHS = {"single": 3.5, "double": 7.16, "text": 6.5, "col": 3.3, "rlj": 5.5}   # rlj = RLJ/RLC text width (5.5 in)
NARROW = 4.5          # below this width a figure uses its stacked (narrow) layout

# ---------------------------------------------------------------- palette (BRIEF section 5, exact hex)
C = {
    "spo": "#1F5AA6", "ppo": "#B5651D", "mars": "#2A9D8F", "fc": "#7F7F7F", "d1b": "#7B4FA0", "paper": "#111111",
    "jax": "#3B7DD8", "jsbsim": "#C2410C", "blue": "#2F6FDE", "red": "#D64545",
    "shield": "#0EA5E9", "safe": "#16A34A", "geo": "#F59E0B", "planner": "#E11D48",
    "ink": "#111827", "muted": "#6B7280", "grid": "#E5E7EB", "bg": "#FFFFFF",
}
# derived, documented roles (not new identities): one-hue slate ordinal ramp (validated with the dataviz validator
# --ordinal: monotone L, light end 2.56:1 on white) used for ordered categories (options attack>engage>defend, battle
# sizes 3<5<10, conditions off/on), a neutral 'off' gray, and the draw midpoint of W/D/L
SLATE = ("#94A3B8", "#64748B", "#334155")          # light -> dark
SLATE4 = ("#A9B4C2", "#7C8899", "#4E5B6E", "#1E293B")
OFF = "#9CA3AF"                                      # 'without' / reference condition (2.54:1)
LIGHT = "#E2E8F0"                                    # survived / empty share (always labelled)
WDL = ("#2F6FDE", "#C9CED6", "#D64545")             # win = blue team, draw = neutral, loss = red team
OPT = ("#334155", "#64748B", "#94A3B8")             # attack, engage, defend (ordinal: aggressive -> defensive)
SIZE = {3: SLATE[0], 5: SLATE[1], 10: SLATE[2]}
SIZE_MK = {3: "o", 5: "s", 10: "^"}

PT = 1 / 72.0
FS = {"base": 8.0, "label": 8.0, "tick": 7.5, "legend": 7.5, "title": 8.5, "ann": 7.5, "small": 7.0}

_FONTS_DONE = set()


def _register(lang, slide=False):
    key = (lang, slide)
    if key in _FONTS_DONE:
        return
    # drop the system variable fonts (default instance = Thin) and register our static TrueType conversions
    fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if "-VF" not in os.path.basename(f.fname)
                              or "Noto" not in f.name]
    for p in glob.glob(os.path.join(HERE, "fonts_ttf", "*.ttf")):
        if all(os.path.normcase(p) != os.path.normcase(f.fname) for f in fm.fontManager.ttflist):
            fm.fontManager.addfont(p)
    _FONTS_DONE.add(key)


def setup(lang="en", slide=False):
    """rcParams for one language ('en' | 'ko'); slide=True uses Pretendard for both"""
    _register(lang, slide)
    if slide:
        fam = ["Pretendard"]
        math = "custom"
    elif lang == "ko":
        fam = ["Noto Sans KR"]
        math = "custom"
    else:
        fam = ["Times New Roman"]
        math = "stix"
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": fam, "font.size": FS["base"], "axes.labelsize": FS["label"], "axes.titlesize": FS["title"],
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "legend.fontsize": FS["legend"],
        "legend.title_fontsize": FS["legend"], "figure.titlesize": FS["title"],
        "mathtext.fontset": math, "mathtext.rm": fam[0], "mathtext.it": fam[0] + ":italic", "mathtext.bf": fam[0] + ":bold",
        "axes.unicode_minus": True, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "axes.edgecolor": C["muted"], "axes.linewidth": 0.6, "axes.labelcolor": C["ink"], "text.color": C["ink"],
        "xtick.color": C["muted"], "ytick.color": C["muted"], "xtick.labelcolor": C["ink"], "ytick.labelcolor": C["ink"],
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "grid.color": C["grid"], "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.titlepad": 3.0, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelpad": 2.0,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4, "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
        "lines.linewidth": 1.2, "lines.markersize": 4.0, "patch.linewidth": 0.0,
        "figure.facecolor": C["bg"], "axes.facecolor": C["bg"], "savefig.facecolor": C["bg"],
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 2 * PT,
        "figure.constrained_layout.w_pad": 2 * PT, "figure.constrained_layout.hspace": 0.04,
        "figure.constrained_layout.wspace": 0.04,
        "hatch.linewidth": 0.6, "hatch.color": C["bg"],
        "savefig.dpi": 300,
    })


def is_narrow(W):
    return W < NARROW


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=C["grid"], lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def panel(ax, letter, title=None, lang="en"):
    """'(a) title' as a left-aligned bold axes title"""
    t = f"({letter})" + (f" {title}" if title else "")
    ax.set_title(t, loc="left", fontsize=FS["title"], fontweight="bold", color=C["ink"])


def paper_hline(ax, y, x0=None, x1=None, label=None, lw=0.9, **kw):
    """the paper's reported value: #111111 dashed (BRIEF)"""
    if x0 is None:
        return ax.axhline(y, color=C["paper"], ls=(0, (4, 2)), lw=lw, label=label, zorder=4, **kw)
    return ax.plot([x0, x1], [y, y], color=C["paper"], ls=(0, (4, 2)), lw=lw, label=label, zorder=4, **kw)[0]


def paper_vline(ax, x, label=None, lw=0.9, **kw):
    return ax.axvline(x, color=C["paper"], ls=(0, (4, 2)), lw=lw, label=label, zorder=4, **kw)


def paper_handle(label):
    return Line2D([], [], color=C["paper"], ls=(0, (4, 2)), lw=0.9, label=label)


def mk_handle(label, color, marker="o", filled=True, ms=4.5, ls="none", lw=1.2):
    return Line2D([], [], color=color, marker=marker, ls=ls, lw=lw, ms=ms, mfc=color if filled else "white",
                  mec=color, mew=1.0, label=label)


def patch_handle(label, color, hatch=None):
    return Patch(facecolor=color, edgecolor=C["bg"] if not hatch else C["bg"], hatch=hatch, lw=0.0, label=label)


def text_on(color):
    """ink or white for text inside a filled mark, by luminance"""
    c = matplotlib.colors.to_rgb(color)
    lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    return "white" if lum < 0.55 else C["ink"]


def bar_label_fits(ax, fig, width_data, text, fontsize):
    """True if `text` fits inside a horizontal span of width_data (data units) with padding"""
    r = fig.canvas.get_renderer()
    t = ax.text(0, 0, text, fontsize=fontsize)
    bb = t.get_window_extent(renderer=r)
    t.remove()
    x0 = ax.transData.transform((0, 0))[0]
    x1 = ax.transData.transform((width_data, 0))[0]
    return (x1 - x0) > bb.width + 4


def save(fig, name, lang, wtag, outroot=None):
    out = os.path.join(outroot or FIGROOT, lang)
    os.makedirs(out, exist_ok=True)
    base = os.path.join(out, f"{name}_{wtag}")
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png", dpi=300)
    plt.close(fig)
    return base
