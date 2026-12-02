# -*- coding: utf-8 -*-
"""Rebuild every figure of the MA-SPO renewal from R/data.

usage:
  python renewal/figures_src/make_all.py                 # all figures, en+ko, 4 widths
  ... make_all.py --only seeds,planner --lang en --width double                    # a subset
  ... make_all.py --sheets                                                         # also write review contact sheets
Outputs: R/figures/<lang>/<name>_<width>.pdf (vector, TrueType fonts embedded) and .png (300 dpi);
widths: single = 3.5 in (IEEE column), double = 7.16 in (IEEE page), text = 6.5 in (TMLR / thesis), col = 3.3 in
(one column of a two-column Korean conference page). key_results also has a 'slide' variant (Pretendard, 16:9).
"""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402

import style  # noqa: E402
from style import FIGROOT, WIDTHS, save, setup  # noqa: E402

MODULES = ("figs_repro", "figs_causes", "figs_beyond", "figs_thesis")


def registry():
    reg = {}
    for m in MODULES:
        try:
            mod = __import__(m)
        except ModuleNotFoundError:
            continue
        reg.update(mod.FIGS)
    return reg


def contact_sheet(name, langs, widths, out):
    """one PNG per figure showing every language x width variant (for visual review)"""
    from PIL import Image, ImageDraw
    ims = []
    for lang in langs:
        for w in widths:
            p = os.path.join(FIGROOT, lang, f"{name}_{w}.png")
            if os.path.exists(p):
                ims.append((f"{lang}/{w}", Image.open(p).convert("RGB")))
    if not ims:
        return None
    scale = 0.42
    ims = [(t, im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))))) for t, im in ims]
    cols = len(widths)
    rows = (len(ims) + cols - 1) // cols
    cw = max(im.width for _, im in ims) + 20
    rh = [max(im.height for _, im in ims[r * cols:(r + 1) * cols]) + 28 for r in range(rows)]
    sheet = Image.new("RGB", (cw * cols, sum(rh)), "#d9d9d9")
    dr = ImageDraw.Draw(sheet)
    y = 0
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if i >= len(ims):
                break
            t, im = ims[i]
            sheet.paste(im, (c * cw + 10, y + 22))
            dr.text((c * cw + 10, y + 4), t, fill="black")
        y += rh[r]
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f"sheet_{name}.png")
    sheet.save(p)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--lang", default="en,ko")
    ap.add_argument("--width", default=",".join(WIDTHS))
    ap.add_argument("--sheets", action="store_true")
    a = ap.parse_args()
    reg = registry()
    names = [n for n in (a.only.split(",") if a.only else reg) if n]
    langs = a.lang.split(",")
    widths = a.width.split(",")
    done, failed = [], []
    t0 = time.time()
    for name in names:
        fn = reg[name]
        for lang in langs:
            for wt in widths:
                setup(lang)
                try:
                    fig = fn(WIDTHS[wt], lang)
                    save(fig, name, lang, wt)
                    done.append(f"{lang}/{name}_{wt}")
                except Exception:
                    plt.close("all")
                    failed.append(f"{lang}/{name}_{wt}")
                    traceback.print_exc()
        extra = getattr(sys.modules[fn.__module__], "EXTRA", {}).get(name)
        if extra:
            for lang in langs:
                extra(lang)
        if a.sheets:
            contact_sheet(name, langs, widths, os.path.join(FIGROOT, "_review"))
    print(f"{len(done)} figures in {time.time() - t0:.0f} s; failed: {failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
