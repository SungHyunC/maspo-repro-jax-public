# -*- coding: utf-8 -*-
"""Prepare local TrueType outlines for the optional Pretendard slide-size figures."""
import os
import sys

from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

HERE = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts_ttf")


def otf_to_ttf(src, dst, max_err=1.0):
    f = TTFont(src)
    assert f.sfntVersion == "OTTO" and "CFF " in f
    order = f.getGlyphOrder()
    gs = f.getGlyphSet()
    f["loca"] = newTable("loca")
    f["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = {}
    for name in order:
        pen = TTGlyphPen(gs)
        gs[name].draw(Cu2QuPen(pen, max_err, reverse_direction=True))
        glyf.glyphs[name] = pen.glyph()
    del f["CFF "]
    if "VORG" in f:
        del f["VORG"]
    glyf.compile(f)
    hmtx = f["hmtx"]
    for name, g in glyf.glyphs.items():
        if hasattr(g, "xMin"):
            hmtx[name] = (hmtx[name][0], g.xMin)
    f["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    maxp.maxZones, maxp.maxTwilightPoints, maxp.maxStorage = 1, 0, 0
    maxp.maxFunctionDefs = maxp.maxInstructionDefs = maxp.maxStackElements = maxp.maxSizeOfInstructions = 0
    maxp.maxComponentElements = max(len(getattr(g, "components", []) or []) for g in glyf.glyphs.values())
    maxp.compile(f)
    post = f["post"]
    post.formatType = 2.0
    post.extraNames, post.mapping, post.glyphOrder = [], {}, order
    try:
        post.compile(f)
    except OverflowError:
        post.formatType = 3.0
    f.sfntVersion = "\000\001\000\000"
    f.save(dst)


if __name__ == "__main__":
    os.makedirs(DST, exist_ok=True)
    folder = os.path.join(HERE, "..", "dashboard", "fonts")
    for weight in ("Regular", "SemiBold", "Bold"):
        stem = f"Pretendard-{weight}"
        out = os.path.join(DST, stem + ".ttf")
        if "--force" in sys.argv or not os.path.isfile(out):
            otf_to_ttf(os.path.join(folder, stem + ".otf"), out)
            print("wrote", out)
