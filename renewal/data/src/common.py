# -*- coding: utf-8 -*-
"""Shared paths and helpers of the data-layer build (R/data/src).

ORIG (read-only) is the original deliverable; every value written to R/data comes from a file below ORIG.
"""
import json
import math
import os

import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORIG = os.environ.get("MASPO_ARCHIVE", os.path.join(R, "archive"))
S06 = ORIG + "/06_결과_요약데이터"
GD = ORIG + "/09_프로젝트_전체/GoogleDrive_MASPO_repro"
RV = GD + "/report_v4"
JX = GD + "/sim2sim_jax"
RES = JX + "/results_v4"
OUT = os.environ.get("MASPO_DATA_OUT", os.path.join(R, "data"))

# ORIG-relative labels used in the data dictionary
L06 = "ORIG/06_결과_요약데이터"
LGD = "ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro"
LRV = LGD + "/report_v4"
LJX = LGD + "/sim2sim_jax"
LRES = LJX + "/results_v4"

SIZES = (3, 5, 10)
MANIFEST = {}       # file name -> {"desc", "source", "rows", "columns": {col: desc}, "group"}
CHECKS = []         # (status, item, detail)

# column descriptions shared by many files (a file may override them)
COMMON_COLS = {
    "algo": "algorithm: MA-SPO | MA-PPO | MA-MARS | FC-SPO | rule (scripted)",
    "update": "commander update style: public (public HHMARL code: one shared minibatch and critic) | rllib (RLlib-style: per-policy minibatches and critics) | '' if not applicable",
    "family": "run-family code (see t1_families.csv)",
    "tag": "run tag of the commander (sim2sim_jax run folder / result-file name); 'maspo' = public-code MA-SPO seed 1",
    "seed": "training seed number",
    "sim": "evaluation simulator: jax (our JAX port, GPU) | jsbsim (JSBSim, CPU)",
    "size": "battle size n of an n-vs-n battle (3, 5 or 10)",
    "battles": "number of evaluated battles (episodes)",
    "win_pct": "win rate (%) = all opponents destroyed",
    "draw_pct": "draw rate (%) = neither side destroyed",
    "loss_pct": "loss rate (%) = all own aircraft destroyed",
    "source": "ORIG-relative source file (and key) of the row",
}


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summ(path):
    """'summary' block of a result JSON, or None"""
    try:
        return jload(path)["summary"]
    except (OSError, ValueError, KeyError):
        return None


def pct(x, nd=4):
    return None if x is None else round(100.0 * x, nd)


def rnd(x, nd=6):
    if x is None:
        return None
    try:
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
    except TypeError:
        return x
    return round(float(x), nd)


def emit(name, df, desc, source, cols=None, group=""):
    """write one tidy CSV and register it for DATA_DICTIONARY.md"""
    path = os.path.join(OUT, name)
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    cdesc = {}
    for c in df.columns:
        cdesc[c] = (cols or {}).get(c) or COMMON_COLS.get(c) or ""
    MANIFEST[name] = {"desc": desc, "source": source, "rows": int(len(df)), "columns": cdesc, "group": group,
                      "format": "csv"}
    return path


def emit_json(name, obj, desc, source, keys=None, group=""):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    MANIFEST[name] = {"desc": desc, "source": source, "rows": None, "columns": keys or {}, "group": group,
                      "format": "json"}
    return path


def check(ok, item, detail):
    CHECKS.append(("OK" if ok else "MISMATCH", item, detail))


def note(item, detail, status="NOTE"):
    CHECKS.append((status, item, detail))


def near(a, b, tol):
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol
