"""Final-level statistics of every skill: JAX run (last 10 % of train_log.jsonl) vs the v3 JSBSim run (last 10 %
of its TensorBoard curve). Prints a markdown table; missing runs are skipped.
usage: python tests/compare_all.py [runs_dir]
"""
import glob
import json
import os
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA

HH = "/home/moiq/sunghyun/GoogleDrive_MASPO_repro/HHMARL_AirCombat"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = ("opp_killed", "agent_killed", "agent_crashed")


def v3_final(run, level):
    pts = {t: [] for t in TAGS}
    for f in glob.glob(f"{HH}/runs_spec3/{run}/events*"):
        ea = EA(f, size_guidance={"scalars": 0})
        ea.Reload()
        for t in TAGS:
            if f"rollout/{t}" in ea.Tags()["scalars"]:
                pts[t] += [(e.step - 30e6 * (level - 1), e.value) for e in ea.Scalars(f"rollout/{t}")]
    out = {}
    for t, p in pts.items():
        if not p:
            return None
        p.sort()
        if p[-1][0] < 29e6:
            return None                       # level not finished yet
        out[t] = float(np.mean([v for s, v in p if s >= 27e6]))
    return out


def jax_final(d):
    p = os.path.join(d, "train_log.jsonl")
    if not os.path.exists(p):
        return None
    L = [json.loads(l) for l in open(p)]
    if not L or L[-1]["step"] < 29.5e6:
        return None
    return {t: float(np.mean([r[t] for r in L if r["step"] >= 27e6])) for t in TAGS} | {"minutes": L[-1]["elapsed_min"]}


def main():
    runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs")
    print("| skill | level | airframe | v3 JSBSim kill / killed / crash | JAX kill / killed / crash | JAX minutes |")
    print("| --- | --- | --- | --- | --- | --- |")
    for m in ("f16", "A4"):
        for t in ("cannon", "track", "escape"):
            for lv in (1, 2, 3, 4):
                name = f"{t}_L{lv}_{m}"
                a = v3_final(name, lv)
                b = jax_final(os.path.join(runs, name))
                if a is None and b is None:
                    continue
                fa = " / ".join(f"{a[k]:.2f}" for k in TAGS) if a else "-"
                fb = " / ".join(f"{b[k]:.2f}" for k in TAGS) if b else "-"
                mins = f"{b['minutes']:.0f}" if b else "-"
                print(f"| {t} | L{lv} | {m} | {fa} | {fb} | {mins} |")


if __name__ == "__main__":
    main()
