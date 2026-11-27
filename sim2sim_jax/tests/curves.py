"""Learning curves: JAX-trained run (train_log.jsonl) vs the v3 JSBSim run (TensorBoard) at the same env steps."""
import glob, json, os, sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
HH = "/home/moiq/sunghyun/GoogleDrive_MASPO_repro/HHMARL_AirCombat"

def v3(run, tag, level=1):
    pts = []
    for f in glob.glob(f"{HH}/runs_spec3/{run}/events*"):
        ea = EA(f, size_guidance={"scalars": 0}); ea.Reload()
        if f"rollout/{tag}" in ea.Tags()["scalars"]:
            pts += [(e.step - 30e6 * (level - 1), e.value) for e in ea.Scalars(f"rollout/{tag}")]
    pts.sort()
    return np.array(pts)

def jaxrun(d, tag):
    L = [json.loads(l) for l in open(os.path.join(d, "train_log.jsonl"))]
    return np.array([(r["step"], r[tag]) for r in L])

def at(c, s, w=0.5e6):
    m = (c[:, 0] > s - w) & (c[:, 0] <= s + w)
    return float(np.mean(c[m, 1])) if m.any() else float("nan")

run, jdir = sys.argv[1], sys.argv[2]
level = int(sys.argv[3]) if len(sys.argv) > 3 else 1
for tag in ("opp_killed", "agent_killed", "agent_crashed"):
    a, b = v3(run, tag, level), jaxrun(jdir, tag)
    marks = [0.5e6, 1e6, 2e6, 3e6, 5e6, 10e6, 15e6, 20e6, 25e6, 29.5e6]
    print(f"{tag:14s} " + " ".join(f"{m/1e6:>5.1f}M" for m in marks))
    print(f"  v3 JSBSim    " + " ".join(f"{at(a, m):6.2f}" for m in marks))
    print(f"  JAX          " + " ".join(f"{at(b, m):6.2f}" for m in marks))
