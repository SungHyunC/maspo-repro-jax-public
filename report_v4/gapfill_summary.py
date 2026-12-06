"""Gap-filling experiments of 12-02..12-07 (user: remaining weaknesses; cheap three + other skill library + PPO tuning),
summarized into report_v4/gapfill.json. Reads only result files; report_v4/final.json is left as it is.
  ammo      unlimited ammunition (1000 bursts) vs the 10-burst rule for all 28 + 28 baseline commanders (JAX Table I),
            and for the tuned MA-PPO seeds
  tuned     MA-PPO with the pilot-selected settings (t4: epochs 10, clip 0.2, GAE 0.95, entropy floor 0.01, half learning
            rate; tests/ppo_tune_select.py), seeds 2-9, RLlib-style trainer, 30M; Table I in JAX and JSBSim; against
            MA-SPO (28) and the default MA-PPO (28, and its RLlib-style 20); stage curves
  skilllib  MA-SPO with the CPU-trained HHMARL skills (cspo, cspo_s2..s6) vs the JAX skills (public-code-style s1-8),
            same trainer (s2s.train_hier)
  robust    planner (h10k8z1) with a wrong model on five commanders, 100 Table I battles at 3v3
  crossplay the league of 10-27 plus four more MA-PPO (24 participants): mean scores, MA-SPO vs MA-PPO head to head
Permutation tests: two-sided difference of means, exact when there are at most 300k label splits, else 200k random ones.
usage: python3 report_v4/gapfill_summary.py"""
import glob
import itertools
import json
import math
import os
import random
import statistics as st
from decimal import ROUND_HALF_UP, Decimal

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R4 = os.path.join(BASE, "sim2sim_jax", "results_v4")
RC = os.path.join(BASE, "sim2sim_jax", "results_v4cpu")
SIZES = (3, 5, 10)


def r1(x):
    return None if x is None else float(Decimal(repr(round(x, 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def win(path):
    try:
        return 100 * json.load(open(path))["summary"]["win"]
    except (OSError, ValueError, KeyError):
        return None


def perm_p(a, b, rounds=200_000, seed=0):
    pool, k = a + b, len(a)
    obs = abs(st.mean(a) - st.mean(b))
    n_split = math.comb(len(pool), k)
    if n_split <= 300_000:
        hits = 0
        for idx in itertools.combinations(range(len(pool)), k):
            s = set(idx)
            x = [pool[i] for i in idx]
            y = [pool[i] for i in range(len(pool)) if i not in s]
            hits += abs(st.mean(x) - st.mean(y)) >= obs - 1e-12
        return hits / n_split
    rng, hits, tot = random.Random(seed), 0, sum(pool)
    for _ in range(rounds):
        x = rng.sample(pool, k)
        mx = sum(x) / k
        my = (tot - sum(x)) / (len(pool) - k)
        hits += abs(mx - my) >= obs - 1e-12
    return (hits + 1) / (rounds + 1)


def summ(v):
    v = [x for x in v if x is not None]
    return {"n": len(v), "mean": r1(st.mean(v)) if v else None, "min": r1(min(v)) if v else None,
            "max": r1(max(v)) if v else None}


def tag(alg, style, s):
    if alg == "spo" and style == "hh" and s == 1:
        return "maspo"
    return f"base_{'maspo' if alg == 'spo' else 'mappo'}{'_rllib' if style == 'rl' else ''}_s{s}_30M"


def t1(sim, t, n):
    if t == "maspo":
        return win(f"{R4}/table1_{sim}_maspo_{n}v{n}.json")
    return win(f"{R4}/table1_{sim}_x_{t}_{n}v{n}.json")


BASELINE = {alg: [tag(alg, st_, s) for st_, seeds in (("hh", range(1, 9)), ("rl", range(1, 21))) for s in seeds]
            for alg in ("spo", "ppo")}
PPO_RL = [tag("ppo", "rl", s) for s in range(1, 21)]
TUNED = [f"ppo_t4_s{s}_30M" for s in range(2, 10)]
out = {}

# ------------------------------------------------------------------ unlimited ammunition
am = {}
for name, tags in (("MA-SPO", BASELINE["spo"]), ("MA-PPO", BASELINE["ppo"]), ("tuned MA-PPO", TUNED)):
    rows = []
    for t in tags:
        unl = [win(f"{R4}/ammo1000_jax_{t}_{n}v{n}.json") for n in SIZES]
        ten = [t1("jax", t, n) for n in SIZES]
        if None in unl or None in ten:
            continue
        rows.append({"tag": t, "ten": [r1(x) for x in ten], "unlimited": [r1(x) for x in unl]})
    if not rows:
        continue
    am[name] = {"n": len(rows), "per_commander": rows}
    for i, n in enumerate(SIZES):
        ten = [r["ten"][i] for r in rows]
        unl = [r["unlimited"][i] for r in rows]
        am[name][f"{n}v{n}"] = {"ten": r1(st.mean(ten)), "unlimited": r1(st.mean(unl)), "unl_min": r1(min(unl)),
                                "lower_with_unlimited": sum(u < t for u, t in zip(unl, ten)), "below_50": sum(u < 50 for u in unl)}
out["ammo"] = am

# ------------------------------------------------------------------ tuned MA-PPO
tuned_done = [t for t in TUNED if t1("jsbsim", t.replace("_30M", "") + "_30M", 10) is not None or t1("jax", t, 10) is not None]
tu = {"settings": None, "seeds_done_jax": [], "seeds_done_jsbsim": []}
try:
    tu["settings"] = json.load(open(os.path.join(BASE, "sim2sim_jax", "logs_v4", "ppo_tune_choice.json")))
except (OSError, ValueError):
    pass
for sim in ("jax", "jsbsim"):
    tu[sim] = {}
    done = [t for t in TUNED if all(t1(sim, t, n) is not None for n in SIZES)]
    tu[f"seeds_done_{sim}"] = [int(t.split("_s")[1].split("_")[0]) for t in done]
    for n in SIZES:
        a = [t1(sim, t, n) for t in done]
        spo = [t1(sim, t, n) for t in BASELINE["spo"]]
        ppo = [t1(sim, t, n) for t in BASELINE["ppo"]]
        prl = [t1(sim, t, n) for t in PPO_RL]
        spo, ppo, prl = ([x for x in v if x is not None] for v in (spo, ppo, prl))
        row = {"tuned": summ(a), "maspo": summ(spo), "mappo_default": summ(ppo), "mappo_default_rllib": summ(prl)}
        if len(a) >= 2:
            row["tuned_minus_maspo"] = {"diff": r1(st.mean(a) - st.mean(spo)), "p": round(perm_p(a, spo), 4)}
            row["tuned_minus_default"] = {"diff": r1(st.mean(a) - st.mean(ppo)), "p": round(perm_p(a, ppo), 4)}
            row["tuned_minus_default_rllib"] = {"diff": r1(st.mean(a) - st.mean(prl)), "p": round(perm_p(a, prl), 4)}
        tu[sim][f"{n}v{n}"] = row
curves = {}
for t in TUNED + PPO_RL:
    base = t.replace("_30M", "")
    pts = {m: win(f"{R4}/table1_jax_x_{base}_{m}M_3v3.json") for m in (5, 10, 15, 20, 25, 30)}
    curves[base] = {m: r1(v) for m, v in pts.items() if v is not None}
tu["stage_curves_3v3_jax"] = {
    "tuned": {m: summ([curves[t.replace("_30M", "")].get(m) for t in TUNED]) for m in (5, 10, 15, 20, 25, 30)},
    "default_rllib": {m: summ([curves[t.replace("_30M", "")].get(m) for t in PPO_RL]) for m in (5, 10, 15, 20, 25, 30)}}
out["tuned_ppo"] = tu

# ------------------------------------------------------------------ skill library
CPU = ["cspo", "cspo_s2", "cspo_s3", "cspo_s4", "cspo_s5", "cspo_s6"]
HH = [tag("spo", "hh", s) for s in range(1, 9)]
sk = {}
for sim in ("jax", "jsbsim"):
    sk[sim] = {}
    for n in SIZES:
        a = [t1(sim, t, n) for t in HH]
        if sim == "jax":
            b = [win(f"{RC}/table1_jax_{c}_30M_{n}v{n}.json") for c in CPU]
        else:
            b = [win(f"{RC}/table1_jsbsim_cpu_{c}_30M_{n}v{n}.json") for c in CPU]
        a, b = [x for x in a if x is not None], [x for x in b if x is not None]
        sk[sim][f"{n}v{n}"] = {"jax_skills": summ(a), "cpu_skills": summ(b),
                               "diff": r1(st.mean(b) - st.mean(a)) if a and b else None,
                               "p": round(perm_p(b, a), 4) if len(a) > 1 and len(b) > 1 else None}
out["skill_library"] = sk

# ------------------------------------------------------------------ planner robustness
CMD = [("RLlib s3", "base_maspo_rllib_s3_30M"), ("RLlib s1", "base_maspo_rllib_s1_30M"), ("RLlib s8", "base_maspo_rllib_s8_30M"),
       ("public s4", "base_maspo_s4_30M"), ("public s7", "base_maspo_s7_30M")]
COND = {"off": "none_off", "plan": "none_h10k8z1", "wrong_hit_prob": "none_h10k8z1_hit05",
        "wrong_opp_skills": "none_h10k8z1_oppcpu", "ammo_off": "ammo1000_off", "ammo_plan": "ammo1000_h10k8z1"}
def plan_win(t, c):  # the 11-13 runs of RLlib s3 are named without the "none_" condition
    v = win(f"{R4}/plan/{t}_{c}_100_3v3.json")
    return v if v is not None or not c.startswith("none_") else win(f"{R4}/plan/{t}_{c[5:]}_100_3v3.json")


rb = {name: {k: r1(plan_win(t, c)) for k, c in COND.items()} for name, t in CMD}
rb["mean"] = {k: r1(st.mean(v for v in (rb[n][k] for n, _ in CMD) if v is not None)) for k in COND}
out["planner_robustness"] = rb

# ------------------------------------------------------------------ cross-play with five MA-PPO
pairs = {}
for f in sorted(glob.glob(f"{R4}/crossplay/xp_3v3_*of*.json")):
    pairs.update(json.load(open(f))["pairs"])
names = sorted({n for k in pairs for n in k.split("|")})


def pts(b, r):
    v = pairs.get(f"{b}|{r}")
    return None if v is None else v["win"] + 0.5 * v["draw"]


def score(a, b):
    x, y = pts(a, b), pts(b, a)
    return None if x is None or y is None else (x + (1 - y)) / 2


SPO_P = [f"HH{i}" for i in range(1, 6)] + [f"RL{i}" for i in range(1, 6)]
PPO_P = [p for p in ("PPO", "PPO1", "PPO3", "PPOR1", "PPOR2") if p in names]
cp = {"participants": len(names), "ordered_pairs": len(pairs)}
cp["mean_score"] = {a: round(st.mean(s for b in names if b != a and (s := score(a, b)) is not None), 3) for a in names}
if len(PPO_P) > 1:
    cross = [score(a, b) for a in SPO_P for b in PPO_P]
    cp["maspo_vs_mappo"] = {"mappo": PPO_P, "mean_score_maspo": round(st.mean(cross), 3), "pairs": len(cross),
                            "maspo_ahead": sum(c > 0.5 for c in cross)}

    def gap(xa, xb):
        return st.mean(score(a, b) for a in xa for b in xb)

    obs, pool, hits = gap(SPO_P, PPO_P), SPO_P + PPO_P, 0
    combos = list(itertools.combinations(pool, len(SPO_P)))
    for c in combos:
        rest = [p for p in pool if p not in c]
        hits += gap(list(c), rest) >= obs - 1e-12
    cp["maspo_vs_mappo"]["perm_p_one_sided"] = round(hits / len(combos), 4)
out["crossplay_ppo5"] = cp

json.dump(out, open(os.path.join(BASE, "report_v4", "gapfill.json"), "w"), indent=1)
# ------------------------------------------------------------------ short printout
for name in ("MA-SPO", "MA-PPO", "tuned MA-PPO"):
    if name in am:
        print(f"ammo {name:13s} n {am[name]['n']:2d}: " + "; ".join(
            f"{n}v{n} {am[name][f'{n}v{n}']['ten']}->{am[name][f'{n}v{n}']['unlimited']} (lower {am[name][f'{n}v{n}']['lower_with_unlimited']}, <50 {am[name][f'{n}v{n}']['below_50']})"
            for n in SIZES))
for sim in ("jax", "jsbsim"):
    print(f"tuned {sim:6s} seeds {tu[f'seeds_done_{sim}']}: " + "; ".join(
        f"{n}v{n} {tu[sim][f'{n}v{n}']['tuned']['mean']} vs SPO {tu[sim][f'{n}v{n}']['maspo']['mean']} "
        f"(diff {tu[sim][f'{n}v{n}'].get('tuned_minus_maspo', {}).get('diff')}, p {tu[sim][f'{n}v{n}'].get('tuned_minus_maspo', {}).get('p')}) "
        f"vs default PPO {tu[sim][f'{n}v{n}']['mappo_default']['mean']}" for n in SIZES))
for sim in ("jax", "jsbsim"):
    print(f"skill library {sim}: " + "; ".join(f"{n}v{n} {sk[sim][f'{n}v{n}']['diff']} (p {sk[sim][f'{n}v{n}']['p']})" for n in SIZES))
print("planner robustness mean:", rb["mean"])
print("cross-play MA-SPO vs MA-PPO:", cp.get("maspo_vs_mappo"))
