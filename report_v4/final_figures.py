"""Figures and numbers of the final report (2026-10-27), read from the result files only.
usage: sim2sim_jax/.venv/bin/python report_v4/final_figures.py
writes report_v4/ffig_*.svg and report_v4/final.json (used by report_v4/build_final.py)"""
import glob
import itertools
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JX = os.path.join(BASE, "sim2sim_jax")
OUT = os.path.join(BASE, "report_v4")
R = os.path.join(JX, "results_v4")
RC = os.path.join(JX, "results_v4cpu")
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "svg.fonttype": "path"})
for f in font_manager.fontManager.ttflist:
    if f.fname.endswith("NotoSansCJK-Regular.ttc"):
        plt.rcParams["font.family"] = f.name
        break
SIZES = (3, 5, 10)
PAPER = {"MA-SPO": (90, 87, 83), "MA-PPO": (88, 82, 80), "FC-SPO": (0, 0, 0)}
PAPER_WDL = {"MA-SPO": ((90, 3, 7), (87, 4, 9), (83, 6, 11)), "MA-PPO": ((88, 3, 9), (82, 6, 12), (80, 7, 13)),
             "FC-SPO": ((0, 2, 98), (0, 5, 95), (0, 6, 94))}
C_HH, C_RL, C_PAPER, C_D1B, C_X = "#1f77b4", "#ff7f0e", "#c0392b", "#2ca02c", "#9467bd"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def summ(path):
    try:
        return json.load(open(path))["summary"]
    except (OSError, ValueError, KeyError):
        return None


ROOT_TAGS = {"maspo", "mamars", "mappo_2M", "maspo_2M", "mamars_2M", "fcspo_v4"}
JSB_ALIAS = {"x6_ftA30_35M": "x6_35M", "x8_ftA30_s2_35M": "x8_35M", "x10_ftA30_s3_35M": "x10_35M",
             "v1_ftA30_mixed_35M": "v1_35M", "v1_ftA30_mixed_s2_35M": "v1_s2_35M", "v1_ftA30_mixed_s3_35M": "v1_s3_35M",
             "x7_ftMARS30_35M": "x7_35M", "x13_ftMARS30_s2_35M": "x13_35M", "x14_ftMARS30_s3_35M": "x14_35M"}


def t1(tag, n, sim="jax"):
    """Table I summary of a run tag (results_v4 naming)"""
    if sim == "jax":
        p = f"{R}/table1_jax_{tag}_{n}v{n}.json" if tag in ROOT_TAGS else f"{R}/table1_jax_x_{tag}_{n}v{n}.json"
    else:
        if tag in ROOT_TAGS:
            p = f"{R}/table1_jsbsim_{tag}_{n}v{n}.json"
        else:
            p = f"{R}/table1_jsbsim_x_{JSB_ALIAS.get(tag, tag)}_{n}v{n}.json"
    return summ(p)


def cpu_t1(tag, n, sim="jax"):
    return summ(f"{RC}/table1_{sim}_{tag}_{n}v{n}.json" if sim == "jax" else f"{RC}/table1_jsbsim_cpu_{tag}_{n}v{n}.json")


def wdl(s):
    return None if s is None else [round(100 * s["win"], 1), round(100 * s["draw"], 1), round(100 * s["loss"], 1)]


def win(s):
    return None if s is None else 100 * s["win"]


def mean(v):
    v = [x for x in v if x is not None]
    return st.mean(v) if v else None


def sd(v):
    v = [x for x in v if x is not None]
    return st.stdev(v) if len(v) > 1 else 0.0



def r1h(x):
    """one decimal, half up (13.25 -> 13.3); the 9-digit pre-rounding removes float noise such as 13.249999999999998"""
    from decimal import ROUND_HALF_UP, Decimal
    return float(Decimal(repr(round(x, 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def perm_p(a, b):
    allv = a + b
    obs = abs(st.mean(a) - st.mean(b))
    cnt = tot = 0
    for idx in itertools.combinations(range(len(allv)), len(a)):
        x = [allv[i] for i in idx]
        y = [allv[i] for i in range(len(allv)) if i not in idx]
        tot += 1
        cnt += abs(st.mean(x) - st.mean(y)) >= obs - 1e-9
    return cnt / tot


def perm_p_any(a, b, n_mc=200000, seed=7):
    from math import comb
    if comb(len(a) + len(b), len(a)) <= 300000:
        return perm_p(a, b)
    import numpy as np
    rng = np.random.default_rng(seed)
    allv = np.asarray(a + b, float)
    obs = abs(np.mean(a) - np.mean(b))
    hits = 0
    for _ in range(n_mc // 10000):
        idx = np.argsort(rng.random((10000, len(allv))), axis=1)
        x = allv[idx[:, :len(a)]].mean(axis=1)
        y = allv[idx[:, len(a):]].mean(axis=1)
        hits += int((np.abs(x - y) >= obs - 1e-9).sum())
    return hits / (n_mc // 10000 * 10000)



F = {}      # everything the report prints

# ------------------------------------------------------------------ run families
FAM = {
    "HH": ["maspo"] + [f"base_maspo_s{i}_30M" for i in range(2, 9)],
    # 12-01: RLlib-style seeds 1-20 (1-8 from October, 9-20 added 11-23..12-01) once their JSBSim Table I is complete
    "RL": [t for t in (f"base_maspo_rllib_s{i}_30M" for i in range(1, 21))
           if os.path.exists(f"{R}/table1_jsbsim_x_{t}_10v10.json")],
    "C0": ["fair_c0_s1_35M", "fair_c0_s2_35M", "fair_c0_s3_35M"],
    "C1": ["fair_c1_s1_35M", "fair_c1_s2_35M", "fair_c1_s3_35M"],
    "C2": ["fair_c2_s1_35M", "fair_c2_s2_35M", "fair_c2_s3_35M"],
    "X": ["x6_ftA30_35M", "x8_ftA30_s2_35M", "x10_ftA30_s3_35M"],
    "V1": ["v1_ftA30_mixed_35M", "v1_ftA30_mixed_s2_35M", "v1_ftA30_mixed_s3_35M"],
    "D1a": ["d1a_s1_35M", "d1a_s2_35M", "d1a_s3_35M"],
    "D1bFT": ["d1b_s1_35M", "d1b_s2_35M", "d1b_s3_35M"],
    "D1b": ["d1b_scratch_s1_30M", "d1b_scratch_s2_30M", "d1b_scratch_s3_30M"],
    "D1bMARS": ["d1b_mars_s1_35M", "d1b_mars_s2_35M", "d1b_mars_s3_35M"],
    "D1bPPO": ["d1b_ppo_scratch_s1_30M", "d1b_ppo_scratch_s2_30M", "d1b_ppo_scratch_s3_30M"],
    "XMARS": ["x7_ftMARS30_35M", "x13_ftMARS30_s2_35M", "x14_ftMARS30_s3_35M"],
    # MA-PPO seeds whose 30M Table I is complete (11-05: seeds are added as they finish)
    "PPO": [t for t in (f"base_mappo_s{i}_30M" for i in range(1, 9))
            if os.path.exists(f"{R}/table1_jax_x_{t}_10v10.json")],
    "PPO_RL": [t for t in (f"base_mappo_rllib_s{i}_30M" for i in range(1, 21))
               if os.path.exists(f"{R}/table1_jax_x_{t}_10v10.json") and os.path.exists(f"{R}/table1_jsbsim_x_{t}_10v10.json")],
    "MARS": ["mamars"],
    "FC": ["fcspo_v4"],
    "ABL_MB": ["base_maspo_rlmb_s1_30M"],
    "ABL_CR": ["base_maspo_rlcr_s1_30M"],
    "AMMO_BASE": [t for t in ("base_maspo_ammo1000_s1_30M", "base_maspo_ammo1000_s2_30M", "base_maspo_ammo1000_s3_30M")
                  if os.path.exists(os.path.join(JX, "runs_hier_v4x", t))],
    "AMMO_D1B": ["d1b_ammo1000_s1_30M"],
}
# 12-01: seeds 9-20 have Table I (JAX, JSBSim) and stage curves only; ammo / fresh / held-out evaluations use seeds 1-8
FAM8 = {"RL": [f"base_maspo_rllib_s{i}_30M" for i in range(1, 9)],
        "PPO_RL": [t for t in FAM["PPO_RL"] if int(t.split("_s")[-1].split("_")[0]) <= 8]}
fam_out = {}
for k, tags in FAM.items():
    d = {"tags": tags}
    for sim in ("jax", "jsbsim"):
        per = {str(n): [wdl(t1(t, n, sim)) for t in tags] for n in SIZES}
        d[sim] = per
        d[sim + "_mean"] = {str(n): ([round(mean([x[i] for x in per[str(n)] if x]), 1) for i in range(3)]
                                     if any(per[str(n)]) else None) for n in SIZES}
        d[sim + "_sd"] = {str(n): round(sd([x[0] for x in per[str(n)] if x]), 1) for n in SIZES}
    fam_out[k] = d
F["fam"] = fam_out

# HHMARL vs RLlib statistics (JAX and JSBSim, 5 vs 5)
cmp = {}
for sim in ("jax", "jsbsim"):
    cmp[sim] = {}
    for n in SIZES:
        a = [x[0] for x in fam_out["RL"][sim][str(n)] if x]
        b = [x[0] for x in fam_out["HH"][sim][str(n)] if x]
        se = math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
        va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
        dfw = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))    # Welch degrees of freedom
        tc = __import__("scipy.stats", fromlist=["t"]).t.ppf(0.975, dfw)
        cmp[sim][str(n)] = {"diff": r1h(st.mean(a) - st.mean(b)), "t": round((st.mean(a) - st.mean(b)) / se, 2),
                            "ci95": [round(st.mean(a) - st.mean(b) - tc * se, 1), round(st.mean(a) - st.mean(b) + tc * se, 1)],
                            "p": round(perm_p_any(a, b), 3), "n": [len(a), len(b)],
                            "pooled_mean": round(st.mean(a + b), 1), "pooled_min": round(min(a + b)),
                            "pooled_max": round(max(a + b)), "pooled_sd": round(st.stdev(a + b), 1)}
F["cmp_rl_hh"] = cmp

# MA-SPO vs MA-PPO (11-05, professor's question: is the gap larger than the seed spread?): same update style (HH vs PPO,
# RL vs PPO_RL) and pooled (all SPO vs all PPO); exact permutation p for small sets, 200k random permutations otherwise
cmp_sp = {}
for sim in ("jax", "jsbsim"):
    cmp_sp[sim] = {}
    for key, fa, fb in (("HH", ("HH",), ("PPO",)), ("RL", ("RL",), ("PPO_RL",)), ("ALL", ("HH", "RL"), ("PPO", "PPO_RL"))):
        for n in SIZES:
            a = [x[0] for f in fa for x in fam_out[f][sim][str(n)] if x]
            b = [x[0] for f in fb for x in fam_out[f][sim][str(n)] if x]
            if len(a) < 2 or len(b) < 2:
                continue
            va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
            se = math.sqrt(va + vb)
            dfw = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
            tc = __import__("scipy.stats", fromlist=["t"]).t.ppf(0.975, dfw)
            d = st.mean(a) - st.mean(b)
            cmp_sp[sim][f"{key}|{n}"] = {"diff": r1h(d), "ci95": [round(d - tc * se, 1), round(d + tc * se, 1)],
                                         "p": round(perm_p_any(a, b), 4), "n": [len(a), len(b)],
                                         "spo_mean": round(st.mean(a), 1), "ppo_mean": round(st.mean(b), 1),
                                         "spo_range": [round(min(a), 1), round(max(a), 1)],
                                         "ppo_range": [round(min(b), 1), round(max(b), 1)],
                                         "spo_sd": round(st.stdev(a), 1), "ppo_sd": round(st.stdev(b), 1)}
F["cmp_spo_ppo"] = cmp_sp

# the same comparison with the first five seeds of each update (the earlier 5 vs 5 analysis)
cmp5 = {}
for sim in ("jax", "jsbsim"):
    cmp5[sim] = {}
    for n in SIZES:
        a = [x[0] for x in fam_out["RL"][sim][str(n)][:5] if x]
        b = [x[0] for x in fam_out["HH"][sim][str(n)][:5] if x]
        cmp5[sim][str(n)] = {"diff": r1h(st.mean(a) - st.mean(b)), "p": round(perm_p(a, b), 3), "n": [len(a), len(b)]}
F["cmp_rl_hh5"] = cmp5


def p_win(q, n):
    """attrition model: each loss falls on the opponent with probability q; win = the opponent loses n aircraft first"""
    return sum(math.comb(n - 1 + k, k) * q ** n * (1 - q) ** k for k in range(n))


def q_for(w, n):
    lo, hi = 0.5, 0.999
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p_win(mid, n) < w else (lo, mid)
    return (lo + hi) / 2


# win rate vs team size per seed (paper-protocol MA-SPO, both updates; the 3v3-trained commanders run unchanged)
tags_all = fam_out["HH"]["tags"] + fam_out["RL"]["tags"]
ts = {}
for sim in ("jax", "jsbsim"):
    rows = [w for w in ([win(t1(t, n, sim)) for n in SIZES] for t in tags_all) if None not in w]
    ts[sim] = {"n": len(rows), "n_dec": sum(w[0] > w[1] > w[2] for w in rows), "n_inc": sum(w[0] < w[1] < w[2] for w in rows),
               "n_10_gt_3": sum(w[2] > w[0] for w in rows), "d_min": round(min(w[2] - w[0] for w in rows), 1),
               "d_max": round(max(w[2] - w[0] for w in rows), 1)}
qm = {}
for n in SIZES:
    v = [s["kills_per_ep"] / (s["kills_per_ep"] + s["own_losses_per_ep"]) for s in (t1(t, n, "jax") for t in tags_all)
         if s and s["kills_per_ep"] + s["own_losses_per_ep"] > 0]
    qm[str(n)] = round(st.mean(v), 3)
ts["q_mean"] = qm
ts["q_paper"] = {str(n): round(q_for(w / 100, n), 3) for n, w in zip(SIZES, (90, 87, 83))}
ts["model_win_at_mean_q"] = {str(n): round(100 * p_win(qm[str(n)], n), 1) for n in SIZES}
F["teamsize"] = ts

# own self-crashes per battle vs win rate across seeds (JAX Table I; seed 1's file predates the crash counters)
cc = {}
for n in SIZES:
    pts = [(s["own_crashes_per_ep"], 100 * s["win"]) for s in (t1(t, n, "jax") for t in tags_all)
           if s and s.get("own_crashes_per_ep") is not None]
    if len(pts) > 2:
        mx, my = st.mean(p[0] for p in pts), st.mean(p[1] for p in pts)
        sxy = sum((a - mx) * (b - my) for a, b in pts)
        sxx, syy = sum((a - mx) ** 2 for a, _ in pts), sum((b - my) ** 2 for _, b in pts)
        cc[str(n)] = {"n": len(pts), "r": round(sxy / math.sqrt(sxx * syy), 3), "slope": round(sxy / sxx, 1)}
F["crash_corr"] = cc

# CPU-skill (option 3) commanders
cpu = {}
for tag in ("cspo_30M", "cspo_s2_30M", "cmars_30M", "cspo_d1b_s1_35M", "cspo_d1b_s2_35M", "cspo_d1b_s3_35M",
            "cspo2_d1b_s1_35M", "cspo2_d1b_s2_35M", "cspo2_d1b_s3_35M"):
    cpu[tag] = {sim: {str(n): wdl(cpu_t1(tag, n, sim)) for n in SIZES} for sim in ("jax", "jsbsim")}
F["cpu"] = cpu

# ------------------------------------------------------------------ ammo (unlimited) evaluations
ammo = {}
for tag in ["attack_rule", "maspo"] + [f"base_maspo_s{i}_30M" for i in range(2, 9)] + [
            "fair_c0_s1_35M", "fair_c0_s2_35M", "fair_c0_s3_35M", "x6_ftA30_35M", "x8_ftA30_s2_35M", "x10_ftA30_s3_35M",
            "d1b_scratch_s1_30M", "d1b_scratch_s2_30M", "d1b_scratch_s3_30M"] + FAM["PPO"] + FAM8["PPO_RL"] + [
            f"base_maspo_rllib_s{i}_30M" for i in range(1, 9)]:
    ammo[tag] = {str(n): wdl(summ(f"{R}/ammo1000_jax_{tag}_{n}v{n}.json")) for n in SIZES}
ammo["attack_rule_10"] = {"3": wdl(summ(f"{R}/measure_attack_base_3v3.json")), "5": None,
                          "10": wdl(summ(f"{R}/measure_attack_base_10v10.json"))}
for tag in ("base_maspo_ammo1000_s1_30M", "base_maspo_ammo1000_s2_30M", "base_maspo_ammo1000_s3_30M", "d1b_ammo1000_s1_30M"):
    ammo[tag + "@10"] = {str(n): wdl(summ(f"{R}/ammo10_jax_{tag}_{n}v{n}.json")) for n in SIZES}
F["ammo"] = ammo
# measurement details (N1 / N2)
meas = {}
for c in ("attack", "A", "D1b_s1"):
    for d in ("base", "rel50", "ammo1000", "rel50_ammo1000"):
        for n in (3, 10):
            s = summ(f"{R}/measure_{c}_{d}_{n}v{n}.json")
            if s:
                meas[f"{c}|{d}|{n}"] = {"wdl": wdl(s), "bursts_own": round(s["bursts_used_own_per_ep"], 1),
                                        "bursts_opp": round(s["bursts_used_opp_per_ep"], 1),
                                        "own_empty": round(100 * s["own_empty_frac"]), "opp_empty": round(100 * s["opp_empty_frac"]),
                                        "own_crash": round(s["own_crashes_per_ep"], 2), "opp_crash": round(s["opp_crashes_per_ep"], 2),
                                        "own_losses": round(s["own_losses_per_ep"], 2),
                                        "own_shot": round(s["own_losses_per_ep"] * s["own_losses_shot_down_share"], 2),
                                        "kills": round(s["kills_per_ep"], 2), "len": round(s["mean_len"])}
F["measure"] = meas

# ------------------------------------------------------------------ crash diagnosis
crash = {}
for f in sorted(glob.glob(f"{R}/crashdiag/*.json")):
    s = summ(f)
    c = s["crash"]
    crash[os.path.basename(f)[:-5]] = {
        "wdl": wdl(s), "kills": round(s["kills_per_ep"], 2), "own_losses": round(s["own_losses_per_ep"], 2),
        "own_shot": round(s["own_shot_per_ep"], 2), "own_crash": round(c["own"]["crashes_per_ep"], 2),
        "own_reason": {k: round(v, 2) for k, v in c["own"]["by_reason_per_ep"].items()},
        "own_t": [round(x) for x in c["own"]["crash_time_s_quartiles"]],
        "opp_crash": round(c["opp"]["crashes_per_ep"], 2),
        "opp_reason": {k: round(v, 2) for k, v in c["opp"]["by_reason_per_ep"].items()},
        "own_by_skill": {k: round(v["crashes_per_ep"], 2) for k, v in c["own"]["by_skill"].items()},
        "len": round(s["mean_len"]), "opts": s["option_freq"]}
F["crash"] = crash
lf = {}
for f in sorted(glob.glob(f"{R}/lf/*.json")):
    s = summ(f)
    lf[os.path.basename(f)[:-5]] = {"crash": round(100 * s["agent_crashed"], 1), "kill": round(100 * s["opp_killed"], 1),
                                    "killed": round(100 * s["agent_killed"], 1)}
F["lf"] = lf

# ------------------------------------------------------------------ fresh conditions and held-out
FRESH = ["aggr_4v4", "aggr_7v7", "attack90_3v3", "attack90_5v5", "engage_3v3", "engage_5v5", "aggr_3v3_h2000"]
fresh = {}
for k in ("HH", "RL", "C0", "X", "V1", "D1bFT", "D1b", "PPO", "PPO_RL"):
    fresh[k] = {c: [wdl(summ(f"{R}/fresh_jax_{t}_{c}.json")) for t in FAM8.get(k, FAM[k])] for c in FRESH}
F["fresh"] = fresh
held = {}
for k in ("HH", "RL", "C0", "X", "V1", "D1bFT", "D1b", "D1a", "PPO", "PPO_RL"):
    h = {}
    for strat in ("uniform", "defensive"):
        for n in (3, 5):
            h[f"{strat}_{n}"] = [wdl(summ(f"{R}/table1heldout_jax_{t}_{strat}_{n}v{n}.json")) for t in FAM8.get(k, FAM[k])]
    for n in SIZES:
        h[f"mixed_{n}"] = [wdl(summ(f"{R}/table1mixed_jax_{t}_{n}v{n}.json")) for t in FAM8.get(k, FAM[k])]
    held[k] = h
F["held"] = held

# ------------------------------------------------------------------ duel, curves, option frequencies
F["duel"] = {m: wdl(summ(f"{R}/duel_cannon_{m}_jaxv4.json")) for m in ("f16", "A4")}
F["duel_mutual"] = {m: round(100 * (summ(f"{R}/duel_cannon_{m}_jaxv4.json") or {}).get("mutual_destruction", 0), 1)
                    for m in ("f16", "A4")}


def stage_curve(name):
    pts = []
    for M in (5, 10, 15, 20, 25, 30):
        s = summ(f"{R}/table1_jax_x_{name}_{M}M_3v3.json")
        if s:
            pts.append((M, 100 * s["win"]))
    return pts


curves = {k: {t.replace("_30M", ""): stage_curve(t.replace("_30M", "")) for t in FAM[k] if t != "maspo"}
          for k in ("HH", "RL", "D1b")}
F["curves"] = curves
opts = {}
for k in ("HH", "RL", "D1b", "X", "C0"):
    v = [t1(t, 3) for t in FAM[k]]
    v = [x for x in v if x]
    opts[k] = {o: round(100 * st.mean(x["option_freq"][o] for x in v), 1) for o in ("attack", "engage", "defend")}
F["option_freq_3v3"] = opts

# ------------------------------------------------------------------ evidence (sim2sim) and scale
ev = json.load(open(os.path.join(OUT, "evidence.json")))
F["evidence"] = {k: ev[k] for k in ("commanders", "skills", "commanders_loss", "commanders_draw")}
F["evidence"]["training"] = ev["training_equivalence"]
n_files, n_eps = 0, 0
for d in (R, RC, os.path.join(JX, "results_ctrl4"), os.path.join(R, "crashdiag"), os.path.join(R, "lf")):
    for f in glob.glob(os.path.join(d, "*.json")):
        s = summ(f)
        if s and isinstance(s.get("episodes"), int):
            n_files += 1
            n_eps += s["episodes"]
cmd_runs = [d for d in glob.glob(os.path.join(JX, "runs_hier_v4x", "*")) if os.path.isdir(d)
            and not any(d.endswith(f"_{m}M") for m in range(1, 41))]
cmd_steps = 0
for d in cmd_runs + glob.glob(os.path.join(JX, "runs_hier_v4", "*")) + glob.glob(os.path.join(JX, "runs_hier_v4cpu", "*")):
    try:
        cmd_steps += json.load(open(os.path.join(d, "meta.json")))["step"]
    except (OSError, ValueError, KeyError):
        pass
skill_runs = [d for d in glob.glob(os.path.join(JX, "runs_v4", "*_L[1-4]_*")) if os.path.isdir(d)]
F["scale"] = {"eval_files": n_files, "eval_episodes": n_eps, "commander_runs": len(cmd_runs) + 3,
              "commander_steps_M": round(cmd_steps / 1e6), "jax_skill_runs": len(skill_runs)}

json.dump(F, open(os.path.join(OUT, "final.json"), "w"), indent=1, ensure_ascii=False)

# ================================================================== figures
# --- F1: hierarchy diagram
fig, ax = plt.subplots(figsize=(9.4, 4.2))
ax.set_xlim(0, 100)
ax.set_ylim(0, 52)
ax.axis("off")


def box(x, y, w, h, text, fc, ec="#333333", bold=False, fs=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal")


def arr(x0, y0, x1, y1, color="#333333", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=color, lw=1.1,
                                 linestyle=ls))


box(30, 42, 40, 8, "지휘관 (commander) · 기종별 1개 (F-16용, A-4용)\n1.5초(15 결정)마다 옵션 선택: 공격 / 추적 / 회피", "#fde9c8", bold=True)
box(4, 26, 26, 9, "공격 스킬 (attack)\n뒤를 잡고 기관포로 격추\n보상: 격추 1~10점", "#dbe9f7")
box(37, 26, 26, 9, "추적 스킬 (engage)\n유리한 자세 유지\n보상: 자세 점수", "#dbe9f7")
box(70, 26, 26, 9, "회피 스킬 (defend)\n적과 거리 벌리기\n보상: 거리 증가", "#dbe9f7")
for x in (17, 50, 83):
    arr(50, 41.6, x, 35.6)
box(20, 12, 60, 8, "저수준 조종 (0.1초마다): 에일러론 · 엘리베이터 · 러더 · 스로틀 · 사격", "#eeeeee")
for x in (17, 50, 83):
    arr(x, 25.6, 50 if x == 50 else (35 if x < 50 else 65), 20.4)
box(6, 0.5, 40, 8, "JSBSim (C++, CPU)\n논문과 같은 비행 역학 시뮬레이터", "#f6f6f6")
box(54, 0.5, 40, 8, "JAX 재구현 (GPU)\n우리가 만든 같은 역학 · 수백 배 병렬", "#e3f2e3")
arr(40, 11.6, 26, 9.0)
arr(60, 11.6, 74, 9.0)
ax.text(72, 50.5, "상대 팀: 같은 스킬 묶음을\n정해진 확률로 고르는 스크립트 지휘관\n(Table I: 공격 70 · 추적 20 · 회피 10 %)",
        fontsize=7.0, color="#7a3e00", va="top")
save(fig, "ffig_hier")

# --- F2: research timeline
events = [("9/27–9/29", 0, 3, "첫 재현 (공개 코드)", "#999999"), ("9/30–10/1", 3, 2, "공격 보상 실험", "#999999"),
          ("10/1–10/6", 4, 5, "논문 사양 v1·v2", "#7f7f7f"), ("10/6–10/11", 9, 5, "저자 답변 반영 v3", "#7f7f7f"),
          ("10/8–10/12", 11, 5, "JAX 시뮬레이터 구축·검증", "#2ca02c"), ("10/11–10/15", 14, 4, "v4 연속 행동·안정화", C_HH),
          ("10/15–10/17", 18, 3, "승률 개선(X) 실험", C_X), ("10/17–10/20", 20, 4, "공정 대조·sim2sim 근거", "#17becf"),
          ("10/19–10/22", 22, 4, "상대 다양화 D1", C_D1B), ("10/22", 25, 1.2, "논문 대조 점검·과적합", "#8c564b"),
          ("10/22–10/24", 25, 3, "탄약·추락·FC-SPO·MA-PPO", "#e377c2"), ("10/23–10/27", 26, 5, "RLlib식·시드 10개", C_RL),
          ("10/28–10/31", 31, 4, "시드 16개·확장 실험", "#17becf")]
fig, ax = plt.subplots(figsize=(9.4, 3.85))
for i, (lab, s0, dur, text, c) in enumerate(events):
    ax.barh(i, dur, left=s0, color=c, alpha=0.85, height=0.62)
    ax.text(s0 + dur + 0.3, i, f"{text}  ({lab})", va="center", fontsize=7.4)
ax.set_yticks([])
ax.set_xlim(0, 48)
ax.set_xticks([0, 4, 9, 14, 19, 24, 30, 34])
ax.set_xticklabels(["9/27", "10/1", "10/6", "10/11", "10/16", "10/21", "10/27", "10/31"])
ax.invert_yaxis()
ax.grid(axis="x", alpha=0.3)
ax.set_title("연구 진행 경과 (2026-09-27 ~ 10-31)")
save(fig, "ffig_timeline")

# --- F3: all paper-protocol seeds vs paper (JAX and JSBSim)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharey=True)
for ax, sim, title in ((axes[0], "jax", "JAX 평가 (1000판)"), (axes[1], "jsbsim", "JSBSim 평가 (300/200/100판)")):
    for k, (n, x0) in enumerate(zip(SIZES, (0, 1, 2))):
        hh = [x[0] for x in fam_out["HH"][sim][str(n)] if x]
        rl = [x[0] for x in fam_out["RL"][sim][str(n)] if x]
        ax.scatter([x0 - 0.12] * len(hh), hh, color=C_HH, s=26, zorder=3, label=f"기존 방식 (공개 코드식) 시드 {len(hh)}개" if k == 0 else None)
        ax.scatter([x0 + 0.12] * len(rl), rl, color=C_RL, marker="s", s=24, zorder=3, label=f"RLlib식 시드 {len(rl)}개" if k == 0 else None)
        m = st.mean(hh + rl)
        ax.plot([x0 - 0.3, x0 + 0.3], [m, m], color="#333333", lw=1.6, zorder=2, label=f"{len(hh) + len(rl)}개 평균" if k == 0 else None)
        ax.plot([x0 - 0.36, x0 + 0.36], [PAPER["MA-SPO"][k]] * 2, color=C_PAPER, lw=2.2, ls="--", zorder=4,
                label="논문 MA-SPO" if k == 0 else None)
        ax.text(x0 + 0.38, m, f"{m:.0f}", fontsize=7.5, va="center")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["3대3", "5대5", "10대10"])
    ax.set_ylim(60, 101)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("승률 (%)")
axes[0].legend(fontsize=7, loc="lower right")
save(fig, "ffig_seeds")

# --- F4: learning curves (3v3 stage evaluations)
fig, ax = plt.subplots(figsize=(8.0, 3.2))
for k, c, lab in (("HH", C_HH, "기존 방식"), ("RL", C_RL, "RLlib식"), ("D1b", C_D1B, "D1b (상대 다양화)")):
    first = True
    for t, pts in curves[k].items():
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, alpha=0.75, lw=1.2, marker="o", ms=2.5,
                    label=lab if first else None)
            first = False
ax.axhline(90, color=C_PAPER, ls="--", lw=1.2, label="논문 3대3 (90%)")
ax.set_xlabel("지휘관 학습량 (M 지휘 스텝)")
ax.set_ylabel("Table I 3대3 승률 (%)")
ax.set_ylim(35, 100)
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2, loc="lower right")
ax.set_title("학습 곡선: 5M마다 평가한 3대3 승률 (선 하나 = 시드 하나)")
save(fig, "ffig_curves")

# --- F5: ammo effect
groups = [("항상\n공격", ["attack_rule"], "attack_rule_10"),
          ("논문 방식\n기존식", FAM["HH"], None), ("논문 방식\nRLlib식", FAM["RL"], None),
          ("X", FAM["X"], None), ("D1b", FAM["D1b"], None)]
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3), sharey=True)
for ax, n in zip(axes, SIZES):
    xs, w10, wun = [], [], []
    for i, (lab, tags, alt) in enumerate(groups):
        if alt:
            v10 = (ammo[alt][str(n)] or [None])[0]
        else:
            v10 = mean([(wdl(t1(t, n)) or [None])[0] for t in tags])
        vun = mean([(ammo.get(t, {}).get(str(n)) or [None])[0] for t in tags])
        xs.append(lab)
        w10.append(v10)
        wun.append(vun)
    x = range(len(xs))
    ax.bar([i - 0.19 for i in x], [v or 0 for v in w10], width=0.38, color="#7f7f7f", label="연사 10회 (공개 코드 규칙)")
    ax.bar([i + 0.19 for i in x], [v or 0 for v in wun], width=0.38, color="#1f77b4", label="탄약 무제한")
    for i, (a, b) in enumerate(zip(w10, wun)):
        if a is not None:
            ax.text(i - 0.19, a + 1, f"{a:.0f}", ha="center", fontsize=6.5)
        if b is not None:
            ax.text(i + 0.19, b + 1, f"{b:.0f}", ha="center", fontsize=6.5)
    ax.axhline(PAPER["MA-SPO"][SIZES.index(n)], color=C_PAPER, ls="--", lw=1.1)
    ax.set_xticks(list(x))
    ax.set_xticklabels(xs, fontsize=7)
    ax.set_title(f"{n}대{n} (빨간 점선 = 논문)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("승률 (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "ffig_ammo")

# --- F6: crash breakdown (CPU 300 episodes, 3v3)
rows = [("논문 방식 A", "cpu300_A_mean_3v3"), ("D1b", "cpu300_D1b_s1_mean_3v3"), ("'항상 공격'", "cpu300_attack_mean_3v3")]
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
for ax, side, title in ((axes[0], "own", "우리 팀 손실 (판당 기체 수)"), (axes[1], "opp", "상대 팀 사망 (판당 기체 수)")):
    labs = [r[0] for r in rows]
    bottoms = [0.0] * len(rows)
    comps = ([("격추당함" if side == "own" else "우리가 격추", "#d62728" if side == "own" else "#2ca02c")] +
             [("바닥 2.5 km 추락", "#8c564b"), ("천장 10 km 추락", "#9467bd"), ("기타 추락", "#bcbd22")])
    for ci, (lab, c) in enumerate(comps):
        vals = []
        for _, key in rows:
            d = crash[key]
            if ci == 0:
                v = d["own_shot"] if side == "own" else d["kills"] - d["opp_crash"]
            elif ci == 1:
                v = d[side + "_reason"]["floor"]
            elif ci == 2:
                v = d[side + "_reason"]["ceiling"]
            else:
                v = d[side + "_crash"] - d[side + "_reason"]["floor"] - d[side + "_reason"]["ceiling"]
            vals.append(max(0.0, v))
        ax.barh(labs, vals, left=bottoms, color=c, label=lab)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    ax.set_title(title)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
fig.tight_layout()
save(fig, "ffig_crash")

# --- F7: fairness decomposition (JAX Table I win)
order = [("A: 논문 방식\n30M (시드 1)", ["maspo"]), ("C0: +5M\n논문 설정", FAM["C0"]), ("C1: +5M\n공격형 상대", FAM["C1"]),
         ("C2: C1 +\n지평 1000", FAM["C2"]), ("X: C2 +\n승패 보상", FAM["X"]), ("V1: 혼합형\n+지평+보상", FAM["V1"]),
         ("D1a: 상대\n무작위 혼합", FAM["D1a"]), ("D1b FT", FAM["D1bFT"]), ("D1b 처음부터\n30M", FAM["D1b"])]
fig, ax = plt.subplots(figsize=(9.6, 3.3))
for j, (n, c) in enumerate(zip(SIZES, ("#1f77b4", "#ff7f0e", "#2ca02c"))):
    vals = [mean([(wdl(t1(t, n)) or [None])[0] for t in tags]) for _, tags in order]
    ax.bar([i + (j - 1) * 0.27 for i in range(len(order))], [v or 0 for v in vals], width=0.27, color=c, label=f"{n}대{n}")
for j, n in enumerate(SIZES):
    ax.axhline(PAPER["MA-SPO"][j], color=("#1f77b4", "#ff7f0e", "#2ca02c")[j], ls=":", lw=1)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([o[0] for o in order], fontsize=6.6)
ax.set_ylim(50, 100)
ax.set_ylabel("승률 (%, JAX, 시드 평균)")
ax.legend(fontsize=7, ncol=3, loc="upper left")
ax.grid(axis="y", alpha=0.3)
ax.set_title("공정 대조: 어떤 설정이 승률을 올렸나 (점선 = 논문 값)")
save(fig, "ffig_fair")

# --- F8: fresh conditions
labs = {"aggr_4v4": "4대4", "aggr_7v7": "7대7", "attack90_3v3": "공격 90%\n3대3", "attack90_5v5": "공격 90%\n5대5",
        "engage_3v3": "추적 위주\n3대3", "engage_5v5": "추적 위주\n5대5", "aggr_3v3_h2000": "지평 2000\n3대3"}
fig, ax = plt.subplots(figsize=(9.6, 3.1))
for j, (k, c, lab) in enumerate((("HH", C_HH, f"논문 방식 (기존 방식 시드 {len(fam_out['HH']['tags'])}개)"),
                                 ("RL", C_RL, f"논문 방식 (RLlib식 시드 {len(fam_out['RL']['tags'])}개)"),
                                 ("X", C_X, "X (평가 상대로 학습)"), ("D1b", C_D1B, "D1b (상대 다양화)"))):
    vals = [mean([x[0] for x in fresh[k][cnd] if x]) for cnd in FRESH]
    ax.bar([i + (j - 1.5) * 0.2 for i in range(len(FRESH))], [v or 0 for v in vals], width=0.2, color=c, label=lab)
ax.set_xticks(range(len(FRESH)))
ax.set_xticklabels([labs[c] for c in FRESH], fontsize=7)
ax.set_ylabel("승률 (%, JAX)")
ax.set_ylim(0, 100)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=6.8, ncol=2, loc="lower left")
ax.set_title("개발 중 보지 않은 평가 조건 7개 (과적합 검증)")
save(fig, "ffig_fresh")

# --- F9: ablation (seed 1) in the context of the seed spread
fig, ax = plt.subplots(figsize=(8.4, 3.0))
abl = [("기존 방식\n(시드 1)", "maspo", "#7f7f7f"), ("정책별 미니배치만\n(요소 분리 1)", "base_maspo_rlmb_s1_30M", "#8c564b"),
       ("정책별 critic만\n(요소 분리 2)", "base_maspo_rlcr_s1_30M", "#e377c2"), ("RLlib식 전체\n(시드 1)", "base_maspo_rllib_s1_30M", C_RL)]
for j, n in enumerate(SIZES):
    vals = [(wdl(t1(t, n)) or [0])[0] for _, t, _ in abl]
    ax.bar([i + (j - 1) * 0.26 for i in range(len(abl))], vals, width=0.26, color=("#1f77b4", "#ff7f0e", "#2ca02c")[j],
           label=f"{n}대{n}", zorder=2)
hh3 = [x[0] for x in fam_out["HH"]["jax"]["3"] + fam_out["RL"]["jax"]["3"] if x]
ax.axhspan(min(hh3), max(hh3), color="#cccccc", alpha=0.45, zorder=0, label=f"시드 {len(hh3)}개의 3대3 범위 ({min(hh3):.0f}–{max(hh3):.0f})")
ax.set_xticks(range(len(abl)))
ax.set_xticklabels([a[0] for a in abl], fontsize=7)
ax.set_ylim(50, 100)
ax.set_ylabel("승률 (%, JAX)")
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=6.8, ncol=2, loc="upper left")
ax.set_title("요소 분리 실험 (각 1회) — 회색 띠: 같은 방식에서도 시드만 바꿔 나오는 폭")
save(fig, "ffig_ablation")

print(json.dumps({"scale": F["scale"], "cmp": F["cmp_rl_hh"]}, indent=1, ensure_ascii=False))
