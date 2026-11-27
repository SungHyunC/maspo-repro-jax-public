"""Statistics of the sim-to-sim evidence report (2026-10-20): every policy evaluated in both simulators, and the
training-equivalence controls. Reads sim2sim_jax/results_v4*, results_ctrl4; writes report_v4/evidence.json and the
evidence figures (fig_ev_*.svg / .pdf).
usage: sim2sim_jax/.venv/bin/python report_v4/evidence_analysis.py"""
import glob
import itertools
import json
import math
import os
import re
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JX = os.path.join(BASE, "sim2sim_jax")
OUT = os.path.join(BASE, "report_v4")
R4, RC, RT = (os.path.join(JX, d) for d in ("results_v4", "results_v4cpu", "results_ctrl4"))
font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False, "svg.fonttype": "path"})
for f in font_manager.fontManager.ttflist:
    if f.fname.endswith("NotoSansCJK-Regular.ttc"):
        plt.rcParams["font.family"] = f.name
        break


def summ(p):
    try:
        return json.load(open(p))["summary"]
    except (OSError, ValueError, KeyError):
        return None


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ------------------------------------------------------------------ commanders: the same policy in both simulators
def commander_pairs():
    """(label, trained_in, n, jax summary, jsbsim summary) for every Table I evaluated in both simulators."""
    pairs = []
    explicit = {  # JSBSim name -> JAX name where they differ (results_v4)
        "x_x2_5M": "x_x2_aggr_h1000_win10_5M", "x_x4_5M": "x_x4_aggr_h1000_win10_draw5_5M",
        "x_x6_35M": "x_x6_ftA30_35M", "x_x8_35M": "x_x8_ftA30_s2_35M", "x_x10_35M": "x_x10_ftA30_s3_35M",
        "x_x7_35M": "x_x7_ftMARS30_35M", "x_x13_35M": "x_x13_ftMARS30_s2_35M", "x_x14_35M": "x_x14_ftMARS30_s3_35M",
        "x_v1_35M": "x_v1_ftA30_mixed_35M", "x_v1_s2_35M": "x_v1_ftA30_mixed_s2_35M", "x_v1_s3_35M": "x_v1_ftA30_mixed_s3_35M"}
    for rd, kind in ((R4, "jax"), (RC, "jax"), (RT, None)):
        for f in sorted(glob.glob(os.path.join(rd, "table1_jsbsim_*_*v*.json"))):
            m = re.match(r"table1_jsbsim_(.+)_(3|5|10)v\d+\.json", os.path.basename(f))
            name, n = m.group(1), int(m.group(2))
            if rd == R4:
                jn = explicit.get(name, name)
            elif rd == RC:
                jn = name[4:] if name.startswith("cpu_") else name
            else:
                jn = name
            a, b = summ(os.path.join(rd, f"table1_jax_{jn}_{n}v{n}.json")), summ(f)
            if a is None or b is None:
                continue
            trained = "jsbsim" if (rd == RT and name.startswith("cpu_")) else "jax"
            pairs.append((name, trained, n, a, b))
    return pairs


def zstats(rows):
    """rows: (p_jax, n_jax, p_jsb, n_jsb). Returns differences (pp), z-scores and summary statistics."""
    d, z = [], []
    for pa, na, pb, nb in rows:
        # Agresti-Caffo: the variance of each rate from (x + 1) / (n + 2), so that rates at or near 0 / 1 (e.g. 0 losses
        # in 100 JSBSim episodes) do not get a near-zero standard error
        qa, qb = (pa * na + 1) / (na + 2), (pb * nb + 1) / (nb + 2)
        se = math.sqrt(qa * (1 - qa) / (na + 2) + qb * (1 - qb) / (nb + 2))
        d.append(100 * (pb - pa))
        z.append((pb - pa) / se)
    N = len(d)
    md, sd = st.mean(d), st.stdev(d)
    se_md = sd / math.sqrt(N)
    chi2 = sum(x * x for x in z)
    # chi-square upper tail (Wilson-Hilferty approximation)
    k = N
    zz = ((chi2 / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    p_chi2 = 0.5 * math.erfc(zz / math.sqrt(2))
    tost = max(abs(md - 1.645 * se_md), abs(md + 1.645 * se_md))   # smallest margin TOST (alpha 0.05) accepts
    return {"pairs": N, "mean_diff_pp": md, "tost_margin_pp": tost, "ci95_mean_diff_pp": [md - 1.96 * se_md, md + 1.96 * se_md],
            "ci90_mean_diff_pp": [md - 1.645 * se_md, md + 1.645 * se_md], "mean_abs_diff_pp": st.mean(map(abs, d)),
            "sd_diff_pp": sd, "z_mean": st.mean(z), "z_sd": st.stdev(z),
            "outside_95": sum(1 for x in z if abs(x) > 1.96), "expected_outside_95": 0.05 * N,
            "chi2": chi2, "chi2_df": N, "chi2_p": p_chi2, "d": d, "z": z}


cp = commander_pairs()
cmd_rows = [(a["win"], a["episodes"], b["win"], b["episodes"]) for _, _, _, a, b in cp]
C = zstats(cmd_rows)
C_jaxtrained = zstats([(a["win"], a["episodes"], b["win"], b["episodes"]) for _, t, _, a, b in cp if t == "jax"])
C_by_n = {n: zstats([(a["win"], a["episodes"], b["win"], b["episodes"]) for _, _, m, a, b in cp if m == n]) for n in (3, 5, 10)}
# draws and losses too (the whole outcome distribution)
C_draw = zstats([(a["draw"], a["episodes"], b["draw"], b["episodes"]) for _, _, _, a, b in cp])
C_loss = zstats([(a["loss"], a["episodes"], b["loss"], b["episodes"]) for _, _, _, a, b in cp])

# ------------------------------------------------------------------ skills: the same policy in both simulators
def skill_metric(task, s):
    return s["opp_killed"] if task == "cannon" else 1 - s["agent_killed"] - s["agent_crashed"]


sk = []
for f in sorted(glob.glob(os.path.join(R4, "check_*_jax.json")) + glob.glob(os.path.join(RT, "check_*_jax.json"))):
    g = f.replace("_jax.json", "_jsbsim.json")
    a, b = summ(f), summ(g)
    if not (a and b):
        continue
    name = os.path.basename(f)[len("check_"):-len("_jax.json")]
    src, skill = name.split("_", 1)
    task = skill.split("_")[0]
    sk.append((skill, "jax" if src == "jax" else "jsbsim", task, a, b))
S = zstats([(skill_metric(t, a), a["episodes"], skill_metric(t, b), b["episodes"]) for _, _, t, a, b in sk])
S_reward = [b["mean_return"] - a["mean_return"] for _, _, _, a, b in sk]

# ------------------------------------------------------------------ training equivalence
def perm_p(x, y):
    allv = x + y
    obs = abs(st.mean(x) - st.mean(y))
    cnt = tot = 0
    for comb in itertools.combinations(range(len(allv)), len(x)):
        a = [allv[i] for i in comb]
        b = [allv[i] for i in range(len(allv)) if i not in comb]
        tot += 1
        cnt += abs(st.mean(a) - st.mean(b)) >= obs - 1e-12
    return cnt / tot


TE = {}
for m in ("f16", "A4"):
    cpu = [summ(os.path.join(R4, f"check_cpu_cannon_L1_{m}_jsbsim.json"))] + \
          [summ(os.path.join(RT, f"check_cpu_cannon_L1_{m}_s{k}_jsbsim.json")) for k in (2, 3)]
    jx = [summ(os.path.join(RT, f"check_jax_cannon_L1_{m}_s{k}_jsbsim.json")) for k in (1, 2, 3)]
    c = [x["opp_killed"] for x in cpu]
    j = [x["opp_killed"] for x in jx]
    TE[f"skill_cannon_L1_{m}"] = {"jsbsim_trained": c, "jax_trained": j, "diff": st.mean(j) - st.mean(c),
                                  "perm_p": perm_p(j, c)}
for n in (3, 5, 10):
    c = [100 * summ(os.path.join(RT, f"table1_jsbsim_{nm}_{n}v{n}.json"))["win"]
         for nm in ("cpu_maspo2M", "cpu_maspo2M_s2", "cpu_maspo2M_s3")]
    j = [100 * x["win"] for k in range(1, 9) for x in [summ(os.path.join(RT, f"table1_jsbsim_ctrl_cspo2M_s{k}_{n}v{n}.json"))] if x]
    sd = st.stdev(j)
    mdd = 2.8 * math.sqrt((st.variance(c) if len(c) > 1 else sd ** 2) / len(c) + sd ** 2 / len(j))
    TE[f"commander_2M_{n}v{n}"] = {"jsbsim_trained": c, "jax_trained": j, "diff": st.mean(c) - st.mean(j),
                                   "perm_p": perm_p(c, j), "min_detectable_diff_80pct": mdd}

json.dump({"commanders": {k: v for k, v in C.items() if k not in ("d", "z")},
           "commanders_jax_trained_only": {k: v for k, v in C_jaxtrained.items() if k not in ("d", "z")},
           "commanders_by_size": {n: {k: v for k, v in x.items() if k not in ("d", "z")} for n, x in C_by_n.items()},
           "commanders_draw": {k: v for k, v in C_draw.items() if k not in ("d", "z")},
           "commanders_loss": {k: v for k, v in C_loss.items() if k not in ("d", "z")},
           "commander_pairs": [(nm, t, n, round(100 * a["win"], 1), round(100 * b["win"], 1), a["episodes"], b["episodes"])
                               for nm, t, n, a, b in cp],
           "skills": {k: v for k, v in S.items() if k not in ("d", "z")},
           "skill_reward_diff": {"mean": st.mean(S_reward), "mean_abs": st.mean(map(abs, S_reward)), "max_abs": max(map(abs, S_reward))},
           "skill_pairs": [(s_, t, round(skill_metric(task, a), 3), round(skill_metric(task, b), 3)) for s_, t, task, a, b in sk],
           "training_equivalence": TE},
          open(os.path.join(OUT, "evidence.json"), "w"), indent=1)

# ------------------------------------------------------------------ figures
# 1. same-policy agreement, commanders: scatter with 95% intervals + z histogram
fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4))
for (nm, t, n, a, b), col in zip(cp, itertools.repeat(None)):
    pa, pb = a["win"], b["win"]
    ea = 196 * math.sqrt(pa * (1 - pa) / a["episodes"])
    eb = 196 * math.sqrt(pb * (1 - pb) / b["episodes"])
    c = {3: "#1f77b4", 5: "#ff7f0e", 10: "#2ca02c"}[n]
    axes[0].errorbar(100 * pa, 100 * pb, xerr=ea, yerr=eb, fmt="o" if t == "jax" else "^", ms=3, color=c, alpha=0.6, lw=0.6)
axes[0].plot([0, 100], [0, 100], "k--", lw=0.8)
axes[0].set_xlim(35, 102)
axes[0].set_ylim(35, 102)
axes[0].set_xlabel("JAX 평가 승률 (%)")
axes[0].set_ylabel("JSBSim 평가 승률 (%)")
axes[0].set_title(f"지휘관 {C['pairs']}쌍 (95% 구간)")
for n, c in ((3, "#1f77b4"), (5, "#ff7f0e"), (10, "#2ca02c")):
    axes[0].plot([], [], "o", color=c, label=f"{n}대{n}")
axes[0].plot([], [], "^", color="gray", label="JSBSim에서 학습")
axes[0].legend(fontsize=6.5, loc="lower right")
axes[0].grid(alpha=0.3)
means = [50 * (a["win"] + b["win"]) for _, _, _, a, b in cp]
axes[1].scatter(means, C["d"], s=10, alpha=0.7)
axes[1].axhline(C["mean_diff_pp"], color="r", lw=1, label=f"평균 차이 {C['mean_diff_pp']:+.1f}%p")
axes[1].axhline(0, color="k", lw=0.6)
lim = 1.96 * C["sd_diff_pp"]
axes[1].axhline(C["mean_diff_pp"] + lim, color="gray", ls="--", lw=0.8)
axes[1].axhline(C["mean_diff_pp"] - lim, color="gray", ls="--", lw=0.8, label="±1.96 SD")
axes[1].set_xlabel("두 평가의 평균 승률 (%)")
axes[1].set_ylabel("JSBSim − JAX (%p)")
axes[1].set_title("차이 대 평균 (Bland–Altman)")
axes[1].legend(fontsize=6.5)
axes[1].grid(alpha=0.3)
zs = np.array(C["z"] + S["z"])
axes[2].hist(zs, bins=np.arange(-4, 4.01, 0.5), density=True, alpha=0.7, label=f"관측 z ({len(zs)}개)")
xx = np.linspace(-4, 4, 200)
axes[2].plot(xx, np.exp(-xx ** 2 / 2) / math.sqrt(2 * math.pi), "k-", lw=1, label="N(0,1): 차이가 없을 때")
axes[2].set_xlabel("z = 차이 / 표준오차")
axes[2].set_title("지휘관+스킬 z 분포")
axes[2].legend(fontsize=6.5)
fig.tight_layout()
save(fig, "fig_ev_agreement")

# 2. divergence growth (chaos)
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.2))
for ax, m in zip(axes, ("f16", "A4")):
    p = os.path.join(JX, "results_evidence", f"divergence_{m}.npz")
    if not os.path.exists(p):
        continue
    D = np.load(p)
    t = np.arange(D["jax"].shape[1]) * float(D["dt"])
    for i in range(D["jax"].shape[0]):
        ax.semilogy(t, np.maximum(D["jax"][i], 1e-12), color="#1f77b4", lw=0.7, alpha=0.8, label="JAX vs JSBSim" if i == 0 else None)
        ax.semilogy(t, np.maximum(D["jsb2"][i], 1e-12), color="#d62728", lw=0.7, alpha=0.6, ls="--",
                    label="JSBSim(+1e-9 ft/s) vs JSBSim" if i == 0 else None)
    ax.set_title(f"{'F-16' if m == 'f16' else 'A-4'}: 위치 차이 (무작위 조종, 초기 조건 {D['jax'].shape[0]}개)")
    ax.set_xlabel("시간 (s)")
    ax.set_ylabel("3차원 위치 차이 (ft)")
    ax.set_ylim(1e-12, 1e5)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, loc="upper left")
fig.tight_layout()
save(fig, "fig_ev_divergence")

# 3. training equivalence
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0))
for i, m in enumerate(("f16", "A4")):
    e = TE[f"skill_cannon_L1_{m}"]
    axes[0].scatter([i - 0.12] * 3, e["jsbsim_trained"], color="#d62728", marker="^", s=28, label="JSBSim에서 학습" if i == 0 else None)
    axes[0].scatter([i + 0.12] * 3, e["jax_trained"], color="#1f77b4", s=28, label="JAX에서 학습" if i == 0 else None)
    axes[0].text(i, 1.02, f"p = {e['perm_p']:.2f}", ha="center", fontsize=7.5)
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["공격 L1 F-16", "공격 L1 A-4"])
axes[0].set_ylim(0.4, 1.08)
axes[0].set_ylabel("격추율 (JSBSim 평가)")
axes[0].set_title("스킬: 시드 3 대 3")
axes[0].legend(fontsize=6.5, loc="lower left")
axes[0].grid(alpha=0.3, axis="y")
for i, n in enumerate((3, 5, 10)):
    e = TE[f"commander_2M_{n}v{n}"]
    axes[1].scatter([i - 0.12] * len(e["jsbsim_trained"]), e["jsbsim_trained"], color="#d62728", marker="^", s=28,
                    label="JSBSim에서 학습 (3)" if i == 0 else None)
    axes[1].scatter([i + 0.12] * len(e["jax_trained"]), e["jax_trained"], color="#1f77b4", s=22,
                    label=f"JAX에서 학습 ({len(e['jax_trained'])})" if i == 0 else None)
    axes[1].text(i, 97, f"p = {e['perm_p']:.2f}", ha="center", fontsize=7.5)
axes[1].set_xticks([0, 1, 2])
axes[1].set_xticklabels(["3대3", "5대5", "10대10"])
axes[1].set_ylim(40, 102)
axes[1].set_ylabel("승률 % (JSBSim 평가)")
axes[1].set_title("지휘관 2M (같은 JSBSim 스킬)")
axes[1].legend(fontsize=6.5, loc="lower right")
axes[1].grid(alpha=0.3, axis="y")
fig.tight_layout()
save(fig, "fig_ev_training")

print(json.dumps({"commanders": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in C.items() if k not in ("d", "z")},
                  "skills": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in S.items() if k not in ("d", "z")},
                  "by_size": {n: (x["pairs"], round(x["mean_diff_pp"], 2), x["outside_95"]) for n, x in C_by_n.items()},
                  "draw": (round(C_draw["mean_diff_pp"], 2), C_draw["outside_95"]), "loss": (round(C_loss["mean_diff_pp"], 2), C_loss["outside_95"]),
                  "TE": TE}, indent=1, default=str))
