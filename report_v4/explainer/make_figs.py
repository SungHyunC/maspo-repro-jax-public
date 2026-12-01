"""Extra figures for the explainer update of 11-24 (user: "해설 문서랑 PDF 최신 결과로 갱신해줘"), read from the result files:
  figs_extra/spo_ppo16.png    MA-SPO 16 vs MA-PPO 16 commanders, Table I win rate, JAX (1,000 battles) and JSBSim (300/200/100)
  figs_extra/longbattle8.png  long-battle training, 8 seeds: start (30M) -> 150-s control (+10M) -> long battles (+10M), Table I 3v3
Same style as report_v4/friend_figures.py (Noto Sans CJK, white face).
usage: sim2sim_jax/.venv/bin/python report_v4/explainer/make_figs.py"""
import json
from decimal import ROUND_HALF_UP, Decimal
import math
import os
import random
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
R = os.path.join(ROOT, "sim2sim_jax", "results_v4")
OUT = os.path.join(HERE, "figs_extra")
os.makedirs(OUT, exist_ok=True)
for f in ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc"):
    font_manager.fontManager.addfont(f"/usr/share/fonts/opentype/noto/{f}")
FONT = next(f.name for f in font_manager.fontManager.ttflist if "Noto Sans CJK" in f.name)
plt.rcParams.update({"font.family": FONT, "font.size": 9, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8984",
                     "axes.labelcolor": "#2b2a28", "xtick.color": "#52514e", "ytick.color": "#52514e"})
BLUE, AQUA, ORANGE, INK, INK2, GRID = "#2a78d6", "#1baf7a", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"


def win(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return 100 * d.get("summary", d)["win"]


SEEDS = {"hh": range(1, 9), "rl": range(1, 21)}     # 12-01: public-code style 1-8, RLlib style 1-8 and the extra 9-20
PAPER_SPO = (90, 87, 83)


def complete(alg, style, s):
    """a commander enters the figures once its Table I results exist in JAX and JSBSim at all three sizes"""
    return all(win(f"table1_{sim}_{tag(alg, style, s)}_{n}v{n}.json") is not None
               for sim in ("jax", "jsbsim") for n in (3, 5, 10))


def seeds(alg, style):
    return [s for s in SEEDS[style] if complete(alg, style, s)]


def tag(alg, style, seed):
    if alg == "spo" and style == "hh" and seed == 1:
        return "maspo"
    return "x_base_ma%s%s_s%d_30M" % (alg, "_rllib" if style == "rl" else "", seed)


def perm_p(a, b, n=200000, seed=1):
    """Two-sided permutation test of the difference in means (Monte Carlo)."""
    d0 = abs(st.mean(a) - st.mean(b))
    pool, k, rng, hit = a + b, len(a), random.Random(seed), 0
    for _ in range(n):
        rng.shuffle(pool)
        if abs(st.mean(pool[:k]) - st.mean(pool[k:])) >= d0 - 1e-9:
            hit += 1
    return hit / n


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=130, facecolor="white")
    plt.close(fig)


def fig_spo_ppo():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True)
    out = {}
    for ax, sim, title in zip(axes, ("jax", "jsbsim"), ("JAX (1,000판)", "JSBSim (300 · 200 · 100판)")):
        for gi, n in enumerate((3, 5, 10)):
            groups = {}
            for alg, col, dx in (("spo", BLUE, -0.16), ("ppo", AQUA, 0.16)):
                vals = []
                for style, mk in (("hh", "o"), ("rl", "^")):
                    v = [win(f"table1_{sim}_{tag(alg, style, s)}_{n}v{n}.json") for s in seeds(alg, style)]
                    vals += v
                    ax.scatter([gi + dx + (0.04 if mk == "^" else -0.04)] * len(v), v, s=22, color=col, marker=mk,
                               edgecolor="white", lw=0.6, zorder=3)
                m = st.mean(vals)
                ci = 1.96 * st.stdev(vals) / math.sqrt(len(vals))
                ax.errorbar([gi + dx], [m], yerr=[ci], color=INK, lw=1.3, capsize=4, zorder=5)
                ax.plot([gi + dx - 0.09, gi + dx + 0.09], [m, m], color=INK, lw=2.2, zorder=5)
                groups[alg] = vals
            d = st.mean(groups["spo"]) - st.mean(groups["ppo"])
            p = perm_p(groups["spo"], groups["ppo"])
            out[f"{sim}|{n}"] = (len(groups["spo"]), len(groups["ppo"]), round(d, 1), p)
            ptxt = "p < 0.0001" if p < 1e-4 else f"p = {p:.4f}"     # 200,000 shuffles: none as extreme -> p < 1e-4
            ax.text(gi, 101.5, f"{float(Decimal(repr(round(d, 9))).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)):+.1f}%p\n{ptxt}", ha="center", va="bottom", fontsize=8.2, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["3대3", "5대5", "10대10"])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(35, 113)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Table I 승률 (%)")
    ns, npp = out["jax|3"][:2]
    axes[0].scatter([], [], color=BLUE, label=f"MA-SPO ({ns}개)")
    axes[0].scatter([], [], color=AQUA, label=f"MA-PPO ({npp}개)")
    axes[0].scatter([], [], color=INK2, marker="o", label="공개 코드식 업데이트")
    axes[0].scatter([], [], color=INK2, marker="^", label="RLlib식 업데이트")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8.4,
               bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(wspace=0.08)
    save(fig, "spo_ppo_all")
    return out


def fig_seeds_all():
    """MA-SPO Table I win rate per commander (JAX), public-code against RLlib-style update, with the paper's value"""
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for gi, n in enumerate((3, 5, 10)):
        for style, col, dx, mk, lab in (("hh", BLUE, -0.13, "o", "공개 코드식 업데이트"), ("rl", ORANGE, 0.13, "^", "RLlib식 업데이트")):
            ss = seeds("spo", style)
            v = [win(f"table1_jax_{tag('spo', style, s)}_{n}v{n}.json") for s in ss]
            ax.scatter([gi + dx] * len(v), v, s=24, color=col, edgecolor="white", lw=0.6, marker=mk, zorder=3,
                       label=f"MA-SPO {lab} ({len(ss)}개)" if gi == 0 else None)
            m = st.mean(v)
            ax.plot([gi + dx - 0.09, gi + dx + 0.09], [m, m], color=col, lw=2.2, zorder=4)
        ax.scatter([gi], [PAPER_SPO[gi]], s=70, marker="D", color=INK, zorder=5, label="논문 MA-SPO" if gi == 0 else None)
        ax.text(gi + 0.06, PAPER_SPO[gi] + 1.6, f"논문 {PAPER_SPO[gi]}", fontsize=8, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["3대3", "5대5", "10대10"])
    ax.set_ylabel("승률 (%, JAX 1,000판)")
    ax.set_ylim(55, 102)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    save(fig, "seeds_all")


def fig_teamsize_all():
    """win rate against team size, one grey line per MA-SPO commander, their mean and the paper (JAX)"""
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    rows = [[win(f"table1_jax_{tag('spo', style, s)}_{n}v{n}.json") for n in (3, 5, 10)]
            for style in ("hh", "rl") for s in seeds("spo", style)]
    for r in rows:
        ax.plot(range(3), r, color="#c9c8c3", lw=0.9, zorder=1)
    mean = [st.mean(r[i] for r in rows) for i in range(3)]
    ax.plot(range(3), mean, color=BLUE, lw=2.4, marker="o", ms=5, zorder=3, label=f"우리 지휘관 {len(rows)}개 평균")
    ax.plot(range(3), PAPER_SPO, color=INK, lw=1.6, ls="--", marker="D", ms=5, zorder=3, label="논문")
    for i in range(3):
        ax.text(i + 0.06, mean[i] - 3.2, f"{mean[i]:.0f}", color=BLUE, fontsize=8.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["3대3", "5대5", "10대10"])
    ax.set_ylabel("승률 (%)")
    ax.set_ylim(55, 102)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    save(fig, "teamsize_all")
    return len(rows), mean, sum(r[2] > r[0] for r in rows)


def fig_longbattle():
    E = json.load(open(os.path.join(ROOT, "report_v4", "ext_summary.json")))["per_commander"]
    names = {"base": "base_maspo_rllib_s{}_30M", "ftctrl": "ext_ftctrl_s{}_40M", "ftctrlh": "ext_ftctrlh_s{}_40M"}
    rows = []
    for s in range(1, 9):
        v = [((E[a].get(names[a].format(s)) or {}).get("T1_3") or {}).get("win") for a in ("base", "ftctrl", "ftctrlh")]
        rows.append(v)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    xs = (0, 1, 2)
    labels = []
    for s, v in enumerate(rows, 1):
        if None in v:
            continue
        up = v[2] > v[1]
        ax.plot(xs, v, color="#9aa3ad" if up else ORANGE, lw=1.1, marker="o", ms=3.5, zorder=2)
        labels.append([v[2], v[2], s, up])
    labels.sort()                                   # spread the end labels so that none overlap (min gap 1.35)
    for i in range(1, len(labels)):
        labels[i][1] = max(labels[i][1], labels[i - 1][1] + 1.35)
    for y0, y, s, up in labels:
        ax.plot([2.02, 2.1], [y0, y], color="#c4c9cf", lw=0.7, zorder=1)
        ax.text(2.12, y, f"시드 {s}", va="center", fontsize=7.6, color=INK2 if up else ORANGE)
    means = [st.mean(r[i] for r in rows if None not in r) for i in xs]
    ax.plot(xs, means, color=BLUE, lw=3, marker="o", ms=6, zorder=4)
    for x, m in zip(xs, means):
        ax.text(x - 0.07, m, f"{m:.1f}", ha="right", va="center", fontsize=9.5, color=BLUE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=6)
    ax.set_xticks(xs)
    ax.set_xticklabels(["출발점 (30M)", "150초 대조군 (+10M)", "긴 전투 (+10M)"])
    ax.set_xlim(-0.35, 2.5)
    ax.set_ylabel("Table I 3대3 승률 (%, JAX 1,000판)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, "longbattle8")
    return rows, means


if __name__ == "__main__":
    o = fig_spo_ppo()
    for k, v in o.items():
        print(k, "n", v[0], v[1], "diff", v[2], "p %.4f" % v[3])
    rows, means = fig_longbattle()
    fig_seeds_all()
    k, tm, up = fig_teamsize_all()
    print("team size: %d commanders, mean %s, 10v10 above 3v3 in %d" % (k, [round(x, 1) for x in tm], up))
    print("long battle rows (start, ctrl150, long):", [[round(x, 1) for x in r] for r in rows], "means", [round(m, 1) for m in means])
