# -*- coding: utf-8 -*-
"""Thesis-specific figures (same style/palette/fonts as the other modules; data from R/data and R/replays only).

update_style_welch : the update-style effect vs number of seeds, annotated with Welch p-values (pre-review A, C1:
                     the unstudentized permutation p = 0.023 of the 20-vs-8 comparison is invalid for unequal n with
                     unequal variances; Welch p = 0.078). Every CI/p is recomputed here from t1_runs.csv.
replay_shield      : altitude timelines of the same battle (same commander, same seed 100122) without and with the
                     test-time altitude shield, from R/replays/data (Windows re-simulation; illustration only).
replay_cases       : (a) the D1b waiting game (e_d1b_gaming), (b) 10v10 top view (g_maspo_best_10v10).
"""
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

from common_fig import Tr, csv, sgn
from figs_repro import fig_speed
from style import C, FS, R, SIZE, SIZE_MK, grid, is_narrow, mk_handle, panel

REPLAYS = os.path.join(R, "replays", "data")
SIZES = (3, 5, 10)


# =============================================================================================== update style (Welch)
def _welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = a.mean() - b.mean()
    t = d / se
    p = 2 * stats.t.sf(abs(t), df)
    h = stats.t.ppf(0.975, df) * se
    return d, p, d - h, d + h


def fig_update_style_welch(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    t1 = csv("t1_runs.csv")
    t1 = t1[(t1.sim == "jax") & (t1.algo == "MA-SPO") & (t1.in_main28 == 1)]
    rl = t1[t1.family == "RL"]
    hh = t1[t1.family == "HH"]
    designs = ((1, 1, "1 vs 1"), (3, 3, "3 vs 3"), (5, 5, "5 vs 5"), (8, 8, "8 vs 8"), (20, 8, "20 vs 8"))
    fig, ax = plt.subplots(figsize=(W, 2.55 if narrow else 2.4))
    xs = np.arange(len(designs))

    def pfmt(p):
        if p < 0.001:
            return "p < 0.001"
        return f"p = {p:.2f}" if p >= 0.1 else f"p = {p:.3f}"

    for n, dx in ((5, 0.12), (10, 0.24), (3, 0.0)):
        ys = []
        for i, (nr, nh, _) in enumerate(designs):
            a = rl[(rl["size"] == n) & (rl.seed <= nr)].sort_values("seed").win_pct.values
            b = hh[(hh["size"] == n) & (hh.seed <= nh)].sort_values("seed").win_pct.values
            if nr == 1:
                d, p, lo, hi = a.mean() - b.mean(), float("nan"), float("nan"), float("nan")
            else:
                d, p, lo, hi = _welch(a, b)
            ys.append(d)
            if n == 3:
                if not math.isnan(lo):
                    ax.plot([i + dx, i + dx], [lo, hi], color=C["ink"], lw=0.9, zorder=3)
                    for yy in (lo, hi):
                        ax.plot([i + dx - 0.05, i + dx + 0.05], [yy, yy], color=C["ink"], lw=0.9, zorder=3)
                txt = sgn(d) + " pp"
                if not math.isnan(p):
                    txt += "\n" + pfmt(p)
                ax.text(i + dx - 0.09, d, txt, fontsize=6.6, ha="right", va="center", linespacing=1.05,
                        color=C["ink"], zorder=6)
        if n == 3:
            ax.plot(xs + dx, ys, marker="o", ms=5.5, mfc=C["ink"], mec="white", mew=0.6, ls="none", zorder=5,
                    label=tr("3v3 (Welch 95% CI, Welch p)", "3대3 (Welch 95% CI, Welch p)"))
        else:
            ax.plot(xs + dx, ys, marker=SIZE_MK[n], ms=4, mfc=SIZE[n], mec="white", mew=0.5, ls="none", zorder=4,
                    label=tr.size(n))
    ax.axhline(0, color=C["muted"], lw=0.6, zorder=1)
    ax.set_xticks(xs + 0.08)
    ax.set_xticklabels([d[2] for d in designs])
    ax.set_xlim(-0.75, len(designs) - 0.45)
    ax.set_ylim(-14, 30)
    ax.set_xlabel(tr("seeds per variant (RLlib-style vs public-code), JAX Table I",
                     "변형당 시드 수 (RLlib식 대 공개 코드식), JAX Table I"))
    ax.set_ylabel(tr("RLlib − public (pp)", "RLlib식 − 공개 코드식 (pp)"))
    grid(ax, "y")
    h, l = ax.get_legend_handles_labels()
    order_h = [l.index(x) for x in l if x.startswith(("3", "3대"))] + [l.index(x) for x in l if not x.startswith(("3", "3대"))]
    fig.legend([h[i] for i in order_h], [l[i] for i in order_h], loc="outside lower center", ncol=3 if not narrow else 2,
               fontsize=FS["legend"])
    return fig


# =============================================================================================== replays
def _load(name):
    with open(os.path.join(REPLAYS, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


BLUE3 = ("#2F6FDE", "#1E4FB0", "#7AA2EA")
RED3 = ("#D64545", "#A32D2D", "#EE8A8A")


def _alt_panel(ax, d, tr, tmax=None, show_shield=True):
    dt = d["frames"]["dt_s"]
    n = d["frames"]["n"]
    t = np.arange(n) * dt
    ib = ir = 0
    for ac in d["aircraft"]:
        tr_ = d["tracks"][ac["id"]]
        z = np.array(tr_["z"], float) / 1000.0
        alive = np.array(tr_["alive"], int)
        m = alive == 1
        last = int(m.sum())
        if ac["team"] == "blue":
            col = BLUE3[ib % 3]
            ib += 1
        else:
            col = RED3[ir % 3]
            ir += 1
        ax.plot(t[:last], z[:last], color=col, lw=0.9, zorder=3, label=f"{ac['id']} ({ac['airframe']})")
        if show_shield and "shield" in tr_:
            sh = np.array(tr_["shield"], int)[:last]
            zz = z[:last].copy()
            zz[sh == 0] = np.nan
            ax.plot(t[:last], zz, color=C["shield"], lw=3.0, alpha=0.9, zorder=4, solid_capstyle="round")
    for e in d["events"]:
        if e["type"] == "kill":
            v = d["tracks"][e["victim"]]
            ax.plot(e["t"], v["z"][e["ll"]] / 1000.0, marker="x", ms=6, mew=1.3, color=C["ink"], ls="none", zorder=6)
        elif e["type"] == "crash":
            v = d["tracks"][e["aircraft"]]
            ax.plot(e["t"], v["z"][e["ll"]] / 1000.0, marker="v", ms=5.5, mfc=C["ink"], mec="white", mew=0.5,
                    ls="none", zorder=6)
    for lim in (2.5, 10.0):
        ax.axhline(lim, color=C["paper"], ls=(0, (4, 2)), lw=0.8, zorder=2)
    ax.set_ylim(2.0, 10.6)
    if tmax:
        ax.set_xlim(0, tmax)
    ax.set_xlabel(tr("flight time (s)", "비행 시간 (초)"))
    ax.set_ylabel(tr("altitude (km)", "고도 (km)"))
    grid(ax, "y")


def fig_replay_shield(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    a = _load("b_maspo_weak")
    b = _load("f_maspo_weak_shield")
    if narrow:
        fig, axes = plt.subplots(2, 1, figsize=(W, 4.6), sharex=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(W, 2.55), sharey=True)
    tmax = max(a["result"]["t_end_s"], b["result"]["t_end_s"]) + 20
    _alt_panel(axes[0], a, tr, tmax)
    _alt_panel(axes[1], b, tr, tmax)
    panel(axes[0], "a", tr(f"no device: loss after {a['result']['t_end_s']:.0f} s",
                           f"장치 없음: {a['result']['t_end_s']:.0f}초 만에 패배"))
    panel(axes[1], "b", tr(f"altitude shield: win after {b['result']['t_end_s']:.0f} s",
                           f"고도 안전 필터: {b['result']['t_end_s']:.0f}초 만에 승리"))
    if not narrow:
        axes[1].set_ylabel("")
    hs = [Line2D([], [], color=BLUE3[0], lw=1.2, label=tr("own aircraft (blue, 3)", "우리 기체 (파랑, 3대)")),
          Line2D([], [], color=RED3[0], lw=1.2, label=tr("opponents (red, 3)", "상대 기체 (빨강, 3대)")),
          Line2D([], [], color=C["shield"], lw=3.0, label=tr("shield active", "안전 필터 작동 구간")),
          Line2D([], [], color=C["ink"], marker="x", ls="none", ms=6, mew=1.3, label=tr("shot down", "격추")),
          Line2D([], [], color=C["ink"], marker="v", ls="none", ms=5.5, label=tr("limit exit (loss)", "한계 이탈 (손실)")),
          Line2D([], [], color=C["paper"], ls=(0, (4, 2)), lw=0.8, label=tr("2.5 km floor / 10 km ceiling", "고도 하한 2.5 km / 상한 10 km"))]
    fig.legend(handles=hs, loc="outside lower center", ncol=2 if narrow else 3, fontsize=FS["legend"])
    return fig


def fig_replay_cases(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    d1b = _load("e_d1b_gaming")
    big = _load("g_maspo_best_10v10")
    if narrow:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 5.0))
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw={"width_ratios": (1.25, 1)})
    # (a) D1b: altitude timeline, no kills, three red limit exits
    _alt_panel(a1, d1b, tr, d1b["result"]["t_end_s"] + 20, show_shield=False)
    panel(a1, "a", tr(f"D1b: win after {d1b['result']['t_end_s']:.0f} s without a single shoot-down",
                      f"D1b: 격추 없이 {d1b['result']['t_end_s']:.0f}초 만에 승리"))
    # (b) 10v10 top view
    for ac in big["aircraft"]:
        tr_ = big["tracks"][ac["id"]]
        alive = np.array(tr_["alive"], int)
        last = int(alive.sum())
        x = np.array(tr_["x"], float)[:last] / 1000.0
        y = np.array(tr_["y"], float)[:last] / 1000.0
        col = C["blue"] if ac["team"] == "blue" else C["red"]
        a2.plot(x, y, color=col, lw=0.7, alpha=0.9, zorder=3)
        a2.plot(x[0], y[0], marker="o", ms=2.2, color=col, ls="none", zorder=4)
    for e in big["events"]:
        if e["type"] == "kill":
            v = big["tracks"][e["victim"]]
            a2.plot(v["x"][e["ll"]] / 1000.0, v["y"][e["ll"]] / 1000.0, marker="x", ms=5.5, mew=1.2, color=C["ink"],
                    ls="none", zorder=6)
        elif e["type"] == "crash":
            v = big["tracks"][e["aircraft"]]
            a2.plot(v["x"][e["ll"]] / 1000.0, v["y"][e["ll"]] / 1000.0, marker="v", ms=5, mfc=C["ink"], mec="white",
                    mew=0.5, ls="none", zorder=6)
    a2.set_aspect("equal")
    a2.set_xlabel(tr("east (km)", "동 (km)"))
    a2.set_ylabel(tr("north (km)", "북 (km)"))
    grid(a2, "both")
    r = big["result"]
    panel(a2, "b", tr(f"10v10: {r['opp_shot']} shot down, win after {r['t_end_s']:.0f} s",
                      f"10대10: 격추 {r['opp_shot']}대, {r['t_end_s']:.0f}초 만에 승리"))
    hs = [Line2D([], [], color=BLUE3[0], lw=1.2, label=tr("own aircraft (blue)", "우리 기체 (파랑)")),
          Line2D([], [], color=RED3[0], lw=1.2, label=tr("opponents (red)", "상대 기체 (빨강)")),
          Line2D([], [], color=C["ink"], marker="x", ls="none", ms=6, mew=1.3, label=tr("shot down", "격추")),
          Line2D([], [], color=C["ink"], marker="v", ls="none", ms=5.5, label=tr("limit exit (loss)", "한계 이탈 (손실)")),
          Line2D([], [], color=C["paper"], ls=(0, (4, 2)), lw=0.8, label=tr("altitude limits", "고도 한계")),
          Line2D([], [], color=C["blue"], marker="o", ls="none", ms=3, label=tr("start", "시작 위치"))]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, fontsize=FS["legend"])
    return fig


def fig_thesis_seed_ecdf(width, lang):
    tr = Tr(lang)
    runs = csv("t1_runs.csv").query("sim == 'jsbsim' and in_main28 == 1")
    paper = csv("paper_reported.csv").query("quantity == 'table1'")
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(width, 2.50))
    styles = [("MA-SPO", C["spo"], "-"), ("MA-PPO", C["ppo"], "--")]
    for ax, size, letter in zip(axes, SIZES, "abc"):
        for algo, color, linestyle in styles:
            wins = np.sort(runs.loc[(runs["size"] == size) & (runs.algo == algo), "win_pct"])
            ratios = np.arange(len(wins) + 1) / len(wins)
            ax.step(np.r_[30, wins, 100], np.r_[ratios, 1], where="post",
                    color=color, linestyle=linestyle, lw=1.25)
            target = paper.loc[(paper["size"] == size) & (paper.model == algo), "win_pct"].iloc[0]
            ax.plot(target, np.mean(wins <= target), marker="D", mfc="white", mec=color, ms=4)
        ax.set_xlim(35, 101)
        ax.set_xticks([40, 60, 80, 100])
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0, 0.25, 0.50, 0.75, 1])
        ax.set_xlabel(tr("Win rate (%)", "승률 (%)"))
        grid(ax, "y")
        panel(ax, letter, tr.size(size))
    axes[0].set_ylabel(tr("Cumulative fraction of seeds", "누적 시드 비율"))
    handles = [Line2D([], [], color=color, ls=ls, label=algo) for algo, color, ls in styles]
    handles.append(Line2D([], [], color=C["ink"], ls="none", marker="D", mfc="white",
                          ms=4, label=tr("Reported win rate", "대상 논문 승률")))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=FS["legend"])
    return fig


def fig_thesis_speed(width, lang):
    return fig_speed(width, lang, show_projection=True)


FIGS = {
    "update_style_welch": fig_update_style_welch,
    "replay_shield": fig_replay_shield,
    "replay_cases": fig_replay_cases,
    "thesis_seed_ecdf": fig_thesis_seed_ecdf,
    "thesis_speed": fig_thesis_speed,
}
