# -*- coding: utf-8 -*-
"""Method and reproduction figures: overview, sim2sim, seeds, curves, stage_curves, duel, fig4, options_size, optcond,
l2fix, speed. Every value comes from R/data (common_fig.csv / js)."""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common_fig import Tr, csv, fmt, js, sgn
from style import (C, FS, LIGHT, OFF, OPT, SIZE, SIZE_MK, SLATE, SLATE4, WDL, grid, is_narrow, mk_handle, panel,
                   paper_handle, paper_hline, patch_handle, text_on)

SIZES = (3, 5, 10)
PAPER = {"MA-SPO": (90, 87, 83), "MA-PPO": (88, 82, 80)}


# =============================================================================================== overview (diagram)
def _box(ax, x, y, w, h, text, fc="white", ec=None, ls="-", fs=7.5, bold=False, lw=0.6, color=None, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec or C["muted"],
                                lw=lw, ls=ls, zorder=2))
    tx = x + w / 2 if ha == "center" else x + 0.06
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            color=color or C["ink"], linespacing=1.15, zorder=3)


def _arrow(ax, x0, y0, x1, y1, color=None, lw=0.8, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, color=color or C["muted"],
                                 lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=1))


def _tint(hexc, a):
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(int(round(255 - (255 - v) * a)) for v in (r, g, b))


def fig_overview(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    H = 4.75 if narrow else 2.45
    fig = plt.figure(figsize=(W, H), layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    # ---------------- (a) hierarchy
    if narrow:
        ax0, ay0, aw, ah = 0.05, 2.45, W - 0.1, 2.25
    else:
        ax0, ay0, aw, ah = 0.05, 0.05, W * 0.44, H - 0.1
    ax.text(ax0, ay0 + ah, tr("(a) Hierarchical policy", "(a) 계층형 정책"), fontsize=FS["title"], fontweight="bold",
            va="top", ha="left")
    cw = aw - 0.1
    cx = ax0 + 0.05
    top = ay0 + ah - 0.27
    _box(ax, cx, top - 0.42, cw, 0.42,
         tr("Commander (one per airframe)\npicks a skill for each aircraft every 1.5 s",
            "지휘관 (기종마다 하나)\n1.5초마다 기체별로 스킬 선택"), fc=_tint(C["spo"], 0.12), ec=C["spo"], bold=False)
    sk = (tr("Attack", "공격"), tr("Engage", "추적"), tr("Defend", "회피"))
    sub = (tr("shoot down\nfrom behind", "뒤에서 격추"), tr("hold a\ngood position", "유리한\n자세 유지"),
           tr("open the\ndistance", "거리 벌리기"))
    gap = 0.07
    bw = (cw - 2 * gap) / 3
    sy = top - 0.42 - 0.22 - 0.52
    for i in range(3):
        x = cx + i * (bw + gap)
        _box(ax, x, sy, bw, 0.52, f"{sk[i]}\n{sub[i]}", fc="white", ec=C["muted"], fs=7.2)
        _arrow(ax, cx + cw / 2, top - 0.42, x + bw / 2, sy + 0.52)
    ly = sy - 0.2 - 0.36
    _box(ax, cx, ly, cw, 0.36, tr("Controls every 0.1 s: aileron, elevator,\nrudder, throttle, cannon",
                                  "0.1초마다 조종: 에일러론, 엘리베이터,\n러더, 스로틀, 기관포"), fc="#F3F4F6", ec=C["muted"], fs=7.2)
    for i in range(3):
        x = cx + i * (bw + gap) + bw / 2
        _arrow(ax, x, sy, x, ly + 0.36)
    ax.text(cx + cw / 2, ly - 0.06, tr("Opponents: scripted commanders over the same skills\n(training 40/40/20, Table I 70/20/10 % attack/engage/defend)",
                                       "상대: 같은 스킬을 정해진 확률로 고르는 스크립트 지휘관\n(학습 40/40/20, Table I 70/20/10 % 공격/추적/회피)"),
            ha="center", va="top", fontsize=6.8, color=C["muted"], linespacing=1.15)
    # ---------------- (b) two simulators
    if narrow:
        bx0, by0, bw_, bh = 0.05, 0.05, W - 0.1, 2.25
    else:
        bx0, by0, bw_, bh = W * 0.47, 0.05, W * 0.53 - 0.05, H - 0.1
        ax.plot([W * 0.455, W * 0.455], [0.12, H - 0.12], color=C["grid"], lw=0.8)
    ax.text(bx0, by0 + bh, tr("(b) Two simulators, one policy format", "(b) 두 시뮬레이터, 같은 정책 형식"),
            fontsize=FS["title"], fontweight="bold", va="top", ha="left")
    rowh = 0.66
    labw = 0.0
    xs0 = bx0 + labw
    boxw = (bw_ - labw - 0.06 - 2 * 0.17) / 3
    rows = ((C["jsbsim"], tr("JSBSim (C++, CPU) · public HHMARL code", "JSBSim (C++, CPU) · 공개 HHMARL 코드"),
             (tr("skill curriculum\nL1–L4", "스킬 커리큘럼\nL1–L4"), tr("commander\ntraining (check)", "지휘관 학습\n(확인용)"),
              tr("evaluation\nTable I, duels", "평가\nTable I, 결투")), by0 + bh - 0.32 - rowh - 0.12),
            (C["jax"], tr("JAX port (GPU) · this work", "JAX 이식 (GPU) · 이 연구"),
             (tr("skill curriculum\nsame rules, vectorized", "스킬 커리큘럼\n같은 규칙, 병렬"), tr("commander\ntraining (all runs)", "지휘관 학습\n(모든 실행)"),
              tr("evaluation\nTable I, duels", "평가\nTable I, 결투")), by0 + 0.2))
    for ri, (col, lab, texts, y) in enumerate(rows):
        ax.add_patch(Rectangle((bx0, y - 0.08), bw_, rowh + 0.32, fc=_tint(col, 0.07), ec="none", zorder=0))
        ax.add_patch(Rectangle((bx0 + 0.04, y + rowh + 0.11), 0.07, 0.07, fc=col, ec="none", zorder=2))
        ax.text(bx0 + 0.15, y + rowh + 0.145, lab, fontsize=7.2, va="center", ha="left", color=C["ink"], fontweight="bold")
        for k, t in enumerate(texts):
            x = xs0 + 0.02 + k * (boxw + 0.17)
            dashed = ri == 0 and k == 1
            _box(ax, x, y, boxw, rowh, t, fc="white", ec=col, ls=(0, (3, 2)) if dashed else "-", fs=6.9)
            if k < 2:
                _arrow(ax, x + boxw + 0.02, y + rowh / 2, x + boxw + 0.15, y + rowh / 2, color=C["muted"])
    # cross arrow: JAX commander -> JSBSim evaluation
    yj = rows[1][3] + rowh
    yb = rows[0][3]
    xa = xs0 + 0.02 + 1 * (boxw + 0.17) + boxw * 0.75
    xb = xs0 + 0.02 + 2 * (boxw + 0.17) + boxw * 0.25
    xb = xs0 + 0.02 + 2 * (boxw + 0.17) + boxw * (0.12 if narrow else 0.25)
    _arrow(ax, xa, yj + 0.02, xb, yb - 0.02, color=C["ink"], lw=1.0)
    ax.text(xb + 0.06, (yj + yb) / 2 - 0.01, tr("same weights,\nre-evaluated", "같은 가중치를\n다시 평가"), fontsize=6.6,
            ha="left", va="center", color=C["ink"], linespacing=1.1)
    return fig


# =============================================================================================== sim2sim
def fig_sim2sim(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    if narrow:
        fig = plt.figure(figsize=(W, 3.9))
        gs = fig.add_gridspec(2, 2, height_ratios=(1, 1.05))
        axa = fig.add_subplot(gs[0, :])
        axb = fig.add_subplot(gs[1, 0])
        axc = fig.add_subplot(gs[1, 1])
    else:
        fig, (axa, axb, axc) = plt.subplots(1, 3, figsize=(W, 2.35), gridspec_kw={"width_ratios": (1.3, 1, 1)})
    d = csv("s2s_divergence.csv")
    for series, col, ls, lab in (("JSBSim vs JSBSim (+1e-9 ft/s)", C["jsbsim"], (0, (3, 1.5)), tr(r"JSBSim vs JSBSim + $10^{-9}$ ft/s", r"JSBSim 대 JSBSim + $10^{-9}$ ft/s")),
                                 ("JAX vs JSBSim", C["jax"], "-", tr("JAX vs JSBSim", "JAX 대 JSBSim"))):
        s = d[d.series == series]
        logs = []
        for (af, run), g in s.groupby(["airframe", "run"]):
            axa.plot(g.t_s, g.sep_running_max_ft, color=col, lw=0.45, alpha=0.35, ls=ls)
            logs.append(np.log10(g.sep_running_max_ft.values))
        med = 10 ** np.median(np.vstack(logs), axis=0)
        axa.plot(g.t_s.values, med, color=col, lw=1.6, ls=ls, label=lab)
    axa.set_yscale("log")
    axa.set_ylim(1e-12, 1e5)
    axa.set_yticks([1e-12, 1e-8, 1e-4, 1, 1e4])
    axa.set_xlim(0, 60)
    axa.set_xlabel(tr("time (s)", "시간 (초)"))
    axa.set_ylabel(tr("largest 3-D separation (ft)", "누적 최대 위치 차 (ft)"))
    n_runs = d.groupby(["airframe", "run"]).ngroups
    panel(axa, "a", tr(f"divergence, {n_runs} flights", f"궤적 발산, 비행 {n_runs}회"))
    grid(axa, "y")
    axa.legend(loc="upper left", fontsize=FS["small"])
    # (b) the same commanders in both simulators
    sp = csv("s2s_pairs.csv")
    sm = csv("s2s_summary.csv").set_index("subset").loc["commanders"]
    for n in SIZES:
        s = sp[sp["size"] == f"{n}v{n}"]
        axb.scatter(s.jax_win_pct, s.jsbsim_win_pct, s=7 if narrow else 9, marker=SIZE_MK[n], color=SIZE[n],
                    edgecolors="white", linewidths=0.3, zorder=3, label=tr.size(n))
    lo = 5 * math.floor(min(sp.jax_win_pct.min(), sp.jsbsim_win_pct.min()) / 5) - 2
    axb.plot([0, 100], [0, 100], color=C["muted"], lw=0.6, zorder=2)
    axb.set_xlim(lo, 101)
    axb.set_ylim(lo, 101)
    axb.set_aspect("equal", adjustable="box")
    axb.set_xlabel(tr("win rate in JAX (%)", "JAX 승률 (%)"))
    axb.set_ylabel(tr("win rate in JSBSim (%)", "JSBSim 승률 (%)"))
    panel(axb, "b", tr(f"{int(sm.pairs)} pairs", f"{int(sm.pairs)}쌍"))
    axb.text(100, lo + 2, "JSBSim − JAX:\n" + f"{fmt(sm.mean_diff_pp, 2)} pp\n"
             + f"95% CI [{fmt(sm.ci95_lo, 2)},\n{sgn(sm.ci95_hi, 2)}]", fontsize=FS["small"] - (0.5 if narrow else 0),
             va="bottom", ha="right", linespacing=1.1)
    axb.legend(loc="upper left", fontsize=FS["small"], handletextpad=0.1, markerscale=1.2)
    grid(axb, "both")
    # (c) standardized differences
    z = sp.z_agresti_caffo.values
    axc.hist(z, bins=np.arange(-4, 4.01, 0.5), density=True, color=SLATE[0], edgecolor="white", lw=0.5, zorder=2,
             label=tr(f"observed (n = {len(z)})", f"관측 (n = {len(z)})"))
    xx = np.linspace(-4, 4, 200)
    axc.plot(xx, np.exp(-xx ** 2 / 2) / math.sqrt(2 * math.pi), color=C["ink"], lw=1.0, zorder=3, label="N(0, 1)")
    axc.set_xlim(-4, 4)
    axc.set_ylim(0, 0.62)
    if narrow:
        axc.set_xlabel("z (JSBSim − JAX)")
        panel(axc, "c", tr("z-scores", "표준화 차이"))
        axc.text(1.25, 0.3, "N(0, 1)", fontsize=FS["small"] - 0.5, ha="left", va="bottom")
        axc.text(-3.85, 0.6, f"χ² = {sm.chi2:.1f}\ndf = {int(sm.chi2_df)}\np = {sm.chi2_p:.2f}", fontsize=FS["small"] - 0.5,
                 va="top", linespacing=1.1)
    else:
        axc.set_xlabel(tr("z = (JSBSim − JAX) / s.e.", "z = (JSBSim − JAX) / 표준오차"))
        panel(axc, "c", tr("standardized differences", "표준화 차이"))
        axc.text(-3.85, 0.6, f"χ² = {sm.chi2:.1f}\ndf = {int(sm.chi2_df)}\np = {sm.chi2_p:.2f}", fontsize=FS["small"], va="top",
                 linespacing=1.15)
        axc.legend(loc="upper right", fontsize=FS["small"])
    axc.set_ylabel(tr("density", "밀도"))
    grid(axc, "y")
    return fig


# =============================================================================================== seeds
def fig_seeds(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    t1 = csv("t1_runs.csv")
    fs = csv("t1_family_summary.csv")
    if narrow:
        fig, axes = plt.subplots(2, 1, figsize=(W, 4.3), sharex=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    algs = (("MA-SPO", ("HH", "RL"), C["spo"], -0.2, "SPO_ALL28"), ("MA-PPO", ("PPO", "PPO_RL"), C["ppo"], 0.2, "PPO_ALL28"))
    rng = np.random.default_rng(3)
    for ai, (a_, sim) in enumerate(zip(axes, ("jax", "jsbsim"))):
        for k, n in enumerate(SIZES):
            for alg, (fa, fb), col, dx, grp in algs:
                pa = t1[(t1.family == fa) & (t1.sim == sim) & (t1["size"] == n)].win_pct.values
                pb = t1[(t1.family == fb) & (t1.sim == sim) & (t1["size"] == n)].win_pct.values
                ja = rng.uniform(-0.035, 0.035, len(pa))
                jb = rng.uniform(-0.035, 0.035, len(pb))
                a_.scatter(k + dx - 0.07 + ja, pa, s=12, facecolors="white", edgecolors=col, linewidths=0.8, marker="o", zorder=3)
                a_.scatter(k + dx + 0.07 + jb, pb, s=9, color=col, marker="s", linewidths=0, alpha=0.8, zorder=3)
                m = fs[(fs.group == grp) & (fs.sim == sim) & (fs["size"] == n)].win_mean.iloc[0]
                a_.plot([k + dx - 0.16, k + dx + 0.16], [m, m], color=col, lw=2.0, solid_capstyle="butt", zorder=4)
                a_.text(k + dx + (0.19 if dx > 0 else -0.19), m, f"{m:.0f}", fontsize=FS["small"], va="center",
                        ha="left" if dx > 0 else "right", color=C["ink"])
                paper_hline(a_, PAPER[alg][k], k + dx - 0.17, k + dx + 0.17, lw=1.0)
        a_.set_xticks([0, 1, 2])
        a_.set_xticklabels([tr.size(n) for n in SIZES])
        a_.set_xlim(-0.62, 2.62)
        a_.set_ylim(35, 101)
        nb = "1000" if sim == "jax" else "300/200/100"
        panel(a_, "ab"[ai], tr(f"{'JAX' if sim == 'jax' else 'JSBSim'}, {nb} battles", f"{'JAX' if sim == 'jax' else 'JSBSim'}, {nb}판"))
        grid(a_, "y")
        if narrow or ai == 0:
            a_.set_ylabel(tr("Table I win rate (%)", "Table I 승률 (%)"))
    u_pub = tr("public-code" if narrow else "public-code update", "공개 코드식")
    u_rl = tr("RLlib-style" if narrow else "RLlib-style update", "RLlib식")
    hs = [mk_handle(f"MA-SPO, {u_pub} (8)", C["spo"], "o", filled=False),
          mk_handle(f"MA-SPO, {u_rl} (20)", C["spo"], "s"),
          mk_handle(f"MA-PPO, {u_pub} (8)", C["ppo"], "o", filled=False),
          mk_handle(f"MA-PPO, {u_rl} (20)", C["ppo"], "s"),
          Line2D([], [], color=C["ink"], lw=2.0, label=tr("mean of 28 seeds", "시드 28개 평균")),
          paper_handle(tr("paper", "논문"))]
    fig.legend(handles=hs, loc="outside lower center", ncol=2 if narrow else 3, fontsize=FS["legend"])
    return fig


# =============================================================================================== commander training curves
def fig_curves(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    s = csv("curve_commander_training_summary.csv")
    if narrow:
        fig, axes = plt.subplots(2, 1, figsize=(W, 3.9), sharex=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(W, 2.35))
    spec = (("MA-SPO", C["spo"], "-", tr("MA-SPO (28 seeds)", "MA-SPO (시드 28개)")),
            ("MA-PPO", C["ppo"], (0, (4, 1.5)), tr("MA-PPO (28 seeds)", "MA-PPO (시드 28개)")),
            ("FC-SPO", C["fc"], (0, (1, 1.2)), tr("FC-SPO, flat (1 seed; low-level steps)", "FC-SPO, 평면 (시드 1개; 저수준 스텝)")))
    for j, (col_m, lo, hi, ylab) in enumerate((("reward_mean", "reward_q25", "reward_q75", tr("mean episode reward per aircraft", "기체당 평균 에피소드 보상")),
                                              ("net_kills_mean", "net_kills_q25", "net_kills_q75", tr("kills − losses per battle", "판당 격추 − 손실")))):
        a_ = axes[j]
        for algo, col, ls, lab in spec:
            d = s[s.algo == algo]
            a_.plot(d.step_M, d[col_m], color=col, lw=1.4, ls=ls, label=lab, zorder=3)
            if algo != "FC-SPO":
                a_.fill_between(d.step_M, d[lo], d[hi], color=col, alpha=0.13, lw=0, zorder=2)
        a_.axhline(0, color=C["muted"], lw=0.5, zorder=1)
        a_.set_xlim(0, 30)
        a_.set_ylabel(ylab)
        grid(a_, "y")
        panel(a_, "ab"[j], tr("metric of the paper's Fig. 5", "논문 Fig. 5와 같은 지표") if j == 0 else tr("kills minus losses", "격추 − 손실"))
        if not narrow or j == 1:
            a_.set_xlabel(tr("training samples (M commander steps)", "학습 샘플 (백만 지휘 스텝)"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=1 if narrow else 3, fontsize=FS["legend"])
    return fig


# =============================================================================================== stage curves
def fig_stage_curves(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    st_ = csv("seed_stage_curves.csv")
    if narrow:
        fig, axes = plt.subplots(2, 1, figsize=(W, 4.1), sharex=True, sharey=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True)
    groups = ((axes[0], (("HH", C["spo"], "o", "-", tr("MA-SPO public-code (7)", "MA-SPO 공개 코드식 (7)")),
                         ("RL", C["spo"], "s", (0, (3, 1.5)), tr("MA-SPO RLlib-style (20)", "MA-SPO RLlib식 (20)")),
                         ("D1b", C["d1b"], "D", "-", tr("D1b (3)", "D1b (3)")))),
              (axes[1], (("PPO", C["ppo"], "o", "-", tr("MA-PPO public-code (8)", "MA-PPO 공개 코드식 (8)")),
                         ("PPO_RL", C["ppo"], "s", (0, (3, 1.5)), tr("MA-PPO RLlib-style (20)", "MA-PPO RLlib식 (20)")))))
    for pi, (a_, fams) in enumerate(groups):
        hs = []
        for fam, col, mk, ls, lab in fams:
            d = st_[st_.family == fam]
            for tag, g in d.groupby("tag"):
                g = g.sort_values("step_M")
                a_.plot(g.step_M, g.win_pct, color=col, lw=0.5, alpha=0.35, ls=ls, zorder=2)
            m = d.groupby("step_M").win_pct.mean()
            a_.plot(m.index, m.values, color=col, lw=1.6, ls=ls, marker=mk, ms=3.6, mfc="white" if mk == "o" else col,
                    mec=col, mew=0.9, zorder=4)
            hs.append(mk_handle(lab, col, mk, filled=mk != "o", ls=ls, lw=1.6))
        paper_hline(a_, 90)
        hs.append(paper_handle(tr("paper, MA-SPO 3v3", "논문 MA-SPO 3대3") if pi == 0 else tr("paper, MA-PPO 3v3 (88)", "논문 MA-PPO 3대3 (88)")))
        if pi == 1:
            hs[-1].set_ydata([88, 88])
            a_.lines[-1].remove()
            paper_hline(a_, 88)
        a_.set_ylim(35, 100)
        a_.set_xticks([5, 10, 15, 20, 25, 30])
        grid(a_, "y")
        a_.legend(handles=hs, loc="lower right", fontsize=FS["small"])
        panel(a_, "ab"[pi], tr("MA-SPO and D1b", "MA-SPO와 D1b") if pi == 0 else tr("MA-PPO", "MA-PPO"))
        if not narrow or pi == 1:
            a_.set_xlabel(tr("commander training steps (M)", "지휘관 학습 스텝 (백만)"))
        if narrow or pi == 0:
            a_.set_ylabel(tr("Table I 3v3 win (%, JAX)", "Table I 3대3 승률 (%, JAX)"))
    return fig


# =============================================================================================== duel
def fig_duel(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    du = csv("duel_variants.csv")
    labs = {"paper": tr("paper (reported)", "논문 (보고값)"), "jsbsim_hhmarl": tr("JSBSim, HHMARL duel script", "JSBSim, HHMARL 결투"),
            "base_h1000": tr("JAX: base (rules on L4 only)", "JAX: 기본 (L4만 추락 규칙)"),
            "sym_h1000": tr("JAX: crash rules on both", "JAX: 양쪽 추락 규칙"),
            "swap_h1000": tr("JAX: sides swapped", "JAX: 진영 교체"), "swapsym_h1000": tr("JAX: swapped, rules on both", "JAX: 교체 + 양쪽 규칙"),
            "base_h10000": tr("JAX: base, 10× horizon", "JAX: 기본, 지평 10배"), "sym_h10000": tr("JAX: both, 10× horizon", "JAX: 양쪽, 지평 10배")}
    order = list(labs)
    if narrow:
        fig, axes = plt.subplots(2, 1, figsize=(W, 4.2))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True)
    for pi, af in enumerate(("F-16", "A-4")):
        a_ = axes[pi]
        d = du[du.airframe == af].set_index("variant")
        for j, v in enumerate(order):
            r = d.loc[v]
            vals = (r.win_incl_mutual_pct, r.draw_pct, r.loss_pct)
            left = 0.0
            for o, (val, col) in enumerate(zip(vals, WDL)):
                a_.barh(j, val, left=left, height=0.68, color=col, edgecolor="white", lw=0.8,
                        hatch="////" if v == "paper" else None, zorder=2)
                if val >= 9:
                    a_.text(left + val / 2, j, f"{val:.0f}", ha="center", va="center", fontsize=FS["small"],
                            color=text_on(col), zorder=4,
                            bbox=dict(boxstyle="square,pad=0.1", fc=col, ec="none") if v == "paper" else None)
                left += val
        a_.axhline(0.5, color=C["muted"], lw=0.5)
        a_.set_yticks(range(len(order)))
        if narrow or pi == 0:
            a_.set_yticklabels([labs[v] for v in order], fontsize=FS["tick"])
        a_.set_ylim(len(order) - 0.5, -0.5)
        a_.set_xlim(0, 100)
        a_.set_xticks([0, 25, 50, 75, 100])
        a_.set_xlabel(tr("outcome for the L4 skill (%)", "L4 스킬 기준 결과 (%)"))
        panel(a_, "ab"[pi], tr(f"{af} attack skill, L4 vs L3", f"{af} 공격 스킬, L4 대 L3"))
        a_.tick_params(axis="y", length=0)
    hs = [patch_handle(tr("win (incl. mutual kills)", "승 (동시 격추 포함)"), WDL[0]), patch_handle(tr("draw", "무"), WDL[1]),
          patch_handle(tr("loss", "패"), WDL[2])]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, fontsize=FS["legend"])
    return fig


# =============================================================================================== Fig. 4 analogue
def fig_fig4(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    d = csv("curve_skill_l1.csv")
    fig, axs = plt.subplots(3, 2, figsize=(W, 3.9 if narrow else 3.6), sharex=True)
    for i, (sk, lab) in enumerate((("engage", tr("engage", "추적")), ("attack", tr("attack", "공격")), ("defend", tr("defend", "회피")))):
        for j, af in enumerate(("F-16", "A-4")):
            a_ = axs[i][j]
            for algo, col, ls in (("SPO", C["spo"], "-"), ("PPO", C["ppo"], (0, (4, 1.5)))):
                g = d[(d.skill == sk) & (d.airframe == af) & (d.algo == algo)]
                if not g.empty:
                    a_.plot(g.step_M, g.mean_ep_reward, color=col, lw=1.2, ls=ls)
            a_.set_xlim(0, 30)
            a_.set_title(f"{af} · {lab}", fontsize=FS["small"] + 0.5, fontweight="bold", loc="left")
            grid(a_, "y")
            if i == 2:
                a_.set_xlabel(tr("training samples (M low-level steps)", "학습 샘플 (백만 저수준 스텝)") if not narrow else tr("samples (M)", "샘플 (백만)"))
            if j == 0:
                a_.set_ylabel(tr("mean reward", "평균 보상"))
    hs = [Line2D([], [], color=C["spo"], lw=1.2, label="SPO"), Line2D([], [], color=C["ppo"], lw=1.2, ls=(0, (4, 1.5)), label="PPO")]
    fig.legend(handles=hs, loc="outside upper center", ncol=2, fontsize=FS["legend"])
    return fig


# =============================================================================================== option shares by size
def fig_options_size(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    ob = csv("option_by_size.csv")
    groups = [("paper", "MA-SPO", tr("paper\nMA-SPO", "논문\nMA-SPO")),
              ("HH", "MA-SPO", tr("ours, MA-SPO\npublic-code (8)", "우리 MA-SPO\n공개 코드식 (8)")),
              ("RL", "MA-SPO", tr("ours, MA-SPO\nRLlib-style (20)", "우리 MA-SPO\nRLlib식 (20)")),
              ("paper", "MA-PPO", tr("paper\nMA-PPO", "논문\nMA-PPO")),
              ("PPO", "MA-PPO", tr("ours, MA-PPO\npublic-code (8)", "우리 MA-PPO\n공개 코드식 (8)")),
              ("PPO_RL", "MA-PPO", tr("ours, MA-PPO\nRLlib-style (20)", "우리 MA-PPO\nRLlib식 (20)"))]

    def rowvals(fam, algo, n):
        if fam == "paper":
            r = ob[(ob.source_kind == "paper") & (ob.algo == algo) & (ob["size"] == n)]
        else:
            r = ob[(ob.source_kind == "ours") & (ob.family == fam) & (ob["size"] == n)]
        r = r.iloc[0]
        return (r.attack_pct, r.engage_pct, r.defend_pct)

    def draw(a_, gs):
        x, xt, xl = 0.0, [], []
        for fam, algo, lab in gs:
            for n in SIZES:
                v = rowvals(fam, algo, n)
                b = 0.0
                for o in range(3):
                    a_.bar(x, v[o], bottom=b, width=0.78, color=OPT[o], edgecolor="white", lw=0.8,
                           hatch="////" if fam == "paper" else None, zorder=2)
                    if v[o] >= 10:
                        a_.text(x, b + v[o] / 2, f"{v[o]:.0f}", ha="center", va="center", fontsize=6.6, color=text_on(OPT[o]), zorder=4,
                                bbox=dict(boxstyle="square,pad=0.08", fc=OPT[o], ec="none") if fam == "paper" else None)
                    b += v[o]
                xt.append(x)
                xl.append(tr.size(n))
                x += 1
            a_.text(x - 2, 103, lab, ha="center", va="bottom", fontsize=6.9, linespacing=1.05)
            x += 0.6
        a_.set_xticks(xt)
        a_.set_xticklabels(xl, fontsize=6.6)
        a_.set_xlim(-0.7, x - 0.3)
        a_.set_ylim(0, 128)
        a_.set_yticks([0, 25, 50, 75, 100])
        a_.spines["left"].set_bounds(0, 100)
        a_.set_ylabel(tr("option share (%)", "옵션 선택 비율 (%)"))
        a_.tick_params(axis="x", length=0)

    if narrow:
        fig, axes = plt.subplots(2, 1, figsize=(W, 4.0))
        draw(axes[0], groups[:3])
        draw(axes[1], groups[3:])
    else:
        fig, ax = plt.subplots(figsize=(W, 2.35))
        draw(ax, groups)
    hs = [patch_handle(tr("attack", "공격"), OPT[0]), patch_handle(tr("engage", "추적"), OPT[1]), patch_handle(tr("defend", "회피"), OPT[2]),
          patch_handle(tr("hatched: paper's Table I", "빗금: 논문 Table I"), "white", hatch="////")]
    hs[-1].set_edgecolor(C["muted"])
    hs[-1].set_linewidth(0.5)
    fig.legend(handles=hs, loc="outside lower center", ncol=4 if not narrow else 2, fontsize=FS["legend"])
    return fig


# =============================================================================================== option choice by situation
def fig_optcond(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    og = csv("optcond_groups.csv")
    feats = (("dist_km", tr("distance to nearest\nopponent (km)", "가장 가까운 적까지\n거리 (km)")),
             ("ata_deg", tr("own ATA to it (°)", "내 기수-적 방향 각 ATA (°)")),
             ("threat_deg", tr("its ATA to us (°; 0 = aims at us)", "적 기수-나 방향 각 (°; 0 = 나를 겨눔)")),
             ("alt_km", tr("own altitude (km)", "고도 (km)")))
    grps = (("MA-SPO public-code", C["spo"], "o", "-", tr("MA-SPO public-code (5)", "MA-SPO 공개 코드식 (5)")),
            ("MA-SPO RLlib-style", C["spo"], "s", (0, (3, 1.5)), tr("MA-SPO RLlib-style (5)", "MA-SPO RLlib식 (5)")),
            ("D1b", C["d1b"], "D", "-", tr("D1b (3)", "D1b (3)")))
    if narrow:
        fig, axs = plt.subplots(2, 2, figsize=(W, 3.7), sharey=True)
        axs = axs.ravel()
    else:
        fig, axs = plt.subplots(1, 4, figsize=(W, 2.2), sharey=True)
    for fi, (fk, fl) in enumerate(feats):
        a_ = axs[fi]
        for g, col, mk, ls, lab in grps:
            d = og[(og.group == g) & (og.feature == fk)].reset_index(drop=True)
            a_.plot(range(len(d)), d.attack_pct, color=col, lw=1.2, ls=ls, marker=mk, ms=3.4,
                    mfc="white" if mk == "s" else col, mec=col, mew=0.8, zorder=3)
        lbl = []
        for i, r in d.iterrows():
            lo_, hi_ = r.bin_lo, r.bin_hi
            if fk == "dist_km" and hi_ >= 100:
                lbl.append(f">{lo_:g}")
            elif fk in ("ata_deg", "threat_deg") and hi_ >= 181:
                lbl.append(f">{lo_:g}")
            else:
                lbl.append(f"{lo_:g}–{min(hi_, 180):g}")
        a_.set_xticks(range(len(lbl)))
        a_.set_xticklabels(lbl, rotation=45, ha="right", rotation_mode="anchor", fontsize=6.6)
        a_.set_xlabel(fl, fontsize=FS["small"], linespacing=1.1)
        a_.set_ylim(15, 80)
        grid(a_, "y")
        panel(a_, "abcd"[fi])
        if fi % (2 if narrow else 4) == 0:
            a_.set_ylabel(tr("attack share (%)", "공격 선택 비율 (%)"))
    hs = [mk_handle(lab, col, mk, filled=mk != "s", ls=ls) for _, col, mk, ls, lab in grps]
    fig.legend(handles=hs, loc="outside lower center", ncol=3 if not narrow else 1, fontsize=FS["legend"])
    return fig


# =============================================================================================== L2 collapse fixes
def fig_l2fix(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    d = csv("l2fix_curves.csv")
    var = (("runs_v4_collapsed", tr("no bounds, schedules restart", "제한 없음, 일정 재시작"), (0, (1, 1.2))),
           ("runs_v4_tc_L2_collapsed", tr("fix 1: tanh mean, log σ ≤ 0", "수정 1: tanh 평균, log σ ≤ 0"), (0, (5, 1.5, 1, 1.5))),
           ("runs_v4_cont_L2L4", tr("fix 1+2: lr and entropy continue", "수정 1+2: 학습률·엔트로피 이어감"), (0, (4, 1.5))),
           ("runs_v4", tr("fix 1+2+3: entropy restarts (final)", "수정 1+2+3: 엔트로피 재시작 (최종)"), "-"))
    pans = (("cannon_L2_f16", "agent_crashed_smooth7", tr("F-16 attack, L2: crashes", "F-16 공격 L2: 추락")),
            ("cannon_L2_f16", "opp_killed_smooth7", tr("F-16 attack, L2: kills", "F-16 공격 L2: 격추")),
            ("escape_L2_f16", "agent_crashed_smooth7", tr("F-16 defend, L2: crashes", "F-16 회피 L2: 추락")))
    if narrow:
        fig, axs = plt.subplots(3, 1, figsize=(W, 4.6), sharex=True, sharey=True)
    else:
        fig, axs = plt.subplots(1, 3, figsize=(W, 2.25), sharey=True)
    for pi, (task, key, ttl) in enumerate(pans):
        a_ = axs[pi]
        for vi, (v, lab, ls) in enumerate(var):
            g = d[(d.variant == v) & (d.task == task)]
            if g.empty:
                continue
            a_.plot(g.step_M, 100 * g[key], color=SLATE4[vi], lw=1.15 if vi < 3 else 1.5, ls=ls, label=lab, zorder=2 + vi)
        a_.set_ylim(0, 100)
        grid(a_, "y")
        panel(a_, "abc"[pi], ttl)
        if not narrow or pi == 2:
            a_.set_xlabel(tr("L2 training steps (M)", "L2 학습 스텝 (백만)"))
        if narrow or pi == 0:
            a_.set_ylabel(tr("rate per episode (%)", "에피소드당 비율 (%)"))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=1 if narrow else 2, fontsize=FS["legend"])
    return fig


# =============================================================================================== speed
def fig_speed(W, lang, *, show_projection=False):
    tr = Tr(lang)
    narrow = is_narrow(W)
    sj = csv("speed_skill_jobs.csv")
    st_ = csv("speed_table.csv")
    if narrow:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 3.9), gridspec_kw={"height_ratios": (1.25, 1)})
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": (1, 1.35)})
    both = sj.dropna(subset=["cpu_steps_per_s", "jax_median_steps_per_s"])
    rng = np.random.default_rng(0)
    for i, (col_, c, lab) in enumerate((("cpu_steps_per_s", C["jsbsim"], tr("JSBSim, CPU\n(public code)", "JSBSim, CPU\n(공개 코드)")),
                                        ("jax_median_steps_per_s", C["jax"], tr("JAX, one\nGPU slice", "JAX,\nGPU 조각 1개")))):
        v = both[col_].values
        a1.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=12, color=c, edgecolors="white", linewidths=0.4, zorder=3)
        med = float(np.median(v))
        a1.plot([i - 0.24, i + 0.24], [med, med], color=C["ink"], lw=1.4, zorder=4)
        a1.text(i + 0.28, med, tr(f"median\n{med:,.0f}", f"중앙값\n{med:,.0f}"), va="center", fontsize=FS["small"], linespacing=1.1)
    a1.set_xticks([0, 1])
    a1.set_xticklabels([tr("JSBSim, CPU\n(public code)", "JSBSim, CPU\n(공개 코드)"), tr("JAX, one\nGPU slice", "JAX,\nGPU 조각 1개")])
    a1.set_xlim(-0.5, 1.85)
    a1.set_yscale("log")
    a1.set_ylim(100, 10000)
    a1.set_ylabel(tr("skill training steps/s per job", "작업당 스킬 학습 스텝/초"))
    grid(a1, "y")
    panel(a1, "a", tr(f"same {len(both)} skill jobs (L1–L3)", f"같은 스킬 작업 {len(both)}개 (L1–L3)"))
    # (b) throughput-derived commander time and Table I evaluation time
    cmd_cpu = [float(x) for x in st_[st_.task.str.startswith("commander training, 30M") & st_.platform.str.startswith("JSBSim")].value.iloc[0].split("-")]
    cmd_jax = float(st_[st_.task.str.startswith("commander training, 30M") & st_.platform.str.startswith("JAX")].value.iloc[0])
    ev = st_[st_.task.str.startswith("one Table I evaluation")]
    ev_cpu = float(ev[ev.platform.str.startswith("JSBSim")].value.iloc[0])
    ev_jax_min = float(ev[ev.platform.str.startswith("JAX")].value.iloc[0])
    commander_label = (tr("commander, 30M steps\n(throughput projection)", "지휘관 30M 스텝\n(처리량에서 환산)")
                       if show_projection else tr("commander, 30M steps", "지휘관 30M 스텝"))
    gpu_hours = f"{cmd_jax:.1f} h" if show_projection else f"{cmd_jax:.0f} h"
    rows = [(commander_label, (cmd_cpu[0] + cmd_cpu[1]) / 2, cmd_jax,
             f"{cmd_cpu[0]:.0f}–{cmd_cpu[1]:.0f} h", gpu_hours),
            (tr("Table I 3v3, 1000 battles", "Table I 3대3, 1000판"), ev_cpu, ev_jax_min / 60, f"{ev_cpu:.1f} h", tr(f"{ev_jax_min:.1f} min", f"{ev_jax_min:.1f}분"))]
    for j, (lab, vc, vj, tc, tj) in enumerate(rows):
        y = j * 1.0
        a2.barh(y - 0.17, vc, height=0.3, color=C["jsbsim"], zorder=2)
        a2.barh(y + 0.17, vj, height=0.3, color=C["jax"], zorder=2)
        if j == 0:
            a2.errorbar(vc, y - 0.17, xerr=[[vc - cmd_cpu[0]], [cmd_cpu[1] - vc]], color=C["ink"], lw=0.7, capsize=1.5, zorder=3)
        a2.text(vc * 1.25, y - 0.17, tc, va="center", fontsize=FS["small"])
        a2.text(vj * 1.25, y + 0.17, tj, va="center", fontsize=FS["small"])
    a2.set_yticks([0, 1])
    a2.set_yticklabels([r[0] for r in rows])
    a2.set_ylim(1.55, -0.55)
    a2.set_xscale("log")
    a2.set_xlim(0.03, 1500)
    a2.set_xlabel(tr("wall-clock time (h, log scale)", "벽시계 시간 (시간, 로그)"))
    a2.tick_params(axis="y", length=0)
    grid(a2, "x")
    panel(a2, "b", tr("time per job", "작업당 시간"))
    a2.legend(handles=[patch_handle(tr("JSBSim, 32 CPU cores (eval.: 8)", "JSBSim, CPU 32코어 (평가: 8)"), C["jsbsim"]),
                       patch_handle(tr("JAX, one A100 MIG slice", "JAX, A100 MIG 조각 1개"), C["jax"])],
              loc="lower right", fontsize=FS["small"])
    return fig


def fig_seed_cdf(W, lang):
    tr = Tr(lang)
    runs = csv("t1_runs.csv")
    runs = runs[(runs.sim == "jsbsim") & (runs.algo == "MA-SPO") & (runs.in_main28 == 1)]
    reported = csv("paper_reported.csv")
    reported = reported[(reported.quantity == "table1") & (reported.model == "MA-SPO")]
    rows, cols = (3, 1) if is_narrow(W) else (1, 3)
    fig, axes = plt.subplots(rows, cols, figsize=(W, 5.3 if rows == 3 else 2.15), sharex=True, sharey=True, layout="none")
    fig.subplots_adjust(left=0.14 if rows == 3 else 0.09, right=0.97, bottom=0.18 if rows == 3 else 0.36, top=0.87, hspace=0.46, wspace=0.21)
    for ax, size in zip(axes, SIZES):
        observed = runs[runs["size"] == size]
        reference = reported.loc[reported["size"] == size, "win_pct"].item()
        for values, color, style, label in (
            (observed.loc[observed.family == "RL", "win_pct"], C["spo"], "-", tr("RLlib-style", "RLlib식")),
            (observed.win_pct, C["muted"], ":", tr("Pooled", "통합")),
        ):
            x = np.r_[55, np.sort(values), 100]
            y = np.r_[0, 100 * np.arange(1, len(values) + 1) / len(values), 100]
            ax.step(x, y, where="post", color=color, ls=style, lw=1.3, label=label)
        ax.axvline(reference, color=C["ink"], lw=0.9, ls="--", label=tr("Reported", "논문"))
        ax.set_title(tr.size(size))
        ax.set_xlim(55, 100)
        ax.set_ylim(0, 102)
        ax.set_xticks([60, 80, 100])
        ax.set_yticks([0, 50, 100])
        grid(ax, "y")
    axes[0].set_ylabel(tr("Cumulative seeds (%)", "누적 시드 (%)"))
    fig.supxlabel(tr("JSBSim win rate (%)", "JSBSim 승률 (%)"), fontsize=FS["label"], y=0.09 if rows == 3 else 0.16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=FS["legend"])
    return fig


FIGS = {"overview": fig_overview, "sim2sim": fig_sim2sim, "seeds": fig_seeds, "seed_cdf": fig_seed_cdf, "curves": fig_curves,
        "stage_curves": fig_stage_curves, "duel": fig_duel, "fig4": fig_fig4, "options_size": fig_options_size,
        "optcond": fig_optcond, "l2fix": fig_l2fix, "speed": fig_speed}
