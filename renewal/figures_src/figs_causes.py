# -*- coding: utf-8 -*-
"""Causes of differences, specification gaming and further analyses: ammo, crash, crash_vs_win, teamsize,
update_style, finetune, d1b_decomp, crossplay, xpcorr, fresh."""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from common_fig import Tr, csv, fmt, js, sgn
from style import (C, FS, LIGHT, OFF, SIZE, SIZE_MK, SLATE, WDL, grid, is_narrow, mk_handle, panel, paper_handle,
                   paper_hline, paper_vline, patch_handle, text_on)

SIZES = (3, 5, 10)
PAPER_SPO = {3: 90, 5: 87, 10: 83}


def place_labels(ax, xs, ys, texts, fontsize=6.8, avoid_pts=True, pad_pt=2.5):
    """greedy label placement: for each point try offsets until the label box overlaps no earlier label, no marker
    and stays inside the axes; falls back to a leader line further out"""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    P = ax.transData.transform(np.c_[xs, ys])
    abox = ax.get_window_extent(r)
    px = fig.dpi / 72.0
    mk = [matplotlib_bbox(x - 3 * px, y - 3 * px, 6 * px, 6 * px) for x, y in P]
    taken = []
    cands = [(dx, dy) for rr in (1.0, 1.9, 2.8) for dx, dy in
             ((4, 3), (4, -3), (-4, 3), (-4, -3), (5, 0), (-5, 0), (0, 5), (0, -6))
             for dx, dy in [(dx * rr, dy * rr)]]
    for i, (x, y, t) in enumerate(zip(xs, ys, texts)):
        best = None
        for dx, dy in cands:
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
            tx = ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, ha=ha, va=va,
                             color=C["ink"], zorder=6)
            bb = tx.get_window_extent(r).expanded(1.05, 1.1)
            inside = abox.contains(bb.x0, bb.y0) and abox.contains(bb.x1, bb.y1)
            hit = any(bb.overlaps(o) for o in taken) or (avoid_pts and any(bb.overlaps(m) for j, m in enumerate(mk) if j != i))
            if inside and not hit:
                best = (tx, bb, (dx, dy))
                break
            tx.remove()
        if best is None:
            tx = ax.annotate(t, (x, y), xytext=(10, 8), textcoords="offset points", fontsize=fontsize, color=C["ink"],
                             arrowprops=dict(arrowstyle="-", lw=0.4, color=C["muted"], shrinkA=0, shrinkB=2), zorder=6)
            best = (tx, tx.get_window_extent(r), (10, 8))
        elif abs(best[2][0]) > 6 or abs(best[2][1]) > 6:
            best[0].remove()
            dx, dy = best[2]
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
            tx = ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, ha=ha, va=va,
                             color=C["ink"], zorder=6,
                             arrowprops=dict(arrowstyle="-", lw=0.4, color=C["muted"], shrinkA=0, shrinkB=2.5))
            best = (tx, tx.get_window_extent(r), best[2])
        taken.append(best[1])


def matplotlib_bbox(x, y, w, h):
    from matplotlib.transforms import Bbox
    return Bbox.from_bounds(x, y, w, h)


# =============================================================================================== ammunition rule
def fig_ammo(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    am = csv("ammo_per_commander.csv")
    groups = (("rule", tr("always-attack rule", "'항상 공격' 규칙"), C["fc"], "o"),
              (("HH",), tr("MA-SPO public-code (8)", "MA-SPO 공개 코드식 (8)"), C["spo"], "o"),
              (("RL",), tr("MA-SPO RLlib-style s1–8 (8)", "MA-SPO RLlib식 s1–8 (8)"), C["spo"], "s"),
              (("PPO", "PPO_RL"), tr("MA-PPO (15)", "MA-PPO (15)"), C["ppo"], "o"),
              (("X",), tr("X, trained on test opponents (3)", "X, 평가 상대로 학습 (3)"), C["ink"], "^"),
              (("D1b",), tr("D1b (3)", "D1b (3)"), C["d1b"], "D"),
              (("AMMORAND",), tr("D1b, random burst limit (3)", "D1b, 연사 한도 무작위 (3)"), C["d1b"], "P"))
    if narrow:
        fig, axes = plt.subplots(3, 1, figsize=(W, 5.0), sharex=True)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(W, 2.5), sharey=True)
    for pi, n in enumerate(SIZES):
        a_ = axes[pi]
        for j, (fams, lab, col, mk) in enumerate(groups):
            d = am[(am.family == "rule") & (am["size"] == n)] if fams == "rule" else am[am.family.isin(fams) & (am["size"] == n)]
            v10, vun = d.win_10bursts_pct.mean(), d.win_unlimited_pct.mean()
            if np.isnan(v10) and np.isnan(vun):
                continue
            if not np.isnan(v10) and not np.isnan(vun):
                a_.annotate("", xy=(vun, j), xytext=(v10, j),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, mutation_scale=7, shrinkA=3, shrinkB=3), zorder=2)
            if not np.isnan(v10):
                a_.plot(v10, j, marker=mk, ms=5, mfc="white", mec=col, mew=1.1, ls="none", zorder=3)
            if not np.isnan(vun):
                a_.plot(vun, j, marker=mk, ms=5, mfc=col, mec="white", mew=0.5, ls="none", zorder=3)
            if fams in (("HH",), ("D1b",)) and not np.isnan(vun):
                right = vun > v10
                a_.text(vun + (2.4 if right else -2.4), j, f"{vun:.0f}", fontsize=6.6, ha="left" if right else "right",
                        va="center", color=C["ink"])
        paper_vline(a_, PAPER_SPO[n])
        a_.set_yticks(range(len(groups)))
        if narrow or pi == 0:
            a_.set_yticklabels([g[1] for g in groups], fontsize=FS["tick"] - (0.3 if narrow else 0))
        a_.set_ylim(len(groups) - 0.5, -0.7)
        a_.set_xlim(40, 101)
        a_.set_xticks([40, 60, 80, 100])
        grid(a_, "x")
        a_.tick_params(axis="y", length=0)
        panel(a_, "abc"[pi], tr.size(n))
        if not narrow or pi == 2:
            a_.set_xlabel(tr("Table I win rate (%, JAX)", "Table I 승률 (%, JAX)"))
    hs = [mk_handle(tr("10 cannon bursts per aircraft (public code)", "기체당 연사 10회 (공개 코드)"), C["muted"], "o", filled=False),
          mk_handle(tr("unlimited ammunition", "탄약 무제한"), C["muted"], "o"), paper_handle(tr("paper, MA-SPO", "논문 MA-SPO"))]
    fig.legend(handles=hs, loc="outside lower center", ncol=1 if narrow else 3, fontsize=FS["legend"])
    return fig


# =============================================================================================== crash causes
CAUSE = (("shot", "#334155", None), ("floor", "#94A3B8", "/////"), ("ceiling", "#94A3B8", "\\\\\\\\\\"), ("other", "#CBD5E1", None))


def fig_crash(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    cd = csv("crash_diagnosis.csv").set_index("key")
    rows = (("cpu300_A_mean_3v3", tr("MA-SPO, paper protocol\n(public-code seed 1)", "논문 방식 MA-SPO\n(공개 코드식 시드 1)")),
            ("cpu300_D1b_s1_mean_3v3", tr("D1b (seed 1)", "D1b (시드 1)")),
            ("cpu300_attack_mean_3v3", tr("always-attack rule", "'항상 공격' 규칙")))
    if narrow:
        fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(W, 1.95), sharey=True)
    labels = {"shot": (tr("shot down by the opponents", "상대에게 격추"), tr("shot down by us", "우리가 격추")),
              "floor": tr("self-crash: floor (2.5 km)", "자기 추락: 바닥 (2.5 km)"),
              "ceiling": tr("self-crash: ceiling (10 km)", "자기 추락: 천장 (10 km)"),
              "other": tr("self-crash: map edge, 9 g", "자기 추락: 지도 경계, 9 g")}
    for pi, side in enumerate(("own", "opp")):
        a_ = axes[pi]
        for j, (k, lab) in enumerate(rows):
            r = cd.loc[k]
            fl, ce = r[f"{side}_crash_floor_per_battle"], r[f"{side}_crash_ceiling_per_battle"]
            tot_c = r[f"{side}_self_crash_per_battle"]
            shot = r["own_shot_down_per_battle"] if side == "own" else r["opp_shot_by_us_per_battle"]
            vals = {"shot": shot, "floor": fl, "ceiling": ce, "other": max(0.0, tot_c - fl - ce)}
            left = 0.0
            for key, col, hatch in CAUSE:
                v = vals[key]
                a_.barh(j, v, left=left, height=0.62, color=col, hatch=hatch, edgecolor="white", lw=0.8, zorder=2)
                left += v
            a_.text(left + 0.04, j, f"{left:.2f}", va="center", fontsize=FS["small"], color=C["ink"])
        a_.set_yticks(range(len(rows)))
        if narrow or pi == 0:
            a_.set_yticklabels([r_[1] for r_ in rows], fontsize=FS["tick"])
        a_.set_ylim(len(rows) - 0.5, -0.5)
        a_.set_xlim(0, 3.3)
        a_.tick_params(axis="y", length=0)
        grid(a_, "x")
        panel(a_, "ab"[pi], tr("own aircraft lost per battle", "판당 잃은 우리 기체") if side == "own" else tr("opponent aircraft lost per battle", "판당 잃은 상대 기체"))
        if not narrow or pi == 1:
            a_.set_xlabel(tr("aircraft per 3v3 battle (300 battles)", "3대3 판당 기체 수 (300판)"))
    hs = [patch_handle(f"{labels['shot'][0]} / {labels['shot'][1]}" if not narrow else tr("shot down", "격추됨"), CAUSE[0][1])]
    hs += [patch_handle(labels[k], col, hatch) for k, col, hatch in CAUSE[1:]]
    fig.legend(handles=hs, loc="outside lower center", ncol=2, fontsize=FS["legend"])
    return fig


# =============================================================================================== crash vs win
def fig_crash_vs_win(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    d = csv("crash_vs_win.csv")
    cc = csv("crash_corr.csv")
    sizes = (3,) if narrow else SIZES
    fig, axes = plt.subplots(1, len(sizes), figsize=(W, 2.5 if narrow else 2.3), sharey=True, squeeze=False)
    axes = axes[0]
    for pi, n in enumerate(sizes):
        a_ = axes[pi]
        for algo, col in (("MA-SPO", C["spo"]), ("MA-PPO", C["ppo"])):
            for upd, mk, filled in (("public", "o", False), ("rllib", "s", True)):
                g = d[(d.algo == algo) & (d["update"] == upd) & (d.sim == "jax") & (d["size"] == n)].dropna(subset=["own_self_crash_per_battle"])
                a_.scatter(g.own_self_crash_per_battle, g.win_pct, s=13 if mk == "o" else 10, marker=mk,
                           facecolors=col if filled else "white", edgecolors=col, linewidths=0.8, alpha=0.9 if filled else 1, zorder=3)
            g = d[(d.algo == algo) & (d.sim == "jax") & (d["size"] == n)].dropna(subset=["own_self_crash_per_battle"])
            b, a0 = np.polyfit(g.own_self_crash_per_battle, g.win_pct, 1)
            xx = np.linspace(g.own_self_crash_per_battle.min(), g.own_self_crash_per_battle.max(), 10)
            a_.plot(xx, a0 + b * xx, color=col, lw=0.9, zorder=2)
        r = cc[(cc.scope.str.startswith("MA-SPO 28")) & (cc.sim == "jax") & (cc["size"] == n)].iloc[0]
        a_.text(0.03, 0.04, tr(f"MA-SPO (28): r = {fmt(r.r, 2)}\nslope {fmt(r.slope_pp_per_crash, 1)} pp per crash",
                               f"MA-SPO (28): r = {fmt(r.r, 2)}\n기울기: 추락 1대당 {fmt(r.slope_pp_per_crash, 1)} pp"),
                transform=a_.transAxes, ha="left", va="bottom", fontsize=FS["small"] - (0.3 if not narrow else 0), linespacing=1.15,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=6)
        a_.set_xlabel(tr("own self-crashes per battle", "판당 우리 자기 추락"))
        grid(a_, "both")
        if not narrow:
            panel(a_, "abc"[pi], tr.size(n) + ", JAX")
        if pi == 0:
            a_.set_ylabel(tr("Table I win rate (%)", "Table I 승률 (%)"))
        a_.set_ylim(35, 101)
    if narrow:
        axes[0].set_title(tr("3v3, JAX", "3대3, JAX"), loc="left", fontweight="bold", fontsize=FS["title"])
    hs = [mk_handle(tr("MA-SPO public-code", "MA-SPO 공개 코드식"), C["spo"], "o", filled=False), mk_handle(tr("MA-SPO RLlib-style", "MA-SPO RLlib식"), C["spo"], "s"),
          mk_handle(tr("MA-PPO public-code", "MA-PPO 공개 코드식"), C["ppo"], "o", filled=False), mk_handle(tr("MA-PPO RLlib-style", "MA-PPO RLlib식"), C["ppo"], "s")]
    fig.legend(handles=hs, loc="outside lower center", ncol=2 if narrow else 4, fontsize=FS["legend"])
    return fig


# =============================================================================================== team size and attrition
def fig_teamsize(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    tp = csv("teamsize_per_commander.csv")
    am = csv("teamsize_attrition_model.csv")
    ts = js("teamsize_summary.json")
    if narrow:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 4.3))
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.45))
    xs = np.arange(3)
    for _, r in tp.iterrows():
        a1.plot(xs, [r[f"win_jsbsim_{n}v{n}"] for n in SIZES], color=C["spo"], lw=0.5, alpha=0.35, zorder=2)
    m = [tp[f"win_jsbsim_{n}v{n}"].mean() for n in SIZES]
    a1.plot(xs, m, color=C["spo"], lw=1.8, marker="o", ms=4, zorder=4)
    a1.plot(xs, [90, 87, 83], color=C["paper"], ls=(0, (4, 2)), lw=1.0, marker="s", ms=3.5, mfc="white", zorder=5)
    for x, v in zip(xs, m):
        a1.text(x + 0.06, v - 1.5, f"{v:.0f}", fontsize=FS["small"], va="top", ha="left")
    for x, v in zip(xs, (90, 87, 83)):
        a1.text(x - 0.08, v + 1.0, f"{v}", fontsize=FS["small"], va="bottom", ha="right")
    a1.set_xticks(xs)
    a1.set_xticklabels([tr.size(n) for n in SIZES])
    a1.set_xlim(-0.3, 2.3)
    a1.set_ylim(55, 101)
    a1.set_ylabel(tr("Table I win rate (%, JSBSim)", "Table I 승률 (%, JSBSim)"))
    grid(a1, "y")
    t = ts["trend"][1]
    panel(a1, "a", tr(f"28 MA-SPO seeds; {t['n_10v10_gt_3v3']}/28 higher at 10v10", f"MA-SPO 28개; 10대10이 높은 시드 {t['n_10v10_gt_3v3']}/28"))
    a1.legend(handles=[Line2D([], [], color=C["spo"], lw=0.5, alpha=0.5, label=tr("one seed", "시드 하나")),
                       mk_handle(tr("mean of 28", "28개 평균"), C["spo"], "o", ls="-", lw=1.8),
                       Line2D([], [], color=C["paper"], ls=(0, (4, 2)), lw=1.0, marker="s", ms=3.5, mfc="white", label=tr("paper", "논문"))],
              loc="lower right", fontsize=FS["small"])
    # (b) attrition model
    for n, ls in zip(SIZES, ("-", (0, (4, 1.5)), (0, (1, 1)))):
        g = am[am["size"] == n]
        a2.plot(g.q, g.p_win_pct, color=SIZE[n], lw=1.3, ls=ls, label=tr.size(n), zorder=2)
    for n in SIZES:
        q = ts["q_mean_ours_jax"][str(n)]
        p = ts["model_win_at_mean_q"][str(n)]
        a2.plot(q, p, marker=SIZE_MK[n], ms=5, mfc=C["spo"], mec="white", mew=0.6, ls="none", zorder=4)
        qp = ts["q_required_for_paper"][str(n)]
        a2.plot(qp, ts["paper_win"][str(n)], marker=SIZE_MK[n], ms=5, mfc="white", mec=C["paper"], mew=1.0, ls="none", zorder=4)
    a2.set_xlim(0.45, 0.85)
    a2.set_ylim(40, 101)
    a2.set_xlabel(tr("q = share of losses that fall on the opponent", "q = 손실 중 상대 몫의 비율"))
    a2.set_ylabel(tr("model win probability (%)", "모델 승률 (%)"))
    grid(a2, "both")
    panel(a2, "b", tr("attrition model", "소모 모델"))
    hs = [Line2D([], [], color=SIZE[n], lw=1.3, ls=ls, label=tr.size(n)) for n, ls in zip(SIZES, ("-", (0, (4, 1.5)), (0, (1, 1))))]
    hs += [mk_handle(tr("ours: mean q (JAX)", "우리: 평균 q (JAX)"), C["spo"], "o"), mk_handle(tr("q needed for the paper", "논문에 필요한 q"), C["paper"], "o", filled=False)]
    a2.legend(handles=hs, loc="lower right", fontsize=FS["small"], ncol=1)
    return fig


# =============================================================================================== update style
def fig_update_style(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    us = csv("t1_update_style.csv")
    us = us[us.sim == "jax"]
    order = (("RL1_vs_HH1", "1 vs 1"), ("RL3_vs_HH3", "3 vs 3"), ("RL5_vs_HH5", "5 vs 5"), ("RL8_vs_HH8", "8 vs 8"), ("RL20_vs_HH8", "20 vs 8"))
    fig, ax = plt.subplots(figsize=(W, 2.55 if narrow else 2.35))
    xs = np.arange(len(order))

    def pfmt(p):
        if p < 0.001:
            return "p < 0.001"
        return f"p = {p:.2f}" if p >= 0.1 else f"p = {p:.3f}"

    for n, dx in ((5, 0.12), (10, 0.24), (3, 0.0)):
        rows = [us[(us.scope == sc) & (us["size"] == n)].iloc[0] for sc, _ in order]
        ys = np.array([r.diff_pp for r in rows], float)
        if n == 3:
            for i, r in enumerate(rows):
                if not math.isnan(r.ci95_lo):
                    ax.plot([i + dx, i + dx], [r.ci95_lo, r.ci95_hi], color=C["ink"], lw=0.9, zorder=3)
                    for yy in (r.ci95_lo, r.ci95_hi):
                        ax.plot([i + dx - 0.05, i + dx + 0.05], [yy, yy], color=C["ink"], lw=0.9, zorder=3)
            ax.plot(xs + dx, ys, marker="o", ms=5.5, mfc=C["ink"], mec="white", mew=0.6, ls="none", zorder=5,
                    label=tr("3v3 (95% Welch CI where available)", "3대3 (Welch 95% CI가 있는 곳)"))
            for i, r in enumerate(rows):
                txt = sgn(r.diff_pp) + " pp"
                if not math.isnan(r.p_perm):
                    txt += "\n" + pfmt(r.p_perm)
                ax.text(i + dx - 0.09, r.diff_pp, txt, fontsize=6.6, ha="right", va="center", linespacing=1.05, color=C["ink"], zorder=6)
        else:
            ax.plot(xs + dx, ys, marker=SIZE_MK[n], ms=4, mfc=SIZE[n], mec="white", mew=0.5, ls="none", zorder=4, label=tr.size(n))
    ax.axhline(0, color=C["muted"], lw=0.6, zorder=1)
    ax.set_xticks(xs + 0.08)
    ax.set_xticklabels([o[1] for o in order])
    ax.set_xlim(-0.75, len(order) - 0.45)
    ax.set_ylim(-12, 28)
    ax.set_xlabel(tr("seeds per variant (RLlib-style vs public-code), JAX Table I", "변형당 시드 수 (RLlib식 대 공개 코드식), JAX Table I"))
    ax.set_ylabel(tr("RLlib − public (pp)", "RLlib식 − 공개 코드식 (pp)"))
    grid(ax, "y")
    h, l = ax.get_legend_handles_labels()
    order_h = [l.index(x) for x in l if x.startswith(("3", "3대"))] + [l.index(x) for x in l if not x.startswith(("3", "3대"))]
    fig.legend([h[i] for i in order_h], [l[i] for i in order_h], loc="outside lower center", ncol=3 if not narrow else 2,
               fontsize=FS["legend"])
    return fig


# =============================================================================================== fine-tuning runs
def fig_finetune(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    ft = csv("ft_runs.csv")
    ft = ft[ft.sim == "jax"]
    runs = (("A", tr("A: paper protocol, seed 1 (base)", "A: 논문 방식, 시드 1 (기준선)"), True),
            ("C0", tr("C0: paper settings, +5M", "C0: 논문 설정 +5M"), False),
            ("C1", tr("C1: test opponents, +5M", "C1: 평가 상대로 +5M"), False),
            ("C2", tr("C2: C1 + 1000-step battles", "C2: C1 + 1,000스텝 전투"), False),
            ("X", tr("X: C2 + win reward", "X: C2 + 승패 보상"), False),
            ("V1", tr("V1: X with paper opponents", "V1: X를 논문 상대로"), False),
            ("D1a", tr("D1a: random opponent mix", "D1a: 상대 혼합 무작위"), False),
            ("D1b-FT", tr("D1b-FT: mixes ≤ 50% attack", "D1b-FT: 공격 50% 이하 혼합"), False),
            ("D1b", tr("D1b: same, from scratch", "D1b: 같은 설정, 처음부터"), True))
    sizes = (3, 10) if narrow else SIZES          # narrow layout: the two extreme sizes, stacked (5v5 in the wide layout)
    if narrow:
        fig, axes = plt.subplots(2, 1, figsize=(W, 4.1), sharex=True)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(W, 2.6), sharey=True)
    for pi, a_ in enumerate(axes):
        n = sizes[pi]
        for j, (code, lab, indep) in enumerate(runs):
            r = ft[(ft.run == code) & (ft["size"] == n)]
            if r.empty:
                continue
            r = r.iloc[0]
            col = C["d1b"] if code.startswith("D1b") else C["ink"]
            mk = "D" if code.startswith("D1b") else "o"
            a_.plot([r.win_min, r.win_max], [j, j], color=col, lw=0.8, alpha=0.8, zorder=2)
            a_.plot(r.win_mean, j, marker=mk, ms=4.5, mfc=col if indep else "white", mec=col, mew=1.0, ls="none", zorder=3)
        paper_vline(a_, PAPER_SPO[n])
        a_.set_yticks(range(len(runs)))
        if narrow or pi == 0:
            a_.set_yticklabels([r_[1] for r_ in runs], fontsize=FS["tick"] - (0.4 if narrow else 0))
        a_.set_ylim(len(runs) - 0.5, -0.6)
        a_.set_xlim(50, 101)
        a_.tick_params(axis="y", length=0)
        grid(a_, "x")
        if not narrow or pi == 1:
            a_.set_xlabel(tr("Table I win rate (%, JAX)", "Table I 승률 (%, JAX)"))
        panel(a_, "abc"[pi], tr.size(n))
    hs = [mk_handle(tr("fine-tunes the shared base (N5)", "같은 기준선 미세조정 (N5)"), C["ink"], "o", filled=False),
          mk_handle(tr("independent seeds", "독립 시드"), C["ink"], "o"),
          Line2D([], [], color=C["ink"], lw=0.8, label=tr("seed range", "시드 범위")), paper_handle(tr("paper", "논문"))]
    fig.legend(handles=hs, loc="outside lower center", ncol=2 if narrow else 4, fontsize=FS["legend"])
    return fig


# =============================================================================================== D1b decomposition
def fig_d1b_decomp(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    dd = csv("d1b_decomposition.csv")
    am = csv("ammo_per_commander.csv")
    if narrow:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 4.0), gridspec_kw={"height_ratios": (1, 1.15)})
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": (1.25, 1)})
    rows = ((("paper-protocol MA-SPO seed 1", "10 bursts (Table I rule)"), tr("MA-SPO, paper protocol", "MA-SPO 논문 방식")),
            (("D1b seed 1", "10 bursts (Table I rule)"), tr("D1b", "D1b")),
            (("always-attack rule", "10 bursts (Table I rule)"), tr("always-attack rule", "'항상 공격' 규칙")),
            (("D1b seed 1", "unlimited ammunition [measure run]"), tr("D1b, unlimited ammo", "D1b, 탄약 무제한")))
    for j, ((cm, cond), lab) in enumerate(rows):
        r = dd[(dd.commander == cm) & (dd.condition == cond)].iloc[0]
        a1.barh(j, r.opp_shot_by_us_per_battle, height=0.6, color="#334155", edgecolor="white", lw=0.8, zorder=2)
        a1.barh(j, r.opp_self_crash_per_battle, left=r.opp_shot_by_us_per_battle, height=0.6, color="#94A3B8",
                hatch="/////", edgecolor="white", lw=0.8, zorder=2)
        tot = r.opp_shot_by_us_per_battle + r.opp_self_crash_per_battle
        a1.text(tot + 0.05, j, tr(f"{r.opp_self_crash_share_of_kills_pct:.0f}% self-crashes", f"자멸 {r.opp_self_crash_share_of_kills_pct:.0f}%"),
                va="center", fontsize=FS["small"])
    a1.set_yticks(range(len(rows)))
    a1.set_yticklabels([r_[1] for r_ in rows])
    a1.set_ylim(len(rows) - 0.5, -0.5)
    a1.set_xlim(0, 4.3)
    a1.tick_params(axis="y", length=0)
    grid(a1, "x")
    a1.set_xlabel(tr("opponents eliminated per 3v3 battle", "3대3 판당 없앤 상대 기체"))
    panel(a1, "a", tr("how the opponents die", "상대가 사라지는 방식"))
    # (b) 10 bursts vs unlimited
    for k, (fams, col, mk, lab) in enumerate(((("HH",), C["spo"], "o", tr("MA-SPO public-code (8)", "MA-SPO 공개 코드식 (8)")),
                                              (("D1b",), C["d1b"], "D", tr("D1b (3)", "D1b (3)")))):
        for i, n in enumerate(SIZES):
            d = am[am.family.isin(fams) & (am["size"] == n)]
            v10, vun = d.win_10bursts_pct.mean(), d.win_unlimited_pct.mean()
            y = i + (k - 0.5) * 0.32
            a2.annotate("", xy=(vun, y), xytext=(v10, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0, mutation_scale=7,
                                                                           shrinkA=3, shrinkB=3), zorder=2)
            a2.plot(v10, y, marker=mk, ms=5, mfc="white", mec=col, mew=1.1, ls="none", zorder=3)
            a2.plot(vun, y, marker=mk, ms=5, mfc=col, mec="white", mew=0.5, ls="none", zorder=3)
            a2.text(vun + (2.5 if vun > v10 else -2.5), y, f"{vun:.0f}", fontsize=6.6, va="center", ha="left" if vun > v10 else "right")
    a2.set_yticks(range(3))
    a2.set_yticklabels([tr.size(n) for n in SIZES])
    a2.set_ylim(2.6, -0.6)
    a2.set_xlim(45, 101)
    a2.tick_params(axis="y", length=0)
    grid(a2, "x")
    a2.set_xlabel(tr("Table I win rate (%, JAX)", "Table I 승률 (%, JAX)"))
    panel(a2, "b", tr("10 bursts → unlimited", "연사 10회 → 무제한"))
    hs = [patch_handle(tr("shot down by us", "우리가 격추"), "#334155"), patch_handle(tr("crashed by itself", "스스로 추락"), "#94A3B8", "/////"),
          mk_handle(tr("MA-SPO public-code (8)", "MA-SPO 공개 코드식 (8)"), C["spo"], "o"), mk_handle(tr("D1b (3)", "D1b (3)"), C["d1b"], "D"),
          mk_handle(tr("hollow: 10 bursts, filled: unlimited", "속 빈 표식: 10회, 채운 표식: 무제한"), C["muted"], "o", filled=False)]
    fig.legend(handles=hs, loc="outside lower center", ncol=2 if narrow else 3, fontsize=FS["legend"])
    return fig


# =============================================================================================== cross-play matrix
def fig_crossplay(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    m = csv("xp_matrix.csv")
    rt = csv("xp_ratings.csv").set_index("name")
    order = list(rt.sort_values("elo_rank").index)
    n = len(order)
    S = np.full((n, n), np.nan)
    for _, r in m.iterrows():
        S[order.index(r.row), order.index(r.col)] = r.score_pct
    cmap = LinearSegmentedColormap.from_list("xp", [C["red"], "#F3F4F6", C["blue"]])
    H = W * (0.9 if narrow else 0.86)
    fig, ax = plt.subplots(figsize=(W, H))
    im = ax.imshow(S, cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    tfs = 6.3 if narrow else 7.0
    ax.set_xticklabels(order, rotation=90, fontsize=tfs)
    ax.set_yticklabels([f"{a} ({fmt(rt.loc[a].elo, 0)})" if not narrow else a for a in order], fontsize=tfs)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if not narrow:
        for i in range(n):
            for j in range(n):
                v = S[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.0 if W < 7 else 6.3,
                            color="white" if abs(v - 50) > 28 else C["ink"])
    ax.set_xlabel(tr("column commander (opponent)", "열 지휘관 (상대)"))
    ax.set_ylabel(tr("row commander (Bradley–Terry Elo)", "행 지휘관 (Bradley–Terry Elo)") if not narrow else tr("row commander", "행 지휘관"))
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02, shrink=0.8)
    cb.set_label(tr("row's score (%) = win + draw/2, both sides", "행 지휘관 점수 (%) = 승 + 무/2, 양 진영 평균") if not narrow
                 else tr("row's score (%)", "행 지휘관 점수 (%)"), fontsize=FS["small"])
    cb.ax.tick_params(labelsize=FS["small"], length=2)
    cb.outline.set_visible(False)
    return fig


# =============================================================================================== Table I vs cross-play
def fig_xpcorr(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    rt = csv("xp_ratings.csv").dropna(subset=["table1_3v3_jax_win_pct"])
    xs = js("xp_summary.json")
    sty = {"HH": (C["spo"], "o", False, tr("MA-SPO public-code", "MA-SPO 공개 코드식")),
           "RL": (C["spo"], "s", True, tr("MA-SPO RLlib-style", "MA-SPO RLlib식")),
           "D1b": (C["d1b"], "D", True, "D1b"), "X": (C["ink"], "^", True, tr("X", "X")),
           "MARS": (C["mars"], "p", True, "MA-MARS"), "PPO": (C["ppo"], "o", True, "MA-PPO")}
    fig, ax = plt.subplots(figsize=(W, 2.7 if narrow else 2.6))
    for fam, (col, mk, filled, lab) in sty.items():
        g = rt[rt.family == fam]
        ax.scatter(g.table1_3v3_jax_win_pct, g.elo, s=18, marker=mk, facecolors=col if filled else "white", edgecolors=col,
                   linewidths=0.9, zorder=3, label=lab)
    ax.set_xlabel(tr("Table I 3v3 win rate (%, JAX)", "Table I 3대3 승률 (%, JAX)"))
    ax.set_ylabel(tr("cross-play strength (Elo)", "교차 대전 강도 (Elo)"))
    grid(ax, "both")
    ax.set_xlim(62, 97)
    ax.set_ylim(-180, 190)
    ax.set_title(tr(f"Spearman ρ = {xs['spearman_table1_vs_elo']:.2f}, Pearson r = {xs['pearson_table1_vs_elo']:.2f} (n = {xs['n_corr']})",
                    f"Spearman ρ = {xs['spearman_table1_vs_elo']:.2f}, Pearson r = {xs['pearson_table1_vs_elo']:.2f} (n = {xs['n_corr']})"),
                 loc="left", fontsize=FS["title"] - 0.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=FS["small"] - (0.3 if narrow else 0), ncol=1 if narrow else 2, handletextpad=0.2)
    if narrow:   # selective labels: the extremes and one member per family; the full set is in the wide layout
        keep = {"RL4", "RL3", "HH1", "HH4", "PPO", "MARS", "X3", "D1b1"}
        sel = rt[rt.name.isin(keep)]
        place_labels(ax, sel.table1_3v3_jax_win_pct.values, sel.elo.values, list(sel.name), fontsize=6.4, avoid_pts=False)
    else:
        place_labels(ax, rt.table1_3v3_jax_win_pct.values, rt.elo.values, list(rt.name), fontsize=6.6)
    return fig


# =============================================================================================== fresh conditions
def fig_fresh(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    fr = csv("fresh_conditions.csv")
    conds = (("aggr_4v4", tr("4v4", "4대4")), ("aggr_7v7", tr("7v7", "7대7")),
             ("attack90_3v3", tr("90% attack opp., 3v3", "공격 90% 상대, 3대3")), ("attack90_5v5", tr("90% attack opp., 5v5", "공격 90% 상대, 5대5")),
             ("engage_3v3", tr("engage-heavy opp., 3v3", "추적 위주 상대, 3대3")), ("engage_5v5", tr("engage-heavy opp., 5v5", "추적 위주 상대, 5대5")),
             ("aggr_3v3_h2000", tr("3v3, 2× horizon", "3대3, 지평 2배")))
    fams = (("HH", C["spo"], "o", False, tr("MA-SPO public-code (8)", "MA-SPO 공개 코드식 (8)")),
            ("RL", C["spo"], "s", True, tr("MA-SPO RLlib-style s1–8 (8)", "MA-SPO RLlib식 s1–8 (8)")),
            ("X", C["ink"], "^", True, tr("X, trained on test opponents (3)", "X, 평가 상대로 학습 (3)")),
            ("D1b", C["d1b"], "D", True, tr("D1b (3)", "D1b (3)")))
    fig, ax = plt.subplots(figsize=(W, 3.0 if narrow else 2.5))
    for k, (fam, col, mk, filled, lab) in enumerate(fams):
        for j, (c, _) in enumerate(conds):
            v = fr[(fr.family == fam) & (fr.condition == c)].win_pct.mean()
            ax.plot(v, j + (k - 1.5) * 0.15, marker=mk, ms=4.6, mfc=col if filled else "white", mec=col, mew=1.0, ls="none", zorder=3)
    for j in range(len(conds)):
        vals = [fr[(fr.family == f[0]) & (fr.condition == conds[j][0])].win_pct.mean() for f in fams]
        ax.plot([min(vals), max(vals)], [j, j], color=C["grid"], lw=2.4, zorder=1, solid_capstyle="round")
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([c[1] for c in conds])
    ax.set_ylim(len(conds) - 0.5, -0.5)
    ax.set_xlim(20, 101)
    ax.tick_params(axis="y", length=0)
    grid(ax, "x")
    ax.set_xlabel(tr("win rate (%, JAX, 1000 battles)", "승률 (%, JAX, 1000판)"))
    hs = [mk_handle(lab, col, mk, filled=filled) for _, col, mk, filled, lab in fams]
    fig.legend(handles=hs, loc="outside lower center", ncol=2, fontsize=FS["legend"])
    return fig


FIGS = {"ammo": fig_ammo, "crash": fig_crash, "crash_vs_win": fig_crash_vs_win, "teamsize": fig_teamsize,
        "update_style": fig_update_style, "finetune": fig_finetune, "d1b_decomp": fig_d1b_decomp,
        "crossplay": fig_crossplay, "xpcorr": fig_xpcorr, "fresh": fig_fresh}
