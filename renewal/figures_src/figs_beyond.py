# -*- coding: utf-8 -*-
"""Beyond reproduction (test-time additions and training changes) and the summary figure: devices, ensemble, planner,
training_changes, safe_skills, key_results. None of these is part of MA-SPO training; captions must say so."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style
from common_fig import Tr, csv, fmt, js, r1h, sgn
from style import (C, FS, LIGHT, OFF, SIZE, SIZE_MK, SLATE, grid, is_narrow, mk_handle, panel, paper_handle, paper_hline,
                   patch_handle, save, setup, text_on)

sys.path.insert(0, style.R)
from data.src.device_win_counts import recover_jsbsim_wins

SIZES = (3, 5, 10)


def short(cmd, lang):
    """'public s7' -> 'P7', 'RLlib s3' -> 'R3'"""
    k, s = cmd.split(" s")
    return ("P" if k == "public" else "R") + s


# =============================================================================================== test-time devices
def fig_devices(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    dj = csv("dev_per_commander_jax.csv")
    dj = dj[~dj.tag.str.startswith("shield_rllib")]
    ds = recover_jsbsim_wins(csv("dev_per_commander_jsbsim.csv"))
    conds = (("none", OFF, "o", tr("no device", "장치 없음")), ("shield_own", C["shield"], "o", tr("shield", "방패")),
             ("safe_own", C["safe"], "s", tr("safe attack skill", "안전 공격 스킬")),
             ("safe_shield_geo", C["ink"], "D", tr("all three (+ geofence)", "셋 다 (+ 경계 장치)")))
    jsb_map = {"shield_own": "shield", "safe_own": "safe", "safe_shield_geo": "safe_shield_geo"}
    if narrow:
        fig, axes = plt.subplots(2, 1, figsize=(W, 4.4), sharey=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
    base = dj[dj.condition == "none"].set_index("commander").win_pct
    order = list(base.sort_values().index)
    for pi, sim in enumerate(("jax", "jsbsim")):
        a_ = axes[pi]
        xs = np.arange(len(order))
        vals = {}
        for c, col, mk, lab in conds:
            if sim == "jax":
                v = dj[dj.condition == c].set_index("commander").win_pct
            else:
                if c == "none":
                    rows = ds[ds.condition == "shield"].set_index("commander")
                    v = 100 * rows.wins_none / rows.battles
                else:
                    rows = ds[ds.condition == jsb_map[c]].set_index("commander")
                    v = 100 * rows.wins_device / rows.battles
            vals[c] = [v.get(k, np.nan) for k in order]
        a_.vlines(xs, vals["none"], vals["safe_shield_geo"], color=C["grid"], lw=1.6, zorder=1)
        for c, col, mk, lab in conds:
            a_.scatter(xs, vals[c], s=16 if c != "safe_shield_geo" else 15, marker=mk, color=col, edgecolors="white",
                       linewidths=0.5, zorder=3 if c != "none" else 2, label=lab)
        baseline = np.asarray(vals["none"])
        all_devices = np.asarray(vals["safe_shield_geo"])
        m0, m1 = baseline.mean(), all_devices.mean()
        k = int((all_devices > baseline).sum())
        nb = 500 if sim == "jax" else 300
        panel(a_, "ab"[pi], tr(f"{'JAX' if sim == 'jax' else 'JSBSim'}, same {nb} battles", f"{'JAX' if sim == 'jax' else 'JSBSim'}, 같은 {nb}판"))
        a_.text(0.98, 0.04, tr(f"mean {m0:.1f} → {m1:.1f}%\n{k}/16 commanders up", f"평균 {m0:.1f} → {m1:.1f}%\n16개 중 {k}개 상승"),
                transform=a_.transAxes, ha="right", va="bottom", fontsize=FS["small"], linespacing=1.15)
        a_.set_xticks(xs)
        a_.set_xticklabels([short(k_, lang) for k_ in order], fontsize=FS["tick"] if W == style.WIDTHS["rlj"] else 6.8)
        a_.set_xlim(-0.6, len(order) - 0.4)
        a_.set_ylim(55, 101)
        grid(a_, "y")
        a_.tick_params(axis="x", length=0)
        if narrow or pi == 0:
            a_.set_ylabel(tr("Table I 3v3 win rate (%)", "Table I 3대3 승률 (%)"))
        a_.set_xlabel(tr("commander (P = public-code, R = RLlib-style; seed)", "지휘관 (P = 공개 코드식, R = RLlib식; 시드)"), fontsize=FS["small"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4 if not narrow else 2, fontsize=FS["legend"])
    return fig


# =============================================================================================== ensemble
def fig_ensemble(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    dj = csv("dev_per_commander_jax.csv")
    dj = dj[~dj.tag.str.startswith("shield_rllib")]
    en = csv("ens_ensemble.csv").set_index("key")
    conds = (("none", tr("no device", "장치 없음")), ("safe_shield_geo", tr("all three devices", "장치 셋 다")),
             ("condopp", tr("rule-based\nopponent", "규칙 기반\n상대")), ("condopp_shield", tr("rule-based\nopponent + shield", "규칙 기반\n상대 + 방패")))
    fig, ax = plt.subplots(figsize=(W, 2.5 if narrow else 2.3))
    rng = np.random.default_rng(5)
    for i, (c, lab) in enumerate(conds):
        v = dj[dj.condition == c].win_pct.values
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=11, color=OFF, edgecolors="white", linewidths=0.4, zorder=2,
                   label=tr("16 single commanders", "단일 지휘관 16개") if i == 0 else None)
        m = en.loc[f"prob|{c}"].members_mean
        ax.plot([i - 0.2, i + 0.2], [m, m], color=C["ink"], lw=1.6, zorder=3, label=tr("member mean", "구성원 평균") if i == 0 else None)
        for rule, mk, filled, dx in (("prob", "D", True, 0.3), ("vote", "s", False, 0.3)):
            w = en.loc[f"{rule}|{c}"].win
            ax.plot(i + dx, w, marker=mk, ms=5.5, mfc=C["spo"] if filled else "white", mec=C["spo"], mew=1.1, ls="none", zorder=4,
                    label=(tr("ensemble: averaged probabilities", "앙상블: 확률 평균") if rule == "prob" else tr("ensemble: majority vote", "앙상블: 다수결")) if i == 0 else None)
        ax.text(i + 0.42, en.loc[f"prob|{c}"].win, f"{en.loc[f'prob|{c}'].win:.1f}", fontsize=6.6, va="center", ha="left")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c[1] for c in conds], fontsize=FS["tick"] - (0.3 if narrow else 0))
    ax.set_xlim(-0.5, len(conds) - 0.15)
    ax.set_ylim(30, 101)
    ax.set_ylabel(tr("Table I 3v3 win rate (%, JAX)", "Table I 3대3 승률 (%, JAX)"))
    ax.tick_params(axis="x", length=0)
    grid(ax, "y")
    fig.legend(loc="outside lower center", ncol=2, fontsize=FS["legend"])
    return fig


# =============================================================================================== planner
def fig_planner(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    pc = csv("plan_per_commander.csv")
    pc = pc[pc.sim == "jsbsim"].sort_values("off_win")
    pb = csv("plan_battles_jsbsim.csv")
    ps = js("plan_summary.json")["jsbsim_main"]
    if narrow:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 4.3), gridspec_kw={"height_ratios": (1.25, 1)})
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.5), gridspec_kw={"width_ratios": (1.45, 1)})
    xs = np.arange(len(pc))
    a1.vlines(xs, pc.off_win, pc.plan_win, color=C["grid"], lw=1.6, zorder=1)
    a1.scatter(xs, pc.off_win, s=16, color=OFF, edgecolors="white", linewidths=0.5, zorder=3, label=tr("without planning", "계획 없음"))
    a1.scatter(xs, pc.plan_win, s=16, color=C["planner"], marker="D", edgecolors="white", linewidths=0.5, zorder=3,
               label=tr("with planning", "계획 사용"))
    if W != style.WIDTHS["rlj"]:
        paper_hline(a1, 90, label=tr("paper, MA-SPO 3v3", "논문 MA-SPO 3대3"))
    a1.set_xticks(xs)
    a1.set_xticklabels([short(c, lang) for c in pc.commander], fontsize=FS["tick"] if W == style.WIDTHS["rlj"] else 6.8)
    a1.set_xlim(-0.6, len(pc) - 0.4)
    a1.set_ylim(48, 102)
    a1.tick_params(axis="x", length=0)
    a1.set_ylabel(tr("3v3 win rate (%, JSBSim)", "3대3 승률 (%, JSBSim)"))
    a1.set_xlabel(tr("commander (P = public-code, R = RLlib-style; seed)", "지휘관 (P = 공개 코드식, R = RLlib식; 시드)"), fontsize=FS["small"])
    grid(a1, "y")
    panel(a1, "a", tr("same 100 JSBSim battles per commander", "지휘관마다 같은 JSBSim 100판"))
    a1.text(0.98, 0.03, tr(f"mean {r1h(ps['off'])} → {r1h(ps['plan'])}%, 16/16 up\n{ps['wins_gained']} battles gained, {ps['wins_lost']} lost",
                           f"평균 {r1h(ps['off'])} → {r1h(ps['plan'])}%, 16개 모두 상승\n새로 이긴 판 {ps['wins_gained']}, 잃은 판 {ps['wins_lost']}"),
            transform=a1.transAxes, ha="right", va="bottom", fontsize=FS["small"], linespacing=1.15)
    a1.set_ylim(48, 102)
    # (b) what happens to the 3 opponents and 3 own aircraft per battle
    cats = (("shot", "#334155", None, tr("shot down", "격추됨")), ("crash", "#94A3B8", "/////", tr("crashed", "추락")),
            ("alive", LIGHT, None, tr("survived", "생존")))
    rows = []
    for team, lab in (("opp", tr("opponents", "상대")), ("own", tr("own", "우리"))):
        for mode, ml in (("off", tr("off", "없음")), ("plan", tr("plan", "계획"))):
            d = pb[pb["mode"] == mode]
            if team == "opp":
                shot, crash = d.opp_shot_by_us.mean(), d.opp_self_crash.mean()
            else:
                shot, crash = d.own_shot_down.mean(), d.own_self_crash.mean()
            rows.append((f"{lab} · {ml}", shot, crash, 3 - shot - crash, mode))
    for j, (lab, shot, crash, alive, mode) in enumerate(rows):
        y = j + (0.35 if j >= 2 else 0)
        left = 0.0
        for (k, col, hatch, _), v in zip(cats, (shot, crash, alive)):
            a2.barh(y, v, left=left, height=0.62, color=col, hatch=hatch, edgecolor="white", lw=0.8, zorder=2)
            if v >= 0.32:
                a2.text(left + v / 2, y, f"{v:.2f}", ha="center", va="center", fontsize=FS["small"] if W == style.WIDTHS["rlj"] else 6.4, color=text_on(col) if not hatch else C["ink"],
                        zorder=4, bbox=dict(boxstyle="square,pad=0.08", fc=col, ec="none") if hatch else None)
            left += v
    a2.set_yticks([j + (0.35 if j >= 2 else 0) for j in range(len(rows))])
    a2.set_yticklabels([r[0] for r in rows])
    a2.set_ylim(len(rows) - 0.3 + 0.35, -0.6)
    a2.set_xlim(0, 3)
    a2.set_xticks([0, 1, 2, 3])
    a2.tick_params(axis="y", length=0)
    a2.set_xlabel(tr("aircraft per battle (of 3), mean of 1,600 battles", "판당 기체 (3대 중), 1,600판 평균"), fontsize=FS["small"])
    panel(a2, "b", tr("aircraft accounting", "기체 회계"))
    h1, l1 = a1.get_legend_handles_labels()
    hs = h1 + [patch_handle(c[3], c[1], c[2]) for c in cats]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, fontsize=FS["legend"])
    return fig


# =============================================================================================== training changes
def fig_training_changes(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    pcm = csv("train_per_commander.csv")
    tp = csv("train_paired.csv")
    ts = csv("train_same_seed.csv")
    conds = (("T1_3", tr("Table I 3v3 (JAX)", "Table I 3대3 (JAX)")), ("T1_10", tr("Table I 10v10 (JAX)", "Table I 10대10 (JAX)")),
             ("JSB_3", tr("Table I 3v3 (JSBSim)", "Table I 3대3 (JSBSim)")), ("IMP_condopp", tr("rule-based opponent", "규칙 기반 상대")),
             ("XP_heldout", tr("cross-play, held-out", "교차 대전, 보류 상대")), ("AMMO_3", tr("unlimited ammo, 3v3", "탄약 무제한, 3대3")),
             ("IMP_safe_shield_geo", tr("with all three devices", "장치 셋 다 사용")))
    arms = (("ftpool", "ftctrl", "paired", tr("B1 opponent pool\nvs paired control", "B1 상대 풀\n대 짝 대조군")),
            ("obs", "base", "same", tr("B2 extra observations\nvs same-seed baseline", "B2 관측 보강\n대 같은 시드 기준")),
            ("tgt", "base", "same", tr("B4 target selection\nvs same-seed baseline", "B4 목표 선택\n대 같은 시드 기준")),
            ("ftctrlh", "ftctrl", "paired", tr("long battles\nvs paired control", "긴 전투\n대 짝 대조군")))
    if narrow:
        fig, axs = plt.subplots(2, 2, figsize=(W, 4.4), sharey=True, sharex=True)
        axs = axs.ravel()
    else:
        fig, axs = plt.subplots(1, 4, figsize=(W, 2.6), sharey=True, sharex=True)
    for pi, (arm, ref, kind, ttl) in enumerate(arms):
        a_ = axs[pi]
        for j, (c, _) in enumerate(conds):
            a = pcm[(pcm.arm == arm) & (pcm.condition == c)].set_index("seed").win
            b = pcm[(pcm.arm == ref) & (pcm.condition == c)].set_index("seed").win
            seeds = sorted(set(a.index) & set(b.index))
            if kind == "paired":
                r = tp[(tp.arm == arm) & (tp.condition == c) & (tp.metric == "win")]
                k = int(r.k.iloc[0]) if not r.empty else len(seeds)
                seeds = seeds[:k]
            d = np.array([a[s] - b[s] for s in seeds])
            if len(d) == 0:
                continue
            a_.scatter(d, np.full(len(d), j) + np.linspace(-0.12, 0.12, len(d)), s=7, color=OFF, edgecolors="none", zorder=2)
            a_.plot(d.mean(), j, marker="D", ms=4.6, mfc=C["spo"], mec="white", mew=0.5, ls="none", zorder=3)
        a_.axvline(0, color=C["muted"], lw=0.7, zorder=1)
        a_.set_yticks(range(len(conds)))
        a_.set_yticklabels([c[1] for c in conds], fontsize=FS["tick"] - (0.4 if narrow else 0))
        a_.set_ylim(len(conds) - 0.5, -0.5)
        a_.set_xlim(-30, 30)
        a_.tick_params(axis="y", length=0)
        grid(a_, "x")
        a_.set_title(f"({'abcd'[pi]}) " + ttl, loc="left", fontsize=FS["small"] + 0.3, fontweight="bold", linespacing=1.05)
        if not narrow or pi >= 2:
            a_.set_xlabel(tr("difference (pp)", "차이 (pp)"))
    hs = [mk_handle(tr("one seed (pair)", "시드 하나 (쌍)"), OFF, "o", ms=3.5), mk_handle(tr("mean over seeds", "시드 평균"), C["spo"], "D")]
    fig.legend(handles=hs, loc="outside lower center", ncol=2, fontsize=FS["legend"])
    return fig


# =============================================================================================== safer skills
def fig_safe_skills(W, lang):
    tr = Tr(lang)
    narrow = is_narrow(W)
    ss = csv("safe_skill_1v1.csv")
    cd = csv("crash_diagnosis.csv").set_index("key")
    if narrow:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 3.9))
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": (1.15, 1)})
    rows = [(sk, af) for sk in ("attack", "engage", "defend") for af in ("F-16", "A-4")]
    skl = {"attack": tr("attack", "공격"), "engage": tr("engage", "추적"), "defend": tr("defend", "회피")}
    for j, (sk, af) in enumerate(rows):
        o = ss[(ss.skill == sk) & (ss.airframe == af) & (ss.variant == "orig")].crash_pct
        s = ss[(ss.skill == sk) & (ss.airframe == af) & (ss.variant == "lf2alt")].crash_pct
        if o.empty or s.empty:
            continue
        o, s = float(o.iloc[0]), float(s.iloc[0])
        a1.annotate("", xy=(s, j), xytext=(o, j), arrowprops=dict(arrowstyle="-|>", color=C["muted"], lw=0.9, mutation_scale=7, shrinkA=3, shrinkB=3))
        a1.plot(o, j, marker="o", ms=5, mfc=OFF, mec="white", mew=0.5, ls="none", zorder=3)
        a1.plot(s, j, marker="s", ms=5, mfc=C["safe"], mec="white", mew=0.5, ls="none", zorder=3)
        a1.text(max(o, s) + 2.5, j, f"{o:.0f} → {s:.0f}", fontsize=6.6, va="center")
    a1.set_yticks(range(len(rows)))
    a1.set_yticklabels([f"{skl[sk]} · {af}" for sk, af in rows])
    a1.set_ylim(len(rows) - 0.5, -0.5)
    a1.set_xlim(0, 92)
    a1.tick_params(axis="y", length=0)
    grid(a1, "x")
    a1.set_xlabel(tr("episodes ending in an own crash (%)", "자기 추락으로 끝난 에피소드 (%)"), fontsize=FS["small"])
    panel(a1, "a", tr("300 s one-on-one vs L4 league", "300초 1대1, L4 리그 상대"))
    # (b) always-attack rule in 3v3 with the skill variants
    vs = (("gpu_attack_runs_v4_3v3", tr("original skills", "원래 스킬"), OFF, None),
          ("gpu_attack_lf2lib_lf2_cf16cA4_3v3", tr("safe attack, no altitude term", "안전 공격, 고도 항 없음"), "#86C79E", None),
          ("gpu_attack_lf2lib_lf2alt_cf16cA4_3v3", tr("safe attack + altitude term", "안전 공격 + 고도 항"), C["safe"], None))
    for j, (k, lab, col, _) in enumerate(vs):
        r = cd.loc[k]
        a2.barh(j, r.own_self_crash_per_battle, height=0.58, color=col, zorder=2)
        a2.text(r.own_self_crash_per_battle + 0.03, j, tr(f"{r.own_self_crash_per_battle:.2f}  (W/D/L {r.win_pct:g}/{r.draw_pct:g}/{r.loss_pct:g})",
                                                          f"{r.own_self_crash_per_battle:.2f}  (승/무/패 {r.win_pct:g}/{r.draw_pct:g}/{r.loss_pct:g})"),
                va="center", fontsize=6.6)
    a2.set_yticks(range(len(vs)))
    a2.set_yticklabels([v[1] for v in vs])
    a2.set_ylim(len(vs) - 0.5, -0.5)
    a2.set_xlim(0, 2.9)
    a2.tick_params(axis="y", length=0)
    grid(a2, "x")
    a2.set_xlabel(tr("own self-crashes per 3v3 battle (always-attack rule)", "3대3 판당 자기 추락 ('항상 공격' 규칙)"), fontsize=FS["small"])
    panel(a2, "b", tr("team battles, JAX, 1000", "팀 전투, JAX 1000판"))
    fig.legend(handles=[mk_handle(tr("original L4 skill", "원래 L4 스킬"), OFF, "o"),
                        mk_handle(tr("+ altitude term, 300 s fine-tune (lf2alt)", "+ 고도 항, 300초 미세조정 (lf2alt)"), C["safe"], "s")],
               loc="outside lower center", ncol=2 if not narrow else 1, fontsize=FS["legend"])
    return fig


# =============================================================================================== key results at a glance
def fig_key_results(W, lang, slide=False):
    tr = Tr(lang)
    narrow = is_narrow(W) and not slide
    sc = 1.0 if not slide else 1.9
    fs = csv("t1_family_summary.csv")
    sp = csv("t1_spo_vs_ppo.csv")
    s2 = csv("s2s_summary.csv").set_index("subset").loc["commanders"]
    pl = js("plan_summary.json")["jsbsim_main"]
    dvj = csv("dev_family_jsbsim.csv").set_index(["group", "condition"])
    if slide:
        fig = plt.figure(figsize=(13.333, 7.5))
        gs = fig.add_gridspec(2, 2, hspace=0.08, wspace=0.06)
    elif narrow:
        fig = plt.figure(figsize=(W, 6.2))
        gs = fig.add_gridspec(4, 1, height_ratios=(1.1, 0.62, 1.0, 1.0))
    else:
        fig = plt.figure(figsize=(W, 4.3))
        gs = fig.add_gridspec(2, 2, height_ratios=(1, 1))
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0] if narrow else gs[0, 1])
    ax3 = fig.add_subplot(gs[2, 0] if narrow else gs[1, 0])
    ax4 = fig.add_subplot(gs[3, 0] if narrow else gs[1, 1])
    f_t, f_l, f_s = FS["title"] * sc, FS["label"] * sc, FS["small"] * sc
    # (1) Table I
    x = np.arange(3)
    m = [fs[(fs.group == "SPO_ALL28") & (fs.sim == "jsbsim") & (fs["size"] == n)].iloc[0] for n in SIZES]
    ax1.bar(x, [r.win_mean for r in m], width=0.52, color=C["spo"], zorder=2)
    ax1.errorbar(x, [r.win_mean for r in m], yerr=[[r.win_mean - r.win_min for r in m], [r.win_max - r.win_mean for r in m]],
                 fmt="none", ecolor=C["ink"], elinewidth=0.9 * sc, capsize=2.5 * sc, zorder=3)
    for i, (r, p) in enumerate(zip(m, (90, 87, 83))):
        ax1.plot([i - 0.34, i + 0.34], [p, p], color=C["paper"], ls=(0, (4, 2)), lw=1.2 * sc, zorder=4)
        ax1.text(i, 52, f"{r.win_mean:.0f}", fontsize=f_s, color="white", ha="center", va="bottom", zorder=5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([tr.size(n) for n in SIZES], fontsize=f_l)
    ax1.set_ylim(50, 101)
    ax1.tick_params(labelsize=f_s)
    ax1.set_ylabel(tr("win rate (%)", "승률 (%)"), fontsize=f_l)
    ax1.set_title(tr("Table I (JSBSim): 28 seeds vs paper" if narrow else "Table I in JSBSim: 28 seeds (range) vs paper (dashed)",
                     "JSBSim Table I: 시드 28개(범위) 대 논문(점선)"), loc="left", fontsize=f_t, fontweight="bold")
    grid(ax1, "y")
    # (2) equivalence: a hero number
    ax2.axis("off")
    ax2.text(0.0, 0.62, f"{fmt(s2.mean_diff_pp, 2)} pp", fontsize=(24 if not narrow else 20) * sc, fontweight="bold", color=C["ink"],
             transform=ax2.transAxes, va="center")
    ax2.text(0.0, 0.18, tr(f"JSBSim − JAX win rate, {int(s2.pairs)} commander-size pairs\n90% CI within ±{s2.tost_margin_pp:.2f} pp; χ² p = {s2.chi2_p:.2f}",
                           f"JSBSim − JAX 승률 차, 지휘관-크기 {int(s2.pairs)}쌍\n90% CI가 ±{s2.tost_margin_pp:.2f} pp 안; χ² p = {s2.chi2_p:.2f}"),
             fontsize=f_s * 1.05, color=C["muted"], transform=ax2.transAxes, va="center", linespacing=1.25)
    ax2.set_title(tr("JAX port ≡ JSBSim (statistically)" if narrow else "the JAX port is statistically equivalent to JSBSim",
                     "JAX 이식은 JSBSim과 통계적으로 동등"), loc="left", fontsize=f_t, fontweight="bold")
    # (3) MA-SPO - MA-PPO
    d = [sp[(sp.scope == "ALL") & (sp.sim == "jsbsim") & (sp["size"] == n)].iloc[0] for n in SIZES]
    ax3.bar(x, [r.diff_pp for r in d], width=0.52, color=C["spo"], zorder=2)
    ax3.errorbar(x, [r.diff_pp for r in d], yerr=[[r.diff_pp - r.ci95_lo for r in d], [r.ci95_hi - r.diff_pp for r in d]], fmt="none",
                 ecolor=C["ink"], elinewidth=0.9 * sc, capsize=2.5 * sc, zorder=3)
    for i, (r, p) in enumerate(zip(d, (2, 5, 3))):
        ax3.plot([i - 0.34, i + 0.34], [p, p], color=C["paper"], ls=(0, (4, 2)), lw=1.2 * sc, zorder=4)
        ax3.text(i, r.ci95_hi + 0.8, sgn(r.diff_pp), fontsize=f_s, ha="center", va="bottom")
    ax3.set_xticks(x)
    ax3.set_xticklabels([tr.size(n) for n in SIZES], fontsize=f_l)
    ax3.set_ylim(0, 27)
    ax3.tick_params(labelsize=f_s)
    ax3.set_ylabel(tr("MA-SPO − MA-PPO (pp)", "MA-SPO − MA-PPO (pp)"), fontsize=f_l)
    ax3.set_title(tr("MA-SPO − MA-PPO (28 vs 28, JSBSim)" if narrow else "MA-SPO beats MA-PPO (28 vs 28, JSBSim, 95% CI)",
                     "MA-SPO − MA-PPO (28 대 28, JSBSim)" if narrow else "MA-SPO가 MA-PPO보다 높다 (28 대 28, JSBSim, 95% CI)"),
                  loc="left", fontsize=f_t, fontweight="bold")
    grid(ax3, "y")
    # (4) beyond reproduction
    bars = ((tr("no\naddition", "추가\n없음"), dvj.loc[("ALL", "shield")].none, OFF),
            (tr("safety\ndevices", "안전\n장치"), dvj.loc[("ALL", "safe_shield_geo")].shield, C["shield"]),
            (tr("no\naddition*", "추가\n없음*"), pl["off"], OFF),
            (tr("rollout\nplanner*", "롤아웃\n계획*"), pl["plan"], C["planner"]))
    xb = np.array([0, 1, 2.4, 3.4])
    for xi, (lab, v, col) in zip(xb, bars):
        ax4.bar(xi, v, width=0.7, color=col, zorder=2)
        ax4.text(xi, v + 1, r1h(v), ha="center", va="bottom", fontsize=f_s)
    paper_hline(ax4, 90, lw=1.2 * sc)
    ax4.set_xticks(xb)
    ax4.set_xticklabels([b[0] for b in bars], fontsize=f_s * (0.95 if narrow else 1.0))
    ax4.set_ylim(50, 106)
    ax4.tick_params(labelsize=f_s)
    ax4.set_ylabel(tr("3v3 win (%, JSBSim)", "3대3 승률 (%, JSBSim)"), fontsize=f_l)
    ax4.set_title(tr("beyond reproduction: 16 commanders" if narrow else "beyond reproduction: no retraining, 16 commanders",
                     "재현 너머: 재학습 없이, 지휘관 16개"), loc="left", fontsize=f_t, fontweight="bold")
    note = tr("dashed: the paper's values; *first 100 of the 300 battles;\nthe planner uses the full state and the simulator as its model",
              "점선: 논문 값; *300판 중 처음 100판;\n계획은 전체 상태와 시뮬레이터를 모델로 사용")
    ax4.set_xlabel(note, fontsize=f_s * 0.92, color=C["muted"], linespacing=1.15)
    grid(ax4, "y")
    if slide:
        for a_ in (ax1, ax3, ax4):
            for sp_ in a_.spines.values():
                sp_.set_linewidth(1.0)
    return fig


def extra_key_results(lang):
    """16:9 slide variant with Pretendard (both languages)"""
    setup(lang, slide=True)
    fig = fig_key_results(13.333, lang, slide=True)
    save(fig, "key_results", lang, "slide")


# =============================================================================================== failure decomposition (unit B / RLJ)
def _cmd_label(update, seed):
    return ("P" if update == "public" else "R") + str(int(seed))


def fig_failure(W, lang):
    """28 paper-protocol MA-SPO commanders, JSBSim Table I 3v3 (300 battles each): (a) own aircraft lost per battle split into
    self-crashes and shot down, one row per commander sorted by win rate; (b) win rate vs own self-crashes per battle;
    (c) win rate vs own aircraft shot down per battle (least-squares lines, Pearson r)."""
    tr = Tr(lang)
    narrow = is_narrow(W)
    cw = csv("crash_vs_win.csv")
    d = cw[(cw.algo == "MA-SPO") & (cw.sim == "jsbsim") & (cw["size"] == 3)].copy().sort_values("win_pct", ascending=False)
    d["label"] = [_cmd_label(u, s) for u, s in zip(d["update"], d.seed)]
    n = len(d)
    if narrow:
        fig = plt.figure(figsize=(W, 7.0))
        gs = fig.add_gridspec(2, 2, height_ratios=(2.1, 1))
        a1 = fig.add_subplot(gs[0, :])
        a2 = fig.add_subplot(gs[1, 0])
        a3 = fig.add_subplot(gs[1, 1], sharey=a2)
    else:
        fig = plt.figure(figsize=(W, 3.5))
        gs = fig.add_gridspec(2, 2, width_ratios=(1.2, 1), hspace=0.12)
        a1 = fig.add_subplot(gs[:, 0])
        a2 = fig.add_subplot(gs[0, 1])
        a3 = fig.add_subplot(gs[1, 1], sharey=a2)
    ys = np.arange(n)
    sc, sd_ = d.own_self_crash_per_battle.values, d.own_shot_down_per_battle.values
    a1.barh(ys, sc, color="#94A3B8", hatch="/////", edgecolor="white", lw=0.5, height=0.74, zorder=2,
            label=tr("self-crash (altitude band, map edge, 9 g)", "자기 추락(고도 한계, 지도 경계, 9 g)"))
    a1.barh(ys, sd_, left=sc, color="#334155", edgecolor="white", lw=0.5, height=0.74, zorder=2, label=tr("shot down", "격추됨"))
    for y, (w, tot) in enumerate(zip(d.win_pct, sc + sd_)):
        a1.text(tot + 0.03, y, f"{w:.0f}", va="center", ha="left", fontsize=6.0, color=C["muted"])
    a1.set_yticks(ys)
    a1.set_yticklabels(d.label, fontsize=6.0)
    a1.set_ylim(n - 0.4, -0.6)
    a1.tick_params(axis="y", length=0)
    a1.set_xlim(0, 2.25)
    a1.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    a1.set_xlabel(tr("own aircraft lost per 3v3 battle (of 3); number = win rate (%)", "3대3 판당 우리 손실 (3대 중); 숫자 = 승률 (%)"),
                  fontsize=FS["small"])
    grid(a1, "x")
    panel(a1, "a", tr("28 commanders, JSBSim, sorted by win rate", "지휘관 28개, JSBSim, 승률 순"))
    share = sc.sum() / (sc.sum() + sd_.sum()) * 100
    a1.text(0.98, 0.985, tr(f"self-crashes = {share:.0f}% of own losses", f"자기 추락 = 우리 손실의 {share:.0f}%"), transform=a1.transAxes,
            ha="right", va="top", fontsize=FS["small"])
    for ax, xcol, let, xl in ((a2, "own_self_crash_per_battle", "b", tr("own self-crashes per battle", "판당 자기 추락")),
                              (a3, "own_shot_down_per_battle", "c", tr("own aircraft shot down per battle", "판당 격추당한 우리 기체"))):
        x, y = d[xcol].values, d.win_pct.values
        for upd, mk in (("public", "o"), ("rllib", "s")):
            m = (d["update"] == upd).values
            ax.scatter(x[m], y[m], s=14, marker=mk, color=C["spo"], edgecolors="white", linewidths=0.4, zorder=3,
                       label=tr("public-code update", "공개 코드식") if upd == "public" else tr("RLlib-style update", "RLlib식"))
        k, b0 = np.polyfit(x, y, 1)
        xx = np.array([x.min(), x.max()])
        ax.plot(xx, k * xx + b0, color=C["muted"], lw=0.9, zorder=2)
        r = np.corrcoef(x, y)[0, 1]
        ax.text(0.97, 0.93, f"r = {fmt(r, 2)}" + (tr(f"\n{fmt(k, 0)} pp per crash", f"\n추락 1대당 {fmt(k, 0)} pp") if let == "b" else ""),
                transform=ax.transAxes, ha="right", va="top", fontsize=FS["small"], linespacing=1.15)
        ax.set_xlabel(xl, fontsize=FS["small"])
        grid(ax, "y")
        panel(ax, let, tr("JSBSim 3v3", "JSBSim 3대3"))
    a2.set_ylabel(tr("win rate (%)", "승률 (%)"))
    a2.set_ylim(55, 100)
    a3.set_ylabel(tr("win rate (%)", "승률 (%)"))
    a3.set_xlim(0.3, 0.6)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    fig.legend(handles=h1 + h2, loc="outside lower center", ncol=4 if not narrow else 2, fontsize=FS["legend"])
    return fig


# =============================================================================================== devices: variance removed (unit B / RLJ)
def fig_devices_variance(W, lang):
    """Observed win-rate spread with devices and gains versus baseline self-crashes. (a) Win rate of each of the 16 commanders (JAX, same
    500 battles) with no device, shield, safe attack skill and all three devices; the between-commander SD shrinks.
    (b) Gain of all three devices vs the commander's self-crash rate without devices, JAX and JSBSim (least squares, Pearson r)."""
    tr = Tr(lang)
    narrow = is_narrow(W)
    dj = csv("dev_per_commander_jax.csv")
    dj = dj[~dj.tag.str.startswith("shield_rllib")]
    ds = recover_jsbsim_wins(csv("dev_per_commander_jsbsim.csv"))
    conds = (("none", OFF, "o", tr("no device", "장치 없음")), ("shield_own", C["shield"], "o", tr("shield", "방패")),
             ("safe_own", C["safe"], "s", tr("safe attack skill", "안전 공격 스킬")),
             ("safe_shield_geo", C["ink"], "D", tr("all three devices", "세 장치 모두")))
    if narrow:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 4.6))
    else:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw={"width_ratios": (1.15, 1)})
    rng = np.random.default_rng(3)
    for i, (c, col, mk, lab) in enumerate(conds):
        v = dj[dj.condition == c].set_index("commander").win_pct
        v = v.values
        a1.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=13, marker=mk, color=col, edgecolors="white", linewidths=0.4, zorder=3, label=lab)
        m, s = v.mean(), v.std(ddof=1)
        a1.plot([i - 0.26, i + 0.26], [m, m], color=C["ink"], lw=1.3, zorder=4)
        a1.text(i, 56.5, tr(f"SD {s:.1f} pp", f"SD {s:.1f} pp"), ha="center", va="bottom", fontsize=FS["small"])
    a1.set_xticks(range(len(conds)))
    a1.set_xticklabels([c[3].replace(" ", "\n", 1) if len(c[3]) > 12 else c[3] for c in conds], fontsize=FS["tick"])
    a1.set_xlim(-0.55, len(conds) - 0.45)
    a1.set_ylim(55, 101)
    a1.set_ylabel(tr("Table I 3v3 win rate (%, JAX)", "Table I 3대3 승률 (%, JAX)"))
    a1.tick_params(axis="x", length=0)
    grid(a1, "y")
    panel(a1, "a", tr("16 commanders, same 500 battles; bar = mean", "지휘관 16개, 같은 500판; 선 = 평균"))
    # (b) gain vs baseline self-crash rate
    j0 = dj[dj.condition == "none"].set_index("commander")
    j3 = dj[dj.condition == "safe_shield_geo"].set_index("commander")
    gj = (j3.win_pct - j0.win_pct).reindex(j0.index)
    cj = j0.own_self_crash_per_battle
    s3 = ds[ds.condition == "safe_shield_geo"].set_index("commander")
    gs_ = 100 * (s3.wins_device - s3.wins_none) / s3.battles
    cs = s3.own_crash_none
    for x, y, col, mk, lab in ((cj.values, gj.values, C["jax"], "o", tr("JAX (500 battles)", "JAX (500판)")),
                               (cs.values, gs_.values, C["jsbsim"], "s", tr("JSBSim (300 battles)", "JSBSim (300판)"))):
        a2.scatter(x, y, s=14, marker=mk, color=col, edgecolors="white", linewidths=0.4, zorder=3, label=lab)
        k, b0 = np.polyfit(x, y, 1)
        xx = np.array([x.min(), x.max()])
        a2.plot(xx, k * xx + b0, color=col, lw=0.9, zorder=2, alpha=0.8)
    rj, rs = np.corrcoef(cj, gj)[0, 1], np.corrcoef(cs, gs_)[0, 1]
    a2.text(0.03, 0.95, tr(f"r = {rj:.2f} (JAX), {rs:.2f} (JSBSim)", f"r = {rj:.2f} (JAX), {rs:.2f} (JSBSim)"), transform=a2.transAxes,
            ha="left", va="top", fontsize=FS["small"])
    a2.set_xlabel(tr("own self-crashes per battle without devices", "장치 없을 때 판당 자기 추락"), fontsize=FS["small"])
    a2.set_ylabel(tr("gain of all three devices (pp)", "세 장치의 승률 이득 (pp)"))
    a2.set_xlim(0.25, 1.35)
    a2.set_ylim(0, 36)
    grid(a2, "y")
    panel(a2, "b", tr("gain vs. baseline self-crashes", "약한 지휘관일수록 더 오른다"))
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    fig.legend(handles=h1 + h2, loc="outside lower center", ncol=6 if not narrow else 3, fontsize=FS["legend"])
    return fig


FIGS = {"devices": fig_devices, "ensemble": fig_ensemble, "planner": fig_planner, "training_changes": fig_training_changes,
        "safe_skills": fig_safe_skills, "key_results": fig_key_results, "failure": fig_failure,
        "devices_variance": fig_devices_variance}
EXTRA = {"key_results": extra_key_results}
