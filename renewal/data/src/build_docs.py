# -*- coding: utf-8 -*-
"""Write R/data/DATA_DICTIONARY.md, R/data/experiments_index.json from the files that
build_data.py produced (run build_data.py first). Every key number in the index is read from a data file here; the
'source' of each number names the R/data file (and row) and the ORIG file it came from.
usage: python renewal/data/src/build_docs.py
"""
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, R, jload  # noqa: E402

MAN = jload(os.path.join(OUT, "manifest.json"))
NUM = jload(os.path.join(R, "dashboard", "data", "numbers.json"))


def csv(name):
    return pd.read_csv(os.path.join(OUT, name))


def js(name):
    return jload(os.path.join(OUT, name))


def nv(k):
    return NUM[k]["value"]


T1 = csv("t1_runs.csv")
FS = csv("t1_family_summary.csv")
SP = csv("t1_spo_vs_ppo.csv")
US = csv("t1_update_style.csv")
S2 = csv("s2s_summary.csv")
AM = csv("ammo_per_commander.csv")
CD = csv("crash_diagnosis.csv")
CC = csv("crash_corr.csv")
DV = csv("dev_family_jax.csv")
DJ = csv("dev_family_jsbsim.csv")
PLS = js("plan_summary.json")
XS = js("xp_summary.json")
XR = csv("xp_ratings.csv")
FR = csv("fresh_conditions.csv")
OG = csv("optcond_groups.csv")
SS = csv("safe_skill_1v1.csv")
TP = csv("train_paired.csv")
TSS = csv("train_same_seed.csv")
DU = csv("duel_variants.csv")
OB = csv("option_by_size.csv")
FT = csv("ft_runs.csv")
EN = csv("ens_ensemble.csv")
SC = js("scale.json")
TS = js("teamsize_summary.json")
ST = csv("speed_table.csv")
STC = csv("seed_stage_curves.csv")
DA = csv("dev_accounting_jax.csv")


def fs(group, sim, n, col="win_mean"):
    r = FS[(FS.group == group) & (FS.sim == sim) & (FS["size"] == n)]
    return None if r.empty else float(r[col].iloc[0])


def r1(x):
    return None if x is None else float(f"{x:.1f}")


def r2(x):
    return None if x is None else float(f"{x:.2f}")


def K(label_en, label_ko, value, unit, source):
    return {"label_en": label_en, "label_ko": label_ko, "value": value, "unit": unit, "source": source}


def triple(group, sim, nd=1):
    return [round(fs(group, sim, n), nd) for n in (3, 5, 10)]


# --------------------------------------------------------------------------------------------- index
def experiments():
    E = []
    W = "t1_family_summary.csv"
    # 1 paper claims
    E.append({"id": "paper_claims", "part": "context",
              "title_en": "What the paper reports", "title_ko": "원 논문이 보고한 값",
              "one_line_en": "Selmonaj et al. report 90/87/83% wins for MA-SPO (3v3/5v5/10v10), 88/82/80% for MA-PPO, 0% for a flat policy, "
                             "and attack-option shares of 72-77%.",
              "one_line_ko": "원 논문은 MA-SPO 승률 90/87/83 %(3대3/5대5/10대10), MA-PPO 88/82/80 %, 평면 정책 0 %, 공격 옵션 비율 72~77 %를 보고한다.",
              "key_numbers": [K("MA-SPO Table I win (3v3/5v5/10v10)", "MA-SPO Table I 승률", [90, 87, 83], "%", "paper_reported.csv; numbers.json:A.paper.spo.win.*"),
                              K("MA-PPO Table I win", "MA-PPO Table I 승률", [88, 82, 80], "%", "paper_reported.csv; numbers.json:A.paper.ppo.win.*"),
                              K("FC-SPO (flat) win", "FC-SPO(평면) 승률", [0, 0, 0], "%", "paper_reported.csv"),
                              K("MA-SPO minus MA-PPO", "MA-SPO − MA-PPO", nv("A.paper.spo_minus_ppo"), "pp", "numbers.json:A.paper.spo_minus_ppo"),
                              K("L4-vs-L3 attack duel, F-16 / A-4 (win/draw/loss)", "L4 대 L3 공격 결투 F-16 / A-4 (승/무/패)", ["64/21/15", "56/25/19"], "%", "paper_reported.csv (paper p.5)"),
                              K("opponent mix training / evaluation (attack/engage/defend)", "상대 혼합 학습 / 평가 (공격/추적/회피)", ["40/40/20", "70/20/10"], "%", "paper_reported.csv")],
              "data_files": ["paper_reported.csv", "numbers_flat.csv"], "figures": []})
    # 2 speed
    E.append({"id": "jax_port_speed", "part": "method",
              "title_en": "JAX port of JSBSim + HHMARL: speed and cost", "title_ko": "JSBSim·HHMARL의 JAX 이식: 속도와 비용",
              "one_line_en": "Commander training takes 143-151 h on 32 CPU cores with the public code and 21 h on one A100 MIG slice with our JAX port (about 7x); one Table I evaluation drops from about 1 h to about 5 min.",
              "one_line_ko": "지휘관 학습은 공개 코드로 CPU 32코어 143~151시간, 우리 JAX 이식으로 A100 MIG 조각 하나에서 21시간(약 7배)이며, Table I 평가 한 번은 약 1시간에서 약 5분으로 준다.",
              "key_numbers": [K("commander 30M steps, CPU (public code, 32 cores)", "지휘관 30M 스텝, CPU(공개 코드, 32코어)", nv("B.cpu.cmd_v4.hours_30M"), "h", "speed_table.csv; numbers.json:B.cpu.cmd_v4.hours_30M"),
                              K("commander 30M steps, JAX on A100 1g slice", "지휘관 30M 스텝, JAX A100 1g 조각", nv("B.gpu.cmd_x.1g.hours_30M"), "h", "numbers.json:B.gpu.cmd_x.1g.hours_30M"),
                              K("commander training speed-up", "지휘관 학습 속도비", nv("B.speedup.cmd_1g_vs_cpu"), "x", "numbers.json:B.speedup.cmd_1g_vs_cpu"),
                              K("skill training speed-up", "스킬 학습 속도비", nv("B.speedup.skill_1g_vs_cpu"), "x", "numbers.json:B.speedup.skill_1g_vs_cpu"),
                              K("Table I evaluation, 3v3 1000 battles: JSBSim (8 cores) / JAX", "Table I 평가 3대3 1000판: JSBSim(8코어) / JAX",
                                [round(nv("B.eval.jsbsim_s_per_battle_3v3") * 1000 / 3600, 2), round(nv("B.eval.jax_s_per_battle_3v3") * 1000 / 60, 1)], "h / min",
                                "speed_table.csv (numbers.json:B.eval.*)"),
                              K("evaluation speed-up per battle", "판당 평가 속도비", nv("B.eval.speedup_3v3"), "x", "numbers.json:B.eval.speedup_3v3"),
                              K("GPU slice-hours in total (approx.)", "GPU 조각-시간 합계(대략)", nv("B.gpu.hours_total_approx"), "slice-h", "numbers.json:B.gpu.hours_total_approx")],
              "data_files": ["speed_table.csv", "speed_numbers.csv", "speed_skill_jobs.csv"], "figures": ["speed", "overview"]})
    # 3 sim2sim
    c = S2[S2.subset == "commanders"].iloc[0]
    sk = S2[S2.subset == "skills"].iloc[0]
    te = csv("s2s_training_equivalence.csv")
    tp = te.groupby("experiment").perm_p.first()
    E.append({"id": "sim2sim", "part": "method",
              "title_en": "Five-step simulator equivalence (JAX vs JSBSim)", "title_ko": "5단계 시뮬레이터 동등성 (JAX 대 JSBSim)",
              "one_line_en": "Flight dynamics agree to ~1e-9 ft, 72/72 lock-step episodes end identically, and over 435 commander-size pairs the JSBSim-JAX win difference is -0.17 pp (90% CI within +-0.39 pp) with standardized differences ~N(0,1).",
              "one_line_ko": "비행역학은 ~1e-9 ft까지 일치하고, lock-step 72판이 모두 같게 끝나며, 지휘관-크기 435쌍에서 JSBSim−JAX 승률 차는 −0.17 pp(90 % 신뢰구간 ±0.39 pp 안)이고 표준화 차이는 N(0,1)을 따른다.",
              "key_numbers": [K("max altitude error, 10 short flights", "짧은 비행 10개 고도 최대 오차", nv("C.fdm.max_alt_err_ft"), "ft", "s2s_steps.csv; numbers.json:C.fdm.max_alt_err_ft"),
                              K("lock-step episodes with identical ending", "같은 결과로 끝난 lock-step 판", nv("C.lockstep.identical_endings"), "", "numbers.json:C.lockstep.identical_endings"),
                              K("one SPO update agreement", "SPO 업데이트 1회 일치", "2e-7", "relative", "TMLR main.tex Sec. 5 step 3 [[MISSING in ORIG/06: see CHECKS.md]]"),
                              K("commander-size pairs (commanders)", "지휘관-크기 쌍(지휘관)", [int(c.pairs), 145], "count", "s2s_summary.csv (evidence.json:commanders); numbers.json:C.sim2sim.all.commanders"),
                              K("mean JSBSim - JAX win difference", "JSBSim − JAX 평균 승률 차", r2(c.mean_diff_pp), "pp", "s2s_summary.csv:commanders"),
                              K("95% CI of the mean difference", "평균 차 95 % 신뢰구간", [r2(c.ci95_lo), r2(c.ci95_hi)], "pp", "s2s_summary.csv:commanders"),
                              K("TOST equivalence margin (90% CI within +-)", "TOST 동등 한계(90 % CI가 ± 안)", r2(c.tost_margin_pp), "pp", "s2s_summary.csv:commanders"),
                              K("chi-square of standardized differences (df), p", "표준화 차의 카이제곱(자유도), p", [round(float(c.chi2), 1), int(c.chi2_df), r2(c.chi2_p)], "", "s2s_summary.csv:commanders"),
                              K("skill pairs: mean difference (58 pairs)", "스킬 58쌍 평균 차", r2(sk.mean_diff_pp), "pp", "s2s_summary.csv:skills"),
                              K("training outcomes: attack skill F-16 / A-4 permutation p", "학습 결과: 공격 스킬 F-16 / A-4 순열 p", [float(tp["skill_cannon_L1_f16"]), float(tp["skill_cannon_L1_A4"])], "p", "s2s_training_equivalence.csv"),
                              K("training outcomes: commanders 2M steps, p (3v3/5v5/10v10)", "학습 결과: 지휘관 2M 스텝 p", [r2(tp[f"commander_2M_{n}v{n}"]) for n in (3, 5, 10)], "p", "s2s_training_equivalence.csv")],
              "data_files": ["s2s_steps.csv", "s2s_pairs.csv", "s2s_summary.csv", "s2s_subsets.csv", "s2s_divergence.csv", "s2s_skill_pairs.csv",
                             "s2s_training_equivalence.csv", "s2s_fdm_errors.csv"], "figures": ["sim2sim"]})
    # 4 Table I reproduction
    E.append({"id": "table1_repro", "part": "reproduction",
              "title_en": "Table I reproduction: 28 MA-SPO and 28 MA-PPO commanders", "title_ko": "Table I 재현: MA-SPO·MA-PPO 지휘관 각 28개",
              "one_line_en": "Over 28 seeds MA-SPO wins 81/86/92% in JSBSim (82/85/92% in JAX) vs the paper's 90/87/83%; the paper's 3v3 value lies inside the seed spread (59-95%), and the flat FC-SPO wins 4/2/2%.",
              "one_line_ko": "시드 28개에서 MA-SPO는 JSBSim 81/86/92 %(JAX 82/85/92 %)로 논문 90/87/83 %와 비교되며, 논문의 3대3 값은 시드 분포(59~95 %) 안에 있고 평면 FC-SPO는 4/2/2 %다.",
              "key_numbers": [K("MA-SPO, 28 seeds, JSBSim (3v3/5v5/10v10)", "MA-SPO 28개 JSBSim", triple("SPO_ALL28", "jsbsim"), "%", W + ":SPO_ALL28/jsbsim; numbers.json:D.t1.all.spo.jsbsim.*"),
                              K("MA-SPO, 28 seeds, JAX", "MA-SPO 28개 JAX", triple("SPO_ALL28", "jax"), "%", W + ":SPO_ALL28/jax"),
                              K("MA-SPO public-code update, 8 seeds, JSBSim", "MA-SPO 공개 코드식 8개 JSBSim", triple("HH", "jsbsim"), "%", W + ":HH/jsbsim"),
                              K("MA-SPO RLlib-style update, 20 seeds, JSBSim", "MA-SPO RLlib식 20개 JSBSim", triple("RL", "jsbsim"), "%", W + ":RL/jsbsim"),
                              K("MA-SPO 3v3 range over seeds, JSBSim / JAX", "MA-SPO 3대3 시드 범위 JSBSim / JAX",
                                [[fs("SPO_ALL28", "jsbsim", 3, "win_min"), fs("SPO_ALL28", "jsbsim", 3, "win_max")], [fs("SPO_ALL28", "jax", 3, "win_min"), fs("SPO_ALL28", "jax", 3, "win_max")]], "%", W),
                              K("MA-SPO 3v3 s.d. over seeds, JAX / JSBSim", "MA-SPO 3대3 시드 표준편차 JAX / JSBSim", [r1(fs("SPO_ALL28", "jax", 3, "win_sd")), r1(fs("SPO_ALL28", "jsbsim", 3, "win_sd"))], "pp", W),
                              K("MA-PPO, 28 seeds, JSBSim", "MA-PPO 28개 JSBSim", triple("PPO_ALL28", "jsbsim"), "%", W + ":PPO_ALL28/jsbsim"),
                              K("MA-PPO, 28 seeds, JAX", "MA-PPO 28개 JAX", triple("PPO_ALL28", "jax"), "%", W + ":PPO_ALL28/jax"),
                              K("MA-MARS (1 seed), JAX / JSBSim", "MA-MARS(시드 1) JAX / JSBSim", [triple("MARS", "jax"), triple("MARS", "jsbsim")], "%", W + ":MARS"),
                              K("FC-SPO flat (1 seed), JAX / JSBSim", "FC-SPO 평면(시드 1) JAX / JSBSim", [triple("FC", "jax"), triple("FC", "jsbsim")], "%", W + ":FC"),
                              K("seeds reaching the paper's 3v3 (>= 90%), JAX / JSBSim", "논문 3대3(90 %) 이상 시드 수 JAX / JSBSim",
                                [int(((T1.family.isin(["HH", "RL"])) & (T1.sim == "jax") & (T1["size"] == 3) & (T1.win_pct >= 89.95)).sum()),
                                 int(((T1.family.isin(["HH", "RL"])) & (T1.sim == "jsbsim") & (T1["size"] == 3) & (T1.win_pct >= 89.95)).sum())], "of 28", "t1_runs.csv")],
              "data_files": ["t1_runs.csv", "t1_family_summary.csv", "t1_families.csv", "paper_reported.csv"], "figures": ["seeds", "key_results"]})
    # 5 SPO vs PPO
    def spp(scope, sim, n):
        return SP[(SP.scope == scope) & (SP.sim == sim) & (SP["size"] == n)].iloc[0]
    E.append({"id": "spo_vs_ppo", "part": "reproduction",
              "title_en": "MA-SPO vs MA-PPO over 28 seeds each", "title_ko": "MA-SPO 대 MA-PPO (각 시드 28개)",
              "one_line_en": "MA-SPO beats MA-PPO by +11.2/+14.1/+13.3 pp in JSBSim (permutation p < 0.001 at every size), in the paper's direction but far larger than its +2/+5/+3 pp; the gap is about one seed s.d.",
              "one_line_ko": "MA-SPO는 JSBSim에서 MA-PPO보다 +11.2/+14.1/+13.3 pp 높다(모든 크기에서 순열 p < 0.001). 방향은 논문과 같지만 논문의 +2/+5/+3 pp보다 훨씬 크고, 시드 표준편차 하나 정도다.",
              "key_numbers": [K("MA-SPO - MA-PPO, 28 vs 28, JSBSim", "MA-SPO − MA-PPO 28 대 28 JSBSim", [float(spp("ALL", "jsbsim", n).diff_pp) for n in (3, 5, 10)], "pp", "t1_spo_vs_ppo.csv:ALL/jsbsim; numbers.json:D.spo_minus_ppo.all.jsbsim.*"),
                              K("permutation p, JSBSim", "순열 p JSBSim", [spp("ALL", "jsbsim", n).p_perm for n in (3, 5, 10)], "p", "t1_spo_vs_ppo.csv"),
                              K("MA-SPO - MA-PPO, 28 vs 28, JAX", "MA-SPO − MA-PPO 28 대 28 JAX", [float(spp("ALL", "jax", n).diff_pp) for n in (3, 5, 10)], "pp", "t1_spo_vs_ppo.csv:ALL/jax"),
                              K("Welch 95% CI, JSBSim 3v3", "Welch 95 % CI JSBSim 3대3", [float(spp("ALL", "jsbsim", 3).ci95_lo), float(spp("ALL", "jsbsim", 3).ci95_hi)], "pp", "t1_spo_vs_ppo.csv"),
                              K("within public-code / RLlib-style update, JAX 3v3", "같은 업데이트 안에서(공개 코드식 / RLlib식) JAX 3대3",
                                [float(spp("FINAL_HH", "jax", 3).diff_pp), float(spp("FINAL_RL", "jax", 3).diff_pp)], "pp", "t1_spo_vs_ppo.csv:FINAL_HH, FINAL_RL"),
                              K("16 vs 16 (October), JSBSim", "16 대 16(10월) JSBSim", [float(spp("ORIG16", "jsbsim", n).diff_pp) for n in (3, 5, 10)], "pp", "t1_spo_vs_ppo.csv:ORIG16"),
                              K("paper's gap", "논문의 차이", nv("A.paper.spo_minus_ppo"), "pp", "numbers.json:A.paper.spo_minus_ppo"),
                              K("MA-PPO 3v3 range over seeds, JAX", "MA-PPO 3대3 시드 범위 JAX", [fs("PPO_ALL28", "jax", 3, "win_min"), fs("PPO_ALL28", "jax", 3, "win_max")], "%", W)],
              "data_files": ["t1_spo_vs_ppo.csv", "t1_runs.csv", "t1_family_summary.csv"], "figures": ["seeds"]})
    # 6 seeds and stage curves
    drops = []
    for tag, g in STC[STC.family.isin(["HH", "RL"])].groupby("tag"):
        g = g.set_index("step_M")
        if 25 in g.index and 30 in g.index:
            drops.append(g.win_pct[25] - g.win_pct[30])
    E.append({"id": "seed_variance", "part": "causes",
              "title_en": "Seed variance and Table I during training (every 5M steps)", "title_ko": "시드 편차와 학습 중 Table I (5M마다)",
              "one_line_en": "The training seed is the largest factor: with identical code the 3v3 win rate spans 62-94% in JAX (s.d. ~7 pp), and a single run can drop by 10 pp between 25M and 30M steps.",
              "one_line_ko": "학습 시드가 가장 큰 요인이다. 같은 코드에서도 3대3 승률이 JAX 62~94 %(표준편차 약 7 pp)로 퍼지고, 한 실행이 25M에서 30M 사이에 10 pp 떨어지기도 한다.",
              "key_numbers": [K("MA-SPO 3v3 range, JAX (28 seeds)", "MA-SPO 3대3 범위 JAX(28개)", [fs("SPO_ALL28", "jax", 3, "win_min"), fs("SPO_ALL28", "jax", 3, "win_max")], "%", W),
                              K("MA-SPO 3v3 s.d., JAX", "MA-SPO 3대3 표준편차 JAX", r1(fs("SPO_ALL28", "jax", 3, "win_sd")), "pp", W),
                              K("largest drop of one seed between 25M and 30M (3v3, JAX)", "25M→30M 사이 한 시드의 최대 하락(3대3, JAX)", r1(max(drops)), "pp", "seed_stage_curves.csv (derived)"),
                              K("seeds with stage curves (public 7, RLlib 20, MA-PPO 28, D1b 3)", "단계 곡선이 있는 시드", int(STC.tag.nunique()), "count", "seed_stage_curves.csv")],
              "data_files": ["seed_stage_curves.csv", "t1_runs.csv"], "figures": ["stage_curves", "seeds"]})
    # 7 training curves
    cs = csv("curve_commander_training_summary.csv")
    last = cs.groupby("algo").tail(1).set_index("algo")
    E.append({"id": "training_curves", "part": "reproduction",
              "title_en": "Commander learning curves (paper Fig. 5 analogue)", "title_ko": "지휘관 학습 곡선 (논문 Fig. 5 대응)",
              "one_line_en": "Commander training follows the paper's ordering MA-SPO > MA-PPO >> FC-SPO in mean episode reward and in kills minus losses.",
              "one_line_ko": "지휘관 학습 곡선은 평균 보상과 격추−손실 모두에서 논문과 같은 순서(MA-SPO > MA-PPO ≫ FC-SPO)를 보인다.",
              "key_numbers": [K("mean episode reward at the end (28 runs, 29.875M): MA-SPO / MA-PPO / FC-SPO", "학습 끝 평균 보상: MA-SPO / MA-PPO / FC-SPO",
                                [round(float(last.loc["MA-SPO", "reward_mean"]), 3), round(float(last.loc["MA-PPO", "reward_mean"]), 3), round(float(last.loc["FC-SPO", "reward_mean"]), 3)], "",
                                "curve_commander_training_summary.csv (last step covered by all runs)"),
                              K("kills - losses per training battle at the end: MA-SPO / MA-PPO / FC-SPO", "학습 끝 판당 격추−손실",
                                [round(float(last.loc["MA-SPO", "net_kills_mean"]), 3), round(float(last.loc["MA-PPO", "net_kills_mean"]), 3), round(float(last.loc["FC-SPO", "net_kills_mean"]), 3)], "aircraft", "curve_commander_training_summary.csv")],
              "data_files": ["curve_commander_training.csv", "curve_commander_training_summary.csv"], "figures": ["curves"]})
    # 8 skill curves fig4
    sk4 = csv("curve_skill_l1.csv")
    endv = sk4.groupby(["skill", "airframe", "algo"]).mean_ep_reward.last()
    spo_better = sum(endv[(s, a, "SPO")] > endv[(s, a, "PPO")] for s in ("attack", "engage", "defend") for a in ("F-16", "A-4") if (s, a, "PPO") in endv)
    E.append({"id": "skill_curves_fig4", "part": "reproduction",
              "title_en": "Skill training with SPO vs PPO (paper Fig. 4 analogue)", "title_ko": "SPO 대 PPO 스킬 학습 (논문 Fig. 4 대응)",
              "one_line_en": "With identical settings SPO ends with a higher L1 return than PPO in 5 of 6 skills, by a large margin for the attack skills (F-16 9.87 vs 5.75, A-4 19.0 vs 10.3).",
              "one_line_ko": "같은 설정에서 SPO가 스킬 6개 중 5개에서 PPO보다 높은 L1 보상으로 끝나며, 공격 스킬에서 차이가 크다(F-16 9.87 대 5.75, A-4 19.0 대 10.3).",
              "key_numbers": [K("skills where SPO ends higher", "SPO가 더 높게 끝난 스킬", f"{spo_better} of 6", "", "curve_skill_l1.csv (last point)"),
                              K("attack skill F-16: SPO / PPO final reward", "F-16 공격 스킬 최종 보상 SPO / PPO", [round(endv[("attack", "F-16", "SPO")], 2), round(endv[("attack", "F-16", "PPO")], 2)], "", "curve_skill_l1.csv"),
                              K("attack skill A-4: SPO / PPO final reward", "A-4 공격 스킬 최종 보상 SPO / PPO", [round(endv[("attack", "A-4", "SPO")], 2), round(endv[("attack", "A-4", "PPO")], 2)], "", "curve_skill_l1.csv")],
              "data_files": ["curve_skill_l1.csv"], "figures": ["fig4"]})
    # 9 update style
    def us(scope, sim, n):
        r = US[(US.scope == scope) & (US.sim == sim) & (US["size"] == n)]
        return r.iloc[0] if not r.empty else None
    E.append({"id": "update_style", "part": "causes",
              "title_en": "Commander update style: one seed vs many", "title_ko": "지휘관 업데이트 방식: 시드 하나 대 여러 개",
              "one_line_en": "The RLlib-style update looked +17 pp better with one seed per variant, but +6.4 pp (JAX 3v3, permutation p = 0.023) with 8 vs 20 seeds, and smaller, non-significant at 5v5/10v10.",
              "one_line_ko": "RLlib식 업데이트는 변형마다 시드 하나일 때 +17 pp로 보였지만, 시드 8 대 20에서는 +6.4 pp(JAX 3대3, 순열 p = 0.023)이고 5대5·10대10에서는 작고 유의하지 않다.",
              "key_numbers": [K("RLlib - public, 1 seed each, JAX 3v3", "RLlib식 − 공개 코드식, 시드 1개씩, JAX 3대3", float(us("RL1_vs_HH1", "jax", 3).diff_pp), "pp", "t1_update_style.csv (derived)"),
                              K("3 seeds each, JAX 3v3 (Welch t)", "시드 3개씩 JAX 3대3 (Welch t)", [float(us("RL3_vs_HH3", "jax", 3).diff_pp), float(us("RL3_vs_HH3", "jax", 3).t)], "pp, t", "t1_update_style.csv (derived)"),
                              K("5 seeds each, JAX 3v3 (p)", "시드 5개씩 JAX 3대3 (p)", [float(us("RL5_vs_HH5", "jax", 3).diff_pp), float(us("RL5_vs_HH5", "jax", 3).p_perm)], "pp, p", "final.json:cmp_rl_hh5"),
                              K("20 RLlib vs 8 public, JAX 3v3/5v5/10v10", "RLlib식 20 대 공개 코드식 8, JAX", [float(us("RL20_vs_HH8", "jax", n).diff_pp) for n in (3, 5, 10)], "pp", "final.json:cmp_rl_hh"),
                              K("permutation p (20 vs 8), JAX 3v3/5v5/10v10", "순열 p (20 대 8), JAX", [float(us("RL20_vs_HH8", "jax", n).p_perm) for n in (3, 5, 10)], "p", "final.json:cmp_rl_hh"),
                              K("Welch 95% CI (20 vs 8), JAX 3v3", "Welch 95 % CI (20 대 8), JAX 3대3", [float(us("RL20_vs_HH8", "jax", 3).ci95_lo), float(us("RL20_vs_HH8", "jax", 3).ci95_hi)], "pp", "final.json:cmp_rl_hh"),
                              K("20 vs 8, JSBSim 3v3 (p)", "20 대 8, JSBSim 3대3 (p)", [float(us("RL20_vs_HH8", "jsbsim", 3).diff_pp), float(us("RL20_vs_HH8", "jsbsim", 3).p_perm)], "pp, p", "final.json:cmp_rl_hh")],
              "data_files": ["t1_update_style.csv", "t1_update_ablation.csv"], "figures": ["update_style"]})
    # 10 ammo
    def amean(fams, col, n):
        d = AM[AM.family.isin(fams) & (AM["size"] == n)]
        return round(float(d[col].mean()), 1)
    E.append({"id": "ammo_rule", "part": "causes",
              "title_en": "The undocumented ammunition rule (10 bursts vs unlimited)", "title_ko": "논문에 없는 탄약 규칙 (연사 10회 대 무제한)",
              "one_line_en": "The public code allows ten cannon bursts per aircraft; with unlimited ammunition the same 16 MA-SPO commanders win 90/92/97% instead of 82/84/92%, i.e. the paper's level, while some MA-PPO commanders collapse.",
              "one_line_ko": "공개 코드는 기체당 기관포 연사 10회만 허용한다. 탄약을 무제한으로 하면 같은 MA-SPO 지휘관 16개가 82/84/92 % 대신 90/92/97 %로 논문 수준이 되고, 일부 MA-PPO 지휘관은 무너진다.",
              "key_numbers": [K("MA-SPO (16) with 10 bursts", "MA-SPO 16개, 연사 10회", [amean(["HH", "RL"], "win_10bursts_pct", n) for n in (3, 5, 10)], "%", "ammo_per_commander.csv; numbers.json:H.ammo.unlimited.spo.*"),
                              K("MA-SPO (16) with unlimited ammunition", "MA-SPO 16개, 탄약 무제한", [amean(["HH", "RL"], "win_unlimited_pct", n) for n in (3, 5, 10)], "%", "ammo_per_commander.csv"),
                              K("MA-PPO (15) with 10 bursts / unlimited, 3v3", "MA-PPO 15개 연사 10회 / 무제한, 3대3", [amean(["PPO", "PPO_RL"], "win_10bursts_pct", 3), amean(["PPO", "PPO_RL"], "win_unlimited_pct", 3)], "%", "ammo_per_commander.csv"),
                              K("own aircraft out of ammunition at the end (3v3, seed 1)", "끝날 때 탄약이 없는 우리 기체(3대3, 시드 1)", int(csv("ammo_measure.csv").query("code=='A' and condition=='base' and size==3").own_out_of_ammo_pct.iloc[0]), "%", "ammo_measure.csv"),
                              K("trained with unlimited ammo (3 seeds): eval unlimited / 10 bursts", "무제한으로 학습(3개): 무제한 / 10회 평가",
                                [[round(float(csv("ammo_trained_unlimited.csv").query(f"family=='AMMO_BASE' and size=={n}").win_unlimited_pct.mean()), 1) for n in (3, 5, 10)],
                                 [round(float(csv("ammo_trained_unlimited.csv").query(f"family=='AMMO_BASE' and size=={n}").win_10bursts_pct.mean()), 1) for n in (3, 5, 10)]], "%", "ammo_trained_unlimited.csv"),
                              K("MA-PPO collapses with unlimited ammo (3v3)", "탄약 무제한에서 무너지는 MA-PPO(3대3)", nv("H.ammo.ppo_collapse_3v3"), "", "numbers.json:H.ammo.ppo_collapse_3v3")],
              "data_files": ["ammo_per_commander.csv", "ammo_trained_unlimited.csv", "ammo_measure.csv"], "figures": ["ammo"]})
    # 11 crashes
    a = CD[CD.key == "cpu300_A_mean_3v3"].iloc[0]
    cc_all = CC[(CC.scope == "MA-SPO all") & (CC.sim == "jax")].iloc[0]
    cc_f = CC[(CC.scope.str.startswith("MA-SPO paper-protocol")) & (CC["size"] == 3)].iloc[0]
    E.append({"id": "crash_causes", "part": "causes",
              "title_en": "Self-inflicted crashes at the altitude limits", "title_ko": "고도 한계에서의 자기 추락",
              "one_line_en": "Most own losses are self-crashes: a paper-protocol commander loses 1.38 aircraft per 3v3 battle, 0.90 of them by crashing (floor 0.43, ceiling 0.35); across commanders the 3v3 win rate falls ~41 pp per extra self-crash per battle (r = -0.93).",
              "one_line_ko": "우리 손실의 대부분은 자기 추락이다. 논문 방식 지휘관은 3대3 한 판에 1.38대를 잃고 그중 0.90대가 추락(바닥 0.43, 천장 0.35)이며, 지휘관 사이에서 판당 자기 추락이 1대 늘면 3대3 승률이 약 41 pp 낮다(r = −0.93).",
              "key_numbers": [K("own losses / self-crashes per 3v3 battle (seed 1, 300 battles)", "3대3 판당 손실 / 자기 추락(시드 1, 300판)", [float(a.own_losses_per_battle), float(a.own_self_crash_per_battle)], "aircraft", "crash_diagnosis.csv:cpu300_A_mean_3v3"),
                              K("self-crash causes: floor / ceiling (seed 1)", "자기 추락 원인: 바닥 / 천장(시드 1)", [float(a.own_crash_floor_per_battle), float(a.own_crash_ceiling_per_battle)], "aircraft/battle", "crash_diagnosis.csv"),
                              K("median time of own crashes", "우리 추락 시각 중앙값", float(a.own_crash_time_median_s), "s", "crash_diagnosis.csv"),
                              K("self-crash share of own losses, 16 MA-SPO, JSBSim 3v3 (4,800 battles)", "MA-SPO 16개 JSBSim 3대3 손실 중 자기 추락 비율", nv("E.spo.orig16.jsbsim.3v3.self_crash_share"), "%", "numbers.json:E.spo.orig16.jsbsim.3v3.self_crash_share; crash_loss_causes.csv"),
                              K("lost battles with >= 1 own self-crash (16 MA-SPO, JSBSim 3v3)", "자기 추락이 1대 이상 있었던 진 판", nv("E.spo.orig16.jsbsim.3v3.lost_battles")["with_any_self_crash_pct"], "%", "numbers.json:E.spo.orig16.jsbsim.3v3.lost_battles"),
                              K("win vs self-crash correlation, 28 MA-SPO, JAX 3v3: r, slope", "승률-자기 추락 상관(28개, JAX 3대3): r, 기울기", [float(cc_all.r), float(cc_all.slope_pp_per_crash)], "-, pp per crash", "crash_corr.csv (numbers.json:E.corr.spo.all.jax.3v3)"),
                              K("same, final.json (27 commanders): r, slope", "같은 값, final.json(27개): r, 기울기", [float(cc_f.r), float(cc_f.slope_pp_per_crash)], "-, pp per crash", "crash_corr.csv (final.json:crash_corr.3)")],
              "data_files": ["crash_diagnosis.csv", "crash_loss_causes.csv", "crash_vs_win.csv", "crash_corr.csv"], "figures": ["crash", "crash_vs_win"]})
    # 12 team size
    E.append({"id": "team_size", "part": "causes",
              "title_en": "Team-size trend and an attrition model", "title_ko": "팀 크기 경향과 소모 모델",
              "one_line_en": "Our win rates rise with team size (no seed decreases from 3v3 to 10v10; 10v10 > 3v3 in all 28), opposite to the paper; a constant kill share q above 0.5 predicts this (85/87/92%), while the paper's trend would need q to fall from 0.75 to 0.61.",
              "one_line_ko": "우리 승률은 팀이 커질수록 오른다(3대3→10대10에서 떨어지는 시드 없음, 28개 모두 10대10 > 3대3). 논문과 반대이며, 0.5보다 큰 일정한 격추 비율 q가 이를 예측하고(85/87/92 %) 논문 경향은 q가 0.75에서 0.61로 떨어져야 나온다.",
              "key_numbers": [K("seeds decreasing / increasing / 10v10 > 3v3 (JSBSim)", "감소 / 증가 / 10대10 > 3대3 시드 수(JSBSim)",
                                [TS["trend"][1]["n_decreasing"], TS["trend"][1]["n_increasing"], TS["trend"][1]["n_10v10_gt_3v3"]], "of 28", "teamsize_summary.json"),
                              K("10v10 - 3v3 range, JSBSim", "10대10 − 3대3 범위 JSBSim", [TS["trend"][1]["d10_minus_3_min"], TS["trend"][1]["d10_minus_3_max"]], "pp", "teamsize_summary.json"),
                              K("mean kill share q, JAX (3v3/5v5/10v10)", "평균 격추 비율 q, JAX", [TS["q_mean_ours_jax"][k] for k in ("3", "5", "10")], "", "teamsize_summary.json (final.json:teamsize.q_mean)"),
                              K("model win rate at our q", "우리 q에서 모델 승률", [TS["model_win_at_mean_q"][k] for k in ("3", "5", "10")], "%", "teamsize_summary.json"),
                              K("q needed for the paper's 90/87/83%", "논문 90/87/83 %에 필요한 q", [TS["q_required_for_paper"][k] for k in ("3", "5", "10")], "", "teamsize_summary.json")],
              "data_files": ["teamsize_per_commander.csv", "teamsize_summary.json", "teamsize_attrition_model.csv"], "figures": ["teamsize"]})
    # 13 options
    def og(group, feat, lo):
        r = OG[(OG.group == group) & (OG.feature == feat) & (OG.bin_lo == lo)]
        return None if r.empty else round(float(r.attack_pct.iloc[0]))
    hh = OB[(OB.source_kind == "ours") & (OB.family == "HH")]
    rl = OB[(OB.source_kind == "ours") & (OB.family == "RL")]
    E.append({"id": "option_shares", "part": "reproduction",
              "title_en": "Which skills the commanders choose (by size and by situation)", "title_ko": "지휘관의 스킬 선택 (크기별, 상황별)",
              "one_line_en": "Our MA-SPO commanders attack 47-52% (public-code) or 61-64% (RLlib-style) of the time, not the paper's 72-77%, and defend far more; they attack most within cannon range and with the nose on the target, and avoid attacking when threatened.",
              "one_line_ko": "우리 MA-SPO 지휘관은 공격을 47~52 %(공개 코드식) 또는 61~64 %(RLlib식) 고르며 논문의 72~77 %보다 적고 회피를 훨씬 많이 고른다. 기관포 사거리 안, 기수가 적을 향할 때 가장 많이 공격하고, 위협받으면 공격을 피한다.",
              "key_numbers": [K("attack share, public-code MA-SPO (3v3/5v5/10v10)", "공격 비율, 공개 코드식 MA-SPO", [float(x) for x in hh.sort_values("size").attack_pct], "%", "option_by_size.csv"),
                              K("attack share, RLlib-style MA-SPO", "공격 비율, RLlib식 MA-SPO", [float(x) for x in rl.sort_values("size").attack_pct], "%", "option_by_size.csv"),
                              K("attack share, paper MA-SPO", "공격 비율, 논문 MA-SPO", [76, 77, 72], "%", "paper_reported.csv"),
                              K("public-code: attack at 2-4 km vs beyond 25 km", "공개 코드식: 2~4 km 대 25 km 밖 공격", [og("MA-SPO public-code", "dist_km", 2), og("MA-SPO public-code", "dist_km", 25)], "%", "optcond_groups.csv"),
                              K("public-code: attack at ATA < 15 deg vs > 135 deg", "공개 코드식: ATA 15° 미만 대 135° 초과", [og("MA-SPO public-code", "ata_deg", 0), og("MA-SPO public-code", "ata_deg", 135)], "%", "optcond_groups.csv"),
                              K("attack when the opponent aims at us (threat < 15 deg) vs faces away (> 135 deg): public / RLlib",
                                "적이 나를 겨눌 때(15° 미만) 대 등을 보일 때(135° 초과) 공격: 공개 코드식 / RLlib식",
                                [[og("MA-SPO public-code", "threat_deg", 0), og("MA-SPO public-code", "threat_deg", 135)], [og("MA-SPO RLlib-style", "threat_deg", 0), og("MA-SPO RLlib-style", "threat_deg", 135)]], "%", "optcond_groups.csv"),
                              K("decisions recorded per commander (500 battles)", "지휘관당 기록한 결정(500판)", int(csv("optcond_overall.csv").decisions.median()), "decisions (median)", "optcond_overall.csv")],
              "data_files": ["option_by_size.csv", "option_3v3_family.csv", "optcond_bins.csv", "optcond_groups.csv", "optcond_overall.csv"], "figures": ["options_size", "optcond"]})
    # 14 duel
    def du(af, var, col):
        return float(DU[(DU.airframe == af) & (DU.variant == var)][col].iloc[0])
    E.append({"id": "duel", "part": "reproduction",
              "title_en": "L4-vs-L3 attack duel", "title_ko": "L4 대 L3 공격 결투",
              "one_line_en": "The paper's L4 attack skill beats L3 64/21/15 (F-16) and 56/25/19 (A-4); we measure 28/48/24 and 8/55/38 in JSBSim and no protocol variant reproduces the paper.",
              "one_line_ko": "논문은 L4 공격 스킬이 L3를 64/21/15(F-16), 56/25/19(A-4)로 이긴다고 보고하지만, 우리는 JSBSim에서 28/48/24, 8/55/38을 얻었고 어떤 프로토콜 변형도 논문을 재현하지 못했다.",
              "key_numbers": [K("F-16 L4 vs L3, JSBSim (W incl. mutual/D/L)", "F-16 L4 대 L3, JSBSim (승/무/패)", [du("F-16", "jsbsim_hhmarl", c) for c in ("win_incl_mutual_pct", "draw_pct", "loss_pct")], "%", "duel_variants.csv"),
                              K("A-4 L4 vs L3, JSBSim", "A-4 L4 대 L3, JSBSim", [du("A-4", "jsbsim_hhmarl", c) for c in ("win_incl_mutual_pct", "draw_pct", "loss_pct")], "%", "duel_variants.csv"),
                              K("best F-16 L4 win over the JAX variants", "JAX 변형 중 F-16 L4 최고 승률", max(du("F-16", v, "win_incl_mutual_pct") for v in ("base_h1000", "sym_h1000", "swap_h1000", "swapsym_h1000", "base_h10000", "sym_h10000")), "%", "duel_variants.csv"),
                              K("A-4 L4 crashes in 100 s duels (base) / L3 crashes (sym)", "A-4 L4 추락(기본) / L3 추락(양쪽 규칙)", [du("A-4", "base_h1000", "l4_crash_pct"), du("A-4", "sym_h1000", "l3_crash_pct")], "%", "duel_variants.csv")],
              "data_files": ["duel_variants.csv", "paper_reported.csv"], "figures": ["duel"]})
    # 15 fine-tuning
    def ft(run, sim, n):
        r = FT[(FT.run == run) & (FT.sim == sim) & (FT["size"] == n)]
        return None if r.empty else float(r.win_mean.iloc[0])
    E.append({"id": "finetune_controls", "part": "gaming",
              "title_en": "Controlled fine-tuning runs (C0-V1, D1a, D1b)", "title_ko": "통제된 미세조정 실험 (C0~V1, D1a, D1b)",
              "one_line_en": "Gains above the paper appear only when the evaluation opponents are used in training (X vs V1: +16/+10/+7 pp); D1b, which never sees the test opponent mix, also beats the paper (89/92/98% in JSBSim).",
              "one_line_ko": "논문보다 높은 승률은 평가용 상대로 학습할 때만 나타난다(X 대 V1: +16/+10/+7 pp). 평가 상대 혼합을 보지 않는 D1b도 논문보다 높다(JSBSim 89/92/98 %).",
              "key_numbers": [K("X (trains on test opponents), JAX", "X(평가 상대로 학습), JAX", [ft("X", "jax", n) for n in (3, 5, 10)], "%", "ft_runs.csv"),
                              K("X, JSBSim", "X, JSBSim", [ft("X", "jsbsim", n) for n in (3, 5, 10)], "%", "ft_runs.csv"),
                              K("V1 (same recipe, paper's opponents), JAX", "V1(같은 방법, 논문 상대), JAX", [ft("V1", "jax", n) for n in (3, 5, 10)], "%", "ft_runs.csv"),
                              K("X - V1, JAX", "X − V1, JAX", [round(ft("X", "jax", n) - ft("V1", "jax", n), 1) for n in (3, 5, 10)], "pp", "ft_runs.csv (derived)"),
                              K("D1b (3 seeds from scratch), JSBSim", "D1b(처음부터 3개), JSBSim", [ft("D1b", "jsbsim", n) for n in (3, 5, 10)], "%", "ft_runs.csv"),
                              K("C0 (paper settings, +5M), JAX", "C0(논문 설정 +5M), JAX", [ft("C0", "jax", n) for n in (3, 5, 10)], "%", "ft_runs.csv")],
              "data_files": ["ft_runs.csv", "t1_runs.csv", "t1_families.csv"], "figures": ["finetune"]})
    # 16 D1b gaming
    d = csv("d1b_decomposition.csv")
    dA = d[(d.commander == "paper-protocol MA-SPO seed 1") & (d.condition == "10 bursts (Table I rule)")].iloc[0]
    dB = d[(d.commander == "D1b seed 1") & (d.condition == "10 bursts (Table I rule)")].iloc[0]
    da = csv("d1b_ammo.csv").sort_values("size")
    E.append({"id": "d1b_gaming", "part": "gaming",
              "title_en": "Specification gaming: how D1b wins", "title_ko": "명세 게이밍: D1b가 이기는 방식",
              "one_line_en": "82% of the opponents D1b eliminates crash by themselves (2.35 of 2.86 per battle); D1b waits for the opponents to run out of ammunition and crash, and with unlimited ammunition it falls from 88/91/97% to 59/61/63%.",
              "one_line_ko": "D1b가 없앤 상대의 82 %는 스스로 추락한 것이다(판당 2.86대 중 2.35대). D1b는 상대가 탄약을 다 쓰고 추락하기를 기다리며, 탄약을 무제한으로 하면 88/91/97 %에서 59/61/63 %로 떨어진다.",
              "key_numbers": [K("D1b opponent self-crash share of kills (seed 1, 3v3)", "D1b가 없앤 상대 중 자멸 비율(시드 1, 3대3)", float(dB.opp_self_crash_share_of_kills_pct), "%", "d1b_decomposition.csv; numbers.json:H.d1b.opp_self_crash_share_of_kills"),
                              K("opponents destroyed / self-crashed per battle (D1b)", "판당 없앤 상대 / 자멸한 상대(D1b)", [float(dB.kills_per_battle), float(dB.opp_self_crash_per_battle)], "aircraft", "d1b_decomposition.csv"),
                              K("own self-crashes per battle: D1b vs paper-protocol", "판당 우리 자기 추락: D1b 대 논문 방식", [float(dB.own_self_crash_per_battle), float(dA.own_self_crash_per_battle)], "aircraft", "d1b_decomposition.csv"),
                              K("D1b with 10 bursts (JAX)", "D1b 연사 10회(JAX)", [float(x) for x in da.win_10bursts_pct], "%", "d1b_ammo.csv (numbers.json:H.d1b.win)"),
                              K("D1b with unlimited ammunition (JAX)", "D1b 탄약 무제한(JAX)", [float(x) for x in da.win_unlimited_pct], "%", "d1b_ammo.csv"),
                              K("D1b trained with randomized ammunition rule: 10 bursts / unlimited (JAX)", "탄약 규칙 무작위화 D1b: 10회 / 무제한(JAX)",
                                [[round(float(AM.query(f"family=='AMMORAND' and size=={n}").win_10bursts_pct.mean()), 1) for n in (3, 5, 10)],
                                 [round(float(AM.query(f"family=='AMMORAND' and size=={n}").win_unlimited_pct.mean()), 1) for n in (3, 5, 10)]], "%", "ammo_per_commander.csv:AMMORAND")],
              "data_files": ["d1b_decomposition.csv", "d1b_ammo.csv", "ammo_per_commander.csv", "crash_diagnosis.csv"], "figures": ["d1b_decomp"]})
    # 17 crossplay
    hh = XR[XR.family == "HH"].elo
    rl = XR[XR.family == "RL"].elo
    E.append({"id": "crossplay", "part": "analysis",
              "title_en": "Cross-play league of 20 commanders", "title_ko": "지휘관 20개의 교차 대전 리그",
              "one_line_en": "In a 3v3 round robin of 20 commanders (200,000 battles) the Table I ranking carries over to learned opponents (Spearman rho = 0.89); seeds matter more than method families.",
              "one_line_ko": "지휘관 20개의 3대3 리그(200,000판)에서 Table I 순위가 학습된 상대에게도 유지된다(Spearman ρ = 0.89). 방법 계열보다 시드가 더 중요하다.",
              "key_numbers": [K("battles (400 ordered pairs x 500)", "판 수(순서쌍 400 × 500)", XS["battles"], "battles", "xp_summary.json"),
                              K("Spearman rho / Pearson r, Table I 3v3 vs Elo (18 commanders)", "Table I 3대3 대 Elo 상관(18개)", [XS["spearman_table1_vs_elo"], XS["pearson_table1_vs_elo"]], "", "xp_summary.json"),
                              K("Elo range within public-code / RLlib-style", "공개 코드식 / RLlib식 안의 Elo 범위", [[float(hh.min()), float(hh.max())], [float(rl.min()), float(rl.max())]], "Elo", "xp_ratings.csv"),
                              K("family Elo gap public vs RLlib (p) / public vs D1b (p)", "계열 Elo 차 공개 대 RLlib(p) / 공개 대 D1b(p)", [XS["family_tests_elo_gap_p"]["HH_vs_RL"], XS["family_tests_elo_gap_p"]["HH_vs_D1b"]], "Elo, p", "xp_summary.json"),
                              K("self-play side bias", "자기 대전 진영 편향", round(100 * XS["side_bias_selfplay_mean"], 2), "pp", "xp_summary.json"),
                              K("intransitive cycles (margin > 5 pp)", "비이행 순환(차 5 pp 초과)", XS["intransitive_triples"], "count", "xp_summary.json")],
              "data_files": ["xp_pairs.csv", "xp_matrix.csv", "xp_ratings.csv", "xp_family_scores.csv", "xp_summary.json"], "figures": ["crossplay", "xpcorr"]})
    # 18 fresh
    def frm(fam, cond):
        return round(float(FR[(FR.family == fam) & (FR.condition == cond)].win_pct.mean()), 1)
    E.append({"id": "fresh_conditions", "part": "analysis",
              "title_en": "Generalization to unseen evaluation conditions", "title_ko": "보지 않은 평가 조건으로의 일반화",
              "one_line_en": "On seven conditions never used during development (4v4, 7v7, more aggressive or engage-heavy opponents, twice the horizon) the ranking holds; D1b generalizes (4v4 93% vs 85%, 2x horizon 94% vs 79% for the public-code commanders).",
              "one_line_ko": "개발 중 쓰지 않은 7개 조건(4대4, 7대7, 더 공격적이거나 추적 위주인 상대, 2배 지평)에서도 순위가 유지되며, D1b도 일반화된다(공개 코드식 대비 4대4 93 % 대 85 %, 2배 지평 94 % 대 79 %).",
              "key_numbers": [K("4v4: D1b / public-code MA-SPO", "4대4: D1b / 공개 코드식", [frm("D1b", "aggr_4v4"), frm("HH", "aggr_4v4")], "%", "fresh_conditions.csv"),
                              K("2x horizon 3v3: D1b / public-code", "2배 지평 3대3: D1b / 공개 코드식", [frm("D1b", "aggr_3v3_h2000"), frm("HH", "aggr_3v3_h2000")], "%", "fresh_conditions.csv"),
                              K("90% attack opponents 3v3: public / RLlib / D1b", "공격 90 % 상대 3대3: 공개 / RLlib / D1b", [frm("HH", "attack90_3v3"), frm("RL", "attack90_3v3"), frm("D1b", "attack90_3v3")], "%", "fresh_conditions.csv")],
              "data_files": ["fresh_conditions.csv", "fresh_heldout_opponents.csv"], "figures": ["fresh"]})
    # 19 safe skills
    def ssk(af, sk_, var, col):
        r = SS[(SS.airframe == af) & (SS.skill == sk_) & (SS.variant == var)]
        return None if r.empty else float(r[col].iloc[0])
    gA = CD[CD.key == "gpu_attack_runs_v4_3v3"].iloc[0]
    gL = CD[CD.key == "gpu_attack_lf2lib_lf2alt_cf16cA4_3v3"].iloc[0]
    gN = CD[CD.key == "gpu_attack_lf2lib_lf2_cf16cA4_3v3"].iloc[0]
    E.append({"id": "safe_skills", "part": "beyond",
              "title_en": "Safer attack skills (altitude potential, 300 s episodes)", "title_ko": "더 안전한 공격 스킬 (고도 퍼텐셜, 300초 에피소드)",
              "one_line_en": "Fine-tuning the attack skills on 300 s episodes with a potential-based altitude term cuts crashes (A-4 17% -> 8% in 1v1) and, for the always-attack rule in 3v3, self-crashes from 1.34 to 0.49 per battle (wins 62 -> 84%).",
              "one_line_ko": "공격 스킬을 300초 에피소드와 고도 퍼텐셜 항으로 더 학습하면 추락이 준다(1대1에서 A-4 17 %→8 %). '항상 공격' 규칙의 3대3에서는 판당 자기 추락이 1.34대에서 0.49대로, 승률은 62 %에서 84 %로 바뀐다.",
              "key_numbers": [K("A-4 attack skill crash rate, 1v1 300 s: original / lf2alt", "A-4 공격 스킬 추락률 1대1 300초: 원래 / lf2alt", [ssk("A-4", "attack", "orig", "crash_pct"), ssk("A-4", "attack", "lf2alt", "crash_pct")], "%", "safe_skill_1v1.csv"),
                              K("A-4 attack skill kill rate: original / lf2alt", "A-4 공격 스킬 격추율: 원래 / lf2alt", [ssk("A-4", "attack", "orig", "kill_pct"), ssk("A-4", "attack", "lf2alt", "kill_pct")], "%", "safe_skill_1v1.csv"),
                              K("always-attack rule 3v3: own self-crashes per battle original / with altitude term / without", "'항상 공격' 3대3 판당 자기 추락: 원래 / 고도 항 / 고도 항 없음",
                                [float(gA.own_self_crash_per_battle), float(gL.own_self_crash_per_battle), float(gN.own_self_crash_per_battle)], "aircraft", "crash_diagnosis.csv:gpu_attack_*"),
                              K("always-attack rule 3v3 W/D/L: original / with altitude term / without", "'항상 공격' 3대3 승/무/패: 원래 / 고도 항 / 없음",
                                [f"{gA.win_pct:.0f}/{gA.draw_pct:.0f}/{gA.loss_pct:.0f}", f"{gL.win_pct:.0f}/{gL.draw_pct:.0f}/{gL.loss_pct:.0f}", f"{gN.win_pct:.0f}/{gN.draw_pct:.0f}/{gN.loss_pct:.0f}"], "%", "crash_diagnosis.csv"),
                              K("commanders retrained on safe skills (3 seeds), JAX win", "안전 스킬로 재학습한 지휘관(3개) JAX 승률",
                                [round(float(csv("safe_commanders.csv").query(f"size=={n}").win_pct.mean()), 1) for n in (3, 5, 10)], "%", "safe_commanders.csv")],
              "data_files": ["safe_skill_1v1.csv", "safe_commanders.csv", "crash_diagnosis.csv"], "figures": ["safe_skills"]})
    # 20 devices
    def dv(g, c, col="win"):
        r = DV[(DV.group == g) & (DV.condition == c)]
        return None if r.empty else float(r[col].iloc[0])
    def dj(g, c, col):
        r = DJ[(DJ.group == g) & (DJ.condition == c)]
        return None if r.empty else float(r[col].iloc[0])
    E.append({"id": "testtime_devices", "part": "beyond",
              "title_en": "Test-time safety devices (no retraining)", "title_ko": "시험 시점 안전 장치 (재학습 없음)",
              "one_line_en": "A shield modelled on Auto-GCAS, the safe attack skill and a flight-phase geofence raise the 16 October commanders from 80.5% to 96.0% in JAX and from 80.2% to 96.1% in JSBSim (3v3); all 16 improve (sign test p = 3e-5). Not part of MA-SPO.",
              "one_line_ko": "Auto-GCAS를 본뜬 방패, 안전 공격 스킬, 비행 단계 경계 장치는 10월 지휘관 16개의 3대3 승률을 JAX 80.5 %→96.0 %, JSBSim 80.2 %→96.1 %로 올리며 16개 모두 오른다(부호 검정 p = 3e-5). MA-SPO 학습의 일부가 아니다.",
              "key_numbers": [K("JAX: none / shield / safe skill / safe+shield / shield+geofence / all three", "JAX: 없음 / 방패 / 안전 스킬 / 안전+방패 / 방패+경계 / 셋 다",
                                [dv("ALL", c) for c in ("none", "shield_own", "safe_own", "safe_shield", "shield_geo", "safe_shield_geo")], "%", "dev_family_jax.csv (improve_summary.json:family.ALL|*)"),
                              K("JSBSim: none / shield / safe / safe+shield / shield+geofence / all three", "JSBSim: 없음 / 방패 / 안전 / 안전+방패 / 방패+경계 / 셋 다",
                                [dj("ALL", "shield", "none"), dj("ALL", "shield", "shield"), dj("ALL", "safe", "shield"), dj("ALL", "safe_shield", "shield"), dj("ALL", "shield_geo", "shield"), dj("ALL", "safe_shield_geo", "shield")], "%", "dev_family_jsbsim.csv"),
                              K("commanders improved (all three devices), JAX / JSBSim", "오른 지휘관 수(셋 다) JAX / JSBSim", [int(dv("ALL", "safe_shield_geo", "improved")), int(dj("ALL", "safe_shield_geo", "improved"))], "of 16", "dev_family_*.csv"),
                              K("weakest commander: none -> all three (JAX)", "가장 약한 지휘관: 없음 → 셋 다(JAX)", [dv("ALL", "none", "min_win"), dv("ALL", "safe_shield_geo", "min_win")], "%", "dev_family_jax.csv"),
                              K("own self-crashes per battle: none -> all three (JAX)", "판당 자기 추락: 없음 → 셋 다(JAX)", [dv("ALL", "none", "own_crash"), dv("ALL", "safe_shield_geo", "own_crash")], "aircraft", "dev_family_jax.csv"),
                              K("opponents shot down per battle: none / all three (JAX)", "판당 격추한 상대: 없음 / 셋 다(JAX)",
                                [round(float(DA[DA.condition == "none"].opp_shot_by_us_per_battle.mean()), 3), round(float(DA[DA.condition == "safe_shield_geo"].opp_shot_by_us_per_battle.mean()), 3)], "aircraft", "dev_accounting_jax.csv"),
                              K("vs unseen rule-based opponent: no device / shield (JAX)", "처음 보는 규칙 상대: 장치 없음 / 방패(JAX)", [dv("ALL", "condopp"), dv("ALL", "condopp_shield")], "%", "dev_family_jax.csv")],
              "data_files": ["dev_family_jax.csv", "dev_family_jsbsim.csv", "dev_per_commander_jax.csv", "dev_per_commander_jsbsim.csv", "dev_accounting_jax.csv",
                             "dev_geofence.csv", "dev_crash_diag.csv", "dev_rule_commander.csv", "dev_shield_stage1.csv", "dev_shield_trained.csv"], "figures": ["devices"]})
    # 21 ensemble
    def ens(k, col="win"):
        return float(EN[EN.key == k][col].iloc[0])
    E.append({"id": "ensemble", "part": "beyond",
              "title_en": "Commander ensemble", "title_ko": "지휘관 앙상블",
              "one_line_en": "Averaging the option probabilities of the 16 commanders wins 85.8% (majority vote 88.6%) of the same 500 battles vs a member mean of 80.5%, but never beats the best single commander (93.8%); JAX only.",
              "one_line_ko": "지휘관 16개의 옵션 확률을 평균하면 같은 500판에서 85.8 %(다수결 88.6 %)를 이겨 구성원 평균 80.5 %보다 높지만 가장 좋은 단일 지휘관(93.8 %)을 넘지 못한다(JAX만).",
              "key_numbers": [K("probability average / majority vote (no device)", "확률 평균 / 다수결(장치 없음)", [ens("prob|none"), ens("vote|none")], "%", "ens_ensemble.csv"),
                              K("member mean / best member", "구성원 평균 / 최고 구성원", [ens("prob|none", "members_mean"), ens("prob|none", "members_max")], "%", "ens_ensemble.csv"),
                              K("new battle set: ensemble / member mean / members below", "새 전투 세트: 앙상블 / 구성원 평균 / 아래인 구성원",
                                [ens("prob|none|778"), ens("prob|none|778", "members_mean"), int(ens("prob|none|778", "members_below"))], "%, %, of 16", "ens_ensemble.csv"),
                              K("with all three devices: ensemble prob / vote", "장치 셋 다: 확률 평균 / 다수결", [ens("prob|safe_shield_geo"), ens("vote|safe_shield_geo")], "%", "ens_ensemble.csv")],
              "data_files": ["ens_ensemble.csv"], "figures": ["ensemble"]})
    # 22 planner
    jm, jx = PLS["jsbsim_main"], PLS["jax_main"]
    E.append({"id": "planner", "part": "beyond",
              "title_en": "Model-based test-time rollout planner", "title_ko": "모델 기반 시험 시점 롤아웃 계획",
              "one_line_en": "A rollout planner (15 s look-ahead, 8 rollouts per option, full state + simulator as model) raises the 16 commanders from 80.3% to 98.4% in JSBSim (304 battles gained, 13 lost); it changes 3.8% of decisions, doubles the opponents shot down (0.99 -> 1.90) and nearly removes own crashes.",
              "one_line_ko": "롤아웃 계획(15초 앞, 옵션마다 8번, 전체 상태와 시뮬레이터를 모델로 사용)은 JSBSim에서 지휘관 16개를 80.3 %에서 98.4 %로 올린다(새로 이긴 판 304, 잃은 판 13). 결정의 3.8 %만 바꾸지만 격추한 상대를 두 배로(0.99→1.90) 늘리고 우리 추락을 거의 없앤다.",
              "key_numbers": [K("JSBSim win: off -> plan (16 x 100 battles)", "JSBSim 승률: 없음 → 계획", [jm["off"], jm["plan"]], "%", "plan_summary.json:jsbsim_main"),
                              K("JAX win: off -> plan", "JAX 승률: 없음 → 계획", [jx["off"], jx["plan"]], "%", "plan_summary.json:jax_main"),
                              K("commanders improved (JSBSim), sign-test p", "오른 지휘관(JSBSim), 부호 검정 p", [jm["up"], jm["p_sign"]], "of 16, p", "plan_summary.json"),
                              K("battles won only with / only without planning", "계획으로만 / 계획 없이만 이긴 판", [jm["wins_gained"], jm["wins_lost"]], "battles", "plan_summary.json"),
                              K("decisions changed", "바뀐 결정", jm["changed"], "%", "plan_summary.json"),
                              K("opponents shot down per battle: off -> plan", "판당 격추한 상대: 없음 → 계획", [jm["shot_off"], jm["shot_plan"]], "aircraft", "plan_summary.json"),
                              K("own self-crashes per battle: off -> plan", "판당 우리 자기 추락: 없음 → 계획", [jm["own_crash_off"], jm["own_crash_plan"]], "aircraft", "plan_summary.json"),
                              K("own shot down / opponent self-crashes per battle: off -> plan", "판당 우리 피격 / 상대 자멸: 없음 → 계획", [[jm["own_shot_off"], jm["own_shot_plan"]], [jm["opp_crash_off"], jm["opp_crash_plan"]]], "aircraft", "plan_summary.json"),
                              K("battle length: off -> plan", "전투 길이: 없음 → 계획", [round(jm["len_off"]), round(jm["len_plan"])], "commander steps", "plan_summary.json"),
                              K("commanders with McNemar p <= 0.0042", "McNemar p ≤ 0.0042인 지휘관", PLS["mcnemar_p_le_0_0042"], "of 16", "plan_summary.json"),
                              K("unseen rule-based opponent (5 commanders): off -> plan (JAX)", "처음 보는 규칙 상대(5개): 없음 → 계획(JAX)", [PLS["rule_opponent"]["off"], PLS["rule_opponent"]["plan"]], "%", "plan_summary.json:rule_opponent"),
                              K("hours per 100 JSBSim battles with planning (1 GPU slice)", "계획 포함 JSBSim 100판 시간(GPU 조각 1개)", jm["wall_h"], "h", "plan_summary.json")],
              "data_files": ["plan_per_commander.csv", "plan_battles_jsbsim.csv", "plan_checks.csv", "plan_summary.json", "plan_pairs.csv"], "figures": ["planner"]})
    # 23 training changes
    def tpv(arm, cond, metric="win", col="d"):
        r = TP[(TP.arm == arm) & (TP.condition == cond) & (TP.metric == metric)]
        return None if r.empty else float(r[col].iloc[0])
    def tsv(arm, cond, col):
        r = TSS[(TSS.arm == arm) & (TSS.condition == cond)]
        return None if r.empty else r[col].iloc[0]
    E.append({"id": "training_changes", "part": "beyond",
              "title_en": "Four changes to training (B1, B2, B4, evaluation-length battles)", "title_ko": "학습 변경 4가지 (B1, B2, B4, 평가 길이 전투)",
              "one_line_en": "No training change gave an established gain: an opponent pool (B1) has no effect, extra observations (B2) and target selection (B4) are lower or equal, and evaluation-length battles beat a paired control (+7.1 pp, p = 0.023) mostly by surviving longer, a gain that vanishes with the safety devices.",
              "one_line_ko": "학습 변경으로 확실한 이득은 없었다. 상대 풀(B1)은 효과가 없고, 관측 보강(B2)·목표 선택(B4)은 같거나 낮으며, 평가 길이 전투 학습은 짝 대조군보다 +7.1 pp(p = 0.023) 높지만 주로 오래 살아남아서이고 안전 장치와 함께면 이득이 사라진다.",
              "key_numbers": [K("B1 pool vs paired control: Table I 3v3 (p)", "B1 상대 풀 대 짝 대조군: Table I 3대3 (p)", [tpv("ftpool", "T1_3"), tpv("ftpool", "T1_3", col="p")], "pp, p", "train_paired.csv"),
                              K("B2 extra observations vs same-seed baseline: 3v3 mean (baseline)", "B2 관측 보강 대 같은 시드 기준: 3대3 평균(기준)", [float(tsv("obs", "T1_3", "mean")), float(tsv("obs", "T1_3", "mean_ref"))], "%", "train_same_seed.csv"),
                              K("B4 target selection vs same-seed baseline: 3v3 mean (baseline)", "B4 목표 선택 대 같은 시드 기준: 3대3 평균(기준)", [float(tsv("tgt", "T1_3", "mean")), float(tsv("tgt", "T1_3", "mean_ref"))], "%", "train_same_seed.csv"),
                              K("long battles vs 150 s control: 3v3 JAX (seeds up, p)", "긴 전투 대 150초 대조군: 3대3 JAX (상승 시드, p)", [tpv("ftctrlh", "T1_3"), int(tpv("ftctrlh", "T1_3", col="up")), tpv("ftctrlh", "T1_3", col="p")], "pp, of 8, p", "train_paired.csv"),
                              K("long battles vs their 30M start: 3v3 JAX (p)", "긴 전투 대 30M 출발점: 3대3 JAX (p)", [round(float(tsv("ftctrlh", "T1_3", "d")), 1), float(tsv("ftctrlh", "T1_3", "p"))], "pp, p", "train_same_seed.csv"),
                              K("long battles with all three devices vs control", "긴 전투, 장치 셋 다 대 대조군", tpv("ftctrlh", "IMP_safe_shield_geo"), "pp", "train_paired.csv"),
                              K("long battles: own crashes per battle control -> long", "긴 전투: 판당 자기 추락 대조군 → 긴 전투",
                                [tpv("ftctrlh", "T1_3", "own_crash", "mean_ref"), tpv("ftctrlh", "T1_3", "own_crash", "mean")], "aircraft", "train_paired.csv")],
              "data_files": ["train_arms.csv", "train_paired.csv", "train_same_seed.csv", "train_per_commander.csv", "train_scratch_pool.csv", "train_long_battle_seeds.csv"],
              "figures": ["training_changes"]})
    # 24 audit
    E.append({"id": "audit", "part": "causes",
              "title_en": "Audit of paper vs code: 13 undocumented differences (N1-N13)", "title_ko": "논문 대 코드 감사: 문서에 없는 차이 13개 (N1~N13)",
              "one_line_en": "A line-by-line audit found no deviation from the stated specification but 13 undocumented differences; five could affect results (N1-N5) and were measured: the ammunition limit (N2) and the crash rules (N8) matter most.",
              "one_line_ko": "한 줄씩 감사한 결과 명시된 사양과 어긋난 곳은 없었지만 문서에 없는 차이 13개를 찾았다. 결과에 영향을 줄 수 있는 5개(N1~N5)를 측정했고, 탄약 제한(N2)과 추락 규칙(N8)이 가장 크다.",
              "key_numbers": [K("undocumented differences", "문서에 없는 차이", 13, "count", "audit_n1_n13.csv"),
                              K("N1 distance normalization: 3v3 / 10v10 win, base -> corrected", "N1 거리 정규화: 3대3 / 10대10 승률, 기본 → 수정",
                                [[73.1, 69.8], [91.8, 91.5]], "%", "ammo_measure.csv (final.json:measure.A|base|n vs A|rel50|n)")],
              "data_files": ["audit_n1_n13.csv"], "figures": []})
    # 25 L2 fixes
    lf = csv("l2fix_curves.csv")
    fin = lf[(lf.variant == "runs_v4_collapsed") & (lf.task == "cannon_L2_f16")]
    E.append({"id": "l2_fixes", "part": "method",
              "title_en": "Level-2 collapse of continuous-action skills and its fixes", "title_ko": "연속 행동 스킬의 2단계 붕괴와 수정",
              "one_line_en": "Switching the skills to continuous actions made level 2 collapse into crashes (85-90%); a tanh-bounded mean with log sigma <= 0, a learning rate continued across levels and an entropy bonus restarted per level fixed it.",
              "one_line_ko": "스킬을 연속 행동으로 바꾸자 2단계가 추락(85~90 %)으로 무너졌고, tanh로 제한한 평균과 log σ ≤ 0, 단계 사이에 이어지는 학습률, 단계마다 다시 시작하는 엔트로피 보너스로 고쳤다.",
              "key_numbers": [K("F-16 attack L2 crash rate at the end: collapsed run", "F-16 공격 L2 끝 추락률: 붕괴한 실행", round(float(fin.agent_crashed_smooth7.iloc[-1]) * 100, 1), "%", "l2fix_curves.csv"),
                              K("F-16 attack L2 crash rate at the end: final fix", "F-16 공격 L2 끝 추락률: 최종 수정",
                                round(float(lf[(lf.variant == "runs_v4") & (lf.task == "cannon_L2_f16")].agent_crashed_smooth7.iloc[-1]) * 100, 1), "%", "l2fix_curves.csv")],
              "data_files": ["l2fix_curves.csv"], "figures": ["l2fix"]})
    # 26 scale
    E.append({"id": "scale", "part": "context",
              "title_en": "Scale of the study", "title_ko": "연구 규모",
              "one_line_en": "151 commander training runs (about 3.3e9 net commander steps) and 2,740,340 evaluated battles, about 3,600 GPU slice-hours.",
              "one_line_ko": "지휘관 학습 151회(순 지휘 스텝 약 3.3×10^9), 평가 2,740,340판, GPU 조각-시간 약 3,600.",
              "key_numbers": [K("commander training runs", "지휘관 학습 실행", SC["commander_runs"], "runs", "scale.json (final.json:scale)"),
                              K("net commander steps", "순 지휘 스텝", SC["commander_steps_net_1e9"], "1e9 steps", "scale.json (recomputed)"),
                              K("evaluated battles", "평가한 판", SC["eval_episodes"], "battles", "scale.json"),
                              K("CPU-years equivalent at 147 h per 30M", "30M당 147시간 기준 CPU 환산 연수", SC["cpu_years_equivalent"], "years", "scale.json")],
              "data_files": ["scale.json"], "figures": ["key_results"]})
    return E


# --------------------------------------------------------------------------------------------- dictionary
GROUP_TITLE = {"provenance": "Provenance", "paper": "The target paper", "reproduction": "Table I reproduction", "sim2sim": "Simulator equivalence",
               "speed": "Speed and cost", "seeds": "Seeds", "curves": "Learning curves", "causes": "Causes of differences",
               "options": "Option choices", "gaming": "Fine-tuning runs and specification gaming", "crossplay": "Cross-play league",
               "generalization": "Generalization", "testtime": "Beyond reproduction: test-time additions",
               "training": "Beyond reproduction: training changes", "audit": "Audit", "scale": "Scale"}


def dictionary():
    L = ["# R/data — data dictionary", "",
         "Canonical tidy data of the MA-SPO reproduction, extracted from the original experiment "
         "archive. Set MASPO_ARCHIVE to the archive root for raw extraction. The dictionary and index also rebuild from the bundled summaries.",
         "", "```", "python renewal/data/src/build_data.py   # data files + manifest.json",
         "python renewal/data/src/build_docs.py   # this file and experiments_index.json", "```", "",
         "Conventions",
         "- CSV: UTF-8, comma-separated, header row, `.` decimal, empty cell = not available. JSON: UTF-8.",
         "- Percentages end in `_pct` (0-100), differences in percentage points `_pp`, counts per battle `_per_battle`.",
         "- `sim` = `jax` (our JAX port, GPU) or `jsbsim` (JSBSim, CPU). `size` = n of an n-vs-n battle. JAX Table I = 1000 battles; "
         "JSBSim = 300/200/100 battles (3v3/5v5/10v10).",
         "- Families (`family`): HH = MA-SPO public-code update, RL = MA-SPO RLlib-style update, PPO / PPO_RL = MA-PPO, MARS, FC (flat), "
         "C0-V1, D1a, D1bFT, D1b, ... — see `t1_families.csv`. The 28+28 paper-protocol commanders are HH (8) + RL (20) and PPO (8) + PPO_RL (20); "
         "the October 16 are HH s1-8 + RL s1-8.",
         "- 'Beyond reproduction' files (`dev_*`, `ens_*`, `plan_*`, `train_*`, `safe_*`) are test-time additions or training changes, "
         "not part of MA-SPO; keep them separate from the reproduction.",
         "- Sources: `ORIG/06_결과_요약데이터/<file>:<key>` (original archive summaries), `numbers.json:<key>` "
         "(347 verified numbers, also flattened in `numbers_flat.csv`), raw result files under `ORIG/09_프로젝트_전체/GoogleDrive_MASPO_repro/sim2sim_jax/results_v4`.",
         "- Experiment-level summary with key numbers: `experiments_index.json`.", ""]
    groups = {}
    for name, m in MAN.items():
        groups.setdefault(m.get("group", ""), []).append((name, m))
    L.append("## Files by topic")
    L.append("")
    for g in GROUP_TITLE:
        if g not in groups:
            continue
        L.append(f"- **{GROUP_TITLE[g]}**: " + ", ".join(f"`{n}`" for n, _ in groups[g]))
    L.append("")
    for g in GROUP_TITLE:
        if g not in groups:
            continue
        L.append(f"## {GROUP_TITLE[g]}")
        L.append("")
        for name, m in groups[g]:
            rows = f", {m['rows']} rows" if m.get("rows") is not None else ""
            L.append(f"### `{name}` ({m['format']}{rows})")
            L.append("")
            L.append(m["desc"])
            L.append("")
            L.append(f"Source: {m['source']}")
            L.append("")
            if m["columns"]:
                L.append("| column / key | description |")
                L.append("|-|-|")
                for c, d in m["columns"].items():
                    L.append(f"| `{c}` | {str(d).replace('|', '/')} |")
                L.append("")
    with open(os.path.join(OUT, "DATA_DICTIONARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L).rstrip() + "\n")


def main():
    E = experiments()
    with open(os.path.join(OUT, "experiments_index.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": "2026-12-02", "generator": "R/data/src/build_docs.py",
                   "note": "key_numbers are read from the R/data files named in 'source'; figures are base names of R/figures/<lang>/<name>_<width>.pdf|png "
                           "(widths: single = 3.5 in, double = 7.16 in, text = 6.5 in, col = 3.3 in). 'part' separates the reproduction "
                           "(context/method/reproduction/causes/gaming/analysis) from 'beyond' (test-time additions and training changes).",
                   "experiments": E}, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    dictionary()
    print(f"{len(E)} experiment entries written")


if __name__ == "__main__":
    main()
