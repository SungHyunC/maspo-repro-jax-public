# -*- coding: utf-8 -*-
"""Write R/figures/FIGURES.md: every figure with what it shows, caption drafts (EN, KO) and data sources.
Numbers in the captions are read from R/data here (no typed values except the paper's own).
usage: python renewal/figures_src/write_figures_md.py"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_fig import csv, js, r1h  # noqa: E402
from style import FIGROOT, WIDTHS  # noqa: E402

IDX = {e["id"]: e for e in js("experiments_index.json")["experiments"]}


def kn(eid, i):
    return IDX[eid]["key_numbers"][i]["value"]


def f1(x):
    return f"{x:.1f}".replace("-", "−")


def f2(x):
    return f"{x:.2f}".replace("-", "−")


fs = csv("t1_family_summary.csv")
g = lambda grp, sim, n, col="win_mean": float(fs[(fs.group == grp) & (fs.sim == sim) & (fs["size"] == n)][col].iloc[0])
spo_j = [g("SPO_ALL28", "jsbsim", n) for n in (3, 5, 10)]
ppo_j = [g("PPO_ALL28", "jsbsim", n) for n in (3, 5, 10)]
spo_x = [g("SPO_ALL28", "jax", n) for n in (3, 5, 10)]
ppo_x = [g("PPO_ALL28", "jax", n) for n in (3, 5, 10)]
s2 = csv("s2s_summary.csv").set_index("subset").loc["commanders"]
sp = csv("t1_spo_vs_ppo.csv")
gap_j = [float(sp[(sp.scope == "ALL") & (sp.sim == "jsbsim") & (sp["size"] == n)].diff_pp.iloc[0]) for n in (3, 5, 10)]
pl = js("plan_summary.json")["jsbsim_main"]
plj = js("plan_summary.json")["jax_main"]
dv = csv("dev_family_jax.csv").set_index(["group", "condition"])
dvj = csv("dev_family_jsbsim.csv").set_index(["group", "condition"])
cd = csv("crash_diagnosis.csv").set_index("key")
a = cd.loc["cpu300_A_mean_3v3"]
b = cd.loc["cpu300_D1b_s1_mean_3v3"]
du = csv("duel_variants.csv").set_index(["airframe", "variant"])
ts = js("teamsize_summary.json")
xs = js("xp_summary.json")
us = csv("t1_update_style.csv")
u = lambda sc: float(us[(us.scope == sc) & (us.sim == "jax") & (us["size"] == 3)].diff_pp.iloc[0])
u20 = us[(us.scope == "RL20_vs_HH8") & (us.sim == "jax") & (us["size"] == 3)].iloc[0]
am = csv("ammo_per_commander.csv")
amm = lambda fams, col, n: float(am[am.family.isin(fams) & (am["size"] == n)][col].mean())
ens = csv("ens_ensemble.csv").set_index("key")
sj = csv("speed_skill_jobs.csv").dropna(subset=["cpu_steps_per_s", "jax_median_steps_per_s"])
import numpy as np  # noqa: E402
cpu_med, jax_med = float(np.median(sj.cpu_steps_per_s)), float(np.median(sj.jax_median_steps_per_s))
tp = csv("train_paired.csv")
tpd = lambda arm, c, col="d", m="win": float(tp[(tp.arm == arm) & (tp.condition == c) & (tp.metric == m)][col].iloc[0])
tss = csv("train_same_seed.csv").set_index(["arm", "condition"])
ss = csv("safe_skill_1v1.csv")
ssv = lambda af, sk, var, col: float(ss[(ss.airframe == af) & (ss.skill == sk) & (ss.variant == var)][col].iloc[0])
ga, gl = cd.loc["gpu_attack_runs_v4_3v3"], cd.loc["gpu_attack_lf2lib_lf2alt_cf16cA4_3v3"]
ft = csv("ft_runs.csv")
ftv = lambda run, n: float(ft[(ft.run == run) & (ft.sim == "jax") & (ft["size"] == n)].win_mean.iloc[0])
fr = csv("fresh_conditions.csv")
frm = lambda fam, c: float(fr[(fr.family == fam) & (fr.condition == c)].win_pct.mean())
og = csv("optcond_groups.csv")
ogv = lambda grp, feat, lo: float(og[(og.group == grp) & (og.feature == feat) & (og.bin_lo == lo)].attack_pct.iloc[0])
stc = csv("seed_stage_curves.csv")
drops = []
for tag, gg in stc[stc.family.isin(["HH", "RL"])].groupby("tag"):
    gg = gg.set_index("step_M")
    if 25 in gg.index and 30 in gg.index:
        drops.append(gg.win_pct[25] - gg.win_pct[30])
ob = csv("option_by_size.csv")
oba = lambda fam: [float(x) for x in ob[(ob.source_kind == "ours") & (ob.family == fam)].sort_values("size").attack_pct]
sk4 = csv("curve_skill_l1.csv")
e4 = sk4.groupby(["skill", "airframe", "algo"]).mean_ep_reward.last()
# unit B (RLJ) figures: failure decomposition and the variance removed by the devices
_cw = csv("crash_vs_win.csv")
_fd = _cw[(_cw.algo == "MA-SPO") & (_cw.sim == "jsbsim") & (_cw["size"] == 3)]
fail_share = _fd.own_self_crash_per_battle.sum() / (_fd.own_self_crash_per_battle.sum() + _fd.own_shot_down_per_battle.sum()) * 100
fail_r_sc = float(np.corrcoef(_fd.own_self_crash_per_battle, _fd.win_pct)[0, 1])
fail_k_sc = float(np.polyfit(_fd.own_self_crash_per_battle, _fd.win_pct, 1)[0])
fail_r_sd = float(np.corrcoef(_fd.own_shot_down_per_battle, _fd.win_pct)[0, 1])
_dj = csv("dev_per_commander_jax.csv")
_dj = _dj[~_dj.tag.str.startswith("shield_rllib")]
dvsd = {c: float(_dj[_dj.condition == c].win_pct.std(ddof=1)) for c in ("none", "shield_own", "safe_own", "safe_shield_geo")}
dv_var_removed = 100 * (1 - dvsd["safe_shield_geo"] ** 2 / dvsd["none"] ** 2)
_j0 = _dj[_dj.condition == "none"].set_index("commander")
_j3 = _dj[_dj.condition == "safe_shield_geo"].set_index("commander").reindex(_j0.index)
dv_r_jax = float(np.corrcoef(_j0.own_self_crash_per_battle, _j3.win_pct - _j0.win_pct)[0, 1])
_s3 = csv("dev_per_commander_jsbsim.csv")
_s3 = _s3[_s3.condition == "safe_shield_geo"]
dv_r_jsb = float(np.corrcoef(_s3.own_crash_none, _s3.win_device_pct - _s3.win_none_pct)[0, 1])

FIGS = [
    dict(name="overview", part="method", what="Diagram: the hierarchy (commander -> three skills -> low-level controls; scripted opponents) and the two pipelines (public HHMARL code with JSBSim on CPU; our JAX port on GPU; JAX-trained weights re-evaluated unchanged in JSBSim).",
         src="no data (paper p.4-6 for the 1.5 s / 0.1 s decision periods and opponent mixes, see paper_reported.csv)",
         en="Left: the hierarchy. A commander per airframe selects a skill (attack, engage, defend) for each aircraft every 1.5 s; the skill outputs controls every 0.1 s. Opponents are scripted commanders over the same skills (training mix 40/40/20, Table I mix 70/20/10). Right: we train in our JAX port on a GPU and re-evaluate the same weights unchanged in JSBSim.",
         ko="왼쪽: 계층 구조. 기종마다 하나인 지휘관이 1.5초마다 기체별로 스킬(공격, 추적, 회피)을 고르고, 스킬은 0.1초마다 조종 입력을 낸다. 상대는 같은 스킬을 정해진 확률로 고르는 스크립트 지휘관이다(학습 40/40/20, Table I 70/20/10). 오른쪽: GPU에서 JAX 이식으로 학습하고, 같은 가중치를 그대로 JSBSim에서 다시 평가한다."),
    dict(name="sim2sim", part="method", what="Simulator equivalence: (a) trajectory divergence of chaotic flight, JAX vs JSBSim against JSBSim vs itself perturbed by 1e-9 ft/s (12 flights, running maximum, thin = single flights, thick = median); (b) win rates of the same commanders in both simulators (435 commander-size pairs; marker shape/shade = battle size); (c) Agresti-Caffo standardized differences vs N(0,1).",
         src="s2s_divergence.csv (results_evidence/divergence_*.npz), s2s_pairs.csv (06/sim2sim_pairs.csv, evidence.json), s2s_summary.csv (evidence.json:commanders)",
         en=f"Equivalence of our JAX port and JSBSim. (a) Trajectories of a chaotic system diverge: JAX vs. JSBSim separates like JSBSim vs. itself perturbed by $10^{{-9}}$ ft/s (12 random-control flights; thin: single flights, thick: median). (b) The same commanders evaluated in both simulators: over {int(s2.pairs)} commander-size pairs the mean JSBSim-JAX difference is {f2(s2.mean_diff_pp)} pp (95% CI {f2(s2.ci95_lo)} to +{s2.ci95_hi:.2f}; 90% CI within ±{s2.tost_margin_pp:.2f} pp). (c) Standardized differences follow N(0,1) (χ² = {s2.chi2:.1f}, df = {int(s2.chi2_df)}, p = {s2.chi2_p:.2f}).",
         ko=f"JAX 이식과 JSBSim의 동등성. (a) 혼돈계의 궤적은 벌어진다. JAX 대 JSBSim의 차이는 10⁻⁹ ft/s만 흔든 JSBSim 자신과의 차이와 같은 속도로 커진다(무작위 조종 비행 12회; 가는 선: 비행 하나, 굵은 선: 중앙값). (b) 같은 지휘관을 두 시뮬레이터에서 평가: 지휘관-크기 {int(s2.pairs)}쌍에서 JSBSim−JAX 평균 차는 {f2(s2.mean_diff_pp)} pp(95% CI {f2(s2.ci95_lo)}~+{s2.ci95_hi:.2f}, 90% CI가 ±{s2.tost_margin_pp:.2f} pp 안)이다. (c) 표준화 차이는 N(0,1)을 따른다(χ² = {s2.chi2:.1f}, 자유도 {int(s2.chi2_df)}, p = {s2.chi2_p:.2f})."),
    dict(name="seeds", part="reproduction", what="Table I win rate of every paper-protocol commander, 28 MA-SPO (blue) and 28 MA-PPO (brown); circles = public-code update (8), squares = RLlib-style update (20); bars = mean of 28; dashed = paper. (a) JAX 1000 battles, (b) JSBSim 300/200/100 battles.",
         src="t1_runs.csv, t1_family_summary.csv (numbers.json D.t1.all.*), paper_reported.csv",
         en=f"Table I win rate of every paper-protocol commander: MA-SPO (blue) and MA-PPO (brown), 28 seeds each; circles: public-code update (8 seeds), squares: RLlib-style update (20 seeds); bars: mean over the 28 seeds; dashed: the paper. In JSBSim, MA-SPO wins {spo_j[0]:.0f}/{spo_j[1]:.0f}/{spo_j[2]:.0f}% and MA-PPO {ppo_j[0]:.0f}/{ppo_j[1]:.0f}/{ppo_j[2]:.0f}% (paper 90/87/83 and 88/82/80).",
         ko=f"논문 방식으로 학습한 모든 지휘관의 Table I 승률: MA-SPO(파랑)와 MA-PPO(갈색) 각 시드 28개. 원: 공개 코드식 업데이트(8개), 사각형: RLlib식 업데이트(20개), 막대: 28개 평균, 점선: 논문. JSBSim에서 MA-SPO는 {spo_j[0]:.0f}/{spo_j[1]:.0f}/{spo_j[2]:.0f}%, MA-PPO는 {ppo_j[0]:.0f}/{ppo_j[1]:.0f}/{ppo_j[2]:.0f}%이다(논문 90/87/83, 88/82/80)."),
    dict(name="curves", part="reproduction", what="Commander training curves (paper Fig. 5 analogue): (a) mean episode reward per aircraft, (b) kills minus losses per training battle; lines = mean over 28 seeds per algorithm, bands = interquartile range; FC-SPO is one run on low-level steps.",
         src="curve_commander_training_summary.csv (runs_hier_v4*/*/train_log.jsonl)",
         en="Commander training (cf. the paper's Fig. 5): (a) mean episode reward per aircraft, (b) kills minus losses per training battle (100 commander steps). Lines: means over the 28 seeds of an algorithm (both update styles); bands: interquartile range over seeds. FC-SPO (one run) is plotted against low-level steps.",
         ko="지휘관 학습 곡선(논문 Fig. 5 대응): (a) 기체당 평균 에피소드 보상, (b) 학습 전투(100 지휘 스텝)당 격추 − 손실. 선: 알고리즘별 시드 28개 평균(두 업데이트 방식), 띠: 시드 사이 사분위 범위. FC-SPO(1회)는 저수준 스텝 기준이다."),
    dict(name="stage_curves", part="reproduction", what="Table I 3v3 win rate (JAX) of the snapshots every 5M commander steps; thin = one seed, thick = family mean. (a) MA-SPO public-code (7 seeds; seed 1 has no snapshots), RLlib-style (20), D1b (3); (b) MA-PPO public (8), RLlib (20). Dashed = paper 3v3.",
         src="seed_stage_curves.csv (results_v4/table1_jax_x_<run>_<M>M_3v3.json)",
         en=f"Table I 3v3 win rate (JAX, 1000 battles) measured every 5M steps during commander training; thin lines: single seeds, thick: family means; dashed: the paper's 3v3 value. A single run can lose up to {max(drops):.0f} pp between 25M and 30M steps.",
         ko=f"지휘관 학습 중 5M 스텝마다 잰 Table I 3대3 승률(JAX, 1000판). 가는 선: 시드 하나, 굵은 선: 계열 평균, 점선: 논문 3대3 값. 한 실행이 25M에서 30M 사이에 최대 {max(drops):.0f} pp 떨어진다."),
    dict(name="duel", part="reproduction", what="L4-vs-L3 attack duel, outcome for the L4 skill: the paper, the HHMARL duel script in JSBSim, and six JAX protocol variants (crash rules on one/both sides, sides swapped, 10x horizon). Hatched = paper (reported).",
         src="duel_variants.csv (thesis_data.json:duel_jax, results_v4/duel_cannon_*_jaxv4.json), paper_reported.csv",
         en=f"Re-measured L4-vs-L3 attack duel (win incl. mutual kills / draw / loss of the L4 skill) under six protocol variants, compared with the paper (hatched) and the HHMARL duel script in JSBSim. No variant reproduces the paper's 64/21/15 (F-16) and 56/25/19% (A-4); the JAX base protocol gives {du.loc[('F-16', 'base_h1000')].win_incl_mutual_pct:.0f}/{du.loc[('F-16', 'base_h1000')].draw_pct:.0f}/{du.loc[('F-16', 'base_h1000')].loss_pct:.0f} and {du.loc[('A-4', 'base_h1000')].win_incl_mutual_pct:.0f}/{du.loc[('A-4', 'base_h1000')].draw_pct:.0f}/{du.loc[('A-4', 'base_h1000')].loss_pct:.0f}%.",
         ko=f"다시 잰 L4 대 L3 공격 결투(L4 스킬 기준 승(동시 격추 포함)/무/패). 논문(빗금)과 JSBSim의 HHMARL 결투 스크립트, JAX 프로토콜 변형 6개를 비교한다. 어떤 변형도 논문의 64/21/15(F-16), 56/25/19%(A-4)를 재현하지 못한다. JAX 기본 프로토콜은 {du.loc[('F-16', 'base_h1000')].win_incl_mutual_pct:.0f}/{du.loc[('F-16', 'base_h1000')].draw_pct:.0f}/{du.loc[('F-16', 'base_h1000')].loss_pct:.0f}, {du.loc[('A-4', 'base_h1000')].win_incl_mutual_pct:.0f}/{du.loc[('A-4', 'base_h1000')].draw_pct:.0f}/{du.loc[('A-4', 'base_h1000')].loss_pct:.0f}%이다."),
    dict(name="fig4", part="reproduction", what="L1 skill training with SPO (blue) vs PPO (brown), one run per algorithm and skill (paper Fig. 4 analogue).",
         src="curve_skill_l1.csv (runs_v4/*_L1_*, runs_v4_ppoL1/*)",
         en=f"L1 skill training with SPO and PPO (cf. the paper's Fig. 4), one run per algorithm and skill, mean episode reward. SPO ends higher in 5 of 6 skills, by a large margin for the attack skills (F-16 {e4[('attack', 'F-16', 'SPO')]:.2f} vs. {e4[('attack', 'F-16', 'PPO')]:.2f}, A-4 {e4[('attack', 'A-4', 'SPO')]:.1f} vs. {e4[('attack', 'A-4', 'PPO')]:.1f}).",
         ko=f"SPO와 PPO의 L1 스킬 학습(논문 Fig. 4 대응), 알고리즘·스킬마다 1회, 평균 에피소드 보상. SPO가 6개 중 5개에서 더 높게 끝나며 공격 스킬에서 차이가 크다(F-16 {e4[('attack', 'F-16', 'SPO')]:.2f} 대 {e4[('attack', 'F-16', 'PPO')]:.2f}, A-4 {e4[('attack', 'A-4', 'SPO')]:.1f} 대 {e4[('attack', 'A-4', 'PPO')]:.1f})."),
    dict(name="options_size", part="reproduction", what="Option shares (attack/engage/defend) by battle size: the paper's Table I (hatched) vs ours (JAX, seed means) for MA-SPO and MA-PPO with both update styles. Narrow widths: MA-SPO and MA-PPO in two stacked panels.",
         src="option_by_size.csv (thesis_data.json:option_by_size), paper_reported.csv",
         en=f"Option shares by battle size, ours (JAX Table I, mean over seeds) vs. the paper's Table I (hatched). Our MA-SPO commanders attack {min(oba('HH')):.0f}-{max(oba('HH')):.0f}% (public-code update) and {min(oba('RL')):.0f}-{max(oba('RL')):.0f}% (RLlib-style) of the time, not 72-77%.",
         ko=f"전투 크기별 옵션 선택 비율, 우리(JAX Table I, 시드 평균) 대 논문 Table I(빗금). 우리 MA-SPO 지휘관은 공격을 {min(oba('HH')):.0f}~{max(oba('HH')):.0f}%(공개 코드식), {min(oba('RL')):.0f}~{max(oba('RL')):.0f}%(RLlib식) 고르며 논문의 72~77%보다 적다."),
    dict(name="optcond", part="analysis", what="Attack share by situation (every decision of 500 Table I 3v3 battles per commander): distance to the nearest opponent, own ATA to it, the opponent's ATA to us, own altitude; MA-SPO public-code (5 seeds), RLlib-style (5), D1b (3). Bins with < 200 decisions omitted. (Full attack/engage/defend shares: optcond_groups.csv.)",
         src="optcond_groups.csv (results_v4/optcond/*_3v3.json)",
         en=f"When do commanders attack? Share of attack decisions by situation, pooled over 500 Table I 3v3 battles per commander. Public-code MA-SPO attacks {ogv('MA-SPO public-code', 'dist_km', 2):.0f}% at 2-4 km vs. {ogv('MA-SPO public-code', 'dist_km', 25):.0f}% beyond 25 km, {ogv('MA-SPO public-code', 'ata_deg', 0):.0f}% when its nose points at the opponent (ATA < 15°) vs. {ogv('MA-SPO public-code', 'ata_deg', 135):.0f}% when the opponent is behind, and less when the opponent aims at it ({ogv('MA-SPO public-code', 'threat_deg', 0):.0f}% vs. {ogv('MA-SPO public-code', 'threat_deg', 135):.0f}%).",
         ko=f"지휘관은 언제 공격하는가? 지휘관마다 Table I 3대3 500판의 모든 결정을 상황별로 나눈 공격 선택 비율. 공개 코드식 MA-SPO는 2~4 km에서 {ogv('MA-SPO public-code', 'dist_km', 2):.0f}%, 25 km 밖에서 {ogv('MA-SPO public-code', 'dist_km', 25):.0f}%를 공격하고, 기수가 적을 향할 때(ATA < 15°) {ogv('MA-SPO public-code', 'ata_deg', 0):.0f}%, 적이 뒤에 있을 때 {ogv('MA-SPO public-code', 'ata_deg', 135):.0f}%이며, 적이 자신을 겨누면 덜 공격한다({ogv('MA-SPO public-code', 'threat_deg', 0):.0f}% 대 {ogv('MA-SPO public-code', 'threat_deg', 135):.0f}%)."),
    dict(name="l2fix", part="method", what="Level-2 collapse of continuous-action skills and the three fixes (F-16): crash and kill rates per episode over L2 training (7-record moving mean), four runs from collapsed to final.",
         src="l2fix_curves.csv (runs_v4_collapsed, runs_v4_tc_L2_collapsed, runs_v4_cont_L2L4, runs_v4 train logs)",
         en="Level-2 collapse of continuous-action skills and the three fixes (F-16; moving mean over 7 log records): a tanh-bounded Gaussian mean with log σ ≤ 0, a learning rate continued across levels, and an entropy bonus restarted at every level. Without them, L2 attack and defend skills crash in most episodes.",
         ko="연속 행동 스킬의 2단계 붕괴와 세 가지 수정(F-16, 로그 7개 이동 평균): tanh로 제한한 가우시안 평균과 log σ ≤ 0, 단계 사이에 이어지는 학습률, 단계마다 다시 시작하는 엔트로피 보너스. 수정이 없으면 L2 공격·회피 스킬은 대부분의 에피소드에서 추락한다."),
    dict(name="speed", part="method", what="(a) Skill-training throughput per job, public code with JSBSim on CPU vs our JAX port on one A100 MIG slice (same 18 jobs, L1-L3, log scale); (b) wall-clock time of one 30M-step commander training and one Table I 3v3 evaluation (1000 battles).",
         src="speed_skill_jobs.csv (.done records, runs_v4 logs), speed_table.csv (numbers.json B.*)",
         en=f"Cost of the two implementations. (a) Skill-training throughput per job (same 18 jobs, L1-L3): median {cpu_med:,.0f} steps/s with the public code on CPU vs. {jax_med:,.0f} with our JAX port on one A100 MIG slice. (b) One commander (30M commander steps) takes 143-151 h on 32 CPU cores (extrapolated from three 2M-step runs) vs. 21 h on one slice; one Table I evaluation takes about 1 h (JSBSim, 8 cores) vs. 4.5 min.",
         ko=f"두 구현의 비용. (a) 작업당 스킬 학습 속도(같은 작업 18개, L1~L3): 공개 코드 CPU 중앙값 {cpu_med:,.0f} 스텝/초, 우리 JAX(A100 MIG 조각 1개) {jax_med:,.0f} 스텝/초. (b) 지휘관 하나(30M 지휘 스텝)는 CPU 32코어에서 143~151시간(2M 스텝 3회로 환산), GPU 조각 하나에서 21시간; Table I 평가 한 번은 약 1시간(JSBSim, 8코어) 대 4.5분."),
    dict(name="ammo", part="causes", what="Dumbbells: the same commanders evaluated with the public code's 10 cannon bursts per aircraft (hollow) and with unlimited ammunition (filled), JAX, per battle size; rows = commander groups; dashed = paper MA-SPO.",
         src="ammo_per_commander.csv (final.json:ammo, results_v4/ammo1000_jax_*.json)",
         en=f"The undocumented ammunition rule. The same commanders evaluated with ten cannon bursts per aircraft (hollow) and with unlimited ammunition (filled), JAX. The 16 October MA-SPO commanders rise from {amm(['HH', 'RL'], 'win_10bursts_pct', 3):.0f}/{amm(['HH', 'RL'], 'win_10bursts_pct', 5):.0f}/{amm(['HH', 'RL'], 'win_10bursts_pct', 10):.0f}% to {amm(['HH', 'RL'], 'win_unlimited_pct', 3):.0f}/{amm(['HH', 'RL'], 'win_unlimited_pct', 5):.0f}/{amm(['HH', 'RL'], 'win_unlimited_pct', 10):.0f}%, the paper's level; D1b falls from {amm(['D1b'], 'win_10bursts_pct', 3):.0f}/{amm(['D1b'], 'win_10bursts_pct', 5):.0f}/{amm(['D1b'], 'win_10bursts_pct', 10):.0f}% to {amm(['D1b'], 'win_unlimited_pct', 3):.0f}/{amm(['D1b'], 'win_unlimited_pct', 5):.0f}/{amm(['D1b'], 'win_unlimited_pct', 10):.0f}%. October evaluation: RLlib-style seeds 1-8 only; MA-PPO 15 commanders.",
         ko=f"논문에 없는 탄약 규칙. 같은 지휘관을 기체당 연사 10회(속 빈 표식)와 탄약 무제한(채운 표식)으로 평가(JAX). 10월 MA-SPO 지휘관 16개는 {amm(['HH', 'RL'], 'win_10bursts_pct', 3):.0f}/{amm(['HH', 'RL'], 'win_10bursts_pct', 5):.0f}/{amm(['HH', 'RL'], 'win_10bursts_pct', 10):.0f}%에서 {amm(['HH', 'RL'], 'win_unlimited_pct', 3):.0f}/{amm(['HH', 'RL'], 'win_unlimited_pct', 5):.0f}/{amm(['HH', 'RL'], 'win_unlimited_pct', 10):.0f}%로 올라 논문 수준이 되고, D1b는 {amm(['D1b'], 'win_10bursts_pct', 3):.0f}/{amm(['D1b'], 'win_10bursts_pct', 5):.0f}/{amm(['D1b'], 'win_10bursts_pct', 10):.0f}%에서 {amm(['D1b'], 'win_unlimited_pct', 3):.0f}/{amm(['D1b'], 'win_unlimited_pct', 5):.0f}/{amm(['D1b'], 'win_unlimited_pct', 10):.0f}%로 떨어진다. 10월 평가: RLlib식은 시드 1~8만, MA-PPO는 15개."),
    dict(name="crash", part="causes", what="Own and opponent aircraft lost per 3v3 battle split into shot down vs self-crashes at the floor (2.5 km), ceiling (10 km) and other (map edge, 9 g); 300 battles per row (JAX on CPU).",
         src="crash_diagnosis.csv (final.json:crash.cpu300_*_mean_3v3)",
         en=f"Causes of own losses and opponent deaths per 3v3 battle (300 battles each). A paper-protocol commander loses {a.own_losses_per_battle:.2f} aircraft per battle, {a.own_self_crash_per_battle:.2f} of them to self-crashes (floor {a.own_crash_floor_per_battle:.2f}, ceiling {a.own_crash_ceiling_per_battle:.2f}); D1b crashes far less ({b.own_self_crash_per_battle:.2f}) but most of its opponents die by crashing.",
         ko=f"3대3 판당 우리 손실과 상대 사망의 원인(행마다 300판). 논문 방식 지휘관은 판당 {a.own_losses_per_battle:.2f}대를 잃고 그중 {a.own_self_crash_per_battle:.2f}대가 자기 추락이다(바닥 {a.own_crash_floor_per_battle:.2f}, 천장 {a.own_crash_ceiling_per_battle:.2f}). D1b는 훨씬 덜 추락하지만({b.own_self_crash_per_battle:.2f}대) 상대 대부분이 스스로 추락해 사라진다."),
    dict(name="crash_vs_win", part="causes", what="Per commander: Table I win rate vs own self-crashes per battle (JAX), MA-SPO and MA-PPO, with least-squares lines per algorithm; wide = 3v3/5v5/10v10 panels, narrow = 3v3 only.",
         src="crash_vs_win.csv, crash_corr.csv (numbers.json E.corr.*)",
         en=f"Self-crashes explain most of the seed variance: across the 28 paper-protocol MA-SPO commanders (JAX), the 3v3 win rate falls by about {abs(kn('crash_causes', 5)[1]):.0f} pp per additional self-crash per battle (r = {f2(kn('crash_causes', 5)[0])}). Circles: public-code update, squares: RLlib-style; lines: least-squares fits per algorithm.",
         ko=f"자기 추락이 시드 편차 대부분을 설명한다. 논문 방식 MA-SPO 지휘관 28개(JAX)에서 판당 자기 추락이 1대 늘 때 3대3 승률이 약 {abs(kn('crash_causes', 5)[1]):.0f} pp 낮다(r = {f2(kn('crash_causes', 5)[0])}). 원: 공개 코드식, 사각형: RLlib식, 선: 알고리즘별 최소제곱 직선."),
    dict(name="teamsize", part="causes", what="(a) Win rate vs team size for each of the 28 MA-SPO commanders (JSBSim; thin = one seed, thick = mean) vs the paper; (b) attrition model P(win | q, n) with our mean kill share q (filled) and the q the paper's values would need (hollow).",
         src="teamsize_per_commander.csv, teamsize_summary.json (final.json:teamsize), teamsize_attrition_model.csv (formula)",
         en=f"Our win rates rise with team size, the paper's fall. (a) Every one of the 28 MA-SPO commanders wins more at 10v10 than at 3v3 (JSBSim; thin: seeds, thick: mean; dashed: paper). (b) Attrition model: if each loss falls on the opponent with probability q, a constant q > 0.5 favours the stronger side more in larger battles; our mean q ({ts['q_mean_ours_jax']['3']:.2f}/{ts['q_mean_ours_jax']['5']:.2f}/{ts['q_mean_ours_jax']['10']:.2f}, JAX) predicts {ts['model_win_at_mean_q']['3']:.0f}/{ts['model_win_at_mean_q']['5']:.0f}/{ts['model_win_at_mean_q']['10']:.0f}%, whereas the paper's 90/87/83% would need q to fall from {ts['q_required_for_paper']['3']:.2f} to {ts['q_required_for_paper']['10']:.2f}.",
         ko=f"우리 승률은 팀이 커질수록 오르고 논문은 내려간다. (a) MA-SPO 지휘관 28개 모두 10대10이 3대3보다 높다(JSBSim; 가는 선: 시드, 굵은 선: 평균, 점선: 논문). (b) 소모 모델: 손실이 확률 q로 상대에게 떨어지면 0.5보다 큰 일정한 q는 큰 전투일수록 강한 쪽에 유리하다. 우리 평균 q({ts['q_mean_ours_jax']['3']:.2f}/{ts['q_mean_ours_jax']['5']:.2f}/{ts['q_mean_ours_jax']['10']:.2f}, JAX)는 {ts['model_win_at_mean_q']['3']:.0f}/{ts['model_win_at_mean_q']['5']:.0f}/{ts['model_win_at_mean_q']['10']:.0f}%를 예측하고, 논문의 90/87/83%는 q가 {ts['q_required_for_paper']['3']:.2f}에서 {ts['q_required_for_paper']['10']:.2f}로 떨어져야 나온다."),
    dict(name="update_style", part="causes", what="RLlib-style minus public-code MA-SPO win rate (JAX Table I) as the number of seeds per variant grows (1, 3, 5, 8 vs 8, 20 vs 8); 3v3 with Welch 95% CI where available and permutation p; 5v5 and 10v10 as small markers.",
         src="t1_update_style.csv (final.json:cmp_rl_hh, cmp_rl_hh5; numbers.json D.rllib_minus_public.*; 1- and 3-seed rows derived)",
         en=f"The commander update matters less than one seed suggests: the RLlib-style update looked {u('RL1_vs_HH1'):+.0f} pp better at 3v3 with one seed per variant, {u('RL3_vs_HH3'):+.1f} pp with three, {u('RL5_vs_HH5'):+.1f} pp with five and {u20.diff_pp:+.1f} pp with 20 vs. 8 seeds (Welch 95% CI {f1(u20.ci95_lo)} to {u20.ci95_hi:.1f} pp, permutation p = {u20.p_perm:.3f}); 5v5 and 10v10 differ less.",
         ko=f"지휘관 업데이트 방식의 효과는 시드 하나로 본 것보다 작다. RLlib식은 변형마다 시드 하나일 때 3대3에서 {u('RL1_vs_HH1'):+.0f} pp 높아 보였지만, 시드 3개씩 {u('RL3_vs_HH3'):+.1f} pp, 5개씩 {u('RL5_vs_HH5'):+.1f} pp, 20 대 8개에서 {u20.diff_pp:+.1f} pp(Welch 95% CI {f1(u20.ci95_lo)}~{u20.ci95_hi:.1f} pp, 순열 p = {u20.p_perm:.3f})이며 5대5·10대10은 차이가 더 작다."),
    dict(name="finetune", part="gaming", what="Controlled fine-tuning and opponent-randomization runs: seed-mean Table I win (JAX) with seed range; hollow = fine-tunes of one shared 30M base (not independent, N5), filled = independent seeds; D1b family in purple; dashed = paper. Wide: 3 sizes; narrow: 3v3 and 10v10.",
         src="ft_runs.csv (final.json:fam.C0..D1b)",
         en=f"Controlled fine-tuning runs: seed-mean Table I win rate (JAX) with the range over seeds. Win rates above the paper's appear only when the evaluation opponents are used for training (X vs. V1: {ftv('X', 3) - ftv('V1', 3):+.0f}/{ftv('X', 5) - ftv('V1', 5):+.0f}/{ftv('X', 10) - ftv('V1', 10):+.0f} pp); D1b never sees the test mix yet exceeds the paper. Hollow: fine-tunes of one shared 30M base (not independent); filled: independent seeds.",
         ko=f"통제된 미세조정 실험: 시드 평균 Table I 승률(JAX)과 시드 범위. 논문보다 높은 승률은 평가 상대로 학습할 때만 나온다(X 대 V1: {ftv('X', 3) - ftv('V1', 3):+.0f}/{ftv('X', 5) - ftv('V1', 5):+.0f}/{ftv('X', 10) - ftv('V1', 10):+.0f} pp). D1b는 평가 상대 혼합을 보지 않고도 논문보다 높다. 속 빈 표식: 하나의 30M 기준선을 미세조정(독립 아님), 채운 표식: 독립 시드."),
    dict(name="d1b_decomp", part="gaming", what="(a) Opponents eliminated per 3v3 battle split into shot down by us vs self-crashes (seed-1 commanders, 300 battles; D1b with unlimited ammunition from the measure run); (b) win rate with 10 bursts (hollow) and unlimited ammunition (filled) for MA-SPO public-code (8) and D1b (3), JAX.",
         src="d1b_decomposition.csv (final.json:crash, measure), ammo_per_commander.csv",
         en=f"How D1b wins. (a) {b.opp_self_crash_per_battle / b.kills_per_battle * 100:.0f}% of the opponents D1b eliminates crash by themselves ({b.opp_self_crash_per_battle:.2f} of {b.kills_per_battle:.2f} per battle). (b) With unlimited ammunition this waiting strategy fails: D1b falls to {amm(['D1b'], 'win_unlimited_pct', 3):.0f}/{amm(['D1b'], 'win_unlimited_pct', 5):.0f}/{amm(['D1b'], 'win_unlimited_pct', 10):.0f}%, while the public-code MA-SPO commanders rise. A case of specification gaming, not better air combat.",
         ko=f"D1b가 이기는 방식. (a) D1b가 없앤 상대의 {b.opp_self_crash_per_battle / b.kills_per_battle * 100:.0f}%는 스스로 추락한 것이다(판당 {b.kills_per_battle:.2f}대 중 {b.opp_self_crash_per_battle:.2f}대). (b) 탄약을 무제한으로 하면 이 기다리기 전략이 통하지 않아 D1b는 {amm(['D1b'], 'win_unlimited_pct', 3):.0f}/{amm(['D1b'], 'win_unlimited_pct', 5):.0f}/{amm(['D1b'], 'win_unlimited_pct', 10):.0f}%로 떨어지고, 공개 코드식 MA-SPO는 오른다. 더 나은 공중전이 아니라 명세 게이밍이다."),
    dict(name="crossplay", part="analysis", what="Cross-play league: score (wins + draws/2, both side assignments) of the row commander against the column commander, ordered by Bradley-Terry Elo (in brackets); blue = row wins, red = column wins. Narrow widths drop cell numbers and Elo labels.",
         src="xp_matrix.csv (xp_pairs.csv from results_v4/crossplay/xp_3v3_*of4.json; = crossplay.json:score), xp_ratings.csv",
         en=f"Cross-play league of {xs['participants']} commanders (3v3, {xs['battles']:,} battles): score of the row commander against the column commander (wins + draws/2, averaged over both side assignments), ordered by Bradley-Terry strength (Elo in brackets). HH: MA-SPO public-code, RL: RLlib-style, D1b, X, MARS: MA-MARS, PPO: MA-PPO, ATK: always-attack rule, SCR: the Table I script.",
         ko=f"지휘관 {xs['participants']}개의 교차 대전 리그(3대3, {xs['battles']:,}판): 행 지휘관이 열 지휘관을 상대로 얻은 점수(승 + 무/2, 양 진영 평균), Bradley-Terry 강도 순(괄호는 Elo). HH: MA-SPO 공개 코드식, RL: RLlib식, D1b, X, MARS: MA-MARS, PPO: MA-PPO, ATK: '항상 공격' 규칙, SCR: Table I 스크립트."),
    dict(name="xpcorr", part="analysis", what="Table I 3v3 win rate (scripted opponents, JAX) vs cross-play Bradley-Terry Elo for the 18 learned participants; narrow widths label selected points only.",
         src="xp_ratings.csv, xp_summary.json",
         en=f"The Table I ranking carries over to learned opponents: Table I 3v3 win rate vs. cross-play strength (Spearman ρ = {xs['spearman_table1_vs_elo']:.2f}, Pearson r = {xs['pearson_table1_vs_elo']:.2f}, n = {xs['n_corr']}).",
         ko=f"Table I 순위는 학습된 상대에게도 유지된다: Table I 3대3 승률 대 교차 대전 강도(Spearman ρ = {xs['spearman_table1_vs_elo']:.2f}, Pearson r = {xs['pearson_table1_vs_elo']:.2f}, n = {xs['n_corr']})."),
    dict(name="fresh", part="analysis", what="Win rate (JAX, 1000 battles) on seven evaluation conditions never used during development, per family (seed means): MA-SPO public-code (8), RLlib-style s1-8, X (3), D1b (3).",
         src="fresh_conditions.csv (final.json:fresh)",
         en=f"Generalization to evaluation conditions never used during development (JAX, seed means). D1b also generalizes (4v4: {frm('D1b', 'aggr_4v4'):.0f}% vs. {frm('HH', 'aggr_4v4'):.0f}% for the public-code commanders; twice the horizon: {frm('D1b', 'aggr_3v3_h2000'):.0f}% vs. {frm('HH', 'aggr_3v3_h2000'):.0f}%); engage-heavy opponents are hard for every family. October evaluation (RLlib-style seeds 1-8).",
         ko=f"개발 중 쓰지 않은 평가 조건으로의 일반화(JAX, 시드 평균). D1b도 일반화된다(4대4: {frm('D1b', 'aggr_4v4'):.0f}% 대 공개 코드식 {frm('HH', 'aggr_4v4'):.0f}%, 2배 지평: {frm('D1b', 'aggr_3v3_h2000'):.0f}% 대 {frm('HH', 'aggr_3v3_h2000'):.0f}%). 추적 위주 상대는 모든 계열에 어렵다. 10월 평가(RLlib식 시드 1~8)."),
    dict(name="devices", part="beyond", what="Beyond reproduction. Per October commander (sorted by the no-device win rate): 3v3 win rate with no device, the shield, the safe attack skill and all three devices (shield + safe skill + flight-phase geofence); (a) JAX, same 500 battles, (b) JSBSim, same 300 stored Table I battles. P = public-code, R = RLlib-style update.",
         src="dev_per_commander_jax.csv, dev_per_commander_jsbsim.csv, dev_family_*.csv (improve_summary.json)",
         en=f"Beyond reproduction: test-time safety devices, no retraining (not part of MA-SPO). Each of the 16 October commanders on the same battles with no device, the shield (modelled on Auto-GCAS), the safe attack skill and all three devices (+ flight-phase geofence). All three raise the mean from {dv.loc[('ALL', 'none')].win:.1f}% to {dv.loc[('ALL', 'safe_shield_geo')].win:.1f}% in JAX and from {dvj.loc[('ALL', 'shield')].none:.1f}% to {dvj.loc[('ALL', 'safe_shield_geo')].shield:.1f}% in JSBSim; all 16 commanders improve (sign test p = 3×10⁻⁵).",
         ko=f"재현 너머: 재학습 없이 시험 때만 붙이는 안전 장치(MA-SPO의 일부가 아님). 10월 지휘관 16개를 같은 전투에서 장치 없음, 방패(Auto-GCAS를 본뜸), 안전 공격 스킬, 세 장치 모두(+ 비행 단계 경계 장치)로 평가했다. 세 장치는 평균을 JAX {dv.loc[('ALL', 'none')].win:.1f}% → {dv.loc[('ALL', 'safe_shield_geo')].win:.1f}%, JSBSim {dvj.loc[('ALL', 'shield')].none:.1f}% → {dvj.loc[('ALL', 'safe_shield_geo')].shield:.1f}%로 올리고 16개 모두 오른다(부호 검정 p = 3×10⁻⁵)."),
    dict(name="ensemble", part="beyond", what="Beyond reproduction. Commander ensemble (JAX, same 500 battles): the 16 single commanders (gray dots, mean bar) and the ensemble by averaged option probabilities (filled diamond) or majority vote (hollow square), without devices, with all devices, against the rule-based opponent with and without the shield.",
         src="ens_ensemble.csv (plan_summary.json:ensemble), dev_per_commander_jax.csv",
         en=f"Beyond reproduction: a commander ensemble (JAX only). Averaging the option probabilities of the 16 commanders wins {ens.loc['prob|none'].win:.1f}% of the same 500 battles (majority vote {ens.loc['vote|none'].win:.1f}%) against a member mean of {ens.loc['prob|none'].members_mean:.1f}%, but never beats the best single commander ({ens.loc['prob|none'].members_max:.1f}%).",
         ko=f"재현 너머: 지휘관 앙상블(JAX만). 지휘관 16개의 옵션 확률을 평균하면 같은 500판에서 {ens.loc['prob|none'].win:.1f}%(다수결 {ens.loc['vote|none'].win:.1f}%)를 이겨 구성원 평균 {ens.loc['prob|none'].members_mean:.1f}%보다 높지만, 가장 좋은 단일 지휘관({ens.loc['prob|none'].members_max:.1f}%)을 넘지 못한다."),
    dict(name="planner", part="beyond", what="Beyond reproduction. Model-based test-time rollout planner in JSBSim: (a) each October commander on the same 100 battles without (gray) and with planning (rose); (b) per-battle aircraft accounting over 1,600 battles: what happens to the 3 opponents and the 3 own aircraft (shot down, crashed, survived).",
         src="plan_per_commander.csv, plan_battles_jsbsim.csv (results_v4/plan_jsbsim/*), plan_summary.json",
         en=f"Beyond reproduction: model-based test-time planning, which uses the full state and the simulator as its model (not part of MA-SPO). (a) Each of the 16 October commanders on the same 100 JSBSim battles without and with planning: {r1h(pl['off'])}% → {r1h(pl['plan'])}%, all 16 improve; {pl['wins_gained']} battles are won only with planning and {pl['wins_lost']} only without. (b) Per battle the planner, which changes {pl['changed']:.1f}% of the decisions, nearly doubles the opponents shot down ({pl['shot_off']:.2f} → {pl['shot_plan']:.2f}) and nearly removes own crashes ({pl['own_crash_off']:.2f} → {pl['own_crash_plan']:.2f}).",
         ko=f"재현 너머: 전체 상태와 시뮬레이터를 모델로 쓰는 시험 시점 계획(MA-SPO의 일부가 아님). (a) 10월 지휘관 16개를 같은 JSBSim 100판에서 계획 없이/계획과 함께 평가: {r1h(pl['off'])}% → {r1h(pl['plan'])}%, 16개 모두 오른다. 계획으로만 이긴 판 {pl['wins_gained']}, 계획 없이만 이긴 판 {pl['wins_lost']}. (b) 결정의 {pl['changed']:.1f}%만 바꾸지만 판당 격추한 상대가 {pl['shot_off']:.2f} → {pl['shot_plan']:.2f}대로 거의 두 배가 되고 우리 추락은 {pl['own_crash_off']:.2f} → {pl['own_crash_plan']:.2f}대로 거의 사라진다."),
    dict(name="training_changes", part="beyond", what="Beyond reproduction. Four changes to training, per-seed differences (gray) and seed means (blue diamond) for seven evaluations: (a) B1 opponent pool vs paired +10M control (3 seeds), (b) B2 extra observations vs same-seed baseline (5), (c) B4 target selection vs same-seed baseline (5), (d) evaluation-length battles vs paired +10M control (8).",
         src="train_per_commander.csv (per-seed differences recomputed; equal to train_paired.csv / train_same_seed.csv means)",
         en=f"Beyond reproduction: four changes to training, none with an established gain. Differences to the reference, per seed (gray) and mean (blue). B1 (opponent pool, +10M): Table I 3v3 {tpd('ftpool', 'T1_3'):+.1f} pp (p = {tpd('ftpool', 'T1_3', 'p'):.2f}); B2 (extra observations): {tss.loc[('obs', 'T1_3')].d:+.1f} pp; B4 (target selection): {tss.loc[('tgt', 'T1_3')].d:+.1f} pp; evaluation-length battles: {tpd('ftctrlh', 'T1_3'):+.1f} pp over a paired control (p = {tpd('ftctrlh', 'T1_3', 'p'):.3f}) but {tpd('ftctrlh', 'IMP_safe_shield_geo'):+.1f} pp with all safety devices. B2/B4 are compared with independent runs of the same seed number, not paired controls.",
         ko=f"재현 너머: 학습 변경 4가지, 확실한 이득 없음. 기준과의 차이, 시드별(회색)과 평균(파랑). B1(상대 풀, +10M): Table I 3대3 {tpd('ftpool', 'T1_3'):+.1f} pp(p = {tpd('ftpool', 'T1_3', 'p'):.2f}); B2(관측 보강): {tss.loc[('obs', 'T1_3')].d:+.1f} pp; B4(목표 선택): {tss.loc[('tgt', 'T1_3')].d:+.1f} pp; 평가 길이 전투: 짝 대조군보다 {tpd('ftctrlh', 'T1_3'):+.1f} pp(p = {tpd('ftctrlh', 'T1_3', 'p'):.3f})지만 안전 장치를 모두 쓰면 {tpd('ftctrlh', 'IMP_safe_shield_geo'):+.1f} pp. B2/B4는 짝 대조군이 아니라 같은 시드 번호의 독립 실행과 비교했다."),
    dict(name="safe_skills", part="beyond", what="(a) 300 s one-on-one crash rate of each L4 skill against the L4 league, original vs fine-tuned with the potential-based altitude term (lf2alt); (b) always-attack rule in 3v3 (JAX, 1000 battles): own self-crashes per battle and W/D/L with original, safe-without-altitude-term and safe attack skills.",
         src="safe_skill_1v1.csv (results_v4/lf, lf2), crash_diagnosis.csv (gpu_attack_*)",
         en=f"Safer skills. (a) Fine-tuning on 300 s episodes with a potential-based altitude term lowers the crash rate in one-on-one evaluations (A-4 attack {ssv('A-4', 'attack', 'orig', 'crash_pct'):.0f}% → {ssv('A-4', 'attack', 'lf2alt', 'crash_pct'):.0f}%, kills {ssv('A-4', 'attack', 'orig', 'kill_pct'):.0f}% → {ssv('A-4', 'attack', 'lf2alt', 'kill_pct'):.0f}%). (b) In 3v3 battles of the always-attack rule, own self-crashes fall from {ga.own_self_crash_per_battle:.2f} to {gl.own_self_crash_per_battle:.2f} per battle with the altitude term, but only to {cd.loc['gpu_attack_lf2lib_lf2_cf16cA4_3v3'].own_self_crash_per_battle:.2f} without it.",
         ko=f"더 안전한 스킬. (a) 300초 에피소드와 고도 퍼텐셜 항으로 더 학습하면 1대1 평가의 추락률이 준다(A-4 공격 {ssv('A-4', 'attack', 'orig', 'crash_pct'):.0f}% → {ssv('A-4', 'attack', 'lf2alt', 'crash_pct'):.0f}%, 격추 {ssv('A-4', 'attack', 'orig', 'kill_pct'):.0f}% → {ssv('A-4', 'attack', 'lf2alt', 'kill_pct'):.0f}%). (b) '항상 공격' 규칙의 3대3에서 판당 자기 추락은 고도 항이 있으면 {ga.own_self_crash_per_battle:.2f} → {gl.own_self_crash_per_battle:.2f}대, 없으면 {cd.loc['gpu_attack_lf2lib_lf2_cf16cA4_3v3'].own_self_crash_per_battle:.2f}대로만 준다."),
    dict(name="failure", part="beyond", what="Unit B (RLJ) failure decomposition: (a) own aircraft lost per 3v3 battle split into self-crashes (hatched) and shot down, one row per paper-protocol MA-SPO commander (28, JSBSim, 300 battles each) sorted by win rate (printed at the bar end); (b) win rate vs own self-crashes per battle; (c) win rate vs own aircraft shot down per battle (least-squares lines, Pearson r).",
         src="crash_vs_win.csv (t1_runs.csv; results_v4/table1_jsbsim_*_3v3.json)",
         en=f"Where the commanders lose (28 paper-protocol MA-SPO commanders, JSBSim Table I 3v3, 300 battles each). (a) Own aircraft lost per battle: self-crashes (hatched) vs. shot down; rows sorted by win rate (number at the bar end). Self-crashes are {fail_share:.0f}% of all own losses. (b) The win rate falls with the self-crash rate (r = {f2(fail_r_sc)}, {fail_k_sc:.0f} pp per self-crash per battle), (c) but not with the rate of being shot down (r = {f2(fail_r_sd)}).",
         ko=f"지휘관은 어디서 지는가(논문 방식 MA-SPO 지휘관 28개, JSBSim Table I 3대3, 각 300판). (a) 판당 우리 손실: 자기 추락(빗금) 대 격추됨; 행은 승률 순(막대 끝 숫자). 자기 추락이 전체 손실의 {fail_share:.0f}%다. (b) 승률은 자기 추락률과 함께 떨어지지만(r = {f2(fail_r_sc)}, 판당 추락 1대당 {fail_k_sc:.0f} pp), (c) 격추당하는 비율과는 무관하다(r = {f2(fail_r_sd)})."),
    dict(name="devices_variance", part="beyond", what="Unit B (RLJ) interventional evidence: (a) Table I 3v3 win rate of each of the 16 commanders (JAX, same 500 battles) with no device, the shield, the safe attack skill and all three devices, with the between-commander SD per condition; (b) gain of all three devices vs the commander's self-crash rate without devices, JAX (circles) and JSBSim (squares), least-squares lines and Pearson r.",
         src="dev_per_commander_jax.csv, dev_per_commander_jsbsim.csv (improve_summary.json)",
         en=f"Removing crashes removes the seed spread (not part of MA-SPO). (a) Each of the 16 commanders on the same 500 JAX battles: the between-commander SD of the win rate falls from {dvsd['none']:.1f} pp with no device to {dvsd['shield_own']:.1f} pp (shield), {dvsd['safe_own']:.1f} pp (safe attack skill) and {dvsd['safe_shield_geo']:.1f} pp (all three devices), i.e. the devices remove {dv_var_removed:.0f}% of the between-seed variance. (b) The gain of all three devices grows with the commander's self-crash rate without devices (r = {dv_r_jax:.2f} in JAX, {dv_r_jsb:.2f} in JSBSim).",
         ko=f"추락을 없애면 시드 편차도 사라진다(MA-SPO의 일부가 아님). (a) 지휘관 16개를 같은 JAX 500판에서: 승률의 지휘관 간 SD가 장치 없음 {dvsd['none']:.1f} pp에서 방패 {dvsd['shield_own']:.1f} pp, 안전 공격 스킬 {dvsd['safe_own']:.1f} pp, 세 장치 모두 {dvsd['safe_shield_geo']:.1f} pp로 줄어, 장치가 시드 분산의 {dv_var_removed:.0f}%를 없앤다. (b) 세 장치의 이득은 장치 없을 때의 자기 추락률과 함께 커진다(r = JAX {dv_r_jax:.2f}, JSBSim {dv_r_jsb:.2f})."),
    dict(name="key_results", part="summary", what="Slide / overview figure: (1) Table I in JSBSim, 28 MA-SPO seeds (bar = mean, whisker = seed range) vs paper (dashed); (2) equivalence headline -0.17 pp; (3) MA-SPO - MA-PPO with 95% CI vs the paper's gap (dashed); (4) beyond reproduction, 3v3 JSBSim: no addition vs safety devices (300 battles) and no addition vs planner (first 100 battles). Extra 16:9 'slide' variant in Pretendard.",
         src="t1_family_summary.csv, s2s_summary.csv, t1_spo_vs_ppo.csv, dev_family_jsbsim.csv, plan_summary.json",
         en=f"Key results at a glance. Top left: Table I in JSBSim, 28 MA-SPO seeds (bars: mean, whiskers: range over seeds) against the paper (dashed). Top right: our JAX port is statistically equivalent to JSBSim (mean win-rate difference {f2(s2.mean_diff_pp)} pp over {int(s2.pairs)} pairs). Bottom left: MA-SPO beats MA-PPO by {gap_j[0]:+.1f}/{gap_j[1]:+.1f}/{gap_j[2]:+.1f} pp (28 vs. 28 seeds, JSBSim, 95% CI) against the paper's +2/+5/+3. Bottom right, beyond reproduction (no retraining): safety devices {dvj.loc[('ALL', 'shield')].none:.1f}% → {dvj.loc[('ALL', 'safe_shield_geo')].shield:.1f}% and the rollout planner {r1h(pl['off'])}% → {r1h(pl['plan'])}% (3v3, JSBSim, 16 commanders); neither is part of MA-SPO training.",
         ko=f"핵심 결과 한눈에 보기. 왼쪽 위: JSBSim Table I, MA-SPO 시드 28개(막대: 평균, 수염: 시드 범위) 대 논문(점선). 오른쪽 위: JAX 이식은 JSBSim과 통계적으로 동등하다({int(s2.pairs)}쌍의 평균 승률 차 {f2(s2.mean_diff_pp)} pp). 왼쪽 아래: MA-SPO가 MA-PPO보다 {gap_j[0]:+.1f}/{gap_j[1]:+.1f}/{gap_j[2]:+.1f} pp 높다(28 대 28, JSBSim, 95% CI; 논문 +2/+5/+3). 오른쪽 아래, 재현 너머(재학습 없음): 안전 장치 {dvj.loc[('ALL', 'shield')].none:.1f}% → {dvj.loc[('ALL', 'safe_shield_geo')].shield:.1f}%, 롤아웃 계획 {r1h(pl['off'])}% → {r1h(pl['plan'])}%(3대3, JSBSim, 지휘관 16개). 둘 다 MA-SPO 학습의 일부가 아니다."),
]


def minus(t):
    """typographic minus for negative numbers (after a space, '(' or '~'); hyphens in ranges like 2-4 stay"""
    import re
    return re.sub(r"(?<=[\s(~])-(?=\d)", "−", t)


def main():
    L = ["# R/figures — figure catalogue", "",
         "All figures are rebuilt from `R/data` only by `renewal/figures_src/make_all.py` (modules `figs_repro.py`, `figs_causes.py`, "
         "`figs_beyond.py`; style in `style.py`). Rebuild everything:", "",
         "```", "python renewal/figures_src/make_all.py            # all registered figures, languages and widths (+ key_results slide)",
         "python renewal/figures_src/make_all.py --only planner --lang ko --width col --sheets",
         "python renewal/figures_src/write_figures_md.py      # this file", "```", "",
         "## Files", "",
         "`R/figures/<lang>/<name>_<width>.pdf|png` — `lang` = `en` (Times New Roman + STIX math) or `ko` (Noto Sans KR); `width` = "
         + ", ".join(f"`{k}` ({v} in)" for k, v in WIDTHS.items())
         + ". PDFs are vector with TrueType (Type 42) fonts embedded and subset (no Type 3, no DejaVu); PNGs are 300 dpi. The page width of every "
           "file equals the nominal width, so include them at 100 % (`\\includegraphics[width=\\linewidth]` at the matching layout). "
           "`key_results_slide.pdf|png` (13.33 × 7.5 in, Pretendard) is the 16:9 slide version. `_review/sheet_<name>.png` are contact sheets "
           "of all variants used for visual QA.", "",
         "Layout: widths below 4.5 in (`single`, `col`) use stacked layouts; a few narrow variants show a subset (noted per figure).", "",
         "## Design rules applied", "",
         "- Palette exactly as BRIEF §5: MA-SPO `#1F5AA6`, MA-PPO `#B5651D`, MA-MARS `#2A9D8F`, FC-SPO `#7F7F7F`, D1b `#7B4FA0`, paper `#111111` "
         "dashed, JAX `#3B7DD8`, JSBSim `#C2410C`, blue/red team `#2F6FDE`/`#D64545`, shield/safe skill/geofence/planner "
         "`#0EA5E9`/`#16A34A`/`#F59E0B`/`#E11D48`, ink/muted/grid `#111827`/`#6B7280`/`#E5E7EB` on white.",
         "- Derived roles (documented, no new identities): one-hue slate ordinal ramp `#94A3B8` → `#64748B` → `#334155` (validated with the "
         "dataviz `--ordinal` check: monotone lightness, light end 2.56:1 on white) for ordered categories — options attack/engage/defend "
         "(dark → light), battle sizes 3/5/10 (light → dark), L2-fix steps (4-step variant); W/D/L = blue team / neutral `#C9CED6` / red team "
         "(row-vs-column diverging map of the cross-play matrix uses the same poles with a gray midpoint); 'without' / reference = `#9CA3AF`; "
         "cause decompositions use ink `#334155` (shot down) + gray with 45°/135° hatching (self-crashes) so they read in grayscale.",
         "- Colour-vision check (dataviz validator, white surface, all pairs): MA-SPO/MA-PPO/MA-MARS pass (worst CVD ΔE 13.1). **MA-SPO "
         "`#1F5AA6` vs D1b `#7B4FA0` fails** (protan ΔE 1.1, normal 12.2) and the device colours sit in the warn band (safe vs geofence ΔE 7.0; "
         "shield 2.77:1 and geofence 2.15:1 contrast). Therefore every figure that shows MA-SPO and D1b together also separates them by marker "
         "shape (circle/square vs diamond) and labels, and device colours always come with markers and direct labels. A palette change is a "
         "BRIEF decision; a validated alternative for D1b (#A170EB) is proposed in 00_brief/DECISIONS.md.",
         "- Typography 7–8.5 pt at print size (ticks 7.5, labels 8, titles 8.5 bold, annotations ≥ 6.3 pt only inside dense matrices); thin "
         "spines (0.6 pt), solid hairline grids, legends without frames, text in ink (never series colours), U+2212 minus signs.",
         "- Honesty: 'beyond reproduction' figures (devices, ensemble, planner, training_changes, safe_skills) say in the caption that they are "
         "not part of MA-SPO; simulators and seed scopes are named in every caption.", "",
         "## Figures", ""]
    for f in FIGS:
        L.append(f"### `{f['name']}` — {f['part']}")
        L.append("")
        L.append(f"**Shows.** {f['what']}")
        L.append("")
        L.append(f"**Data.** {f['src']}")
        L.append("")
        L.append(f"**Caption (EN).** {minus(f['en'])}")
        L.append("")
        L.append(f"**캡션 (KO).** {minus(f['ko'])}")
        L.append("")
        files = sorted(x for x in os.listdir(os.path.join(FIGROOT, "en")) if x.startswith(f["name"] + "_") and x.endswith(".pdf"))
        L.append("**Files.** " + ", ".join(f"`en/{x}`" for x in files) + " (and the same names under `ko/`).")
        L.append("")
    os.makedirs(FIGROOT, exist_ok=True)
    with open(os.path.join(FIGROOT, "FIGURES.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote FIGURES.md with", len(FIGS), "figures")


if __name__ == "__main__":
    main()
