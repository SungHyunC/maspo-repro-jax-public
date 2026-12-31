# Reproducing MA-SPO Hierarchical Air Combat: JAX GPU Training with JSBSim Verification

[한국어](README.md) | **English**

<p align="center">
  <img src="docs/gallery/replays/blender_follow_kill.gif" width="900" alt="A JSBSim battle of a trained MA-SPO commander rendered in Blender: a blue F-16 chases and shoots down a red A-4">
  <br><sub>A JSBSim battle of one of our trained MA-SPO commanders, re-rendered in Blender. Replays are for illustration only; no reported number comes from them.</sub>
</p>

> **1st place in the Grade 3–4 division at CODE ON STAGE, the department's 28th academic festival** (final round 2026-12-09, presented by Sunghyun Kim)<br>
> Project Semester, fall 2026 · Team TOP-GUN: Sunghyun Kim (lead), Minkyu Choi · Advisor: Prof. Byungjin Cho

We independently reproduced a hierarchical multi-agent reinforcement learning (MARL) paper on formation air combat: Selmonaj et al., *Coordinated Strategies in Realistic Air Combat by Hierarchical Multi-Agent Reinforcement Learning* (IEEE ICA 2025, [arXiv:2510.11474](https://arxiv.org/abs/2510.11474)). The goal was to find out which of the paper's numbers hold, and why the others differ.

We re-implemented the authors' high-fidelity flight-dynamics (JSBSim) environment in JAX and trained on GPUs. Every trained policy was then evaluated again, unchanged, in the original JSBSim environment. We trained 28 seeds per algorithm and evaluated 2,740,340 battles up to 1 December.

## Verdict: partially reproduced

| Claim in the paper | Our result |
|---|---|
| The hierarchy is essential (flat FC-SPO wins 0 %) | **Reproduced.** The flat policy wins at most 5 %. |
| MA-SPO wins 90 / 87 / 83 % (3v3 / 5v5 / 10v10) | **3v3 and 5v5 lie inside our seed distribution.** The JSBSim mean over 28 seeds is 81.4 / 85.8 / 92.4 %. The paper's 3v3 value sits at our 93rd percentile; 2 of 28 seeds reach 90 %. |
| Win rate falls as the teams grow | **Not reproduced.** In all 28 seeds 10v10 is 4–28 pp higher than 3v3. Only one seed (82 %) is below the paper's 10v10 value (83 %). |
| MA-SPO beats MA-PPO (+2–5 pp) | **Most of the lead comes from the training settings, but after equal tuning MA-SPO is still ahead against the paper's evaluation opponent.** When MA-PPO uses MA-SPO's hyperparameters, as in the paper, MA-SPO is +11.2 / +14.1 / +13.3 pp ahead (Welch p < 10⁻⁴). When both are tuned with the same procedure the lead shrinks to +6.2 / +2.7 / +0.4 pp. The gap is clear only at 3v3 in JSBSim and at all three sizes in JAX ([Section 6](#6-december-gap-filling-experiments)). |

What moved the numbers most was not the algorithm but the **training seed** (3v3 win rates differ by up to about 28 pp even with identical settings). Two rules that the paper does not describe also changed the results a lot: a **10-burst cannon limit** and **self-crashes at the altitude limits** (62 % of our lost aircraft).

<p align="center">
  <img src="docs/img/en/table1.png" width="900" alt="Table I win rates of 28 MA-SPO and 28 MA-PPO commanders in JAX and JSBSim compared with the paper">
</p>

## At a glance

| Item | Details |
|---|---|
| Paper | Selmonaj, Del Rio, Schneider, Antonucci, IEEE ICA 2025 · [arXiv:2510.11474](https://arxiv.org/abs/2510.11474) · authors' code [IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat) |
| Team | TOP-GUN: Sunghyun Kim (lead), Minkyu Choi · Advisor: Prof. Byungjin Cho |
| Timeline | 2026-09-27 first server run → 12-01 main experiments done → 12-02..06 gap-filling experiments → 12-09 festival final |
| Hardware | Shared lab server (32 CPU cores, 2–4 MIG slices of an NVIDIA A100, Linux). On 2026-12-10 we re-ran an evaluation on a personal PC (WSL2, RTX 4070 Ti SUPER). |
| Scale | Up to 1 December: 151 commander training runs (incl. fine-tunes, ≈3.3×10⁹ commander steps) and 2,740,340 evaluated battles, about 1.9 years of 32-core CPU time at JSBSim speed. The December checks trained 16 more commanders (≈350 A100 MIG slice-hours). |
| Training speed | 143–151 h per commander (public code on our 32-core CPU, extrapolated from measured throughput) → 21 h on one A100 MIG slice, ≈7×. Against the at most 30 h per commander reported in the paper the ratio is ≈1.4×. A 1,000-battle 3v3 evaluation went from ~1 h to ~5 min. |
| Outputs | JAX flight dynamics, environments and trainers; a five-step equivalence check; weights and evaluations of 28 seeds per algorithm; a pygame analysis dashboard (15 pages); a 3D replay viewer and Blender renders; a demo video; the final report and slides |

## News

- **2026-12-31** Corrected the conclusion on MA-SPO vs MA-PPO. We tuned MA-SPO with the procedure used for MA-PPO: most of its lead comes from the training settings, but against the paper's evaluation opponent MA-SPO is still ahead after equal tuning ([Section 6](#6-december-gap-filling-experiments)).
- **2026-12-10** All MA-SPO repositories now live in this one public repository.
  - The README is split into Korean (default) and English.
  - About 80 images of experiment screens, dashboard pages, replays and slides are collected in [Activity photos and experiment records](#9-activity-photos-and-experiment-records).
  - Added the [Project Semester report and slides](#15-documents-and-slides) and the festival slides and demo video.
  - We re-ran this README's evaluation command on an RTX 4070 Ti SUPER; it matched the stored result within 0.5 pp ([Section 10](#10-re-running-the-readme-command-2026-12-10)).
  - Some dashboard captions now follow the final claims (±1 pp equivalence margin; a p value that is invalid for two groups of unequal size was removed).
- **2026-12-09** 1st place in the Grade 3–4 division at the CODE ON STAGE festival final.
- **2026-12-02..06** Five gap-filling experiments ([Section 6](#6-december-gap-filling-experiments)).
- **2026-12-01** Main experiments finished: 28 seeds each of MA-SPO and MA-PPO.

The repository as submitted to the festival (2026-12-02) is kept unchanged on the [`release`](https://github.com/SungHyunC/maspo-repro-jax-public/tree/release) branch (commit `5348752`). That branch is locked against changes.

## Contents

1. [Project overview](#1-project-overview)
2. [The paper](#2-the-paper)
3. [How we reproduced it](#3-how-we-reproduced-it)
4. [Main results](#4-main-results)
5. [Why the numbers differ](#5-why-the-numbers-differ)
6. [December gap-filling experiments](#6-december-gap-filling-experiments)
7. [Cross-play league](#7-cross-play-league)
8. [Beyond reproduction: test-time devices](#8-beyond-reproduction-test-time-devices)
9. [Activity photos and experiment records](#9-activity-photos-and-experiment-records)
10. [Re-running the README command (2026-12-10)](#10-re-running-the-readme-command-2026-12-10)
11. [Weekly timeline](#11-weekly-timeline)
12. [Problems and how we solved them](#12-problems-and-how-we-solved-them)
13. [Use of generative AI and verification rules](#13-use-of-generative-ai-and-verification-rules)
14. [Limitations, next steps and self-assessment](#14-limitations-next-steps-and-self-assessment)
15. [Documents and slides](#15-documents-and-slides)
16. [Quick start: analysis dashboard](#16-quick-start-analysis-dashboard)
17. [Install and run: training and evaluation](#17-install-and-run-training-and-evaluation)
18. [Repository map](#18-repository-map)
19. [Repository merge and what is not included](#19-repository-merge-and-what-is-not-included)
20. [Citation and license](#20-citation-and-license)

---

## 1. Project overview

### 1.1 Background

Air-combat RL on a high-fidelity flight-dynamics simulator takes days per training run, so most papers in this area report one or two runs. Yet RL results are known to vary strongly with the random seed, implementation details and the evaluation protocol. A single run is not enough to rank methods.

This project reproduces a recent hierarchical MARL air-combat study. Formations of F-16s and A-4s fly close-range, cannon-only combat on JSBSim flight dynamics. Low-level policies (skills: attack, engage, defend) set the control surfaces, throttle and trigger every 0.1 s. A high-level policy (commander) per airframe picks a skill for each aircraft every 1.5 s. The commanders are trained with MA-SPO, and the paper reports 3v3 / 5v5 / 10v10 win rates of 90 / 87 / 83 % against an aggressive scripted opponent.

### 1.2 Research questions

- **Reproduction.** If we implement the paper as written (plus the authors' answers) and train many seeds, do the paper's win rates, team-size trend and baseline gap hold?
- **Simulator equivalence.** Can a policy trained in our JAX re-implementation be used unchanged in the original simulator, JSBSim?
- **Causes.** Where the numbers differ, how much do the training seed, implementation details and undocumented environment rules each contribute?
- **After training.** How much do test-time devices or planning add to a trained commander, and how is that gain told apart from a better training method?

### 1.3 Plan versus what we did

The project proposal planned 1v1 self-play and league training, then a 2v2 formation extension. We instead took the study above as the reference, since it already contains self-play, league training and formation cooperation. Running its public code as-is gave win rates far from the paper (50–65 %), so finding the cause of that gap became the core of the project.

| Planned | Done |
|---|---|
| A GPU-parallel simulator in JAX | JSBSim (F-16, A-4) and the HHMARL environments and trainers ported to JAX, with a five-step equivalence check |
| 1v1 self-play and league training, Elo ratings | Self-play and league stages of the skill curriculum reproduced; a cross-play league of trained commanders and scripted opponents (24 entrants after the December extension, Bradley–Terry ratings) |
| 2v2 formation cooperation and competition | Mixed-type 3v3 / 5v5 / 10v10 battles; MA-SPO vs MA-PPO with 28 seeds each, plus 8 tuned MA-PPO seeds |
| Paper submission | Four manuscripts written (not yet submitted; not in this repository) |
| Open-source release, dashboard, 3D replay viewer | This public repository, a pygame analysis dashboard, a 3D replay viewer and a demo video |

---

## 2. The paper

**Selmonaj, Del Rio, Schneider, Antonucci. *Coordinated Strategies in Realistic Air Combat by Hierarchical Multi-Agent Reinforcement Learning.* IEEE ICA 2025.** [arXiv:2510.11474](https://arxiv.org/abs/2510.11474) · authors' code [IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat)

<p align="center"><img src="docs/img/en/architecture.png" width="900" alt="Control structure of one 3v3 battle. On the blue team a commander network per airframe picks a skill for each aircraft every 1.5 s and the skill networks fly every 0.1 s. The red team's skills are picked by a fixed script"></p>

| | What the paper does |
|-|-|
| **Task** | Three-dimensional formation air combat between F-16s and A-4s on JSBSim flight dynamics (100 Hz). Two teams of 3, 5 or 10 aircraft fight with cannons only. The cannon reaches 3.5 km within an 8° half-angle cone, and while firing each physics step scores a kill with 80 % probability. Both teams start at equal strength at the same time. A team wins by destroying all opponents; if aircraft on both sides survive until the time limit, it is a draw. |
| **Hierarchy** | Low-level **skill networks** fly each aircraft every 0.1 s. Each airframe has three skills, attack (close in and fire), engage and defend, trained in a four-level curriculum (L1–L4) against stronger and stronger opponents. One **commander network** per airframe type is shared by all aircraft of that type. Every 1.5 s it looks at the aircraft's own view (itself, the two nearest enemies, the nearest friend) and picks the skill that aircraft uses. |
| **Training** | Commanders are trained with **MA-SPO**, a multi-agent extension of Simple Policy Optimization (SPO, [arXiv:2401.16025](https://arxiv.org/abs/2401.16025)). The actor is shared and the critic sees the whole team (centralized training, decentralized execution: CTDE). Baselines are MA-PPO and FC-SPO, a flat policy without the hierarchy. |
| **Evaluation (Table I)** | Commanders trained in 3v3 are placed unchanged in 5v5 and 10v10. The opponent is a script that picks attack / engage / defend with probability 70 / 20 / 10 %. A battle lasts up to 1,000 commander steps (1,500 s), ten times the training length. |
| **Claims** | MA-SPO wins 90 / 87 / 83 % of 3v3 / 5v5 / 10v10 battles, MA-PPO 88 / 82 / 80 %, and FC-SPO never wins. The hierarchy is essential and MA-SPO is slightly better than MA-PPO. |

SPO keeps PPO's probability ratio. Instead of clipping, it adds a quadratic penalty that grows as the ratio moves away from 1, scaled by the size of the advantage.

$$
L^{\mathrm{PPO}}(\theta)=\mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\,\hat{A}_t\right)\right],
\qquad
L^{\mathrm{SPO}}(\theta)=\mathbb{E}_t\left[\rho_t\hat{A}_t-\frac{|\hat{A}_t|}{2\epsilon}\left(\rho_t-1\right)^{2}\right]
$$

Here $\rho_t=\pi_\theta(a_t\mid o_t)/\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)$ is the probability ratio and $\hat{A}_t$ the advantage estimate. PPO cuts the gradient once $\rho_t$ leaves $[1-\epsilon,\ 1+\epsilon]$ in the direction that would increase the objective; SPO keeps pulling $\rho_t$ back towards 1 through the penalty.

---

## 3. How we reproduced it

<p align="center"><img src="docs/img/en/pipeline.png" width="900" alt="Reproduction pipeline: the paper and the authors' code, our JAX port of the flight dynamics, environments and trainers, skills and commanders trained on GPU, evaluation in JAX and JSBSim, and beyond the paper the test-time devices and retraining experiments"></p>

The whole pipeline is **train in JAX, verify in JSBSim**.

1. Train 24 skills (3 skills × 4 levels × 2 airframes) and the commanders on GPU in the JAX simulator.
2. Put every trained commander, unchanged, into the original JSBSim and evaluate it again: 1,000 battles per size in JAX, 300 / 200 / 100 in JSBSim.
3. Generate the statistics, figures and dashboard from the result files by script. Every number in the documents and slides is checked against one reference table.

### 3.1 Tech stack

| Part | Technology | Purpose and reason |
|---|---|---|
| Flight dynamics | JSBSim 1.3.0 (F-16, A-4) | The paper's simulator and the final judge of every reproduced win rate |
| GPU simulator | JAX (Python 3.12, CUDA 12) | Thousands of battles in parallel on one GPU (`vmap`), compiled ahead of execution (`jit`) |
| Reference code | HHMARL public code (PyTorch) | The authors' implementation. It has no license, so we ship only our changes as a patch |
| Algorithms | MA-SPO, MA-PPO (CTDE) | The paper's method and baseline, with both public-code-style and RLlib-style updates |
| Statistics | Welch tests, equivalence tests (TOST), Bradley–Terry, Holm correction | Seed-to-seed differences, simulator equivalence, league ratings, multiple comparisons |
| Visualization and release | pygame, Blender, Matplotlib, GitHub | Analysis dashboard, 3D replays and renders, figures, open code and data |

### 3.2 Environment and training procedure

- **Aircraft and rules.** JSBSim F-16s and A-4s fight with cannons only (3.5 km range, 8° half-angle). Leaving the 2.5–10 km altitude band or the map counts as a crash. The public code also has a **10-burst cannon limit per aircraft** that the paper does not mention.
- **Skill curriculum.** Attack, engage and defend are trained in four levels. L1 and L2 fight scripted opponents, L3 is self-play against the L2 policy of the same skill, and L4 is a league in which each battle draws one of the three skills' L3 policies.
- **Commander training and evaluation.** With the skills frozen, commanders are trained in 3v3. The evaluation (Table I) uses a different, attack-heavy opponent in 3v3, 5v5 and 10v10, with battles ten times as long as in training.

### 3.3 Settling the reference implementation (weeks 1–7)

We wrapped the authors' public code (HHMARL, JSBSim on CPU) in a reproduction pipeline (52 jobs) and started it on the server on 27 September. Run as-is, the public code reached only 50–65 %, far from the paper.

The public repository's README says that the paper's results came from an earlier implementation based on Ray RLlib and that the released code is a new implementation. We therefore fixed our reference implementation from the paper text and the authors' technical answers of 6 October: decision interval, battle length, start positions, cannon range, batch units and action space. A line-by-line comparison of paper, code and configuration files found **13 undocumented differences (N1–N13)** ([AUDIT_paper_v4_20261022_ko.md](AUDIT_paper_v4_20261022_ko.md), in Korean).

### 3.4 The JAX GPU simulator (weeks 6–7)

JSBSim computes one aircraft at a time on the CPU. We re-implemented one JSBSim frame (equations of motion and integrator, atmosphere, flight control system, engine, aerodynamic coefficient tables) for the F-16 and A-4 in JAX. We also ported the skill and commander environments, the scripted opponents and the trainers, so that one GPU slice runs thousands of battles at once (`sim2sim_jax/`).

- Commander training: 143–151 h (32 CPU cores, extrapolated) → **21 h on one A100 MIG slice, ≈7×**.
  - The ≈7× compares with the public code run on our server CPU, extrapolated from its measured throughput.
  - The paper reports at most 30 h per commander (RLlib, 32-core 3.6 GHz CPU). Against that, the ratio is only ≈1.4×.
- A 1,000-battle 3v3 evaluation: ~1 h → ~5 min.
- This speed is what made 28 seeds per algorithm possible.

### 3.5 Five-step equivalence check

Flight is chaotic and sensitive to initial values, so the trajectories of two implementations cannot match to the end of a battle. We therefore checked equivalence in five steps.

| Step | What we compared | Result |
|---|---|---|
| 1. Flight dynamics | Same control inputs for 300 frames | Altitude error at most ~10⁻⁸ ft |
| 2. Battles | 72 lock-step battles with identical actions | All 72 end the same way |
| 3. Trainer | One full SPO update (1,080 gradient steps, CPU float32) | Max. absolute weight difference per network 2.4×10⁻⁷ (one whole-batch step: 3.0×10⁻⁸) |
| 4. Same-policy evaluation | 435 checkpoint–size pairs evaluated in both simulators (145 checkpoints: 144 trained in JAX, including the flat FC-SPO, and 1 trained in JSBSim) | Mean win-rate difference −0.17 pp, 90 % CI −0.40 to +0.06 pp; equivalent within a ±1 pp margin (TOST p ≈ 10⁻⁹; p ≤ 0.016 at every size) |
| 5. Training outcomes | Attack skills and early commanders trained in each simulator | Differences not significant; the samples are small and the power low, so this is a consistency check only |

- 3v3 alone shows a small offset of −0.53 pp (90 % CI −0.89 to −0.17). For the 56 baseline commanders alone it is −0.36 pp and the interval includes zero.
- The ±1 pp margin was set after the data were in (post hoc), not pre-registered. It is our smallest effect of interest, chosen with reference to the ≈6–14 pp scale of the main comparisons.
- From then on, every reproduced win rate is reported from JSBSim. JAX numbers are labelled "JAX".

<table>
<tr>
<td width="45%"><img src="docs/img/en/sim2sim.png" width="100%" alt="JAX versus JSBSim win rates of the 56 commanders of the table at three team sizes"></td>
<td width="55%"><img src="docs/gallery/figures/fig_sim2sim.png" width="100%" alt="JAX and JSBSim equivalence: trajectory divergence, win rates of 435 same-commander pairs, distribution of standardized differences"></td>
</tr>
<tr>
<td><sub>The same commander's JAX win rate (x) and JSBSim win rate (y) fall on the diagonal.</sub></td>
<td><sub>(a) Trajectory divergence, (b) win rates of 435 same-commander pairs, (c) standardized differences. Figure 2 of the final report (Korean labels).</sub></td>
</tr>
</table>

---

## 4. Main results

### 4.1 Table I: paper versus reproduction

Table I protocol: aggressive opponent (attack 70 / engage 20 / defend 10 %), 1,000 commander steps, win rate in %. Brackets give the seed range. The 28 seeds per algorithm are 8 public-code-style and 20 RLlib-style updates.

| | 3v3 | 5v5 | 10v10 |
|---|---|---|---|
| Paper MA-SPO | 90 | 87 | 83 |
| **Ours MA-SPO, JSBSim (28 seeds)** | **81.4** (59–95) | **85.8** (69–98) | **92.4** (82–99) |
| Ours MA-SPO, JAX (28 seeds) | 82.0 (62–94) | 85.1 (69–96) | 92.3 (80–99) |
| Ours MA-SPO, JSBSim, 20 RLlib-style seeds only (closest to the paper's implementation) | 83.4 | 86.7 | 92.6 |
| Paper MA-PPO | 88 | 82 | 80 |
| Ours MA-PPO, JSBSim (28 seeds, MA-SPO's hyperparameters) | 70.2 (55–91) | 71.7 (39–94) | 79.1 (46–99) |
| Ours MA-PPO, JAX (28 seeds) | 70.4 (50–93) | 71.6 (47–96) | 78.8 (49–98) |
| MA-SPO − MA-PPO, JSBSim (same hyperparameters) · paper +2 / +5 / +3 | **+11.2 pp** | **+14.1 pp** | **+13.3 pp** |
| Ours MA-PPO, tuned PPO settings, JSBSim (8 fresh seeds) | 84.1 (81–88) | 90.8 (86–96) | 95.9 (91–99) |
| Ours MA-PPO, tuned PPO settings, JAX (8 fresh seeds) | 84.4 (79–87) | 89.8 (87–91) | 94.5 (91–96) |
| Ours MA-SPO, tuned settings, JSBSim (8 fresh seeds) | 90.3 (84–95) | 93.5 (92–98) | 96.2 (94–97) |
| Ours MA-SPO, tuned settings, JAX (8 fresh seeds) | 90.5 (89–95) | 93.4 (91–96) | 97.1 (96–99) |
| MA-SPO − MA-PPO, JSBSim (both tuned) | +6.2 pp | +2.7 pp | +0.4 pp |
| Paper FC-SPO (flat) | 0 | 0 | 0 |
| Ours FC-SPO, JSBSim (1 seed) · JAX 4 / 2 / 2 | 5 | 1 | 4 |

<table>
<tr>
<td width="50%"><img src="docs/gallery/figures/fig_seeds.png" width="100%" alt="Win rate per commander (seed): one dot per training run, thick line the mean of 28, dashed line the paper"></td>
<td width="50%"><img src="docs/gallery/figures/fig_teamsize.png" width="100%" alt="Win rate by team size: 28 MA-SPO commanders and their mean, the paper, and an attrition model from our loss ratios"></td>
</tr>
<tr>
<td><sub>Win rate per commander (seed). One dot per training run, thick line the mean of 28, dashed line the paper. Korean labels.</sub></td>
<td><sub>Win rate by team size. (a) 28 MA-SPO commanders (thin), mean (thick), paper (dashed). (b) A simple attrition model from our loss ratios. Korean labels.</sub></td>
</tr>
</table>

### 4.2 Reading the table

- **The hierarchy is essential: reproduced.** The flat FC-SPO wins 0–5 %.
- **Against the paper's numbers.**
  - 3v3 and 5v5 are a little below the paper but inside our seed distribution. The paper's 3v3 value sits at our 93rd percentile, and 2 of 28 seeds reach 90 %.
  - 10v10 is above the paper. The paper's value (83 %) is inside our range only because of the single lowest seed (82 %); it does not match the mean. The 95 % interval of the mean of the 20 RLlib-style seeds is 90.7–94.5 %.
- **Team-size trend: the opposite.** In the paper 10v10 is 7 pp below 3v3. In all 28 of our MA-SPO commanders 10v10 is above 3v3 (+4 to +28 pp). A simple attrition model with our loss ratios points the same way (85 / 87 / 92 %). This is a consistency check only; we did not find the environment factor behind the paper's decline.
- **MA-SPO vs MA-PPO: most of the lead comes from the training settings.**
  - With the same hyperparameters MA-SPO is 11–14 pp ahead at every size (Welch p < 10⁻⁴; the largest p is 8.1×10⁻⁵ at 10v10; Hedges g ≈ 1.2–1.3). That is larger than the paper's 2–5 pp.
  - But those hyperparameters are MA-SPO's (30 epochs, clip 0.25, …) reused for MA-PPO. Tuning only the PPO settings puts MA-PPO 2–5 pp higher, not significant after Holm over six comparisons. When MA-SPO is tuned with the same procedure, MA-SPO is ahead again (JSBSim +6.2 / +2.7 / +0.4 pp, clear only at 3v3; [Section 6](#6-december-gap-filling-experiments)).
- **Both simulators agree.** The JAX and JSBSim rows differ by sampling error only ([Section 3.5](#35-five-step-equivalence-check)).

---

## 5. Why the numbers differ

<table>
<tr>
<td width="50%"><img src="docs/gallery/dashboard/05_drivers_seed.jpg" width="100%" alt="Dashboard page 5: win rate by training seed"></td>
<td width="50%"><img src="docs/gallery/dashboard/05_drivers_ammo.jpg" width="100%" alt="Dashboard page 5: win rate with and without the ammunition limit"></td>
</tr>
<tr>
<td><sub>Dashboard page 5, training seed. Even with identical code and settings, 3v3 win rates differ by up to about 28 pp (public-code style 59–88 %, RLlib style 67–95 %). Korean UI.</sub></td>
<td><sub>Dashboard page 5, ammunition. Without the 10-burst limit MA-SPO rises while many default MA-PPO commanders fall.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/gallery/dashboard/05_drivers_crash.jpg" width="100%" alt="Dashboard page 5: self-crashes and win rate"></td>
<td width="50%"><img src="docs/gallery/dashboard/05_drivers_style.jpg" width="100%" alt="Dashboard page 5: public-code-style versus RLlib-style updates"></td>
</tr>
<tr>
<td><sub>Dashboard page 5, self-crashes. 62 % of our lost aircraft crashed on their own rather than being shot down.</sub></td>
<td><sub>Dashboard page 5, update style. The +17 pp seen with one seed each shrank to +6.4 pp (p = 0.08) with 8 vs 20 seeds.</sub></td>
</tr>
</table>

1. **The training seed is the largest factor.**
   - Even with identical code and settings, 3v3 win rates differed by up to about 28 pp between seeds. In JSBSim the range is 59–88 % for the public-code style (8 seeds, s.d. 9.5 pp) and 67–95 % for the RLlib style (20 seeds, s.d. 6.2 pp). Pooling both styles gives 59–95 % for 28 seeds (s.d. 7.8 pp), and 62–94 % in JAX (s.d. 6.9 pp).
   - One MA-SPO run dropped 15.4 pp between its 25M- and 30M-step checkpoints (JAX 3v3).
2. **One seed can mislead.**
   - The update style (public-code vs RLlib) looked like +17 pp with one seed per variant.
   - With 8 vs 20 seeds it became +6.4 pp (95 % CI −0.9 to 13.6; Welch p = 0.08), so we corrected the finding to **inconclusive**.
3. **The undocumented 10-burst cannon limit.**
   - Without the limit (1,000 bursts for both teams, JAX, 1,000 battles per size), the 28 MA-SPO commanders go from 82.0 / 85.1 / 92.3 to **89.7 / 92.3 / 96.2 %**. All 28 gain at 3v3; at 5v5 and 10v10 one or two that were already at 95–99 % drop by at most 1.4 pp.
   - 3v3 moves close to the paper (90 %), but 10v10 moves further away (96.2 vs 83 %).
   - The default MA-PPO falls from 70.4 / 71.6 / 78.8 to 64.9 / 66.4 / 68.7 %: 15 of 28 lose at 3v3 and 4 fall below 50 %.
   - The 8 tuned MA-PPO all rise, from 84.4 / 89.8 / 94.5 to 92.1 / 94.4 / 96.8 %.
   - So no single rule setting reproduces both of the paper's rows (MA-SPO and MA-PPO).
4. **Self-crashes at the altitude limits.**
   - In 3v3 we lose 1.14 aircraft per battle, of which 0.71 (≈62 %) crash on their own and 0.43 are shot down (28 seeds, JSBSim).
   - In five diagnosed commanders about three quarters of the self-crashes are exits from the altitude band (2.5 km / 10 km).
   - Across seeds, the win rate falls as self-crashes rise (r = −0.93). This is descriptive and partly mechanical, since a self-crash is itself a lost aircraft.
5. **A rule-dependent strategy (D1b).**
   - A variant trained with a randomized opponent mix, evaluation-length battles and a team win reward (D1b) reached 89 / 92 / 98 % in JSBSim, above the paper at 5v5 and 10v10.
   - With unlimited ammunition, **every D1b seed loses 24.6–42.1 pp** (to 59 / 61 / 63 %), while every MA-SPO baseline gains at 3v3. Its advantage depends on the 10-burst rule.
   - "It waits for the opponents to run out of ammunition and crash" is an untested hypothesis. Attributing the decline to that mechanism would need a training-matched control and the order of ammunition exhaustion and losses.
   - Lesson: split wins into shoot-downs, self-crashes and time-outs, compare against baselines, and change the rule to test.
6. **13 undocumented differences.** The differences between paper, code and configuration (N1–N13) are listed in [AUDIT_paper_v4_20261022_ko.md](AUDIT_paper_v4_20261022_ko.md) and on dashboard page 14.

---

## 6. December gap-filling experiments

From 2 to 6 December we closed five remaining gaps with new experiments (≈350 A100 MIG slice-hours). Numbers: [report_v4/gapfill.json](report_v4/gapfill.json); summary: [report_v4/gapfill_framing.md](report_v4/gapfill_framing.md). In late December we completed the comparison in item 1 by tuning MA-SPO as well (numbers: [report_v4/tuned_spo.json](report_v4/tuned_spo.json)).

1. **Tuning both algorithms.** MA-PPO alone in early December, MA-SPO as well in late December.
   - We piloted four PPO settings with one seed, 10M steps, JAX 3v3. The selection rule was fixed in advance: best 3v3; ties within 2 pp go to the setting with fewer changes.
   - The winner, t4, is 10 epochs, clip 0.2, GAE λ 0.95, entropy floor 0.01 and half the learning rate. Pilot results: t4 87.5 %, t1 81.1 %, t2 78.7 %, t3 80.8 %, and the default MA-PPO at 10M 62.7 %.
   - We then trained 8 fresh seeds (2–9, none used in the pilot) to 30M: JSBSim 84.1 / 90.8 / 95.9 % (JAX 84.4 / 89.8 / 94.5 %).
   - That is 2–5 pp above MA-SPO, none significant after Holm over six comparisons (smallest adjusted p 0.13), and 14–19 pp above the default MA-PPO.
   - We compared the same four settings for MA-SPO in the same way (one seed, 10M steps, same rule): t1 87.8 %, t2 85.8 %, t3 78.8 %, t4 72.3 %. The rule picked t1 (10 epochs instead of 30, nothing else changed). Eight fresh seeds (2–9) trained to 30M reach 90.3 / 93.5 / 96.2 % in JSBSim (JAX 90.5 / 93.4 / 97.1 %).
   - Tuned MA-SPO minus tuned MA-PPO is +6.2 (+3.3, +9.1) / +2.7 (−0.2, +5.6) / +0.4 (−1.6, +2.3) pp in JSBSim and +5.6 (+2.8, +8.3) / +3.6 (+2.0, +5.2) / +2.2 (+0.6, +3.7) pp in JAX. Brackets are 95 % intervals; the criterion for 3v3 was fixed in advance. The JAX differences come from new battles shared by both groups (tuned MA-PPO 85.0 / 89.8 / 95.0 %).
   - **Message.** Under the paper's protocol (MA-PPO reuses MA-SPO's hyperparameters), MA-SPO's 11–14 pp lead is mostly a hyperparameter effect (about half of it at 3v3). Against the paper's evaluation opponent MA-SPO is still ahead after equal tuning.
   - **Caveats.** This holds for the paper's evaluation opponent (70 % attack); the order may change against other opponents. For both algorithms we compared only four settings with one seed, which is why we retrained with fresh seeds. The tuned commanders took part in no cross-play.
   - **Correction.** Versions before 2026-12-31 said "MA-SPO's lead is a hyperparameter effect", based on tuning MA-PPO alone.
2. **Unlimited ammunition for every baseline commander.** All 28 MA-SPO, 28 default MA-PPO and 8 tuned MA-PPO commanders ([Section 5](#5-why-the-numbers-differ), item 3).
3. **Cross-play extended.** Four more MA-PPO give 24 entrants and 576 ordered pairs (500 battles each). The 10 MA-SPO against the 5 default MA-PPO score 0.665 on average and are ahead in 47 of 50 pairs (one-sided permutation p = 0.0013).
4. **Another skill library.**
   - We trained 6 MA-SPO commanders on the CPU-trained HHMARL skills from the authors' code and compared them with 8 commanders on our JAX skills (same trainer).
   - The differences are −1.9 / −1.6 / −5.2 pp in JAX and −2.6 / −5.4 / −5.2 pp in JSBSim, all not significant.
   - The rise of win rate with team size holds on both libraries.
5. **Planner with a wrong model.** Five commanders, JAX 3v3, 100 battles each; results in [Section 8](#8-beyond-reproduction-test-time-devices).

<table>
<tr>
<td width="50%"><img src="docs/gallery/presentations/project_semester_11.jpg" width="100%" alt="Project Semester result slides, slide 11: December PPO tuning"></td>
<td width="50%"><img src="docs/gallery/dashboard/12_training.jpg" width="100%" alt="Dashboard page 12: training variants compared"></td>
</tr>
<tr>
<td><sub>Project Semester result slides, slide 11: December PPO tuning, 8 tuned MA-PPO vs 28 MA-SPO (Korean).</sub></td>
<td><sub>Dashboard page 12: training variants compared.</sub></td>
</tr>
</table>

---

## 7. Cross-play league

We checked whether the ranking holds against trained opponents, not only the scripted one.

- **Original league.** 20 entrants (18 trained commanders, 2 scripted opponents) play each other in 3v3, 500 battles per ordered pair, 200,000 battles in total (JAX). Strengths are estimated with a Bradley–Terry model.
  - Across the 18 trained commanders, Table I win rates correlate with the league ratings at Spearman ρ = **0.899**.
  - They correlate with mean scores in a learned-only comparison at ρ = **0.848**.
  - The league includes one MA-PPO entrant.
- **December extension.** Four more MA-PPO give 24 entrants and 576 ordered pairs. The 10 MA-SPO were ahead of the 5 default MA-PPO in 47 of 50 pairs (p = 0.0013). The tuned MA-PPO were not added.

<p align="center"><img src="docs/gallery/dashboard/07_crossplay.jpg" width="820" alt="Dashboard page 7: cross-play league ranking compared with Table I win rates"></p>

---

## 8. Beyond reproduction: test-time devices

> Read this section separately from the reproduction. These are diagnostic experiments that add devices to trained commanders at test time only, without retraining; they are not part of MA-SPO training. They use 16 commanders trained in October (seeds 1–8 of each update style) in 3v3.

- **Three safety devices.**
  - The devices: an altitude shield modelled on Auto-GCAS that predicts the altitude 6 s ahead and briefly takes over when the aircraft would leave the band; an attack skill fine-tuned with an altitude term; and a map-boundary guard.
  - Win rate: **80.5 → 96.0 % (JAX), 80.2 → 96.1 % (JSBSim)**. All 16 commanders improve (sign test p = 3×10⁻⁵).
  - Own crashes fall from 0.73 to 0.05 per battle; shoot-downs are unchanged (≈1.0).
  - With the devices, the sample variance of the observed win rates across seeds falls by 93 % (s.d. 8.7 → 2.3 pp in JAX, 9.2 → 2.4 pp in JSBSim). Much of that is the win-rate ceiling; it is descriptive, not a causal test.
  - Against an unseen scripted opponent (conditional attack) the mean falls to 50.5 %, and the shield lifts it only to 68.8 % (JAX). Robustness to new opponents remains open.
- **Rollout planner** (multi-agent rollout, H = 10 commander steps = 15 s, K = 8).
  - It simulates 15 s ahead and corrects the commander's decisions: **80.3 → 98.4 % in JSBSim** and 81.5 → 98.2 % in JAX, on 100 battles per commander that were never used to choose the settings.
  - 304 battles were won only with planning and 13 only without.
  - It changes only 3.75 % of the decisions, yet kills per battle rise from 0.99 to 1.90 and own crashes fall from 0.76 to 0.06.
  - **Disclosure.** The planner uses the full battle state and the simulator as its model (privileged information). Its settings were chosen on one commander (RLlib-style seed 3) using JAX Table I battles. 100 battles take ≈1.75 h on one GPU slice.
  - **Planning with a wrong model (December, five commanders).** No planning 79.6 %, exact model 96.6 %. Assuming a hit probability of 0.5 instead of 0.8 gives 98.2 %; wrongly assuming that the opponents fly the CPU skills gives 93.8 %. With unlimited ammunition the gain holds: 85.4 → 96.6 %.
- **Ensemble** (16 commanders): 85.8 % by probability averaging, 88.6 % by majority vote (JAX only).
- **Four training changes** (opponent pool, extra observations, target selection, evaluation-length battles) gave no established gain.

<table>
<tr>
<td width="50%"><img src="docs/gallery/figures/fig_devices.png" width="100%" alt="Effect of the test-time safety devices: 3v3 win rate change for each of 16 commanders in JAX and JSBSim"></td>
<td width="50%"><img src="docs/img/en/planner.png" width="100%" alt="Win rate without and with the planner for each of 16 commanders in JAX and JSBSim"></td>
</tr>
<tr>
<td><sub>Safety devices: 3v3 win rate change for each of 16 commanders (Figure 5 of the final report, Korean labels).</sub></td>
<td><sub>Rollout planner: each of 16 commanders without and with planning.</sub></td>
</tr>
</table>

Details (Korean): [reports/승률향상_방법_검증_20261120.md](reports/승률향상_방법_검증_20261120.md).

---

## 9. Activity photos and experiment records

The experiments ran on a remote lab server and on a personal PC, so instead of photos of people the record consists of **real run screens, training logs, dashboard pages, battle replays and the slides we presented**. Every image below was made from real runs or real presentation material; no image was made up with generative AI. The originals are in [docs/gallery/](docs/gallery/). Most screens and slides are in Korean.

### 9.1 Experiments in progress

<table>
<tr>
<td width="50%"><img src="docs/gallery/experiments/gpu_rerun_terminal_20261210.png" width="100%" alt="WSL2 terminal on 2026-12-10: cloning the release branch, installing, and running the README's JAX evaluation command"></td>
<td width="50%"><img src="docs/gallery/experiments/gpu_rerun_utilization_20261210.png" width="100%" alt="nvidia-smi samples every 2 s during the evaluation: GPU utilization, memory and power"></td>
</tr>
<tr>
<td><sub><b>GPU re-run on 2026-12-10.</b> A fresh clone of the festival snapshot (<code>release</code>), installed and evaluated with the README command as written: 75.6 % over 1,000 3v3 battles in 179 s. The real log, re-drawn as a terminal.</sub></td>
<td><sub><b>GPU during the evaluation.</b> 89 <code>nvidia-smi</code> samples at 2 s intervals. The first ~45 s are a set-up phase with little GPU use (compilation and the like); after that, 66 samples show 97–100 % utilization, about 3 GiB of memory and about 95 W.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/gallery/experiments/gpu_rerun_nvidia_smi_20261210.png" width="100%" alt="nvidia-smi output during the evaluation: RTX 4070 Ti SUPER at 100 % utilization"></td>
<td width="50%"><img src="docs/gallery/experiments/a100_train_log_maspo_s2.png" width="100%" alt="Training log of the MA-SPO commander (seed 2) on an A100 MIG slice for 30M steps"></td>
</tr>
<tr>
<td><sub><b><code>nvidia-smi</code> during the evaluation</b> (11:12:47): RTX 4070 Ti SUPER at 100 %, 3,148 / 16,376 MiB, 97 W / 285 W, 62 °C.</sub></td>
<td><sub><b>Commander training on an A100 MIG slice.</b> The 2,496-line <code>train_log.jsonl</code> of the MA-SPO commander (seed 2) evaluated above: steps 12,000 → 29,994,000 at ≈399 steps/s (≈21 h). SPO, 40 environments, rollout 75, 30 epochs, ε 0.25.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/gallery/experiments/demo_local_jsbsim_run.jpg" width="100%" alt="A JSBSim battle run on this PC: MA-SPO 3v3, battle seed 100228, 189.3 s of simulated flight, 1,894 trajectory frames"></td>
<td width="50%"><img src="docs/gallery/experiments/demo_local_3v3_replay.jpg" width="100%" alt="The same 3v3 battle replayed in 3D on the PC"></td>
</tr>
<tr>
<td><sub><b>A JSBSim battle re-run on the PC</b> (12-05, a scene from the demo video). MA-SPO 3v3, battle seed 100228, 189.3 s of flight, 1,894 frames. Wins and losses matched the server record; the end time differed slightly.</sub></td>
<td><sub><b>The same battle in 3D.</b> An example of a trained policy run again on the PC.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/gallery/experiments/demo_figure_rebuild.jpg" width="100%" alt="Rebuilding result figures: python src/make_all.py --only seeds,sim2sim,teamsize --lang ko --width text"></td>
<td width="50%"><img src="docs/gallery/dashboard/04_speed.jpg" width="100%" alt="Dashboard page 4: training and evaluation times"></td>
</tr>
<tr>
<td><sub><b>Rebuilding the figures</b> (demo video scene). Figures are regenerated from the result files by script; no number is copied by hand.</sub></td>
<td><sub><b>Dashboard page 4: training and evaluation times</b>, CPU (public code) vs JAX (GPU).</sub></td>
</tr>
</table>

### 9.2 Analysis dashboard (pygame, 15 pages)

The dashboard summarizes every experiment on 15 pages. The screens below were exported on 2026-12-10 from this repository's code (`--export-screens`). See [Section 16](#16-quick-start-analysis-dashboard) to run it.

<table>
<tr>
<td width="33%"><img src="docs/gallery/dashboard/01_overview.jpg" width="100%" alt="Dashboard page 1: overview"><br><sub>p1 Overview and main findings</sub></td>
<td width="33%"><img src="docs/gallery/dashboard/02_table1.jpg" width="100%" alt="Dashboard page 2: Table I and seed distribution"><br><sub>p2 Table I by team size and seed</sub></td>
<td width="33%"><img src="docs/gallery/dashboard/03_simequiv_step1.jpg" width="100%" alt="Dashboard page 3: equivalence step 1"><br><sub>p3 Equivalence step 1: flight dynamics</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/dashboard/03_simequiv_step2.jpg" width="100%" alt="Dashboard page 3: equivalence step 2"><br><sub>p3 Step 2: lock-step battles</sub></td>
<td><img src="docs/gallery/dashboard/03_simequiv_step4.jpg" width="100%" alt="Dashboard page 3: equivalence step 4"><br><sub>p3 Step 4: 435 same-policy pairs</sub></td>
<td><img src="docs/gallery/dashboard/05_drivers_size.jpg" width="100%" alt="Dashboard page 5: team size"><br><sub>p5 Drivers: team size</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/dashboard/06_gaming.jpg" width="100%" alt="Dashboard page 6: sensitivity to the evaluation rules"><br><sub>p6 Sensitivity to the evaluation rules (D1b)</sub></td>
<td><img src="docs/gallery/dashboard/08_options_size.jpg" width="100%" alt="Dashboard page 8: skill choice frequencies"><br><sub>p8 Recorded skill choices</sub></td>
<td><img src="docs/gallery/dashboard/09_duel.jpg" width="100%" alt="Dashboard page 9: one-on-one evaluation"><br><sub>p9 Symmetry of 1v1 evaluations</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/dashboard/10_devices.jpg" width="100%" alt="Dashboard page 10: safety devices"><br><sub>p10 Test-time safety devices</sub></td>
<td><img src="docs/gallery/dashboard/11_planner.jpg" width="100%" alt="Dashboard page 11: planner"><br><sub>p11 Rollout planner</sub></td>
<td><img src="docs/gallery/dashboard/13_curves_cmd.jpg" width="100%" alt="Dashboard page 13: commander learning curves"><br><sub>p13 Commander learning curves</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/dashboard/13_curves_skill.jpg" width="100%" alt="Dashboard page 13: skill learning curves"><br><sub>p13 Skill learning curves</sub></td>
<td><img src="docs/gallery/dashboard/14_audit.jpg" width="100%" alt="Dashboard page 14: paper versus implementation"><br><sub>p14 Paper vs implementation (N1–N13)</sub></td>
<td><img src="docs/gallery/dashboard/15_replay.jpg" width="100%" alt="Dashboard page 15: 3D replay"><br><sub>p15 3D replay of JSBSim battles</sub></td>
</tr>
</table>

<details>
<summary>More dashboard screens (page 15 from above)</summary>

<p align="center"><img src="docs/gallery/dashboard/15_replay_top.jpg" width="820" alt="Dashboard page 15: 3D replay seen from above"></p>

Pages 5 (seed, ammunition, crashes, update style), 4, 7 and 12 appear in [Section 5](#5-why-the-numbers-differ), [Section 9.1](#91-experiments-in-progress), [Section 7](#7-cross-play-league) and [Section 6](#6-december-gap-filling-experiments).

</details>

### 9.3 Battle replays and 3D renders

Trained commanders' JSBSim battles, replayed or rendered in Blender. For illustration only; no reported number comes from them.

<table>
<tr>
<td width="50%"><img src="docs/gallery/replays/battle_3v3.gif" width="100%" alt="Animated 3v3 battle replay"></td>
<td width="50%"><img src="docs/gallery/replays/battle_10v10_topdown.gif" width="100%" alt="Animated 10v10 battle replay seen from above"></td>
</tr>
<tr>
<td><sub>A 3v3 battle (8 s of the demo video)</sub></td>
<td><sub>A 10v10 battle from above (7 s of the demo video)</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/replays/video_battle_3v3_chase.jpg" width="100%" alt="3v3 battle, chase view"></td>
<td><img src="docs/gallery/replays/video_battle_3v3_topdown.jpg" width="100%" alt="3v3 battle from above"></td>
</tr>
<tr>
<td><sub>3v3, chase view</sub></td>
<td><sub>3v3, from above</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/replays/video_battle_3v3_end.jpg" width="100%" alt="End of a 3v3 battle"></td>
<td><img src="docs/gallery/replays/video_duel_1v1.jpg" width="100%" alt="A 1v1 duel"></td>
</tr>
<tr>
<td><sub>End of a 3v3 battle</sub></td>
<td><sub>A 1v1 duel</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/replays/video_battle_10v10.jpg" width="100%" alt="A 10v10 battle"></td>
<td><img src="docs/gallery/replays/video_battle_10v10_topdown.jpg" width="100%" alt="A 10v10 battle from above"></td>
</tr>
<tr>
<td><sub>10v10</sub></td>
<td><sub>10v10, from above</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/replays/video_commander_mappo.jpg" width="100%" alt="A battle of an MA-PPO commander"></td>
<td><img src="docs/gallery/replays/video_commander_fcspo.jpg" width="100%" alt="A battle of the flat FC-SPO policy"></td>
</tr>
<tr>
<td><sub>An MA-PPO commander</sub></td>
<td><sub>The flat FC-SPO policy (no hierarchy)</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/replays/replay_kill.jpg" width="100%" alt="Replay viewer: a kill"></td>
<td><img src="docs/gallery/replays/replay_10v10.jpg" width="100%" alt="Replay viewer: 10v10"></td>
</tr>
<tr>
<td><sub>Replay viewer: a kill</sub></td>
<td><sub>Replay viewer: 10v10</sub></td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/gallery/replays/blender_f16_turntable.gif" width="100%" alt="Turntable of the F-16 display model in Blender"></td>
<td width="50%"><img src="docs/gallery/replays/blender_hero_formation.jpg" width="100%" alt="Blender render: formation flight"></td>
</tr>
<tr>
<td><sub>F-16 display model turntable (Blender)</sub></td>
<td><sub>Formation flight (Blender render)</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/replays/blender_topdown_tactical.jpg" width="100%" alt="Blender render: tactical view from above"></td>
<td><img src="docs/gallery/replays/blender_models_threeview.jpg" width="100%" alt="Blender render: three-view of the F-16 and A-4 models"></td>
</tr>
<tr>
<td><sub>Tactical view from above (Blender render)</sub></td>
<td><sub>Three-view of the F-16 and A-4 display models</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/replays/blender_closeup_f16.jpg" width="100%" alt="Blender render: F-16 close-up"></td>
<td><img src="docs/gallery/replays/blender_closeup_a4_red.jpg" width="100%" alt="Blender render: red-team A-4 close-up"></td>
</tr>
<tr>
<td><sub>F-16 close-up (blue team)</sub></td>
<td><sub>A-4 close-up (red team)</sub></td>
</tr>
<tr>
<td colspan="2"><img src="docs/gallery/replays/video_aircraft_f16_a4.jpg" width="100%" alt="Demo video: the F-16 and A-4"><br><sub>The demo video introduces the two airframes: F-16 and A-4</sub></td>
</tr>
</table>

### 9.4 Presentations

**CODE ON STAGE festival final (2026-12-09, 1st place in the Grade 3–4 division)**

<table>
<tr>
<td width="50%"><img src="docs/gallery/presentations/award_code_on_stage_1st.jpg" width="100%" alt="1st place award board of CODE ON STAGE, the department's 28th academic festival"></td>
<td width="50%"><img src="docs/gallery/presentations/festival_01.jpg" width="100%" alt="Festival talk title slide"></td>
</tr>
<tr>
<td><sub>The award board. There is one 1st place in the Grade 1–2 division and one in the Grade 3–4 division; this project won the Grade 3–4 division.</sub></td>
<td><sub>Title slide: "The secret of the win rate, found by retraining 28 times on GPUs"</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/presentations/festival_03.jpg" width="100%" alt="Festival slide 3: the paper's method, part 1, how it works"></td>
<td><img src="docs/gallery/presentations/festival_04.jpg" width="100%" alt="Festival slide 4: the paper's method, part 2, PPO and SPO"></td>
</tr>
<tr>
<td><sub>Slide 3, the paper's method ①: how it works</sub></td>
<td><sub>Slide 4, the paper's method ②: exact definitions of PPO and SPO</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/presentations/festival_05.jpg" width="100%" alt="Festival slide 5: key idea"></td>
<td><img src="docs/gallery/presentations/festival_06.jpg" width="100%" alt="Festival slide 6: five-step check"></td>
</tr>
<tr>
<td><sub>Slide 5, key idea: 28 runs on GPUs</sub></td>
<td><sub>Slide 6, implementation: the five-step check</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/presentations/festival_08.jpg" width="100%" alt="Festival slide 8: result, partially reproduced"></td>
<td><img src="docs/gallery/presentations/festival_09.jpg" width="100%" alt="Festival slide 9: why it differed"></td>
</tr>
<tr>
<td><sub>Slide 8, result: partially reproduced</sub></td>
<td><sub>Slide 9, why it differed</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/presentations/festival_10.jpg" width="100%" alt="Festival slide 10: demo, safety devices"></td>
<td><img src="docs/gallery/presentations/festival_11.jpg" width="100%" alt="Festival slide 11: analysis dashboard"></td>
</tr>
<tr>
<td><sub>Slide 10, demo ②: safety devices</sub></td>
<td><sub>Slide 11, the analysis dashboard</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/presentations/festival_12.jpg" width="100%" alt="Festival slide 12: summary"></td>
<td><img src="docs/gallery/presentations/demo_video_endcard.jpg" width="100%" alt="Last frame of the demo video: credits and generative AI disclosure"></td>
</tr>
<tr>
<td><sub>Slide 12, summary</sub></td>
<td><sub>Last frame of the demo video (2 min 35 s): credits and generative-AI disclosure</sub></td>
</tr>
</table>

**Project Semester result presentation (18 slides)**

<table>
<tr>
<td width="50%"><img src="docs/gallery/presentations/project_semester_01.jpg" width="100%" alt="Project Semester result presentation: title"></td>
<td width="50%"><img src="docs/gallery/presentations/project_semester_02.jpg" width="100%" alt="Project Semester result presentation, slide 2: summary"></td>
</tr>
<tr>
<td><sub>Slide 1, title</sub></td>
<td><sub>Slide 2, summary</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/presentations/project_semester_05.jpg" width="100%" alt="Project Semester result presentation, slide 5: 16 weeks of progress"></td>
<td><img src="docs/gallery/presentations/project_semester_06.jpg" width="100%" alt="Project Semester result presentation, slide 6: system architecture"></td>
</tr>
<tr>
<td><sub>Slide 5, 16 weeks of progress</sub></td>
<td><sub>Slide 6, system architecture</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/presentations/project_semester_09.jpg" width="100%" alt="Project Semester result presentation, slide 9: results of 28 seeds"></td>
<td><img src="docs/gallery/presentations/project_semester_13.jpg" width="100%" alt="Project Semester result presentation, slide 13: beyond reproduction"></td>
</tr>
<tr>
<td><sub>Slide 9, results of 28 seeds</sub></td>
<td><sub>Slide 13, beyond reproduction</sub></td>
</tr>
<tr>
<td colspan="2"><img src="docs/gallery/presentations/project_semester_15.jpg" width="100%" alt="Project Semester result presentation, slide 15: deliverables"><br><sub>Slide 15, deliverables</sub></td>
</tr>
</table>

**Project Semester showcase (13 slides, for a recorded talk)**

<table>
<tr>
<td width="50%"><img src="docs/gallery/presentations/showcase_01.jpg" width="100%" alt="Showcase title slide: an AI with a 90 % win rate in a paper, really?"></td>
<td width="50%"><img src="docs/gallery/presentations/showcase_02.jpg" width="100%" alt="Showcase slide 2: a paper is a recipe"></td>
</tr>
<tr>
<td><sub>Slide 1: "A 90 % AI win rate in a paper: really?"</sub></td>
<td><sub>Slide 2, the problem: a paper is a recipe</sub></td>
</tr>
<tr>
<td><img src="docs/gallery/presentations/showcase_06.jpg" width="100%" alt="Showcase slide 6: retraining 28 times"></td>
<td><img src="docs/gallery/presentations/showcase_10.jpg" width="100%" alt="Showcase slide 10: beyond reproduction, safety devices"></td>
</tr>
<tr>
<td><sub>Slide 6, technique ②: retraining 28 times</sub></td>
<td><sub>Slide 10, beyond reproduction: safety devices</sub></td>
</tr>
<tr>
<td colspan="2"><img src="docs/gallery/presentations/showcase_11.jpg" width="100%" alt="Showcase slide 11: outcomes"><br><sub>Slide 11, outcomes</sub></td>
</tr>
</table>

### 9.5 Figures of the final report

<table>
<tr>
<td width="100%"><img src="docs/gallery/figures/fig_overview.png" width="100%" alt="Hierarchy of the studied method and this project's training and evaluation flow"><br><sub>Figure 1 of the final report: the hierarchy of the studied method (left) and this project's training and evaluation flow (right). Korean labels.</sub></td>
</tr>
</table>

Figures 2–5 (equivalence, per-seed win rates, team size, safety devices) appear in [Section 3.5](#35-five-step-equivalence-check), [Section 4.1](#41-table-i-paper-versus-reproduction) and [Section 8](#8-beyond-reproduction-test-time-devices).

---

## 10. Re-running the README command (2026-12-10)

We checked that the evaluation command of [Section 17](#17-install-and-run-training-and-evaluation) runs as written for someone who clones the repository fresh.

- **Environment.** Personal PC, WSL2 on Windows 11 (Ubuntu 24.04, Linux 6.18), NVIDIA GeForce RTX 4070 Ti SUPER (16 GB, driver 621.01), Python 3.12.3, `jax` 0.11.2 (CUDA 12).
- **Steps.**
  1. A fresh sparse clone of the festival snapshot, the `release` branch (`5348752`), at 11:05:45 KST.
  2. `python3.12 -m venv .venv` and `pip install -r requirements.txt` (about 6 min). JAX found `CudaDevice(id=0)`.
  3. The command below, unchanged.

```bash
.venv/bin/python tests/eval_hier_jax.py --jax_run runs_hier_v4x/base_maspo_s2_30M --skills runs_v4 --n 3 \
    --episodes 1000 --out ~/maspo_check_20261210/out/table1_s2_3v3_rtx4070tis.json
```

| | Stored result (A100 MIG slice, server) | Re-run (RTX 4070 Ti SUPER, 2026-12-10) |
|---|---|---|
| Win rate (3v3, 1,000 battles) | 76.1 % (95 % CI ±2.6 pp) | **75.6 %** (95 % CI ±2.7 pp) |
| Draws / losses | 1.1 % / 22.8 % | 1.1 % / 23.3 % |
| Kills per battle | 2.649 | 2.646 |
| Own losses per battle | 1.361 | 1.346 |
| Wall time | 270.5 s | 178.8 s |

- The difference of −0.5 pp is within the note in [Section 17](#17-install-and-run-training-and-evaluation) ("on GPUs the win rate can differ by up to about 0.8 pp because of the floating-point summation order") and within the 95 % interval.
- The stored result is `sim2sim_jax/results_v4/table1_jax_x_base_maspo_s2_30M_3v3.json`.
- The wall times come from different hardware (a MIG slice of an A100 vs a whole consumer GPU) and are not a benchmark.
- Screens and GPU records are in [Section 9.1](#91-experiments-in-progress).

---

## 11. Weekly timeline

Progress was written up as a status report (7 October), an interim report (19 October) and a full report for the advisor (27 October). The advisor's review at the end of October (calibrate the experimental conditions, state the contributions, ideas for better commanders) led us, among other things, to re-analyse the win rate by team size seed by seed.

| Week | Dates | Main work | Outputs and results |
|---|---|---|---|
| 1–4 | 9/1–9/27 | Study of the paper and the public code (HHMARL), reproduction plan, server set-up and reproduction pipeline | Pipeline (52 jobs); server runs from 27 September |
| 5 | 9/28–10/4 | First reproduction results of the public code, attack-reward experiment (hypothesis rejected), implementation to the paper's specification | First results (9/29): 50–65 % win rate |
| 6 | 10/5–10/11 | Technical questions to the authors and their answer (10/6), reference implementation redefined, JAX flight dynamics ported and checked | Status report (10/7) |
| 7 | 10/12–10/18 | Continuous-action reference implementation and stable skill training, win-rate experiments and a fairness correction (10/18) | Reference implementation (v4), JAX simulator |
| 8 | 10/19–10/25 | Fair control experiments, diverse-opponent training, paper audit, overfitting check, ammunition and crash measurements, FC-SPO and MA-PPO training | Interim report (10/19), equivalence evidence (10/20), paper audit (10/22) |
| 9 | 10/26–11/1 | RLlib-style updates and ablations, more seeds, safe attack skill, cross-play league, advisor's comments | Full report (10/27), reply to the advisor (10/30) |
| 10–12 | 11/2–11/22 | Test-time safety devices, ensembles, rollout planner, four training changes, more MA-PPO seeds | Project note (11/7), verification reports on win-rate improvements (11/14, 11/16, 11/20) |
| 13 | 11/23–11/29 | RLlib-style seeds 9–20, baselines and causes re-examined | 28 seeds per algorithm |
| 14 | 11/30–12/6 | Main experiments finished (12/1), five gap-filling experiments (12/2–6), manuscripts, dashboard, 3D replay and demo video, GitHub release, festival entry | Gap-filling results, public repository, four manuscripts, festival finalist |
| 15–16 | 12/7–12/20 | Manuscripts revised with the December results, festival final talk (12/9), final report, preparation for submission | 1st place, Grade 3–4 division (12/9); the rest in progress |

---

## 12. Problems and how we solved them

Most of the time went into narrowing down why our numbers differed from the paper. Six representative cases, as problem, cause, fix and result:

<details open>
<summary><b>Case 1. The public code, run as-is, does not reach the paper's numbers</b></summary>

- **Problem.** Commanders trained with the public code won 50–65 %, far from the paper's 83–90 %.
- **Cause.** The public repository holds a new implementation, not the one that produced the paper's results (an earlier code based on Ray RLlib). Some conditions, such as the decision interval, battle length and action space, cannot be pinned down from the paper alone.
- **Fix.** We asked the authors technical questions and received their answer on 6 October. We fixed the reference implementation from the paper text and the answer, and compared paper, code and configuration files line by line.
- **Result.** 13 undocumented differences listed; the reference implementation's 3v3 win rate is 81.4 % on average over 28 seeds.

</details>

<details open>
<summary><b>Case 2. Skill training collapses after switching to continuous actions</b></summary>

- **Problem.** After switching to a continuous action space, as the authors advised, the crash rate at curriculum level 2 (L2) rose to 85–90 %.
- **Cause.** The policy mean diverged outside [−1, 1] and the standard deviation grew to 2–27. On top of that, the learning rate and entropy coefficient reset at every level change, so the policy jumped.
- **Fix.** Squash the mean with tanh and cap the standard deviation at 1. Carry the learning rate across levels and restart only the entropy coefficient.
- **Result.** Levels L2–L4 train normally; for example, the F-16 attack skill's L3 kill rate rose from 0.07 to 0.29.

</details>

<details open>
<summary><b>Case 3. CPU training is too slow for many runs</b></summary>

- **Problem.** With JSBSim on the CPU one commander takes about 6 days, which rules out multi-seed comparisons.
- **Cause.** JSBSim computes one aircraft at a time on the CPU. And because flight is sensitive to initial values, trajectory comparison alone cannot show that a GPU port equals the original.
- **Fix.** Port the flight dynamics and the whole training environment to JAX, and compare statistically rather than by trajectory with a five-step equivalence protocol. Every reproduced win rate is re-evaluated in JSBSim.
- **Result.** Commander training went from about 6 days (CPU, extrapolated) to 21 h; 435 same-commander pairs differ by −0.17 pp on average (within ±1 pp).

</details>

<details open>
<summary><b>Case 4. Early conclusions corrected three times</b></summary>

- **Problem.** "Fine-tuning against the evaluation opponent reaches the paper", "there is no overfitting" and "RLlib-style updates reach the paper" did not survive the checks that followed.
- **Cause.** The first was an unfair comparison (training against the evaluation opponent). The second was a strategy fitted to the ammunition rule shared by training and evaluation. The third was a judgement from 1–3 seeds.
- **Fix.** Separate training and evaluation opponents, re-evaluate under changed rules, and grow to 28 seeds per algorithm. The corrections stay in the reports as written.
- **Result.** The update-style gap shrank from +17 pp (one seed) to +6.4 pp (8 vs 20 seeds, p = 0.08) and was corrected to "inconclusive".

</details>

<details open>
<summary><b>Case 5. A rule-dependent strategy that the win rate alone hides</b></summary>

- **Problem.** A variant trained against randomized opponent mixes (D1b) reached 89 / 92 / 98 % in JSBSim and looked as good as the paper.
- **Cause.** Its strategy depended on the 10-burst cannon limit. The reading "it waits for the opponents to run dry and crash" is a hypothesis whose order of events we have not verified.
- **Fix.** Split wins into shoot-downs, self-crashes and time-outs, and re-evaluate with unlimited ammunition.
- **Result.** With unlimited ammunition every D1b seed lost 24.6–42.1 pp. Splitting shoot-downs from crashes also led to the safety devices that cut self-crashes.

</details>

<details open>
<summary><b>Case 6. Correcting a comparison in which only one side was tuned</b></summary>

- **Problem.** MA-SPO was 11–14 pp ahead of MA-PPO at all three sizes, a larger lead than the paper's 2–5 pp.
- **Cause.** As in the paper, MA-PPO reused MA-SPO's hyperparameters (30 epochs, clip 0.25, …). Settings that do not suit PPO may have made the gap.
- **Fix.** Pilot four PPO settings with one seed and pick one by a rule fixed in advance (10 epochs, clip 0.2, GAE λ 0.95, entropy floor 0.01, half learning rate). Retrain with 8 fresh seeds not used in the pilot and evaluate in both simulators.
- **Result.** The tuned MA-PPO was 2–5 pp above MA-SPO, not significant (Holm). So we first corrected MA-SPO's lead to an effect of the hyperparameters. But in that comparison only MA-PPO had been tuned. When we tuned MA-SPO with the same procedure in late December, MA-SPO was ahead again against the paper's evaluation opponent (JSBSim +6.2 / +2.7 / +0.4 pp, clear only at 3v3). Most of the lead came from the settings, but not all of it.

</details>

---

## 13. Use of generative AI and verification rules

We used generative AI tools to write experiment code and analysis scripts, to manage server runs, and to produce documents, figures, slides and video.

| Tool | Used for |
|---|---|
| Claude (Anthropic) | Coding assistance, analysis scripts, documents, figures, the dashboard, slides, this README |
| Codex / GPT (OpenAI) | Blender 3D scenes, video and slide production, cross-review |
| ElevenLabs | Music and sound effects of the demo video |

To avoid trusting AI-written code and text blindly, we kept to these rules:

- Numbers are never copied by hand; scripts compute them from the result files. Every number in the documents and slides is checked against one reference table.
- Results from the GPU simulator are reported only as re-evaluated in the original simulator (JSBSim).
- No conclusion from a single seed. Wrong conclusions are not deleted but kept as documented corrections ([Case 4](#12-problems-and-how-we-solved-them)).

The AI tools made implementation and repeated experiments much faster, but they also produced problems that stay hidden unless checked separately, such as a wrongly implemented reward term or an unfair comparison. That is why the paper audit and the control experiments are separate steps. Research direction, communication with the authors and the advisor, and the final judgement of the results stayed with the team.

---

## 14. Limitations, next steps and self-assessment

**Limitations**

- The evaluation opponent is scripted (partly offset by the cross-play league). The tuned commanders (8 MA-SPO, 8 MA-PPO) are not in the cross-play league.
- We did not find why the 10v10 win rate and the team-size trend differ from the paper. The authors' earlier code that produced the paper's results is not public, so a direct comparison was not possible.
- The safety devices and the planner were tested only in 3v3 with 16 commanders. Against a conditional-attack scripted opponent the mean falls to 50.5 %, and the altitude shield lifts it only to 68.8 % (JAX); robustness to new opponents remains open.

**Next steps**

- We plan to submit the reproduction to an international journal, the simulator and verification protocol to a Korean conference, and the test-time devices to an international conference. The December results are being added to the manuscripts; nothing has been submitted yet.

**Self-assessment**

- Our independent reproduction supports the study's claim that the hierarchy is needed. But most of MA-SPO's lead over MA-PPO comes from the training settings (after equal tuning only the 3v3 gap is clear in JSBSim), and the numbers depend strongly on the training seed and on undocumented rules.
- Along the way we built a GPU simulator verified against the original, reproduction data with 28 seeds per algorithm, and open tools that let anyone check the results.
- **What went well.** We judged by statistics rather than single runs, re-checked fast-simulator results in the original simulator, and found and corrected our own wrong conclusions.
- **What we would do differently.** We narrowed the planned 1v1 self-play and 2v2 extension, did not submit a paper within the semester, and could not explain the 10v10 gap.
- **The biggest lesson.** The better a result looks, the more it needs re-checking under changed conditions. Tuning the baseline in December changed the headline comparison, and tuning MA-SPO in the same way changed it once more: the same lesson.

---

## 15. Documents and slides

Most documents are in Korean.

| Document | Contents |
|---|---|
| [docs/project_semester/result_report_2026-2.pdf](docs/project_semester/result_report_2026-2.pdf) | **Project Semester final report** (10 pages, revised 2026-12-10; student numbers blacked out in this public copy) |
| [docs/project_semester/result_presentation_2026-2.pdf](docs/project_semester/result_presentation_2026-2.pdf) | Project Semester result presentation (18 slides) |
| [docs/project_semester/showcase_presentation_2026-2.pdf](docs/project_semester/showcase_presentation_2026-2.pdf) | Project Semester showcase presentation (13 slides) |
| [docs/project_semester/showcase_script_2026-2.pdf](docs/project_semester/showcase_script_2026-2.pdf) | Showcase talk script |
| [docs/festival/code_on_stage_2026_deck.pdf](docs/festival/code_on_stage_2026_deck.pdf) | CODE ON STAGE final talk (12 main and 7 backup slides) |
| [docs/festival/code_on_stage_2026_demo_2m35s.mp4](docs/festival/code_on_stage_2026_demo_2m35s.mp4) | Demo video (2 min 35 s, 14.8 MB, simulation footage only). Download it if GitHub does not play it. |
| [reports/MA-SPO_재현연구_해설_20261206.pdf](reports/MA-SPO_재현연구_해설_20261206.pdf) | **The most detailed write-up** (82 pages): what we did and why, equations, conditions (ammunition, start and end, strength), every result and its explanation, differences from the paper, abbreviations. Web version `report_v4/explainer/out/index.html`, white version `report_v4/explainer/out_white/index.html` |
| [evidence_sim2sim_20261020.pdf](evidence_sim2sim_20261020.pdf) | Evidence that the JAX simulator matches JSBSim (20 October) |
| [AUDIT_paper_v4_20261022_ko.md](AUDIT_paper_v4_20261022_ko.md) | Audit of paper, code and configuration (N1–N13) |
| [OVERFIT_check_20261022_ko.md](OVERFIT_check_20261022_ko.md) | Overfitting and ammunition-dependence checks |
| [REPORT_v4_winrate_ko.md](REPORT_v4_winrate_ko.md) | v4 win-rate report |
| [reports/승률향상_방법_검증_20261120.md](reports/승률향상_방법_검증_20261120.md) | Verification of the 3v3 win-rate methods (devices, ensembles, planner) and the training extensions |
| Rest of `reports/` | 3v3 methods (1 November), interim verification reports (14 and 16 November), analysis of the papers that cite the baseline (30 October) |
| [report_v4/gapfill_framing.md](report_v4/gapfill_framing.md), [report_v4/gapfill.json](report_v4/gapfill.json) | December gap-filling experiments: summary and numbers |
| [report_v4/tuned_spo.json](report_v4/tuned_spo.json) | MA-SPO tuned with the same procedure: numbers, with win rates per seed |
| [renewal/README.md](renewal/README.md) | Analysis dashboard, replays and figure code |
| [README_repro.md](README_repro.md) | Reproduction guide for the HHMARL (JSBSim) side |

---

## 16. Quick start: analysis dashboard

Before installing, you can look at the [seed plot](renewal/images/seed-results.webp) and the [replay preview](renewal/images/replay.webp).

**Requirements.** Windows 10/11, macOS or Linux · Git · Python 3.10–3.12 (tested on Windows with 3.12). The dashboard, recorded replays and plots run on CPU. The commands below fetch only the `renewal/` folder (sparse checkout); allow about 200 MB for the dashboard. The full repository is about 760 MB before dependencies.

**Windows PowerShell**

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/SungHyunC/maspo-repro-jax-public.git
cd maspo-repro-jax-public
git sparse-checkout set renewal
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r renewal/dashboard/requirements.txt
python renewal/dashboard/run.py
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` for the remaining Python commands.

**macOS / Linux**

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/SungHyunC/maspo-repro-jax-public.git
cd maspo-repro-jax-public
git sparse-checkout set renewal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r renewal/dashboard/requirements.txt
python renewal/dashboard/run.py
```

To see the repository exactly as judged at the festival, add `--branch release` to `git clone`.

After closing the viewer, run either command from the repository root to open a page directly or to export every page without a display. The export writes light and dark PNGs plus `MISSING.md` to `dashboard-screens/`.

```sh
python renewal/dashboard/run.py --page 15
python renewal/dashboard/run.py --export-screens --out dashboard-screens
```

| Key | Action |
|---|---|
| ← / → | Previous / next page |
| 1–9 | Jump to pages 1–9 |
| T | Toggle light / dark theme |
| V | Toggle the data table when available |
| S | Save a screenshot |
| F11 | Toggle fullscreen |
| Space | Play / pause the recording on page 15 |

<details>
<summary>Page guide</summary>

| Page | What to inspect |
|---:|---|
| 1 | Study overview and main findings |
| 2 | Table I by team size and training seed |
| 3 | Five checks comparing the two simulators |
| 4 | Training and evaluation times |
| 5 | Variation across seeds and experimental rules |
| 6 | Sensitivity to the evaluation rules |
| 7 | Cross-play rankings |
| 8 | Frequencies of recorded skill choices |
| 9 | Symmetric and asymmetric one-on-one evaluations |
| 10 | Paired results for test-time safety interventions |
| 11 | Paired results with and without test-time planning |
| 12 | Comparisons across training variants |
| 13 | Learning curves over training |
| 14 | Audit of differences between the paper and implementation |
| 15 | 3D playback of ten illustrative recordings |

</details>

**Rebuild a figure.** In the same virtual environment, the commands below rebuild the seed plot of page 2 in English and Korean as PDF and PNG (`renewal/figures/{en,ko}/seeds_double.{pdf,png}`). Dependencies are NumPy, pandas, SciPy, Matplotlib, Pillow and fontTools; Korean fonts are bundled. Install Times New Roman to match the original English typography.

```sh
python -m pip install -r renewal/figures_src/requirements.txt
python renewal/figures_src/make_all.py --only seeds --lang en,ko --width double
```

**Optional: Blender render.** With Blender 5.2 on PATH, this renders a model close-up to `renewal/blender/renders/stills/` from the repository root.

```sh
blender -b --factory-startup -P renewal/blender/scripts/render_stills.py -- --only closeup --samples 4 --res 640x360
```

To check the simulator comparison of page 3, open the [paired results table](renewal/data/s2s_pairs.csv) and compare `jax_win_pct` and `jsbsim_win_pct` in the same row; `jsbsim_minus_jax_pp` is their difference (JSBSim − JAX) in percentage points. Column definitions are in the [data dictionary](renewal/data/DATA_DICTIONARY.md).

---

## 17. Install and run: training and evaluation

```bash
# JAX side (Python 3.12, CUDA 12 GPU; evaluation also runs on CPU only)
cd sim2sim_jax
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Evaluate an included commander with the Table I protocol (JAX, 1000 episodes)
.venv/bin/python tests/eval_hier_jax.py --jax_run runs_hier_v4x/base_maspo_s2_30M --skills runs_v4 --n 3 \
    --episodes 1000 --out /tmp/table1_s2_3v3.json
#   unlimited ammunition: --num_missiles 1000,  scripted commander (always attack): --rule attack

# Rollout planner (test-time planning, 15 s ahead), paired with the same battles as above
.venv/bin/python tests/plan_hier_jax.py --jax_run runs_hier_v4x/base_maspo_rllib_s3_30M --skills runs_v4 --n 3 \
    --episodes 100 --plan_h 10 --plan_k 8 --plan_z 1 --out /tmp/plan_s3_3v3.json

# Train from scratch: skill curriculum → commander → evaluation
tests/run_v4.sh                     # the 24 v4 skills (GPU slots are set at the top of the script)
.venv/bin/python -m s2s.train_hier --skills runs_v4 --algo spo --total_steps 30000000 --num_envs 40 \
    --rollout 75 --seed 2 --out runs_hier_v4x/my_maspo                       # public-code-style MA-SPO
#   RLlib style: s2s.train_hier_rl (same options). With staged evaluation: tests/job_commander_v4x.sh, job_commander_v4rl.sh

# JSBSim side: fetch the authors' code (b300fab), apply our patch and install HHMARL (CPU)
cd .. && bash hhmarl_patch/setup_hhmarl.sh
cd HHMARL_AirCombat && PYTHON=python3.12 bash repro/setup_server.sh   # details: repro/README_repro.md
#   then: sim2sim_jax/tests/eval_hier_jsbsim.py, tests/job_jsbsim_verify.sh (JSBSim Table I),
#         tests/job_plan_jsbsim.sh <hh run dir> [battles] (JSBSim planner)
```

- The original environment was Linux, Python 3.12, JAX and an NVIDIA GPU (CUDA 12); the reference simulator was JSBSim 1.3.0 on CPU. On Windows we confirmed that the JAX evaluation above runs unchanged in WSL2 (Ubuntu 24.04) ([Section 10](#10-re-running-the-readme-command-2026-12-10)).
- The run scripts assume MIG slices and CPU pinning (`taskset`) on a shared server. Elsewhere, adjust the slot and core settings at the top of each script.
- With the same seed, CPU evaluations are bit-identical (with the same number of cores). On GPUs the win rate can differ by up to about 0.8 pp because of the floating-point summation order.
- Only the actors needed for evaluation are included. Without optimizer states and critics, training cannot be resumed.

---

## 18. Repository map

| Path | Contents |
|---|---|
| [docs/](docs/) | README figures (`img/en`, `img/ko`), [activity photos and experiment records](docs/gallery/), [Project Semester documents](docs/project_semester/), [festival material](docs/festival/) |
| [renewal/](renewal/) | The analysis dashboard (pygame, 15 pages), 10 recorded JSBSim battles and replay tools, data dictionary and summary CSV/JSON, figure code, Blender models and render scripts |
| `sim2sim_jax/s2s/` | JAX simulator and trainers: `fdm.py` (JSBSim flight dynamics), `env.py` (skill environment), `hier_env.py` (commander environment), `train.py` (skill SPO/PPO), `train_hier.py` (public-code-style MA-SPO/PPO/MARS), `train_hier_rl.py` (RLlib style) |
| `sim2sim_jax/tests/` | Consistency checks, JAX/JSBSim evaluation (`eval_hier_jax.py`, `eval_hier_jsbsim.py`), planner (`plan_hier_jax.py`, `plan_hier_jsbsim.py`), crash diagnostics, run scripts (`run_v4.sh`, `after_skills.sh`, `job_*.sh`), shared-GPU helpers (`gpu_guard.sh`, `slot_free.py`) |
| `sim2sim_jax/results_*/` | All evaluation results (about 4,300 JSON files). Planner: `results_v4/plan/` (JAX) and `results_v4/plan_jsbsim/` (JSBSim) |
| `sim2sim_jax/runs_v4/` | Actor weights of the 24 v4 skills (3 skills × L1–L4 × F-16/A-4) |
| `sim2sim_jax/runs_hier_v4/`, `runs_hier_v4x/` | Actor weights of about 130 commanders (`commander_f16.npz`, `commander_A4.npz`), configs and training logs: baselines (`base_*_30M`), safe-skill and shield training (`safe_maspo_*`, `shield_rllib_*`), extensions (`ext_*`) |
| `sim2sim_jax/runs_v4lf/`, `runs_v4lf2/`, `runs_v4_ppoL1/` | Crash-mitigation fine-tunes, safe skills, PPO skill learning curves. `runs_v4safe_attack/` and `runs_v4lf2_lib/` are link folders that bundle these skills |
| `report_v4/` | Scripts and JSON for figures, tables and summaries (`final_figures.py`, `seed_compare.py`, `plan_summary.py`, `ext_summary.py`, `gapfill_summary.py`, `winrate_doc.py`, …), result dashboards (`dashboard/`, `seed_dashboard/`, without videos), the explainer web version (`explainer/out/`, `explainer/out_white/`) |
| `reports/` | The Korean explainer (82 pages) and verification reports |
| `hhmarl_patch/` | Our changes to the authors' code (patch against upstream commit `b300fab`) and `setup_hhmarl.sh` |
| Root `*.md`, `*.pdf` | Paper audit, overfitting check, v4 win-rate report, equivalence evidence, HHMARL-side reproduction guide |

---

## 19. Repository merge and what is not included

**Merge (2026-12-10).** During the project the work was spread over several repositories (a private development repository, a Project Semester repository, a dashboard deployment repository and others). **This public repository is now the single home.**

- `main` (default branch): the latest code, data, documents and this README.
- [`release`](https://github.com/SungHyunC/maspo-repro-jax-public/tree/release): the festival submission (2026-12-02, `5348752`), locked against changes. The festival slides and the Project Semester report cite this address.
- The other MA-SPO repositories are archived. The full development history is kept in a private backup repository.

**About the authors' code.** The authors' public code ([IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat)) has no license file, so we do not redistribute it. `hhmarl_patch/` holds a patch with our changes against upstream commit `b300fab` (paper settings, the reproduction pipeline `repro/`, environment fixes) and `setup_hhmarl.sh`, which fetches that commit and applies the patch. According to the upstream README, the paper's results came from an earlier Ray RLlib version, and the public code is a new implementation of MAPPO, MASPO and MARS.

**Not included.**

- The paper PDF: use the arXiv link.
- The authors' HHMARL code: fetch it with `hhmarl_patch/setup_hhmarl.sh`.
- JSBSim C++ sources (`sim2sim_jax/ref`): only needed to compare code; running needs only the pip package `jsbsim==1.3.0`.
- Virtual environments, HHMARL CPU checkpoints, intermediate checkpoints and logs.
- Battle videos of the seed dashboard (about 128 MB): rebuild them with the scripts in `report_v4/seed_replays/`.
- Our four unsubmitted manuscripts, the thesis draft, internal notes and our e-mails with the authors.
- Material with personal information: meeting records (with signatures), student numbers (blacked out in the public report), contact details.

---

## 20. Citation and license

**Original paper.** Selmonaj, Del Rio, Schneider, Antonucci, *Coordinated Strategies in Realistic Air Combat by Hierarchical Multi-Agent Reinforcement Learning*, IEEE ICA 2025, [arXiv:2510.11474](https://arxiv.org/abs/2510.11474). Authors' code: [IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat).

**SPO.** Simple Policy Optimization, [arXiv:2401.16025](https://arxiv.org/abs/2401.16025).

**License.** No license has been chosen yet (all rights reserved by default). The authors' HHMARL code is not redistributed here. If you would like to reuse something, please open an issue.
