# MA-SPO hierarchical air combat: a JAX reproduction verified in JSBSim

**English** | [한국어](README.ko.md)

<p align="center"><img src="docs/img/en/architecture.png" width="900" alt="How one 3v3 battle is controlled: on the blue team a commander policy per aircraft type picks a skill for each aircraft every 1.5 s, skill policies fly every 0.1 s; the red team uses the same skills, chosen by a fixed script"></p>

This repository reproduces a hierarchical multi-agent reinforcement learning (MARL) paper on realistic air combat. We
ported the authors' JSBSim environments to JAX, trained on GPU, and evaluated every trained policy again, unchanged, in
the original JSBSim environment. Most reports are written in Korean; the numbers, tables, figures and code are
language-independent.

## What's new (2026-12)

[Open the results dashboard and recorded simulations](renewal/). Explore the seed-level comparisons, play ten recorded JSBSim episodes, or rebuild the figures from the included tables.

[![Seed-level results in the pygame dashboard](renewal/images/seed-results.webp)](renewal/)

## The paper we reproduced

**Selmonaj, Del Rio, Schneider, Antonucci. *Coordinated Strategies in Realistic Air Combat by Hierarchical Multi-Agent
Reinforcement Learning.* IEEE ICA 2025.** [arXiv:2510.11474](https://arxiv.org/abs/2510.11474) · authors' code
[IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat)

| | What the paper does |
|-|-|
| **Task** | Team air combat in 3D between two aircraft types, F-16 and A-4, simulated with JSBSim flight dynamics at 100 Hz. Teams of 3, 5 or 10 aircraft fight with cannons only: a weapon engagement zone of 3.5 km and an 8° half-angle cone, with an 80 % hit chance per physics step while a burst lasts. Both teams start with the same forces at the same time. A team wins by destroying all opponents; a battle that reaches the time limit with survivors on both sides is a draw. |
| **Hierarchy** | Low-level **skill policies** fly the aircraft every 0.1 s: attack (close in and fire), engage (pursue) and defend (evade), one set per aircraft type, each trained with a four-level curriculum (L1–L4) of stronger and stronger opponents. A high-level **commander policy**, one per aircraft type and shared by all aircraft of that type, picks a skill for each aircraft every 1.5 s from that aircraft's view: itself, its two nearest enemies and its nearest friend. |
| **Learning** | The commanders are trained with **MA-SPO**, a multi-agent version of Simple Policy Optimization (SPO, [arXiv:2401.16025](https://arxiv.org/abs/2401.16025)), with a shared actor and a centralized critic (centralized training, decentralized execution). Baselines: MA-PPO, and FC-SPO, a flat policy without the hierarchy. |
| **Evaluation (Table I)** | Commanders are trained in 3v3 and then run unchanged in 5v5 and 10v10 against scripted opponents whose commanders draw attack 70 %, engage 20 %, defend 10 %. Battles last up to 1,000 commander steps (1,500 s), ten times the training horizon. |
| **Claims** | MA-SPO wins 90 / 87 / 83 % of the battles (3v3 / 5v5 / 10v10) and MA-PPO 88 / 82 / 80 %, while FC-SPO never wins: the hierarchy is essential, and MA-SPO is slightly better than MA-PPO. |

SPO keeps PPO's probability ratio but replaces the clipping with a quadratic penalty that pulls the ratio back toward 1,
weighted by the size of the advantage:

$$
L^{\mathrm{PPO}}(\theta)=\mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\,\hat{A}_t\right)\right],
\qquad
L^{\mathrm{SPO}}(\theta)=\mathbb{E}_t\left[\rho_t\hat{A}_t-\frac{|\hat{A}_t|}{2\epsilon}\left(\rho_t-1\right)^{2}\right]
$$

with the probability ratio $\rho_t=\pi_\theta(a_t\mid o_t)/\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)$ and the advantage
estimate $\hat{A}_t$.

## How we reproduced it

<p align="center"><img src="docs/img/en/pipeline.png" width="900" alt="Reproduction pipeline: the paper and the authors' public code; our JAX port of the flight dynamics, environments and trainers; skills and commanders trained on GPU; evaluation in JAX and, unchanged, in JSBSim; and test-time add-ons and retraining experiments beyond the paper"></p>

The authors' public code runs JSBSim on the CPU, which is slow for the number of training runs a reproduction needs.
We re-implemented its flight dynamics and environments in JAX (`sim2sim_jax`), so that thousands of battles run in
parallel on one GPU slice (one commander: about 21 hours instead of about 6 days on 32 CPU cores), and trained the
skills and the commanders there with the paper's settings. Every trained
commander was then evaluated twice: in JAX (1,000 battles per team size) and, unchanged, in the authors' JSBSim
environment (300 / 200 / 100 battles). The two simulators agree within sampling noise, so results from either can be
compared with the paper.

**Summary of the findings**

- The JAX flight dynamics match JSBSim 1.3.0 to round-off. 435 commander-size pairs (145 commanders) evaluated in both
  simulators differ by -0.17 pp on average (TOST equivalence margin ±0.39 pp).
- Over 28 training seeds with the paper protocol, MA-SPO wins 82.0 / 85.1 / 92.3 % (JAX) and 81.4 / 85.8 / 92.4 %
  (JSBSim) of 3v3 / 5v5 / 10v10 battles, against the paper's 90 / 87 / 83 %.
- MA-PPO (28 seeds) wins 70.4 / 71.6 / 78.8 % (JAX), 11-14 pp below MA-SPO at every size in both simulators
  (permutation test p < 0.0001). The paper's gap is 2-5 pp. The 12 seed pairs trained last (seeds 9-20) give the same
  result on their own.
- The seed-to-seed spread (62-94 % at 3v3 in JAX) is larger than any implementation effect we tested. An ammunition
  rule of the public code that the paper does not mention (10 cannon bursts per aircraft) changes the outcome a lot.
- Without retraining, test-time devices raise 3v3: safety devices from 80.5 to 96.0 % (mean of the 16 October commanders),
  and a 15-second multi-agent rollout planner from 81.5 to 98.2 % in JAX and from 80.3 to 98.4 % in JSBSim
  (all 16 commanders improved).
- Four changes to training (opponent pool, extra commander observations, target selection, evaluation-length battles)
  gave no established gain.

The most complete write-up is the Korean explainer `reports/MA-SPO_재현연구_해설_20261201.pdf` (79 pages; web
version `report_v4/explainer/out/index.html`, white background `report_v4/explainer/out_white/index.html`).

## Key results (final, 1 December 2026)

### Table I

Table I protocol: aggressive opponents (attack 70 / engage 20 / defend 10 %), commander horizon 1000 steps, win rate
in %. Seed ranges in parentheses.

| | 3v3 | 5v5 | 10v10 |
|-|-|-|-|
| Paper, MA-SPO | 90 | 87 | 83 |
| Ours, MA-SPO, JAX evaluation (28 seeds) | 82.0 (62-94) | 85.1 (69-96) | 92.3 (80-99) |
| Ours, MA-SPO, JSBSim evaluation (28 seeds) | 81.4 (59-95) | 85.8 (69-98) | 92.4 (82-99) |
| Paper, MA-PPO | 88 | 82 | 80 |
| Ours, MA-PPO, JAX evaluation (28 seeds) | 70.4 (50-93) | 71.6 (47-96) | 78.8 (49-98) |
| Ours, MA-PPO, JSBSim evaluation (28 seeds) | 70.2 (55-91) | 71.7 (39-94) | 79.1 (46-99) |

<p align="center"><img src="docs/img/en/table1.png" width="900" alt="Table I win rates of the 28 MA-SPO and 28 MA-PPO commanders in JAX and in JSBSim, with the paper's values"></p>

Each dot is one commander (circles: public-code update, triangles: RLlib-style update); black bars: mean and 95 %
confidence interval; open diamonds: the paper's values. The 28 seeds per algorithm are 8 trained with the public code's
update and 20 with an RLlib-style update (seeds 9-20 were added from 23 November to 1 December). JAX: 1,000 battles
per size; JSBSim: 300 / 200 / 100.

What the table shows:

- **Hierarchy.** FC-SPO (flat, no hierarchy) wins 0-5 %, which reproduces the paper's conclusion that the hierarchy is
  essential.
- **MA-SPO against MA-PPO.** MA-SPO is 11-14 pp higher at every size in both simulators (permutation test
  p < 0.0001), more than the paper's 2-5 pp. The 12 seed pairs added last give +9 to +15 pp on their own (sign-flip
  test p = 0.007-0.04). With unlimited ammunition some MA-PPO seeds collapse (public-code seeds 5 and 6 at 3v3: 12 and
  22 %).
- **Against the paper.** 3v3 and 5v5 fall slightly below the paper's numbers and 10v10 above; each paper value lies
  inside our seed range at its own size, but no single seed reproduces all three together.
- **Update style.** With 8 public-code and 20 RLlib-style seeds, the RLlib-style update is higher at 3v3 (JAX +6.4 pp,
  permutation test p = 0.023; JSBSim +6.9 pp, p = 0.031) and close at 5v5 and 10v10 (p ≥ 0.08). None of the six
  comparisons survives a correction for multiple tests.
- **Ammunition rule.** The 10-burst cannon limit of the public code, which the paper does not mention, matters a lot:
  the 16 October commanders win 89.8 / 92.4 / 96.5 % with unlimited ammunition, against 81.7 / 84.4 / 92.4 % with ten
  bursts (JAX).
- **Crashes.** 62 % of the aircraft we lose crash on their own instead of being shot down (MA-SPO, JSBSim 3v3, 8,400
  battles); in five diagnosed commanders about three quarters of those crashes leave the altitude limits
  (2.5 km / 10 km).
- **Specification gaming (D1b).** A commander that holds out after its ammunition runs out and wins through the
  opponents' own crashes. The win rate alone does not show this failure mode (explainer, section 15).

### The two simulators agree

<p align="center"><img src="docs/img/en/sim2sim.png" width="520" alt="JSBSim win rate against JAX win rate for the 56 commanders of the table at three team sizes"></p>

The flight dynamics agree with JSBSim to round-off (~1e-9 ft), and 72 lock-step episodes end at the same step with
the same outcome. For the 56 commanders of the table, the JSBSim win rate differs from the JAX one by +0.1 pp on
average (SD 2.7 pp over 168 commander-size pairs), close to the sampling noise of 100-300 JSBSim battles. Over all 145
commanders evaluated in both simulators (435 pairs) the mean difference is -0.17 pp, equivalent within ±0.39 pp by
TOST (October, 126 pairs: -0.56 pp, ±1.05 pp; `evidence_sim2sim_20261020.pdf`).

### Raising 3v3 without retraining

<p align="center"><img src="docs/img/en/planner.png" width="900" alt="Win rate of each of the 16 commanders without and with the rollout planner, in JAX and in JSBSim"></p>

Applied only at test time to the 16 commanders trained in October (seeds 1-8 of each update style). All safety devices (shield, safe attack skill, flight-phase
geofence) raise the mean from 80.5 to 96.0 %. The rollout planner (h10k8z1), which simulates 15 seconds ahead and
changes about 4 % of the decisions, gives 81.5 → 98.2 % in JAX and 80.3 → 98.4 % in JSBSim; all 16 improve (sign test
p = 3×10⁻⁵). It wins by shooting: in JSBSim, shoot-downs per battle go from 0.99 to 1.90 and own crashes from 0.76 to
0.06. In JSBSim, the JSBSim state of every aircraft is copied to JAX at each decision for planning. This is model-based
planning at test time with the simulator as the model and the full state, not a better training method
(`reports/승률향상_방법_검증_20261120.md`, Korean).

### Research extensions (retraining, 9-22 November)

An opponent pool (B1, 3 seeds), extra commander observations (B2, 5), target selection (B4, 5) and training on
evaluation-length battles (8) gave no established gain. Long battles beat a 150-second fine-tuning control from the
same start by +7.1 pp at 3v3 (7 of 8 seeds, p = 0.023), but only +4.4 pp over the start itself (5/8, p = 0.11), and
they win by crashing less while shooting down fewer opponents.

**Scale.** 135 trained commanders with actor weights, 4,219 result files.

## About the authors' code

The authors' public code ([IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat)) has no
license file, so it is not redistributed here. `hhmarl_patch/` contains our changes as a patch against upstream commit
`b300fab` (paper configurations, the reproduction pipeline `repro/`, environment changes) and `setup_hhmarl.sh`,
which downloads that commit and applies the patch. According to the upstream README, the paper's results came from an
earlier Ray RLlib version and the public code is a new implementation of MAPPO, MASPO and MARS.

## Repository layout

| Path | Contents |
|-|-|
| `reports/MA-SPO_재현연구_해설_20261201.pdf` | **The most complete write-up** (Korean, 79 pages): what we did and why, equations, conditions (ammunition, start and end of a battle, forces), all results and their causes, differences from the paper, glossary |
| `reports/승률향상_방법_검증_20261120.md` | Verification of the 3v3 win-rate methods (devices, ensemble, planner) and of the research extensions (Korean, updated 23 November) |
| `reports/` (other files) | 3v3 method notes (1 November), interim verification reports (14 and 16 November), analysis of the papers citing the baselines (30 October) |
| `docs/img/` | The figures of this README (`en/`, `ko/`) |
| `evidence_sim2sim_20261020.pdf` | Evidence that the JAX simulator matches JSBSim |
| `AUDIT_paper_v4_20261022_ko.md`, `OVERFIT_check_20261022_ko.md`, `REPORT_v4_winrate_ko.md` | Paper-versus-implementation audit (N1-N13), overfitting and ammunition checks, v4 win-rate report (Korean) |
| `README_repro.md` | How the HHMARL (JSBSim) side was reproduced (Korean) |
| `report_v4/` | Figure, table and summary scripts with their JSON (`final_figures.py`, `seed_compare.py`, `plan_summary.py`, `ext_summary.py`, `winrate_doc.py`, ...), result dashboards (`dashboard/`, `seed_dashboard/`; replay videos not included), the explainer pages (`explainer/out/`, `explainer/out_white/`) |
| `sim2sim_jax/s2s/` | JAX simulator and trainers: `fdm.py` (JSBSim flight dynamics), `env.py` (skill environment), `hier_env.py` (commander environment), `train.py` (skill SPO/PPO), `train_hier.py` (public-code-style MA-SPO/PPO/MARS), `train_hier_rl.py` (RLlib style) |
| `sim2sim_jax/tests/` | Consistency checks, JAX/JSBSim evaluation (`eval_hier_jax.py`, `eval_hier_jsbsim.py`), rollout planner (`plan_hier_jax.py`, `plan_hier_jsbsim.py`), crash diagnostics, job scripts (`run_v4.sh`, `after_skills.sh`, `job_*.sh`), shared-GPU helpers (`gpu_guard.sh`, `slot_free.py`) |
| `sim2sim_jax/results_*/` | All evaluation results (JSON). Planner results in `results_v4/plan/` (JAX) and `results_v4/plan_jsbsim/` (JSBSim) |
| `sim2sim_jax/runs_v4/` | Actor weights of the 24 v4 skills (3 skills × L1-L4 × F-16/A-4) |
| `sim2sim_jax/runs_hier_v4/`, `runs_hier_v4x/` | Actor weights (`commander_f16.npz`, `commander_A4.npz`), configs and training logs of the commanders in the reports: baselines (`base_*_30M`), safe-skill and shield training (`safe_maspo_*`, `shield_rllib_*`), research extensions (`ext_*`) |
| `sim2sim_jax/runs_v4lf/`, `runs_v4lf2/`, `runs_v4_ppoL1/` | Crash-mitigation fine-tuning attempts, safe skills, PPO skill curves. `runs_v4safe_attack/` and `runs_v4lf2_lib/` are folders of links that combine these skills |
| `hhmarl_patch/` | Our changes to the authors' code as a patch against commit `b300fab`, and `setup_hhmarl.sh` |

Only the actors needed for evaluation are included; without optimizer states and critics, training cannot be
resumed. Not included:

- The paper PDF: use the arXiv link.
- The authors' HHMARL code: run `hhmarl_patch/setup_hhmarl.sh`.
- JSBSim C++ sources (`sim2sim_jax/ref`): only needed to compare code; the pip package `jsbsim==1.3.0` is enough to run.
- Virtual environments, HHMARL CPU checkpoints, intermediate checkpoints and logs.
- The battle replay videos of the seed dashboard (about 128 MB); `report_v4/seed_replays/` holds the scripts.
- Our manuscripts, thesis drafts and internal notes.

## Setup and usage

```bash
# JAX side (Python 3.12, CUDA 12 GPU; evaluation also runs on CPU)
cd sim2sim_jax
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# evaluate an included commander with the Table I protocol (JAX, 1000 battles)
.venv/bin/python tests/eval_hier_jax.py --jax_run runs_hier_v4x/base_maspo_s2_30M --skills runs_v4 --n 3 \
    --episodes 1000 --out /tmp/table1_s2_3v3.json
#   unlimited ammunition: --num_missiles 1000;  scripted commander (always attack): --rule attack

# rollout planner at test time (15 s look-ahead), paired with the battles of the evaluation above
.venv/bin/python tests/plan_hier_jax.py --jax_run runs_hier_v4x/base_maspo_rllib_s3_30M --skills runs_v4 --n 3 \
    --episodes 100 --plan_h 10 --plan_k 8 --plan_z 1 --out /tmp/plan_s3_3v3.json

# train from scratch: skill curriculum -> commander -> evaluation
tests/run_v4.sh                     # the 24 v4 skills (GPU slots are set at the top of the script)
.venv/bin/python -m s2s.train_hier --skills runs_v4 --algo spo --total_steps 30000000 --num_envs 40 \
    --rollout 75 --seed 2 --out runs_hier_v4x/my_maspo                       # public-code-style MA-SPO
#   RLlib style: s2s.train_hier_rl (same options); with staged evaluation: tests/job_commander_v4x.sh, job_commander_v4rl.sh

# JSBSim side: fetch the authors' code at b300fab, apply our patch, set up HHMARL (CPU)
cd .. && bash hhmarl_patch/setup_hhmarl.sh
cd HHMARL_AirCombat && PYTHON=python3.12 bash repro/setup_server.sh   # details: repro/README_repro.md
#   then: sim2sim_jax/tests/eval_hier_jsbsim.py and tests/job_jsbsim_verify.sh (Table I in JSBSim),
#         tests/job_plan_jsbsim.sh <hh run dir> [battles] (planner in JSBSim)
```

The job scripts assume the MIG slices and CPU core sets (`taskset`) of our shared server; elsewhere, change the slot and
core settings at the top of each script. With the same seed, CPU evaluations are bit-identical (with the same number
of cores); on GPU, the order of floating-point sums can move a win rate by up to about 0.8 pp.

## Citation

Original paper: Selmonaj, Del Rio, Schneider, Antonucci, *Coordinated Strategies in Realistic Air Combat by
Hierarchical Multi-Agent Reinforcement Learning*, IEEE ICA 2025, [arXiv:2510.11474](https://arxiv.org/abs/2510.11474).
Authors' public code: [IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat).

## License

No license has been chosen for this repository yet, so all rights are reserved by default. The authors' HHMARL code is
not redistributed here.
