# 심사위원용 빠른 실행 / Quick start for reviewers

이 연구는 계층형 다중 에이전트 강화학습 논문의 결과가 시드와 팀 크기를 바꿔도 재현되는지 확인했습니다.
JSBSim 평가에서 논문의 3대3·5대5 결과는 관측된 시드 범위에 들었지만, 10대10 결과와 팀 크기에 따른 추세는 달랐습니다.

**5분 심사 경로** — 아래 명령으로 대시보드를 열고 **2**를 누르세요. 점 하나는 학습 시드 하나의 결과이고, 점선은 논문 보고값입니다. **V**로 수치를 확인한 뒤 15쪽에서 저장된 비행 기록을 볼 수 있습니다. 설치 전에도 [시드별 결과 그림](renewal/images/seed-results.webp)과 [리플레이 화면](renewal/images/replay.webp)을 열 수 있습니다.

This study tests whether a hierarchical multi-agent reinforcement learning result holds across training seeds and team sizes.
In JSBSim, the published 3v3 and 5v5 results fell within the observed seed ranges. The 10v10 result and the trend with team size differed.

**Five-minute review** — Launch the dashboard below and press **2**. Each dot represents one training seed and the dashed line marks the published result. Press **V** for the underlying values, then open page 15 to view a saved flight. [Seed plot](renewal/images/seed-results.webp) · [Replay preview](renewal/images/replay.webp)

### 실행 환경 / Requirements

Windows 10/11, macOS, Linux · Git · Python 3.10–3.12 (Windows에서 3.12 검증 / tested on Windows with 3.12). 대시보드, 저장된 리플레이, 그림 생성은 CPU에서 실행됩니다. 아래 명령은 심사용 `renewal/` 폴더만 받습니다. 대시보드용으로 약 200 MB를 확보하세요. 이 PC에서는 Git 데이터를 포함한 부분 체크아웃과 가상환경이 약 177 MB였습니다. 그림 패키지와 생성 파일에는 추가 공간이 필요합니다.

The dashboard, recorded replays and plots run on CPU. Allow about 200 MB for the dashboard setup. On the test PC, the sparse checkout (including Git data) and dashboard environment used 177 MB combined. Plotting packages and generated files need additional space. A full checkout contains about 707 MB of tracked files before dependencies.

### 대시보드 실행 / Run the dashboard

**Windows PowerShell** · Python 3.10–3.12가 `python`으로 실행되는 환경 / with Python 3.10–3.12 on PATH

```powershell
git clone --depth 1 --filter=blob:none --sparse --branch release https://github.com/SungHyunC/maspo-repro-jax-public.git
cd maspo-repro-jax-public
git sparse-checkout set renewal
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r renewal/dashboard/requirements.txt
python renewal/dashboard/run.py
```

PowerShell에서 활성화 스크립트 실행이 차단되면 이후 명령의 `python`을 `.\.venv\Scripts\python.exe`로 바꾸세요. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` for the remaining Python commands.

**macOS / Linux** · Bash 또는 Zsh / Bash or Zsh

```sh
git clone --depth 1 --filter=blob:none --sparse --branch release https://github.com/SungHyunC/maspo-repro-jax-public.git
cd maspo-repro-jax-public
git sparse-checkout set renewal
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r renewal/dashboard/requirements.txt
python renewal/dashboard/run.py
```

창을 닫은 후 저장소 루트에서 아래 명령 중 하나를 실행하세요. Close the viewer and run either command from the repository root. The export runs without a display and writes light and dark PNGs plus `MISSING.md` to `dashboard-screens/`.

```sh
python renewal/dashboard/run.py --page 15
python renewal/dashboard/run.py --export-screens --out dashboard-screens
```

| 키 / Key | 기능 | Action |
|---|---|---|
| ← / → | 이전 / 다음 쪽 | Previous / next page |
| 1–9 | 1–9쪽 바로가기 | Jump to pages 1–9 |
| T | 밝게 / 어둡게 | Toggle theme |
| V | 현재 표 열기 / 닫기 | Toggle the data table when available |
| S | 현재 화면 저장 | Save a screenshot |
| F11 | 전체 화면 전환 | Toggle fullscreen |
| Space | 15쪽 리플레이 재생 / 일시정지 | Play / pause the recording on page 15 |

<details>
<summary>15개 화면 안내 / Page guide</summary>

| 쪽 / Page | 확인할 내용 | What to inspect |
|---:|---|---|
| 1 | 재현 연구 개요와 주요 결과 | Study overview and main findings |
| 2 | 팀 크기별 Table I 결과와 시드 분포 | Table I by team size and training seed |
| 3 | JAX와 JSBSim의 5단계 비교 | Five checks comparing the two simulators |
| 4 | 학습·평가 소요 시간 | Training and evaluation times |
| 5 | 시드와 실험 규칙에 따른 결과 차이 | Variation across seeds and experimental rules |
| 6 | 평가 규칙을 바꿨을 때의 민감도 | Sensitivity to the evaluation rules |
| 7 | 교차 평가 순위 | Cross-play rankings |
| 8 | 기록된 행동 범주의 선택 비율 | Frequencies of recorded skill choices |
| 9 | 1대1 평가 규칙의 대칭성 | Symmetric and asymmetric one-on-one evaluations |
| 10 | 시험 시점 안전 장치의 짝지은 비교 | Paired results for test-time safety interventions |
| 11 | 시험 시점 계획기 유무에 따른 비교 | Paired results with and without test-time planning |
| 12 | 학습 조건 변경 실험 | Comparisons across training variants |
| 13 | 학습 단계별 곡선 | Learning curves over training |
| 14 | 논문과 공개 구현의 차이 | Audit of differences between the paper and implementation |
| 15 | 저장된 비행 기록 10개의 3D 재생 | 3D playback of ten illustrative recordings |

</details>

### 결과 그림 다시 만들기 / Rebuild a figure

같은 가상환경에서 다음 명령을 실행하면 2쪽의 시드 분포를 영어·한국어 PDF와 PNG로 저장합니다. Use the same virtual environment to rebuild the seed plot in both languages. Outputs are `renewal/figures/{en,ko}/seeds_double.{pdf,png}`. Dependencies are NumPy, pandas, SciPy, Matplotlib, Pillow and fontTools. Korean fonts are bundled. Install Times New Roman to match the original English typography.

```sh
python -m pip install -r renewal/figures_src/requirements.txt
python renewal/figures_src/make_all.py --only seeds --lang en,ko --width double
```

### 선택 사항 · Blender / Optional Blender render

Blender 5.2가 PATH에 있으면 아래 명령으로 전시용 기체의 정지 이미지를 만듭니다. With Blender 5.2 on PATH, render a model close-up to `renewal/blender/renders/stills/` from the repository root.

```sh
blender -b --factory-startup -P renewal/blender/scripts/render_stills.py -- --only closeup --samples 4 --res 640x360
```

### 저장소 구성 / Repository map

| 폴더 / Folder | 내용 | Contents |
|---|---|---|
| [renewal/](renewal/) | 대시보드, 기록, 데이터 사전, 그림 및 3D 모델 | Reviewer dashboard, recordings, data dictionary, plots and display models |
| `sim2sim_jax/` | JAX 시뮬레이터와 실험 기록 | JAX simulator and experiment archive |
| `hhmarl_patch/` | 외부 HHMARL 구현에 대한 연구용 변경 사항 | Project changes to the external HHMARL implementation |
| [docs/](docs/) | 본문 삽화 | Illustrations used in the README |
| [report_v4/](report_v4/) | 실험 요약, 분석 결과와 그림 | Analysis scripts, result summaries and figures |
| [reports/](reports/) | 한국어 해설문과 검증 보고서 | Korean study guide and verification reports |

원 연구 환경은 Linux, Python 3.12, JAX와 NVIDIA GPU(CUDA 12)였고, 기준 시뮬레이터는 JSBSim 1.3.0이었습니다. 전체 저장소에는 내보낸 JAX 가중치가 포함됩니다. HHMARL 원본 코드, CPU 체크포인트와 중간 학습 체크포인트는 별도 자료입니다.

The original JAX training environment used Linux, Python 3.12 and an NVIDIA GPU with CUDA 12. The reference evaluation used JSBSim 1.3.0 on CPU. The full repository includes exported JAX weights. The upstream HHMARL source, HHMARL CPU checkpoints and intermediate training checkpoints are separate from this release.

[재현 방법 개요](README.ko.md#어떻게-재현했나) · [Study design and evaluation protocol](README.md#how-we-reproduced-it)

대시보드 3쪽의 시뮬레이터 비교를 검산하려면 아래 표에서 같은 행의 `jax_win_pct`와 `jsbsim_win_pct`를 비교하세요. `jsbsim_minus_jax_pp`는 두 승률의 차이(JSBSim − JAX)를 퍼센트포인트로 표시합니다.

To check the simulator comparison on page 3, open the paired results table. Each row compares the same commander and team size. The two battle-count columns give the denominator for each simulator’s win rate. [짝지은 평가 결과 / Paired evaluation results](renewal/data/s2s_pairs.csv) · [데이터 사전 / Data dictionary](renewal/data/DATA_DICTIONARY.md)

---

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
- With PPO's training settings tuned (four settings compared on one seed, then 8 fresh seeds), MA-PPO wins
  84.4 / 89.8 / 94.5 % (JAX) and 84.1 / 90.8 / 95.9 % (JSBSim), not worse than MA-SPO at any size. The paper's "MA-SPO beats
  MA-PPO" holds only when both algorithms share the paper's hyperparameters (checks of 2-6 December, below).
- The seed-to-seed spread (62-94 % at 3v3 in JAX) is larger than any implementation effect we tested. An ammunition
  rule of the public code that the paper does not mention (10 cannon bursts per aircraft) changes the outcome a lot.
- Without retraining, test-time devices raise 3v3: safety devices from 80.5 to 96.0 % (mean of the 16 October commanders),
  and a 15-second multi-agent rollout planner from 81.5 to 98.2 % in JAX and from 80.3 to 98.4 % in JSBSim
  (all 16 commanders improved).
- Four changes to training (opponent pool, extra commander observations, target selection, evaluation-length battles)
  gave no established gain.

The most complete write-up is the Korean explainer `reports/MA-SPO_재현연구_해설_20261206.pdf` (81 pages; web
version `report_v4/explainer/out/index.html`, white background `report_v4/explainer/out_white/index.html`).

## Key results (1 December 2026; checks added 2-6 December)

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
| Ours, MA-PPO with tuned PPO settings, JAX (8 seeds) | 84.4 (79-87) | 89.8 (87-91) | 94.5 (91-96) |
| Ours, MA-PPO with tuned PPO settings, JSBSim (8 seeds) | 84.1 (81-88) | 90.8 (86-96) | 95.9 (91-99) |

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
  test p = 0.007-0.04). But the gap is a hyperparameter effect: with tuned PPO settings MA-PPO (8 fresh seeds) is not
  worse than MA-SPO at any size (+2 to +5 pp, none significant after a Holm correction over six comparisons). MA-SPO
  itself was not tuned.
- **Against the paper.** 3v3 and 5v5 fall slightly below the paper's numbers and 10v10 above; each paper value lies
  inside our seed range at its own size, but no single seed reproduces all three together.
- **Update style.** With 8 public-code and 20 RLlib-style seeds, the RLlib-style update is higher at 3v3 (JAX +6.4 pp,
  permutation test p = 0.023; JSBSim +6.9 pp, p = 0.031) and close at 5v5 and 10v10 (p ≥ 0.08). None of the six
  comparisons survives a correction for multiple tests.
- **Ammunition rule.** The 10-burst cannon limit of the public code, which the paper does not mention, matters a lot:
  at 3v3 all 28 MA-SPO commanders win more with unlimited ammunition (89.7 / 92.3 / 96.2 % against 82.0 / 85.1 / 92.3 % with ten
  bursts, JAX; at 5v5 / 10v10 only one / two near 95-99 % drop, by at most 1.4 pp), and all 8 tuned MA-PPO gain at every
  size, but 15 of the 28 default MA-PPO lose 3v3 win rate and 4 collapse below
  50 %: many default MA-PPO commanders won through the ammunition rule.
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
(`reports/승률향상_방법_검증_20261120.md`, Korean). On five commanders, deliberately wrong planner models (hit
probability 0.5 instead of 0.8; opponents assumed to fly another skill library) and unlimited ammunition keep the gain:
98.2, 93.8 and 96.6 % against 79.6 % without planning.

### Checks added on 2-6 December

Five remaining weaknesses were filled with new runs (numbers: `report_v4/gapfill.json`, summary:
`report_v4/gapfill_framing.md`):

- **Tuned MA-PPO** (above): the MA-SPO advantage comes from PPO's training settings.
- **Unlimited ammunition for all 56 baselines and the 8 tuned MA-PPO** (above).
- **Cross-play with five MA-PPO**: MA-SPO is ahead in 47 of 50 head-to-head pairs against the default MA-PPO
  (permutation p = 0.0013); the tuned MA-PPO did not take part.
- **Another skill library**: commanders trained on the skills the authors' code learned on the CPU (6 seeds) do
  not differ significantly from those on our JAX skills (8 seeds; -5.4 to -1.6 pp), and win rate rises with team
  size on both.
- **Planner robustness on five commanders** (above).

### Research extensions (retraining, 9-22 November)

An opponent pool (B1, 3 seeds), extra commander observations (B2, 5), target selection (B4, 5) and training on
evaluation-length battles (8) gave no established gain. Long battles beat a 150-second fine-tuning control from the
same start by +7.1 pp at 3v3 (7 of 8 seeds, p = 0.023), but only +4.4 pp over the start itself (5/8, p = 0.11), and
they win by crashing less while shooting down fewer opponents.

**Scale.** 135 trained commanders with actor weights, 4,456 result files.

## About the authors' code

The authors' public code ([IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat)) has no
license file, so it is not redistributed here. `hhmarl_patch/` contains our changes as a patch against upstream commit
`b300fab` (paper configurations, the reproduction pipeline `repro/`, environment changes) and `setup_hhmarl.sh`,
which downloads that commit and applies the patch. According to the upstream README, the paper's results came from an
earlier Ray RLlib version and the public code is a new implementation of MAPPO, MASPO and MARS.

## Repository layout

| Path | Contents |
|-|-|
| `reports/MA-SPO_재현연구_해설_20261206.pdf` | **The most complete write-up** (Korean, 81 pages): what we did and why, equations, conditions (ammunition, start and end of a battle, forces), all results and their causes, differences from the paper, glossary |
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
