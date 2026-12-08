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

# MA-SPO 계층형 공중전 재현: JAX 학습 + JSBSim 검증

[English](README.md) | **한국어**

<p align="center"><img src="docs/img/ko/architecture.png" width="900" alt="3대3 한 전투의 조종 구조: 파랑 팀은 기종별 지휘관 신경망이 1.5초마다 기체마다 스킬을 정하고 스킬 신경망이 0.1초마다 조종한다. 빨강 팀은 같은 스킬을 정해진 스크립트가 고른다"></p>

실제와 가까운 공중전을 다룬 계층형 다중 에이전트 강화학습(MARL) 논문의 재현 프로젝트입니다. 저자의 JSBSim 환경을 JAX로
옮겨 GPU에서 학습하고, 학습된 정책을 원래 JSBSim 환경에서 그대로 다시 평가해 결과를 검증했습니다.

## 2026년 12월 업데이트

[재현 결과 대시보드와 모의 전투 기록](renewal/README.ko.md)에서 시드별 승률을 비교하고 JSBSim 전투 10개를 다시 볼 수 있습니다. 동봉한 표로 한글·영문 도표도 만들 수 있습니다.

[![pygame 대시보드의 시드별 승률](renewal/images/seed-results.webp)](renewal/README.ko.md)

## 재현한 논문

**Selmonaj, Del Rio, Schneider, Antonucci. *Coordinated Strategies in Realistic Air Combat by Hierarchical Multi-Agent
Reinforcement Learning.* IEEE ICA 2025.** [arXiv:2510.11474](https://arxiv.org/abs/2510.11474) · 저자 공개 코드
[IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat)

| | 논문이 한 것 |
|-|-|
| **과제** | F-16과 A-4 두 기종이 JSBSim 비행 역학(100 Hz) 위에서 벌이는 3차원 편대 공중전입니다. 3대, 5대, 10대로 이루어진 두 팀이 기관포로만 싸웁니다. 사격 유효 거리는 3.5 km, 원뿔 반각은 8°이고, 연사 중에는 물리 스텝마다 80 % 확률로 격추 판정을 합니다. 두 팀은 같은 전력으로 동시에 출발합니다. 상대를 모두 없애면 이기고, 시간 제한까지 양쪽에 살아남은 기체가 있으면 무승부입니다. |
| **계층 구조** | 아래층의 **스킬 신경망**이 0.1초마다 기체를 조종합니다. 공격(다가가 사격), 추적, 회피 세 가지가 기종마다 있고, 점점 강한 상대와 싸우는 4단계 커리큘럼(L1–L4)으로 학습합니다. 위층의 **지휘관 신경망**은 기종마다 하나씩이고 같은 기종의 기체들이 함께 씁니다. 1.5초마다 기체 자신의 시점(자기, 가장 가까운 적 2대, 가장 가까운 아군 1대)을 보고 그 기체가 쓸 스킬을 고릅니다. |
| **학습** | 지휘관은 Simple Policy Optimization(SPO, [arXiv:2401.16025](https://arxiv.org/abs/2401.16025))을 다중 에이전트로 넓힌 **MA-SPO**로 학습합니다. 행동 신경망은 공유하고 평가 신경망(critic)은 팀 전체를 봅니다(중앙 학습, 분산 실행). 비교 기준은 MA-PPO와, 계층 없이 한 신경망으로 조종하는 FC-SPO입니다. |
| **평가 (Table I)** | 3대3에서 학습한 지휘관을 그대로 5대5와 10대10에 넣어, 지휘관이 공격 70 %, 추적 20 %, 회피 10 %로 스킬을 뽑는 스크립트 상대와 싸웁니다. 전투는 최대 1,000 지휘 스텝(1,500초)으로, 학습 때의 10배 길이입니다. |
| **주장** | MA-SPO는 3대3 / 5대5 / 10대10 전투의 90 / 87 / 83 %, MA-PPO는 88 / 82 / 80 %를 이기고, FC-SPO는 한 번도 이기지 못합니다. 계층 구조가 필수이고, MA-SPO가 MA-PPO보다 조금 낫다는 결론입니다. |

SPO는 PPO의 확률 비를 그대로 쓰되, 잘라내기(clip) 대신 확률 비를 1 쪽으로 당기는 이차 벌점을 이점(advantage)의 크기만큼
줍니다.

$$
L^{\mathrm{PPO}}(\theta)=\mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\,\hat{A}_t\right)\right],
\qquad
L^{\mathrm{SPO}}(\theta)=\mathbb{E}_t\left[\rho_t\hat{A}_t-\frac{|\hat{A}_t|}{2\epsilon}\left(\rho_t-1\right)^{2}\right]
$$

여기서 확률 비는 $\rho_t=\pi_\theta(a_t\mid o_t)/\pi_{\theta_{\mathrm{old}}}(a_t\mid o_t)$, 이점 추정값은 $\hat{A}_t$입니다.

## 어떻게 재현했나

<p align="center"><img src="docs/img/ko/pipeline.png" width="900" alt="재현 과정: 논문과 저자 공개 코드, 비행 역학·환경·학습기를 옮긴 우리 JAX 포트, GPU에서 학습한 스킬과 지휘관, JAX와 JSBSim 평가, 그리고 논문 너머의 시험 시점 장치와 다시 학습한 실험"></p>

저자 공개 코드는 JSBSim을 CPU에서 돌려서, 재현에 필요한 만큼 학습을 여러 번 하기에는 느립니다. 그래서 비행 역학과 환경을
JAX로 다시 구현해(`sim2sim_jax`) GPU 조각 하나에서 전투 수천 개를 동시에 돌리고(지휘관 하나: CPU 32코어 약 6일 → 약
21시간), 논문 설정으로 스킬과 지휘관을 학습했습니다.
학습한 지휘관은 모두 두 번 평가했습니다. JAX에서 크기마다 1,000판, 그리고 그대로 저자의 JSBSim 환경에서 300 / 200 / 100판입니다.
두 시뮬레이터의 결과는 표본 오차 안에서 같으므로, 어느 쪽 결과든 논문과 비교할 수 있습니다.

**결과 요약**

- JAX 비행역학은 JSBSim 1.3.0과 반올림 오차 수준으로 일치합니다. 두 시뮬레이터로 평가한 지휘관-크기 435쌍(지휘관 145개)의
  승률 차이는 평균 -0.17 pp이고, TOST ±0.39 pp로 동등합니다.
- 논문 프로토콜로 학습한 시드 28개에서 MA-SPO는 3대3 / 5대5 / 10대10 전투의 82.0 / 85.1 / 92.3 %(JAX),
  81.4 / 85.8 / 92.4 %(JSBSim)를 이깁니다. 논문은 90 / 87 / 83 %입니다.
- MA-PPO(시드 28개)는 70.4 / 71.6 / 78.8 %(JAX)로, 모든 크기와 두 시뮬레이터에서 MA-SPO보다 11~14 pp 낮습니다(순열 검정
  p < 0.0001). 논문의 차이는 2~5 pp입니다. 마지막에 학습한 시드 9~20(12쌍)만 따로 봐도 결론이 같습니다.
- PPO의 학습 설정을 고치면(설정 4가지를 시드 1개로 비교한 뒤 새 시드 8개) MA-PPO가 84.4 / 89.8 / 94.5 %(JAX),
  84.1 / 90.8 / 95.9 %(JSBSim)로 모든 크기에서 MA-SPO보다 낮지 않습니다. 논문의 "MA-SPO가 MA-PPO보다 낫다"는 두 알고리즘이
  논문의 같은 하이퍼파라미터를 쓸 때만 성립합니다(아래 12월 2~6일 점검).
- 시드 사이의 편차(JAX 3대3에서 62~94 %)가 우리가 시험한 어떤 구현 차이보다 큽니다. 논문에 없는 공개 코드의 탄약 규칙
  (기체당 기관포 10회)이 결과를 크게 바꿉니다.
- 다시 학습하지 않고 시험 때만 붙이는 방법으로 3대3을 올릴 수 있습니다. 안전 장치는 80.5 → 96.0 %(10월 지휘관 16개 평균),
  15초 앞을 시뮬레이션하는 미리 보기(multi-agent rollout planner)는 JAX 81.5 → 98.2 %, JSBSim 80.3 → 98.4 %입니다
  (16개 모두 상승).
- 학습법을 바꾼 네 가지(다양한 상대, 지휘관 관측 보강, 목표 선택, 평가와 같은 길이의 전투)에서는 확실한 개선이
  없었습니다.

가장 자세한 설명은 해설 문서 `reports/MA-SPO_재현연구_해설_20261206.pdf`(82쪽)입니다. 웹판은
`report_v4/explainer/out/index.html`, 흰 배경판은 `report_v4/explainer/out_white/index.html`입니다.

## 핵심 결과 (2026-12-01, 12월 2~6일 점검 추가)

### Table I

Table I 프로토콜: aggressive 상대(공격 70 / 추적 20 / 회피 10 %), 지휘관 1000스텝, 승률(%)입니다. 괄호는 시드 범위입니다.

| | 3대3 | 5대5 | 10대10 |
|-|-|-|-|
| 논문 MA-SPO | 90 | 87 | 83 |
| 재현 MA-SPO, JAX 평가 (시드 28개) | 82.0 (62-94) | 85.1 (69-96) | 92.3 (80-99) |
| 재현 MA-SPO, JSBSim 평가 (시드 28개) | 81.4 (59-95) | 85.8 (69-98) | 92.4 (82-99) |
| 논문 MA-PPO | 88 | 82 | 80 |
| 재현 MA-PPO, JAX 평가 (시드 28개) | 70.4 (50-93) | 71.6 (47-96) | 78.8 (49-98) |
| 재현 MA-PPO, JSBSim 평가 (시드 28개) | 70.2 (55-91) | 71.7 (39-94) | 79.1 (46-99) |
| 재현 MA-PPO, PPO 설정 조정, JAX (시드 8개) | 84.4 (79-87) | 89.8 (87-91) | 94.5 (91-96) |
| 재현 MA-PPO, PPO 설정 조정, JSBSim (시드 8개) | 84.1 (81-88) | 90.8 (86-96) | 95.9 (91-99) |

<p align="center"><img src="docs/img/ko/table1.png" width="900" alt="MA-SPO 28개와 MA-PPO 28개 지휘관의 Table I 승률을 JAX와 JSBSim에서 논문 값과 비교"></p>

점 하나가 지휘관 하나입니다(동그라미: 공개 코드식 업데이트, 세모: RLlib식 업데이트). 검은 막대는 평균과 95 % 신뢰구간,
빈 마름모는 논문 값입니다. 알고리즘마다 시드 28개는 공개 코드식 업데이트 8개와 RLlib식 업데이트 20개입니다(시드 9~20은
11월 23일~12월 1일에 추가). JAX는 크기마다 1,000판, JSBSim은 300 / 200 / 100판입니다.

표에서 읽을 수 있는 것:

- **계층 구조.** FC-SPO(평면 구조)는 0~5 %로, 논문의 "계층 구조 필수" 결론이 재현됩니다.
- **MA-SPO 대 MA-PPO.** MA-SPO가 모든 크기와 두 시뮬레이터에서 11~14 pp 높고(순열 검정 p < 0.0001), 논문의 차이(2~5 pp)보다
  큽니다. 마지막에 추가한 시드 12쌍만 봐도 +9~+15 pp입니다(부호 뒤집기 검정 p = 0.007~0.04). 다만 이 차이는 학습 설정에서 나옵니다. PPO 설정을 고친 MA-PPO(새 시드 8개)는 모든 크기에서 MA-SPO보다
  낮지 않습니다(+2~+5 pp, 여섯 비교를 Holm 보정하면 유의하지 않음). MA-SPO는 따로 튜닝하지 않았습니다.
- **논문과 비교.** 3대3과 5대5는 논문보다 조금 낮고 10대10은 높습니다. 논문의 세 값은 각각 우리 시드 범위 안에 있지만, 세 값을
  한꺼번에 재현하는 시드는 없습니다.
- **구현 방식.** 공개 코드식 8개와 RLlib식 20개를 비교하면 RLlib식이 3대3에서 높습니다(JAX +6.4 pp, 순열 검정
  p = 0.023; JSBSim +6.9 pp, p = 0.031). 5대5와 10대10에서는 차이가 작습니다(p ≥ 0.08). 6개 비교를 함께 보정하면 유의한 것은
  없습니다.
- **탄약 규칙.** 공개 코드에는 있지만 논문에는 없는 기관포 10회 제한의 영향이 큽니다. 같은 지휘관을 탄약 무제한으로
  평가하면 3대3에서 MA-SPO 28개가 모두 더 잘 싸웁니다(89.7 / 92.3 / 96.2 %, 연사 10회일 때 82.0 / 85.1 / 92.3 %, JAX; 5대5·10대10에서는 95% 안팎인 1~2개만
  1.4 pp 이내로 떨어짐). 튜닝한 MA-PPO 8개는 모든 크기에서 오릅니다. 반면 기존 설정 MA-PPO는 28개 중 15개의 3대3 승률이 떨어지고 4개는 50 % 아래로 무너집니다.
  기존 설정 MA-PPO의 상당수가 탄약 규칙 덕분에 이겼다는 뜻입니다.
- **추락.** 잃은 우리 기체의 62 %는 격추가 아니라 스스로 추락했습니다(MA-SPO, JSBSim 3대3, 8,400판). 진단한 지휘관
  5개에서는 그 추락의 약 4분의 3이 고도 한계(2.5 km / 10 km) 이탈입니다.
- **명세 게이밍 사례(D1b).** 탄약이 바닥난 뒤에도 버티다가 상대의 자기 추락으로 이기는 지휘관입니다. 승률 숫자만으로는
  드러나지 않는 실패 모드입니다(해설 문서 15절).

### 두 시뮬레이터는 같은 결과를 낸다

<p align="center"><img src="docs/img/ko/sim2sim.png" width="520" alt="표의 지휘관 56개를 세 크기에서 JAX 승률과 JSBSim 승률로 비교"></p>

비행역학은 JSBSim과 반올림 오차 수준(~1e-9 ft)으로 일치하고, lock-step 72개 에피소드의 종료 시점과 결과도 모두 같습니다.
표의 지휘관 56개에서 JSBSim 승률과 JAX 승률의 차이는 평균 +0.1 pp(지휘관-크기 168쌍의 표준편차 2.7 pp)로, JSBSim 100~300판의
표본 오차 수준입니다. 두 시뮬레이터에서 모두 평가한 지휘관 145개(435쌍) 전체로는 평균 -0.17 pp이고, TOST ±0.39 pp로
동등합니다(10월 126쌍: -0.56 pp, ±1.05 pp; `evidence_sim2sim_20261020.pdf`).

### 다시 학습하지 않고 3대3 올리기

<p align="center"><img src="docs/img/ko/planner.png" width="900" alt="지휘관 16개 각각의 미리 보기 없음과 미리 보기 승률을 JAX와 JSBSim에서 비교"></p>

10월에 학습한 지휘관 16개(업데이트 방식마다 시드 1~8)에 시험 때만 붙입니다. 안전 장치(방패, 안전 공격 기술, 비행 단계 경계 장치)를 모두 켜면 구성원 평균이 80.5에서
96.0 %가 됩니다. 15초 앞을 시뮬레이션해 결정의 약 4 %를 고치는 미리 보기(h10k8z1)는 JAX 81.5 → 98.2 %, JSBSim 80.3 → 98.4 %입니다.
16개 모두 올랐고(부호 검정 p = 3×10⁻⁵), 격추로 이깁니다(JSBSim 전투당 격추 0.99 → 1.90, 우리 추락 0.76 → 0.06). JSBSim에서는
결정마다 모든 기체의 JSBSim 상태를 JAX로 복사해 미리 보기를 계산합니다. 학습법의 개선이 아니라 시뮬레이터를 모델로 쓰는 시험
시점 계획이고, 모든 기체의 상태를 봅니다. 자세한 내용은 `reports/승률향상_방법_검증_20261120.md`. 지휘관 5개에서 미리 보기의
모델을 일부러 틀리게 해도(명중 확률 0.5, 상대 스킬 라이브러리 오가정) 탄약 무제한에서도 이득이 유지됩니다: 98.2, 93.8, 96.6 %(미리 보기 없음 79.6 %).

### 12월 2~6일에 더한 점검

남은 허점 다섯 가지를 새 실험으로 메웠습니다(수치: `report_v4/gapfill.json`, 요약: `report_v4/gapfill_framing.md`).

- **PPO 설정 조정** (위): MA-SPO의 우위는 PPO의 학습 설정에서 나옵니다.
- **탄약 무제한 평가를 기준 지휘관 56개와 튜닝 MA-PPO 8개 전부로** (위).
- **교차 대전에 MA-PPO 5개**: 기존 설정 MA-PPO와의 맞대결 50쌍 중 47쌍에서 MA-SPO가 앞섭니다(순열 검정
  p = 0.0013). 튜닝한 MA-PPO는 넣지 않았습니다.
- **다른 스킬 라이브러리**: 저자 코드로 CPU에서 학습한 스킬로 학습한 지휘관(6개)은 JAX 스킬 지휘관(8개)과 유의한 차이가
  없고(-5.4 ~ -1.6 pp), 두 라이브러리 모두 편대가 클수록 승률이 오릅니다.
- **미리 보기 견고성, 지휘관 5개** (위).

### 연구 확장 (11월 9~22일, 다시 학습)

다양한 상대(B1, 시드 3개), 지휘관 관측 보강(B2, 5개), 목표 선택(B4, 5개), 평가와 같은 길이의 긴 전투 학습(8개) 가운데 확실한
개선은 없었습니다. 긴 전투 학습은 같은 출발점에서 150초 설정으로 더 학습한 대조군보다 3대3이 +7.1 pp 높지만(8개 중 7개,
p = 0.023), 출발점보다는 +4.4 pp(5/8, p = 0.11)입니다. 그나마 덜 추락해서 이기고 격추는 줄었습니다.

**규모.** 가중치가 들어 있는 지휘관 135개, 결과 파일 4,456개입니다.

## 저자 코드에 대해

저자 공개 코드([IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat))에는 라이선스 파일이 없어서
이 저장소에 다시 싣지 않았습니다. `hhmarl_patch/`에는 upstream commit `b300fab`에 대한 우리 변경분(논문 설정, 재현
파이프라인 `repro/`, 환경 수정)을 담은 패치와, 그 commit을 받아 패치를 적용하는 `setup_hhmarl.sh`가 있습니다. upstream
README에 따르면 논문 결과는 이전 Ray RLlib 판에서 나왔고, 공개 코드는 MAPPO·MASPO·MARS를 새로 구현한 것입니다.

## 구조

| 경로 | 내용 |
|-|-|
| `reports/MA-SPO_재현연구_해설_20261206.pdf` | **가장 자세한 설명**(82쪽): 무엇을 왜 했는지, 수식, 조건(탄약, 시작·종료, 전력), 모든 결과와 그 이유, 논문과의 차이, 약어 |
| `reports/승률향상_방법_검증_20261120.md` | 3대3 승률 향상 방법(장치, 앙상블, 미리 보기)과 연구 확장의 검증(11월 23일 갱신) |
| `reports/`의 나머지 | 3대3 방법 정리(11월 1일), 중간 검증 보고서(11월 14일, 16일), 기준선 인용 논문 분석(10월 30일) |
| `docs/img/` | 이 README의 그림(`en/`, `ko/`) |
| `evidence_sim2sim_20261020.pdf` | JAX 시뮬레이터가 JSBSim과 같다는 증거 |
| `AUDIT_paper_v4_20261022_ko.md`, `OVERFIT_check_20261022_ko.md`, `REPORT_v4_winrate_ko.md` | 논문 대비 점검(N1-N13), 과적합·탄약 의존성 점검, v4 승률 보고서 |
| `README_repro.md` | HHMARL(JSBSim) 쪽 재현 설명서 |
| `report_v4/` | 그림·표·요약 생성 스크립트와 JSON(`final_figures.py`, `seed_compare.py`, `plan_summary.py`, `ext_summary.py`, `winrate_doc.py` 등), 결과 대시보드(`dashboard/`, `seed_dashboard/`, 영상 제외), 해설 웹판(`explainer/out/`, `explainer/out_white/`) |
| `sim2sim_jax/s2s/` | JAX 시뮬레이터와 학습기: `fdm.py`(JSBSim 비행역학), `env.py`(스킬 환경), `hier_env.py`(지휘관 환경), `train.py`(스킬 SPO/PPO), `train_hier.py`(공개 코드식 MA-SPO/PPO/MARS), `train_hier_rl.py`(RLlib식) |
| `sim2sim_jax/tests/` | 정합성 검사, JAX/JSBSim 평가(`eval_hier_jax.py`, `eval_hier_jsbsim.py`), 미리 보기(`plan_hier_jax.py`, `plan_hier_jsbsim.py`), 추락 진단, 실행 스크립트(`run_v4.sh`, `after_skills.sh`, `job_*.sh`), 공유 GPU 관리(`gpu_guard.sh`, `slot_free.py`) |
| `sim2sim_jax/results_*/` | 모든 평가 결과(JSON). 미리 보기는 `results_v4/plan/`(JAX)와 `results_v4/plan_jsbsim/`(JSBSim) |
| `sim2sim_jax/runs_v4/` | v4 스킬 24개(3 스킬 × L1-L4 × F-16/A-4)의 actor 가중치 |
| `sim2sim_jax/runs_hier_v4/`, `runs_hier_v4x/` | 보고서에 나오는 지휘관들의 actor 가중치(`commander_f16.npz`, `commander_A4.npz`), 설정, 학습 로그. 기준 지휘관(`base_*_30M`), 안전 기술·방패 학습(`safe_maspo_*`, `shield_rllib_*`), 연구 확장(`ext_*`) |
| `sim2sim_jax/runs_v4lf/`, `runs_v4lf2/`, `runs_v4_ppoL1/` | 추락 완화 미세조정 시도, 안전 스킬, PPO 스킬 학습 곡선. `runs_v4safe_attack/`과 `runs_v4lf2_lib/`는 이 스킬들을 묶은 링크 폴더 |
| `hhmarl_patch/` | 저자 코드에 대한 우리 변경분(commit `b300fab` 기준 패치)과 `setup_hhmarl.sh` |

가중치는 평가에 필요한 actor만 넣었습니다. 옵티마이저 상태와 critic이 없으므로 학습을 이어서 할 수는 없습니다.
다음은 포함하지 않았습니다.

- 논문 PDF: arXiv 링크를 쓰세요.
- 저자의 HHMARL 코드: `hhmarl_patch/setup_hhmarl.sh`로 받으세요.
- JSBSim C++ 소스(`sim2sim_jax/ref`): 코드를 대조할 때만 필요하고, 실행에는 pip `jsbsim==1.3.0` 패키지면 충분합니다.
- 가상환경, HHMARL CPU 체크포인트, 중간 단계 체크포인트와 로그.
- 시드 대시보드의 전투 영상(약 128 MB): `report_v4/seed_replays/`의 스크립트로 다시 만들 수 있습니다.
- 우리 원고, 학위논문 초안, 내부 노트.

## 설치와 실행

```bash
# JAX 쪽 (Python 3.12, CUDA 12 GPU; CPU만 있어도 평가는 됩니다)
cd sim2sim_jax
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 포함된 지휘관을 Table I 프로토콜로 평가 (JAX, 1000 에피소드)
.venv/bin/python tests/eval_hier_jax.py --jax_run runs_hier_v4x/base_maspo_s2_30M --skills runs_v4 --n 3 \
    --episodes 1000 --out /tmp/table1_s2_3v3.json
#   탄약 무제한: --num_missiles 1000,  스크립트 지휘관(항상 공격): --rule attack

# 미리 보기(시험 시점 계획, 15초 앞): 위 평가와 같은 전투로 짝지어 비교
.venv/bin/python tests/plan_hier_jax.py --jax_run runs_hier_v4x/base_maspo_rllib_s3_30M --skills runs_v4 --n 3 \
    --episodes 100 --plan_h 10 --plan_k 8 --plan_z 1 --out /tmp/plan_s3_3v3.json

# 처음부터 학습: 스킬 커리큘럼 → 지휘관 → 평가
tests/run_v4.sh                     # v4 스킬 24개 (GPU 슬롯 지정은 스크립트 상단)
.venv/bin/python -m s2s.train_hier --skills runs_v4 --algo spo --total_steps 30000000 --num_envs 40 \
    --rollout 75 --seed 2 --out runs_hier_v4x/my_maspo                       # 공개 코드식 MA-SPO
#   RLlib식은 s2s.train_hier_rl (같은 옵션). 단계별 평가까지 묶은 실행: tests/job_commander_v4x.sh, job_commander_v4rl.sh

# JSBSim 쪽: 저자 코드(b300fab)를 받아 우리 패치를 적용하고 HHMARL(CPU)을 설치
cd .. && bash hhmarl_patch/setup_hhmarl.sh
cd HHMARL_AirCombat && PYTHON=python3.12 bash repro/setup_server.sh   # 자세한 내용: repro/README_repro.md
#   그다음: sim2sim_jax/tests/eval_hier_jsbsim.py, tests/job_jsbsim_verify.sh (JSBSim Table I),
#           tests/job_plan_jsbsim.sh <hh run dir> [battles] (JSBSim 미리 보기)
```

실행 스크립트는 공유 서버의 MIG 슬라이스와 CPU 코어 배치(`taskset`)를 전제로 작성돼 있습니다. 다른 환경에서는 각
스크립트 상단의 슬롯과 코어 설정을 바꿔야 합니다. 같은 seed로 평가하면 CPU에서는 (코어 수가 같을 때) 결과가 비트 단위로 같습니다.
GPU에서는 부동소수점 합산 순서 때문에 승률이 최대 0.8 pp 정도 달라질 수 있습니다.

## 인용

원 논문: Selmonaj, Del Rio, Schneider, Antonucci, *Coordinated Strategies in Realistic Air Combat by Hierarchical
Multi-Agent Reinforcement Learning*, IEEE ICA 2025, [arXiv:2510.11474](https://arxiv.org/abs/2510.11474).
저자 공개 코드: [IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat).

## 라이선스

이 저장소의 라이선스는 아직 정하지 않았습니다(기본적으로 모든 권리 보유). 저자의 HHMARL 코드는 여기에 다시 싣지 않았습니다.
