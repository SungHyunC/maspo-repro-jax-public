# MA-SPO 계층형 공중전 재현: JAX 학습 + JSBSim 검증

[English](README.md) | **한국어**

Selmonaj et al., *Coordinated Strategies in Realistic Air Combat by Hierarchical Multi-Agent Reinforcement
Learning* (IEEE ICA 2025, [arXiv:2510.11474](https://arxiv.org/abs/2510.11474))의 재현 프로젝트입니다.
저자 공개 코드(HHMARL, JSBSim/CPU)의 환경을 JAX로 옮긴 시뮬레이터(`sim2sim_jax`)로 GPU에서 학습하고, 학습된 정책을 원래
JSBSim 환경에서 그대로 다시 평가해 결과를 검증했습니다.

**요약**

- JAX 비행역학은 JSBSim 1.3.0과 반올림 오차 수준으로 일치합니다. 두 시뮬레이터로 평가한 지휘관 126쌍의 승률 차이는 평균
  -0.56 pp이고, TOST ±1.05 pp로 동등합니다.
- 논문 프로토콜로 학습한 시드 16개에서 MA-SPO는 3v3 / 5v5 / 10v10 전투의 81.7 / 84.4 / 92.3 %(JAX),
  80.2 / 85.7 / 92.4 %(JSBSim)를 이깁니다. 논문은 90 / 87 / 83 %입니다.
- MA-PPO(시드 16개)는 68.5 / 71.1 / 79.2 %(JAX)로, 모든 크기와 두 시뮬레이터에서 MA-SPO보다 12~15 pp 낮습니다(순열 검정
  p ≤ 0.0022). 논문의 차이는 2~5 pp입니다.
- 시드 사이의 편차(JAX 3v3에서 62~94 %)가 우리가 시험한 어떤 구현 차이보다 큽니다. 논문에 없는 공개 코드의 탄약 규칙
  (기체당 기관포 10회)이 결과를 크게 바꿉니다.
- 다시 학습하지 않고 시험 때만 붙이는 방법으로 3v3을 올릴 수 있습니다. 안전 장치는 80.5 → 96.0 %(지휘관 16개 평균),
  15초 앞을 시뮬레이션하는 미리 보기(multi-agent rollout planner)는 JAX 81.5 → 98.2 %, JSBSim 80.3 → 98.4 %입니다
  (16개 모두 상승).
- 학습법을 바꾼 네 가지(다양한 상대, 지휘관 관측 보강, 목표 선택, 평가와 같은 길이의 전투)에서는 확실한 개선이
  없었습니다.

가장 자세한 설명은 해설 문서 `reports/MA-SPO_재현연구_해설_20261124.pdf`(78쪽)입니다. 웹판은
`report_v4/explainer/out/index.html`, 흰 배경판은 `report_v4/explainer/out_white/index.html`입니다.

## 핵심 결과 (2026-11-25 기준)

Table I 프로토콜: aggressive 상대(공격 70 / 교전 20 / 방어 10 %), 지휘관 1000스텝, 승률(%)입니다. 괄호는 시드 범위입니다.

| | 3v3 | 5v5 | 10v10 |
|-|-|-|-|
| 논문 MA-SPO | 90 | 87 | 83 |
| 재현 MA-SPO, JAX 평가 (16 seeds) | 81.7 (62-94) | 84.4 (69-96) | 92.3 (80-99) |
| 재현 MA-SPO, JSBSim 평가 (16 seeds) | 80.2 (59-95) | 85.7 (69-98) | 92.4 (82-99) |
| 논문 MA-PPO | 88 | 82 | 80 |
| 재현 MA-PPO, JAX 평가 (16 seeds) | 68.5 (50-82) | 71.1 (47-87) | 79.2 (49-95) |
| 재현 MA-PPO, JSBSim 평가 (16 seeds) | 68.6 (55-83) | 71.1 (39-88) | 80.5 (52-95) |

16 seeds는 공개 코드식 업데이트 8개와 RLlib식 업데이트 8개입니다. JAX는 크기마다 1,000판, JSBSim은 300 / 200 / 100판입니다.
RLlib식 시드 9~20(MA-SPO와 MA-PPO 각 12개)을 더 학습하고 있습니다. 이번 내보내기 시점에 끝난 것(MA-SPO 시드 9~13, MA-PPO 시드 9~12)의 결과
파일과 가중치는 이 저장소에 들어 있고, 위 표에는 아직 넣지 않았습니다.

- **sim2sim.** 비행역학은 JSBSim과 반올림 오차 수준(~1e-9 ft)으로 일치합니다. lock-step 72개 에피소드의 종료 시점과
  결과도 모두 같습니다. 지휘관 126쌍의 승률 차이는 평균 -0.56 pp이고, TOST ±1.05 pp로 동등합니다
  (`evidence_sim2sim_20261020.pdf`).
- **구현 방식.** 공개 코드식과 RLlib식 업데이트를 시드 8개씩 비교하면 RLlib식이 3v3에서 높습니다(JAX +8.7 pp, 순열 검정
  p = 0.03; JSBSim +7.4 pp, p = 0.11). 5v5와 10v10에서는 차이가 작습니다(p ≥ 0.17). 6개 비교를 함께 보정하면 유의한 것은
  없습니다.
- **탄약 규칙.** 공개 코드에는 있지만 논문에는 없는 기관포 10회 제한의 영향이 큽니다. 같은 지휘관을 탄약 무제한으로
  평가하면 약 91 / 93 / 98 %입니다(10월 27일, 시드 10개 기준).
- **추락.** 패배의 약 2/3는 고도 한계(2.5 km / 10 km) 이탈로 인한 자기 추락입니다.
- **기준선.** MA-PPO(16 seeds)는 위 표와 같습니다. MA-SPO가 모든 크기와 두 시뮬레이터에서 12~15 pp 높고(순열 검정
  p ≤ 0.0022), 논문의 차이(2~5 pp)보다 큽니다. MA-PPO는 탄약 무제한에서 일부 시드가 무너집니다(공개 코드식 시드 5·6의
  3v3: 12·22 %). FC-SPO(평면 구조)는 0~5 %로, 논문의 "계층 구조 필수" 결론이 재현됩니다.
- **명세 게이밍 사례(D1b).** 탄약이 바닥난 뒤에도 버티다가 상대의 자기 추락으로 이기는 지휘관입니다. 승률 숫자만으로는
  드러나지 않는 실패 모드입니다(해설 문서 15절).
- **3v3 승률 향상(시험 때만, 다시 학습하지 않음).** 학습된 지휘관 16개에 시험 때만 붙입니다. 안전 장치(방패, 안전 공격 기술,
  비행 단계 경계 장치)를 모두 켜면 구성원 평균이 80.5에서 96.0 %가 됩니다. 15초 앞을 시뮬레이션해 결정의 약 4 %를 고치는
  미리 보기(h10k8z1)는 JAX 81.5 → 98.2 %, JSBSim 80.3 → 98.4 %입니다. 16개 모두 올랐고(부호 검정 p = 3×10⁻⁵), 격추로
  이깁니다(JSBSim 전투당 격추 0.99 → 1.90, 우리 추락 0.76 → 0.06). 학습법의 개선이 아니라 시뮬레이터를 모델로 쓰는 시험
  시점 계획이고, 모든 기체의 상태를 봅니다. 자세한 내용은 `reports/승률향상_방법_검증_20261120.md`.
- **연구 확장(11월 9~22일, 다시 학습).** 다양한 상대(B1, 시드 3개), 지휘관 관측 보강(B2, 5개), 목표 선택(B4, 5개),
  평가와 같은 길이의 긴 전투 학습(8개) 가운데 확실한 개선은 없었습니다. 긴 전투 학습은 같은 출발점에서 150초 설정으로
  더 학습한 대조군보다 3v3이 +7.1 pp 높지만(8개 중 7개, p = 0.023), 출발점보다는 +4.4 pp(5/8, p = 0.11)입니다. 그나마
  덜 추락해서 이기고 격추는 줄었습니다.
- **규모.** 가중치가 들어 있는 지휘관 120개, 결과 파일 4,070개입니다.

## 저자 코드에 대해

저자 공개 코드([IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat))에는 라이선스 파일이 없어서
이 저장소에 다시 싣지 않았습니다. `hhmarl_patch/`에는 upstream commit `b300fab`에 대한 우리 변경분(논문 설정, 재현
파이프라인 `repro/`, 환경 수정)을 담은 패치와, 그 commit을 받아 패치를 적용하는 `setup_hhmarl.sh`가 있습니다. upstream
README에 따르면 논문 결과는 이전 Ray RLlib 판에서 나왔고, 공개 코드는 MAPPO·MASPO·MARS를 새로 구현한 것입니다.

## 구조

| 경로 | 내용 |
|-|-|
| `reports/MA-SPO_재현연구_해설_20261124.pdf` | **가장 자세한 설명**(78쪽): 무엇을 왜 했는지, 수식, 조건(탄약, 시작·종료, 전력), 모든 결과와 그 이유, 논문과의 차이, 약어 |
| `reports/승률향상_방법_검증_20261120.md` | 3v3 승률 향상 방법(장치, 앙상블, 미리 보기)과 연구 확장의 검증(11월 23일 갱신) |
| `reports/`의 나머지 | 3v3 방법 정리(11월 1일), 중간 검증 보고서(11월 14일, 16일), 기준선 인용 논문 분석(10월 30일) |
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
