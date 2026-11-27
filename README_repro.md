# MA-SPO 계층형 공중전 논문 재현 패키지

- 논문: *Coordinated Strategies in Realistic Air Combat by Hierarchical Multi-Agent Reinforcement Learning*
  (Selmonaj, Del Rio, Schneider, Antonucci, IEEE ICA 2025, [arXiv:2510.11474](https://arxiv.org/abs/2510.11474))
- 공식 코드: [IDSIA-papers/HHMARL_AirCombat](https://github.com/IDSIA-papers/HHMARL_AirCombat) (commit `b300fab`, 2026-06-23)
- 이 폴더(`repro/`)와 코드 수정분은 공식 코드 위에서 논문의 실험(Fig. 4, Sec. V-B 1대1, Fig. 5, Table I)을
  처음부터 끝까지 한 번에 돌리고, 논문 수치와 나란히 비교하는 보고서를 만들기 위한 것입니다.

---

## 1. 서버에서 실행하기 (A100 / Linux)

```bash
tar xzf HHMARL_MASPO_repro.tar.gz && cd HHMARL_AirCombat

# 1) 환경 설치 (Python 3.10-3.13, 기본 CUDA 12.8 휠 / 드라이버가 오래되면 cu126)
PYTHON=python3.12 bash repro/setup_server.sh
#   TORCH_INDEX=https://download.pytorch.org/whl/cu126 PYTHON=python3.12 bash repro/setup_server.sh

# 2) 확인: SPO 손실식 단위 테스트 + 파이프라인 전체 스모크 테스트(수 분, 결과는 runs_smoke/ 등 별도 폴더)
./venv/bin/python repro/test_spo_loss.py
./venv/bin/python repro/pipeline.py --profile smoke

# 3) 작업 그래프 확인 후 본 실행 (tmux/screen 안에서)
./venv/bin/python repro/pipeline.py --dry_run
./venv/bin/python repro/pipeline.py 2>&1 | tee -a repro/pipeline.out
```

- **중단/재시작**: 같은 명령을 다시 실행하면 끝난 작업은 건너뛰고, 학습 중이던 작업은 자기 체크포인트에서 이어서 학습합니다.
  실패한 작업은 `--retry_failed`를 붙여 다시 실행합니다.
- **진행 상황**: `repro/state/pipeline_status.json`, 작업별 로그는 `repro/logs/<작업이름>.log`,
  학습 곡선은 `./venv/bin/tensorboard --logdir runs --bind_all`.
- **결과**: `repro/results/REPORT.md` (논문 수치 → 재현 수치 비교표), `fig4_*.png`, `fig5_*.png`,
  `table1_*.json`, `duel_*.json`, `curves.csv`. 도중에도 `./venv/bin/python repro/report.py`로 갱신할 수 있습니다.
- **결과 가져오기**: `bash repro/pack_results.sh`를 실행하면 보고서·평가·로그·TensorBoard 파일·최종 체크포인트를
  `results_<호스트>_<날짜>.tar.gz` 하나로 묶습니다(체크포인트 빼려면 `NO_CKPT=1`). 이 파일을 구글 드라이브 등으로 옮기면 됩니다.
- **GPU**: 학습 프로세스(learner)만 GPU를 쓰고, 여러 GPU가 보이면 작업마다 번갈아 배정합니다(`--gpus 0,1`).
  병목은 CPU(JSBSim 시뮬레이터 워커)입니다. `--cpus`(기본: 전체 논리 코어)와 `--envs`(작업당 워커 수, 기본 20)로 조절합니다.
- **공용 서버**라면 `--low_priority`(nice 10)를 붙이세요.
- **메모리**: 시뮬레이터 워커 1개가 torch를 import해서 약 0.5~1 GB를 씁니다. 기본 설정(작업당 워커 20개)으로 작업 3개를
  동시에 돌리면 수십 GB가 필요합니다. RAM이 작으면 `--cpus`나 `--envs`를 줄이세요.
- `python3 -m venv`가 없다는 오류(Ubuntu의 `python3-venv` 미설치)가 나면 conda로 파이썬을 준비하세요:
  `conda create -n hhmarl python=3.12 -y && conda activate hhmarl && PYTHON=python bash repro/setup_server.sh`

### 규모 줄이기 옵션

| 목적 | 옵션 |
|-|-|
| 논문 설정만 돌리기 | `--variants paper` |
| 공식 코드 설정만 돌리기 (F16만, 가장 저렴) | `--variants official` |
| Fig. 4(SPO vs PPO 비교) 생략 | `--parts lowlevel,hier,fc,eval,report` |
| Fig. 4 시드 늘리기 | `--fig4_seeds 1,2,3` |
| 레벨당 학습량 축소 (논문/코드: 30M) | `--steps_per_level 10000000` |
| 평가 에피소드 수 (논문: 1000) | `--eval_episodes 300` |

---

## 2. 파이프라인 구성 (`repro/pipeline.py`)

| 단계 | 작업 | 논문 대응 |
|-|-|-|
| 저수준 커리큘럼 (SPO) | `cannon`(공격) L1→L4, `track`(추적/engage) L1→L4, `escape`(회피/defend) L1→L2, 기종별(F16, A4) | Sec. IV-B, IV-D |
| L4·escape L2 상대 | F16 L3 정책들의 혼합 전략 (코드 그대로) | "league-play" |
| Fig. 4 | 각 스킬 L1에서 SPO vs PPO (SPO seed 1 = 커리큘럼 L1 런) | Fig. 4 |
| 1대1 결투 | 공격 L4 vs 공격 L3, 1000판 | Sec. V-B (F16 64/15, A4 56/19) |
| 지휘관 학습 | MA-SPO, MA-PPO (3대3, 혼합전략 상대 40/40/20) | Fig. 5 |
| 평면 베이스라인 | FC-SPO: 계층 없이 저수준 조종을 직접 학습 (같은 상대·보상) | Fig. 5, Table I |
| 평가 | 3v3/5v5/10v10, 공격적 상대 70/20/10, 호라이즌 10배, 1000판 | Table I |

지휘관 단계는 두 가지 변형(`--variants`, 기본 둘 다)으로 돌립니다.

| 변형 | 설정 파일 | 내용 |
|-|-|-|
| `official` | `hier.yaml`, `flat.yaml` | 공개 코드 그대로: F16만, 지휘관 1개 공유, 코드의 보상 |
| `paper` | `hier_hetero_paper.yaml`, `flat_hetero_paper.yaml` | 논문 설정: 팀당 F16·A4 혼성(F16/A4/F16), **기종별 지휘관**(π_h^f, π_h^a), 식 (11) 보상(r_e=−5, r_k∈[1,5]), 전체 상태 critic |
| `paper_f16` (선택) | `hier_paper.yaml`, `flat_paper.yaml` | 논문 보상·critic이지만 F16만 (기종 혼성 효과 분리용) |

---

## 3. 논문과 공식 코드의 차이 (코드 감사 결과)

공식 README도 "논문 결과는 Ray RLlib 기반이었고 현재 코드는 자체 구현이라 결과가 다를 수 있다"고 밝히고 있습니다.
코드를 직접 대조해 확인한 차이는 다음과 같습니다.

| 항목 | 논문 | 공식 코드 (현재) | 이 패키지 |
|-|-|-|-|
| SPO 손실 | 식 (12) | **동일** (`learner.py:_policy_loss`) | 단위 테스트로 확인 (`repro/test_spo_loss.py`) |
| 프레임워크 | Ray RLlib | 자체 PyTorch MAPPO/MASPO | 코드 그대로 |
| 학습률 | 1e-4 → 1e-5 (15M 선형) | 3e-4 고정 | 코드 그대로 |
| γ / GAE | 0.995 | 0.99, λ=0.92 | 코드 그대로 |
| ε | 0.25 | 0.25 | 동일 |
| 가치 손실 | κv=0.9, MSE | 1.0, Huber(δ=10)+value clipping+ValueNorm | 코드 그대로 |
| 엔트로피 | 0.05→0 (3M) | 0.07→0 (2M), L3 이상·지휘관은 0 | 코드 그대로 |
| 배치 / 미니배치 | 6000/256 (πc), 3000/256 (πh) | 10000/5000, 5000/1000, 10 epoch | 코드 그대로 |
| 네트워크 | 200-200 tanh + attention(200) + norm | 128-128 ReLU + LayerNorm (attention 끔) | 코드 그대로 |
| 물리 주기 | JSBSim 100 Hz | 75 Hz, 1 스텝 = 10 물리 스텝 | 코드 그대로 |
| WEZ | 3.5 km, 8°, 80% | 3.5 km, 반각 10°, 80% | 코드 그대로 |
| 저수준 보상 | 식 (2)–(10) | 다른 형태의 shaping 보상 | 코드 그대로 (**Fig. 4 절대값은 비교 불가**) |
| 커리큘럼 | 모든 스킬 L1–L4 | cannon/track L1–L4, escape L1–L2 | 코드 그대로 |
| 기종 | F16+A4 혼성, 기종별 지휘관 | 기본 설정 F16만, 지휘관 1개 | `paper` 변형에서 구현 |
| 지휘관 보상 | r_e(−5) + r_k∈[1,5] | r_k∈[5,10]만. **r_e는 살아 있는 에이전트에만 보상을 계산하는 구조라 실제로 한 번도 적용되지 않음** | `paper` 변형에서 식 (11)대로 |
| 킬 보상의 자세각 | 격추된 적 기준 | 항상 `opponents[0]`(첫 번째 적) 기준. 1대1에서만 맞고 3대3 이상에서는 사실상 무작위 | `paper` 변형: 실제 명중 대상 기준 |
| critic 입력 | 전체 상태 | 첫 번째 아군(B1)의 관측 (B1이 죽으면 0 벡터) | `paper` 변형: 아군 전체 관측 연결 |
| 옵션 지속 | 최대 15 저수준 스텝 | 10 스텝 고정 | 코드 그대로 |
| 지휘관 학습량 | Fig. 5: ~30M 샘플 | 3M 고수준 스텝 | 코드 그대로 (`--hier_steps`로 변경) |
| FC-SPO | 있음 | **없음** | 새로 구현 (`AircraftEnvFlat`, `FlatTask`) |
| SAC (Fig. 4) | 있음 | 없음 | 미구현 |

즉 공개 코드로는 **논문의 수치를 그대로 재현하는 것이 원리적으로 보장되지 않습니다.**
이 패키지의 목표는 (1) 공개 코드가 논문의 주장(MA-SPO ≥ MA-PPO ≫ FC-SPO, 3v3~10v10 승률 80~90%)을 재현하는지,
(2) 논문 설정에 더 가깝게 맞췄을 때(`paper` 변형) 수치가 어떻게 되는지를 같은 조건에서 측정하는 것입니다.

---

## 4. 공식 코드에 가한 수정 (`git diff`로 전부 확인 가능)

기본값에서는 원본과 같은 동작을 하도록 만들었습니다.

1. **성능** `env/utils.py`: `LLA2NEU`, `get_AO_TA_R`를 같은 수식의 `math` 스칼라 구현으로 교체했습니다.
   원본과의 최대 차이는 위치 2e-9 m, 각도 1e-14 rad이고, 호출당 약 8배 빠릅니다(`repro/test_fast_geometry.py`).
   환경 전체 처리량은 약 15~30% 늘었습니다.
2. **안정성** `algorithm/utils.py`: 워커를 항상 `spawn`으로 띄웁니다(Linux 기본 fork는 CUDA/OpenMP 초기화 뒤에 위험).
   체크포인트는 원자적으로 저장하고, 네트워크 구조·기종 메타데이터를 함께 넣습니다.
3. **정확성** `train.py`: 학습이 끝날 때 최종 체크포인트를 저장합니다. 원본은 100 에피소드마다만 저장해서
   마지막 구간이 버려지고, 다음 커리큘럼 레벨이 더 이른 스텝에서 시작될 수 있었습니다.
4. **옵션** `args.py`: `steps_per_level`, `hier_timesteps`, `flat_timesteps`, `env_config`, `aircraft`,
   `policy_per_model`, `low_priority`.
5. **논문 설정 구현**
   - `--aircraft A4`: A4 저수준 커리큘럼. L3 self-play 상대는 A4 L2 정책이 A4를 조종합니다.
   - `HierModel`: 상대 기체도 자기 기종의 L4 정책을 씁니다(원본은 모든 상대가 F16 정책).
   - `--policy_per_model`: 기종별 지휘관. 같은 기종 에이전트끼리만 파라미터를 공유합니다(`networks.py: agent_groups`).
   - 설정 키 `EventPenalty_on_death`, `ShootReward_range`, `ShootReward_hit_target`, `critic_state: concat_obs`.
   - `AircraftEnvFlat` + `FlatTask`: FC 베이스라인. 저수준 조종을 매 스텝 직접 출력하고, 가장 가까운 적 3기·아군 2기를
     관측합니다. 상대와 보상은 계층형과 같습니다.
6. **헤드리스 서버**: 렌더링(OpenGL/pygame)은 실제로 렌더링할 때만 import합니다.

---

## 5. 예상 소요 시간

**병목은 GPU가 아니라 CPU입니다.** 비행 물리(JSBSim)와 보상 계산이 CPU 워커에서 돌고, 네트워크는 128유닛 2층이라
A100은 학습 업데이트에 몇 %만 기여합니다(논문도 32코어 CPU로 학습). 서버의 **vCPU 수**가 소요 시간을 결정합니다.

작업 1개(워커 20개)의 처리량은 코어당 약 250 저수준 스텝/초 × 20 × 효율(0.6~0.8), 즉 대략 3,000~4,000 스텝/초입니다.
(이 PC, Ryzen 7800X3D에서 코어 1개 약 270 스텝/초를 측정)

| 서버 vCPU | 권장 설정 |
|-|-|
| 64개 이상 | 기본 설정 그대로 |
| 24~48개 | `--variants paper` 또는 `--parts lowlevel,hier,fc,eval,report` (Fig. 4 생략) |
| 8~16개 | `--variants official --parts lowlevel,hier,fc,eval,report --envs 12` + 필요하면 `--steps_per_level 10000000` |

| 작업 | 규모 | 1개당 대략 |
|-|-|-|
| 저수준 레벨 1개 | 30M 스텝 | 2~4시간 (논문: RLlib, 32코어에서 10~30시간) |
| 지휘관 1개 | 3M 고수준 스텝 (6기 × 10 저수준 스텝) | 6~10시간 |
| FC-SPO 1개 | 30M 저수준 스텝 (6기) | 5~9시간 |
| 10v10 평가 1000판 | 호라이즌 1000 고수준 스텝 | 코어 32개에서 수십 분 |

기본 설정 전체(작업 52개: 저수준 20 + Fig. 4 PPO 6 + 지휘관/FC 6 + 평가 20)는 64코어 서버에서 대략 2~3일,
32코어에서 4~6일 정도로 봅니다. 스모크 테스트의 작업별 소요 시간(`repro/state_smoke/*.done`)으로 다시 가늠해 보세요.
`--variants official`만 돌리면 저수준 작업이 절반으로 줄어듭니다.

---

## 6. 결과 해석

- **직접 비교 가능한 수치**: Table I의 승/무/패와 옵션 선택 빈도, 1대1 결투의 승/패. 지표 정의가 같습니다.
- **순서만 비교 가능한 수치**: Fig. 4·5의 보상 곡선. 코드의 보상 함수가 논문과 달라 절대값은 비교할 수 없고,
  SPO vs PPO, MA-SPO vs MA-PPO vs FC-SPO의 순서와 수렴 속도를 봅니다.
- 논문도 시드 1개 결과로 보이므로, 두 알고리즘 차이가 몇 %p 이내면 시드 분산 안쪽일 수 있습니다.
  여유가 되면 `--fig4_seeds 1,2,3`을 쓰고, 지휘관은 `--parts hier,eval,report`에 train 시드를 바꿔 반복해 보세요.

## 7. 테스트

| 스크립트 | 확인 내용 | 필요 조건 |
|-|-|-|
| `repro/test_spo_loss.py` | 코드의 SPO 손실 = 논문 식 (12); 최적점이 r=1±ε; 신뢰영역 밖에서도 복원 그래디언트(PPO는 0) | 없음 |
| `repro/test_fast_geometry.py` | 빠른 좌표·각도 계산이 원본(pymap3d/numpy)과 수치적으로 동일 | 없음 |
| `repro/test_policy_groups.py` | 기종별 지휘관 파라미터 공유, 3대3 체크포인트 → 10대10 복원 | 없음 |
| `repro/test_paper_reward.py` | 공식 설정은 −5 페널티가 0회, `paper` 설정은 손실 시 −5; critic/관측 크기 | L4 정책 (저수준 단계 이후) |
| `repro/pipeline.py --profile smoke` | 52개 작업 전체를 초소형 규모로 실행 (결과는 `runs_smoke/` 등 별도 폴더) | 없음 |

로컬 확인 (Windows, Ryzen 7800X3D, CPU 전용): 위 테스트 모두 통과했고, 스모크 52개 작업도 실패 없이 끝났습니다
(다른 학습과 CPU를 나눠 쓰며 동시 1작업으로 약 24분). `test_paper_reward.py` 결과: 공식 설정에서는 아군 손실 9건의
해당 스텝 보상이 모두 0, `paper` 설정에서는 모두 −5였습니다(논문 식 (11)의 r_e가 공식 코드에서 빠져 있음을 실행으로 확인).

## 8. 알려진 한계

- SAC 베이스라인(Fig. 4)은 구현하지 않았습니다.
- 저수준 보상(식 2–10)과 RLlib 하이퍼파라미터는 논문대로 바꾸지 않았습니다(코드 그대로).
  `paper` 변형은 지휘관 단계와 기종 혼성만 논문에 맞춥니다.
- `paper` 변형의 팀 편성은 에피소드마다 무작위가 아니라 F16/A4/F16으로 고정입니다(평가에서는 F16/A4 교대로 확장).
- 공식 `test.py`는 기종별 지휘관 체크포인트를 읽지 못합니다. 평가는 `repro/evaluate.py`를 쓰세요.
