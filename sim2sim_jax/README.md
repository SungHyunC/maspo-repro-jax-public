# sim2sim_jax — HHMARL (JSBSim) in JAX for GPU training with sim-to-sim transfer

JAX re-implementation of the JSBSim 1.3.0 flight dynamics of HHMARL's F-16 and A-4 and of the HHMARL v3
environments (config set `paper3`), so that skills and commanders can be trained on a GPU in hours and then run,
unchanged, in HHMARL's own JSBSim environment (and vice versa).

## Layout

| path | content |
|-|-|
| `s2s/fdm.py` | One JSBSim frame (`FGFDMExec::Run` model order) for an aircraft built from its JSBSim XML: ECI equations of motion with JSBSim's integrators, WGS84 J2 gravity, rotating Earth, 1976 atmosphere, generic FCS components (summer, gains, switch, kinematic, PID, fcs_function), turbine engine (FGTurbine incl. afterburner, spool, fuel flow), tanks / CG / inertia, aerodynamics. |
| `s2s/xmlparse.py`, `s2s/jfunc.py` | XML -> model description; JSBSim `<function>` / `<table>` semantics (clamped, no extrapolation). |
| `s2s/env.py` | Low-level 1-vs-1 env (AircraftEnvSpec, paper3): attack / engage / defend, L1 (L1maneuver), L2 (L2maneuver), L3 (self-play vs own L2), L4 (strategy over the three L3 skills). |
| `s2s/hier_env.py` | Commander env (AircraftEnvHierSpec, hier_spec): 3-vs-3 F-16/A-4, options of k = 15 low-level steps, Table I rosters (n-vs-n, aggressive opponents). |
| `s2s/flat_env.py` | Flat FC baseline env (AircraftEnvFlatSpec, flat_spec): the same battle, one step = one low-level step, learning aircraft output low-level controls (82-dim FlatTask observation), opponents re-draw a skill every 15 steps. |
| `s2s/opponents.py` | Scripted opponents (BaselineActor GRU + L1/L2 logic). |
| `s2s/policy.py` | HHMARL paper network (200-200 tanh + entity attention) with PyTorch-compatible parameter names. |
| `s2s/train.py` | Low-level SPO/PPO/MARS trainer with HHMARL's paper update (batch 6000, minibatch 256, 30 epochs, adaptive KL, ...). |
| `s2s/train_hier.py` | MA-SPO/MA-PPO/MA-MARS commander trainer (per-airframe actors, centralized critic, batch 3000 commander steps); `--flat` trains the FC-SPO baseline (5 action branches, batch 6000 low-level steps). |
| `s2s/export.py`, `train_hier.export_commander` | Write HHMARL checkpoints (`checkpoint.pt`) of JAX-trained policies. |
| `s2s/pipeline.py` | Whole skill curriculum (3 skills x L1-L4 x F-16/A-4) on GPU slots, longest dependency chain first, `--max_jobs` cap that also counts runs left on other GPUs. |
| `tests/after_skills.sh`, `tests/run_fcspo.sh` | After the curriculum: per-slot job queues (`logs/queue_A`, `logs/queue_B`) for the 30M commanders, the FC-SPO baseline and the rollout ablation, each followed by its Table I evaluations. |
| `tests/` | Parity tests against JSBSim / HHMARL, evaluations in both simulators, benchmarks. |
| `ref/jsbsim-1.3.0` | JSBSim C++ source used as the reference. |

## Verification (2026-10-08)

| check | result |
|-|-|
| FDM vs JSBSim, same controls (F-16, A-4) | max error ~1e-11 (scaled) over 35-54 s random flights in the 2.5-10 km band; beyond that the two diverge exactly like JSBSim diverges from itself under a 1e-12 perturbation (chaotic round-off) |
| low-level env vs HHMARL AircraftEnvSpec, lock-step | identical episodes (kills, mutual kills, deaths, crashes, timeouts at the same step) for L1/L2/L4, attack / engage / defend, F-16 / A-4; obs diff <= 6e-8; L3 drifts only after rare float32 argmax ties of the opponent network |
| commander env vs HHMARL AircraftEnvHierSpec | lock-step identical until an argmax near-tie of a skill network; random commander statistics equal (win 19.4 % vs 22.1 %, loss 27.8 % vs 27.8 %, length 89.1 vs 88.8) |
| flat env vs HHMARL AircraftEnvFlatSpec, lock-step | identical episodes: random controls 761 steps (obs diff <= 1.2e-7), attack-skill controls 3259 steps with kills and shoot-downs on both sides (obs diff <= 2.2e-5), 0 mismatched rewards / deaths / endings |
| policy network vs PyTorch | logits within 3e-5, value within 2e-6 |
| v3 JSBSim-trained attack L1 in both sims | F-16 96.1 % vs 97.2 % kills, A-4 99.6 % vs 99.0 % |
| JAX-trained attack L1 (7M steps) in both sims | F-16 93.0 % (JSBSim) vs 91.4 % (JAX), A-4 95.3 % vs 94.7 % |
| ground reactions (10-12), s2s.ground vs JSBSim | F-16 / A-4 flown into the ground (steep, shallow, rolling, gear up and down): same first-contact frame and per-contact WOW pattern in every frame, max diff after contact < 1e-5 ft / fps / deg (gear down < 3e-3); 100 s random flights that hit the ground now stay within 0.2 ft of JSBSim (before: diverged); attack L3 F-16 episodes: opponent-crash 0.0 % like JSBSim (before 1.6 %) |

Ground reactions (`s2s/ground.py`, 10-12): JSBSim's contact points (FGLGear: strut spring / damper, retractable gear only when down, friction through Lagrange multipliers solved by projected Gauss-Seidel as in FGAccelerations). They matter only for the low-level env's opponent, which HHMARL does not stop at low altitude: `LowLevelEnv.step_batch` runs them for the opponent only in batches where some opponent is below 2000 ft (B1 and every aircraft of the commander env are crashed at 2500 m and never reach the ground), so normal flight costs the same as before. Check: `tests/compare_ground.py f16 3000 0.8 800 14`.

Deliberate difference: a diverged FDM state (NaN / inf, which HHMARL's crash_if_diverged turns into a crash) gives no
shaping reward and a zero observation, and the trainers skip a minibatch whose gradient is not finite (logged as
`nonfinite_skips`); HHMARL would stop on its NaN assertion instead. Healthy flight is unchanged (parity tests above).

Quirks of JSBSim/HHMARL that the port reproduces: FCS component dt fixed at 1/120 s (captured when the model is
loaded, before HHMARL sets dt = 0.01 s); RunIC = two frames at dt 0 with the FCS still running; the F-16 PID
integrators never integrate (trigger property is 1); F-16 throttle position = 2 x command (afterburner above 0.5);
refilling only tank 0 moves the CG sideways as tank 1 drains; HHMARL's metric property clipping; float semantics of
the L1 opponent's turn schedule.

## Speed (A100 MIG slices)

| | JSBSim (HHMARL) | JAX |
|-|-|-|
| low-level env | ~450 decisions/s per core | 550k decisions/s (16k envs, 3g slice) |
| skill training, paper update | ~25 h per level (30M steps, 21 cores) | ~50-90 min per level (one MIG slice) |
| commander env | ~40 commander steps/s per job | ~2,100 commander steps/s (512 envs, 2g slice) |
| commander training, 40 envs x 75 steps | 2M commander steps ~14 h (v3) | 183 commander steps/s on a 1g slice shared with a skill job (~23 h for 30M alone) |
| FC-SPO training, 20 envs x 300 steps | - | 420 low-level steps/s on a shared 1g slice (~10 h for 30M alone) |

## Usage

```bash
cd /home/moiq/sunghyun/GoogleDrive_MASPO_repro/sim2sim_jax
# progress of everything (skills, commanders / FC-SPO, queue, GPU slices, events); repeat with watch -n 60
python3 tests/status.py
export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=<MIG UUID>
# one skill level
.venv/bin/python -m s2s.train --task cannon --level 1 --model f16 --out runs/cannon_L1_f16
# whole curriculum on GPU slots
.venv/bin/python -m s2s.pipeline --slots MIG-a:48-55 MIG-b:56-63
# export to HHMARL and evaluate in JSBSim and in JAX
.venv/bin/python -m s2s.export runs/cannon_L1_f16 hh_runs cannon_L1_f16
tests/transfer_eval.sh label cannon 1 f16 $PWD/hh_runs cannon_L1_f16
# commander
.venv/bin/python -m s2s.train_hier --skills runs --algo spo --total_steps 2000000 --out runs_hier/maspo
tests/eval_hier_jsbsim.py / tests/eval_hier_jax.py (Table I)
```

## v4: continuous actions (HHMARL paper_spec4, config set paper4)

v4 = v3 plus the authors' continuous Box action space: the skills are diagonal Gaussians (mean head + state-independent
`log_std`, HHMARL's `Actor` with `("continuous", 5)`), the env clips the raw actions to [-1, 1] and maps them to
aileron / elevator / rudder in [-1, 1], throttle (a + 1) / 2 and fire when the fifth value is > 0; opponents and the
commanders' skills fly the Gaussian mean. The kind of a policy follows its parameters (`policy.is_continuous`), so
the commander env, the evaluators and the export work for both; `s2s.train --continuous` trains a v4 skill.

```bash
setsid nohup taskset -c 120-127 tests/run_v4.sh >> logs_v4/run_v4.out 2>&1 < /dev/null &   # skills, then commanders
python3 tests/status.py v4                                                                  # progress
```
Outputs: `runs_v4` / `hh_runs_v4` (skills), `runs_hier_v4` (commanders, `*_2M` = copy at 2M commander steps),
`results_v4` (Table I in JAX and JSBSim), `logs_v4`. Checks: `tests/parity_policy_v4.py`,
`PARITY_SET=paper4 tests/parity_env.py ...`, `PARITY_SET=paper4 tests/parity_hier.py`.

Resources (shared server): GPU = the two 1g.10gb MIG slices, one job per slice (a second job on a 1g slice adds no
throughput); the 3g (LLM) and 2g slices stay free. CPU: training 32-47, JAX evaluation 104-111, JSBSim evaluation 112-119
(8 workers), schedulers 120-127; the v3 runs own 0-31/64-95.
