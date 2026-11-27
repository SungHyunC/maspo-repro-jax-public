#!/bin/bash
# FC-SPO v4 (audit 10-22: the paper's flat FC baseline of Table I was never trained for v4), a job of
# tests/after_skills.sh (LOGS=logs_v4): the flat FC acts directly in the v4 Box action space (Gaussian with the v4 skills'
# parameterization: tanh-bounded mean, log_std <= 0) against the v4 L4 skills flown by the scripted 40/40/20 opponents;
# 30M low-level steps, batch 6000 = 20 envs x 300, minibatch 85 env steps, lambda 0.95, KL target 0.025 (as v3's
# tests/run_fcspo.sh). Export to hh_runs_v4/flat_fcspo_v4; Table I with evaluate.py's flat horizon of 10000 low-level
# steps: JAX 1000 episodes, JSBSim 300 / 200 / 100 detached (config set paper4). Resumes from the last save.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
out=runs_hier_v4x/fcspo_v4
step() { [ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0; }
mkdir -p runs_hier_v4x results_v4
exec 9> "runs_hier_v4x/.fcspo_v4.lock"
flock 9
if [ "$(step)" -lt 30000000 ]; then
  log "START FC-SPO v4 (flat, 30M steps, from $(step)) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train_hier --flat --skills runs_v4 --algo spo \
    --total_steps 30000000 --num_envs 20 --rollout 300 --minibatch 85 --lam 0.95 --kl_target 0.025 --resume \
    --out "$out" >> "$LOGS/hier_fcspo_v4.out" 2>&1
  [ "$(step)" -ge 30000000 ] || { log "STOP  FC-SPO v4 at step $(step)"; exit 1; }
  log "DONE  FC-SPO v4"
fi
CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$out', 'hh_runs_v4', 'flat_fcspo_v4', flat=True)" \
  || { log "FAIL export FC-SPO v4"; exit 1; }
for n in 3 5 10; do
  res=results_v4/table1_jax_fcspo_v4_${n}v${n}.json
  [ -f "$res" ] && continue
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --flat --jax_run "$out" --skills runs_v4 \
    --n $n --episodes 1000 --out "$res" >> "$LOGS/table1_jax.out" 2>&1 \
    && log "JAX    Table I fcspo_v4 ${n}v${n}: $(python3 -c "import json; s=json.load(open('$res'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")")" \
    || log "FAIL JAX Table I fcspo_v4 ${n}v${n}"
done
CUDA_VISIBLE_DEVICES= RUNS=hh_runs_v4 CFG=paper4 RES=results_v4 LOGS=$LOGS setsid nohup bash tests/jsbsim_table1.sh flat \
  flat_fcspo_v4 fcspo_v4 >> "$LOGS/table1_jsbsim.out" 2>&1 < /dev/null 9>&- &
log "JSBSim Table I of fcspo_v4 queued"
