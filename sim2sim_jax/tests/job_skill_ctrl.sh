#!/bin/bash
# Control experiment (user 10-19): does training in JAX give the skill that training in JSBSim gives?
# One v4 L1 skill trained in JAX exactly like the curriculum's L1 runs (tests/run_v4.sh: 20 envs x 300 steps, 30M,
# continuous, tanh mean, std <= 1, L1 'all' spawn) plus HHMARL's 0.9 throttle cut, which the CPU-trained skills had;
# then exported and evaluated greedily in JAX (1024 episodes, throttle cut) and JSBSim (256 episodes, in the background,
# one JSBSim evaluation at a time on cores 112-119). The JSBSim side is HHMARL runs_spec4 (seed 1) + runs_ctrl4 (seeds
# 2, 3), evaluated by tests/ctrl_cpu_check.sh. A job of tests/after_skills.sh (LOGS=logs_v4); resumes from its last save.
# Outputs runs_ctrl4/<name>, hh_runs_ctrl4/<name>, results_ctrl4/check_jax_<name>_<jax|jsbsim>.json.
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_skill_ctrl.sh <task> <model> <seed>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
t=$1; m=$2; s=$3; name=${t}_L1_${m}_s$s
RUNS=runs_ctrl4; HH=hh_runs_ctrl4; RES=results_ctrl4; LOGS=logs_v4
out=$RUNS/$name
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
step() { [ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0; }
mkdir -p "$RUNS" "$HH" "$RES"
exec 9> "$RUNS/.$name.lock"
flock 9
if [ "$(step)" -lt 30000000 ]; then
  resume=(); [ -f "$out/meta.json" ] && resume=(--init_from "$out" --start_step "$(step)")
  log "START ctrl skill $name (JAX, throttle cut 0.9, from $(step)) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train --task "$t" --level 1 --model "$m" \
    --total_steps 30000000 --continuous --tanh_mean --max_log_std 0 --num_envs 20 --rollout 300 --l1_spawn all \
    --throttle_max 0.9 --seed "$s" "${resume[@]}" --out "$out" >> "$LOGS/ctrl_$name.out" 2>&1
  [ "$(step)" -ge 30000000 ] || { log "STOP  ctrl skill $name at step $(step)"; exit 1; }
  log "DONE  ctrl skill $name (JAX) to 30M"
fi
[ -f "$HH/$name/checkpoint.pt" ] || CUDA_VISIBLE_DEVICES= $PY -m s2s.export "$out" "$HH" "$name" \
  >> "$LOGS/ctrl_$name.out" 2>&1 || { log "FAIL export ctrl $name"; exit 1; }
r=$RES/check_jax_${name}_jax.json
[ -f "$r" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_jax.py --jax_run "$out" --task "$t" \
  --level 1 --model "$m" --episodes 1024 --throttle_max 0.9 --out "$r" >> "$LOGS/ctrl_$name.out" 2>&1 \
  || log "FAIL ctrl $name JAX eval"
r=$RES/check_jax_${name}_jsbsim.json
if [ ! -f "$r" ]; then
  CUDA_VISIBLE_DEVICES= setsid nohup flock logs/.jsbsim_eval.lock taskset -c 112-119 $PY tests/eval_jsbsim.py \
    --runs_dir "$HH" --policy "$name" --task "$t" --level 1 --model "$m" --episodes 256 --workers 8 \
    --config_set paper4 --out "$r" >> "$LOGS/ctrl_$name.out" 2>&1 < /dev/null 9>&- &
fi
log "ctrl skill $name: JAX check done, JSBSim check queued"
