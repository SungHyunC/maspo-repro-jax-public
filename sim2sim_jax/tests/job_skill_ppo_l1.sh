#!/bin/bash
# Paper Fig. 4 (L1 learning curves, SPO vs PPO) for v4, a job of tests/after_skills.sh (LOGS=logs_v4): one L1 skill
# trained with PPO and exactly the v4 L1 settings of runs_v4 (continuous, tanh mean, log_std <= 0, 20 envs x 300, 30M,
# lr 1e-4 -> 1e-5 over 15M, entropy 0.05 -> 0 over 3M, l1_spawn all, seed 1); the SPO curve is runs_v4/<task>_L1_<model>.
# Output: runs_v4_ppoL1/<task>_L1_<model>. Resumes from its last save.
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_skill_ppo_l1.sh <cannon|track|escape> <f16|A4>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
task=$1; model=$2; out=runs_v4_ppoL1/${task}_L1_${model}; STEPS=30000000
mkdir -p runs_v4_ppoL1
step=$([ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0)
[ "$step" -ge $STEPS ] && { log "PPO L1 $task $model already done"; exit 0; }
resume=""; [ "$step" -gt 0 ] && resume="--init_from $out --start_step $step"
log "START PPO L1 $task $model (30M, from $step) on ${SLOT_GPU:0:12}"
CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train --task "$task" --level 1 --model "$model" --continuous \
  --tanh_mean --max_log_std 0 --l1_spawn all --algo ppo --num_envs 20 --rollout 300 --total_steps $STEPS $resume \
  --out "$out" >> "$LOGS/skill_ppoL1_${task}_${model}.out" 2>&1
step=$([ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0)
[ "$step" -ge $STEPS ] || { log "STOP  PPO L1 $task $model at $step"; exit 1; }
log "DONE  PPO L1 $task $model"
