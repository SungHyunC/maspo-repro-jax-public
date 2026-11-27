#!/bin/bash
# Rollout-shape ablation for the attack-L2 F-16 gap (JAX kill 0.05 vs v3 0.41), as an orchestrator job ($SLOT_GPU,
# $SLOT_CPUS): the same level from the same L1 policy with v3's rollout shape, 20 envs x 300 steps per 6000-step batch
# (HHMARL --num_envs 20) instead of 200 x 30. Resumes from the last save.
set -u
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a logs/after_skills.log; }
out=runs_ablation/cannon_L2_f16_e20x300
mkdir -p runs_ablation
st=$([ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0)
[ "$st" -ge 30000000 ] && exit 0
resume=()
[ "$st" -gt 0 ] && resume=(--init_from "$out" --start_step "$st")
log "START ablation cannon_L2_f16 20 envs x 300 steps (from step $st) on ${SLOT_GPU:0:12}"
CUDA_VISIBLE_DEVICES=$SLOT_GPU XLA_PYTHON_CLIENT_PREALLOCATE=false taskset -c "$SLOT_CPUS" .venv/bin/python -m s2s.train \
  --task cannon --level 2 --model f16 --total_steps 30000000 --num_envs 20 --rollout 300 --init_from runs/cannon_L1_f16 \
  "${resume[@]}" --out "$out" >> logs/ablation_e20x300.out 2>&1 && log "DONE  ablation cannon_L2_f16 20x300"
