#!/bin/bash
# Rollout planning pilot (11-11, tests/plan_hier_jax.py): Table I 3v3, 200 battles, paired with the commander's own
# options on the same battles (--plan_off). RLlib-style s3 (weak, 74 % at 1000 battles) and s1 (strong, 89 %):
#   h1k8c  one commander step ahead, 8 rollouts per option, + critic      h5k4c  5 steps, 4 rollouts, + critic
# Results: results_v4/plan/<tag>_<config>_3v3.json
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_plan_pilot.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4; RES=results_v4/plan
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.1f}/{100*s['draw']:.1f}/{100*s['loss']:.1f} own crash {s['own_crashes_per_ep']:.2f} changed {100*s['changed_share']:.0f}% ({s['wall_s']/60:.0f} min)\")"; }
pl() {  # tag config args...
  local tag=$1 cfg=$2; shift 2
  local out=$RES/${tag}_${cfg}_3v3.json
  [ -f "$out" ] && return 0
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/plan_hier_jax.py --jax_run "runs_hier_v4x/$tag" \
    --skills runs_v4 --n 3 --episodes 200 "$@" --out "$out" >> "$LOGS/plan.out" 2>&1 \
    && log "PLAN $tag $cfg 3v3: $(wdl "$out")" || log "FAIL PLAN $tag $cfg"
}
pl base_maspo_rllib_s3_30M off --plan_off
pl base_maspo_rllib_s3_30M h1k8c --plan_h 1 --plan_k 8 --plan_critic
pl base_maspo_rllib_s1_30M off --plan_off
pl base_maspo_rllib_s1_30M h1k8c --plan_h 1 --plan_k 8 --plan_critic
pl base_maspo_rllib_s3_30M h5k4c --plan_h 5 --plan_k 4 --plan_critic
log "plan pilot done"
