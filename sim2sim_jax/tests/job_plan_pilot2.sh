#!/bin/bash
# Rollout planning pilot 2 (11-12): pilot 1 (one commander step ahead, 8 rollouts, + critic; RLlib-style s3, 200
# battles) changed 66 % of the options and LOST (69.5 -> 66.5 %, own crashes 0.98 -> 1.33): 1.5 s is too short to see a
# crash coming and the critic's differences between options are not reliable. Here the option is left only for a
# significant paired improvement (--plan_z 1: mean > 1 standard error over 8 common-random-number rollouts) and the
# rollouts look further ahead: 10 commander steps (15 s) of simulated outcome without the critic, and 4 steps + critic.
# RLlib-style s3, Table I 3v3, 100 battles, paired with --plan_off on the same battles. Results: results_v4/plan/
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_plan_pilot2.sh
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
  local out=$RES/${tag}_${cfg}_100_3v3.json
  [ -f "$out" ] && return 0
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/plan_hier_jax.py --jax_run "runs_hier_v4x/$tag" \
    --skills runs_v4 --n 3 --episodes 100 "$@" --out "$out" >> "$LOGS/plan.out" 2>&1 \
    && log "PLAN $tag $cfg (100) 3v3: $(wdl "$out")" || log "FAIL PLAN $tag $cfg"
}
pl base_maspo_rllib_s3_30M off --plan_off
pl base_maspo_rllib_s3_30M h10k8z1 --plan_h 10 --plan_k 8 --plan_z 1
pl base_maspo_rllib_s3_30M h4k8z1c --plan_h 4 --plan_k 8 --plan_z 1 --plan_critic
log "plan pilot done (2)"
