#!/bin/bash
# Rollout planning, confirmation (11-12): pilot 2 found h10k8z1 (10 commander steps = 15 s ahead, 8 common-random-number
# rollouts per option, leave the commander's option only for a paired improvement > 1 SE, no critic) at 97.0 % against
# 79.0 % without planning on the same 100 Table I battles (RLlib-style s3; 21 battles won only with planning, 3 only
# without, exact sign test p = 0.0003; own crashes 0.84 -> 0.15, 3.6 % of the options changed). Here: more commanders
# (RLlib-style s1 / s8, public-code s4 / s7), the gated opponent (robustness; the planner still assumes 40/40/20), and
# planning on top of the safe skills + shield + geofence. 100 battles each, every planned run paired with --plan_off on
# the same battles and settings. Results: results_v4/plan/<tag>_<cond>_<cfg>_100_3v3.json
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_plan_confirm.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4; RES=results_v4/plan
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.1f}/{100*s['draw']:.1f}/{100*s['loss']:.1f} own crash {s['own_crashes_per_ep']:.2f} changed {100*s['changed_share']:.1f}% ({s['wall_s']/60:.0f} min)\")"; }
pl() {  # run tag cond cfg args...
  local run=$1 cond=$2 cfg=$3; shift 3
  local tag; tag=$(basename "$run")
  local out=$RES/${tag}_${cond}_${cfg}_100_3v3.json
  [ -f "$out" ] && return 0
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/plan_hier_jax.py --jax_run "$run" --skills runs_v4 --n 3 \
    --episodes 100 "$@" --out "$out" >> "$LOGS/plan.out" 2>&1 \
    && log "PLAN $tag $cond $cfg (100) 3v3: $(wdl "$out")" || log "FAIL PLAN $tag $cond $cfg"
}
P="--plan_h 10 --plan_k 8 --plan_z 1"
X=runs_hier_v4x
SAFE="--skills runs_v4safe_attack --opp_skills runs_v4 --shield own --geofence own"
# shellcheck disable=SC2086
for run in $X/base_maspo_rllib_s1_30M $X/base_maspo_s7_30M $X/base_maspo_rllib_s8_30M $X/base_maspo_s4_30M; do
  pl "$run" none off --plan_off
  pl "$run" none h10k8z1 $P
done
# shellcheck disable=SC2086
{
  pl $X/base_maspo_rllib_s3_30M condopp off --plan_off --rule_teams opp
  pl $X/base_maspo_rllib_s3_30M condopp h10k8z1 $P --rule_teams opp
  pl $X/base_maspo_rllib_s3_30M safe_shield_geo off --plan_off $SAFE
  pl $X/base_maspo_rllib_s3_30M safe_shield_geo h10k8z1 $P $SAFE
}
log "plan confirm done"
