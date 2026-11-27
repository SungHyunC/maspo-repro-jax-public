#!/bin/bash
# Stage-1 crash and leader experiments (10-31, evaluation only, no retraining), a job of tests/after_skills.sh:
#   safety shield (Auto-GCAS-like) on none / our / both teams, the attack gate (attack only within R km), the
#   conditional scripted opponent, the conditional rule commander, and the safe-skill library on our side only.
# Table I conditions otherwise (aggressive 70/20/10 opponents, horizon 1000, ten bursts, seed 777); every condition
# of a commander uses the same episodes, so the comparisons are paired.
# usage: tests/job_shield_eval.sh <episodes> <n> [<n> ...]      results: results_v4/shield/<cond>_<tag>_<n>v<n>.json
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
RES=results_v4/shield
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
E=$1; shift
summ() { python3 -c "
import json; s=json.load(open('$1'))['summary']
print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f} own crash {s['own_crashes_per_ep']:.2f} opp crash {s['opp_crashes_per_ep']:.2f}\" + (f\" shield {s['shield_s_own']:.0f}s/{s['shield_s_opp']:.0f}s\" if 'shield_s_own' in s else ''))"; }
ev() {  # cond run tag n extra-args...
  local cond=$1 run=$2 tag=$3 n=$4; shift 4
  local res=$RES/${cond}_${tag}_${n}v${n}.json
  [ -f "$res" ] && return 0
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$run" --skills runs_v4 \
    --n "$n" --episodes "$E" "$@" --out "$res" >> "$LOGS/shield_eval.out" 2>&1 \
    && log "SHIELD $cond $tag ${n}v${n}: $(summ "$res")" || log "FAIL SHIELD $cond $tag ${n}v${n}"
}
for n in "$@"; do
  for tag in base_maspo_s4_30M base_maspo_s7_30M base_maspo_rllib_s4_30M base_maspo_rllib_s3_30M; do
    run=runs_hier_v4x/$tag
    ev none "$run" "$tag" "$n"
    ev shield_own "$run" "$tag" "$n" --shield own
    ev shield_both "$run" "$tag" "$n" --shield both
    ev gate4 "$run" "$tag" "$n" --gate_km 4
    ev gate8 "$run" "$tag" "$n" --gate_km 8
    ev condopp "$run" "$tag" "$n" --rule_teams opp
    ev shield_own_gate4 "$run" "$tag" "$n" --shield own --gate_km 4
  done
  for i in 1 2 3; do                     # commanders trained on the safe attack-skill library (both teams flew it)
    tag=safe_maspo_s${i}_30M
    run=runs_hier_v4x/$tag
    ev safe_both "$run" "$tag" "$n" --skills runs_v4safe_attack
    ev safe_own "$run" "$tag" "$n" --skills runs_v4safe_attack --opp_skills runs_v4
  done
  ev rule_own runs_hier_v4x/base_maspo_s4_30M rule "$n" --rule cond
  ev rule_both runs_hier_v4x/base_maspo_s4_30M rule "$n" --rule cond --rule_teams opp
  ev rule_own_shield runs_hier_v4x/base_maspo_s4_30M rule "$n" --rule cond --shield own
done
log "shield eval done ($*)"
