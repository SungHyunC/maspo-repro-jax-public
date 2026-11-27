#!/bin/bash
# JSBSim check of the 3v3 improvements (11-01), like tests/job_shield_eval.sh / job_improve_eval.sh in JAX: Table I
# (300 / 200 / 100 battles for 3 / 5 / 10-vs-n, the same seeds as the stored JSBSim Table I, so the comparison is paired)
# of exported commanders with a change on our team only; one JSBSim evaluation at a time on cores 112-119 (shared flock).
#   shield         safety shield                     safe           safe attack skills (hh_runs_v4safe), opponents original
#   safe_shield    both                              hybrid_shield  defend when threatened + attack within 4 km + shield
#   rule_shield    rule commander (5 km / 3 km) + shield (the tag only names the result; the policy is not used)
#   shield_geo     shield + flight-level geofence (11-09 B3)   safe_shield_geo  safe attack skills + shield + geofence
# usage: tests/job_jsbsim_improve.sh <cond> <n> <tag> [<tag> ...]     (policy hh_runs_v4/hier_<tag>)
# results: results_v4/table1_jsbsim_<cond>_<tag>_<n>v<n>.json
set -u
cd "$(dirname "$0")/.."
LOGS=logs_v4; RES=results_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
cond=$1; n=$2; shift 2
case $cond in
  shield) args="--shield own" ;;
  safe) args="--own_skills hh_runs_v4safe" ;;
  safe_shield) args="--own_skills hh_runs_v4safe --shield own" ;;
  hybrid_shield) args="--threat_defend --gate_km 4 --shield own" ;;
  rule_shield) args="--rule cond --shield own" ;;
  shield_geo) args="--shield own --geofence own" ;;
  safe_shield_geo) args="--own_skills hh_runs_v4safe --shield own --geofence own" ;;
  *) log "FAIL JSBSim improve: unknown condition $cond"; exit 1 ;;
esac
case $n in 3) E=300 ;; 5) E=200 ;; 10) E=100 ;; esac
for tag in "$@"; do
  res=$RES/table1_jsbsim_${cond}_${tag}_${n}v${n}.json
  [ -f "$res" ] && continue
  pol=hier_$tag; [ "$cond" = rule_shield ] && pol=hier_base_maspo_s4_30M     # loaded but not used (as in JAX)
  CUDA_VISIBLE_DEVICES= flock logs/.jsbsim_eval.lock taskset -c 112-119 .venv/bin/python tests/eval_hier_jsbsim.py \
    --mode hier --runs_dir hh_runs_v4 --policy "$pol" --n "$n" --episodes $E --workers 8 --config_set paper4 \
    $args --out "$res" >> "$LOGS/table1_jsbsim.out" 2>&1 \
    && log "JSBSim $cond $tag ${n}v${n}: $(python3 -c "import json; s=json.load(open('$res'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")")" \
    || log "FAIL JSBSim $cond $tag ${n}v${n}"
done
log "JSBSim improve $cond ${n}v${n} done ($# commanders)"
