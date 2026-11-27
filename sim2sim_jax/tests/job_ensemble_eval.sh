#!/bin/bash
# Commander ensembles (11-11, user: "승률 더 높이는 방법 ... 진행해줘"), evaluation only: every aircraft takes the option
# with the highest mean probability over the members (tests/eval_hier_jax.py --ensemble). Ensembles of the 16
# paper-protocol commanders: ALL16, HH8 (public-code update s1-s8), RL8 (RLlib-style s1-s8), RL4a (s1-s4), RL4b (s5-s8);
# ALL16 also with majority vote. Table I (1000 battles, 3v3 / 5v5 / 10v10; ALL16 / HH8 / RL8) and the 500-battle protocol
# of tests/job_improve_eval.sh (none, safe_shield_geo, condopp, condopp_shield): the same battles as the members' own
# results, so every ensemble pairs with its members. Results: results_v4/ensemble/<name>_<cond>.json
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_ensemble_eval.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4; RES=results_v4/ensemble
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.1f}/{100*s['draw']:.1f}/{100*s['loss']:.1f}\")"; }
X=runs_hier_v4x
HH="runs_hier_v4/maspo $(for i in 2 3 4 5 6 7 8; do printf "$X/base_maspo_s%s_30M " $i; done)"
RL="$(for i in 1 2 3 4 5 6 7 8; do printf "$X/base_maspo_rllib_s%s_30M " $i; done)"
RL4a="$(for i in 1 2 3 4; do printf "$X/base_maspo_rllib_s%s_30M " $i; done)"
RL4b="$(for i in 5 6 7 8; do printf "$X/base_maspo_rllib_s%s_30M " $i; done)"
ev() {  # name members mode cond n episodes extra...
  local name=$1 members=$2 mode=$3 cond=$4 n=$5 ep=$6; shift 6
  local out=$RES/${name}_${cond}.json
  [ -f "$out" ] && return 0
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --ensemble $members --ensemble_mode "$mode" \
    --skills runs_v4 --n "$n" --episodes "$ep" "$@" --out "$out" >> "$LOGS/ensemble_eval.out" 2>&1 \
    && log "ENSEMBLE $name $cond: $(wdl "$out")" || log "FAIL ENSEMBLE $name $cond"
}
for spec in "ALL16|$HH $RL|prob" "RL8|$RL|prob" "HH8|$HH|prob" "RL4a|$RL4a|prob" "RL4b|$RL4b|prob" "ALL16vote|$HH $RL|vote"; do
  IFS='|' read -r name members mode <<< "$spec"
  ev "$name" "$members" "$mode" none 3 500
  ev "$name" "$members" "$mode" condopp 3 500 --rule_teams opp
  ev "$name" "$members" "$mode" condopp_shield 3 500 --rule_teams opp --shield own
  ev "$name" "$members" "$mode" safe_shield_geo 3 500 --skills runs_v4safe_attack --opp_skills runs_v4 --shield own \
    --geofence own
done
for spec in "ALL16|$HH $RL" "RL8|$RL" "HH8|$HH"; do        # Table I, 1000 battles (pairs with table1_jax_x_* files)
  IFS='|' read -r name members <<< "$spec"
  for n in 3 5 10; do ev "$name" "$members" prob "table1_${n}v${n}" "$n" 1000; done
done
log "ensemble eval done"
