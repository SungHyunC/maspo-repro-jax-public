#!/bin/bash
# 3v3 win-rate improvement, evaluation only (11-01, user: "3대3을 승률 올려봐야될것같아"), a job of tests/after_skills.sh.
# Every paper-protocol commander (16 seeds) under the inference-time changes that keep the Table I rules for the
# opponents: the safety shield on our team, the safe attack-skill library on our team only, the hybrid leader (defend
# when threatened from behind + attack only within 4 km) with and without the shield, and the conditional opponent
# (robustness). Part B adds the rule-commander sweep and the crash-cause breakdown with the shield.
# 11-01 01:00: + safe_shield (safe attack skills and the shield on our team; rerun part A to add it to finished runs).
# Same episodes for every condition of a commander (seed 777), so the comparisons are paired.
# usage: tests/job_improve_eval.sh <episodes> A|B|A2   results: results_v4/improve/<cond>_<tag>_3v3.json
#   A2: part A's commanders, safe_shield only (so it can run next to a still-running part A without duplicates)
#   F: all 16 commanders, the geofence conditions only (11-01: shield_fence, safe_shield_fence; engage instead of defend
#      beyond 34 km from the map centre) and the crash causes with shield + fence
#   C: all 16 commanders, condopp_shield only (11-02: the conditional opponent with our shield on, the baseline for the
#      shield-trained commanders' condopp_shield in tests/job_stage2_post.sh)
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
RES=results_v4/improve
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
E=$1; PART=$2; ONLY=""
if [ "$PART" = A2 ]; then PART=A; ONLY=safe_shield; fi
if [ "$PART" = F ]; then ONLY="shield_fence safe_shield_fence"; fi
if [ "$PART" = C ]; then ONLY="condopp_shield"; fi
#   S: the finished shield-trained commanders (stage 2, runs_hier_v4x/shield_rllib_s*_30M) under this file's protocol
#      (same 500 battles as the 16 commanders): none, shield_own, safe_shield, condopp, condopp_shield
if [ "$PART" = S ]; then ONLY="none shield_own safe_shield condopp condopp_shield"; fi
#   X: the run dirs given after the part (11-09 research extensions, tests/job_ext_post.sh), the same five conditions
if [ "$PART" = X ]; then ONLY="none shield_own safe_shield condopp condopp_shield shield_geo safe_shield_geo"; fi
#   G: all 16 commanders, the flight-level geofence (11-09 B3: per-airframe turn toward the centre when the position
#      20 s ahead is beyond 37 km) with the shield, and with safe attack skills + shield; crash causes for four commanders
if [ "$PART" = G ]; then ONLY="shield_geo safe_shield_geo"; fi
summ() { python3 -c "
import json; s=json.load(open('$1'))['summary']
print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f} own crash {s['own_crashes_per_ep']:.2f}\")"; }
ev() {  # cond run tag extra-args...
  local cond=$1 run=$2 tag=$3; shift 3
  local res=$RES/${cond}_${tag}_3v3.json old=results_v4/shield/${cond}_${tag}_3v3.json
  [ -n "$ONLY" ] && [[ " $ONLY " != *" $cond "* ]] && return 0
  [ -f "$res" ] && return 0
  if [ "$E" = 500 ] && [ -f "$old" ]; then cp "$old" "$res"; return 0; fi     # stage-1 run with the same settings
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$run" --skills runs_v4 \
    --n 3 --episodes "$E" "$@" --out "$res" >> "$LOGS/improve_eval.out" 2>&1 \
    && log "IMPROVE $cond $tag 3v3: $(summ "$res")" || log "FAIL IMPROVE $cond $tag 3v3"
}
diag() {  # cond run tag extra-args...
  local cond=$1 run=$2 tag=$3; shift 3
  local res=$RES/diag_${cond}_${tag}_3v3.json
  [ -f "$res" ] && return 0
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/diag_crash.py --jax_run "$run" --skills runs_v4 \
    --n 3 --episodes "$E" "$@" --out "$res" >> "$LOGS/improve_eval.out" 2>&1 \
    && log "IMPROVE diag $cond $tag 3v3 done" || log "FAIL IMPROVE diag $cond $tag 3v3"
}
runs_a="runs_hier_v4/maspo $(for i in 2 3 4 5 6 7 8; do printf 'runs_hier_v4x/base_maspo_s%s_30M ' $i; done)"
runs_b=$(for i in 1 2 3 4 5 6 7 8; do printf 'runs_hier_v4x/base_maspo_rllib_s%s_30M ' $i; done)
runs_s=$(ls -d runs_hier_v4x/shield_rllib_s*_30M 2>/dev/null | tr '\n' ' ')
case $PART in A) runs=$runs_a ;; B) runs=$runs_b ;; F|C|G) runs="$runs_a $runs_b" ;; S) runs=$runs_s ;; X) runs="${*:3}" ;; esac
for run in $runs; do
  tag=$(basename "$run")
  ev none "$run" "$tag"
  ev shield_own "$run" "$tag" --shield own
  ev safe_own "$run" "$tag" --skills runs_v4safe_attack --opp_skills runs_v4
  ev safe_shield "$run" "$tag" --skills runs_v4safe_attack --opp_skills runs_v4 --shield own
  ev shield_fence "$run" "$tag" --shield own --fence_km 34
  ev safe_shield_fence "$run" "$tag" --skills runs_v4safe_attack --opp_skills runs_v4 --shield own --fence_km 34
  ev hybrid "$run" "$tag" --threat_defend --gate_km 4
  ev hybrid_shield "$run" "$tag" --threat_defend --gate_km 4 --shield own
  ev condopp "$run" "$tag" --rule_teams opp
  ev condopp_shield "$run" "$tag" --rule_teams opp --shield own
  ev shield_geo "$run" "$tag" --shield own --geofence own
  ev safe_shield_geo "$run" "$tag" --skills runs_v4safe_attack --opp_skills runs_v4 --shield own --geofence own
done
if [ "$PART" = B ]; then
  for att in 3 4 6 8; do                              # rule commander sweep (5 km / 3 km is stage 1's rule_own)
    for def in 2 3 5; do
      ev rule_a${att}_d${def} runs_hier_v4x/base_maspo_s4_30M rule --rule cond --rule_att_km $att --rule_def_km $def
    done
  done
  ev rule_safe_shield runs_hier_v4x/base_maspo_s4_30M rule --rule cond --skills runs_v4safe_attack --opp_skills runs_v4 \
    --shield own
  for tag in base_maspo_s4_30M base_maspo_s7_30M base_maspo_rllib_s3_30M base_maspo_rllib_s4_30M; do
    diag none runs_hier_v4x/$tag "$tag"
    diag shield_own runs_hier_v4x/$tag "$tag" --shield own
  done
fi
if [ "$PART" = F ]; then
  for tag in base_maspo_s7_30M base_maspo_rllib_s3_30M base_maspo_s4_30M base_maspo_rllib_s4_30M; do
    diag shield_fence runs_hier_v4x/$tag "$tag" --shield own --fence_km 34
  done
fi
if [ "$PART" = G ]; then
  for tag in base_maspo_s7_30M base_maspo_rllib_s3_30M base_maspo_s4_30M base_maspo_rllib_s4_30M; do
    diag shield_geo runs_hier_v4x/$tag "$tag" --shield own --geofence own
  done
fi
log "improve eval done ($PART${ONLY:+ $ONLY})"
