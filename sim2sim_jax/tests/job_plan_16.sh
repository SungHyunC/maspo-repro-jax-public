#!/bin/bash
# Rollout planning on all 16 paper-protocol commanders (11-13, user: "시드 필요하면 더 늘려줘"): five commanders gave
# 5/5 improvements (79.6 -> 96.6 %) but a commander-level sign test cannot go below p = 0.0625 with five; here the other
# eleven (Table I 3v3, 100 battles, h10k8z1, paired with --plan_off --battle_parts $PARTS), and the gated opponent for four more commanders.
# Part a: RLlib-style s2, s4, s5, s6, s7 + condopp for RLlib-style s1, s8. Part b: public-code s1 (maspo), s2, s3, s5, s6,
# s8 + condopp for public-code s4, s7. Results: results_v4/plan/<tag>_<cond>_<cfg>_100_3v3.json
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_plan_16.sh <a|b>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# 11-13: our 1g slices are shared with other users' jobs (up to 8.7 of 10 GB): no CUDA command buffers, battles in parts
export XLA_FLAGS="--xla_gpu_enable_command_buffer="
PARTS=$(python3 tests/slot_parts.py "$SLOT_GPU" 2>/dev/null || echo 4)       # 4 while other users hold > 3 GB
LOGS=logs_v4; RES=results_v4/plan
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.1f}/{100*s['draw']:.1f}/{100*s['loss']:.1f} own crash {s['own_crashes_per_ep']:.2f}\")"; }
# 11-15: a planned run needs ~2-4 GB of the slice; when less than 2.7 GB of it are left for us (slice total minus other
# users' processes; 11-16, was "other users hold more than 7 GB", the same on a 1g slice and right on the borrowed 3g / 2g),
# put this job back in the queue (second place, so the slot takes the next, lighter job) and leave the slot
roomy() {
  local left; left=$(python3 tests/slot_free.py --left "$SLOT_GPU" 2>/dev/null || echo 0)
  local need=2700                                   # our own 1g slices E / F
  case $SLOT_GPU in MIG-847ba8b3*|MIG-b7907664*|MIG-16189bf3*) ;; *) need=5700 ;; esac   # borrowed: keep 3 GB for the other users
  [ "${left:-0}" -ge "$need" ] && return 0
  local other=$(( ${left:-0} ))
  local me="run:bash $0 $*"
  ( flock 9; if [ -s "$LOGS/queue" ]; then
      awk -v me="$me" 'NR==1{print; print me; next} {print}' "$LOGS/queue" > "$LOGS/queue.tmp.$$" \
        && mv "$LOGS/queue.tmp.$$" "$LOGS/queue"; else echo "$me" > "$LOGS/queue"; fi ) 9> "$LOGS/.queue.lock"
  log "plan job $(basename "$0") $* back to the queue: only ${other} MiB of ${SLOT_GPU:0:12} left for us"
  exit 0
}
JOBARGS="$*"
pl() {  # run cond cfg args...
  local run=$1 cond=$2 cfg=$3; shift 3
  local tag; tag=$(basename "$run")
  local out=$RES/${tag}_${cond}_${cfg}_100_3v3.json
  [ -f "$out" ] && return 0
  roomy $JOBARGS
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/plan_hier_jax.py --jax_run "$run" --skills runs_v4 --n 3 \
    --episodes 100 "$@" --out "$out" >> "$LOGS/plan.out" 2>&1 \
    && log "PLAN16 $tag $cond $cfg (100) 3v3: $(wdl "$out")" || log "FAIL PLAN16 $tag $cond $cfg"
}
P="--plan_h 10 --plan_k 8 --plan_z 1 --battle_parts $PARTS"
X=runs_hier_v4x
if [ "$1" = a ]; then
  NONE="$X/base_maspo_rllib_s2_30M $X/base_maspo_rllib_s4_30M $X/base_maspo_rllib_s5_30M $X/base_maspo_rllib_s6_30M $X/base_maspo_rllib_s7_30M"
  COND="$X/base_maspo_rllib_s1_30M $X/base_maspo_rllib_s8_30M"
else
  NONE="runs_hier_v4/maspo $X/base_maspo_s2_30M $X/base_maspo_s3_30M $X/base_maspo_s5_30M $X/base_maspo_s6_30M $X/base_maspo_s8_30M"
  COND="$X/base_maspo_s4_30M $X/base_maspo_s7_30M"
fi
# shellcheck disable=SC2086
for run in $NONE; do pl "$run" none off --plan_off --battle_parts $PARTS; pl "$run" none h10k8z1 $P; done
# shellcheck disable=SC2086
for run in $COND; do pl "$run" condopp off --plan_off --battle_parts $PARTS --rule_teams opp; pl "$run" condopp h10k8z1 $P --rule_teams opp; done
log "plan 16 $1 done"
