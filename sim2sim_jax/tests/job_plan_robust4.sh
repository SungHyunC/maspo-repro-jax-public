#!/bin/bash
# Gap filling (12-02): the planner's robustness to a wrong model, checked on 11-13 for RLlib-style s3 only
# (tests/job_plan_verify.sh b), now on four more commanders, the ones of the rule-opponent check (RLlib-style s1 / s8,
# public-code s4 / s7): the planner's model with cannon hit probability 0.5 instead of 0.8 (hit05), the opponents assumed
# to fly the JSBSim-trained skills runs_v4cpu instead of runs_v4 (oppcpu), and unlimited ammunition for both teams
# (ammo1000, paired with --plan_off on the same battles). Planner h10k8z1, 100 Table I battles at 3v3 (seed 777) each.
# The commanders' 'none off' / 'none h10k8z1' runs exist (tests/job_plan_16.sh). A job of tests/after_skills.sh.
# Results: results_v4/plan/<tag>_<cond>_<cfg>_100_3v3.json
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_plan_robust4.sh <run dir>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# as tests/job_plan_verify.sh: no CUDA command buffers, battles in parts when other users hold memory of the slice
export XLA_FLAGS="--xla_gpu_enable_command_buffer="
PARTS=$(python3 tests/slot_parts.py "$SLOT_GPU" 2>/dev/null || echo 4)
LOGS=logs_v4; RES=results_v4/plan
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.1f}/{100*s['draw']:.1f}/{100*s['loss']:.1f} own crash {s['own_crashes_per_ep']:.2f}\")"; }
# a planned run needs ~2-4 GB of the slice: when other users hold more than 7 GB of it, put this job back in the queue
# (after the next non-planner job, see below) and leave the slot
roomy() {
  local other; other=$(python3 tests/slot_free.py "$SLOT_GPU" 2>/dev/null || echo 0)
  [ "$other" -le 7000 ] && return 0
  local me="run:bash $0 $*"
  # 12-03: right after the first job that is not a planner job (second place made a borrowed slot bounce between two
  # planner jobs; the end of the queue sent these cheap checks behind days of training); a pause in case only planner
  # jobs are left
  ( flock 9; awk -v me="$me" '{print} !done && $0 !~ /job_plan_/ {print me; done=1} END {if (!done) print me}' \
      "$LOGS/queue" > "$LOGS/queue.tmp.$$" && mv "$LOGS/queue.tmp.$$" "$LOGS/queue" ) 9> "$LOGS/.queue.lock"
  log "plan job $(basename "$0") $* back to the queue (after the next non-planner job): other users hold ${other} MiB of ${SLOT_GPU:0:12}"
  sleep 30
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
    && log "ROBUST $tag $cond $cfg (100) 3v3: $(wdl "$out")" || log "FAIL ROBUST $tag $cond $cfg"
}
run=$1
[ -f "$run/meta.json" ] || { log "FAIL ROBUST: no run $run"; exit 1; }
P="--plan_h 10 --plan_k 8 --plan_z 1 --battle_parts $PARTS"
# shellcheck disable=SC2086
pl "$run" none h10k8z1_hit05 $P --plan_hit_prob 0.5
# shellcheck disable=SC2086
pl "$run" none h10k8z1_oppcpu $P --plan_opp_skills runs_v4cpu
pl "$run" ammo1000 off --plan_off --battle_parts "$PARTS" --num_missiles 1000
# shellcheck disable=SC2086
pl "$run" ammo1000 h10k8z1 $P --num_missiles 1000
log "ROBUST $(basename "$run") all checks done"
