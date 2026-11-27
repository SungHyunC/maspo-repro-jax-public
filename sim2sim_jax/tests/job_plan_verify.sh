#!/bin/bash
# Verification of the test-time methods (11-13, user: "지금 이렇게 승률을 올리는게 유의미한 방법들인지 검증해줄래").
# Part a: (V1) the planner on a NEW battle set (seed 778; h10k8z1 was chosen on seed 777 battles) for RLlib-style s3 and
#         public-code s7; (V7) the planner on an MA-PPO commander (is it policy-agnostic?).
# Part b: (V3) the planner's model made wrong on purpose: cannon hit probability 0.5 instead of 0.8, and the opponents
#         assumed to fly another skill library (runs_v4cpu, trained in JSBSim) than they do (runs_v4); (V2) unlimited
#         ammunition for both teams (does the gain rely on the 10-burst rule?); (V5) the 16-commander ensemble and its
#         members on the new battle set.
# Every planned run is paired with --plan_off --battle_parts $PARTS on the same battles and settings. Results: results_v4/plan/,
# results_v4/ensemble/seed778/. usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_plan_verify.sh <a|b>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# 11-13: our 1g slices are shared with other users' jobs (up to 8.7 of 10 GB): no CUDA command buffers, battles in parts
export XLA_FLAGS="--xla_gpu_enable_command_buffer="
PARTS=$(python3 tests/slot_parts.py "$SLOT_GPU" 2>/dev/null || echo 4)       # 4 while other users hold > 3 GB
LOGS=logs_v4; RES=results_v4/plan
mkdir -p "$RES" results_v4/ensemble/seed778
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.1f}/{100*s['draw']:.1f}/{100*s['loss']:.1f} own crash {s['own_crashes_per_ep']:.2f}\")"; }
# 11-15: a planned run needs ~2-4 GB of the slice; when other users hold more than 7 GB of it (our 1g slices are shared),
# put this job back in the queue (second place, so the slot takes the next, lighter job) and leave the slot
roomy() {
  local other; other=$(python3 tests/slot_free.py "$SLOT_GPU" 2>/dev/null || echo 0)
  [ "$other" -le 7000 ] && return 0
  local me="run:bash $0 $*"
  ( flock 9; if [ -s "$LOGS/queue" ]; then
      awk -v me="$me" 'NR==1{print; print me; next} {print}' "$LOGS/queue" > "$LOGS/queue.tmp.$$" \
        && mv "$LOGS/queue.tmp.$$" "$LOGS/queue"; else echo "$me" > "$LOGS/queue"; fi ) 9> "$LOGS/.queue.lock"
  log "plan job $(basename "$0") $* back to the queue: other users hold ${other} MiB of ${SLOT_GPU:0:12}"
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
    && log "VERIFY $tag $cond $cfg (100) 3v3: $(wdl "$out")" || log "FAIL VERIFY $tag $cond $cfg"
}
P="--plan_h 10 --plan_k 8 --plan_z 1 --battle_parts $PARTS"
X=runs_hier_v4x
# shellcheck disable=SC2086
if [ "$1" = a ]; then
  for run in $X/base_maspo_rllib_s3_30M $X/base_maspo_s7_30M; do
    pl "$run" seed778 off --plan_off --battle_parts $PARTS --seed 778
    pl "$run" seed778 h10k8z1 $P --seed 778
  done
  pl $X/base_mappo_rllib_s4_30M none off --plan_off --battle_parts $PARTS
  pl $X/base_mappo_rllib_s4_30M none h10k8z1 $P
else
  pl $X/base_maspo_rllib_s3_30M none h10k8z1_hit05 $P --plan_hit_prob 0.5
  pl $X/base_maspo_rllib_s3_30M none h10k8z1_oppcpu $P --plan_opp_skills runs_v4cpu
  # numerical noise of the pairing: the same commander, only the batch layout changed (pairs with the 1-part run)
  pl $X/base_maspo_rllib_s3_30M none off_parts4 --plan_off --battle_parts 4
  pl $X/base_maspo_rllib_s3_30M ammo1000 off --plan_off --battle_parts $PARTS --num_missiles 1000
  pl $X/base_maspo_rllib_s3_30M ammo1000 h10k8z1 $P --num_missiles 1000
  members="runs_hier_v4/maspo $(for i in 2 3 4 5 6 7 8; do printf "$X/base_maspo_s%s_30M " $i; done)$(for i in 1 2 3 4 5 6 7 8; do printf "$X/base_maspo_rllib_s%s_30M " $i; done)"
  out=results_v4/ensemble/seed778/ALL16_none.json
  [ -f "$out" ] || { CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --ensemble $members \
    --skills runs_v4 --n 3 --episodes 500 --seed 778 --out "$out" >> "$LOGS/ensemble_eval.out" 2>&1 \
    && log "VERIFY ensemble ALL16 seed778: $(wdl "$out")" || log "FAIL VERIFY ensemble seed778"; }
  for m in $members; do
    out=results_v4/ensemble/seed778/member_$(basename "$m").json
    [ -f "$out" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$m" \
      --skills runs_v4 --n 3 --episodes 500 --seed 778 --out "$out" >> "$LOGS/ensemble_eval.out" 2>&1 || log "FAIL VERIFY member $m"
  done
fi
log "plan verify $1 done"
