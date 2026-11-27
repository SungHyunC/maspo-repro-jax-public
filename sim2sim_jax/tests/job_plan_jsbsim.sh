#!/bin/bash
# Test-time rollout planning with JSBSim as the real world (11-20): Table I 3v3 battles of one exported commander in
# HHMARL's JSBSim env (tests/eval_hier_jsbsim.py battles, seeds 100000..), the commander's options replaced at every
# decision by the JAX planner's choice on a copy of the JSBSim state (tests/plan_hier_jsbsim.py, h10k8z1 = --plan_h 10
# --plan_k 8 --plan_z 1, no critic, plan_seed 4242, opponent model 40/40/20), paired with --plan_off on the same battles
# (the commander's own options through the same path; must reproduce the stored JSBSim Table I battles, --compare).
# The planner runs on $SLOT_GPU, the JSBSim worker processes on $SLOT_CPUS; the off run needs no GPU (JAX on CPU, ~10 min).
# Results: results_v4/plan_jsbsim/<tag>_<off|h10k8z1>_<episodes>_3v3.json, log lines "PLANJSB ..." in logs_v4/after_skills.log,
# progress in logs_v4/plan_jsbsim.out. A stopped job (slice released / requeued) resumes: the finished battles are kept in
# <result>.partial.jsonl. Compiled planners are kept in .jax_cache_plan_jsbsim (the same for every commander).
# usage: SLOT_GPU=<MIG uuid> SLOT_CPUS=<cores> tests/job_plan_jsbsim.sh <hh run dir, e.g. hh_runs_v4/hier_base_maspo_rllib_s3_30M> [episodes]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# 11-13: our 1g slices are shared with other users' jobs: no CUDA command buffers (as tests/job_plan_16.sh)
export XLA_FLAGS="--xla_gpu_enable_command_buffer="
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1        # torch in the JSBSim workers (one thread each)
LOGS=logs_v4; RES=results_v4/plan_jsbsim
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 - "$1" << 'EOF'
import json, sys
s = json.load(open(sys.argv[1]))["summary"]
c, off = s.get("compare"), s["plan"]["off"]
nan = float("nan")
txt = (f"{100 * s.get('win', nan):.1f}/{100 * s.get('draw', nan):.1f}/{100 * s.get('loss', nan):.1f} "
       f"own crash {s['own_crashes_per_ep']:.2f}")
if not off:
    txt += f" changed {100 * s['changed_share']:.1f}%"
if c and off:
    txt += f", identical to the stored JSBSim battles {c['identical']}/{c['paired']}"
elif c:
    txt += f", stored JSBSim win on the same battles {100 * c['ref_win']:.0f}% (McNemar p={c['mcnemar_exact_p']:.2g})"
if s.get("unfinished"):
    txt += f", {s['unfinished']} unfinished"
print(txt + f" ({s['timing']['wall_s'] / 60:.0f} min)")
EOF
}
# tests/job_plan_16.sh roomy(): a planned run needs ~2-4 GB of the slice; when less than 2.7 GB of it are left for us
# (6.7 GB on a borrowed slice: keep 3 GB for the other users), put this job back in the queue (second place) and leave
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
run=${1%/}; E=${2:-100}
pol=$(basename "$run"); tag=${pol#hier_}
[ -f "$run/checkpoint.pt" ] || { log "FAIL PLANJSB $tag: no $run/checkpoint.pt"; exit 1; }
ref=results_v4/table1_jsbsim_x_${tag}_3v3.json
cmp=(); [ -f "$ref" ] && cmp=(--compare "$ref")
# 11-20 fix: nproc honours OMP_NUM_THREADS (exported as 1 above), which gave 1 worker; count the slot cores without it.
# At most 6 workers: the slot's 8 cores are shared with the training job of the other slot on the same core range.
NW=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT taskset -c "$SLOT_CPUS" nproc 2>/dev/null || echo 8)
[ "$NW" -gt 6 ] && NW=6
# 1. the commander's own options (JAX on CPU: no GPU needed), paired baseline and reproduction check
out=$RES/${tag}_off_${E}_3v3.json
if [ ! -f "$out" ]; then
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c "$SLOT_CPUS" $PY tests/plan_hier_jsbsim.py --policy "$run" --n 3 \
    --episodes "$E" --plan_off --workers "$NW" --max_batch 64 --min_batch 8 "${cmp[@]}" --out "$out" >> "$LOGS/plan_jsbsim.out" 2>&1 \
    && log "PLANJSB $tag off ($E) 3v3: $(wdl "$out")" || log "FAIL PLANJSB $tag off ($E)"
fi
# 2. the planner h10k8z1 on the GPU; all battles in flight at once (one planner batch) unless other users hold the slice
out=$RES/${tag}_h10k8z1_${E}_3v3.json
[ -f "$out" ] && exit 0
roomy "$@"
PARTS=$(python3 tests/slot_parts.py "$SLOT_GPU" 2>/dev/null || echo 4)       # 4 while less than 6.7 GB are left for us
MB=$(( (E + PARTS - 1) / PARTS ))
# (the compiled planner does not hold the commander's weights: the cache serves every commander of the same batch sizes)
CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/plan_hier_jsbsim.py --policy "$run" --n 3 --episodes "$E" \
  --plan_h 10 --plan_k 8 --plan_z 1 --plan_seed 4242 --workers "$NW" --max_batch "$MB" --min_batch 8 "${cmp[@]}" \
  --jax_cache .jax_cache_plan_jsbsim --out "$out" >> "$LOGS/plan_jsbsim.out" 2>&1 \
  && log "PLANJSB $tag h10k8z1 ($E) 3v3: $(wdl "$out")" || log "FAIL PLANJSB $tag h10k8z1 ($E)"
