#!/bin/bash
# Stage 2 of the crash work (11-01): a commander trained with the safety shield on our team (tests/job_commander_v4rl.sh
# ... --shield own, stage evaluations with EVAL_ARGS='--shield own'). Here: the same commander without the shield
# (Table I 3v3 / 5v5 / 10v10), and with the shield against the conditional opponent and with the hybrid leader (3v3),
# 1000 episodes each, a job of tests/after_skills.sh.
# usage: tests/job_stage2_post.sh <run dir>        results: results_v4/improve/stage2_<cond>_<tag>_<n>v<n>.json
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
RES=results_v4/improve
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
run=$1; tag=$(basename "$run")
ev() {  # cond n extra-args...
  local cond=$1 n=$2; shift 2
  local res=$RES/stage2_${cond}_${tag}_${n}v${n}.json
  [ -f "$res" ] && return 0
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$run" --skills runs_v4 \
    --n "$n" --episodes 1000 "$@" --out "$res" >> "$LOGS/improve_eval.out" 2>&1 \
    && log "STAGE2 $cond $tag ${n}v${n}: $(python3 -c "import json; s=json.load(open('$res'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f} own crash {s['own_crashes_per_ep']:.2f}\")")" \
    || log "FAIL STAGE2 $cond $tag ${n}v${n}"
}
for n in 3 5 10; do ev noshield $n; done
ev condopp_shield 3 --shield own --rule_teams opp
ev hybrid_shield 3 --shield own --threat_defend --gate_km 4
log "stage2 post $tag done"
