#!/bin/bash
# Overfitting check (user 10-22): a commander snapshot under evaluation conditions never looked at during development -
# unseen team sizes (aggressive 4v4, 7v7), unseen opponent mixes (attack-heavy 90/5/5 and engage-heavy 20/70/10 at
# 3v3 and 5v5) and a longer horizon (aggressive 3v3, 2000 commander steps). JAX, 1000 episodes each, JAX v4 skills.
# A job of tests/after_skills.sh (LOGS=logs_v4); finished results are skipped.
# Results: results_v4/fresh_jax_<tag>_<condition>.json (tag = basename of the run dir)
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_fresh_eval.sh <run dir> [<run dir> ...]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")" 2>/dev/null || echo "-"; }
# condition: strategy n horizon
CONDS=("aggr_4v4 aggressive 4 1000" "aggr_7v7 aggressive 7 1000" "attack90_3v3 attack90 3 1000" "attack90_5v5 attack90 5 1000"
       "engage_3v3 engage 3 1000" "engage_5v5 engage 5 1000" "aggr_3v3_h2000 aggressive 3 2000")
rc=0
for run in "$@"; do
  tag=$(basename "$run")
  [ -f "$run/meta.json" ] || { log "FAIL fresh eval: no run $run"; rc=1; continue; }
  line=""
  for c in "${CONDS[@]}"; do
    set -- $c
    out=results_v4/fresh_jax_${tag}_$1.json
    [ -f "$out" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$run" \
      --skills runs_v4 --n "$3" --strategy "$2" --horizon "$4" --episodes 1000 --out "$out" >> "$LOGS/table1_jax.out" 2>&1 \
      || { log "FAIL fresh eval $tag $1"; rc=1; }
    line="$line $1 $(wdl "$out");"
  done
  log "fresh $tag:$line"
done
exit $rc
