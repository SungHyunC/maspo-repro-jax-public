#!/bin/bash
# Held-out opponent strategies (validity check V2 extended, 10-19): commander snapshots against opponent mixes besides
# Table I's aggressive 70/20/10 - uniform 1/3 and defensive 10/30/60 (3v3, 5v5; neither used in any targeted training)
# and the paper's training mix 40/40/20 (3v3, 5v5, 10v10). JAX, 1000 episodes each, aggressive Table I comes from the
# training job. A job of tests/after_skills.sh (LOGS=logs_v4); finished results are skipped.
# Results: results_v4/table1heldout_jax_<tag>_<uniform|defensive>_<n>v<n>.json, results_v4/table1mixed_jax_<tag>_<n>v<n>.json
# (tag = basename of the run dir, e.g. d1b_s1_35M)
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_heldout.sh <run dir> [<run dir> ...]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")" 2>/dev/null || echo "-"; }
rc=0
for run in "$@"; do
  tag=$(basename "$run")
  [ -f "$run/meta.json" ] || { log "FAIL held-out: no run $run"; rc=1; continue; }
  line=""
  for st in uniform defensive mixed; do
    sizes="3 5"; [ "$st" = mixed ] && sizes="3 5 10"
    for n in $sizes; do
      if [ "$st" = mixed ]; then out=results_v4/table1mixed_jax_${tag}_${n}v${n}.json
      else out=results_v4/table1heldout_jax_${tag}_${st}_${n}v${n}.json; fi
      [ -f "$out" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$run" \
        --skills runs_v4 --n "$n" --episodes 1000 --strategy "$st" --out "$out" >> "$LOGS/table1_jax.out" 2>&1 \
        || { log "FAIL held-out $tag $st ${n}v${n}"; rc=1; }
      line="$line $st ${n}v${n} $(wdl "$out");"
    done
  done
  log "held-out $tag:$line"
done
exit $rc
