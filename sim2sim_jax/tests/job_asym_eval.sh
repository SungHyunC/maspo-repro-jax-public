#!/bin/bash
# Asymmetric battles (user 10-30: 1v1, 1v2, ..., 2v1, 2v3 ...): Table I protocol (aggressive opponents, horizon 1000,
# ten bursts) with n_blue learning aircraft vs n_red scripted ones, for commanders trained only in 3v3.
# Results: results_v4/asym/asym_<tag>_<nb>v<nr>.json (finished ones are skipped).
# usage: SLOT_GPU=... SLOT_CPUS=... tests/job_asym_eval.sh <episodes> <run dir> [<run dir> ...]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4; RES=results_v4/asym
mkdir -p "$RES"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
E=$1; shift
for run in "$@"; do
  tag=$(basename "$run")
  for nb in 1 2 3; do
    for nr in 1 2 3 4 5; do
      res=$RES/asym_${tag}_${nb}v${nr}.json
      [ -f "$res" ] && continue
      CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$run" --skills runs_v4 \
        --n_blue $nb --n_red $nr --episodes "$E" --out "$res" >> "$LOGS/asym_eval.out" 2>&1 \
        && log "ASYM $tag ${nb}v${nr}: $(python3 -c "import json; s=json.load(open('$res'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")")" \
        || log "FAIL ASYM $tag ${nb}v${nr}"
    done
  done
done
log "asym eval done"
