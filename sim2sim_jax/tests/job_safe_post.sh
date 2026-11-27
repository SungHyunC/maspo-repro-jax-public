#!/bin/bash
# C1 phase 2 (10-28): crash diagnosis of a commander trained on a safe-skill library, both teams flying that library
# (tests/diag_crash.py, Table I opponents, horizon 1000, 1000 episodes, 3v3 and 10v10), a job of tests/after_skills.sh.
# Results: results_v4/crashdiag/gpu_safe_<tag>_<n>v<n>.json; usage: tests/job_safe_post.sh <run dir> <skill lib> <tag>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
run=$1; lib=$2; tag=$3
summ() { python3 -c "
import json; s=json.load(open('$1'))['summary']; c=s['crash']
print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f} own crash {c['own']['crashes_per_ep']:.2f} shot {s['own_shot_per_ep']:.2f} opp crash {c['opp']['crashes_per_ep']:.2f}\")" 2>/dev/null || echo "-"; }
for n in 3 10; do
  out=results_v4/crashdiag/gpu_safe_${tag}_${n}v${n}.json
  [ -f "$out" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/diag_crash.py --jax_run "$run" --skills "$lib" \
    --n $n --episodes 1000 --out "$out" >> "$LOGS/table1_jax.out" 2>&1 || log "FAIL safe crashdiag $tag ${n}v${n}"
  log "crashdiag SAFE $tag ${n}v${n}: $(summ "$out")"
done
log "safe post $tag done"
