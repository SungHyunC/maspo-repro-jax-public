#!/bin/bash
# Audit 10-22 follow-up (N2, user "추가실험 진행해줘"): Table I (aggressive 70/20/10, horizon 1000, 1000 episodes,
# 3/5/10-vs-n, JAX v4 skills) with a given number of cannon bursts per aircraft for both teams (1000 = practically
# unlimited; HHMARL and every Table I so far: 10). A job of tests/after_skills.sh (LOGS=logs_v4); finished results skipped.
# Results: results_v4/ammo<bursts>_jax_<tag>_<n>v<n>.json (tag = basename of the run dir, or attack_rule)
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_ammo_eval.sh <bursts> <run dir | rule:attack> [...]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
wdl() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")" 2>/dev/null || echo "-"; }
bursts=$1; shift
rc=0
for c in "$@"; do
  if [ "$c" = rule:attack ]; then
    tag=attack_rule; cargs="--rule attack"
  else
    tag=$(basename "$c"); cargs="--jax_run $c"
    [ -f "$c/meta.json" ] || { log "FAIL ammo eval: no run $c"; rc=1; continue; }
  fi
  line=""
  for n in 3 5 10; do
    out=results_v4/ammo${bursts}_jax_${tag}_${n}v${n}.json
    [ -f "$out" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py $cargs --skills runs_v4 \
      --n $n --strategy aggressive --horizon 1000 --episodes 1000 --num_missiles "$bursts" --out "$out" \
      >> "$LOGS/table1_jax.out" 2>&1 || { log "FAIL ammo eval $tag ${n}v${n}"; rc=1; }
    line="$line ${n}v${n} $(wdl "$out");"
  done
  log "ammo$bursts $tag:$line"
done
exit $rc
