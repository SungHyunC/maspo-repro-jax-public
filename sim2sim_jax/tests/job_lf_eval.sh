#!/bin/bash
# Commander-env check of the long-flight (LF) skill library runs_v4lf (tests/job_skill_lf.sh), a job of
# tests/after_skills.sh: tests/diag_crash.py (Table I opponents, horizon 1000, 1000 episodes, 3v3 and 10v10; crash causes
# per side) for the always-attack rule, the paper-protocol commander A and D1b s1, with the original library (runs_v4)
# and the LF library (both teams fly the same library). Waits until all six LF skills are done (STEPS).
# Results: results_v4/crashdiag/gpu_<commander>_<lib>_<n>v<n>.json
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
STEPS=${STEPS:-10000000}
NAMES="cannon_L4_f16 cannon_L4_A4 track_L4_f16 track_L4_A4 escape_L4_f16 escape_L4_A4"
done6() { for n in $NAMES; do python3 -c "import json,sys; sys.exit(0 if json.load(open('runs_v4lf/$n/meta.json'))['step'] >= $STEPS else 1)" 2>/dev/null || return 1; done; }
for _ in $(seq 1 480); do done6 && break; sleep 60; done
done6 || { log "FAIL LF eval: LF skills not done"; exit 1; }
summ() { python3 -c "
import json; s=json.load(open('$1'))['summary']; c=s['crash']
print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f} own crash {c['own']['crashes_per_ep']:.2f} shot {s['own_shot_per_ep']:.2f} opp crash {c['opp']['crashes_per_ep']:.2f}\")" 2>/dev/null || echo "-"; }
CMDS=("attack --rule attack" "A --jax_run runs_hier_v4/maspo" "D1b_s1 --jax_run runs_hier_v4x/d1b_scratch_s1_30M")
for c in "${CMDS[@]}"; do
  set -- $c; ctag=$1; shift; cargs="$*"
  for lib in runs_v4 runs_v4lf; do
    for n in 3 10; do
      out=results_v4/crashdiag/gpu_${ctag}_${lib}_${n}v${n}.json
      [ -f "$out" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/diag_crash.py $cargs --skills $lib \
        --n $n --episodes 1000 --out "$out" >> "$LOGS/table1_jax.out" 2>&1 || log "FAIL LF eval $ctag $lib ${n}v${n}"
      log "crashdiag $ctag $lib ${n}v${n}: $(summ "$out")"
    done
  done
done
