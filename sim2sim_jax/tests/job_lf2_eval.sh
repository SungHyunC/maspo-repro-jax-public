#!/bin/bash
# Commander-env check of the safe-skill arms (C1, tests/job_skill_lf2.sh), a job of tests/after_skills.sh: each arm's
# library takes the fine-tuned skills that exist (runs_v4lf2/<name>_<arm> at STEPS) and the original L4 skills
# (runs_v4) for the rest (symlinks in runs_v4lf2_lib/<arm>), then tests/diag_crash.py (Table I opponents, horizon 1000,
# 1000 episodes, 3v3 and 10v10, crash causes per side) for the always-attack rule, the paper-protocol commander A and
# D1b s1, as tests/job_lf_eval.sh did for LF v1 (both teams fly the same library; the original library's results are
# results_v4/crashdiag/gpu_<commander>_runs_v4_<n>v<n>.json).
# Results: results_v4/crashdiag/gpu_<commander>_lf2lib_<arm>_<tag>_<n>v<n>.json (tag = which skills were replaced)
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> [STEPS=30000000] tests/job_lf2_eval.sh <lf2|lf2alt> [names that must be done]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
STEPS=${STEPS:-30000000}
arm=$1; shift
NAMES="cannon_L4_f16 cannon_L4_A4 track_L4_f16 track_L4_A4 escape_L4_f16 escape_L4_A4"
done1() { python3 -c "import json,sys; sys.exit(0 if json.load(open('runs_v4lf2/$1_$arm/meta.json'))['step'] >= $STEPS else 1)" 2>/dev/null; }
for _ in $(seq 1 600); do ok=1; for n in "$@"; do done1 "$n" || ok=0; done; [ $ok = 1 ] && break; sleep 60; done
for n in "$@"; do done1 "$n" || { log "FAIL LF2 eval $arm: $n not done"; exit 1; }; done
lib=runs_v4lf2_lib/$arm; rm -rf "$lib"; mkdir -p "$lib"; tag=""
for n in $NAMES; do
  if done1 "$n"; then ln -s "../../runs_v4lf2/${n}_$arm" "$lib/$n"; tag="$tag${n:0:1}${n##*_}"; else ln -s "../../runs_v4/$n" "$lib/$n"; fi
done
summ() { python3 -c "
import json; s=json.load(open('$1'))['summary']; c=s['crash']
print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f} own crash {c['own']['crashes_per_ep']:.2f} shot {s['own_shot_per_ep']:.2f} opp crash {c['opp']['crashes_per_ep']:.2f}\")" 2>/dev/null || echo "-"; }
CMDS=("attack --rule attack" "A --jax_run runs_hier_v4/maspo" "D1b_s1 --jax_run runs_hier_v4x/d1b_scratch_s1_30M")
for c in "${CMDS[@]}"; do
  set -- $c; ctag=$1; shift; cargs="$*"
  for n in 3 10; do
    out=results_v4/crashdiag/gpu_${ctag}_lf2lib_${arm}_${tag}_${n}v${n}.json
    [ -f "$out" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/diag_crash.py $cargs --skills "$lib" \
      --n $n --episodes 1000 --out "$out" >> "$LOGS/table1_jax.out" 2>&1 || log "FAIL LF2 eval $ctag $arm ${n}v${n}"
    log "crashdiag LF2 $ctag $arm[$tag] ${n}v${n}: $(summ "$out") | orig $(summ results_v4/crashdiag/gpu_${ctag}_runs_v4_${n}v${n}.json)"
  done
done
log "LF2 eval $arm[$tag] done"
