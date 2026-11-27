#!/bin/bash
# Audit 10-22 measurements, a job of tests/after_skills.sh (LOGS=logs_v4). N1: the skills' relative-position
# normalization under the commander (80 km map vs the 50 km skill map, --skill_rel_map_km 50); N2: the 10 cannon bursts
# per aircraft (--num_missiles 1000 = practically unlimited). Commanders: always-attack rule, A (paper protocol 30M) and
# D1b from scratch s1; Table I opponents (aggressive 70/20/10, horizon 1000), 3v3 and 10v10, 1000 episodes, JAX v4
# skills. The "base" rows must reproduce the earlier Table I results (same seed). Finished results are skipped.
# Results: results_v4/measure_<commander>_<condition>_<n>v<n>.json
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
summ() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f} bursts {s['bursts_used_own_per_ep']:.1f} empty {100*s['own_empty_frac']:.0f}% crash {s['own_crashes_per_ep']:.2f}\")" 2>/dev/null || echo "-"; }
CMDS=("attack --rule attack" "A --jax_run runs_hier_v4/maspo" "D1b_s1 --jax_run runs_hier_v4x/d1b_scratch_s1_30M")
CONDS=("base" "rel50 --skill_rel_map_km 50" "ammo1000 --num_missiles 1000" "rel50_ammo1000 --skill_rel_map_km 50 --num_missiles 1000")
rc=0
for c in "${CMDS[@]}"; do
  set -- $c; ctag=$1; shift; cargs="$*"
  for d in "${CONDS[@]}"; do
    set -- $d; dtag=$1; shift; dargs="$*"
    for n in 3 10; do
      out=results_v4/measure_${ctag}_${dtag}_${n}v${n}.json
      if [ ! -f "$out" ]; then
        CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py $cargs $dargs --skills runs_v4 \
          --n $n --strategy aggressive --horizon 1000 --episodes 1000 --out "$out" >> "$LOGS/table1_jax.out" 2>&1 \
          || { log "FAIL measure $ctag $dtag ${n}v${n}"; rc=1; continue; }
      fi
      log "measure $ctag $dtag ${n}v${n}: $(summ "$out")"
    done
  done
done
exit $rc
