#!/bin/bash
# Option-choice conditions (A2, 10-28), a job of tests/after_skills.sh: tests/option_conditions_jax.py (Table I protocol,
# 3v3, 500 episodes) for the commanders of the cross-play set. Results: results_v4/optcond/<tag>_3v3.{npz,json}
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
X=runs_hier_v4x
C=(HH1=runs_hier_v4/maspo HH2=$X/base_maspo_s2_30M HH3=$X/base_maspo_s3_30M HH4=$X/base_maspo_s4_30M HH5=$X/base_maspo_s5_30M
   RL1=$X/base_maspo_rllib_s1_30M RL2=$X/base_maspo_rllib_s2_30M RL3=$X/base_maspo_rllib_s3_30M RL4=$X/base_maspo_rllib_s4_30M
   RL5=$X/base_maspo_rllib_s5_30M D1b1=$X/d1b_scratch_s1_30M D1b2=$X/d1b_scratch_s2_30M D1b3=$X/d1b_scratch_s3_30M
   X1=$X/x6_ftA30_35M MARS=runs_hier_v4/mamars PPO=$X/base_mappo_s2_30M ATK=rule:attack)
mkdir -p results_v4/optcond
log "START option conditions (${#C[@]} commanders, 3v3) on ${SLOT_GPU:0:12}"
for c in "${C[@]}"; do
  tag=${c%%=*}; spec=${c#*=}; out=results_v4/optcond/${tag}_3v3.npz
  [ -f "${out%.npz}.json" ] && continue
  if [ "$spec" = rule:attack ]; then a="--rule attack"; else a="--jax_run $spec"; fi
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/option_conditions_jax.py $a --skills runs_v4 --n 3 \
    --episodes 500 --out "$out" >> "$LOGS/optcond.out" 2>&1 || log "FAIL option conditions $tag"
done
log "option conditions done ($(ls results_v4/optcond/*_3v3.json 2>/dev/null | wc -l) commanders)"
