#!/bin/bash
# Baseline cross-play for the research extensions (11-09): each RLlib-style baseline commander (base_maspo_rllib_s1-8,
# the comparison of tests/job_ext.sh) as blue against the same opponents as tests/job_ext_post.sh (HH1-8, RL1-8 except
# itself, the scripted Table I opponents), 500 battles each (C3 settings) -> results_v4/ext/xp_<tag>.json
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_ext_xp_base.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
X=runs_hier_v4x
mkdir -p results_v4/ext
for b in 1 2 3 4 5 6 7 8; do
  tag=base_maspo_rllib_s${b}_30M
  OPP=(HH1=runs_hier_v4/maspo)
  for i in 2 3 4 5 6 7 8; do OPP+=("HH$i=$X/base_maspo_s${i}_30M"); done
  for i in 1 2 3 4 5 6 7 8; do [ "$i" = "$b" ] || OPP+=("RL$i=$X/base_maspo_rllib_s${i}_30M"); done
  OPP+=(SCR=script)
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/crossplay_jax.py --skills runs_v4 --n 3 --episodes 500 \
    --only_blue NEW --no_diagonal --out "results_v4/ext/xp_$tag.json" "NEW=$X/$tag" "${OPP[@]}" >> "$LOGS/ext_crossplay.out" 2>&1 \
    || log "FAIL EXT baseline crossplay $tag"
done
log "EXT crossplay baseline done (RL s1-s8)"
