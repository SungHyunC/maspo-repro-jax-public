#!/bin/bash
# Learned-opponent cross-play (C3, user 10-27), a job of tests/after_skills.sh: tests/crossplay_jax.py round robin at
# 3v3 (Table I rules, 500 battles per ordered pair, seed 777) of the paper-protocol MA-SPO commanders (HHMARL-style
# s1-s5, RLlib-style s1-s5), D1b (s1-s3), X (3 seeds), MA-MARS, MA-PPO, the always-attack rule and the scripted
# Table I opponents. Shard i of k plays every k-th ordered pair; reruns skip the finished pairs.
# Output: results_v4/crossplay/xp_3v3_<i>of<k>.json
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> [N=3] [EPISODES=500] tests/job_crossplay.sh <i> <k>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
N=${N:-3}; EP=${EPISODES:-500}; i=$1; k=$2
X=runs_hier_v4x
P=(HH1=runs_hier_v4/maspo HH2=$X/base_maspo_s2_30M HH3=$X/base_maspo_s3_30M HH4=$X/base_maspo_s4_30M HH5=$X/base_maspo_s5_30M
   RL1=$X/base_maspo_rllib_s1_30M RL2=$X/base_maspo_rllib_s2_30M RL3=$X/base_maspo_rllib_s3_30M RL4=$X/base_maspo_rllib_s4_30M
   RL5=$X/base_maspo_rllib_s5_30M D1b1=$X/d1b_scratch_s1_30M D1b2=$X/d1b_scratch_s2_30M D1b3=$X/d1b_scratch_s3_30M
   X1=$X/x6_ftA30_35M X2=$X/x8_ftA30_s2_35M X3=$X/x10_ftA30_s3_35M MARS=runs_hier_v4/mamars PPO=$X/base_mappo_s2_30M
   ATK=rule:attack SCR=script)
mkdir -p results_v4/crossplay
out=results_v4/crossplay/xp_${N}v${N}_${i}of${k}.json
log "START C3 crossplay ${N}v${N} shard $i/$k ($EP battles per ordered pair) on ${SLOT_GPU:0:12}"
CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/crossplay_jax.py --skills runs_v4 --n "$N" --episodes "$EP" \
  --shard "$i/$k" --out "$out" "${P[@]}" >> "$LOGS/crossplay_${N}v${N}_$i.out" 2>&1 \
  && log "C3 crossplay ${N}v${N} shard $i/$k done ($(python3 -c "import json; print(len(json.load(open('$out'))['pairs']))") pairs)" \
  || { log "FAIL C3 crossplay ${N}v${N} shard $i/$k"; exit 1; }
