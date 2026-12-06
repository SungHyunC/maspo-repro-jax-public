#!/bin/bash
# Gap filling (12-02): the cross-play league of 10-27 (tests/job_crossplay.sh: 20 participants with a single MA-PPO, the
# public-code s2) with four more MA-PPO commanders: public-code s1 / s3 and RLlib-style s1 / s2. Only the ordered pairs
# that involve a new participant are played (--involving; the league's 400 pairs are not replayed), same rules: 3v3,
# Table I conditions, 500 battles per ordered pair, seed 777, self-play pairs included. A job of tests/after_skills.sh.
# Output: results_v4/crossplay/xp_3v3_ppo4_<i>of<k>.json (the league's own files stay as they are)
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> [EPISODES=500] tests/job_crossplay_ppo.sh <i> <k>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
N=3; EP=${EPISODES:-500}; i=$1; k=$2
X=runs_hier_v4x
P=(HH1=runs_hier_v4/maspo HH2=$X/base_maspo_s2_30M HH3=$X/base_maspo_s3_30M HH4=$X/base_maspo_s4_30M HH5=$X/base_maspo_s5_30M
   RL1=$X/base_maspo_rllib_s1_30M RL2=$X/base_maspo_rllib_s2_30M RL3=$X/base_maspo_rllib_s3_30M RL4=$X/base_maspo_rllib_s4_30M
   RL5=$X/base_maspo_rllib_s5_30M D1b1=$X/d1b_scratch_s1_30M D1b2=$X/d1b_scratch_s2_30M D1b3=$X/d1b_scratch_s3_30M
   X1=$X/x6_ftA30_35M X2=$X/x8_ftA30_s2_35M X3=$X/x10_ftA30_s3_35M MARS=runs_hier_v4/mamars PPO=$X/base_mappo_s2_30M
   ATK=rule:attack SCR=script
   PPO1=$X/base_mappo_s1_30M PPO3=$X/base_mappo_s3_30M PPOR1=$X/base_mappo_rllib_s1_30M PPOR2=$X/base_mappo_rllib_s2_30M)
NEW=PPO1,PPO3,PPOR1,PPOR2
mkdir -p results_v4/crossplay
out=results_v4/crossplay/xp_${N}v${N}_ppo4_${i}of${k}.json
log "START crossplay +MA-PPO ${N}v${N} shard $i/$k ($EP battles per ordered pair) on ${SLOT_GPU:0:12}"
CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/crossplay_jax.py --skills runs_v4 --n "$N" --episodes "$EP" \
  --shard "$i/$k" --involving "$NEW" --out "$out" "${P[@]}" >> "$LOGS/crossplay_ppo4_$i.out" 2>&1 \
  && log "crossplay +MA-PPO ${N}v${N} shard $i/$k done ($(python3 -c "import json; print(len(json.load(open('$out'))['pairs']))") pairs)" \
  || { log "FAIL crossplay +MA-PPO ${N}v${N} shard $i/$k"; exit 1; }
