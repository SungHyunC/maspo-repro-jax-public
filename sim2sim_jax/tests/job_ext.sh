#!/bin/bash
# Research extensions (11-09, user: "다양한 상대로 다시 학습 ... 지휘관 관측 보강 ... 추가로 시드도 더 진행해줘"), a job of
# tests/after_skills.sh. RLlib-style MA-SPO commanders trained from scratch for 30M commander steps exactly like
# base_maspo_rllib_s1-8 (s2s.train_hier_rl, paper settings), changing only
#   pool     (B1) the opponents: one kind per episode, 1/3 each - a scripted mix drawn from Dirichlet(1,1,1) with Table I's
#            70/20/10 held out (L1 distance >= 0.3), a rule commander with random ranges (attack 2-8 km, defend 1-5 km;
#            the evaluation's 5 / 3 km held out: |att-5| < 1 and |def-3| < 0.75 never drawn), or one of 8 earlier
#            commanders (HHMARL-style s1-s4, RLlib-style s1-s4, greedy; s5-s8 of both are held out for cross-play)
#   obs      (B2) the commander observation: + the situation token (alive shares, bursts left, predicted altitude, map edge)
#   poolobs  both
#   tgt      (B4) the commander's action: option x target (the nearest or the second-nearest alive enemy, the two
#            opponent tokens of its observation); the skills observe the chosen target (paper opponents, paper obs)
# Table I 3v3 every 5M (3v3 / 5v5 / 10v10 at 30M), then tests/job_ext_post.sh on the 30M snapshot. Resumes from saves.
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_ext.sh <pool|obs|poolobs|tgt> <seed>
set -u
cd "$(dirname "$0")/.."
arm=$1; seed=$2
X=runs_hier_v4x
LEAGUE="runs_hier_v4/maspo $X/base_maspo_s2_30M $X/base_maspo_s3_30M $X/base_maspo_s4_30M $X/base_maspo_rllib_s1_30M \
$X/base_maspo_rllib_s2_30M $X/base_maspo_rllib_s3_30M $X/base_maspo_rllib_s4_30M"
POOL="--opp_pool 1 1 1 --opp_mix_alpha 1 1 1 --opp_mix_exclude 0.7 0.2 0.1 0.3 --rule_att_range 2 8 --rule_def_range 1 5 \
--rule_exclude 5 3 1 0.75 --league $LEAGUE"
case $arm in
  pool) flags=$POOL ;;
  obs) flags="--obs_aug" ;;
  poolobs) flags="$POOL --obs_aug" ;;
  tgt) flags="--target_select" ;;
  *) echo "unknown arm $arm"; exit 2 ;;
esac
name=ext_${arm}_s$seed
# shellcheck disable=SC2086
STAGES='5000000:3 10000000:3 15000000:3 20000000:3 25000000:3 30000000:3,5,10' \
  bash tests/job_commander_v4rl.sh "$name" spo --seed "$seed" $flags || exit 1
bash tests/job_ext_post.sh "$X/${name}_30M"
