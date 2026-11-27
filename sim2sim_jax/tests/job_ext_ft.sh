#!/bin/bash
# Research extension B1, fine-tuning form (11-10): the from-scratch opponent-pool runs (tests/job_ext.sh pool / poolobs,
# paper settings) stayed passive at 5M (Table I 3v3 26 %, self-crashes 2.2 per battle, mostly off the map). Here an
# RLlib-style baseline commander (base_maspo_rllib_s<seed>_30M) continues training for +10M commander steps (the D1b /
# V1 fine-tuning recipe: schedules continue, lr 1e-5, no entropy bonus), paired by seed:
#   pool  against the opponent pool of tests/job_ext.sh (Table I's mix and the 5 / 3 km rule held out; league HH1-4,
#         RL1-4)
#   ctrl  against the paper's training opponents (40 / 40 / 20 scripted mix): the same extra budget, no pool
#   poolh / ctrlh (11-10)  the same pair with battle-length training: horizon 1000 commander steps, team reward
#         +-10 for a win / loss and -5 for a draw, and the cannon-burst limit drawn per battle from 5, 10, 20, 50, 1000
#         (the D1b / C2 settings; the ammunition draw keeps waiting out the opponents' bursts from paying). The pool
#         run of seed 1 at the paper's 150-s episodes only matched its starting commander on the gated opponent and in
#         cross-play (better in 150-s training episodes, not in 1000-step battles).
# Table I 3v3 at 35M, 3v3 / 5v5 / 10v10 at 40M, then tests/job_ext_post.sh on the 40M snapshot.
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_ext_ft.sh <pool|ctrl|poolh|ctrlh> <seed>
set -u
cd "$(dirname "$0")/.."
arm=$1; seed=$2
X=runs_hier_v4x
LEAGUE="runs_hier_v4/maspo $X/base_maspo_s2_30M $X/base_maspo_s3_30M $X/base_maspo_s4_30M $X/base_maspo_rllib_s1_30M \
$X/base_maspo_rllib_s2_30M $X/base_maspo_rllib_s3_30M $X/base_maspo_rllib_s4_30M"
LONG="--horizon 1000 --win_reward 10 --draw_penalty 5 --ammo_choices 5 10 20 50 1000"
case $arm in
  pool) flags="--opp_pool 1 1 1 --opp_mix_alpha 1 1 1 --opp_mix_exclude 0.7 0.2 0.1 0.3 --rule_att_range 2 8 --rule_def_range 1 5 \
--rule_exclude 5 3 1 0.75 --league $LEAGUE" ;;
  ctrl) flags="" ;;
  poolh) flags="--opp_pool 1 1 1 --opp_mix_alpha 1 1 1 --opp_mix_exclude 0.7 0.2 0.1 0.3 --rule_att_range 2 8 --rule_def_range 1 5 \
--rule_exclude 5 3 1 0.75 --league $LEAGUE $LONG" ;;
  ctrlh) flags="$LONG" ;;
  *) echo "unknown arm $arm"; exit 2 ;;
esac
name=ext_ft${arm}_s$seed
src=$X/base_maspo_rllib_s${seed}_30M
if [ ! -f "$X/$name/meta.json" ]; then        # start: a copy of the 30M baseline (its optimizer state, step, KL coefficient)
  [ -f "$src/meta.json" ] || { echo "no $src"; exit 1; }
  rm -rf "$X/$name.tmp$$" && cp -r "$src" "$X/$name.tmp$$" && echo "$src" > "$X/$name.tmp$$/ft_from.txt" \
    && mv "$X/$name.tmp$$" "$X/$name"
fi
# shellcheck disable=SC2086
STAGES='35000000:3 40000000:3,5,10' bash tests/job_commander_v4rl.sh "$name" spo --seed "$seed" $flags || exit 1
bash tests/job_ext_post.sh "$X/${name}_40M"
