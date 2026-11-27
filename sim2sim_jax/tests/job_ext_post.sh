#!/bin/bash
# Evaluations of a finished research-extension commander (11-09, tests/job_ext.sh) beyond its Table I stages:
#  1. the paired 500-battle protocol of tests/job_improve_eval.sh (part X): none, shield_own, safe_shield, condopp (the
#     rule commander at 5 / 3 km as opponent: held out of the pool), condopp_shield -> results_v4/improve/<cond>_<tag>_3v3.json
#  2. held-out mixes, fresh conditions, unlimited ammunition: tests/job_heldout.sh, tests/job_fresh_eval.sh,
#     tests/job_ammo_eval.sh 1000 (for a pool commander the mixes are inside its training range; 4v4, 7v7, h2000 are not)
#  3. cross-play as blue against the 16 paper-protocol commanders (league s1-s4 of both styles, held-out s5-s8) and the
#     scripted Table I opponents, 500 battles each (C3 settings) -> results_v4/ext/xp_<tag>.json (no self-play pair)
#  4. JSBSim Table I (tests/job_jsbsim_verify.sh; the token is mirrored in HHMARL by tests/eval_hier_jsbsim.py, checked
#     in lock-step with PARITY_AUG=1 tests/parity_hier.py: 0 mismatched steps, obs diff <= 6e-6)
# usage: SLOT_GPU=<uuid> SLOT_CPUS=<cores> tests/job_ext_post.sh <run dir> [<run dir> ...]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
X=runs_hier_v4x
OPP=(HH1=runs_hier_v4/maspo)
for i in 2 3 4 5 6 7 8; do OPP+=("HH$i=$X/base_maspo_s${i}_30M"); done
for i in 1 2 3 4 5 6 7 8; do OPP+=("RL$i=$X/base_maspo_rllib_s${i}_30M"); done
OPP+=(SCR=script)
mkdir -p results_v4/ext
for run in "$@"; do
  tag=$(basename "$run")
  [ -f "$run/meta.json" ] || { log "FAIL ext post: no run $run"; continue; }
  bash tests/job_improve_eval.sh 500 X "$run"
  bash tests/job_heldout.sh "$run"
  bash tests/job_fresh_eval.sh "$run"
  bash tests/job_ammo_eval.sh 1000 "$run"
  out=results_v4/ext/xp_$tag.json
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/crossplay_jax.py --skills runs_v4 --n 3 --episodes 500 \
    --only_blue NEW --no_diagonal --out "$out" "NEW=$run" "${OPP[@]}" >> "$LOGS/ext_crossplay.out" 2>&1 \
    && log "EXT crossplay $tag done: $(python3 -c "
import json; p=json.load(open('$out'))['pairs']
ho=[v['win'] for k,v in p.items() if k.split('|')[1][2:] in '5678' and k.split('|')[1][:2] in ('HH','RL')]
lg=[v['win'] for k,v in p.items() if k.split('|')[1][2:] in '1234' and k.split('|')[1][:2] in ('HH','RL')]
print(f'win vs held-out {100*sum(ho)/max(1,len(ho)):.1f}% ({len(ho)}), vs league {100*sum(lg)/max(1,len(lg)):.1f}% ({len(lg)}), vs script {100*p.get(\"NEW|SCR\",{}).get(\"win\",float(\"nan\")):.1f}%')")" \
    || log "FAIL EXT crossplay $tag"
  bash tests/job_jsbsim_verify.sh "$run"     # a situation-token commander: eval_hier_jsbsim mirrors the token (11-09)
done
