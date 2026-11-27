#!/bin/bash
# JSBSim check of the safety shield (11-01): Table I (300 / 200 / 100 battles for 3 / 5 / 10-vs-n, the same seeds as the
# stored JSBSim Table I without the shield, so the comparison is paired) of exported commanders with the shield on our
# team (tests/eval_hier_jsbsim.py --shield own), one JSBSim evaluation at a time on cores 112-119 (shared flock).
# usage: tests/job_jsbsim_shield.sh <n> <tag> [<tag> ...]     (policy hh_runs_v4/hier_<tag>)
# results: results_v4/table1_jsbsim_shield_<tag>_<n>v<n>.json
set -u
cd "$(dirname "$0")/.."
LOGS=logs_v4; RES=results_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
n=$1; shift
case $n in 3) E=300 ;; 5) E=200 ;; 10) E=100 ;; esac
for tag in "$@"; do
  res=$RES/table1_jsbsim_shield_${tag}_${n}v${n}.json
  [ -f "$res" ] && continue
  CUDA_VISIBLE_DEVICES= flock logs/.jsbsim_eval.lock taskset -c 112-119 .venv/bin/python tests/eval_hier_jsbsim.py \
    --mode hier --runs_dir hh_runs_v4 --policy "hier_$tag" --n "$n" --episodes $E --workers 8 --config_set paper4 \
    --shield own --out "$res" >> "$LOGS/table1_jsbsim.out" 2>&1 \
    && log "JSBSim shield $tag ${n}v${n}: $(python3 -c "import json; s=json.load(open('$res'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f} shield {s['shield_s_own']:.1f}s\")")" \
    || log "FAIL JSBSim shield $tag ${n}v${n}"
done
log "JSBSim shield ${n}v${n} done ($# commanders)"
