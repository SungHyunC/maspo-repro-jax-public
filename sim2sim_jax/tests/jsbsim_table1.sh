#!/bin/bash
# JSBSim transfer check of Table I for one exported policy: 300 / 200 / 100 episodes for 3 / 5 / 10-vs-n on 8 workers
# (cores 112-119), one evaluation at a time (flock, shared by v3 and v4). Finished results are skipped.
# usage: [RUNS=hh_runs] [CFG=paper3] [RES=results] [LOGS=logs] tests/jsbsim_table1.sh <hier|flat> <policy dir> <name>
#   RUNS: runs dir holding the policy and its L4 skills; CFG: HHMARL config set (paper4 = v4 continuous skills);
#   RES / LOGS: where results and the event log go
set -u
cd "$(dirname "$0")/.."
RUNS=${RUNS:-hh_runs}; CFG=${CFG:-paper3}; RES=${RES:-results}; LOGS=${LOGS:-logs}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
mode=$1; policy=$2; name=$3
mkdir -p "$RES"
for n in 3 5 10; do
  case $n in 3) E=300 ;; 5) E=200 ;; 10) E=100 ;; esac
  res=$RES/table1_jsbsim_${name}_${n}v${n}.json
  [ -f "$res" ] && continue
  CUDA_VISIBLE_DEVICES= flock logs/.jsbsim_eval.lock taskset -c 112-119 .venv/bin/python tests/eval_hier_jsbsim.py \
    --mode "$mode" --runs_dir "$RUNS" --policy "$policy" --n $n --episodes $E --workers 8 --config_set "$CFG" \
    --out "$res" && log "JSBSim Table I $name ${n}v${n} done" || log "FAIL JSBSim Table I $name ${n}v${n}"
done
