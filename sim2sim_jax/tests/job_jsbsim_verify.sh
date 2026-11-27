#!/bin/bash
# JSBSim verification of a JAX-trained commander on the JAX v4 skills: export to hh_runs_v4/hier_<tag> and queue its
# JSBSim Table I (tests/jsbsim_table1.sh, 300/200/100 episodes, one JSBSim evaluation at a time on cores 112-119) in the
# background, so the GPU slot of the calling job is free at once. Results: results_v4/table1_jsbsim_x_<tag>_<n>v<n>.json.
# usage: tests/job_jsbsim_verify.sh <run dir (snapshot)> [<run dir> ...]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
for run in "$@"; do
  tag=$(basename "$run")
  [ -f "$run/meta.json" ] || { log "FAIL jsbsim verify: no run $run"; continue; }
  CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$run', 'hh_runs_v4', 'hier_$tag')" \
    >> "$LOGS/table1_jsbsim.out" 2>&1 || { log "FAIL export $tag"; continue; }
  CUDA_VISIBLE_DEVICES= RUNS=hh_runs_v4 CFG=paper4 RES=results_v4 LOGS=$LOGS setsid nohup bash tests/jsbsim_table1.sh hier \
    "hier_$tag" "x_$tag" >> "$LOGS/table1_jsbsim.out" 2>&1 < /dev/null 9>&- &
  log "JSBSim Table I of $tag queued"
done
