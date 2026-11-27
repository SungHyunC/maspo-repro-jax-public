#!/bin/bash
# The v4 experiment (HHMARL paper_spec4 = v3 + continuous actions) on the GPU slots, end to end:
#   1. the 24-skill curriculum (s2s.pipeline --continuous, 20 envs x 300 steps and 30M steps per level like the v4 CPU
#      run, attack/engage/defend L1 2-14 km behind like v3/v4) into runs_v4, exported to hh_runs_v4 (HHMARL format);
#   2. the commanders MA-SPO, MA-PPO, MA-MARS (tests/after_skills.sh with LOGS=logs_v4, jobs tests/job_commander_v4.sh:
#      2M with a kept copy, then 30M; Table I in JAX and JSBSim) into runs_hier_v4 / results_v4.
# GPU (user 10-12 23:1x): the two 1g.10gb slices plus the 3g and 2g while nobody else uses them; tests/gpu_guard.sh
# (started next to this script) releases a borrowed slice within ~10 s of another user's process appearing on it; the
# job there is stopped and resumes from its last save on another slot; the slice is used again after 30 min free.
# Skills (10-13 fix, same as HHMARL base_paper4.yaml ll_tanh_mean / max_log_std): tanh-bounded Gaussian mean, std <= 1.
# Schedules (10-14 fix 2, same as HHMARL base_paper4.yaml ll_continue_schedules): lr / entropy on the curriculum's
# global step (level n starts at (n-1) x 30M), not restarted per level -> from L2 on lr 1e-5 and no entropy bonus.
# Entropy (10-14 fix 3, same as HHMARL ll_restart_entropy): the entropy schedule alone restarts at every level
# (0.05 -> 0 over its first 3M), lr stays continued.
# Re-running resumes: finished runs are skipped, interrupted ones continue from their last save.
# usage: setsid nohup taskset -c 120-127 tests/run_v4.sh >> logs_v4/run_v4.out 2>&1 < /dev/null &
#        GUARD_LOG=logs_v4/after_skills.log setsid nohup taskset -c 120-127 tests/gpu_guard.sh <run_v4 pid> <3g> <2g> \
#            >> logs_v4/gpu_guard.out 2>&1 < /dev/null &
#        progress: python3 tests/status.py v4
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
mkdir -p logs_v4
export XLA_PYTHON_CLIENT_PREALLOCATE=false
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a logs_v4/after_skills.log; }
A=MIG-847ba8b3-9aff-5628-a4e5-ccce7bdef132; B=MIG-b7907664-3aca-5e01-9af2-e317a81dd7a9   # the two 1g.10gb slices
C=MIG-36948a5e-d3a5-52cb-acab-a42de646a495; D=MIG-ab6ee6af-0b2e-5a8c-a5fd-94b7a1bf8f1f   # 3g, 2g (borrowed)
PER_SLOT=${PER_SLOT:-1}
[ -f logs_v4/queue ] || printf '%s\n' "run:bash tests/job_commander_v4.sh spo maspo" \
  "run:bash tests/job_commander_v4.sh ppo mappo" "run:bash tests/job_commander_v4.sh mars mamars" > logs_v4/queue
log "v4 skills: s2s.pipeline on 1g x2 + borrowed 3g / 2g, $PER_SLOT per slice"
.venv/bin/python -m s2s.pipeline --slots "$A:32-39" "$B:40-47" "$C:32-39" "$D:40-47" --per_slot "$PER_SLOT" \
  --runs "$ROOT/runs_v4" --hh_runs "$ROOT/hh_runs_v4" --logs "$ROOT/logs_v4" --continue_schedules --restart_entropy \
  --extra "--continuous --tanh_mean --max_log_std 0 --num_envs 20 --rollout 300 --l1_spawn all" \
  || { log "v4 skill pipeline failed"; exit 1; }
log "v4 commanders"
LOGS=logs_v4 RUNS=runs_v4 HH=hh_runs_v4 bash tests/after_skills.sh
