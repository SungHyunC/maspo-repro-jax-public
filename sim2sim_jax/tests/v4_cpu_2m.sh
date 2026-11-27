#!/bin/bash
# The v4 CPU (HHMARL / JSBSim) commanders train straight to 30M commander steps. This keeps a copy of each one's first
# checkpoint at >= 2M commander steps (the comparison point with the GPU commanders' 2M copies and the 2M v3
# commanders) as runs_spec4/hier_spec_f16_A4_<algo>_2M and evaluates it in JSBSim (Table I, tests/jsbsim_table1.sh,
# paper4, results_v4/table1_jsbsim_cpu_<algo>_2M_*, detached). Checks every 2 minutes; ends when all three are copied.
# usage: setsid nohup taskset -c 120-127 tests/v4_cpu_2m.sh >> logs_v4/v4_cpu_2m.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
RUNS=$(cd ../HHMARL_AirCombat && pwd -P)/runs_spec4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a logs_v4/after_skills.log; }
step_of() { .venv/bin/python -c "import torch; print(torch.load('$1', map_location='cpu', weights_only=False)['step'])" \
            2>/dev/null || echo 0; }
mkdir -p logs_v4 results_v4
pending="maspo mappo mamars"
while [ -n "$pending" ]; do
  left=""
  for a in $pending; do
    src=$RUNS/hier_spec_f16_A4_$a; dst=${src}_2M
    if [ "$(step_of "$src/checkpoint.pt")" -lt 2000000 ]; then left="$left $a"; continue; fi
    mkdir -p "$dst" && cp "$src/checkpoint.pt" "$dst/checkpoint.pt.tmp" && mv "$dst/checkpoint.pt.tmp" "$dst/checkpoint.pt" \
      || { log "FAIL copy of the CPU commander $a"; left="$left $a"; continue; }
    log "CPU commander $a: kept its checkpoint at step $(step_of "$dst/checkpoint.pt") as $(basename "$dst")"
    CUDA_VISIBLE_DEVICES= RUNS=$RUNS CFG=paper4 RES=results_v4 LOGS=logs_v4 setsid nohup bash tests/jsbsim_table1.sh hier \
      "hier_spec_f16_A4_${a}_2M" "cpu_${a}_2M" >> logs_v4/table1_jsbsim.out 2>&1 < /dev/null &
  done
  pending=$(echo $left)
  [ -n "$pending" ] && sleep 120
done
log "CPU commanders: all 2M copies kept"
