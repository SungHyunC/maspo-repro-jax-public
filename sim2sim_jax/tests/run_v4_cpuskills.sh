#!/bin/bash
# Option 3 driver (user 10-17): commanders trained on the GPU with the CPU-trained (JSBSim) v4 skills.
#   1. waits until the six CPU L4 skills (HHMARL runs_spec4, pipeline stopped before its commanders) have finished
#      (their trainings exited, checkpoints at 120M) and writes their .done markers (the pipeline did not);
#   2. links them as runs_v4cpu (JAX skill library) and hh_runs_v4cpu (HHMARL runs dir for the JSBSim Table I);
#   3. queues the commander jobs (tests/job_commander_v4cpu.sh) and runs them on the 4 GPU slots
#      (tests/after_skills.sh, LOGS=logs_v4) with tests/gpu_guard.sh on the borrowed 3g / 2g.
# usage: setsid nohup taskset -c 120-127 tests/run_v4_cpuskills.sh >> logs_v4/run_v4.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
HHR=$(cd ../HHMARL_AirCombat && pwd -P)
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a logs_v4/after_skills.log; }
NAMES="cannon_L4_f16 track_L4_f16 escape_L4_f16 cannon_L4_A4 track_L4_A4 escape_L4_A4"
ckpt_step() {
  (cd "$HHR" && ./venv/bin/python -c "import torch; print(torch.load('runs_spec4/$1/checkpoint.pt', map_location='cpu', \
weights_only=False)['step'])" 2>/dev/null) || echo 0
}
log "option 3: waiting for the CPU L4 skills (HHMARL runs_spec4) to finish"
while pgrep -f "^$HHR/venv/bin/python train.py .*--level 4 " > /dev/null; do sleep 120; done
for n in $NAMES; do
  st=$(ckpt_step "$n")
  [ "$st" -ge 120000000 ] || { log "option 3: $n ended at step $st (< 120M), not starting"; exit 1; }
  [ -f "$HHR/repro/state_spec4/$n.done" ] || echo "{\"exit\": 0, \"note\": \"option 3 driver: finished checkpoint\", \"step\": $st}" \
    > "$HHR/repro/state_spec4/$n.done"
done
log "option 3: CPU L4 skills done (120M); linking runs_v4cpu / hh_runs_v4cpu"
mkdir -p runs_v4cpu hh_runs_v4cpu results_v4cpu runs_hier_v4cpu
for n in $NAMES; do
  ln -sfn "$HHR/runs_spec4/$n" "runs_v4cpu/$n"
  ln -sfn "$HHR/runs_spec4/$n" "hh_runs_v4cpu/$n"
done
cat >> logs_v4/queue <<'EOF'
run:bash tests/job_commander_v4cpu.sh cspo spo x6
run:bash tests/job_commander_v4cpu.sh cspo_x4 spo x4
run:bash tests/job_commander_v4cpu.sh cmars mars x6
run:bash tests/job_commander_v4cpu.sh cspo_s2 spo x6 --seed 2
EOF
log "option 3: queued cspo (MA-SPO x6), cspo_x4 (MA-SPO x4), cmars (MA-MARS x6), cspo_s2 (MA-SPO x6, seed 2)"
LOGS=logs_v4 RUNS=runs_v4 HH=hh_runs_v4 setsid bash tests/after_skills.sh >> logs_v4/run_v4.out 2>&1 < /dev/null &
AP=$!
sleep 2
GUARD_LOG=logs_v4/after_skills.log setsid taskset -c 120-127 tests/gpu_guard.sh $AP MIG-36948a5e-d3a5-52cb-acab-a42de646a495 \
  MIG-ab6ee6af-0b2e-5a8c-a5fd-94b7a1bf8f1f >> logs_v4/gpu_guard.out 2>&1 < /dev/null &
wait $AP                      # the commanders (the guard ends with the slots)
log "option 3: all commander jobs done"
