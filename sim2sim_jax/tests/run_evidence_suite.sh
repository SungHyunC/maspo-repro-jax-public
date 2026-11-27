#!/bin/bash
# Sim-to-sim evidence suite (2026-10-20, for the evidence report): re-runs every JAX-vs-JSBSim/HHMARL parity test on the
# current code and keeps the verbatim outputs in results_evidence/, with the sha256 of the code they ran on.
#   FDM:        tests/compare_jsbsim.py   (frame by frame vs JSBSim 1.3.0; 5 initial conditions per airframe + one long run)
#   ground:     tests/compare_ground.py   (impacts vs JSBSim contact model; 6 scenarios)
#   env:        tests/parity_env.py       (v4 low-level env vs HHMARL AircraftEnvSpec, paper4, all tasks x levels x airframes)
#   commander:  tests/parity_hier.py      (v4 commander env vs HHMARL AircraftEnvHierSpec, paper4)
#   networks:   tests/parity_policy_v4.py, parity_policy_v4_tanh.py, parity_commander_net.py
#   trainers / spawn: parity_trainer_v4.py, parity_trainer_hier.py, spawn_hier_stats.py
# CPU only (cores 104-111), one test at a time.
# usage: setsid --fork nohup nice -n 5 taskset -c 104-111 bash tests/run_evidence_suite.sh >> results_evidence/suite.log 2>&1 < /dev/null
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=results_evidence
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
{ date '+%F %T'; .venv/bin/python -c "import jax, jsbsim, torch; print('jax', jax.__version__, '| jsbsim', jsbsim.__version__, '| torch', torch.__version__)";
  sha256sum s2s/*.py tests/compare_jsbsim.py tests/compare_ground.py tests/parity_*.py tests/spawn_hier_stats.py \
    ../HHMARL_AirCombat/env/*.py ../HHMARL_AirCombat/algorithm/*.py ../HHMARL_AirCombat/train.py 2>/dev/null; } > "$OUT/provenance.txt"
run() {  # name, command...
  local name=$1; shift
  [ -s "$OUT/$name.txt" ] && grep -q "^exit 0" "$OUT/$name.txt" && return 0
  echo "[$(date '+%m-%d %H:%M:%S')] start $name"
  { echo "\$ $*"; echo "started $(date '+%F %T')"; } > "$OUT/$name.txt"
  "$@" >> "$OUT/$name.txt" 2>&1
  local rc=$?
  echo "exit $rc  ($(date '+%F %T'))" >> "$OUT/$name.txt"
  echo "[$(date '+%m-%d %H:%M:%S')] done  $name (exit $rc)"
}
filter() { grep -v "cuInit\|CUDA_ERROR\|jax_plugins\|_check_cuda\|cuda_device_count\|^\s*\^\+\s*$\|NVIDIA GPU may be present"; }
for m in f16 A4; do
  for s in 0 1 2 3 4; do run "fdm_${m}_seed$s" $PY tests/compare_jsbsim.py $m 300 $s; done
  run "fdm_${m}_long" $PY tests/compare_jsbsim.py $m 6000 7
done
run ground_f16_dive        $PY tests/compare_ground.py f16 3000 0.8 800 8 0
run ground_A4_dive         $PY tests/compare_ground.py A4 3000 0.8 600 8 0
run ground_f16_roll_dive   $PY tests/compare_ground.py f16 2500 0.6 700 8 1 0.5
run ground_A4_roll_dive    $PY tests/compare_ground.py A4 2500 0.6 500 8 1 0.5
run ground_f16_gear_down   $PY tests/compare_ground.py f16 1500 0.3 400 8 2 0.0 1
run ground_A4_gear_down    $PY tests/compare_ground.py A4 1500 0.3 300 8 2 0.0 1
for m in f16 A4; do for t in cannon track escape; do for lv in 1 2 3 4; do
  PARITY_SET=paper4 run "env_${t}_L${lv}_${m}" $PY tests/parity_env.py $m 3 0 1.0 random $lv $t
done; done; done
PARITY_SET=paper4 run commander_env_seed0 $PY tests/parity_hier.py 3 0
PARITY_SET=paper4 run commander_env_seed1 $PY tests/parity_hier.py 3 1
run net_policy_v4       $PY tests/parity_policy_v4.py
run net_policy_v4_tanh  $PY tests/parity_policy_v4_tanh.py
run net_commander       $PY tests/parity_commander_net.py
run trainer_skill       $PY tests/parity_trainer_v4.py
run trainer_commander   $PY tests/parity_trainer_hier.py
run spawn_commander     $PY tests/spawn_hier_stats.py 2000
echo "[$(date '+%m-%d %H:%M:%S')] evidence suite finished"
