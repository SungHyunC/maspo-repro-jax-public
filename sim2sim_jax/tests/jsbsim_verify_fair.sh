#!/bin/bash
# JSBSim Table I of the paper-protocol commanders that so far only had JAX numbers (10-19, for the report):
#   V1 = A MA-SPO 30M + 5M fine-tuning vs the paper's MIXED training opponents (seeds 1-3, JAX skills), and
#   option 3 = paper-protocol 30M commanders on the CPU (JSBSim)-trained skills (cspo_s2, cmars, cspo).
# One evaluation at a time (tests/jsbsim_table1.sh flocks logs/.jsbsim_eval.lock, cores 112-119).
# usage: setsid --fork nohup taskset -c 120-127 tests/jsbsim_verify_fair.sh >> logs_v4/table1_jsbsim.out 2>&1 < /dev/null
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exp() { CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$1', '$2', '$3')"; }
for s in "" _s2 _s3; do
  exp "runs_hier_v4x/v1_ftA30_mixed${s}_35M" hh_runs_v4 "hier_v1${s}_35M" || continue
  RUNS=hh_runs_v4 CFG=paper4 RES=results_v4 LOGS=logs_v4 bash tests/jsbsim_table1.sh hier "hier_v1${s}_35M" "x_v1${s}_35M"
done
for r in cspo_s2_30M cmars_30M cspo_30M; do
  exp "runs_hier_v4cpu/$r" hh_runs_v4cpu "hier_$r" || continue
  RUNS=hh_runs_v4cpu CFG=paper4 RES=results_v4cpu LOGS=logs_v4 bash tests/jsbsim_table1.sh hier "hier_$r" "cpu_$r"
done
