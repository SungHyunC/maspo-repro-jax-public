#!/bin/bash
# Duel re-measure (A3, 10-28) on CPU (deterministic): tests/duel_jax.py protocol variants for one airframe.
# Results: results_v4/duel/<model>_<variant>.json; usage: CPUS=104-111 tests/job_duel_cpu.sh <f16|A4>
set -u
cd "$(dirname "$0")/.."
m=$1; CPUS=${CPUS:-104-111}
mkdir -p results_v4/duel
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= XLA_PYTHON_CLIENT_PREALLOCATE=false
run() {  # tag, args
  local tag=$1; shift
  out=results_v4/duel/${m}_${tag}.json
  [ -f "$out" ] && return 0
  echo "[$(date '+%m-%d %H:%M:%S')] start $m $tag" >> logs_v4/duel_$m.log
  taskset -c "$CPUS" nice -n 10 .venv/bin/python tests/duel_jax.py --model "$m" "$@" --out "$out" >> logs_v4/duel_$m.log 2>&1 \
    || echo "FAIL duel $m $tag" >> logs_v4/duel_$m.log
}
run base_h1000 --horizon 1000 --episodes 2000
run sym_h1000 --horizon 1000 --symmetric_crash --episodes 2000
run swap_h1000 --horizon 1000 --swap --episodes 2000
run swapsym_h1000 --horizon 1000 --swap --symmetric_crash --episodes 2000
run base_h10000 --horizon 10000 --episodes 1000
run sym_h10000 --horizon 10000 --symmetric_crash --episodes 1000
echo "[$(date '+%m-%d %H:%M:%S')] all done $m" >> logs_v4/duel_$m.log
