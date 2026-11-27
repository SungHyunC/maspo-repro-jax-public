#!/usr/bin/env bash
# Evaluate one policy in JSBSim (HHMARL env, CPU workers on 48-63) and in JAX (GPU), stochastic and greedy.
# usage: [CFG=paper4] tests/transfer_eval.sh <label> <task> <level> <model> <hh_runs_dir> <hh_run_name> [jax_gpu_uuid] [opp...]
#   CFG: HHMARL config set of the JSBSim side (default paper3; paper4 for v4 continuous-action skills)
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL=$1; TASK=$2; LEVEL=$3; MODEL=$4; RUNS=$5; NAME=$6; GPU=${7:-MIG-847ba8b3-9aff-5628-a4e5-ccce7bdef132}
if [ $# -ge 7 ]; then shift 7; else shift $#; fi
OPP=("$@")
mkdir -p results
for MODE in stoch greedy; do
  FLAG=""; [ "$MODE" = stoch ] && FLAG="--stochastic"
  CUDA_VISIBLE_DEVICES= taskset -c 112-119 .venv/bin/python tests/eval_jsbsim.py --runs_dir "$RUNS" --policy "$NAME" \
      --task $TASK --level $LEVEL --model $MODEL --episodes 256 --workers 8 $FLAG --config_set "${CFG:-paper3}" \
      --out results/${LABEL}_jsbsim_${MODE}.json 2>&1 | grep -v Warn | tail -1
  OPPARG=(); [ ${#OPP[@]} -gt 0 ] && OPPARG=(--opp "${OPP[@]}")
  CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false taskset -c 104-111 .venv/bin/python tests/eval_jax.py \
      --hh_ckpt "$RUNS/$NAME/checkpoint.pt" --task $TASK --level $LEVEL --model $MODEL --episodes 2048 $FLAG \
      "${OPPARG[@]}" --out results/${LABEL}_jax_${MODE}.json 2>&1 | tail -1
done
