#!/bin/bash
# Flat FC-SPO baseline of the paper's Table I, as a queue job of tests/after_skills.sh ($SLOT_GPU, $SLOT_CPUS):
# 30M low-level steps on the JAX flat env (s2s.flat_env), paper preset for the flat FC (batch 6000 env steps collected as
# 20 envs x 300 steps like HHMARL --num_envs 20, minibatch 85 env steps, lambda 0.95, KL target 0.025), export to
# hh_runs/flat_fcspo, then Table I with evaluate.py's flat horizon of 10000 low-level steps: JAX 1000 episodes,
# JSBSim 300 / 200 / 100 episodes detached (tests/jsbsim_table1.sh). Finished steps are skipped.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a logs/after_skills.log; }
out=runs_hier/fcspo
step() { [ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0; }

if [ "$(step)" -lt 30000000 ]; then
  log "START FC-SPO (flat, 30M steps) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train_hier --flat --skills runs --algo spo \
    --total_steps 30000000 --num_envs 20 --rollout 300 --minibatch 85 --lam 0.95 --kl_target 0.025 --resume \
    --out "$out" >> logs/hier_fcspo.out 2>&1
  [ "$(step)" -ge 30000000 ] || { log "FAIL FC-SPO training"; exit 1; }
  log "DONE  FC-SPO"
fi
CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$out', 'hh_runs', 'flat_fcspo', flat=True)"
for n in 3 5 10; do
  res=results/table1_jax_fcspo_${n}v${n}.json
  [ -f "$res" ] && continue
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c 104-111 $PY tests/eval_hier_jax.py --flat --jax_run "$out" --skills runs \
    --n $n --episodes 1000 --out "$res" >> logs/table1_jax.out 2>&1 && log "JAX    Table I fcspo ${n}v${n} done" \
    || log "FAIL JAX Table I fcspo ${n}v${n}"
done
CUDA_VISIBLE_DEVICES= setsid nohup bash tests/jsbsim_table1.sh flat flat_fcspo fcspo >> logs/table1_jsbsim.out 2>&1 < /dev/null &
