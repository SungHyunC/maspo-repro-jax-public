#!/bin/bash
# One commander of the paper's Table I, as an orchestrator job ($SLOT_GPU, $SLOT_CPUS): 30M commander steps on the JAX
# commander env (spawn of HHMARL commander training, training_level 2), batch 3000 = 40 envs x 75 steps (HHMARL
# --hier_envs 40), lr / entropy schedules over 15M / 3M commander steps; export to hh_runs/hier_<name>; Table I in JAX
# (1000 episodes, 3/5/10-vs-n) on the job's slice; JSBSim transfer check detached. Resumes from the last save.
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_commander.sh <spo|ppo|mars> <name>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
algo=$1; name=$2; out=runs_hier/$2; HSTEPS=30000000
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a logs/after_skills.log; }
step() { [ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0; }
if [ "$(step)" -lt $HSTEPS ]; then
  log "START commander $name ($algo, 30M steps, from step $(step)) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train_hier --skills runs --algo "$algo" \
    --total_steps $HSTEPS --num_envs 40 --rollout 75 --resume --out "$out" >> "logs/hier_$name.out" 2>&1
  [ "$(step)" -ge $HSTEPS ] || { log "STOP  commander $name at step $(step)"; exit 1; }
  log "DONE  commander $name"
fi
CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$out', 'hh_runs', 'hier_$name')"
for n in 3 5 10; do
  res=results/table1_jax_${name}_${n}v${n}.json
  [ -f "$res" ] && continue
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c 104-111 $PY tests/eval_hier_jax.py --jax_run "$out" --skills runs \
    --n $n --episodes 1000 --out "$res" >> logs/table1_jax.out 2>&1 && log "JAX    Table I $name ${n}v${n} done" \
    || log "FAIL JAX Table I $name ${n}v${n}"
done
CUDA_VISIBLE_DEVICES= setsid nohup bash tests/jsbsim_table1.sh hier "hier_$name" "$name" >> logs/table1_jsbsim.out 2>&1 < /dev/null &
