#!/bin/bash
# Control experiment (user 10-11, "2번으로 해봐"): a JAX commander trained on the v3 skills (HHMARL runs_spec3, trained in
# JSBSim) instead of the JAX skills; everything else as tests/job_commander.sh (40 envs x 75 steps, 30M commander steps,
# lr / entropy schedules in absolute commander steps). The run first stops at 2M commander steps, the v3 commanders'
# HIER_STEPS, and keeps a copy runs_hier/<name>_2M that compares directly with the v3 commanders; then it continues to
# 30M. Both are exported to hh_runs_v3sk (links to the v3 L4 skills, so JSBSim flies the same skills) and get Table I in
# JAX (1000 episodes, on this slot) and in JSBSim (detached, tests/jsbsim_table1.sh). Resumes from the last save.
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_commander_v3sk.sh <spo|ppo|mars> <name>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
V3=$(cd ../HHMARL_AirCombat/runs_spec3 && pwd -P) || exit 1
HH=hh_runs_v3sk
algo=$1; name=$2; out=runs_hier/$2; SNAP=2000000; HSTEPS=30000000
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a logs/after_skills.log; }
step() { [ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0; }
mkdir -p "$HH"
for t in cannon track escape; do for m in f16 A4; do ln -sfn "$V3/${t}_L4_$m" "$HH/${t}_L4_$m"; done; done

train_to() {  # target commander steps
  [ "$(step)" -ge "$1" ] && return 0
  log "START commander $name ($algo, v3 skills, to $(($1 / 1000000))M steps, from step $(step)) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train_hier --skills "$V3" --algo "$algo" \
    --total_steps "$1" --num_envs 40 --rollout 75 --resume --out "$out" >> "logs/hier_$name.out" 2>&1
  [ "$(step)" -ge "$1" ] || { log "STOP  commander $name at step $(step)"; exit 1; }
  log "DONE  commander $name to $(($1 / 1000000))M steps"
}

table1() {  # run dir, result name
  CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$1', '$HH', 'hier_$2')"
  for n in 3 5 10; do
    res=results/table1_jax_$2_${n}v${n}.json
    [ -f "$res" ] && continue
    CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c 104-111 $PY tests/eval_hier_jax.py --jax_run "$1" --skills "$V3" \
      --n $n --episodes 1000 --out "$res" >> logs/table1_jax.out 2>&1 && log "JAX    Table I $2 ${n}v${n} done" \
      || log "FAIL JAX Table I $2 ${n}v${n}"
  done
  CUDA_VISIBLE_DEVICES= RUNS=$HH setsid nohup bash tests/jsbsim_table1.sh hier "hier_$2" "$2" >> logs/table1_jsbsim.out 2>&1 < /dev/null &
}

train_to $SNAP
if [ ! -d "${out}_2M" ]; then          # stage 2 starts only after this copy, so the copy holds the 2M save
  rm -rf "${out}_2M.tmp" && cp -r "$out" "${out}_2M.tmp" && mv "${out}_2M.tmp" "${out}_2M" \
    || { log "FAIL copy of $name at 2M"; exit 1; }
fi
table1 "${out}_2M" "${name}_2M"
train_to $HSTEPS
table1 "$out" "$name"
