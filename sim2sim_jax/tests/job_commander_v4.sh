#!/bin/bash
# v4 commander (continuous-action skills, config set paper4) as a job of tests/after_skills.sh with LOGS=logs_v4:
# trained on the JAX v4 skills (runs_v4) with 40 envs x 75 steps and the lr / entropy schedules in absolute commander
# steps. It first stops at 2M commander steps (the v4 CPU commanders' HIER_STEPS) and keeps a copy
# runs_hier_v4/<name>_2M for the direct comparison, then continues to the paper's 30M. Both are exported to hh_runs_v4
# (beside the exported v4 skills) and get Table I in JAX (1000 episodes, on this slot) and in JSBSim (paper4, detached,
# tests/jsbsim_table1.sh); results in results_v4. Resumes from the last save.
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_commander_v4.sh <spo|ppo|mars> <name> [2m]
#   2m: stop after the 2M stage (copy and Table I), so with two slots all three 2M results come first; the same job
#   without 2m continues from there to 30M.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
SK=runs_v4; HH=hh_runs_v4; RES=results_v4; LOGS=logs_v4
algo=$1; name=$2; until=${3:-30m}; out=runs_hier_v4/$2; SNAP=2000000; HSTEPS=30000000
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
step() { [ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0; }
mkdir -p runs_hier_v4 "$RES" "$LOGS"
exec 9> "runs_hier_v4/.$name.lock"
flock 9                  # one job per commander at a time (a job handed back by a released slice never overlaps)

train_to() {  # target commander steps
  [ "$(step)" -ge "$1" ] && return 0
  log "START commander $name ($algo, v4 skills, to $(($1 / 1000000))M steps, from step $(step)) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train_hier --skills "$SK" --algo "$algo" \
    --total_steps "$1" --num_envs 40 --rollout 75 --resume --out "$out" >> "$LOGS/hier_$name.out" 2>&1
  [ "$(step)" -ge "$1" ] || { log "STOP  commander $name at step $(step)"; exit 1; }
  log "DONE  commander $name to $(($1 / 1000000))M steps"
}

table1() {  # run dir, result name
  CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$1', '$HH', 'hier_$2')"
  for n in 3 5 10; do
    res=$RES/table1_jax_$2_${n}v${n}.json
    [ -f "$res" ] && continue
    CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c 104-111 $PY tests/eval_hier_jax.py --jax_run "$1" --skills "$SK" \
      --n $n --episodes 1000 --out "$res" >> "$LOGS/table1_jax.out" 2>&1 && log "JAX    Table I $2 ${n}v${n} done" \
      || log "FAIL JAX Table I $2 ${n}v${n}"
  done
  [ -f "$1/.jsbsim_table1_launched" ] && return 0       # the 2M stage launched it already (the 30M job calls it again)
  CUDA_VISIBLE_DEVICES= RUNS=$HH CFG=paper4 RES=$RES LOGS=$LOGS setsid nohup bash tests/jsbsim_table1.sh hier "hier_$2" "$2" \
    >> "$LOGS/table1_jsbsim.out" 2>&1 < /dev/null 9>&- &
  touch "$1/.jsbsim_table1_launched"
}

train_to $SNAP
if [ ! -d "${out}_2M" ]; then          # stage 2 starts only after this copy, so the copy holds the 2M save
  rm -rf "${out}_2M.tmp" && cp -r "$out" "${out}_2M.tmp" && mv "${out}_2M.tmp" "${out}_2M" \
    || { log "FAIL copy of $name at 2M"; exit 1; }
fi
table1 "${out}_2M" "${name}_2M"
[ "$until" = 2m ] && exit 0
train_to $HSTEPS
table1 "$out" "$name"
