#!/bin/bash
# Win-rate experiments (user 10-15: "raise the win rate", no further author input): a v4 commander variant trained with
# extra s2s.train_hier options (e.g. Table I's aggressive opponents, its 1000-step horizon, a team win reward) as a job
# of tests/after_skills.sh (LOGS=logs_v4). Stages: 2M -> Table I 3v3 in JAX; 5M -> Table I 3v3 / 5v5 / 10v10 in JAX
# (1000 episodes each, aggressive opponents, horizon 1000: the paper's protocol). Resumes from the last save.
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> [STAGES="steps:sizes ..."] tests/job_commander_v4x.sh <name> <spo|ppo|mars>
#        [train_hier options...]   (STAGES default "2000000:3 5000000:3,5,10"; a later call with larger stages continues)
#        SKILLS: skill library dir (default runs_v4; e.g. runs_v4safe_attack for the C1 safe-skill commanders)
#        EVAL_ARGS: extra tests/eval_hier_jax.py options of the stage evaluations (e.g. "--num_missiles 1000"; default none)
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
name=$1; algo=$2; shift 2
out=runs_hier_v4x/$name; RES=results_v4; LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
step() { [ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0; }
mkdir -p runs_hier_v4x "$RES"
exec 9> "runs_hier_v4x/.$name.lock"
flock 9
train_to() {
  [ "$(step)" -ge "$1" ] && return 0
  log "START x-commander $name ($algo $*, to $(($1 / 1000000))M, from $(step)) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train_hier --skills "${SKILLS:-runs_v4}" --algo "$algo" \
    --total_steps "$1" --num_envs 40 --rollout 75 --resume "${@:2}" --out "$out" >> "$LOGS/hier_x_$name.out" 2>&1
  [ "$(step)" -ge "$1" ] || { log "STOP  x-commander $name at step $(step)"; exit 1; }
  log "DONE  x-commander $name to $(($1 / 1000000))M"
}
table1() {  # tag, sizes
  local tag=$1; shift
  # keep an existing stage snapshot: on a resume $out is already past this stage (10-29 fix; it used to be overwritten)
  local snap="runs_hier_v4x/${name}_$tag"
  [ -d "$snap" ] || { cp -r "$out" "$snap.tmp$$" && mv "$snap.tmp$$" "$snap"; }
  for n in "$@"; do
    res=$RES/table1_jax_x_${name}_${tag}_${n}v${n}.json
    [ -f "$res" ] && continue
    CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "runs_hier_v4x/${name}_$tag" \
      --skills "${SKILLS:-runs_v4}" --n $n --episodes 1000 ${EVAL_ARGS:-} --out "$res" >> "$LOGS/table1_jax.out" 2>&1 \
      && log "JAX    Table I x_${name}_$tag ${n}v${n}: $(python3 -c "import json; s=json.load(open('$res'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")")" \
      || log "FAIL JAX Table I x_${name}_$tag ${n}v${n}"
  done
}
for st in ${STAGES:-2000000:3 5000000:3,5,10}; do
  steps=${st%%:*}; sizes=${st#*:}
  train_to "$steps" "$@"; table1 "$((steps / 1000000))M" ${sizes//,/ }
done
