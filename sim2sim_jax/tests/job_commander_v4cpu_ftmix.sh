#!/bin/bash
# Validity variant of option 3 (10-18): the 5M fine-tuning of a 30M commander (CPU-trained skills) with the paper's
# MIXED 40/40/20 training opponents instead of Table I's aggressive mix (horizon 1000, team win/loss +-10, draw penalty
# 5), so that training and evaluation opponents differ as in the paper. Table I in JAX and JSBSim at 35M.
# Waits for the source snapshot (runs_hier_v4cpu/<src>, written by tests/job_commander_v4cpu.sh at 30M).
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_commander_v4cpu_ftmix.sh <name> <spo|ppo|mars> <src> [--seed N]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
name=$1; algo=$2; src=runs_hier_v4cpu/$3; shift 3
SK=runs_v4cpu; HH=hh_runs_v4cpu; RES=results_v4cpu; LOGS=logs_v4
MIX="--opp_weights 0.4 0.4 0.2 --horizon 1000 --win_reward 10 --draw_penalty 5"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
step() { [ -f "$1/meta.json" ] && python3 -c "import json; print(json.load(open('$1/meta.json'))['step'])" || echo 0; }
exec 9> "runs_hier_v4cpu/.$name.lock"
flock 9
while [ "$(step "$src")" -lt 30000000 ]; do sleep 120; done
out=runs_hier_v4cpu/$name
[ -f "$out/meta.json" ] || { rm -rf "$out" && cp -r "$src" "$out"; }
if [ "$(step "$out")" -lt 35000000 ]; then
  log "START cpu-skill commander $name ($algo mixed-opponent FT $* $MIX, to 35M, from $(step "$out")) on ${SLOT_GPU:0:12}"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train_hier --skills "$SK" --algo "$algo" \
    --total_steps 35000000 --num_envs 40 --rollout 75 --resume --throttle_max 0.9 "$@" $MIX --out "$out" \
    >> "$LOGS/hier_cpu_$name.out" 2>&1
  [ "$(step "$out")" -ge 35000000 ] || { log "STOP  cpu-skill commander $name at step $(step "$out")"; exit 1; }
  log "DONE  cpu-skill commander $name to 35M"
fi
tag=${name}_35M; snap=runs_hier_v4cpu/$tag
rm -rf "$snap" && cp -r "$out" "$snap"
for n in 3 5 10; do
  res=$RES/table1_jax_${tag}_${n}v${n}.json
  [ -f "$res" ] && continue
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$snap" --skills "$SK" \
    --n $n --episodes 1000 --throttle_max 0.9 --out "$res" >> "$LOGS/table1_jax.out" 2>&1 \
    && log "JAX    Table I cpu_${tag} ${n}v${n}: $(python3 -c "import json; s=json.load(open('$res'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")")" \
    || log "FAIL JAX Table I cpu_${tag} ${n}v${n}"
done
CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$snap', '$HH', 'hier_$tag')" \
  >> "$LOGS/table1_jsbsim.out" 2>&1 || { log "FAIL export cpu_${tag}"; exit 1; }
CUDA_VISIBLE_DEVICES= RUNS=$HH CFG=paper4 RES=$RES LOGS=$LOGS setsid nohup bash tests/jsbsim_table1.sh hier "hier_$tag" \
  "cpu_$tag" >> "$LOGS/table1_jsbsim.out" 2>&1 < /dev/null 9>&- &
