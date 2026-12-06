#!/bin/bash
# Option 3 (user 10-17): commanders trained on the GPU (JAX) with the CPU-trained (JSBSim) v4 skills of HHMARL
# runs_spec4, evaluated in JAX and in JSBSim. The skills act with HHMARL's throttle cut at 0.9 (--throttle_max 0.9), as
# they were trained. A job of tests/after_skills.sh (LOGS=logs_v4).
# Recipes (win-rate experiments of 10-15/16):
#   x6: the paper's commander training to 30M (Table I in JAX), then 5M of fine-tuning under the Table I conditions
#       (aggressive 70/20/10 opponents, horizon 1000, team win/loss +-10, draw penalty 5) to 35M (Table I in JAX and JSBSim)
#   x4: the Table I conditions from the start; Table I in JAX and JSBSim at 15M and 25M
#   paper (12-02 gap filling): the paper's commander training only, to 30M; Table I in JAX and JSBSim on the 30M
#       snapshot (more seeds of the 30M part of x6, i.e. like cspo / cspo_s2)
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_commander_v4cpu.sh <name> <spo|ppo|mars> <x6|x4|paper> [--seed N]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
name=$1; algo=$2; recipe=$3; shift 3
SK=runs_v4cpu; HH=hh_runs_v4cpu; RES=results_v4cpu; LOGS=logs_v4
X4="--opp_weights 0.7 0.2 0.1 --horizon 1000 --win_reward 10 --draw_penalty 5"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
step() { [ -f "$1/meta.json" ] && python3 -c "import json; print(json.load(open('$1/meta.json'))['step'])" || echo 0; }
mkdir -p runs_hier_v4cpu "$RES"
exec 9> "runs_hier_v4cpu/.$name.lock"
flock 9
train_to() {  # run dir, target, options...
  local out=$1 target=$2; shift 2
  [ "$(step "$out")" -ge "$target" ] && return 0
  log "START cpu-skill commander $(basename "$out") ($algo $*, to $((target / 1000000))M, from $(step "$out")) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train_hier --skills "$SK" --algo "$algo" \
    --total_steps "$target" --num_envs 40 --rollout 75 --resume --throttle_max 0.9 "$@" --out "$out" \
    >> "$LOGS/hier_cpu_$(basename "$out").out" 2>&1
  [ "$(step "$out")" -ge "$target" ] || { log "STOP  cpu-skill commander $(basename "$out") at step $(step "$out")"; exit 1; }
  log "DONE  cpu-skill commander $(basename "$out") to $((target / 1000000))M"
}
table1() {  # run dir, tag, jsbsim(0|1)
  local run=$1 tag=$2 jsb=$3 snap=runs_hier_v4cpu/${2}
  rm -rf "$snap" && cp -r "$run" "$snap"
  for n in 3 5 10; do
    res=$RES/table1_jax_${tag}_${n}v${n}.json
    [ -f "$res" ] && continue
    CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$snap" --skills "$SK" \
      --n $n --episodes 1000 --throttle_max 0.9 --out "$res" >> "$LOGS/table1_jax.out" 2>&1 \
      && log "JAX    Table I cpu_${tag} ${n}v${n}: $(python3 -c "import json; s=json.load(open('$res'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")")" \
      || log "FAIL JAX Table I cpu_${tag} ${n}v${n}"
  done
  if [ "$jsb" = 1 ]; then
    CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$snap', '$HH', 'hier_$tag')" \
      >> "$LOGS/table1_jsbsim.out" 2>&1 || { log "FAIL export cpu_${tag}"; return; }
    CUDA_VISIBLE_DEVICES= RUNS=$HH CFG=paper4 RES=$RES LOGS=$LOGS setsid nohup bash tests/jsbsim_table1.sh hier "hier_$tag" \
      "cpu_$tag" >> "$LOGS/table1_jsbsim.out" 2>&1 < /dev/null 9>&- &
  fi
}
out=runs_hier_v4cpu/$name
case $recipe in
  x6)
    train_to "$out" 30000000 "$@"; table1 "$out" "${name}_30M" 0
    ft=${out}_ft
    if [ ! -f "$ft/meta.json" ]; then rm -rf "$ft" && cp -r "$out" "$ft"; fi
    # shellcheck disable=SC2086
    train_to "$ft" 35000000 "$@" $X4; table1 "$ft" "${name}_ft_35M" 1 ;;
  x4)
    # shellcheck disable=SC2086
    train_to "$out" 15000000 "$@" $X4; table1 "$out" "${name}_15M" 1
    # shellcheck disable=SC2086
    train_to "$out" 25000000 "$@" $X4; table1 "$out" "${name}_25M" 1 ;;
  paper)
    train_to "$out" 30000000 "$@"; table1 "$out" "${name}_30M" 1 ;;
  *) log "job_commander_v4cpu.sh: unknown recipe $recipe"; exit 1 ;;
esac
