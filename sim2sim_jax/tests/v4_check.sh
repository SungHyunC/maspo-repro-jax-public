#!/bin/bash
# v4 sim2sim checks while both runs train. Every finished skill, JAX-trained (runs_v4 / hh_runs_v4) and CPU-trained
# (HHMARL runs_spec4), is evaluated greedily in both simulators under the same rules: JSBSim (HHMARL env, paper4,
# 256 episodes on 8 workers, cores 112-119, one evaluation at a time via logs/.jsbsim_eval.lock) and JAX (1024
# episodes on the CPU, cores 104-111). Results: results_v4/check_<jax|cpu>_<skill>_<jax|jsbsim>.json, shown by
# v4_progress.py:
#   same policy in both simulators        -> does the JAX env reproduce JSBSim (sim2sim)
#   JAX- vs CPU-trained skill in JSBSim   -> does training in JAX give the skill that training in JSBSim gives
# Polls every 5 minutes until all 24 x 2 skills are checked.
# usage: setsid nohup taskset -c 120-127 tests/v4_check.sh >> logs_v4/v4_check.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
HHROOT=$(cd ../HHMARL_AirCombat && pwd -P)
CPU_RUNS=$HHROOT/runs_spec4
PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a logs_v4/after_skills.log; }
mkdir -p results_v4 logs_v4

opp_of() {  # task level model runs_dir -> opponent runs of a level-3 / level-4 skill (JAX --opp)
  case $2 in
    3) echo "$4/$1_L2_$3" ;;
    4) echo "$4/cannon_L3_f16 $4/track_L3_f16 $4/escape_L3_f16" ;;
  esac
}

check() {  # src (jax|cpu) skill task level model
  local src=$1 name=$2 t=$3 lv=$4 m=$5 hh pol opp r ok=0
  if [ "$src" = jax ]; then hh=hh_runs_v4; pol="--jax_run runs_v4/$name"; opp=$(opp_of "$t" "$lv" "$m" runs_v4)
  else hh=$CPU_RUNS; pol="--hh_ckpt $CPU_RUNS/$name/checkpoint.pt"; opp=$(opp_of "$t" "$lv" "$m" "$CPU_RUNS"); fi
  r=results_v4/check_${src}_${name}_jsbsim.json
  [ -f "$r" ] || CUDA_VISIBLE_DEVICES= flock logs/.jsbsim_eval.lock taskset -c 112-119 $PY tests/eval_jsbsim.py \
    --runs_dir "$hh" --policy "$name" --task "$t" --level "$lv" --model "$m" --episodes 256 --workers 8 \
    --config_set paper4 --out "$r" >> logs_v4/v4_check.out 2>&1 || { log "FAIL check $src $name in JSBSim"; ok=1; }
  r=results_v4/check_${src}_${name}_jax.json
  # shellcheck disable=SC2086
  [ -f "$r" ] || CUDA_VISIBLE_DEVICES= taskset -c 104-111 $PY tests/eval_jax.py $pol --task "$t" --level "$lv" \
    --model "$m" --episodes 1024 ${opp:+--opp $opp} --out "$r" >> logs_v4/v4_check.out 2>&1 \
    || { log "FAIL check $src $name in JAX"; ok=1; }
  return $ok
}

declare -A failed
while true; do
  todo=0
  for m in f16 A4; do for t in cannon track escape; do for lv in 1 2 3 4; do
    name=${t}_L${lv}_$m
    for src in jax cpu; do
      [ -f "results_v4/check_${src}_${name}_jsbsim.json" ] && [ -f "results_v4/check_${src}_${name}_jax.json" ] && continue
      [ -n "${failed[$src$name]:-}" ] && continue           # failed once: reported, not retried in a loop
      todo=$((todo + 1))
      if [ "$src" = jax ]; then
        ready=$(python3 -c "import json; print(int(json.load(open('runs_v4/$name/meta.json'))['step'] >= 30000000))" \
                2>/dev/null || echo 0)
        [ -f "hh_runs_v4/$name/checkpoint.pt" ] || ready=0
      else
        ready=0; [ -f "$HHROOT/repro/state_spec4/$name.done" ] && ready=1
      fi
      [ "$ready" = 1 ] || continue
      if check "$src" "$name" "$t" "$lv" "$m"; then log "check $src $name done"; else failed[$src$name]=1; fi
    done
  done; done; done
  [ "$todo" -eq 0 ] && break
  sleep 300
done
log "v4 checks: every skill checked"
