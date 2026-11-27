#!/bin/bash
# Control experiment (user 10-19), JSBSim side: evaluates the HHMARL runs of repro/run_ctrl4.sh as they finish,
# with the same rules as the JAX side (tests/job_skill_ctrl.sh, tests/job_ctrl_commander.sh):
#   cannon L1 F-16 / A-4 seeds 2, 3 -> results_ctrl4/check_cpu_<name>_<jsbsim|jax>.json (JSBSim 256 episodes on
#     cores 112-119, one JSBSim evaluation at a time; JAX 1024 episodes on the CPU, cores 104-111, throttle cut 0.9)
#   MA-SPO commander 2M -> results_ctrl4/table1_jsbsim_cpu_maspo2M_<n>v<n>.json (300/200/100 episodes) and
#     table1_jax_cpu_maspo2M_<n>v<n>.json (1000 episodes, JAX on the CPU)
# Seed 1 of the skills is the curriculum's run (HHMARL runs_spec4), already in results_v4/check_cpu_cannon_L1_*.
# Polls every 10 minutes until everything is evaluated.
# usage: setsid --fork nohup taskset -c 120-127 tests/ctrl_cpu_check.sh >> logs_v4/ctrl_cpu_check.out 2>&1 < /dev/null
set -u
cd "$(dirname "$0")/.."
HHROOT=$(cd ../HHMARL_AirCombat && pwd -P)
CR=$HHROOT/runs_ctrl4; ST=$HHROOT/repro/state_ctrl4; RES=results_ctrl4
PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a logs_v4/after_skills.log; }
mkdir -p "$RES"
declare -A failed
while true; do
  todo=0
  for m in f16 A4; do for s in 2 3; do
    name=cannon_L1_${m}_s$s
    rj=$RES/check_cpu_${name}_jsbsim.json; rx=$RES/check_cpu_${name}_jax.json
    { [ -f "$rj" ] && [ -f "$rx" ]; } && continue
    [ -n "${failed[$name]:-}" ] && continue
    todo=$((todo + 1))
    [ -f "$ST/$name.done" ] || continue
    ok=0
    [ -f "$rj" ] || CUDA_VISIBLE_DEVICES= flock logs/.jsbsim_eval.lock taskset -c 112-119 $PY tests/eval_jsbsim.py \
      --runs_dir "$CR" --policy "$name" --task cannon --level 1 --model "$m" --episodes 256 --workers 8 \
      --config_set paper4 --out "$rj" >> logs_v4/ctrl_cpu_check.out 2>&1 || ok=1
    [ -f "$rx" ] || CUDA_VISIBLE_DEVICES= taskset -c 104-111 $PY tests/eval_jax.py --hh_ckpt "$CR/$name/checkpoint.pt" \
      --task cannon --level 1 --model "$m" --episodes 1024 --throttle_max 0.9 --out "$rx" \
      >> logs_v4/ctrl_cpu_check.out 2>&1 || ok=1
    if [ $ok = 0 ]; then log "ctrl check cpu $name done"; else log "FAIL ctrl check cpu $name"; failed[$name]=1; fi
  done; done
  cm=hier_spec_f16_A4_maspo
  if [ -z "${failed[$cm]:-}" ] && ! ls "$RES"/table1_jsbsim_cpu_maspo2M_10v10.json > /dev/null 2>&1; then
    todo=$((todo + 1))
    if [ -f "$ST/$cm.done" ]; then
      for n in 3 5 10; do
        r=$RES/table1_jax_cpu_maspo2M_${n}v${n}.json
        [ -f "$r" ] || CUDA_VISIBLE_DEVICES= taskset -c 104-111 $PY tests/eval_hier_jax.py --hh_ckpt "$CR/$cm/checkpoint.pt" \
          --skills runs_v4cpu --n $n --episodes 1000 --throttle_max 0.9 --out "$r" >> logs_v4/ctrl_cpu_check.out 2>&1 \
          && log "JAX    Table I cpu_maspo2M (JSBSim-trained commander) ${n}v${n}: $(python3 -c "import json; s=json.load(open('$r'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")")" \
          || log "FAIL JAX Table I cpu_maspo2M ${n}v${n}"
      done
      CUDA_VISIBLE_DEVICES= RUNS=$CR CFG=paper4 RES=$RES LOGS=logs_v4 bash tests/jsbsim_table1.sh hier "$cm" cpu_maspo2M \
        >> logs_v4/table1_jsbsim.out 2>&1 || failed[$cm]=1
    fi
  fi
  [ "$todo" -eq 0 ] && break
  sleep 600
done
log "ctrl: JSBSim-side checks done"
