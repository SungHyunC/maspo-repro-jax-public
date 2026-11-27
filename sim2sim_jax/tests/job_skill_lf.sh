#!/bin/bash
# Long-flight (LF) fine-tuning of the v4 L4 skills (user 10-23 "고쳐볼래 한번 확인해서"), a job of tests/after_skills.sh.
# Diagnosis (tests/diag_crash.py, results_v4/crashdiag): under the commander most losses on both sides are self-crashes
# out of the 2.5-10 km altitude band (paper-protocol commander, 3v3: own crashes 0.90 / losses 1.38 per episode, median
# crash time 335 s), mostly while flying the attack skill; the skills trained on 100 s episodes (1000 decisions).
# Each skill continues from its L4 run (weights, Adam and KL state) at level 4 against the same L3 league, with H-decision
# episodes (default 3000 = 300 s), lr 1e-5 and no entropy bonus (the end state of L4), for STEPS steps; then a long-flight
# check in JAX (1000 episodes, horizon H, greedy) of the original and the fine-tuned skill. Resumes from its last save.
# Output: runs_v4lf/<task>_L4_<model>, results_v4/lf/<name>_{orig,lf}_h<H>.json
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> [H=3000] [STEPS=10000000] tests/job_skill_lf.sh <task>_L4_<model> [...]
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
H=${H:-3000}; STEPS=${STEPS:-10000000}
OPP="runs_v4/cannon_L3_f16 runs_v4/track_L3_f16 runs_v4/escape_L3_f16"
mkdir -p runs_v4lf results_v4/lf
summ() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"crash {100*s['agent_crashed']:.1f}% killed {100*s['agent_killed']:.1f}% kill {100*s['opp_killed']:.1f}% len {s['mean_length']:.0f}\")" 2>/dev/null || echo "-"; }
for name in "$@"; do
  task=${name%%_L4_*}; model=${name##*_L4_}; out=runs_v4lf/$name
  step=$([ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0)
  if [ "$step" -lt "$STEPS" ]; then
    init=runs_v4/$name; [ "$step" -gt 0 ] && init=$out           # resume from the last save
    log "START skill LF $name (horizon $H, to $((STEPS / 1000000))M, from $step) on ${SLOT_GPU:0:12}"
    CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train --task "$task" --level 4 --model "$model" \
      --continuous --tanh_mean --max_log_std 0 --l1_spawn all --num_envs 20 --rollout 300 --total_steps "$STEPS" \
      --start_step "$step" --lr0 1e-5 --lr1 1e-5 --ent0 0 --ent1 0 --horizon "$H" --init_from "$init" --opp $OPP \
      --out "$out" >> "$LOGS/skill_lf_$name.out" 2>&1
    step=$([ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0)
    [ "$step" -ge "$STEPS" ] || { log "STOP  skill LF $name at $step"; exit 1; }
    log "DONE  skill LF $name"
  fi
  for v in orig lf; do
    run=runs_v4/$name; [ $v = lf ] && run=$out
    res=results_v4/lf/${name}_${v}_h${H}.json
    [ -f "$res" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_jax.py --jax_run "$run" \
      --task "$task" --level 4 --model "$model" --episodes 1000 --horizon "$H" --opp $OPP --out "$res" \
      >> "$LOGS/skill_lf_$name.out" 2>&1 || log "FAIL long-flight check $name $v"
  done
  log "skill LF $name long-flight check (${H} decisions, greedy): orig $(summ results_v4/lf/${name}_orig_h${H}.json) | LF $(summ results_v4/lf/${name}_lf_h${H}.json)"
done
