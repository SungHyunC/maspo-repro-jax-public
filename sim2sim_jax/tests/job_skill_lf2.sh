#!/bin/bash
# Safe skills (C1, user 10-27 "B,C도 같이 진행시켜줘"): long-flight fine-tuning v2 of a v4 L4 skill as an "L5 stage" of
# the v4 curriculum, a job of tests/after_skills.sh. LF v1 (tests/job_skill_lf.sh: 10M steps, lr 1e-5, no entropy)
# barely moved the policies; here the entropy bonus restarts (0.05 -> 0 over 3M steps, as at every v4 level), the lr
# continues at the L4 end value (1e-5) and the stage runs STEPS (30M) steps. It continues from the L4 run (weights,
# Adam and KL state) at level 4 against the same L3 league, with H-decision episodes (default 3000 = 300 s).
# Arms: lf2    = the stage alone
#       lf2alt = plus the potential-based altitude shaping (s2s.train --alt_shaping W, zero inside 4-8.5 km)
# Then the long-flight check in JAX (1000 episodes, horizon H, greedy; the original's is results_v4/lf/<name>_orig_h3000.json).
# Output: runs_v4lf2/<name>_<arm>, results_v4/lf2/<name>_<arm>_h<H>.json
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> [H=3000] [STEPS=30000000] [W=5] tests/job_skill_lf2.sh <task>_L4_<model> <lf2|lf2alt>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
LOGS=logs_v4
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
H=${H:-3000}; STEPS=${STEPS:-30000000}; W=${W:-5}
name=$1; arm=$2
case $arm in lf2) extra="" ;; lf2alt) extra="--alt_shaping $W" ;; *) log "FAIL skill LF2: unknown arm $arm"; exit 1 ;; esac
OPP="runs_v4/cannon_L3_f16 runs_v4/track_L3_f16 runs_v4/escape_L3_f16"
task=${name%%_L4_*}; model=${name##*_L4_}; out=runs_v4lf2/${name}_$arm
mkdir -p runs_v4lf2 results_v4/lf2
summ() { python3 -c "import json; s=json.load(open('$1'))['summary']; print(f\"crash {100*s['agent_crashed']:.1f}% killed {100*s['agent_killed']:.1f}% kill {100*s['opp_killed']:.1f}% len {s['mean_length']:.0f}\")" 2>/dev/null || echo "-"; }
step=$([ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0)
if [ "$step" -lt "$STEPS" ]; then
  init=runs_v4/$name; [ "$step" -gt 0 ] && init=$out             # resume from the last save
  log "START skill LF2 ${name}_$arm (horizon $H, to $((STEPS / 1000000))M, from $step) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train --task "$task" --level 4 --model "$model" \
    --continuous --tanh_mean --max_log_std 0 --l1_spawn all --num_envs 20 --rollout 300 --total_steps "$STEPS" \
    --start_step "$step" --lr0 1e-5 --lr1 1e-5 --ent0 0.05 --ent1 0 --ent_steps 3000000 --ent_sched_offset 0 \
    --horizon "$H" --init_from "$init" --opp $OPP $extra --out "$out" >> "$LOGS/skill_lf2_${name}_$arm.out" 2>&1
  step=$([ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0)
  [ "$step" -ge "$STEPS" ] || { log "STOP  skill LF2 ${name}_$arm at $step"; exit 1; }
  log "DONE  skill LF2 ${name}_$arm"
fi
res=results_v4/lf2/${name}_${arm}_h${H}.json
[ -f "$res" ] || CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_jax.py --jax_run "$out" \
  --task "$task" --level 4 --model "$model" --episodes 1000 --horizon "$H" --opp $OPP --out "$res" \
  >> "$LOGS/skill_lf2_${name}_$arm.out" 2>&1 || log "FAIL long-flight check LF2 ${name}_$arm"
log "skill LF2 ${name}_$arm long-flight check (${H} decisions, greedy): orig $(summ results_v4/lf/${name}_orig_h${H}.json) | LF v1 $(summ results_v4/lf/${name}_lf_h${H}.json) | $arm $(summ "$res")"
