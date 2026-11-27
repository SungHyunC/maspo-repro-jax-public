#!/bin/bash
# Control experiment (user 10-19): a JAX-trained MA-SPO commander under the paper protocol (defaults of s2s.train_hier:
# mixed 40/40/20 opponents, 40 envs x 75 commander steps) to 2M commander steps on the CPU (JSBSim)-trained v4 skills
# (runs_v4cpu, HHMARL throttle cut 0.9), to compare with HHMARL's own commander trained the same way in JSBSim
# (HHMARL runs_ctrl4/hier_spec_f16_A4_maspo, repro/run_ctrl4.sh). Table I in JAX (1000 episodes) and JSBSim (300/200/100).
# A job of tests/after_skills.sh (LOGS=logs_v4); resumes from its last save.
# usage: SLOT_GPU=<MIG UUID> SLOT_CPUS=<cores> tests/job_ctrl_commander.sh <seed>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
s=$1; name=cspo2M_s$s
SK=runs_v4cpu; HH=hh_runs_v4cpu; RES=results_ctrl4; LOGS=logs_v4; out=runs_hier_ctrl4/$name
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
step() { [ -f "$out/meta.json" ] && python3 -c "import json; print(json.load(open('$out/meta.json'))['step'])" || echo 0; }
mkdir -p runs_hier_ctrl4 "$RES"
exec 9> "runs_hier_ctrl4/.$name.lock"
flock 9
if [ "$(step)" -lt 2000000 ]; then
  log "START ctrl commander $name (JAX, paper protocol, CPU skills, to 2M, from $(step)) on ${SLOT_GPU:0:12}"
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY -m s2s.train_hier --skills "$SK" --algo spo \
    --total_steps 2000000 --num_envs 40 --rollout 75 --resume --throttle_max 0.9 --seed "$s" --out "$out" \
    >> "$LOGS/ctrl_$name.out" 2>&1
  [ "$(step)" -ge 2000000 ] || { log "STOP  ctrl commander $name at step $(step)"; exit 1; }
  log "DONE  ctrl commander $name to 2M"
fi
for n in 3 5 10; do
  res=$RES/table1_jax_ctrl_${name}_${n}v${n}.json
  [ -f "$res" ] && continue
  CUDA_VISIBLE_DEVICES=$SLOT_GPU taskset -c "$SLOT_CPUS" $PY tests/eval_hier_jax.py --jax_run "$out" --skills "$SK" \
    --n $n --episodes 1000 --throttle_max 0.9 --out "$res" >> "$LOGS/table1_jax.out" 2>&1 \
    && log "JAX    Table I ctrl_${name} ${n}v${n}: $(python3 -c "import json; s=json.load(open('$res'))['summary']; print(f\"{100*s['win']:.0f}/{100*s['draw']:.0f}/{100*s['loss']:.0f}\")")" \
    || log "FAIL JAX Table I ctrl_${name} ${n}v${n}"
done
CUDA_VISIBLE_DEVICES= $PY -c "from s2s.train_hier import export_commander as e; e('$out', '$HH', 'hier_ctrl_$name')" \
  >> "$LOGS/table1_jsbsim.out" 2>&1 || { log "FAIL export ctrl_${name}"; exit 1; }
CUDA_VISIBLE_DEVICES= RUNS=$HH CFG=paper4 RES=$RES LOGS=$LOGS setsid nohup bash tests/jsbsim_table1.sh hier \
  "hier_ctrl_$name" "ctrl_$name" >> "$LOGS/table1_jsbsim.out" 2>&1 < /dev/null 9>&- &
