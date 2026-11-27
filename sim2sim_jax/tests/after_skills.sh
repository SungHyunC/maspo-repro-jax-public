#!/bin/bash
# Runs after the JAX skill curriculum (s2s.pipeline): GPU slots take jobs from one shared queue (logs/queue, one job per
# line, read between jobs, so the order can be edited while it runs). Jobs:
#   commander:<spo|ppo|mars>:<name>  tests/job_commander.sh (30M commander steps, export, Table I)
#   ablation                         tests/job_ablation.sh (attack L2 F-16 with v3's 20 envs x 300 steps)
#   run:<shell command>              anything else, e.g. "run:bash tests/run_fcspo.sh" (FC-SPO baseline)
# Every job gets $SLOT_GPU / $SLOT_CPUS, runs in its own process group (output in logs/slot_<name>.out) and resumes from
# its last save. Borrowed slots (C 3g, D 2g) stop their job while tests/gpu_guard.sh lists their slice in logs/released_gpus
# (someone else started using it): the job running there is stopped and put back at the front of the queue for the
# next free slot. They also leave when the queue is empty; the 1g slots keep polling while borrowed slots may still
# hand back jobs. Default queue: the paper's MA-SPO and MA-PPO on the 1g slots, FC-SPO on the 3g, MA-MARS (v3 addition)
# on the 2g.
# usage: setsid nohup taskset -c 120-127 tests/after_skills.sh [PIPELINE_PID] >> logs/after_skills.out 2>&1 &
# v4: LOGS=logs_v4 RUNS=runs_v4 HH=hh_runs_v4 (queue, slot outputs and event log in $LOGS; the skills it waits for in
# $RUNS / $HH; logs_v4/queue must exist). logs/released_gpus (tests/gpu_guard.sh) is shared by both.
# SLOTS_ONLY="A B": use only these slots (e.g. the two 1g slices, leaving the 3g / 2g to the other users).
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=   # no GPU unless a job names its slice
LOGS=${LOGS:-logs}; RUNS=${RUNS:-runs}; HH=${HH:-hh_runs}
mkdir -p runs_hier runs_ablation results "$LOGS"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGS/after_skills.log"; }
# name, MIG slice, cores, borrowed (1 = given back on release)
SLOTS=("A MIG-847ba8b3-9aff-5628-a4e5-ccce7bdef132 32-39 0"
       "B MIG-b7907664-3aca-5e01-9af2-e317a81dd7a9 40-47 0"
       "C MIG-36948a5e-d3a5-52cb-acab-a42de646a495 32-39 1"
       "D MIG-ab6ee6af-0b2e-5a8c-a5fd-94b7a1bf8f1f 40-47 1")
# 10-29 (reboot removed the MIG slices; user: run on the new RTX PRO 6000 under the guard): the slots can come from a file,
# one per line "name gpu cores borrowed [mps]"; a slot marked mps runs its jobs as clients of our MPS daemon (pipe in
# $MPS_DIR/pipe, started separately with CUDA_VISIBLE_DEVICES=<that GPU>), so several jobs share one GPU concurrently
SLOTS_FILE=${SLOTS_FILE:-$LOGS/slots}
[ -f "$SLOTS_FILE" ] && mapfile -t SLOTS < <(grep -v '^[[:space:]]*#' "$SLOTS_FILE" | grep -v '^[[:space:]]*$')
MPS_DIR=${MPS_DIR:-$(pwd -P)/$LOGS/mps}

if [ -n "${1:-}" ]; then
  log "waiting for the skill pipeline (pid $1)"
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi
missing=$(RUNS=$RUNS HH=$HH $PY - <<'EOF'
import json, os
from s2s.pipeline import jobs
R, H = os.environ["RUNS"], os.environ["HH"]
ok = lambda n: (os.path.exists(f"{R}/{n}/meta.json") and json.load(open(f"{R}/{n}/meta.json"))["step"] >= 30_000_000
                and os.path.exists(f"{H}/{n}/checkpoint.pt"))
print(" ".join(j["name"] for j in jobs(["f16", "A4"], [1, 2, 3, 4]) if not ok(j["name"])))
EOF
)
if [ -n "$missing" ]; then log "skills missing: $missing"; exit 1; fi
log "skills done (24/24)"
if [ "$LOGS" = logs ]; then
  [ -f logs/queue ] || printf '%s\n' "commander:spo:maspo" "commander:ppo:mappo" "run:bash tests/run_fcspo.sh" \
    "commander:mars:mamars" > logs/queue
elif [ ! -f "$LOGS/queue" ]; then log "no $LOGS/queue"; exit 1; fi

pop() { flock "$LOGS/.queue.lock" bash -c 'q=$1/queue; j=$(head -n 1 "$q" 2>/dev/null); [ -n "$j" ] && sed -i "1d" "$q"; printf "%s" "$j"' _ "$LOGS"; }
push_front() { flock "$LOGS/.queue.lock" bash -c 'f=$(mktemp "$2/.queue.XXXX"); { printf "%s\n" "$1"; cat "$2/queue"; } > "$f" && mv "$f" "$2/queue"' _ "$1" "$LOGS"; }
command_of() {
  case $1 in
    commander:*) IFS=: read -r _ algo name <<< "$1"; echo "bash tests/job_commander.sh $algo $name" ;;
    ablation) echo "bash tests/job_ablation.sh" ;;
    run:*) echo "${1#run:}" ;;
  esac
}

REL=${RELEASE_FILE:-logs/released_gpus}                    # written by tests/gpu_guard.sh (overridable for tests)
released() { grep -qxF "$1" "$REL" 2>/dev/null; }

queue_empty() { [ ! -s "$LOGS/queue" ]; }
busy_any() { ls "$LOGS"/.slot_*.running > /dev/null 2>&1; }

slot() {  # name gpu cores borrowed [mps]
  # A borrowed slot stops its job when tests/gpu_guard.sh lists its slice (someone else is on it), waits, and takes
  # jobs again once the slice is no longer listed. Every slot stays while any slot still runs a job (a stopped job
  # goes back to the front of the queue) and leaves when the queue is empty and nothing runs.
  local name=$1 gpu=$2 cpus=$3 borrowed=$4 mps=${5:-} job cmd pid stopped mpsenv=()
  [ "$mps" = mps ] && mpsenv=(CUDA_MPS_PIPE_DIRECTORY="$MPS_DIR/pipe" CUDA_MPS_LOG_DIRECTORY="$MPS_DIR/log")
  while true; do
    if [ "$borrowed" -eq 1 ] && released "$gpu"; then
      queue_empty && ! busy_any && break
      sleep 10; continue
    fi
    job=$(pop)
    if [ -z "$job" ]; then
      busy_any && { sleep 30; continue; }
      break
    fi
    cmd=$(command_of "$job")
    [ -z "$cmd" ] && { log "slot $name: unknown job $job"; continue; }
    log "slot $name (${gpu:0:12}): $job"
    touch "$LOGS/.slot_$name.running"
    env "${mpsenv[@]}" SLOT_GPU=$gpu SLOT_CPUS=$cpus setsid bash -c "$cmd" >> "$LOGS/slot_$name.out" 2>&1 &
    pid=$!
    stopped=0
    while kill -0 $pid 2>/dev/null; do
      if [ "$borrowed" -eq 1 ] && released "$gpu"; then
        log "slot $name: slice released, stopping $job (resumes from its last save on the next free slot)"
        kill -TERM -- -$pid 2>/dev/null
        for _ in $(seq 1 20); do kill -0 -- -$pid 2>/dev/null || break; sleep 1; done
        kill -KILL -- -$pid 2>/dev/null
        push_front "$job"
        stopped=1
        break
      fi
      sleep 10
    done
    rm -f "$LOGS/.slot_$name.running"
    [ $stopped -eq 1 ] && continue
    if wait $pid; then
      log "slot $name done: $job"
    elif [ "$borrowed" -eq 1 ] && released "$gpu"; then
      # 10-30: on a shared (MPS) GPU, stopping one client can crash the others (CUDA illegal address); a job that ends while
      # its slice is released is put back like a stopped one (it resumes from its last save)
      log "slot $name: job ended while the slice was released, back to the queue: $job"
      push_front "$job"
    else
      log "FAIL slot $name: $job"
    fi
  done
  log "slot $name left (${gpu:0:12})"
}

# markers of an earlier run of these slots (only our own: a second driver with other slots may share $LOGS, 10-29)
for s in "${SLOTS[@]}"; do set -- $s; rm -f "$LOGS/.slot_$1.running" "$LOGS/.slot_$1.borrowed"; done
pids=()
for s in "${SLOTS[@]}"; do
  set -- $s
  [ -n "${SLOTS_ONLY:-}" ] && [[ " $SLOTS_ONLY " != *" $1 "* ]] && continue
  slot "$1" "$2" "$3" "$4" "${5:-}" &
  pids+=($!)
  sleep 3                                   # slots take their first jobs in this order
done
wait "${pids[@]}"
log "all done"
