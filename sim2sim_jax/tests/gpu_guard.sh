#!/bin/bash
# Borrowed MIG slices. 11-16 (user: "메모리 남으면 바로바로 넣어줘 우리 어차피 적잖아"): a borrowed slice is used while
# enough of its memory is left for us, also when other users run on it. Every GUARD_INTERVAL seconds it reads nvidia-smi's
# MIG table (memory used / total per GPU instance) and process table (MIG UUID <-> GPU-instance id in nvidia-smi's device
# order; a process is ours by owner and working directory) and computes, per borrowed slice, the memory left for us =
# total - memory used by other users' processes. A slice is listed in logs/released_gpus (s2s.pipeline and
# tests/after_skills.sh stop their job there; it resumes from its last save on another slot, and start nothing there)
# when that drops below GUARD_KEEP_MIB, and taken again once it has stayed at or above GUARD_TAKE_MIB for GUARD_SETTLE
# seconds. Until 11-16 any other user's process released the slice and it was taken back only after 1800 s without one.
# A whole GPU (GPU-..., the RTX PRO 6000 of 10-29) keeps that rule: released while another user's compute process is on
# it, taken back after GUARD_COOLDOWN s without one. Runs while PID is alive, then clears the list.
# usage: setsid nohup taskset -c 120-127 tests/gpu_guard.sh PID UUID [UUID ...] >> logs/gpu_guard.out 2>&1 &
#        GUARD_INTERVAL (10 s), GUARD_TAKE_MIB (3000), GUARD_KEEP_MIB (1500), GUARD_SETTLE (60 s), GUARD_COOLDOWN (1800 s)
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
REL=${GUARD_RELEASE_FILE:-logs/released_gpus}           # overridable for tests
LOGF=${GUARD_LOG:-logs/after_skills.log}
INTERVAL=${GUARD_INTERVAL:-10}
TAKE=${GUARD_TAKE_MIB:-3000}
KEEP=${GUARD_KEEP_MIB:-1500}
SETTLE=${GUARD_SETTLE:-60}
COOLDOWN=${GUARD_COOLDOWN:-1800}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOGF"; }
write_rel() {  # the released UUIDs, atomically
  local f
  f=$(mktemp "$(dirname "$REL")/.released.XXXX")
  for u in "$@"; do echo "$u"; done > "$f" && mv "$f" "$REL"
}
WHILE=$1; shift                                         # a pid, or several as a comma list (runs while any lives)
alive() { local p; for p in ${WHILE//,/ }; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
declare -A good_since
log "gpu guard: borrowing $* (MIG: used while at least ${KEEP} MiB are left for us, taken after ${SETTLE}s with ${TAKE} MiB)"
while alive; do
  # one line per borrowed UUID: uuid <TAB> MiB left for us <TAB> what the other users hold
  state=$(python3 - "$ROOT" "$@" <<'PY'
import os, re, subprocess, sys
root, borrowed = sys.argv[1], sys.argv[2:]
run = lambda *a: subprocess.run(list(a), capture_output=True, text=True).stdout
uuids = re.findall(r"UUID: (MIG-[0-9a-f-]+)", run("nvidia-smi", "-L"))
gis = re.findall(r"GPU Instance ID\s*:\s*(\d+)", run("nvidia-smi", "-q"))
gi_of = {u: gi for u, gi in zip(uuids, gis)}
table = run("nvidia-smi")
total = {}                                 # MIG table: "|  0    6   0   1  |   11902MiB / 19968MiB  | ..."
for m in re.finditer(r"\|\s+\d+\s+(\d+)\s+\d+\s+\d+\s+\|\s+(\d+)MiB\s*/\s*(\d+)MiB", table):
    total[m.group(1)] = int(m.group(3))
procs = table[table.find("Processes:"):] if "Processes:" in table else ""


def ours(pid):
    """None if the process has exited (10-21: it no longer uses the slice), else whether it is this project's."""
    try:
        uid = os.stat(f"/proc/{pid}").st_uid
        cwd = os.readlink(f"/proc/{pid}/cwd") if uid == os.getuid() else ""
        comm = open(f"/proc/{pid}/comm").read().strip()
    except OSError:
        return None
    return uid == os.getuid() and (os.path.realpath(cwd).startswith(root) or comm.startswith("nvidia-cuda-mps"))


other, who = {}, {}
for line in procs.splitlines():            # GPU GI CI PID Type Name Memory
    m = re.match(r"\|\s+\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+(C|G|C\+G)\s+(.*?)\s+(\d+)MiB\s*\|", line)
    if not m or ours(m.group(3)) in (None, True):
        continue
    other[m.group(1)] = other.get(m.group(1), 0) + int(m.group(6))
    who.setdefault(m.group(1), f"pid {m.group(3)} {m.group(5).strip()} {m.group(6)}MiB")
for u in borrowed:
    if u.startswith("MIG-"):
        gi = gi_of.get(u)
        if gi is None or gi not in total:
            print(f"{u}\t0\tslice not found")          # cannot read it: do not use it
        else:
            print(f"{u}\t{total[gi] - other.get(gi, 0)}\t{who.get(gi, 'no other user')}, {other.get(gi, 0)} of {total[gi]} MiB")
# whole GPUs (10-29): any other user's compute process releases it (0 left), none -> free
whole = [u for u in borrowed if u.startswith("GPU-")]
if whole:
    hit = {}
    q = run("nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits")
    for line in q.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 4 and f[0] in whole and ours(f[1]) is False:
            hit.setdefault(f[0], f"pid {f[1]} {f[2]} {f[3]}MiB")
    for u in whole:
        print(f"{u}\t{0 if u in hit else 10 ** 9}\t{hit.get(u, 'no other user')}")
PY
)
  now=$(date +%s)
  released=()
  [ -f "$REL" ] && mapfile -t released < "$REL"
  isrel() { printf '%s\n' "${released[@]}" | grep -qxF "$1"; }
  changed=0
  keep=()
  while IFS=$'\t' read -r u left what; do
    [ -z "$u" ] && continue
    settle=$SETTLE; [[ $u == GPU-* ]] && settle=$COOLDOWN
    if [ "$left" -lt "$KEEP" ]; then
      unset "good_since[$u]"
      if isrel "$u"; then keep+=("$u"); else
        keep+=("$u"); changed=1
        log "gpu guard: ${u:0:12} has ${left} MiB left for us ($what) -> released"
      fi
      continue
    fi
    if [ "$left" -ge "$TAKE" ]; then
      [ -z "${good_since[$u]:-}" ] && good_since[$u]=$now
    else
      unset "good_since[$u]"
    fi
    if isrel "$u"; then
      if [ -n "${good_since[$u]:-}" ] && [ $(( now - good_since[$u] )) -ge "$settle" ]; then
        changed=1; log "gpu guard: ${u:0:12} has ${left} MiB left for us ($what) -> borrowed again"
      else
        keep+=("$u")
      fi
    fi
  done <<< "$state"
  for u in "${released[@]}"; do                 # listed slices not read this round (or not ours to guard) stay listed
    [ -z "$u" ] && continue
    printf '%s\n' "$state" | cut -f1 | grep -qxF "$u" || keep+=("$u")
  done
  [ "$changed" -eq 1 ] && write_rel "${keep[@]}"
  sleep "$INTERVAL"
done
write_rel
log "gpu guard: stopped"
