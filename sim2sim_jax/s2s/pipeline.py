"""Train the whole HHMARL low-level skill curriculum in JAX (3 skills x L1-L4 x F-16 / A-4) on GPU slots.

Dependencies follow the v3 pipeline: L(n) starts from L(n-1) of the same skill and airframe; L3 fights the
same skill's L2 policy of the same airframe (self-play); L4 fights the cannon / track / escape L3 F-16 policies.
Every finished run is exported to <hh_runs>/<task>_L<n>_<model>/checkpoint.pt (HHMARL format) for JSBSim use.
Re-running resumes: finished runs (meta.json step >= target) are skipped.
usage: python -m s2s.pipeline --slots MIG-a:32-39 MIG-b:40-47 [--per_slot 1] [--steps 30000000] [--models f16 A4]
v4 (continuous actions): --runs runs_v4 --hh_runs hh_runs_v4 --logs logs_v4 --extra "--continuous ..."
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = ("cannon", "track", "escape")


def jobs(models, levels):
    out = []
    for m in models:
        for t in TASKS:
            for lv in levels:
                deps = [f"{t}_L{lv - 1}_{m}"] if lv > 1 else []
                opp = []
                if lv == 3:
                    opp = [f"{t}_L2_{m}"]
                elif lv == 4:
                    opp = [f"{x}_L3_f16" for x in TASKS]
                deps += [d for d in opp if d not in deps]
                out.append({"name": f"{t}_L{lv}_{m}", "task": t, "level": lv, "model": m, "deps": deps, "opp": opp})
    # ready jobs start longest chain of dependent jobs first (critical path); list order breaks ties
    height = {}
    for j in sorted(out, key=lambda j: -j["level"]):
        height[j["name"]] = 1 + max((height[k["name"]] for k in out if j["name"] in k["deps"]), default=0)
    return sorted(out, key=lambda j: -height[j["name"]])


def live_pid(run_dir):
    """(pid, gpu) of a training process recorded in <run_dir>/PID that is still running, else None."""
    p = os.path.join(run_dir, "PID")
    if not os.path.exists(p):
        return None
    try:
        pid, gpu = open(p).read().split()
        pid = int(pid)
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmd = f.read().decode(errors="ignore")
        if "s2s.train" in cmd and os.path.basename(os.path.normpath(run_dir)) in cmd.replace("\x00", " "):
            return pid, gpu
    except (OSError, ValueError):
        return None
    return None


def finished(run_dir, steps):
    p = os.path.join(run_dir, "meta.json")
    return os.path.exists(p) and json.load(open(p))["step"] >= steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", nargs="+", required=True, help="GPU_UUID:CPU_LIST entries")
    ap.add_argument("--per_slot", type=int, default=1)
    ap.add_argument("--max_jobs", type=int, default=0,
                    help="cap on concurrent runs, live runs on GPUs outside --slots included (default: number of slots)")
    ap.add_argument("--steps", type=int, default=30_000_000)
    ap.add_argument("--models", nargs="+", default=["f16", "A4"])
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    ap.add_argument("--hh_runs", default=os.path.join(ROOT, "hh_runs"))
    ap.add_argument("--logs", default=os.path.join(ROOT, "logs"), help="pipeline.log and one <job>.out per run")
    ap.add_argument("--extra", default="", help="extra args for s2s.train")
    ap.add_argument("--entropy_first_level_only", action="store_true",
                    help="v4 fix (10-13): no entropy bonus after level 1 (s2s.train --ent0 0 --ent1 0 for levels > 1)")
    ap.add_argument("--fresh_level_state", action="store_true",
                    help="v4 fix 3 (10-14): a level started from the previous level gets fresh Adam moments and KL "
                         "coefficient (HHMARL config key ll_fresh_level_state; s2s.train --fresh_level_state)")
    ap.add_argument("--restart_entropy", action="store_true",
                    help="v4 fix 3 (10-14): with --continue_schedules, the entropy schedule alone restarts at every level "
                         "(HHMARL config key ll_restart_entropy; s2s.train --ent_sched_offset 0)")
    ap.add_argument("--continue_schedules", action="store_true",
                    help="v4 fix 2 (10-14): lr / entropy schedules on the curriculum's global step, level n starting at "
                         "(n-1) x --steps (HHMARL config key ll_continue_schedules; s2s.train --sched_offset)")
    ap.add_argument("--release_file", default=os.path.join(ROOT, "logs", "released_gpus"),
                    help="MIG UUIDs to give back (one per line, written by tests/gpu_guard.sh): jobs there are stopped "
                         "and resumed from their last save on the other slots, nothing new starts there")
    ap.add_argument("--external", nargs="*", default=[],
                    help="NAME@GPU: a run started outside this pipeline (EXTERNAL marker) that occupies a slot of GPU")
    a = ap.parse_args()
    os.makedirs(a.runs, exist_ok=True)
    os.makedirs(a.hh_runs, exist_ok=True)
    os.makedirs(a.logs, exist_ok=True)
    js = jobs(a.models, a.levels)
    slots = []
    for s in a.slots:
        gpu, cpus = s.split(":")
        slots += [{"gpu": gpu, "cpus": cpus, "busy": None} for _ in range(a.per_slot)]
    done = {j["name"] for j in js if finished(os.path.join(a.runs, j["name"]), a.steps)}
    for e in a.external:          # legacy: NAME@GPU without a PID file
        nm, gpu = e.split("@")
        if nm in done:
            continue
        for sl in slots:
            if sl["gpu"] == gpu and sl["busy"] is None:
                sl["busy"] = f"external:{nm}"
                break
    for j in js:
        if j["name"] in done and not os.path.exists(os.path.join(a.hh_runs, j["name"], "checkpoint.pt")):
            subprocess.run([sys.executable, "-m", "s2s.export", os.path.join(a.runs, j["name"]), a.hh_runs, j["name"]], cwd=ROOT)
    running = {}
    log = open(os.path.join(a.logs, "pipeline.log"), "a")

    def say(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
    say(f"start: {len(js)} jobs, {len(done)} done, slots {len(slots)}")

    def released():
        try:
            return {x.strip() for x in open(a.release_file) if x.strip()}
        except OSError:
            return set()
    while True:
        rel = released()
        for name, (proc, slot, t0) in list(running.items()):
            if slot["gpu"] in rel and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                slot["busy"] = None
                del running[name]
                say(f"RELEASE {slot['gpu'][:12]}: stopped {name}, it resumes from its last save on another slot")
        for sl in slots:                      # adopted runs on a released slice
            if sl["gpu"] in rel and str(sl["busy"]).startswith("external:"):
                lp = live_pid(os.path.join(a.runs, sl["busy"].split(":", 1)[1]))
                if lp is not None:
                    os.kill(lp[0], 15)
                    say(f"RELEASE {sl['gpu'][:12]}: stopped adopted {sl['busy'][9:]} (pid {lp[0]})")
        for name, (proc, slot, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            slot["busy"] = None
            del running[name]
            if rc == 0 and finished(os.path.join(a.runs, name), a.steps):
                subprocess.run([sys.executable, "-m", "s2s.export", os.path.join(a.runs, name), a.hh_runs, name], cwd=ROOT)
                done.add(name)
                say(f"DONE  {name} ({(time.time() - t0) / 60:.1f} min)")
            else:
                say(f"FAIL  {name} rc={rc}")
                return 1
        # runs started by an earlier pipeline (live PID file): occupy a slot of their GPU and are waited for
        for j in js:
            d = os.path.join(a.runs, j["name"])
            if j["name"] in done or j["name"] in running:
                continue
            lp = live_pid(d)
            tag = f"external:{j['name']}"
            if lp is not None and not any(sl["busy"] == tag for sl in slots):
                for sl in slots:
                    if sl["gpu"] == lp[1] and sl["busy"] is None:
                        sl["busy"] = tag
                        say(f"ADOPT {j['name']} (pid {lp[0]}) on {lp[1][:12]}")
                        break
            if lp is None and any(sl["busy"] == tag for sl in slots) and not finished(d, a.steps):
                for sl in slots:
                    if sl["busy"] == tag:
                        sl["busy"] = None
                say(f"LOST  {j['name']}: its process ended before the target step; it will be resumed")
        for j in js:
            d = os.path.join(a.runs, j["name"])
            if j["name"] not in done and (os.path.exists(os.path.join(d, "EXTERNAL")) or live_pid(d) is not None
                                          or any(sl["busy"] == f"external:{j['name']}" for sl in slots)) \
                    and finished(d, a.steps) and live_pid(d) is None:
                subprocess.run([sys.executable, "-m", "s2s.export", d, a.hh_runs, j["name"]], cwd=ROOT)
                done.add(j["name"])
                for sl in slots:
                    if sl["busy"] == f"external:{j['name']}":
                        sl["busy"] = None
                say(f"DONE  {j['name']} (external run)")
        pending = [j for j in js if j["name"] not in done and j["name"] not in running
                   and not os.path.exists(os.path.join(a.runs, j["name"], "EXTERNAL"))
                   and live_pid(os.path.join(a.runs, j["name"])) is None]
        external = [j for j in js if j["name"] not in done and (os.path.exists(os.path.join(a.runs, j["name"], "EXTERNAL"))
                    or live_pid(os.path.join(a.runs, j["name"])) is not None)]
        if not pending and not running and not external:
            say("all done")
            return 0
        # live runs on GPUs outside --slots (e.g. while moving to other slices) count against --max_jobs
        unslotted = sum(j["name"] not in running and not any(sl["busy"] == f"external:{j['name']}" for sl in slots)
                        for j in external)
        cap = a.max_jobs or len(slots)
        for j in pending:
            if not all(d in done for d in j["deps"]):
                continue
            free = [s for s in slots if s["busy"] is None and s["gpu"] not in rel]
            if not free or sum(sl["busy"] is not None for sl in slots) + unslotted >= cap:
                break
            slot = free[0]
            out = os.path.join(a.runs, j["name"])
            cmd = ["taskset", "-c", slot["cpus"], sys.executable, "-m", "s2s.train", "--task", j["task"],
                   "--level", str(j["level"]), "--model", j["model"], "--total_steps", str(a.steps), "--out", out]
            if j["level"] > 1:
                cmd += ["--init_from", os.path.join(a.runs, j["deps"][0])]
            if j["opp"]:
                cmd += ["--opp"] + [os.path.join(a.runs, o) for o in j["opp"]]
            if os.path.exists(os.path.join(out, "meta.json")):      # resume an interrupted run of this level
                st = json.load(open(os.path.join(out, "meta.json")))["step"]
                cmd += ["--init_from", out, "--start_step", str(st)]
            cmd += a.extra.split()
            if a.entropy_first_level_only and j["level"] > 1:
                cmd += ["--ent0", "0", "--ent1", "0"]
            if a.continue_schedules:
                cmd += ["--sched_offset", str((j["level"] - 1) * a.steps)]
                if a.restart_entropy:
                    cmd += ["--ent_sched_offset", "0"]
            if a.fresh_level_state and j["level"] > 1 and not os.path.exists(os.path.join(out, "meta.json")):
                cmd += ["--fresh_level_state"]          # a new level, not the resume of an interrupted one
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=slot["gpu"], XLA_PYTHON_CLIENT_PREALLOCATE="false")
            lf = open(os.path.join(a.logs, f"{j['name']}.out"), "a")
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "PID"), "w") as f:
                f.write(f"{proc.pid} {slot['gpu']}")
            slot["busy"] = j["name"]
            running[j["name"]] = (proc, slot, time.time())
            say(f"START {j['name']} on {slot['gpu'][:12]} cpus {slot['cpus']}")
        time.sleep(10)


if __name__ == "__main__":
    sys.exit(main())
