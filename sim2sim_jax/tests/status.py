"""One-screen progress of the sim2sim training: skill curriculum, commanders / FC-SPO, queue, GPU slices, events.
usage: python3 tests/status.py        (repeat: watch -n 60 python3 tests/status.py)
       python3 tests/status.py v4     (v4 = continuous actions: runs_v4, runs_hier_v4, results_v4, logs_v4)
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from s2s.pipeline import jobs  # noqa: E402

STEPS = 30_000_000
V4 = sys.argv[1:2] == ["v4"]
RUNS, HIER, RES, LOGS = ("runs_v4", "runs_hier_v4", "results_v4", "logs_v4") if V4 else ("runs", "runs_hier", "results", "logs")
SLICES = {"MIG-36948a5e": "3g", "MIG-ab6ee6af": "2g", "MIG-b7907664": "1g-a", "MIG-847ba8b3": "1g-b"}


def last_log(d):
    p = os.path.join(ROOT, d, "train_log.jsonl")
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4096))
            return json.loads(f.read().decode(errors="ignore").strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return None


def alive(d):
    try:
        pid, gpu = open(os.path.join(ROOT, d, "PID")).read().split()
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
        return SLICES.get(gpu[:12], gpu[:12]) if "s2s." in cmd else None
    except (OSError, ValueError):
        return None


def proc_alive(pattern):
    """a process whose command line matches pattern (regex), not counting shells run with -c: those that launched a
    job keep its whole command text and would match after the job itself has ended"""
    rx = re.compile(pattern)
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                args = [a.decode(errors="replace") for a in f.read().split(b"\0") if a]
        except OSError:
            continue
        if len(args) >= 2 and args[1] == "-c":
            continue
        if rx.search(" ".join(args)):
            return True
    return False


def hours(sec):
    return f"{sec / 3600:4.1f}h"


def main():
    print(time.strftime("== sim2sim 진행 상황  %m-%d %H:%M") + ("  [v4: 연속 행동, JAX/GPU]" if V4 else ""))
    # ---- skills
    rows, tot, ndone = [], 0, 0
    for j in jobs(["f16", "A4"], [1, 2, 3, 4]):
        d = f"{RUNS}/{j['name']}"
        x = last_log(d)
        step = x["step"] if x else 0
        meta = os.path.join(ROOT, d, "meta.json")
        done = os.path.exists(meta) and json.load(open(meta))["step"] >= STEPS
        slot = alive(d)
        tot += STEPS if done else step
        ndone += done
        if done:
            state = "완료"
        elif slot:
            eta = hours((STEPS - step) / x["steps_per_sec"]) if x else "-"
            state = f"학습 중 {slot:5s} {step / 1e6:5.1f}M  {x['steps_per_sec']:5.0f}/s  남은 {eta}" if x else f"학습 중 {slot}"
        elif step:
            state = f"멈춤({step / 1e6:.1f}M, 재개 대기)"
        else:
            state = "대기"
        res = f"격추 {x['opp_killed']:.2f} 피격 {x['agent_killed']:.2f} 추락 {x['agent_crashed']:.2f}" if x else ""
        rows.append(f"  {j['name']:14s} {state:44s} {res}")
    print(f"-- 스킬 {ndone}/24 완료, 전체 {100 * tot / (24 * STEPS):.0f}%  (20 envs x 300 steps)")
    print("\n".join(rows))
    # ---- commanders / FC-SPO
    if V4:
        print("-- 지휘관 (2M에서 사본 runs_hier_v4/*_2M과 Table I, 이어서 30M)")
        names = ("maspo", "mappo", "mamars")
    else:
        print("-- 지휘관 / FC-SPO (30M; v3sk_ = v3 스킬 대조 실험, 10-12 중단)")
        names = ("maspo", "mappo", "mamars", "fcspo", "v3sk_maspo", "v3sk_mappo", "v3sk_mamars")
    for name in names:
        d = f"{HIER}/{name}"
        x = last_log(d)
        if not x:
            print(f"  {name:11s} 대기")
            continue
        left = (STEPS - x["step"]) / x["steps_per_sec"]
        print(f"  {name:11s} {x['step'] / 1e6:5.1f}M  {x['steps_per_sec']:5.0f}/s  남은 {hours(left)}  승 {x['win']:.2f} "
              f"패 {x['loss']:.2f} 판당 격추 {x['kills_per_ep']:.2f} 피격 {x['deaths_per_ep']:.2f}")
    tabs = sorted(os.path.basename(p)[7:-5] for p in glob.glob(os.path.join(ROOT, RES, "table1_*.json")))
    print(f"-- Table I 결과 {len(tabs)}개: {', '.join(tabs) if tabs else '아직 없음'}")
    # ---- control
    q = os.path.join(ROOT, LOGS, "queue")
    queue = [l.strip() for l in open(q)] if os.path.exists(q) else []
    rel = os.path.join(ROOT, "logs", "released_gpus")
    released = [SLICES.get(l.strip()[:12], l.strip()) for l in open(rel)] if os.path.exists(rel) else []
    print(f"-- 대기열: {', '.join(queue) if queue else '(비었거나 스킬 완료 전)'}")
    if V4:
        print(f"-- 관리: v4 실행 스크립트 {'O' if proc_alive('tests/run_v4.sh') else 'X'}  "
              f"스킬 파이프라인 {'O' if proc_alive('s2s.pipeline .*runs_v4') else 'X'}  "
              f"검증 감시 {'O' if proc_alive('tests/v4_check.sh') else 'X'}  "
              f"CPU 2M 사본 감시 {'O' if proc_alive('tests/v4_cpu_2m.sh') else 'X'}  "
              f"GPU 감시 {'O' if proc_alive('tests/gpu_guard.sh') else 'X'}  반납된 슬라이스: {', '.join(released) or '없음'}")
    else:
        print(f"-- 관리: 파이프라인 {'O' if proc_alive('^[^ ]*python[^ ]* -m s2s.pipeline') else 'X'}  대기 스크립트 "
          f"{'O' if proc_alive('^/bin/bash tests/after_skills.sh') else 'X'}  "
          f"감시 {'O' if proc_alive('^/bin/bash tests/gpu_guard.sh') else 'X'}  "
          f"반납된 슬라이스: {', '.join(released) if released else '없음'}")
    # ---- GPU
    r = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    smi = r.stdout
    if r.returncode != 0:
        print(f"-- GPU: nvidia-smi 오류 ({(r.stdout + r.stderr).strip().splitlines()[0]}) - 돌던 학습은 계속되지만 새 GPU 작업은 시작 불가")
    uuids = re.findall(r"UUID: (MIG-[0-9a-f-]+)", subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    gis = re.findall(r"GPU Instance ID\s*:\s*(\d+)", subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True).stdout)
    name_of = {gi: SLICES.get(u[:12], u[:12]) for u, gi in zip(uuids, gis)}
    use = {n: [] for n in name_of.values()}
    procs = smi[smi.find("Processes:"):] if "Processes:" in smi else ""
    for line in procs.splitlines():
        m = re.match(r"\|\s+\d+\s+(\S+)\s+\S+\s+(\S+)\s+(?:C|G|C\+G)\s+(.*?)\s+(\d+)MiB\s*\|", line)
        if m:
            mine = os.path.realpath(f"/proc/{m.group(2)}/cwd").startswith(ROOT) if os.path.exists(f"/proc/{m.group(2)}") else False
            use.setdefault(name_of.get(m.group(1), m.group(1)), []).append(f"{'ours' if mine else 'OTHER'}:{m.group(4)}MiB")
    print("-- GPU: " + "  ".join(f"{n} [{' '.join(v) if v else '비어 있음'}]" for n, v in sorted(use.items())))
    # ---- events
    for f in ("pipeline.log", "after_skills.log"):
        p = os.path.join(ROOT, LOGS, f)
        if os.path.exists(p):
            print(f"-- 최근 {f}")
            for l in open(p).read().splitlines()[-3:]:
                print("  " + l)


if __name__ == "__main__":
    main()
