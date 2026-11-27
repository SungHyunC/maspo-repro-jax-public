#!/usr/bin/env python3
"""v4 (continuous actions) progress of both runs on one screen.
CPU = HHMARL in JSBSim (HHMARL_AirCombat/repro/run_paper_spec4.sh), GPU = the JAX port (sim2sim_jax/tests/run_v4.sh).
Skills side by side, the sim2sim checks of finished skills (sim2sim_jax/tests/v4_check.sh), commanders (both to 30M
commander steps, 2M copies kept), Table I results, processes.
usage: python3 ~/sunghyun/GoogleDrive_MASPO_repro/v4_progress.py            (once)
       python3 ~/sunghyun/GoogleDrive_MASPO_repro/v4_progress.py --watch    (redraw every 60 s; --watch 30 = 30 s;
                                                                             Ctrl+C ends)
"""
import glob
import json
import os
import re
import subprocess
import time
import unicodedata

BASE = os.path.dirname(os.path.abspath(__file__))
HH = os.path.join(BASE, "HHMARL_AirCombat")
JX = os.path.join(BASE, "sim2sim_jax")
STEPS = 30_000_000
HIER_CPU = 30_000_000         # v4 CPU commanders (HIER_STEPS, 10-12: 30M); both sides keep a copy at 2M
TASKS = ("cannon", "track", "escape")
ALGOS = ("maspo", "mappo", "mamars")
TQDM = re.compile(r"(\d+)/(\d+) \[([^<\]]*)<([^,\]]*), *([\d.]+)(it/s|s/it)")
CURVE = re.compile(rb"(\d+)/30000000 \[[^\]]*mean_reward=(-?[\d.]+)")


def jload(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def tail(p, n=6000):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode(errors="ignore")
    except OSError:
        return ""


def pad(s, w):
    """left-justify to w terminal columns (Hangul and other wide characters take two)"""
    return s + " " * max(0, w - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s))


def alive(pattern):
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


def hrs(sec):
    return f"{sec / 3600:4.1f}h"


def eta(sec):
    return time.strftime("%m-%d %H:%M", time.localtime(time.time() + sec))


# ---------------------------------------------------------------- CPU (HHMARL, JSBSim)
def cpu_state():
    st = jload(os.path.join(HH, "repro", "state_spec4", "pipeline_status.json")) or {}
    return {k: set(st.get(k, [])) for k in ("running", "done", "failed", "pending")}


def cpu_job(name, st, target):
    """(text, steps done, seconds left or None)"""
    if name in st["done"] or os.path.exists(os.path.join(HH, "repro", "state_spec4", f"{name}.done")):
        return "완료", target, 0.0
    if name in st["failed"]:
        return "실패", 0, None
    if name in st["running"]:
        m = TQDM.findall(tail(os.path.join(HH, "repro", "logs_spec4", f"{name}.log")))
        if not m:
            return "시작 중", 0, None
        cur, tot, _, _, rate, unit = m[-1]
        cur, tot, rate = int(cur), int(tot), float(rate)
        rate = 1.0 / rate if unit == "s/it" and rate > 0 else rate
        left = (tot - cur) / rate if rate > 0 else None
        # HHMARL counts steps over the whole curriculum (level n runs to n x 30M): show them within the level
        cur, tot = cur - max(0, tot - STEPS), min(tot, STEPS)
        txt = f"{100 * cur / tot:3.0f}% {cur / 1e6:4.1f}M {rate:4.0f}/s 남은 {hrs(left) if left else '  - '}"
        return txt, cur, left
    return "대기", 0, None


def cpu_reward_at(name, step, half=500_000):
    """Mean of the CPU run's logged episode rewards within +-half steps of `step` (its learning curve from the tqdm
    lines of repro/logs_spec4/<name>.log), or None."""
    try:
        with open(os.path.join(HH, "repro", "logs_spec4", f"{name}.log"), "rb") as f:
            pts = [(int(a), float(b)) for a, b in CURVE.findall(f.read())]
    except OSError:
        return None
    near = [r for st, r in pts if abs(st - step) <= half]
    return sum(near) / len(near) if near else None


# ---------------------------------------------------------------- GPU (JAX)
def last_line(p):
    lines = tail(p, 4096).strip().splitlines()
    try:
        return json.loads(lines[-1])
    except (IndexError, ValueError):
        return None


def gpu_skill(name):
    d = os.path.join(JX, "runs_v4", name)
    meta = jload(os.path.join(d, "meta.json"))
    x = last_line(os.path.join(d, "train_log.jsonl"))
    kill = ""
    if x:      # the JAX run's mean episode reward next to the CPU run's at the same step (same batch and schedules)
        lvl = int(re.search(r"_L(\d)_", name).group(1))
        c = cpu_reward_at(name, x["step"] + (lvl - 1) * STEPS)      # the CPU log counts the whole curriculum
        kill = f" 보상 {x['mean_ep_reward']:5.1f}" + (f" (CPU {c:5.1f})" if c is not None else "")
    if meta and meta["step"] >= STEPS:
        return "완료" + kill, STEPS, 0.0
    try:
        pid = open(os.path.join(d, "PID")).read().split()[0]
        running = "s2s.train" in open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
    except (OSError, IndexError):
        running = False
    step = x["step"] if x else (meta["step"] if meta else 0)
    if running and x:
        left = (STEPS - x["step"]) / x["steps_per_sec"]
        return f"{100 * step / STEPS:3.0f}% {step / 1e6:4.1f}M {x['steps_per_sec']:4.0f}/s 남은 {hrs(left)}" + kill, step, left
    if running:
        return "시작 중", step, None
    return (f"멈춤 {step / 1e6:.1f}M" if step else "대기"), step, None


def gpu_commander(algo):
    d = os.path.join(JX, "runs_hier_v4", algo)
    x = last_line(os.path.join(d, "train_log.jsonl"))
    meta = jload(os.path.join(d, "meta.json"))
    snap = "2M 사본 O" if os.path.isdir(d + "_2M") else "2M 사본 -"
    if not x:
        return "대기"
    if meta and meta["step"] >= STEPS:
        return f"완료 (30M), {snap}"
    left = (STEPS - x["step"]) / x["steps_per_sec"]
    return (f"{x['step'] / 1e6:4.1f}M/30M {x['steps_per_sec']:4.0f}/s 남은 {hrs(left)} 승 {x['win']:.2f} 패 {x['loss']:.2f}, "
            f"{snap}")


def check_cell(r, task):
    """'reward / kill rate' (defend: '/ survival') of one skill evaluation, or '-'"""
    if not r:
        return "-"
    s = r.get("summary", r)
    v = 1.0 - s["agent_killed"] - s["agent_crashed"] if task == "escape" else s["opp_killed"]
    return f"{s['mean_return']:5.1f}/{v:4.2f}"


def table1(paths):
    """'3v3 37/20/43  5v5 ...' (win / draw / loss %) of the result files that exist."""
    out = []
    for n, p in paths:
        r = jload(p)
        if r:
            s = r.get("summary", r)
            out.append(f"{n}v{n} {100 * s['win']:.0f}/{100 * s['draw']:.0f}/{100 * s['loss']:.0f}")
    return "  ".join(out)


def main():
    print(time.strftime("== v4 통합 진행도  %m-%d %H:%M") + "   (CPU = HHMARL/JSBSim, GPU = JAX; 레벨당 30M 스텝)")
    st = cpu_state()
    rows, c_tot, g_tot, c_done, g_done, c_left, g_left = [], 0, 0, 0, 0, [], []
    for m in ("f16", "A4"):
        for t in TASKS:
            for lv in (1, 2, 3, 4):
                name = f"{t}_L{lv}_{m}"
                ct, cs, cl = cpu_job(name, st, STEPS)
                gt, gs, gl = gpu_skill(name)
                c_tot += cs
                g_tot += gs
                c_done += ct == "완료"
                g_done += gt.startswith("완료")
                if cl:
                    c_left.append((lv, cl))
                if gl:
                    g_left.append((lv, gl))
                rows.append(f"  {name:14s} {pad(ct, 36)} {gt}")
    print(f"-- 스킬 24개   CPU {c_done}/24 완료 (전체 {100 * c_tot / (24 * STEPS):.0f}%)   "
          f"GPU {g_done}/24 완료 (전체 {100 * g_tot / (24 * STEPS):.0f}%)")
    print(f"  {'':14s} {pad('CPU (JSBSim)', 36)} GPU (JAX)   보상 = 최근 평균 보상, (CPU x) = CPU가 같은 스텝에서 낸 값")
    print("\n".join(rows))
    for side, left in (("CPU", c_left), ("GPU", g_left)):
        if left:
            lv = min(l for l, _ in left)
            sec = max(s for l, s in left if l == lv)
            print(f"  {side}: 지금 도는 L{lv} 끝 예상 {eta(sec)}")

    print("-- 검증: 학습이 끝난 스킬을 두 시뮬레이터에서 결정적 정책으로 평가  (값 = 평균 보상/격추율, 방어는 /생존율)")
    print("   같은 정책 JAX vs JSBSim -> 시뮬레이터 일치,  JAX학습 vs CPU학습 (둘 다 JSBSim) -> 학습 결과 일치")
    res = os.path.join(JX, "results_v4")
    lines = []
    for m in ("f16", "A4"):
        for t in TASKS:
            for lv in (1, 2, 3, 4):
                name = f"{t}_L{lv}_{m}"
                c = {(src, sim): jload(os.path.join(res, f"check_{src}_{name}_{sim}.json"))
                     for src in ("jax", "cpu") for sim in ("jax", "jsbsim")}
                if any(c.values()):
                    lines.append(f"  {name:14s} " + "  ".join(f"{check_cell(c[k], t):>12s}" for k in
                                 (("jax", "jax"), ("jax", "jsbsim"), ("cpu", "jsbsim"), ("cpu", "jax"))))
    if lines:
        print(f"  {'':14s} " + "  ".join(f"{h:>12s}" for h in ("JAX학습@JAX", "JAX학습@JSB", "CPU학습@JSB", "CPU학습@JAX")))
        print("\n".join(lines))
    else:
        print("  아직 없음 (스킬 레벨이 끝날 때마다 자동으로 평가)")

    print("-- 지휘관 (CPU·GPU 모두 30M 지휘 스텝, 2M 시점 사본으로 2M 결과도 냄)")
    for a in ALGOS:
        ct, _, _ = cpu_job(f"spec_{a}", st, HIER_CPU)
        cpu2m = "2M 사본 O" if os.path.isdir(os.path.join(HH, "runs_spec4", f"hier_spec_f16_A4_{a}_2M")) else "2M 사본 -"
        print(f"  {a:7s} CPU {pad(ct + ', ' + cpu2m, 44)} GPU {gpu_commander(a)}")

    print("-- Table I 승/무/패 %")
    any_res = False
    for a in ALGOS:
        lines = [("CPU 2M  JSBSim", [(n, os.path.join(JX, "results_v4", f"table1_jsbsim_cpu_{a}_2M_{n}v{n}.json"))
                                      for n in (3, 5, 10)]),
                 ("CPU 30M JSBSim", [(n, os.path.join(HH, "repro", "results_spec4", f"table1_spec_{a}_{n}v{n}.json"))
                                      for n in (3, 5, 10)]),
                 ("GPU 2M  JAX   ", [(n, os.path.join(JX, "results_v4", f"table1_jax_{a}_2M_{n}v{n}.json")) for n in (3, 5, 10)]),
                 ("GPU 2M  JSBSim", [(n, os.path.join(JX, "results_v4", f"table1_jsbsim_{a}_2M_{n}v{n}.json")) for n in (3, 5, 10)]),
                 ("GPU 30M JAX   ", [(n, os.path.join(JX, "results_v4", f"table1_jax_{a}_{n}v{n}.json")) for n in (3, 5, 10)]),
                 ("GPU 30M JSBSim", [(n, os.path.join(JX, "results_v4", f"table1_jsbsim_{a}_{n}v{n}.json")) for n in (3, 5, 10)])]
        for label, paths in lines:
            txt = table1(paths)
            if txt:
                any_res = True
                print(f"  {a:7s} {label}  {txt}")
    if not any_res:
        print("  아직 없음 (논문 MA-SPO 90/3/7 · 87/4/9 · 83/6/11, v3 CPU MA-SPO 승률 37 · 30 · 21%)")

    print(f"-- 프로세스: CPU 파이프라인 {'O' if alive('repro/pipeline.py --experiment paper_spec4') else 'X'}   "
          f"GPU 실행 스크립트 {'O' if alive('tests/run_v4.sh') else 'X'} "
          f"(스킬 파이프라인 {'O' if alive('s2s.pipeline .*runs_v4') else 'X'}, "
          f"검증 감시 {'O' if alive('tests/v4_check.sh') else 'X'}, CPU 2M 사본 감시 {'O' if alive('tests/v4_cpu_2m.sh') else 'X'})")
    rel = os.path.join(JX, "logs", "released_gpus")
    released = {l.strip()[:12] for l in open(rel) if l.strip()} if os.path.exists(rel) else set()
    state = lambda u: "반납됨(다른 사용자)" if u in released else "사용 중"
    print(f"   GPU: 1g 2개 + 빌린 3g({state('MIG-36948a5e')})·2g({state('MIG-ab6ee6af')}), "
          f"감시 {'O' if alive('tests/gpu_guard.sh') else 'X'} - 다른 사용자가 오면 10초 안에 반납, 30분 비면 다시 사용")
    print("   자세히: CPU bash HHMARL_AirCombat/repro/progress_spec4.sh   GPU python3 sim2sim_jax/tests/status.py v4")


if __name__ == "__main__":
    import contextlib
    import io
    import sys
    if sys.argv[1:2] in (["--watch"], ["-w"]):
        sec = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        try:
            while True:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    main()
                print("\033[H\033[2J" + buf.getvalue() + f"({sec}초마다 갱신, 끝내려면 Ctrl+C)", end="", flush=True)
                time.sleep(sec)
        except KeyboardInterrupt:
            print()
    else:
        main()
