"""Render the replay clip set (real JSBSim battles from R/replays/data) one after another.

python render_clips.py [--only clip01,clip03] [--samples 32] [--preview] [--list]
Runs Blender headless for each clip (scripts/render_replay.py) and writes renders/replays/<name>.mp4,
<name>.labels.json and renders/replays/stills/<name>_f*.png. Log: renders/replays/render_clips.log
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER = os.environ.get("BLENDER", "blender")
RD = os.path.normpath(os.path.join(HERE, "..", "..", "replays", "data"))
OUT = os.path.normpath(os.path.join(HERE, "..", "renders", "replays"))

# name: (scenario, story, args)
CLIPS = {
    "clip01_a_maspo_best_follow_kill": (
        "a_maspo_best", "Strong MA-SPO win: B3 (F-16) pulls up and shoots down R6 at t=99.1 s",
        "--start 86 --end 101 --speed 1.2 --camera follow --focus B3"),
    "clip02_b_maspo_weak_floor_crash": (
        "b_maspo_weak", "Self-crash: B2 (A-4) dives through the 2.5 km altitude floor at t=289.1 s (no shield)",
        "--start 274 --end 292 --speed 1.5 --camera orbit --focus B2 --radius 1700 --elev 10 --az0 120 "
        "--orbit-speed 4 --sheet-grid --min-px 70"),
    "clip03_f_maspo_weak_shield_pullup": (
        "f_maspo_weak_shield", "Same battle with the test-time shield: B2 is pulled up at t=280.4 s and survives",
        "--start 274 --end 294 --speed 1.5 --camera orbit --focus B2 --radius 1700 --elev 10 --az0 120 "
        "--orbit-speed 4 --sheet-grid --min-px 70"),
    "clip04_e_d1b_gaming_orbit": (
        "e_d1b_gaming", "D1b waits while the scripted opponents crash (R6 ceiling 424.1 s, R5 floor 596.0 s)",
        "--start 405 --end 610 --speed 15 --camera orbit --elev 9 --zoom 0.62 --min-px 54"),
    "clip05_g_10v10_orbit": (
        "g_maspo_best_10v10", "10v10 overview, strongest MA-SPO commander (8 kills in this window)",
        "--start 25 --end 135 --speed 8 --camera orbit --elev 11 --zoom 0.68 --min-px 48"),
    "clip06_a_maspo_best_tactical": (
        "a_maspo_best", "Whole 3v3 win (189 s) from above at x14",
        "--start 0 --end 189.3 --speed 14 --camera tactical"),
    "clip07_h_duel_follow": (
        "h_duel_L4_vs_L3", "1v1 skill duel: attack L4 (blue) vs L3 (red), kill at t=50.3 s",
        "--start 38 --end 51.8 --camera follow --focus B1"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--labels-only", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, (sc, story, args) in CLIPS.items():
            print(f"{k}: {sc} | {story}\n    {args}")
        return
    os.makedirs(OUT, exist_ok=True)
    log = open(os.path.join(OUT, "render_clips.log"), "a", encoding="utf-8")
    names = a.only.split(",") if a.only else list(CLIPS)
    for name in names:
        name = next(k for k in CLIPS if k.startswith(name))
        sc, story, args = CLIPS[name]
        cmd = [BLENDER, "-b", "--factory-startup", "-P", os.path.join(HERE, "render_replay.py"), "--",
               "--replay", os.path.join(RD, sc + ".json"), "--samples", str(a.samples),
               "--out", os.path.join(OUT, name + ".mp4")] + args.split()
        if a.preview:
            cmd.append("--preview")
        if a.labels_only:
            cmd.append("--labels-only")
        t0 = time.time()
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} START {name}: {' '.join(cmd[5:])}\n")
        log.flush()
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        tail = "\n".join(l for l in r.stdout.splitlines() if l.startswith("[replay]") or "Error" in l)[-2000:]
        log.write(tail + "\n")
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} END {name}: exit {r.returncode}, {time.time() - t0:.0f} s\n")
        log.flush()
        print(f"{name}: exit {r.returncode} in {time.time() - t0:.0f} s")
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-2000:])


if __name__ == "__main__":
    main()
