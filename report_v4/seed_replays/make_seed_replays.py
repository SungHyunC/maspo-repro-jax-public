"""Per-commander battle replays for the seed dashboard.

One fixed JSBSim battle for every exported commander (sim2sim_jax/hh_runs_v4/hier_* without the _2M/_5M snapshots, and
sim2sim_jax/hh_runs_v4safe/hier_*), all on the same Table I 3v3 seed BATTLE_SEED (identical starting conditions), drawn
by the paper code's own pygame + OpenGL renderer: HHMARL repro/watch.py through watch_ext.py (situation token / target
selection for ext_obs_* / ext_tgt_* commanders), headless on Mesa llvmpipe (CPU only, no GPU).
Video: drawn at 1280x720 and scaled 2x down to 640x360 while recording (anti-aliased: sharper HUD, about half the
bitrate), about 35 s (frame_skip from the battle length: the commander's Table I per-episode file, else a dry run
without drawing), H.264 CRF 31; a file above MAX_BYTES is encoded again in two passes to TARGET_BYTES.
Commanders without an hh_runs_v4 export (11-20): sim2sim_jax/hh_runs_v4_replay/replay_conditions.json, written by
export_replay_commanders.py, lists them under their dashboard tags with their own evaluation conditions (skill library,
shield, flat FC policy); they are rendered the same way with those conditions and a note saying which.
Only what is missing is rendered (videos/<tag>.mp4 + work/<tag>.json); manifest.json is rewritten after every video.
Each video is one `flock sim2sim_jax/logs/.jsbsim_eval.lock nice -n 10 taskset -c 112-119 ...` job, so the JSBSim batch
evaluations take turns with it; a pause between videos lets a waiting evaluation take the lock first.

usage: python3 report_v4/seed_replays/make_seed_replays.py [--only TAG ...] [--force] [--list]
       stop after the current video: touch report_v4/seed_replays/STOP
"""
import argparse
import atexit
import fcntl
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
HH = os.path.join(BASE, "HHMARL_AirCombat")
JX = os.path.join(BASE, "sim2sim_jax")
PY = os.path.join(HH, "venv_render", "bin", "python")
WATCH = os.path.join(HERE, "watch_ext.py")
FFMPEG = (sorted(glob.glob(os.path.join(HH, "venv_render", "lib", "python3*", "site-packages", "imageio_ffmpeg",
                                        "binaries", "ffmpeg-*"))) or ["ffmpeg"])[0]
LOCK = os.path.join(JX, "logs", ".jsbsim_eval.lock")
CPUS = "112-119"
VIDEOS, WORK = os.path.join(HERE, "videos"), os.path.join(HERE, "work")
MANIFEST, STOP = os.path.join(HERE, "manifest.json"), os.path.join(HERE, "STOP")
RESULTS = os.path.join(JX, "results_v4")
RUNS = [os.path.join(JX, "hh_runs_v4"), os.path.join(JX, "hh_runs_v4safe")]
REPLAY = os.path.join(JX, "hh_runs_v4_replay", "replay_conditions.json")   # commanders exported for the replays only
SKIP_TAG = re.compile(r"_(2|5)M$")                    # partial snapshots

BATTLE_SEED = 100203
SEED_REASON = ("Table I 3v3 JSBSim seed (100000-100299) whose outcome best tracks the commanders' overall strength: over "
               "the 75 commanders with per-episode Table I files, winning this battle correlates with the Table I win rate "
               "(r = 0.60, best of the 300 seeds; Spearman 0.49 for enemies down minus own losses); typical outcome mix "
               "(76 % win / 9 % loss / 15 % draw vs. 81 % average win rate) and real dogfights (1.1 enemies shot down per "
               "battle on average, 2 or more for a third of the commanders); median length 330 decisions (8 min of flight)")
BATTLE_ARGS = ["--config_set", "paper4", "--template", "hier_spec", "--n", "3", "--strategy", "aggressive",
               "--horizon", "1000"]
FLAT_BATTLE_ARGS = ["--config_set", "paper4", "--n", "3", "--strategy", "aggressive"]   # + flat_spec, 10000 (conditions)
BATTLE = "Table I 3v3 in JSBSim (HHMARL, config set paper4): aggressive scripted red commanders, 1000 decisions max"
FPS, TARGET_S, LL_PER_STEP = 30, 35.0, 15             # video fps, seconds of battle per video, low-level steps per decision
OUT_W, OUT_H, HUD_FONT = 640, 360, 14                 # drawn at 2x (1280x720, HUD font 28), scaled down while recording
CRF, PRESET = 31, "slower"
MAX_BYTES, TARGET_BYTES, BUDGET_BYTES = 1_400_000, 1_300_000, 180_000_000
RENDERER = ("HHMARL repro/watch.py (paper code's pygame + OpenGL renderer, follow camera) via "
            f"report_v4/seed_replays/watch_ext.py; headless Mesa llvmpipe (CPU); 1280x720 scaled to {OUT_W}x{OUT_H}, "
            f"H.264 CRF {CRF} ({PRESET}), {FPS} fps, ~{TARGET_S:.0f} s + 2.5 s result banner")
ENV = dict(CUDA_VISIBLE_DEVICES="", LP_NUM_THREADS="8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", JSBSIM_DEBUG="0")

# tag pattern (re.match) -> family id, name for the HUD / dashboard; training seed = regex group 1 (1 when empty)
FAMILIES = [
    (r"maspo()$", "HH", "MA-SPO 공개 코드식"),
    (r"base_maspo_s(\d+)_", "HH", "MA-SPO 공개 코드식"),
    (r"base_maspo_rllib_s(\d+)_", "RL", "MA-SPO RLlib식"),
    (r"base_mappo_s(\d+)_", "PPO", "MA-PPO 공개 코드식"),
    (r"base_mappo_rllib_s(\d+)_", "PPO_RL", "MA-PPO RLlib식"),
    (r"mamars()$", "MARS", "MA-MARS"),
    (r"ext_ftpool_s(\d+)_", "B1_POOL", "B1 상대 풀 미세조정"),
    (r"ext_ftctrl_s(\d+)_", "B1_CTRL", "B1 대조군 미세조정"),
    (r"ext_ftpoolh_s(\d+)_", "B1_POOL_LONG", "B1 상대 풀 · 긴 전투 학습"),
    (r"ext_ftctrlh_s(\d+)_", "B1_CTRL_LONG", "B1 대조군 · 긴 전투 학습"),
    (r"ext_obs_s(\d+)_", "B2_SITUATION", "B2 상황 토큰"),
    (r"ext_tgt_s(\d+)_", "B4_TARGET", "B4 표적 선택"),
    (r"d1a_s(\d+)_", "D1a", "D1a 상대 전략 무작위"),
    (r"d1b_s(\d+)_", "D1bFT", "D1b-FT 상대 다양화 미세조정"),
    (r"d1b_scratch_s(\d+)_", "D1b", "D1b 상대 다양화 처음부터"),
    (r"d1b_ppo_scratch_s(\d+)_", "D1b_PPO", "D1b MA-PPO 처음부터"),
    (r"d1b_mars_s(\d+)_", "D1bFT_MARS", "D1b-FT MA-MARS"),
    (r"d1b_ammorand_s(\d+)_", "AMMORAND", "탄약 규칙 무작위화"),
    (r"v1(?:_s(\d+))?_", "V1", "V1 혼합 상대 + 승패 보상"),
    (r"x(6|8|10)_", "X", "X · C2 + 승패 보상"),
    (r"x(7|13|14)_", "X_MARS", "X · MA-MARS 미세조정"),
    (r"safe_maspo_s(\d+)_", "SAFE", "안전 스킬로 재학습"),
    (r"fair_c0_s(\d+)_", "C0", "C0 · 논문 설정으로 +5M"),
    (r"fair_c1_s(\d+)_", "C1", "C1 · 평가용 상대로 학습"),
    (r"fair_c2_s(\d+)_", "C2", "C2 · C1 + 1,000스텝 전투"),
    (r"base_maspo_ammo1000_s(\d+)_", "AMMO", "탄약 무제한 학습"),
    (r"d1b_ammo1000_s(\d+)_", "AMMOD1B", "탄약 무제한 학습 · D1b"),
    (r"base_maspo_rlmb_s(\d+)_", "ABL", "요소 분리 · 정책별 미니배치만"),
    (r"base_maspo_rlcr_s(\d+)_", "ABL", "요소 분리 · 정책별 critic만"),
    (r"shield_rllib_s(\d+)_", "S2", "방패 켜고 학습"),
    (r"ext_pool_s(\d+)_", "SCRATCH", "다양한 상대 · 처음부터 (중단)"),
    (r"ext_poolobs_s(\d+)_", "SCRATCH", "다양한 상대 + 관측 보강 (중단)"),
    (r"fcspo_v4()$", "FC", "FC-SPO (계층 없음)"),
]
X_SEED = {"6": 1, "8": 2, "10": 3, "7": 1, "13": 2, "14": 3}
ORDER = ("base_maspo_rllib_", "base_maspo_s", "maspo", "base_mappo_rllib_", "base_mappo_s", "ext_", "safe_",
         "mamars", "d1", "v1", "x", "fcspo", "base_maspo_rl", "shield_", "fair_", "base_maspo_ammo")


def log(*a):
    print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


def family(tag):
    for pat, fid, name in FAMILIES:
        m = re.match(pat, tag)
        if m:
            g = m.group(1) if m.groups() else ""
            seed = X_SEED[g] if fid.startswith("X") else int(g) if g else 1
            return fid, name, seed
    return "OTHER", tag, None


def label(tag):
    fid, name, seed = family(tag)
    return f"{name} · 시드 {seed}" if seed is not None else tag


def commanders():
    """tag -> runs dir and policy dir of every exported commander (checkpoint.pt older than 2 min: fully written)."""
    out = {}
    for runs in RUNS:
        for d in sorted(glob.glob(os.path.join(runs, "hier_*"))):
            tag, ck = os.path.basename(d)[5:], os.path.join(d, "checkpoint.pt")
            if SKIP_TAG.search(tag) or tag in out or not os.path.isfile(ck) or time.time() - os.path.getmtime(ck) < 120:
                continue
            out[tag] = {"runs_dir": runs, "policy_dir": d}
    for tag, e in ((load(REPLAY) or {}).items()):     # replay-only exports under their dashboard tags
        if tag == "skipped" or tag in out or not isinstance(e, dict):
            continue
        ck = os.path.join(e["policy_dir"], "checkpoint.pt")
        if os.path.isfile(ck) and time.time() - os.path.getmtime(ck) >= 120:
            out[tag] = {k: e[k] for k in ("runs_dir", "policy_dir", "mode", "watch_args", "ll_per_step", "conditions")
                        if k in e}
    return out


def table1(tag, runs_dir):
    """This battle's episode in the commander's Table I 3v3 JSBSim per-episode file (same runs dir), or None."""
    if os.path.basename(runs_dir) != "hh_runs_v4":
        return None
    for f in (f"table1_jsbsim_x_{tag}_3v3.json", f"table1_jsbsim_{tag}_3v3.json"):
        try:
            eps = json.load(open(os.path.join(RESULTS, f)))["episodes"]
        except (OSError, ValueError, KeyError):
            continue
        for e in eps:
            if e.get("seed") == BATTLE_SEED:
                return dict({k: v for k, v in e.items() if k != "options"}, file=f)
    return None


def outcome(e):
    win, loss = e["opp_dead"] == e["n_opp"], e["own_dead"] == e["n_own"]
    return "mutual" if win and loss else "win" if win else "loss" if loss else "draw"


def frame_skip(steps, ll_per_step=LL_PER_STEP):
    """Low-level steps per video frame giving the battle part closest to TARGET_S seconds at FPS."""
    frames = steps * ll_per_step
    r = frames / (FPS * TARGET_S)
    return min({max(1, math.floor(r)), max(1, math.ceil(r))}, key=lambda k: abs(frames / k / FPS - TARGET_S))


def dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------------------ worker (inside the lock)
def run_watch(job, extra, summary):
    mode = job.get("mode", "hier")
    cmd = [PY, WATCH, mode, "--runs_dir", job["runs_dir"], "--policy", job["policy_dir"]] + (
        FLAT_BATTLE_ARGS if mode == "flat" else BATTLE_ARGS) + list(job.get("watch_args") or []) + [
        "--episodes", "1", "--seed", str(BATTLE_SEED), "--summary", summary] + extra
    if os.path.exists(summary):
        os.remove(summary)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=HH, capture_output=True, text=True, timeout=3600)
    out = p.stdout + p.stderr
    print(out[-4000:], flush=True)
    eps = (load(summary) or {}).get("episodes") or []
    if p.returncode != 0 or not eps:
        tail = " | ".join(l for l in out.splitlines()[-6:] if l.strip())
        raise RuntimeError(f"watch_ext rc {p.returncode}, no finished battle: {tail[-400:]}")
    watch_res = [json.loads(l.split("[watch] result ", 1)[1]) for l in p.stdout.splitlines() if "[watch] result " in l]
    return eps[-1], (watch_res[-1] if watch_res else None), (load(summary) or {}).get("patches", []), time.time() - t0


def probe(path):
    """Stream facts from ffmpeg's header dump (ffprobe is not installed) and a full decode (errors -> not playable)."""
    err = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    v = re.search(r"Video: (\w+)[^\n]*?, (\d+)x(\d+)[^\n]*?, ([\d.]+) fps", err)
    dec = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-f", "null", "-"], capture_output=True, text=True)
    return {"codec": v.group(1) if v else None, "width": int(v.group(2)) if v else None,
            "height": int(v.group(3)) if v else None, "fps": float(v.group(4)) if v else None,
            "duration_s": round(int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)), 2) if d else None,
            "decodes": dec.returncode == 0 and not dec.stderr.strip(), "decode_errors": dec.stderr.strip()[-300:]}


def encode(raw, part, cap, duration):
    """CRF encode; above cap a two-pass encode to a bit rate for TARGET_BYTES (lowered until it fits)."""
    base = [FFMPEG, "-v", "error", "-y", "-i", raw, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "high",
            "-preset", PRESET]
    subprocess.run(base + ["-crf", str(CRF), "-movflags", "+faststart", part], check=True)
    info = {"mode": f"crf {CRF}"}
    rate = int(min(TARGET_BYTES, 0.93 * cap) * 8 / max(duration, 1.0) * 0.97)
    passlog = part + ".2pass"
    for _ in range(4):
        if os.path.getsize(part) <= cap:
            break
        subprocess.run(base + ["-b:v", str(rate), "-pass", "1", "-passlogfile", passlog, "-f", "mp4", os.devnull],
                       check=True)
        subprocess.run(base + ["-b:v", str(rate), "-pass", "2", "-passlogfile", passlog, "-movflags", "+faststart",
                               part], check=True)
        info = {"mode": "two-pass", "kbit_s": round(rate / 1000)}
        rate = int(rate * 0.88)
    for f in glob.glob(passlog + "*"):
        os.remove(f)
    if os.path.getsize(part) > cap:
        raise RuntimeError(f"encode still {os.path.getsize(part)} bytes > cap {cap}")
    return info


def worker(job):
    tag = job["tag"]
    raw, part = os.path.join(WORK, f"{tag}.raw.mp4"), os.path.join(WORK, f"{tag}.part.mp4")
    summary, video = os.path.join(WORK, f"{tag}.summary.json"), os.path.join(VIDEOS, f"{tag}.mp4")
    rec = {"tag": tag, "status": "failed", "battle_seed": BATTLE_SEED, "label": job["label"],
           "policy_dir": job["policy_dir"], "runs_dir": job["runs_dir"], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    try:
        steps, rec["steps_from"] = job.get("steps"), "table1"
        if not steps:                                   # unknown battle length: run it once without drawing
            ep, _, _, rec["dry_run_s"] = run_watch(job, ["--no_window", "--frame_skip", "1000000000"], summary)
            steps, rec["steps_from"] = ep["steps"], "dry_run"
        llps = int(job.get("ll_per_step") or LL_PER_STEP)
        for attempt in range(2):
            skip = frame_skip(steps, llps)
            ep, wres, patches, rec["render_s"] = run_watch(job, [
                "--headless", "--record", raw, "--frame_skip", str(skip), "--record_fps", str(FPS), "--crf", "12",
                f"--video_args=-preset veryfast -vf scale={OUT_W}:{OUT_H}:flags=area", "--hud_font", str(2 * HUD_FONT),
                "--label", job["label"]], summary)
            if frame_skip(ep["steps"], llps) == skip or attempt:   # planned length was right (or second try)
                break
            print(f"[make_seed_replays] battle took {ep['steps']} decisions, planned {steps}: drawing again", flush=True)
            steps = ep["steps"]
        raw_info = probe(raw)
        used = sum(os.path.getsize(v) for v in glob.glob(os.path.join(VIDEOS, "*.mp4")) if os.path.basename(v) != f"{tag}.mp4")
        cap = min(MAX_BYTES, BUDGET_BYTES - used)
        if cap < 400_000:
            raise RuntimeError(f"size budget used up: {used} of {BUDGET_BYTES} bytes")
        t1 = time.time()
        rec["encode"] = encode(raw, part, cap, raw_info["duration_s"] or TARGET_S)
        rec["encode_s"] = round(time.time() - t1, 1)
        rec["probe"] = probe(part)
        if not rec["probe"]["decodes"] or rec["probe"]["codec"] != "h264":
            raise RuntimeError(f"encoded video does not decode cleanly: {rec['probe']}")
        os.replace(part, video)
        res = {"outcome": ep["outcome"], "steps": ep["steps"], "t": wres["t"] if wres else round(ep["steps"] * 1.5, 1),
               "kills": ep["opp_shot"], "red_crashes": ep["opp_dead"] - ep["opp_shot"],
               "blue_shot_down": ep["own_shot"], "blue_crashes": ep["own_dead"] - ep["own_shot"],
               "red_lost": ep["opp_dead"], "blue_lost": ep["own_dead"], "time_up": ep["time_up"]}
        res.update({k: ep[k] for k in ("opp_dead", "opp_shot", "own_dead", "own_shot", "n_opp", "n_own")})
        if wres:
            res.update(result=wres["result"], episode=wres["episode"], seed=wres["seed"])
        if "shield_on_steps" in ep:                     # seconds of shield control per aircraft of the commander's team
            res["shield_s_per_aircraft"] = round(0.1 * ep["shield_on_steps"] / max(1, ep["n_own"]), 1)
        if job.get("mode", "hier") != "hier":
            res["decision_s"] = 0.1                     # flat policy: steps are 0.1 s actions, not commander decisions
        rec["mode"], rec["conditions"] = job.get("mode", "hier"), job.get("conditions", "")
        rec.update(status="done", result=res, patches=patches, frame_skip=skip, speed=round(FPS * 0.1 * skip, 1),
                   bytes=os.path.getsize(video), duration_s=rec["probe"]["duration_s"], render_s=round(rec["render_s"], 1))
    except Exception as e:                              # noqa: BLE001  (any failure: recorded, the batch goes on)
        rec["note"] = f"{type(e).__name__}: {e}"[-600:]
        print(f"[make_seed_replays] FAILED {tag}: {rec['note']}", flush=True)
    finally:
        for f in (raw, part, summary):
            if os.path.exists(f):
                os.remove(f)
        rec["wall_s"] = round(time.time() - t0, 1)
        dump(rec, os.path.join(WORK, f"{tag}.json"))
    return 0 if rec["status"] == "done" else 1


# ------------------------------------------------------------------------------------------------ batch (outside the lock)
def records():
    return {os.path.basename(p)[:-5]: r for p in glob.glob(os.path.join(WORK, "*.json"))
            if not p.endswith((".summary.json", ".tmp")) and (r := load(p)) and "tag" in r}


def is_done(tag, recs):
    r = recs.get(tag)
    return bool(r and r.get("status") == "done" and os.path.exists(os.path.join(VIDEOS, f"{tag}.mp4")))


def item(tag, c, r, queued):
    fid, fname, tseed = family(tag)
    t1 = table1(tag, c["runs_dir"])
    done = r is not None and r.get("status") == "done" and os.path.exists(os.path.join(VIDEOS, f"{tag}.mp4"))
    status = ("done" if done else "pending" if tag in queued else
              "failed" if r is not None and r.get("status") == "failed" else "pending")
    it = {"policy_dir": c["policy_dir"], "battle_seed": BATTLE_SEED, "video": f"videos/{tag}.mp4",
          "bytes": os.path.getsize(os.path.join(VIDEOS, f"{tag}.mp4")) if done else 0,
          "result": r["result"] if done else {}, "status": status, "note": "", "label": label(tag), "family": fid,
          "family_name": fname, "train_seed": tseed,
          "runs_dir": c["runs_dir"], "table1_episode": t1, "table1_match": None}
    notes = []
    if done:
        res = r["result"]
        it.update(frame_skip=r.get("frame_skip"), speed=r.get("speed"), duration_s=r.get("duration_s"),
                  patches=r.get("patches", []), rendered=r.get("started"))
        unit = "0.1 s steps" if r.get("mode", "hier") == "flat" else "decisions"
        notes.append(f"{res['outcome']} after {res['steps']} {unit} ({res['t']:.0f} s of flight): {res['kills']} enemies "
                     f"shot down, {res['red_crashes']} enemy crashes; own {res['blue_shot_down']} shot down, "
                     f"{res['blue_crashes']} crashed")
        if t1:
            same = all(t1[k] == res[k] for k in ("steps", "opp_dead", "opp_shot", "own_dead", "own_shot"))
            it["table1_match"] = same
            notes.append("same as the Table I JSBSim episode of this seed" if same else
                         f"differs from the Table I JSBSim episode ({outcome(t1)}, {t1['steps']} decisions)")
        else:
            notes.append("no Table I per-episode JSBSim file for this commander" +
                         ("; battle length from a dry run" if r.get("steps_from") == "dry_run" else ""))
        if r.get("patches"):
            notes.append("HHMARL patches: " + ", ".join(r["patches"]))
        if res.get("shield_s_per_aircraft") is not None:
            notes.append(f"shield in control {res['shield_s_per_aircraft']} s per own aircraft")
    elif r and it["status"] == "failed":
        notes.append(r.get("note", "failed"))
    else:
        notes.append("queued")
    if c.get("conditions"):
        notes.append("conditions: " + c["conditions"])
        it["conditions"] = c["conditions"]
    elif os.path.basename(c["runs_dir"]) != "hh_runs_v4":
        notes.append(f"both teams fly the skills of {os.path.basename(c['runs_dir'])}")
    it["note"] = "; ".join(notes)
    return it


def write_manifest(cmds, recs, queued=()):
    tags = set(cmds) | {t for t in recs if is_done(t, recs)}
    items = {}
    for tag in sorted(tags, key=prio):
        c = cmds.get(tag) or {"runs_dir": recs[tag]["runs_dir"], "policy_dir": recs[tag]["policy_dir"],
                              "conditions": recs[tag].get("conditions", "")}
        items[tag] = item(tag, c, recs.get(tag), queued)
    st = [it["status"] for it in items.values()]
    dump({"battle_seed": BATTLE_SEED, "renderer": RENDERER, "battle": BATTLE, "battle_seed_reason": SEED_REASON,
          "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "total_bytes": sum(it["bytes"] for it in items.values()),
          "counts": {s: st.count(s) for s in ("done", "pending", "failed")},
          "result_keys": "outcome win|loss|draw|mutual (blue = the commander); steps = commander decisions (1.5 s); "
                         "t = seconds of flight; kills = red shot down by blue; red_crashes / blue_crashes = losses "
                         "without being shot (ground, altitude limits, map edge); blue_shot_down; time_up = 1000-decision "
                         "limit reached; opp_*/own_* as in the Table I per-episode files",
          "items": items}, MANIFEST)


def prio(tag):
    return next((i for i, p in enumerate(ORDER) if tag.startswith(p)), len(ORDER)), tag


def run_one(tag, c):
    t1 = table1(tag, c["runs_dir"])
    job = {"tag": tag, "runs_dir": c["runs_dir"], "policy_dir": c["policy_dir"], "label": label(tag),
           "steps": t1["steps"] if t1 else None}
    job.update({k: c[k] for k in ("mode", "watch_args", "ll_per_step", "conditions") if k in c})
    cmd = ["flock", LOCK, "nice", "-n", "10", "taskset", "-c", CPUS, sys.executable, os.path.abspath(__file__),
           "--worker", json.dumps(job, ensure_ascii=False)]
    with open(os.path.join(WORK, f"{tag}.log"), "w") as f:
        return subprocess.run(cmd, cwd=HH, env=dict(os.environ, **ENV), stdout=f, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None, help="only these tags (export name without hier_)")
    ap.add_argument("--force", action="store_true", help="render again even if the video exists")
    ap.add_argument("--list", action="store_true", help="show what would be rendered, write the manifest, exit")
    ap.add_argument("--pause", type=float, default=10.0, help="seconds between videos (waiting evaluations go first)")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        sys.exit(worker(json.loads(a.worker)))
    os.makedirs(VIDEOS, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    lockf = open(os.path.join(WORK, ".batch.lock"), "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"another make_seed_replays.py batch is running (pid {open(os.path.join(WORK, 'batch.pid')).read().strip()})")
    with open(os.path.join(WORK, "batch.pid"), "w") as f:
        f.write(str(os.getpid()))
    atexit.register(lambda: os.path.exists(os.path.join(WORK, "batch.pid")) and os.remove(os.path.join(WORK, "batch.pid")))
    tried = set()
    while True:                                          # again after each pass: commanders exported meanwhile
        cmds, recs = commanders(), records()
        todo = [t for t in sorted(cmds, key=prio) if t not in tried and (not a.only or t in a.only)
                and (a.force or not is_done(t, recs))]
        write_manifest(cmds, recs, todo)
        if a.list:
            print(f"{len(cmds)} commanders, {sum(is_done(t, recs) for t in cmds)} done, to render: {' '.join(todo) or '-'}")
            return
        if not todo:
            break
        log(f"{len(todo)} to render (pid {os.getpid()}): {' '.join(todo)}")
        for i, tag in enumerate(todo):
            if os.path.exists(STOP):
                os.remove(STOP)
                log("STOP file found (removed): stopping; run the script again to continue")
                return
            tried.add(tag)
            t0 = time.time()
            rc = run_one(tag, cmds[tag])
            recs = records()
            r = recs.get(tag) or {}
            log(f"{i + 1}/{len(todo)} {tag}: {r.get('status', 'failed')} rc {rc}, {r.get('bytes', 0) / 1e6:.2f} MB, "
                f"{r.get('duration_s')} s video, render {r.get('render_s')} s, wall {time.time() - t0:.0f} s "
                f"(lock wait incl.) {r.get('note', '')}")
            write_manifest(commanders(), recs, todo[i + 1:])
            if i + 1 < len(todo):
                time.sleep(a.pause)
    m = load(MANIFEST) or {}
    log(f"finished: {m.get('counts')}, {m.get('total_bytes', 0) / 1e6:.1f} MB in videos/")


if __name__ == "__main__":
    main()
