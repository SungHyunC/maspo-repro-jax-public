"""Battle replay videos for the dashboard, drawn by the paper code's own 3D renderer (HHMARL rendering/, pygame +
OpenGL) through repro/watch.py --headless (Mesa llvmpipe on the CPU, no GPU). One representative JSBSim battle per
experiment, picked from its JSBSim Table I episodes (same seed = same battle). Writes <key>.mp4 and battles.json here.
usage: python3 report_v4/battles/make_battles.py [key ...]     (default: every battle; finished videos are kept)"""
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
HH = os.path.join(BASE, "HHMARL_AirCombat")
JX = os.path.join(BASE, "sim2sim_jax")
PY = os.path.join(HH, "venv_render", "bin", "python")
CPUS = "24-31"                      # 8 of our cores; llvmpipe gets 8 threads
DT = 1.5                            # seconds of flight per commander step (15 decisions of 0.1 s)

# key, HUD label, mode, runs dir, policy / rule / airframe, seed, battle length in commander steps (None: unknown),
# what to look at (Korean, for the dashboard)
B = [
    ("hh_good", "MA-SPO 공개 코드식 · 시드 4 (잘 된 시드)", "hier", "hh_runs_v4", "hier_base_maspo_s4_30M", 100145, 174,
     "논문 방식으로 학습한 지휘관 중 잘 된 시드입니다. 아군 손실 없이 적 3대를 모두 없앴습니다."),
    ("hh_bad", "MA-SPO 공개 코드식 · 시드 7 (안 된 시드)", "hier", "hh_runs_v4", "hier_base_maspo_s7_30M", 100224, 457,
     "같은 설정으로 학습한 다른 시드입니다. 아군 3대가 적에게 격추되지 않고 고도 한계를 벗어나 스스로 추락해 졌습니다."),
    ("rl_best", "MA-SPO RLlib식 · 시드 4 (리그 1위)", "hier", "hh_runs_v4", "hier_base_maspo_rllib_s4_30M", 100023, 151,
     "교차 대전 리그에서 가장 강했던 지휘관입니다."),
    ("ppo", "MA-PPO · 시드 2", "hier", "hh_runs_v4", "hier_base_mappo_s2_30M", 100092, 412,
     "논문의 비교 모델(MA-PPO)입니다. 아군이 모두 스스로 추락해 졌습니다."),
    ("d1b_gaming", "D1b · 시드 1 (명세 게이밍)", "hier", "hh_runs_v4", "hier_d1b_scratch_s1_30M", 100012, 425,
     "상대 전략을 섞어 학습한 D1b입니다. 적 3대 중 2대가 스스로 추락할 때까지 버텨서 이겼습니다."),
    ("ammorand", "탄약 규칙 무작위화 · 시드 1", "hier", "hh_runs_v4", "hier_d1b_ammorand_s1_30M", None, None,
     "판마다 탄약 한도를 바꿔 학습한 지휘관입니다."),
    ("safe", "안전 스킬로 재학습 · 시드 2", "hier", "hh_runs_v4safe", "hier_safe_maspo_s2_30M", None, None,
     "추락을 줄인 공격 스킬로 다시 학습한 지휘관입니다. 양 팀이 같은 안전 스킬을 씁니다."),
    ("always_attack", "'항상 공격' 규칙", "rule", "hh_runs_v4", "always_attack", 100000, None,
     "지휘관 없이 모든 기체가 늘 공격 스킬만 쓰는 규칙입니다. 천장(10 km) 추락이 많습니다."),
    ("duel_f16", "1대1 결투 · F-16 L4 공격 스킬 대 L3", "duel", "hh_runs_v4", "f16", 100000, None,
     "논문 Ⅴ-B의 결투입니다. 파랑이 4단계, 빨강이 3단계 공격 스킬입니다."),
]


def picked(name):
    """seed and length of a representative episode from a short JSBSim evaluation (job tmp pick_<name>.json)"""
    p = f"/tmp/pick_{name}.json"
    eps = json.load(open(p))["episodes"]
    out = lambda e: ("win" if e["opp_dead"] == e["n_opp"] and e["own_dead"] < e["n_own"] else
                     "loss" if e["own_dead"] == e["n_own"] else "draw")
    wins = [e for e in eps if out(e) == "win"]
    pool = [e for e in wins if e["opp_shot"] >= 2] or wins or eps
    pool.sort(key=lambda e: e["steps"])
    e = pool[len(pool) // 2]
    return e["seed"], e["steps"]


def main():
    want = set(sys.argv[1:])
    meta = json.load(open(os.path.join(HERE, "battles.json"))) if os.path.exists(os.path.join(HERE, "battles.json")) else {}
    for key, label, mode, runs, pol, seed, steps, desc in B:
        if want and key not in want:
            continue
        if seed is None:
            seed, steps = picked(key)
        secs = steps * DT if steps else (100 if mode == "duel" else 1500)
        skip = 1 if mode == "duel" else 6 if steps is None else max(2, math.ceil(secs / (3 * 40)))  # ~40 s of video
        out = os.path.join(HERE, f"{key}.mp4")
        cmd = [PY, "repro/watch.py", mode, "--runs_dir", os.path.join(JX, runs), "--config_set", "paper4",
               "--template", "hier_spec", "--n", "3", "--strategy", "aggressive", "--horizon", "1000", "--episodes", "1",
               "--seed", str(seed), "--headless", "--record", out, "--frame_skip", str(skip), "--crf", "28", "--label", label]
        if mode == "hier":
            cmd += ["--policy", os.path.join(JX, runs, pol)]
        elif mode == "rule":
            cmd += ["--rule", pol]
        else:
            cmd += ["--model", pol]
        if not os.path.exists(out):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LP_NUM_THREADS="8", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            r = subprocess.run(["nice", "-n", "10", "taskset", "-c", CPUS] + cmd, cwd=HH, env=env, capture_output=True, text=True)
            print(key, "rc", r.returncode, (r.stdout + r.stderr)[-300:].replace("\n", " | "))
            res = [json.loads(l.split("[watch] result ", 1)[1]) for l in r.stdout.splitlines() if "[watch] result " in l]
            if res:
                json.dump(res[-1], open(os.path.join(HERE, f"{key}.result.json"), "w"))
        rp = os.path.join(HERE, f"{key}.result.json")
        meta[key] = {"result": json.load(open(rp)) if os.path.exists(rp) else None,"label": label, "mode": mode, "policy": pol, "seed": seed, "steps": steps, "battle_s": secs,
                     "speed": round(30 * 0.1 * skip, 1), "desc": desc, "video": f"battles/{key}.mp4",
                     "bytes": os.path.getsize(out) if os.path.exists(out) else None}
        json.dump(meta, open(os.path.join(HERE, "battles.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
