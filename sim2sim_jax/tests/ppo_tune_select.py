"""PPO tuning, step 2 (12-02, user chose "pilot comparison, then 8 seeds"). Pre-registered rule: once the four pilot runs
ppo_t1..t4_s1 (RLlib-style trainer, MA-PPO, seed 1, 10M commander steps) all have their JAX Table I 3v3 (1000 battles,
paper protocol) at 10M, pick the config with the highest win rate; any config within 2 pp of the best counts as tied and
the one with fewer changes wins (t1 < t2 < t3 < t4). Then append eight jobs (seeds 2-9; the pilot seed 1 is left out of the
final statistics so the choice is not graded on the run it was chosen on) to the END of logs_v4/queue: 30M commander steps
with stage evaluations and Table I 3/5/10 in JAX, then the JSBSim check, exactly as the baseline seeds 9-20.
Idempotent: the choice is written once to logs_v4/ppo_tune_choice.json. Runs after each pilot job (does nothing until the
fourth result exists).
Configs (changes from the paper's settings used for every MA-PPO so far: epochs 30, clip 0.25, GAE lambda 1.0, entropy
0.05 -> 0 over 3M, lr 1e-4 -> 1e-5 over 15M), following the MAPPO study (Yu et al. 2022: fewer epochs, clip <= 0.2):
  t1  fewer epochs:            --epochs 10
  t2  + MAPPO clip and GAE:    --epochs 10 --eps 0.2 --lam 0.95
  t3  + entropy floor:         t2 + --ent1 0.01 (entropy coefficient 0.05 -> 0.01, never 0)
  t4  + lower learning rate:   t3 + --lr0 5e-5 --lr1 5e-6
usage: python3 tests/ppo_tune_select.py   (from sim2sim_jax)"""
import datetime
import fcntl
import json
import os
import sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CONFIGS = {
    "t1": "--epochs 10",
    "t2": "--epochs 10 --eps 0.2 --lam 0.95",
    "t3": "--epochs 10 --eps 0.2 --lam 0.95 --ent1 0.01",
    "t4": "--epochs 10 --eps 0.2 --lam 0.95 --ent1 0.01 --lr0 5e-5 --lr1 5e-6",
}
FINAL_SEEDS = range(2, 10)
TIE_PP = 2.0
LOGS, CHOICE = "logs_v4", "logs_v4/ppo_tune_choice.json"
STAGES = "5000000:3 10000000:3 15000000:3 20000000:3 25000000:3 30000000:3,5,10"


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line)
    with open(f"{LOGS}/after_skills.log", "a") as f:
        f.write(line + "\n")


def win(k):
    p = f"results_v4/table1_jax_x_ppo_{k}_s1_10M_3v3.json"
    return 100 * json.load(open(p))["summary"]["win"] if os.path.exists(p) else None


with open(f"{LOGS}/.queue.lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)          # the driver's queue lock: one selector at a time, queue edits are safe
    if os.path.exists(CHOICE):
        sys.exit(0)
    wins = {k: win(k) for k in CONFIGS}
    if any(v is None for v in wins.values()):
        log("PPO tune: pilot results so far " + ", ".join(f"{k} {v:.1f}" if v is not None else f"{k} -" for k, v in wins.items()))
        sys.exit(0)
    best = max(wins.values())
    choice = next(k for k in CONFIGS if wins[k] >= best - TIE_PP)        # fewest changes among the tied
    base = [100 * json.load(open(f"results_v4/table1_jax_x_base_mappo_rllib_s{s}_10M_3v3.json"))["summary"]["win"]
            for s in range(1, 21) if os.path.exists(f"results_v4/table1_jax_x_base_mappo_rllib_s{s}_10M_3v3.json")]
    jobs = [f"run:env STAGES='{STAGES}' bash tests/job_commander_v4rl.sh ppo_{choice}_s{s} ppo --seed {s} {CONFIGS[choice]}"
            f" && bash tests/job_jsbsim_verify.sh runs_hier_v4x/ppo_{choice}_s{s}_30M" for s in FINAL_SEEDS]
    with open(f"{LOGS}/queue", "a") as q:
        q.write("".join(j + "\n" for j in jobs))
    json.dump({"pilot_win_3v3_10M": wins, "tie_pp": TIE_PP, "choice": choice, "options": CONFIGS[choice],
               "final_seeds": list(FINAL_SEEDS), "baseline_rllib_ppo_10M": {"n": len(base),
               "mean": round(sum(base) / len(base), 1) if base else None, "min": min(base, default=None),
               "max": max(base, default=None)}, "decided": f"{datetime.datetime.now():%Y-%m-%d %H:%M}"},
              open(CHOICE, "w"), indent=1)
    log(f"PPO tune choice: {choice} ({CONFIGS[choice]}); pilot 3v3 at 10M "
        + ", ".join(f"{k} {v:.1f}" for k, v in wins.items())
        + (f"; baseline RLlib MA-PPO at 10M mean {sum(base) / len(base):.1f} (n {len(base)})" if base else "")
        + f"; queued seeds {FINAL_SEEDS.start}-{FINAL_SEEDS.stop - 1}")
