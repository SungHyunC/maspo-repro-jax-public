"""Evaluate a low-level policy in HHMARL's own JSBSim env (config set paper3), in parallel worker processes.

The policy is an HHMARL checkpoint: a v3 run (runs_spec3/<name>) or a JAX run exported with s2s.export.
Episodes follow the training env exactly (spawn, opponents, 0.8 hit probability); actions are sampled
(--stochastic, as during training) or argmax.
usage: python tests/eval_jsbsim.py --runs_dir DIR --policy NAME --task cannon --level 1 --model f16 --episodes 200
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")


def _cross_compat_patch():
    """HHMARL's venv has numpy 2.2, where np.cross of 2-vectors returns the z component."""
    _np_cross = np.cross

    def cross(a, b, *args, **kw):
        a_, b_ = np.asarray(a), np.asarray(b)
        if a_.shape == (2,) and b_.shape == (2,):
            return a_[0] * b_[1] - a_[1] * b_[0]
        return _np_cross(a, b, *args, **kw)
    np.cross = cross


def worker(job):
    a, seeds = job
    os.environ["HHMARL_CONFIG_SET"] = a["config_set"]
    os.environ["HHMARL_RUNS_DIR"] = a["runs_dir"]
    os.environ["JSBSIM_DEBUG"] = "0"
    sys.path.insert(0, HH)
    _cross_compat_patch()
    import random
    import torch
    torch.set_num_threads(1)
    from algorithm.networks import act_with_policies, load_actors_from_checkpoint
    from env.env_spec import make_marl_env
    from env.utils import load_pretrained_actors
    env = make_marl_env(task=f"{a['task']}/L{a['level']}", hierarchy_level=1, training_level=a["level"],
                        rendering=False, aircraft=a["model"])
    ck = load_pretrained_actors(a["policy"])
    pa, actors = load_actors_from_checkpoint(ck, env.get_obs_size(), env.get_action_space(), env.get_agent_models())
    out = []
    for sd in seeds:
        np.random.seed(sd)
        random.seed(sd)
        torch.manual_seed(sd)
        obs, _ = env.reset(seed=sd)
        ret, n = 0.0, 0
        info = {}
        while True:
            o = torch.as_tensor(obs["B1"], dtype=torch.float32).view(1, 1, -1)
            with torch.no_grad():
                act, _, _, _ = act_with_policies(pa, actors, o, deterministic=not a["stochastic"])
            obs, rew, term, trunc, info = env.step({"B1": act[0, 0].numpy()})
            ret += float(rew["B1"])
            n += 1
            if term["all"] or trunc["all"]:
                break
        out.append({"seed": sd, "return": ret, "length": n, **{k: bool(info.get(k, False)) for k in
                    ("opp_killed", "agent_killed", "agent_crashed", "opp_crashed")}, "timeout": bool(trunc["all"])})
    return out


def summarize(eps):
    n = len(eps)
    s = {"episodes": n}
    for k in ("opp_killed", "agent_killed", "agent_crashed", "opp_crashed", "timeout"):
        s[k] = sum(e[k] for e in eps) / n
    s["mean_return"] = float(np.mean([e["return"] for e in eps]))
    s["mean_length"] = float(np.mean([e["length"] for e in eps]))
    p = s["opp_killed"]
    s["opp_killed_95ci"] = 1.96 * (p * (1 - p) / n) ** 0.5
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--task", default="cannon")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--model", default="f16")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--seed0", type=int, default=100000)
    ap.add_argument("--config_set", default="paper3", help="HHMARL config set: paper3 (v3) or paper4 (v4 continuous)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = list(range(a.seed0, a.seed0 + a.episodes))
    chunks = [seeds[i::a.workers] for i in range(a.workers)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(worker, [(vars(a), c) for c in chunks if c])
    eps = [e for r in res for e in r]
    s = summarize(eps)
    s.update({"sim": "jsbsim", "policy": a.policy, "runs_dir": a.runs_dir, "task": a.task, "level": a.level,
              "model": a.model, "stochastic": a.stochastic, "config_set": a.config_set, "wall_s": time.time() - t0})
    print(json.dumps(s))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"summary": s, "episodes": eps}, f)


if __name__ == "__main__":
    main()
