"""Statistical parity of the commander env: the same commander policy in HHMARL/JSBSim and in JAX.

Commander: uniform random option per aircraft per step (or --fixed k). Skills: --skills dir with
<task>_L4_<model> (default: v3 L1 stand-ins). Reports win / loss / draw, kills, losses, length.
usage: python tests/stats_hier.py --sim jsbsim|jax --episodes N [--fixed 0]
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


def summarize(eps):
    n = len(eps)
    win = sum(e["opp_dead"] == 3 for e in eps)
    loss = sum(e["own_dead"] == 3 and e["opp_dead"] < 3 for e in eps)
    both = sum(e["own_dead"] == 3 and e["opp_dead"] == 3 for e in eps)
    return {"episodes": n, "win": win / n, "loss": loss / n, "draw": (n - win - loss) / n, "mutual": both / n,
            "kills_per_ep": float(np.mean([e["opp_dead"] for e in eps])),
            "losses_per_ep": float(np.mean([e["own_dead"] for e in eps])),
            "own_shot_per_ep": float(np.mean([e["own_shot"] for e in eps])),
            "mean_len": float(np.mean([e["steps"] for e in eps])),
            "win_95ci": 1.96 * ((win / n) * (1 - win / n) / n) ** 0.5}


def jsb_worker(job):
    a, seeds = job
    os.environ.update(HHMARL_CONFIG_SET="paper3", HHMARL_RUNS_DIR=a["skills"], JSBSIM_DEBUG="0")
    sys.path.insert(0, HH)
    _np_cross = np.cross

    def cross(x, y, *r, **k):
        x_, y_ = np.asarray(x), np.asarray(y)
        if x_.shape == (2,) and y_.shape == (2,):
            return x_[0] * y_[1] - x_[1] * y_[0]
        return _np_cross(x, y, *r, **k)
    np.cross = cross
    import random
    import torch
    torch.set_num_threads(1)
    from env.env_spec import make_marl_env
    env = make_marl_env(task="hier_spec", hierarchy_level=2, training_level=1, rendering=False)
    inner = env.env
    out = []
    for sd in seeds:
        obs, _ = env.reset(seed=int(sd))
        np.random.seed(int(sd))
        random.seed(int(sd))
        rng = np.random.default_rng(int(sd))
        steps, done = 0, False
        while not done:
            act = {k: (int(a["fixed"]) if a["fixed"] is not None else int(rng.integers(0, 3))) for k in env.agent_keys}
            obs, rew, term, trunc, info = env.step(act)
            steps += 1
            done = term["all"] or trunc["all"]
        opp = [inner.agents[x] for x in inner.opp_agent_ids]
        own = [inner.agents[x] for x in inner.rl_agent_ids]
        out.append({"seed": int(sd), "steps": steps, "opp_dead": sum(not x.alive for x in opp),
                    "own_dead": sum(not x.alive for x in own), "own_shot": sum(x.shotdown for x in own)})
    return out


def run_jax(a):
    sys.path.insert(0, ROOT)
    import jax
    import jax.numpy as jnp
    import jsbsim
    from s2s.hier_env import HierEnv
    from s2s.train_hier import load_skill_library
    env = HierEnv(os.path.dirname(jsbsim.__file__), load_skill_library(a.skills))
    N = a.episodes
    reset = jax.jit(jax.vmap(env.reset))

    @jax.jit
    def chunk(s, active, steps, od, wd, ws, key):
        def body(c, _):
            s, active, steps, od, wd, ws, key = c
            key, k1, k2 = jax.random.split(key, 3)
            if a.fixed is not None:
                act = jnp.full((N, 3), int(a.fixed), jnp.int32)
            else:
                act = jax.random.randint(k1, (N, 3), 0, 3)
            s2, _, _, _, _, term, trunc, info = jax.vmap(env.step)(s, act, jax.random.split(k2, N))
            sel = lambda n, o: jnp.where(active.reshape((-1,) + (1,) * (n.ndim - 1)), n, o)
            s = jax.tree_util.tree_map(sel, s2, s)
            steps = steps + active.astype(jnp.int32)
            team = jnp.asarray(env.team)
            dead = s["status"] != 0
            od = jnp.sum(dead & (team == 1)[None], 1).astype(jnp.int32)
            wd = jnp.sum(dead & (team == 0)[None], 1).astype(jnp.int32)
            ws = jnp.sum((s["status"] == 2) & (team == 0)[None], 1).astype(jnp.int32)
            active = active & ~(term | trunc)
            return (s, active, steps, od, wd, ws, key), None
        c, _ = jax.lax.scan(body, (s, active, steps, od, wd, ws, key), None, length=10)
        return c

    t0 = time.time()
    s, _, _ = reset(jax.random.split(jax.random.PRNGKey(a.seed0), N))
    c = (s, jnp.ones(N, bool), jnp.zeros(N, jnp.int32), jnp.zeros(N, jnp.int32), jnp.zeros(N, jnp.int32),
         jnp.zeros(N, jnp.int32), jax.random.PRNGKey(a.seed0 + 1))
    for _ in range(11):
        c = chunk(*c)
        if not bool(jnp.any(c[1])):
            break
    _, _, steps, od, wd, ws, _ = c
    eps = [{"steps": int(x), "opp_dead": int(y), "own_dead": int(z), "own_shot": int(w)}
           for x, y, z, w in zip(np.asarray(steps), np.asarray(od), np.asarray(wd), np.asarray(ws))]
    return eps, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=["jsbsim", "jax"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--fixed", type=int, default=None)
    ap.add_argument("--skills", default=os.path.join(ROOT, "skills_standin"))
    ap.add_argument("--seed0", type=int, default=500000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.skills = os.path.abspath(a.skills)
    t0 = time.time()
    if a.sim == "jsbsim":
        seeds = list(range(a.seed0, a.seed0 + a.episodes))
        chunks = [seeds[i::a.workers] for i in range(a.workers)]
        with mp.get_context("spawn").Pool(a.workers) as pool:
            res = pool.map(jsb_worker, [(vars(a), ch) for ch in chunks if ch])
        eps = [e for r in res for e in r]
        wall = time.time() - t0
    else:
        eps, wall = run_jax(a)
    s = summarize(eps)
    s.update({"sim": a.sim, "fixed": a.fixed, "wall_s": wall})
    print(json.dumps(s))
    if a.out:
        json.dump({"summary": s, "episodes": eps}, open(a.out, "w"))


if __name__ == "__main__":
    main()
