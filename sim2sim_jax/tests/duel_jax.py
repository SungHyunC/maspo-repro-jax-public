"""Sec. V-B duel re-measure (A3, user 10-28): the attack skill of L4 against its own L3 version, 1-vs-1, in the JAX
low-level env, as HHMARL's repro/evaluate.py duel mode does in JSBSim (B1 flies the task policy, R2 is a
model_SPManeuver replaying the frozen policy: the level-3 self-play setting with the same airframe and the ll spawn of
levels >= 2; both fly their Gaussian mean).
HHMARL's low-level env applies the crash rules (2.5 / 10 km altitude band, map edge, 9 g) to B1 only, so the duel is
not symmetric. The paper gives no protocol details; the variants measure what each choice does:
  --horizon H          decisions per episode (env default 1000 = 100 s; Table I used 10x the training horizon)
  --swap               the L3 policy flies B1 and the L4 policy flies R2
  --symmetric_crash    R2 is crashed by the same rules as B1
Outcomes from the view of the L4 policy: win = L3 aircraft destroyed and L4 alive, loss = L4 destroyed and L3 alive,
mutual = both destroyed (HHMARL's duel counts it as a win), draw = time limit.
usage: python tests/duel_jax.py --model f16 [--horizon 10000] [--swap] [--symmetric_crash] --episodes 2000 --out X.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jsbsim  # noqa: E402

from s2s import policy as P  # noqa: E402
from s2s.env import ALIVE, CRASH, SHOTDOWN, LowLevelEnv  # noqa: E402
from s2s.geo import features, metric_reads  # noqa: E402
from s2s.train import load_actor_any  # noqa: E402


class DuelEnv(LowLevelEnv):
    def __init__(self, *args, symmetric_crash=False, **kw):
        super().__init__(*args, **kw)
        self.symmetric_crash = symmetric_crash

    def _terminate(self, s):
        s = super()._terminate(s)
        if not self.symmetric_crash:
            return s
        Pp = s["fdm"][1]["P"]                         # the same checks for R2 (LowLevelEnv._terminate does B1)
        m = metric_reads(Pp)
        f1 = features(m)
        out = self._extreme(Pp) | (jnp.linalg.norm(f1[:2]) > (self.map_m / 2))
        over = (s["fdm"][1]["t"] > 10.0) & ((jnp.abs(Pp["accelerations/n-pilot-x-norm"]) > 9.0) |
                                           (jnp.abs(Pp["accelerations/n-pilot-y-norm"]) > 9.0) |
                                           (jnp.abs(Pp["accelerations/n-pilot-z-norm"] + 1.0) > 9.0))
        low = (m["h_m"] <= self.alt_min) | (m["h_m"] > self.alt_max)
        crash = (s["status"][1] == ALIVE) & (out | over | low)
        s = dict(s)
        s["status"] = s["status"].at[1].set(jnp.where(crash, CRASH, s["status"][1]))
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills", default="runs_v4")
    ap.add_argument("--task", default="cannon")
    ap.add_argument("--model", default="f16")
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--symmetric_crash", action="store_true")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p4 = load_actor_any(os.path.join(a.skills, f"{a.task}_L4_{a.model}"))
    p3 = load_actor_any(os.path.join(a.skills, f"{a.task}_L3_{a.model}"))
    b1, r2 = (p3, p4) if a.swap else (p4, p3)
    i4, i3 = (1, 0) if a.swap else (0, 1)            # roster index of the L4 / L3 aircraft
    env = DuelEnv(a.task, 3, a.model, os.path.dirname(jsbsim.__file__), opp_policies=[r2], continuous=P.is_continuous(b1),
                  l1_behind_all=True, horizon=a.horizon, symmetric_crash=a.symmetric_crash)
    N = a.episodes
    act = jax.vmap(lambda o, k: P.sample_actions(b1, o, k, deterministic=True)[0])

    @jax.jit
    def chunk(s, obs, active, length, key):
        def body(c, _):
            s, obs, active, length, key = c
            key, k1, k2 = jax.random.split(key, 3)
            s2, obs2, _, term, trunc, _ = env.step_batch(s, act(obs, jax.random.split(k1, N)), jax.random.split(k2, N))
            sel = lambda n, o: jnp.where(active.reshape((-1,) + (1,) * (n.ndim - 1)), n, o)
            s, obs = jax.tree_util.tree_map(sel, s2, s), sel(obs2, obs)
            length = length + active.astype(jnp.int32)
            active = active & ~(term | trunc)
            return (s, obs, active, length, key), None
        c, _ = jax.lax.scan(body, (s, obs, active, length, key), None, length=50)
        return c

    t0 = time.time()
    s, obs = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(a.seed), N))
    c = (s, obs, jnp.ones(N, bool), jnp.zeros(N, jnp.int32), jax.random.PRNGKey(a.seed + 1))
    for _ in range(-(-a.horizon // 50)):
        c = chunk(*c)
        if not bool(jnp.any(c[2])):
            break
    s, _, active, length, _ = c
    st = np.asarray(s["status"])
    d4, d3 = st[:, i4] != ALIVE, st[:, i3] != ALIVE
    win, loss, mutual = d3 & ~d4, d4 & ~d3, d3 & d4
    draw = ~d3 & ~d4
    se = lambda p: round(1.96 * (p * (1 - p) / N) ** 0.5, 4)
    out = {"episodes": N, "win": float(win.mean()), "draw": float(draw.mean()), "loss": float(loss.mean()),
           "mutual": float(mutual.mean()), "hhmarl_win_incl_mutual": float(d3.mean()), "win_95ci": se(float(win.mean())),
           "l4_shot": float((st[:, i4] == SHOTDOWN).mean()), "l4_crash": float((st[:, i4] == CRASH).mean()),
           "l3_shot": float((st[:, i3] == SHOTDOWN).mean()), "l3_crash": float((st[:, i3] == CRASH).mean()),
           "mean_len": float(np.asarray(length).mean()), "unfinished": int(np.asarray(active).sum()),
           "model": a.model, "task": a.task, "horizon": a.horizon, "swap": a.swap, "symmetric_crash": a.symmetric_crash,
           "l4_side": "R2" if a.swap else "B1", "sim": "jax", "seed": a.seed, "wall_s": time.time() - t0}
    print(json.dumps(out))
    if a.out:
        json.dump({"summary": out}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
