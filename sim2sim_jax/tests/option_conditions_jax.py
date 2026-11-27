"""When does a commander choose which option? (A2, user 10-28; the paper leaves this "beyond the scope", Sec. V-C)
Runs the Table I protocol of tests/eval_hier_jax.py (n-vs-n, aggressive 70/20/10 opponents, horizon 1000, greedy
commander, seed 777) and records, at every commander step and for every alive learning aircraft, the chosen option
with the situation it was chosen in: distance to the nearest alive opponent, own angle-off to it (ATA: 0 = nose on it),
its angle-off to us (threat: 0 = its nose on us), own altitude, alive friends / opponents, own bursts left.
Output: an .npz of these records (one row per decision) plus a JSON summary of option shares per condition bin.
usage: python tests/option_conditions_jax.py --jax_run DIR --skills runs_v4 --n 3 --episodes 500 --out X.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jsbsim  # noqa: E402

from eval_hier_jax import STRATS, load_commander  # noqa: E402
from s2s import policy as P  # noqa: E402
from s2s.geo import ao_ta_r  # noqa: E402
from s2s.hier_env import HierEnv, battle_roster  # noqa: E402
from s2s.train_hier import load_skill_library  # noqa: E402

COLS = ("option", "dist_km", "ata_deg", "threat_deg", "alt_km", "own_alive", "opp_alive", "bursts", "step", "airframe")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jax_run", default=None)
    ap.add_argument("--rule", default=None, choices=["attack"])
    ap.add_argument("--skills", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--strategy", default="aggressive")
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.hh_ckpt, a.flat = None, False
    cmd = load_commander(a) if a.jax_run else None
    roster = battle_roster(a.n)
    aug_kw = {"obs_aug": True} if cmd is not None and P.cmd_segments(cmd["f16"]) == P.AUG_SEGMENTS else {}   # 11-09 B2
    if cmd is not None and P.cmd_n_actions(cmd["f16"]) == 6:
        aug_kw["target_select"] = True                          # 11-09 B4
    env = HierEnv(os.path.dirname(jsbsim.__file__), load_skill_library(a.skills), roster=roster, horizon=a.horizon,
                  opp_weights=STRATS[a.strategy], training_level=2, **aug_kw)
    models = [r[1] for r in roster if r[2] == 0]
    learn, team = env.learn, jnp.asarray(env.team)
    N = a.episodes

    def act(obs):
        if a.rule == "attack":
            return jnp.zeros(len(models), jnp.int32)
        return jnp.stack([jnp.argmax(P.commander_logits(cmd[m], obs[i])) for i, m in enumerate(models)]).astype(jnp.int32)

    def situation(s):
        """(n_learn, 7) dist, ATA, threat, alt, own alive, opp alive, bursts of every learning aircraft (one env)."""
        m = env.reads(s)
        f = env.feats(m)
        alive = s["status"] == 0
        d = jnp.linalg.norm(f[None, :, :3] - f[:, None, :3], axis=-1)
        rows = []
        for i in learn:
            valid = (team != team[i]) & alive
            j = jnp.argmin(jnp.where(valid, d[i], jnp.inf))
            ata, _, dist, _ = ao_ta_r(f[i], f[j])
            threat, _, _, _ = ao_ta_r(f[j], f[i])
            rows.append(jnp.stack([dist / 1000.0, jnp.degrees(jnp.abs(ata)), jnp.degrees(jnp.abs(threat)), m["h_m"][i] / 1000.0,
                                   jnp.sum(alive & (team == 0)).astype(jnp.float64),
                                   jnp.sum(alive & (team == 1)).astype(jnp.float64),
                                   s["c_shots"][i].astype(jnp.float64)]))
        return jnp.stack(rows)

    @jax.jit
    def chunk(s, obs, active, key):
        def body(c, _):
            s, obs, active, key = c
            key, k2 = jax.random.split(key)
            acts = jax.vmap(act)(obs)
            sit = jax.vmap(situation)(s)                                    # (N, n_learn, 7)
            rec_ok = (s["status"][:, learn] == 0) & active[:, None]         # alive learning aircraft of live episodes
            s2, obs2, _, _, _, term, trunc, _ = jax.vmap(env.step)(s, acts, jax.random.split(k2, N))
            sel = lambda n, o: jnp.where(active.reshape((-1,) + (1,) * (n.ndim - 1)), n, o)
            s, obs = jax.tree_util.tree_map(sel, s2, s), sel(obs2, obs)
            steps = s["steps"]
            active = active & ~(term | trunc)
            return (s, obs, active, key), (acts, sit.astype(jnp.float32), rec_ok, steps)
        return jax.lax.scan(body, (s, obs, active, key), None, length=25)

    t0 = time.time()
    s, obs, _ = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(a.seed), N))
    c = (s, obs, jnp.ones(N, bool), jax.random.PRNGKey(a.seed + 1))
    rows = []
    for _ in range(a.horizon // 25 + 1):
        c, (acts, sit, ok, steps) = chunk(*c)
        acts, sit, ok, steps = (np.asarray(x) for x in (acts, sit, ok, steps))  # (25, N, k) ...
        T, _, K = acts.shape
        af = np.broadcast_to(np.array([0 if m_ == "f16" else 1 for m_ in models]), (T, N, K))
        st = np.broadcast_to(steps[:, :, None], (T, N, K))
        msk = ok
        rows.append(np.column_stack([acts[msk], sit[msk], st[msk], af[msk]]).astype(np.float32))
        if not bool(jnp.any(c[2])):
            break
    R = np.concatenate(rows)
    np.savez_compressed(a.out, records=R, columns=np.array(COLS))
    opt = R[:, 0].astype(int)
    share = lambda msk: [round(float((opt[msk] == k).mean()), 4) if msk.sum() else None for k in range(3)]
    bins = {"dist_km": [0, 2, 4, 6, 10, 15, 25, 100], "ata_deg": [0, 15, 30, 60, 90, 135, 181],
            "threat_deg": [0, 15, 30, 60, 90, 135, 181], "alt_km": [2.5, 4, 5.5, 7, 8.5, 10.1], "bursts": [-0.5, 0.5, 3.5, 6.5, 10.5]}
    summ = {"decisions": int(len(R)), "overall": share(np.ones(len(R), bool)), "options": ["attack", "engage", "defend"],
            "by": {}}
    for k, edges in bins.items():
        x = R[:, COLS.index(k)]
        summ["by"][k] = [{"bin": [edges[i], edges[i + 1]], "n": int(((x >= edges[i]) & (x < edges[i + 1])).sum()),
                          "share": share((x >= edges[i]) & (x < edges[i + 1]))} for i in range(len(edges) - 1)]
    for k in ("own_alive", "opp_alive"):
        x = R[:, COLS.index(k)]
        summ["by"][k] = [{"bin": v, "n": int((x == v).sum()), "share": share(x == v)} for v in range(1, a.n + 1)]
    summ.update({"commander": a.rule or a.jax_run, "n": a.n, "strategy": a.strategy, "horizon": a.horizon,
                 "episodes": N, "seed": a.seed, "wall_s": time.time() - t0})
    print(json.dumps({k: summ[k] for k in ("decisions", "overall", "commander", "wall_s")}))
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(summ, f, indent=1)


if __name__ == "__main__":
    main()
