"""Cross-play of commanders (C3, 10-27): commanders fight each other in the JAX commander env under the Table I rules
(n-vs-n roster of evaluate.py, training_level 2 spawn, horizon 1000 commander steps, greedy commanders, seed 777)
instead of only against HHMARL's scripted opponents.

A participant is NAME=SPEC with SPEC
  a commander run dir (commander_{f16,A4}.npz)   greedy commander (argmax over attack / engage / defend)
  rule:attack                                    every aircraft flies the attack skill
  script                                         HHMARL's scripted opponents: every aircraft draws its skill from the
                                                 --strategy mix at every commander step (aggressive = Table I)
Every ordered pair (blue, red) plays --episodes battles; blue is team 0 of the roster, red team 1. A learned red
commander sees the HierTask observation of its own aircraft (HierEnv.obs_of); the spawn is symmetric in distribution
(the side of each team is random). Red = script reproduces tests/eval_hier_jax.py exactly (same draws and keys).
All pairs share one compiled program (the participants' kinds and weights are arguments) and the same seed, so every
pair meets the same initial conditions. Results are written after every pair; a rerun skips the finished pairs.
usage: python tests/crossplay_jax.py --skills runs_v4 --n 3 --episodes 500 [--shard 0/2] --out X.json NAME=SPEC ...
"""
import argparse
import itertools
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

from eval_hier_jax import STRATS  # noqa: E402
from s2s import policy as P  # noqa: E402
from s2s.hier_env import HierEnv, battle_roster  # noqa: E402
from s2s.train_hier import load_skill_library  # noqa: E402

LEARNED, ATTACK, SCRIPT = 0, 1, 2


def load_participant(spec):
    if spec == "rule:attack":
        return ATTACK, None
    if spec == "script":
        return SCRIPT, None
    return LEARNED, {g: P.from_state_dicts(dict(np.load(os.path.join(spec, f"commander_{g}.npz"))))[0]
                     for g in ("f16", "A4")}


def make_chunk(env, n_ep):
    learn, opps = jnp.asarray(env.learn), jnp.asarray(env.opps)
    mb = [env.roster[i][1] for i in env.learn]
    mr = [env.roster[i][1] for i in env.opps]

    def options(kind, cmd, o, models, scripted):
        greedy = jnp.stack([jnp.argmax(P.commander_logits(cmd[m], o[i])) for i, m in enumerate(models)]).astype(jnp.int32)
        return jnp.where(kind == LEARNED, greedy, jnp.where(kind == ATTACK, jnp.zeros_like(greedy), scripted))

    def step(s, obs_b, key, kb, kr, cmd_b, cmd_r):
        k_opp, _ = jax.random.split(key)               # HierEnv.step's own draw of the scripted options
        scripted = jax.random.categorical(k_opp, env.opp_logits, shape=(env.N,)).astype(jnp.int32)
        aug = lambda c: P.cmd_segments(c["f16"]) == P.AUG_SEGMENTS    # 11-09 B2: situation-token commanders (static)
        if aug(cmd_b):
            obs_b = env.obs_of(s, env.learn, aug=True)
        a_b = options(kb, cmd_b, obs_b, mb, scripted[learn])
        a_r = options(kr, cmd_r, env.obs_of(s, env.opps, aug=aug(cmd_r)), mr, scripted[opps])
        return env.step(s, a_b, key, opp_opt=scripted.at[opps].set(a_r)), a_b, a_r

    @jax.jit
    def chunk(c, kb, kr, cmd_b, cmd_r):
        def body(c, _):
            s, obs, active, steps, cnt_b, cnt_r, key = c
            key, k2 = jax.random.split(key)
            out, a_b, a_r = jax.vmap(step, in_axes=(0, 0, 0, None, None, None, None))(
                s, obs, jax.random.split(k2, n_ep), kb, kr, cmd_b, cmd_r)
            s2, obs2, _, _, _, term, trunc, _ = out
            alive = s["status"] == 0
            cnt_b = cnt_b + jnp.sum(jax.nn.one_hot(a_b % 3, 3) * (alive[:, learn] & active[:, None])[..., None], axis=(0, 1))
            cnt_r = cnt_r + jnp.sum(jax.nn.one_hot(a_r, 3) * (alive[:, opps] & active[:, None])[..., None], axis=(0, 1))
            sel = lambda n, o: jnp.where(active.reshape((-1,) + (1,) * (n.ndim - 1)), n, o)
            s, obs = jax.tree_util.tree_map(sel, s2, s), sel(obs2, obs)
            steps = steps + active.astype(jnp.int32)
            active = active & ~(term | trunc)
            return (s, obs, active, steps, cnt_b, cnt_r, key), None
        c, _ = jax.lax.scan(body, c, None, length=25)
        return c
    return chunk


def summarize(env, n, s, active, steps, cnt_b, cnt_r):
    team = np.asarray(env.team)
    st = np.asarray(s["status"])
    red_dead = (st[:, team == 1] != 0).sum(1)
    blue_dead = (st[:, team == 0] != 0).sum(1)
    win = red_dead == n
    loss = (blue_dead == n) & (red_dead < n)
    freq = lambda c: dict(zip(("attack", "engage", "defend"), (np.asarray(c) / max(1.0, float(np.sum(c)))).round(4).tolist()))
    return {"win": float(win.mean()), "draw": float(1 - win.mean() - loss.mean()), "loss": float(loss.mean()),
            "mutual_destruction": float(((blue_dead == n) & (red_dead == n)).mean()),
            "red_dead_per_ep": float(red_dead.mean()), "blue_dead_per_ep": float(blue_dead.mean()),
            "red_shot_per_ep": float((st[:, team == 1] == 2).sum(1).mean()),
            "blue_shot_per_ep": float((st[:, team == 0] == 2).sum(1).mean()),
            "red_crash_per_ep": float((st[:, team == 1] == 1).sum(1).mean()),
            "blue_crash_per_ep": float((st[:, team == 0] == 1).sum(1).mean()),
            "mean_len": float(np.asarray(steps).mean()), "unfinished": int(np.asarray(active).sum()),
            "blue_option_freq": freq(cnt_b), "red_option_freq": freq(cnt_r)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skills", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--strategy", default="aggressive", help="mix of the 'script' participant")
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--num_missiles", type=int, default=10)
    ap.add_argument("--no_diagonal", action="store_true", help="skip self-play pairs (a participant against itself)")
    ap.add_argument("--shard", default="0/1", help="i/k: play the pairs whose index is i mod k")
    ap.add_argument("--only_blue", default=None, help="11-09: comma list, play only the pairs with one of these as blue")
    ap.add_argument("--involving", default=None,
                    help="12-02: comma list, play only the pairs with one of these on either side (new participants)")
    ap.add_argument("--out", required=True)
    ap.add_argument("participants", nargs="+", help="NAME=SPEC")
    a = ap.parse_args()
    names, specs = zip(*[p.split("=", 1) for p in a.participants])
    assert len(set(names)) == len(names), "participant names must be unique"
    parts = {nm: load_participant(sp) for nm, sp in zip(names, specs)}
    dummy = next(c for k, c in parts.values() if k == LEARNED)
    roster = battle_roster(a.n)
    kw = {"num_missiles": a.num_missiles} if a.num_missiles != 10 else {}
    six = {nm for nm, (k, c) in parts.items() if k == LEARNED and P.cmd_n_actions(c["f16"]) == 6}
    if six:                       # 11-09 B4: target-selecting commanders play blue only (the env's target rule is team 0's)
        assert a.only_blue and set(a.only_blue.split(",")) == six, "6-action commanders: --only_blue with exactly them"
        kw["target_select"] = True
    env = HierEnv(os.path.dirname(jsbsim.__file__), load_skill_library(a.skills), roster=roster, horizon=a.horizon,
                  opp_weights=STRATS[a.strategy], training_level=2, **kw)
    N = a.episodes
    chunk = make_chunk(env, N)
    reset = jax.jit(jax.vmap(env.reset))
    i_sh, k_sh = (int(x) for x in a.shard.split("/"))
    pairs = [(b, r) for b, r in itertools.product(names, names) if not (a.no_diagonal and b == r)]
    if a.only_blue:
        pairs = [(b, r) for b, r in pairs if b in a.only_blue.split(",")]
    if a.involving:
        inv = set(a.involving.split(","))
        pairs = [(b, r) for b, r in pairs if b in inv or r in inv]
    pairs = [p for j, p in enumerate(pairs) if j % k_sh == i_sh]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    res.setdefault("config", {"skills": a.skills, "n": a.n, "strategy": a.strategy, "horizon": a.horizon,
                              "episodes": N, "seed": a.seed, "num_missiles": a.num_missiles, "sim": "jax",
                              "participants": dict(zip(names, specs))})
    res.setdefault("pairs", {})
    for b, r in pairs:
        key = f"{b}|{r}"
        if key in res["pairs"]:
            continue
        t0 = time.time()
        (kb, cb), (kr, cr) = parts[b], parts[r]
        s, obs, _ = reset(jax.random.split(jax.random.PRNGKey(a.seed), N))
        c = (s, obs, jnp.ones(N, bool), jnp.zeros(N, jnp.int32), jnp.zeros(3), jnp.zeros(3), jax.random.PRNGKey(a.seed + 1))
        for _ in range(a.horizon // 25 + 1):
            c = chunk(c, jnp.asarray(kb), jnp.asarray(kr), cb or dummy, cr or dummy)
            if not bool(jnp.any(c[2])):
                break
        s, _, active, steps, cnt_b, cnt_r, _ = c
        out = summarize(env, a.n, s, active, steps, cnt_b, cnt_r)
        out["wall_s"] = time.time() - t0
        res["pairs"][key] = out
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, a.out)
        print(f"{key}: W/D/L {100 * out['win']:.1f}/{100 * out['draw']:.1f}/{100 * out['loss']:.1f} "
              f"len {out['mean_len']:.0f} ({out['wall_s']:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
