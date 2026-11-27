"""Rollout planning at test time (11-11, user: "승률 더 높이는 방법 ... 진행해줘"): before every commander step the
commander's greedy options are improved by simulation in the JAX env, by multiagent rollout (Bertsekas 2020): the
learning aircraft decide one at a time; for aircraft i every option is tried with the options already chosen for the
aircraft before it and the commander's own options for the ones after it, then H-1 more commander steps follow with the
commander deciding for all of them; K rollouts per option share their random numbers across the options. Score =
discounted team reward over the H steps + the commander's critic at the end (--plan_critic); the option with the best
mean score is kept, the commander's own option on ties, so with exact scores the plan is never worse than the commander.
The planner's model of the opponents is the paper's training mix (scripted 40/20/... see --plan_opp; default 40/40/20),
never the test opponents (Table I's 70/20/10, the rule commander): nothing about the test is used.
The battles are those of tests/eval_hier_jax.py (same seed, resets and per-battle step keys), so the results pair with
its output; the planner draws from its own keys. Finished battles are dropped from the batch when fewer than half are
still running (the batch is re-padded to the next power of two; their keys stay those of their original index).
usage: python tests/plan_hier_jax.py --jax_run DIR --skills runs_v4 --n 3 --episodes 200 --plan_h 5 --plan_k 4
       [--plan_critic] [--rule_teams opp] [--shield own] [--skills runs_v4safe_attack --opp_skills runs_v4] --out X.json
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

from eval_hier_jax import STRATS, ammo_stats, load_commander  # noqa: E402
from s2s import policy as P  # noqa: E402
from s2s.hier_env import HierEnv, battle_roster  # noqa: E402
from s2s.train_hier import load_skill_library  # noqa: E402

TEAMS = {"own": (0,), "opp": (1,), "both": (0, 1)}


def load_critics(run):
    """per-policy agent-centric critics (RLlib-style trainer), else the shared V(s) (HHMARL-style trainer)"""
    ld = lambda f: P.from_state_dicts(dict(np.load(os.path.join(run, f))))[0]
    if os.path.exists(os.path.join(run, "critic_f16.npz")) and os.path.exists(os.path.join(run, "critic_A4.npz")):
        return "per_policy", {"f16": ld("critic_f16.npz"), "A4": ld("critic_A4.npz")}
    return "shared", {"shared": ld("critic.npz")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jax_run", required=True)
    ap.add_argument("--skills", required=True)
    ap.add_argument("--opp_skills", default=None)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--strategy", default="aggressive")
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--rule_teams", default=None, choices=sorted(TEAMS))
    ap.add_argument("--rule_att_km", type=float, default=5.0)
    ap.add_argument("--rule_def_km", type=float, default=3.0)
    ap.add_argument("--shield", default=None, choices=sorted(TEAMS))
    ap.add_argument("--geofence", default=None, choices=sorted(TEAMS))
    ap.add_argument("--plan_h", type=int, default=5, help="commander steps per rollout")
    ap.add_argument("--plan_k", type=int, default=4, help="rollouts per option")
    ap.add_argument("--plan_gamma", type=float, default=0.995)
    ap.add_argument("--plan_critic", action="store_true", help="add the commander's critic at the end of a rollout")
    ap.add_argument("--plan_z", type=float, default=0.0,
                    help="11-12: leave the commander's option only for an option whose mean improvement over it, paired "
                         "over the K rollouts (common random numbers), exceeds plan_z standard errors (0: plain best mean)")
    ap.add_argument("--plan_opp", type=float, nargs=3, default=(0.4, 0.4, 0.2), help="the planner's opponent mix")
    ap.add_argument("--plan_seed", type=int, default=4242)
    ap.add_argument("--chunk", type=int, default=10, help="commander steps per compiled chunk")
    ap.add_argument("--plan_off", action="store_true", help="check: the commander's own options (= eval_hier_jax)")
    ap.add_argument("--battle_parts", type=int, default=1,
                    help="11-13: run the battles in this many parts one after another (GPU memory; same battles and keys)")
    # 11-13 verification: the planner's model made wrong on purpose, and the ammunition rule of the battle
    ap.add_argument("--plan_hit_prob", type=float, default=None, help="the planner's cannon hit probability (real: 0.8)")
    ap.add_argument("--plan_opp_skills", default=None, help="skill library the planner assumes for the opponents")
    ap.add_argument("--num_missiles", type=int, default=10, help="cannon bursts per aircraft in the battles (and plan)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.flat, a.hh_ckpt = False, None
    cmd = load_commander(a)
    assert P.cmd_n_actions(cmd["f16"]) == 3 and P.cmd_segments(cmd["f16"]) == P.CMD_SEGMENTS, "paper commanders only"
    ckind, crit = load_critics(a.jax_run)
    roster = battle_roster(a.n)
    kw = {}
    if a.shield:
        kw["shield_teams"] = TEAMS[a.shield]
    if a.geofence:
        kw["geofence_teams"] = TEAMS[a.geofence]
    if a.opp_skills:
        kw["opp_skills"] = load_skill_library(a.opp_skills)
    if a.num_missiles != 10:
        kw["num_missiles"] = a.num_missiles
    root, lib = os.path.dirname(jsbsim.__file__), load_skill_library(a.skills)
    rkw = dict(kw)
    if a.rule_teams:
        rkw.update(rule_teams=TEAMS[a.rule_teams], rule_att_km=a.rule_att_km, rule_def_km=a.rule_def_km)
    env = HierEnv(root, lib, roster=roster, horizon=a.horizon, opp_weights=STRATS[a.strategy], training_level=2, **rkw)
    pkw = dict(kw)
    if a.plan_hit_prob is not None:
        pkw["hit_prob"] = a.plan_hit_prob
    if a.plan_opp_skills:
        pkw["opp_skills"] = load_skill_library(a.plan_opp_skills)
    penv = HierEnv(root, lib, roster=roster, horizon=a.horizon, opp_weights=tuple(a.plan_opp), training_level=2, **pkw)
    models = [r[1] for r in roster if r[2] == 0]
    A, N, H, K, G = len(models), a.episodes, a.plan_h, a.plan_k, a.plan_gamma
    seg3 = P.CMD_SEGMENTS * A

    def base_act(obs):
        return jnp.stack([jnp.argmax(P.commander_logits(cmd[m], obs[i])) for i, m in enumerate(models)]).astype(jnp.int32)

    def value(s, obs):
        """the commander's critic summed over the alive learning aircraft (per-policy: agent-centric state)"""
        alive = s["status"][jnp.asarray(env.learn)] == 0
        if ckind == "per_policy":
            rows = [jnp.concatenate([obs[i]] + [obs[j] for j in range(A) if j != i]) for i in range(A)]
            v = jnp.stack([P.critic_value(crit[m], rows[i], None, seg3) for i, m in enumerate(models)])
        else:
            v = jnp.broadcast_to(P.critic_value(crit["shared"], obs.reshape(-1), None, seg3), (A,))
        return jnp.sum(jnp.where(alive, v, 0.0))

    def rollout(s, obs, a0, k):
        k1, k2 = jax.random.split(k)
        s1, obs1, _, r, _, term, trunc, _ = penv.step(s, a0, k1)

        def body(c, kk):
            s_, o_, ret, done, disc = c
            s2, o2, _, r2, _, t2, tr2, _ = penv.step(s_, base_act(o_), kk)
            ret = ret + jnp.where(done, 0.0, disc * r2.sum())
            keep = lambda n, o: jnp.where(done, o, n)
            return (jax.tree_util.tree_map(keep, s2, s_), keep(o2, o_), ret, done | t2 | tr2, disc * G), None
        (sH, oH, ret, done, disc), _ = jax.lax.scan(body, (s1, obs1, r.sum(), term | trunc, jnp.asarray(G)),
                                                    jax.random.split(k2, H - 1))
        if a.plan_critic:
            ret = ret + jnp.where(done, 0.0, disc * value(sH, oH))
        return ret

    def plan(s, obs, key):
        base = base_act(obs)
        if a.plan_off:
            return base, base
        alive = s["status"][jnp.asarray(env.learn)] == 0
        keys = jax.random.split(key, K)
        chosen = base
        scores = []
        for i in range(A):                                   # aircraft one at a time (multiagent rollout)
            opts = jnp.repeat(jnp.arange(3, dtype=jnp.int32), K)          # (3K,) option of each rollout
            kk = jnp.tile(keys, (3, 1))                                     # the same K keys for every option
            sc = jax.vmap(lambda o, k: rollout(s, obs, chosen.at[i].set(o), k))(opts, kk).reshape(3, K)
            d = sc - sc[chosen[i]]                                          # paired differences to the incumbent
            md = d.mean(1)
            se = (jnp.std(d, axis=1, ddof=1) if K > 1 else jnp.zeros(3)) / np.sqrt(K)
            ok = md > a.plan_z * se                                         # the incumbent itself: 0 > 0 is False
            best = jnp.where(jnp.any(ok), jnp.argmax(jnp.where(ok, md, -jnp.inf)), chosen[i])
            chosen = chosen.at[i].set(jnp.where(alive[i], best, chosen[i]).astype(jnp.int32))
            scores.append(md)
        return chosen, base

    @jax.jit
    def chunk(s, obs, active, steps, opt_cnt, changed, decided, key, pkey, idx):
        B = idx.shape[0]

        def body(c, _):
            s, obs, active, steps, opt_cnt, changed, decided, key, pkey = c
            key, k2 = jax.random.split(key)
            pkey, kp = jax.random.split(pkey)
            acts, base = jax.vmap(plan)(s, obs, jax.random.split(kp, B))
            alive = s["status"][:, :A] == 0
            live = alive & active[:, None]
            changed = changed + jnp.sum((acts != base) & live)
            decided = decided + jnp.sum(live)
            ks = jax.random.split(k2, N)[idx]                # the key battle idx gets in tests/eval_hier_jax.py
            s2, obs2, _, _, _, term, trunc, _ = jax.vmap(env.step)(s, acts, ks)
            opt_cnt = opt_cnt + jnp.sum(jax.nn.one_hot(acts, 3) * live[..., None], axis=(0, 1))
            sel = lambda n, o: jnp.where(active.reshape((-1,) + (1,) * (n.ndim - 1)), n, o)
            s, obs = jax.tree_util.tree_map(sel, s2, s), sel(obs2, obs)
            steps = steps + active.astype(jnp.int32)
            active = active & ~(term | trunc)
            return (s, obs, active, steps, opt_cnt, changed, decided, key, pkey), None
        c, _ = jax.lax.scan(body, (s, obs, active, steps, opt_cnt, changed, decided, key, pkey), None, length=a.chunk)
        return c

    t0 = time.time()
    final = {}                                               # original index -> (status, c_shots, steps)
    tot = {"opt": np.zeros(3), "changed": 0, "decided": 0}
    reset_v = jax.jit(jax.vmap(env.reset))
    all_keys = jax.random.split(jax.random.PRNGKey(a.seed), N)

    def run_part(part):
        """the battles of one part (original indices `part`): same resets and per-battle step keys as a single batch"""
        idx = jnp.asarray(part)
        s, obs, _ = reset_v(all_keys[idx])
        B0 = len(part)
        active, steps = jnp.ones(B0, bool), jnp.zeros(B0, jnp.int32)
        opt_cnt, changed, decided = jnp.zeros(3), jnp.asarray(0), jnp.asarray(0)
        key, pkey = jax.random.PRNGKey(a.seed + 1), jax.random.PRNGKey(a.plan_seed + int(part[0]))
        real = np.ones(B0, bool)                             # batch slots holding a battle (not padding)
        done_steps = 0

        def record(mask):
            st_np, sh_np, sp_np, ix_np = (np.asarray(x) for x in (s["status"], s["c_shots"], steps, idx))
            for b in np.where(mask)[0]:
                final[int(ix_np[b])] = (st_np[b], sh_np[b], sp_np[b])
        while done_steps < a.horizon:
            s, obs, active, steps, opt_cnt, changed, decided, key, pkey = chunk(s, obs, active, steps, opt_cnt, changed,
                                                                               decided, key, pkey, idx)
            done_steps += a.chunk
            act_np = np.asarray(active) & real
            n_act = int(act_np.sum())
            print(f"step {done_steps}: {n_act} of {B0} battles running (part from {int(part[0])}), batch {len(act_np)}, "
                  f"{time.time() - t0:.0f} s, changed {int(changed)}/{int(decided)}", flush=True)
            if n_act == 0:
                break
            if n_act <= len(act_np) // 2 and len(act_np) > 8:    # drop finished battles (padding: inactive copies)
                record(real & ~act_np)
                keep = np.where(act_np)[0]
                nb = max(8, 1 << int(np.ceil(np.log2(len(keep)))))
                pad = np.concatenate([keep, np.full(nb - len(keep), keep[0])])
                s = jax.tree_util.tree_map(lambda x: x[pad], s)
                obs, steps, idx = obs[pad], steps[pad], idx[pad]
                real = np.arange(nb) < len(keep)
                active = jnp.asarray(real)
        record(real)
        tot["opt"] += np.asarray(opt_cnt)
        tot["changed"] += int(changed)
        tot["decided"] += int(decided)
    for part in np.array_split(np.arange(N), a.battle_parts):
        run_part(part)
    opt_cnt, changed, decided = tot["opt"], tot["changed"], tot["decided"]
    order = sorted(final)
    assert order == list(range(N)), (len(order), N)
    st = np.stack([final[i][0] for i in order])
    shots = np.stack([final[i][1] for i in order])
    lens = np.asarray([final[i][2] for i in order])
    team = np.asarray(env.team)
    nb_, nr_ = int((team == 0).sum()), int((team == 1).sum())
    opp_dead = (st[:, team == 1] != 0).sum(1)
    own_dead = (st[:, team == 0] != 0).sum(1)
    win = opp_dead == nr_
    loss = (own_dead == nb_) & (opp_dead < nr_)
    oc = np.asarray(opt_cnt)
    out = {"episodes": N, "win": float(win.mean()), "draw": float(1 - win.mean() - loss.mean()), "loss": float(loss.mean()),
           "kills_per_ep": float(opp_dead.mean()), "own_losses_per_ep": float(own_dead.mean()),
           "own_crashes_per_ep": float((st[:, team == 0] == 1).sum(1).mean()),
           "opp_crashes_per_ep": float((st[:, team == 1] == 1).sum(1).mean()), "mean_len": float(lens.mean()),
           "option_freq": dict(zip(("attack", "engage", "defend"), (oc / max(1, oc.sum())).round(4).tolist())),
           "changed_share": float(int(changed) / max(1, int(decided))), "battle_parts": a.battle_parts,
           **ammo_stats(shots, st, team, env.num_missiles, win, loss),
           "plan": {"off": a.plan_off, "h": H, "k": K, "gamma": G, "critic": a.plan_critic, "z": a.plan_z, "critic_kind": ckind if a.plan_critic else None,
                    "opp_model": list(a.plan_opp), "seed": a.plan_seed, "hit_prob": a.plan_hit_prob,
                    "opp_skills": a.plan_opp_skills},
           "num_missiles": a.num_missiles,
           "jax_run": a.jax_run, "skills": a.skills, "opp_skills": a.opp_skills, "rule_teams": a.rule_teams,
           "shield": a.shield, "geofence": a.geofence, "strategy": a.strategy, "n": a.n, "horizon": a.horizon,
           "seed": a.seed, "sim": "jax", "wall_s": time.time() - t0}
    print(json.dumps(out))
    json.dump({"summary": out, "per_battle": {"win": win.astype(int).tolist(), "loss": loss.astype(int).tolist()}},
              open(a.out, "w"))


if __name__ == "__main__":
    main()
