"""Table I evaluation of a commander in the JAX commander env (n-vs-n, greedy commander, evaluate.py rules:
training_level 2 spawn, aggressive 70/20/10 opponents, horizon 1000 commander steps).
Commander: --jax_run (commander_{f16,A4}.npz) or --hh_ckpt (HHMARL commander checkpoint.pt).
--flat: a flat FC policy (actor_{f16,A4}.npz) in the JAX flat env, horizon 10000 low-level steps (evaluate.py).
usage: python tests/eval_hier_jax.py --jax_run runs_hier/X --skills DIR --n 3 --episodes 1000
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
from s2s.flat_env import FLAT_SEGMENTS, FlatEnv
from s2s.hier_env import HierEnv, battle_roster  # noqa: E402
from s2s.train_hier import load_skill_library  # noqa: E402

STRATS = {"aggressive": (0.7, 0.2, 0.1), "mixed": (0.4, 0.4, 0.2),
          # held-out opponent strategies (validity checks 10-17): not used in any training
          "uniform": (1 / 3, 1 / 3, 1 / 3), "defensive": (0.1, 0.3, 0.6),
          # fresh opponent strategies (overfitting check 10-22): never looked at during development
          "attack90": (0.9, 0.05, 0.05), "engage": (0.2, 0.7, 0.1)}


def load_commander(a):
    if a.jax_run:
        pfx = "actor" if a.flat else "commander"
        return {g: P.from_state_dicts(dict(np.load(os.path.join(a.jax_run, f"{pfx}_{g}.npz"))))[0] for g in ("f16", "A4")}
    import torch
    ck = torch.load(a.hh_ckpt, map_location="cpu", weights_only=False)
    sd = {k: v.numpy() for k, v in ck["actors_state_dict"].items()}
    out = {}
    for i, (m, g) in enumerate(zip(ck["agent_models"], ck["agent_groups"])):
        if m in out:
            continue
        out[m] = {"actor_0." + k.split(".", 1)[1]: jnp.asarray(v) for k, v in sd.items() if k.startswith(f"actor_{i}.")}
    return out


def ammo_stats(left, st, team, n_bursts, win, loss):
    """Cannon bursts at the end of the episodes (audit 10-22, N2). left: (episodes, N) bursts left; st: status."""
    own, opp = team == 0, team == 1
    used_own = (n_bursts - left[:, own]).sum()
    alive_own = st[:, own] == 0
    draw = ~win & ~loss
    stuck = (alive_own & (left[:, own] > 0)).sum(1) == 0          # no alive own aircraft has a burst left
    return {"bursts_used_own_per_ep": float(used_own / len(left)),
            "bursts_used_opp_per_ep": float((n_bursts - left[:, opp]).sum() / len(left)),
            "own_empty_frac": float((left[:, own] == 0).mean()), "opp_empty_frac": float((left[:, opp] == 0).mean()),
            "own_shotdowns_per_burst": float((st[:, opp] == 2).sum() / max(1, used_own)),
            "opp_crashes_per_ep": float((st[:, opp] == 1).sum(1).mean()),
            "own_crashes_per_ep": float((st[:, own] == 1).sum(1).mean()),
            "draws_own_out_of_ammo": float((draw & stuck).sum() / max(1, draw.sum()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jax_run", default=None)
    ap.add_argument("--ensemble", nargs="+", default=None,
                    help="11-11: several commander run dirs; every aircraft takes the option with the highest mean probability")
    ap.add_argument("--ensemble_mode", default="prob", choices=["prob", "logit", "vote"],
                    help="average the option probabilities, the logits, or count the members' greedy choices")
    ap.add_argument("--hh_ckpt", default=None)
    ap.add_argument("--skills", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--n_blue", type=int, default=None, help="10-30 asymmetric battles: learning team size (default --n)")
    ap.add_argument("--n_red", type=int, default=None, help="10-30 asymmetric battles: opponent team size (default --n)")
    ap.add_argument("--strategy", default="aggressive")
    ap.add_argument("--horizon", type=int, default=None, help="default: 1000 (commander) / 10000 (flat)")
    ap.add_argument("--flat", action="store_true")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--skill_sampling", action="store_true",
                    help="v4 option B: the skills act with their sampled Gaussian instead of its mean (commander env only)")
    ap.add_argument("--throttle_max", type=float, default=None,
                    help="cut the skills' throttle command (0.9 = HHMARL, for skills trained in JSBSim)")
    # audit 10-22 measurements (N1 / N2): defaults keep the Table I protocol
    ap.add_argument("--skill_rel_map_km", type=float, default=None,
                    help="normalize the relative position in the skills' observation by this map (50 = skill training map)")
    ap.add_argument("--num_missiles", type=int, default=10, help="cannon bursts per aircraft (HHMARL: 10)")
    ap.add_argument("--rule", default=None, choices=["attack", "cond"],
                    help="scripted commander instead of --jax_run / --hh_ckpt (cond: the conditional rule of --rule_*_km)")
    # 10-31 crash and leader experiments (s2s/hier_env.py), all off by default
    TEAMS = {"own": (0,), "opp": (1,), "both": (0, 1)}
    ap.add_argument("--shield", default=None, choices=sorted(TEAMS), help="Auto-GCAS-like safety shield on these aircraft")
    ap.add_argument("--shield_t", type=float, default=6.0, help="shield look-ahead (s)")
    ap.add_argument("--shield_margin", type=float, default=300.0, help="shield margin from the altitude limits (m)")
    ap.add_argument("--gate_km", type=float, default=None, help="attack only while the nearest enemy is within this range")
    ap.add_argument("--rule_teams", default=None, choices=sorted(TEAMS), help="these teams use the conditional rule")
    ap.add_argument("--rule_att_km", type=float, default=5.0)
    ap.add_argument("--rule_def_km", type=float, default=3.0)
    ap.add_argument("--opp_skills", default=None, help="skill library flown by the opponents (default: --skills)")
    ap.add_argument("--threat_defend", action="store_true", help="hybrid leader: defend when threatened from behind")
    ap.add_argument("--fence_km", type=float, default=None, help="geofence: engage instead of defend beyond this radius")
    ap.add_argument("--geofence", default=None, choices=sorted(TEAMS), help="11-09 B3: flight-level geofence turn law")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.horizon = a.horizon or (10000 if a.flat else 1000)
    if a.ensemble:                     # 11-11 ensemble: the members' parameters stacked per airframe
        a.jax_run = a.ensemble[0]
        members = []
        for d in a.ensemble:
            a.jax_run = d
            members.append(load_commander(a))
        assert all(P.cmd_segments(c["f16"]) == P.cmd_segments(members[0]["f16"]) and
                   P.cmd_n_actions(c["f16"]) == P.cmd_n_actions(members[0]["f16"]) for c in members), "mixed commanders"
        cmd = members[0]
        ens = {m: jax.tree_util.tree_map(lambda *x: jnp.stack(x), *[c[m] for c in members]) for m in members[0]}
    else:
        cmd = None if a.rule else load_commander(a)
    nb, nr = a.n_blue or a.n, a.n_red or a.n
    if (nb, nr) == (a.n, a.n):
        roster = battle_roster(a.n)
    else:                                                        # airframes cycled as in battle_roster
        ms = ("f16", "A4", "f16")
        roster = tuple([(f"B{i + 1}", ms[i % 3], 0) for i in range(nb)] + [(f"R{nb + i + 1}", ms[i % 3], 1) for i in range(nr)])
    Env = FlatEnv if a.flat else HierEnv
    kw = {} if a.flat else {"skill_sampling": a.skill_sampling, "throttle_max": a.throttle_max}
    if a.skill_rel_map_km is not None:
        kw["skill_rel_map_km"] = a.skill_rel_map_km
    if a.num_missiles != 10:
        kw["num_missiles"] = a.num_missiles
    rule_teams = tuple(sorted(set(TEAMS[a.rule_teams] if a.rule_teams else ()) | ({0} if a.rule == "cond" else set())))
    if a.shield:
        kw["shield_teams"], kw["shield_t"], kw["shield_margin"] = TEAMS[a.shield], a.shield_t, a.shield_margin
    if a.gate_km is not None:
        kw["gate_attack_km"] = a.gate_km
    if rule_teams:
        kw["rule_teams"], kw["rule_att_km"], kw["rule_def_km"] = rule_teams, a.rule_att_km, a.rule_def_km
    if a.opp_skills:
        kw["opp_skills"] = load_skill_library(a.opp_skills)
    if a.threat_defend:
        kw["threat_defend"] = True
    if a.fence_km is not None:
        kw["fence_km"] = a.fence_km
    if a.geofence:
        kw["geofence_teams"] = TEAMS[a.geofence]
    if cmd is not None and not a.flat and P.cmd_segments(cmd["f16"]) == P.AUG_SEGMENTS:
        kw["obs_aug"] = True                                     # 11-09 B2: commander trained with the situation token
    if cmd is not None and not a.flat and P.cmd_n_actions(cmd["f16"]) == 6:
        kw["target_select"] = True                               # 11-09 B4: option x target commander
    executed = (a.gate_km is not None or 0 in rule_teams or a.threat_defend or a.fence_km is not None
                or kw.get("target_select", False))                                        # env's options
    env = Env(os.path.dirname(jsbsim.__file__), load_skill_library(a.skills), roster=roster, horizon=a.horizon,
              opp_weights=STRATS[a.strategy], training_level=2, **kw)
    models = [r[1] for r in roster if r[2] == 0]
    N = a.episodes

    def act(obs):
        if a.rule in ("attack", "cond"):                         # option 0 = cannon (attack); cond: the env replaces it
            return jnp.zeros(len(models), jnp.int32)
        if a.flat and P.is_continuous(cmd["f16"]):                 # FC-SPO v4: the Gaussian's mean
            return jnp.stack([P.gauss_mean(cmd[m], obs[i], segments=FLAT_SEGMENTS) for i, m in enumerate(models)])
        if a.flat:
            return jnp.stack([jnp.stack([jnp.argmax(lg) for lg in P.md_logits(cmd[m], obs[i], segments=FLAT_SEGMENTS)])
                              for i, m in enumerate(models)]).astype(jnp.int32)
        if a.ensemble:
            def pick(m, o):
                lg = jax.vmap(lambda p: P.commander_logits(p, o))(ens[m])                  # (K, options)
                if a.ensemble_mode == "logit":
                    return jnp.argmax(lg.mean(0))
                if a.ensemble_mode == "vote":                  # ties -> the higher mean probability
                    votes = jax.nn.one_hot(jnp.argmax(lg, -1), lg.shape[-1]).sum(0)
                    return jnp.argmax(votes + 1e-3 * jax.nn.softmax(lg, -1).mean(0))
                return jnp.argmax(jax.nn.softmax(lg, -1).mean(0))
            return jnp.stack([pick(m, obs[i]) for i, m in enumerate(models)]).astype(jnp.int32)
        return jnp.stack([jnp.argmax(P.commander_logits(cmd[m], obs[i])) for i, m in enumerate(models)]).astype(jnp.int32)

    @jax.jit
    def chunk(s, obs, active, steps, opt_cnt, key):
        def body(c, _):
            s, obs, active, steps, opt_cnt, key = c
            key, k2 = jax.random.split(key)
            acts = jax.vmap(act)(obs)
            alive = s["status"][:, :nb] == 0
            s2, obs2, _, _, _, term, trunc, _ = jax.vmap(env.step)(s, acts, jax.random.split(k2, N))
            if not a.flat:
                src = s2["opt"][:, :nb] if executed else acts
                opt_cnt = opt_cnt + jnp.sum(jax.nn.one_hot(src, 3) * (alive & active[:, None])[..., None], axis=(0, 1))
            sel = lambda n, o: jnp.where(active.reshape((-1,) + (1,) * (n.ndim - 1)), n, o)
            s, obs = jax.tree_util.tree_map(sel, s2, s), sel(obs2, obs)
            steps = steps + active.astype(jnp.int32)
            active = active & ~(term | trunc)
            return (s, obs, active, steps, opt_cnt, key), None
        c, _ = jax.lax.scan(body, (s, obs, active, steps, opt_cnt, key), None, length=25)
        return c

    t0 = time.time()
    s, obs, _ = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(a.seed), N))
    c = (s, obs, jnp.ones(N, bool), jnp.zeros(N, jnp.int32), jnp.zeros(3), jax.random.PRNGKey(a.seed + 1))
    for _ in range(a.horizon // 25 + 1):
        c = chunk(*c)
        if not bool(jnp.any(c[2])):
            break
    s, _, active, steps, opt_cnt, _ = c
    team = np.asarray(env.team)
    st = np.asarray(s["status"])
    opp_dead = (st[:, team == 1] != 0).sum(1)
    own_dead = (st[:, team == 0] != 0).sum(1)
    own_shot = (st[:, team == 0] == 2).sum(1)
    win = opp_dead == nr
    loss = (own_dead == nb) & (opp_dead < nr)
    both = (own_dead == nb) & (opp_dead == nr)
    oc = np.asarray(opt_cnt)
    s_out = {"episodes": N, "win": float(win.mean()), "draw": float(1 - win.mean() - loss.mean()), "loss": float(loss.mean()),
             "mutual_destruction": float(both.mean()), "win_excl_mutual": float((win & ~both).mean()),
             "own_losses_shot_down_share": float(own_shot.sum() / max(1, own_dead.sum())),
             "mean_len": float(np.asarray(steps).mean()), "kills_per_ep": float(opp_dead.mean()),
             "own_losses_per_ep": float(own_dead.mean()), "unfinished": int(np.asarray(active).sum()),
             "option_freq": dict(zip(("attack", "engage", "defend"), (oc / max(1, oc.sum())).round(4).tolist())),
             "win_95ci": 1.96 * float((win.mean() * (1 - win.mean()) / N) ** 0.5),
             **ammo_stats(np.asarray(s["c_shots"]), st, team, env.num_missiles, win, loss),
             "skill_rel_map_km": a.skill_rel_map_km, "num_missiles": env.num_missiles, "rule": a.rule,
             "ensemble": a.ensemble, "ensemble_mode": a.ensemble_mode if a.ensemble else None,
             "sim": "jax", "mode": "flat" if a.flat else "hier", "skill_sampling": a.skill_sampling, "n": a.n, "n_blue": nb, "n_red": nr, "strategy": a.strategy, "horizon": a.horizon,
             "wall_s": time.time() - t0}
    if a.shield or a.gate_km is not None or rule_teams or a.opp_skills or a.threat_defend or a.fence_km is not None:
        s_out.update(shield=a.shield, shield_t=a.shield_t, shield_margin=a.shield_margin, gate_km=a.gate_km,
                     rule_teams=list(rule_teams), rule_att_km=a.rule_att_km, rule_def_km=a.rule_def_km, opp_skills=a.opp_skills,
                     threat_defend=a.threat_defend, fence_km=a.fence_km)
    if a.geofence:                                               # B3: seconds under the geofence per aircraft and episode
        fe = np.asarray(s["fe_steps"]) * 0.1
        s_out.update(geofence=a.geofence, geofence_s_own=float(fe[:, team == 0].mean()),
                     geofence_s_opp=float(fe[:, team == 1].mean()))
    if a.shield:                                                 # seconds under the shield per aircraft and episode
        sh = np.asarray(s["sh_steps"]) * 0.1
        s_out.update(shield_s_own=float(sh[:, team == 0].mean()), shield_s_opp=float(sh[:, team == 1].mean()))
    print(json.dumps(s_out))
    if a.out:
        json.dump({"summary": s_out}, open(a.out, "w"))


if __name__ == "__main__":
    main()
