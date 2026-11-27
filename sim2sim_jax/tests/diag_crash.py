"""Crash diagnosis of v4 battles and inference-time fixes (user 10-23: "고쳐볼래 한번 확인해서").

Runs a Table I evaluation like tests/eval_hier_jax.py (same commander loading, roster, opponents, chunked loop, seed)
in a subclass of the JAX commander env, then reads each crashed aircraft's frozen state (a crashed aircraft is no
longer integrated, so its state is the one that triggered the check) and tells why it crashed: diverged / extreme
state, map boundary, 9 g overload, altitude floor (2.5 km) or ceiling (10 km), plus the skill it was flying and the time.
Options (both teams; the defaults reproduce tests/eval_hier_jax.py):
  --skill_exec mean          HHMARL / Table I: the skills fly the mean of their Gaussian (tanh-bounded)
               expected_clip the expected env input of the trained, env-clipped Gaussian, E[clip(N(mu, sigma), -1, 1)]
                             per control (aileron, elevator, rudder, throttle); fire as before (mean > 0)
               sample        the sampled Gaussian (as in skill training; option B of 10-15)
  --no_ceiling / --no_overload   drop the public code's 10 km ceiling / 9 g crash rules (not in the paper)
usage: python tests/diag_crash.py --jax_run runs_hier_v4/maspo --skills runs_v4 --n 3 --episodes 300 --out X.json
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
from jax.scipy.stats import norm  # noqa: E402

from eval_hier_jax import STRATS, ammo_stats, load_commander  # noqa: E402
from s2s import policy as P  # noqa: E402
from s2s.geo import features, metric_reads  # noqa: E402
from s2s.hier_env import ALIVE, CRASH, TASKS, HierEnv, battle_roster  # noqa: E402
from s2s.train_hier import load_skill_library  # noqa: E402

REASONS = ("diverged", "boundary", "overload", "floor", "ceiling")


def expected_clip(mu, sig, lo=-1.0, hi=1.0):
    """E[clip(X, lo, hi)] for X ~ N(mu, sig^2)."""
    a, b = (lo - mu) / sig, (hi - mu) / sig
    pa, pb = norm.cdf(a), norm.cdf(b)
    return lo * pa + hi * (1.0 - pb) + mu * (pb - pa) + sig * (norm.pdf(a) - norm.pdf(b))


class DiagEnv(HierEnv):
    def __init__(self, *args, skill_exec="mean", no_ceiling=False, no_overload=False, **kw):
        super().__init__(*args, skill_sampling=(skill_exec == "sample"), **kw)
        assert self.continuous, "v4 skills only"
        self.skill_exec, self.no_ceiling, self.no_overload = skill_exec, no_ceiling, no_overload

    def flags(self, st):
        """(5,) crash flags of one aircraft state, as HierEnv._check_one evaluates them."""
        Pp = st["P"]
        vals = jnp.stack([Pp["position/h-sl-ft"] * 0.3048, Pp["velocities/p-rad_sec"], Pp["velocities/q-rad_sec"],
                          Pp["velocities/r-rad_sec"]])
        diverged = self._extreme(Pp) | ~jnp.all(jnp.isfinite(vals))
        m = metric_reads(Pp)
        f = features(m)
        out = jnp.linalg.norm(f[:2]) > (self.map_m / 2)
        over = (st["t"] > 10.0) & ((jnp.abs(Pp["accelerations/n-pilot-x-norm"]) > 9.0) |
                                   (jnp.abs(Pp["accelerations/n-pilot-y-norm"]) > 9.0) |
                                   (jnp.abs(Pp["accelerations/n-pilot-z-norm"] + 1.0) > 9.0))
        return jnp.stack([diverged, out, over, m["h_m"] <= self.alt_min, m["h_m"] > self.alt_max])

    def _check_one(self, st):
        fl = self.flags(st)
        term = fl[1] | fl[3]
        if not self.no_overload:
            term = term | fl[2]
        if not self.no_ceiling:
            term = term | fl[4]
        return fl[0], self._extreme(st["P"]) | term

    def _skill_actions(self, s, obs30, key=None):
        if self.skill_exec != "expected_clip":
            return super()._skill_actions(s, obs30, key)
        acts = [None] * self.N
        for mdl in self.models:
            idx = self.groups[mdl]

            def per_skill(p, o):
                mu = P.actor_mean(p, o)
                sig = jnp.exp(p["actor_0.log_std"])
                return jnp.concatenate([expected_clip(mu[:4], sig[:4]), mu[4:]])
            a = jax.vmap(lambda o: jax.vmap(per_skill, in_axes=(0, None))(self.skills[mdl], o))(obs30[jnp.asarray(idx)])
            for gi, i in enumerate(idx):
                acts[i] = a[gi][s["opt"][i]]
        return jnp.stack(acts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jax_run", default=None)
    ap.add_argument("--hh_ckpt", default=None)
    ap.add_argument("--rule", default=None, choices=["attack"])
    ap.add_argument("--skills", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--strategy", default="aggressive")
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--skill_exec", default="mean", choices=["mean", "expected_clip", "sample"])
    ap.add_argument("--no_ceiling", action="store_true")
    ap.add_argument("--no_overload", action="store_true")
    ap.add_argument("--num_missiles", type=int, default=10)
    ap.add_argument("--shield", default=None, choices=["own", "opp", "both"], help="11-01: safety shield on these teams")
    ap.add_argument("--opp_skills", default=None, help="11-01: skill library flown by the opponents")
    ap.add_argument("--fence_km", type=float, default=None, help="11-01: geofence leader rule (engage instead of defend)")
    ap.add_argument("--geofence", default=None, choices=["own", "opp", "both"], help="11-09 B3: flight-level geofence")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.flat = False
    cmd = None if a.rule else load_commander(a)
    roster = battle_roster(a.n)
    aug_kw = {"obs_aug": True} if cmd is not None and P.cmd_segments(cmd["f16"]) == P.AUG_SEGMENTS else {}   # 11-09 B2
    if cmd is not None and P.cmd_n_actions(cmd["f16"]) == 6:
        aug_kw["target_select"] = True                          # 11-09 B4
    env = DiagEnv(os.path.dirname(jsbsim.__file__), load_skill_library(a.skills), roster=roster, horizon=a.horizon,
                  opp_weights=STRATS[a.strategy], training_level=2, skill_exec=a.skill_exec, no_ceiling=a.no_ceiling,
                  no_overload=a.no_overload, num_missiles=a.num_missiles,
                  **({"shield_teams": {"own": (0,), "opp": (1,), "both": (0, 1)}[a.shield]} if a.shield else {}),
                  **({"opp_skills": load_skill_library(a.opp_skills)} if a.opp_skills else {}),
                  **({"fence_km": a.fence_km} if a.fence_km is not None else {}), **aug_kw,
                  **({"geofence_teams": {"own": (0,), "opp": (1,), "both": (0, 1)}[a.geofence]} if a.geofence else {}))
    models = [r[1] for r in roster if r[2] == 0]
    N = a.episodes

    def act(obs):
        if a.rule == "attack":
            return jnp.zeros(len(models), jnp.int32)
        return jnp.stack([jnp.argmax(P.commander_logits(cmd[m], obs[i])) for i, m in enumerate(models)]).astype(jnp.int32)

    @jax.jit
    def chunk(s, obs, active, steps, opt_cnt, key):
        def body(c, _):
            s, obs, active, steps, opt_cnt, key = c
            key, k2 = jax.random.split(key)
            acts = jax.vmap(act)(obs)
            alive = s["status"][:, :a.n] == 0
            opt_cnt = opt_cnt + jnp.sum(jax.nn.one_hot(acts % 3, 3) * (alive & active[:, None])[..., None], axis=(0, 1))   # B4: option part
            s2, obs2, _, _, _, term, trunc, _ = jax.vmap(env.step)(s, acts, jax.random.split(k2, N))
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

    def per_ep(s1):
        r = env._per_aircraft(s1, lambda st: (env.flags(st), st["t"]))
        return jnp.stack([x[0] for x in r]), jnp.stack([x[1] for x in r])
    fl, tcr = jax.jit(jax.vmap(per_ep))(s)
    fl, tcr = np.asarray(fl), np.asarray(tcr)                        # (episodes, N, 5), (episodes, N)
    st = np.asarray(s["status"])
    opt = np.asarray(s["opt"])
    team = np.asarray(env.team)
    mdl = np.array([r[1] for r in roster])
    crash = st == CRASH
    # primary reason: the first flag in REASONS order (diverged before boundary before overload before floor/ceiling)
    prim = np.where(fl.any(-1), fl.argmax(-1), len(REASONS))
    names = REASONS + ("unexplained",)
    out = {}
    for side, tm in (("own", 0), ("opp", 1)):
        msk = crash & (team == tm)[None, :]
        n_cr = int(msk.sum())
        by_reason = {names[k]: float((msk & (prim == k)).sum() / N) for k in range(len(names))}
        by_skill = {}
        for si, sk in enumerate(("attack", "engage", "defend")):     # option order of TASKS: cannon, track, escape
            ms = msk & (opt == si)
            by_skill[sk] = {"crashes_per_ep": float(ms.sum() / N),
                            **{names[k]: int((ms & (prim == k)).sum()) for k in range(len(names)) if (ms & (prim == k)).any()}}
        by_model = {m: float((msk & (mdl == m)[None, :]).sum() / N) for m in sorted(set(mdl))}
        tt = tcr[msk]
        out[side] = {"crashes_per_ep": n_cr / N, "by_reason_per_ep": by_reason, "by_skill": by_skill,
                     "by_airframe_per_ep": by_model,
                     "crash_time_s_quartiles": [float(x) for x in np.percentile(tt, [25, 50, 75])] if len(tt) else []}
    opp_dead = (st[:, team == 1] != 0).sum(1)
    own_dead = (st[:, team == 0] != 0).sum(1)
    n = a.n
    win = opp_dead == n
    loss = (own_dead == n) & (opp_dead < n)
    oc = np.asarray(opt_cnt)
    summ = {"episodes": N, "win": float(win.mean()), "draw": float(1 - win.mean() - loss.mean()), "loss": float(loss.mean()),
            "kills_per_ep": float(opp_dead.mean()), "own_losses_per_ep": float(own_dead.mean()),
            "own_shot_per_ep": float((st[:, team == 0] == 2).sum(1).mean()), "mean_len": float(np.asarray(steps).mean()),
            "unfinished": int(np.asarray(active).sum()),
            "option_freq": dict(zip(("attack", "engage", "defend"), (oc / max(1, oc.sum())).round(4).tolist())),
            **ammo_stats(np.asarray(s["c_shots"]), st, team, env.num_missiles, win, loss),
            "crash": out, "skill_exec": a.skill_exec, "no_ceiling": a.no_ceiling, "no_overload": a.no_overload,
            "commander": a.rule or a.jax_run or a.hh_ckpt, "n": n, "strategy": a.strategy, "horizon": a.horizon,
            "num_missiles": a.num_missiles, "wall_s": time.time() - t0}
    print(json.dumps(summ))
    if a.out:
        json.dump({"summary": summ}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
