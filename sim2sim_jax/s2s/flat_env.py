"""HHMARL flat FC baseline env (AircraftEnvFlatSpec with flat_spec.yaml, config set paper3) in JAX.

The 3-vs-3 battle of the commander env (s2s.hier_env: same roster, spawn, physics, cannon and checks), but one env
step is one low-level step: the learning aircraft (B1 f16, B2 A4, B3 f16) output low-level controls directly
(FlatTask), the scripted opponents re-draw a skill from the 40/40/20 mixed strategy every 15 steps and fly it greedily.
A step follows AircraftEnvFlat.step: opponents' option draw, actions of all aircraft, cannon launches and 10 physics
frames, crash_if_diverged, kill reward g_{1,5}(cos w_t) for the learning aircraft still alive, finished cannons
reset, terminations (learning aircraft and opponents), -5 once for every learning aircraft lost in the step.
Observation (FlatTask, 82): own 17 + nearest alive opponent 13 (BaseMission.get_obs), then the next two nearest alive
opponents and the two nearest alive friends, 13 each (zero padded); zeros once destroyed. The time limit (1500 steps)
is a truncation. Cannon clock: low-level steps (cannon_ll_clock), cooldown 90 steps.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .geo import ao_ta_r
from .hier_env import ALIVE, C_HIT, C_INACTIVE, C_MISS, CRASH, ROSTER, SHOTDOWN, HierEnv, _finite_obs

FLAT_SEGMENTS = (17,) + (13,) * 5


class FlatEnv(HierEnv):
    def __init__(self, jsbsim_root, skills, roster=ROSTER, horizon=1500, opp_period=15, flat_opps=3, flat_friends=2,
                 **kw):
        """skills: {model: {task: actor params}}, the L4 policies flown by the opponents."""
        super().__init__(jsbsim_root, skills, roster=roster, k=1, horizon=horizon, **kw)
        # v4 skills (continuous): the flat FC acts in the same Box as the v4 skills (FC-SPO v4, audit 10-22); v3 skills:
        # multi-discrete flat actions, as before
        self.opp_period = opp_period
        self.flat_opps, self.flat_friends = flat_opps, flat_friends
        self.obs_dim = 17 + 13 * (flat_opps + flat_friends)

    # ------------------------------------------------------------------ observations
    def obs(self, s):
        """FlatTask.get_obs of the learning aircraft (zeros once destroyed): (n_agents, 82)."""
        m = self.reads(s)
        f = self.feats(m)
        base = self.ll_obs(s, m, f)                       # own 17 + nearest alive opponent 13
        alive = s["status"] == ALIVE
        team = jnp.asarray(self.team)
        d = jnp.linalg.norm(f[None, :, :3] - f[:, None, :3], axis=-1)
        lds, ldo = self.loc_d
        ads, ado = self.alt_d
        vds, vdo = self.vel_d
        sp, so = self.asp

        def rel(i, j):
            fi, fj = f[i], f[j]
            a_a, a_t, _, side = ao_ta_r(fi, fj)
            return jnp.stack([(fj[0] - fi[0]) * lds + ldo, (fj[1] - fi[1]) * lds + ldo, (fj[2] - fi[2]) * ads + ado,
                              (fj[3] - fi[3]) * vds + vdo, (fj[4] - fi[4]) * vds + vdo, (fj[5] - fi[5]) * vds + vdo,
                              a_a * sp + so, a_t * sp + so, side, jnp.cos(m["theta"][j]), jnp.sin(m["theta"][j]),
                              jnp.cos(m["psi"][j]), jnp.sin(m["psi"][j])]).astype(jnp.float32)

        def nearest(i, mask, n):
            """indices of the n nearest aircraft among mask (distance-sorted, stable), with validity flags."""
            dd = jnp.where(mask, d[i], jnp.inf)
            order = jnp.argsort(dd, stable=True)
            return order[:n], jnp.isfinite(dd[order[:n]])

        out = []
        for i in self.learn:
            oi, ov = nearest(i, (team != team[i]) & alive, self.flat_opps)
            fi_, fv = nearest(i, (team == team[i]) & alive & (jnp.arange(self.N) != i), self.flat_friends)
            blocks = [base[i]]
            for k in range(1, self.flat_opps):
                blocks.append(jnp.where(ov[k], rel(i, oi[k]), 0.0))
            for k in range(self.flat_friends):
                blocks.append(jnp.where(fv[k], rel(i, fi_[k]), 0.0))
            out.append(jnp.where(alive[i], jnp.concatenate(blocks), 0.0))
        return _finite_obs(jnp.stack(out).astype(jnp.float32))

    # ------------------------------------------------------------------ step
    def step(self, s, action, key, opp_opt=None):
        """action: (n_agents, 5) low-level actions of the learning aircraft. Returns
        (state, obs, state_vec, rewards (n_agents,), agent_done (n_agents,), terminated, truncated, info).
        opp_opt: (N,) skill indices that replace the opponents' random draws (parity tests only)."""
        k_opp, k_fly = jax.random.split(key)
        s = dict(s)
        s["steps"] = s["steps"] + 1
        s["ll_steps"] = s["ll_steps"] + 1                  # cannon clock
        timed_out = s["steps"] >= self.horizon
        team = jnp.asarray(self.team)
        learn = jnp.asarray(self.learn)
        alive0 = s["status"] == ALIVE
        # 1. alive opponents re-draw their option every opp_period steps
        draw = jax.random.categorical(k_opp, self.opp_logits, shape=(self.N,)) if opp_opt is None else opp_opt
        redraw = ((s["steps"] - 1) % self.opp_period == 0) & alive0 & (team == 1)
        s["opt"] = jnp.where(redraw, jnp.asarray(draw, jnp.int32), s["opt"])
        # 2. actions: flat policy for the learning aircraft, current skill for the opponents; fly
        m = self.reads(s)
        acts = self._skill_actions(s, self.ll_obs(s, m, self.feats(m)))
        acts = acts.at[learn].set(jnp.asarray(action, acts.dtype))     # v3: int branches, v4: raw Box actions
        s = self._fly(s, acts, alive0, k_fly)
        diverged, term = self._checks(s)
        alive = s["status"] == ALIVE
        s["status"] = jnp.where(alive & diverged, CRASH, s["status"])
        alive = s["status"] == ALIVE
        # 3. rewards of the learning aircraft alive now (before the terminations): kill reward against the hit target
        mr = self.reads(s)
        ff = self.feats(mr)
        r = []
        for i in self.learn:
            tj = jnp.clip(s["c_target"][i], 0, self.N - 1)
            _, a_t, _, _ = ao_ta_r(ff[i], ff[tj])
            g = jnp.where(jnp.isfinite(a_t), jnp.round(2.0 * jnp.cos(a_t) + 3.0, 5), 3.0)   # diverged target: mid value
            r.append(jnp.where(alive[i] & (s["c_status"][i] == C_HIT), g, 0.0))
        rew = jnp.stack(r)
        # 4. mission.step of the aircraft alive: finished cannons become inactive
        done_c = alive & ((s["c_status"] == C_HIT) | (s["c_status"] == C_MISS))
        s["c_status"] = jnp.where(done_c, C_INACTIVE, s["c_status"])
        # 5. terminations (learning aircraft and opponents), death penalty once per lost learning aircraft
        s["status"] = jnp.where(alive & term, CRASH, s["status"])
        alive = s["status"] == ALIVE
        rew = rew + jnp.where(alive0[learn] & ~alive[learn], -5.0, 0.0)
        agent_done = ~alive[learn]
        ended = jnp.all(agent_done) | jnp.all(~alive[jnp.asarray(self.opps)])
        truncated = timed_out & ~ended
        prev = s["alive_last"]
        info = {"opp_killed": jnp.any(prev & (s["status"] == SHOTDOWN) & (team == 1)),
                "agent_killed": jnp.any(prev & (s["status"] == SHOTDOWN) & (team == 0)),
                "opp_dead": jnp.sum(~alive & (team == 1)), "own_dead": jnp.sum(~alive & (team == 0))}
        s["alive_last"] = alive
        return s, self.obs(s), self.state_vec(s), rew, agent_done, ended, truncated, info
