"""HHMARL low-level 1-vs-1 training env (AircraftEnvSpec, config set paper3 = v3 rules) in JAX.

Same rules as env/env.py + env/env_spec.py + env/missions.py + env/rewards.py + env/terminations.py with
base_paper3.yaml: 100 Hz physics, 10 physics steps per decision, 1000-decision episodes, ray spawn,
WEZ 8 deg / 3.5 km / 80 % per physics step during a burst of up to 9 s, simultaneous hits, destroyed
aircraft stop firing, cannon cooldown counted in low-level steps, paper rewards (Eq. 2-10).

Aircraft 0 = B1 (learning, `agent_model`), aircraft 1 = R2 (scripted opponent, F-16).
Opponents: level 1 = L1maneuverModel, level 2 = L2maneuverModel.
All functions are pure and work on one env; batch them with jax.vmap.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from .fdm import Aircraft
from .geo import ao_ta_r, features, lla2neu, metric_reads
from . import opponents as O

ALIVE, CRASH, SHOTDOWN = 0, 1, 2
C_INACTIVE, C_LAUNCHED, C_HIT, C_MISS = 0, 1, 2, 3
KM_PER_DEG = 111.32
GROUND_CHECK_FT = 2000.0   # the opponent's ground reactions run in batches where an opponent is below this altitude


def _shift(a, b, c, d):
    scale = (d - c) / (b - a)
    return scale, c - a * scale


def controls(a, continuous, throttle_max=None):
    """BaseMission.get_action + shoot (env/missions.py) for low-level actions a (..., 5): the aileron, elevator,
    rudder and throttle commands (..., 4) and the fire flag (...,).
    v3 (multi-discrete indices): the code's ranges +-0.8, +-0.8, +-0.5, 0.3-0.9; fire when a[4] == 1.
    v4 (continuous_actions, raw Gaussian actions): clipped to [-1, 1], throttle (a + 1) / 2; fire when a[4] > 0.
    throttle_max: HHMARL's catalog clamps fcs/throttle-cmd-norm to [0, 0.9] when the env sets it (v4 throttle above
    0.9 is cut there); 0.9 reproduces that for skills trained in JSBSim (None: no cut, as the JAX v4 skills trained)."""
    if continuous:
        x = jnp.clip(a[..., :4].astype(jnp.float64), -1.0, 1.0)
        thr = 0.5 * (x[..., 3:] + 1.0)
        if throttle_max is not None:
            thr = jnp.minimum(thr, throttle_max)
        return jnp.concatenate([x[..., :3], thr], -1), a[..., 4] > 0.0
    x = a.astype(jnp.float64)
    ctrl = jnp.stack([x[..., 0] * 0.1 - 0.8, x[..., 1] * 0.16 - 0.8, x[..., 2] * 0.125 - 0.5, x[..., 3] * 0.075 + 0.3], -1)
    return ctrl, a[..., 4] == 1


class LowLevelEnv:
    def __init__(self, task, level, agent_model, jsbsim_root, horizon=1000, sim_steps=10, num_missiles=10,
                 wez_deg=8.0, wez_range=3500.0, hit_prob=0.8, map_size_km=50.0, alt_min=2500.0, alt_max=10000.0,
                 l1_fire_prob=0.4, l1_fixed_offsets=None, opp_policies=None, l1_behind_all=False, continuous=False,
                 throttle_max=None, alt_shaping=0.0, alt_band=(4000.0, 8500.0), alt_gamma=0.995):
        """opp_policies: level 3 -> [actor params of the same skill's L2 policy of this airframe] (self-play,
        SpmaneuverModel); level 4 -> [cannon, track, escape L3 F-16 actor params] (StrategyModel, one per episode,
        uniform). Opponents act greedily (argmax / Gaussian mean), as in env/models.py.
        l1_behind_all: the ray spawn's "2-14 km behind" start at level 1 for every task, as the v3 runs actually train
        (HHMARL train.py renames the task to "<task>/L1" before its track/escape level+1 check, so training_level is 1);
        False keeps it for attack only, as base_paper3.yaml assumes.
        continuous: B1's actions are v4 continuous actions (config set paper4); the opponents' kind follows their
        parameters."""
        assert task in ("cannon", "track", "escape")
        self.continuous = continuous
        self.throttle_max = throttle_max
        # safe skills (C1, 10-27): potential-based altitude shaping F = alt_gamma * Phi(s') - Phi(s) (Ng et al. 1999) on
        # B1's reward, Phi(h) = -alt_shaping * (relu(lo - h) / (lo - alt_min) + relu(h - hi) / (alt_max - hi)): 0 inside
        # alt_band = (lo, hi) m, -alt_shaping at the 2.5 / 10 km crash limits. A crashed state keeps its potential (no
        # terminal zeroing, which would pay for ending the episode below lo). 0 = off (the paper's rewards).
        self.alt_shaping = float(alt_shaping)
        self.alt_band, self.alt_gamma = (float(alt_band[0]), float(alt_band[1])), float(alt_gamma)
        self.l1_behind_all = l1_behind_all
        assert level in (1, 2, 3, 4)
        self.task, self.level, self.agent_model = task, level, agent_model
        if level >= 3:
            assert opp_policies, "levels 3 and 4 need the opponent policies"
            assert len(opp_policies) == (1 if level == 3 else 3)
        self.opp_policies = opp_policies
        opp_model = agent_model if level == 3 else "f16"    # _override_aircraft: L3 self-play flies the same airframe
        self.ac = [Aircraft(agent_model, jsbsim_root), Aircraft(opp_model, jsbsim_root)]
        self.horizon, self.sim_steps, self.num_missiles = horizon, sim_steps, num_missiles
        self.omega, self.rmax, self.hit_prob = wez_deg, wez_range, hit_prob
        self.t_max = 90 * sim_steps * 0.01        # CannonSim.t_max (s)
        self.cooldown = self.t_max * 10            # launch: |now - shot_step| > t_max * 10 (low-level steps)
        self.map_m = map_size_km * 1000.0
        self.alt_min, self.alt_max = alt_min, alt_max
        self.gru = O.load_baseline_actor()
        self.l1_fire_prob, self.l1_fixed_offsets = l1_fire_prob, l1_fixed_offsets   # parity tests only
        m = self.map_m
        self.loc = _shift(-m / 2, m / 2, -1, 1)
        self.loc_d = _shift(-m, m, -1, 1)
        self.alt = _shift(alt_min, alt_max, 0, 1)
        self.alt_d = _shift(-(alt_max - alt_min), alt_max - alt_min, -1, 1)
        self.vel = _shift(-670, 670, -1, 1)
        self.vel_d = _shift(-1340, 1340, -1, 1)
        self.asp = _shift(0, np.pi, 0, 1)
        self.obs_dim = 30

    # ------------------------------------------------------------------ reset
    def _spawn(self, key):
        ks = jax.random.split(key, 12)
        lvl1 = self.level == 1
        if lvl1 and (self.task == "cannon" or self.l1_behind_all):
            opp_lat = jax.random.uniform(ks[0], (), jnp.float64, -0.03, 0.03) + 0.07
            opp_lon = jax.random.uniform(ks[1], (), jnp.float64, -0.05, 0.05)
            behind = jax.random.uniform(ks[2], (), jnp.float64, 2.0, 14.0) / KM_PER_DEG
            lon_b = opp_lon + jax.random.uniform(ks[3], (), jnp.float64, -1.0, 1.0) / KM_PER_DEG
            lat_b = opp_lat - behind
            lons, lats = jnp.stack([lon_b, opp_lon]), jnp.stack([lat_b, opp_lat])
            psi = jnp.mod(jax.random.randint(ks[4], (2,), -15, 16), 360).astype(jnp.float64)
        else:
            # ll_spawn ray, other levels (and track / escape L1 unless l1_behind_all): +-0.13 deg, random heading
            lons = jax.random.uniform(ks[0], (2,), jnp.float64, -0.13, 0.13)
            lats = jax.random.uniform(ks[1], (2,), jnp.float64, -0.13, 0.13)
            psi = jax.random.randint(ks[4], (2,), 0, 350).astype(jnp.float64)
        if lvl1:
            h = jax.random.randint(ks[5], (2,), 25000, 26000).astype(jnp.float64)
            u = jnp.stack([jax.random.randint(ks[6], (), 700, 900), jax.random.randint(ks[7], (), 500, 700)]).astype(jnp.float64)
        else:
            h = jax.random.randint(ks[5], (2,), 22000, 28000).astype(jnp.float64)
            u = jax.random.randint(ks[6], (2,), 500, 1000).astype(jnp.float64)
        return lons, lats, h, psi, u

    def reset(self, key):
        k_sp, k_opp = jax.random.split(key)
        lons, lats, h, psi, u = self._spawn(k_sp)
        if self.level == 1:
            opp = O.l1_reset(k_opp)
        elif self.level == 2:
            opp = O.l2_reset(k_opp)
        else:   # StrategyModel.set_policy: uniform choice of one L3 skill policy for the episode
            opp = {"choice": jax.random.randint(k_opp, (), 0, len(self.opp_policies))}
        return self.reset_from(lons, lats, h, psi, u, opp)

    def reset_from(self, lons, lats, h, psi, u, opp):
        """Reset with given initial conditions (deg, deg, ft, deg, ft/s per aircraft) and opponent state."""
        fdm = [self.ac[i].initial_state(lons[i], lats[i], h[i], psi[i], u[i]) for i in range(2)]
        s = {"fdm": fdm, "status": jnp.zeros(2, jnp.int32),
             "c_status": jnp.zeros(2, jnp.int32), "c_shots": jnp.full(2, self.num_missiles, jnp.int32),
             "c_shot_step": jnp.zeros(2, jnp.int32), "c_t": jnp.zeros(2), "steps": jnp.asarray(0, jnp.int32),
             "opp": opp, "alive_last": jnp.ones(2, bool)}
        s["pot_prev"] = self._dist(s) / self.map_m
        if self.alt_shaping:
            s["alt_pot"] = self._alt_potential(s)
        return s, self.obs(s)

    def _alt_potential(self, s):
        h = metric_reads(s["fdm"][0]["P"])["h_m"]
        lo, hi = self.alt_band
        phi = -self.alt_shaping * (jnp.maximum(lo - h, 0.0) / (lo - self.alt_min) + jnp.maximum(h - hi, 0.0) / (self.alt_max - hi))
        return jnp.maximum(phi, -10.0 * self.alt_shaping)          # bounded for diverged / extreme states

    # ------------------------------------------------------------------ helpers
    def _reads(self, s):
        return [metric_reads(s["fdm"][i]["P"]) for i in range(2)]

    def _dist(self, s):
        m = self._reads(s)
        f0, f1 = features(m[0]), features(m[1])
        return jnp.linalg.norm(f1[:3] - f0[:3])

    def obs(self, s, own_i=0):
        """BaseMission.get_obs of aircraft own_i (0 = B1, 1 = R2) against the other one (30 values, float32)."""
        m = self._reads(s)
        if own_i == 1:
            m = [m[1], m[0]]
        f0, f1 = features(m[0]), features(m[1])
        own = m[0]
        oi = 1 - own_i
        ls, lo = self.loc
        as_, ao = self.alt
        vs, vo = self.vel
        o = [f0[0] * ls + lo, f0[1] * ls + lo, f0[2] * as_ + ao,
             f0[3] * vs + vo, f0[4] * vs + vo, f0[5] * vs + vo,
             own["p"], own["q"], own["r"],
             jnp.cos(own["phi"]), jnp.sin(own["phi"]), jnp.cos(own["theta"]), jnp.sin(own["theta"]),
             jnp.cos(own["psi"]), jnp.sin(own["psi"]),
             (s["c_status"][own_i] == C_LAUNCHED).astype(jnp.float64),
             jnp.round(s["c_shots"][own_i].astype(jnp.float64) / self.num_missiles, 3)]
        a_a, a_t, _, side = ao_ta_r(f0, f1)
        lds, ldo = self.loc_d
        ads, ado = self.alt_d
        vds, vdo = self.vel_d
        sp, so = self.asp
        opp = [(f1[0] - f0[0]) * lds + ldo, (f1[1] - f0[1]) * lds + ldo, (f1[2] - f0[2]) * ads + ado,
               (f1[3] - f0[3]) * vds + vdo, (f1[4] - f0[4]) * vds + vdo, (f1[5] - f0[5]) * vds + vdo,
               a_a * sp + so, a_t * sp + so, side,
               jnp.cos(m[1]["theta"]), jnp.sin(m[1]["theta"]), jnp.cos(m[1]["psi"]), jnp.sin(m[1]["psi"])]
        opp_alive = s["status"][oi] == ALIVE
        opp = [jnp.where(opp_alive, x, 0.0) for x in opp]
        out = jnp.stack(o + opp).astype(jnp.float32)
        # a diverged FDM state (the aircraft is crashed by crash_if_diverged) must not reach a network as
        # NaN / inf / ~1e38; healthy flight stays far inside +-1e6
        return jnp.clip(jnp.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)

    def _launch(self, s, i, want):
        """CannonSim.launch on aircraft i when `want` (ready, alive and requested)."""
        now = s["steps"]
        ok = want & (s["c_shots"][i] > 0) & ((s["c_shot_step"][i] == 0) |
                                             (jnp.abs(now - s["c_shot_step"][i]).astype(jnp.float64) > self.cooldown))
        s = dict(s)
        s["c_status"] = s["c_status"].at[i].set(jnp.where(ok, C_LAUNCHED, s["c_status"][i]))
        s["c_t"] = s["c_t"].at[i].set(jnp.where(ok, 0.0, s["c_t"][i]))
        s["c_shots"] = s["c_shots"].at[i].set(jnp.where(ok, s["c_shots"][i] - 1, s["c_shots"][i]))
        s["c_shot_step"] = s["c_shot_step"].at[i].set(jnp.where(ok, now, s["c_shot_step"][i]))
        return s, ok

    def _orient(self, s):
        """BaseRewardFunction.get_orientation_metrics for B1 (deg) and the distance (m)."""
        m = self._reads(s)
        f0, f1 = features(m[0]), features(m[1])
        a_a, a_t, dist, _ = ao_ta_r(f0, f1)
        return a_a, a_t, m[0]["phi"], dist

    # ------------------------------------------------------------------ step
    def step_batch(self, s, action, key):
        """vmap(step) over a batch of envs. B1 is crashed at 2500 m and never reaches the ground; the opponent is not
        terminated at low altitude and can fly into it, where JSBSim's ground reactions push it back (s2s.ground).
        Those only act within a few feet of the ground, so they run only in batches where some opponent is below
        GROUND_CHECK_FT (one decision moves it at most ~150 ft): everywhere else the cheaper step is exact."""
        near = jnp.any(s["fdm"][1]["P"]["position/h-sl-ft"] < GROUND_CHECK_FT)
        return jax.lax.cond(near, jax.vmap(functools.partial(self.step, ground=True)),
                            jax.vmap(functools.partial(self.step, ground=False)), s, action, key)

    def step(self, s, action, key, ground=True):
        """One decision (0.1 s). action (5,): v3 int indices aileron 0..16, elevator 0..10, rudder 0..8,
        throttle 0..8, shoot 0/1; v4 (continuous) raw floats. Returns (state, obs, reward, terminated, truncated,
        info); no auto-reset."""
        k_fire, k_l1, k_hits = jax.random.split(key, 3)
        s = dict(s)
        s["steps"] = s["steps"] + 1
        timed_out = s["steps"] >= self.horizon
        alive = s["status"] == ALIVE
        # ---- B1 action (BaseMission.get_action + TrackTask._cannon)
        ctrl0, shoot0 = controls(action, self.continuous, getattr(self, "throttle_max", None))
        want0 = alive[0] & shoot0 & (s["c_status"][0] == C_INACTIVE)
        s, fired0 = self._launch(s, 0, want0)
        # ---- R2 action (scripted)
        m = self._reads(s)
        if self.level == 1:
            want1 = alive[1] & (s["c_status"][1] == C_INACTIVE) & O.l1_wants_fire(s["opp"], k_fire, self.l1_fire_prob)
            s, _ = self._launch(s, 1, want1)
            ctrl1, opp_new = O.l1_action(s["opp"], m[1], self.gru, k_l1, self.l1_fixed_offsets)
        elif self.level == 2:
            f0, f1 = features(m[0]), features(m[1])
            want1 = alive[1] & (s["c_status"][1] == C_INACTIVE) & O.l2_wants_fire(f1, f0, self.omega, self.rmax)
            s, _ = self._launch(s, 1, want1)
            ctrl1, opp_new = O.l2_action(s["opp"], m[1], f1, f0, m[0]["u"], self.gru)
        else:
            # SpmaneuverModel / StrategyModel: greedy action of a low-level policy on R2's own observation
            from . import policy as Pol
            o1 = self.obs(s, own_i=1)
            acts = [Pol.sample_actions(p, o1, k_l1, deterministic=True)[0] for p in self.opp_policies]
            a1 = acts[0] if len(acts) == 1 else jnp.stack(acts)[s["opp"]["choice"]]
            ctrl1, shoot1 = controls(a1, Pol.is_continuous(self.opp_policies[0]), getattr(self, "throttle_max", None))
            want1 = alive[1] & shoot1 & (s["c_status"][1] == C_INACTIVE)
            s, _ = self._launch(s, 1, want1)
            opp_new = s["opp"]
        s["opp"] = jax.tree_util.tree_map(lambda n, o: jnp.where(alive[1], n, o), opp_new, s["opp"])
        fdm = [self.ac[0].set_controls(s["fdm"][0], *[ctrl0[k] for k in range(4)]),
               self.ac[1].set_controls(s["fdm"][1], *[ctrl1[k] for k in range(4)])]
        fdm = [jax.tree_util.tree_map(lambda n, o: jnp.where(alive[i], n, o), fdm[i], s["fdm"][i]) for i in range(2)]

        # ---- physics: run_physics with simultaneous hits, destroyed aircraft stop firing
        def phys(carry, k):
            fdm, status, c_status, c_t = carry
            alive = status == ALIVE
            new = [self.ac[0].step(fdm[0], ground=False), self.ac[1].step(fdm[1], ground=ground)]
            fdm = [jax.tree_util.tree_map(lambda n, o: jnp.where(alive[i], n, o), new[i], fdm[i]) for i in range(2)]
            m = [metric_reads(fdm[i]["P"]) for i in range(2)]
            f = [features(m[0]), features(m[1])]
            hits = []
            for i in range(2):
                j = 1 - i
                firing = c_status[i] == C_LAUNCHED
                stop = firing & ~alive[i]
                t_new = c_t[i] + 0.01
                ata, _, dist, _ = ao_ta_r(f[i], f[j])
                timeout = t_new > self.t_max
                in_wez = (jnp.abs(jnp.degrees(ata)) < self.omega) & (dist < self.rmax)
                hit = firing & ~stop & ~timeout & in_wez & alive[j] & jax.random.bernoulli(jax.random.fold_in(k, i), self.hit_prob)
                new_cs = jnp.where(stop | (firing & timeout), C_MISS, jnp.where(hit, C_HIT, c_status[i]))
                c_status = c_status.at[i].set(new_cs)
                c_t = c_t.at[i].set(jnp.where(firing & ~stop, t_new, c_t[i]))
                hits.append(hit)
            status = jnp.where(jnp.stack([hits[1], hits[0]]), SHOTDOWN, status)
            return (fdm, status, c_status, c_t), None

        keys = jax.random.split(k_hits, self.sim_steps)
        (fdm, status, c_status, c_t), _ = jax.lax.scan(phys, (fdm, s["status"], s["c_status"], s["c_t"]), keys)
        s["fdm"], s["status"], s["c_status"], s["c_t"] = fdm, status, c_status, c_t
        # ---- crash_if_diverged
        for i in range(2):
            P = s["fdm"][i]["P"]
            vals = jnp.stack([P["position/h-sl-ft"] * 0.3048, P["velocities/p-rad_sec"],
                              P["velocities/q-rad_sec"], P["velocities/r-rad_sec"]])
            extreme = self._extreme(P)
            bad = (s["status"][i] == ALIVE) & (extreme | ~jnp.all(jnp.isfinite(vals)))
            s["status"] = s["status"].at[i].set(jnp.where(bad, CRASH, s["status"][i]))
        # ---- obs, terminations (B1 only)
        obs = self.obs(s)
        s = self._terminate(s)
        term0 = s["status"][0] != ALIVE
        # ---- rewards (B1), then mission.step: revert finished cannons
        reward, s = self._reward(s, fired0)
        done_c = (s["c_status"] == C_HIT) | (s["c_status"] == C_MISS)
        s["c_status"] = jnp.where(done_c, C_INACTIVE, s["c_status"])
        # ---- info and episode end
        prev = s["alive_last"]
        info = {"opp_killed": prev[1] & (s["status"][1] == SHOTDOWN),
                "opp_crashed": prev[1] & (s["status"][1] == CRASH),
                "agent_killed": prev[0] & (s["status"][0] == SHOTDOWN),
                "agent_crashed": prev[0] & (s["status"][0] == CRASH)}
        s["alive_last"] = s["status"] == ALIVE
        eliminated = (s["status"][0] != ALIVE) | (s["status"][1] != ALIVE)
        terminated = term0 | eliminated
        return s, obs, reward, terminated, timed_out, info

    def _extreme(self, P):
        """detect_extreme_state: |eci velocity| >= 1e10 fps, |pqr| >= 1000 rad/s or altitude >= 1e10 ft."""
        pqr = jnp.stack([P["velocities/p-rad_sec"], P["velocities/q-rad_sec"], P["velocities/r-rad_sec"]])
        return ((P["velocities/eci-velocity-mag-fps"] >= 1e10) | (jnp.linalg.norm(pqr) >= 1000.0)
                | (P["position/h-sl-ft"] >= 1e10))

    def _terminate(self, s):
        """ExtremeState, Overload, LowAltitude for B1 (each crashes the aircraft), DeadAgent."""
        P = s["fdm"][0]["P"]
        m = metric_reads(P)
        f0 = features(m)
        out = self._extreme(P) | (jnp.linalg.norm(f0[:2]) > (self.map_m / 2))
        t = s["fdm"][0]["t"]
        over = (t > 10.0) & ((jnp.abs(P["accelerations/n-pilot-x-norm"]) > 9.0) |
                             (jnp.abs(P["accelerations/n-pilot-y-norm"]) > 9.0) |
                             (jnp.abs(P["accelerations/n-pilot-z-norm"] + 1.0) > 9.0))
        low = (m["h_m"] <= self.alt_min) | (m["h_m"] > self.alt_max)
        crash = (s["status"][0] == ALIVE) & (out | over | low)
        s = dict(s)
        s["status"] = s["status"].at[0].set(jnp.where(crash, CRASH, s["status"][0]))
        return s

    def _reward(self, s, fired):
        a_a, a_t, roll, dist = self._orient(s)
        event = jnp.where(fired, -0.1, 0.0)                                 # ShootPenaltyReward
        event = event + jnp.where(s["status"][0] != ALIVE, -5.0, 0.0)       # EventDrivenReward
        r = 0.0
        aa, at, rd = jnp.degrees(a_a), jnp.degrees(a_t), jnp.degrees(roll)
        b_a = jnp.exp(-((aa / 10.0) ** 2))
        b_r = jnp.exp(-((rd / 25.0) ** 2))
        dkm = dist / 1000.0
        b_d = jnp.where(dkm <= 3.5, 1.0, jnp.exp(-(((dkm - 3.5) / 10.0) ** 2)))
        s = dict(s)
        if self.task == "cannon":
            kill = s["c_status"][0] == C_HIT                               # ShootReward g_{1,10}(cos w_t)
            r = r + jnp.where(kill, 4.5 * jnp.cos(a_t) + 5.5, 0.0)
            r = r + 0.05 * jnp.sqrt(b_a * b_r * b_d)                        # 0.05 r_o (Eq. 8)
        elif self.task == "track":
            b_t = jnp.exp(-((at / 10.0) ** 4))
            r = r + 0.05 * jnp.sqrt(b_a * b_t * b_r * b_d)                  # 0.05 r_p (Eq. 5)
        else:
            phi = dist / self.map_m                                          # r_d potential (Eq. 9)
            phi = jnp.where(jnp.isfinite(phi), phi, s["pot_prev"])
            r = r + (phi - s["pot_prev"])
            s["pot_prev"] = phi
        if self.alt_shaping:
            phi = self._alt_potential(s)
            phi = jnp.where(jnp.isfinite(phi), phi, s["alt_pot"])
            r = r + (self.alt_gamma * phi - s["alt_pot"])
            s["alt_pot"] = phi
        # geometry of a diverged (NaN / inf) state gives no shaping reward; the crash penalty above still applies
        r = event + jnp.where(jnp.isfinite(r), r, 0.0)
        return jnp.round(r, 5), s
