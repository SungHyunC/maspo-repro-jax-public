"""HHMARL commander env (AircraftEnvHierSpec with hier_spec.yaml, config set paper3) in JAX.

3-vs-3 heterogeneous teams (B1 f16, B2 A4, B3 f16 learning; R4 f16, R5 A4, R6 f16 scripted HierModel with the
40/40/20 mixed strategy). One commander step assigns a skill (0 attack, 1 engage, 2 defend) to every aircraft and
runs up to k = 15 low-level steps: all aircraft choose (greedy skill policy on their own 30-dim observation),
then all move together (10 physics steps, simultaneous hits, destroyed aircraft stop firing), divergence /
termination checks after every low-level step (learning aircraft and opponents), the option ends early when an
aircraft is destroyed. Reward (Eq. 11): kill reward g_{1,5}(cos w_t) against the destroyed aircraft, -5 once when
a learning aircraft is lost. Commander observation: own 12 + two closest opponents x 10 + nearest friend x 10.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from .env import controls
from .fdm import Aircraft
from .geo import ao_ta_r, features, metric_reads
from . import policy as Pol

ALIVE, CRASH, SHOTDOWN = 0, 1, 2
# B3 (11-09) flight-level geofence turn law per airframe, tuned on the FDM (180 deg turns from level flight at 3.5-9 km,
# 500-1000 ft/s): bank limit (deg), extra pull per load factor c1, vertical-speed feedback kv (per m/s), calibrated
# airspeed held by the throttle (m/s). F-16 turns 180 deg in 26-38 s, A-4 in 22-30 s (slowest at 9 km).
FENCE_LAW = {"f16": (70.0, 0.6, 0.004, 190.0), "A4": (80.0, 0.3, 0.004, 190.0)}
C_INACTIVE, C_LAUNCHED, C_HIT, C_MISS = 0, 1, 2, 3
ROSTER = (("B1", "f16", 0), ("B2", "A4", 0), ("B3", "f16", 0), ("R4", "f16", 1), ("R5", "A4", 1), ("R6", "f16", 1))
TASKS = ("cannon", "track", "escape")


def _finite_obs(x):
    """A diverged FDM state (crashed by crash_if_diverged) must not reach a network as NaN / inf / ~1e38;
    healthy flight stays far inside +-1e6."""
    return jnp.clip(jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)


def battle_roster(n, models=("f16", "A4", "f16")):
    """evaluate.py _write_battle_config: n per team, airframes cycled from the training roster."""
    blue = [(f"B{i + 1}", models[i % len(models)], 0) for i in range(n)]
    red = [(f"R{n + i + 1}", models[i % len(models)], 1) for i in range(n)]
    return tuple(blue + red)


def _shift(a, b, c, d):
    scale = (d - c) / (b - a)
    return scale, c - a * scale


class HierEnv:
    def __init__(self, jsbsim_root, skills, roster=ROSTER, k=15, horizon=100, map_size_km=80.0, sim_steps=10,
                 num_missiles=10, wez_deg=8.0, wez_range=3500.0, hit_prob=0.8, alt_min=2500.0, alt_max=10000.0,
                 opp_weights=(0.4, 0.4, 0.2), spawn_half=None, spawn_gap=0.25, obs_opps=2, obs_friends=1,
                 training_level=1, skill_sampling=False, win_reward=0.0, draw_penalty=0.0, throttle_max=None,
                 opp_mix_alpha=None, opp_mix_max_attack=None, skill_rel_map_km=None, ammo_choices=None,
                 shield_teams=None, shield_t=6.0, shield_margin=300.0, gate_attack_km=None, rule_teams=None,
                 rule_att_km=5.0, rule_def_km=3.0, opp_skills=None, threat_defend=False, fence_km=None, obs_aug=False,
                 opp_pool=None, opp_mix_exclude=None, rule_att_range=None, rule_def_range=None, rule_exclude=None,
                 league=None, geofence_teams=None, geofence_look=20.0, geofence_on_km=37.0, geofence_off_km=33.0,
                 target_select=False):
        """skills: {model: {task: actor params}} (the L4 policies of every airframe in the roster).
        training_level 1 = the env's level-1 spawn (+-0.06 deg, 25-26 kft, B 700-900 / R 500-700 ft/s), used by the
        parity and statistics tests; 2 = the spawn of HHMARL commander training (train.py passes level + 1) and of
        evaluate.py (+-0.13 deg, 22-28 kft, 500-1000 ft/s)."""
        self.training_level = training_level
        # v4 option B (10-15): the skills act with their trained (sampled) Gaussian instead of its mean; the greedy mean of
        # the wide, env-clipped v4 Gaussians flies more extreme than the trained behaviour (crashes at the altitude limits)
        self.skill_sampling = bool(skill_sampling)
        # win-rate experiments (10-15): team reward +win_reward when the last opponent goes down, -win_reward when the
        # last learning aircraft does (0 = off: kill / loss rewards only)
        self.win_reward = float(win_reward)
        self.draw_penalty = float(draw_penalty)    # -draw_penalty to the surviving learning aircraft at the time limit
        self.throttle_max = throttle_max          # 0.9: HHMARL's throttle cut (skills trained in JSBSim), see env.controls
        # opponent-strategy randomization (10-18): with opp_mix_alpha, every episode draws the opponents' attack / engage /
        # defend mix from Dirichlet(alpha) (hidden from the commander) instead of the fixed opp_weights; with
        # opp_mix_max_attack, mixes with an attack share above it are never drawn (to hold out e.g. Table I's 0.7)
        self.opp_mix_alpha = None if opp_mix_alpha is None else tuple(float(a) for a in opp_mix_alpha)
        self.opp_mix_max_attack = None if opp_mix_max_attack is None else float(opp_mix_max_attack)
        # rule-robust commanders (C2, 10-27): every episode draws its cannon-burst limit (one for all aircraft) uniformly
        # from ammo_choices instead of num_missiles; the skills' ammunition observation is the share left of that
        # episode's limit (HHMARL: of num_missiles). The commander's observation has no ammunition (HierTask).
        self.ammo_choices = None if ammo_choices is None else tuple(int(x) for x in ammo_choices)
        # crash and leader experiments (10-31), all off by default (the default graph is unchanged):
        # shield_teams: an Auto-GCAS-like safety shield on the aircraft of these teams (0 = learning, 1 = opponents):
        #   when the altitude predicted shield_t seconds ahead leaves [alt_min + margin, alt_max - margin], the shield
        #   takes the controls (wings level, then pull up / push over) until the aircraft is climbing / descending back
        #   inside the band; the skills keep running and take over again afterwards.
        # gate_attack_km: the learning commander's attack option becomes engage while the nearest enemy is farther.
        # rule_teams: these teams pick their options by a rule instead of the commander / the random mix: defend when
        #   an enemy within rule_def_km points at the aircraft from behind, attack when the nearest enemy is within
        #   rule_att_km, engage otherwise.
        # opp_skills: a second skill library flown by the opponents (e.g. the safe skills on one side only).
        # threat_defend (hybrid leader, 11-01): a learning aircraft defends whenever the rule's threat condition holds
        #   (an enemy within rule_def_km points at it from behind), whatever its commander chose.
        # fence_km (geofence leader rule, 11-01): beyond this distance from the map centre a learning aircraft engages
        #   instead of defending (the escape skill runs away from the enemy and leaves the map, the main self-crash cause
        #   left under the shield); applied after the other rules.
        self.threat_defend = bool(threat_defend)
        self.fence_m = None if fence_km is None else float(fence_km) * 1000.0
        # research extensions (11-09), all off by default (the default graph is unchanged):
        # obs_aug (B2): the commander observation gets a fifth token, the situation (see _situation): alive shares of
        #   both teams, cannon bursts left (own, team), predicted altitude within the band, margin to the map edge.
        # opp_pool (B1): weights of three opponent kinds, one drawn per episode: 0 the scripted mix (Dirichlet with
        #   opp_mix_alpha, else opp_weights), 1 the rule commander with per-episode ranges drawn from rule_att_range /
        #   rule_def_range (km), 2 a learned commander drawn from league (greedy, paper observation).
        # opp_mix_exclude (a, e, d, r): scripted mixes within L1 distance r of (a, e, d) are never drawn (Table I's
        #   70 / 20 / 10 held out); rule_exclude (att, def, da, dd): rule ranges with |att - a| < da and |def - d| < dd
        #   are never drawn (the evaluation's rule opponent held out).
        # league: list of commanders {model: actor params} (the paper's four-token observation).
        # geofence_teams (B3): a flight-level geofence on the aircraft of these teams: when the position predicted
        #   geofence_look s ahead along the horizontal velocity is beyond geofence_on_km from the map centre, a turn law
        #   (FENCE_LAW, per airframe) banks toward the centre, holds the load factor and the airspeed, and gives control
        #   back after at least 2 s once the predicted position is within geofence_off_km; the shield acts on top of it.
        self.geofence_mask = None if geofence_teams is None else np.isin(np.array([r[2] for r in roster]),
                                                                         tuple(geofence_teams))
        self.geofence_look = float(geofence_look)
        self.geofence_on, self.geofence_off = float(geofence_on_km) * 1000.0, float(geofence_off_km) * 1000.0
        self.obs_aug = bool(obs_aug)
        # target_select (B4): the learning commander's action is option + 3 x target rank (0 nearest, 1 second-nearest
        #   alive enemy, the two opponent tokens of its observation); the target is fixed at the commander step and the
        #   skills observe it instead of the nearest enemy until it is lost (then the nearest again). Opponents unchanged.
        self.target_select = bool(target_select)
        self.n_actions = 6 if self.target_select else 3
        self.opp_pool = None if opp_pool is None else tuple(float(x) for x in opp_pool)
        self.opp_mix_exclude = None if opp_mix_exclude is None else tuple(float(x) for x in opp_mix_exclude)
        self.rule_att_range = None if rule_att_range is None else tuple(float(x) * 1000.0 for x in rule_att_range)
        self.rule_def_range = None if rule_def_range is None else tuple(float(x) * 1000.0 for x in rule_def_range)
        self.rule_exclude = None if rule_exclude is None else tuple(float(x) * 1000.0 for x in rule_exclude)
        self.league = None
        if self.opp_pool is not None:
            assert len(self.opp_pool) == 3 and self.rule_att_range and self.rule_def_range
            assert (self.opp_pool[2] > 0) == bool(league), "league opponents need a league (and vice versa)"
        if league:
            ms = sorted({r[1] for r in roster if r[2] == 1})
            assert all(Pol.cmd_segments(c[mm]) == Pol.CMD_SEGMENTS for c in league for mm in ms)
            self.league = {mm: jax.tree_util.tree_map(lambda *x: jnp.stack(x), *[c[mm] for c in league]) for mm in ms}
            self.league_n = len(league)
        self.shield_t, self.shield_margin = float(shield_t), float(shield_margin)
        self.gate_m = None if gate_attack_km is None else float(gate_attack_km) * 1000.0
        self.rule_att, self.rule_def = float(rule_att_km) * 1000.0, float(rule_def_km) * 1000.0
        if spawn_half is None:
            spawn_half = 0.06 if training_level == 1 else 0.13
        self.roster = roster
        self.N = len(roster)
        self.team = np.array([r[2] for r in roster])
        self.models = sorted({r[1] for r in roster})
        self.groups = {m: [i for i, r in enumerate(roster) if r[1] == m] for m in self.models}
        self.ac = {m: Aircraft(m, jsbsim_root) for m in self.models}
        self.skills = {m: jax.tree_util.tree_map(lambda *x: jnp.stack(x), *[skills[m][t] for t in TASKS])
                       for m in self.models}
        kinds = {Pol.is_continuous(skills[m][t]) for m in self.models for t in TASKS}
        assert len(kinds) == 1, "the skill library mixes v3 (multi-discrete) and v4 (continuous) policies"
        self.continuous = kinds.pop()          # v4 skills (config set paper4): continuous actions
        self.shield_mask = None if shield_teams is None else np.isin(self.team, tuple(shield_teams))
        self.rule_mask = None if rule_teams is None else np.isin(self.team, tuple(rule_teams))
        assert self.shield_mask is None or self.continuous, "the shield's recovery law is written for v4 skills"
        self.skills_opp = None
        if opp_skills is not None:
            assert {Pol.is_continuous(opp_skills[m][t]) for m in self.models for t in TASKS} == {self.continuous}
            self.skills_opp = {m: jax.tree_util.tree_map(lambda *x: jnp.stack(x), *[opp_skills[m][t] for t in TASKS])
                               for m in self.models}
        self.learn = np.where(self.team == 0)[0]
        self.opps = np.where(self.team == 1)[0]
        self.k, self.horizon, self.sim_steps, self.num_missiles = k, horizon, sim_steps, num_missiles
        self.omega, self.rmax, self.hit_prob = wez_deg, wez_range, hit_prob
        self.t_max = 90 * sim_steps * 0.01
        self.cooldown = self.t_max * 10
        self.map_m = map_size_km * 1000.0
        self.alt_min, self.alt_max = alt_min, alt_max
        self.opp_logits = jnp.log(jnp.asarray(opp_weights))
        self.half, self.gap = spawn_half, spawn_gap * spawn_half
        self.obs_opps, self.obs_friends = obs_opps, obs_friends
        m = self.map_m
        self.loc = _shift(-m / 2, m / 2, -1, 1)
        self.loc_d = _shift(-m, m, -1, 1)
        # audit 10-22 (N1): the skills learned on the skill env's 50 km map, but BaseMission.get_obs normalizes the
        # relative position by this env's map (80 km), so an enemy looks 0.625x as far (5.6 km reads like 3.5 km).
        # skill_rel_map_km (e.g. 50) rescales only the relative position in the skills' observation; the own position
        # keeps this map (its +-1 is this env's boundary). None = HHMARL's behaviour.
        rm = m if skill_rel_map_km is None else float(skill_rel_map_km) * 1000.0
        self.loc_d_ll = _shift(-rm, rm, -1, 1)
        self.alt = _shift(alt_min, alt_max, 0, 1)
        self.alt_d = _shift(-(alt_max - alt_min), alt_max - alt_min, -1, 1)
        self.vel = _shift(-670, 670, -1, 1)
        self.vel_d = _shift(-1340, 1340, -1, 1)
        self.asp = _shift(0, np.pi, 0, 1)
        self.obs_dim = 12 + 10 * obs_opps + 10 * obs_friends + (Pol.AUG_DIM if self.obs_aug else 0)
        self.n_agents = len(self.learn)

    # ------------------------------------------------------------------ aircraft groups
    def _per_aircraft(self, s, fn):
        """Apply fn to every group's batched FDM state; return a list in roster order."""
        out = [None] * self.N
        for m in self.models:
            res = jax.vmap(fn)(s["fdm"][m])
            for gi, i in enumerate(self.groups[m]):
                out[i] = jax.tree_util.tree_map(lambda x: x[gi], res)
        return out

    def reads(self, s):
        r = self._per_aircraft(s, lambda st: metric_reads(st["P"]))
        return {k: jnp.stack([r[i][k] for i in range(self.N)]) for k in r[0]}

    def feats(self, m):
        return jax.vmap(features)(m)            # (N, 6)

    # ------------------------------------------------------------------ reset
    def reset(self, key):
        ks = jax.random.split(key, 8)
        side = jnp.where(jax.random.bernoulli(ks[0]), 1.0, -1.0)              # side of team B, R gets -side
        sides = jnp.where(jnp.asarray(self.team) == 0, side, -side)
        lon = sides * jax.random.uniform(ks[1], (self.N,), jnp.float64, self.gap, self.half)
        lat = jax.random.uniform(ks[2], (self.N,), jnp.float64, -self.half, self.half)
        psi = jax.random.randint(ks[3], (self.N,), 0, 350).astype(jnp.float64)
        if self.training_level == 1:
            h = jax.random.randint(ks[4], (self.N,), 25000, 26000).astype(jnp.float64)
            uB = jax.random.randint(ks[5], (self.N,), 700, 900)
            uR = jax.random.randint(ks[6], (self.N,), 500, 700)
            u = jnp.where(jnp.asarray(self.team) == 0, uB, uR).astype(jnp.float64)
        else:
            h = jax.random.randint(ks[4], (self.N,), 22000, 28000).astype(jnp.float64)
            u = jax.random.randint(ks[5], (self.N,), 500, 1000).astype(jnp.float64)
        s, obs, sv = self.reset_from(lon, lat, h, psi, u)
        if self.opp_mix_alpha is not None:
            s = dict(s)
            s["opp_logits"] = self._draw_opp_logits(ks[7])
        if self.ammo_choices is not None:                # own stream: the default draws above stay unchanged
            s = dict(s)
            k_ammo = jax.random.fold_in(key, 0xA770)
            s["ammo_limit"] = jnp.asarray(self.ammo_choices, jnp.int32)[
                jax.random.randint(k_ammo, (), 0, len(self.ammo_choices))]
            s["c_shots"] = jnp.full(self.N, s["ammo_limit"], jnp.int32)
        if self.opp_pool is not None:                                # own streams: the draws above stay unchanged
            s = dict(s)
            kk, ka, kd, kl, kr = jax.random.split(jax.random.fold_in(key, 0x9001), 5)
            s["opp_kind"] = jax.random.categorical(kk, jnp.log(jnp.maximum(jnp.asarray(self.opp_pool), 1e-12)))
            s["rule_att"], s["rule_def"] = self._draw_rule_ranges(ka, kd)
            s["league_idx"] = (jax.random.randint(kl, (), 0, self.league_n) if self.league is not None
                               else jnp.asarray(0, jnp.int32))
        return s, obs, sv

    def _draw_rule_ranges(self, ka, kd):
        """per-episode attack / defend ranges (m) of a rule opponent, uniform in the ranges, redrawn (16 candidates)
        while inside the held-out box rule_exclude"""
        a = jax.random.uniform(ka, (16,), jnp.float64, *self.rule_att_range)
        d = jax.random.uniform(kd, (16,), jnp.float64, *self.rule_def_range)
        if self.rule_exclude is None:
            return a[0], d[0]
        a0, d0, da, dd = self.rule_exclude
        j = jnp.argmax(~((jnp.abs(a - a0) < da) & (jnp.abs(d - d0) < dd)))
        return a[j], d[j]

    def _draw_opp_logits(self, key):
        """log of an opponent mix drawn from Dirichlet(opp_mix_alpha), redrawn (16 candidates) while its attack share
        exceeds opp_mix_max_attack"""
        alpha = jnp.asarray(self.opp_mix_alpha, jnp.float32)
        w = jax.random.dirichlet(key, alpha, shape=(16,))
        if self.opp_mix_max_attack is not None or self.opp_mix_exclude is not None:
            ok = None
            if self.opp_mix_max_attack is not None:
                ok = w[:, 0] <= self.opp_mix_max_attack
            if self.opp_mix_exclude is not None:
                c, r = jnp.asarray(self.opp_mix_exclude[:3], jnp.float32), self.opp_mix_exclude[3]
                far = jnp.sum(jnp.abs(w - c), 1) >= r
                ok = far if ok is None else ok & far
            w = w[jnp.argmax(ok)]               # first candidate within the bound (all-invalid: p < 1e-9)
        else:
            w = w[0]
        return jnp.log(jnp.maximum(w, 1e-6))

    def reset_from(self, lon, lat, h, psi, u):
        fdm = {}
        for m in self.models:
            idx = jnp.asarray(self.groups[m])
            fdm[m] = jax.vmap(self.ac[m].initial_state)(lon[idx], lat[idx], h[idx], psi[idx], u[idx])
        N = self.N
        s = {"fdm": fdm, "status": jnp.zeros(N, jnp.int32), "c_status": jnp.zeros(N, jnp.int32),
             "c_shots": jnp.full(N, self.num_missiles, jnp.int32), "c_shot_step": jnp.zeros(N, jnp.int32),
             "c_t": jnp.zeros(N), "c_target": jnp.full(N, -1, jnp.int32), "steps": jnp.asarray(0, jnp.int32),
             "ll_steps": jnp.asarray(0, jnp.int32), "opt": jnp.zeros(N, jnp.int32), "alive_last": jnp.ones(N, bool)}
        if self.shield_mask is not None:            # recovery mode (0 off, 1 floor, 2 ceiling), its length, steps flown
            s.update(sh_mode=jnp.zeros(N, jnp.int32), sh_t=jnp.zeros(N, jnp.int32), sh_steps=jnp.zeros(N, jnp.int32))
        if self.target_select:                      # B4: each aircraft's chosen target (-1: the nearest enemy)
            s["tgt"] = jnp.full(N, -1, jnp.int32)
        if self.geofence_mask is not None:          # B3: geofence turn on, its length, steps flown under it
            s.update(fe_mode=jnp.zeros(N, jnp.int32), fe_t=jnp.zeros(N, jnp.int32), fe_steps=jnp.zeros(N, jnp.int32))
        return s, self.obs(s), self.state_vec(s)

    # ------------------------------------------------------------------ observations
    def ll_obs(self, s, m, f):
        """BaseMission.get_obs (30) of every aircraft against its closest alive opponent (map of this config)."""
        N = self.N
        alive = s["status"] == ALIVE
        team = jnp.asarray(self.team)
        d = jnp.linalg.norm(f[None, :, :3] - f[:, None, :3], axis=-1)            # (N, N)
        valid = (team[None, :] != team[:, None]) & alive[None, :]
        dd = jnp.where(valid, d, jnp.inf)
        j = jnp.argmin(dd, axis=1)
        has = jnp.any(valid, axis=1)
        if self.target_select:                      # B4: the commander's target while it is alive
            t = s["tgt"]
            j = jnp.where((t >= 0) & alive[jnp.clip(t, 0, N - 1)], t, j)
        ls, lo = self.loc
        as_, ao = self.alt
        vs, vo = self.vel
        lds, ldo = self.loc_d_ll
        ads, ado = self.alt_d
        vds, vdo = self.vel_d
        sp, so = self.asp
        ammo = s["ammo_limit"].astype(jnp.float64) if self.ammo_choices is not None else self.num_missiles

        def one(i):
            fi, fj = f[i], f[j[i]]
            a_a, a_t, _, side = ao_ta_r(fi, fj)
            own = [fi[0] * ls + lo, fi[1] * ls + lo, fi[2] * as_ + ao, fi[3] * vs + vo, fi[4] * vs + vo,
                   fi[5] * vs + vo, m["p"][i], m["q"][i], m["r"][i], jnp.cos(m["phi"][i]), jnp.sin(m["phi"][i]),
                   jnp.cos(m["theta"][i]), jnp.sin(m["theta"][i]), jnp.cos(m["psi"][i]), jnp.sin(m["psi"][i]),
                   (s["c_status"][i] == C_LAUNCHED).astype(jnp.float64),
                   jnp.round(s["c_shots"][i].astype(jnp.float64) / ammo, 3)]
            opp = [(fj[0] - fi[0]) * lds + ldo, (fj[1] - fi[1]) * lds + ldo, (fj[2] - fi[2]) * ads + ado,
                   (fj[3] - fi[3]) * vds + vdo, (fj[4] - fi[4]) * vds + vdo, (fj[5] - fi[5]) * vds + vdo,
                   a_a * sp + so, a_t * sp + so, side, jnp.cos(m["theta"][j[i]]), jnp.sin(m["theta"][j[i]]),
                   jnp.cos(m["psi"][j[i]]), jnp.sin(m["psi"][j[i]])]
            opp = [jnp.where(has[i], x, 0.0) for x in opp]
            return jnp.stack(own + opp)
        return _finite_obs(jnp.stack([one(i) for i in range(N)]).astype(jnp.float32))

    def obs(self, s):
        """HierTask.get_obs for the learning aircraft (zeros once destroyed): (n_agents, obs_dim)."""
        return self.obs_of(s, self.learn)

    def obs_of(self, s, idx, aug=None):
        """HierTask.get_obs of the aircraft idx of either team (zeros once destroyed): (len(idx), obs_dim). Cross-play
        (C3, 10-27) gives a learned opponent commander the observation of its own aircraft (the spawn is symmetric).
        aug: with the situation token (B2); None = this env's obs_aug."""
        aug = self.obs_aug if aug is None else bool(aug)
        m = self.reads(s)
        f = self.feats(m)
        alive = s["status"] == ALIVE
        team = jnp.asarray(self.team)
        d = jnp.linalg.norm(f[None, :, :3] - f[:, None, :3], axis=-1)
        ls, lo = self.loc
        as_, ao = self.alt
        vs, vo = self.vel
        lds, ldo = self.loc_d
        sp, so = self.asp

        def rel(i, j):
            a_a, a_t, _, side = ao_ta_r(f[i], f[j])
            return jnp.stack([(f[j][0] - f[i][0]) * lds + ldo, (f[j][1] - f[i][1]) * lds + ldo,
                              (f[j][2] - f[i][2]) * lds + ldo, a_a * sp + so, a_t * sp + so, side,
                              jnp.cos(m["theta"][j]), jnp.sin(m["theta"][j]), jnp.cos(m["psi"][j]), jnp.sin(m["psi"][j])])

        def nearest(i, mask, n):
            """indices of the n nearest aircraft among mask (distance-sorted, stable), with validity flags."""
            dd = jnp.where(mask, d[i], jnp.inf)
            order = jnp.argsort(dd, stable=True)
            return order[:n], jnp.isfinite(dd[order[:n]])

        out = []
        for i in idx:
            own = jnp.stack([f[i][0] * ls + lo, f[i][1] * ls + lo, f[i][2] * as_ + ao,
                             f[i][3] * vs + vo, f[i][4] * vs + vo, f[i][5] * vs + vo,
                             jnp.cos(m["phi"][i]), jnp.sin(m["phi"][i]), jnp.cos(m["theta"][i]),
                             jnp.sin(m["theta"][i]), jnp.cos(m["psi"][i]), jnp.sin(m["psi"][i])])
            others = jnp.arange(self.N) != i
            oi, ov = nearest(i, (team != team[i]) & alive, self.obs_opps)
            fi_, fv = nearest(i, (team == team[i]) & alive & others, self.obs_friends)
            blocks = [own]
            for k in range(self.obs_opps):
                blocks.append(jnp.where(ov[k], rel(i, oi[k]), 0.0))
            for k in range(self.obs_friends):
                blocks.append(jnp.where(fv[k], rel(i, fi_[k]), 0.0))
            if aug:
                blocks.append(self._situation(s, m, f, alive, i))
            o = jnp.concatenate(blocks)
            out.append(jnp.where(alive[i], o, 0.0))
        return _finite_obs(jnp.stack(out).astype(jnp.float32))

    def _situation(self, s, m, f, alive, i):
        """B2 situation token of aircraft i (AUG_DIM = 6): the alive shares of its team and of the enemy team, its own
        and its alive team's share of cannon bursts left, its altitude predicted 6 s ahead within the altitude band
        (0 floor, 1 ceiling; the shield's predictor) and its margin to the map edge (1 centre, 0 edge)."""
        mates = self.team == self.team[i]
        am, af = alive & jnp.asarray(mates), alive & jnp.asarray(~mates)
        # (at reset_from, before reset draws the episode's limit, c_shots = num_missiles: the share is 1 either way)
        ammo = s["ammo_limit"].astype(jnp.float64) if "ammo_limit" in s else float(self.num_missiles)
        shots = s["c_shots"].astype(jnp.float64)
        team_ammo = jnp.sum(jnp.where(am, shots, 0.0)) / jnp.maximum(jnp.sum(am), 1) / ammo
        alt = (m["h_m"][i] + m["vu"][i] * 6.0 - self.alt_min) / (self.alt_max - self.alt_min)
        edge = 1.0 - jnp.linalg.norm(f[i][:2]) / (self.map_m / 2)
        return jnp.stack([jnp.sum(am) / int(mates.sum()), jnp.sum(af) / int((~mates).sum()), shots[i] / ammo, team_ammo,
                          jnp.clip(alt, -0.5, 1.5), jnp.clip(edge, -0.5, 1.0)])

    def state_vec(self, s):
        """critic_state concat_obs: the observations of all learning aircraft (zeros for lost ones)."""
        return self.obs(s).reshape(-1)

    # ------------------------------------------------------------------ dynamics helpers
    def _extreme(self, P):
        pqr = jnp.stack([P["velocities/p-rad_sec"], P["velocities/q-rad_sec"], P["velocities/r-rad_sec"]])
        return ((P["velocities/eci-velocity-mag-fps"] >= 1e10) | (jnp.linalg.norm(pqr) >= 1000.0)
                | (P["position/h-sl-ft"] >= 1e10))

    def _checks(self, s):
        """crash_if_diverged + ExtremeState / Overload / LowAltitude flags of every aircraft."""
        res = self._per_aircraft(s, lambda st: self._check_one(st))
        diverged = jnp.stack([r[0] for r in res])
        term = jnp.stack([r[1] for r in res])
        return diverged, term

    def _check_one(self, st):
        P = st["P"]
        vals = jnp.stack([P["position/h-sl-ft"] * 0.3048, P["velocities/p-rad_sec"], P["velocities/q-rad_sec"],
                          P["velocities/r-rad_sec"]])
        ext = self._extreme(P)
        diverged = ext | ~jnp.all(jnp.isfinite(vals))
        m = metric_reads(P)
        f = features(m)
        out = ext | (jnp.linalg.norm(f[:2]) > (self.map_m / 2))
        over = (st["t"] > 10.0) & ((jnp.abs(P["accelerations/n-pilot-x-norm"]) > 9.0) |
                                   (jnp.abs(P["accelerations/n-pilot-y-norm"]) > 9.0) |
                                   (jnp.abs(P["accelerations/n-pilot-z-norm"] + 1.0) > 9.0))
        low = (m["h_m"] <= self.alt_min) | (m["h_m"] > self.alt_max)
        return diverged, out | over | low

    def _skill_actions(self, s, obs30, key=None):
        """Action of each aircraft's current skill (its airframe's L4 policy): greedy, or sampled with key
        (skill_sampling). With opp_skills, the opponents fly that library instead."""
        acts = self._lib_actions(self.skills, s, obs30, key)
        if self.skills_opp is not None:
            ko = None if key is None else jax.random.fold_in(key, 0x0BB)
            acts = jnp.where(jnp.asarray(self.team == 1)[:, None], self._lib_actions(self.skills_opp, s, obs30, ko), acts)
        return acts

    def _lib_actions(self, lib, s, obs30, key=None):
        acts = [None] * self.N
        for mi, mdl in enumerate(self.models):
            idx = self.groups[mdl]
            if key is None:
                def per_skill(p, o, k):
                    return Pol.sample_actions(p, o, jax.random.PRNGKey(0), deterministic=True)[0]
                keys = jnp.zeros((len(idx), len(TASKS), 2), jnp.uint32)
            else:
                def per_skill(p, o, k):
                    return Pol.sample_actions(p, o, k, deterministic=False)[0]
                keys = jax.random.split(jax.random.fold_in(key, mi), len(idx) * len(TASKS)).reshape(len(idx), len(TASKS), -1)
            a = jax.vmap(lambda o, kk: jax.vmap(per_skill, in_axes=(0, None, 0))(lib[mdl], o, kk))(
                obs30[jnp.asarray(idx)], keys)
            for gi, i in enumerate(idx):
                acts[i] = a[gi][s["opt"][i]]
        return jnp.stack(acts)

    def _fly(self, s, acts, alive_before, key):
        """One low-level step of every aircraft: cannon launches, controls, then sim_steps physics frames with the
        cannon checks (simultaneous hits, destroyed aircraft stop firing). Cannon clock: s["ll_steps"]."""
        s = dict(s)
        # cannon launches (_cannon: alive, shoot bit, ready; launch with the low-level cooldown)
        ctrl, shoot = controls(acts, self.continuous, self.throttle_max)
        want = alive_before & shoot & (s["c_status"] == C_INACTIVE)
        ok = want & (s["c_shots"] > 0) & ((s["c_shot_step"] == 0) |
                                           (jnp.abs(s["ll_steps"] - s["c_shot_step"]).astype(jnp.float64) > self.cooldown))
        s["c_status"] = jnp.where(ok, C_LAUNCHED, s["c_status"])
        s["c_t"] = jnp.where(ok, 0.0, s["c_t"])
        s["c_shots"] = jnp.where(ok, s["c_shots"] - 1, s["c_shots"])
        s["c_shot_step"] = jnp.where(ok, s["ll_steps"], s["c_shot_step"])
        fdm = {}
        for mdl in self.models:
            idx = jnp.asarray(self.groups[mdl])
            st = s["fdm"][mdl]
            new = jax.vmap(self.ac[mdl].set_controls)(st, ctrl[idx, 0], ctrl[idx, 1], ctrl[idx, 2], ctrl[idx, 3])
            al = alive_before[idx]
            fdm[mdl] = jax.tree_util.tree_map(lambda n, o: jnp.where(al.reshape((-1,) + (1,) * (n.ndim - 1)), n, o), new, st)
        s["fdm"] = fdm

        def phys(c, k2):
            fdm, status, cs, ct, tgt = c
            alive = status == ALIVE
            nf = {}
            for mdl in self.models:
                idx = jnp.asarray(self.groups[mdl])
                # all aircraft are crashed at 2500 m after every low-level step: no ground reactions needed
                new = jax.vmap(functools.partial(self.ac[mdl].step, ground=False))(fdm[mdl])
                al = alive[idx]
                nf[mdl] = jax.tree_util.tree_map(lambda n, o: jnp.where(al.reshape((-1,) + (1,) * (n.ndim - 1)), n, o), new, fdm[mdl])
            mr = self.reads({"fdm": nf})
            ff = self.feats(mr)
            hit_on = jnp.zeros(self.N, bool)
            ks = jax.random.split(k2, self.N * self.N).reshape(self.N, self.N, 2)
            for i in range(self.N):
                firing = cs[i] == C_LAUNCHED
                stop = firing & ~alive[i]
                t_new = ct[i] + 0.01
                timeout = t_new > self.t_max
                resolved = stop | timeout | ~firing
                hit_i = jnp.asarray(False)
                tgt_i = tgt[i]
                for j in range(self.N):
                    if self.team[j] == self.team[i]:
                        continue
                    ata, _, dist, _ = ao_ta_r(ff[i], ff[j])
                    inwez = (jnp.abs(jnp.degrees(ata)) < self.omega) & (dist < self.rmax)
                    h = ~resolved & inwez & alive[j] & jax.random.bernoulli(ks[i, j], self.hit_prob)
                    hit_on = hit_on.at[j].set(hit_on[j] | h)
                    tgt_i = jnp.where(h, j, tgt_i)
                    hit_i = hit_i | h
                    resolved = resolved | h
                cs = cs.at[i].set(jnp.where(stop | (firing & timeout), C_MISS, jnp.where(hit_i, C_HIT, cs[i])))
                ct = ct.at[i].set(jnp.where(firing & ~stop, t_new, ct[i]))
                tgt = tgt.at[i].set(tgt_i)
            status = jnp.where(hit_on & (status == ALIVE), SHOTDOWN, status)
            return (nf, status, cs, ct, tgt), None

        (fdm, status, cs, ct, tgt), _ = jax.lax.scan(
            phys, (s["fdm"], s["status"], s["c_status"], s["c_t"], s["c_target"]), jax.random.split(key, self.sim_steps))
        s["fdm"], s["status"], s["c_status"], s["c_t"], s["c_target"] = fdm, status, cs, ct, tgt
        return s

    def _shield(self, s, m, acts, alive):
        """Safety shield (shield_teams): recovery controls replace the skill actions of the shielded aircraft whose
        altitude, predicted shield_t s ahead, leaves the band. Recovery law checked on the JAX FDM (10-31): aileron +
        rolls right, elevator - pitches up; wings level first (no pull while banked past 90 deg), pull scheduled with
        the calibrated airspeed so that the 9 g rule is not hit, full throttle for a pull-up, half for a push-over."""
        s = dict(s)
        h, vu, phi, p, vc = m["h_m"], m["vu"], m["phi"], m["p"], m["vc"]
        lo, hi = self.alt_min + self.shield_margin, self.alt_max - self.shield_margin
        pred = h + vu * self.shield_t
        mode0, t = s["sh_mode"], s["sh_t"]
        done = (((mode0 == 1) & (vu > 0.0) & (h > lo + 200.0)) | ((mode0 == 2) & (vu < 0.0) & (h < hi - 200.0))) & (t >= 20)
        mode = jnp.where(done, 0, mode0)
        mode = jnp.where(mode == 0, jnp.where(pred < lo, 1, jnp.where(pred > hi, 2, 0)), mode)
        mode = jnp.where(jnp.asarray(self.shield_mask) & alive, mode, 0)
        t = jnp.where(mode > 0, jnp.where(mode == mode0, t + 1, 1), 0)
        ail = jnp.clip(-0.8 * phi - 0.15 * p, -0.7, 0.7)
        up = jnp.clip(jnp.cos(phi), 0.0, 1.0)
        pull = 0.45 * jnp.clip((220.0 / jnp.maximum(vc, 1.0)) ** 2, 0.35, 1.0)
        elev = jnp.where(mode == 1, -pull * up, 0.3 * up)
        thr = jnp.where(mode == 1, 1.0, 0.0)                     # action space: throttle = (a + 1) / 2
        rec = jnp.stack([ail, elev, jnp.zeros_like(ail), thr, -jnp.ones_like(ail)], -1).astype(acts.dtype)
        on = mode > 0
        s["sh_mode"], s["sh_t"], s["sh_steps"] = mode, t, s["sh_steps"] + on.astype(jnp.int32)
        return s, jnp.where(on[:, None], rec, acts)

    def _geofence(self, s, m, f, acts, alive):
        """B3 flight-level geofence (geofence_teams): FENCE_LAW turn controls replace the skill actions of the fenced
        aircraft whose position predicted geofence_look s ahead is beyond geofence_on_km (until it is back within
        geofence_off_km after at least 20 steps). Heading psi: 0 north, clockwise; aileron + rolls right, elevator -
        pitches up; throttle action a = 2 thr - 1."""
        s = dict(s)
        law = np.array([FENCE_LAW[r[1]] for r in self.roster])
        bank, c1, kv, vt = (jnp.asarray(law[:, k]) for k in range(4))
        pos, vel = f[:, :2], f[:, 3:5]
        rp = jnp.linalg.norm(pos + vel * self.geofence_look, axis=-1)
        mode0, t = s["fe_mode"], s["fe_t"]
        mode = jnp.where(mode0 == 1, jnp.where((rp < self.geofence_off) & (t >= 20), 0, 1),
                         jnp.where(rp > self.geofence_on, 1, 0))
        mode = jnp.where(jnp.asarray(self.geofence_mask) & alive, mode, 0)
        t = jnp.where(mode > 0, t + 1, 0)
        phi, p, vu, vc = m["phi"], m["p"], m["vu"], m["vc"]
        d = jnp.mod(jnp.arctan2(-pos[:, 1], -pos[:, 0]) - m["psi"] + jnp.pi, 2 * jnp.pi) - jnp.pi
        phi_d = jnp.clip(1.5 * d, -jnp.radians(bank), jnp.radians(bank))
        ail = jnp.clip(0.8 * (phi_d - phi) - 0.15 * p, -0.7, 0.7)
        sched = jnp.clip((220.0 / jnp.maximum(vc, 1.0)) ** 2, 0.35, 1.0)
        pull = jnp.clip(0.10 + c1 * (1.0 / jnp.maximum(jnp.cos(phi), 0.25) - 1.0) - kv * vu, 0.0, 0.9) * sched
        elev = -pull * jnp.clip(jnp.cos(phi), 0.0, 1.0)
        thr = jnp.clip(0.45 + 0.03 * (vt - vc), 0.0, 1.0)
        rec = jnp.stack([ail, elev, jnp.zeros_like(ail), 2.0 * thr - 1.0, -jnp.ones_like(ail)], -1).astype(acts.dtype)
        on = mode > 0
        s["fe_mode"], s["fe_t"], s["fe_steps"] = mode, t, s["fe_steps"] + on.astype(jnp.int32)
        return s, jnp.where(on[:, None], rec, acts)

    def _rule_options(self, f, alive, att=None, dfn=None):
        """Rule commander (rule_teams) and the attack gate: (N,) options (0 attack, 1 engage, 2 defend) and the
        distance to the nearest alive enemy. att / dfn (m): ranges instead of rule_att_km / rule_def_km (opp_pool)."""
        att = self.rule_att if att is None else att
        dfn = self.rule_def if dfn is None else dfn
        team = jnp.asarray(self.team)
        d = jnp.linalg.norm(f[None, :, :3] - f[:, None, :3], axis=-1)
        dd = jnp.where((team[None, :] != team[:, None]) & alive[None, :], d, jnp.inf)
        dn = jnp.min(dd, axis=1)
        out = []
        for i in range(self.N):
            threat = jnp.asarray(False)
            for j in range(self.N):
                if self.team[j] == self.team[i]:
                    continue
                ata_ij, ata_ji = ao_ta_r(f[i], f[j])[0], ao_ta_r(f[j], f[i])[0]
                threat = threat | (alive[j] & (d[i, j] < dfn) & (ata_ji < np.radians(30.0))
                                   & (ata_ij > np.radians(90.0)))
            out.append(jnp.where(threat, 2, jnp.where(dn[i] < att, 0, 1)))
        return jnp.stack(out).astype(jnp.int32), dn

    def _league_options(self, s):
        """(N,) greedy options of the episode's league commander for the opponents (other entries 0): every member's
        logits on the opponents' paper observation, then the episode's member (s["league_idx"])."""
        o = self.obs_of(s, self.opps, aug=False)
        out = jnp.zeros(self.N, jnp.int32)
        for k, i in enumerate(self.opps):
            lg = jax.vmap(lambda p: Pol.commander_logits(p, o[k]))(self.league[self.roster[i][1]])     # (K, 3)
            out = out.at[i].set(jnp.argmax(lg[s["league_idx"]]).astype(jnp.int32))
        return out

    # ------------------------------------------------------------------ step
    def step(self, s, action, key, opp_opt=None):
        """action: (n_agents,) skill indices of the learning aircraft. Returns
        (state, obs, state_vec, rewards (n_agents,), agent_done (n_agents,), terminated, truncated, info).
        opp_opt: (N,) skill indices that replace the opponents' random choices (parity tests only)."""
        k_opp, k_ll = jax.random.split(key)
        s = dict(s)
        s["steps"] = s["steps"] + 1
        timed_out = s["steps"] >= self.horizon
        alive0 = s["status"] == ALIVE
        # 1. options: learned commander for team B, mixed strategy for the opponents
        if self.target_select:                      # B4: action = option + 3 x target rank
            rank = (action // 3).astype(jnp.int32)
            action = (action % 3).astype(jnp.int32)
        logits = s["opp_logits"] if self.opp_mix_alpha is not None else self.opp_logits
        opp_choice = jax.random.categorical(k_opp, logits, shape=(self.N,)) if opp_opt is None else opp_opt
        if self.opp_pool is not None and opp_opt is None:            # B1: this episode's kind of opponent commander
            fp = self.feats(self.reads(s))
            popt, _ = self._rule_options(fp, alive0, s["rule_att"], s["rule_def"])
            lopt = self._league_options(s) if self.league is not None else popt
            opp_choice = jnp.where(s["opp_kind"] == 0, jnp.asarray(opp_choice, jnp.int32),
                                   jnp.where(s["opp_kind"] == 1, popt, lopt))
        if self.rule_mask is not None or self.gate_m is not None or self.threat_defend or self.fence_m is not None:
            f = self.feats(self.reads(s))
            ropt, dn = self._rule_options(f, alive0)
            action = action.astype(jnp.int32)
            if self.rule_mask is not None:
                opp_choice = jnp.where(jnp.asarray(self.rule_mask), ropt, jnp.asarray(opp_choice, jnp.int32))
                if self.rule_mask[self.learn].any():
                    action = jnp.where(jnp.asarray(self.rule_mask[self.learn]), ropt[jnp.asarray(self.learn)], action)
            if self.threat_defend:
                action = jnp.where(ropt[jnp.asarray(self.learn)] == 2, 2, action)
            if self.gate_m is not None:
                action = jnp.where((action == 0) & (dn[jnp.asarray(self.learn)] > self.gate_m), 1, action)
            if self.fence_m is not None:
                rh = jnp.linalg.norm(f[jnp.asarray(self.learn), :2], axis=-1)
                action = jnp.where((action == 2) & (rh > self.fence_m), 1, action)
        opt = jnp.asarray(opp_choice, jnp.int32).at[jnp.asarray(self.learn)].set(action.astype(jnp.int32))
        s["opt"] = jnp.where(alive0, opt, s["opt"])
        if self.target_select:                      # B4: the rank-th nearest alive enemy (the nearest if fewer alive)
            ft = self.feats(self.reads(s))
            team = jnp.asarray(self.team)
            dt = jnp.linalg.norm(ft[None, :, :3] - ft[:, None, :3], axis=-1)
            tgt = jnp.full(self.N, -1, jnp.int32)
            for k, i in enumerate(self.learn):
                msk = (team != team[i]) & alive0
                order = jnp.argsort(jnp.where(msk, dt[i], jnp.inf), stable=True)
                pick = jnp.where(rank[k] < jnp.sum(msk), order[jnp.clip(rank[k], 0, self.N - 1)], order[0])
                tgt = tgt.at[i].set(jnp.where(alive0[i] & jnp.any(msk), pick, -1).astype(jnp.int32))
            s["tgt"] = tgt
        learn = jnp.asarray(self.learn)

        def ll_step(carry, kk):
            s, rew, active, ended = carry
            s_in = s
            s = dict(s)
            s["ll_steps"] = s["ll_steps"] + 1
            alive_before = s["status"] == ALIVE
            m = self.reads(s)
            f = self.feats(m)
            o30 = self.ll_obs(s, m, f)
            if self.skill_sampling:
                kk, k_act = jax.random.split(kk)
                acts = self._skill_actions(s, o30, k_act)
            else:
                acts = self._skill_actions(s, o30)
            if self.geofence_mask is not None:                  # B3: the shield acts on top of the geofence
                s, acts = self._geofence(s, m, f, acts, alive_before)
            if self.shield_mask is not None:
                s, acts = self._shield(s, m, acts, alive_before)
            s = self._fly(s, acts, alive_before, kk)
            diverged, term = self._checks(s)
            alive = s["status"] == ALIVE
            s["status"] = jnp.where(alive & diverged, CRASH, s["status"])
            alive = s["status"] == ALIVE
            s["status"] = jnp.where(alive & term, CRASH, s["status"])          # ll_step_terminations + opponents
            alive = s["status"] == ALIVE
            # rewards of the learning aircraft still alive: kill reward against the aircraft they destroyed
            mr = self.reads(s)
            ff = self.feats(mr)
            r = []
            for i in self.learn:
                tj = jnp.clip(s["c_target"][i], 0, self.N - 1)
                _, a_t, _, _ = ao_ta_r(ff[i], ff[tj])
                kill = (s["c_status"][i] == C_HIT)
                g = jnp.where(jnp.isfinite(a_t), jnp.round(2.0 * jnp.cos(a_t) + 3.0, 5), 3.0)   # diverged target: mid value
                r.append(jnp.where(alive[i] & kill, g, 0.0))
            r = jnp.stack(r)
            done_c = alive & ((s["c_status"] == C_HIT) | (s["c_status"] == C_MISS))
            s["c_status"] = jnp.where(done_c, C_INACTIVE, s["c_status"])
            team = jnp.asarray(self.team)
            elim = jnp.any(jnp.stack([jnp.all(~alive[jnp.asarray(np.where(self.team == t)[0])]) for t in (0, 1)]))
            lost_learn = jnp.all(~alive[learn])
            stop = elim | lost_learn
            killed = jnp.any(alive_before & ~alive)
            # freeze everything once the option has ended
            s = jax.tree_util.tree_map(lambda n, o: jnp.where(active, n, o), s, s_in)
            rew = rew + jnp.where(active, r, 0.0)
            ended = ended | (active & stop)
            active = active & ~stop & ~killed
            return (s, rew, active, ended), None

        (s, rew, _, ended), _ = jax.lax.scan(
            ll_step, (s, jnp.zeros(self.n_agents), jnp.asarray(True), jnp.asarray(False)), jax.random.split(k_ll, self.k))
        alive = s["status"] == ALIVE
        lost = alive0[learn] & ~alive[learn]
        rew = rew + jnp.where(lost, -5.0, 0.0)
        if self.win_reward:
            opps = jnp.asarray(self.opps)
            won = jnp.all(~alive[opps]) & jnp.any(alive0[opps])
            lost_all = jnp.all(~alive[learn]) & jnp.any(alive0[learn]) & ~won
            rew = rew + self.win_reward * (won.astype(rew.dtype) - lost_all.astype(rew.dtype))
        team = jnp.asarray(self.team)
        elim = jnp.any(jnp.stack([jnp.all(~alive[jnp.asarray(np.where(self.team == t)[0])]) for t in (0, 1)]))
        agent_done = ~alive[learn]
        terminated = jnp.all(agent_done) | elim | ended
        truncated = timed_out & ~terminated
        if self.draw_penalty:
            rew = rew - self.draw_penalty * (truncated & alive[learn]).astype(rew.dtype)
        prev = s["alive_last"]
        info = {"opp_killed": jnp.any(prev & (s["status"] == SHOTDOWN) & (team == 1)),
                "agent_killed": jnp.any(prev & (s["status"] == SHOTDOWN) & (team == 0)),
                "opp_dead": jnp.sum(~alive & (team == 1)), "own_dead": jnp.sum(~alive & (team == 0))}
        s["alive_last"] = alive
        return s, self.obs(s), self.state_vec(s), rew, agent_done, terminated, truncated, info
