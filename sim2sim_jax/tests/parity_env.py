"""Lock-step parity of the JAX low-level env with HHMARL's AircraftEnvSpec (config set paper3, or paper4 = v4
continuous actions with PARITY_SET=paper4: random raw actions incl. out-of-range values, v4 smoke checkpoints as
L3 / L4 opponents and as the optional B1 policy).

The HHMARL env runs in this process (its code imported from the repro folder, untouched). Both envs get
the same spawn, the same L2-opponent offsets and the same B1 actions; the cannon hit probability is set
to 1 in both so the episode is deterministic. Compares obs, reward, termination and kill/crash flags.
usage: python tests/parity_env.py [f16|A4] [episodes] [seed] [hit_prob]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
SET = os.environ.get("PARITY_SET", "paper3")
V4 = SET == "paper4"
os.environ["HHMARL_CONFIG_SET"] = SET
os.environ["JSBSIM_DEBUG"] = "0"
sys.path.insert(0, ROOT)
sys.path.insert(1, HH)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jsbsim  # noqa: E402

_np_cross = np.cross


def _cross_compat(a, b, *args, **kw):
    """numpy < 2.3 returned the z component for 2-element vectors (HHMARL's venv has numpy 2.2)."""
    a_, b_ = np.asarray(a), np.asarray(b)
    if a_.shape == (2,) and b_.shape == (2,):
        return a_[0] * b_[1] - a_[1] * b_[0]
    return _np_cross(a, b, *args, **kw)


np.cross = _cross_compat

import env.sim as hsim  # noqa: E402  (HHMARL)
from env.env_spec import make_marl_env  # noqa: E402
from s2s.env import LowLevelEnv  # noqa: E402

model = sys.argv[1] if len(sys.argv) > 1 else "f16"
episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 3
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
HIT_P = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
POLICY = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "random" else None   # e.g. cannon_L1_f16 (runs_spec3)
LEVEL = int(sys.argv[6]) if len(sys.argv) > 6 else 2
TASK = sys.argv[7] if len(sys.argv) > 7 else "cannon"
RUNS = os.path.join(HH, "runs_spec4_smoke" if V4 else "runs_spec3")
if LEVEL == 4 and not V4:
    # StrategyModel needs <task>_L3_f16 for all three skills: alias the v3 L2 checkpoints (any policy will do here)
    import tempfile
    RUNS = tempfile.mkdtemp(prefix="s2s_runs_")
    for t in ("cannon", "track", "escape"):
        os.symlink(os.path.join(HH, "runs_spec3", f"{t}_L2_f16"), os.path.join(RUNS, f"{t}_L3_f16"))
    os.symlink(os.path.join(HH, "runs_spec3", f"cannon_L1_{model}"), os.path.join(RUNS, f"cannon_L1_{model}"))
os.environ["HHMARL_RUNS_DIR"] = RUNS
TRACE_R2 = os.environ.get("TRACE_R2") == "1"   # print R2's state in both sims once it nears the ground
L1_FIRE, L1_OFF = 1.0, (300, -10)    # deterministic stand-ins for the L1 opponent's random draws (both envs)

_orig = hsim.CannonSim.__init__


def _patched(self, *a, **k):
    _orig(self, *a, **k)
    self._Rhit_prob = HIT_P


hsim.CannonSim.__init__ = _patched
import env.models as hmodels  # noqa: E402
import random as _random  # noqa: E402
_orig_choices = _random.choices


STRAT_PICK = [0]


def _choices(population, weights=None, k=1, **kw):
    """L1 opponent fire draw: weights [0.4, 0.6] -> always fire (matches l1_fire_prob=1 in JAX);
    L4 strategy draw: the skill index set by the test."""
    if population == [True, False] and weights == [0.4, 0.6]:
        return [L1_FIRE >= 1.0]
    if population == [0, 1, 2] and weights is not None and list(weights) == [1.0, 1.0, 1.0]:
        return [STRAT_PICK[0]]
    return _orig_choices(population, weights=weights, k=k, **kw)


hmodels.random.choices = _choices
_orig_randint = hmodels.np.random.randint


def _randint(low, high=None, size=None, dtype=int):
    if (low, high) == (-900, 900):
        return L1_OFF[0]
    if (low, high) == (-30, 30):
        return L1_OFF[1]
    return _orig_randint(low, high, size, dtype)


hmodels.np.random.randint = _randint

henv = make_marl_env(task=f"{TASK}/L{LEVEL}", hierarchy_level=1, training_level=LEVEL, rendering=False, aircraft=model)
opp_pols = None
if LEVEL >= 3:
    import torch
    from s2s import policy as Pp
    # L3: HHMARL's self-play opponent is the same task's L2 policy (levels_paper*/<task>_L3.yaml sp_policy_name, renamed
    # to the airframe), as in JAX training (s2s.pipeline); 10-20 fix: the test used cannon_L2 for every task
    names = [f"{TASK}_L2_{model}"] if LEVEL == 3 else [f"{t}_L3_f16" for t in ("cannon", "track", "escape")]
    opp_pols = [Pp.from_state_dicts({k: v.numpy() for k, v in torch.load(os.path.join(RUNS, nm, "checkpoint.pt"),
                map_location="cpu", weights_only=False)["actors_state_dict"].items()})[0] for nm in names]
jenv = LowLevelEnv(TASK, LEVEL, model, os.path.dirname(jsbsim.__file__), hit_prob=HIT_P,
                   l1_fire_prob=L1_FIRE, l1_fixed_offsets=L1_OFF, opp_policies=opp_pols, continuous=V4)
reset_from = jax.jit(jenv.reset_from)
if POLICY:
    import torch
    from algorithm.networks import act_with_policies, load_actors_from_checkpoint
    from env.utils import load_pretrained_actors
    _ck = load_pretrained_actors(POLICY)
    _pa, _actors = load_actors_from_checkpoint(_ck, 30, ("continuous", 5) if V4 else ("multi_discrete", [17, 11, 9, 9, 2]),
                                               [model])

    def policy_action(o):
        with torch.no_grad():
            a, _, _, _ = act_with_policies(_pa, _actors, torch.as_tensor(o, dtype=torch.float32).view(1, 1, -1),
                                           deterministic=True)
        return a[0, 0].numpy().astype(np.float32 if V4 else np.int64)

step = jax.jit(jenv.step)
rng = np.random.default_rng(seed)
NVEC = np.array([17, 11, 9, 9, 2])

worst_obs, worst_r, n_steps, mism = 0.0, 0.0, 0, 0
for ep in range(episodes):
    obs_h, _ = henv.reset(seed=seed * 100 + ep)
    inner = henv.env
    ics = [inner.agents[a].init_state for a in ("B1", "R2")]
    STRAT_PICK[0] = ep % 3
    if LEVEL >= 3:
        opp = {"choice": jnp.asarray(STRAT_PICK[0] if LEVEL == 4 else 0, jnp.int32)}
    elif LEVEL == 2:
        mis = inner.missions["model_L2Maneuver"]
        opp = {"rnd_alt": jnp.asarray(mis.rnd_alt, jnp.float64), "rnd_head": jnp.asarray(mis.rnd_head, jnp.float64),
               "rnd_vel": jnp.asarray(mis.rnd_vel, jnp.float64), "h": jnp.zeros(128, jnp.float32)}
    else:
        mis = inner.missions["model_L1Maneuver"]
        opp = {"step": jnp.asarray(0, jnp.int32), "i": jnp.asarray(0, jnp.int32),
               "rnd_head": jnp.zeros((), jnp.float64), "rnd_vel": jnp.zeros((), jnp.float64),
               "interval": jnp.asarray(float(mis.step_interval), jnp.float64),
               "init_heading": jnp.asarray(float(mis.init_heading), jnp.float64), "h": jnp.zeros(128, jnp.float32)}
    arr = lambda k: jnp.asarray([float(ic[k]) for ic in ics], jnp.float64)
    s, obs_j = reset_from(arr("ic_long_gc_deg"), arr("ic_lat_geod_deg"), arr("ic_h_sl_ft"), arr("ic_psi_true_deg"),
                          arr("ic_u_fps"), opp)
    d0 = np.max(np.abs(np.asarray(obs_j) - obs_h["B1"]))
    print(f"episode {ep}: IC B1={ics[0]} R2={ics[1]} reset obs diff {d0:.2e}")
    worst_obs = max(worst_obs, d0)
    key = jax.random.PRNGKey(ep)
    draw = (lambda: rng.uniform(-1.3, 1.3, 5).astype(np.float32)) if V4 else (lambda: rng.integers(0, NVEC))
    hold = draw()
    trace_n = 0
    for t in range(1000):
        if POLICY:
            hold = policy_action(obs_h["B1"])
        elif t % 5 == 0:
            hold = draw()
            if rng.random() < 0.5:     # point the shoot bit at the opponent half of the time
                hold[4] = abs(hold[4]) if V4 else 1
        obs_h, rew_h, term_h, trunc_h, info_h = henv.step({"B1": hold.copy()})
        key, k = jax.random.split(key)
        s, obs_j, rew_j, term_j, trunc_j, info_j = step(s, jnp.asarray(hold, jnp.float32 if V4 else jnp.int32), k)
        n_steps += 1
        if TRACE_R2:    # R2 near / after the ground: altitude, speed, pitch and status in both sims, step by step
            r2 = inner.agents["R2"]
            ah, aj = r2.get_altitude(), float(s["fdm"][1]["P"]["position/h-sl-ft"]) * 0.3048
            if (min(ah, aj) < 300 or trace_n) and trace_n < 150:
                trace_n += 1
                print(f"    trace t {t + 1}: R2 hh alt {ah:8.1f} m v {np.linalg.norm(r2.get_velocity()):6.1f} m/s "
                      f"pitch {r2.get_rpy(degree=True)[1]:6.1f} status {r2.get_status()} | jax alt {aj:10.1f} m "
                      f"v {float(s['fdm'][1]['P']['velocities/vt-fps']) * 0.3048:9.1f} m/s status {int(s['status'][1])}")
        do = np.max(np.abs(np.asarray(obs_j) - obs_h["B1"]))
        dr = abs(float(rew_j) - float(rew_h["B1"]))
        worst_obs, worst_r = max(worst_obs, do), max(worst_r, dr)
        flags_h = (bool(term_h["all"]), bool(trunc_h["all"]), bool(info_h["opp_killed"]), bool(info_h["agent_killed"]),
                   bool(info_h["agent_crashed"]))
        flags_j = (bool(term_j), bool(trunc_j), bool(info_j["opp_killed"]), bool(info_j["agent_killed"]),
                   bool(info_j["agent_crashed"]))
        if do > 1e-4 or dr > 1e-4 or flags_h != flags_j:
            mism += 1
            if mism <= 5:
                i = int(np.argmax(np.abs(np.asarray(obs_j) - obs_h["B1"])))
                alt_h = inner.agents["R2"].get_altitude()
                alt_j = float(s["fdm"][1]["P"]["position/h-sl-ft"]) * 0.3048
                print(f"  step {t + 1}: obs diff {do:.3e} at [{i}] (hh {obs_h['B1'][i]:.6f} jax {float(obs_j[i]):.6f}), "
                      f"reward hh {rew_h['B1']:.5f} jax {float(rew_j):.5f}, flags hh {flags_h} jax {flags_j}, "
                      f"R2 altitude hh {alt_h:.0f} m jax {alt_j:.0f} m")
        if flags_h[0] or flags_h[1] or flags_j[0] or flags_j[1]:
            print(f"  ended at step {t + 1}: hh term/trunc/oppkill/killed/crashed={flags_h}  jax={flags_j}")
            break
print(f"{SET} {TASK} L{LEVEL} {model}: {n_steps} steps, worst obs diff {worst_obs:.3e}, worst reward diff {worst_r:.3e}, "
      f"mismatched steps {mism}")
