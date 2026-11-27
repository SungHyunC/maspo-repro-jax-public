"""Lock-step parity of the JAX flat env with HHMARL's AircraftEnvFlatSpec (flat_spec, config set paper3).

Opponent skills: stand-in policies (v3 L1 checkpoints aliased as L4). Opponent skill draws are pinned (same in both),
hit probability 1 (deterministic). Learning aircraft act randomly, or ("attack") fly the stand-in attack skill greedily
on the first 30 entries of their observation (BaseMission.get_obs), which makes kills and shoot-downs happen.
Compares obs, rewards, deaths, endings.
usage: python tests/parity_flat.py [episodes] [seed] [max_steps] [random|attack]
"""
import os, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
EP = int(sys.argv[1]) if len(sys.argv) > 1 else 2
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
MAX_STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
MODE = sys.argv[4] if len(sys.argv) > 4 else "random"
RUNS = tempfile.mkdtemp(prefix="s2s_fruns_")
for m in ("f16", "A4"):
    for t in ("cannon", "track", "escape"):
        os.symlink(os.path.join(HH, "runs_spec3", f"{t}_L1_{m}"), os.path.join(RUNS, f"{t}_L4_{m}"))
os.environ.update(HHMARL_CONFIG_SET="paper3", HHMARL_RUNS_DIR=RUNS, JSBSIM_DEBUG="0")
sys.path.insert(0, ROOT); sys.path.insert(1, HH)
_np_cross = np.cross
def _cross(a, b, *x, **k):
    a_, b_ = np.asarray(a), np.asarray(b)
    if a_.shape == (2,) and b_.shape == (2,):
        return a_[0] * b_[1] - a_[1] * b_[0]
    return _np_cross(a, b, *x, **k)
np.cross = _cross
import jax, jax.numpy as jnp, jsbsim, torch, random as _random
import env.sim as hsim
_orig = hsim.CannonSim.__init__
def _patched(self, *a, **k):
    _orig(self, *a, **k); self._Rhit_prob = 1.0
hsim.CannonSim.__init__ = _patched
import env.models as hmodels
PICK = {}
_orig_choices = _random.choices
def _choices(population, weights=None, k=1, **kw):
    if population == [0, 1, 2] and weights == [0.4, 0.4, 0.2]:
        return [PICK["next"]()]
    return _orig_choices(population, weights=weights, k=k, **kw)
hmodels.random.choices = _choices
from env.env_spec import make_marl_env
from s2s.flat_env import FlatEnv
from s2s import policy as Pp

henv = make_marl_env(task="flat_spec", hierarchy_level=3, training_level=1, rendering=False)
inner = henv.env
skills = {m: {t: Pp.from_state_dicts({k: v.numpy() for k, v in torch.load(os.path.join(RUNS, f"{t}_L4_{m}", "checkpoint.pt"),
          map_location="cpu", weights_only=False)["actors_state_dict"].items()})[0] for t in ("cannon", "track", "escape")}
          for m in ("f16", "A4")}
jenv = FlatEnv(os.path.dirname(jsbsim.__file__), skills, hit_prob=1.0)
reset_from = jax.jit(jenv.reset_from)
step = jax.jit(jenv.step)
greedy = {m_: jax.jit(lambda p, o: Pp.sample_actions(p, o, jax.random.PRNGKey(0), deterministic=True)[0]) for m_ in ("f16", "A4")}
rng = np.random.default_rng(SEED)
order = [a for a in inner.agents]          # roster order B1 B2 B3 R4 R5 R6
assert order == [r[0] for r in jenv.roster], order
worst, mism, n = 0.0, 0, 0
for ep in range(EP):
    obs_h, _ = henv.reset(seed=SEED * 100 + ep)
    ics = [inner.agents[a].init_state for a in order]
    arr = lambda k: jnp.asarray([float(ic[k]) for ic in ics], jnp.float64)
    s, obs_j, st_j = reset_from(arr("ic_long_gc_deg"), arr("ic_lat_geod_deg"), arr("ic_h_sl_ft"), arr("ic_psi_true_deg"), arr("ic_u_fps"))
    d0 = max(np.max(np.abs(np.asarray(obs_j[i]) - obs_h[k])) for i, k in enumerate(henv.agent_keys))
    print(f"episode {ep}: reset obs diff {d0:.2e}", flush=True)
    for t in range(MAX_STEPS):
        if MODE == "attack":
            o = np.asarray(obs_j)
            acts = np.stack([np.asarray(greedy[m_](skills[m_]["cannon"], jnp.asarray(o[i, :30])))
                             for i, m_ in enumerate(("f16", "A4", "f16"))])
        else:
            acts = np.stack([rng.integers(0, n_, 3) for n_ in Pp.NVEC], 1)          # (3, 5)
        opp = rng.integers(0, 3, 6)
        alive = [inner.agents[a].alive for a in order]
        seq = [int(opp[i]) for i in range(6) if alive[i] and order[i].startswith("R")]
        it = iter(seq)
        PICK["next"] = lambda: next(it)
        obs_h, rew_h, term_h, trunc_h, info_h = henv.step({k: acts[i] for i, k in enumerate(henv.agent_keys)})
        s, obs_j, st_j, rew_j, ad_j, term_j, trunc_j, info_j = step(s, jnp.asarray(acts), jax.random.PRNGKey(t), jnp.asarray(opp, jnp.int32))
        n += 1
        do = max(np.max(np.abs(np.asarray(obs_j[i]) - obs_h[k])) for i, k in enumerate(henv.agent_keys))
        dr = max(abs(float(rew_j[i]) - float(rew_h[k])) for i, k in enumerate(henv.agent_keys))
        st_h = [int(inner.agents[a].get_status()) for a in order]
        st_jx = [int(x) for x in np.asarray(s["status"])]
        worst = max(worst, do)
        bad = do > 1e-4 or dr > 1e-4 or st_h != st_jx or bool(term_h["all"]) != bool(term_j) or bool(trunc_h["all"]) != bool(trunc_j)
        if bad:
            mism += 1
            if mism <= 6:
                i_bad = int(np.argmax([np.max(np.abs(np.asarray(obs_j[i]) - obs_h[k])) for i, k in enumerate(henv.agent_keys)]))
                k_bad = henv.agent_keys[i_bad]
                col = int(np.argmax(np.abs(np.asarray(obs_j[i_bad]) - obs_h[k_bad])))
                print(f"  step {t+1}: obs diff {do:.3e} (agent {k_bad} col {col}) rew diff {dr:.3e} status hh {st_h} jax {st_jx}"
                      f" term {bool(term_h['all'])}/{bool(term_j)} trunc {bool(trunc_h['all'])}/{bool(trunc_j)}"
                      f" rew hh {[round(rew_h[k],4) for k in henv.agent_keys]} jax {[round(float(x),4) for x in rew_j]}", flush=True)
        if term_h["all"] or trunc_h["all"]:
            print(f"  ended at step {t+1}: status {st_h} (jax {st_jx}) term {bool(term_h['all'])} trunc {bool(trunc_h['all'])}", flush=True)
            break
print(f"{n} steps, worst obs diff {worst:.3e}, mismatched steps {mism}")
