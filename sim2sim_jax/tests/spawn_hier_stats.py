"""Spawn-distribution parity of the commander env (control experiment, 2026-10-19). tests/parity_hier.py runs both envs
in lock step from HHMARL's initial states, so it cannot see a difference in how episodes START. Here each env is reset
N times on its own (commander training spawn: training_level 2, config set paper4) and the distributions of the
initial commander observations (3 learning aircraft x 42 features) are compared feature by feature: mean, std and the
two-sample Kolmogorov-Smirnov statistic (|KS| above ~1.36 * sqrt(2/N) is a difference at the 5% level).
usage: CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu .venv/bin/python tests/spawn_hier_stats.py [N]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
RUNS = os.path.join(HH, "runs_ctrl4")           # CPU-trained v4 L4 skills (symlinks)
os.environ.update(HHMARL_CONFIG_SET="paper4", HHMARL_RUNS_DIR=RUNS, JSBSIM_DEBUG="0")
sys.path.insert(0, ROOT)
sys.path.insert(1, HH)
_np_cross = np.cross


def _cross(a, b, *x, **k):
    a_, b_ = np.asarray(a), np.asarray(b)
    if a_.shape == (2,) and b_.shape == (2,):
        return a_[0] * b_[1] - a_[1] * b_[0]
    return _np_cross(a, b, *x, **k)


np.cross = _cross
import jax  # noqa: E402
import jsbsim  # noqa: E402

from env.env_spec import make_marl_env  # noqa: E402
from s2s.hier_env import HierEnv  # noqa: E402
from s2s.train_hier import load_skill_library  # noqa: E402


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a) - np.searchsorted(b, grid, side="right") / len(b))))


henv = make_marl_env(task="hier_spec", hierarchy_level=2, training_level=2, rendering=False)
H = []
for i in range(N):
    obs, _ = henv.reset(seed=10_000 + i)
    H.append(np.stack([np.asarray(obs[k], np.float32) for k in henv.agent_keys]))
H = np.stack(H)                                                          # (N, 3, 42)
jenv = HierEnv(os.path.dirname(jsbsim.__file__), load_skill_library(RUNS), training_level=2, throttle_max=0.9)
_, J, _ = jax.jit(jax.vmap(jenv.reset))(jax.random.split(jax.random.PRNGKey(7), N))
J = np.asarray(J, np.float32)                                            # (N, 3, 42)
crit = 1.36 * np.sqrt(2.0 / N)
rows = []
for a in range(3):
    for f in range(H.shape[2]):
        h, j = H[:, a, f], J[:, a, f]
        if h.std() < 1e-9 and j.std() < 1e-9 and abs(h.mean() - j.mean()) < 1e-9:
            continue
        rows.append((ks(h, j), a, f, h.mean(), j.mean(), h.std(), j.std()))
rows.sort(reverse=True)
bad = [r for r in rows if r[0] > crit]
print(f"{N} resets per env, {len(rows)} non-constant features (3 aircraft x 42); KS critical value {crit:.3f}")
print(f"features beyond the critical value: {len(bad)} (about {0.05 * len(rows):.0f} expected by chance)")
for r in rows[:12]:
    print(f"  aircraft {r[1]} feature {r[2]:2d}: KS {r[0]:.3f}  mean HHMARL {r[3]:+.3f} JAX {r[4]:+.3f}  std {r[5]:.3f} / {r[6]:.3f}")
