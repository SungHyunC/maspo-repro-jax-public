import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import jax, jax.numpy as jnp, numpy as np, jsbsim
from s2s.env import LowLevelEnv
env = LowLevelEnv("cannon", int(sys.argv[1]) if len(sys.argv) > 1 else 1, "f16", os.path.dirname(jsbsim.__file__))
t0 = time.time()
reset = jax.jit(env.reset)
step = jax.jit(env.step)
s, o = reset(jax.random.PRNGKey(0))
print("reset ok", o.shape, f"{time.time()-t0:.1f}s"); print(np.round(np.asarray(o), 4))
key = jax.random.PRNGKey(1)
t0 = time.time()
for k in range(50):
    key, k1, k2 = jax.random.split(key, 3)
    a = jax.random.randint(k1, (5,), 0, jnp.array([17, 11, 9, 9, 2]))
    s, o, r, term, trunc, info = step(s, a, k2)
    if k in (0, 1, 49):
        print(k, "r", float(r), "term", bool(term), {kk: bool(v) for kk, v in info.items()}, f"{time.time()-t0:.1f}s")
print(np.round(np.asarray(o), 4))
