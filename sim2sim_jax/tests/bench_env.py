import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import jax, jax.numpy as jnp, numpy as np, jsbsim
from s2s.env import LowLevelEnv
env = LowLevelEnv("cannon", 1, "f16", os.path.dirname(jsbsim.__file__))
print(jax.devices())
for n in [int(x) for x in sys.argv[1].split(",")]:
    keys = jax.random.split(jax.random.PRNGKey(0), n)
    t0 = time.time()
    s, o = jax.jit(jax.vmap(env.reset))(keys); jax.block_until_ready(o)
    tr = time.time() - t0
    step = jax.jit(env.step_batch)
    a = jnp.zeros((n, 5), jnp.int32)
    t0 = time.time(); out = step(s, a, keys); jax.block_until_ready(out[1]); tc = time.time() - t0
    s = out[0]
    t0 = time.time()
    for k in range(10):
        out = step(s, a, keys); s = out[0]
    jax.block_until_ready(out[1]); dt = (time.time() - t0) / 10
    print(f"N={n}: reset(compile) {tr:.1f}s step compile {tc:.1f}s, {dt*1000:.1f} ms/step -> {n/dt:,.0f} env-steps/s")
