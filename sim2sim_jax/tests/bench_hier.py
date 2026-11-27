import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
sys.path.insert(0, ROOT)
import jax, jax.numpy as jnp, numpy as np, jsbsim, torch
from s2s.hier_env import HierEnv
from s2s import policy as Pp
skills = {m: {t: Pp.from_state_dicts({k: v.numpy() for k, v in torch.load(os.path.join(HH, "runs_spec3", f"{t}_L1_{m}", "checkpoint.pt"),
          map_location="cpu", weights_only=False)["actors_state_dict"].items()})[0] for t in ("cannon", "track", "escape")} for m in ("f16", "A4")}
env = HierEnv(os.path.dirname(jsbsim.__file__), skills)
for n in [int(x) for x in sys.argv[1].split(",")]:
    keys = jax.random.split(jax.random.PRNGKey(0), n)
    t0 = time.time(); s, o, st = jax.jit(jax.vmap(env.reset))(keys); jax.block_until_ready(o); tr = time.time() - t0
    step = jax.jit(jax.vmap(env.step))
    a = jnp.zeros((n, 3), jnp.int32)
    t0 = time.time(); out = step(s, a, keys); jax.block_until_ready(out[1]); tc = time.time() - t0
    s = out[0]
    t0 = time.time()
    for k in range(3):
        out = step(s, a, keys); s = out[0]
    jax.block_until_ready(out[1]); dt = (time.time() - t0) / 3
    print(f"N={n}: reset {tr:.0f}s compile {tc:.0f}s, {dt*1000:.0f} ms/commander step -> {n/dt:,.0f} commander steps/s ({n*15/dt:,.0f} low-level steps/s x6 aircraft)", flush=True)
