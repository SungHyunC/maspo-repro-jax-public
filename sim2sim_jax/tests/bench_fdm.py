"""Throughput of the batched JAX FDM: N aircraft x 10 physics steps (one HHMARL decision) per call.
usage: python tests/bench_fdm.py [f16|A4] N1,N2,... [float64|float32]
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jsbsim  # noqa: E402

from s2s.fdm import Aircraft  # noqa: E402


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "f16"
    sizes = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "256,1024,4096").split(",")]
    ac = Aircraft(model, os.path.dirname(jsbsim.__file__))
    print("devices:", jax.devices())
    t0 = time.time()
    s0 = ac.initial_state(0.0, 0.0, 25000.0, 0.0, 800.0)
    print(f"initial_state {time.time() - t0:.1f}s")

    def decision(s, ctrl):
        s = ac.set_controls(s, ctrl[0], ctrl[1], ctrl[2], ctrl[3])
        s, _ = jax.lax.scan(lambda c, _: (ac.step(c), None), s, None, length=10)
        return s

    vdec = jax.jit(jax.vmap(decision))
    for n in sizes:
        s = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n,) + jnp.shape(x)), s0)
        rng = np.random.default_rng(0)
        ctrl = jnp.asarray(np.stack([rng.uniform(-0.8, 0.8, n), rng.uniform(-0.8, 0.8, n),
                                     rng.uniform(-0.5, 0.5, n), rng.uniform(0.3, 0.9, n)], 1))
        t0 = time.time()
        s = vdec(s, ctrl)
        jax.block_until_ready(s)
        tc = time.time() - t0
        reps = 20
        t0 = time.time()
        for _ in range(reps):
            s = vdec(s, ctrl)
        jax.block_until_ready(s)
        dt = (time.time() - t0) / reps
        print(f"N={n:6d}: compile+first {tc:6.1f}s, {dt * 1000:8.2f} ms/decision -> "
              f"{n / dt:12.0f} aircraft-decisions/s ({n * 10 / dt:12.0f} physics steps/s)")


if __name__ == "__main__":
    main()
