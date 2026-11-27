import os, sys, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import jax, jax.numpy as jnp, numpy as np, jsbsim
from s2s.train import Trainer
from s2s import policy as P
E, T, MB, EP = [int(x) for x in sys.argv[1:5]]
cfg = argparse.Namespace(task="cannon", level=1, model="f16", algo="spo", num_envs=E, rollout=T, minibatch=MB, epochs=EP,
    gamma=0.995, lam=0.95, eps=0.25, vf_coef=0.9, vf_clip=10.0, lr0=1e-4)
tr = Trainer(cfg, os.path.dirname(jsbsim.__file__))
pa, pc = P.init_actor(jax.random.PRNGKey(0)), P.init_critic(jax.random.PRNGKey(1))
oa, oc = tr.opt.init(pa), tr.opt.init(pc)
st, ob = tr._reset_v(jax.random.split(jax.random.PRNGKey(2), E))
for rep in range(3):
    t0 = time.time(); st, ob, traj, lv = tr._rollout(pa, pc, st, ob, jax.random.PRNGKey(rep)); jax.block_until_ready(lv); t1 = time.time()
    adv, ret = tr._gae(traj, lv); pa, pc, oa, oc, m = tr._train_epochs(pa, pc, oa, oc, traj, adv, ret, jax.random.PRNGKey(9), 0.05, 0.2, 1e-4); jax.block_until_ready(m); t2 = time.time()
    print(f"E={E} T={T} mb={MB} ep={EP}: rollout {t1-t0:.3f}s update {t2-t1:.3f}s -> {E*T/(t2-t0):,.0f} steps/s")
