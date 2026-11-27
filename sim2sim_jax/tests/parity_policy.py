"""JAX paper network vs HHMARL's PyTorch Actor/Critic on the v3 cannon_L1 checkpoint."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
sys.path.insert(0, ROOT); sys.path.insert(1, HH)
os.environ["HHMARL_RUNS_DIR"] = os.path.join(HH, "runs_spec3")
import jax, jax.numpy as jnp, torch
from algorithm.networks import load_actors_from_checkpoint, build_actor_critic, actor_args_from_checkpoint
from env.utils import load_pretrained_actors
from s2s import policy as P
ck = load_pretrained_actors(sys.argv[1] if len(sys.argv) > 1 else "cannon_L1_f16")
a_args, actors = load_actors_from_checkpoint(ck, 30, ("multi_discrete", list(P.NVEC)), ["f16"])
args = actor_args_from_checkpoint(ck); args.critic_hidden_dim = 200; args.state_segments = [17, 13]; args.normalize_popart = False
_, critic = build_actor_critic(args, 30, ("multi_discrete", list(P.NVEC)), 30, 1, torch.device("cpu"))
critic.load_state_dict(ck["critic_state_dict"]); critic.eval()
pa, pc = P.from_state_dicts(ck["actors_state_dict"], ck["critic_state_dict"])
rng = np.random.default_rng(0)
X = rng.normal(0, 0.7, (256, 30)).astype(np.float32)
with torch.no_grad():
    z = actors["actor_0"].base(torch.as_tensor(X))
    tl = [h(z).numpy() for h in actors["actor_0"].output]
    tv = critic(torch.as_tensor(X))[0].numpy()[:, 0]
hi = jax.lax.Precision.HIGHEST
jl = jax.vmap(lambda o: P.actor_logits(pa, o, hi))(jnp.asarray(X))
jv = jax.vmap(lambda o: P.critic_value(pc, o, hi))(jnp.asarray(X))
for k in range(5):
    print(f"branch {k}: max |logit diff| {np.max(np.abs(np.asarray(jl[k]) - tl[k])):.2e}, argmax agree {np.mean(np.argmax(np.asarray(jl[k]),1)==np.argmax(tl[k],1)):.3f}")
print(f"value: max |diff| {np.max(np.abs(np.asarray(jv) - tv)):.2e}")
