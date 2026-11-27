import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HH = os.path.join(os.path.dirname(ROOT), "HHMARL_AirCombat")
sys.path.insert(0, ROOT); sys.path.insert(1, HH)
import jax, jax.numpy as jnp, torch
from algorithm.networks import load_actors_from_checkpoint, build_actor_critic, actor_args_from_checkpoint
from s2s import policy as P
ck = torch.load(os.path.join(HH, "runs_spec2/hier_spec_f16_A4_maspo/checkpoint.pt"), map_location="cpu", weights_only=False)
a_args, actors = load_actors_from_checkpoint(ck, 42, ("discrete", 3), ["f16", "A4", "f16"])
args = actor_args_from_checkpoint(ck); args.critic_hidden_dim = 200; args.state_segments = [12, 10, 10, 10] * 3; args.normalize_popart = False
_, critic = build_actor_critic(args, 42, ("discrete", 3), 126, 3, torch.device("cpu"), agent_groups=[0, 1, 0])
critic.load_state_dict(ck["critic_state_dict"]); critic.eval()
pa = {k: jnp.asarray(v.numpy()) for k, v in ck["actors_state_dict"].items()}
pc = {k: jnp.asarray(v.numpy()) for k, v in ck["critic_state_dict"].items()}
X = np.random.default_rng(0).normal(0, 0.6, (128, 42)).astype(np.float32)
S = np.random.default_rng(1).normal(0, 0.6, (128, 126)).astype(np.float32)
hi = jax.lax.Precision.HIGHEST
for g, key in ((0, "actor_0"), (1, "actor_1")):
    with torch.no_grad():
        tl = actors[key].output(actors[key].base(torch.as_tensor(X))).numpy()
    jl = np.asarray(jax.vmap(lambda o: P.commander_logits(pa, o, key + ".", hi))(jnp.asarray(X)))
    print(key, "max logit diff", np.abs(jl - tl).max())
with torch.no_grad():
    tv = critic(torch.as_tensor(S))[0].numpy()[:, 0]
jv = np.asarray(jax.vmap(lambda o: P.critic_value(pc, o, hi, (12, 10, 10, 10) * 3))(jnp.asarray(S)))
print("critic max diff", np.abs(jv - tv).max())
