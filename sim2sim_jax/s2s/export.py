"""Write JAX-trained parameters as an HHMARL checkpoint (runs/<name>/checkpoint.pt) so HHMARL's own loaders
(env.utils.load_pretrained_actors + algorithm.networks.load_actors_from_checkpoint) can run the policy in
JSBSim, e.g. as an evaluation policy, an L3/L4 opponent or a commander's skill.
usage: python -m s2s.export <jax_run_dir> <out_runs_dir> <run_name>
"""
import json
import os
import sys

import numpy as np


def export(jax_run_dir, out_runs_dir, run_name):
    import torch
    a = dict(np.load(os.path.join(jax_run_dir, "params_actor.npz")))
    c = dict(np.load(os.path.join(jax_run_dir, "params_critic.npz")))
    meta = json.load(open(os.path.join(jax_run_dir, "meta.json")))
    ckpt = {
        "step": int(meta["step"]),
        "actors_state_dict": {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in a.items()},
        "critic_state_dict": {k: torch.from_numpy(np.asarray(v, np.float32)) for k, v in c.items()},
        "actor_optimizer_state_dict": {}, "critic_optimizer_state_dict": {}, "value_normalizer_state_dict": None,
        "arch": meta["arch"], "agent_models": [meta["model"]], "agent_groups": None,
        "algorithm": meta["algorithm"], "task": meta["task"], "kl_coef": meta.get("kl_coef", 0.0),
        "sim2sim": {"trained_in": "jax", "source": os.path.abspath(jax_run_dir)},
    }
    d = os.path.join(out_runs_dir, run_name)
    os.makedirs(d, exist_ok=True)
    torch.save(ckpt, os.path.join(d, "checkpoint.pt"))
    return os.path.join(d, "checkpoint.pt")


if __name__ == "__main__":
    print(export(*sys.argv[1:4]))
