"""Scripted HHMARL opponents in JAX: BaselineActor (env/base_actor, a 12-128-128 MLP + GRU + 4 argmax heads)
and the L1 / L2 manoeuvre logic of env/models.py (L1maneuverModel, L2maneuverModel)."""
import os

import jax
import jax.numpy as jnp
import numpy as np

from .geo import ao_2d_side, ao_ta_r, in_range_rad

HI = jax.lax.Precision.HIGHEST
ASSET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "baseline_actor.npz")


def load_baseline_actor(path=ASSET):
    d = np.load(path)
    return {k: jnp.asarray(v, dtype=jnp.float32) for k, v in d.items()}


def _ln(x, w, b, eps=1e-5):
    mu = jnp.mean(x, -1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, -1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * w + b


def _lin(x, w, b):
    return jnp.dot(x, w.T, precision=HI) + b


def baseline_actor(params, obs, h):
    """BaselineActor.forward for one aircraft: obs (12,), h (128,) -> (action indices (4,), new h)."""
    x = obs.astype(jnp.float32)
    x = _ln(jax.nn.relu(_lin(x, params["base.mlp.fc.0.weight"], params["base.mlp.fc.0.bias"])),
            params["base.mlp.fc.2.weight"], params["base.mlp.fc.2.bias"])
    x = _ln(jax.nn.relu(_lin(x, params["base.mlp.fc.3.weight"], params["base.mlp.fc.3.bias"])),
            params["base.mlp.fc.5.weight"], params["base.mlp.fc.5.bias"])
    gi = _lin(x, params["rnn.gru.weight_ih_l0"], params["rnn.gru.bias_ih_l0"])
    gh = _lin(h, params["rnn.gru.weight_hh_l0"], params["rnn.gru.bias_hh_l0"])
    H = h.shape[-1]
    r = jax.nn.sigmoid(gi[:H] + gh[:H])
    z = jax.nn.sigmoid(gi[H:2 * H] + gh[H:2 * H])
    n = jnp.tanh(gi[2 * H:] + r * gh[2 * H:])
    h_new = (1.0 - z) * n + z * h
    y = _ln(h_new, params["rnn.norm.weight"], params["rnn.norm.bias"])
    acts = []
    for k in range(4):
        logits = _lin(y, params[f"act.action_outs.{k}.logits_net.weight"], params[f"act.action_outs.{k}.logits_net.bias"])
        acts.append(jnp.argmax(jax.nn.softmax(logits)))
    return jnp.stack(acts), h_new


def shift_action(a):
    """TrackModel.shift_action: [41, 41, 41, 30] indices -> aileron, elevator, rudder in [-1, 1], throttle [0.4, 0.9]."""
    a = a.astype(jnp.float64)
    s3, o3 = 2.0 / 40.0, -1.0
    s4, o4 = 0.5 / 29.0, 0.4
    return jnp.stack([a[0] * s3 + o3, a[1] * s3 + o3, a[2] * s3 + o3, a[3] * s4 + o4])


def track_obs(delta, m):
    """TrackModel.get_obs: delta = (d_alt m, d_heading rad, d_velocity m/s), m = metric reads of the aircraft."""
    return jnp.stack([delta[0] / 1000.0, in_range_rad(delta[1]), delta[2] / 340.0, m["h_m"] / 5000.0,
                      jnp.sin(m["phi"]), jnp.cos(m["phi"]), jnp.sin(m["theta"]), jnp.cos(m["theta"]),
                      m["u"] / 340.0, m["v"] / 340.0, m["w"] / 340.0, m["vc"] / 340.0])


L1_HEADINGS = jnp.array([np.pi / 3, np.pi, -np.pi / 3])


def l1_reset(key):
    k1, k2 = jax.random.split(key)
    turn = jax.random.randint(k1, (), 20, 60)
    return {"step": jnp.asarray(0, jnp.int32), "i": jnp.asarray(0, jnp.int32),
            "rnd_head": jnp.zeros((), jnp.float64), "rnd_vel": jnp.zeros((), jnp.float64),
            "interval": turn.astype(jnp.float64) / 0.1,
            "init_heading": jnp.where(jax.random.bernoulli(k2), 2 * np.pi, 0.0),
            "h": jnp.zeros(128, jnp.float32)}


def l1_action(ms, m, params, key, fixed_offsets=None):
    """L1maneuverModel.get_action (minus the cannon, see l1_wants_fire): returns (controls (4,), new state).
    fixed_offsets=(head, vel) replaces the random altitude / speed offsets (parity tests only)."""
    k1, k2 = jax.random.split(key)
    switch = jnp.remainder(ms["step"].astype(jnp.float64), ms["interval"]) == 0.0
    i = jnp.where(switch, (ms["i"] + 1) % 3, ms["i"])
    if fixed_offsets is None:
        d_head = jax.random.randint(k1, (), -900, 900).astype(jnp.float64)
        d_vel = jax.random.randint(k2, (), -30, 30).astype(jnp.float64)
    else:
        d_head, d_vel = jnp.asarray(float(fixed_offsets[0])), jnp.asarray(float(fixed_offsets[1]))
    rnd_head = jnp.where(switch, d_head, ms["rnd_head"])
    rnd_vel = jnp.where(switch, d_vel, ms["rnd_vel"])
    tgt = L1_HEADINGS[i]
    cur = m["psi"]
    dhead = jnp.where(ms["init_heading"] != 0.0, ms["init_heading"] - tgt - cur, tgt - cur)
    dalt = 6000.0 + rnd_head - m["h_m"]
    dvel = 250.0 + rnd_vel - m["u"]
    obs = track_obs(jnp.stack([dalt, dhead, dvel]), m)
    a, h = baseline_actor(params, obs, ms["h"])
    new = dict(ms, step=ms["step"] + 1, i=i, rnd_head=rnd_head, rnd_vel=rnd_vel, h=h)
    return shift_action(a), new


def l1_wants_fire(ms, key, prob=0.4):
    """`_step % step_interval in range(100, 130)` and a 40 % draw (checked before the step counter moves)."""
    v = jnp.remainder(ms["step"].astype(jnp.float64), ms["interval"])
    in_window = (v == jnp.floor(v)) & (v >= 100.0) & (v <= 129.0)
    return in_window & jax.random.bernoulli(key, prob)


def l2_reset(key):
    k1, k2, k3 = jax.random.split(key, 3)
    return {"rnd_alt": jax.random.uniform(k1, (), jnp.float64, -250.0, 250.0),
            "rnd_head": jax.random.uniform(k2, (), jnp.float64, -25.0, 25.0),
            "rnd_vel": jax.random.uniform(k3, (), jnp.float64, -100.0, 100.0),
            "h": jnp.zeros(128, jnp.float32)}


def l2_action(ms, m, f_own, f_tgt, u_tgt, params):
    """L2maneuverModel.get_action: pursue the target with fixed per-episode offsets."""
    dalt = f_tgt[2] - f_own[2] + ms["rnd_alt"]
    dhead = ao_2d_side(f_own, f_tgt) + jnp.radians(ms["rnd_head"])
    dvel = u_tgt - m["u"] + ms["rnd_vel"]
    obs = track_obs(jnp.stack([dalt, dhead, dvel]), m)
    a, h = baseline_actor(params, obs, ms["h"])
    return shift_action(a), dict(ms, h=h)


def l2_wants_fire(f_own, f_tgt, omega_deg, rmax):
    """L2maneuverModel.check_cannon: |ATA| < omega + 5 deg and range < Rmax + 500 m."""
    ata, _, dist, _ = ao_ta_r(f_own, f_tgt)
    return (jnp.abs(jnp.degrees(ata)) < omega_deg + 5.0) & (dist < rmax + 500.0)
