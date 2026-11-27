"""The paper network of HHMARL (algorithm/networks.py: PaperBase, EntityAttention, Actor, Critic) in JAX.

Parameters are flat dicts keyed exactly like the PyTorch state dicts (actor: "actor_0.base.fc1.weight", ...;
critic: "base.fc1.weight", ..., "v_out.weight"), so a JAX-trained policy can be written into an HHMARL
checkpoint and evaluated in JSBSim by HHMARL's own code, and v3 checkpoints can be loaded here.
Low-level actors come in two kinds, told apart by their parameters: v3 multi-discrete heads ("actor_0.output.<k>.*")
and v4 diagonal Gaussians (continuous_actions, config set paper4: mean "actor_0.output.*" and a state-independent
"actor_0.log_std").
"""
import jax
import jax.numpy as jnp
import numpy as np

NVEC = (17, 11, 9, 9, 2)
ACT_DIM = 5                 # v4 continuous action: aileron, elevator, rudder, throttle, shoot (raw, the env clips)
SEGMENTS = (17, 13)
HIDDEN = 200
HEADS = 2
LOG_SQRT_2PI = float(np.log(np.sqrt(2.0 * np.pi)))


def _lin(x, p, name, precision=None):
    return jnp.dot(x, p[name + ".weight"].T, precision=precision) + p[name + ".bias"]


def _layer_norm(x, w, b, eps=1e-5):
    mu = jnp.mean(x, -1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, -1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps) * w + b


def entity_attention(p, pre, x, precision=None, segments=SEGMENTS):
    """EntityAttention.forward for one sample x (obs_dim,) -> (HIDDEN,)."""
    L = max(segments)
    toks, start = [], 0
    for n in segments:
        seg = x[start:start + n]
        if n < L:
            seg = jnp.pad(seg, (0, L - n))
        toks.append(seg)
        start += n
    t = jnp.stack(toks)                                                  # (T, L)
    h = _lin(t, p, pre + "embed", precision) + p[pre + "slot"]           # (T, H)
    W, b = p[pre + "mha.in_proj_weight"], p[pre + "mha.in_proj_bias"]
    q = jnp.dot(h, W[:HIDDEN].T, precision=precision) + b[:HIDDEN]
    k = jnp.dot(h, W[HIDDEN:2 * HIDDEN].T, precision=precision) + b[HIDDEN:2 * HIDDEN]
    v = jnp.dot(h, W[2 * HIDDEN:].T, precision=precision) + b[2 * HIDDEN:]
    d = HIDDEN // HEADS
    T = h.shape[0]
    q = q.reshape(T, HEADS, d).transpose(1, 0, 2)
    k = k.reshape(T, HEADS, d).transpose(1, 0, 2)
    v = v.reshape(T, HEADS, d).transpose(1, 0, 2)
    att = jax.nn.softmax(jnp.einsum("htd,hsd->hts", q, k, precision=precision) / jnp.sqrt(d), axis=-1)
    o = jnp.einsum("hts,hsd->htd", att, v, precision=precision).transpose(1, 0, 2).reshape(T, HIDDEN)
    o = _lin(o, p, pre + "mha.out_proj", precision)
    return jnp.mean(o, axis=0)


def paper_base(p, pre, x, precision=None, segments=SEGMENTS):
    x = jnp.clip(jnp.nan_to_num(x, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
    h1 = jnp.tanh(_lin(x, p, pre + "fc1", precision))
    h2 = jnp.tanh(_lin(h1, p, pre + "fc2", precision))
    a = entity_attention(p, pre + "attention.", x, precision, segments)
    z = _layer_norm(h1 + h2 + a, p[pre + "norm.weight"], p[pre + "norm.bias"])
    return _lin(z, p, pre + "out", precision)


def actor_logits(p, obs, precision=None):
    """Logits of the 5 action branches for one observation (30,)."""
    z = paper_base(p, "actor_0.base.", obs, precision)
    return [_lin(z, p, f"actor_0.output.{k}", precision) for k in range(len(NVEC))]


def critic_value(p, state, precision=None, segments=SEGMENTS):
    z = paper_base(p, "base.", state, precision, segments)
    return _lin(z, p, "v_out", precision)[0]


# ------------------------------------------------------------------ commander (Discrete(3) head, own segments)

CMD_SEGMENTS = (12, 10, 10, 10)
AUG_DIM = 6                 # 11-09 (B2): situation token of the commander observation (HierEnv obs_aug)
AUG_SEGMENTS = CMD_SEGMENTS + (AUG_DIM,)


def cmd_segments(p, pre="actor_0."):
    """Observation segments of a commander actor: the paper's four tokens, or five with the situation token (B2), told
    apart by the number of attention slots (static shape information)."""
    return AUG_SEGMENTS if p[pre + "base.attention.slot"].shape[0] == len(AUG_SEGMENTS) else CMD_SEGMENTS


def cmd_n_actions(p, pre="actor_0."):
    """3 options, or 6 (option x target: nearest / second-nearest enemy) for a target-selecting commander (B4, 11-09)."""
    return int(p[pre + "output.weight"].shape[0])


def commander_logits(p, obs, pre="actor_0.", precision=None, segments=None):
    """segments None: from the parameters (cmd_segments); the paper's commanders get CMD_SEGMENTS as before."""
    z = paper_base(p, pre + "base.", obs, precision, cmd_segments(p, pre) if segments is None else segments)
    return _lin(z, p, pre + "output", precision)


def init_commander_actor(key, obs_dim=42, n_actions=3, segments=CMD_SEGMENTS, pre="actor_0."):
    k0, k1 = jax.random.split(key)
    p = _base_params(k0, pre + "base.", obs_dim, segments)
    p[pre + "output.weight"] = _orthogonal(k1, (n_actions, HIDDEN), 0.1)
    p[pre + "output.bias"] = jnp.zeros(n_actions, jnp.float32)
    return p


def md_logits(p, obs, pre="actor_0.", precision=None, segments=SEGMENTS):
    """Logits of the 5 low-level action branches for any observation layout (e.g. the flat FC observation)."""
    z = paper_base(p, pre + "base.", obs, precision, segments)
    return [_lin(z, p, f"{pre}output.{k}", precision) for k in range(len(NVEC))]


def init_md_actor(key, obs_dim, segments, pre="actor_0."):
    k0, k1 = jax.random.split(key)
    p = _base_params(k0, pre + "base.", obs_dim, segments)
    ks = jax.random.split(k1, len(NVEC))
    for k, n in enumerate(NVEC):
        p[f"{pre}output.{k}.weight"] = _orthogonal(ks[k], (n, HIDDEN), 0.1)
        p[f"{pre}output.{k}.bias"] = jnp.zeros(n, jnp.float32)
    return p


def init_commander_critic(key, state_dim=126, segments=CMD_SEGMENTS * 3):
    k0, k1 = jax.random.split(key)
    p = _base_params(k0, "base.", state_dim, segments)
    p["v_out.weight"] = _orthogonal(k1, (1, HIDDEN), 1.0)
    p["v_out.bias"] = jnp.zeros(1, jnp.float32)
    return p


def is_continuous(p, pre="actor_0."):
    """True for a v4 Gaussian low-level actor, False for a v3 multi-discrete one."""
    return pre + "log_std" in p


def actor_mean(p, obs, precision=None):
    """Mean of the v4 Gaussian for one observation (30,) -> (5,). With the "actor_0.tanh_mean" marker (a constant the
    loss never touches) the mean is tanh-bounded to the action range [-1, 1]: with the env clipping the actions, an
    unbounded mean drifts far outside it (bang-bang controls, idle throttle) and the level-2 skills collapsed."""
    z = _lin(paper_base(p, "actor_0.base.", obs, precision), p, "actor_0.output", precision)
    return jnp.tanh(z) if "actor_0.tanh_mean" in p else z


def gauss_mean(p, obs, pre="actor_0.", precision=None, segments=SEGMENTS):
    """Mean of a v4 Gaussian actor for any observation layout (e.g. the flat FC observation of FC-SPO v4); tanh-bounded
    with the "tanh_mean" marker, as actor_mean."""
    z = _lin(paper_base(p, pre + "base.", obs, precision, segments), p, pre + "output", precision)
    return jnp.tanh(z) if pre + "tanh_mean" in p else z


def init_gauss_actor(key, obs_dim, segments, tanh_mean=True, pre="actor_0."):
    """v4 Gaussian actor (as init_actor(continuous=True)) for any observation layout."""
    k0, k1 = jax.random.split(key)
    p = _base_params(k0, pre + "base.", obs_dim, segments)
    p[pre + "output.weight"] = _orthogonal(k1, (ACT_DIM, HIDDEN), 0.1)
    p[pre + "output.bias"] = jnp.zeros(ACT_DIM, jnp.float32)
    p[pre + "log_std"] = jnp.zeros(ACT_DIM, jnp.float32)
    if tanh_mean:
        p[pre + "tanh_mean"] = jnp.ones(1, jnp.float32)
    return p


def _gauss_logp_ent(mean, log_std, action):
    """torch.distributions.Normal(mean, exp(log_std)): log_prob and entropy, summed over the action dims."""
    logp = -((action - mean) ** 2) / (2.0 * jnp.exp(2.0 * log_std)) - log_std - LOG_SQRT_2PI
    return jnp.sum(logp), jnp.sum(0.5 + LOG_SQRT_2PI + log_std)


def sample_actions(p, obs, key, deterministic=False):
    """v3: categorical per branch -> int actions (5,); v4: Gaussian -> raw float actions (5,) (deterministic: the
    mean, as HHMARL runs opponents and skills). Returns (actions, summed log-prob, summed entropy)."""
    if is_continuous(p):
        mean = actor_mean(p, obs)
        log_std = p["actor_0.log_std"]
        a = mean if deterministic else mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape, mean.dtype)
        lp, ent = _gauss_logp_ent(mean, log_std, a)
        return a, lp, ent
    logits = actor_logits(p, obs)
    keys = jax.random.split(key, len(NVEC))
    acts, lps, ents = [], [], []
    for k, lg in enumerate(logits):
        a = jnp.argmax(lg) if deterministic else jax.random.categorical(keys[k], lg)
        logp = jax.nn.log_softmax(lg)
        acts.append(a)
        lps.append(logp[a])
        ents.append(-jnp.sum(jnp.exp(logp) * logp))
    return jnp.stack(acts).astype(jnp.int32), jnp.sum(jnp.stack(lps)), jnp.sum(jnp.stack(ents))


def logprob_entropy(p, obs, action):
    if is_continuous(p):
        return _gauss_logp_ent(actor_mean(p, obs), p["actor_0.log_std"], action)
    logits = actor_logits(p, obs)
    lps, ents = [], []
    for k, lg in enumerate(logits):
        logp = jax.nn.log_softmax(lg)
        lps.append(logp[action[k]])
        ents.append(-jnp.sum(jnp.exp(logp) * logp))
    return jnp.sum(jnp.stack(lps)), jnp.sum(jnp.stack(ents))


# ------------------------------------------------------------------ initialisation (as in networks.py)

def _orthogonal(key, shape, gain):
    return jax.nn.initializers.orthogonal(scale=gain)(key, shape, jnp.float32)


def _base_params(key, pre, in_dim, segments=SEGMENTS):
    ks = jax.random.split(key, 6)
    g = 5.0 / 3.0                                             # calculate_gain("tanh")
    L = max(segments)
    lim = np.sqrt(6.0 / (HIDDEN + 3 * HIDDEN))               # xavier_uniform on in_proj (3H x H)
    bound = 1.0 / np.sqrt(HIDDEN)                            # default Linear init of out_proj
    return {
        pre + "fc1.weight": _orthogonal(ks[0], (HIDDEN, in_dim), g), pre + "fc1.bias": jnp.zeros(HIDDEN, jnp.float32),
        pre + "fc2.weight": _orthogonal(ks[1], (HIDDEN, HIDDEN), g), pre + "fc2.bias": jnp.zeros(HIDDEN, jnp.float32),
        pre + "attention.slot": jnp.zeros((len(segments), HIDDEN), jnp.float32),
        pre + "attention.embed.weight": _orthogonal(ks[2], (HIDDEN, L), 1.0),
        pre + "attention.embed.bias": jnp.zeros(HIDDEN, jnp.float32),
        pre + "attention.mha.in_proj_weight": jax.random.uniform(ks[3], (3 * HIDDEN, HIDDEN), jnp.float32, -lim, lim),
        pre + "attention.mha.in_proj_bias": jnp.zeros(3 * HIDDEN, jnp.float32),
        pre + "attention.mha.out_proj.weight": jax.random.uniform(ks[4], (HIDDEN, HIDDEN), jnp.float32, -bound, bound),
        pre + "attention.mha.out_proj.bias": jnp.zeros(HIDDEN, jnp.float32),
        pre + "norm.weight": jnp.ones(HIDDEN, jnp.float32), pre + "norm.bias": jnp.zeros(HIDDEN, jnp.float32),
        pre + "out.weight": _orthogonal(ks[5], (HIDDEN, HIDDEN), 1.0), pre + "out.bias": jnp.zeros(HIDDEN, jnp.float32),
    }


def init_actor(key, obs_dim=30, continuous=False, tanh_mean=False):
    """continuous (v4): Linear(200, 5) mean head (orthogonal, gain 0.1) and log_std = 0, as Actor in networks.py;
    tanh_mean adds the marker of the tanh-bounded mean (see actor_mean)."""
    k0, k1 = jax.random.split(key)
    p = _base_params(k0, "actor_0.base.", obs_dim)
    if continuous:
        p["actor_0.output.weight"] = _orthogonal(k1, (ACT_DIM, HIDDEN), 0.1)
        p["actor_0.output.bias"] = jnp.zeros(ACT_DIM, jnp.float32)
        p["actor_0.log_std"] = jnp.zeros(ACT_DIM, jnp.float32)
        if tanh_mean:
            p["actor_0.tanh_mean"] = jnp.ones(1, jnp.float32)
        return p
    ks = jax.random.split(k1, len(NVEC))
    for k, n in enumerate(NVEC):
        p[f"actor_0.output.{k}.weight"] = _orthogonal(ks[k], (n, HIDDEN), 0.1)
        p[f"actor_0.output.{k}.bias"] = jnp.zeros(n, jnp.float32)
    return p


def init_critic(key, state_dim=30):
    k0, k1 = jax.random.split(key)
    p = _base_params(k0, "base.", state_dim)
    p["v_out.weight"] = _orthogonal(k1, (1, HIDDEN), 1.0)
    p["v_out.bias"] = jnp.zeros(1, jnp.float32)
    return p


# ------------------------------------------------------------------ HHMARL checkpoint I/O

ARCH = {"actor_hidden_dim": HIDDEN, "actor_num_layers": 1, "use_ReLU": False, "normalize_input": False,
        "init_orthogonal": True, "rnn": False, "rnn_num_layers": 1, "attention": False, "attention_heads": HEADS,
        "shared_policies": True, "net_arch": "paper", "obs_segments": list(SEGMENTS)}


def from_state_dicts(actor_sd, critic_sd=None):
    a = {k: jnp.asarray(np.asarray(v), jnp.float32) for k, v in actor_sd.items()}
    c = None if critic_sd is None else {k: jnp.asarray(np.asarray(v), jnp.float32) for k, v in critic_sd.items()}
    return a, c


def to_numpy(p):
    return {k: np.asarray(v, dtype=np.float32) for k, v in p.items()}
