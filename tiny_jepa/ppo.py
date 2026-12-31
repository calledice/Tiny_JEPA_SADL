"""Pure-NumPy PPO actor-critic for fine-tuning TinyJEPA Snake encoders.

Port of the snake_world_model PPO protocol (``src/ppo.py``) into the
Tiny_JEPA_SADL Snake mainline:

* environment: ``SnakeWorld`` (32x32 canvas, ``grid=8``, ``n_apples=5``,
  fixed non-respawning apples, 4 absolute actions, length-3 snake at the
  board centre heading right).  Episodes are truncated at ``max_steps=120``.
* reward for RL: raw SnakeWorld reward (``+1`` apple, ``-1`` death, else 0)
  plus potential-based shaping ``shaping * (new_potential - old_potential)``
  where ``potential = -min Manhattan distance(head, remaining apples)``
  (0 when no apple remains), matching the source protocol with
  ``shaping=0.2``.
* training layouts: fresh random fixed apple layouts each episode
  (``random_layouts=True``) drawn without replacement from cells outside the
  initial body and at Manhattan distance >= 2 from the board centre, as in
  the source ``sample_layout``.  Curriculum (``curriculum=True``) grows the
  per-episode apple budget 1 -> n_apples over the first 75% of training
  (source: 1 -> 4 apples for n_apples=4).
* held-out evaluation: deterministic argmax policy on the 30 held-out
  layouts of a deterministic 120-layout bank (ids 90..119; ids 0..89 are the
  training half, unused when ``random_layouts=True``).  60 episodes =
  30 layouts x 2, matching the source posthoc evaluation size.

Networks are pure NumPy:

* encoder: a TinyJEPA encoder ``MLP`` (``[1024, 128, 64, 32]`` by default,
  taking ``to_patches(frame)``).  It may be copied from a trained world model
  and fine-tuned, or freshly initialised for the scratch reference.
* actor: 2-layer tanh MLP ``[latent_dim, hidden, n_actions]``, orthogonal
  init (hidden gain sqrt(2), output gain 0.01), zero bias.
* critic: 2-layer tanh MLP ``[latent_dim, hidden, 1]``, orthogonal init
  (hidden gain sqrt(2), output gain 1.0), zero bias.

This module is self-contained: importing it does not change the original
TinyJEPA training/inference paths.
"""

from __future__ import annotations

import math
import random
import time
from collections import deque

import numpy as np

from ._snake import N_ACTIONS, SnakeWorld
from .cnn import CNNEncoderBackbone
from .model import LATENT_DIM, arch_spec, to_patches
from .nn import MLP, Adam, Linear

DEFAULT_GRID = 8
DEFAULT_APPLES = 5
N_LAYOUTS = 120
N_TRAIN_LAYOUTS = 90
N_HELDOUT_LAYOUTS = 30
LAYOUT_BANK_SEED = 20261230
DEFAULT_MAX_STEPS = 120


# --------------------------------------------------------------------- layouts
def _forbidden_body_cells(grid):
    c0 = grid // 2
    return {(c0, c0), (c0, c0 - 1), (c0, c0 - 2)}


def make_layout_bank(n_layouts=N_LAYOUTS, n_apples=DEFAULT_APPLES,
                     grid=DEFAULT_GRID, seed=LAYOUT_BANK_SEED):
    """Deterministic bank of fixed apple layouts (0..89 train, 90..119 held-out).

    Mirrors the source ``_make_layouts``: apples avoid the starting body and
    cells at Manhattan distance < 2 from the board centre.
    """
    rng = random.Random(int(seed))
    c0 = grid // 2
    forbidden = _forbidden_body_cells(grid)
    cells = [(r, c) for r in range(grid) for c in range(grid)
             if (r, c) not in forbidden]
    seen = set()
    layouts = []
    while len(layouts) < n_layouts:
        apples = tuple(sorted(rng.sample(cells, n_apples)))
        if apples in seen:
            continue
        if any(abs(r - c0) + abs(c - c0) < 2 for r, c in apples):
            continue
        seen.add(apples)
        layouts.append(apples)
    return tuple(layouts)


LAYOUT_BANK = make_layout_bank()
TRAIN_LAYOUT_IDS = list(range(N_TRAIN_LAYOUTS))
HELDOUT_LAYOUT_IDS = list(range(N_TRAIN_LAYOUTS, N_LAYOUTS))


def sample_layout(rng, n_apples=DEFAULT_APPLES, grid=DEFAULT_GRID):
    """Sample one fixed apple layout for an episode (no respawn)."""
    c0 = grid // 2
    forbidden = _forbidden_body_cells(grid)
    cells = [(r, c) for r in range(grid) for c in range(grid)
             if (r, c) not in forbidden]
    while True:
        idx = rng.choice(len(cells), size=n_apples, replace=False)
        apples = tuple(sorted(cells[int(i)] for i in idx))
        if not any(abs(r - c0) + abs(c - c0) < 2 for r, c in apples):
            return apples


# ------------------------------------------------------------------- vector env
class VecSnake:
    """Vectorised SnakeWorld episodes with shaping, curriculum and layouts.

    ``step(actions)`` returns ``(obs, rewards, dones, infos)`` where ``obs``
    are the next 32x32 frames (finished environments are auto-reset with a
    new layout, as in the source VecSnake).  ``infos[i]`` carries
    ``win``, ``apples_left``, ``apples_eaten``, ``steps`` and ``done_reason``.
    """

    def __init__(self, n_envs, layout_bank=None, layout_ids=None,
                 grid=DEFAULT_GRID, n_apples=DEFAULT_APPLES,
                 max_steps=DEFAULT_MAX_STEPS, seed=0, shaping=0.0,
                 curriculum=False, random_layouts=False,
                 curriculum_frac=0.75, step_penalty=0.0, win_bonus=0.0):
        self.n_envs = int(n_envs)
        self.layout_bank = LAYOUT_BANK if layout_bank is None else layout_bank
        self.layout_ids = (TRAIN_LAYOUT_IDS if layout_ids is None
                           else list(layout_ids))
        self.grid = int(grid)
        self.n_apples = int(n_apples)
        self.max_steps = int(max_steps)
        self.shaping = float(shaping)
        self.step_penalty = float(step_penalty)
        self.win_bonus = float(win_bonus)
        self.curriculum = bool(curriculum)
        self.random_layouts = bool(random_layouts)
        self.curriculum_frac = float(curriculum_frac)
        self.apple_budget = self.n_apples
        self.rng = np.random.default_rng([int(seed), 2])
        self.envs = [SnakeWorld(grid=self.grid, n_apples=self.n_apples)
                     for _ in range(self.n_envs)]
        self.reset()

    def _next_layout(self):
        if self.random_layouts:
            return sample_layout(self.rng, self.n_apples, self.grid)
        lid = self.layout_ids[int(self.rng.integers(len(self.layout_ids)))]
        return self.layout_bank[int(lid)]

    def _reset_one(self, env):
        layout = self._next_layout()
        env.reset(apples=layout)
        if self.curriculum and self.apple_budget < len(env.apples):
            idx = self.rng.choice(len(env.apples), size=self.apple_budget,
                                  replace=False)
            env.apples = sorted(env.apples[int(i)] for i in idx)
        return env.render()

    def set_progress(self, progress):
        if not self.curriculum:
            return
        p = max(0.0, min(1.0, float(progress) / self.curriculum_frac))
        self.apple_budget = 1 + min(self.n_apples - 1,
                                    int(self.n_apples * p))

    def set_budget(self, budget):
        """Set the per-episode apple budget directly (adaptive curriculum)."""
        if not self.curriculum:
            raise ValueError("set_budget requires curriculum=True")
        self.apple_budget = max(1, min(int(self.n_apples), int(budget)))

    def reset(self):
        return np.stack([self._reset_one(env) for env in self.envs])

    def step(self, actions):
        obs, rewards, dones, infos = [], [], [], []
        for i, (env, action) in enumerate(zip(self.envs, actions)):
            old_potential = (-min(abs(env.head[0] - r) + abs(env.head[1] - c)
                                  for r, c in env.apples)
                             if env.apples else 0.0)
            eaten_before = env.apples_eaten
            _, reward = env.step(int(action))
            done = bool(env.done or env.steps >= self.max_steps)
            ate = env.apples_eaten > eaten_before
            death = env.done_reason in ("wall", "self")
            win = env.done_reason == "all_apples"
            raw = float(reward)
            if not ate and not death:
                raw -= self.step_penalty
            if win:
                raw += self.win_bonus
            if self.shaping and env.apples:
                new_potential = -min(
                    abs(env.head[0] - r) + abs(env.head[1] - c)
                    for r, c in env.apples)
            else:
                new_potential = 0.0
            reward = raw + self.shaping * (new_potential - old_potential)
            info = {
                "win": bool(env.done_reason == "all_apples"),
                "apples_left": int(len(env.apples)),
                "apples_eaten": int(env.apples_eaten),
                "steps": int(env.steps),
                "done_reason": env.done_reason,
            }
            if done:
                obs.append(self._reset_one(env))
            else:
                obs.append(env.render())
            rewards.append(reward)
            dones.append(1.0 if done else 0.0)
            infos.append(info)
        return (np.stack(obs).astype(np.float32),
                np.asarray(rewards, dtype=np.float32),
                np.asarray(dones, dtype=np.float32), infos)


# ------------------------------------------------------------------ networks
def _orthogonal(out_dim, in_dim, rng, gain=1.0):
    """PyTorch-equivalent orthogonal init for a Linear weight (out, in)."""
    rows, cols = int(out_dim), int(in_dim)
    a = rng.standard_normal((rows, cols))
    if rows < cols:
        a = a.T
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    ph = np.where(d < 0, -1.0, 1.0)
    q = q * ph[None, :]
    if rows < cols:
        q = q.T
    return (q * gain).astype(np.float32)


class TanhMLP:
    """Linear-tanh-Linear MLP with orthogonal init and analytic gradients."""

    def __init__(self, sizes, rng, hidden_gain=math.sqrt(2.0), out_gain=1.0):
        sizes = [int(s) for s in sizes]
        if len(sizes) != 3:
            raise ValueError(f"TanhMLP expects 3 sizes, got {sizes}")
        self.sizes = sizes
        self.layers = [Linear(sizes[0], sizes[1], rng),
                       Linear(sizes[1], sizes[2], rng)]
        # _orthogonal returns a PyTorch-layout (out, in) weight; Linear.W is
        # (in, out), hence the transpose.
        self.layers[0].W[:] = _orthogonal(sizes[1], sizes[0], rng,
                                          hidden_gain).T
        self.layers[0].b[:] = 0.0
        self.layers[1].W[:] = _orthogonal(sizes[2], sizes[1], rng,
                                          out_gain).T
        self.layers[1].b[:] = 0.0
        self._act = None

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        pre = self.layers[0].forward(x)
        act = np.tanh(pre)
        self._act = act
        return self.layers[1].forward(act)

    def backward(self, g):
        g = np.asarray(g, dtype=np.float32)
        g = self.layers[1].backward(g)
        g = g * (1.0 - self._act * self._act)
        return self.layers[0].backward(g)

    def params_and_grads(self):
        return ([(layer.W, layer.gW) for layer in self.layers]
                + [(layer.b, layer.gb) for layer in self.layers])


def _scratch_encoder(latent_dim=LATENT_DIM, n_actions=N_ACTIONS,
                     capacity="default", seed=0, architecture="mlp",
                     encoder_dim=128):
    if architecture == "cnn":
        return CNNEncoderBackbone(encoder_dim=int(encoder_dim),
                                  seed=int(seed))
    if architecture != "mlp":
        raise ValueError(
            f"architecture must be 'mlp' or 'cnn', got {architecture!r}")
    sizes = arch_spec(capacity, latent_dim, n_actions)["enc"]
    return MLP(sizes, seed=int(seed))


def encoder_from_world_model(model):
    """Copy a trained TinyJEPA encoder into a fresh policy encoder.

    For ``architecture="mlp"`` the encoder is copied into a fresh
    :class:`~tiny_jepa.nn.MLP` (no aliasing).  For ``architecture="cnn"`` this
    returns a :class:`~tiny_jepa.cnn.CNNEncoderBackbone` that produces ``H``
    and contains only the convolutional trunk: the JEPA projector stays out
    of PPO, so control probes the representation SADL actually regularizes
    and PPO fine-tuning cannot silently update the projector.  All returned
    encoders expose ``sizes``, ``forward(patches)``, ``backward(grad)`` and
    ``params_and_grads()`` as consumed by :class:`ActorCritic`.
    """
    src = model.nets["enc"]
    if getattr(model, "architecture", "mlp") == "cnn":
        return CNNEncoderBackbone.from_cnn_encoder(src)
    enc = MLP(list(src.sizes), seed=0)
    enc.load_parameters(src.parameters())
    return enc


def _log_softmax(logits):
    m = np.max(logits, axis=1, keepdims=True)
    shifted = logits - m
    lse = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return shifted - lse


def _sample_categorical(logits, rng):
    logp = _log_softmax(logits)
    cdf = np.cumsum(np.exp(logp), axis=1)
    u = rng.random(logits.shape[0]).astype(np.float32)
    a = (cdf < u[:, None]).sum(axis=1)
    return np.minimum(a, logits.shape[1] - 1).astype(np.int64)


class ActorCritic:
    """Tanh actor-critic consuming a JEPA encoder output.

    The CNN path consumes the encoder trunk's ``H`` representation; the MLP
    path consumes the encoder's output latent.  ``encoder_trainable=False``
    keeps the encoder frozen: it is excluded from ``parameters_list()`` and
    its backward pass is skipped by :func:`ppo_loss_and_grads`.
    """

    def __init__(self, encoder, n_actions=N_ACTIONS, hidden=128, seed=0,
                 encoder_trainable=True):
        self.encoder = encoder
        self.encoder_trainable = bool(encoder_trainable)
        self.latent_dim = int(encoder.sizes[-1])
        self.n_actions = int(n_actions)
        self.hidden = int(hidden)
        rng = np.random.default_rng([int(seed), 1001])
        self.actor = TanhMLP([self.latent_dim, self.hidden, self.n_actions],
                             rng, out_gain=0.01)
        self.critic = TanhMLP([self.latent_dim, self.hidden, 1],
                              rng, out_gain=1.0)

    def forward(self, frames):
        """frames (B,32,32) -> (logits (B,A), values (B,), z (B,D))."""
        patches = to_patches(np.asarray(frames, dtype=np.float32))
        z = self.encoder.forward(patches)
        logits = self.actor.forward(z)
        values = self.critic.forward(z)[:, 0]
        return logits, values, z

    def act(self, frames, rng=None, deterministic=False):
        logits, values, _ = self.forward(frames)
        logp_all = _log_softmax(logits)
        if deterministic:
            actions = np.argmax(logits, axis=1).astype(np.int64)
        else:
            if rng is None:
                raise ValueError("rng required for stochastic actions")
            actions = _sample_categorical(logits, rng)
        idx = np.arange(actions.shape[0])
        logp = logp_all[idx, actions]
        return actions, logp.astype(np.float32), values.astype(np.float32)

    def parameters_list(self):
        """Trainable (param, grad) pairs: actor, critic, optional encoder."""
        params = (self.actor.params_and_grads()
                  + self.critic.params_and_grads())
        if self.encoder_trainable:
            params += self.encoder.params_and_grads()
        return params


def _clip_global_norm(grads, max_norm):
    total = float(sum(float((g ** 2).sum()) for g in grads)) ** 0.5
    if max_norm is not None and total > max_norm:
        s = max_norm / (total + 1e-8)
        for g in grads:
            g *= s
    return total


# ------------------------------------------------------------------ PPO loss
def ppo_loss_and_grads(ac, frames, actions, old_logp, advantages, returns,
                       clip=0.2, vf_coef=0.5, ent_coef=0.003):
    """Compute the clipped-PPO loss and write analytic gradients via backward.

    Gradient conventions match ``torch.mean`` losses: per-sample upstream
    gradients are divided by the minibatch size B.  Returns a stats dict.
    """
    frames = np.asarray(frames, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.int64)
    old_logp = np.asarray(old_logp, dtype=np.float32)
    advantages = np.asarray(advantages, dtype=np.float32)
    returns = np.asarray(returns, dtype=np.float32)
    B = int(actions.shape[0])
    if B == 0:
        raise ValueError("empty minibatch")

    logits, values, _ = ac.forward(frames)
    logp_all = _log_softmax(logits)
    idx = np.arange(B)
    new_logp = logp_all[idx, actions]
    ratio = np.exp(new_logp - old_logp).astype(np.float32)
    surr1 = ratio * advantages
    clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
    surr2 = clipped * advantages
    use_unclipped = surr1 <= surr2
    pg_loss = float(-np.mean(np.minimum(surr1, surr2)))
    v_loss = float(0.5 * np.mean((values - returns) ** 2))
    probs = np.exp(logp_all)
    entropy_per = -np.sum(probs * logp_all, axis=1)
    entropy = float(np.mean(entropy_per))
    loss = pg_loss + vf_coef * v_loss - ent_coef * entropy

    # d(pg_loss)/d(logits): mean over B of -A*ratio on the unclipped branch.
    coef = np.where(use_unclipped, -advantages * ratio, 0.0) / B
    onehot = np.zeros_like(probs)
    onehot[idx, actions] = 1.0
    g_logits_pg = coef[:, None] * (onehot - probs)
    # d(entropy)/d(logits_k) = -p_k (log p_k + H).
    dH_dlogits = -probs * (logp_all + entropy_per[:, None])
    g_logits = (g_logits_pg - (ent_coef / B) * dH_dlogits).astype(np.float32)
    g_values = (vf_coef * (values - returns) / B).astype(np.float32)

    g_z_actor = ac.actor.backward(g_logits)
    g_z_critic = ac.critic.backward(g_values[:, None])
    if getattr(ac, "encoder_trainable", True):
        ac.encoder.backward((g_z_actor + g_z_critic).astype(np.float32))
    return {
        "loss": float(loss),
        "pg_loss": pg_loss,
        "v_loss": v_loss,
        "entropy": entropy,
        "clip_frac": float(np.mean(np.abs(ratio - 1.0) > clip)),
        "ratio_mean": float(np.mean(ratio)),
    }


def compute_gae(rewards, values, dones, last_values, gamma=0.995,
                gae_lambda=0.95):
    """Generalised advantage estimation over a rollout buffer.

    ``rewards``, ``values``, ``dones``: (rollout, n_envs); ``last_values``:
    (n_envs,) bootstrap value of the observation after the rollout.  Returns
    ``(advantages, returns)`` with ``returns = advantages + values``.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    last_values = np.asarray(last_values, dtype=np.float32)
    rollout = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last_gae = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(rollout)):
        next_val = last_values if t == rollout - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * nonterminal - values[t]
        last_gae = (delta + gamma * gae_lambda * nonterminal * last_gae)
        adv[t] = last_gae
    return adv, adv + values


# ---------------------------------------------------------------- evaluation
def evaluate_policy(ac, layout_ids=None, n_episodes=60,
                    max_steps=DEFAULT_MAX_STEPS, layout_bank=None,
                    grid=DEFAULT_GRID, n_apples=DEFAULT_APPLES, seed=0):
    """Deterministic-argmax evaluation on fixed held-out layouts.

    ``n_episodes=60`` over the 30 held-out layouts evaluates each layout
    twice (deterministic, so outcomes repeat).  Returns mean metrics:
    success_rate (all apples eaten), apples_eaten, return (raw SnakeWorld
    reward, no shaping) and length (steps).
    """
    bank = LAYOUT_BANK if layout_bank is None else layout_bank
    ids = (HELDOUT_LAYOUT_IDS if layout_ids is None else list(layout_ids))
    if len(ids) == 0:
        raise ValueError("layout_ids must not be empty")
    envs, frames = [], []
    for i in range(int(n_episodes)):
        apples = bank[int(ids[i % len(ids)])]
        env = SnakeWorld(seed=int(seed) * 100000 + i, grid=grid,
                         n_apples=n_apples, apples=apples)
        envs.append(env)
        frames.append(env.render())
    n = int(n_episodes)
    rets = np.zeros(n, dtype=np.float64)
    lengths = np.zeros(n, dtype=np.int64)
    eaten = np.zeros(n, dtype=np.int64)
    wins = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    for _ in range(int(max_steps)):
        act_idx = np.nonzero(active)[0]
        if act_idx.size == 0:
            break
        obs = np.stack([frames[i] for i in act_idx])
        actions = ac.act(obs, deterministic=True)[0]
        for j, i in enumerate(act_idx):
            env = envs[i]
            frame, reward = env.step(int(actions[j]))
            rets[i] += float(reward)
            if env.done or env.steps >= max_steps:
                active[i] = False
                lengths[i] = env.steps
                eaten[i] = env.apples_eaten
                wins[i] = float(env.done_reason == "all_apples")
            else:
                frames[i] = frame
    return {
        "success_rate": float(np.mean(wins)),
        "apples_eaten": float(np.mean(eaten)),
        "return": float(np.mean(rets)),
        "length": float(np.mean(lengths)),
        "n_episodes": n,
    }


# -------------------------------------------------------------------- training
def train_ppo(encoder, seed=0, steps=245760, n_envs=32, rollout=256,
              epochs=4, minibatch=256, lr=5e-4, encoder_lr=None,
              gamma=0.995, gae_lambda=0.95, clip=0.2, vf_coef=0.5,
              ent_coef=0.003, max_grad=0.5, shaping=0.2, curriculum=True,
              adaptive_curriculum=False, curriculum_threshold=0.8,
              curriculum_window=200, curriculum_min_steps=24576,
              random_layouts=True, step_penalty=0.0, win_bonus=0.0,
              max_steps=DEFAULT_MAX_STEPS,
              head_hidden=128, n_actions=N_ACTIONS, grid=DEFAULT_GRID,
              n_apples=DEFAULT_APPLES, layout_bank=None, layout_ids=None,
              eval_every_updates=4, eval_episodes=60, eval_layouts=None,
              eval_seed=None, log_fn=None, history=None,
              freeze_encoder=False):
    """Train an ActorCritic with PPO on SnakeWorld.

    Defaults match snake_world_model's final PPO run (30 updates of
    256x32 = 8192 transitions, 245,760 env steps; lr 5e-4 for heads,
    encoder_lr 1e-4 for fine-tuning; Adam eps 1e-5; global grad-norm clip
    0.5; shaping 0.2; curriculum + random layouts; eval every 4 updates).
    Pass ``encoder_lr=None`` to train all parameters at ``lr`` (scratch
    reference).  ``freeze_encoder=True`` removes the encoder from the
    optimizer and skips its backward pass, training only the actor and critic
    on the fixed pretrained representation; the encoder parameters remain
    bitwise unchanged.  ``eval_seed`` is accepted for interface parity;
    evaluation is deterministic so it does not affect outcomes.  Rewards are raw env
    reward plus ``shaping``; the optional ``step_penalty`` (subtracted on
    non-eating, non-death steps) and ``win_bonus`` (added on a win) mirror
    the source env's reward terms and default to off.  With
    ``adaptive_curriculum=True`` the 1..n apple curriculum advances only
    after recent training episodes reach ``curriculum_threshold`` win rate
    over ``curriculum_window`` episodes and at least
    ``curriculum_min_steps`` steps were spent at the current budget (the
    source's fixed-progress schedule does not fit the local MLP encoder,
    see protocol.md).
    """
    bank = LAYOUT_BANK if layout_bank is None else layout_bank
    eval_layout_ids = (HELDOUT_LAYOUT_IDS if eval_layouts is None
                       else list(eval_layouts))
    total_batch = int(rollout) * int(n_envs)
    n_updates = int(steps) // total_batch
    if n_updates < 1:
        raise ValueError(
            f"steps={steps} smaller than rollout*n_envs={total_batch}")
    enc_lr = lr if encoder_lr is None else float(encoder_lr)
    ac = ActorCritic(encoder, n_actions=n_actions, hidden=head_hidden,
                     seed=seed, encoder_trainable=not bool(freeze_encoder))
    head_opt = Adam(ac.actor.params_and_grads() + ac.critic.params_and_grads(),
                    lr=float(lr), eps=1e-5)
    enc_opt = (None if freeze_encoder else
               Adam(ac.encoder.params_and_grads(), lr=enc_lr, eps=1e-5))
    policy_rng = np.random.default_rng([int(seed), 0])
    adaptive_curriculum = bool(adaptive_curriculum)
    if adaptive_curriculum:
        curriculum = True
    venv = VecSnake(n_envs, layout_bank=bank, layout_ids=layout_ids,
                    grid=grid, n_apples=n_apples,
                    max_steps=max_steps, seed=seed, shaping=shaping,
                    curriculum=curriculum, random_layouts=random_layouts,
                    step_penalty=step_penalty, win_bonus=win_bonus)
    if adaptive_curriculum:
        venv.set_budget(1)
    obs = venv.reset()
    if history is None:
        history = {}
    history.setdefault("train", [])
    history.setdefault("eval", [])
    history.setdefault("curriculum", [])
    history["config"] = {
        "seed": int(seed), "steps": int(steps), "n_envs": int(n_envs),
        "rollout": int(rollout), "epochs": int(epochs),
        "minibatch": int(minibatch), "lr": float(lr),
        "encoder_lr": None if encoder_lr is None else float(encoder_lr),
        "freeze_encoder": bool(freeze_encoder),
        "encoder_trainable": not bool(freeze_encoder),
        "gamma": float(gamma), "gae_lambda": float(gae_lambda),
        "clip": float(clip), "vf_coef": float(vf_coef),
        "ent_coef": float(ent_coef), "max_grad": float(max_grad),
        "shaping": float(shaping), "curriculum": bool(curriculum),
        "adaptive_curriculum": adaptive_curriculum,
        "curriculum_threshold": float(curriculum_threshold),
        "curriculum_window": int(curriculum_window),
        "curriculum_min_steps": int(curriculum_min_steps),
        "random_layouts": bool(random_layouts),
        "step_penalty": float(step_penalty),
        "win_bonus": float(win_bonus),
        "max_steps": int(max_steps), "head_hidden": int(head_hidden),
        "grid": int(grid), "n_apples": int(n_apples),
        "layout_ids": None if layout_ids is None else [int(x) for x in layout_ids],
        "n_updates": int(n_updates),
        "eval_every_updates": eval_every_updates,
        "eval_episodes": int(eval_episodes),
        "eval_layouts": [int(x) for x in eval_layout_ids],
    }
    t0 = time.time()
    global_step = 0
    last_eval = None
    window_outcomes = deque(maxlen=int(curriculum_window))
    budget = 1 if adaptive_curriculum else None
    last_promotion_step = 0
    if adaptive_curriculum:
        history["curriculum"].append(
            {"global_step": 0, "budget": 1})

    for update in range(n_updates):
        if adaptive_curriculum:
            venv.set_budget(budget)
        else:
            venv.set_progress(global_step / max(1, int(steps)))
        obs_buf = np.zeros((rollout, n_envs, 32, 32), dtype=np.float32)
        act_buf = np.zeros((rollout, n_envs), dtype=np.int64)
        logp_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        rew_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        done_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        val_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        win_count = 0.0
        episode_count = 0.0
        for t in range(rollout):
            actions, logp, values = ac.act(obs, rng=policy_rng)
            nobs, rewards, dones, infos = venv.step(actions)
            obs_buf[t] = obs
            act_buf[t] = actions
            logp_buf[t] = logp
            rew_buf[t] = rewards
            done_buf[t] = dones
            val_buf[t] = values
            for d, info in zip(dones, infos):
                if d:
                    episode_count += 1.0
                    win_count += float(info["win"])
                    if adaptive_curriculum:
                        window_outcomes.append(1.0 if info["win"] else 0.0)
            obs = nobs
            global_step += int(n_envs)
        if adaptive_curriculum and budget < n_apples:
            if (len(window_outcomes) >= int(curriculum_window)
                    and float(np.mean(window_outcomes)) >= float(curriculum_threshold)
                    and global_step - last_promotion_step >= int(curriculum_min_steps)):
                budget += 1
                last_promotion_step = global_step
                window_outcomes.clear()
                history["curriculum"].append(
                    {"global_step": int(global_step), "budget": int(budget)})
                if log_fn is not None:
                    log_fn(f"[ppo seed={seed}] CURRICULUM step {global_step} "
                           f"budget -> {budget}")
        _, last_val, _ = ac.forward(obs)
        last_val = last_val.astype(np.float32)

        adv, ret = compute_gae(rew_buf, val_buf, done_buf, last_val,
                               gamma=gamma, gae_lambda=gae_lambda)

        b_frames = obs_buf.reshape(-1, 32, 32)
        b_act = act_buf.reshape(-1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        n = b_frames.shape[0]

        pg_losses, v_losses, ent_vals, clip_fracs, losses = [], [], [], [], []
        for _ in range(int(epochs)):
            perm = policy_rng.permutation(n)
            for start in range(0, n, int(minibatch)):
                mb = perm[start:start + int(minibatch)]
                stats = ppo_loss_and_grads(
                    ac, b_frames[mb], b_act[mb], b_logp[mb], b_adv[mb],
                    b_ret[mb], clip=clip, vf_coef=vf_coef, ent_coef=ent_coef)
                grads = [g for _, g in ac.parameters_list()]
                _clip_global_norm(grads, max_grad)
                head_opt.step()
                if enc_opt is not None:
                    enc_opt.step()
                losses.append(stats["loss"])
                pg_losses.append(stats["pg_loss"])
                v_losses.append(stats["v_loss"])
                ent_vals.append(stats["entropy"])
                clip_fracs.append(stats["clip_frac"])

        train_stats = {
            "update": int(update),
            "global_step": int(global_step),
            "loss": float(np.mean(losses)),
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(ent_vals)),
            "clip_frac": float(np.mean(clip_fracs)),
            "train_win_rate": float(win_count / max(1.0, episode_count)),
            "apple_budget": int(budget if adaptive_curriculum else venv.apple_budget),
            "episodes": int(episode_count),
            "wall_time": float(time.time() - t0),
        }
        history["train"].append(train_stats)
        if log_fn is not None:
            log_fn(
                f"[ppo seed={seed}] step {global_step} "
                f"pg {train_stats['pg_loss']:.4f} "
                f"v {train_stats['v_loss']:.3f} "
                f"ent {train_stats['entropy']:.3f} "
                f"win {train_stats['train_win_rate']:.3f} "
                f"eps {train_stats['episodes']}")

        if eval_every_updates and (
                (update + 1) % int(eval_every_updates) == 0
                or update + 1 == n_updates):
            ev = evaluate_policy(
                ac, layout_ids=eval_layout_ids,
                n_episodes=eval_episodes, max_steps=max_steps,
                layout_bank=bank, grid=grid, n_apples=n_apples,
                seed=int(seed if eval_seed is None else eval_seed))
            ev["global_step"] = int(global_step)
            ev["wall_time"] = float(time.time() - t0)
            history["eval"].append(ev)
            last_eval = ev
            if log_fn is not None:
                log_fn(
                    f"[ppo seed={seed}] EVAL step {global_step} "
                    f"win {ev['success_rate']:.3f} "
                    f"apples {ev['apples_eaten']:.2f} "
                    f"len {ev['length']:.1f}")

    return {
        "actor_critic": ac,
        "history": history,
        "final_eval": last_eval,
        "n_updates": int(n_updates),
        "global_steps": int(global_step),
        "wall_time_sec": float(time.time() - t0),
    }
