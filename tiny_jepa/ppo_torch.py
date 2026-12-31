"""Optional PyTorch/GPU PPO backend for long-budget control experiments.

The pure-NumPy PPO in :mod:`tiny_jepa.ppo` remains the default and the
reference implementation.  This module provides an optional accelerated
backend for the same SnakeWorld environment, encoder, PPO objective and
evaluation protocol.  It exists because the reference 245,760-step PPO recipe
is impractical for multi-seed / multi-arm experiments in pure NumPy.

Encoder inputs are raw ``(B, 32, 32)`` frames (the same images rendered by
``SnakeWorld``); outputs are the H representation of the CNN trunk (projector
is excluded, exactly like :class:`tiny_jepa.cnn.CNNEncoderBackbone`).
"""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._snake import SnakeWorld
from .cnn import CNNEncoderBackbone
from .ppo import (
    DEFAULT_APPLES,
    DEFAULT_GRID,
    DEFAULT_MAX_STEPS,
    HELDOUT_LAYOUT_IDS,
    LAYOUT_BANK,
    N_ACTIONS,
    TanhMLP,
    _log_softmax,
    _sample_categorical,
    compute_gae,
    evaluate_policy,
    VecSnake,
)


class TorchCNNEncoder(nn.Module):
    """PyTorch replica of :class:`CNNEncoderBackbone` (H only)."""

    def __init__(self, encoder_dim=128, conv_channels=(32, 64, 96),
                 groups=(4, 8, 8), norm_eps=1e-5):
        super().__init__()
        self.encoder_dim = int(encoder_dim)
        self.conv_channels = tuple(int(c) for c in conv_channels)
        self.groups = tuple(int(g) for g in groups)
        self.norm_eps = float(norm_eps)
        if len(self.conv_channels) != 3 or len(self.groups) != 3:
            raise ValueError("TorchCNNEncoder expects 3 conv stages")
        c1, c2, c3 = self.conv_channels
        g1, g2, g3 = self.groups
        self.conv1 = nn.Conv2d(1, c1, 3, stride=1, padding=1)
        self.gn1 = nn.GroupNorm(g1, c1, eps=self.norm_eps)
        self.conv2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.gn2 = nn.GroupNorm(g2, c2, eps=self.norm_eps)
        self.conv3 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.gn3 = nn.GroupNorm(g3, c3, eps=self.norm_eps)
        self.fc = nn.Linear(c3, self.encoder_dim)
        self.ln_h = nn.LayerNorm(self.encoder_dim, eps=self.norm_eps)

    def forward(self, frames):
        if frames.ndim == 3:
            frames = frames.unsqueeze(1)
        x = torch.relu(self.gn1(self.conv1(frames)))
        x = torch.relu(self.gn2(self.conv2(x)))
        x = torch.relu(self.gn3(self.conv3(x)))
        x = x.mean(dim=(2, 3))
        return self.ln_h(self.fc(x))

    @classmethod
    def from_numpy_backbone(cls, backbone, device="cpu"):
        if not isinstance(backbone, CNNEncoderBackbone):
            raise TypeError(
                "from_numpy_backbone expects CNNEncoderBackbone, got "
                f"{type(backbone).__name__}")
        module = cls(
            encoder_dim=backbone.encoder_dim,
            conv_channels=backbone.conv_channels, groups=backbone.groups,
            norm_eps=backbone.norm_eps)
        with torch.no_grad():
            module.conv1.weight.copy_(
                torch.from_numpy(np.asarray(backbone.conv1.W)))
            module.conv1.bias.copy_(
                torch.from_numpy(np.asarray(backbone.conv1.b)))
            module.gn1.weight.copy_(
                torch.from_numpy(np.asarray(backbone.gn1.W)))
            module.gn1.bias.copy_(
                torch.from_numpy(np.asarray(backbone.gn1.b)))
            module.conv2.weight.copy_(
                torch.from_numpy(np.asarray(backbone.conv2.W)))
            module.conv2.bias.copy_(
                torch.from_numpy(np.asarray(backbone.conv2.b)))
            module.gn2.weight.copy_(
                torch.from_numpy(np.asarray(backbone.gn2.W)))
            module.gn2.bias.copy_(
                torch.from_numpy(np.asarray(backbone.gn2.b)))
            module.conv3.weight.copy_(
                torch.from_numpy(np.asarray(backbone.conv3.W)))
            module.conv3.bias.copy_(
                torch.from_numpy(np.asarray(backbone.conv3.b)))
            module.gn3.weight.copy_(
                torch.from_numpy(np.asarray(backbone.gn3.W)))
            module.gn3.bias.copy_(
                torch.from_numpy(np.asarray(backbone.gn3.b)))
            module.fc.weight.copy_(
                torch.from_numpy(np.asarray(backbone.fc.W).T))
            module.fc.bias.copy_(
                torch.from_numpy(np.asarray(backbone.fc.b)))
            module.ln_h.weight.copy_(
                torch.from_numpy(np.asarray(backbone.ln_h.W)))
            module.ln_h.bias.copy_(
                torch.from_numpy(np.asarray(backbone.ln_h.b)))
        return module.to(device)


class TorchActorCritic(nn.Module):
    """Tanh actor-critic over H with the NumPy actor-critic initialisation."""

    def __init__(self, encoder, n_actions=N_ACTIONS, hidden=128, seed=0,
                 encoder_trainable=True, device="cpu"):
        super().__init__()
        self.device = torch.device(device)
        self.encoder = encoder.to(self.device)
        self.encoder_trainable = bool(encoder_trainable)
        self.latent_dim = int(encoder.encoder_dim)
        self.n_actions = int(n_actions)
        self.hidden = int(hidden)
        # Same RNG consumption and orthogonal initialisation as the NumPy
        # ActorCritic (TanhMLP first draws its two layers, then replaces the
        # weights with orthogonal init).
        rng = np.random.default_rng([int(seed), 1001])
        np_actor = TanhMLP(
            [self.latent_dim, self.hidden, self.n_actions], rng,
            out_gain=0.01)
        np_critic = TanhMLP(
            [self.latent_dim, self.hidden, 1], rng, out_gain=1.0)
        self.actor = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden), nn.Tanh(),
            nn.Linear(self.hidden, self.n_actions))
        self.critic = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden), nn.Tanh(),
            nn.Linear(self.hidden, 1))
        with torch.no_grad():
            for layer, weight in (
                    (self.actor[0], np_actor.layers[0].W.T),
                    (self.actor[2], np_actor.layers[1].W.T),
                    (self.critic[0], np_critic.layers[0].W.T),
                    (self.critic[2], np_critic.layers[1].W.T)):
                layer.weight.copy_(torch.from_numpy(
                    np.asarray(weight, dtype=np.float32)))
                layer.bias.zero_()
        self.to(self.device)
        self.encoder.requires_grad_(self.encoder_trainable)

    def heads_from_features(self, h):
        logits = self.actor(h)
        values = self.critic(h).squeeze(-1)
        return logits, values

    def forward_frames(self, frames):
        return self.heads_from_features(self.encoder(frames))


def ppo_loss_torch(logits, values, actions, old_logp, advantages, returns,
                   clip=0.2, vf_coef=0.5, ent_coef=0.003):
    """Torch equivalent of :func:`tiny_jepa.ppo.ppo_loss_and_grads`."""
    actions = actions.long()
    logp_all = F.log_softmax(logits, dim=-1)
    idx = torch.arange(actions.shape[0], device=logits.device)
    new_logp = logp_all[idx, actions]
    ratio = torch.exp(new_logp - old_logp)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages
    pg_loss = -torch.minimum(surr1, surr2).mean()
    v_loss = 0.5 * ((values - returns) ** 2).mean()
    probs = torch.exp(logp_all)
    entropy = -(probs * logp_all).sum(dim=-1).mean()
    loss = pg_loss + vf_coef * v_loss - ent_coef * entropy
    stats = {
        "loss": float(loss.detach().cpu()),
        "pg_loss": float(pg_loss.detach().cpu()),
        "v_loss": float(v_loss.detach().cpu()),
        "entropy": float(entropy.detach().cpu()),
        "clip_frac": float(((ratio - 1.0).abs() > clip).float().mean().cpu()),
        "ratio_mean": float(ratio.mean().detach().cpu()),
    }
    return loss, stats


class _EvalAdapter:
    """Expose the Torch policy through the NumPy ``evaluate_policy`` API."""

    def __init__(self, policy):
        self.policy = policy

    def act(self, frames, rng=None, deterministic=False):
        frames = torch.as_tensor(
            np.asarray(frames, dtype=np.float32), device=self.policy.device)
        with torch.no_grad():
            logits, values = self.policy.forward_frames(frames)
            logp_all = F.log_softmax(logits, dim=-1)
            if deterministic:
                actions = logits.argmax(dim=-1)
            else:
                if rng is None:
                    raise ValueError("rng required for stochastic actions")
                actions = torch.as_tensor(
                    _sample_categorical(logits.detach().cpu().numpy(), rng),
                    dtype=torch.long, device=self.policy.device)
            idx = torch.arange(actions.shape[0], device=self.policy.device)
            logp = logp_all[idx, actions]
        return (actions.cpu().numpy().astype(np.int64),
                logp.cpu().numpy().astype(np.float32),
                values.cpu().numpy().astype(np.float32))


def train_ppo_torch(encoder_backbone, seed=0, steps=245760, n_envs=32,
                    rollout=256, epochs=4, minibatch=256, lr=5e-4,
                    encoder_lr=None, gamma=0.995, gae_lambda=0.95, clip=0.2,
                    vf_coef=0.5, ent_coef=0.003, max_grad=0.5, shaping=0.2,
                    curriculum=True, adaptive_curriculum=False,
                    curriculum_threshold=0.8, curriculum_window=200,
                    curriculum_min_steps=24576, random_layouts=True,
                    step_penalty=0.0, win_bonus=0.0,
                    max_steps=DEFAULT_MAX_STEPS, head_hidden=128,
                    n_actions=N_ACTIONS, grid=DEFAULT_GRID,
                    n_apples=DEFAULT_APPLES, layout_bank=None, layout_ids=None,
                    eval_every_updates=4, eval_episodes=60, eval_layouts=None,
                    eval_seed=None, log_fn=None, history=None,
                    freeze_encoder=False, device=None):
    """Run the same PPO protocol as :func:`tiny_jepa.ppo.train_ppo` on Torch.

    ``encoder_backbone`` is a NumPy :class:`CNNEncoderBackbone`; its H-trunk
    weights are copied to Torch (no projector is present).  ``steps`` counts
    environment steps: ``n_updates = steps // (n_envs * rollout)``.  The
    reference recipe is ``steps=245760, n_envs=32, rollout=256, epochs=4,
    minibatch=256``.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    steps = int(steps)
    n_envs = int(n_envs)
    rollout = int(rollout)
    total_batch = n_envs * rollout
    n_updates = steps // total_batch
    if n_updates < 1:
        raise ValueError(
            f"steps={steps} smaller than rollout*n_envs={total_batch}")
    if int(minibatch) < 1 or int(epochs) < 1:
        raise ValueError("epochs and minibatch must be positive")
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    policy = TorchActorCritic(
        TorchCNNEncoder.from_numpy_backbone(encoder_backbone, device=device),
        n_actions=n_actions, hidden=head_hidden, seed=seed,
        encoder_trainable=not bool(freeze_encoder), device=device)
    enc_lr = lr if encoder_lr is None else float(encoder_lr)
    head_opt = torch.optim.Adam(
        list(policy.actor.parameters()) + list(policy.critic.parameters()),
        lr=float(lr), eps=1e-5)
    enc_opt = (None if freeze_encoder else
               torch.optim.Adam(policy.encoder.parameters(), lr=enc_lr,
                                eps=1e-5))
    trainable = (list(policy.actor.parameters())
                 + list(policy.critic.parameters()))
    if not freeze_encoder:
        trainable += list(policy.encoder.parameters())
    policy_rng = np.random.default_rng([int(seed), 0])
    adaptive_curriculum = bool(adaptive_curriculum)
    if adaptive_curriculum:
        curriculum = True
    venv = VecSnake(n_envs, layout_bank=layout_bank, layout_ids=layout_ids,
                    grid=grid, n_apples=n_apples, max_steps=max_steps,
                    seed=seed, shaping=shaping, curriculum=curriculum,
                    random_layouts=random_layouts,
                    step_penalty=step_penalty, win_bonus=win_bonus)
    if adaptive_curriculum:
        venv.set_budget(1)
    obs = venv.reset()
    if history is None:
        history = {}
    history.setdefault("train", [])
    history.setdefault("eval", [])
    history.setdefault("curriculum", [])
    eval_layout_ids = (HELDOUT_LAYOUT_IDS if eval_layouts is None
                       else list(eval_layouts))
    history["config"] = {
        "seed": int(seed), "steps": steps, "n_envs": n_envs,
        "rollout": rollout, "epochs": int(epochs),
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
        "backend": "torch",
        "device": str(device),
        "torch_version": torch.__version__,
    }
    t0 = time.time()
    global_step = 0
    last_eval = None
    window_outcomes = deque(maxlen=int(curriculum_window))
    budget = 1 if adaptive_curriculum else None
    last_promotion_step = 0
    if adaptive_curriculum:
        history["curriculum"].append({"global_step": 0, "budget": 1})
    eval_adapter = _EvalAdapter(policy)
    bank = LAYOUT_BANK if layout_bank is None else layout_bank
    frames_buf = torch.empty(
        (rollout, n_envs, 32, 32), dtype=torch.float32, device=device)
    for update in range(n_updates):
        if adaptive_curriculum:
            venv.set_budget(budget)
        else:
            venv.set_progress(global_step / max(1, steps))
        act_buf = np.zeros((rollout, n_envs), dtype=np.int64)
        logp_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        rew_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        done_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        val_buf = np.zeros((rollout, n_envs), dtype=np.float32)
        win_count = 0.0
        episode_count = 0.0
        for t in range(rollout):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                logits_t, values_t = policy.forward_frames(obs_t)
            logits = logits_t.detach().cpu().numpy()
            actions = _sample_categorical(logits, policy_rng)
            logp_all = _log_softmax(logits)
            logp = logp_all[np.arange(n_envs), actions]
            values = values_t.detach().cpu().numpy()
            frames_buf[t].copy_(obs_t)
            act_buf[t] = actions
            logp_buf[t] = logp
            val_buf[t] = values
            nobs, rewards, dones, infos = venv.step(actions)
            rew_buf[t] = rewards
            done_buf[t] = dones
            for d, info in zip(dones, infos):
                if d:
                    episode_count += 1.0
                    win_count += float(info["win"])
                    if adaptive_curriculum:
                        window_outcomes.append(1.0 if info["win"] else 0.0)
            obs = nobs
            global_step += n_envs
        if adaptive_curriculum and budget < n_apples:
            if (len(window_outcomes) >= int(curriculum_window)
                    and float(np.mean(window_outcomes)) >= float(
                        curriculum_threshold)
                    and global_step - last_promotion_step >= int(
                        curriculum_min_steps)):
                budget += 1
                last_promotion_step = global_step
                window_outcomes.clear()
                history["curriculum"].append(
                    {"global_step": int(global_step), "budget": int(budget)})
                if log_fn is not None:
                    log_fn(f"[ppo-torch seed={seed}] CURRICULUM step "
                           f"{global_step} budget -> {budget}")
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            _, last_val_t = policy.forward_frames(obs_t)
        last_val = last_val_t.cpu().numpy().astype(np.float32)
        adv, ret = compute_gae(rew_buf, val_buf, done_buf, last_val,
                               gamma=gamma, gae_lambda=gae_lambda)
        frames_flat = frames_buf.reshape(rollout * n_envs, 32, 32)
        actions_flat = torch.as_tensor(
            act_buf.reshape(-1), dtype=torch.long, device=device)
        old_flat = torch.as_tensor(
            logp_buf.reshape(-1), dtype=torch.float32, device=device)
        b_adv = adv.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        adv_flat = torch.as_tensor(
            b_adv.astype(np.float32), dtype=torch.float32, device=device)
        ret_flat = torch.as_tensor(
            ret.reshape(-1).astype(np.float32), dtype=torch.float32,
            device=device)
        n = rollout * n_envs
        h_all = None
        if freeze_encoder:
            with torch.no_grad():
                h_all = policy.encoder(frames_flat)
        pg_losses, v_losses, ent_vals, clip_fracs, losses = [], [], [], [], []
        for _ in range(int(epochs)):
            perm = policy_rng.permutation(n)
            for start in range(0, n, int(minibatch)):
                mb = perm[start:start + int(minibatch)]
                mb_idx = torch.as_tensor(
                    mb, dtype=torch.long, device=device)
                if freeze_encoder:
                    h = h_all.index_select(0, mb_idx)
                    logits, values = policy.heads_from_features(h)
                else:
                    logits, values = policy.forward_frames(
                        frames_flat.index_select(0, mb_idx))
                loss, stats = ppo_loss_torch(
                    logits, values, actions_flat.index_select(0, mb_idx),
                    old_flat.index_select(0, mb_idx),
                    adv_flat.index_select(0, mb_idx),
                    ret_flat.index_select(0, mb_idx),
                    clip=clip, vf_coef=vf_coef, ent_coef=ent_coef)
                head_opt.zero_grad(set_to_none=True)
                if enc_opt is not None:
                    enc_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_grad)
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
            "apple_budget": int(budget if adaptive_curriculum
                                else venv.apple_budget),
            "episodes": int(episode_count),
            "wall_time": float(time.time() - t0),
            "backend": "torch",
        }
        history["train"].append(train_stats)
        if log_fn is not None:
            log_fn(
                f"[ppo-torch seed={seed}] step {global_step} "
                f"pg {train_stats['pg_loss']:.4f} "
                f"v {train_stats['v_loss']:.3f} "
                f"ent {train_stats['entropy']:.3f} "
                f"win {train_stats['train_win_rate']:.3f} "
                f"eps {train_stats['episodes']}")
        if eval_every_updates and (
                (update + 1) % int(eval_every_updates) == 0
                or update + 1 == n_updates):
            ev = evaluate_policy(
                eval_adapter, layout_ids=eval_layout_ids,
                n_episodes=eval_episodes, max_steps=max_steps,
                layout_bank=bank, grid=grid, n_apples=n_apples,
                seed=int(seed if eval_seed is None else eval_seed))
            ev["global_step"] = int(global_step)
            ev["wall_time"] = float(time.time() - t0)
            history["eval"].append(ev)
            last_eval = ev
            if log_fn is not None:
                log_fn(
                    f"[ppo-torch seed={seed}] EVAL step {global_step} "
                    f"win {ev['success_rate']:.3f} "
                    f"apples {ev['apples_eaten']:.2f} "
                    f"len {ev['length']:.1f}")
    return {
        "actor_critic": policy,
        "history": history,
        "final_eval": last_eval,
        "n_updates": int(n_updates),
        "global_steps": int(global_step),
        "wall_time_sec": float(time.time() - t0),
        "backend": "torch",
    }
