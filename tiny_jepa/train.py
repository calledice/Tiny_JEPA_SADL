"""Training for tiny-jepa. Pure numpy, no dependencies.

Two entry points::

    from tiny_jepa.train import train_on_env, train_on_data
    from tiny_jepa.envs import OrbyWorld

    # 1) train on the built-in world (fresh episodes every step)
    model = train_on_env(lambda seed: OrbyWorld(seed=seed), steps=1500)

    # 2) bring your own world: supply recorded trajectories
    model = train_on_data(frames, actions, shaped_rewards,
                          pellet_xy, agent_xy, steps=1500)

Data shapes for train_on_data:
    frames        (N, T+1, 32, 32) float32 in [0, 1]
    actions       (N, T) int in [0, n_actions)
    shaped        (N, T) float32 (dense learning signal)
    pellet_xy    (N, T+1, 2) float32 pixels (for the perception heads +
                  the reconstruction spotlight; use zeros if unknown and
                  set aux_weight=0)
    agent_xy      (N, T+1, 2) float32 pixels (same note)

For train_on_env, the env factory must return an object with:
    .reset(seed), .step(a) -> (frame, reward), .render() -> (32,32),
    .agent (2,), .pellet (2,), .n_actions
"""

import math
import time

import numpy as np

from .model import (TinyJEPA, to_patches, one_hot, CANVAS, N_ACTIONS,
                    LATENT_DIM, CNN_LATENT_DIM, CNN_ENCODER_DIM,
                    CNN_ACTION_DIM, CNN_PRED_HIDDEN, ARCHITECTURES)
from .nn import MLP, Linear, Adam
from .cnn import sigmoid as _sigmoid
from .sigreg import SIGReg, NormalizedSIGReg
from .sadl import SADLRegularizer, effective_rank


def _cross_entropy_loss_and_grad(logits, targets):
    """Mean cross-entropy and its gradient w.r.t. ``logits``.

    logits: (B,K) float array, targets: (B,) int action indices in [0,K).
    Returns ``(loss, grad_logits, probs)`` with ``grad_logits`` float32 and
    ``loss`` a Python float.
    """
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=int).ravel()
    if logits.ndim != 2:
        raise ValueError(f"logits must be rank 2, got shape {logits.shape}")
    if targets.shape[0] != logits.shape[0]:
        raise ValueError(
            f"expected {logits.shape[0]} targets, got {targets.shape[0]}")
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_norm = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    log_probs = shifted - log_norm
    rows = np.arange(logits.shape[0])
    loss = float(-np.mean(log_probs[rows, targets]))
    probs = np.exp(log_probs)
    grad = probs.copy()
    grad[rows, targets] -= 1.0
    grad = (grad / logits.shape[0]).astype(np.float32)
    return loss, grad, probs


def _action_swap_infonce_loss_and_grad(pred_next, z_target, targets,
                                       tau=1.0, weight=1.0):
    """Action-swap InfoNCE loss and its gradient w.r.t. ``pred_next``.

    ``pred_next`` is (B, A, D): the predicted next latents for every
    candidate action a = 0..A-1 from the same latent z_t.  ``z_target`` is
    (B, D): the stop-grad target next latent.  ``targets`` is (B,): the true
    action indices.  ``tau`` > 0 is the temperature; ``weight`` multiplies
    the returned gradient (the returned loss stays unweighted).

    For each sample b::

        logits[b, a] = -||pred_next[b, a] - z_target[b]||^2 / tau
        loss = mean_b CE(logits[b], targets[b])

    Returns ``(loss, grad_pred_next, probs, accuracy)`` with
    ``grad_pred_next`` float32 (B, A, D), already multiplied by ``weight``;
    ``probs`` float64 (B, A) softmax over the candidate actions; and
    ``accuracy`` the fraction of samples whose nearest predicted next latent
    (smallest squared distance = largest logit) is the true action.
    """
    pred_next = np.asarray(pred_next)
    z_target = np.asarray(z_target)
    if pred_next.ndim != 3:
        raise ValueError(
            f"pred_next must be rank 3 (B,A,D), got shape {pred_next.shape}")
    B, A, D = pred_next.shape
    if z_target.shape != (B, D):
        raise ValueError(
            f"z_target must have shape {(B, D)}, got {z_target.shape}")
    targets = np.asarray(targets, dtype=int).ravel()
    if targets.shape[0] != B:
        raise ValueError(f"expected {B} targets, got {targets.shape[0]}")
    if B and (targets.min() < 0 or targets.max() >= A):
        raise ValueError(f"targets must be in [0, {A})")
    tau = float(tau)
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"tau must be positive and finite, got {tau!r}")
    weight = float(weight)
    p = pred_next.astype(np.float64)
    zt = z_target.astype(np.float64)
    diff = p - zt[:, None, :]
    d2 = np.sum(diff * diff, axis=2)  # (B, A)
    logits = -d2 / tau
    if B == 0:
        return (0.0, np.zeros_like(pred_next, dtype=np.float32),
                np.zeros((0, A), dtype=np.float64), 0.0)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_norm = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    log_probs = shifted - log_norm
    rows = np.arange(B)
    loss = float(-np.mean(log_probs[rows, targets]))
    probs = np.exp(log_probs)
    g_logits = probs.copy()
    g_logits[rows, targets] -= 1.0
    g_logits = g_logits / B
    # d logits[b, a] / d pred_next[b, a] = -2 (pred_next - z_target) / tau
    g_pred = g_logits[:, :, None] * (-2.0 * diff / tau) * weight
    acc = float(np.mean(np.argmax(logits, axis=1) == targets))
    return loss, g_pred.astype(np.float32), probs, acc


def _pellet_weight_mask(pellet_xy, sigma=4.0, boost=6.0):
    """(B,2) pixel coords -> (B,1024) per-patch reconstruction weights that
    spotlight the pellet region so the encoder can't ignore it."""
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS].astype(np.float32)
    d2 = ((xx[None] - pellet_xy[:, 0, None, None]) ** 2 +
          (yy[None] - pellet_xy[:, 1, None, None]) ** 2)
    w = 1.0 + boost * np.exp(-d2 / (2 * sigma * sigma))
    p = w.reshape(w.shape[0], CANVAS // 8, 8, CANVAS // 8, 8)
    p = p.transpose(0, 1, 3, 2, 4).reshape(w.shape[0], -1, 64)
    return np.repeat(p.mean(axis=2), 64, axis=1).astype(np.float32)


def _smooth_l1_loss_and_grad(diff, beta=1.0):
    """Mean Smooth-L1 / Huber loss (torch.nn.HuberLoss(beta)) and d/diff.

    0.5 * diff^2 / beta for |diff| <= beta, else |diff| - 0.5 * beta.
    Returns ``(loss, grad)`` with ``grad`` float32 of the same shape.
    """
    diff = np.asarray(diff, dtype=np.float32)
    beta = float(beta)
    absd = np.abs(diff)
    quad = absd <= beta
    loss = float(np.mean(
        np.where(quad, 0.5 * diff * diff / beta, absd - 0.5 * beta)))
    grad = np.where(quad, diff / beta, np.sign(diff)) / diff.size
    return loss, grad.astype(np.float32)


def latent_geometry_diagnostics(model, frames, target_encoder=None):
    """Online/EMA latent geometry and effective-rank/collapse diagnostics.

    ``frames`` is an ``(N, 32, 32)`` array.  Returns effective rank, top
    eigenvalue share, centered energy fraction and RMS for the online
    encoder's hidden representation H and output Z (using the same definitions
    as ``tiny_jepa.sadl.effective_rank``).  When ``target_encoder`` is given
    (for example a trainer's EMA ``enc_tgt`` network), also reports the same
    geometry for its Z latents and the online-vs-EMA Z MSE/cosine/RMS ratio.
    A constant/collapsed latent yields effective rank 0 and centered energy
    0, so representation collapse is visible independently of prediction MSE.
    """
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 3 or frames.shape[1:] != (CANVAS, CANVAS):
        raise ValueError(
            f"frames must have shape (N,{CANVAS},{CANVAS}), got {frames.shape}")
    if frames.shape[0] < 2:
        raise ValueError("frames requires at least two samples")
    h, z = model.encode_with_hidden_batch(frames)
    h = np.asarray(h, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    h_stats = effective_rank(h)
    z_stats = effective_rank(z)
    out = {
        "online_h_effective_rank": float(h_stats["effective_rank"]),
        "online_h_top_eigen_share": float(h_stats["top_eigen_share"]),
        "online_h_centered_energy_fraction": float(
            h_stats["centered_energy_fraction"]),
        "online_z_effective_rank": float(z_stats["effective_rank"]),
        "online_z_top_eigen_share": float(z_stats["top_eigen_share"]),
        "online_z_centered_energy_fraction": float(
            z_stats["centered_energy_fraction"]),
        "online_h_rms": float(np.sqrt(np.mean(h * h))),
        "online_z_rms": float(np.sqrt(np.mean(z * z))),
        "online_z_mean_norm": float(
            np.mean(np.linalg.norm(z, axis=1))),
    }
    if target_encoder is not None:
        ze = np.asarray(
            target_encoder.forward(to_patches(frames)), dtype=np.float64)
        e_stats = effective_rank(ze)
        z_rms = float(np.sqrt(np.mean(z * z)))
        e_rms = float(np.sqrt(np.mean(ze * ze)))
        denom = (np.linalg.norm(z, axis=1) * np.linalg.norm(ze, axis=1)
                 + 1e-12)
        out.update({
            "ema_z_effective_rank": float(e_stats["effective_rank"]),
            "ema_z_top_eigen_share": float(e_stats["top_eigen_share"]),
            "ema_z_centered_energy_fraction": float(
                e_stats["centered_energy_fraction"]),
            "ema_z_rms": e_rms,
            "online_ema_z_mse": float(np.mean((z - ze) ** 2)),
            "online_ema_z_cosine": float(np.mean(
                np.sum(z * ze, axis=1) / denom)),
            "online_ema_z_rms_ratio": float(
                z_rms / (e_rms + 1e-12)),
        })
    return out


class _Trainer:
    """Owns the target encoder, optimizer, and one training step.

    ``pred_target`` selects the stop-grad prediction target:

    * ``"ema"`` (default, original behaviour): ``enc_tgt`` is initialised as
      a copy of the online encoder and updated each step by EMA
      (``ema=0.99``).  It is never differentiated.
    * ``"online_stop_grad"`` (opt-in): the prediction target is the current
      online encoder's output on the target frame, read as a constant.  The
      prediction side (predictor parameters and the online encoder context
      z_t / rollout start state) still receives gradients; the target-side
      forward pass receives none.  No parameters or checkpoint keys change.
    """

    def __init__(self, model, lr=3e-4, ema=0.99,
                 sigreg_weight=0.0, sigreg_m=128, sigreg_seed=0,
                 sadl_weight=0.0, sadl_ridge=1e-3, sadl_snr=9.0,
                 sadl_demand_alpha=0.5, sadl_eps=1e-6,
                 pred_sigreg_weight=0.0, pred_sadl_weight=0.0,
                 pred_sadl_site="latent",
                 reward_weight=2.0, dec_weight=0.25, variance_weight=1.0,
                 rollout_steps=0, rollout_weight=1.0,
                 action_aux=False, action_aux_weight=0.1,
                 action_aux_site="h_pred", action_aux_stop_grad_z_t=False,
                 pred_action_swap=False, action_swap_weight=0.1,
                 action_swap_tau=1.0, pred_target="ema",
                 jepa_loss="mse", smooth_l1_beta=1.0, done_weight=0.5):
        self.model = model
        self.ema = ema
        if pred_target not in ("ema", "online_stop_grad"):
            raise ValueError(
                "pred_target must be 'ema' or 'online_stop_grad', "
                f"got {pred_target!r}")
        self.pred_target = pred_target
        if jepa_loss not in ("mse", "smooth_l1"):
            raise ValueError(
                "jepa_loss must be 'mse' or 'smooth_l1', "
                f"got {jepa_loss!r}")
        if not np.isfinite(smooth_l1_beta) or smooth_l1_beta <= 0.0:
            raise ValueError("smooth_l1_beta must be positive and finite")
        self.jepa_loss = jepa_loss
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.done_weight = float(done_weight)
        if self.done_weight < 0.0:
            raise ValueError("done_weight must be non-negative")
        self.has_done = "done" in model.nets
        self.reward_weight = float(reward_weight)
        self.dec_weight = float(dec_weight)
        self.variance_weight = float(variance_weight)
        self.sigreg_weight = sigreg_weight
        self.sadl_weight = float(sadl_weight)
        self.pred_sigreg_weight = float(pred_sigreg_weight)
        self.pred_sadl_weight = float(pred_sadl_weight)
        if self.sadl_weight < 0.0:
            raise ValueError("sadl_weight must be non-negative")
        if self.pred_sigreg_weight < 0.0 or self.pred_sadl_weight < 0.0:
            raise ValueError(
                "pred_sigreg_weight and pred_sadl_weight must be non-negative")
        if pred_sadl_site not in ("latent", "residual"):
            raise ValueError(
                "pred_sadl_site must be 'latent' or 'residual', "
                f"got {pred_sadl_site!r}")
        self.pred_residual = bool(getattr(model, "pred_residual", False))
        if pred_sadl_site == "residual" and not self.pred_residual:
            raise ValueError(
                "pred_sadl_site='residual' requires pred_residual=True")
        self.pred_sadl_site = pred_sadl_site
        use_sigreg = (sigreg_weight > 0 or self.sadl_weight > 0
                      or self.pred_sigreg_weight > 0
                      or self.pred_sadl_weight > 0)
        self.sigreg = (SIGReg(model.latent_dim, m=sigreg_m, seed=sigreg_seed)
                       if use_sigreg else None)
        self.sadl = (SADLRegularizer(
            self.sigreg, ridge=sadl_ridge, snr=sadl_snr,
            demand_alpha=sadl_demand_alpha, eps=sadl_eps)
            if self.sadl_weight > 0 else None)
        # SADL/SIGReg on the predictor's H_pred -> Z_pred channel (site
        # "latent", the original predictor geometry) or on its action-residual
        # channel H_pred -> delta (site "residual", requires a residual
        # predictor).  The residual channel is small-magnitude, so its demand
        # regularizer is the scale-invariant NormalizedSIGReg; the latent site
        # keeps raw SIGReg.  Same SADL formula and hyper-parameters, no new
        # trainable parameters.  Disabled by default so the original path is
        # bitwise unchanged.
        if self.pred_sigreg_weight > 0 or self.pred_sadl_weight > 0:
            if self.pred_sadl_site == "residual":
                self.pred_demand = NormalizedSIGReg(
                    model.latent_dim, m=sigreg_m, seed=sigreg_seed)
            else:
                self.pred_demand = self.sigreg
        else:
            self.pred_demand = None
        self.pred_sadl = (SADLRegularizer(
            self.pred_demand, ridge=sadl_ridge, snr=sadl_snr,
            demand_alpha=sadl_demand_alpha, eps=sadl_eps)
            if self.pred_sadl_weight > 0 else None)
        self.rollout_steps = int(rollout_steps)
        self.rollout_weight = float(rollout_weight)
        # Opt-in action-conditioned auxiliary head: a single linear layer
        # trained with cross-entropy against the action taken at the sampled
        # transition.  Two sites are available via ``action_aux_site``:
        #   * "h_pred" (default, v4 behaviour): predictor's final hidden
        #     activation H_pred -> a_t, applied to the single-step predictor
        #     and every unrolled rollout step (uniform mean over H).
        #   * "encoder_transition": online encoder transition
        #     [z_t, z_{t+1}] -> a_t, applied to the sampled single-step
        #     transition (ft, fa, fn).  Gradients enter BOTH z_t and z_{t+1}
        #     through the online encoder (no stop-grad on either side; the
        #     EMA target encoder is used only for the JEPA MSE target).
        #     With action_aux_stop_grad_z_t=True (opt-in, v6) the head still
        #     reads [z_t, z_{t+1}] but the z_t half is detached: only the
        #     z_{t+1} (fn) side receives action-auxiliary gradients.
        # The head lives on the trainer, not on the model: it adds no
        # checkpoint keys, is never used by planning or evaluation, and is
        # not created at all when action_aux=False (so the default and all
        # existing paths stay bitwise unchanged).  Its fixed init seed 0 does
        # not touch the model/data RNG streams.
        self.action_aux = bool(action_aux)
        self.action_aux_weight = float(action_aux_weight)
        if self.action_aux_weight < 0.0:
            raise ValueError("action_aux_weight must be non-negative")
        if self.action_aux and self.action_aux_weight <= 0.0:
            raise ValueError("action_aux=True requires action_aux_weight > 0")
        if action_aux_site not in ("h_pred", "encoder_transition"):
            raise ValueError(
                "action_aux_site must be 'h_pred' or 'encoder_transition', "
                f"got {action_aux_site!r}")
        if action_aux_stop_grad_z_t and action_aux_site != "encoder_transition":
            raise ValueError(
                "action_aux_stop_grad_z_t=True requires "
                "action_aux_site='encoder_transition'")
        self.action_aux_site = action_aux_site
        self.action_aux_stop_grad_z_t = bool(action_aux_stop_grad_z_t)
        self.action_aux_h_pred = bool(
            self.action_aux and action_aux_site == "h_pred")
        self.action_aux_encoder = bool(
            self.action_aux and action_aux_site == "encoder_transition")
        self.action_head = None
        if self.action_aux:
            in_dim = (model.arch["pred"][-2]
                      if self.action_aux_h_pred
                      else 2 * model.latent_dim)
            self.action_head = Linear(
                in_dim, model.n_actions, np.random.default_rng(0))
        # Opt-in action-swap InfoNCE on the predictor output (default off).
        # For the sampled single-step transition (ft, fa, fn), the online
        # encoder latent z_t is fed with each of the 5 candidate actions to
        # the residual predictor, giving 5 predicted next latents; the true
        # next EMA encoder latent (stop-grad) is the positive and the other
        # 4 actions are negatives in a 5-class InfoNCE with temperature
        # action_swap_tau.  Gradients flow only through the predictor and
        # the online encoder z_t: the EMA target encoder is never
        # differentiated, and the objective is not applied in the rollout
        # branch.  No new parameters or checkpoint keys; disabled by default
        # so every existing path stays bitwise unchanged.
        self.pred_action_swap = bool(pred_action_swap)
        self.action_swap_weight = float(action_swap_weight)
        self.action_swap_tau = float(action_swap_tau)
        if self.action_swap_weight < 0.0:
            raise ValueError("action_swap_weight must be non-negative")
        if self.pred_action_swap and self.action_swap_weight <= 0.0:
            raise ValueError(
                "pred_action_swap=True requires action_swap_weight > 0")
        if not np.isfinite(self.action_swap_tau) or self.action_swap_tau <= 0.0:
            raise ValueError("action_swap_tau must be positive and finite")
        if self.pred_action_swap and not self.pred_residual:
            raise ValueError(
                "pred_action_swap=True requires pred_residual=True")
        if getattr(model, "architecture", "mlp") == "cnn":
            # The CNN encoder bundle carries its own deep copy / parameter
            # layout; the EMA target is an identical CNN encoder clone.
            self.enc_tgt = model.nets["enc"].clone()
        else:
            self.enc_tgt = MLP(model.arch["enc"], seed=999)
        self._sync_target(hard=True)
        params = []
        for name in getattr(model, "subjects", (
                "enc", "pred", "reward", "dec", "pellet", "agenth")):
            params += model.nets[name].params_and_grads()
        if self.action_head is not None:
            params.append((self.action_head.W, self.action_head.gW))
            params.append((self.action_head.b, self.action_head.gb))
        self.opt = Adam(params, lr=lr)

    def _action_aux_loss(self, h_pred, targets, scale=1.0):
        """Cross-entropy action classification from an auxiliary feature site.

        ``h_pred`` is the head's input feature matrix: H_pred for the
        ``"h_pred"`` site, or ``[z_t, z_{t+1}]`` for the
        ``"encoder_transition"`` site.  Returns ``(loss, grad_features,
        accuracy)``.  Side effect: overwrites ``action_head.gW/gb`` with
        ``scale * action_aux_weight`` times the cross-entropy gradients, so
        callers that evaluate several sites in one step must accumulate/
        restore the head gradients themselves.  ``grad_features`` is the
        (already weighted and scaled) gradient to add at the input site.
        """
        logits = self.action_head.forward(h_pred)
        loss, g_logits, _ = _cross_entropy_loss_and_grad(logits, targets)
        acc = float(np.mean(
            np.argmax(logits, axis=1) == np.asarray(targets, dtype=int).ravel()))
        w = np.float32(scale * self.action_aux_weight)
        grad_h = self.action_head.backward(g_logits * w)
        return loss, grad_h, acc

    def _action_aux_transition_loss(self, z_t, z_next, targets, scale=1.0,
                                    stop_grad_z_t=False):
        """Inverse-dynamics action cross-entropy on [z_t, z_{t+1}].

        Returns ``(loss, grad_z_t, grad_z_next, accuracy)``.  By default both
        halves of the input are differentiable and no stop-grad is applied:
        callers backprop ``grad_z_t`` through the online encoder on frame t
        and ``grad_z_next`` through the online encoder on frame t+1.  With
        ``stop_grad_z_t=True`` the z_t half is detached: ``grad_z_t`` is
        ``None`` (the head still reads z_t as a constant context feature, and
        the head's own parameter gradients are unchanged) while
        ``grad_z_next`` is unchanged.  Gradients are already multiplied by
        ``scale * action_aux_weight``.
        """
        z_t = np.asarray(z_t, dtype=np.float32)
        z_next = np.asarray(z_next, dtype=np.float32)
        if z_t.shape != z_next.shape or z_t.ndim != 2:
            raise ValueError(
                f"z_t and z_next must have the same (B,D) shape, got "
                f"{z_t.shape} and {z_next.shape}")
        D = z_t.shape[1]
        feats = np.concatenate([z_t, z_next], axis=1)
        loss, g_feat, acc = self._action_aux_loss(
            feats, targets, scale=scale)
        g_zt = None if stop_grad_z_t else g_feat[:, :D]
        return loss, g_zt, g_feat[:, D:], acc

    def _action_swap_loss(self, z, targets, z_target, scale=1.0):
        """Action-swap InfoNCE over the residual predictor's 5 action outputs.

        ``z`` is the (B, D) online encoder latent at frame t (differentiable),
        ``z_target`` the (B, D) stop-grad EMA target next latent, and
        ``targets`` the (B,) true action indices.  Each candidate action
        a = 0..n_actions-1 is fed with ``z`` to the residual predictor; the
        resulting 5 predicted next latents form the InfoNCE candidates with
        the true action as the positive.  Returns ``(loss, grad_z, accuracy)``
        where ``grad_z`` is the (B, D) gradient w.r.t. the online latent
        ``z`` (already multiplied by ``scale * action_swap_weight``) and
        ``loss`` is unweighted.

        Side effect: predictor parameter gradients are overwritten by the
        candidate forward/backward passes and then merged with the gradients
        present on entry (saved + accumulated, exactly like
        ``_rollout_branch``), so the single-step and rollout gradients are
        preserved.  The EMA target encoder is never differentiated.
        """
        if not self.pred_residual:
            raise ValueError("pred_action_swap requires a residual predictor")
        pred = self.model.nets["pred"]
        z = np.asarray(z, dtype=np.float32)
        zt = np.asarray(z_target, dtype=np.float32)
        B, D = z.shape
        nA = self.model.n_actions
        # Preserve grads already written by the main single-step pass;
        # Linear.backward overwrites layer grads, so accumulate and merge.
        saved = [(l.gW.copy(), l.gb.copy()) for l in pred.layers]
        acc = [(np.zeros_like(l.gW), np.zeros_like(l.gb))
               for l in pred.layers]
        bias_g = getattr(pred, "g_action_bias", None)
        saved_bias = bias_g.copy() if bias_g is not None else None
        acc_bias = np.zeros_like(bias_g) if bias_g is not None else None
        preds = np.empty((B, nA, D), dtype=np.float32)
        caches, xs = [], []
        for a in range(nA):
            pa = np.concatenate(
                [z, one_hot(np.full(B, a, dtype=int), nA)], axis=1)
            _, _, z_hat = pred.forward_residual(pa)
            preds[:, a, :] = z_hat
            caches.append([c.copy() for c in pred._cache])
            xs.append([l.x.copy() for l in pred.layers])
        loss, g_preds, _, acc_cls = _action_swap_infonce_loss_and_grad(
            preds, zt, targets, tau=self.action_swap_tau,
            weight=float(scale) * self.action_swap_weight)
        g_z = np.zeros((B, D), dtype=np.float32)
        for a in range(nA):
            pred._cache = caches[a]
            for l, x in zip(pred.layers, xs[a]):
                l.x = x
            g_pa = pred.backward_from_sites(g_preds[:, a, :], None)
            g_z += g_pa[:, :D]
            for (aW, ab), l in zip(acc, pred.layers):
                aW += l.gW
                ab += l.gb
            if acc_bias is not None:
                acc_bias += pred.g_action_bias
        for (aW, ab), (sW, sb), l in zip(acc, saved, pred.layers):
            l.gW[:] = sW + aW
            l.gb[:] = sb + ab
        if saved_bias is not None:
            pred.g_action_bias[:] = saved_bias + acc_bias
        return loss, g_z, acc_cls

    def _predictor_target(self, frames):
        """Return stop-grad (B,D) prediction targets for frames (B,32,32).

        ``"ema"`` reads ``self.enc_tgt`` (default, unchanged).
        ``"online_stop_grad"`` reads the online encoder on the target frames
        and treats the result as a constant: callers only use the returned
        values in the MSE loss and never backpropagate through this forward
        pass, so the target-side encoder weights receive zero gradient.
        """
        patches = to_patches(frames)
        if self.pred_target == "online_stop_grad":
            return self.model.nets["enc"].forward(patches)
        return self.enc_tgt.forward(patches)

    def _sync_target(self, hard=False):
        for l, lt in zip(self.model.nets["enc"].layers, self.enc_tgt.layers):
            if hard:
                lt.W[:] = l.W
                lt.b[:] = l.b
            else:
                lt.W[:] = self.ema * lt.W + (1 - self.ema) * l.W
                lt.b[:] = self.ema * lt.b + (1 - self.ema) * l.b

    def _rollout_branch(self, z0, fa_seq, fn_seq):
        """Multi-step rollout loss: unroll the predictor for H steps from z0
        using the true action sequence, MSE vs EMA-target encodings of the
        true future frames. Backprop through time; predictor grads are
        accumulated across unroll steps and ADDED to the single-step grads.

        z0: (B,D) online encoder outputs (start states).
        fa_seq: (B,H) int actions. fn_seq: (B,H,32,32) true future frames.
        Returns ``(loss, gz0, geom_sig_loss, geom_sadl_loss, aux_loss)`` with
        gz0 the gradient w.r.t. z0 (flows to encoder).  When predictor
        geometry weights are enabled the same demand/SADL terms are applied
        at every imagined step's (H_pred, Z_pred) site.  When ``action_aux``
        is enabled at the ``"h_pred"`` site the action head is applied to
        every imagined step's H_pred against ``fa_seq[:, k]`` (uniform mean
        over the H steps); the ``"encoder_transition"`` site is an online
        encoder objective and is not applied in this branch.

        All returned losses are averaged over the H steps and every gradient
        returned or merged into the predictor layers is scaled by the same
        1/H (the MSE part by ``rollout_weight``, geometry terms by their own
        lambdas, the action head by ``action_aux_weight``), so the gradient
        is exactly the gradient of the scalar loss that ``step`` adds.
        """
        m = self.model
        pred = m.nets["pred"]
        B, D = z0.shape
        H = fa_seq.shape[1]
        nA = m.n_actions
        pred_geom = (self.pred_sigreg_weight > 0
                     or self.pred_sadl is not None or self.pred_residual
                     or self.action_aux_h_pred)
        head = self.action_head if self.action_aux_h_pred else None
        # Preserve head grads already accumulated by the single-step branch
        # (step() runs single-step backward before calling this branch).
        head_grad_prev = ((head.gW.copy(), head.gb.copy())
                          if head is not None else None)
        head_acc = ([np.zeros_like(head.W), np.zeros_like(head.b)]
                    if head is not None else None)
        # stop-grad targets on true future frames: EMA encoder by default,
        # or the online encoder as a constant when pred_target is
        # "online_stop_grad".
        zt = self._predictor_target(
            fn_seq.reshape(-1, CANVAS, CANVAS)).reshape(B, H, D)
        # save the single-step predictor grads (Linear.backward overwrites)
        saved = [(l.gW.copy(), l.gb.copy()) for l in pred.layers]
        bias_g = getattr(pred, "g_action_bias", None)
        saved_bias = bias_g.copy() if bias_g is not None else None
        acc_bias = np.zeros_like(bias_g) if bias_g is not None else None
        # forward unroll, caching activations per step
        caches, z_hats, xs, h_hats, delta_hats = [], [], [], [], []
        z = z0
        for k in range(H):
            pa = np.concatenate([z, one_hot(fa_seq[:, k], nA)], axis=1)
            if self.pred_residual:
                h_k, delta_k, z = pred.forward_residual(pa)
                h_hats.append(h_k)
                delta_hats.append(delta_k)
            elif pred_geom:
                h_k, z = pred.forward_with_hidden(pa)
                h_hats.append(h_k)
            else:
                z = pred.forward(pa)
            z_hats.append(z)
            caches.append([c.copy() for c in pred._cache])
            # Linear.backward reads layer.x for gW: must save/restore too
            xs.append([l.x.copy() for l in pred.layers])
        # backward through time; the scalar loss is the mean over the H
        # steps, so all gradient terms carry 1/H as well.  The MSE term also
        # carries rollout_weight (matching ``step``'s rollout_weight *
        # loss_roll); geometry terms are weighted only by their own lambdas.
        acc = [(np.zeros_like(l.gW), np.zeros_like(l.gb)) for l in pred.layers]
        loss, gz_next, decay = 0.0, None, 1.0
        geom_sig_loss, geom_sadl_loss, aux_loss = 0.0, 0.0, 0.0
        inv_H = 1.0 / H
        for k in reversed(range(H)):
            pred._cache = caches[k]
            for l, x in zip(pred.layers, xs[k]):
                l.x = x
            diff = z_hats[k] - zt[:, k]
            step_w = decay * inv_H
            if self.jepa_loss == "mse":
                loss += step_w * float(np.mean(diff ** 2))
                g = (2.0 * diff / diff.size) * step_w * self.rollout_weight
            else:
                l_k, g_k = _smooth_l1_loss_and_grad(
                    diff, self.smooth_l1_beta)
                loss += step_w * l_k
                g = g_k * (step_w * self.rollout_weight)
            grad_h_site = None
            if pred_geom:
                geom_z_k = (delta_hats[k]
                            if self.pred_sadl_site == "residual"
                            else z_hats[k])
                if (self.pred_sigreg_weight > 0
                        and self.pred_demand is not None):
                    lsig_k, gsig_k = self.pred_demand.loss_and_grad(geom_z_k)
                    geom_sig_loss += lsig_k * inv_H
                    g = g + (self.pred_sigreg_weight * inv_H) * gsig_k
                if self.pred_sadl is not None:
                    lsadl_k, grad_h_k, _ = self.pred_sadl.loss_and_grad(
                        h_hats[k], geom_z_k)
                    geom_sadl_loss += lsadl_k * inv_H
                    grad_h_site = (self.pred_sadl_weight * inv_H) * grad_h_k
            if head is not None:
                l_aux_k, g_h_aux_k, _ = self._action_aux_loss(
                    h_hats[k], fa_seq[:, k], scale=inv_H)
                aux_loss += l_aux_k * inv_H
                head_acc[0] += head.gW
                head_acc[1] += head.gb
                grad_h_site = (g_h_aux_k if grad_h_site is None
                               else grad_h_site + g_h_aux_k)
            if gz_next is not None:
                g = g + gz_next
            if pred_geom:
                g_pa = pred.backward_from_sites(g, grad_h_site)
            else:
                g_pa = pred.backward(g)
            for (aW, ab), l in zip(acc, pred.layers):
                aW += l.gW
                ab += l.gb
            if acc_bias is not None:
                acc_bias += pred.g_action_bias
            gz_next = g_pa[:, :D]
            decay *= 0.9
        # merge: single-step grads + accumulated rollout grads
        for (sW, sb), (aW, ab), l in zip(saved, acc, pred.layers):
            l.gW[:] = sW + aW
            l.gb[:] = sb + ab
        if saved_bias is not None:
            pred.g_action_bias[:] = saved_bias + acc_bias
        if head is not None:
            head.gW[:] = head_grad_prev[0] + head_acc[0]
            head.gb[:] = head_grad_prev[1] + head_acc[1]
        return loss, gz_next, geom_sig_loss, geom_sadl_loss, aux_loss

    def step(self, ft, fa, fn, shaped, rft, rfa, rshaped, pellet_xy,
             agent_xy, aux_weight=1.0, seq=None, done=None):
        m = self.model
        B = ft.shape[0]
        D = m.latent_dim

        # ---- predictor branch (JEPA loss vs EMA target, stop-grad) ----
        # Keep H (last hidden activation) explicit so one-sided regularizers
        # can write to the encoder representation without touching the output
        # projection's ordinary gradients.
        h, z = m.nets["enc"].forward_with_hidden(to_patches(ft))
        pa = np.concatenate([z, one_hot(fa, m.n_actions)], axis=1)
        pred_geom = (self.pred_sigreg_weight > 0
                     or self.pred_sadl is not None or self.pred_residual
                     or self.action_aux_h_pred)
        pred_delta = None
        if self.pred_residual:
            pred_h, pred_delta, pred_z = m.nets["pred"].forward_residual(pa)
        elif pred_geom:
            pred_h, pred_z = m.nets["pred"].forward_with_hidden(pa)
        else:
            pred_h, pred_z = None, m.nets["pred"].forward(pa)
        pred_geom_z = (pred_delta
                       if self.pred_sadl_site == "residual" else pred_z)
        # stop-grad prediction target (EMA encoder by default; online
        # encoder as a constant when pred_target='online_stop_grad').
        zt = self._predictor_target(fn)
        diff = pred_z - zt
        if self.jepa_loss == "mse":
            loss_pred = float(np.mean(diff ** 2))
            g = (2.0 * diff / diff.size)
        else:
            loss_pred, g = _smooth_l1_loss_and_grad(
                diff, self.smooth_l1_beta)
        # Optional geometry gradient at the predictor's own H/Z channel
        # (or H/delta channel when pred_sadl_site == "residual").
        loss_pred_sig, g_pred_sig = 0.0, None
        if self.pred_sigreg_weight > 0 and self.pred_demand is not None:
            loss_pred_sig, g_pred_sig = self.pred_demand.loss_and_grad(
                pred_geom_z)
        loss_pred_sadl, g_pred_sadl_h = 0.0, None
        pred_sadl_diag = {}
        if self.pred_sadl is not None:
            loss_pred_sadl, grad_pred_h, pred_sadl_diag = \
                self.pred_sadl.loss_and_grad(pred_h, pred_geom_z)
            g_pred_sadl_h = self.pred_sadl_weight * grad_pred_h
        # Optional action-conditioned auxiliary head: cross-entropy to
        # classify the sampled action a_t.  At the "h_pred" site it reads
        # the predictor's H_pred (the SADL supply site).  At the
        # "encoder_transition" site it reads [z_t, z_{t+1}] from the online
        # encoder on ft and fn; both halves are differentiated (no
        # stop-grad) and their grads are added to the encoder backward below.
        # With action_aux_stop_grad_z_t=True the z_t half is detached so
        # only the z_{t+1} (fn) side receives action-auxiliary gradients.
        loss_action, g_pred_action_h, action_acc = 0.0, None, 0.0
        g_action_zt, g_action_z_next = None, None
        if self.action_aux_h_pred:
            loss_action, g_pred_action_h, action_acc = \
                self._action_aux_loss(pred_h, fa, scale=1.0)
        elif self.action_aux_encoder:
            z_next_online = m.nets["enc"].forward(to_patches(fn))
            (loss_action, g_action_zt, g_action_z_next, action_acc) = \
                self._action_aux_transition_loss(
                    z, z_next_online, fa, scale=1.0,
                    stop_grad_z_t=self.action_aux_stop_grad_z_t)
        g_pred_hidden = g_pred_sadl_h
        if g_pred_action_h is not None:
            g_pred_hidden = (g_pred_action_h if g_pred_hidden is None
                             else g_pred_hidden + g_pred_action_h)
        g_pred_out = g
        if g_pred_sig is not None:
            g_pred_out = g_pred_out + self.pred_sigreg_weight * g_pred_sig
        if pred_geom:
            g_pa = m.nets["pred"].backward_from_sites(
                g_pred_out, g_pred_hidden)
        else:
            g_pa = m.nets["pred"].backward(g_pred_out)
        # Opt-in action-swap InfoNCE (v7): for the same single-step
        # transition, feed z with all 5 candidate actions to the residual
        # predictor and require the true action's predicted next latent to
        # be closest to the stop-grad EMA target zt.  Gradients flow into
        # the predictor parameters and the online encoder z only (merged
        # with the single-step predictor grads; EMA target untouched; not
        # applied in the rollout branch).
        loss_action_swap, g_swap_z, action_swap_acc = 0.0, None, 0.0
        if self.pred_action_swap:
            # Keep action_swap's pre-existing EMA-target semantics even if
            # pred_target is switched for the main predictor MSE.
            swap_zt = (zt if self.pred_target == "ema"
                       else self.enc_tgt.forward(to_patches(fn)))
            loss_action_swap, g_swap_z, action_swap_acc = \
                self._action_swap_loss(z, fa, swap_zt, scale=1.0)
        # ---- multi-step rollout branch (opt-in): train the predictor on
        # its own unrolled futures so imagined rollouts stay goal-directed.
        # seq = (fa_seq (B,H), fn_seq (B,H,32,32)); starts from z above.
        loss_roll, g_roll_z0 = 0.0, None
        loss_roll_pred_sig, loss_roll_pred_sadl = 0.0, 0.0
        loss_roll_action = 0.0
        if self.rollout_steps > 0 and seq is not None:
            fa_seq, fn_seq = seq
            (loss_roll, g_roll_z0, loss_roll_pred_sig,
             loss_roll_pred_sadl, loss_roll_action) = \
                self._rollout_branch(z, fa_seq, fn_seq)
        # variance floor: keep latent dims alive (std >= 1)
        std = z.std(axis=0)
        loss_var = float(np.mean(np.maximum(0.0, 1.0 - std) ** 2))
        gv = np.zeros_like(z)
        active = std < 1.0
        if active.any():
            coef = (-2.0 * (1.0 - std) / (B * (std + 1e-8)) / D
                    * self.variance_weight)
            gv[:, active] = coef[None, active] * (z[:, active] - z[:, active].mean(axis=0, keepdims=True))

        # ---- reward branch (balanced: half pellet-eating transitions) --
        zr = m.nets["enc"].forward(to_patches(rft))
        pra = np.concatenate([zr, one_hot(rfa, m.n_actions)], axis=1)
        rhat = m.nets["reward"].forward(pra).ravel()
        rerr = rhat - rshaped
        loss_rew = float(np.mean(rerr ** 2))
        g_r = ((2.0 * rerr / rerr.size) * self.reward_weight)[:, None]
        g_pra_full = m.nets["reward"].backward(g_r)  # grad w.r.t. [z|a]

        # ---- auxiliary perception heads --------------------------------
        pxy = m.nets["pellet"].forward(z)
        perr = pxy - pellet_xy / CANVAS
        loss_pel = float(np.mean(perr ** 2)) * aux_weight
        g_pxy = (2.0 * perr / perr.size) * aux_weight
        g_pz = m.nets["pellet"].backward(g_pxy)
        axy = m.nets["agenth"].forward(z)
        aerr = axy - agent_xy / CANVAS
        loss_agt = float(np.mean(aerr ** 2)) * aux_weight
        g_axy = (2.0 * aerr / aerr.size) * aux_weight
        g_az = m.nets["agenth"].backward(g_axy)

        # ---- decoder branch (reconstruction -> encoder, pellet spotlit)-
        dec_out = m.nets["dec"].forward(z)
        derr = dec_out - to_patches(ft)
        wmask = _pellet_weight_mask(pellet_xy)
        loss_dec = float(np.mean(wmask * derr ** 2))
        g_dec = (2.0 * wmask * derr / derr.size) * self.dec_weight
        g_dec_z = m.nets["dec"].backward(g_dec)

        # ---- done auxiliary head (CNN architecture only) -----------------
        # Binary cross-entropy on the terminal-transition marker, read from
        # the same [z | one_hot(a)] input as the reward head.  The MLP
        # architecture has no done net, so this branch is skipped entirely
        # and the original path stays bitwise unchanged.
        loss_done, done_acc, g_done_z = 0.0, 0.0, None
        if self.has_done and done is not None:
            logits = np.asarray(
                m.nets["done"].forward(pa), dtype=np.float32).ravel()
            y = np.asarray(done, dtype=np.float32).ravel()
            if y.shape != logits.shape:
                raise ValueError(
                    f"done target shape {y.shape} does not match batch "
                    f"shape {logits.shape}")
            logits64 = logits.astype(np.float64)
            loss_done = float(np.mean(
                np.logaddexp(0.0, logits64) - y.astype(np.float64) * logits64))
            prob = _sigmoid(logits)
            g_logit = ((prob - y) / float(logits.size) * self.done_weight
                       )[:, None].astype(np.float32)
            g_pa_done = m.nets["done"].backward(g_logit)
            g_done_z = g_pa_done[:, :D]
            done_acc = float(np.mean((logits > 0.0) == (y > 0.5)))

        # ---- SIGReg geometric regularization (opt-in) --------------------
        # Applied to the predictor branch's encoder outputs: spreads latents
        # so cosine distance becomes metrically meaningful (GWMR-style).
        loss_sig, g_sig = 0.0, None
        if self.sigreg_weight > 0 and self.sigreg is not None:
            loss_sig, g_sig = self.sigreg.loss_and_grad(z)

        # ---- SADL one-sided supply bridge (gradient into H only) ---------
        loss_sadl, g_sadl_h = 0.0, None
        sadl_diag = {}
        if self.sadl is not None:
            loss_sadl, grad_sadl_h, sadl_diag = self.sadl.loss_and_grad(h, z)
            g_sadl_h = self.sadl_weight * grad_sadl_h

        # ---- encoder backward (replay activations per branch) -----------
        # Linear.backward overwrites grads (not accumulates): save each
        # branch's grads, run the main (ft) branch, then add the saved ones.
        m.nets["enc"].forward(to_patches(rft))
        m.nets["enc"].backward(g_pra_full[:, :D])
        saved = [(l.gW.copy(), l.gb.copy()) for l in m.nets["enc"].layers]
        # encoder_transition action aux: z_{t+1} side, online encoder on fn.
        saved_next = None
        if g_action_z_next is not None:
            m.nets["enc"].forward(to_patches(fn))
            m.nets["enc"].backward(g_action_z_next)
            saved_next = [(l.gW.copy(), l.gb.copy())
                          for l in m.nets["enc"].layers]
        m.nets["enc"].forward_with_hidden(to_patches(ft))
        g_enc = g_pa[:, :D] + gv + g_pz + g_az + g_dec_z
        if g_done_z is not None:
            g_enc = g_enc + g_done_z
        if g_sig is not None:
            g_enc = g_enc + self.sigreg_weight * g_sig
        if g_roll_z0 is not None:
            # _rollout_branch already applies 1/H and rollout_weight (to the
            # MSE part only, matching the loss assembled below).
            g_enc = g_enc + g_roll_z0
        if g_action_zt is not None:
            # encoder_transition action aux: z_t side, online encoder on ft.
            g_enc = g_enc + g_action_zt
        if g_swap_z is not None:
            # action-swap InfoNCE: online encoder on ft (z_t side only).
            g_enc = g_enc + g_swap_z
        m.nets["enc"].backward_from_sites(g_enc, g_sadl_h)
        for l, (gw, gb) in zip(m.nets["enc"].layers, saved):
            l.gW += gw
            l.gb += gb
        if saved_next is not None:
            for l, (gw, gb) in zip(m.nets["enc"].layers, saved_next):
                l.gW += gw
                l.gb += gb

        # ---- clip + step -------------------------------------------------
        _clip_global_norm(
            [g for _, g in self.opt.params], 5.0)
        self.opt.step()
        self._sync_target()
        loss = (loss_pred + self.reward_weight * loss_rew
                + self.dec_weight * loss_dec
                + self.variance_weight * loss_var
                + loss_pel + loss_agt + self.sigreg_weight * loss_sig
                + self.rollout_weight * loss_roll)
        if sadl_diag:
            loss += self.sadl_weight * loss_sadl
        if self.pred_sigreg_weight > 0:
            loss += self.pred_sigreg_weight * (loss_pred_sig
                                               + loss_roll_pred_sig)
        if self.pred_sadl is not None:
            loss += self.pred_sadl_weight * (loss_pred_sadl
                                             + loss_roll_pred_sadl)
        if self.action_head is not None:
            loss += self.action_aux_weight * (loss_action
                                              + loss_roll_action)
        if self.pred_action_swap:
            loss += self.action_swap_weight * loss_action_swap
        if g_done_z is not None:
            loss += self.done_weight * loss_done
        # Keep the original stats keys/order when SADL is off.
        stats = {"loss": loss, "pred": loss_pred, "rew": loss_rew,
                 "dec": loss_dec, "var": loss_var,
                 "pel": loss_pel, "agt": loss_agt, "sig": loss_sig}
        if sadl_diag:
            stats["sadl"] = loss_sadl
            # Floats keep the logging loop uniform; the active min-cut choice
            # is encoded as a flag rather than a string.
            stats.update({
                key: float(value) for key, value in sadl_diag.items()
                if key not in {"sadl_loss", "active_supply"}
            })
            stats["sadl_uses_excitation"] = float(
                sadl_diag["active_supply"] == "excitation")
        if self.pred_sigreg_weight > 0:
            stats["pred_sig"] = loss_pred_sig + loss_roll_pred_sig
        if pred_sadl_diag:
            stats["pred_sadl"] = loss_pred_sadl + loss_roll_pred_sadl
            stats.update({
                f"pred_{key}": float(value)
                for key, value in pred_sadl_diag.items()
                if key not in {"sadl_loss", "active_supply"}
            })
            stats["pred_sadl_uses_excitation"] = float(
                pred_sadl_diag["active_supply"] == "excitation")
        stats["roll"] = loss_roll
        if self.action_head is not None:
            stats["action_aux"] = loss_action + loss_roll_action
            stats["action_aux_acc"] = action_acc
        if self.pred_action_swap:
            stats["action_swap"] = loss_action_swap
            stats["action_swap_acc"] = action_swap_acc
        if g_done_z is not None:
            stats["done"] = loss_done
            stats["done_acc"] = done_acc
        return stats


def _clip_global_norm(grads, max_norm):
    total = float(sum(float((g ** 2).sum()) for g in grads)) ** 0.5
    if total > max_norm:
        s = max_norm / (total + 1e-8)
        for g in grads:
            g *= s


def _sample(d, B, rng, eat_frac=0.0, return_done=False):
    """d: dict of (N,T+1,32,32) frames, (N,T) actions, (N,T) shaped,
    (N,T) binary, (N,T+1,2) pellet_xy, (N,T+1,2) agent_xy.

    With ``return_done=True`` an extra (B,) float32 array of done targets for
    the sampled transitions (``d["done"]`` if present, else zeros) is
    appended to the returned tuple.  The random draws are identical either
    way.
    """
    N, T = d["frames"].shape[0], d["frames"].shape[1] - 1
    valid = d.get("valid")
    n_eat = int(B * eat_frac)
    eps = np.empty(B, dtype=int)
    steps = np.empty(B, dtype=int)
    if valid is None:
        eat_ep, eat_t = np.where(d["binary"] > 0.5)
        if len(eat_ep) > 0 and n_eat > 0:
            pick = rng.integers(len(eat_ep), size=n_eat)
            eps[:n_eat] = eat_ep[pick]
            steps[:n_eat] = eat_t[pick]
        elif n_eat > 0:
            # No reward transition in the data: fall back to random
            # transitions instead of leaving these slots uninitialized
            # (upstream bug).
            eps[:n_eat] = rng.integers(N, size=n_eat)
            steps[:n_eat] = rng.integers(T, size=n_eat)
        eps[n_eat:] = rng.integers(N, size=B - n_eat)
        steps[n_eat:] = rng.integers(T, size=B - n_eat)
    else:
        # Variable-length episodes: sample only real transitions.  The
        # valid=None path above is kept bitwise identical.
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != (N, T):
            raise ValueError(
                f"valid mask shape {valid.shape} != {(N, T)}")
        v_ep, v_t = np.where(valid)
        if len(v_ep) == 0:
            raise ValueError("valid mask has no True transitions")
        eat_ep, eat_t = np.where((d["binary"] > 0.5) & valid)
        if len(eat_ep) > 0 and n_eat > 0:
            pick = rng.integers(len(eat_ep), size=n_eat)
            eps[:n_eat] = eat_ep[pick]
            steps[:n_eat] = eat_t[pick]
        elif n_eat > 0:
            pick = rng.integers(len(v_ep), size=n_eat)
            eps[:n_eat] = v_ep[pick]
            steps[:n_eat] = v_t[pick]
        pick = rng.integers(len(v_ep), size=B - n_eat)
        eps[n_eat:] = v_ep[pick]
        steps[n_eat:] = v_t[pick]
    F, A, S, P, G = d["frames"], d["actions"], d["shaped"], d["pellet_xy"], d["agent_xy"]
    idx = (eps, steps)
    base = (np.stack([F[e, t] for e, t in zip(eps, steps)]),
            np.array([A[e, t] for e, t in zip(eps, steps)]),
            np.stack([F[e, t + 1] for e, t in zip(eps, steps)]),
            np.array([S[e, t] for e, t in zip(eps, steps)], dtype=np.float32),
            np.stack([P[e, t] for e, t in zip(eps, steps)]).astype(np.float32),
            np.stack([G[e, t] for e, t in zip(eps, steps)]).astype(np.float32))
    if not return_done:
        return base
    DONE = d.get("done")
    if DONE is None:
        done = np.zeros(B, dtype=np.float32)
    else:
        done = np.asarray(DONE, dtype=np.float32)[eps, steps]
    return base + (done,)


def _sample_seq(d, B, H, rng, return_done=False):
    """Sample H-step sequences for the rollout loss.

    Returns (ft, fa_seq, fn_seq, sh, px, ax):
      ft     (B,32,32) start frames
      fa_seq (B,H) int actions t..t+H-1
      fn_seq (B,H,32,32) future frames t+1..t+H
      sh/px/ax for the start timestep t (same semantics as _sample).
    """
    N, T = d["frames"].shape[0], d["frames"].shape[1] - 1
    valid = d.get("valid")
    if valid is None:
        eps = rng.integers(N, size=B)
        steps = rng.integers(T - H + 1, size=B)
    else:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != (N, T):
            raise ValueError(
                f"valid mask shape {valid.shape} != {(N, T)}")
        n_win = T - H + 1
        if n_win <= 0:
            raise ValueError(
                f"rollout_steps={H} exceeds episode length {T}")
        windows = np.ones((N, n_win), dtype=bool)
        for k in range(H):
            windows &= valid[:, k:k + n_win]
        ep_idx, t_idx = np.nonzero(windows)
        if len(ep_idx) == 0:
            raise ValueError(
                f"no valid {H}-step windows in the data for valid mask")
        pick = rng.integers(len(ep_idx), size=B)
        eps = ep_idx[pick]
        steps = t_idx[pick]
    F, A, S, P, G = d["frames"], d["actions"], d["shaped"], d["pellet_xy"], d["agent_xy"]
    base = (np.stack([F[e, t] for e, t in zip(eps, steps)]),
            np.stack([A[e, t:t + H] for e, t in zip(eps, steps)]),
            np.stack([F[e, t + 1:t + H + 1] for e, t in zip(eps, steps)]),
            np.array([S[e, t] for e, t in zip(eps, steps)], dtype=np.float32),
            np.stack([P[e, t] for e, t in zip(eps, steps)]).astype(np.float32),
            np.stack([G[e, t] for e, t in zip(eps, steps)]).astype(np.float32))
    if not return_done:
        return base
    DONE = d.get("done")
    if DONE is None:
        done = np.zeros(B, dtype=np.float32)
    else:
        done = np.asarray(DONE, dtype=np.float32)[eps, steps]
    return base + (done,)


def _done_from_valid(valid):
    """Terminal-transition markers implied by a valid mask ``(N, T)``.

    Transition ``t`` is terminal when it is real (``valid[:, t]``) and the
    next transition is padding (``~valid[:, t+1]``); the last column is never
    marked because the episode may continue past the window.
    """
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2:
        raise ValueError(f"valid mask must be 2-D, got shape {valid.shape}")
    terminal = np.zeros(valid.shape, dtype=np.float32)
    if valid.shape[1] > 1:
        terminal[:, :-1] = valid[:, :-1] & ~valid[:, 1:]
    return terminal


def _collect_env_episodes(env_fn, n_ep, ep_len, seed):
    """Roll out n_ep fresh episodes with a 65%-greedy / 35%-random policy."""
    rng = np.random.default_rng(seed)
    frames, actions, shaped, binary, pellet_xy, agent_xy = [], [], [], [], [], []
    for _ in range(n_ep):
        env = env_fn(seed=int(rng.integers(1e9)))
        fr, ac, sh, bi, px, ax = [env.render()], [], [], [], [env.pellet.copy()], [env.agent.copy()]
        for _ in range(ep_len):
            if rng.random() < 0.65:  # greedy toward pellet
                d = env.pellet - env.agent
                a = int(np.argmax([0.0, -d[1], d[1], -d[0], d[0]]))
            else:
                a = int(rng.integers(5))
            _, r = env.step(a)
            dist = float(np.linalg.norm(env.pellet - env.agent))
            s = getattr(env, "last_shaped", None)
            s = float(s) if s else float(r) - 0.02 * dist
            fr.append(env.render())
            ac.append(a)
            sh.append(s)
            bi.append(float(r))
            px.append(env.pellet.copy())
            ax.append(env.agent.copy())
        frames.append(np.stack(fr))
        actions.append(np.array(ac))
        shaped.append(np.array(sh, dtype=np.float32))
        binary.append(np.array(bi, dtype=np.float32))
        pellet_xy.append(np.stack(px))
        agent_xy.append(np.stack(ax))
    return {"frames": np.stack(frames), "actions": np.stack(actions),
            "shaped": np.stack(shaped), "binary": np.stack(binary),
            "pellet_xy": np.stack(pellet_xy).astype(np.float32),
            "agent_xy": np.stack(agent_xy).astype(np.float32)}


def _run_training(model, data_fn, steps, batch, seed, log_every, aux_weight,
                  sigreg_weight=0.0, sigreg_m=128, sigreg_seed=0,
                  sadl_weight=0.0, sadl_ridge=1e-3, sadl_snr=9.0,
                  sadl_demand_alpha=0.5, sadl_eps=1e-6,
                  pred_sigreg_weight=0.0, pred_sadl_weight=0.0,
                  pred_sadl_site="latent",
                  lr=3e-4, reward_weight=2.0, dec_weight=0.25,
                  variance_weight=1.0,
                  rollout_steps=0, rollout_weight=1.0, history=None,
                  action_aux=False, action_aux_weight=0.1,
                  action_aux_site="h_pred", action_aux_stop_grad_z_t=False,
                  pred_action_swap=False, action_swap_weight=0.1,
                  action_swap_tau=1.0, pred_target="ema",
                  trainer_out=None, lr_warmup=0, lr_schedule="constant",
                  jepa_loss="mse", smooth_l1_beta=1.0, done_weight=0.5):
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError(
            f"lr_schedule must be 'constant' or 'cosine', got {lr_schedule!r}")
    if int(lr_warmup) < 0:
        raise ValueError("lr_warmup must be >= 0")
    rng = np.random.default_rng(seed)
    trainer = _Trainer(model, lr=lr, sigreg_weight=sigreg_weight,
                       sigreg_m=sigreg_m, sigreg_seed=sigreg_seed,
                       sadl_weight=sadl_weight, sadl_ridge=sadl_ridge,
                       sadl_snr=sadl_snr,
                       sadl_demand_alpha=sadl_demand_alpha,
                       sadl_eps=sadl_eps,
                       pred_sigreg_weight=pred_sigreg_weight,
                       pred_sadl_weight=pred_sadl_weight,
                       pred_sadl_site=pred_sadl_site,
                       reward_weight=reward_weight,
                       dec_weight=dec_weight,
                       variance_weight=variance_weight,
                       rollout_steps=rollout_steps,
                       rollout_weight=rollout_weight,
                       action_aux=action_aux,
                       action_aux_weight=action_aux_weight,
                       action_aux_site=action_aux_site,
                       action_aux_stop_grad_z_t=action_aux_stop_grad_z_t,
                       pred_action_swap=pred_action_swap,
                       action_swap_weight=action_swap_weight,
                       action_swap_tau=action_swap_tau,
                       pred_target=pred_target,
                       jepa_loss=jepa_loss,
                       smooth_l1_beta=smooth_l1_beta,
                       done_weight=done_weight)
    if trainer_out is not None:
        # Opt-in diagnostics hook: default None leaves all calls unchanged.
        trainer_out["trainer"] = trainer
    t0 = time.time()
    for step in range(1, steps + 1):
        if lr_schedule != "constant" or lr_warmup > 0:
            # Opt-in learning-rate schedule (0-based index like the source
            # protocol).  Default constant/0 never enters this branch.
            s = step - 1
            if lr_warmup > 0 and s < lr_warmup:
                trainer.opt.lr = lr * (s + 1) / lr_warmup
            elif lr_schedule == "cosine":
                progress = (s - lr_warmup) / max(1, steps - lr_warmup)
                progress = min(1.0, max(0.0, progress))
                trainer.opt.lr = lr * (
                    0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            else:
                trainer.opt.lr = lr
        d = data_fn(rng)  # fresh data every step: no memorization possible
        seq = None
        done_t = None
        has_done = "done" in model.nets
        if rollout_steps > 0:
            if has_done:
                sft, sfa_seq, sfn_seq, sh, px, ax, done_t = _sample_seq(
                    d, batch, rollout_steps, rng, return_done=True)
            else:
                sft, sfa_seq, sfn_seq, sh, px, ax = _sample_seq(
                    d, batch, rollout_steps, rng)
            ft, fa, fn = sft, sfa_seq[:, 0], sfn_seq[:, 0]
            seq = (sfa_seq, sfn_seq)
        else:
            if has_done:
                ft, fa, fn, sh, px, ax, done_t = _sample(
                    d, batch, rng, eat_frac=0.0, return_done=True)
            else:
                ft, fa, fn, sh, px, ax = _sample(
                    d, batch, rng, eat_frac=0.0)
        if has_done:
            rft, rfa, _, rsh, _, _, _ = _sample(
                d, batch, rng, eat_frac=0.5, return_done=True)
        else:
            rft, rfa, _, rsh, _, _ = _sample(d, batch, rng, eat_frac=0.5)
        stats = trainer.step(ft, fa, fn, sh, rft, rfa, rsh, px, ax,
                             aux_weight=aux_weight, seq=seq, done=done_t)
        if history is not None:
            history.append({"step": step, **stats})
        if log_every and step % log_every == 0:
            print(f"step {step:5d}/{steps} " +
                  " ".join(f"{k}={v:.4f}" for k, v in stats.items()) +
                  f" ({time.time()-t0:.0f}s)", flush=True)
    return model


def train_on_env(env_fn, steps=1500, batch=256, ep_len=64, seed=0,
                 log_every=150, aux_weight=1.0, latent_dim=None,
                 n_actions=N_ACTIONS, sigreg_weight=0.0, sigreg_m=128,
                 sigreg_seed=0, rollout_steps=0, rollout_weight=1.0,
                 sadl_weight=0.0, sadl_ridge=1e-3, sadl_snr=9.0,
                 sadl_demand_alpha=0.5, sadl_eps=1e-6,
                 pred_sigreg_weight=0.0, pred_sadl_weight=0.0,
                 pred_residual=False, pred_sadl_site="latent", history=None,
                 lr=3e-4, reward_weight=2.0, dec_weight=0.25,
                 variance_weight=1.0, action_aux=False,
                 action_aux_weight=0.1, action_aux_site="h_pred",
                 action_aux_stop_grad_z_t=False, pred_action_swap=False,
                 action_swap_weight=0.1, action_swap_tau=1.0,
                 pred_target="ema", action_bias=False, trainer_out=None,
                 capacity="default", lr_warmup=0, lr_schedule="constant",
                 architecture="mlp", encoder_dim=CNN_ENCODER_DIM,
                 action_dim=CNN_ACTION_DIM, pred_hidden=CNN_PRED_HIDDEN,
                 jepa_loss="mse", smooth_l1_beta=1.0, done_weight=0.5):
    """Train a TinyJEPA on fresh episodes from env_fn every step.

    env_fn(seed) -> env with .reset(seed), .step(a)->(frame, reward),
    .render()->(32,32), .agent, .pellet. See module docstring.

    sigreg_weight > 0 enables SIGReg geometric regularization on the
    encoder (see sigreg.py); 0.0 (default) leaves training unchanged.

    rollout_steps > 0 enables a multi-step rollout loss on the predictor:
    unroll H=rollout_steps steps from the encoded state with the true
    action sequence, MSE vs EMA-target encodings of true future frames
    (decay 0.9 per step). Trains the predictor on its own imagined futures
    so rollouts stay goal-directed for planning.

    sadl_weight > 0 enables the SADL supply bridge between the encoder's
    final hidden activation H and its output latent Z.  SADL uses SIGReg as
    its demand regularizer, so experiments normally set both
    ``sigreg_weight`` and ``sadl_weight``.  The bridge adds no parameters and
    writes only to H.

    pred_sigreg_weight and pred_sadl_weight optionally apply the same
    SIGReg / SADL geometry terms to the predictor's own H_pred -> Z_pred
    channel (including unrolled rollout steps when rollout_steps > 0).
    They reuse the same SIGReg projections and SADL hyper-parameters, add no
    trainable parameters, and default to 0.0 (original path bitwise
    unchanged).

    pred_residual=True builds a residual predictor ``z_next = z + delta``
    with the same parameters and checkpoint keys.  pred_sadl_site selects
    the predictor geometry channel: "latent" (default, H_pred -> Z_pred with
    raw SIGReg) or "residual" (H_pred -> delta with scale-invariant
    NormalizedSIGReg; requires pred_residual=True).

    action_aux=True (default False) adds an opt-in action-conditioned
    auxiliary objective: a linear 5-class head is trained with cross-entropy
    to classify the action taken at each transition, with loss weight
    ``action_aux_weight`` (default 0.1).  ``action_aux_site`` selects the
    input site: "h_pred" (default) reads the predictor's final hidden
    activation H_pred (the same site SADL writes to) at both the single-step
    site and every unrolled rollout step; "encoder_transition" is an inverse
    dynamics head reading the online encoder transition [z_t, z_{t+1}] on the
    sampled single-step transition (ft, fa, fn), with gradients entering
    both z_t and z_{t+1} through the online encoder (no stop-grad on either
    side; the EMA target encoder is used only for the JEPA MSE target).
    ``action_aux_stop_grad_z_t=True`` (opt-in, requires the
    "encoder_transition" site) keeps ``[z_t, z_{t+1}]`` as the head input
    but detaches the z_t half, so action-auxiliary gradients enter the online
    encoder only through z_{t+1} (frame t+1).  The
    head is owned by the trainer, not the model: no checkpoint keys or model
    parameters change, it is unused at evaluation/planning time, and
    action_aux=False leaves every existing training path bitwise unchanged.

    pred_action_swap=True (opt-in, default False; requires
    pred_residual=True) adds a 5-class action-swap InfoNCE on the residual
    predictor output, weighted by ``action_swap_weight`` (default 0.1) with
    temperature ``action_swap_tau`` (default 1.0).  On the sampled
    single-step transition the online latent z_t is fed with each of the 5
    candidate actions to the predictor; the true next EMA encoder latent
    (stop-grad) is the positive and the other 4 actions are negatives.  Gradients
    enter the predictor and the online encoder z_t only (not the EMA target
    encoder and not the rollout branch).  No new parameters or checkpoint
    keys; the default keeps every existing path bitwise unchanged.

    action_bias=True (opt-in, default False; requires pred_residual=True)
    adds an explicit additive action-bias table E of shape
    (n_actions, latent_dim) to the residual predictor:
    delta(z, a) = MLP(z, a) + E[a], so z_next = z + delta.  E is zero
    initialized (initial predictions match the equivalent action_bias=False
    model bitwise), trained with finite-difference-verified gradients through
    both the single-step and rollout losses, and adds 5*latent_dim parameters
    plus the checkpoint key "pred.action_bias"; the default
    action_bias=False path, parameter keys and checkpoint files are bitwise
    unchanged.

    pred_target selects the predictor MSE target (default ``"ema"`` keeps
    the original path bitwise unchanged): ``"ema"`` uses the EMA target
    encoder ``enc_tgt`` (stop-grad, fully detached); ``"online_stop_grad"``
    (opt-in) uses the current online encoder on the target frame as a
    constant (stop-grad).  With ``"online_stop_grad"`` the predictor
    parameters and the online encoder's prediction side (context z_t and,
    when enabled, the rollout start state) receive gradients, while the
    target-side encoder forward pass receives none; ``enc_tgt`` is not used
    by the predictor MSE in that mode (it stays available for action_swap
    and is still EMA-updated).  No model parameters or checkpoint keys
    change.  ``trainer_out`` (default None) may be a dict; for diagnostics
    the live ``_Trainer`` is stored under key ``"trainer"`` (giving access
    to e.g. the EMA target encoder) without changing training.

    ``capacity`` selects the opt-in world-model width (default ``"default"``
    keeps the original TinyJEPA architecture, initialisation and checkpoint
    format bitwise unchanged): ``"expanded"`` widens the encoder hidden
    layers 128->64 to 256->128, the predictor hidden layer 64->128, and the
    reward/decoder hidden layers uniformly 64->128 while keeping the 1024
    input layer and ``latent_dim`` unchanged.  SADL/SIGReg dimensions follow
    the model's H/Z sites automatically; the value head is trained
    separately and is unaffected.

    ``architecture`` selects the model architecture: ``"mlp"`` (default)
    keeps the original TinyJEPA bitwise unchanged; ``"cnn"`` (opt-in) builds
    the CNN Action-Conditioned JEPA (conv encoder -> H of width
    ``encoder_dim`` default 128 -> LayerNorm projector -> Z of width
    ``latent_dim`` default 128; action-embedding residual predictor with
    LayerNorm output; reward and done auxiliary heads).  For CNN models the
    JEPA prediction loss can be ``jepa_loss="mse"`` (default) or
    ``"smooth_l1"`` (Huber with ``smooth_l1_beta``, default 1.0), applied to
    both single-step and rollout branches.  The done head is trained with
    BCE using target weight ``done_weight`` (default 0.5); ``train_on_env``
    has no terminal markers, so its done targets are all zero (use
    :func:`train_on_data` with ``valid`` or ``done`` for real terminal
    supervision).

    If ``history`` is a list, one diagnostics dictionary is appended per
    training step.

    ``lr``, ``reward_weight``, ``dec_weight`` and ``variance_weight`` expose
    the controlled stress-test knobs used to study representation collapse.
    Their defaults preserve the original tiny-jepa objective.

    ``lr_schedule="constant"`` with ``lr_warmup=0`` (both default) keeps the
    original constant learning rate bitwise unchanged.  Opt-in values port
    the snake_world_model world-model recipes: linear warmup over the first
    ``lr_warmup`` steps (``lr * (step + 1) / lr_warmup``, 0-based step),
    optionally followed by cosine decay to 5% of ``lr``
    (``lr_schedule="cosine"``).
    """
    if architecture not in ARCHITECTURES:
        raise ValueError(
            f"architecture must be one of {ARCHITECTURES}, "
            f"got {architecture!r}")
    if latent_dim is None:
        latent_dim = LATENT_DIM if architecture == "mlp" else CNN_LATENT_DIM
    model = TinyJEPA(latent_dim=latent_dim, n_actions=n_actions, seed=seed,
                     pred_residual=pred_residual, action_bias=action_bias,
                     capacity=capacity, architecture=architecture,
                     encoder_dim=encoder_dim, action_dim=action_dim,
                     pred_hidden=pred_hidden)

    def data_fn(rng):
        return _collect_env_episodes(env_fn, 12, ep_len, int(rng.integers(1e9)))

    return _run_training(model, data_fn, steps, batch, seed,
                         log_every, aux_weight, sigreg_weight=sigreg_weight,
                         sigreg_m=sigreg_m, sigreg_seed=sigreg_seed,
                         rollout_steps=rollout_steps,
                         rollout_weight=rollout_weight,
                         sadl_weight=sadl_weight, sadl_ridge=sadl_ridge,
                         sadl_snr=sadl_snr,
                         sadl_demand_alpha=sadl_demand_alpha,
                         sadl_eps=sadl_eps,
                         pred_sigreg_weight=pred_sigreg_weight,
                         pred_sadl_weight=pred_sadl_weight,
                         pred_sadl_site=pred_sadl_site,
                         lr=lr,
                         reward_weight=reward_weight,
                         dec_weight=dec_weight,
                         variance_weight=variance_weight,
                         history=history, action_aux=action_aux,
                         action_aux_weight=action_aux_weight,
                         action_aux_site=action_aux_site,
                         action_aux_stop_grad_z_t=action_aux_stop_grad_z_t,
                         pred_action_swap=pred_action_swap,
                         action_swap_weight=action_swap_weight,
                         action_swap_tau=action_swap_tau,
                         pred_target=pred_target, trainer_out=trainer_out,
                         lr_warmup=lr_warmup, lr_schedule=lr_schedule,
                         jepa_loss=jepa_loss,
                         smooth_l1_beta=smooth_l1_beta,
                         done_weight=done_weight)


def train_on_data(frames, actions, shaped, pellet_xy=None, agent_xy=None,
                  steps=1500, batch=256, seed=0, log_every=150,
                  latent_dim=None, n_actions=N_ACTIONS, sigreg_weight=0.0,
                  sigreg_m=128, sigreg_seed=0, rollout_steps=0,
                  rollout_weight=1.0, sadl_weight=0.0, sadl_ridge=1e-3,
                  sadl_snr=9.0, sadl_demand_alpha=0.5, sadl_eps=1e-6,
                  pred_sigreg_weight=0.0, pred_sadl_weight=0.0,
                  pred_residual=False, pred_sadl_site="latent",
                  history=None, lr=3e-4, reward_weight=2.0,
                  dec_weight=0.25, variance_weight=1.0,
                  action_aux=False, action_aux_weight=0.1,
                  action_aux_site="h_pred", action_aux_stop_grad_z_t=False,
                  pred_action_swap=False, action_swap_weight=0.1,
                  action_swap_tau=1.0, pred_target="ema", action_bias=False,
                  trainer_out=None, capacity="default", valid=None,
                  lr_warmup=0, lr_schedule="constant", architecture="mlp",
                  encoder_dim=CNN_ENCODER_DIM, action_dim=CNN_ACTION_DIM,
                  pred_hidden=CNN_PRED_HIDDEN, jepa_loss="mse",
                  smooth_l1_beta=1.0, done_weight=0.5, done=None):
    """Train a TinyJEPA on your own recorded trajectories. Shapes documented
    in the module docstring. binary reward is derived as (shaped > 0.5).

    ``valid`` (optional bool array ``(N, T)``, default None) marks real
    transitions for variable-length episodes (e.g. fixed-apple Snake, where
    rows are padded after termination).  When given, single-step, reward and
    rollout sampling draw only from valid transitions / windows; padded
    rows are never sampled.  ``valid=None`` preserves the original behaviour
    bitwise.

    ``pred_sigreg_weight`` / ``pred_sadl_weight`` optionally apply SIGReg /
    SADL to the predictor's H_pred -> Z_pred sites (no new parameters,
    default 0.0 keeps the original path unchanged).  ``pred_residual=True``
    uses a residual predictor ``z + delta`` (same parameters/checkpoint
    keys); ``pred_sadl_site="residual"`` moves the predictor geometry to the
    action-residual channel with a scale-invariant NormalizedSIGReg demand.
    ``action_aux=True`` (default False) adds the opt-in linear action
    cross-entropy auxiliary head, weighted by ``action_aux_weight`` (default
    0.1); ``action_aux_site="h_pred"`` (default) reads the predictor's
    H_pred (single-step + rollout steps), while
    ``action_aux_site="encoder_transition"`` reads the online encoder
    transition ``[z_t, z_{t+1}]`` on the sampled single-step transition and
    backpropagates into both z sides; ``action_aux_stop_grad_z_t=True``
    detaches the z_t half so gradients enter only through z_{t+1}.  The head
    lives on the trainer (no model/checkpoint changes) and is unused at
    evaluation time.

    ``pred_action_swap=True`` (default False; requires ``pred_residual=True``)
    adds the opt-in action-swap InfoNCE described for :func:`train_on_env`
    (weight ``action_swap_weight`` default 0.1, temperature
    ``action_swap_tau`` default 1.0): gradient enters the predictor and the
    online encoder z_t only, never the EMA target encoder or the rollout
    branch, and adds no parameters or checkpoint keys.

    ``action_bias=True`` (opt-in, default False; requires
    ``pred_residual=True``) adds the zero-initialized additive action-bias
    table E (shape ``(n_actions, latent_dim)``) so the predictor computes
    ``delta(z, a) = MLP(z, a) + E[a]`` and ``z_next = z + delta``.  It adds
    ``n_actions * latent_dim`` parameters and checkpoint key
    ``"pred.action_bias"``; the default ``action_bias=False`` path is bitwise
    unchanged.

    ``capacity="default"`` preserves the original TinyJEPA architecture,
    initialisation and checkpoint format bitwise.  ``capacity="expanded"``
    (opt-in) widens the encoder hidden layers 128->64 to 256->128, the
    predictor hidden layer 64->128, and the reward/decoder hidden layers
    uniformly 64->128, keeping the 1024 input layer and ``latent_dim``
    unchanged; see :func:`tiny_jepa.model.arch_spec`.

    ``pred_target="ema"`` (default) preserves the original EMA-target
    predictor MSE bitwise; ``pred_target="online_stop_grad"`` (opt-in) uses
    the online encoder on the target frames as a stop-grad constant for both
    the single-step and rollout prediction targets.  Predictor parameters and
    the online encoder prediction side receive gradients; target-side weights
    receive none.  No parameters/checkpoint keys change; ``trainer_out`` is
    an optional diagnostics hook (default None leaves behaviour unchanged).

    ``architecture`` selects the model architecture: ``"mlp"`` (default)
    keeps the original TinyJEPA bitwise unchanged; ``"cnn"`` (opt-in) builds
    the CNN Action-Conditioned JEPA (conv encoder -> H of width
    ``encoder_dim`` default 128 -> LayerNorm projector -> Z of width
    ``latent_dim`` default 128; action-embedding residual predictor with
    LayerNorm output; reward and done auxiliary heads).  For CNN models the
    JEPA prediction loss can be ``jepa_loss="mse"`` (default) or
    ``"smooth_l1"`` (Huber with ``smooth_l1_beta``, default 1.0), applied to
    both single-step and rollout branches.  The done head is trained with
    BCE using target weight ``done_weight`` (default 0.5) against the
    terminal-transition markers: pass ``done`` explicitly (float array
    ``(N, T)``) or let them be derived from ``valid`` (transition ``t`` is
    terminal when ``valid[:, t] & ~valid[:, t+1]``; the last column is 0).
    Without either, done targets are all zero.

    ``lr_schedule="constant"`` with ``lr_warmup=0`` (both default) keeps the
    original constant learning rate bitwise unchanged.  Opt-in values port
    the snake_world_model world-model recipes: linear warmup over the first
    ``lr_warmup`` steps (``lr * (step + 1) / lr_warmup``, 0-based step),
    optionally followed by cosine decay to 5% of ``lr``
    (``lr_schedule="cosine"``).
    """
    frames = np.asarray(frames, dtype=np.float32)
    actions = np.asarray(actions, dtype=int)
    shaped = np.asarray(shaped, dtype=np.float32)
    if architecture not in ARCHITECTURES:
        raise ValueError(
            f"architecture must be one of {ARCHITECTURES}, "
            f"got {architecture!r}")
    if latent_dim is None:
        latent_dim = LATENT_DIM if architecture == "mlp" else CNN_LATENT_DIM
    N, T1 = frames.shape[0], frames.shape[1]
    if pellet_xy is None:
        pellet_xy = np.zeros((N, T1, 2), dtype=np.float32)
    if agent_xy is None:
        agent_xy = np.zeros((N, T1, 2), dtype=np.float32)
    aux_weight = 0.0 if (np.abs(pellet_xy).max() == 0 and np.abs(agent_xy).max() == 0) else 1.0
    d = {"frames": frames, "actions": actions, "shaped": shaped,
         "binary": (shaped > 0.5).astype(np.float32),
         "pellet_xy": np.asarray(pellet_xy, dtype=np.float32),
         "agent_xy": np.asarray(agent_xy, dtype=np.float32)}
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != (N, T1 - 1):
            raise ValueError(
                f"valid mask shape {valid.shape} != {(N, T1 - 1)}")
        if not valid.any():
            raise ValueError("valid mask has no True transitions")
        d["valid"] = valid
    if done is not None:
        done_arr = np.asarray(done, dtype=np.float32)
        if done_arr.shape != (N, T1 - 1):
            raise ValueError(
                f"done target shape {done_arr.shape} != {(N, T1 - 1)}")
        d["done"] = done_arr
    elif valid is not None:
        # Terminal-transition markers implied by the valid mask; the last
        # column never marks a terminal transition because the episode may
        # simply continue past the window.
        d["done"] = _done_from_valid(valid)
    model = TinyJEPA(latent_dim=latent_dim, n_actions=n_actions, seed=seed,
                     pred_residual=pred_residual, action_bias=action_bias,
                     capacity=capacity, architecture=architecture,
                     encoder_dim=encoder_dim, action_dim=action_dim,
                     pred_hidden=pred_hidden)
    return _run_training(model, lambda rng: d, steps, batch, seed,
                         log_every, aux_weight, sigreg_weight=sigreg_weight,
                         sigreg_m=sigreg_m, sigreg_seed=sigreg_seed,
                         rollout_steps=rollout_steps,
                         rollout_weight=rollout_weight,
                         sadl_weight=sadl_weight, sadl_ridge=sadl_ridge,
                         sadl_snr=sadl_snr,
                         sadl_demand_alpha=sadl_demand_alpha,
                         sadl_eps=sadl_eps,
                         pred_sigreg_weight=pred_sigreg_weight,
                         pred_sadl_weight=pred_sadl_weight,
                         pred_sadl_site=pred_sadl_site,
                         lr=lr, reward_weight=reward_weight,
                         dec_weight=dec_weight,
                         variance_weight=variance_weight,
                         history=history, action_aux=action_aux,
                         action_aux_weight=action_aux_weight,
                         action_aux_site=action_aux_site,
                         action_aux_stop_grad_z_t=action_aux_stop_grad_z_t,
                         pred_action_swap=pred_action_swap,
                         action_swap_weight=action_swap_weight,
                         action_swap_tau=action_swap_tau,
                         pred_target=pred_target, trainer_out=trainer_out,
                         lr_warmup=lr_warmup, lr_schedule=lr_schedule,
                         jepa_loss=jepa_loss,
                         smooth_l1_beta=smooth_l1_beta,
                         done_weight=done_weight)
