"""Pure latent-space planning for tiny-jepa.

Everything in this module chooses actions from the model's *encoded* state and
its *learned latent dynamics* only::

    z0        = model.encode(frame)
    z_t       = predictor(z_{t-1}, action_t)          # imagined future
    score     = f(z_0, z_1, ..., z_H[, z_goal])       # latent-space objective

The supported latent-only objectives are:

* ``value_head``: a learned latent value V(z) (a small MLP, fitted offline on
  encoder latents, see :class:`LatentValue`).  Candidate sequences are scored
  by ``sum_t gamma**t * V(z_t)`` (or a variant via ``value_score``).
* ``z_goal``: distance / progress between the imagined future latents and a
  goal latent ``z_goal`` under an L2 or cosine metric.  Reproduces the
  GWMR-style latent-goal objective without needing any pixel coordinates.
* ``use_reward_head``: the model's own reward head ``r(z, a)`` evaluated on
  the **pre-action** latent ``z_t`` (``z_0 = enc(frame)``,
  ``z_{t+1} = pred(z_t, a_t)``), matching the reward head's training input
  ``[enc(frame_t), one_hot(a_t)]``.  Discounted over the rollout.
* ``value_head`` + ``use_reward_head=True`` + ``reward_value_weight=beta``:
  eat-aware combined score ``sum_t gamma**t * R(z_t, a_t)
  + beta * sum_t gamma**t * V(z_{t+1})`` (with ``gamma=1`` this is the
  pre-registered ``sum_t R(z_t, a_t) + beta * sum_{t=1..H} V(z_t)``).
  ``beta`` is caller-supplied; the screening protocol fixes ``beta=1.0`` and
  does not sweep it.
* ``collision_head`` + ``collision_penalty=lam`` (``lam > 0``): adds an
  explicit terminal-collision penalty to any of the objectives above.  The
  offline head ``D(z, a)`` returns a collision/death risk for the
  pre-action latent ``z_t`` paired with action ``a_t`` (the same indexing
  as the reward head: ``z_0 = z0``, ``z_t = traj[:, t-1]`` for ``t >= 1``).
  With ``p_t = D(z_t, a_t)`` and survival ``S_t = prod_{s<=t}(1 - p_s)``,
  the discounted probability of a first collision within the horizon is
  ``collision_score = sum_t gamma**t * S_{t-1} * p_t`` (``S_{-1} = 1``) and
  the planner maximizes ``base_score - lam * collision_score``.  Imagined
  futures that collide with a wall/body are therefore explicitly penalized
  instead of being scored like any other future.  ``collision_head`` and a
  finite positive ``collision_penalty`` must be supplied together; both
  default to disabled and leave every existing objective path bitwise
  unchanged.

The action candidate space is the model's discrete ``0 .. n_actions-1`` set and
the search budget is explicit (``horizon``, ``n_samples``, ``n_elite``,
``n_iters``).  No hand-coded action kinematics, no perception heads, no
decoded pixels and no simulator state are read here.

Contrast with ``TinyJEPA.plan``: that method is a privileged one-step greedy
heuristic which adds a built-in action-delta table to proprioception and the
learned pellet position.  It is kept for backward compatibility, but it is not
a latent-space planner -- this module is.
"""

import numpy as np

from .nn import MLP, Adam
from .model import one_hot


def _softmax(logits):
    m = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(m)
    return e / e.sum(axis=-1, keepdims=True)


class LatentValue:
    """Latent-only scalar value V(z), a small pure-numpy MLP.

    Fitted offline (MSE) on latents.  At planning time it is called only on
    encoded / imagined latents; it never sees frames, simulator state or
    coordinates.
    """

    def __init__(self, latent_dim=32, hidden=64, seed=0):
        self.latent_dim = int(latent_dim)
        self.hidden = int(hidden)
        self.net = MLP([self.latent_dim, self.hidden, self.hidden, 1],
                       seed=seed)
        self.train_loss = []

    def predict(self, z):
        """Latent (D,) or batch (B,D) -> scalar or (B,) float32 value."""
        z = np.asarray(z, dtype=np.float32)
        single = z.ndim == 1
        if single:
            z = z[None]
        if z.ndim != 2 or z.shape[-1] != self.latent_dim:
            raise ValueError(
                f"expected latents with width {self.latent_dim}, got "
                f"shape {z.shape}")
        out = self.net.forward(z)[:, 0]
        return float(out[0]) if single else out

    def fit(self, Z, y, steps=1500, batch=128, lr=1e-3, seed=0):
        """Fit V on latents Z (N,D) and targets y (N,) with Adam + MSE."""
        Z = np.asarray(Z, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        if Z.ndim != 2 or Z.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Z must have shape (N,{self.latent_dim}), got {Z.shape}")
        if Z.shape[0] != y.shape[0] or Z.shape[0] == 0:
            raise ValueError("Z and y must have the same non-zero length")
        rng = np.random.default_rng(seed)
        opt = Adam(self.net.params_and_grads(), lr=lr)
        n = Z.shape[0]
        self.train_loss = []
        for _ in range(int(steps)):
            idx = rng.integers(n, size=min(int(batch), n))
            p = self.net.forward(Z[idx])[:, 0]
            diff = p - y[idx]
            loss = float(np.mean(diff ** 2))
            self.train_loss.append(loss)
            self.net.backward((2.0 * diff / diff.size)[:, None])
            opt.step()
        return self

    def save(self, path):
        arrays = {f"net.{k}": v for k, v in self.net.parameters().items()}
        np.savez(path, latent_dim=np.array(self.latent_dim),
                 hidden=np.array(self.hidden), **arrays)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=True)
        v = cls(latent_dim=int(data["latent_dim"]),
                hidden=int(data["hidden"]))
        v.net.load_parameters({k[4:]: data[k] for k in data.files
                               if k.startswith("net.")})
        return v


def imagine_batch(model, z0, action_seqs):
    """Roll candidate action sequences through the learned latent predictor.

    Args:
        model: TinyJEPA-like object exposing ``n_actions`` and
            ``nets['pred']``.
        z0: (D,) start latent or (K,D) per-candidate start latents.
        action_seqs: (K,H) integer action sequences.

    Returns:
        (K,H,D) float32 array of imagined future latents.  Row ``k`` is the
        latent trajectory produced by applying ``action_seqs[k]`` from z0.
    """
    action_seqs = np.asarray(action_seqs, dtype=np.int64)
    if action_seqs.ndim != 2:
        raise ValueError("action_seqs must have shape (K,H)")
    K, H = action_seqs.shape
    n_actions = int(model.n_actions)
    if action_seqs.size and (action_seqs.min() < 0
                             or action_seqs.max() >= n_actions):
        raise ValueError("action_seqs entries must be in [0, n_actions)")
    z0 = np.asarray(z0, dtype=np.float32)
    if z0.ndim == 1:
        D = z0.shape[0]
        Z = np.tile(z0, (K, 1)).astype(np.float32)
    elif z0.ndim == 2:
        if z0.shape[0] != K:
            raise ValueError("z0 batch and action_seqs batch differ")
        D = z0.shape[1]
        Z = z0.astype(np.float32).copy()
    else:
        raise ValueError("z0 must be (D,) or (K,D)")
    traj = np.empty((K, H, D), dtype=np.float32)
    pred = model.nets["pred"]
    for t in range(H):
        act = one_hot(action_seqs[:, t], n_actions)
        Z = pred.forward(np.concatenate([Z, act], axis=1)).astype(np.float32)
        traj[:, t] = Z
    return traj


def _latent_dist(A, b, metric):
    """Distance of rows of A (K,D) to b (D,). Lower = closer."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).ravel()
    if metric == "l2":
        return np.linalg.norm(A - b[None], axis=1)
    if metric == "cosine":
        denom = (np.linalg.norm(A, axis=1) * np.linalg.norm(b)
                 + 1e-12)
        return 1.0 - (A @ b) / denom
    raise ValueError(f"metric must be 'l2' or 'cosine', got {metric!r}")


def _reward_batch(model, Z, actions):
    """Reward head forward on latent batch Z (K,D) + actions (K,)."""
    n_actions = int(model.n_actions)
    x = np.concatenate([np.asarray(Z, dtype=np.float32),
                        one_hot(actions, n_actions)], axis=1)
    return model.nets["reward"].forward(x)[:, 0]


def plan_latent_cem(model, frame, *, z_goal=None, value_head=None,
                    use_reward_head=False, reward_value_weight=None,
                    collision_head=None, collision_penalty=0.0,
                    horizon=4, n_samples=64, n_elite=16, n_iters=3,
                    gamma=1.0, metric="l2", goal_score_type="absolute",
                    goal_score_mode="final", reward_score_mode="sum",
                    value_score_mode="sum", seed=None, return_info=False):
    """Plan one action with cross-entropy-method search over latent futures.

    Exactly one objective must be selected:

    * ``value_head`` (object with ``predict(z)``): maximize a learned latent
      value along the imagined trajectory (objective ``"value"``).
    * ``z_goal`` ((D,) array): latent goal; ``goal_score_type='absolute'``
      minimizes distance to it, ``'progress'`` maximizes ``d(z0, g) -
      d(z_t, g)``.  ``goal_score_mode`` is ``'final'`` or ``'min'`` (closest
      approach along the rollout) (objective ``"goal"``).
    * ``use_reward_head=True``: maximize the model's reward head evaluated on
      the pre-action latent ``z_t`` paired with action ``a_t`` (discounted by
      ``gamma``; objective ``"reward"``).
    * ``value_head`` + ``use_reward_head=True`` + ``reward_value_weight=beta``:
      combined eat-aware score
      ``reward_score + beta * value_score`` with the same per-step pre-action
      reward indexing (objective ``"reward_plus_value"``).  ``beta`` must be
      finite and ``>= 0``.  For ``gamma=1`` and ``sum`` score modes this is
      ``sum_t R(z_t, a_t) + beta * sum_{t=1..H} V(z_t)``.

    Args / returns mirror ``TinyJEPA.plan``-style single-step use: returns an
    int action in ``[0, model.n_actions)``; with ``return_info=True`` returns
    ``(action, info)``.  Candidate distribution refits use the same Laplace
    smoothing as ``planning.cem_plan``.  Sampling is deterministic given
    ``seed``.
    """
    has_reward = bool(use_reward_head)
    combined = reward_value_weight is not None
    if combined:
        if z_goal is not None:
            raise ValueError("reward_value_weight cannot be combined with "
                             "z_goal")
        if value_head is None or not has_reward:
            raise ValueError("reward_value_weight requires both value_head "
                             "and use_reward_head=True")
        beta = float(reward_value_weight)
        if not np.isfinite(beta) or beta < 0.0:
            raise ValueError("reward_value_weight must be finite and >= 0")
    else:
        beta = None
    collision_lambda = 0.0
    if collision_head is not None:
        try:
            collision_lambda = float(collision_penalty)
        except (TypeError, ValueError):
            raise ValueError(
                "collision_penalty must be a finite positive number")
        if not np.isfinite(collision_lambda) or collision_lambda <= 0.0:
            raise ValueError(
                "collision_penalty must be a finite positive number")
    else:
        try:
            unused_lambda = float(collision_penalty)
        except (TypeError, ValueError):
            unused_lambda = float("nan")
        if not np.isfinite(unused_lambda) or unused_lambda != 0.0:
            raise ValueError("collision_penalty requires collision_head")
    n_objectives = int(value_head is not None) + int(z_goal is not None) \
        + int(has_reward)
    if not combined and n_objectives != 1:
        raise ValueError("provide exactly one of value_head, z_goal, "
                         "use_reward_head (or value_head + "
                         "use_reward_head with reward_value_weight)")
    horizon = int(horizon)
    n_samples = int(n_samples)
    n_elite = int(n_elite)
    n_iters = int(n_iters)
    if horizon < 1 or n_samples < 1 or n_iters < 1:
        raise ValueError("horizon, n_samples and n_iters must be >= 1")
    if not (1 <= n_elite <= n_samples):
        raise ValueError("n_elite must be in [1, n_samples]")

    n_actions = int(model.n_actions)
    rng = np.random.default_rng(seed)
    z0 = np.asarray(model.encode(frame), dtype=np.float32).ravel()
    D = z0.shape[0]

    if z_goal is not None:
        z_goal = np.asarray(z_goal, dtype=np.float32).ravel()
        if z_goal.shape[0] != D:
            raise ValueError("z_goal width does not match encoded latent")
        if goal_score_type not in ("absolute", "progress"):
            raise ValueError("goal_score_type must be 'absolute' or "
                             "'progress'")
        if goal_score_mode not in ("final", "min"):
            raise ValueError("goal_score_mode must be 'final' or 'min'")
        d0 = float(_latent_dist(z0[None], z_goal, metric)[0])
    else:
        d0 = None
    if value_head is not None and value_score_mode not in (
            "sum", "mean", "final", "max", "progress"):
        raise ValueError("value_score_mode must be one of sum/mean/final/"
                         "max/progress")
    if reward_score_mode not in ("sum", "mean", "final"):
        raise ValueError("reward_score_mode must be sum/mean/final")

    discounts = (float(gamma) ** np.arange(horizon)).astype(np.float32)
    logits = np.zeros((horizon, n_actions), dtype=np.float64)
    best_score = -np.inf
    best_seq = None
    best_base_score = None
    best_collision_score = None
    elite_means = []
    first_iter_score_std = None

    for it in range(n_iters):
        probs = _softmax(logits)
        cum = np.cumsum(probs, axis=1)
        u = rng.random((n_samples, horizon, 1))
        seqs = (u < cum[None]).argmax(axis=2).astype(np.int64)

        traj = imagine_batch(model, z0, seqs)          # (K,H,D)
        K = n_samples
        if value_head is not None and not combined:
            vals = np.asarray(
                value_head.predict(traj.reshape(-1, D)),
                dtype=np.float64).reshape(K, horizon)
            if value_score_mode == "sum":
                scores = (vals * discounts[None]).sum(axis=1)
            elif value_score_mode == "mean":
                scores = vals.mean(axis=1)
            elif value_score_mode == "final":
                scores = vals[:, -1]
            elif value_score_mode == "max":
                scores = vals.max(axis=1)
            else:  # progress
                v0 = float(value_head.predict(z0))
                scores = vals[:, -1] - v0
            objective = "value"
        elif z_goal is not None:
            flat_d = _latent_dist(traj.reshape(-1, D), z_goal, metric)
            dist = flat_d.reshape(K, horizon)
            d_t = dist[:, -1] if goal_score_mode == "final" \
                else dist.min(axis=1)
            if goal_score_type == "absolute":
                scores = -d_t
            else:
                scores = d0 - d_t
            objective = "goal"
        else:
            # Reward head training input is pre-action [enc(frame_t),
            # one_hot(a_t)].  traj[:, t] is post-action z_{t+1}, so use z_t:
            # t=0 -> z0 (tiled), t>=1 -> traj[:, t-1].
            r = np.empty((K, horizon), dtype=np.float64)
            z_pre0 = np.tile(z0, (K, 1)).astype(np.float32)
            for t in range(horizon):
                z_pre = z_pre0 if t == 0 else traj[:, t - 1]
                r[:, t] = _reward_batch(model, z_pre, seqs[:, t])
            if reward_score_mode == "sum":
                reward_scores = (r * discounts[None]).sum(axis=1)
            elif reward_score_mode == "mean":
                reward_scores = r.mean(axis=1)
            else:
                reward_scores = r[:, -1]
            if combined:
                vals = np.asarray(
                    value_head.predict(traj.reshape(-1, D)),
                    dtype=np.float64).reshape(K, horizon)
                if value_score_mode == "sum":
                    value_scores = (vals * discounts[None]).sum(axis=1)
                elif value_score_mode == "mean":
                    value_scores = vals.mean(axis=1)
                elif value_score_mode == "final":
                    value_scores = vals[:, -1]
                elif value_score_mode == "max":
                    value_scores = vals.max(axis=1)
                else:  # progress
                    v0 = float(value_head.predict(z0))
                    value_scores = vals[:, -1] - v0
                scores = reward_scores + beta * value_scores
                objective = "reward_plus_value"
            else:
                scores = reward_scores
                objective = "reward"

        if collision_head is not None:
            # Pre-action latent z_t paired with a_t (same convention as the
            # reward head above): t=0 -> z0, t>=1 -> traj[:, t-1].
            z_pre0 = np.tile(z0, (K, 1)).astype(np.float32)
            p = np.empty((K, horizon), dtype=np.float64)
            for t in range(horizon):
                z_pre = z_pre0 if t == 0 else traj[:, t - 1]
                p_t = np.asarray(
                    collision_head.predict(z_pre, seqs[:, t]),
                    dtype=np.float64).reshape(-1)
                if p_t.shape[0] != K:
                    raise ValueError(
                        "collision_head must return one risk per candidate")
                p[:, t] = p_t
            if not np.all(np.isfinite(p)):
                raise FloatingPointError("non-finite collision risks")
            p = np.clip(p, 0.0, 1.0)
            base_scores = scores.copy()
            survival = np.ones(K, dtype=np.float64)
            collision_scores = np.zeros(K, dtype=np.float64)
            for t in range(horizon):
                collision_scores += discounts[t] * survival * p[:, t]
                survival = survival * (1.0 - p[:, t])
            scores = base_scores - collision_lambda * collision_scores
        else:
            base_scores = None
            collision_scores = None

        if not np.all(np.isfinite(scores)):
            raise FloatingPointError("non-finite planning scores")
        if it == 0:
            first_iter_score_std = float(scores.std())
        i = int(np.argmax(scores))
        if scores[i] > best_score:
            best_score = float(scores[i])
            best_seq = seqs[i].copy()
            if collision_head is not None:
                best_base_score = float(base_scores[i])
                best_collision_score = float(collision_scores[i])

        elite_idx = np.argsort(scores)[-n_elite:]
        elite_means.append(float(scores[elite_idx].mean()))
        counts = np.zeros((horizon, n_actions), dtype=np.float64)
        for idx in elite_idx:
            for t in range(horizon):
                counts[t, seqs[idx, t]] += 1.0
        logits = np.log((counts + 1.0) / (n_elite + n_actions))

    action = int(best_seq[0])
    if return_info:
        info = {
            "best_score": float(best_score),
            "best_seq": [int(a) for a in best_seq],
            "elite_mean": elite_means,
            "first_iter_score_std": first_iter_score_std,
            "objective": objective,
            "horizon": horizon,
            "n_samples": n_samples,
            "n_elite": n_elite,
            "n_iters": n_iters,
        }
        if combined:
            info["reward_value_weight"] = float(beta)
        if collision_head is not None:
            info["objective"] = f"{objective}+collision_penalty"
            info["collision_penalty"] = float(collision_lambda)
            info["collision_score"] = float(best_collision_score)
            info["base_score"] = float(best_base_score)
        return action, info
    return action


__all__ = ["LatentValue", "imagine_batch", "plan_latent_cem"]
