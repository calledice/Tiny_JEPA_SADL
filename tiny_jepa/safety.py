"""Transition-level collision/death risk head for latent planners.

Why a transition head and not a state value: on Snake (see ``_snake.py``) a
collision is a property of the transition ``(state, action)``, not of the
resulting frame -- after a wall/self collision the simulator keeps the
previous frame, so the encoded next state carries no direct death signal.
The head therefore reads the pre-action latent ``z_t`` plus the one-hot
action ``a_t`` (the same input convention as the model's reward head)::

    D(z_t, a_t) -> P(the transition collides / terminates with death)

It is a small pure-numpy MLP trained offline by binary cross-entropy on
labelled transitions, exactly like :class:`tiny_jepa.planning_latent.LatentValue`.
Because deaths are rare in recorded data (a few percent of transitions),
``fit`` samples class-balanced batches (``pos_frac`` of each batch is drawn
from positive transitions) so the head learns a useful ranking instead of
collapsing to the base rate.  For the same reason its output should be read
as a *collision risk score* in [0, 1] rather than a calibrated probability.
"""

import numpy as np

from .model import one_hot
from .nn import MLP, Adam


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class CollisionHead:
    """MLP: [z_t | one_hot(a_t)] -> logit; sigmoid -> collision risk."""

    def __init__(self, latent_dim=32, n_actions=4, hidden=64, seed=0):
        self.latent_dim = int(latent_dim)
        self.n_actions = int(n_actions)
        self.hidden = int(hidden)
        self.net = MLP([self.latent_dim + self.n_actions, self.hidden, 1],
                       seed=seed)
        self.train_loss = []

    def _features(self, z, actions):
        z = np.asarray(z, dtype=np.float32)
        single = z.ndim == 1
        if single:
            z = z[None]
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"expected latents with width {self.latent_dim}, got "
                f"shape {z.shape}")
        a = np.asarray(actions, dtype=int).ravel()
        if a.size == 1 and z.shape[0] > 1:
            a = np.full(z.shape[0], int(a[0]), dtype=int)
        if a.shape[0] != z.shape[0]:
            raise ValueError(
                f"expected {z.shape[0]} actions, got {a.shape[0]}")
        if a.size and (a.min() < 0 or a.max() >= self.n_actions):
            raise ValueError(f"actions must be in [0, {self.n_actions})")
        x = np.concatenate([z, one_hot(a, self.n_actions)], axis=1)
        return x, single

    def predict(self, z, actions):
        """Collision risk for (z, actions).

        ``z`` (D,) with one action -> float; ``z`` (B,D) with (B,) actions
        (or a single broadcast action) -> (B,) float array.  If the final
        ``z`` is 1-D the scalar form is returned even when ``actions`` is a
        length-1 sequence.
        """
        x, single = self._features(z, actions)
        p = _sigmoid(self.net.forward(x)[:, 0])
        return float(p[0]) if single else p

    def fit(self, Z, A, y, steps=1500, batch=128, lr=1e-3, seed=0,
            pos_frac=0.5):
        """Fit the head on latents Z (N,D), actions A (N,), labels y (N,).

        ``y`` is binary (1 = collision/death on this transition).  Each
        minibatch draws ``round(batch * pos_frac)`` positives and the rest
        negatives with replacement (class-balanced sampling); a class with
        no samples simply contributes zero slots.  Optimised with Adam on
        mean binary cross-entropy.  Returns ``self``.
        """
        Z = np.asarray(Z, dtype=np.float32)
        if Z.ndim != 2 or Z.shape[1] != self.latent_dim:
            raise ValueError(
                f"Z must have shape (N,{self.latent_dim}), got {Z.shape}")
        A = np.asarray(A, dtype=int).ravel()
        y = np.asarray(y, dtype=np.float32).ravel()
        if Z.shape[0] != A.shape[0] or Z.shape[0] != y.shape[0]:
            raise ValueError("Z, A and y must have the same length")
        if Z.shape[0] == 0:
            raise ValueError("Z, A and y must be non-empty")
        pos_frac = float(pos_frac)
        if not np.isfinite(pos_frac) or not 0.0 <= pos_frac <= 1.0:
            raise ValueError("pos_frac must be in [0, 1]")
        batch = int(batch)
        steps = int(steps)
        if batch < 1 or steps < 1:
            raise ValueError("batch and steps must be >= 1")
        X, _ = self._features(Z, A)
        pos_idx = np.flatnonzero(y > 0.5)
        neg_idx = np.flatnonzero(y <= 0.5)
        n_pos = int(round(batch * pos_frac))
        if len(pos_idx) == 0:
            n_pos = 0
        if len(neg_idx) == 0:
            n_pos = batch
        if n_pos > 0 and len(pos_idx) == 0:
            raise ValueError("pos_frac > 0 requires at least one positive")
        if batch - n_pos > 0 and len(neg_idx) == 0:
            raise ValueError("need at least one negative transition")
        n_neg = batch - n_pos
        rng = np.random.default_rng(seed)
        opt = Adam(self.net.params_and_grads(), lr=lr)
        self.train_loss = []
        eps = 1e-7
        for _ in range(steps):
            parts = []
            if n_pos:
                parts.append(rng.choice(pos_idx, size=n_pos, replace=True))
            if n_neg:
                parts.append(rng.choice(neg_idx, size=n_neg, replace=True))
            idx = np.concatenate(parts) if len(parts) > 1 else parts[0]
            if len(parts) == 2:
                # mix positive and negative slots so batch order is random
                idx = idx[rng.permutation(batch)]
            xb = X[idx]
            yb = y[idx]
            logits = self.net.forward(xb)[:, 0]
            p = _sigmoid(logits)
            loss = float(-(yb * np.log(p + eps)
                           + (1.0 - yb) * np.log(1.0 - p + eps)).mean())
            self.train_loss.append(loss)
            self.net.backward(((p - yb) / len(yb))[:, None])
            opt.step()
        return self

    def save(self, path):
        arrays = {f"net.{k}": v for k, v in self.net.parameters().items()}
        np.savez(path,
                 latent_dim=np.array(self.latent_dim),
                 n_actions=np.array(self.n_actions),
                 hidden=np.array(self.hidden),
                 **arrays)

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=True)
        head = cls(latent_dim=int(data["latent_dim"]),
                   n_actions=int(data["n_actions"]),
                   hidden=int(data["hidden"]))
        head.net.load_parameters({k[4:]: data[k] for k in data.files
                                  if k.startswith("net.")})
        return head


__all__ = ["CollisionHead"]
