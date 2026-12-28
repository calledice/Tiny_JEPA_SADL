"""Tiny pure-numpy neural network building blocks.

Zero dependencies beyond numpy. MLPs with ReLU hidden layers and a linear
output layer, He initialization, and a minimal Adam optimizer.
"""

import numpy as np


def relu(x):
    return np.maximum(x, 0.0)


def relu_backward(g, x):
    return g * (x > 0)


class Linear:
    def __init__(self, in_dim, out_dim, rng):
        self.W = (rng.standard_normal((in_dim, out_dim))
                  * np.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b = np.zeros(out_dim, dtype=np.float32)
        self.gW = np.zeros_like(self.W)
        self.gb = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, g):
        # NOTE: grads are written in-place so an Adam holding (param, grad)
        # references always sees the latest values.
        gx = g @ self.W.T
        self.gW[:] = self.x.T @ g
        self.gb[:] = g.sum(axis=0)
        return gx


class MLP:
    """sizes=[in, h1, ..., out]; ReLU on hidden layers, linear output."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.layers = [Linear(a, b, rng) for a, b in zip(sizes[:-1], sizes[1:])]
        self._cache = []

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        self._cache = []
        for i, layer in enumerate(self.layers):
            x = layer.forward(x)
            pre = x
            if i < len(self.layers) - 1:
                x = relu(x)
            self._cache.append(pre)
        return x

    def forward_with_hidden(self, x):
        """Return the final hidden activation and the output.

        The final hidden activation is the second-to-last layer's post-ReLU
        readout (``H``), while the returned output is the final linear
        projection (``Z``).  This is the same forward pass as :meth:`forward`,
        with an explicit site for representation regularizers such as SADL.
        """
        if len(self.layers) < 2:
            raise ValueError("forward_with_hidden requires at least two layers")
        x = np.asarray(x, dtype=np.float32)
        self._cache = []
        hidden = None
        last_hidden = len(self.layers) - 2
        for i, layer in enumerate(self.layers):
            x = layer.forward(x)
            pre = x
            if i < len(self.layers) - 1:
                x = relu(x)
                if i == last_hidden:
                    hidden = x
            self._cache.append(pre)
        return hidden, x

    def backward(self, g):
        """Backprop; returns grad w.r.t. the MLP input. Gradients for each
        Linear layer are stored on the layer as .gW / .gb."""
        for i in reversed(range(len(self.layers))):
            if i < len(self.layers) - 1:
                g = relu_backward(g, self._cache[i])
            g = self.layers[i].backward(g)
        return g

    def backward_from_sites(self, grad_z, grad_h=None):
        """Backprop from output gradients and an optional hidden-state site.

        ``grad_z`` is the upstream gradient at the final output (``Z``).
        ``grad_h``, when supplied, is added directly to the gradient at the
        final hidden activation (``H``) before backpropagating through the
        remaining layers.  This lets one-sided regularizers constrain the
        encoder representation without changing the output projection's
        objective.
        """
        if len(self.layers) < 2:
            raise ValueError("backward_from_sites requires at least two layers")
        g = self.layers[-1].backward(
            np.asarray(grad_z, dtype=np.float32))
        if grad_h is not None:
            grad_h = np.asarray(grad_h, dtype=g.dtype)
            if grad_h.shape != g.shape:
                raise ValueError(
                    f"grad_h shape {grad_h.shape} does not match hidden "
                    f"activation shape {g.shape}")
            g = g + grad_h
        for i in range(len(self.layers) - 2, -1, -1):
            g = relu_backward(g, self._cache[i])
            g = self.layers[i].backward(g)
        return g

    def params_and_grads(self):
        out = []
        for l in self.layers:
            out.append((l.W, l.gW))
            out.append((l.b, l.gb))
        return out

    def parameters(self):
        """Flat dict {f"{i}.W": ..., f"{i}.b": ...} for save/load."""
        p = {}
        for i, l in enumerate(self.layers):
            p[f"{i}.W"] = l.W.copy()
            p[f"{i}.b"] = l.b.copy()
        return p

    def load_parameters(self, p):
        for i, l in enumerate(self.layers):
            l.W[:] = np.asarray(p[f"{i}.W"], dtype=np.float32)
            l.b[:] = np.asarray(p[f"{i}.b"], dtype=np.float32)


class ResidualMLP:
    """MLP with an additive skip from the first ``skip_dim`` input columns.

    ``forward(x) = x[:, :skip_dim] + mlp(x)``.  It exposes the same surface as
    :class:`MLP` (``layers``, ``sizes``, ``_cache``, forward / backward /
    backward_from_sites, parameter dicts) and uses the same parameter shapes,
    so it is a drop-in predictor net with no new trainable parameters and an
    unchanged checkpoint key layout.
    """

    def __init__(self, sizes, seed=0, skip_dim=None):
        self.sizes = list(sizes)
        self.skip_dim = int(self.sizes[-1] if skip_dim is None else skip_dim)
        if self.skip_dim < 1 or self.sizes[0] < self.skip_dim:
            raise ValueError(
                f"skip_dim must be in [1, sizes[0]], got {self.skip_dim} "
                f"for sizes {self.sizes}")
        if self.sizes[-1] != self.skip_dim:
            raise ValueError(
                "residual skip width must equal the output width")
        self.mlp = MLP(self.sizes, seed=seed)

    @property
    def layers(self):
        return self.mlp.layers

    @property
    def _cache(self):
        return self.mlp._cache

    @_cache.setter
    def _cache(self, value):
        self.mlp._cache = value

    def _skip(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] < self.skip_dim:
            raise ValueError(
                f"expected rank-2 input with at least {self.skip_dim} "
                f"columns, got shape {x.shape}")
        return x

    def forward(self, x):
        x = self._skip(x)
        return self.mlp.forward(x) + x[:, :self.skip_dim]

    def forward_with_hidden(self, x):
        """Return ``(H, Z)`` with ``Z = x[:, :skip_dim] + delta``."""
        x = self._skip(x)
        hidden, delta = self.mlp.forward_with_hidden(x)
        return hidden, delta + x[:, :self.skip_dim]

    def forward_residual(self, x):
        """Return ``(H, delta, Z)`` for the additive residual predictor."""
        x = self._skip(x)
        hidden, delta = self.mlp.forward_with_hidden(x)
        return hidden, delta, delta + x[:, :self.skip_dim]

    def backward(self, g):
        g = np.asarray(g, dtype=np.float32)
        gx = self.mlp.backward(g)
        gx[:, :self.skip_dim] += g
        return gx

    def backward_from_sites(self, grad_z, grad_h=None):
        grad_z = np.asarray(grad_z, dtype=np.float32)
        gx = self.mlp.backward_from_sites(grad_z, grad_h)
        gx[:, :self.skip_dim] += grad_z
        return gx

    def params_and_grads(self):
        return self.mlp.params_and_grads()

    def parameters(self):
        return self.mlp.parameters()

    def load_parameters(self, p):
        self.mlp.load_parameters(p)


class ActionBiasResidualMLP(ResidualMLP):
    """Residual MLP with an additive, learnable per-action bias table.

    The predictor input is ``x = [z | one_hot(a)]`` with ``z`` of width
    ``skip_dim`` and ``n_actions`` action columns.  This net computes::

        delta(z, a) = MLP(z, a) + E[a]
        Z_pred      = z + delta(z, a)

    where ``E`` is an explicit ``(n_actions, skip_dim)`` table.  ``E`` is
    initialised to zeros, so at initialisation the output equals the
    ordinary residual predictor with the same MLP seed; after the first
    update each action receives a direct additive gradient, giving the
    action channel a low-variance path that is not mediated by the hidden
    nonlinearity.  The table is the only additional parameter
    (``pred.action_bias``) and exists only for opt-in action-bias models.
    """

    def __init__(self, sizes, seed=0, skip_dim=None, n_actions=5):
        super().__init__(sizes, seed=seed, skip_dim=skip_dim)
        self.n_actions = int(n_actions)
        if self.n_actions < 1:
            raise ValueError(f"n_actions must be >= 1, got {self.n_actions}")
        if self.sizes[0] != self.skip_dim + self.n_actions:
            raise ValueError(
                "action-bias predictor input width must equal "
                f"skip_dim + n_actions ({self.skip_dim + self.n_actions}), "
                f"got {self.sizes[0]}")
        self.action_bias = np.zeros(
            (self.n_actions, self.skip_dim), dtype=np.float32)
        self.g_action_bias = np.zeros_like(self.action_bias)

    def _parts(self, x):
        x = self._skip(x)
        if x.shape[1] != self.skip_dim + self.n_actions:
            raise ValueError(
                "action-bias predictor expects input width "
                f"{self.skip_dim + self.n_actions}, got {x.shape[1]}")
        a = x[:, self.skip_dim:self.skip_dim + self.n_actions]
        return x, a

    def _bias_term(self, a):
        return a @ self.action_bias

    def _bias_grad(self, grad_delta):
        # The action columns are an input feature, not a differentiable
        # model input, so gradient accumulation into E is done here.  Like
        # Linear.backward, a fresh backward overwrites this grad buffer.
        x = self.mlp.layers[0].x
        a = x[:, self.skip_dim:self.skip_dim + self.n_actions]
        self.g_action_bias[:] = a.T @ np.asarray(grad_delta, dtype=np.float32)

    def forward(self, x):
        x, a = self._parts(x)
        return (self.mlp.forward(x) + x[:, :self.skip_dim]
                + self._bias_term(a))

    def forward_with_hidden(self, x):
        """Return ``(H, Z)`` with ``Z = z + MLP(z,a) + E[a]``."""
        x, a = self._parts(x)
        hidden, delta = self.mlp.forward_with_hidden(x)
        return (hidden,
                delta + x[:, :self.skip_dim] + self._bias_term(a))

    def forward_residual(self, x):
        """Return ``(H, delta, Z)`` with ``delta = MLP(z,a) + E[a]``."""
        x, a = self._parts(x)
        hidden, mlp_delta = self.mlp.forward_with_hidden(x)
        delta = mlp_delta + self._bias_term(a)
        return hidden, delta, delta + x[:, :self.skip_dim]

    def backward(self, g):
        g = np.asarray(g, dtype=np.float32)
        gx = self.mlp.backward(g)
        gx[:, :self.skip_dim] += g
        self._bias_grad(g)
        return gx

    def backward_from_sites(self, grad_z, grad_h=None):
        grad_z = np.asarray(grad_z, dtype=np.float32)
        gx = self.mlp.backward_from_sites(grad_z, grad_h)
        gx[:, :self.skip_dim] += grad_z
        self._bias_grad(grad_z)
        return gx

    def params_and_grads(self):
        return self.mlp.params_and_grads() + [
            (self.action_bias, self.g_action_bias)]

    def parameters(self):
        p = self.mlp.parameters()
        p["action_bias"] = self.action_bias.copy()
        return p

    def load_parameters(self, p):
        self.mlp.load_parameters(p)
        bias = np.asarray(p["action_bias"], dtype=np.float32)
        if bias.shape != self.action_bias.shape:
            raise ValueError(
                f"action_bias shape {bias.shape} does not match expected "
                f"{self.action_bias.shape}")
        self.action_bias[:] = bias


class Adam:
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.999), eps=1e-8):
        # params: list of (array, grad_array) tuples
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.m = [np.zeros_like(p) for p, _ in params]
        self.v = [np.zeros_like(p) for p, _ in params]
        self.t = 0

    def step(self):
        self.t += 1
        for i, (p, g) in enumerate(self.params):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)
