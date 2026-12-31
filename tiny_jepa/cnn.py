"""Pure-numpy CNN building blocks for the opt-in CNN JEPA architecture.

This module implements the convolutional encoder + projector (the ``enc``
net, with explicit ``H`` / ``Z`` sites) and the action-conditioned residual
predictor (the ``pred`` net) described by the CNN-based Action-Conditioned
JEPA design:

    x_t (32x32 grayscale)
      -> Conv(1->32, k3, s1) - GroupNorm(4)  - ReLU
      -> Conv(32->64, k3, s2) - GroupNorm(8) - ReLU
      -> Conv(64->96, k3, s2) - GroupNorm(8) - ReLU
      -> global average pool -> Linear(96->128) -> LayerNorm
      = H  (encoder representation, 128-d, the SADL supply site)
      -> Projector: Linear(128->128) - GELU - Linear(128->128) -> LayerNorm
      = Z  (projected latent, 128-d, the predictor / reward / decoder input)

    Predictor P(z_t, a_t):
      e = ActionEmbedding(a_t)                      (32-d)
      u = [z_t | e]                                 (160-d)
      h1 = SiLU(W1 u + b1)                          (256-d)
      H_pred = h2 = SiLU(W2 h1 + b2)                (256-d)
      delta = W3 h2 + b3                            (128-d)
      Z_pred = LayerNorm(z_t + delta)

Normalization uses LayerNorm (no BatchNorm), matching the project preference;
GroupNorm is used inside the convolutional stack.  Every layer stores
``W``, ``b``, ``gW``, ``gb`` and ``x`` like the MLP layers so the existing
trainer replay / EMA-target / checkpoint code paths work unchanged.  All
gradients are written in place (``gW[:] = ...``) for the same reason as
:mod:`tiny_jepa.nn`.  All arithmetic is float32, zero dependencies beyond
numpy.
"""

import numpy as np

from .nn import Linear, relu_backward

_SQRT_2_OVER_PI = 0.7978845608028654
_GELU_A = 0.044715


def sigmoid(x):
    """Numerically stable float32 logistic sigmoid."""
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def silu(x):
    x = np.asarray(x, dtype=np.float32)
    return (x * sigmoid(x)).astype(np.float32)


def silu_backward(g, x):
    """Gradient of SiLU at pre-activation ``x`` times upstream ``g``."""
    x = np.asarray(x, dtype=np.float32)
    s = sigmoid(x)
    return (g * (s * (1.0 + x * (1.0 - s)))).astype(np.float32)


def gelu(x):
    """Tanh approximation of GELU (same formula as torch.nn.GELU default)."""
    x = np.asarray(x, dtype=np.float32)
    inner = _SQRT_2_OVER_PI * (x + _GELU_A * x * x * x)
    return (0.5 * x * (1.0 + np.tanh(inner))).astype(np.float32)


def gelu_backward(g, x):
    """Gradient of the tanh GELU at pre-activation ``x`` times ``g``."""
    x = np.asarray(x, dtype=np.float32)
    inner = _SQRT_2_OVER_PI * (x + _GELU_A * x * x * x)
    t = np.tanh(inner)
    dt = _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_A * x * x)
    return (g * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * dt)).astype(
        np.float32)


class Conv2d:
    """2-D convolution, NCHW layout, cross-correlation like torch.nn.Conv2d.

    ``W`` has shape ``(C_out, C_in, k, k)`` and is He-initialised
    ``N(0, 2 / (C_in * k * k))``; ``b`` starts at zero.  Implemented with an
    im2col matrix multiply so the heavy work runs in BLAS.
    """

    def __init__(self, c_in, c_out, kernel_size=3, stride=1, padding=1,
                 rng=None):
        if rng is None:
            rng = np.random.default_rng(0)
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.k = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        if self.k < 1 or self.stride < 1 or self.padding < 0:
            raise ValueError("invalid convolution geometry")
        scale = np.sqrt(2.0 / (self.c_in * self.k * self.k))
        self.W = (rng.standard_normal(
            (self.c_out, self.c_in, self.k, self.k)) * scale).astype(
                np.float32)
        self.b = np.zeros(self.c_out, dtype=np.float32)
        self.gW = np.zeros_like(self.W)
        self.gb = np.zeros_like(self.b)
        self.x = None
        self._cols = None
        self._in_shape = None

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 4:
            raise ValueError(f"Conv2d expects NCHW input, got shape {x.shape}")
        B, C, H, W = x.shape
        if C != self.c_in:
            raise ValueError(
                f"Conv2d expected {self.c_in} input channels, got {C}")
        self.x = x
        k, s, p = self.k, self.stride, self.padding
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p))) if p > 0 else x
        Hp, Wp = H + 2 * p, W + 2 * p
        Ho = (Hp - k) // s + 1
        Wo = (Wp - k) // s + 1
        if Ho < 1 or Wo < 1:
            raise ValueError(
                f"Conv2d kernel {k} does not fit padded input {(Hp, Wp)}")
        win = np.lib.stride_tricks.sliding_window_view(
            xp, (k, k), axis=(2, 3))[:, :, ::s, ::s, :, :]
        cols = np.ascontiguousarray(
            win.transpose(0, 2, 3, 1, 4, 5)).reshape(B * Ho * Wo,
                                                     C * k * k)
        W2 = self.W.reshape(self.c_out, C * k * k)
        out = cols @ W2.T + self.b[None, :]
        out = out.reshape(B, Ho, Wo, self.c_out).transpose(0, 3, 1, 2)
        self._cols = cols
        self._in_shape = (B, C, H, W)
        return out.astype(np.float32)

    def backward(self, g):
        g = np.asarray(g, dtype=np.float32)
        B, Cout, Ho, Wo = g.shape
        if Cout != self.c_out or self._cols is None:
            raise ValueError("Conv2d.backward called without matching forward")
        cols = self._cols
        g2 = g.transpose(0, 2, 3, 1).reshape(B * Ho * Wo, Cout)
        k, s, p = self.k, self.stride, self.padding
        W2 = self.W.reshape(self.c_out, self.c_in * k * k)
        self.gW[:] = (cols.T @ g2).reshape(
            self.c_in, k, k, self.c_out).transpose(3, 0, 1, 2)
        self.gb[:] = g2.sum(axis=0)
        dcols = (g2 @ W2).reshape(B, Ho, Wo, self.c_in, k, k)
        dcols = dcols.transpose(0, 3, 4, 5, 1, 2)  # (B,C,k,k,Ho,Wo)
        B0, C, H, W = self._in_shape
        Hp, Wp = H + 2 * p, W + 2 * p
        dxp = np.zeros((B0, C, Hp, Wp), dtype=np.float32)
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + Ho * s:s, j:j + Wo * s:s] += dcols[:, :, i, j]
        dx = dxp[:, :, p:p + H, p:p + W] if p > 0 else dxp
        self._cols = None
        return dx.astype(np.float32)


class GroupNorm:
    """Group normalization over NCHW tensors (biased variance, eps=1e-5).

    ``W`` is gamma (initialised to 1) and ``b`` is beta (initialised to 0),
    per channel.  Backward recomputes the normalisation statistics from
    ``self.x`` so restoring ``layer.x`` alone is enough for trainer replays.
    """

    def __init__(self, num_groups, num_channels, eps=1e-5):
        if num_channels % num_groups != 0:
            raise ValueError(
                f"num_channels {num_channels} not divisible by num_groups "
                f"{num_groups}")
        self.G = int(num_groups)
        self.C = int(num_channels)
        self.eps = float(eps)
        self.W = np.ones(num_channels, dtype=np.float32)
        self.b = np.zeros(num_channels, dtype=np.float32)
        self.gW = np.zeros_like(self.W)
        self.gb = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 4 or x.shape[1] != self.C:
            raise ValueError(
                f"GroupNorm expects (B,{self.C},H,W), got {x.shape}")
        self.x = x
        B, C, H, W = x.shape
        xg = x.reshape(B, self.G, C // self.G, H, W)
        mean = xg.mean(axis=(2, 3, 4), keepdims=True)
        var = xg.var(axis=(2, 3, 4), keepdims=True)
        xhat = ((xg - mean) / np.sqrt(var + self.eps)).reshape(B, C, H, W)
        y = self.W[None, :, None, None] * xhat + self.b[None, :, None, None]
        return y.astype(np.float32)

    def backward(self, g):
        g = np.asarray(g, dtype=np.float32)
        x = self.x
        if x is None or g.shape != x.shape:
            raise ValueError("GroupNorm.backward called without matching forward")
        B, C, H, W = x.shape
        xg = x.reshape(B, self.G, C // self.G, H, W)
        mean = xg.mean(axis=(2, 3, 4), keepdims=True)
        var = xg.var(axis=(2, 3, 4), keepdims=True)
        inv = 1.0 / np.sqrt(var + self.eps)
        xhat_g = (xg - mean) * inv
        xhat = xhat_g.reshape(B, C, H, W)
        self.gW[:] = (g * xhat).sum(axis=(0, 2, 3))
        self.gb[:] = g.sum(axis=(0, 2, 3))
        gg = (g * self.W[None, :, None, None]).reshape(
            B, self.G, C // self.G, H, W)
        N = (C // self.G) * H * W
        sum1 = gg.sum(axis=(2, 3, 4), keepdims=True)
        sum2 = (gg * xhat_g).sum(axis=(2, 3, 4), keepdims=True)
        dxg = (inv / N) * (N * gg - sum1 - xhat_g * sum2)
        return dxg.reshape(B, C, H, W).astype(np.float32)


class LayerNorm:
    """Layer normalization over the last dimension of a (B, D) tensor.

    ``W`` is gamma (ones), ``b`` is beta (zeros).  Backward recomputes the
    statistics from ``self.x`` so restoring ``layer.x`` alone is enough for
    trainer replays.
    """

    def __init__(self, dim, eps=1e-5):
        self.dim = int(dim)
        self.eps = float(eps)
        self.W = np.ones(self.dim, dtype=np.float32)
        self.b = np.zeros(self.dim, dtype=np.float32)
        self.gW = np.zeros_like(self.W)
        self.gb = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(
                f"LayerNorm expects (B,{self.dim}), got {x.shape}")
        self.x = x
        mean = x.mean(axis=1, keepdims=True)
        var = x.var(axis=1, keepdims=True)
        xhat = (x - mean) / np.sqrt(var + self.eps)
        return (self.W[None, :] * xhat + self.b[None, :]).astype(np.float32)

    def backward(self, g):
        g = np.asarray(g, dtype=np.float32)
        x = self.x
        if x is None or g.shape != x.shape:
            raise ValueError("LayerNorm.backward called without matching forward")
        mean = x.mean(axis=1, keepdims=True)
        var = x.var(axis=1, keepdims=True)
        inv = 1.0 / np.sqrt(var + self.eps)
        xhat = (x - mean) * inv
        self.gW[:] = (g * xhat).sum(axis=0)
        self.gb[:] = g.sum(axis=0)
        gxhat = g * self.W[None, :]
        D = self.dim
        gx = (inv / D) * (D * gxhat - gxhat.sum(axis=1, keepdims=True)
                          - xhat * (gxhat * xhat).sum(axis=1, keepdims=True))
        return gx.astype(np.float32)


class ActionEmbedding:
    """Discrete action embedding table ``E`` of shape (n_actions, action_dim).

    Input is a one-hot action matrix (B, n_actions); the output is
    ``one_hot(a) @ W`` with ``W ~ N(0, 1)`` (torch.nn.Embedding default).
    There is no bias term in the forward pass; ``b`` / ``gb`` exist only so
    the layer fits the generic ``(W, b, gW, gb)`` surface used by the trainer
    replay code and stay zero forever.
    """

    def __init__(self, n_actions, action_dim, rng=None):
        if rng is None:
            rng = np.random.default_rng(0)
        self.n_actions = int(n_actions)
        self.action_dim = int(action_dim)
        self.W = rng.standard_normal(
            (self.n_actions, self.action_dim)).astype(np.float32)
        self.b = np.zeros(self.action_dim, dtype=np.float32)
        self.gW = np.zeros_like(self.W)
        self.gb = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.n_actions:
            raise ValueError(
                f"ActionEmbedding expects (B,{self.n_actions}), got {x.shape}")
        self.x = x
        return (x @ self.W).astype(np.float32)

    def backward(self, g):
        g = np.asarray(g, dtype=np.float32)
        if self.x is None:
            raise ValueError(
                "ActionEmbedding.backward called without forward")
        self.gW[:] = self.x.T @ g
        self.gb[:] = 0.0
        return (g @ self.W.T).astype(np.float32)


class CNNEncoderBackbone:
    """Convolutional encoder trunk producing ``H`` (without the projector).

    This is the transfer interface consumed by PPO.  ``TinyJEPA.nets['enc']``
    bundles the encoder and projector so the JEPA predictor can work in ``Z``
    space, while control should start from the representation ``H`` that SADL
    regularizes and representation probes measure.  Keeping a separate class
    also prevents PPO fine-tuning from silently updating the projector.

    ``forward`` returns ``(B, encoder_dim)`` and ``backward(grad_h)`` accepts
    gradients at that same site.  The parameter methods deliberately mirror
    :class:`CNNEncoderNet` (including ``layers``) so :class:`ActorCritic` and
    its optimizer can treat the backbone like the existing encoder networks.
    """

    def __init__(self, encoder_dim=128, conv_channels=(32, 64, 96),
                 groups=(4, 8, 8), seed=0, norm_eps=1e-5):
        rng = np.random.default_rng(int(seed))
        self.seed = int(seed)
        self.encoder_dim = int(encoder_dim)
        self.conv_channels = tuple(int(c) for c in conv_channels)
        self.groups = tuple(int(g) for g in groups)
        self.norm_eps = float(norm_eps)
        if len(self.conv_channels) != 3 or len(self.groups) != 3:
            raise ValueError("CNNEncoderBackbone expects 3 conv stages")
        c1, c2, c3 = self.conv_channels
        g1, g2, g3 = self.groups
        self.sizes = [1024, self.encoder_dim]
        self.conv1 = Conv2d(1, c1, 3, 1, 1, rng=rng)
        self.gn1 = GroupNorm(g1, c1, eps=self.norm_eps)
        self.conv2 = Conv2d(c1, c2, 3, 2, 1, rng=rng)
        self.gn2 = GroupNorm(g2, c2, eps=self.norm_eps)
        self.conv3 = Conv2d(c2, c3, 3, 2, 1, rng=rng)
        self.gn3 = GroupNorm(g3, c3, eps=self.norm_eps)
        self.fc = Linear(c3, self.encoder_dim, rng)
        self.ln_h = LayerNorm(self.encoder_dim, eps=self.norm_eps)
        self.layers = [self.conv1, self.gn1, self.conv2, self.gn2,
                       self.conv3, self.gn3, self.fc, self.ln_h]
        self._act = None

    @classmethod
    def from_cnn_encoder(cls, encoder):
        """Copy the encoder trunk of a :class:`CNNEncoderNet` bundle."""
        if not isinstance(encoder, CNNEncoderNet):
            raise TypeError(
                "from_cnn_encoder expects a CNNEncoderNet, got "
                f"{type(encoder).__name__}")
        backbone = cls(
            encoder_dim=encoder.encoder_dim,
            conv_channels=encoder.conv_channels, groups=encoder.groups,
            seed=encoder.seed, norm_eps=encoder.norm_eps)
        backbone.load_parameters(encoder.parameters())
        return backbone

    @staticmethod
    def _to_nchw(patches):
        patches = np.asarray(patches, dtype=np.float32)
        if patches.ndim != 2 or patches.shape[1] != 1024:
            raise ValueError(
                f"CNNEncoderBackbone expects (B,1024) patches, got "
                f"{patches.shape}")
        B = patches.shape[0]
        img = patches.reshape(B, 4, 4, 8, 8).transpose(
            0, 1, 3, 2, 4).reshape(B, 32, 32)
        return img[:, None, :, :]

    def forward(self, patches):
        x = self._to_nchw(patches)
        r1 = self.gn1.forward(self.conv1.forward(x))
        c1 = np.maximum(r1, 0.0)
        r2 = self.gn2.forward(self.conv2.forward(c1))
        c2 = np.maximum(r2, 0.0)
        r3 = self.gn3.forward(self.conv3.forward(c2))
        c3 = np.maximum(r3, 0.0)
        pooled = c3.mean(axis=(2, 3))
        h = self.ln_h.forward(self.fc.forward(pooled))
        self._act = (r1, c1, r2, c2, r3, c3)
        return h

    def backward(self, grad_h):
        if self._act is None:
            raise ValueError(
                "CNNEncoderBackbone.backward called without a forward pass")
        grad_h = np.asarray(grad_h, dtype=np.float32)
        r1, c1, r2, c2, r3, c3 = self._act
        g = self.ln_h.backward(grad_h)
        g = self.fc.backward(g)
        g = np.broadcast_to(
            g[:, :, None, None] / float(c3.shape[2] * c3.shape[3]),
            c3.shape).astype(np.float32)
        g = relu_backward(g, r3)
        g = self.gn3.backward(g)
        g = self.conv3.backward(g)
        g = relu_backward(g, r2)
        g = self.gn2.backward(g)
        g = self.conv2.backward(g)
        g = relu_backward(g, r1)
        g = self.gn1.backward(g)
        dx = self.conv1.backward(g)
        B = dx.shape[0]
        return dx[:, 0].reshape(B, 4, 8, 4, 8).transpose(
            0, 1, 3, 2, 4).reshape(B, 1024).astype(np.float32)

    def params_and_grads(self):
        out = []
        for layer in self.layers:
            out.append((layer.W, layer.gW))
            out.append((layer.b, layer.gb))
        return out

    def parameters(self):
        params = {}
        for i, layer in enumerate(self.layers):
            params[f"{i}.W"] = layer.W.copy()
            params[f"{i}.b"] = layer.b.copy()
        return params

    def load_parameters(self, params):
        for i, layer in enumerate(self.layers):
            w = np.asarray(params[f"{i}.W"], dtype=np.float32)
            b = np.asarray(params[f"{i}.b"], dtype=np.float32)
            if w.shape != layer.W.shape or b.shape != layer.b.shape:
                raise ValueError(
                    f"layer {i} parameter shape mismatch: got {w.shape}/"
                    f"{b.shape}, expected {layer.W.shape}/{layer.b.shape}")
            layer.W[:] = w
            layer.b[:] = b

    def clone(self):
        """Deep copy with identical parameters for independent PPO runs."""
        other = CNNEncoderBackbone(
            encoder_dim=self.encoder_dim, conv_channels=self.conv_channels,
            groups=self.groups, seed=self.seed, norm_eps=self.norm_eps)
        other.load_parameters(self.parameters())
        return other


class CNNEncoderNet:
    """CNN encoder (H) + projector (Z) bundle, drop-in for ``nets['enc']``.

    ``forward(patches)`` takes the same ``(B, 1024)`` patch representation as
    the MLP encoder (``to_patches`` layout) and returns ``Z``.
    ``forward_with_hidden(patches)`` returns ``(H, Z)`` where ``H`` is the
    encoder representation after its final LayerNorm (``encoder_dim``) and
    ``Z`` is the projector output after its final LayerNorm (``latent_dim``).
    ``backward_from_sites(grad_z, grad_h)`` backpropagates ``grad_z`` through
    the projector and adds the optional ``grad_h`` directly at the ``H`` site
    before backpropagating through the convolutional encoder, so one-sided
    regularizers (SADL supply) act on ``H`` without touching the projector's
    output gradient.

    ``layers`` lists every parameterised layer in forward order
    ``[conv1, gn1, conv2, gn2, conv3, gn3, fc, ln_h, proj1, proj2, ln_z]``
    with ``W/b/gW/gb/x`` attributes, so the trainer's EMA target copy and
    gradient replay loops work unchanged.
    """

    def __init__(self, encoder_dim=128, latent_dim=128,
                 conv_channels=(32, 64, 96), groups=(4, 8, 8),
                 projector_hidden=None, seed=0, norm_eps=1e-5):
        rng = np.random.default_rng(seed)
        self.seed = int(seed)
        self.encoder_dim = int(encoder_dim)
        self.latent_dim = int(latent_dim)
        self.projector_hidden = int(
            self.encoder_dim if projector_hidden is None else projector_hidden)
        self.conv_channels = tuple(int(c) for c in conv_channels)
        self.groups = tuple(int(g) for g in groups)
        self.norm_eps = float(norm_eps)
        if len(self.conv_channels) != 3 or len(self.groups) != 3:
            raise ValueError("CNNEncoderNet expects 3 conv stages")
        c1, c2, c3 = self.conv_channels
        g1, g2, g3 = self.groups
        self.sizes = [1024, self.encoder_dim, self.latent_dim]
        self.conv1 = Conv2d(1, c1, 3, 1, 1, rng=rng)
        self.gn1 = GroupNorm(g1, c1, eps=norm_eps)
        self.conv2 = Conv2d(c1, c2, 3, 2, 1, rng=rng)
        self.gn2 = GroupNorm(g2, c2, eps=norm_eps)
        self.conv3 = Conv2d(c2, c3, 3, 2, 1, rng=rng)
        self.gn3 = GroupNorm(g3, c3, eps=norm_eps)
        self.fc = Linear(c3, self.encoder_dim, rng)
        self.ln_h = LayerNorm(self.encoder_dim, eps=norm_eps)
        self.proj1 = Linear(self.encoder_dim, self.projector_hidden, rng)
        self.proj2 = Linear(self.projector_hidden, self.latent_dim, rng)
        self.ln_z = LayerNorm(self.latent_dim, eps=norm_eps)
        self.layers = [self.conv1, self.gn1, self.conv2, self.gn2,
                       self.conv3, self.gn3, self.fc, self.ln_h,
                       self.proj1, self.proj2, self.ln_z]
        self._cache = []
        self._act = None
        self._gelu_in = None

    @staticmethod
    def _to_nchw(patches):
        patches = np.asarray(patches, dtype=np.float32)
        if patches.ndim != 2 or patches.shape[1] != 1024:
            raise ValueError(
                f"CNNEncoderNet expects (B,1024) patches, got {patches.shape}")
        B = patches.shape[0]
        # inverse of to_patches: patch order is (patch_row, patch_col, y, x)
        # with 4x4 patches of size 8x8 -> (py, px, iy, ix)
        img = patches.reshape(B, 4, 4, 8, 8).transpose(
            0, 1, 3, 2, 4).reshape(B, 32, 32)
        return img[:, None, :, :]

    def forward_with_hidden(self, patches):
        x = self._to_nchw(patches)
        r1 = self.gn1.forward(self.conv1.forward(x))
        c1 = np.maximum(r1, 0.0)
        r2 = self.gn2.forward(self.conv2.forward(c1))
        c2 = np.maximum(r2, 0.0)
        r3 = self.gn3.forward(self.conv3.forward(c2))
        c3 = np.maximum(r3, 0.0)
        pooled = c3.mean(axis=(2, 3))
        h = self.ln_h.forward(self.fc.forward(pooled))
        g_in = self.proj1.forward(h)
        g = gelu(g_in)
        z = self.ln_z.forward(self.proj2.forward(g))
        self._act = (r1, c1, r2, c2, r3, c3, pooled)
        self._gelu_in = g_in
        self._cache = [h, z]
        return h, z

    def forward(self, patches):
        return self.forward_with_hidden(patches)[1]

    def backward_from_sites(self, grad_z, grad_h=None):
        grad_z = np.asarray(grad_z, dtype=np.float32)
        if self._act is None:
            raise ValueError(
                "CNNEncoderNet.backward called without a forward pass")
        r1, c1, r2, c2, r3, c3, pooled = self._act
        g = self.ln_z.backward(grad_z)
        g = self.proj2.backward(g)
        g = gelu_backward(g, self._gelu_in)
        g = self.proj1.backward(g)                    # grad at H from Z path
        if grad_h is not None:
            grad_h = np.asarray(grad_h, dtype=np.float32)
            if grad_h.shape != g.shape:
                raise ValueError(
                    f"grad_h shape {grad_h.shape} does not match H shape "
                    f"{g.shape}")
            g = g + grad_h
        g = self.ln_h.backward(g)
        g = self.fc.backward(g)
        # global average pool backward
        g = np.broadcast_to(
            g[:, :, None, None] / float(c3.shape[2] * c3.shape[3]),
            c3.shape).astype(np.float32)
        g = relu_backward(g, r3)
        g = self.gn3.backward(g)
        g = self.conv3.backward(g)
        g = relu_backward(g, r2)
        g = self.gn2.backward(g)
        g = self.conv2.backward(g)
        g = relu_backward(g, r1)
        g = self.gn1.backward(g)
        dx = self.conv1.backward(g)                   # (B,1,32,32)
        B = dx.shape[0]
        return dx[:, 0].reshape(B, 4, 8, 4, 8).transpose(
            0, 1, 3, 2, 4).reshape(B, 1024).astype(np.float32)

    def backward(self, grad_z):
        return self.backward_from_sites(grad_z, None)

    def params_and_grads(self):
        out = []
        for l in self.layers:
            out.append((l.W, l.gW))
            out.append((l.b, l.gb))
        return out

    def parameters(self):
        p = {}
        for i, l in enumerate(self.layers):
            p[f"{i}.W"] = l.W.copy()
            p[f"{i}.b"] = l.b.copy()
        return p

    def load_parameters(self, p):
        for i, l in enumerate(self.layers):
            w = np.asarray(p[f"{i}.W"], dtype=np.float32)
            b = np.asarray(p[f"{i}.b"], dtype=np.float32)
            if w.shape != l.W.shape or b.shape != l.b.shape:
                raise ValueError(
                    f"layer {i} parameter shape mismatch: got {w.shape}/"
                    f"{b.shape}, expected {l.W.shape}/{l.b.shape}")
            l.W[:] = w
            l.b[:] = b

    def clone(self):
        """Deep copy with identical parameters (used for the EMA target)."""
        other = CNNEncoderNet(
            encoder_dim=self.encoder_dim, latent_dim=self.latent_dim,
            conv_channels=self.conv_channels, groups=self.groups,
            projector_hidden=self.projector_hidden, seed=self.seed,
            norm_eps=self.norm_eps)
        other.load_parameters(self.parameters())
        return other


class ActionConditionedResidualPredictor:
    """Action-embedding residual predictor for the CNN JEPA.

    Input is ``x = [z | one_hot(a)]`` of width ``latent_dim + n_actions``::

        e      = ActionEmbedding(a)                (action_dim)
        u      = [z | e]                           (latent_dim + action_dim)
        h1     = SiLU(W1 u + b1)                   (hidden)
        H_pred = h2 = SiLU(W2 h1 + b2)             (hidden)
        delta  = W3 h2 + b3                        (latent_dim)
        Z_pred = LayerNorm(z + delta)              (latent_dim)

    ``forward_residual`` returns ``(H_pred, delta, Z_pred)``;
    ``forward_with_hidden`` returns ``(H_pred, Z_pred)``; ``forward`` returns
    ``Z_pred``.  ``layers`` is ``[emb, lin1, lin2, lin3, ln]``; ``_cache``
    holds the two SiLU pre-activations needed for replay, and only layer
    ``.x`` values plus ``_cache`` are needed by backward (LayerNorm
    recomputes from ``.x``), matching the trainer's save/restore pattern.
    """

    def __init__(self, latent_dim, n_actions, action_dim=32, hidden=256,
                 seed=0, norm_eps=1e-5):
        rng = np.random.default_rng(seed)
        self.latent_dim = int(latent_dim)
        self.n_actions = int(n_actions)
        self.action_dim = int(action_dim)
        self.hidden = int(hidden)
        self.norm_eps = float(norm_eps)
        self.emb = ActionEmbedding(self.n_actions, self.action_dim, rng=rng)
        self.lin1 = Linear(self.latent_dim + self.action_dim, self.hidden, rng)
        self.lin2 = Linear(self.hidden, self.hidden, rng)
        self.lin3 = Linear(self.hidden, self.latent_dim, rng)
        self.ln = LayerNorm(self.latent_dim, eps=norm_eps)
        self.layers = [self.emb, self.lin1, self.lin2, self.lin3, self.ln]
        # hidden-width-exposing sizes list: sizes[-2] is H_pred width.
        self.sizes = [self.latent_dim + self.action_dim, self.hidden,
                      self.hidden, self.latent_dim]
        self._cache = []

    def _parts(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.latent_dim + self.n_actions:
            raise ValueError(
                f"predictor expects (B,{self.latent_dim + self.n_actions}), "
                f"got {x.shape}")
        return x[:, :self.latent_dim], x[:, self.latent_dim:]

    def _forward_impl(self, x):
        z, a_oh = self._parts(x)
        e = self.emb.forward(a_oh)
        u = np.concatenate([z, e], axis=1)
        h1_pre = self.lin1.forward(u)
        h1 = silu(h1_pre)
        h2_pre = self.lin2.forward(h1)
        h2 = silu(h2_pre)
        delta = self.lin3.forward(h2)
        z_pred = self.ln.forward(z + delta)
        self._cache = [h1_pre, h2_pre]
        return h2, delta, z_pred

    def forward(self, x):
        return self._forward_impl(x)[2]

    def forward_with_hidden(self, x):
        h2, _, z_pred = self._forward_impl(x)
        return h2, z_pred

    def forward_residual(self, x):
        return self._forward_impl(x)

    def backward_from_sites(self, grad_z, grad_h=None):
        grad_z = np.asarray(grad_z, dtype=np.float32)
        if not self._cache:
            raise ValueError(
                "predictor backward called without a forward pass")
        h1_pre, h2_pre = self._cache
        g_pre = self.ln.backward(grad_z)              # dL/d(z + delta)
        g_z_skip = g_pre
        g_h2 = self.lin3.backward(g_pre)
        if grad_h is not None:
            grad_h = np.asarray(grad_h, dtype=np.float32)
            if grad_h.shape != h2_pre.shape:
                raise ValueError(
                    f"grad_h shape {grad_h.shape} does not match H_pred "
                    f"shape {h2_pre.shape}")
            g_h2 = g_h2 + grad_h
        g_h1 = self.lin2.backward(silu_backward(g_h2, h2_pre))
        g_u = self.lin1.backward(silu_backward(g_h1, h1_pre))
        D = self.latent_dim
        self.emb.backward(g_u[:, D:])
        g_z = g_z_skip + g_u[:, :D]
        zeros = np.zeros((g_z.shape[0], self.n_actions), dtype=np.float32)
        return np.concatenate([g_z, zeros], axis=1).astype(np.float32)

    def backward(self, grad_z):
        return self.backward_from_sites(grad_z, None)

    def params_and_grads(self):
        out = []
        for l in self.layers:
            out.append((l.W, l.gW))
            out.append((l.b, l.gb))
        return out

    def parameters(self):
        p = {}
        for i, l in enumerate(self.layers):
            p[f"{i}.W"] = l.W.copy()
            p[f"{i}.b"] = l.b.copy()
        return p

    def load_parameters(self, p):
        for i, l in enumerate(self.layers):
            w = np.asarray(p[f"{i}.W"], dtype=np.float32)
            b = np.asarray(p[f"{i}.b"], dtype=np.float32)
            if w.shape != l.W.shape or b.shape != l.b.shape:
                raise ValueError(
                    f"layer {i} parameter shape mismatch: got {w.shape}/"
                    f"{b.shape}, expected {l.W.shape}/{l.b.shape}")
            l.W[:] = w
            l.b[:] = b
