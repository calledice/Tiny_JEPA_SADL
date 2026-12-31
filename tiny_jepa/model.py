"""TinyJEPA: a tiny action-conditioned Joint Embedding Predictive Architecture.

The whole model: an encoder, an action-conditioned latent predictor (the
"world model"), a reward head (the "cost"), a decoder (visualizes imagined
latents), and auxiliary perception heads. Pure numpy, no dependencies.

Typical workflow::

    from tiny_jepa import TinyJEPA, OrbyWorld

    model = TinyJEPA.load("tiny_jepa/checkpoints/orby_v1.npz")
    env = OrbyWorld(seed=0)
    frame = env.render()            # (32, 32) float32 in [0, 1]

    # Imagine: what happens if I go right, right, up?
    z = model.encode(frame)
    future = model.imagine(z, [4, 4, 1])       # 3 latent states
    dream_frames = [model.decode(fz) for fz in future]

    # Perceive + act: where is the pellet, and what should I do?
    pellet_xy = model.perceive_pellet(frame)
    action = model.plan(frame, agent_xy=env.agent)
"""

import json
import numpy as np

from .nn import MLP, ResidualMLP, ActionBiasResidualMLP
from .cnn import CNNEncoderNet, ActionConditionedResidualPredictor

CANVAS = 32
PATCH = 8
N_ACTIONS = 5
LATENT_DIM = 32

# Opt-in CNN architecture defaults (the recommendation's 128-d starting point;
# not an experimentally validated optimum).
ARCHITECTURES = ("mlp", "cnn")
CNN_ENCODER_DIM = 128
CNN_LATENT_DIM = 128
CNN_ACTION_DIM = 32
CNN_PRED_HIDDEN = 256
CNN_SUBJECTS = ("enc", "pred", "reward", "done", "dec", "pellet", "agenth")

# (dx, dy) per action index: 0=stay, 1=up, 2=down, 3=left, 4=right
ACTION_DELTAS = np.array([
    [0.0, 0.0],
    [0.0, -2.0],
    [0.0, 2.0],
    [-2.0, 0.0],
    [2.0, 0.0],
], dtype=np.float32)

ARCH = {
    "enc": [1024, 128, 64, 32],
    "pred": [37, 64, 32],
    "reward": [37, 64, 1],
    "dec": [32, 64, 1024],
    "pellet": [32, 32, 2],
    "agenth": [32, 32, 2],
}

CAPACITIES = ("default", "expanded")

SUBJECTS = ("enc", "pred", "reward", "dec", "pellet", "agenth")


def arch_spec(capacity, latent_dim=LATENT_DIM, n_actions=N_ACTIONS):
    """Return the ordered architecture dict for an opt-in capacity setting.

    ``"default"`` is the original tiny-jepa architecture (bitwise unchanged).
    ``"expanded"`` is the opt-in wider world model: the input layer (1024)
    and latent width (``latent_dim``) are unchanged, while the encoder hidden
    layers widen from 128->64 to 256->128, the predictor hidden layer from
    64 to 128, and the reward/decoder hidden layers uniformly from 64 to 128.
    The auxiliary perception heads keep their default shapes.
    """
    if capacity not in CAPACITIES:
        raise ValueError(
            f"capacity must be one of {CAPACITIES}, got {capacity!r}")
    if capacity == "default":
        return {
            k: ([1024, 128, 64, latent_dim] if k == "enc"
                else [latent_dim + n_actions, 64, latent_dim] if k == "pred"
                else [latent_dim + n_actions, 64, 1] if k == "reward"
                else [latent_dim, 64, 1024] if k == "dec"
                else [latent_dim, latent_dim, 2])
            for k in SUBJECTS}
    return {
        k: ([1024, 256, 128, latent_dim] if k == "enc"
            else [latent_dim + n_actions, 128, latent_dim] if k == "pred"
            else [latent_dim + n_actions, 128, 1] if k == "reward"
            else [latent_dim, 128, 1024] if k == "dec"
            else [latent_dim, latent_dim, 2])
        for k in SUBJECTS}


def cnn_arch_spec(encoder_dim=CNN_ENCODER_DIM, latent_dim=CNN_LATENT_DIM,
                  n_actions=N_ACTIONS, action_dim=CNN_ACTION_DIM,
                  pred_hidden=CNN_PRED_HIDDEN):
    """Return the nominal architecture dict for ``architecture="cnn"``.

    ``enc`` is the CNN encoder (H, ``encoder_dim``) + projector (Z,
    ``latent_dim``) bundle; ``pred`` lists the predictor's ``[in, hidden,
    latent]`` width (input is ``[z | action_embedding]``, see
    :class:`tiny_jepa.cnn.ActionConditionedResidualPredictor`).  ``reward``
    and ``done`` read ``[z | one_hot(a)]``; ``dec`` and the perception heads
    read ``z``.  Only two architectures exist: ``"mlp"`` (the original,
    bitwise-unchanged default) and ``"cnn"`` (this opt-in CNN design).
    """
    return {
        "enc": [1024, int(encoder_dim), int(latent_dim)],
        "pred": [int(latent_dim) + int(action_dim), int(pred_hidden),
                 int(latent_dim)],
        "reward": [int(latent_dim) + int(n_actions), 128, 1],
        "done": [int(latent_dim) + int(n_actions), 128, 1],
        "dec": [int(latent_dim), 128, 1024],
        "pellet": [int(latent_dim), 128, 2],
        "agenth": [int(latent_dim), 128, 2],
    }


def to_patches(frames):
    """(B,32,32) -> (B,1024): 8x8 patches, row-major, flattened."""
    frames = np.asarray(frames, dtype=np.float32)
    single = frames.ndim == 2
    if single:
        frames = frames[None]
    B = frames.shape[0]
    p = frames.reshape(B, CANVAS // PATCH, PATCH, CANVAS // PATCH, PATCH)
    out = p.transpose(0, 1, 3, 2, 4).reshape(B, -1)
    return out[0] if single else out


def from_patches(patches):
    """(B,1024) -> (B,32,32): inverse of to_patches."""
    patches = np.asarray(patches, dtype=np.float32)
    single = patches.ndim == 1
    if single:
        patches = patches[None]
    B = patches.shape[0]
    p = patches.reshape(B, CANVAS // PATCH, CANVAS // PATCH, PATCH, PATCH)
    out = p.transpose(0, 1, 3, 2, 4).reshape(B, CANVAS, CANVAS)
    return out[0] if single else out


def one_hot(actions, n=N_ACTIONS):
    a = np.asarray(actions, dtype=int).ravel()
    oh = np.zeros((a.shape[0], n), dtype=np.float32)
    oh[np.arange(a.shape[0]), np.clip(a, 0, n - 1)] = 1.0
    return oh


class TinyJEPA:
    """Action-conditioned JEPA world model.

    ``architecture="mlp"`` (default) is the original tiny-jepa model, bitwise
    unchanged.  ``architecture="cnn"`` (opt-in) selects the CNN-based
    Action-Conditioned JEPA: a conv encoder (``H = encoder_dim``, default
    128) -> LayerNorm projector (``Z = latent_dim``, default 128), an
    action-embedding residual predictor ``Z_pred = LayerNorm(z + delta)``,
    and a ``done`` auxiliary head in addition to the reward head.  The
    predictor is always residual for the CNN architecture
    (``self.pred_residual is True``); ``capacity`` and ``action_bias`` only
    apply to the MLP architecture.
    """

    def __init__(self, latent_dim=None, n_actions=N_ACTIONS, seed=0,
                 pred_residual=False, action_bias=False, capacity="default",
                 architecture="mlp", encoder_dim=CNN_ENCODER_DIM,
                 action_dim=CNN_ACTION_DIM, pred_hidden=CNN_PRED_HIDDEN):
        if architecture not in ARCHITECTURES:
            raise ValueError(
                f"architecture must be one of {ARCHITECTURES}, "
                f"got {architecture!r}")
        self.architecture = architecture
        self.n_actions = n_actions
        if architecture == "mlp":
            if latent_dim is None:
                latent_dim = LATENT_DIM
            self.latent_dim = latent_dim
            self.pred_residual = bool(pred_residual)
            self.action_bias = bool(action_bias)
            if capacity not in CAPACITIES:
                raise ValueError(
                    f"capacity must be one of {CAPACITIES}, got {capacity!r}")
            self.capacity = capacity
            if self.action_bias and not self.pred_residual:
                raise ValueError(
                    "action_bias=True requires pred_residual=True")
            arch = arch_spec(capacity, latent_dim, n_actions)
            self.arch = arch
            self.nets = {}
            for i, (k, v) in enumerate(arch.items()):
                if k == "pred" and self.pred_residual:
                    if self.action_bias:
                        # Opt-in direct action channel:
                        # delta = MLP(z,a) + E[a] with a zero-initialised
                        # (n_actions, latent_dim) table.
                        self.nets[k] = ActionBiasResidualMLP(
                            v, seed=seed + i, skip_dim=latent_dim,
                            n_actions=n_actions)
                    else:
                        # Same parameter shapes / checkpoint keys as MLP; the
                        # skip adds the input latent z to the predictor output.
                        self.nets[k] = ResidualMLP(v, seed=seed + i,
                                                   skip_dim=latent_dim)
                else:
                    self.nets[k] = MLP(v, seed=seed + i)
            self.subjects = SUBJECTS
            self.hidden_dim = arch["enc"][-2]
            return
        # ---- opt-in CNN architecture ------------------------------------
        if capacity != "default":
            raise ValueError(
                "capacity options are only supported for architecture='mlp'")
        if action_bias:
            raise ValueError(
                "action_bias is only supported for architecture='mlp'")
        if latent_dim is None:
            latent_dim = CNN_LATENT_DIM
        self.latent_dim = int(latent_dim)
        self.pred_residual = True
        self.action_bias = False
        self.capacity = "default"
        self.encoder_dim = int(encoder_dim)
        self.action_dim = int(action_dim)
        self.pred_hidden = int(pred_hidden)
        arch = cnn_arch_spec(self.encoder_dim, self.latent_dim, n_actions,
                             self.action_dim, self.pred_hidden)
        self.arch = arch
        self.nets = {
            "enc": CNNEncoderNet(
                encoder_dim=self.encoder_dim, latent_dim=self.latent_dim,
                seed=seed + 0),
            "pred": ActionConditionedResidualPredictor(
                latent_dim=self.latent_dim, n_actions=n_actions,
                action_dim=self.action_dim, hidden=self.pred_hidden,
                seed=seed + 1),
            "reward": MLP(arch["reward"], seed=seed + 2),
            "done": MLP(arch["done"], seed=seed + 3),
            "dec": MLP(arch["dec"], seed=seed + 4),
            "pellet": MLP(arch["pellet"], seed=seed + 5),
            "agenth": MLP(arch["agenth"], seed=seed + 6),
        }
        self.subjects = CNN_SUBJECTS
        self.hidden_dim = self.encoder_dim

    # ---- core JEPA ops -------------------------------------------------
    def encode(self, frame):
        """(32,32) grayscale frame -> (latent_dim,) latent vector."""
        return self.nets["enc"].forward(to_patches(frame)[None])[0]

    def encode_batch(self, frames):
        """(B,32,32) -> (B,latent_dim)."""
        return self.nets["enc"].forward(to_patches(frames))

    def encode_with_hidden(self, frame):
        """(32,32) frame -> (hidden representation H, latent output Z)."""
        h, z = self.encode_with_hidden_batch(frame[None])
        return h[0], z[0]

    def encode_with_hidden_batch(self, frames):
        """(B,32,32) -> (H:(B,hidden_dim), Z:(B,latent_dim)).

        H is the encoder representation: the MLP encoder's final hidden
        activation (post-ReLU, width ``arch['enc'][-2]``), or for the CNN
        architecture the conv encoder's output after its final LayerNorm
        (width ``encoder_dim``, default 128).  Z is the final output: the
        output projection (MLP) or the LayerNorm projector (CNN), width
        ``latent_dim``.  H is the site SADL's supply constraint writes to.
        """
        return self.nets["enc"].forward_with_hidden(to_patches(frames))

    def predict_batch(self, z, actions):
        """Batched predictor step: z (D,) or (B,D), actions (B,) or scalar.

        Returns the predictor's output latent ``Z_pred`` with shape (D,) for a
        single latent or (B,D) for a batch.  The forward pass is identical to
        ``nets['pred'].forward(concat([z, one_hot(action)]))``.
        """
        z = np.asarray(z, dtype=np.float32)
        single = z.ndim == 1
        if single:
            z = z[None]
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"z must have shape (D,) or (B,{self.latent_dim}), "
                f"got {z.shape}")
        actions = np.asarray(actions, dtype=int).ravel()
        if actions.shape[0] != z.shape[0]:
            raise ValueError(
                f"expected {z.shape[0]} actions, got {actions.shape[0]}")
        if actions.size and (actions.min() < 0
                             or actions.max() >= self.n_actions):
            raise ValueError("actions must be in [0, n_actions)")
        x = np.concatenate(
            [z, one_hot(actions, self.n_actions)], axis=1)
        out = self.nets["pred"].forward(x)
        return out[0] if single else out

    def predict_with_hidden_batch(self, z, actions):
        """Return predictor hidden representation H_pred and output Z_pred.

        H_pred is the predictor's final hidden activation ((B, 64) for the
        default MLP width; (B, 256) post-SiLU for the CNN predictor) and
        Z_pred is its output latent ((B, latent_dim)).  The forward pass is
        identical to ``predict_batch``; exposing the two sites lets one-sided
        geometric gradients (for example SIGReg demand / SADL supply) be
        written to the predictor's hidden site without changing the output
        projection's ordinary gradients or adding parameters.
        """
        z = np.asarray(z, dtype=np.float32)
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"z must have shape (B,{self.latent_dim}), got {z.shape}")
        actions = np.asarray(actions, dtype=int).ravel()
        if actions.shape[0] != z.shape[0]:
            raise ValueError(
                f"expected {z.shape[0]} actions, got {actions.shape[0]}")
        if actions.size and (actions.min() < 0
                             or actions.max() >= self.n_actions):
            raise ValueError("actions must be in [0, n_actions)")
        x = np.concatenate(
            [z, one_hot(actions, self.n_actions)], axis=1)
        return self.nets["pred"].forward_with_hidden(x)

    def predict_with_residual_batch(self, z, actions):
        """Return ``(H_pred, delta, Z_pred)`` of a residual predictor.

        ``Z_pred = z + delta`` for the MLP residual predictor; for the CNN
        architecture ``Z_pred = LayerNorm(z + delta)`` with the action
        embedding in the delta MLP.  Requires a model built with
        ``pred_residual=True`` (always true for ``architecture="cnn"``).
        When ``action_bias=True`` (MLP only), ``delta`` also includes the
        direct per-action bias ``E[a]``: ``delta = MLP(z, a) + E[a]``.  This
        is the predictor's action-residual channel exposed for diagnostics
        and the residual-site SADL geometry.
        """
        if not self.pred_residual:
            raise ValueError(
                "predict_with_residual_batch requires pred_residual=True")
        z = np.asarray(z, dtype=np.float32)
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(
                f"z must have shape (B,{self.latent_dim}), got {z.shape}")
        actions = np.asarray(actions, dtype=int).ravel()
        if actions.shape[0] != z.shape[0]:
            raise ValueError(
                f"expected {z.shape[0]} actions, got {actions.shape[0]}")
        if actions.size and (actions.min() < 0
                             or actions.max() >= self.n_actions):
            raise ValueError("actions must be in [0, n_actions)")
        x = np.concatenate([z, one_hot(actions, self.n_actions)], axis=1)
        return self.nets["pred"].forward_residual(x)

    def imagine_batch(self, z0, action_seqs, return_hidden=False):
        """Batched imagination: z0 (D,) or (K,D), action_seqs (K,H).

        Returns ``(K,H,latent_dim)`` imagined latents.  With
        ``return_hidden=True`` returns ``(traj, hidden_traj)`` where
        ``hidden_traj`` is ``(K,H,predictor_hidden_dim)``.  The rollout uses
        only the learned predictor and the supplied candidate actions; no
        environment state, coordinates or perception heads are touched.
        """
        action_seqs = np.asarray(action_seqs, dtype=int)
        if action_seqs.ndim != 2:
            raise ValueError("action_seqs must have shape (K,H)")
        K, H = action_seqs.shape
        if action_seqs.size and (action_seqs.min() < 0
                                 or action_seqs.max() >= self.n_actions):
            raise ValueError("action_seqs entries must be in [0, n_actions)")
        z0 = np.asarray(z0, dtype=np.float32)
        if z0.ndim == 1:
            if z0.shape[0] != self.latent_dim:
                raise ValueError("z0 width does not match latent_dim")
            Z = np.tile(z0, (K, 1)).astype(np.float32)
        elif z0.ndim == 2:
            if z0.shape != (K, self.latent_dim):
                raise ValueError(
                    f"z0 shape {z0.shape} does not match (K,latent_dim)")
            Z = z0.astype(np.float32).copy()
        else:
            raise ValueError("z0 must be (D,) or (K,D)")
        D = self.latent_dim
        traj = np.empty((K, H, D), dtype=np.float32)
        hidden = (np.empty((K, H, self.nets["pred"].sizes[-2]),
                           dtype=np.float32) if return_hidden else None)
        pred = self.nets["pred"]
        for t in range(H):
            x = np.concatenate(
                [Z, one_hot(action_seqs[:, t], self.n_actions)], axis=1)
            if return_hidden:
                h_t, Z = pred.forward_with_hidden(x)
                hidden[:, t] = h_t
            else:
                Z = pred.forward(x)
            Z = Z.astype(np.float32)
            traj[:, t] = Z
        if return_hidden:
            return traj, hidden
        return traj

    def imagine(self, z, actions):
        """Roll the predictor forward: z (latent_dim,), actions (list of int)
        -> array (len(actions), latent_dim) of imagined future latents."""
        z = np.asarray(z, dtype=np.float32).ravel()
        out = []
        for a in actions:
            z = self.nets["pred"].forward(
                np.concatenate(
                    [z, one_hot([a], self.n_actions)[0]])[None])[0]
            out.append(z.copy())
        return np.array(out)

    def decode(self, z):
        """latent -> (32,32) reconstructed/predicted frame in [0,1]-ish."""
        img = from_patches(self.nets["dec"].forward(np.asarray(z, np.float32)[None])[0])
        return np.clip(img, 0.0, 1.0)

    def dream(self, frame, actions):
        """frame + action sequence -> decoded frames of the imagined future."""
        return [self.decode(fz) for fz in self.imagine(self.encode(frame), actions)]

    # ---- perception / cost ---------------------------------------------
    def perceive_pellet(self, frame):
        """Where the model thinks the pellet is, in pixels. Learned vision."""
        return self.nets["pellet"].forward(self.encode(frame)[None])[0] * CANVAS

    def perceive_agent(self, frame):
        """Where the model thinks the agent is, in pixels (auxiliary head)."""
        return self.nets["agenth"].forward(self.encode(frame)[None])[0] * CANVAS

    def predict_reward(self, z, action):
        """Predicted shaped reward for (latent, action)."""
        z = np.asarray(z, dtype=np.float32).ravel()
        return float(self.nets["reward"].forward(
            np.concatenate([z, one_hot([action], self.n_actions)[0]])[None])[0, 0])

    def predict_done(self, z, action):
        """Predicted terminal probability for (latent, action).

        Only the CNN architecture has a ``done`` auxiliary head; calling this
        on an MLP model raises ``ValueError``.
        """
        if "done" not in self.nets:
            raise ValueError("this model has no done head")
        z = np.asarray(z, dtype=np.float32).ravel()
        logit = float(self.nets["done"].forward(
            np.concatenate([z, one_hot([action], self.n_actions)[0]])[None])[0, 0])
        return 1.0 / (1.0 + np.exp(-logit))

    # ---- planning --------------------------------------------------------
    def plan(self, frame, agent_xy, pellet_xy=None):
        """Greedy 1-step planner: simulate each move's kinematics, pick the
        action minimizing predicted distance to the (perceived) pellet.
        agent_xy is proprioception (the controller knows its own body);
        the pellet position comes from learned vision unless given."""
        if pellet_xy is None:
            pellet_xy = self.perceive_pellet(frame)
        pellet_xy = np.asarray(pellet_xy, dtype=np.float32)
        agent_xy = np.asarray(agent_xy, dtype=np.float32)
        best, best_d = 0, float("inf")
        for a, (dx, dy) in enumerate(ACTION_DELTAS):
            nx = min(max(agent_xy[0] + dx, 2.5), CANVAS - 2.5)
            ny = min(max(agent_xy[1] + dy, 2.5), CANVAS - 2.5)
            d = (nx - pellet_xy[0]) ** 2 + (ny - pellet_xy[1]) ** 2
            if d < best_d:
                best_d, best = d, a
        return int(best)

    # ---- persistence -----------------------------------------------------
    def save(self, path):
        """Save checkpoint as .npz (arrays + json config)."""
        arrays = {}
        for name in self.subjects:
            for k, v in self.nets[name].parameters().items():
                arrays[f"{name}.{k}"] = v
        cfg = {
            "latent_dim": self.latent_dim, "n_actions": self.n_actions,
            "arch": self.arch, "subjects": list(self.subjects),
            "pred_residual": self.pred_residual,
        }
        if self.action_bias:
            # Omit the key for the default path so existing (action_bias=False)
            # checkpoints keep their exact serialized form.
            cfg["action_bias"] = True
        if self.capacity != "default":
            # Omit the key for the default path so existing checkpoints keep
            # their exact serialized form.
            cfg["capacity"] = self.capacity
        if self.architecture != "mlp":
            # Omit the key for the default MLP path so existing checkpoints
            # keep their exact serialized form.
            cfg["architecture"] = self.architecture
            cfg["encoder_dim"] = self.encoder_dim
            cfg["action_dim"] = self.action_dim
            cfg["pred_hidden"] = self.pred_hidden
        config = json.dumps(cfg)
        np.savez(path, config=np.array(config),
                 **{k: np.asarray(v) for k, v in arrays.items()})

    @classmethod
    def load(cls, path):
        """Load a checkpoint saved with .save()."""
        data = np.load(path, allow_pickle=True)
        config = json.loads(str(data["config"]))
        model = cls(latent_dim=config["latent_dim"],
                    n_actions=config["n_actions"], seed=0,
                    pred_residual=bool(config.get("pred_residual", False)),
                    action_bias=bool(config.get("action_bias", False)),
                    capacity=config.get("capacity", "default"),
                    architecture=config.get("architecture", "mlp"),
                    encoder_dim=config.get("encoder_dim", CNN_ENCODER_DIM),
                    action_dim=config.get("action_dim", CNN_ACTION_DIM),
                    pred_hidden=config.get("pred_hidden", CNN_PRED_HIDDEN))
        for name in config["subjects"]:
            params = {}
            for key in data.files:
                if key.startswith(name + "."):
                    params[key[len(name) + 1:]] = data[key]
            model.nets[name].load_parameters(params)
        return model
