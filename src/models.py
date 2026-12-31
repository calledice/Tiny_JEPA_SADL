"""Small JEPA-style world model and a faithful port of SADL's bridge term.

The SADL code follows ``CanonicalCapacityMatching`` with
``mode='reference_excitation_free_energy'`` from zju3dv/SADL
(src/model/collapse_study/regularizers.py).  We keep the same capacity
definitions and the same one-sided squared-log-gap bridge, adapted to a
flattened batch of latent samples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


# --------------------------------------------------------------------------- #
# SIGReg (copied from zju3dv/SADL src/model/module.py, with configurable width)
# --------------------------------------------------------------------------- #
class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer."""

    def __init__(self, knots: int = 17, num_proj: int = 256) -> None:
        super().__init__()
        self.num_proj = int(num_proj)
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        proj32 = proj.float()
        directions = torch.randn(
            proj32.size(-1), self.num_proj, device=proj.device, dtype=torch.float32
        )
        directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-8)
        x_t = (proj32 @ directions).unsqueeze(-1) * self.t
        error = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (error @ self.weights) * proj32.size(-2)
        return statistic.mean().to(dtype=proj.dtype)


# --------------------------------------------------------------------------- #
# SADL capacity helpers
# --------------------------------------------------------------------------- #
def _safe_cholesky(matrix: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
    """Cholesky with a small relative jitter fallback for rank-deficient data."""
    scale = matrix.diagonal().mean().clamp_min(1e-8)
    eye = torch.eye(matrix.size(0), device=matrix.device, dtype=matrix.dtype)
    for attempt in range(6):
        try:
            return torch.linalg.cholesky(matrix + (jitter * 10**attempt) * scale * eye)
        except RuntimeError:
            continue
    return torch.linalg.cholesky(
        matrix + (jitter * 10**6) * scale * eye + 1e-4 * eye
    )


def _marginal_capacity_fraction(flat: torch.Tensor, snr: float, eps: float) -> torch.Tensor:
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / float(flat.size(0))
    scale = cov.diagonal().mean().clamp_min(eps)
    normalized = cov / scale
    eye = torch.eye(normalized.size(0), device=flat.device, dtype=flat.dtype)
    sign, logdet = torch.linalg.slogdet(eye + snr * normalized)
    maximum = normalized.size(0) * math.log1p(snr)
    return (logdet / maximum).clamp(0.0, 1.0)


def _relative_excitation_capacity(
    flat: torch.Tensor, snr: float, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / float(flat.size(0))
    total_energy = flat.square().mean().clamp_min(eps)
    relative = cov / total_energy
    eye = torch.eye(relative.size(0), device=flat.device, dtype=flat.dtype)
    sign, logdet = torch.linalg.slogdet(eye + snr * relative)
    maximum = relative.size(0) * math.log1p(snr)
    capacity = (logdet / maximum).clamp(0.0, 1.0)
    energy_fraction = (cov.diagonal().mean() / total_energy).clamp(0.0, 1.0)
    return capacity, energy_fraction


def _canonical_capacity_fraction(
    h: torch.Tensor, z: torch.Tensor, ridge: float, snr: float, eps: float
) -> torch.Tensor:
    if not 0 < ridge < 1 or snr <= 0 or eps <= 0:
        raise ValueError("invalid canonical-capacity parameters")
    if h.shape != z.shape:
        raise ValueError(f"h/z must align: {tuple(h.shape)} vs {tuple(z.shape)}")
    h = h - h.mean(dim=0, keepdim=True)
    z = z - z.mean(dim=0, keepdim=True)
    n = float(h.size(0))
    cov_h = h.T @ h / n
    cov_z = z.T @ z / n
    cov_hz = h.T @ z / n
    scale_h = cov_h.diagonal().mean().clamp_min(eps)
    scale_z = cov_z.diagonal().mean().clamp_min(eps)
    eye_h = torch.eye(h.size(1), device=h.device, dtype=h.dtype)
    eye_z = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    chol_h = _safe_cholesky(cov_h + ridge * scale_h * eye_h)
    chol_z = _safe_cholesky(cov_z + ridge * scale_z * eye_z)
    left = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)
    canonical = torch.linalg.solve_triangular(chol_z, left.T, upper=False).T
    gram = canonical @ canonical.T if canonical.size(0) <= canonical.size(1) else canonical.T @ canonical
    rank = gram.size(0)
    eye = torch.eye(rank, device=gram.device, dtype=gram.dtype)
    sign, logdet = torch.linalg.slogdet(eye + snr * gram)
    maximum = rank * math.log1p(snr)
    return (logdet / maximum).clamp(0.0, 1.0)


def effective_rank(flat: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Shannon effective rank of the sample covariance."""
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / float(flat.size(0))
    eig = torch.linalg.eigvalsh(cov).clamp_min(eps)
    p = eig / eig.sum().clamp_min(eps)
    return torch.exp(-(p * p.log()).sum())


def participation_ratio(flat: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / float(flat.size(0))
    eig = torch.linalg.eigvalsh(cov).clamp_min(eps)
    return (eig.sum().square() / eig.square().sum().clamp_min(eps))


@dataclass
class SADLMetrics:
    loss: torch.Tensor
    output_loss: torch.Tensor
    bridge_loss: torch.Tensor
    target_health: torch.Tensor
    input_capacity: torch.Tensor
    canonical_capacity: torch.Tensor
    mincut_capacity: torch.Tensor
    output_excitation_capacity: torch.Tensor
    bridge_active: torch.Tensor
    effective_rank_h: torch.Tensor
    effective_rank_z: torch.Tensor


class SADLRegularizer(nn.Module):
    """SADL's one-sided supply/demand bridge plus the SIGReg demand term.

    ``use_sadl=False`` keeps the exact same SIGReg term and computes the
    bridge metrics for diagnostics, but multiplies the bridge by zero.  This
    yields the clean ablation: architecture, data, optimizer and demand
    regularizer are identical; only the supply correction is removed.
    """

    def __init__(
        self,
        *,
        use_sadl: bool = True,
        sigreg_weight: float = 0.015,
        sadl_weight: float = 0.01,
        ridge: float = 1e-3,
        snr: float = 9.0,
        demand_alpha: float = 0.5,
        num_proj: int = 256,
        eps: float = 1e-6,
        reference_batch: int | None = 256,
    ) -> None:
        super().__init__()
        self.sigreg = SIGReg(knots=17, num_proj=num_proj)
        self.use_sadl = bool(use_sadl)
        self.sigreg_weight = float(sigreg_weight)
        self.sadl_weight = float(sadl_weight)
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)
        # Upstream SIGReg scales with the batch of windows and is used with a
        # global batch of 256.  Normalizing to that batch keeps the demand
        # strength comparable when this small CPU study uses 16/64 windows.
        self.reference_batch = reference_batch
        self._collapse_ref: torch.Tensor | None = None
        self._collapse_ref_key: tuple[int, int] | None = None

    def _collapse_reference(self, z: torch.Tensor) -> torch.Tensor:
        key = (z.size(0), z.size(1))
        if self._collapse_ref is not None and self._collapse_ref_key == key:
            return self._collapse_ref
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            zeros = torch.zeros_like(z)
            ref = self.sigreg(zeros).float().reshape(())
        if not torch.isfinite(ref) or ref <= self.eps:
            ref = torch.ones((), device=z.device, dtype=torch.float32)
        self._collapse_ref = ref
        self._collapse_ref_key = key
        return ref

    def forward(self, h: torch.Tensor, z: torch.Tensor) -> SADLMetrics:
        # h, z are [batch, time, dim].  SADL's SIGReg is applied to the
        # [time, batch, dim] layout used by the reference implementation, so
        # its per-timestep averaging semantics are preserved.
        h_flat = h.reshape(-1, h.size(-1)).float()
        z_flat = z.reshape(-1, z.size(-1)).float()
        z_tbd = z.permute(1, 0, 2).float()
        batch = z.size(0)
        scale = (
            float(self.reference_batch) / float(batch)
            if self.reference_batch
            else 1.0
        )
        output_loss = self.sigreg(z_tbd) * scale
        d0 = self._collapse_reference(z_tbd) * scale
        output_free_energy = (output_loss / d0).detach()
        external_demand = (1.0 - output_free_energy).clamp(0.0, 1.0)

        z_detached = z_flat.detach()
        output_exc, _ = _relative_excitation_capacity(
            z_detached, self.snr, self.eps
        )
        target_health = (
            external_demand.pow(1.0 - self.demand_alpha)
            * output_exc.detach().pow(self.demand_alpha)
        )
        input_capacity, _ = _relative_excitation_capacity(
            h_flat, self.snr, self.eps
        )
        canonical = _canonical_capacity_fraction(
            h_flat, z_detached, self.ridge, self.snr, self.eps
        )
        mincut = torch.minimum(input_capacity, canonical)
        capacity_gap = F.relu(
            -torch.log(mincut + self.eps) + torch.log(target_health + self.eps)
        )
        bridge = capacity_gap.square()
        bridge_term = self.sadl_weight * bridge if self.use_sadl else bridge * 0.0
        loss = self.sigreg_weight * output_loss + bridge_term
        with torch.no_grad():
            er_h = effective_rank(h_flat)
            er_z = effective_rank(z_flat)
        return SADLMetrics(
            loss=loss,
            output_loss=output_loss,
            bridge_loss=bridge,
            target_health=target_health.detach(),
            input_capacity=input_capacity.detach(),
            canonical_capacity=canonical.detach(),
            mincut_capacity=mincut.detach(),
            output_excitation_capacity=output_exc.detach(),
            bridge_active=(capacity_gap > 0).float().detach(),
            effective_rank_h=er_h,
            effective_rank_z=er_z,
        )


# --------------------------------------------------------------------------- #
# World model
# --------------------------------------------------------------------------- #
class Encoder(nn.Module):
    def __init__(self, in_channels: int = 7, grid: int = 10, dim: int = 128) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(96, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.fc(self.conv(x)))


class Projector(nn.Module):
    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class Predictor(nn.Module):
    def __init__(self, dim: int = 128, n_actions: int = 4, action_dim: int = 32) -> None:
        super().__init__()
        self.action = nn.Embedding(n_actions, action_dim)
        self.net = nn.Sequential(
            nn.Linear(dim + action_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        a = self.action(action)
        delta = self.net(torch.cat([z, a], dim=-1))
        return self.norm(z + delta)


class WorldModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 7,
        grid: int = 10,
        dim: int = 128,
        n_actions: int = 4,
        use_sadl: bool = True,
        sigreg_weight: float = 0.015,
        sadl_weight: float = 0.01,
        num_proj: int = 256,
        reference_batch: int | None = 256,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(in_channels, grid, dim)
        self.projector = Projector(dim)
        self.predictor = Predictor(dim, n_actions)
        self.reward_head = nn.Sequential(
            nn.Linear(dim, 128), nn.SiLU(), nn.Linear(128, 1)
        )
        self.done_head = nn.Sequential(
            nn.Linear(dim, 128), nn.SiLU(), nn.Linear(128, 1)
        )
        self.regularizer = SADLRegularizer(
            use_sadl=use_sadl,
            sigreg_weight=sigreg_weight,
            sadl_weight=sadl_weight,
            num_proj=num_proj,
            reference_batch=reference_batch,
        )
        self.dim = dim

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        return self.projector(h)

    def encode_sequence(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = obs.shape[:2]
        h = self.encoder(obs.reshape(b * t, *obs.shape[2:])).reshape(b, t, -1)
        z = self.projector(h.reshape(b * t, -1)).reshape(b, t, -1)
        return h, z

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.predictor(z, action)

    def heads(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.reward_head(z).squeeze(-1), self.done_head(z).squeeze(-1)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """actions [B,H] -> imagined latents [B,H+1,D], including z0."""
        zs = [z0]
        z = z0
        for t in range(actions.size(1)):
            z = self.predict_next(z, actions[:, t])
            zs.append(z)
        return torch.stack(zs, dim=1)