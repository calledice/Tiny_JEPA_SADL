"""Supply And Demand Loss (SADL) for tiny-jepa, in pure NumPy.

Paper formulas (v2)
-------------------
Reference: "SADL: On the Demand-Supply Geometry of Representation Collapse"
(Junhan Sun et al., arXiv:2611.21596v2, 2026-12-17).  Equation numbers below
are from that version.  The encoder is viewed as a serial channel ``H -> Z``::

    F_exc(U) = log det(I + gamma * Sigma_U / e_U)
               / (m_U * log(1 + gamma * d_U / m_U)),
               m_U = min(d_U, N - 1)                             [Eq. 3]

    F_tr(H, Z) = log det(I + gamma * K^T K) / (m * log(1 + gamma)),
                 K = A_H^{-1/2} Sigma_HZ A_Z^{-1/2},
                 A_U = Sigma_U + rho * tau_U * I,
                 tau_U = max(tr(Sigma_U) / d_U, eps),
                 m = min(d_H, d_Z, N - 1)                        [Eq. 4-5]

    F_reg(Z) = clip(1 - D(Z) / D(0), 0, 1)                      [Eq. 6]
    q        = exp((1 - alpha) * log(q_reg + eps)
                   + alpha * log(q_exc + eps))                  [Alg. 1]
    k        = min(F_exc(H), F_tr(H, sg(Z)))                    [Eq. 8]
    S        = [log(q + eps) - log(k + eps)]_+^2                [Eq. 9]
    L        = L_task + lambda_D * D(Z) + lambda_S * S(H, sg(Z)) [Eq. 10]

``Sigma_U`` is the population covariance (denominator ``N``) of the centered
samples, ``e_U = max(mean(U**2), eps)`` is the uncentered mean energy per
coordinate, and ``D(0)`` is the Demand Regularizer value on a shape-matched
all-zero input (cached per shape).  ``q``, ``q_reg``, ``q_exc`` and every
``Z``-side term are detached: the supply term produces a gradient on ``H``
only and adds no trainable parameters.

Paper vs official repository
----------------------------
Official PyTorch code: https://github.com/zju3dv/SADL,
``src/model/collapse_study/regularizers.py``, ``CanonicalCapacityMatching``
mode ``"reference_excitation_free_energy"`` (verified 2026-12-28 against
``main``).  That file differs from paper v2 in two places:

1. Capacity denominators.  The paper (Eq. 3, 5, Appendix A.2-A.3) counts the
   modes the batch can support (``min(d, N-1)``); the released code divides
   the excitation log-det by ``d * log(1 + gamma)`` and the transmission
   log-det by ``min(d_H, d_Z) * log(1 + gamma)``.  They coincide whenever
   ``N - 1 >= max(d_H, d_Z)`` (e.g. tiny-jepa's default batch 256 with
   ``d_H = 64``, ``d_Z = 32``) and differ for smaller batches.
2. Demand smoothing.  Paper Algorithm 1 puts ``eps`` inside the geometric
   interpolation (``q = exp((1-alpha) log(q_reg+eps) + alpha log(q_exc+eps))``);
   the released code computes ``q = q_reg**(1-alpha) * q_exc**alpha`` and adds
   ``eps`` only in ``log(q + eps)``.  They agree in the interior up to
   ``O(eps)`` and differ at the zero-demand corner: when ``q = k = 0`` the
   paper gives ``S = (log 2)**2`` while the released code gives ``S = 0``.

This module defaults to the paper (``"paper"``) and accepts
``capacity_normalization="official_code"`` and/or
``demand_smoothing="official_code"`` to reproduce the released behaviour.
"""

from __future__ import annotations

import math

import numpy as np

_MODES = ("paper", "official_code")


def _as_2d(name, value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2:
        raise ValueError(f"{name} must be rank 2, got shape {value.shape}")
    if value.shape[0] < 2:
        raise ValueError(f"{name} requires at least two samples")
    if min(value.shape) < 1:
        raise ValueError(f"{name} must have non-zero width")
    return value


def _check_mode(name, value):
    if value not in _MODES:
        raise ValueError(f"{name} must be one of {_MODES}, got {value!r}")
    return value


def _check_positive(snr, eps):
    if snr <= 0.0 or eps <= 0.0:
        raise ValueError("snr and eps must be positive")


def effective_rank(values):
    """Effective rank, top-eigenvalue share and centered-energy fraction.

    ``effective_rank`` is ``exp(entropy(p))`` for the eigenvalues ``p`` of the
    population covariance normalized to sum to one (Roy & Vetterli, 2007).
    ``centered_energy_fraction`` is the paper's ``f_U`` (Eq. 2): the share of
    total mean square energy carried by centered sample variation.
    """
    values = _as_2d("values", values)
    centered = values - values.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / values.shape[0]
    eigenvalues = np.linalg.eigvalsh(covariance).clip(min=0.0)
    total = float(eigenvalues.sum())
    if total <= 1e-12:
        return {
            "effective_rank": 0.0,
            "top_eigen_share": 0.0,
            "centered_energy_fraction": 0.0,
        }
    weights = eigenvalues / total
    nz = weights[weights > 0.0]
    rank = float(np.exp(-(nz * np.log(nz)).sum()))
    centered_fraction = total / values.shape[1] / max(
        float(np.mean(values * values)), 1e-12)
    return {
        "effective_rank": rank,
        "top_eigen_share": float(eigenvalues[-1] / total),
        "centered_energy_fraction": float(np.clip(centered_fraction, 0.0, 1.0)),
    }


def _excitation_capacity_and_grad(values, snr, eps,
                                  normalization="paper"):
    """Finite-SNR excitation capacity ``F_exc`` and ``dF_exc/dvalues``.

    Gradient retains both the covariance path and (when active) the
    uncentered energy ``e_U`` path, as in paper Appendix A.6 / Eq. 13.
    """
    values = _as_2d("values", values)
    _check_positive(snr, eps)
    _check_mode("normalization", normalization)
    batch, dim = values.shape
    centered = values - values.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / batch
    energy_raw = float(np.mean(values * values))
    energy = max(energy_raw, eps)
    relative_covariance = covariance / energy
    matrix = np.eye(dim, dtype=np.float64) + snr * relative_covariance
    sign, logdet = np.linalg.slogdet(matrix)
    if not np.isfinite(logdet) or sign <= 0:
        raise np.linalg.LinAlgError(
            "SADL excitation-capacity matrix is not positive definite")
    if normalization == "paper":
        modes = min(dim, batch - 1)
        maximum = modes * math.log1p(snr * dim / modes)
    else:  # official_code
        maximum = dim * math.log1p(snr)
    raw_capacity = float(logdet / maximum)
    capacity = float(np.clip(raw_capacity, 0.0, 1.0))
    centered_energy_fraction = float(
        np.clip(np.trace(covariance) / dim / energy, 0.0, 1.0))
    if raw_capacity <= 0.0 or raw_capacity >= 1.0:
        return capacity, np.zeros_like(values), centered_energy_fraction

    # d logdet(I + snr * R) / dR = snr * (I + snr * R)^-1.
    grad_relative_cov = (snr / maximum) * np.linalg.inv(matrix)
    grad = (2.0 / batch) * (centered @ (grad_relative_cov / energy))
    if energy_raw > eps:
        # R = covariance / energy; include d(1/energy)/dvalues.
        grad_energy = -float(
            np.sum(grad_relative_cov * relative_covariance)) / energy
        grad = grad + grad_energy * (2.0 * values / (batch * dim))
    # When the energy floor is active, energy == eps is constant and only the
    # covariance path contributes (directional derivative of max is zero).
    return capacity, grad, centered_energy_fraction


def relative_excitation_capacity(values, *, snr=9.0, eps=1e-6,
                                 normalization="paper"):
    """Scalar excitation capacity ``F_exc`` relative to total feature energy."""
    _check_positive(snr, eps)
    _check_mode("normalization", normalization)
    capacity, _, _ = _excitation_capacity_and_grad(
        values, snr, eps, normalization=normalization)
    return capacity


def _canonical_capacity_and_grad(h, z, ridge, snr, eps,
                                 normalization="paper"):
    """Finite-SNR transmission capacity ``F_tr(H, Z)`` and ``dF_tr/dH``.

    ``z`` is held fixed (detached); only the gradient with respect to ``h`` is
    returned.  The relative ridge scale ``tau_H`` keeps its gradient (paper
    Appendix A.3), while ``tau_Z`` is constant because ``Z`` is detached.
    Cholesky whitening follows paper Appendix B: ``K~ = L_H^{-1} Sigma_HZ
    L_Z^{-T}`` has the same singular values as ``K``.
    """
    h = _as_2d("h", h)
    z = _as_2d("z", z)
    _check_positive(snr, eps)
    _check_mode("normalization", normalization)
    if h.shape[0] != z.shape[0]:
        raise ValueError(
            f"h and z must have the same batch size, got {h.shape[0]} "
            f"and {z.shape[0]}")
    batch, dh = h.shape
    dz = z.shape[1]
    hc = h - h.mean(axis=0, keepdims=True)
    zc = z - z.mean(axis=0, keepdims=True)
    covariance_h = hc.T @ hc / batch
    covariance_z = zc.T @ zc / batch
    covariance_hz = hc.T @ zc / batch

    scale_h_raw = float(np.trace(covariance_h) / dh)
    scale_z_raw = float(np.trace(covariance_z) / dz)
    scale_h = max(scale_h_raw, eps)
    scale_z = max(scale_z_raw, eps)
    lhs = covariance_h + ridge * scale_h * np.eye(dh, dtype=np.float64)
    rhs = covariance_z + ridge * scale_z * np.eye(dz, dtype=np.float64)
    chol_h = np.linalg.cholesky(lhs)
    chol_z = np.linalg.cholesky(rhs)

    left_whitened = np.linalg.solve(chol_h, covariance_hz)
    canonical = np.linalg.solve(chol_z, left_whitened.T).T
    gram = (canonical @ canonical.T if dh <= dz
            else canonical.T @ canonical)
    rank = gram.shape[0]
    matrix = np.eye(rank, dtype=np.float64) + snr * gram
    sign, logdet = np.linalg.slogdet(matrix)
    if not np.isfinite(logdet) or sign <= 0:
        raise np.linalg.LinAlgError(
            "SADL canonical-capacity matrix is not positive definite")
    if normalization == "paper":
        modes = min(dh, dz, batch - 1)
        maximum = modes * math.log1p(snr)
    else:  # official_code
        maximum = rank * math.log1p(snr)
    raw_capacity = float(logdet / maximum)
    capacity = float(np.clip(raw_capacity, 0.0, 1.0))
    if raw_capacity <= 0.0 or raw_capacity >= 1.0:
        return capacity, np.zeros_like(h)

    # Capacity gradient through the canonical Gram matrix.
    grad_gram = (snr / maximum) * np.linalg.inv(matrix)
    if dh <= dz:
        grad_canonical = 2.0 * (grad_gram @ canonical)
    else:
        grad_canonical = 2.0 * (canonical @ grad_gram)

    # C = A_left L_z^{-T}; A_left = L_h^{-1} Sigma_HZ (z detached).
    grad_left_whitened = np.linalg.solve(
        chol_z.T, grad_canonical.T).T
    grad_covariance_hz = np.linalg.solve(
        chol_h.T, grad_left_whitened)

    # Cholesky reverse rule: dL_h contribution = -L_h^{-T} G_A A_left^T.
    grad_chol_h = -np.linalg.solve(
        chol_h.T, grad_left_whitened @ left_whitened.T)
    chol_t_grad = chol_h.T @ grad_chol_h
    upper = np.triu(chol_t_grad)
    symmetric = 0.5 * (
        upper + upper.T - np.diag(np.diag(upper)))
    inv_chol_h = np.linalg.inv(chol_h)
    grad_lhs = inv_chol_h.T @ symmetric @ inv_chol_h
    grad_lhs = 0.5 * (grad_lhs + grad_lhs.T)

    # lhs = covariance_h + ridge * tau_h * I, tau_h = max(tr(cov_h)/dh, eps).
    grad_covariance_h = grad_lhs.copy()
    if scale_h_raw > eps:
        grad_covariance_h[np.diag_indices(dh)] += (
            ridge * float(np.trace(grad_lhs)) / dh)

    grad_h = (
        (2.0 / batch) * (hc @ grad_covariance_h)
        + (1.0 / batch) * (zc @ grad_covariance_hz.T)
    )
    return capacity, grad_h


def canonical_capacity(h, z, *, ridge=1e-3, snr=9.0, eps=1e-6,
                       normalization="paper"):
    """Scalar regularized transmission capacity ``F_tr(H, Z)``."""
    if not 0.0 < ridge < 1.0:
        raise ValueError("ridge must be in (0,1)")
    _check_positive(snr, eps)
    _check_mode("normalization", normalization)
    capacity, _ = _canonical_capacity_and_grad(
        h, z, ridge=ridge, snr=snr, eps=eps, normalization=normalization)
    return capacity


class SADLRegularizer:
    """One-sided supply regularizer on ``H`` with ``Z`` treated as detached.

    Defaults follow the paper's Table 7 configuration: ``ridge=1e-3``,
    ``snr=9.0``, ``demand_alpha=0.5``, ``eps=1e-6`` (weight ``lambda_S`` and
    the Demand Regularizer weight ``lambda_D`` live in the training loop).
    ``demand_regularizer`` must expose ``loss(z)``; :class:`tiny_jepa.sigreg.SIGReg`
    provides it.  ``"loss"`` must be deterministic for a fixed input shape so
    the cached complete-collapse reference ``D(0)`` is well defined.

    ``capacity_normalization`` and ``demand_smoothing`` select between the
    paper v2 formulas (default) and the released official code; see module
    docstring.
    """

    def __init__(
        self,
        demand_regularizer,
        *,
        ridge=1e-3,
        snr=9.0,
        demand_alpha=0.5,
        eps=1e-6,
        capacity_normalization="paper",
        demand_smoothing="paper",
    ):
        if not hasattr(demand_regularizer, "loss"):
            raise TypeError("demand_regularizer must expose a loss(z) method")
        if not 0.0 < ridge < 1.0:
            raise ValueError("ridge must be in (0, 1)")
        _check_positive(snr, eps)
        _check_mode("capacity_normalization", capacity_normalization)
        _check_mode("demand_smoothing", demand_smoothing)
        if not 0.0 <= demand_alpha <= 1.0:
            raise ValueError("demand_alpha must be in [0, 1]")
        self.demand_regularizer = demand_regularizer
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)
        self.capacity_normalization = capacity_normalization
        self.demand_smoothing = demand_smoothing
        self._collapse_references = {}

    def _collapse_reference_for(self, z):
        shape = tuple(z.shape)
        reference = self._collapse_references.get(shape)
        if reference is None:
            zeros = np.zeros(shape, dtype=np.float32)
            reference = float(self.demand_regularizer.loss(zeros))
            if not np.isfinite(reference) or reference <= self.eps:
                raise ValueError(
                    "SADL demand regularizer returned a non-positive "
                    "complete-collapse reference")
            self._collapse_references[shape] = reference
        return reference

    def _demand_capacity(self, q_reg, q_exc):
        alpha = self.demand_alpha
        if self.demand_smoothing == "paper":
            return float(math.exp(
                (1.0 - alpha) * math.log(q_reg + self.eps)
                + alpha * math.log(q_exc + self.eps)))
        # Official code: q_reg**(1-alpha) * q_exc**alpha, eps added in the log.
        return float((q_reg ** (1.0 - alpha)) * (q_exc ** alpha))

    def loss_and_grad(self, h, z):
        """Return ``(loss, grad_h, diagnostics)`` for aligned ``H`` and ``Z``.

        ``loss`` is the unweighted supply term ``S``.  ``grad_h`` (float32) is
        ``dS/dH`` with ``Z`` and ``q`` treated as constants; it is written to
        the encoder representation ``H`` only.  There is no gradient into the
        projector output ``Z``.
        """
        h64 = _as_2d("h", h)
        z64 = _as_2d("z", z)
        if h64.shape[0] != z64.shape[0]:
            raise ValueError("h and z must have the same batch size")
        z32 = z64.astype(np.float32)
        output_loss = float(self.demand_regularizer.loss(z32))
        reference = self._collapse_reference_for(z32)
        q_reg = float(np.clip(1.0 - output_loss / reference, 0.0, 1.0))
        q_exc, _, z_energy_fraction = _excitation_capacity_and_grad(
            z64, self.snr, self.eps,
            normalization=self.capacity_normalization)
        q = self._demand_capacity(q_reg, q_exc)

        k_exc, grad_exc, h_energy_fraction = _excitation_capacity_and_grad(
            h64, self.snr, self.eps,
            normalization=self.capacity_normalization)
        k_tr, grad_tr = _canonical_capacity_and_grad(
            h64, z64, self.ridge, self.snr, self.eps,
            normalization=self.capacity_normalization)
        if k_exc <= k_tr:
            k = k_exc
            grad_k = grad_exc
            active_supply = "excitation"
        else:
            k = k_tr
            grad_k = grad_tr
            active_supply = "canonical"

        log_gap = math.log(q + self.eps) - math.log(k + self.eps)
        gap = max(0.0, log_gap)
        loss = float(gap * gap)
        if gap > 0.0:
            grad_h = (-2.0 * gap / (k + self.eps)) * grad_k
        else:
            grad_h = np.zeros_like(h64)

        h_stats = effective_rank(h64)
        z_stats = effective_rank(z64)
        diagnostics = {
            "sadl_loss": loss,
            "sadl_gap": float(gap),
            "bridge_active": float(gap > 0.0),
            "q_reg": q_reg,
            "q_exc": float(q_exc),
            "q": q,
            "k_exc": float(k_exc),
            "k_tr": float(k_tr),
            "k": float(k),
            "demand_energy": output_loss,
            "collapse_reference": reference,
            "h_centered_energy_fraction": h_energy_fraction,
            "z_centered_energy_fraction": float(z_energy_fraction),
            "h_effective_rank": h_stats["effective_rank"],
            "z_effective_rank": z_stats["effective_rank"],
            "h_top_eigen_share": h_stats["top_eigen_share"],
            "z_top_eigen_share": z_stats["top_eigen_share"],
            "active_supply": active_supply,
        }
        return loss, grad_h.astype(np.float32), diagnostics

    def loss(self, h, z):
        """Return ``(loss, diagnostics)`` without exposing the gradient."""
        loss, _, diagnostics = self.loss_and_grad(h, z)
        return loss, diagnostics
