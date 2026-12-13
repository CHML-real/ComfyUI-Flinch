"""Density Guidance for ComfyUI flow models (pure torch, no ComfyUI imports).

Notation follows docs/dev/density_guidance.md:

* ``x = alpha * x0 + sigma * eps`` with ``alpha = 1 - sigma``.
* ``eps_hat = (x - alpha * x0_hat) / sigma`` and ``||sigma * score||^2 = ||eps_hat||^2``.
* Guidance rescales the score by ``eta``; for any ODE solver this equals passing
  ``x0_hat' = x0_hat - sigma * (eta - 1) * eps_hat / alpha`` to the sampler.

Reference: Karczewski, Heinonen, Garg, ICML 2025, Eq. 23-26, and the authors'
code (rafalkarczewski/diffusion-density, guidance.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import torch

Scale = Literal["image_equivalent", "paper_exact"]

#: log SNR = 1 boundary used by the paper: sigma* = 1 / (1 + e^{1/2})
SIGMA_LOGSNR_1 = 1.0 / (1.0 + math.exp(0.5))
#: latent size of the paper's image experiments (EDM2 / SD at 512px: 4 x 64 x 64)
D_REF = 4 * 64 * 64


@dataclass(frozen=True)
class GuidanceConfig:
    """Settings shared by the deterministic and stochastic samplers."""

    quantile: float = 0.5
    scale: Scale = "image_equivalent"
    strength: float = 1.0
    sigma_start: float = 0.97
    sigma_stop: float = SIGMA_LOGSNR_1
    per_frame: bool = False
    max_eta_change: float = 0.5
    d_ref: int = D_REF

    def __post_init__(self) -> None:
        if not 0.0 < self.quantile < 1.0:
            raise ValueError("quantile must be in (0, 1)")
        if self.scale not in ("image_equivalent", "paper_exact"):
            raise ValueError("scale must be 'image_equivalent' or 'paper_exact'")
        if not 0.0 <= self.sigma_stop <= self.sigma_start <= 1.0:
            raise ValueError("need 0 <= sigma_stop <= sigma_start <= 1")
        if self.max_eta_change <= 0:
            raise ValueError("max_eta_change must be > 0")

    @property
    def z(self) -> float:
        """Phi^{-1}(quantile) times strength; 0 means no guidance."""
        if self.quantile == 0.5:
            return 0.0
        return NormalDist().inv_cdf(self.quantile) * self.strength

    def active(self, sigma: float) -> bool:
        return self.sigma_stop <= sigma <= self.sigma_start


def _reduce_dims(x: torch.Tensor, per_frame: bool) -> tuple[int, ...]:
    """Axes summed over for one norm: all but batch, or all but batch and frame."""
    if per_frame:
        if x.ndim != 5:
            raise ValueError("per_frame needs a (B, C, T, H, W) latent")
        return (1, 3, 4)
    return tuple(range(1, x.ndim))


def _weights(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor | None:
    if mask is None:
        return None
    m = mask.to(device=x.device, dtype=torch.float32)
    while m.ndim < x.ndim:
        m = m.unsqueeze(1)
    return m.expand_as(x)


def quantile_offset(cfg: GuidanceConfig, dim: torch.Tensor) -> torch.Tensor:
    """``Q`` in ``eta = 1 + Q / ||eps_hat||^2`` for an effective dimension ``dim``."""
    z = cfg.z
    if cfg.scale == "paper_exact":
        return math.sqrt(2.0) * z * dim.sqrt()
    return math.sqrt(2.0) * z * dim / math.sqrt(cfg.d_ref)


@dataclass
class StepStats:
    """What guidance did at one model call (for logging and tests)."""

    sigma: float
    eta: torch.Tensor
    eps_norm2: torch.Tensor
    dim: torch.Tensor


def eps_hat(x: torch.Tensor, x0: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    s = sigma.reshape(-1, *([1] * (x.ndim - 1))).to(torch.float32)
    return (x.to(torch.float32) - (1.0 - s) * x0.to(torch.float32)) / s


def compute_eta(
    cfg: GuidanceConfig,
    eps: torch.Tensor,
    mask: torch.Tensor | None = None,
    laplacian_term: torch.Tensor | None = None,
    laplacian_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(eta, ||eps||^2, D)`` broadcastable to ``eps``.

    ``laplacian_term`` is ``nu^2 * sigma^2 * Laplacian(log p)`` per reduction group
    (stochastic guidance); it is subtracted from ``Q`` as in the reference code.
    The quantile part is clamped to ``max_eta_change``; the Laplacian part, whose
    size is about ``nu^2``, to ``laplacian_bound`` if given (guards a noisy one-probe
    estimate).
    """
    dims = _reduce_dims(eps, cfg.per_frame)
    w = _weights(eps, mask)
    sq = eps.square()
    if w is not None:
        sq = sq * w
        dim = w.sum(dim=dims, keepdim=True)
    else:
        n = 1
        for d in dims:
            n *= eps.shape[d]
        dim = torch.full_like(sq.sum(dim=dims, keepdim=True), float(n))
    norm2 = sq.sum(dim=dims, keepdim=True).clamp_min(1e-12)
    eta = 1.0 + (quantile_offset(cfg, dim) / norm2).clamp(-cfg.max_eta_change, cfg.max_eta_change)
    if laplacian_term is not None:
        corr = -laplacian_term / norm2
        if laplacian_bound is not None:
            corr = corr.clamp(-laplacian_bound, laplacian_bound)
        eta = eta + corr
    eta = torch.where(dim > 0, eta, torch.ones_like(eta))
    return eta, norm2, dim


def guided_denoised(
    x: torch.Tensor,
    x0: torch.Tensor,
    sigma: torch.Tensor,
    eta: torch.Tensor,
    eps: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x0_hat' = x0_hat - sigma * (eta - 1) * eps_hat / alpha``; exact identity at eta = 1."""
    s = sigma.reshape(-1, *([1] * (x.ndim - 1))).to(torch.float32)
    delta = s * (eta - 1.0) * eps / (1.0 - s)
    w = _weights(x, mask)
    if w is not None:
        delta = delta * w
    return x0 - delta.to(x0.dtype)


def chi_median(dim: int) -> float:
    """Median of a chi distribution with ``dim`` degrees of freedom (Wilson-Hilferty)."""
    k = float(dim)
    return math.sqrt(k * (1.0 - 2.0 / (9.0 * k)) ** 3)


def normalize_noise_norm(x: torch.Tensor) -> torch.Tensor:
    """Rescale each batch item to the chi median norm, as the reference code does."""
    dims = tuple(range(1, x.ndim))
    n = 1
    for d in dims:
        n *= x.shape[d]
    norm = x.to(torch.float32).square().sum(dim=dims, keepdim=True).sqrt().clamp_min(1e-12)
    return (x.to(torch.float32) * (chi_median(n) / norm)).to(x.dtype)


def projected_noise(z: torch.Tensor, eps: torch.Tensor, cfg: GuidanceConfig) -> torch.Tensor:
    """Remove the component of ``z`` along the score (``n = -eps / ||eps||``)."""
    dims = _reduce_dims(eps, cfg.per_frame)
    e = eps.to(torch.float32)
    zz = z.to(torch.float32)
    coef = (zz * e).sum(dim=dims, keepdim=True) / e.square().sum(dim=dims, keepdim=True).clamp_min(1e-12)
    return (zz - coef * e).to(z.dtype)


def chi_quantile(dim: int, q: float) -> float:
    """Quantile of a chi distribution with ``dim`` degrees of freedom (Wilson-Hilferty)."""
    k = float(dim)
    z = NormalDist().inv_cdf(q)
    c = 1.0 - 2.0 / (9.0 * k) + z * math.sqrt(2.0 / (9.0 * k))
    return math.sqrt(k * max(c, 0.0) ** 3)


def prior_guidance_factor(dim: int, quantile: float, scale: Scale = "image_equivalent", d_ref: int = D_REF) -> float:
    """Multiplier for the start noise in Prior Guidance (paper Section 3).

    Higher ``quantile`` means a larger noise norm, i.e. lower log p_T, which the paper
    links to more detail when score alignment holds. ``paper_exact`` moves the norm from
    the chi median to the chi ``quantile`` of dimension ``dim``; its relative effect
    shrinks like 1/sqrt(dim). ``image_equivalent`` uses the relative change of a
    ``d_ref``-dimensional latent. Exactly 1.0 at quantile 0.5.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    if quantile == 0.5:
        return 1.0
    ref = dim if scale == "paper_exact" else d_ref
    return chi_quantile(ref, quantile) / chi_median(ref)

