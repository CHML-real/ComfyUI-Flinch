"""Sampler functions with the ComfyUI KSAMPLER signature (no ComfyUI imports).

* :func:`wrap_with_density_guidance` turns any sampler function into a guided one
  by rescaling the score inside every model call (no extra model calls).
* :func:`sample_stochastic_density_guidance` is a sigma-time Euler-Maruyama sampler
  with projected noise and the Laplacian correction (flowdiv estimates Tr J).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from .density import (
    GuidanceConfig,
    StepStats,
    _reduce_dims,
    _weights,
    compute_eta,
    eps_hat,
    guided_denoised,
    normalize_noise_norm,
    projected_noise,
)
from .safety import check_flow_model, find_stateful_patches

SamplerFn = Callable[..., torch.Tensor]


@dataclass
class GuidanceLog:
    """Per-call record; kept small (scalars only)."""

    steps: list[dict[str, Any]] = field(default_factory=list)

    def add(self, st: StepStats, extra_calls: int = 0) -> None:
        self.steps.append(
            {
                "sigma": st.sigma,
                "eta_min": float(st.eta.min()),
                "eta_max": float(st.eta.max()),
                "eps_norm2_per_dim": float((st.eps_norm2 / st.dim.clamp_min(1)).mean()),
                "extra_calls": extra_calls,
            }
        )


def effective_mask(model: Any, sigma: torch.Tensor, extra_args: dict) -> torch.Tensor | None:
    """The denoise mask the inpaint wrapper actually uses at ``sigma``.

    Mirrors ``comfy.samplers.KSamplerX0Inpaint``: if ``denoise_mask_function`` is set
    (e.g. Differential Diffusion), the mask is recomputed for each sigma.
    """
    mask = extra_args.get("denoise_mask")
    if mask is None:
        return None
    fn = (extra_args.get("model_options") or {}).get("denoise_mask_function")
    if fn is None:
        return mask
    return fn(sigma, mask, extra_options={"model": getattr(model, "inner_model", None),
                                         "sigmas": getattr(model, "sigmas", None)})


class GuidedModel:
    """Proxy for the sampler's model that returns guided denoised predictions.

    Attribute access is delegated so samplers that inspect
    ``model.inner_model.inner_model.model_sampling`` keep working.
    """

    def __init__(self, inner: Any, cfg: GuidanceConfig, log: GuidanceLog | None = None):
        self._inner = inner
        self._cfg = cfg
        self._log = log

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        x0 = self._inner(x, sigma, **kwargs)
        s = float(sigma.reshape(-1)[0])
        if self._cfg.z == 0.0 or not self._cfg.active(s) or s <= 0.0 or s >= 1.0:
            return x0
        mask = effective_mask(self._inner, sigma, kwargs)
        eps = eps_hat(x, x0, sigma)
        eta, norm2, dim = compute_eta(self._cfg, eps, mask)
        if self._log is not None:
            self._log.add(StepStats(s, eta, norm2, dim))
        return guided_denoised(x, x0, sigma, eta, eps, mask)


def wrap_with_density_guidance(
    base: SamplerFn,
    cfg: GuidanceConfig,
    normalize_noise: bool = False,
    log: GuidanceLog | None = None,
) -> SamplerFn:
    """Return a sampler function that runs ``base`` on a :class:`GuidedModel`."""

    def guided(model, x, sigmas, extra_args=None, callback=None, disable=None, **kwargs):
        check_flow_model(model)
        if normalize_noise and len(sigmas) > 1 and float(sigmas[0]) >= 0.999:
            x = normalize_noise_norm(x)
        return base(GuidedModel(model, cfg, log), x, sigmas, extra_args=extra_args,
                    callback=callback, disable=disable, **kwargs)

    return guided


@dataclass(frozen=True)
class NoiseConfig:
    """Noise window and Laplacian estimation for stochastic guidance."""

    strength: float = 0.3
    sigma_hi: float = 0.9
    sigma_lo: float = 0.4
    num_probes: int = 1
    fd_eta: float = 1e-2
    probe_seed: int = 0

    def __post_init__(self) -> None:
        if self.strength < 0:
            raise ValueError("noise strength must be >= 0")
        if not 0.0 < self.sigma_lo <= self.sigma_hi < 1.0:
            raise ValueError("need 0 < sigma_lo <= sigma_hi < 1")
        if self.num_probes < 1:
            raise ValueError("num_probes must be >= 1")

    def active(self, sigma: float, sigma_next: float) -> bool:
        return self.strength > 0 and sigma_next > 0 and self.sigma_lo <= sigma <= self.sigma_hi


def _noise_generator(x: torch.Tensor, seed: int | None) -> torch.Generator:
    g = torch.Generator(device=x.device)
    g.manual_seed(0 if seed is None else int(seed) + 7919)
    return g


@torch.no_grad()
def sample_stochastic_density_guidance(
    model,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    extra_args: dict | None = None,
    callback=None,
    disable=None,
    *,
    cfg: GuidanceConfig,
    noise: NoiseConfig,
    normalize_noise: bool = False,
    log: GuidanceLog | None = None,
    estimate_fn: Callable[..., Any] | None = None,
) -> torch.Tensor:
    """Euler-Maruyama in sigma time with Density Guidance (paper Eq. 25-26).

    Outside the noise window this is the deterministic DG Euler sampler.
    ``estimate_fn`` defaults to :func:`flowdiv.estimate`; tests may inject one.
    """
    extra_args = {} if extra_args is None else extra_args
    check_flow_model(model)
    if noise.strength > 0:
        found = find_stateful_patches(extra_args.get("model_options", {}))
        if found:
            raise RuntimeError(
                "Flinch stochastic density guidance makes extra model calls and cannot run "
                "with stateful patches: " + ", ".join(found)
                + ". Remove them or use the deterministic Flinch Density Guidance node."
            )
    if estimate_fn is None:
        from flowdiv import estimate as estimate_fn

    if normalize_noise and len(sigmas) > 1 and float(sigmas[0]) >= 0.999:
        x = normalize_noise_norm(x)

    s_in = x.new_ones([x.shape[0]])
    gen = _noise_generator(x, extra_args.get("seed"))
    n_steps = len(sigmas) - 1

    for i in range(n_steps):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]
        sf, snf = float(sigma), float(sigma_next)
        den = model(x, sigma * s_in, **extra_args)
        mask = effective_mask(model, sigma * s_in, extra_args)
        if noise.active(sf, snf):
            # probe calls below may reuse the model's output buffer
            den = den.clone()

        guide = cfg.z != 0.0 and cfg.active(sf) and 0.0 < sf < 1.0
        use_noise = noise.active(sf, snf)
        den_g = den
        eps = None
        extra_calls = 0
        if guide or use_noise:
            eps = eps_hat(x, den, sigma * s_in)
            lap_term = None
            if use_noise:
                f = lambda y, s: model(y, s, **extra_args)
                est = estimate_fn(
                    f, x, sigma * s_in, num_probes=noise.num_probes, quantities=("diag",),
                    eta=noise.fd_eta, seed=noise.probe_seed + i, pool=1, fx=den,
                )
                extra_calls = noise.num_probes
                dims = _reduce_dims(x, cfg.per_frame)
                w = _weights(x, mask)
                diag = est.diag if w is None else est.diag * w
                tr = diag.sum(dim=dims, keepdim=True)
                dim = (torch.full_like(tr, float(math.prod(x.shape[d] for d in dims)))
                       if w is None else w.sum(dim=dims, keepdim=True))
                # nu^2 * sigma^2 * Laplacian(log p) = nu^2 * (alpha * Tr J - D)
                lap_term = noise.strength ** 2 * ((1.0 - sf) * tr - dim)
            step_cfg = cfg if guide else _no_quantile(cfg)
            eta, norm2, dim_eff = compute_eta(
                step_cfg, eps, mask, lap_term,
                laplacian_bound=None if lap_term is None else 3.0 * noise.strength ** 2,
            )
            if log is not None:
                log.add(StepStats(sf, eta, norm2, dim_eff), extra_calls)
            den_g = guided_denoised(x, den, sigma * s_in, eta, eps, mask)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": den_g})

        if snf == 0.0:
            x = den_g
            continue
        d = (x - den_g) / sigma
        x = x + d * (sigma_next - sigma)
        if use_noise:
            z = torch.randn(x.shape, generator=gen, device=x.device, dtype=torch.float32)
            pz = projected_noise(z, eps, cfg)
            w = _weights(x, mask)
            if w is not None:
                pz = pz * w
            amp = noise.strength * math.sqrt(2.0 * sf * abs(snf - sf) / (1.0 - sf))
            x = x + (amp * pz).to(x.dtype)
    return x


def _no_quantile(cfg: GuidanceConfig) -> GuidanceConfig:
    """Same config with the quantile term switched off (Laplacian correction only)."""
    from dataclasses import replace

    return replace(cfg, quantile=0.5)


def wrap_with_prior_guidance(base: SamplerFn, factor: float) -> SamplerFn:
    """Scale the start noise by ``factor`` before running ``base`` (pure-noise starts only)."""

    def guided(model, x, sigmas, extra_args=None, callback=None, disable=None, **kwargs):
        check_flow_model(model)
        if factor != 1.0:
            if len(sigmas) < 2 or float(sigmas[0]) < 0.999:
                raise RuntimeError(
                    "Flinch Prior Guidance needs a full denoise from sigma 1 (text-to-video); "
                    f"got a start sigma of {float(sigmas[0]):.4f}."
                )
            x = x * factor
        return base(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable, **kwargs)

    return guided

