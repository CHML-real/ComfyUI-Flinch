"""Sampler functions with the ComfyUI KSAMPLER signature (no ComfyUI imports).

* :func:`wrap_with_density_guidance` turns any sampler function into a guided one
  by rescaling the score inside every model call (no extra model calls).
* :func:`sample_stochastic_density_guidance` is a sigma-time Euler-Maruyama sampler
  with projected noise and the Laplacian correction (flowdiv estimates Tr J).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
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
    quantile_offset,
)
from .region import region_weights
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


@dataclass
class Zone:
    """One guidance region: a config and optional latent weights (None = everywhere)."""

    cfg: GuidanceConfig
    weights: torch.Tensor | None = None


def _combine(a: torch.Tensor | None, b: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor | None:
    if a is None:
        return b
    if b is None:
        return a
    return a.to(like.device) * b.to(like.device)


class GuidedModel:
    """Proxy for the sampler's model that returns guided denoised predictions.

    Attribute access is delegated so samplers that inspect
    ``model.inner_model.inner_model.model_sampling`` keep working.
    With several zones, each gets its own eta over its own weighted norm and dimension,
    so the log-density of every region moves by its own target.
    """

    def __init__(self, inner: Any, zones: list[Zone] | GuidanceConfig, log: GuidanceLog | None = None):
        self._inner = inner
        self._zones = [Zone(zones)] if isinstance(zones, GuidanceConfig) else list(zones)
        self._log = log

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        x0 = self._inner(x, sigma, **kwargs)
        s = float(sigma.reshape(-1)[0])
        live = [z for z in self._zones if z.cfg.z != 0.0 and z.cfg.active(s)]
        if not live or s <= 0.0 or s >= 1.0:
            return x0
        dmask = effective_mask(self._inner, sigma, kwargs)
        eps = eps_hat(x, x0, sigma)
        out = x0
        for zone in live:
            w = _combine(zone.weights, dmask, x)
            eta, norm2, dim = compute_eta(zone.cfg, eps, w)
            if self._log is not None:
                self._log.add(StepStats(s, eta, norm2, dim))
            if w is None and len(live) == 1:
                return guided_denoised(x, x0, sigma, eta, eps, None)
            out = out - (x0 - guided_denoised(x, x0, sigma, eta, eps, w))
        return out


def wrap_with_density_guidance(
    base: SamplerFn,
    cfg: GuidanceConfig | list[Zone],
    normalize_noise: bool = False,
    log: GuidanceLog | None = None,
    region: torch.Tensor | None = None,
    outside: GuidanceConfig | None = None,
    on_finish: Callable[[dict[str, Any]], None] | None = None,
) -> SamplerFn:
    """Return a sampler function that runs ``base`` on a :class:`GuidedModel`.

    ``region`` is a pixel-space MASK; ``cfg`` applies inside it and ``outside``
    (default: no guidance) outside it. ``on_finish`` receives a run summary.
    """

    def guided(model, x, sigmas, extra_args=None, callback=None, disable=None, **kwargs):
        check_flow_model(model)
        if normalize_noise and len(sigmas) > 1 and float(sigmas[0]) >= 0.999:
            x = normalize_noise_norm(x)
        if isinstance(cfg, list):
            zones = cfg
        elif region is None:
            zones = [Zone(cfg)]
        else:
            w = region_weights(region, tuple(x.shape)).to(x.device)
            zones = [Zone(cfg, w)]
            if outside is not None:
                zones.append(Zone(outside, 1.0 - w))
        run_log = log if log is not None else (GuidanceLog() if on_finish else None)
        out = base(GuidedModel(model, zones, run_log), x, sigmas, extra_args=extra_args,
                   callback=callback, disable=disable, **kwargs)
        if on_finish is not None:
            on_finish(run_summary(zones, tuple(x.shape), sigmas, run_log))
        return out

    return guided


def _lam(s: float) -> float:
    return 2.0 * math.log((1.0 - s) / s)


def predicted_shift(zone: Zone, x_shape: tuple[int, ...], sigmas: torch.Tensor) -> dict[str, float]:
    """Continuous-time log-density change of one zone: 0.5 * Q * (lambda_stop - lambda_start).

    Exact for the guided ODE (verified on an analytic Gaussian flow); the realised value
    differs by discretization error. Per-element value is comparable across latent sizes.
    """
    cfg = zone.cfg
    s_hi = min(cfg.sigma_start, float(sigmas[0]), 1.0 - 1e-6)
    pos = [float(v) for v in sigmas if float(v) > 0]
    s_lo = max(cfg.sigma_stop, min(pos) if pos else cfg.sigma_stop, 1e-6)
    if cfg.z == 0.0 or s_lo >= s_hi:
        return {"delta_logp": 0.0, "delta_logp_per_element": 0.0, "delta_logp_in_sd": 0.0, "dim": 0.0}
    n = math.prod(x_shape[1:])
    if zone.weights is not None:
        frac = float(zone.weights.float().mean())
        n = n * frac
    dim = torch.tensor([max(n, 1.0)])
    q = float(quantile_offset(cfg, dim))
    delta = 0.5 * q * (_lam(s_lo) - _lam(s_hi))
    return {
        "delta_logp": delta,
        "delta_logp_per_element": delta / float(dim),
        "delta_logp_in_sd": delta / math.sqrt(float(dim) / 2.0),
        "dim": float(dim),
    }


def run_summary(zones: list[Zone], x_shape: tuple[int, ...], sigmas: torch.Tensor,
                log: GuidanceLog | None) -> dict[str, Any]:
    return {
        "latent_shape": list(x_shape),
        "sigmas": [round(float(v), 6) for v in sigmas],
        "zones": [
            {"config": asdict(z.cfg), "region": z.weights is not None,
             "region_fraction": None if z.weights is None else float(z.weights.float().mean()),
             "predicted": predicted_shift(z, x_shape, sigmas)}
            for z in zones
        ],
        "steps": [] if log is None else log.steps,
    }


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

