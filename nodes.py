"""ComfyUI nodes for Flinch density guidance."""

from __future__ import annotations

import functools

from .flinch.density import D_REF, SIGMA_LOGSNR_1, GuidanceConfig, prior_guidance_factor
from .flinch.samplers import (
    NoiseConfig,
    sample_stochastic_density_guidance,
    wrap_with_density_guidance,
    wrap_with_prior_guidance,
)

_CATEGORY = "sampling/custom_sampling/flinch"

_DETAIL_TIP = (
    "Below 0.5 = lower log-density = more detail. Above 0.5 = smoother. "
    "0.5 = off (identical to the input sampler)."
)


def _guidance_inputs() -> dict:
    return {
        "quantile": ("FLOAT", {"default": 0.4, "min": 0.01, "max": 0.99, "step": 0.01, "tooltip": _DETAIL_TIP}),
        "scale": (["image_equivalent", "paper_exact"], {
            "default": "image_equivalent",
            "tooltip": "image_equivalent keeps the per-element strength of the paper's 512px image "
                       "experiments regardless of video size. paper_exact uses the paper's formula, "
                       "which becomes very weak for large video latents.",
        }),
        "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05,
                               "tooltip": "Multiplies Phi^-1(quantile)."}),
        "sigma_start": ("FLOAT", {"default": 0.97, "min": 0.0, "max": 0.999, "step": 0.005,
                                  "tooltip": "Guidance is applied for sigma_stop <= sigma <= sigma_start."}),
        "sigma_stop": ("FLOAT", {"default": round(SIGMA_LOGSNR_1, 4), "min": 0.0, "max": 1.0, "step": 0.005,
                                 "tooltip": "Paper default: log SNR = 1 (sigma ~ 0.3775)."}),
        "per_frame": ("BOOLEAN", {"default": False,
                                  "tooltip": "Separate guidance strength per latent frame (video only)."}),
        "normalize_noise": ("BOOLEAN", {"default": False,
                                        "tooltip": "Rescale the start noise to the median norm, as the "
                                                   "reference code does. Changes results even at 0.5."}),
    }


def _config(quantile, scale, strength, sigma_start, sigma_stop, per_frame) -> GuidanceConfig:
    return GuidanceConfig(quantile=quantile, scale=scale, strength=strength,
                          sigma_start=sigma_start, sigma_stop=min(sigma_stop, sigma_start),
                          per_frame=per_frame, d_ref=D_REF)


class FlinchDensityGuidance:
    """Wrap any SAMPLER with deterministic Density Guidance. No extra model calls."""

    CATEGORY = _CATEGORY
    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "build"
    DESCRIPTION = ("Controls the amount of detail by steering the sample's log-density "
                   "(Karczewski et al., ICML 2025). Works with any ODE sampler; no extra cost.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"sampler": ("SAMPLER",), **_guidance_inputs()}}

    def build(self, sampler, quantile, scale, strength, sigma_start, sigma_stop, per_frame, normalize_noise):
        import comfy.samplers

        cfg = _config(quantile, scale, strength, sigma_start, sigma_stop, per_frame)
        fn = wrap_with_density_guidance(sampler.sampler_function, cfg, normalize_noise=normalize_noise)
        return (comfy.samplers.KSAMPLER(fn, extra_options=dict(sampler.extra_options),
                                        inpaint_options=dict(sampler.inpaint_options)),)


class FlinchStochasticDensitySampler:
    """Euler-Maruyama sampler with Density Guidance and projected noise.

    Uses flowdiv to estimate Tr J (one extra model call per probe, inside the noise window only).
    """

    CATEGORY = _CATEGORY
    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "build"
    DESCRIPTION = ("Density-controlled SDE sampler: injects noise orthogonal to the score inside a "
                   "sigma window while keeping the log-density target. Extra cost: num_probes model "
                   "calls per step inside the window.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            **_guidance_inputs(),
            "noise_strength": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05,
                                         "tooltip": "Relative to the reverse-SDE diffusion g. 0 = ODE."}),
            "noise_sigma_hi": ("FLOAT", {"default": 0.9, "min": 0.01, "max": 0.999, "step": 0.01}),
            "noise_sigma_lo": ("FLOAT", {"default": 0.4, "min": 0.01, "max": 0.999, "step": 0.01}),
            "num_probes": ("INT", {"default": 1, "min": 1, "max": 16,
                                   "tooltip": "Hutchinson probes for the Laplacian (paper: 1)."}),
            "fd_eta": ("FLOAT", {"default": 0.01, "min": 0.001, "max": 0.2, "step": 0.001,
                                 "tooltip": "Finite-difference step relative to rms(x)."}),
        }}

    def build(self, quantile, scale, strength, sigma_start, sigma_stop, per_frame, normalize_noise,
              noise_strength, noise_sigma_hi, noise_sigma_lo, num_probes, fd_eta):
        import comfy.samplers

        cfg = _config(quantile, scale, strength, sigma_start, sigma_stop, per_frame)
        noise = NoiseConfig(strength=noise_strength, sigma_hi=max(noise_sigma_hi, noise_sigma_lo),
                            sigma_lo=min(noise_sigma_hi, noise_sigma_lo), num_probes=num_probes,
                            fd_eta=fd_eta)
        fn = functools.partial(sample_stochastic_density_guidance, cfg=cfg, noise=noise,
                               normalize_noise=normalize_noise)
        return (comfy.samplers.KSAMPLER(fn),)


class FlinchPriorGuidance:
    """Baseline for experiments: scale the start noise norm (Prior Guidance, paper Section 3).

    Zero extra cost. Used as the cost-free control against density guidance.
    """

    CATEGORY = _CATEGORY
    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "build"
    DESCRIPTION = ("Scales the start noise by a chi-quantile factor. Above 0.5 = larger noise norm "
                   "(the paper links this to more detail); 0.5 = off. Text-to-video (sigma 1 start) only.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER",),
            "norm_quantile": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01,
                                        "tooltip": "Note the direction: here ABOVE 0.5 means more detail, "
                                                   "unlike the density guidance quantile."}),
            "scale": (["image_equivalent", "paper_exact"], {"default": "image_equivalent"}),
        }}

    def build(self, sampler, norm_quantile, scale):
        import comfy.samplers

        if scale == "paper_exact":
            def fn(model, x, sigmas, extra_args=None, callback=None, disable=None, **kw):
                factor = prior_guidance_factor(x[0].numel(), norm_quantile, "paper_exact")
                inner = wrap_with_prior_guidance(sampler.sampler_function, factor)
                return inner(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable, **kw)
        else:
            fn = wrap_with_prior_guidance(sampler.sampler_function,
                                          prior_guidance_factor(D_REF, norm_quantile, "image_equivalent"))
        return (comfy.samplers.KSAMPLER(fn, extra_options=dict(sampler.extra_options),
                                        inpaint_options=dict(sampler.inpaint_options)),)


NODE_CLASS_MAPPINGS = {
    "FlinchDensityGuidance": FlinchDensityGuidance,
    "FlinchStochasticDensitySampler": FlinchStochasticDensitySampler,
    "FlinchPriorGuidance": FlinchPriorGuidance,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlinchDensityGuidance": "Flinch Density Guidance (detail control)",
    "FlinchStochasticDensitySampler": "Flinch Stochastic Density Sampler",
    "FlinchPriorGuidance": "Flinch Prior Guidance (baseline)",
}
