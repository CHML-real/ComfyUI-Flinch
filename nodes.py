"""ComfyUI nodes for Flinch density guidance."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import time
from dataclasses import asdict

from .flinch.density import D_REF, SIGMA_LOGSNR_1, GuidanceConfig, prior_guidance_factor
from .flinch.samplers import (
    NoiseConfig,
    sample_stochastic_density_guidance,
    wrap_with_density_guidance,
    wrap_with_prior_guidance,
)

_CATEGORY = "sampling/custom_sampling/flinch"
_VERSION = "0.2.0"

#: Starting points for the A/B experiment (verification.md E6); not validated on video yet.
PRESETS = {
    "off": 0.5,
    "texture+ (provisional)": 0.4,
    "texture++ (provisional)": 0.3,
    "smoother (provisional)": 0.6,
}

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


def _settings(node: str, payload: dict) -> str:
    """Stable JSON of the node settings plus a short hash to name and find runs."""
    body = {"flinch": _VERSION, "node": node, **payload}
    text = json.dumps(body, sort_keys=True, default=str)
    body["settings_id"] = hashlib.sha1(text.encode()).hexdigest()[:10]
    return json.dumps(body, sort_keys=True, default=str)


def _log_writer(settings: str):
    """Return an ``on_finish`` callback that writes a JSON run record to output/flinch_logs."""

    def write(summary: dict) -> None:
        meta = json.loads(settings)
        record = {"settings": meta, "run": summary,
                  "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        for zone in summary["zones"]:
            p = zone["predicted"]
            print(f"[Flinch] {meta['settings_id']}: predicted log-density shift "
                  f"{p['delta_logp_per_element']:+.5f} per element ({p['delta_logp_in_sd']:+.1f} sd)"
                  + (" in region" if zone["region"] else ""))
        try:
            import folder_paths

            root = folder_paths.get_output_directory()
        except Exception:  # noqa: BLE001 - outside ComfyUI
            return
        folder = os.path.join(root, "flinch_logs")
        os.makedirs(folder, exist_ok=True)
        name = time.strftime("%Y%m%d-%H%M%S") + f"_{meta['settings_id']}.json"
        with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)

    return write


def _wrap_sampler(sampler, fn):
    import comfy.samplers

    return comfy.samplers.KSAMPLER(fn, extra_options=dict(sampler.extra_options),
                                   inpaint_options=dict(sampler.inpaint_options))


_REGION_INPUTS = {
    "region": ("MASK", {"tooltip": "Guide only inside this mask (pixel space; one frame or one per "
                                   "frame). Outside follows outside_quantile."}),
    "outside_quantile": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01,
                                   "tooltip": "Guidance outside the region. 0.5 = untouched."}),
}


class FlinchDensityGuidance:
    """Wrap any SAMPLER with deterministic Density Guidance. No extra model calls."""

    CATEGORY = _CATEGORY
    RETURN_TYPES = ("SAMPLER", "STRING")
    RETURN_NAMES = ("sampler", "settings")
    FUNCTION = "build"
    DESCRIPTION = ("Controls the amount of detail by steering the sample's log-density "
                   "(Karczewski et al., ICML 2025). Works with any ODE sampler; no extra model calls. "
                   "Optional region mask: guide one area and leave the rest untouched (or smooth it).")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"sampler": ("SAMPLER",), **_guidance_inputs()},
            # optional so that 0.1.x workflows still validate
            "optional": {"save_log": ("BOOLEAN", {"default": True,
                                                  "tooltip": "Write a JSON run record to output/flinch_logs."}),
                         **_REGION_INPUTS},
        }

    def build(self, sampler, quantile, scale, strength, sigma_start, sigma_stop, per_frame, normalize_noise,
              save_log=True, region=None, outside_quantile=0.5):
        cfg = _config(quantile, scale, strength, sigma_start, sigma_stop, per_frame)
        outside = None
        if region is not None and outside_quantile != 0.5:
            outside = _config(outside_quantile, scale, strength, sigma_start, sigma_stop, per_frame)
        settings = _settings("FlinchDensityGuidance", {
            "base_sampler": getattr(sampler.sampler_function, "__name__", "custom"),
            "config": asdict(cfg), "normalize_noise": normalize_noise,
            "region": None if region is None else list(region.shape),
            "outside_quantile": outside_quantile if region is not None else None,
        })
        fn = wrap_with_density_guidance(sampler.sampler_function, cfg, normalize_noise=normalize_noise,
                                        region=region, outside=outside,
                                        on_finish=_log_writer(settings) if save_log else None)
        return (_wrap_sampler(sampler, fn), settings)


class FlinchDetail:
    """One-knob front end: pick a preset, optionally a region. Same engine as Density Guidance."""

    CATEGORY = _CATEGORY
    RETURN_TYPES = ("SAMPLER", "STRING")
    RETURN_NAMES = ("sampler", "settings")
    FUNCTION = "build"
    DESCRIPTION = ("Simple detail control for flow-matching video models. 'off' reproduces the input "
                   "sampler exactly. Presets are starting points, not yet validated on video.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sampler": ("SAMPLER",),
                "preset": (list(PRESETS), {"default": "texture+ (provisional)"}),
                "save_log": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "region": _REGION_INPUTS["region"],
                "outside": (list(PRESETS), {"default": "off",
                                            "tooltip": "Preset applied outside the region."}),
            },
        }

    def build(self, sampler, preset, save_log=True, region=None, outside="off"):
        return FlinchDensityGuidance().build(
            sampler, PRESETS[preset], "image_equivalent", 1.0, 0.97, round(SIGMA_LOGSNR_1, 4),
            False, False, save_log=save_log, region=region, outside_quantile=PRESETS[outside],
        )


class FlinchCompare:
    """Stack two frame batches side by side with labels, for same-length A/B playback."""

    CATEGORY = _CATEGORY
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "build"
    DESCRIPTION = "Frame-by-frame side-by-side (or top/bottom) view of two renders with labels."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image_a": ("IMAGE",),
            "image_b": ("IMAGE",),
            "label_a": ("STRING", {"default": "baseline"}),
            "label_b": ("STRING", {"default": "flinch"}),
            "layout": (["horizontal", "vertical"], {"default": "horizontal"}),
        }}

    def build(self, image_a, image_b, label_a, label_b, layout):
        from .flinch.compare import side_by_side

        return (side_by_side(image_a, image_b, label_a, label_b, layout),)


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
    "FlinchDetail": FlinchDetail,
    "FlinchCompare": FlinchCompare,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlinchDensityGuidance": "Flinch Density Guidance (detail control)",
    "FlinchStochasticDensitySampler": "Flinch Stochastic Density Sampler",
    "FlinchPriorGuidance": "Flinch Prior Guidance (baseline)",
    "FlinchDetail": "Flinch Detail (simple)",
    "FlinchCompare": "Flinch Compare (side by side)",
}
