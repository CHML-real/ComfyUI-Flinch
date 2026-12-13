"""Flinch core: density guidance math and sampler functions (no ComfyUI imports)."""

from .density import D_REF, SIGMA_LOGSNR_1, GuidanceConfig
from .samplers import (
    GuidanceLog,
    NoiseConfig,
    sample_stochastic_density_guidance,
    wrap_with_density_guidance,
    wrap_with_prior_guidance,
)

__all__ = [
    "D_REF",
    "SIGMA_LOGSNR_1",
    "GuidanceConfig",
    "GuidanceLog",
    "NoiseConfig",
    "sample_stochastic_density_guidance",
    "wrap_with_density_guidance",
    "wrap_with_prior_guidance",
]

__version__ = "0.1.1"
