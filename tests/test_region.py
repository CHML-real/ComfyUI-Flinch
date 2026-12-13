"""Regional density guidance on an exact Gaussian video-shaped flow."""

from __future__ import annotations

import math

import pytest
import torch

from flinch import GuidanceConfig, wrap_with_density_guidance
from flinch.region import region_weights
from flinch.samplers import Zone, predicted_shift

SHAPE = (16, 4, 5, 8, 8)  # B, C, T, h, w
C = torch.linspace(0.3, 2.0, math.prod(SHAPE[1:])).reshape(1, *SHAPE[1:])
SIG = torch.linspace(1, 0, 401)


def model(x, sigma, **kwargs):
    s = sigma.view(-1, 1, 1, 1, 1)
    a = 1 - s
    return a * C**2 / (a**2 * C**2 + s**2) * x


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        den = model(x, sigmas[i] * s_in, **extra_args)
        x = x + (x - den) / sigmas[i] * (sigmas[i + 1] - sigmas[i])
    return x


def logp(x, w):
    """Exact log-density contribution of the elements selected by 0/1 weights ``w``."""
    return -0.5 * ((x / C).square() * w).flatten(1).sum(1)


@pytest.fixture(scope="module")
def z():
    return torch.randn(SHAPE, generator=torch.Generator().manual_seed(0))


def _left_half_mask():
    m = torch.zeros(17, 64, 64)  # 17 pixel frames -> 5 latent frames (r = 4)
    m[:, :, :32] = 1.0
    return m


def test_region_weights_follow_causal_vae_frame_grouping():
    m = torch.zeros(17, 64, 64)
    m[13:17] = 1.0  # the last four pixel frames belong to latent frame 4
    w = region_weights(m, SHAPE)
    assert w.shape == (1, 1, 5, 8, 8)
    assert torch.allclose(w[0, 0, 4], torch.ones(8, 8))
    assert float(w[0, 0, :4].abs().max()) == 0.0
    assert region_weights(torch.ones(64, 64), SHAPE).shape == (1, 1, 5, 8, 8)


def test_outside_region_is_bit_identical_and_inside_moves_as_predicted(z):
    region = _left_half_mask()
    w = region_weights(region, SHAPE).expand(SHAPE)
    cfg = GuidanceConfig(quantile=0.3, scale="paper_exact")
    base = euler(model, z.clone(), SIG)
    out = wrap_with_density_guidance(euler, cfg, region=region)(model, z.clone(), SIG)
    assert torch.equal(out[..., 4:], base[..., 4:])
    measured = (logp(out, w) - logp(base, w)).mean().item()
    pred = predicted_shift(Zone(cfg, region_weights(region, SHAPE)), SHAPE, SIG)["delta_logp"]
    assert measured == pytest.approx(pred, rel=0.03)


def test_outside_region_can_be_guided_the_other_way(z):
    region = _left_half_mask()
    w = region_weights(region, SHAPE).expand(SHAPE)
    base = euler(model, z.clone(), SIG)
    out = wrap_with_density_guidance(
        euler, GuidanceConfig(quantile=0.3, scale="paper_exact"), region=region,
        outside=GuidanceConfig(quantile=0.7, scale="paper_exact"),
    )(model, z.clone(), SIG)
    assert (logp(out, w) - logp(base, w)).mean() < 0  # more detail inside
    assert (logp(out, 1 - w) - logp(base, 1 - w)).mean() > 0  # smoother outside


def test_run_summary_reports_size_independent_strength(z):
    summaries = []
    cfg = GuidanceConfig(quantile=0.4)  # image_equivalent
    for shape in ((2, 4, 5, 8, 8), (2, 4, 9, 16, 16)):
        x = torch.randn(shape)
        c = torch.ones(1, *shape[1:])

        def m(x, sigma, c=c, **kw):
            s = sigma.view(-1, 1, 1, 1, 1)
            return (1 - s) * c / ((1 - s) ** 2 * c + s**2) * x

        wrap_with_density_guidance(euler, cfg, on_finish=summaries.append)(m, x, SIG[::20])
    per_el = [s["zones"][0]["predicted"]["delta_logp_per_element"] for s in summaries]
    assert per_el[0] == pytest.approx(per_el[1], rel=1e-6)
    assert per_el[0] < 0
    assert summaries[0]["steps"] and summaries[0]["latent_shape"] == [2, 4, 5, 8, 8]
