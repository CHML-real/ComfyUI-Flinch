"""Density guidance on an exact Gaussian flow, where log p is known in closed form.

Data x0 ~ N(0, diag(c^2)). The exact denoiser is linear, so log-density changes
can be compared with the continuous-time prediction
``Delta log p = 0.5 * Q * (lambda_stop - lambda_start)`` (docs/dev/density_guidance.md).
"""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import pytest
import torch

from flinch import GuidanceConfig, NoiseConfig, sample_stochastic_density_guidance, wrap_with_density_guidance
from flinch import density as dn
from flinch import samplers as smp
from flinch.safety import check_flow_model, find_stateful_patches

D, B = 2048, 128
C = torch.linspace(0.3, 2.0, D)


def model(x, sigma, **kwargs):
    s = sigma.view(-1, *([1] * (x.ndim - 1)))
    a = 1 - s
    c = C.view(1, -1) if x.ndim == 2 else C.view(1, *x.shape[1:])
    return a * c**2 / (a**2 * c**2 + s**2) * x


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """Same arithmetic as comfy.k_diffusion.sampling.sample_euler (no churn)."""
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    for i in range(len(sigmas) - 1):
        den = model(x, sigmas[i] * s_in, **extra_args)
        d = (x - den) / sigmas[i]
        x = x + d * (sigmas[i + 1] - sigmas[i])
    return x


def logp(x):
    return -0.5 * (x.reshape(x.shape[0], -1) / C.reshape(1, -1)).square().sum(1)


def lam(s):
    return 2 * math.log((1 - s) / s)


@pytest.fixture(scope="module")
def z():
    return torch.randn(B, D, generator=torch.Generator().manual_seed(0))


SIG = torch.linspace(1, 0, 401)


def test_quantile_half_is_bit_identical(z):
    base = euler(model, z.clone(), SIG)
    out = wrap_with_density_guidance(euler, GuidanceConfig(quantile=0.5))(model, z.clone(), SIG)
    assert torch.equal(base, out)


@pytest.mark.parametrize("q", [0.45, 0.4, 0.3, 0.6])
def test_log_density_shift_matches_ode_prediction(z, q):
    cfg = GuidanceConfig(quantile=q, scale="paper_exact")
    base = euler(model, z.clone(), SIG)
    out = wrap_with_density_guidance(euler, cfg)(model, z.clone(), SIG)
    measured = (logp(out) - logp(base)).mean().item()
    predicted = 0.5 * math.sqrt(2 * D) * NormalDist().inv_cdf(q) * (lam(cfg.sigma_stop) - lam(cfg.sigma_start))
    assert measured == pytest.approx(predicted, rel=0.03)


def test_log_density_is_monotone_in_quantile(z):
    means = []
    for q in (0.3, 0.4, 0.5, 0.6, 0.7):
        out = wrap_with_density_guidance(euler, GuidanceConfig(quantile=q, scale="paper_exact"))(model, z.clone(), SIG)
        means.append(logp(out).mean().item())
    assert all(a < b for a, b in itertools.pairwise(means))


def test_image_equivalent_strength_does_not_shrink_with_dimension():
    cfg = GuidanceConfig(quantile=0.3)
    expected = NormalDist().inv_cdf(0.3) * math.sqrt(2 / dn.D_REF)
    for dim in (4096, 4_000_000):
        eps = torch.randn(1, dim, generator=torch.Generator().manual_seed(1))
        eta, _, _ = dn.compute_eta(cfg, eps)
        assert float(eta - 1) == pytest.approx(expected, rel=0.05)  # ||eps||^2 fluctuates by ~sqrt(2D)


def test_masked_region_is_untouched(z):
    mask = torch.zeros(1, D)
    mask[:, : D // 2] = 1
    base = euler(model, z.clone(), SIG, {"denoise_mask": mask})
    out = wrap_with_density_guidance(euler, GuidanceConfig(quantile=0.3))(
        model, z.clone(), SIG, extra_args={"denoise_mask": mask}
    )
    assert torch.equal(base[:, D // 2 :], out[:, D // 2 :])
    assert not torch.equal(base[:, : D // 2], out[:, : D // 2])


def test_per_frame_eta_has_one_value_per_frame():
    eps = torch.randn(2, 4, 3, 8, 8)
    eps[:, :, 1] *= 3.0
    eta, _, _ = dn.compute_eta(GuidanceConfig(quantile=0.3, per_frame=True), eps)
    assert eta.shape == (2, 1, 3, 1, 1)
    assert not torch.allclose(eta[:, :, 0], eta[:, :, 1])


def test_stochastic_noise_keeps_log_density(z):
    """Projected noise + flowdiv Laplacian correction: samples change, density does not."""
    base = euler(model, z.clone(), SIG)
    cfg = GuidanceConfig(quantile=0.5, scale="paper_exact")
    out = sample_stochastic_density_guidance(model, z.clone(), SIG, {"seed": 1}, cfg=cfg,
                                             noise=NoiseConfig(strength=0.3))
    dlogp = (logp(out) - logp(base)).mean().item()
    sd_logp = math.sqrt(D / 2)
    assert abs(dlogp) < 0.1 * sd_logp
    rel_change = ((out - base).norm(dim=1) / base.norm(dim=1)).mean().item()
    assert rel_change > 0.1


def test_stochastic_guidance_reaches_target(z):
    base = euler(model, z.clone(), SIG)
    cfg = GuidanceConfig(quantile=0.4, scale="paper_exact")
    out = sample_stochastic_density_guidance(model, z.clone(), SIG, {"seed": 1}, cfg=cfg,
                                             noise=NoiseConfig(strength=0.3))
    predicted = 0.5 * math.sqrt(2 * D) * NormalDist().inv_cdf(0.4) * (lam(cfg.sigma_stop) - lam(cfg.sigma_start))
    assert (logp(out) - logp(base)).mean().item() == pytest.approx(predicted, rel=0.05)


def test_without_laplacian_correction_noise_drifts_density(z, monkeypatch):
    """Documents why flowdiv is needed: drop the correction and log p falls by many sd."""
    orig = dn.compute_eta
    monkeypatch.setattr(smp, "compute_eta", lambda c, e, m, lap, laplacian_bound=None: orig(c, e, m, None))
    base = euler(model, z.clone(), SIG)
    out = sample_stochastic_density_guidance(model, z.clone(), SIG, {"seed": 1},
                                             cfg=GuidanceConfig(quantile=0.5), noise=NoiseConfig(strength=0.3))
    assert (logp(out) - logp(base)).mean().item() < -5 * math.sqrt(D / 2)


def test_stateful_patches_are_detected_and_refused(z):
    def make_apg(momentum):
        running_avg = 0

        def pre_cfg_function(args):
            nonlocal running_avg
            running_avg = momentum * running_avg
            return args

        pre_cfg_function.__module__ = "comfy_extras.nodes_apg"
        return pre_cfg_function

    assert find_stateful_patches({}) == []
    assert find_stateful_patches({"sampler_pre_cfg_function": [make_apg(0.0)]}) == []
    assert "APG with momentum" in find_stateful_patches({"sampler_pre_cfg_function": [make_apg(0.5)]})
    assert any("EasyCache" in f for f in find_stateful_patches({"transformer_options": {"easycache": object()}}))
    assert any("MagCache" in f for f in find_stateful_patches({"transformer_options": {"enable_magcache": True}}))
    assert any("model_function_wrapper" in f for f in find_stateful_patches({"model_function_wrapper": print}))
    with pytest.raises(RuntimeError, match="EasyCache"):
        sample_stochastic_density_guidance(
            model, z.clone(), SIG, {"model_options": {"transformer_options": {"easycache": 1}}},
            cfg=GuidanceConfig(quantile=0.4), noise=NoiseConfig(strength=0.3),
        )


def test_non_flow_models_are_refused():
    class EPS:
        pass

    class Inner:
        model_sampling = EPS()

    class Outer:
        inner_model = Inner()

    with pytest.raises(RuntimeError, match="flow-matching"):
        check_flow_model(Outer())


def test_stochastic_sampler_survives_a_model_that_reuses_its_output_buffer(z):
    buf = torch.empty_like(z)

    def reusing(x, sigma, **kwargs):
        return buf.copy_(model(x, sigma, **kwargs))

    cfg = GuidanceConfig(quantile=0.4)
    noise = NoiseConfig(strength=0.3)
    fresh = sample_stochastic_density_guidance(model, z.clone(), SIG, {"seed": 1}, cfg=cfg, noise=noise)
    shared = sample_stochastic_density_guidance(reusing, z.clone(), SIG, {"seed": 1}, cfg=cfg, noise=noise)
    torch.testing.assert_close(shared, fresh)


def test_prior_guidance_is_neutral_at_half_and_scales_the_noise(z):
    from flinch import wrap_with_prior_guidance

    base = euler(model, z.clone(), SIG)
    assert dn.prior_guidance_factor(D, 0.5) == 1.0
    assert torch.equal(wrap_with_prior_guidance(euler, 1.0)(model, z.clone(), SIG), base)
    f_hi = dn.prior_guidance_factor(D, 0.7)
    assert f_hi > 1.0 > dn.prior_guidance_factor(D, 0.3)
    hi = wrap_with_prior_guidance(euler, f_hi)(model, z.clone(), SIG)
    assert logp(hi).mean() < logp(base).mean()  # larger start norm -> lower log-density
    with pytest.raises(RuntimeError, match="sigma 1"):
        wrap_with_prior_guidance(euler, f_hi)(model, z.clone(), SIG[100:])


def test_chi_quantile_matches_reference_values():
    # scipy.stats.chi.ppf(q, 16384) for q = 0.1, 0.5, 0.9: 127.0923, 127.9974, 128.9047
    assert dn.chi_quantile(16384, 0.5) == pytest.approx(127.9974, abs=0.005)
    assert dn.chi_quantile(16384, 0.1) == pytest.approx(127.0923, abs=0.005)
    assert dn.chi_quantile(16384, 0.9) == pytest.approx(128.9047, abs=0.005)
