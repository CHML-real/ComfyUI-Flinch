"""Runs the nodes through real ComfyUI sampler code with a toy flow model.

Skipped unless ComfyUI is importable: set COMFYUI_PATH to a ComfyUI checkout.
Covers KSAMPLER.sample, KSamplerX0Inpaint, CONST noise scaling, the built-in
euler / dpmpp_2m samplers and Differential Diffusion's per-sigma mask.
"""

from __future__ import annotations

import importlib
import os
import sys

import pytest
import torch

COMFY = os.environ.get("COMFYUI_PATH")
if not COMFY or not os.path.isdir(COMFY):
    pytest.skip("COMFYUI_PATH not set", allow_module_level=True)

sys.path.insert(0, COMFY)
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import comfy.model_sampling  # noqa: E402
import comfy.samplers  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(REPO))
flinch_nodes = importlib.import_module(os.path.basename(REPO) + ".nodes")

SHAPE = (1, 4, 3, 16, 16)
C = torch.linspace(0.3, 2.0, 4 * 3 * 16 * 16).reshape(SHAPE)


class _MS(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
    pass


class _Base:
    def __init__(self):
        self.model_sampling = _MS()

    def scale_latent_inpaint(self, x, sigma, noise, latent_image, **kw):
        return self.model_sampling.noise_scaling(sigma.reshape([sigma.shape[0]] + [1] * (len(noise.shape) - 1)),
                                                 noise, latent_image)


class _Wrap:
    """Stands in for CFGGuider: model_wrap(x, sigma, model_options, seed) -> x0_hat."""

    def __init__(self):
        self.inner_model = _Base()
        self.cfg = 1.0
        self.model_patcher = type("P", (), {"model": object()})()
        self.calls = 0

    def __call__(self, x, sigma, model_options=None, seed=None):
        self.calls += 1
        s = sigma.reshape(-1, 1, 1, 1, 1)
        a = 1 - s
        return a * C**2 / (a**2 * C**2 + s**2) * x


def _run(sampler, mask=None, model_options=None):
    wrap = _Wrap()
    sigmas = torch.linspace(1, 0, 21)
    noise = torch.randn(SHAPE, generator=torch.Generator().manual_seed(3))
    latent = torch.randn(SHAPE, generator=torch.Generator().manual_seed(4)) * 0.5
    extra = {"model_options": model_options or {}, "seed": 5}
    out = sampler.sample(wrap, sigmas, extra, None, noise, latent_image=latent, denoise_mask=mask, disable_pbar=True)
    return out, wrap.calls


def _dg(base_name, q, **kw):
    node = flinch_nodes.FlinchDensityGuidance()
    args = dict(quantile=q, scale="image_equivalent", strength=1.0, sigma_start=0.97, sigma_stop=0.3775,
                per_frame=False, normalize_noise=False, save_log=False)
    args.update(kw)
    return node.build(comfy.samplers.sampler_object(base_name), **args)[0]


@pytest.mark.parametrize("base", ["euler", "dpmpp_2m"])
def test_half_quantile_reproduces_base_sampler(base):
    ref, calls_ref = _run(comfy.samplers.sampler_object(base))
    out, calls = _run(_dg(base, 0.5))
    assert torch.equal(ref, out)
    assert calls == calls_ref


@pytest.mark.parametrize("base", ["euler", "dpmpp_2m"])
def test_guidance_changes_result_without_extra_calls(base):
    ref, calls_ref = _run(comfy.samplers.sampler_object(base))
    out, calls = _run(_dg(base, 0.3))
    assert not torch.equal(ref, out)
    assert calls == calls_ref
    # lower quantile -> lower log-density under the toy data distribution -> larger normalized norm
    assert (out / C).square().sum() > (ref / C).square().sum()


def test_kept_region_is_exact_with_differential_diffusion():
    dd = importlib.import_module("comfy_extras.nodes_differential_diffusion").DifferentialDiffusion
    mask = torch.zeros(1, 1, 3, 16, 16)
    mask[..., :8] = 1.0
    mask[..., 8:12] = 0.4
    opts = {"denoise_mask_function": lambda *a, **k: dd.forward(*a, **k, strength=1.0)}
    ref, _ = _run(comfy.samplers.sampler_object("euler"), mask=mask, model_options=opts)
    out, _ = _run(_dg("euler", 0.3), mask=mask, model_options=opts)
    assert torch.equal(ref[..., 12:], out[..., 12:])
    assert not torch.equal(ref[..., :8], out[..., :8])


def test_stochastic_sampler_runs_and_costs_one_call_per_window_step():
    node = flinch_nodes.FlinchStochasticDensitySampler()
    sampler = node.build(quantile=0.4, scale="image_equivalent", strength=1.0, sigma_start=0.97,
                         sigma_stop=0.3775, per_frame=True, normalize_noise=False, noise_strength=0.3,
                         noise_sigma_hi=0.9, noise_sigma_lo=0.4, num_probes=1, fd_eta=0.01)[0]
    out, calls = _run(sampler)
    sigmas = torch.linspace(1, 0, 21)
    in_window = sum(1 for i in range(20) if 0.4 <= float(sigmas[i]) <= 0.9 and float(sigmas[i + 1]) > 0)
    assert torch.isfinite(out).all()
    assert calls == 20 + in_window


def test_stochastic_sampler_refuses_easycache():
    node = flinch_nodes.FlinchStochasticDensitySampler()
    sampler = node.build(quantile=0.4, scale="image_equivalent", strength=1.0, sigma_start=0.97,
                         sigma_stop=0.3775, per_frame=False, normalize_noise=False, noise_strength=0.3,
                         noise_sigma_hi=0.9, noise_sigma_lo=0.4, num_probes=1, fd_eta=0.01)[0]
    with pytest.raises(RuntimeError, match="EasyCache"):
        _run(sampler, model_options={"transformer_options": {"easycache": object()}})


def test_prior_guidance_node_is_neutral_at_half_and_changes_result_otherwise():
    node = flinch_nodes.FlinchPriorGuidance()
    ref, calls_ref = _run(comfy.samplers.sampler_object("euler"))
    same, calls = _run(node.build(comfy.samplers.sampler_object("euler"), 0.5, "image_equivalent")[0])
    assert torch.equal(ref, same) and calls == calls_ref
    other, _ = _run(node.build(comfy.samplers.sampler_object("euler"), 0.8, "paper_exact")[0])
    assert not torch.equal(ref, other)


def test_region_and_simple_node_and_run_log(tmp_path, monkeypatch):
    import json

    import folder_paths

    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(tmp_path))
    region = torch.zeros(9, 128, 128)  # 9 pixel frames -> 3 latent frames
    region[..., :64] = 1.0
    ref, calls_ref = _run(comfy.samplers.sampler_object("euler"))
    sampler, settings = flinch_nodes.FlinchDetail().build(
        comfy.samplers.sampler_object("euler"), "texture++ (provisional)", save_log=True, region=region)
    out, calls = _run(sampler)
    assert calls == calls_ref
    assert torch.equal(out[..., 8:], ref[..., 8:])
    assert not torch.equal(out[..., :8], ref[..., :8])
    meta = json.loads(settings)
    logs = list((tmp_path / "flinch_logs").glob("*.json"))
    assert len(logs) == 1 and meta["settings_id"] in logs[0].name
    record = json.loads(logs[0].read_text())
    assert record["run"]["zones"][0]["region"] is True
    assert record["run"]["zones"][0]["predicted"]["delta_logp_per_element"] < 0


def test_simple_node_off_is_identical():
    ref, _ = _run(comfy.samplers.sampler_object("dpmpp_2m"))
    sampler, _ = flinch_nodes.FlinchDetail().build(comfy.samplers.sampler_object("dpmpp_2m"), "off",
                                                   save_log=False)
    out, _ = _run(sampler)
    assert torch.equal(ref, out)


def test_compare_node_stacks_frames_with_labels():
    a = torch.rand(5, 32, 48, 3)
    b = torch.rand(7, 16, 24, 3)
    (img,) = flinch_nodes.FlinchCompare().build(a, b, "baseline", "flinch", "horizontal")
    assert img.shape == (5, 32 + 28, 48 * 2 + 4, 3)
    (img,) = flinch_nodes.FlinchCompare().build(a, b, "a", "b", "vertical")
    assert img.shape == (5, (32 + 28) * 2 + 4, 48, 3)


def test_example_workflow_uses_valid_flinch_inputs():
    import json

    wf = json.loads(open(os.path.join(REPO, "workflows", "wan22_ti2v5b_flinch_ab_api.json")).read())
    for node in wf.values():
        cls = flinch_nodes.NODE_CLASS_MAPPINGS.get(node["class_type"])
        if cls is None:
            continue
        spec = cls.INPUT_TYPES()
        known = set(spec["required"]) | set(spec.get("optional", {}))
        assert set(node["inputs"]) <= known
        assert set(spec["required"]) <= set(node["inputs"])
        for name, value in node["inputs"].items():
            choices = (spec["required"].get(name) or spec.get("optional", {}).get(name))[0]
            if isinstance(choices, list):
                assert value in choices
