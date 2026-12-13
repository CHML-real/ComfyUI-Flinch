# ComfyUI-Flinch

Samplers for flow-matching video models (Wan, LTX, HunyuanVideo, Z-Image) that change the
result on purpose: **control the amount of detail by steering the sample's log-density**.

Built on Density Guidance (Karczewski, Heinonen, Garg, ICML 2025) and on
[flowdiv](https://github.com/CHML-real/flowdiv), which supplies forward-only estimates of the
denoiser Jacobian trace (no backpropagation).

> Status: 0.1.1, pre-alpha. The math is verified on an exact Gaussian flow and the nodes run
> through real ComfyUI sampler code (tests below). **The effect on real video models is not yet
> measured** — see `docs/dev/verification.md` E6. No quality claim is made until it passes.

## Nodes

### Flinch Density Guidance (detail control)

`SAMPLER -> SAMPLER`. Wraps any ODE sampler (euler, dpmpp_2m, ...). Inside every model call it
rescales the score so the sample's log-density moves up or down.

- `quantile` < 0.5: lower log-density, more detail. > 0.5: smoother. **0.5 = off**: output is
  bit-identical to the input sampler.
- No extra model calls. Works together with caches (EasyCache, MagCache, TeaCache).
- `scale = image_equivalent` (default) keeps the per-element strength of the paper's 512px image
  experiments regardless of latent size. `paper_exact` uses the paper's formula, which becomes
  very weak for large video latents (effect shrinks like 1/sqrt(D)).
- `quantile` is a strength knob, not a calibrated quantile of the final log-density.
- Applied for `sigma_stop <= sigma <= sigma_start` (default 0.3775 to 0.97; the paper stops at
  log SNR = 1).
- `per_frame`: separate strength per latent frame.
- Inpainting / Differential Diffusion: only the region being generated is changed.

### Flinch Stochastic Density Sampler

`-> SAMPLER`. Euler–Maruyama sampler that adds noise orthogonal to the score inside a sigma
window and corrects the drift with the Laplacian of log p (estimated by flowdiv) so the noise
does not move the log-density. Extra cost: `num_probes` model calls per step inside the window.
Refuses to run with stateful patches (EasyCache, MagCache, TeaCache, APG with momentum), whose
state the extra calls would corrupt.

### Flinch Prior Guidance (baseline)

`SAMPLER -> SAMPLER`. Scales the start noise norm by a chi-quantile factor (Prior Guidance,
Section 3 of the paper). No extra cost. Provided as the cost-free control for experiments.
Note the direction: here `norm_quantile` **above** 0.5 means a larger noise norm (the paper
links it to more detail); 0.5 = off. Text-to-video (sigma 1 start) only.

All nodes accept flow-matching models only (ComfyUI `CONST`, noise scale 1).

## Install

```
cd ComfyUI/custom_nodes
git clone https://github.com/CHML-real/ComfyUI-Flinch
pip install -r ComfyUI-Flinch/requirements.txt
```

Use with `SamplerCustomAdvanced`: `KSamplerSelect -> Flinch Density Guidance -> sampler`.

## Verification so far

| Check | Result |
|---|---|
| quantile 0.5 reproduces the input sampler bit for bit, same number of model calls | pass (toy and real ComfyUI code, euler and dpmpp_2m) |
| log-density shift matches the continuous-time prediction `0.5 * Q * Δλ` | within 3% at 400 steps (exact Gaussian flow) |
| log-density is monotone in quantile | pass |
| stochastic sampler keeps the log-density while changing the sample | shift < 0.1 sd; without the flowdiv Laplacian correction the same noise moves it by > 5 sd |
| region outside the inpaint / Differential Diffusion mask unchanged | bit-identical |

Run `pytest -q` (CPU). Set `COMFYUI_PATH` to a ComfyUI checkout to also run the integration tests.

Real-model A/B: `scripts/ab_density.py` queues the same prompt and seed with several quantiles
on a running ComfyUI and reports PNG size per frame, Laplacian variance and frame-to-frame
difference (`frame_mae`, includes real motion), plus a side-by-side contact sheet.
`--prior-quantiles 0.7` adds Prior Guidance arms.

## License

MIT
