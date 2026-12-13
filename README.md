# ComfyUI-Flinch

ComfyUI nodes that measure how strongly a video diffusion model "flinches" when its input is
nudged, while it samples, and use that to save renders: triage drafts before the expensive
stage, profile step schedules once per model, pick the lightest quantization that keeps the
model's behaviour, and re-generate only unstable regions.

Built on [flowdiv](https://github.com/CHML-real/flowdiv): forward-only finite-difference
estimates with standard errors, no backpropagation, no change to the sampling trajectory.

> Status: pre-alpha, design stage. No node is released yet.
> Every benefit above is a hypothesis until its experiment passes
> (see `docs/dev/verification.md`). Results, including negative ones, will be published.

## Compatibility at a glance

| Expected to work (stateless by source review; to be verified by run E0) | Blocked for now (detected, measurement refused, sampling untouched) |
|---|---|
| Core samplers incl. ancestral / SDE, CFG variants, Differential Diffusion, context windows, GGUF, fp16/bf16 | EasyCache / LazyCache, MagCache, TeaCache, APG with momentum, WanVideoWrapper |

Each supported combination is checked by a compatibility run: probing on vs off must give
bit-identical model outputs at every call.

## License

MIT
