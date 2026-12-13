# ComfyUI-Flinch — working rules

- Node code, docstrings, tests, README, CHANGELOG and commit messages are in English.
  Explanations to the maintainer (채문) are in Korean, short.
- `docs/dev/` is the knowledge base (Korean). Read it before changing behaviour:
  compatibility.md, verification.md, decisions.md.
  Record every design change in decisions.md (date — decision — reason).
- Measurement core is the `flowdiv` package (PyPI). Do not reimplement estimators here.
- Hard rules:
  - Hook only by wrapping the SAMPLER (outermost). Never use `model_function_wrapper`.
  - Measurement nodes never change the sampling trajectory. Every new combination of
    model / sampler / kernel / patch must pass the compatibility run (probe on vs off,
    per-call digests bit-identical) before a node may measure with it.
  - Intervention nodes (density guidance) change the trajectory on purpose, but at the
    neutral setting (quantile 0.5, no noise) they must reproduce the input sampler
    bit for bit and make no extra model calls. Tests enforce this.
  - If a stateful patch is detected (EasyCache, MagCache, TeaCache, APG with momentum),
    refuse to measure and say why; sampling continues untouched.
  - Normalize trace by D_eff when a denoise mask is present; mark unmeasured regions.
  - Never evaluate the model at a sigma the sampler does not use.
  - Do not claim a benefit in README until its experiment in verification.md has passed.
- Core install depends on `flowdiv` (and what ComfyUI already ships) only.
  Everything else is an optional extra; nodes that need a missing extra are hidden.
- Commits: the maintainer is the author; add `Co-authored-by: Claude <noreply@anthropic.com>`.
- The maintainer runs GPU tests locally (Windows / RTX 3060 12GB, Ubuntu / RTX 5060 Ti 16GB).
  CI runs CPU tests only.
