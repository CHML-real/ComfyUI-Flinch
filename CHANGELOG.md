# Changelog

## [0.2.0] - 2026-12-13

### Added
- Regional density guidance: optional `region` MASK and `outside_quantile` on Flinch Density
  Guidance; pixel masks are mapped to video latents following causal VAE frame grouping.
- Flinch Detail (simple): preset front end with optional region.
- Flinch Compare (side by side) for A/B playback.
- Run records: `settings` string output with `settings_id`, JSON logs in `output/flinch_logs/`
  with the predicted log-density shift per region.
- Example workflow `workflows/wan22_ti2v5b_flinch_ab_api.json`.

### Changed
- Flinch Density Guidance now returns `(sampler, settings)`; new inputs are optional so 0.1.x
  workflows still validate.

## [0.1.1] - 2026-12-13

### Fixed
- Stochastic density sampler copies the model output before probing, so models that
  reuse their output buffer no longer corrupt the guided step.

### Added
- Flinch Prior Guidance (baseline) node: cost-free noise-norm control for experiments.
- A/B script: Prior Guidance arms, run settings in results.csv, `frame_mae` metric name,
  1280x704 default (TI2V-5B native size).

## [0.1.0] - 2026-12-13

### Added
- Flinch Density Guidance and Flinch Stochastic Density Sampler.
