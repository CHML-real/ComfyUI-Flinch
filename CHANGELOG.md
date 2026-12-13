# Changelog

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
