# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-05

### Added
- Propagators: direct Fresnel quadrature (separable), single-FFT Fresnel,
  Fraunhofer, angular spectrum (with optional band limit), and a first
  Rayleigh–Sommerfeld quadrature reference.
- Apertures (circle, annulus, rectangle, slit) with exact or supersampled edges;
  plane-wave and Gaussian sources; Zernike aberrations.
- Analytic references: Airy, sinc², Gaussian beam, exact on-axis
  Rayleigh–Sommerfeld, defocus Strehl ratio.
- CLI (`python -m optics --config …`) writing HDF5, CSV, JSON provenance and figures.
- Experiment matrix (180 cases), refinement study, accuracy-vs-runtime study.
- Streamlit front end with simulator, validation and theory tabs.
- Unit, front-end (Streamlit AppTest) and browser end-to-end (Playwright) tests; CI workflow.

[Unreleased]: https://github.com/CommonCapital/Optical-Diffraction-Simulator/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/CommonCapital/Optical-Diffraction-Simulator/releases/tag/v1.0.0
