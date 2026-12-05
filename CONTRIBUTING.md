# Contributing

Thanks for your interest. Bug reports, physics corrections, new validation cases and
documentation fixes are all welcome.

## Development setup

```bash
git clone https://github.com/CommonCapital/Optical-Diffraction-Simulator.git
cd Optical-Diffraction-Simulator
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before you open a pull request

```bash
ruff check . && ruff format --check .     # lint and formatting
pytest                                     # unit + front-end tests (~10 s)
playwright install chromium && pytest -m e2e   # browser end-to-end tests
```

## Ground rules

- **Physics first.** Every new propagator, aperture or option needs a test against an
  analytic result or an independent method, not only a regression snapshot.
- **Units.** SI units everywhere; arrays indexed `[y, x]`; document shapes and units in
  docstrings.
- **Honest numbers.** Report measured errors and runtimes. Don't present synthetic
  results as experimental data, and don't claim speed-ups without equal accuracy on
  identical workloads.
- **Reproducibility.** Experiments must write their configuration, versions and seed
  (see `optics.io.run_metadata`).
- Keep pull requests focused, and add a line to `CHANGELOG.md` under "Unreleased".

## Reporting bugs

[Open an issue](https://github.com/CommonCapital/Optical-Diffraction-Simulator/issues/new/choose) with the config or code that reproduces the problem, what you expected
(ideally with a formula or reference), and what you got.

By contributing you agree that your contributions are licensed under the MIT License
and that you will follow the [Code of Conduct](CODE_OF_CONDUCT.md).
