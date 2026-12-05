<div align="center">

# 🔆 Optical Diffraction Simulator

**Predict the light pattern behind any aperture with four propagation methods,
each validated against closed-form physics.**

[![CI](https://github.com/CommonCapital/Optical-Diffraction-Simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/CommonCapital/Optical-Diffraction-Simulator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Tests](https://img.shields.io/badge/tests-80%20passing-brightgreen.svg)
![Validation](https://img.shields.io/badge/analytic%20checks-8%2F8-brightgreen.svg)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)
![Front end: Streamlit](https://img.shields.io/badge/front%20end-Streamlit-FF4B4B.svg)

![Airy pattern: aperture, diffracted intensity and comparison with theory](docs/images/hero.png)

*A 100 µm hole lit by 532 nm laser light, seen 0.5 m away. The simulation (white circles)
falls on the analytic Airy curve (green line): the first dark ring is at 3.2445 mm against
3.2443 mm from theory.*

</div>

---

## Contents

1. [What it is](#what-it-is)
2. [Quick start](#quick-start)
3. [The interactive app](#the-interactive-app)
4. [Gallery](#gallery)
5. [The physics and the mathematics](#the-physics-and-the-mathematics)
6. [Numerical methods](#numerical-methods)
7. [Results](#results)
8. [Testing](#testing)
9. [Project layout](#project-layout)
10. [Limitations](#limitations)
11. [Contributing, citation and license](#contributing-citation-and-license)

---

## What it is

When light passes through a small opening it spreads out and forms rings, fringes and
speckle-like structure. This is **diffraction**. It sets the resolution of every camera,
microscope and telescope, and of the lithography scanners that print computer chips.

This project is a **tested Python library, command-line tool and web app** that computes that
pattern. You choose the light (wavelength, plane wave or Gaussian beam), the opening (circle,
ring, rectangle, slit, with optional lens aberrations) and the distance. It then returns the
complex optical field and its intensity.

| | |
|---|---|
| 🧮 **Four propagators** | direct Fresnel quadrature · single-FFT Fresnel · Fraunhofer · angular spectrum (plus band-limited ASM) |
| ✅ **Validated physics** | Airy, sinc², Gaussian beam, exact Rayleigh–Sommerfeld and defocus-Strehl closed forms; 8/8 checks pass |
| 🖥️ **Web app** | Streamlit front end with presets, live warnings, a validation runner and data downloads |
| 📊 **Research study** | 180-case experiment matrix, convergence study, accuracy-versus-runtime trade-offs |
| 🔁 **Reproducible** | every run writes its config, versions, hardware, runtime, memory, HDF5 fields and CSV metrics |
| 🧪 **80 tests** | 58 physics/unit, 17 front-end (UI-driven), 5 browser end-to-end |

It is the first of a semiconductor-engineering portfolio. The
[Computational Lithography Simulator](https://github.com/CommonCapital/Computational-Lithography-Simulator) reuses its Fourier-optics core (grid, Zernike polynomials,
angular-spectrum propagator).

## Quick start

```bash
git clone https://github.com/CommonCapital/Optical-Diffraction-Simulator.git
cd Optical-Diffraction-Simulator
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

**Run the reference benchmark** (about 0.2 s). It writes HDF5, CSV, JSON and a six-panel figure to `results/circle/`:

```bash
python -m optics --config configs/circle.yaml
```

**Check the physics** (about 1 s; exits non-zero if any check fails):

```bash
python -m optics --validate
```

**Open the app** at http://localhost:8501:

```bash
streamlit run app/streamlit_app.py
```

**Use it as a library:**

```python
from optics import Grid, aperture, fresnel_fft, metrics

g = Grid.square(512, 1e-6)  # 512 × 512 samples, 1 µm apart
U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
f = fresnel_fft(U0, g, wavelength=532e-9, z=0.5, pad_to=2048)
print(metrics.first_ring_radius(f.intensity, f.grid))  # 0.0032445 m
```

`make test`, `make e2e`, `make lint`, `make app`, `make demo` and `make experiments`
are shortcuts for the usual tasks.

## The interactive app

| Simulator | Validation |
|---|---|
| ![Simulator tab](docs/images/app_simulator.png) | ![Validation tab](docs/images/app_validation.png) |
| **Preset: defocused pupil** | **Benchmark results** |
| ![Defocus preset](docs/images/app_defocus.png) | ![Results tab](docs/images/app_results.png) |

* **Simulator.** Pick a preset or set every parameter yourself. The page shows:
  - the aperture, the log or linear intensity, and the central profile against theory;
  - the Fresnel number, output spacing, runtime and power conservation;
  - warnings when a method is used outside its valid range: Fraunhofer in the near field,
    an undersampled chirp, or wrap-around in the angular spectrum method;
  - downloads of the line profile (CSV) and the complex field (NPZ).
* **Validation.** Runs the eight analytic checks live and shows pass/fail against the
  acceptance tolerances.
* **Benchmark results.** The stored experiment figures and headline numbers.
* **Theory.** The governing equations.

## Gallery

![Six apertures and regimes](docs/images/gallery.png)

*Top row: aperture transmission, with colour showing the phase imprinted by an aberration.
Bottom row: diffracted intensity in dB.
From left: circle (Airy), annulus, rectangle (sinc² × sinc²), 0.5 waves of defocus,
0.3 waves of coma, and the near field at z = 5 mm computed with the angular spectrum method.*

![Gaussian beam propagation](docs/images/gaussian_beam.png)

*A Gaussian beam computed slice by slice with the angular spectrum method. The beam stays
inside the analytic envelope w(z) and starts to diverge at the Rayleigh range z_R.*

## The physics and the mathematics

### 1. Scalar wave optics

A monochromatic field $E(\mathbf r, t)=\mathrm{Re}\lbrace{}U(\mathbf r)\,e^{-i\omega t}\rbrace{}$ in a
homogeneous medium satisfies the **Helmholtz equation**

```math
\left(\nabla^2 + k^2\right) U(\mathbf r) = 0, \qquad k=\frac{2\pi}{\lambda}.
```

The model treats one Cartesian field component, ignoring polarisation. This is accurate
when apertures are much larger than the wavelength and angles are moderate. The measurable
quantity is the intensity $I \propto |U|^2$.

### 2. Exact solution: Rayleigh–Sommerfeld

For a field $U_0(\xi,\eta)$ in the plane $z=0$, the first Rayleigh–Sommerfeld integral
gives the field at any point $z>0$ exactly, within scalar theory:

```math
U(x,y,z)=\iint U_0(\xi,\eta)\,\frac{z}{2\pi}\,\frac{e^{ikr}}{r^2}\left(\frac{1}{r}-ik\right)d\xi\,d\eta,
\qquad r=\sqrt{(x-\xi)^2+(y-\eta)^2+z^2}.
```

### 3. Angular spectrum method (exact, Fourier domain)

Decompose $U_0$ into plane waves with spatial frequencies $(f_x,f_y)$. Each plane wave
travels independently and picks up the phase $k_z z$:

```math
U(x,y,z)=\mathcal F^{-1}\!\left\lbrace{}\mathcal F\lbrace{}U_0\rbrace{}(f_x,f_y)\;H(f_x,f_y)\right\rbrace{},\qquad
H=\exp\!\left(iz\sqrt{k^2-4\pi^2(f_x^2+f_y^2)}\right).
```

When $4\pi^2(f_x^2+f_y^2)>k^2$ the square root is imaginary and the wave is **evanescent**:
it decays as $e^{-\kappa z}$. This is mathematically identical to the Rayleigh–Sommerfeld
integral.

### 4. Fresnel approximation (paraxial)

Expanding $r$ to second order in the transverse offsets gives the **Fresnel diffraction integral**:

```math
U(x,y,z)=\frac{e^{ikz}}{i\lambda z}\iint U_0(\xi,\eta)\,
\exp\!\left\lbrace{}\frac{ik}{2z}\left[(x-\xi)^2+(y-\eta)^2\right]\right\rbrace{}d\xi\,d\eta .
```

Expanding the square shows that it is a single Fourier transform of the input multiplied by a chirp:

```math
U(x,y,z)=\frac{e^{ikz}}{i\lambda z}\,e^{\frac{ik}{2z}(x^2+y^2)}\;
\mathcal F\!\left\lbrace{}U_0(\xi,\eta)\,e^{\frac{ik}{2z}(\xi^2+\eta^2)}\right\rbrace{}\!\left(\frac{x}{\lambda z},\frac{y}{\lambda z}\right).
```

### 5. Fraunhofer (far field) and the Fresnel number

For an aperture of radius $a$, the input chirp is negligible when the **Fresnel number** is small:

```math
F=\frac{a^2}{\lambda z}\ll 1
\quad\Longrightarrow\quad
U(x,y,z)=\frac{e^{ikz}\,e^{\frac{ik}{2z}(x^2+y^2)}}{i\lambda z}\;
\mathcal F\lbrace{}U_0\rbrace{}\!\left(\frac{x}{\lambda z},\frac{y}{\lambda z}\right).
```

The far-field pattern is the Fourier transform of the aperture.

### 6. Closed-form results used for validation

**Circular aperture: the Airy pattern.** For a unit plane wave through a disk of radius $a$,

```math
I(r)=\left(\frac{\pi a^2}{\lambda z}\right)^{2}\left[\frac{2J_1(q)}{q}\right]^2,\qquad
q=ka\sin\theta\approx\frac{k a r}{z}.
```

The first dark ring sits at the first zero of $J_1$, $q=3.8317$:

```math
\sin\theta_1=\frac{3.8317}{\pi}\frac{\lambda}{D}\approx1.22\,\frac{\lambda}{D}
\quad\Rightarrow\quad r_1\approx1.2197\,\frac{\lambda z}{D}.
```

For the benchmark (λ = 532 nm, D = 100 µm, z = 0.5 m), r₁ = 3.2443 mm and F = 0.0094.

**Slit and rectangle.** The normalised sinc is $\mathrm{sinc}(u)=\sin(\pi u)/(\pi u)$, so

```math
\frac{I}{I_0}=\mathrm{sinc}^2\!\left(\frac{w_x x}{\lambda z}\right)\mathrm{sinc}^2\!\left(\frac{w_y y}{\lambda z}\right),
\qquad\text{first zero at } x=\frac{\lambda z}{w_x}.
```

**Gaussian beam.** With waist $w_0$ and Rayleigh range $z_R=\pi w_0^2/\lambda$,

```math
U=\frac{w_0}{w(z)}\,e^{-r^2/w(z)^2}\,e^{i\left[kz+\frac{kr^2}{2R(z)}-\psi(z)\right]},\quad
w(z)=w_0\sqrt{1+(z/z_R)^2},\quad R(z)=z+\frac{z_R^2}{z},\quad\psi=\arctan\frac{z}{z_R}.
```

**On-axis intensity behind a disk (exact, near field included).** Integrating Rayleigh–Sommerfeld on the axis:

```math
I(0,0,z)=\left|\,e^{ikz}-\frac{z}{\sqrt{z^2+a^2}}\,e^{ik\sqrt{z^2+a^2}}\right|^2
\;\xrightarrow{\text{Fresnel}}\;4\sin^2\!\left(\frac{ka^2}{4z}\right).
```

**Defocused pupil (Strehl ratio).** Zernike defocus $Z_4=\sqrt3\,(2\rho^2-1)$ with $c$ waves RMS,
plus the Fresnel chirp $\pi F\rho^2$. Substituting $u=\rho^2$ turns the on-axis integral into
$\int_0^1 e^{i\alpha u}\,du$, so

```math
\frac{I(0)}{I_0}=\mathrm{sinc}^2\!\left(\frac{\alpha}{2\pi}\right),\qquad \alpha=4\pi\sqrt3\,c+\pi F .
```

This was derived for this project. For 0.25 waves it gives 0.020857, and the simulation gives 0.020852.

### 7. Aberrations: Zernike polynomials

Pupil phase $W(\rho,\theta)=\sum_j c_j Z_j(\rho,\theta)$ in waves RMS, with Noll ordering and RMS normalisation:

```math
Z_j=\sqrt{n+1}\,R_n^{0}(\rho)\ (m=0),\qquad
Z_j=\sqrt{2(n+1)}\,R_n^{|m|}(\rho)\,\lbrace{}\cos,\sin\rbrace{}(|m|\theta),
\qquad
R_n^{m}(\rho)=\sum_{s=0}^{(n-m)/2}\frac{(-1)^s(n-s)!}{s!\left(\frac{n+m}{2}-s\right)!\left(\frac{n-m}{2}-s\right)!}\rho^{n-2s}.
```

The aperture multiplies by $e^{i2\pi W}$.

## Numerical methods

```mermaid
flowchart LR
    A[Grid<br/>N×N, dx] --> B[Source<br/>plane wave / Gaussian]
    B --> C[Aperture<br/>exact or supersampled<br/>× Zernike phase]
    C --> D{Propagator}
    D --> D1[Direct Fresnel<br/>separable quadrature]
    D --> D2[Fresnel FFT]
    D --> D3[Fraunhofer FFT]
    D --> D4[Angular spectrum<br/>± band limit]
    D1 & D2 & D3 & D4 --> E[Detector<br/>I = abs U squared]
    E --> F[Metrics vs analytic<br/>ring, L2, Strehl, power]
    F --> G[HDF5 · CSV · JSON · PNG]
```

**Discrete Fourier transform.** Arrays are indexed $[y,x]$ with the origin at index $N/2$. The continuous transform is approximated by

```math
\mathcal F\lbrace{}U\rbrace{}(f_x,f_y)\approx \Delta x\,\Delta y\;\mathrm{fftshift}\!\left(\mathrm{FFT}\!\left[\mathrm{ifftshift}(U)\right]\right),
\qquad f_x=\frac{m}{N\Delta x}.
```

**Fresnel FFT output grid.** The output sampling is fixed by the input sampling:

```math
\Delta x_{\text{out}}=\frac{\lambda z}{N\,\Delta x}.
```

For the benchmark that is 0.520 mm unpadded and 0.130 mm after zero-padding to 2048.
Padding refines the sampling, not the physical resolution.

**Separable direct quadrature.** The Fresnel kernel factorises,
$e^{\frac{ik}{2z}[(x-\xi)^2+(y-\eta)^2]}=K_x(x,\xi)K_y(y,\eta)$, so the double sum is exactly

```math
U = \frac{e^{ikz}}{i\lambda z}\,\Delta x\Delta y\;K_y\,U_0\,K_x^{\mathsf T},
```

two matrix products at $O(N_{\text{out}}N_{\text{in}}^2)$ cost instead of $O(N_{\text{out}}^2N_{\text{in}}^2)$.

**Sampling limits.** With the critical distance $z_c=N\Delta x^2/\lambda$:

| Method | Well sampled when | Why |
|---|---|---|
| Fresnel FFT | $z \ge 2a\,\Delta x/\lambda$ | input chirp $e^{ik\xi^2/2z}$ Nyquist-sampled at the aperture edge |
| Angular spectrum | $z \le z_c$ | transfer-function chirp sampled at the band edge |
| Band-limited ASM | $\lvert f_x\rvert < \left[\lambda\sqrt{(2\Delta f\,z)^2+1}\right]^{-1}$ | Matsushima & Shimobaba (2009) |
| Fraunhofer | $F < 0.1$ | the chirp phase is negligible |

**Apertures.** A rectangle uses the exact open fraction of each cell. A circle is either binary
or anti-aliased by $s\times s$ supersampling. Anti-aliasing is needed for monotone convergence
(see [Results](#3-convergence)).

**Metrics.** The relative L2 error is $\lVert u-u_{\text{ref}}\rVert_2/\lVert u_{\text{ref}}\rVert_2$.
The ring radius is the first minimum of the central profiles, refined by minimising a
cubic spline through nine samples. Power conservation is checked through
$\sum|U|^2\Delta x\Delta y$ (Parseval).

## Results

All numbers below are measured. The full report is [`docs/report.md`](docs/report.md);
raw data is in [`results/`](results/).

### 1. Reference benchmark: target met with a wide margin

| Quantity | Simulation | Theory | Error | Target |
|---|---|---|---|---|
| First dark ring | 3.24447 mm | 3.24432 mm | **4.5 × 10⁻⁵** | < 3 % |
| Normalised intensity, r ≤ 3r₁ | – | Airy | **1.65 × 10⁻⁴** (L2) | < 5 % |
| Peak intensity (absolute) | – | (πa²/λz)² | 1.2 × 10⁻⁴ | – |
| Power out / in | 1.000000 | 1 | 4 × 10⁻¹⁶ | – |

![Benchmark summary](docs/images/benchmark_summary.png)

| Validation case | Method | Reference | Error |
|---|---|---|---|
| Rectangle 40 × 80 µm | Fraunhofer | sinc² × sinc² | 8.2 × 10⁻⁴ |
| Gaussian beam, z = 20 mm | angular spectrum | Gaussian-beam formula | 4.8 × 10⁻⁶ |
| On-axis, z = 5 mm (F = 0.94) | angular spectrum | exact Rayleigh–Sommerfeld | 2.4 × 10⁻³ |
| Defocus, 0.25 waves | Fresnel | sinc²(α/2π) Strehl | 2.5 × 10⁻⁴ |
| FFT vs direct sum | Fresnel FFT | direct quadrature | 2 × 10⁻¹⁴ |

### 2. Experiment matrix: 180 cases, 120 far-field cases all pass

The sweep covers D ∈ {50, 100, 150, 200} µm, λ ∈ {450, 532, 650} nm, z ∈ {0.005 … 1} m and
dx ∈ {2, 1, 0.5} µm.

| Far-field cases (F < 0.1) | Median | Worst | Target | Passed |
|---|---|---|---|---|
| First-ring error | 4.5 × 10⁻⁵ | 2.5 × 10⁻⁴ | < 3 % | 120 / 120 |
| Normalised intensity L2 | 4.0 × 10⁻⁴ | 3.2 × 10⁻³ | < 5 % | 120 / 120 |

![Sweep vs Fresnel number](docs/images/sweep_vs_fresnel_number.png)

Below F ≈ 0.01 the error is set by the grid. Above that it grows as **F²**, because the real
pattern is no longer the Airy pattern. The right panel shows the Fraunhofer approximation
error following that F² law: about 1 % at F = 0.1 and more than 100 % at F > 1.

### 3. Convergence

![Refinement study](docs/images/refinement.png)

With an anti-aliased aperture the discretisation error falls roughly as dx^1.5–dx². For
D = 100 µm it drops from 6.0 × 10⁻⁴ to 1.6 × 10⁻⁵ between dx = 2 and 0.25 µm. A binary,
pixelated disk does **not** converge steadily, because its area jumps as pixels cross the edge.

### 4. Which method should you use? Accuracy versus runtime

![Error vs runtime](docs/images/error_vs_runtime.png)

The reference is a fine (dx = 0.125 µm) Rayleigh–Sommerfeld quadrature, whose own uncertainty is ≤ 2.5 × 10⁻⁵.

* **Direct Fresnel quadrature is 10–100× faster than the FFT for a zoomed window.** The FFT
  has to pad to a huge grid to get fine output sampling. The two give *identical* numbers.
* **The plain angular spectrum method gets worse when you refine the grid at a fixed window.**
  The reason is that $z_c=N\Delta x^2/\lambda$ shrinks. Band limiting fixes this: the error goes
  from 6.9 × 10⁻³ to 1.1 × 10⁻⁴.
* At z = 20 mm even the band-limited ASM stalls at 0.57 %, because its 1 mm window limits the
  angular bandwidth.

![On-axis intensity vs distance](docs/images/on_axis_vs_z.png)

**Valid range of each method** (on-axis error against the exact result, dx = 1 µm, N = 1024):

| Method | Error < 1 % for | Fails because |
|---|---|---|
| Fresnel FFT | z ≥ 2.7 mm (F ≤ 1.7) | paraxial model error and under-resolved zones at F ≳ 3 |
| Angular spectrum | 1.3–10 mm (≈ 0.7–5 z_c) | transfer-function aliasing |
| Band-limited ASM | up to ≈ 48 mm (≈ 25 z_c) | finite window: the spot wraps around |
| Fraunhofer | z ≥ 48 mm (F ≤ 0.1) | missing input chirp |

![Runtime scaling](docs/images/runtime_scaling.png)

Measured runtimes on an Apple M1 (8 GB): Fresnel FFT at 4096² takes 0.57 s, and the ASM takes
1.6 s. A brute-force quadrature at 512² would take about 30 min (extrapolated from its N⁴ scaling).

## Testing

| Suite | Command | What it covers |
|---|---|---|
| Physics and unit (58) | `pytest` | geometry, analytic profiles, FFT ≡ quadrature, Parseval, symmetry, evanescent decay, Gaussian beam, exact on-axis, band limit, defocus Strehl, refinement, CLI end-to-end |
| Front end (17) | `pytest` | drives the real Streamlit app through its widgets: every preset, sliders that move the Airy ring (r₁ ∝ λ), warnings, input errors, validation button, theory tab, downloads |
| Browser end-to-end (5) | `pytest -m e2e` | starts the server and uses the page in Chromium through Playwright: landing page, preset switch, validation tab (8/8), results and theory tabs, bad-input error |
| Analytic suite (8) | `python -m optics --validate` | quick physics checks, also available as a button in the app |

`pytest -m e2e` needs a browser: run `playwright install chromium` once, or use a local Chrome
with `--browser-channel chrome`. Set `SAVE_SCREENSHOTS=docs/images` to refresh the README
screenshots. CI (`.github/workflows/ci.yml`) runs lint, unit and front-end tests on Linux and
macOS with Python 3.11 and 3.12, plus the browser tests.

## Project layout

```
Optical-Diffraction-Simulator/
├── optics/                  # the library
│   ├── grid.py              # sampling grid, padding, coordinates
│   ├── aperture.py          # circle, annulus, rectangle, slit (exact / supersampled)
│   ├── source.py            # plane wave, Gaussian beam
│   ├── propagation.py       # direct, Fresnel FFT, Fraunhofer, angular spectrum, RS reference
│   ├── analytic.py          # closed-form references
│   ├── zernike.py           # aberrations
│   ├── sampling.py          # Nyquist / critical-distance diagnostics
│   ├── metrics.py           # L2, ring finder, radial average, power
│   ├── validation.py        # 8 analytic checks (CLI + app)
│   ├── explorer.py          # UI-free logic behind the app
│   ├── simulate.py, cli.py  # config pipeline and command line
│   └── io.py, plotting.py   # HDF5/CSV/JSON provenance, figures
├── app/streamlit_app.py     # web front end
├── configs/                 # YAML scenarios (benchmark, near field, slit, Gaussian, defocus)
├── experiments/             # sweep, method comparison, benchmarks
├── tests/                   # unit, front-end, e2e/ browser tests
├── notebooks/               # analytic validation walk-through
├── docs/                    # report, decision log, images, figure script
└── results/                 # measured outputs (CSV/JSON/PNG; HDF5 is regenerated)
```

**Reproducing everything:**

```bash
make experiments
```

```bash
python docs/make_figures.py
```

```bash
jupyter nbconvert --execute --inplace notebooks/analytic_validation.ipynb
```

Every run records its config, Git commit, seed, package versions, hardware, runtime and peak
memory in `run.json`.

## Limitations

* **Scalar, monochromatic, fully coherent light only.** There is no polarisation and no
  high-NA vector effect. Partial coherence is modelled in the
  [Computational Lithography Simulator](https://github.com/CommonCapital/Computational-Lithography-Simulator).
* **Paraxial Fresnel and Fraunhofer.** Use the angular spectrum method for short distances or
  large angles.
* **Periodic FFTs.** Results depend on padding and window size. The app and CLI warn when the
  sampling conditions above are broken.
* **Thin-mask (Kirchhoff) apertures.** Effects within a few wavelengths of a real 3D edge need
  a rigorous Maxwell solver such as the
  [FDTD Electromagnetic Solver](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver).
* **Simulation only.** No laboratory data is included, and no result here should be read as
  experimental. Absolute power would need a calibrated source amplitude.
* Runtimes are from one machine and are not portable benchmarks.

## Contributing, citation and license

Contributions are welcome: open an [issue](https://github.com/CommonCapital/Optical-Diffraction-Simulator/issues) or a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md), the
[Code of Conduct](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md). Changes are listed in
[CHANGELOG.md](CHANGELOG.md), and design decisions and dead ends in
[docs/decision_log.md](docs/decision_log.md).

If you use this software, please cite it via [CITATION.cff](CITATION.cff).

**References.**
- J. W. Goodman, *Introduction to Fourier Optics*, 4th ed. (2017).
- E. Hecht, *Optics*, 5th ed. (2017).
- D. Voelz, *Computational Fourier Optics* (SPIE, 2011).
- K. Matsushima and T. Shimobaba, *Opt. Express* 17, 19662 (2009).

Released under the [MIT License](LICENSE). © 2026 CommonCapital.
# Optical-Diffraction-Simulator
