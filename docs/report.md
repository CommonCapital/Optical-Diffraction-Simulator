# Scalar optical diffraction: accuracy and cost of four numerical propagators

*Part of a semiconductor-engineering portfolio ([Optical Diffraction Simulator](https://github.com/CommonCapital/Optical-Diffraction-Simulator)).
Technical report, December 2026. All results are from simulation with synthetic inputs.
None of them are laboratory measurements.*

## Abstract

I implemented and validated a Python library that propagates monochromatic,
coherent, scalar optical fields from an aperture to an observation plane. The
four propagators are direct Fresnel quadrature, single-FFT Fresnel, Fraunhofer,
and the angular spectrum method (ASM). Each was checked against closed-form
results: the Airy and sinc² far-field patterns, Gaussian-beam propagation, the
exact on-axis Rayleigh–Sommerfeld intensity, and the on-axis Strehl ratio of a
defocused pupil.

On the reference benchmark (λ = 532 nm, D = 100 µm, z = 0.5 m, 512², dx = 1 µm)
the first dark ring is at 3.2445 mm, compared with the analytic 3.2443 mm. That
is a relative error of 4.5 × 10⁻⁵, against a 3 % target. The normalised
intensity error inside three ring radii is 1.7 × 10⁻⁴, against a 5 % target.
Across a 180-case sweep of aperture, wavelength, distance and grid spacing, all
120 far-field cases (F < 0.1) meet both targets. The worst cases are 2.5 × 10⁻⁴
(ring) and 3.2 × 10⁻³ (L2).

A comparison of accuracy against runtime gives three practical conclusions:

- Single-FFT Fresnel and direct quadrature produce identical numbers, at round-off level.
- Separable direct quadrature is the fastest method whenever only a small output window is needed.
- The ASM is the most accurate method only in the near field, z ≲ 5–25 N dx²/λ.
  Beyond that range it fails through transfer-function aliasing and window wrap-around.

## 1. Background and literature

Scalar diffraction theory treats one Cartesian field component U(x, y, z) that
satisfies the Helmholtz equation. The first Rayleigh–Sommerfeld (RS) solution is
exact within scalar theory for a planar aperture (Goodman, *Introduction to
Fourier Optics*, ch. 3). The ASM is its Fourier-domain equivalent.

Expanding the source–observer distance to second order gives the Fresnel
integral (Goodman, ch. 4). Dropping the source-side quadratic phase as well
gives the Fraunhofer integral, which is valid when the Fresnel number
F = a²/(λz) ≪ 1. The sampling limits of FFT implementations are discussed by
Voelz (*Computational Fourier Optics*, 2011). The band-limited ASM of
Matsushima & Shimobaba (Opt. Express 17, 19662, 2009) removes the
transfer-function frequencies that would be undersampled. Hecht (*Optics*)
provides the Airy and slit results used as references.

## 2. Model and assumptions

* Monochromatic, fully coherent, scalar light in a homogeneous, lossless medium (n = 1).
  There is no polarisation and no high-NA vector effect.
* Time dependence is exp(−iωt), and the incident field is a unit-amplitude plane wave unless stated otherwise.
* The aperture is a thin transmission mask (Kirchhoff boundary conditions).
* Intensity is |U|². Absolute optical power would require a calibrated source amplitude.

Propagators (k = 2π/λ):

| Method | Formula | Validity |
|---|---|---|
| Fresnel | U = e^{ikz}/(iλz) ∬ U₀ e^{ik[(x−ξ)²+(y−η)²]/2z} dξdη | paraxial |
| Fraunhofer | U = e^{ikz} e^{ik(x²+y²)/2z}/(iλz) · FT{U₀}(x/λz, y/λz) | paraxial, F ≪ 1 |
| ASM | U = F⁻¹{F{U₀} · exp(iz√(k²−k_x²−k_y²))} | exact scalar |
| RS-I (reference) | U = ∬ U₀ (z/2π) e^{ikr}/r² (1/r − ik) dξdη | exact scalar |

Analytic references:

- **Circular aperture, far field:** I/I₀ = [2J₁(q)/q]² with q = ka sin θ. The first zero is at sin θ = 1.2197 λ/D.
- **Rectangle:** I/I₀ = sinc²(w_x x/λz) · sinc²(w_y y/λz).
- **Exact RS on-axis intensity:** |e^{ikz} − (z/R) e^{ikR}|², with R = √(z²+a²).
- **Paraxial Gaussian beam:** the standard closed form.
- **Defocus:** a pupil phase 2πc√3(2ρ²−1) (Zernike Z4, c in waves RMS) plus the Fresnel input chirp gives
  I(0)/I₀ = sinc²(α/2), with α = 4π√3c + πF. I derived this by substituting u = ρ² in the on-axis integral.

## 3. Numerical method

**Grid and conventions.** The grid is uniform with arrays indexed [y, x] and the
origin at index N/2. Centred FFTs are written fftshift(fft2(ifftshift(U)))·dx·dy.

**Apertures.**
- Rectangles use the exact overlap fraction of each cell, so the open area is exact.
- Circles are either binary or anti-aliased by s × s supersampling (s = 4 by default in the experiments).

**Direct quadrature.** The Fresnel kernel factorises in x and y, so the double
Riemann sum is evaluated exactly as two dense matrix products, K_y U₀ K_xᵀ.
This costs O(N_out N_in²) instead of the O(N_out² N_in²) of a four-fold loop.
A test confirms that the two forms agree to 10⁻¹² (brute-force N = 32).

**Single-FFT Fresnel.** The steps are:
1. Multiply the input by the chirp e^{ikξ²/2z}.
2. Zero-pad to N_pad.
3. Apply the FFT.
4. Multiply by the output chirp and the prefactor.

The output spacing is λz/(N_pad dx). The input chirp is Nyquist-sampled at the
aperture edge when z ≥ 2a·dx/λ; this condition was met in every case reported here.

**ASM.** The transfer function H uses the decaying branch for evanescent waves.
There is an optional Matsushima–Shimobaba band limit, and padding to limit
circular wrap-around.

**Measurement.** The first dark ring is the first local minimum of the central
profiles along +x and +y, refined by minimising a cubic spline through nine
samples.

**Reproducibility.** Every run writes the following:
- `run.json`: configuration, Git commit, seed, versions, hardware, runtime and peak memory (tracemalloc)
- `metrics.csv`
- `field.h5`: complex fields with SI axes
- PNG/SVG figures

Environment: Python 3.12.0, NumPy 2.5.5, SciPy 1.18.1, Apple M1 (8 cores, 8 GB),
macOS 26.6. Pinned versions are in `requirements-lock.txt`.

## 4. Experimental protocol

1. **Unit tests (58), front-end tests (17) and browser end-to-end tests (5).** These cover geometry, the analytic profiles, FFT ≡ direct quadrature, power
   conservation (Parseval), circular symmetry, the ASM zero-distance identity, evanescent decay, the
   Gaussian beam, exact RS on-axis intensity, the band-limited ASM, defocus Strehl, refinement, and
   CLI end-to-end.
2. **Configured benchmarks.** These are the six configs in `configs/`, run through the CLI pipeline.
3. **Experiment matrix.** The manual's matrix, run as `experiments/sweep.py`:
   - D ∈ {50, 100, 150, 200} µm, λ ∈ {450, 532, 650} nm, z ∈ {0.005, 0.05, 0.2, 0.5, 1} m, dx ∈ {2, 1, 0.5} µm (180 cases).
   - The input window is 256 µm. The padded window is fixed at 2048 µm, so output sampling is identical for every dx.
   - Metrics: Fresnel-FFT first-ring error and normalised L2 against Airy for r ≤ 3r₁; Fraunhofer-versus-Fresnel L2;
     direct-versus-FFT L2 on a 41 × 41 patch; power ratio; runtime.
4. **Refinement study.** This isolates discretisation error: Fraunhofer-FFT against Airy (the same model on
   both sides), dx = 2 → 0.25 µm, binary and anti-aliased apertures.
5. **Accuracy versus runtime** (`experiments/method_comparison.py`). D = 100 µm at z = 5 mm (F = 0.94)
   and z = 20 mm (F = 0.235), dx = 2 → 0.25 µm.
   - Reference: RS-I quadrature at dx = 0.125 µm with an 8 × 8 anti-aliased aperture.
   - The reference's own error is estimated against dx = 0.25 µm: 2.5 × 10⁻⁵ at 5 mm and 2.9 × 10⁻⁶ at 20 mm.
   - Metric: relative L2 of |U|² on y = 0, |x| ≤ 200 µm. Runtime is the best of three runs for the full 2D field.
6. **Regime map.** On-axis intensity for z from 0.5 mm to 1 m (41 points; dx = 1 µm; N_fft = 1024, so
   z_c = N dx²/λ = 1.92 mm) against the exact closed form.

## 5. Results

### 5.1 Reference benchmark and configured cases

| Config | Method | Check | Result | Target |
|---|---|---|---|---|
| `circle` (pad 2048) | Fresnel FFT | first ring: 3.24447 mm vs 3.24432 mm | **4.5 × 10⁻⁵** | < 3 % |
| | | normalised L2, r ≤ 3r₁ | **1.65 × 10⁻⁴** | < 5 % |
| | | absolute peak intensity | 1.2 × 10⁻⁴ | none |
| `circle_unpadded` (spacing 0.520 mm, 6.2 samples/ring) | Fresnel FFT | first ring | 1.0 × 10⁻³ | < 3 % |
| `slit` (40 × 200 µm, λ = 633 nm, z = 1 m) | Fraunhofer | first zero along x | 7.5 × 10⁻⁷ | none |
| | | absolute L2 | 5.0 × 10⁻⁴ | none |
| `gaussian_asm` (w₀ = 50 µm, z = 20 mm) | ASM | complex-field L2 | 4.8 × 10⁻⁶ | none |
| | | beam radius | 3.7 × 10⁻⁶ | none |
| `circle_defocus` (0.25 waves Z4, dx = 0.25 µm) | Fresnel FFT | Strehl 0.020852 vs 0.020857 | 2.5 × 10⁻⁴ | none |
| all | all | power out/in − 1 | ≤ 4 × 10⁻¹⁶ | none |

The predicted figures are reproduced: F = 0.0094, unpadded output spacing 0.520 mm,
and first dark ring ≈ 3.25 mm. Zero padding to 2048 changes the sampling (0.130 mm)
but not the physics. Both padded and unpadded runs give the same peak and L2 error.
Figure: `results/circle/summary.png`.

### 5.2 Experiment matrix (180 cases)

| Quantity | Far field (F < 0.1, 120 cases) |
|---|---|
| First-ring error: median / max | 4.5 × 10⁻⁵ / 2.5 × 10⁻⁴ |
| Normalised L2: median / max | 4.0 × 10⁻⁴ / 3.2 × 10⁻³ |
| Pass rate (ring < 3 % and L2 < 5 %) | 120 / 120 |
| Direct vs FFT Fresnel, all 180 cases (max L2) | 8.9 × 10⁻¹⁵ |
| Median Fresnel-FFT runtime at N_pad = 1024 / 2048 / 4096 | 0.03 / 0.12 / 0.56 s |

`results/sweep/sweep_vs_fresnel_number.png` shows three things:

1. Below F ≈ 0.01 the error against Airy is set by aperture sampling. It depends on dx and not on F.
2. Above F ≈ 0.01 it grows as F², because the observed field is genuinely not the Fraunhofer pattern.
   It crosses 5 % at F ≈ 0.4. Comparing against Airy at F > 0.1 is not a valid test, and those cases are
   excluded from the pass count rather than reported as failures.
3. The Fraunhofer-versus-Fresnel difference follows a clean F² law. It is about 1 % at F = 0.1 and above 100 % at F > 1.

### 5.3 Convergence

With the anti-aliased aperture, the discretisation-only error falls by roughly
dx^1.5 to dx² (`results/sweep/sweep_refinement.png`). For D = 100 µm it drops
from 6.0 × 10⁻⁴ to 1.6 × 10⁻⁵ between dx = 2 and 0.25 µm.

The binary aperture does **not** converge monotonically. Its error stalls at about 5 × 10⁻⁴ for
D = 100 µm between 0.5 and 0.25 µm. This happens because the pixelised disk's
area jumps as cells enter or leave the circle. Anti-aliasing is therefore required for any
convergence claim.

In the accuracy–runtime study, direct and FFT Fresnel converge at second order:
2.1 × 10⁻³ → 4.8 × 10⁻⁴ → 1.1 × 10⁻⁴ at z = 5 mm. They approach the reference
uncertainty at dx = 0.25 µm.

### 5.4 Accuracy versus runtime (`results/method_comparison/error_vs_runtime.png`)

| z | dx | Direct Fresnel (201² outputs) | Fresnel FFT | ASM | ASM, band-limited | Fraunhofer |
|---|---|---|---|---|---|---|
| 5 mm | 1 µm | 4.8e-4 / 2.7 ms | 4.8e-4 / 74 ms | 4.4e-3 / 160 ms | 4.4e-4 / 190 ms | 1.15 / 55 ms |
| 5 mm | 0.25 µm | 5.4e-5 / 13 ms | 5.4e-5 / 1.2 s | 6.9e-3 / 1.5 s | 1.1e-4 / 1.3 s | 1.15 / 1.0 s |
| 20 mm | 1 µm | 1.3e-4 / 1.3 ms | 1.3e-4 / 0.75 s | 4.4e-2 / 74 ms | 5.7e-3 / 74 ms | 4.7e-2 / 0.65 s |
| 20 mm | 0.25 µm | 1.6e-5 / 8.6 ms | 1.6e-5 / 0.82 s | 4.5e-2 / 1.3 s | 5.6e-3 / 1.4 s | 4.7e-2 / 0.74 s |

(Each cell is relative L2 / runtime. Fresnel-FFT padding was capped at 4096² by the 8 GB memory.)

Findings:

1. **Fresnel FFT and direct quadrature agree exactly.** They compute the same Riemann sum, so
   their difference is round-off, and their *physical* error is set entirely by dx.
2. **Separable direct quadrature is 10–100× faster.** For a 201² zoomed output window it was
   10–100× faster than the FFT at equal accuracy, because the FFT must pad to a huge grid to get fine output
   sampling. The FFT is better only when the whole N² output plane is wanted. In the scaling test it was
   about 4× faster at N = 1024 (29 ms against 111 ms).
3. **The plain ASM gets *worse* under refinement at a fixed window.** At 5 mm the error goes from 2.0 × 10⁻³ to
   6.9 × 10⁻³. The reason is that z_c = N dx²/λ shrinks as dx shrinks, so z/z_c grows and the transfer
   function aliases. Band-limiting restores convergence (1.1 × 10⁻⁴).
4. **At 20 mm even the band-limited ASM stalls at 0.57 %.** The 1024 µm window limits the angular
   bandwidth it can represent. Fixing this needs a larger window, which increases memory as N².

### 5.5 Regime map (`results/method_comparison/on_axis_vs_z.png`)

On-axis error against the exact RS result, with dx = 1 µm, N_fft = 1024 and z_c = 1.92 mm:

* **Fresnel FFT.** Error < 1 % for z ≥ 2.7 mm (F ≤ 1.7), excluding points near on-axis zeros, where the
  relative error is undefined. It levels off at 2.0 × 10⁻⁴, the aperture-area discretisation at dx = 1 µm.
  At z ≤ 0.6 mm (F ≥ 8) the error rises to 10–14 %. That is consistent with the paraxial model error of the
  Fresnel approximation itself (4.5–10 %, dashed line) plus under-resolved Fresnel zones.
* **ASM.**
  - Plain: < 1 % for 1.3 mm ≲ z ≲ 10 mm, which is about 0.7–5 z_c.
  - Band-limited: < 1 % up to about 48 mm (about 25 z_c), apart from one point at 1.4 %.
  - Beyond that, both fail (errors of 10 % to over 100 %) as the diffracted spot wraps around the 1.02 mm window.
  - At z = 0.5 mm the error is 5.8 % because dx = 1 µm under-resolves the outermost Fresnel zones (about 2.7 µm wide).
* **Fraunhofer.** < 1 % only for z ≥ 48 mm (F ≤ 0.098). This confirms the usual F < 0.1 rule for this metric.

### 5.6 Recorded failure cases

| Failure | Where | Cause |
|---|---|---|
| Fraunhofer used in the near field | F > 0.1 | the model omits the source chirp; error ∝ F² |
| Plain ASM beyond z_c | z > 5 z_c | transfer-function aliasing |
| ASM at large z with any band-limiting | z > 25 z_c here | circular wrap-around, finite window |
| Binary aperture refinement | all | non-monotone, staircase area error |
| Unpadded far field | 6 samples per ring radius | ring is still found to 0.1 % with spline refinement, but the plots are coarse |

## 6. Limitations

* Scalar and paraxial (except the ASM and RS), with no polarisation, partial coherence or broadband light.
  Partial coherence is modelled in the [Computational Lithography Simulator](https://github.com/CommonCapital/Computational-Lithography-Simulator).
* The ASM and Fresnel FFT use periodic convolution or DFT sampling. Results depend on padding, which is documented per run.
* Runtimes are single-machine (M1, 8 GB) with no warm-up control beyond best-of-three. They are not portable benchmarks.
* Thin-mask Kirchhoff apertures only. Near-field effects within a few wavelengths of real 3D apertures need
  a rigorous solver such as the [FDTD Electromagnetic Solver](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver).
* No laboratory validation was performed. The manual's optional low-power optical-bench check would need
  supervision and calibrated detection, and was not attempted.

## 7. Reproducing

From `01_optical_diffraction/`, using the shared `../.venv`:

```
python -m pytest                                    # 75 unit + front-end tests, ~80 s
python -m pytest -m e2e                             # 5 browser tests (Playwright)
python -m optics --config configs/circle.yaml       # benchmark, ~0.2 s
python experiments/benchmarks.py                    # all configs
python experiments/sweep.py                         # 180 cases + refinement, ~30 min
python experiments/method_comparison.py             # ~10 min
jupyter nbconvert --execute notebooks/analytic_validation.ipynb
```

Raw outputs are in `results/` as CSV, JSON, HDF5 and figures. Design decisions and
dead ends are recorded in `docs/decision_log.md`.

## References

1. J. W. Goodman, *Introduction to Fourier Optics*, 4th ed., W. H. Freeman (2017).
2. E. Hecht, *Optics*, 5th ed., Pearson (2017).
3. D. Voelz, *Computational Fourier Optics: A MATLAB Tutorial*, SPIE Press (2011).
4. K. Matsushima, T. Shimobaba, "Band-limited angular spectrum method for numerical simulation of
   free-space propagation in far and near fields," *Opt. Express* 17, 19662 (2009).
5. SciPy documentation, https://docs.scipy.org/ (`scipy.special.j1`).
