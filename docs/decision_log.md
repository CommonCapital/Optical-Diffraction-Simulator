# Decision log: Optical Diffraction Simulator

Entries record choices, failed approaches and fixes, in the order they happened.

1. **Separable direct quadrature.** The manual suggests brute-force quadrature on about 32² grids as the
   slow reference. The Fresnel kernel factorises, so the same Riemann sum is two matrix products. This made a
   direct reference usable at 512² and above. A test still compares it against the literal four-fold loop.

2. **Exact rectangle, supersampled circle.** Rectangles use exact per-cell overlap, so their area is exact to round-off.
   Binary circles gave a non-monotone refinement test (the first version of
   `test_ring_error_decreases_with_refinement` failed: 7.5e-3 → 9.3e-3 → 3.7e-3). Switched to 4 × 4
   supersampling for convergence work. The binary result is kept in the report as a recorded failure case.

3. **Aperture round-off.** Overlap fractions of 1 + 1e-15 broke `0 ≤ T ≤ 1`. They are now clipped and snapped
   to exactly 0 or 1.

4. **Ring estimator.** A three-point parabola around the discrete minimum gave a ring error of 0.24 % at
   25 samples per ring radius and 2.3 % unpadded. This error came from estimator bias, not from the physics: it did not
   change with dx. A cubic spline through nine samples gives 4.5e-5 and 1.0e-3. The parabola is kept
   as an option.

5. **Phase plot.** The raw output phase contains k r²/2z, which aliased into a moiré on the 0.13 mm output grid.
   The plotted phase now has the paraxial spherical term divided out.

6. **YAML numbers.** PyYAML (YAML 1.1) reads `532e-9` as a string. The config loader converts numeric strings.

7. **Fresnel chirp criterion.** The textbook window-edge criterion z ≥ N dx²/λ is too strict, because the
   field is zero outside the aperture. The criterion now uses the aperture radius: z ≥ 2a dx/λ.

8. **Zernike clipping bug.** The 0.25-wave defocus case first disagreed with the analytic Strehl
   ratio by 15 %, converging only as dx¹. Cause: Z_j was set to zero for ρ > 1, so partly open
   anti-aliased edge pixels got zero phase. The polynomials are no longer clipped in `phase_screen`, because the aperture
   sets the support. The error is now 2.5e-4, and there is a regression test.

9. **Defocus reference.** Comparing an aberrated pattern with the unaberrated Airy pattern was not a meaningful
   test (it "failed" with 69 % ring error). I derived the on-axis closed form
   sinc²(α/2), α = 4π√3c + πF, and use that instead.

10. **Memory cap.** The method comparison requested a 16384² Fresnel FFT (about 4 GB per array) for z = 20 mm at
    dx = 0.25 µm. The process stalled on the 8 GB machine and the run was lost. The FFT size is now capped at 4096²,
    and the report states the cap.

11. **Refinement study redesign.** The first refinement plot (Fresnel FFT against Airy) did not converge for
    D = 150 and 200 µm. Its error was dominated by the finite-F model difference, which does not depend on dx.
    It was replaced by Fraunhofer FFT against Airy, the same model on both sides, which isolates discretisation.

12. **Jupyter kernel.** The default `python3` kernel resolved to another Python install's Jupyter kernel without the package. A kernel
    `physics-venv` is installed inside `.venv` (`--sys-prefix`), and the notebook uses it.

13. **Open-source release (v1.0.0).** Added MIT license (CommonCapital), citation, contributing/conduct/
    security files, CI, ruff lint/format (applied repo-wide), a validation suite shared by the CLI
    (`--validate`) and the app, and a rebuilt Streamlit front end with presets, tabs and downloads.

14. **Found by testing the front end by hand.** The "Near field" preset showed "first dark ring 2 % vs Airy"
    at F = 0.94, where the Airy pattern does not apply, and its 256 µm window clipped 4 % of the power.
    The ring metric is now shown only for F < 0.1, and the preset uses a 1024 µm window (power 0.9956).
    Both are covered by a front-end regression test.

15. **Front-end test locators.** Streamlit selectboxes are ARIA comboboxes. The browser tests select by
    role and name (`get_by_role("combobox", name=...)`) instead of by visible text, which matched the
    wrong element.
