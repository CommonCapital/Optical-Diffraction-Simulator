import numpy as np
import pytest

from optics import (
    Grid,
    analytic,
    angular_spectrum,
    aperture,
    fft2c,
    fraunhofer_fft,
    fresnel_direct,
    fresnel_fft,
    ifft2c,
    metrics,
    propagate,
    rayleigh_sommerfeld_direct,
    source,
)
from optics.propagation import fresnel_direct_bruteforce

WL = 532e-9


@pytest.fixture(scope="module")
def benchmark_field():
    """The manual's first benchmark: D = 100 um, z = 0.5 m, N = 512, dx = 1 um."""
    g = Grid.square(512, 1e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
    return U0, g, fresnel_fft(U0, g, WL, 0.5, pad_to=2048)


# ------------------------------------------------------------------ FFT core
def test_fft2c_gaussian_matches_continuous_ft():
    g = Grid.square(128, 0.05)
    U = np.exp(-np.pi * g.r2())
    F = fft2c(U, g.dx, g.dy)
    fg = Grid.square(128, 1 / (128 * 0.05))
    assert np.allclose(F, np.exp(-np.pi * fg.r2()), atol=1e-12)
    back = ifft2c(F, fg.dx, fg.dy)
    assert np.allclose(back, U, atol=1e-12)


# ------------------------------------------------------- Fresnel references
def test_separable_direct_equals_bruteforce():
    g = Grid.square(32, 2e-6)
    U0 = aperture.circle(g, 30e-6).astype(complex) * source.gaussian(g, 20e-6)
    xo = np.linspace(-200e-6, 200e-6, 7)
    yo = np.linspace(-150e-6, 150e-6, 5)
    fast = fresnel_direct(U0, g, WL, 0.01, xo, yo).U
    slow = fresnel_direct_bruteforce(U0, g, WL, 0.01, xo, yo)
    assert metrics.relative_l2(fast, slow) < 1e-12


@pytest.mark.parametrize("z", [0.005, 0.05, 0.5])
def test_fresnel_fft_equals_direct_quadrature(z):
    """Single-FFT Fresnel is the same Riemann sum as direct quadrature at its output points."""
    g = Grid.square(128, 1e-6)
    U0 = aperture.circle(g, 60e-6, supersample=2).astype(complex)
    f = fresnel_fft(U0, g, WL, z, pad_to=256)
    sl = slice(128 - 20, 128 + 20)
    d = fresnel_direct(U0, g, WL, z, f.grid.x[sl], f.grid.y[sl])
    assert metrics.relative_l2(f.U[sl, sl], d.U) < 1e-10


def test_fresnel_output_spacing():
    g = Grid.square(512, 1e-6)
    f = fresnel_fft(np.ones(g.shape, complex), g, WL, 0.5)
    assert f.grid.dx == pytest.approx(WL * 0.5 / (512 * 1e-6))
    assert f.grid.dx == pytest.approx(0.520e-3, rel=1e-3)


def test_fresnel_fft_conserves_power(benchmark_field):
    U0, g, f = benchmark_field
    assert metrics.power(f.U, f.grid) == pytest.approx(metrics.power(U0, g), rel=1e-12)


# -------------------------------------------------------- analytic far fields
def test_airy_benchmark_ring_and_profile(benchmark_field):
    U0, g, f = benchmark_field
    r_ref = analytic.airy_first_dark_radius(100e-6, WL, 0.5)
    assert r_ref == pytest.approx(3.25e-3, rel=0.01)
    r_num = metrics.first_ring_radius(f.intensity, f.grid)
    assert abs(r_num - r_ref) / r_ref < 0.03
    r = np.sqrt(f.grid.r2())
    sel = r <= 3 * r_ref
    In = f.intensity / f.intensity[1024, 1024]
    Iref = analytic.airy_normalized(analytic.airy_q(r, 50e-6, WL, 0.5))
    assert metrics.relative_l2(In[sel], Iref[sel]) < 0.05


def test_airy_absolute_peak(benchmark_field):
    _, _, f = benchmark_field
    peak_ref = (np.pi * (50e-6) ** 2 / (WL * 0.5)) ** 2
    assert f.intensity[1024, 1024] == pytest.approx(peak_ref, rel=1e-3)


def test_rectangle_far_field_sinc():
    g = Grid.square(256, 1e-6)
    wx, wy, z = 40e-6, 80e-6, 1.0
    U0 = aperture.rectangle(g, wx, wy).astype(complex)
    f = fraunhofer_fft(U0, g, WL, z, pad_to=1024)
    Iref = analytic.rectangle_intensity(f.grid.x, f.grid.y, wx, wy, WL, z)
    sel = (np.abs(f.grid.x)[None, :] < 3 * WL * z / wx) & (
        np.abs(f.grid.y)[:, None] < 3 * WL * z / wy
    )
    assert metrics.relative_l2(f.intensity[sel], Iref[sel]) < 2e-3
    x1 = metrics.first_minimum(f.grid.x[512:], f.intensity[512, 512:])
    assert x1 == pytest.approx(WL * z / wx, rel=0.01)


def test_slit_profile_normalized_sinc():
    """Narrow in x, long in y: the x profile follows sinc^2(w x / (lambda z))."""
    g = Grid(512, 64, 1e-6, 1e-6)
    w, z = 30e-6, 0.8
    f = fraunhofer_fft(aperture.slit(g, w).astype(complex), g, WL, z, pad_to=2048)
    x, I = metrics.central_profile(f.intensity, f.grid, "x")
    sel = np.abs(x) < 3 * WL * z / w
    assert metrics.relative_l2(I[sel] / I.max(), analytic.slit_normalized(x[sel], w, WL, z)) < 2e-3


def test_circular_symmetry(benchmark_field):
    _, _, f = benchmark_field
    I = f.intensity
    c = 1024
    # mirror about the origin column/row (index n//2)
    assert np.allclose(I[c, c + 1 : c + 400], I[c, c - 1 : c - 400 : -1], rtol=1e-9, atol=0)
    assert np.allclose(I[c, c - 400 : c + 400], I[c - 400 : c + 400, c], rtol=1e-9, atol=0)


def test_airy_error_decreases_with_refinement():
    """With an anti-aliased aperture the error falls monotonically under refinement.

    (A binary staircase circle does not: its open area fluctuates with dx.)
    """
    errs = []
    for dx in [4e-6, 2e-6, 1e-6]:
        n = int(256e-6 / dx)
        g = Grid.square(n, dx)
        U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
        f = fresnel_fft(U0, g, WL, 0.5, pad_to=int(2048e-6 / dx))
        r = np.sqrt(f.grid.r2())
        Iref = analytic.airy_intensity(r, 50e-6, WL, 0.5)
        sel = r < 3 * analytic.airy_first_dark_radius(100e-6, WL, 0.5)
        errs.append(metrics.relative_l2(f.intensity[sel], Iref[sel]))
    assert errs[0] > errs[1] > errs[2]


def test_fraunhofer_vs_fresnel_regimes():
    g = Grid.square(256, 1e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
    for z, expect_close in [(2.0, True), (0.005, False)]:
        a = fresnel_fft(U0, g, WL, z, pad_to=1024).intensity
        b = fraunhofer_fft(U0, g, WL, z, pad_to=1024).intensity
        err = metrics.relative_l2(b, a)
        assert (err < 0.01) == expect_close


# ---------------------------------------------------------- angular spectrum
def test_asm_zero_distance_identity():
    g = Grid.square(64, 1e-6)
    U0 = aperture.circle(g, 30e-6).astype(complex) * source.plane_wave(g, WL, angle_x=0.05)
    assert np.allclose(angular_spectrum(U0, g, WL, 0.0).U, U0, atol=1e-13)


def test_asm_gaussian_beam():
    g = Grid.square(512, 2e-6)
    w0, z = 50e-6, 0.02
    f = angular_spectrum(source.gaussian(g, w0), g, WL, z, pad_to=1024)
    ref = analytic.gaussian_beam(g.x, g.y, w0, WL, z)
    assert metrics.relative_l2(f.U, ref) < 1e-3


def test_asm_conserves_propagating_power():
    g = Grid.square(256, 1e-6)
    U0 = source.gaussian(g, 20e-6)
    f = angular_spectrum(U0, g, WL, 1e-3, pad_to=512, crop=False)
    assert metrics.power(f.U, f.grid) == pytest.approx(metrics.power(U0, g), rel=1e-9)


def test_asm_evanescent_decay():
    """A grating with period < lambda produces only evanescent orders."""
    g = Grid.square(64, 0.1e-6)
    period = 0.4e-6  # < 532 nm
    U0 = np.cos(2 * np.pi * g.x / period)[None, :] * np.ones((64, 1)) + 0j
    f = angular_spectrum(U0, g, WL, 2e-6)
    kappa = 2 * np.pi * np.sqrt((1 / period) ** 2 - (1 / WL) ** 2)
    ratio = np.abs(f.U).max() / np.abs(U0).max()
    assert ratio == pytest.approx(np.exp(-kappa * 2e-6), rel=1e-6)


@pytest.mark.parametrize("z", [2e-3, 5e-3])
def test_asm_on_axis_matches_exact_rayleigh_sommerfeld(z):
    g = Grid.square(400, 1e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
    f = angular_spectrum(U0, g, WL, z, pad_to=800)
    ref = analytic.circ_on_axis_exact(50e-6, WL, z)
    assert f.intensity[200, 200] == pytest.approx(ref, rel=0.01)


def test_band_limited_asm_fixes_long_distance():
    g = Grid.square(400, 1e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
    z = 0.02
    ref = analytic.circ_on_axis_exact(50e-6, WL, z)
    plain = angular_spectrum(U0, g, WL, z, pad_to=800).intensity[200, 200]
    bl = angular_spectrum(U0, g, WL, z, pad_to=800, band_limit=True).intensity[200, 200]
    assert abs(bl - ref) / ref < abs(plain - ref) / ref
    assert abs(bl - ref) / ref < 0.03


def test_asm_matches_rayleigh_sommerfeld_quadrature():
    g = Grid.square(128, 0.5e-6)
    U0 = aperture.circle(g, 30e-6, supersample=4).astype(complex)
    z = 50e-6
    f = angular_spectrum(U0, g, WL, z, pad_to=512)
    idx = np.arange(64 - 30, 64 + 31, 6)
    rs = rayleigh_sommerfeld_direct(U0, g, WL, z, g.x[idx], np.array([0.0]))
    assert metrics.relative_l2(f.U[64, idx], rs[0]) < 0.02


def test_propagate_dispatch_and_errors():
    g = Grid.square(32, 1e-6)
    U0 = np.ones(g.shape, complex)
    assert propagate(U0, g, WL, 0.1, "fraunhofer_fft").method == "fraunhofer_fft"
    with pytest.raises(ValueError):
        propagate(U0, g, WL, 0.1, "nope")
    with pytest.raises(ValueError):
        fresnel_fft(U0, g, WL, 0.0)
