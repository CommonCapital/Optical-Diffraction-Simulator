"""Quick analytic validation suite (a few seconds).

Each check propagates a field with one method and compares it with a closed-form
or independent result.  Used by the Streamlit app, ``python -m optics --validate``
and the tests.  Tolerances are the project's acceptance criteria where the manual
gives one, otherwise conservative bounds well above the measured errors.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from . import analytic, aperture, metrics, source
from .grid import Grid
from .propagation import (
    angular_spectrum,
    fraunhofer_fft,
    fresnel_direct,
    fresnel_fft,
)
from .zernike import phase_screen

WL = 532e-9


@dataclass
class CheckResult:
    """Outcome of one validation check."""

    name: str
    method: str
    reference: str
    metric: str
    value: float
    tolerance: float
    passed: bool
    runtime_s: float

    def as_dict(self) -> dict:
        return asdict(self)


def _airy_benchmark() -> tuple[float, str]:
    g = Grid.square(512, 1e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
    f = fresnel_fft(U0, g, WL, 0.5, pad_to=2048)
    r_ref = analytic.airy_first_dark_radius(100e-6, WL, 0.5)
    return abs(
        metrics.first_ring_radius(f.intensity, f.grid) - r_ref
    ) / r_ref, "first-ring rel. error"


def _airy_profile() -> tuple[float, str]:
    g = Grid.square(512, 1e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
    f = fresnel_fft(U0, g, WL, 0.5, pad_to=2048)
    r = np.sqrt(f.grid.r2())
    sel = r <= 3 * analytic.airy_first_dark_radius(100e-6, WL, 0.5)
    c = f.grid.nx // 2
    Iref = analytic.airy_normalized(analytic.airy_q(r, 50e-6, WL, 0.5))
    return metrics.relative_l2(f.intensity[sel] / f.intensity[c, c], Iref[sel]), "normalised L2"


def _fft_vs_direct() -> tuple[float, str]:
    g = Grid.square(128, 1e-6)
    U0 = aperture.circle(g, 60e-6, supersample=2).astype(complex)
    f = fresnel_fft(U0, g, WL, 0.05, pad_to=256)
    sl = slice(108, 149)
    d = fresnel_direct(U0, g, WL, 0.05, f.grid.x[sl], f.grid.y[sl])
    return metrics.relative_l2(f.U[sl, sl], d.U), "complex L2"


def _rectangle() -> tuple[float, str]:
    g = Grid.square(256, 1e-6)
    wx, wy, z = 40e-6, 80e-6, 1.0
    f = fraunhofer_fft(aperture.rectangle(g, wx, wy).astype(complex), g, WL, z, pad_to=1024)
    Iref = analytic.rectangle_intensity(f.grid.x, f.grid.y, wx, wy, WL, z)
    sel = (np.abs(f.grid.x)[None, :] < 3 * WL * z / wx) & (
        np.abs(f.grid.y)[:, None] < 3 * WL * z / wy
    )
    return metrics.relative_l2(f.intensity[sel], Iref[sel]), "absolute-intensity L2"


def _gaussian() -> tuple[float, str]:
    g = Grid.square(512, 2e-6)
    f = angular_spectrum(source.gaussian(g, 50e-6), g, WL, 0.02, pad_to=1024)
    return metrics.relative_l2(f.U, analytic.gaussian_beam(g.x, g.y, 50e-6, WL, 0.02)), "complex L2"


def _on_axis_rs() -> tuple[float, str]:
    g = Grid.square(400, 1e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
    f = angular_spectrum(U0, g, WL, 5e-3, pad_to=800)
    ref = analytic.circ_on_axis_exact(50e-6, WL, 5e-3)
    return abs(f.intensity[200, 200] - ref) / ref, "on-axis rel. error"


def _defocus() -> tuple[float, str]:
    g = Grid.square(512, 0.25e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4) * phase_screen(g, 50e-6, {4: 0.25})
    f = fresnel_direct(U0, g, WL, 0.5, np.array([0.0]), np.array([0.0]))
    s = np.abs(f.U[0, 0]) ** 2 / (np.pi * (50e-6) ** 2 / (WL * 0.5)) ** 2
    ref = analytic.defocus_on_axis_strehl(0.25, 50e-6, WL, 0.5)
    return abs(s - ref) / ref, "Strehl rel. error"


def _power() -> tuple[float, str]:
    g = Grid.square(256, 1e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
    f = fresnel_fft(U0, g, WL, 0.5, pad_to=1024)
    return abs(metrics.power(f.U, f.grid) / metrics.power(U0, g) - 1), "|P_out/P_in − 1|"


#: (name, method, reference, function, tolerance)
CHECKS: list[tuple[str, str, str, Callable[[], tuple[float, str]], float]] = [
    ("Airy first dark ring", "fresnel_fft", "1.2197 λz/D", _airy_benchmark, 0.03),
    ("Airy profile (r ≤ 3 r₁)", "fresnel_fft", "[2J₁(q)/q]²", _airy_profile, 0.05),
    ("FFT ≡ direct quadrature", "fresnel_fft", "fresnel_direct", _fft_vs_direct, 1e-10),
    ("Rectangle far field", "fraunhofer_fft", "sinc² × sinc²", _rectangle, 2e-3),
    ("Gaussian beam, z = 20 mm", "angular_spectrum", "paraxial Gaussian beam", _gaussian, 1e-3),
    (
        "On-axis intensity, z = 5 mm",
        "angular_spectrum",
        "exact Rayleigh–Sommerfeld",
        _on_axis_rs,
        0.01,
    ),
    ("Defocus 0.25 waves RMS", "fresnel_direct", "sinc²(α/2) Strehl", _defocus, 2e-3),
    ("Power conservation", "fresnel_fft", "Parseval", _power, 1e-10),
]


def run_validation() -> list[CheckResult]:
    """Run every check in :data:`CHECKS` and return the results."""
    out = []
    for name, method, ref, fn, tol in CHECKS:
        t0 = time.perf_counter()
        value, metric = fn()
        out.append(
            CheckResult(
                name,
                method,
                ref,
                metric,
                float(value),
                tol,
                bool(value < tol),
                time.perf_counter() - t0,
            )
        )
    return out
