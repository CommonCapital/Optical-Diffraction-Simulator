"""Zernike polynomials (Noll ordering, RMS-normalised) for pupil aberrations."""

from __future__ import annotations

from math import factorial

import numpy as np

from .grid import Grid


def noll_to_nm(j: int) -> tuple[int, int]:
    """Convert Noll index ``j >= 1`` to radial order ``n`` and signed frequency ``m``."""
    if j < 1:
        raise ValueError("Noll index starts at 1")
    n = int((-1 + np.sqrt(8 * (j - 1) + 1)) / 2)
    p = j - n * (n + 1) // 2
    parity = n % 2
    m = ((p + parity) // 2) * 2 - parity
    if m != 0 and j % 2 == 1:
        m = -m  # odd Noll index -> sine term
    return n, m


def radial(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    """Zernike radial polynomial ``R_n^|m|(rho)``."""
    m = abs(m)
    out = np.zeros_like(rho)
    for s in range((n - m) // 2 + 1):
        c = (
            (-1) ** s
            * factorial(n - s)
            / (factorial(s) * factorial((n + m) // 2 - s) * factorial((n - m) // 2 - s))
        )
        out += c * rho ** (n - 2 * s)
    return out


def zernike(j: int, rho: np.ndarray, theta: np.ndarray, clip: bool = True) -> np.ndarray:
    """RMS-normalised Zernike ``Z_j`` on the unit disk.

    With ``clip=True`` the value is zero for ``rho > 1``; with ``clip=False``
    the polynomial is continued outside the disk.
    """
    n, m = noll_to_nm(j)
    norm = np.sqrt(n + 1) if m == 0 else np.sqrt(2 * (n + 1))
    R = radial(n, m, rho)
    ang = np.cos(m * theta) if m >= 0 else np.sin(-m * theta)
    if m == 0:
        ang = 1.0
    Z = norm * R * ang
    return np.where(rho <= 1, Z, 0.0) if clip else Z


def phase_screen(grid: Grid, radius: float, coefficients: dict[int, float]) -> np.ndarray:
    """Pupil transmission ``exp(i 2 pi sum c_j Z_j)``; ``c_j`` in waves RMS.

    The polynomials are *not* clipped at ``rho = 1``: the aperture sets the
    support.  Clipping would give anti-aliased edge pixels (centre just
    outside the disk, partly open) the wrong phase, which biases results.
    """
    X, Y = grid.mesh()
    rho = np.sqrt(X**2 + Y**2) / radius
    theta = np.arctan2(Y, X)
    W = np.zeros(grid.shape)
    for j, c in coefficients.items():
        W += float(c) * zernike(int(j), rho, theta, clip=False)
    return np.exp(2j * np.pi * W)
