"""Error metrics and pattern measurements."""

from __future__ import annotations

import numpy as np

from .grid import Grid


def relative_l2(u: np.ndarray, ref: np.ndarray) -> float:
    """``||u - ref||_2 / ||ref||_2``."""
    den = np.linalg.norm(np.ravel(ref))
    if den == 0:
        raise ValueError("reference has zero norm; use an absolute error instead")
    return float(np.linalg.norm(np.ravel(u) - np.ravel(ref)) / den)


def max_abs_error(u: np.ndarray, ref: np.ndarray) -> float:
    """``max |u - ref|`` (use near zeros where relative error is meaningless)."""
    return float(np.max(np.abs(np.asarray(u) - np.asarray(ref))))


def radial_average(
    I: np.ndarray, grid: Grid, dr: float | None = None, r_max: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthal average of ``I`` about the grid origin.

    Returns ``(r_centres, mean)``; empty bins are dropped.
    """
    dr = min(grid.dx, grid.dy) if dr is None else dr
    r = np.sqrt(grid.r2()).ravel()
    r_max = r.max() if r_max is None else r_max
    edges = np.arange(0, r_max + dr, dr)
    idx = np.digitize(r, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    sums = np.bincount(idx[ok], weights=np.ravel(I)[ok], minlength=len(edges) - 1)
    counts = np.bincount(idx[ok], minlength=len(edges) - 1)
    keep = counts > 0
    centres = 0.5 * (edges[:-1] + edges[1:])
    return centres[keep], sums[keep] / counts[keep]


def central_profile(I: np.ndarray, grid: Grid, axis: str = "x") -> tuple[np.ndarray, np.ndarray]:
    """Line through the origin: ``(x, I[ny//2, :])`` or ``(y, I[:, nx//2])``."""
    if axis == "x":
        return grid.x, I[grid.ny // 2, :]
    return grid.y, I[:, grid.nx // 2]


def first_minimum(r: np.ndarray, I: np.ndarray, method: str = "spline") -> float:
    """Position of the first local minimum of a profile starting at its peak.

    ``r`` must be increasing from the central maximum.  The discrete minimum
    is refined either by a parabola through its three samples
    (``method="parabola"``) or by minimising a cubic spline through the
    nine nearest samples (``method="spline"``, default).  Near a dark ring
    ``I ~ (r - r0)^2`` but the neighbouring lobes are asymmetric, so the
    parabola is biased when the ring is sampled by only a few points; the
    spline reduces that bias by about an order of magnitude.
    Returns ``nan`` if no interior minimum exists.
    """
    r = np.asarray(r, dtype=float)
    I = np.asarray(I, dtype=float)
    for i in range(1, len(I) - 1):
        if I[i] <= I[i - 1] and I[i] < I[i + 1]:
            y0, y1, y2 = I[i - 1], I[i], I[i + 1]
            den = y0 - 2 * y1 + y2
            shift = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            r_par = float(r[i] + shift * (r[i + 1] - r[i]))
            if method == "parabola":
                return r_par
            from scipy.interpolate import CubicSpline
            from scipy.optimize import minimize_scalar

            lo, hi = max(i - 4, 0), min(i + 5, len(I))
            cs = CubicSpline(r[lo:hi], I[lo:hi])
            res = minimize_scalar(
                cs,
                bounds=(r[i - 1], r[i + 1]),
                method="bounded",
                options={"xatol": 1e-6 * (r[i + 1] - r[i])},
            )
            return float(res.x) if res.success else r_par
    return float("nan")


def first_ring_radius(field_I: np.ndarray, grid: Grid) -> float:
    """First dark-ring radius from the +x and +y half-profiles (mean of both)."""
    cx, cy = grid.nx // 2, grid.ny // 2
    rx = first_minimum(grid.x[cx:], field_I[cy, cx:])
    ry = first_minimum(grid.y[cy:], field_I[cy:, cx])
    vals = [v for v in (rx, ry) if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def power(U: np.ndarray, grid: Grid) -> float:
    """``sum |U|^2 dx dy``."""
    return float(np.sum(np.abs(U) ** 2) * grid.pixel_area)


def second_moment_radius(I: np.ndarray, grid: Grid) -> float:
    """``sqrt(2 <x^2>)`` style 1/e^2 radius estimate ``w = 2 sqrt(<x^2>)``.

    For a Gaussian ``exp(-2 r^2/w^2)`` intensity this returns ``w``.
    """
    p = I / I.sum()
    x2 = np.sum(p * grid.x[None, :] ** 2)
    return float(2 * np.sqrt(x2))
