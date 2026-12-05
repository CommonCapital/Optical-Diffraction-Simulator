"""Aperture transmission functions sampled on a :class:`~optics.grid.Grid`.

Every function returns a real array of shape ``(ny, nx)`` with values in
``[0, 1]``.  A value is the fraction of the sample cell that is open, so
edge pixels can be grey when anti-aliasing is used.  Lengths are in metres.
"""

from __future__ import annotations

import numpy as np

from .grid import Grid


def _interval_overlap(c: np.ndarray, d: float, lo: float, hi: float) -> np.ndarray:
    """Fraction of each cell ``[c - d/2, c + d/2]`` that lies inside ``[lo, hi]``."""
    left = np.maximum(c - d / 2, lo)
    right = np.minimum(c + d / 2, hi)
    frac = np.clip((right - left) / d, 0.0, 1.0)
    # remove round-off so fully open/closed cells are exactly 1/0
    frac[np.isclose(frac, 1.0, rtol=0, atol=1e-9)] = 1.0
    frac[frac < 1e-12] = 0.0
    return frac


def rectangle(
    grid: Grid,
    width_x: float,
    width_y: float,
    center: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Rectangular opening of size ``width_x x width_y`` [m].

    Uses the exact cell-overlap fraction, so the integrated open area equals
    ``width_x * width_y`` whenever the rectangle fits inside the window.
    """
    cx, cy = center
    fx = _interval_overlap(grid.x, grid.dx, cx - width_x / 2, cx + width_x / 2)
    fy = _interval_overlap(grid.y, grid.dy, cy - width_y / 2, cy + width_y / 2)
    return fy[:, None] * fx[None, :]


def slit(grid: Grid, width: float, axis: str = "x", center: float = 0.0) -> np.ndarray:
    """Slit of ``width`` [m] across ``axis``; open along the full other axis.

    ``axis='x'`` means the slit is narrow in x and diffracts along x.
    """
    if axis == "x":
        return rectangle(grid, width, np.inf, (center, 0.0))
    if axis == "y":
        return rectangle(grid, np.inf, width, (0.0, center))
    raise ValueError("axis must be 'x' or 'y'")


def circle(
    grid: Grid,
    diameter: float,
    center: tuple[float, float] = (0.0, 0.0),
    supersample: int = 1,
) -> np.ndarray:
    """Circular opening of ``diameter`` [m].

    Parameters
    ----------
    supersample : int
        ``1`` gives a binary mask (cell centre inside the circle).  ``s > 1``
        averages an ``s x s`` sub-grid per cell, which approximates the open
        area fraction and reduces staircase error.
    """
    if supersample < 1:
        raise ValueError("supersample must be >= 1")
    r2max = (diameter / 2) ** 2
    cx, cy = center
    offs = (np.arange(supersample) + 0.5) / supersample - 0.5
    out = np.zeros(grid.shape)
    xs = grid.x - cx
    ys = grid.y - cy
    for oy in offs:
        yy = (ys + oy * grid.dy)[:, None] ** 2
        for ox in offs:
            xx = (xs + ox * grid.dx)[None, :] ** 2
            out += (xx + yy) <= r2max
    return out / supersample**2


def annulus(
    grid: Grid,
    outer_diameter: float,
    inner_diameter: float,
    center: tuple[float, float] = (0.0, 0.0),
    supersample: int = 1,
) -> np.ndarray:
    """Annular opening between ``inner_diameter`` and ``outer_diameter`` [m]."""
    if inner_diameter >= outer_diameter:
        raise ValueError("inner diameter must be smaller than outer diameter")
    return circle(grid, outer_diameter, center, supersample) - circle(
        grid, inner_diameter, center, supersample
    )


def open_area(mask: np.ndarray, grid: Grid) -> float:
    """Integrated open area of a transmission mask [m^2]."""
    return float(np.sum(mask) * grid.pixel_area)


def from_config(grid: Grid, cfg: dict) -> np.ndarray:
    """Build an aperture from a config dictionary (see ``configs/*.yaml``)."""
    kind = cfg["type"]
    if kind == "circle":
        return circle(
            grid, cfg["diameter"], tuple(cfg.get("center", (0, 0))), int(cfg.get("supersample", 1))
        )
    if kind == "annulus":
        return annulus(
            grid,
            cfg["outer_diameter"],
            cfg["inner_diameter"],
            tuple(cfg.get("center", (0, 0))),
            int(cfg.get("supersample", 1)),
        )
    if kind == "rectangle":
        return rectangle(grid, cfg["width_x"], cfg["width_y"], tuple(cfg.get("center", (0, 0))))
    if kind == "slit":
        return slit(grid, cfg["width"], cfg.get("axis", "x"))
    if kind == "none":
        return np.ones(grid.shape)
    raise ValueError(f"unknown aperture type {kind!r}")
