"""Monochromatic scalar illumination fields.

Each function returns a complex128 array of shape ``(ny, nx)``: the incident
field in the aperture plane (z = 0), before multiplication by the aperture.
"""

from __future__ import annotations

import numpy as np

from .grid import Grid


def plane_wave(
    grid: Grid,
    wavelength: float,
    amplitude: float = 1.0,
    angle_x: float = 0.0,
    angle_y: float = 0.0,
) -> np.ndarray:
    """Plane wave ``A exp[ik(x sin(ax) + y sin(ay))]``.

    ``angle_x`` / ``angle_y`` are the propagation-direction tilts [rad].
    """
    k = 2 * np.pi / wavelength
    px = np.exp(1j * k * np.sin(angle_x) * grid.x)
    py = np.exp(1j * k * np.sin(angle_y) * grid.y)
    return amplitude * (py[:, None] * px[None, :])


def gaussian(
    grid: Grid,
    waist: float,
    amplitude: float = 1.0,
    center: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Gaussian beam at its waist: ``A exp(-r^2 / w0^2)`` with flat phase.

    ``waist`` is the 1/e^2 intensity radius w0 [m].
    """
    cx, cy = center
    r2 = (grid.x[None, :] - cx) ** 2 + (grid.y[:, None] - cy) ** 2
    return (amplitude * np.exp(-r2 / waist**2)).astype(np.complex128)


def from_config(grid: Grid, wavelength: float, cfg: dict) -> np.ndarray:
    """Build a source from a config dictionary."""
    kind = cfg.get("type", "plane_wave")
    amp = float(cfg.get("amplitude", 1.0))
    if kind == "plane_wave":
        return plane_wave(
            grid, wavelength, amp, float(cfg.get("angle_x", 0.0)), float(cfg.get("angle_y", 0.0))
        )
    if kind == "gaussian":
        return gaussian(grid, float(cfg["waist"]), amp, tuple(cfg.get("center", (0, 0))))
    raise ValueError(f"unknown source type {kind!r}")
