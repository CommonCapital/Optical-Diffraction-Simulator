"""Uniform Cartesian sampling grids.

Conventions
-----------
* All lengths are in metres (SI).
* 2D arrays are indexed ``[y, x]`` (row = y, column = x).
* The physical origin sits at index ``n // 2`` along each axis, so that
  ``x[j] = (j - nx // 2) * dx``.  This matches ``numpy.fft.fftshift`` ordering,
  which lets centred FFTs be written as ``fftshift(fft2(ifftshift(U)))``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """A uniform 2D grid of ``ny`` rows by ``nx`` columns.

    Parameters
    ----------
    nx, ny : int
        Number of samples along x and y.
    dx, dy : float
        Sample spacing along x and y [m].
    """

    nx: int
    ny: int
    dx: float
    dy: float

    def __post_init__(self) -> None:
        if self.nx < 1 or self.ny < 1:
            raise ValueError("grid must have at least one sample per axis")
        if self.dx <= 0 or self.dy <= 0:
            raise ValueError("grid spacing must be positive")

    @classmethod
    def square(cls, n: int, d: float) -> Grid:
        """Square grid with ``n x n`` samples and spacing ``d`` [m]."""
        return cls(int(n), int(n), float(d), float(d))

    # ------------------------------------------------------------------ axes
    @property
    def shape(self) -> tuple[int, int]:
        """Array shape ``(ny, nx)``."""
        return (self.ny, self.nx)

    @property
    def x(self) -> np.ndarray:
        """Sample x coordinates, shape ``(nx,)`` [m]."""
        return (np.arange(self.nx) - self.nx // 2) * self.dx

    @property
    def y(self) -> np.ndarray:
        """Sample y coordinates, shape ``(ny,)`` [m]."""
        return (np.arange(self.ny) - self.ny // 2) * self.dy

    @property
    def fx(self) -> np.ndarray:
        """Centred spatial frequencies along x, shape ``(nx,)`` [1/m]."""
        return (np.arange(self.nx) - self.nx // 2) / (self.nx * self.dx)

    @property
    def fy(self) -> np.ndarray:
        """Centred spatial frequencies along y, shape ``(ny,)`` [1/m]."""
        return (np.arange(self.ny) - self.ny // 2) / (self.ny * self.dy)

    @property
    def width(self) -> float:
        """Physical window width ``nx * dx`` [m]."""
        return self.nx * self.dx

    @property
    def height(self) -> float:
        """Physical window height ``ny * dy`` [m]."""
        return self.ny * self.dy

    @property
    def pixel_area(self) -> float:
        """Area of one sample cell ``dx * dy`` [m^2]."""
        return self.dx * self.dy

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Coordinate arrays ``(X, Y)``, each of shape ``(ny, nx)`` [m]."""
        return np.meshgrid(self.x, self.y)

    def r2(self) -> np.ndarray:
        """Squared radius ``x^2 + y^2`` on the grid, shape ``(ny, nx)`` [m^2]."""
        return self.x[None, :] ** 2 + self.y[:, None] ** 2

    def extent(self, scale: float = 1.0) -> list[float]:
        """``imshow`` extent ``[left, right, bottom, top]`` in units of ``scale``."""
        x, y = self.x, self.y
        return [
            (x[0] - self.dx / 2) / scale,
            (x[-1] + self.dx / 2) / scale,
            (y[0] - self.dy / 2) / scale,
            (y[-1] + self.dy / 2) / scale,
        ]

    def padded(self, nx: int, ny: int | None = None) -> Grid:
        """Grid with the same spacing and ``nx x ny`` samples."""
        ny = nx if ny is None else ny
        return Grid(int(nx), int(ny), self.dx, self.dy)


def pad_field(U: np.ndarray, nx: int, ny: int | None = None) -> np.ndarray:
    """Zero-pad ``U`` (shape ``(ny0, nx0)``) to ``(ny, nx)`` keeping the origin.

    The sample at index ``n0 // 2`` moves to index ``n // 2`` so physical
    coordinates are unchanged.
    """
    ny = nx if ny is None else ny
    ny0, nx0 = U.shape
    if nx < nx0 or ny < ny0:
        raise ValueError("padded size must not be smaller than the field")
    out = np.zeros((ny, nx), dtype=U.dtype)
    oy, ox = ny // 2 - ny0 // 2, nx // 2 - nx0 // 2
    out[oy : oy + ny0, ox : ox + nx0] = U
    return out


def crop_field(U: np.ndarray, nx: int, ny: int | None = None) -> np.ndarray:
    """Inverse of :func:`pad_field`: centred crop of ``U`` to ``(ny, nx)``."""
    ny = nx if ny is None else ny
    ny0, nx0 = U.shape
    if nx > nx0 or ny > ny0:
        raise ValueError("crop size must not be larger than the field")
    oy, ox = ny0 // 2 - ny // 2, nx0 // 2 - nx // 2
    return U[oy : oy + ny, ox : ox + nx]
