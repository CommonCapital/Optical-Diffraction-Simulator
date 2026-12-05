"""Scalar diffraction propagators.

All propagators take an input field ``U0`` sampled on ``grid`` at z = 0 (the
incident field already multiplied by the aperture) and return a
:class:`Field` at distance ``z`` [m].  Time dependence ``exp(-i w t)`` is
implied, so a forward-travelling plane wave is ``exp(+ikz)``.

Methods
-------
``fresnel_direct``
    Direct quadrature of the Fresnel integral (slow reference).  Because the
    Fresnel kernel factorises in x and y the 2D sum is evaluated exactly as
    two matrix products, so it is usable on moderate grids.
``fresnel_fft``
    Single-FFT Fresnel transform.  Output spacing is ``lambda z / (N dx)``.
``fraunhofer_fft``
    Far-field (Fraunhofer) transform: like ``fresnel_fft`` but without the
    input quadratic phase.  Valid only when the Fresnel number is small.
``angular_spectrum``
    Exact scalar (Rayleigh-Sommerfeld) propagation via the transfer function
    ``H = exp(i z sqrt(k^2 - kx^2 - ky^2))``.  Output grid equals the input
    grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import Grid, crop_field, pad_field


@dataclass
class Field:
    """Complex field ``U`` [arb. amplitude units] on ``grid`` at distance ``z``."""

    U: np.ndarray
    grid: Grid
    wavelength: float
    z: float
    method: str
    info: dict = field(default_factory=dict)

    @property
    def intensity(self) -> np.ndarray:
        """``|U|^2`` (proportional to irradiance)."""
        return np.abs(self.U) ** 2

    @property
    def phase(self) -> np.ndarray:
        """``arg(U)`` in ``(-pi, pi]``."""
        return np.angle(self.U)

    def power(self) -> float:
        """Integrated ``sum |U|^2 dx dy``."""
        return float(np.sum(self.intensity) * self.grid.pixel_area)


# --------------------------------------------------------------- FFT helpers
def fft2c(U: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Centred continuous-FT approximation ``int U exp(-i2pi(fx x + fy y)) dx dy``.

    Input and output are in centred (index n//2 = origin) ordering.
    """
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(U))) * (dx * dy)


def ifft2c(F: np.ndarray, dfx: float, dfy: float) -> np.ndarray:
    """Inverse of :func:`fft2c` given frequency spacings ``dfx, dfy`` [1/m]."""
    n = F.shape[0] * F.shape[1]
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(F))) * (n * dfx * dfy)


def _maybe_pad(U0: np.ndarray, grid: Grid, pad_to: int | None) -> tuple[np.ndarray, Grid]:
    if pad_to is None or (pad_to <= grid.nx and pad_to <= grid.ny):
        return U0, grid
    nx, ny = max(pad_to, grid.nx), max(pad_to, grid.ny)
    return pad_field(U0, nx, ny), grid.padded(nx, ny)


# ---------------------------------------------------------- Fresnel family
def _fft_fresnel_core(
    U0: np.ndarray,
    grid: Grid,
    wavelength: float,
    z: float,
    pad_to: int | None,
    input_chirp: bool,
    method: str,
) -> Field:
    if z <= 0:
        raise ValueError("Fresnel/Fraunhofer FFT propagation requires z > 0")
    k = 2 * np.pi / wavelength
    U, g = _maybe_pad(np.asarray(U0, dtype=np.complex128), grid, pad_to)
    if input_chirp:
        cx = np.exp(1j * k * g.x**2 / (2 * z))
        cy = np.exp(1j * k * g.y**2 / (2 * z))
        U = U * (cy[:, None] * cx[None, :])
    F = fft2c(U, g.dx, g.dy)
    out = Grid(g.nx, g.ny, wavelength * z / (g.nx * g.dx), wavelength * z / (g.ny * g.dy))
    ox = np.exp(1j * k * out.x**2 / (2 * z))
    oy = np.exp(1j * k * out.y**2 / (2 * z))
    pref = np.exp(1j * k * z) / (1j * wavelength * z)
    F *= pref * (oy[:, None] * ox[None, :])
    return Field(F, out, wavelength, z, method, {"input_grid": g, "pad_to": pad_to})


def fresnel_fft(U0, grid: Grid, wavelength: float, z: float, pad_to: int | None = None) -> Field:
    """Single-FFT Fresnel propagation.

    ``U(x,y) = e^{ikz}/(i lambda z) e^{ik(x^2+y^2)/2z}
    FT{U0 e^{ik(xi^2+eta^2)/2z}}(x/(lambda z), y/(lambda z))``.

    Parameters
    ----------
    pad_to : int, optional
        Zero-pad the input to ``pad_to x pad_to`` samples before the FFT.  This
        refines the output sample spacing ``lambda z / (N dx)`` but does not add
        physical resolution.
    """
    return _fft_fresnel_core(U0, grid, wavelength, z, pad_to, True, "fresnel_fft")


def fraunhofer_fft(U0, grid: Grid, wavelength: float, z: float, pad_to: int | None = None) -> Field:
    """Far-field (Fraunhofer) propagation; valid for Fresnel number ``a^2/(lambda z) << 1``."""
    return _fft_fresnel_core(U0, grid, wavelength, z, pad_to, False, "fraunhofer_fft")


def fresnel_direct(
    U0,
    grid: Grid,
    wavelength: float,
    z: float,
    x_out: np.ndarray | None = None,
    y_out: np.ndarray | None = None,
) -> Field:
    """Direct quadrature of the Fresnel integral at arbitrary output points.

    ``U(x,y) = e^{ikz}/(i lambda z) sum_{eta,xi} U0 e^{ik[(x-xi)^2+(y-eta)^2]/2z} dx dy``.

    The kernel is separable, so the double sum is computed as
    ``Ky @ U0 @ Kx.T`` without any FFT; the result is the same Riemann sum as
    the brute-force four-fold loop, at ``O(Nout * Nin^2)`` cost.

    ``x_out`` / ``y_out`` must be uniformly spaced if the result is to be
    wrapped in a :class:`Field` grid; otherwise ``Field.grid`` describes only
    their count and the first spacing.
    """
    if z <= 0:
        raise ValueError("Fresnel propagation requires z > 0")
    k = 2 * np.pi / wavelength
    x_out = grid.x if x_out is None else np.asarray(x_out, dtype=float)
    y_out = grid.y if y_out is None else np.asarray(y_out, dtype=float)
    Kx = np.exp(1j * k * (x_out[:, None] - grid.x[None, :]) ** 2 / (2 * z))
    Ky = np.exp(1j * k * (y_out[:, None] - grid.y[None, :]) ** 2 / (2 * z))
    U = Ky @ np.asarray(U0, dtype=np.complex128) @ Kx.T
    U *= np.exp(1j * k * z) / (1j * wavelength * z) * grid.pixel_area
    dxo = float(x_out[1] - x_out[0]) if x_out.size > 1 else grid.dx
    dyo = float(y_out[1] - y_out[0]) if y_out.size > 1 else grid.dy
    out = Grid(x_out.size, y_out.size, abs(dxo), abs(dyo))
    return Field(U, out, wavelength, z, "fresnel_direct", {"x": x_out, "y": y_out})


def fresnel_direct_bruteforce(
    U0, grid: Grid, wavelength: float, z: float, x_out: np.ndarray, y_out: np.ndarray
) -> np.ndarray:
    """Literal four-fold Fresnel sum (tiny grids only; used to test the fast form)."""
    k = 2 * np.pi / wavelength
    X, Y = grid.mesh()
    out = np.empty((len(y_out), len(x_out)), dtype=np.complex128)
    for i, yo in enumerate(y_out):
        for j, xo in enumerate(x_out):
            ker = np.exp(1j * k * ((xo - X) ** 2 + (yo - Y) ** 2) / (2 * z))
            out[i, j] = np.sum(U0 * ker)
    return out * np.exp(1j * k * z) / (1j * wavelength * z) * grid.pixel_area


def rayleigh_sommerfeld_direct(
    U0,
    grid: Grid,
    wavelength: float,
    z: float,
    x_out: np.ndarray,
    y_out: np.ndarray,
    chunk: int = 64,
) -> np.ndarray:
    """Direct quadrature of the first Rayleigh-Sommerfeld integral.

    ``U(x,y) = sum U0 (z / 2pi) e^{ikr} / r^2 (1/r - ik) dx dy`` with
    ``r = sqrt((x-xi)^2 + (y-eta)^2 + z^2)``.  Non-paraxial; this is the exact
    reference for :func:`angular_spectrum`.  Cost ``O(Nout * Nin)``.
    Returns an array of shape ``(len(y_out), len(x_out))``.
    """
    k = 2 * np.pi / wavelength
    U0 = np.asarray(U0, dtype=np.complex128)
    nz = np.nonzero(np.abs(U0) > 0)
    src = U0[nz]
    xs = grid.x[nz[1]]
    ys = grid.y[nz[0]]
    pts = np.array([(yo, xo) for yo in y_out for xo in x_out])
    out = np.empty(len(pts), dtype=np.complex128)
    for s in range(0, len(pts), chunk):
        p = pts[s : s + chunk]
        r = np.sqrt((p[:, 1:2] - xs[None, :]) ** 2 + (p[:, 0:1] - ys[None, :]) ** 2 + z**2)
        h = z / (2 * np.pi) * np.exp(1j * k * r) / r**2 * (1 / r - 1j * k)
        out[s : s + chunk] = h @ src
    return out.reshape(len(y_out), len(x_out)) * grid.pixel_area


# ----------------------------------------------------------- angular spectrum
def angular_spectrum_transfer(
    grid: Grid, wavelength: float, z: float, band_limit: bool = False
) -> np.ndarray:
    """Transfer function ``H(fx, fy)`` in FFT (unshifted) ordering.

    Evanescent components use ``kz = i sqrt(kx^2 + ky^2 - k^2)`` and so decay
    as ``exp(-|kz| z)`` for ``z > 0``.  With ``band_limit=True`` the
    band-limited ASM of Matsushima & Shimobaba (2009) zeroes frequencies whose
    transfer-function phase would be undersampled.
    """
    k = 2 * np.pi / wavelength
    fx = np.fft.fftfreq(grid.nx, grid.dx)
    fy = np.fft.fftfreq(grid.ny, grid.dy)
    kz2 = k**2 - (2 * np.pi) ** 2 * (fx[None, :] ** 2 + fy[:, None] ** 2)
    kz = np.sqrt(kz2.astype(np.complex128))
    H = np.exp(1j * kz * z)
    if band_limit and z != 0:
        dfx, dfy = 1 / (grid.nx * grid.dx), 1 / (grid.ny * grid.dy)
        fxl = 1 / (wavelength * np.sqrt((2 * dfx * abs(z)) ** 2 + 1))
        fyl = 1 / (wavelength * np.sqrt((2 * dfy * abs(z)) ** 2 + 1))
        H *= (np.abs(fx)[None, :] < fxl) & (np.abs(fy)[:, None] < fyl)
    return H


def angular_spectrum(
    U0,
    grid: Grid,
    wavelength: float,
    z: float,
    pad_to: int | None = None,
    band_limit: bool = False,
    crop: bool = True,
) -> Field:
    """Angular-spectrum propagation (exact scalar diffraction).

    The FFT makes the convolution circular: energy leaving the window wraps
    around.  Pad (``pad_to``) so that the physical window exceeds the
    diffracted spot.  With ``crop=True`` the result is cropped back to
    ``grid``.
    """
    U, g = _maybe_pad(np.asarray(U0, dtype=np.complex128), grid, pad_to)
    H = angular_spectrum_transfer(g, wavelength, z, band_limit)
    Uz = np.fft.ifft2(np.fft.fft2(U) * H)
    if crop and g is not grid:
        Uz = crop_field(Uz, grid.nx, grid.ny)
        g = grid
    return Field(
        Uz, g, wavelength, z, "angular_spectrum", {"pad_to": pad_to, "band_limit": band_limit}
    )


METHODS = {
    "fresnel_fft": fresnel_fft,
    "fraunhofer_fft": fraunhofer_fft,
    "angular_spectrum": angular_spectrum,
    "fresnel_direct": fresnel_direct,
}


def propagate(
    U0, grid: Grid, wavelength: float, z: float, method: str = "fresnel_fft", **kwargs
) -> Field:
    """Dispatch to a propagator by name (see :data:`METHODS`)."""
    try:
        fn = METHODS[method]
    except KeyError as exc:
        raise ValueError(f"unknown method {method!r}; choose from {list(METHODS)}") from exc
    return fn(U0, grid, wavelength, z, **kwargs)
