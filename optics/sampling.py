"""Sampling diagnostics for FFT propagators.

The key scale is the *critical distance* ``z_c = N dx^2 / lambda`` (for a
square grid of ``N`` samples, after padding).  Two standard results:

* Single-FFT Fresnel: the input chirp ``exp(ik xi^2/2z)`` is Nyquist-sampled
  at the window edge when ``z >= z_c``.  Because the field is zero outside
  the aperture, only the aperture edge matters: with aperture radius ``a``
  the condition relaxes to ``z >= 2 a dx / lambda``.
* Angular spectrum: the transfer-function chirp is Nyquist-sampled at the
  band edge when ``z <= z_c``.  Above that, padding or band-limiting is needed.

See D. Voelz, *Computational Fourier Optics* (SPIE, 2011), ch. 5.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .grid import Grid


@dataclass
class SamplingReport:
    """Summary of sampling conditions for one propagation."""

    critical_distance: float
    fresnel_fft_min_z: float
    fresnel_fft_chirp_ok: bool
    angular_spectrum_chirp_ok: bool
    fresnel_output_spacing: float
    fresnel_number: float | None
    far_field: bool | None

    def as_dict(self) -> dict:
        return asdict(self)


def critical_distance(grid: Grid, wavelength: float) -> float:
    """``z_c = N dx^2 / lambda`` using the x axis (square grids assumed)."""
    return grid.nx * grid.dx**2 / wavelength


def check(
    grid: Grid, wavelength: float, z: float, aperture_radius: float | None = None
) -> SamplingReport:
    """Report which propagators are adequately sampled for this ``(grid, z)``.

    ``grid`` should be the padded grid actually used for the FFT.
    """
    zc = critical_distance(grid, wavelength)
    F = None if aperture_radius is None else aperture_radius**2 / (wavelength * z)
    zmin = zc if aperture_radius is None else 2 * aperture_radius * grid.dx / wavelength
    return SamplingReport(
        critical_distance=zc,
        fresnel_fft_min_z=zmin,
        fresnel_fft_chirp_ok=z >= zmin,
        angular_spectrum_chirp_ok=z <= zc,
        fresnel_output_spacing=wavelength * z / (grid.nx * grid.dx),
        fresnel_number=F,
        far_field=None if F is None else F < 0.1,
    )
