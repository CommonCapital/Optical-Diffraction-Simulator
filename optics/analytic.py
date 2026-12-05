"""Closed-form diffraction results used as validation references.

Unit-amplitude normally incident plane-wave illumination is assumed unless
stated otherwise.  Lengths in metres.
"""

from __future__ import annotations

import numpy as np
from scipy.special import j1

#: First zero of the Bessel function J1.
J1_FIRST_ZERO = 3.8317059702075125


def airy_normalized(q: np.ndarray) -> np.ndarray:
    """Normalised Airy pattern ``[2 J1(q) / q]^2`` with value 1 at ``q = 0``."""
    q = np.asarray(q, dtype=float)
    out = np.ones_like(q)
    nz = np.abs(q) > 1e-12
    out[nz] = (2 * j1(q[nz]) / q[nz]) ** 2
    return out


def airy_q(
    r: np.ndarray, radius: float, wavelength: float, z: float, paraxial: bool = True
) -> np.ndarray:
    """Airy argument ``q = k a sin(theta)`` at observation radius ``r``.

    ``paraxial=True`` uses ``sin(theta) ~ r / z`` (consistent with the
    Fresnel/Fraunhofer model); otherwise ``r / sqrt(r^2 + z^2)``.
    """
    k = 2 * np.pi / wavelength
    r = np.asarray(r, dtype=float)
    s = r / z if paraxial else r / np.sqrt(r**2 + z**2)
    return k * radius * s


def airy_intensity(
    r: np.ndarray,
    radius: float,
    wavelength: float,
    z: float,
    amplitude: float = 1.0,
    paraxial: bool = True,
) -> np.ndarray:
    """Absolute far-field intensity of a circular aperture.

    ``I(r) = (A pi a^2 / (lambda z))^2 [2 J1(q)/q]^2``.
    """
    i0 = (amplitude * np.pi * radius**2 / (wavelength * z)) ** 2
    return i0 * airy_normalized(airy_q(r, radius, wavelength, z, paraxial))


def airy_first_dark_radius(
    diameter: float, wavelength: float, z: float, paraxial: bool = True
) -> float:
    """Radius of the first dark ring on a screen at ``z``.

    ``sin(theta) = (j_{1,1}/pi) lambda / D ~ 1.22 lambda / D``.
    Paraxial: ``r = 1.2197 lambda z / D``; otherwise ``r = z tan(theta)``.
    """
    s = J1_FIRST_ZERO / np.pi * wavelength / diameter
    return float(s * z if paraxial else z * np.tan(np.arcsin(s)))


def slit_normalized(x: np.ndarray, width: float, wavelength: float, z: float) -> np.ndarray:
    """Normalised far-field slit pattern ``sinc^2(w sin(theta)/lambda)``, paraxial.

    ``np.sinc`` is the normalised sinc, ``sin(pi u)/(pi u)``.
    """
    return np.sinc(width * np.asarray(x) / (wavelength * z)) ** 2


def rectangle_intensity(
    x: np.ndarray,
    y: np.ndarray,
    wx: float,
    wy: float,
    wavelength: float,
    z: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Absolute far-field intensity of a ``wx x wy`` rectangle on an ``(y, x)`` grid."""
    i0 = (amplitude * wx * wy / (wavelength * z)) ** 2
    return (
        i0
        * slit_normalized(np.asarray(y)[:, None], wy, wavelength, z)
        * slit_normalized(np.asarray(x)[None, :], wx, wavelength, z)
    )


def circ_on_axis_fresnel(radius: float, wavelength: float, z: np.ndarray) -> np.ndarray:
    """On-axis intensity behind a circular aperture, Fresnel approximation.

    ``I(0,0,z) = 4 sin^2(k a^2 / (4 z))``.
    """
    k = 2 * np.pi / wavelength
    return 4 * np.sin(k * radius**2 / (4 * np.asarray(z, dtype=float))) ** 2


def circ_on_axis_exact(radius: float, wavelength: float, z: np.ndarray) -> np.ndarray:
    """Exact on-axis intensity (first Rayleigh-Sommerfeld solution).

    ``U = e^{ikz} - z/sqrt(z^2+a^2) e^{ik sqrt(z^2+a^2)}``.
    """
    k = 2 * np.pi / wavelength
    z = np.asarray(z, dtype=float)
    R = np.sqrt(z**2 + radius**2)
    U = np.exp(1j * k * z) - z / R * np.exp(1j * k * R)
    return np.abs(U) ** 2


def fresnel_number(radius: float, wavelength: float, z: float) -> float:
    """``F = a^2 / (lambda z)``."""
    return float(radius**2 / (wavelength * z))


def gaussian_beam(
    x: np.ndarray, y: np.ndarray, waist: float, wavelength: float, z: float, amplitude: float = 1.0
) -> np.ndarray:
    """Paraxial Gaussian beam field at ``z`` (waist ``w0`` at z = 0), shape ``(ny, nx)``.

    ``U = A (w0/w) exp(-r^2/w^2) exp(i[kz + k r^2/(2R) - psi])``.
    """
    k = 2 * np.pi / wavelength
    zR = np.pi * waist**2 / wavelength
    w = waist * np.sqrt(1 + (z / zR) ** 2)
    psi = np.arctan2(z, zR)
    r2 = np.asarray(x)[None, :] ** 2 + np.asarray(y)[:, None] ** 2
    inv_R = z / (z**2 + zR**2)
    return (
        amplitude * waist / w * np.exp(-r2 / w**2) * np.exp(1j * (k * z + k * r2 * inv_R / 2 - psi))
    )


def defocus_on_axis_strehl(c4: float, radius: float, wavelength: float, z: float) -> float:
    """On-axis intensity / unaberrated far-field peak for Zernike defocus.

    Pupil phase ``2 pi c4 sqrt(3) (2 rho^2 - 1)`` (``c4`` in waves RMS, Noll
    Z4) plus the Fresnel input chirp ``pi F rho^2`` with ``F = a^2/(lambda z)``.
    With ``u = rho^2`` the on-axis integral is ``int_0^1 exp(i alpha u) du``, so
    ``I/I_0 = sinc^2(alpha/2)``, ``alpha = 4 pi sqrt(3) c4 + pi F``.
    """
    alpha = 4 * np.pi * np.sqrt(3) * c4 + np.pi * fresnel_number(radius, wavelength, z)
    return float(np.sinc(alpha / (2 * np.pi)) ** 2)
