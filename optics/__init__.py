"""Scalar optical diffraction simulator.

Repository: https://github.com/CommonCapital/Optical-Diffraction-Simulator

Public API::

    from optics import Grid, aperture, source, propagate, analytic, metrics
"""

from . import analytic, aperture, metrics, sampling, source, zernike
from .grid import Grid, crop_field, pad_field
from .propagation import (
    Field,
    angular_spectrum,
    fft2c,
    fraunhofer_fft,
    fresnel_direct,
    fresnel_fft,
    ifft2c,
    propagate,
    rayleigh_sommerfeld_direct,
)

__version__ = "0.1.0"
__all__ = [
    "Grid",
    "Field",
    "pad_field",
    "crop_field",
    "fft2c",
    "ifft2c",
    "fresnel_fft",
    "fraunhofer_fft",
    "fresnel_direct",
    "angular_spectrum",
    "rayleigh_sommerfeld_direct",
    "propagate",
    "analytic",
    "aperture",
    "metrics",
    "sampling",
    "source",
    "zernike",
]
