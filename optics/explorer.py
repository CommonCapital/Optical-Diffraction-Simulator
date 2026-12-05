"""Pure (UI-free) logic behind the Streamlit explorer.

Keeping this outside ``app/`` lets it be unit-tested without Streamlit and keeps
the app file to layout only.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field

import numpy as np

from . import analytic, aperture, metrics, sampling, source
from .grid import Grid
from .propagation import Field, propagate
from .zernike import phase_screen

#: Ready-made scenarios.  Keys match the app's widget keys.
PRESETS: dict[str, dict] = {
    "Airy benchmark (manual §01)": {
        "wavelength_nm": 532,
        "log10_z": float(np.log10(0.5)),
        "aperture": "circle",
        "size_um": 100,
        "illumination": "plane wave",
        "defocus": 0.0,
        "method": "fresnel_fft",
        "dx_um": 1.0,
        "n": 512,
        "pad_factor": 4,
    },
    "Near field (F ≈ 0.94)": {
        "wavelength_nm": 532,
        "log10_z": float(np.log10(0.005)),
        "aperture": "circle",
        "size_um": 100,
        "illumination": "plane wave",
        "defocus": 0.0,
        "method": "angular_spectrum",
        "dx_um": 1.0,
        "n": 1024,
        "pad_factor": 2,
    },
    "Rectangular aperture → sinc²": {
        "wavelength_nm": 633,
        "log10_z": 0.0,
        "aperture": "rectangle",
        "size_um": 40,
        "size2_um": 120,
        "illumination": "plane wave",
        "defocus": 0.0,
        "method": "fraunhofer_fft",
        "dx_um": 1.0,
        "n": 256,
        "pad_factor": 4,
    },
    "Annular pupil": {
        "wavelength_nm": 450,
        "log10_z": float(np.log10(0.3)),
        "aperture": "annulus",
        "size_um": 150,
        "size2_um": 75,
        "illumination": "plane wave",
        "defocus": 0.0,
        "method": "fresnel_fft",
        "dx_um": 1.0,
        "n": 512,
        "pad_factor": 4,
    },
    "Defocused pupil (0.25 waves)": {
        "wavelength_nm": 532,
        "log10_z": float(np.log10(0.5)),
        "aperture": "circle",
        "size_um": 100,
        "illumination": "plane wave",
        "defocus": 0.25,
        "method": "fresnel_fft",
        "dx_um": 0.5,
        "n": 512,
        "pad_factor": 4,
    },
    "Gaussian beam (ASM)": {
        "wavelength_nm": 532,
        "log10_z": float(np.log10(0.02)),
        "aperture": "none",
        "size_um": 100,
        "illumination": "Gaussian",
        "waist_um": 50,
        "defocus": 0.0,
        "method": "angular_spectrum",
        "dx_um": 2.0,
        "n": 512,
        "pad_factor": 2,
    },
}

DEFAULTS: dict = {
    "wavelength_nm": 532,
    "log10_z": float(np.log10(0.5)),
    "aperture": "circle",
    "size_um": 100,
    "size2_um": 50,
    "illumination": "plane wave",
    "waist_um": 60,
    "defocus": 0.0,
    "method": "fresnel_fft",
    "dx_um": 1.0,
    "n": 512,
    "pad_factor": 4,
    "band_limit": True,
}


@dataclass
class Simulation:
    """Everything the UI needs to display one run."""

    params: dict
    grid: Grid
    U0: np.ndarray
    field: Field
    runtime_s: float
    sampling: dict
    metrics: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    airy_radius: float | None = None  # analytic first dark ring, when applicable


def validate_params(p: dict) -> list[str]:
    """Return blocking errors for an impossible parameter set (empty if fine)."""
    errors = []
    window = p["n"] * p["dx_um"]
    extent = max(p["size_um"], p.get("size2_um", 0) if p["aperture"] == "rectangle" else 0)
    if p["aperture"] != "none" and extent > 0.95 * window:
        errors.append(
            f"The aperture ({extent:.0f} µm) does not fit the {window:.0f} µm input window: "
            "increase N or dx."
        )
    if p["aperture"] == "annulus" and p.get("size2_um", 0) >= p["size_um"]:
        errors.append("The inner diameter must be smaller than the outer diameter.")
    if p["illumination"] == "Gaussian" and 3 * p.get("waist_um", 0) > window:
        errors.append("The Gaussian beam is wider than the window: increase N or dx.")
    return errors


def build_input(p: dict) -> tuple[np.ndarray, Grid]:
    """Incident field × aperture (× defocus) from UI parameters."""
    wl = p["wavelength_nm"] * 1e-9
    g = Grid.square(int(p["n"]), p["dx_um"] * 1e-6)
    size = p["size_um"] * 1e-6
    kind = p["aperture"]
    if kind == "circle":
        mask = aperture.circle(g, size, supersample=4)
    elif kind == "annulus":
        mask = aperture.annulus(g, size, p["size2_um"] * 1e-6, supersample=4)
    elif kind == "rectangle":
        mask = aperture.rectangle(g, size, p["size2_um"] * 1e-6)
    elif kind == "slit":
        mask = aperture.slit(g, size)
    else:
        mask = np.ones(g.shape)
    if p["illumination"] == "Gaussian":
        U = source.gaussian(g, p["waist_um"] * 1e-6)
    else:
        U = source.plane_wave(g, wl)
    U = U * mask
    if p.get("defocus", 0) and kind in ("circle", "annulus"):
        U = U * phase_screen(g, size / 2, {4: p["defocus"]})
    return U, g


def simulate(p: dict) -> Simulation:
    """Run one propagation and collect metrics and warnings for display."""
    wl = p["wavelength_nm"] * 1e-9
    z = 10 ** p["log10_z"]
    U0, g = build_input(p)
    kw: dict = {"pad_to": int(p["n"] * p["pad_factor"])}
    if p["method"] == "angular_spectrum":
        kw["band_limit"] = bool(p.get("band_limit", True))
    t0 = time.perf_counter()
    f = propagate(U0, g, wl, z, p["method"], **kw)
    runtime = time.perf_counter() - t0
    size = p["size_um"] * 1e-6
    a = size / 2 if p["aperture"] != "none" else None
    rep = sampling.check(f.info.get("input_grid", g), wl, z, a)
    sim = Simulation(p, g, U0, f, runtime, rep.as_dict())
    I = f.intensity
    sim.metrics["power_ratio"] = metrics.power(f.U, f.grid) / metrics.power(U0, g)
    if a is not None:
        sim.metrics["fresnel_number"] = analytic.fresnel_number(a, wl, z)
    sim.metrics["output_dx_um"] = f.grid.dx * 1e6

    plain_circle = (
        p["aperture"] == "circle" and p["illumination"] == "plane wave" and not p.get("defocus")
    )
    # The Airy pattern only describes the far field, so compare only when F < 0.1.
    if plain_circle and analytic.fresnel_number(size / 2, wl, z) < 0.1:
        sim.airy_radius = analytic.airy_first_dark_radius(size, wl, z)
        r1 = metrics.first_ring_radius(I, f.grid)
        if np.isfinite(r1):
            sim.metrics["first_ring_mm"] = r1 * 1e3
            sim.metrics["first_ring_rel_error"] = abs(r1 - sim.airy_radius) / sim.airy_radius
    if (
        p["illumination"] == "Gaussian"
        and p["aperture"] == "none"
        and p["method"] != "fraunhofer_fft"
    ):
        ref = analytic.gaussian_beam(f.grid.x, f.grid.y, p["waist_um"] * 1e-6, wl, z)
        sim.metrics["gaussian_L2"] = metrics.relative_l2(f.U, ref)
    if p.get("defocus") and p["aperture"] == "circle" and p["illumination"] == "plane wave":
        i0 = (np.pi * (size / 2) ** 2 / (wl * z)) ** 2
        c = f.grid.nx // 2
        sim.metrics["strehl"] = I[f.grid.ny // 2, c] / i0
        sim.metrics["strehl_ref"] = analytic.defocus_on_axis_strehl(p["defocus"], size / 2, wl, z)

    F = sim.metrics.get("fresnel_number")
    if p["method"] == "fraunhofer_fft" and F is not None and F > 0.1:
        sim.warnings.append(
            f"Fresnel number {F:.2g} > 0.1: the Fraunhofer approximation is not valid here."
        )
    if p["method"] == "fresnel_fft" and not rep.fresnel_fft_chirp_ok:
        sim.warnings.append("Input chirp is undersampled (z < 2·a·dx/λ): reduce dx or increase z.")
    if p["method"] == "angular_spectrum":
        if not rep.angular_spectrum_chirp_ok and not p.get("band_limit", True):
            sim.warnings.append(
                f"z > z_c = {rep.critical_distance * 1e3:.3g} mm: the transfer function is "
                "undersampled. Enable band limiting or pad more."
            )
        edge = np.concatenate([I[0], I[-1], I[:, 0], I[:, -1]]).max() / I.max()
        if edge > 1e-3:
            sim.warnings.append(
                f"The field reaches the window edge ({edge:.1e} of peak): wrap-around is likely. "
                "Increase N, dx or the padding."
            )
    return sim


def view_half_width(sim: Simulation) -> float:
    """Sensible half-width [m] of the output view."""
    p = sim.params
    wl, z = p["wavelength_nm"] * 1e-9, 10 ** p["log10_z"]
    size = (p["waist_um"] if p["aperture"] == "none" else p["size_um"]) * 1e-6
    half = max(4 * 1.22 * wl * z / size, 0.75 * max(size, p.get("size2_um", 0) * 1e-6))
    return float(min(half, 0.5 * sim.field.grid.width))


def profile_csv(sim: Simulation) -> bytes:
    """Central line profile as CSV bytes (x [m], intensity, normalised intensity)."""
    x, I = metrics.central_profile(sim.field.intensity, sim.field.grid)
    buf = io.StringIO()
    buf.write("x_m,intensity,intensity_normalised\n")
    for xi, ii in zip(x, I, strict=True):
        buf.write(f"{xi:.9e},{ii:.9e},{ii / I.max():.9e}\n")
    return buf.getvalue().encode()


def field_npz(sim: Simulation) -> bytes:
    """Complex output field and axes as a compressed NumPy archive."""
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        U=sim.field.U,
        x=sim.field.grid.x,
        y=sim.field.grid.y,
        wavelength_m=sim.field.wavelength,
        z_m=sim.field.z,
        method=sim.field.method,
    )
    return buf.getvalue()
