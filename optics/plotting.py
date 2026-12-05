"""Standard figures.  All axes are labelled in physical units."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .grid import Grid  # noqa: E402
from .metrics import radial_average  # noqa: E402
from .propagation import Field  # noqa: E402

UM, MM = 1e-6, 1e-3


def _units(grid: Grid) -> tuple[float, str]:
    return (MM, "mm") if grid.width > 5 * MM else (UM, "µm")


def _zoom(ax, half_width: float | None, scale: float) -> None:
    if half_width:
        ax.set_xlim(-half_width / scale, half_width / scale)
        ax.set_ylim(-half_width / scale, half_width / scale)


def plot_aperture(ax, U0: np.ndarray, grid: Grid, half_width: float | None = None) -> None:
    s, u = _units(grid)
    im = ax.imshow(np.abs(U0), extent=grid.extent(s), origin="lower", cmap="gray")
    ax.set(title="Aperture |U₀|", xlabel=f"x [{u}]", ylabel=f"y [{u}]")
    _zoom(ax, half_width, s)
    plt.colorbar(im, ax=ax, fraction=0.046)


def plot_intensity(
    ax, field: Field, log: bool = False, half_width: float | None = None, floor_db: float = -60
) -> None:
    s, u = _units(field.grid)
    I = field.intensity / field.intensity.max()
    if log:
        data = 10 * np.log10(np.maximum(I, 10 ** (floor_db / 10)))
        title, cmap = "Intensity [dB re peak]", "magma"
    else:
        data, title, cmap = I, "Normalised intensity", "inferno"
    im = ax.imshow(data, extent=field.grid.extent(s), origin="lower", cmap=cmap)
    ax.set(title=title, xlabel=f"x [{u}]", ylabel=f"y [{u}]")
    _zoom(ax, half_width, s)
    plt.colorbar(im, ax=ax, fraction=0.046)


def plot_phase(
    ax,
    field: Field,
    half_width: float | None = None,
    amp_threshold: float = 1e-2,
    remove_curvature: bool = True,
) -> None:
    """Phase, masked where amplitude < ``amp_threshold`` x peak amplitude.

    With ``remove_curvature`` the paraxial spherical-wave phase
    ``exp[ik(z + r^2/2z)]`` is divided out first; otherwise its rapid
    oscillation aliases on coarse output grids and hides the structure.
    """
    s, u = _units(field.grid)
    a = np.abs(field.U)
    U = field.U
    if remove_curvature and field.z > 0:
        k = 2 * np.pi / field.wavelength
        U = U * np.exp(-1j * k * (field.z + field.grid.r2() / (2 * field.z)))
    ph = np.ma.masked_where(a < amp_threshold * a.max(), np.angle(U))
    im = ax.imshow(
        ph, extent=field.grid.extent(s), origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi
    )
    lbl = "Phase − spherical term" if remove_curvature and field.z > 0 else "Phase"
    ax.set(
        title=f"{lbl} [rad] (masked < {amp_threshold:g}·max|U|)",
        xlabel=f"x [{u}]",
        ylabel=f"y [{u}]",
    )
    _zoom(ax, half_width, s)
    plt.colorbar(im, ax=ax, fraction=0.046)


def plot_line_profile(
    ax, field: Field, reference=None, half_width: float | None = None, log: bool = False
) -> None:
    """Central x line; ``reference`` is a callable ``r -> normalised intensity``."""
    s, u = _units(field.grid)
    x = field.grid.x
    I = field.intensity[field.grid.ny // 2]
    I = I / I.max()
    ax.plot(x / s, I, ".-", ms=3, lw=1, label=field.method)
    if reference is not None:
        xf = (
            np.linspace(x.min(), x.max(), 4000)
            if half_width is None
            else np.linspace(-half_width, half_width, 4000)
        )
        ax.plot(xf / s, reference(np.abs(xf)), "k--", lw=1, label="analytic")
    if log:
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1.5)
    ax.set(title="Central line profile (y = 0)", xlabel=f"x [{u}]", ylabel="I / I(0)")
    if half_width:
        ax.set_xlim(-half_width / s, half_width / s)
    ax.legend(fontsize=8)


def plot_radial(ax, field: Field, reference=None, r_max: float | None = None) -> None:
    s, u = _units(field.grid)
    r, Ir = radial_average(field.intensity, field.grid, r_max=r_max)
    ax.plot(r / s, Ir / Ir[0], ".", ms=3, label="radial average")
    if reference is not None:
        rf = np.linspace(0, r.max(), 2000)
        ax.plot(rf / s, reference(rf), "k--", lw=1, label="analytic")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1.5)
    ax.set(title="Radial average", xlabel=f"r [{u}]", ylabel="I / I(0)")
    ax.legend(fontsize=8)


def summary_figure(
    path: str | Path,
    U0: np.ndarray,
    in_grid: Grid,
    field: Field,
    reference=None,
    zoom: float | None = None,
    aperture_zoom: float | None = None,
    svg: bool = False,
) -> None:
    """Six-panel figure: aperture, intensity, log intensity, phase, line, radial.

    Always writes PNG; ``svg=True`` also writes SVG (large for big grids).
    """
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    plot_aperture(axs[0, 0], U0, in_grid, aperture_zoom)
    plot_intensity(axs[0, 1], field, False, zoom)
    plot_intensity(axs[0, 2], field, True, zoom)
    plot_phase(axs[1, 0], field, zoom)
    plot_line_profile(axs[1, 1], field, reference, zoom)
    plot_radial(axs[1, 2], field, reference, r_max=zoom)
    fig.suptitle(f"{field.method}: λ = {field.wavelength * 1e9:.0f} nm, z = {field.z:g} m")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    if svg:
        fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)
