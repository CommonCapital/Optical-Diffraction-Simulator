"""Regenerate the README images in docs/images/.

Usage (from the project folder):  python docs/make_figures.py
Copies the key experiment figures from results/ (run the experiments first) and
renders a gallery of diffraction patterns and an Airy hero image.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from optics import Grid, analytic, aperture, fresnel_fft, metrics, source  # noqa: E402
from optics.propagation import angular_spectrum  # noqa: E402
from optics.zernike import phase_screen  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "images"
WL = 532e-9
GREEN = LinearSegmentedColormap.from_list(
    "laser532", ["#000000", "#06260c", "#0f7a24", "#46e36a", "#e9ffe9"]
)


def _db(I: np.ndarray, floor: float = -45) -> np.ndarray:
    return np.maximum(10 * np.log10(I / I.max() + 1e-30), floor)


def hero() -> None:
    """Wide banner: aperture -> Airy rings -> profile versus theory."""
    g = Grid.square(512, 1e-6)
    U0 = aperture.circle(g, 100e-6, supersample=4).astype(complex)
    f = fresnel_fft(U0, g, WL, 0.5, pad_to=2048)
    fig = plt.figure(figsize=(14, 4.2), facecolor="black")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.6], wspace=0.18)
    ax0, ax1, ax2 = (fig.add_subplot(gs[i]) for i in range(3))
    for ax in (ax0, ax1, ax2):
        ax.set_facecolor("black")
        for sp in ax.spines.values():
            sp.set_color("#555")
        ax.tick_params(colors="#bbb", labelsize=8)
    ax0.imshow(np.abs(U0), extent=g.extent(1e-6), origin="lower", cmap="gray")
    ax0.set(xlim=(-80, 80), ylim=(-80, 80))
    ax0.set_title("aperture  D = 100 µm", color="white", fontsize=11)
    ax0.set_xlabel("x [µm]", color="#bbb")
    ax1.imshow(_db(f.intensity), extent=f.grid.extent(1e-3), origin="lower", cmap=GREEN)
    ax1.set(xlim=(-11, 11), ylim=(-11, 11))
    ax1.set_title("intensity at z = 0.5 m (log)", color="white", fontsize=11)
    ax1.set_xlabel("x [mm]", color="#bbb")
    x, I = metrics.central_profile(f.intensity, f.grid)
    xf = np.linspace(0, 11e-3, 3000)
    ax2.semilogy(
        xf * 1e3,
        analytic.airy_normalized(analytic.airy_q(xf, 50e-6, WL, 0.5)),
        color="#46e36a",
        lw=1.6,
        label="theory  [2J₁(q)/q]²",
    )
    sel = (x >= 0) & (x <= 11e-3)
    ax2.semilogy(
        x[sel] * 1e3,
        I[sel] / I.max(),
        "o",
        ms=3.2,
        color="white",
        mfc="none",
        mew=0.8,
        label="simulation (Fresnel FFT)",
    )
    ax2.set_ylim(1e-6, 2)
    ax2.set_title("first dark ring 3.2445 mm  (theory 3.2443 mm)", color="white", fontsize=11)
    ax2.set_xlabel("r [mm]", color="#bbb")
    ax2.legend(facecolor="black", edgecolor="#555", labelcolor="white", fontsize=9)
    fig.savefig(IMG / "hero.png", dpi=160, bbox_inches="tight", facecolor="black")
    plt.close(fig)


def gallery() -> None:
    """Six apertures/regimes side by side."""
    cases = []
    g = Grid.square(512, 1e-6)
    circ = aperture.circle(g, 100e-6, supersample=4)
    cases.append(("Circle → Airy", circ.astype(complex), "fresnel", 0.5, 11e-3))
    cases.append(
        (
            "Annulus 150/75 µm",
            aperture.annulus(g, 150e-6, 75e-6, supersample=4).astype(complex),
            "fresnel",
            0.5,
            8e-3,
        )
    )
    cases.append(
        (
            "Rectangle 40 × 120 µm",
            aperture.rectangle(g, 40e-6, 120e-6).astype(complex),
            "fresnel",
            0.5,
            20e-3,
        )
    )
    cases.append(
        ("Defocus 0.5 waves", circ * phase_screen(g, 50e-6, {4: 0.5}), "fresnel", 0.5, 11e-3)
    )
    cases.append(("Coma 0.3 waves", circ * phase_screen(g, 50e-6, {7: 0.3}), "fresnel", 0.5, 11e-3))
    g2 = Grid.square(1024, 0.5e-6)
    cases.append(
        (
            "Near field, z = 5 mm (ASM)",
            aperture.circle(g2, 100e-6, supersample=4).astype(complex),
            "asm",
            5e-3,
            80e-6,
        )
    )
    fig, axs = plt.subplots(
        2, 6, figsize=(18, 6.4), facecolor="black", gridspec_kw={"height_ratios": [1, 1.25]}
    )
    for k, (title, U0, meth, z, half) in enumerate(cases):
        gg = g2 if meth == "asm" else g
        if meth == "asm":
            f = angular_spectrum(U0, gg, WL, z, pad_to=2048, band_limit=True)
            data, s, unit = _db(f.intensity, -30), 1e-6, "µm"
            cmap = GREEN
        else:
            f = fresnel_fft(U0, gg, WL, z, pad_to=2048)
            data, s, unit = _db(f.intensity, -35), 1e-3, "mm"
            cmap = GREEN
        a, b = axs[0, k], axs[1, k]
        amp = np.abs(U0)
        ph = np.angle(U0)
        # twilight is white at 0 and 1: zero phase shows as white, ±π as dark violet
        rgb = plt.cm.twilight(np.mod(ph / (2 * np.pi), 1.0))[..., :3] * amp[..., None]
        a.imshow(rgb, extent=gg.extent(1e-6), origin="lower")
        a.set(xlim=(-90, 90), ylim=(-90, 90))
        b.imshow(data, extent=f.grid.extent(s), origin="lower", cmap=cmap)
        b.set(xlim=(-half / s, half / s), ylim=(-half / s, half / s))
        a.set_title(title, color="white", fontsize=11)
        b.set_xlabel(f"x [{unit}]", color="#bbb", fontsize=8)
        for ax in (a, b):
            ax.set_facecolor("black")
            ax.tick_params(colors="#888", labelsize=7)
            for sp in ax.spines.values():
                sp.set_color("#444")
    axs[0, 0].set_ylabel("aperture (colour = phase)", color="#bbb")
    axs[1, 0].set_ylabel("diffracted intensity", color="#bbb")
    fig.tight_layout()
    fig.savefig(IMG / "gallery.png", dpi=130, facecolor="black")
    plt.close(fig)


def gaussian_beam() -> None:
    """Side view of a Gaussian beam expanding through its Rayleigh range (ASM)."""
    g = Grid.square(512, 2e-6)
    w0 = 30e-6
    zs = np.linspace(0, 0.03, 121)
    U0 = source.gaussian(g, w0)
    cols = [np.abs(angular_spectrum(U0, g, WL, z, pad_to=1024).U[256]) ** 2 for z in zs]
    side = np.array(cols).T
    fig, ax = plt.subplots(figsize=(10, 3.2), facecolor="black")
    ax.imshow(
        side / side.max(axis=0),
        extent=[0, 30, g.x[0] * 1e6, g.x[-1] * 1e6],
        aspect="auto",
        origin="lower",
        cmap=GREEN,
    )
    zR = np.pi * w0**2 / WL
    w = w0 * np.sqrt(1 + (zs / zR) ** 2) * 1e6
    ax.plot(zs * 1e3, w, "w--", lw=1, label="w(z) = w₀√(1+(z/z_R)²)")
    ax.plot(zs * 1e3, -w, "w--", lw=1)
    ax.axvline(zR * 1e3, color="#888", ls=":", lw=1)
    ax.text(zR * 1e3 + 0.3, 230, "z_R", color="#bbb")
    ax.set(ylim=(-250, 250), xlabel="z [mm]", ylabel="x [µm]")
    ax.set_title(
        "Gaussian beam, w₀ = 30 µm: angular spectrum vs analytic beam radius", color="white"
    )
    ax.legend(facecolor="black", edgecolor="#555", labelcolor="white", loc="lower right")
    ax.tick_params(colors="#bbb")
    ax.xaxis.label.set_color("#bbb")
    ax.yaxis.label.set_color("#bbb")
    fig.tight_layout()
    fig.savefig(IMG / "gaussian_beam.png", dpi=150, facecolor="black")
    plt.close(fig)


def copy_results() -> None:
    pairs = {
        "results/circle/summary.png": "benchmark_summary.png",
        "results/sweep/sweep_vs_fresnel_number.png": "sweep_vs_fresnel_number.png",
        "results/sweep/sweep_refinement.png": "refinement.png",
        "results/method_comparison/error_vs_runtime.png": "error_vs_runtime.png",
        "results/method_comparison/on_axis_vs_z.png": "on_axis_vs_z.png",
        "results/method_comparison/runtime_scaling.png": "runtime_scaling.png",
    }
    for src, dst in pairs.items():
        if (ROOT / src).exists():
            shutil.copy(ROOT / src, IMG / dst)


if __name__ == "__main__":
    IMG.mkdir(parents=True, exist_ok=True)
    hero()
    gallery()
    gaussian_beam()
    copy_results()
    print("\n".join(sorted(p.name for p in IMG.glob("*.png"))))
