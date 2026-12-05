"""Experiment matrix from the manual (section 01, "Experiment matrix and acceptance").

Sweeps aperture diameter D (50-200 um), wavelength (450-650 nm), distance
z (0.005-1 m) and grid spacing dx (2, 1, 0.5 um).  The input window is kept
at 256 um (contains the largest aperture); the padded FFT window is kept at
2048 um so the output sampling is identical across dx (only the aperture
discretisation changes).

For each case it records:
* Fresnel-FFT first-ring error and normalised-intensity L2 vs the Airy pattern
  (meaningful only in the far field, F = a^2/(lambda z) < 0.1);
* Fraunhofer-vs-Fresnel intensity L2 (shows where Fraunhofer breaks down);
* direct-quadrature vs Fresnel-FFT agreement on a 41 x 41 central patch;
* runtime and peak memory.

Usage: python experiments/sweep.py [--quick]
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
from _common import RESULTS, timed

from optics import Grid, analytic, aperture, fraunhofer_fft, fresnel_direct, fresnel_fft, metrics
from optics.io import run_metadata, save_json

L_IN = 256e-6  # input window [m]
L_PAD = 2048e-6  # padded FFT window [m]


def one_case(D: float, wl: float, z: float, dx: float) -> dict:
    n = int(round(L_IN / dx))
    npad = int(round(L_PAD / dx))
    g = Grid.square(n, dx)
    U0 = aperture.circle(g, D, supersample=4).astype(complex)
    a = D / 2

    f, t_fft, mem = timed(fresnel_fft, U0, g, wl, z, pad_to=npad)
    I = f.intensity
    c = npad // 2
    r1_ref = analytic.airy_first_dark_radius(D, wl, z)
    r1 = metrics.first_ring_radius(I, f.grid)
    r = np.sqrt(f.grid.r2())
    sel = r <= 3 * r1_ref
    Iref = analytic.airy_intensity(r, a, wl, z)
    row = {
        "D_um": D * 1e6,
        "wavelength_nm": wl * 1e9,
        "z_m": z,
        "dx_um": dx * 1e6,
        "n_in": n,
        "n_pad": npad,
        "fresnel_number": analytic.fresnel_number(a, wl, z),
        "out_dx_um": f.grid.dx * 1e6,
        "samples_per_ring_radius": r1_ref / f.grid.dx,
        "ring_ref_um": r1_ref * 1e6,
        "ring_num_um": r1 * 1e6,
        "ring_rel_error": abs(r1 - r1_ref) / r1_ref,
        "airy_norm_L2": metrics.relative_l2(I[sel] / I[c, c], Iref[sel] / Iref[c, c]),
        "airy_abs_L2": metrics.relative_l2(I[sel], Iref[sel]),
        "power_ratio": metrics.power(f.U, f.grid) / metrics.power(U0, g),
        "fresnel_chirp_ok": z >= 2 * a * dx / wl,
        "t_fresnel_fft_s": t_fft,
        "peak_MB": mem,
    }
    fr, t_fr, _ = timed(fraunhofer_fft, U0, g, wl, z, pad_to=npad)
    row["fraunhofer_vs_fresnel_L2"] = metrics.relative_l2(fr.intensity[sel], I[sel])
    row["t_fraunhofer_s"] = t_fr
    patch = slice(c - 20, c + 21)
    d, t_dir, _ = timed(fresnel_direct, U0, g, wl, z, f.grid.x[patch], f.grid.y[patch])
    row["direct_vs_fft_L2"] = metrics.relative_l2(f.U[patch, patch], d.U)
    row["t_direct_41x41_s"] = t_dir
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced matrix for smoke tests")
    ap.add_argument(
        "--refinement-only",
        action="store_true",
        help="only run the discretisation refinement study",
    )
    args = ap.parse_args()
    if args.refinement_only:
        refinement_study()
        return
    Ds = [50e-6, 100e-6, 150e-6, 200e-6]
    wls = [450e-9, 532e-9, 650e-9]
    zs = [0.005, 0.05, 0.2, 0.5, 1.0]
    dxs = [2e-6, 1e-6, 0.5e-6]
    if args.quick:
        Ds, wls, zs, dxs = [100e-6], [532e-9], [0.05, 0.5], [2e-6, 1e-6]
    out = RESULTS / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    cases = list(itertools.product(Ds, wls, zs, dxs))
    for i, (D, wl, z, dx) in enumerate(cases, 1):
        rows.append(one_case(D, wl, z, dx))
        print(
            f"[{i:3d}/{len(cases)}] D={D * 1e6:.0f}um wl={wl * 1e9:.0f}nm z={z}m dx={dx * 1e6}um "
            f"F={rows[-1]['fresnel_number']:.3g} ring_err={rows[-1]['ring_rel_error']:.2e}",
            flush=True,
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "sweep.csv", index=False)

    ff = df[df.fresnel_number < 0.1]
    summary = {
        "n_cases": len(df),
        "far_field_cases(F<0.1)": len(ff),
        "far_field_max_ring_rel_error": ff.ring_rel_error.max(),
        "far_field_median_ring_rel_error": ff.ring_rel_error.median(),
        "far_field_max_airy_norm_L2": ff.airy_norm_L2.max(),
        "far_field_median_airy_norm_L2": ff.airy_norm_L2.median(),
        "far_field_ring_pass(<3%)": int((ff.ring_rel_error < 0.03).sum()),
        "far_field_L2_pass(<5%)": int((ff.airy_norm_L2 < 0.05).sum()),
        "max_direct_vs_fft_L2": df.direct_vs_fft_L2.max(),
        "max_abs_power_ratio_minus_1": float((df.power_ratio - 1).abs().max()),
    }
    meta = run_metadata(
        {
            "L_in": L_IN,
            "L_pad": L_PAD,
            "D": Ds,
            "wavelength": wls,
            "z": zs,
            "dx": dxs,
            "aperture_supersample": 4,
        },
        seed=None,
    )
    meta["summary"] = summary
    save_json(out / "sweep_run.json", meta)
    for k, v in summary.items():
        print(f"{k:36s} {v}")
    make_figures(df, out)
    refinement_study()


def refinement_study() -> None:
    """Isolate discretisation error: Fraunhofer FFT vs Airy (same model, no F error).

    The Fresnel-FFT-vs-Airy error in the main sweep also contains the
    finite-Fresnel-number model difference, which does not vanish as dx -> 0.
    Here both sides are exact Fraunhofer, so only aperture sampling remains.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = RESULTS / "sweep"
    wl, z = 532e-9, 1.0
    rows = []
    for D in [50e-6, 100e-6, 150e-6, 200e-6]:
        for dx in [2e-6, 1e-6, 0.5e-6, 0.25e-6]:
            for ss in [1, 4]:
                n = int(round(L_IN / dx))
                g = Grid.square(n, dx)
                U0 = aperture.circle(g, D, supersample=ss).astype(complex)
                f = fraunhofer_fft(U0, g, wl, z, pad_to=int(round(L_PAD / dx)))
                r = np.sqrt(f.grid.r2())
                sel = r <= 3 * analytic.airy_first_dark_radius(D, wl, z)
                Iref = analytic.airy_intensity(r, D / 2, wl, z)
                rows.append(
                    {
                        "D_um": D * 1e6,
                        "dx_um": dx * 1e6,
                        "supersample": ss,
                        "abs_L2": metrics.relative_l2(f.intensity[sel], Iref[sel]),
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "refinement.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, ss in zip(axs, [1, 4], strict=False):
        for D, sub in df[df.supersample == ss].groupby("D_um"):
            ax.loglog(sub.dx_um, sub.abs_L2, "o-", label=f"D = {D:g} µm")
        h = np.array([0.25, 2])
        ax.loglog(h, 2e-3 * (h / 2) ** 1.5, "k:", lw=1, label="slope 1.5")
        ax.set(
            xlabel="grid spacing dx [µm]",
            title="binary aperture" if ss == 1 else "anti-aliased aperture (4×4 supersampling)",
        )
        ax.grid(True, which="both", alpha=0.3)
    axs[0].set_ylabel("absolute-intensity L2 vs Airy (Fraunhofer, r ≤ 3 r₁)")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sweep_refinement.png", dpi=150)
    fig.savefig(out / "sweep_refinement.svg")
    plt.close(fig)
    print(df.pivot_table(index="dx_um", columns=["supersample", "D_um"], values="abs_L2"))


def make_figures(df: pd.DataFrame, out) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for dx, sub in df.groupby("dx_um"):
        axs[0].loglog(
            sub.fresnel_number, sub.airy_norm_L2, "o", ms=4, alpha=0.7, label=f"dx = {dx:g} µm"
        )
        axs[1].loglog(
            sub.fresnel_number,
            sub.ring_rel_error.clip(lower=1e-6),
            "o",
            ms=4,
            alpha=0.7,
            label=f"dx = {dx:g} µm",
        )
    axs[2].loglog(df.fresnel_number, df.fraunhofer_vs_fresnel_L2, "o", ms=4, color="C3")
    for ax in axs:
        ax.axvline(0.1, color="k", ls=":", lw=1)
        ax.set_xlabel("Fresnel number F = a²/(λz)")
        ax.grid(True, which="both", alpha=0.3)
    axs[0].axhline(0.05, color="r", ls="--", lw=1, label="5 % target")
    axs[1].axhline(0.03, color="r", ls="--", lw=1, label="3 % target")
    axs[0].set(ylabel="normalised intensity L2 vs Airy", title="Fresnel FFT vs Airy (r ≤ 3 r₁)")
    axs[1].set(ylabel="first-ring relative error", title="First dark ring")
    axs[2].set(ylabel="L2(Fraunhofer, Fresnel)", title="Fraunhofer approximation error")
    axs[0].legend(fontsize=8)
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sweep_vs_fresnel_number.png", dpi=150)
    fig.savefig(out / "sweep_vs_fresnel_number.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
