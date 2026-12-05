"""Research extension: accuracy versus runtime of the propagation methods.

Question (manual, section 01): how do sampling and propagation approximations
trade accuracy against runtime?

Part A  Error vs runtime on a central line profile, D = 100 um, lambda = 532 nm,
        z = 5 mm (F = 0.94) and z = 20 mm (F = 0.235).  Reference: direct
        first-Rayleigh-Sommerfeld quadrature (non-paraxial, no FFT) with a
        0.125 um anti-aliased aperture; its own convergence is checked against
        0.25 um.
Part B  On-axis intensity versus z (0.5 mm - 1 m) for each method against the
        exact closed form, showing the validity regime of each method relative
        to the critical distance z_c = N dx^2 / lambda.
Part C  Runtime scaling with grid size N.

Run after the sweep (timings are contaminated by concurrent jobs).
Usage: python experiments/method_comparison.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from _common import RESULTS, timed
from scipy.interpolate import CubicSpline

from optics import (
    Grid,
    analytic,
    angular_spectrum,
    aperture,
    fraunhofer_fft,
    fresnel_direct,
    fresnel_fft,
    metrics,
    rayleigh_sommerfeld_direct,
)
from optics.io import run_metadata, save_json
from optics.propagation import fresnel_direct_bruteforce

WL = 532e-9
D = 100e-6
A = D / 2
X_MAX = 200e-6  # compare on |x| <= 200 um, y = 0
OUT = RESULTS / "method_comparison"


def aperture_field(dx: float, L: float = 128e-6, ss: int = 4):
    n = int(round(L / dx))
    g = Grid.square(n, dx)
    return aperture.circle(g, D, supersample=ss).astype(complex), g


def rs_reference(z: float, dx_ref: float, ss: int = 8) -> CubicSpline:
    """Radial RS intensity profile I(r), r in [0, X_MAX], as a cubic spline."""
    U0, g = aperture_field(dx_ref, 104e-6, ss)
    r = np.arange(0, X_MAX + 0.5e-6, 0.5e-6)
    U = rayleigh_sommerfeld_direct(U0, g, WL, z, r, np.array([0.0]), chunk=8)[0]
    return CubicSpline(r, np.abs(U) ** 2)


def line_error(x: np.ndarray, I_line: np.ndarray, ref: CubicSpline) -> float:
    sel = np.abs(x) <= X_MAX
    return metrics.relative_l2(I_line[sel], ref(np.abs(x[sel])))


def next_pow2(n: float) -> int:
    return int(2 ** np.ceil(np.log2(n)))


def part_a() -> pd.DataFrame:
    rows = []
    for z in [5e-3, 20e-3]:
        print(f"Part A: reference RS quadrature at z = {z} m ...", flush=True)
        ref = rs_reference(z, 0.125e-6)
        ref_coarse = rs_reference(z, 0.25e-6)
        rr = np.linspace(0, X_MAX, 801)
        ref_unc = metrics.relative_l2(ref_coarse(rr), ref(rr))
        print(f"  reference self-convergence (0.25 vs 0.125 um): {ref_unc:.2e}")
        for dx in [2e-6, 1e-6, 0.5e-6, 0.25e-6]:
            U0, g = aperture_field(dx)
            base = {
                "z_m": z,
                "F": analytic.fresnel_number(A, WL, z),
                "dx_um": dx * 1e6,
                "reference_uncertainty": ref_unc,
            }
            # direct Fresnel quadrature on a 201 x 201 output grid
            xo = np.linspace(-X_MAX, X_MAX, 201)
            f, t, mem = timed(fresnel_direct, U0, g, WL, z, xo, xo, repeat=3)
            rows.append(
                {
                    **base,
                    "method": "fresnel_direct (201²)",
                    "runtime_s": t,
                    "peak_MB": mem,
                    "line_L2": line_error(xo, f.intensity[100], ref),
                }
            )
            # single-FFT Fresnel, padded so output spacing <= ~4 um
            npad = min(next_pow2(WL * z / 4e-6 / dx), 4096)  # memory cap (8 GB machine)
            for name, fn in [("fresnel_fft", fresnel_fft), ("fraunhofer_fft", fraunhofer_fft)]:
                f, t, mem = timed(fn, U0, g, WL, z, pad_to=npad, repeat=3)
                c = npad // 2
                rows.append(
                    {
                        **base,
                        "method": name,
                        "n_fft": npad,
                        "runtime_s": t,
                        "peak_MB": mem,
                        "line_L2": line_error(f.grid.x, f.intensity[c], ref),
                    }
                )
            # angular spectrum (plain and band-limited) on a 1024 um window
            npad = next_pow2(1024e-6 / dx)
            for bl in [False, True]:
                f, t, mem = timed(
                    angular_spectrum, U0, g, WL, z, pad_to=npad, band_limit=bl, crop=False, repeat=3
                )
                c = npad // 2
                rows.append(
                    {
                        **base,
                        "method": "angular_spectrum" + ("_bl" if bl else ""),
                        "n_fft": npad,
                        "runtime_s": t,
                        "peak_MB": mem,
                        "line_L2": line_error(f.grid.x, f.intensity[c], ref),
                    }
                )
            print(f"  dx = {dx * 1e6} um done", flush=True)
    return pd.DataFrame(rows)


def part_b() -> pd.DataFrame:
    dx, npad = 1e-6, 1024
    U0, g = aperture_field(dx)
    zc = npad * dx**2 / WL
    rows = []
    for z in np.logspace(np.log10(5e-4), 0, 41):
        Iex = float(analytic.circ_on_axis_exact(A, WL, z))
        row = {
            "z_m": z,
            "z_over_zc": z / zc,
            "F": analytic.fresnel_number(A, WL, z),
            "I_exact": Iex,
            "I_fresnel_formula": float(analytic.circ_on_axis_fresnel(A, WL, z)),
        }
        c = npad // 2
        row["I_fresnel_fft"] = fresnel_fft(U0, g, WL, z, pad_to=npad).intensity[c, c]
        row["I_fraunhofer_fft"] = fraunhofer_fft(U0, g, WL, z, pad_to=npad).intensity[c, c]
        row["I_asm"] = angular_spectrum(U0, g, WL, z, pad_to=npad, crop=False).intensity[c, c]
        row["I_asm_bl"] = angular_spectrum(
            U0, g, WL, z, pad_to=npad, band_limit=True, crop=False
        ).intensity[c, c]
        rows.append(row)
    df = pd.DataFrame(rows)
    for m in ["fresnel_formula", "fresnel_fft", "fraunhofer_fft", "asm", "asm_bl"]:
        df[f"err_{m}"] = (df[f"I_{m}"] - df.I_exact).abs() / df.I_exact
    df.attrs["z_c"] = zc
    return df


def part_c() -> pd.DataFrame:
    rows = []
    z, dx = 0.05, 1e-6
    for n in [128, 256, 512, 1024, 2048, 4096]:
        g = Grid.square(n, dx)
        U0 = aperture.circle(g, min(D, 0.5 * n * dx)).astype(complex)
        for name, fn in [("fresnel_fft", fresnel_fft), ("angular_spectrum", angular_spectrum)]:
            _, t, mem = timed(fn, U0, g, WL, z, repeat=3)
            rows.append({"N": n, "method": name, "runtime_s": t, "peak_MB": mem})
        if n <= 1024:
            _, t, mem = timed(fresnel_direct, U0, g, WL, z, repeat=1)
            rows.append(
                {"N": n, "method": "fresnel_direct (N² outputs)", "runtime_s": t, "peak_MB": mem}
            )
    for n in [8, 12, 16, 24]:
        g = Grid.square(n, dx)
        U0 = aperture.circle(g, 0.6 * n * dx).astype(complex)
        _, t, _ = timed(fresnel_direct_bruteforce, U0, g, WL, z, g.x, g.y)
        rows.append({"N": n, "method": "brute-force quadrature", "runtime_s": t})
    return pd.DataFrame(rows)


def figures(a: pd.DataFrame, b: pd.DataFrame, c: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (z, sub) in zip(axs, a.groupby("z_m"), strict=False):
        for i, (m, s) in enumerate(sub.groupby("method")):
            ax.loglog(s.runtime_s, s.line_L2, "o-", color=f"C{i}", label=m)
            for _, r in s.iterrows():
                ax.annotate(
                    f"{r.dx_um:g}",
                    (r.runtime_s, r.line_L2),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                )
        ax.axhline(
            sub.reference_uncertainty.iloc[0],
            color="gray",
            ls=":",
            lw=1,
            label="reference uncertainty",
        )
        ax.set(title=f"z = {z * 1e3:g} mm (F = {sub.F.iloc[0]:.3g})", xlabel="runtime [s]")
        ax.grid(True, which="both", alpha=0.3)
    axs[0].set_ylabel("relative L2 of |U|² on y = 0, |x| ≤ 200 µm")
    axs[1].legend(fontsize=8)
    fig.suptitle(
        "Accuracy vs runtime (labels: dx in µm); reference = Rayleigh–Sommerfeld quadrature"
    )
    fig.tight_layout()
    fig.savefig(OUT / "error_vs_runtime.png", dpi=150)
    fig.savefig(OUT / "error_vs_runtime.svg")
    plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True, height_ratios=[1, 1.3])
    axs[0].loglog(b.z_m, b.I_exact, "k-", lw=2, label="exact (Rayleigh–Sommerfeld)")
    for m, st in [("fresnel_fft", "o"), ("asm", "s"), ("asm_bl", "^"), ("fraunhofer_fft", "x")]:
        axs[0].loglog(b.z_m, b[f"I_{m}"], st, ms=4, mfc="none", label=m)
        axs[1].loglog(
            b.z_m, b[f"err_{m}"].clip(lower=1e-8), st + "-", ms=4, lw=0.8, mfc="none", label=m
        )
    axs[1].loglog(
        b.z_m,
        b.err_fresnel_formula.clip(lower=1e-8),
        "k--",
        lw=1,
        label="Fresnel approx. (analytic)",
    )
    zc = b.attrs.get("z_c", (b.z_m / b.z_over_zc).iloc[0])
    for ax in axs:
        ax.axvline(zc, color="gray", ls=":", lw=1)
        ax.grid(True, which="both", alpha=0.3)
    axs[0].set_ylabel("on-axis intensity")
    axs[0].legend(fontsize=8)
    axs[1].axhline(0.01, color="r", ls="--", lw=0.8)
    axs[1].set(
        xlabel="z [m]  (dotted line: z_c = N dx²/λ)", ylabel="relative error", ylim=(1e-8, 10)
    )
    axs[1].legend(fontsize=8, ncol=2)
    fig.suptitle("On-axis intensity behind a 100 µm aperture (dx = 1 µm, N_fft = 1024)")
    fig.tight_layout()
    fig.savefig(OUT / "on_axis_vs_z.png", dpi=150)
    fig.savefig(OUT / "on_axis_vs_z.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, s in c.groupby("method"):
        ax.loglog(s.N, s.runtime_s, "o-", label=m)
    ax.set(xlabel="N (grid is N × N)", ylabel="runtime [s]", title="Runtime scaling")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "runtime_scaling.png", dpi=150)
    fig.savefig(OUT / "runtime_scaling.svg")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = part_a()
    a.to_csv(OUT / "error_vs_runtime.csv", index=False)
    print(a.to_string())
    b = part_b()
    b.to_csv(OUT / "on_axis_vs_z.csv", index=False)
    c = part_c()
    c.to_csv(OUT / "runtime_scaling.csv", index=False)
    print(c.to_string())
    save_json(
        OUT / "run.json",
        run_metadata({"wavelength": WL, "D": D, "x_max": X_MAX, "z_c_partB": b.attrs["z_c"]}),
    )
    figures(a, b, c)


if __name__ == "__main__":
    main()
