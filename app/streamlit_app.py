"""Interactive front end for the optical diffraction simulator.

Run from the project folder:  streamlit run app/streamlit_app.py

Layout only: the physics lives in the tested ``optics`` package and the UI logic
in ``optics.explorer``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from optics import analytic, metrics  # noqa: E402
from optics.explorer import (  # noqa: E402
    DEFAULTS,
    PRESETS,
    field_npz,
    profile_csv,
    simulate,
    validate_params,
    view_half_width,
)
from optics.validation import run_validation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

st.set_page_config(page_title="Optical Diffraction Simulator", page_icon="🔆", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 1.6rem;}
    div[data-testid="stMetricValue"] {font-size: 1.45rem;}
    </style>""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ state
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("preset", "Airy benchmark (manual §01)")


def apply_preset() -> None:
    """Copy the chosen preset into the widget state."""
    for k, v in {**DEFAULTS, **PRESETS[st.session_state["preset"]]}.items():
        st.session_state[k] = v


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Scenario")
    st.selectbox(
        "Preset",
        list(PRESETS),
        key="preset",
        on_change=apply_preset,
        help="Load a ready-made scenario. You can change any parameter afterwards.",
    )

    st.header("Optics")
    st.slider("Wavelength λ [nm]", 400, 700, key="wavelength_nm")
    st.slider("Distance z [log₁₀ m]", -3.5, 0.0, step=0.05, key="log10_z")
    st.caption(f"z = {10 ** st.session_state['log10_z'] * 1e3:.4g} mm")
    st.selectbox("Aperture", ["circle", "annulus", "rectangle", "slit", "none"], key="aperture")
    if st.session_state["aperture"] != "none":
        label = {"circle": "Diameter", "annulus": "Outer diameter"}.get(
            st.session_state["aperture"], "Width (x)"
        )
        st.slider(f"{label} [µm]", 10, 250, key="size_um")
    if st.session_state["aperture"] in ("rectangle", "annulus"):
        st.slider(
            "Height (y) [µm]"
            if st.session_state["aperture"] == "rectangle"
            else "Inner diameter [µm]",
            5,
            250,
            key="size2_um",
        )
    st.selectbox("Illumination", ["plane wave", "Gaussian"], key="illumination")
    if st.session_state["illumination"] == "Gaussian":
        st.slider("Gaussian waist w₀ [µm]", 10, 200, key="waist_um")
    if st.session_state["aperture"] in ("circle", "annulus"):
        st.slider("Defocus Z₄ [waves RMS]", 0.0, 1.0, step=0.05, key="defocus")

    st.header("Numerics")
    st.selectbox(
        "Propagation method", ["fresnel_fft", "fraunhofer_fft", "angular_spectrum"], key="method"
    )
    st.select_slider("Grid spacing dx [µm]", [0.25, 0.5, 1.0, 2.0], key="dx_um")
    st.select_slider("Input samples N", [128, 256, 512, 1024], key="n")
    st.select_slider(
        "Zero-padding factor",
        [1, 2, 4],
        key="pad_factor",
        help="FFT size = N × factor. Refines output sampling, not resolution.",
    )
    if st.session_state["method"] == "angular_spectrum":
        st.checkbox("Band-limited ASM", key="band_limit")

params = {k: st.session_state[k] for k in DEFAULTS}

# ----------------------------------------------------------------- header
st.title("🔆 Optical Diffraction Simulator")
st.caption(
    "Scalar, monochromatic, coherent light behind an aperture, computed with Fresnel, Fraunhofer "
    "and angular-spectrum propagators. All numbers come from the tested `optics` library."
)

tab_sim, tab_val, tab_res, tab_theory = st.tabs(
    ["Simulator", "Validation", "Benchmark results", "Theory"]
)

# ------------------------------------------------------------- simulator
with tab_sim:
    errors = validate_params(params)
    for e in errors:
        st.error(e)
    if not errors:
        sim = simulate(params)
        f, I = sim.field, sim.field.intensity
        m = sim.metrics
        cols = st.columns(5)
        F = m.get("fresnel_number")
        cols[0].metric("Fresnel number a²/(λz)", f"{F:.3g}" if F is not None else "–")
        cols[1].metric("Output spacing", f"{m['output_dx_um']:.3g} µm")
        cols[2].metric("Runtime", f"{sim.runtime_s * 1e3:.0f} ms")
        cols[3].metric("Power out / in", f"{m['power_ratio']:.6f}")
        if "first_ring_mm" in m:
            cols[4].metric(
                "First dark ring",
                f"{m['first_ring_mm']:.4f} mm",
                f"{m['first_ring_rel_error'] * 100:.3f} % vs Airy",
                delta_color="off",
            )
        elif "strehl" in m:
            cols[4].metric(
                "Strehl (on axis)",
                f"{m['strehl']:.4f}",
                f"exact {m['strehl_ref']:.4f}",
                delta_color="off",
            )
        elif "gaussian_L2" in m:
            cols[4].metric("Gaussian-beam L2", f"{m['gaussian_L2']:.2e}")
        for w in sim.warnings:
            st.warning(w)

        half = view_half_width(sim)
        s, unit = (1e-3, "mm") if half > 2e-3 else (1e-6, "µm")
        log_scale = st.toggle("Logarithmic intensity", value=True, key="log_scale")

        fig, axs = plt.subplots(1, 3, figsize=(17, 4.9))
        g = sim.grid
        lim = 0.75 * max(params["size_um"], params.get("size2_um", 0)) * 1e-6
        if params["aperture"] == "none":
            lim = 1.5 * params["waist_um"] * 1e-6
        axs[0].imshow(np.abs(sim.U0), extent=g.extent(1e-6), origin="lower", cmap="gray")
        axs[0].set(
            title="|U₀| in the aperture plane",
            xlabel="x [µm]",
            ylabel="y [µm]",
            xlim=(-lim * 1e6, lim * 1e6),
            ylim=(-lim * 1e6, lim * 1e6),
        )
        In = I / I.max()
        data = 10 * np.log10(np.maximum(In, 1e-6)) if log_scale else In
        im = axs[1].imshow(
            data, extent=f.grid.extent(s), origin="lower", cmap="magma" if log_scale else "inferno"
        )
        axs[1].set(
            title="Intensity [dB re peak]" if log_scale else "Intensity / peak",
            xlabel=f"x [{unit}]",
            ylabel=f"y [{unit}]",
            xlim=(-half / s, half / s),
            ylim=(-half / s, half / s),
        )
        fig.colorbar(im, ax=axs[1], fraction=0.046)
        x, prof = metrics.central_profile(I, f.grid)
        axs[2].plot(x / s, prof / I.max(), ".-", ms=3, lw=1, label=params["method"])
        if sim.airy_radius is not None and F is not None and F < 0.1:
            xf = np.linspace(-half, half, 3000)
            q = analytic.airy_q(
                np.abs(xf),
                params["size_um"] * 5e-7,
                params["wavelength_nm"] * 1e-9,
                10 ** params["log10_z"],
            )
            axs[2].plot(xf / s, analytic.airy_normalized(q), "k--", lw=1, label="Airy (analytic)")
        if log_scale:
            axs[2].set_yscale("log")
            axs[2].set_ylim(1e-6, 1.5)
        axs[2].set(
            title="Central line profile (y = 0)",
            xlabel=f"x [{unit}]",
            ylabel="I / I_max",
            xlim=(-half / s, half / s),
        )
        axs[2].legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button(
            "⬇ Line profile (CSV)", profile_csv(sim), "profile.csv", "text/csv", key="dl_csv"
        )
        d2.download_button(
            "⬇ Complex field (NPZ)",
            field_npz(sim),
            "field.npz",
            "application/octet-stream",
            key="dl_npz",
        )
        with st.expander("Sampling report"):
            st.json(sim.sampling)

# ------------------------------------------------------------ validation
with tab_val:
    st.markdown(
        "Runs eight checks against closed-form or independent results, in about a second. "
        "Tolerances are the project's acceptance criteria."
    )
    if st.button("▶ Run validation suite", key="run_validation", type="primary"):
        st.session_state["validation"] = [r.as_dict() for r in run_validation()]
    if "validation" in st.session_state:
        df = pd.DataFrame(st.session_state["validation"])
        n_pass = int(df.passed.sum())
        st.metric("Checks passed", f"{n_pass} / {len(df)}")
        df["status"] = np.where(df.passed, "✅ pass", "❌ fail")
        st.dataframe(
            df[
                [
                    "status",
                    "name",
                    "method",
                    "reference",
                    "metric",
                    "value",
                    "tolerance",
                    "runtime_s",
                ]
            ].style.format({"value": "{:.2e}", "tolerance": "{:.0e}", "runtime_s": "{:.2f}"}),
            hide_index=True,
            width="stretch",
        )

# --------------------------------------------------------------- results
with tab_res:
    sweep = RESULTS / "sweep" / "sweep_run.json"
    if sweep.exists():
        summ = json.loads(sweep.read_text())["summary"]
        c = st.columns(4)
        c[0].metric("Sweep cases", summ["n_cases"])
        c[1].metric(
            "Far-field pass",
            f"{summ['far_field_ring_pass(<3%)']} / {summ['far_field_cases(F<0.1)']}",
        )
        c[2].metric("Worst ring error", f"{summ['far_field_max_ring_rel_error']:.1e}")
        c[3].metric("Worst intensity L2", f"{summ['far_field_max_airy_norm_L2']:.1e}")
    figs = [
        ("sweep/sweep_vs_fresnel_number.png", "180-case experiment matrix versus Fresnel number"),
        ("sweep/sweep_refinement.png", "Refinement: discretisation error versus grid spacing"),
        ("method_comparison/error_vs_runtime.png", "Accuracy versus runtime"),
        ("method_comparison/on_axis_vs_z.png", "Where each method is valid"),
        ("method_comparison/runtime_scaling.png", "Runtime scaling with grid size"),
    ]
    shown = 0
    for rel, caption in figs:
        p = RESULTS / rel
        if p.exists():
            st.subheader(caption)
            st.image(str(p), width="stretch")
            shown += 1
    if not shown:
        st.info("No stored results yet. Run `make experiments` to generate them.")

# ---------------------------------------------------------------- theory
with tab_theory:
    st.markdown("**Fresnel integral** (paraxial):")
    st.latex(
        r"U(x,y,z)=\frac{e^{ikz}}{i\lambda z}\iint U_0(\xi,\eta)\,"
        r"e^{\frac{ik}{2z}\left[(x-\xi)^2+(y-\eta)^2\right]}\,d\xi\,d\eta"
    )
    st.markdown("**Fraunhofer** (far field, $F=a^2/\\lambda z\\ll1$):")
    st.latex(
        r"U=\frac{e^{ikz}e^{\frac{ik}{2z}(x^2+y^2)}}{i\lambda z}\,"
        r"\mathcal{F}\{U_0\}\!\left(\tfrac{x}{\lambda z},\tfrac{y}{\lambda z}\right)"
    )
    st.markdown("**Angular spectrum** (exact scalar):")
    st.latex(
        r"U(x,y,z)=\mathcal{F}^{-1}\!\left\{\mathcal{F}\{U_0\}\,"
        r"e^{iz\sqrt{k^2-k_x^2-k_y^2}}\right\}"
    )
    st.markdown("**Airy pattern** of a circular aperture:")
    st.latex(
        r"\frac{I}{I_0}=\left[\frac{2J_1(q)}{q}\right]^2,\quad q=ka\sin\theta,\quad "
        r"r_1\approx1.22\,\frac{\lambda z}{D}"
    )
    st.markdown("Full derivations, assumptions and results are in the README and `docs/report.md`.")
