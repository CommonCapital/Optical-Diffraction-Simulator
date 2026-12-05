"""Config-driven simulation pipeline used by the CLI and the experiments.

Pipeline: Grid -> Source x Aperture (x optional Zernike phase) -> Propagator
-> Detector (intensity) -> metrics against an analytic reference -> files.
"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np

from . import analytic, aperture, metrics, sampling, source
from .grid import Grid
from .propagation import Field, propagate
from .zernike import phase_screen


def build_grid(cfg: dict) -> Grid:
    """Grid from ``{n, dx}`` or ``{nx, ny, dx, dy}``."""
    nx = int(cfg.get("nx", cfg.get("n")))
    ny = int(cfg.get("ny", cfg.get("n", nx)))
    dx = float(cfg["dx"])
    dy = float(cfg.get("dy", dx))
    return Grid(nx, ny, dx, dy)


def build_input(config: dict) -> tuple[np.ndarray, Grid]:
    """Incident field x aperture (x aberration) on the input grid."""
    wl = float(config["wavelength"])
    grid = build_grid(config["grid"])
    U = source.from_config(grid, wl, config.get("source", {"type": "plane_wave"}))
    ap_cfg = config.get("aperture", {"type": "none"})
    U = U * aperture.from_config(grid, ap_cfg)
    ab = config.get("aberration")
    if ab:
        radius = float(ab.get("radius", ap_cfg.get("diameter", grid.width) / 2))
        U = U * phase_screen(grid, radius, {int(k): v for k, v in ab["zernike"].items()})
    return U, grid


def run_propagation(U0: np.ndarray, grid: Grid, config: dict) -> tuple[Field, dict]:
    """Propagate according to ``config['propagation']``; return field and timings."""
    wl = float(config["wavelength"])
    p = dict(config["propagation"])
    method = p.pop("method")
    z = float(p.pop("z"))
    kwargs = {}
    if "pad_to" in p:
        kwargs["pad_to"] = int(p["pad_to"])
    if method == "angular_spectrum" and "band_limit" in p:
        kwargs["band_limit"] = bool(p["band_limit"])
    if method == "fresnel_direct" and "output" in p:
        og = build_grid(p["output"])
        kwargs = {"x_out": og.x, "y_out": og.y}
    tracemalloc.start()
    t0 = time.perf_counter()
    field = propagate(U0, grid, wl, z, method, **kwargs)
    runtime = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return field, {"runtime_s": runtime, "peak_memory_MB": peak / 2**20}


def analyse(field: Field, U0: np.ndarray, grid: Grid, config: dict) -> tuple[dict, object, float]:
    """Compare against the configured analytic reference.

    Returns ``(metrics, reference_callable_or_None, zoom_half_width)``.
    """
    wl, z = field.wavelength, field.z
    an = config.get("analysis", {})
    ref_kind = an.get("reference", "none")
    ap = config.get("aperture", {})
    out: dict = {
        "method": field.method,
        "wavelength_m": wl,
        "z_m": z,
        "output_dx_m": field.grid.dx,
        "power_ratio_out_in": metrics.power(field.U, field.grid) / metrics.power(U0, grid),
    }
    reference, zoom = None, an.get("zoom")
    I = field.intensity

    if ref_kind == "airy":
        D = float(ap["diameter"])
        a = D / 2
        r1_ref = analytic.airy_first_dark_radius(D, wl, z)
        r1_num = metrics.first_ring_radius(I, field.grid)
        out.update(
            {
                "fresnel_number": analytic.fresnel_number(a, wl, z),
                "first_ring_ref_m": r1_ref,
                "first_ring_num_m": r1_num,
                "first_ring_rel_error": abs(r1_num - r1_ref) / r1_ref,
            }
        )
        zoom = zoom or 4 * r1_ref
        R = float(an.get("compare_radius", 3 * r1_ref))
        r = np.sqrt(field.grid.r2())
        sel = r <= R
        I_ref_abs = analytic.airy_intensity(r, a, wl, z)
        out["peak_intensity_rel_error"] = abs(
            I[field.grid.ny // 2, field.grid.nx // 2]
            / I_ref_abs[field.grid.ny // 2, field.grid.nx // 2]
            - 1
        )
        In = I / I[field.grid.ny // 2, field.grid.nx // 2]
        Iref_n = I_ref_abs / I_ref_abs.max()
        out["compare_radius_m"] = R
        out["normalized_intensity_L2"] = metrics.relative_l2(In[sel], Iref_n[sel])
        out["absolute_intensity_L2"] = metrics.relative_l2(I[sel], I_ref_abs[sel])
        reference = lambda rr: analytic.airy_normalized(analytic.airy_q(rr, a, wl, z))  # noqa: E731

    elif ref_kind == "defocus":
        D = float(ap["diameter"])
        c4 = float(config["aberration"]["zernike"].get(4, config["aberration"]["zernike"].get("4")))
        i0 = (np.pi * (D / 2) ** 2 / (wl * z)) ** 2
        s_num = I[field.grid.ny // 2, field.grid.nx // 2] / i0
        s_ref = analytic.defocus_on_axis_strehl(c4, D / 2, wl, z)
        out.update(
            {
                "defocus_waves_rms": c4,
                "strehl_num": s_num,
                "strehl_ref": s_ref,
                "strehl_rel_error": abs(s_num - s_ref) / s_ref,
            }
        )
        zoom = zoom or 4 * analytic.airy_first_dark_radius(D, wl, z)

    elif ref_kind == "rectangle":
        wx, wy = float(ap["width_x"]), float(ap["width_y"])
        Iref = analytic.rectangle_intensity(field.grid.x, field.grid.y, wx, wy, wl, z)
        R = float(an.get("compare_radius", 3 * wl * z / min(wx, wy)))
        sel = (np.abs(field.grid.x)[None, :] <= R) & (np.abs(field.grid.y)[:, None] <= R)
        out["absolute_intensity_L2"] = metrics.relative_l2(I[sel], Iref[sel])
        x1 = metrics.first_minimum(
            field.grid.x[field.grid.nx // 2 :], I[field.grid.ny // 2, field.grid.nx // 2 :]
        )
        out["first_zero_x_ref_m"] = wl * z / wx
        out["first_zero_x_num_m"] = x1
        out["first_zero_x_rel_error"] = abs(x1 - wl * z / wx) / (wl * z / wx)
        zoom = zoom or 4 * wl * z / min(wx, wy)
        reference = lambda xx: analytic.slit_normalized(xx, wx, wl, z)  # noqa: E731

    elif ref_kind == "gaussian":
        w0 = float(config["source"]["waist"])
        Uref = analytic.gaussian_beam(field.grid.x, field.grid.y, w0, wl, z)
        out["complex_field_L2"] = metrics.relative_l2(field.U, Uref)
        out["intensity_L2"] = metrics.relative_l2(I, np.abs(Uref) ** 2)
        w_num = metrics.second_moment_radius(I, field.grid)
        w_ref = w0 * np.sqrt(1 + (z / (np.pi * w0**2 / wl)) ** 2)
        out.update(
            {
                "beam_radius_num_m": w_num,
                "beam_radius_ref_m": w_ref,
                "beam_radius_rel_error": abs(w_num - w_ref) / w_ref,
            }
        )
        zoom = zoom or 3 * w_ref

    return out, reference, zoom


def run(
    config: dict, out_dir: str | Path | None = None, plots: bool = True, save_field: bool = True
) -> dict:
    """Run one configured simulation; write outputs if ``out_dir`` is given."""
    from . import io

    seed = int(config.get("seed", 0))
    np.random.default_rng(seed)  # no stochastic steps yet; seed recorded for provenance
    U0, grid = build_input(config)
    field, perf = run_propagation(U0, grid, config)
    used_grid = field.info.get("input_grid", grid)
    rep = sampling.check(
        used_grid,
        field.wavelength,
        field.z,
        float(config.get("aperture", {}).get("diameter", 0)) / 2 or None,
    )
    m, reference, zoom = analyse(field, U0, grid, config)
    m.update(perf)
    m["name"] = config.get("name", "run")
    result = {"metrics": m, "sampling": rep.as_dict(), "field": field, "U0": U0, "grid": grid}

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = io.run_metadata(config, seed)
        meta.update({"metrics": m, "sampling": rep.as_dict()})
        io.save_json(out / "run.json", meta)
        io.save_metrics_csv(out / "metrics.csv", [m])
        if save_field:
            io.save_field_h5(
                out / "field.h5",
                field,
                U0,
                grid,
                {"config": config, "git_commit": meta["git_commit"]},
            )
        if plots:
            from .plotting import summary_figure

            ap_zoom = config.get("aperture", {}).get("diameter")
            summary_figure(
                out / "summary",
                U0,
                grid,
                field,
                reference,
                zoom,
                0.75 * ap_zoom if ap_zoom else None,
                svg=bool(config.get("analysis", {}).get("svg", False)),
            )
    return result
