import json

import numpy as np
import pytest

from optics import Grid, analytic, metrics, sampling, zernike
from optics.cli import main
from optics.io import load_config, load_field_h5


def test_airy_function_limits():
    assert analytic.airy_normalized(np.array([0.0]))[0] == 1.0
    assert analytic.airy_normalized(np.array([analytic.J1_FIRST_ZERO]))[0] < 1e-25
    assert analytic.J1_FIRST_ZERO / np.pi == pytest.approx(1.2197, abs=1e-4)


def test_on_axis_fresnel_vs_exact_far():
    a, wl = 50e-6, 532e-9
    z = np.array([0.01, 0.1, 1.0])
    assert np.allclose(
        analytic.circ_on_axis_fresnel(a, wl, z), analytic.circ_on_axis_exact(a, wl, z), rtol=2e-3
    )


def test_first_minimum_parabolic_refinement():
    r = np.linspace(0, 10, 41)
    I = (r - 3.3) ** 2 + 1.0
    I[0] = 100.0
    assert metrics.first_minimum(r, I, "parabola") == pytest.approx(3.3, abs=1e-9)
    assert metrics.first_minimum(r, I) == pytest.approx(3.3, abs=1e-5)
    assert np.isnan(metrics.first_minimum(r, -r))


def test_relative_l2():
    assert metrics.relative_l2(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0
    with pytest.raises(ValueError):
        metrics.relative_l2(np.ones(2), np.zeros(2))


def test_radial_average_constant():
    g = Grid.square(64, 1.0)
    r, I = metrics.radial_average(np.full(g.shape, 3.0), g)
    assert np.allclose(I, 3.0)


@pytest.mark.parametrize(
    "j,nm",
    [
        (1, (0, 0)),
        (2, (1, 1)),
        (3, (1, -1)),
        (4, (2, 0)),
        (5, (2, -2)),
        (6, (2, 2)),
        (7, (3, -1)),
        (8, (3, 1)),
        (11, (4, 0)),
    ],
)
def test_noll_mapping(j, nm):
    assert zernike.noll_to_nm(j) == nm


def test_zernike_orthonormal():
    g = Grid.square(400, 1 / 190)
    X, Y = g.mesh()
    rho, th = np.hypot(X, Y), np.arctan2(Y, X)
    disk = rho <= 1
    Z = [zernike.zernike(j, rho, th)[disk] for j in range(1, 12)]
    G = np.array([[np.mean(a * b) for b in Z] for a in Z])
    assert np.allclose(G, np.eye(11), atol=0.02)


def test_sampling_critical_distance():
    g = Grid.square(512, 1e-6)
    rep = sampling.check(g, 532e-9, 0.5, 50e-6)
    assert rep.critical_distance == pytest.approx(512e-12 / 532e-9)
    assert rep.fresnel_fft_chirp_ok and not rep.angular_spectrum_chirp_ok
    assert rep.far_field


def test_load_config_coerces_scientific_notation(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("wavelength: 532e-9\ngrid: {n: 64, dx: 1e-6}\nname: x\n")
    cfg = load_config(p)
    assert cfg["wavelength"] == 532e-9 and cfg["grid"]["dx"] == 1e-6
    assert cfg["name"] == "x"


def test_cli_end_to_end(tmp_path):
    cfg = tmp_path / "small.yaml"
    cfg.write_text(
        "name: small\nwavelength: 532e-9\ngrid: {n: 128, dx: 1e-6}\n"
        "aperture: {type: circle, diameter: 50e-6, supersample: 2}\n"
        "propagation: {method: fresnel_fft, z: 0.5, pad_to: 512}\n"
        "analysis: {reference: airy}\n"
    )
    out = tmp_path / "out"
    assert main(["--config", str(cfg), "--out", str(out)]) == 0
    for f in ["run.json", "metrics.csv", "field.h5", "summary.png"]:
        assert (out / f).exists()
    meta = json.loads((out / "run.json").read_text())
    assert meta["metrics"]["first_ring_rel_error"] < 0.03
    assert "versions" in meta and "git_commit" in meta
    data = load_field_h5(out / "field.h5")
    assert data["U"].shape == (512, 512)


@pytest.mark.parametrize("c4", [0.05, 0.1, 0.25])
def test_defocus_on_axis_strehl(c4):
    from optics import Grid, aperture, fresnel_direct
    from optics.zernike import phase_screen

    wl, D, z = 532e-9, 100e-6, 0.5
    g = Grid.square(512, 0.25e-6)
    U0 = aperture.circle(g, D, supersample=4) * phase_screen(g, D / 2, {4: c4})
    f = fresnel_direct(U0, g, wl, z, np.array([0.0]), np.array([0.0]))
    s_num = np.abs(f.U[0, 0]) ** 2 / (np.pi * (D / 2) ** 2 / (wl * z)) ** 2
    assert s_num == pytest.approx(analytic.defocus_on_axis_strehl(c4, D / 2, wl, z), rel=1e-3)


def test_cli_validate_passes(capsys):
    assert main(["--validate"]) == 0
    assert "8/8 checks passed" in capsys.readouterr().out
