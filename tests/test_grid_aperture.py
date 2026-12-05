import numpy as np
import pytest

from optics import Grid, aperture, crop_field, pad_field, source


@pytest.mark.parametrize("n", [8, 9])
def test_origin_at_n_over_2(n):
    g = Grid.square(n, 0.5)
    assert g.x[n // 2] == 0.0 and g.y[n // 2] == 0.0
    assert g.fx[n // 2] == 0.0
    assert np.allclose(np.diff(g.x), 0.5)


@pytest.mark.parametrize("n0,n1", [(8, 16), (9, 16), (8, 15), (7, 21)])
def test_pad_crop_roundtrip_keeps_origin(n0, n1):
    U = np.zeros((n0, n0))
    U[n0 // 2, n0 // 2] = 1.0
    P = pad_field(U, n1)
    assert P[n1 // 2, n1 // 2] == 1.0
    assert np.array_equal(crop_field(P, n0), U)


def test_invalid_grid():
    with pytest.raises(ValueError):
        Grid(0, 4, 1.0, 1.0)
    with pytest.raises(ValueError):
        Grid(4, 4, -1.0, 1.0)


def test_rectangle_area_exact():
    g = Grid.square(256, 1e-6)
    for wx, wy in [(50e-6, 20e-6), (33.3e-6, 71.7e-6)]:
        m = aperture.rectangle(g, wx, wy)
        assert aperture.open_area(m, g) == pytest.approx(wx * wy, rel=1e-12)
        assert m.min() >= 0 and m.max() <= 1


def test_slit_is_open_along_other_axis():
    g = Grid.square(64, 1e-6)
    m = aperture.slit(g, 10e-6, axis="x")
    assert np.all(m[:, g.nx // 2] == 1.0)
    assert np.sum(m[0]) * g.dx == pytest.approx(10e-6)


def test_circle_area_converges():
    D = 100e-6
    exact = np.pi * D**2 / 4
    errs_bin, errs_ss = [], []
    for dx in [4e-6, 2e-6, 1e-6, 0.5e-6]:
        g = Grid.square(int(160e-6 / dx), dx)
        errs_bin.append(abs(aperture.open_area(aperture.circle(g, D), g) - exact) / exact)
        errs_ss.append(
            abs(aperture.open_area(aperture.circle(g, D, supersample=4), g) - exact) / exact
        )
    assert errs_bin[-1] < errs_bin[0]
    assert errs_ss[-1] < 1e-3
    # supersampling is at least as accurate on average
    assert np.mean(errs_ss) <= np.mean(errs_bin)


def test_circle_diameter_along_axis():
    g = Grid.square(256, 1e-6)
    m = aperture.circle(g, 100e-6, supersample=8)
    width = np.sum(m[g.ny // 2]) * g.dx
    assert width == pytest.approx(100e-6, rel=0.01)


def test_annulus_area():
    g = Grid.square(512, 0.5e-6)
    m = aperture.annulus(g, 100e-6, 40e-6, supersample=4)
    assert aperture.open_area(m, g) == pytest.approx(np.pi / 4 * (100e-6**2 - 40e-6**2), rel=2e-3)
    with pytest.raises(ValueError):
        aperture.annulus(g, 40e-6, 100e-6)


def test_plane_wave_and_gaussian():
    g = Grid.square(64, 1e-6)
    pw = source.plane_wave(g, 500e-9)
    assert np.allclose(pw, 1.0)
    tilt = source.plane_wave(g, 500e-9, angle_x=0.01)
    k = 2 * np.pi / 500e-9
    assert np.allclose(np.angle(tilt[0, g.nx // 2 + 1]), k * np.sin(0.01) * g.dx)
    gb = source.gaussian(g, 10e-6)
    assert gb[g.ny // 2, g.nx // 2] == 1.0
    # 1/e amplitude at r = w0
    assert abs(gb[g.ny // 2, g.nx // 2 + 10]) == pytest.approx(np.exp(-1))
