"""Front-end tests: drive the Streamlit app headlessly through its widgets.

Streamlit's AppTest runs the real script and lets the test set widgets, click
buttons and read what the user would see (metrics, warnings, errors, tables).
"""

from pathlib import Path

import numpy as np
import pytest

from optics.explorer import DEFAULTS, PRESETS, field_npz, profile_csv, simulate, validate_params

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _app():
    return AppTest.from_file(APP, default_timeout=180).run()


def _metric(at, label):
    for m in at.metric:
        if m.label == label:
            return m
    raise AssertionError(f"metric {label!r} not shown; have {[m.label for m in at.metric]}")


def test_app_loads_with_airy_benchmark():
    at = _app()
    assert not at.exception
    assert at.title[0].value.endswith("Optical Diffraction Simulator")
    assert _metric(at, "Fresnel number a²/(λz)").value == "0.0094"
    ring = float(_metric(at, "First dark ring").value.split()[0])
    assert ring == pytest.approx(3.2443, rel=0.03)  # manual acceptance: < 3 %
    assert float(_metric(at, "Power out / in").value) == pytest.approx(1.0)
    assert not at.warning and not at.error


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_preset_runs(preset):
    at = _app()
    at.selectbox(key="preset").select(preset).run()
    assert not at.exception, at.exception
    assert not at.error
    assert at.session_state["method"] == PRESETS[preset]["method"]


def test_near_field_does_not_compare_with_airy():
    at = _app()
    at.selectbox(key="preset").select("Near field (F ≈ 0.94)").run()
    labels = [m.label for m in at.metric]
    assert "First dark ring" not in labels  # Airy is a far-field result
    assert float(_metric(at, "Power out / in").value) > 0.99  # window contains the field
    assert not at.warning


def test_changing_wavelength_moves_the_ring():
    at = _app()
    r532 = float(_metric(at, "First dark ring").value.split()[0])
    at.slider(key="wavelength_nm").set_value(650).run()
    r650 = float(_metric(at, "First dark ring").value.split()[0])
    assert r650 / r532 == pytest.approx(650 / 532, rel=1e-3)  # r1 ∝ λ


def test_fraunhofer_in_near_field_warns():
    at = _app()
    at.selectbox(key="method").select("fraunhofer_fft").run()
    at.slider(key="log10_z").set_value(-2.5).run()
    assert any("Fraunhofer approximation is not valid" in w.value for w in at.warning)


def test_unbandlimited_asm_far_away_warns():
    at = _app()
    at.selectbox(key="method").select("angular_spectrum").run()
    at.checkbox(key="band_limit").uncheck().run()
    at.slider(key="log10_z").set_value(-1.0).run()
    msgs = " ".join(w.value for w in at.warning)
    assert "undersampled" in msgs or "wrap-around" in msgs


def test_aperture_too_large_shows_error_not_crash():
    at = _app()
    at.select_slider(key="n").set_value(128).run()
    at.slider(key="size_um").set_value(250).run()
    assert not at.exception
    assert any("does not fit" in e.value for e in at.error)


def test_annulus_inner_larger_than_outer_is_rejected():
    at = _app()
    at.selectbox(key="aperture").select("annulus").run()
    at.slider(key="size_um").set_value(60).run()
    at.slider(key="size2_um").set_value(80).run()
    assert any("inner diameter" in e.value.lower() for e in at.error)


def test_validation_button_runs_all_checks():
    at = _app()
    at.button(key="run_validation").click().run()
    assert _metric(at, "Checks passed").value == "8 / 8"
    assert len(at.dataframe) == 1


def test_theory_tab_renders_equations():
    at = _app()
    assert len(at.latex) == 4  # Fresnel, Fraunhofer, angular spectrum, Airy


# ------------------------------------------------- explorer (UI logic) units
def test_validate_params_ok_for_defaults():
    assert validate_params(DEFAULTS) == []


def test_downloads_are_well_formed():
    sim = simulate({**DEFAULTS, "n": 128, "pad_factor": 2, "size_um": 50})
    lines = profile_csv(sim).decode().splitlines()
    assert lines[0] == "x_m,intensity,intensity_normalised"
    assert len(lines) == 257
    import io

    data = np.load(io.BytesIO(field_npz(sim)))
    assert data["U"].shape == (256, 256) and data["U"].dtype == np.complex128
