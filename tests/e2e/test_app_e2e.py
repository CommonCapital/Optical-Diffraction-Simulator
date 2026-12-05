"""Browser end-to-end tests of the Streamlit front end (Playwright).

These start the real app server, open it in a browser and use it the way a person
would: read the page, pick a preset, move to tabs, press buttons.

Run:  pytest -m e2e                      (Chromium installed by `playwright install`)
      pytest -m e2e --browser-channel chrome   (use a local Google Chrome)
Set SAVE_SCREENSHOTS=docs/images to refresh the README screenshots.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import Page, expect  # noqa: E402

pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(__file__).parent / "artifacts"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def app_url():
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app" / "streamlit_app.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("Streamlit server did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def _shot(page: Page, name: str) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / f"{name}.png"), full_page=True)
    target = os.environ.get("SAVE_SCREENSHOTS")
    if target:
        (ROOT / target).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(ROOT / target / f"app_{name}.png"), full_page=False)


def _wait_idle(page: Page) -> None:
    """Wait until Streamlit has finished rerunning the script."""
    page.wait_for_timeout(300)
    expect(page.get_by_test_id("stStatusWidget")).to_have_count(0, timeout=60_000)


def _select(page: Page, label: str, option: str) -> None:
    """Pick ``option`` in the selectbox labelled ``label`` (an ARIA combobox)."""
    page.get_by_role("combobox", name=label).click()
    page.get_by_role("option", name=option, exact=True).click()
    _wait_idle(page)


@pytest.fixture
def app(page: Page, app_url: str) -> Page:
    page.set_viewport_size({"width": 1500, "height": 950})
    page.goto(app_url)
    expect(page.get_by_role("heading", name="Optical Diffraction Simulator")).to_be_visible(
        timeout=60_000
    )
    _wait_idle(page)
    return page


def test_landing_page_shows_airy_benchmark(app: Page):
    expect(app.get_by_text("First dark ring")).to_be_visible()
    expect(app.get_by_text("3.244", exact=False).first).to_be_visible()
    expect(app.locator("[data-testid='stImage'], img").first).to_be_visible()
    _shot(app, "simulator")


def test_preset_switch_updates_results(app: Page):
    _select(app, "Preset", "Defocused pupil (0.25 waves)")
    expect(app.get_by_text("Strehl (on axis)")).to_be_visible(timeout=60_000)
    expect(app.get_by_text("exact 0.0209")).to_be_visible()
    _shot(app, "defocus")


def test_validation_tab_all_checks_pass(app: Page):
    app.get_by_role("tab", name="Validation").click()
    app.get_by_role("button", name="Run validation suite").click()
    _wait_idle(app)
    expect(app.get_by_text("8 / 8")).to_be_visible(timeout=60_000)
    _shot(app, "validation")


def test_results_and_theory_tabs(app: Page):
    app.get_by_role("tab", name="Benchmark results").click()
    expect(app.get_by_text("Sweep cases")).to_be_visible()
    _shot(app, "results")
    app.get_by_role("tab", name="Theory").click()
    expect(app.locator(".katex").first).to_be_visible()
    _shot(app, "theory")


def test_bad_input_shows_error_message(app: Page):
    _select(app, "Aperture", "annulus")
    slider = app.get_by_role("slider", name="Inner diameter [µm]")
    slider.focus()
    for _ in range(60):  # 50 -> 110 µm, larger than the 100 µm outer diameter
        slider.press("ArrowRight")
    _wait_idle(app)
    expect(app.get_by_text("inner diameter must be smaller", exact=False)).to_be_visible(
        timeout=60_000
    )
