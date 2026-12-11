from __future__ import annotations

import subprocess
from pathlib import Path

import polars as pl
import pytest
from PIL import Image

from fulfillment_lakehouse.output import visual_renderer as vr
from fulfillment_lakehouse.output.summary_cubes import build_cubes


@pytest.fixture()
def cubes(tiny_gold: pl.DataFrame):  # type: ignore[no-untyped-def]
    return build_cubes(tiny_gold)


def test_pillow_engine_draws_a_valid_png(cubes, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    out = tmp_path / "nested" / "dash.png"
    result = vr.render_dashboard(cubes, out, engine="pillow", as_of_label="As of test")
    assert result.engine == "pillow" and result.fallback_reason is None
    with Image.open(out) as image:
        assert image.format == "PNG"
        assert image.width == vr.PAGE_WIDTH and image.height > 600
        assert len(image.convert("RGB").getcolors(maxcolors=1_000_000) or []) > 3


def test_missing_browser_falls_back_to_pillow(cubes, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    result = vr.render_dashboard(cubes, tmp_path / "d.png", engine="chromium", browser_path=tmp_path / "no-browser.exe")
    assert result.engine == "pillow"
    assert result.fallback_reason == "no Chromium-compatible browser found"
    assert result.path.exists()


def test_browser_failure_falls_back(cubes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    fake = tmp_path / "fake-browser"
    fake.write_text("")
    monkeypatch.setattr(vr.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 3, b"", b"boom"))
    result = vr.render_dashboard(cubes, tmp_path / "d.png", "auto", browser_path=fake)
    assert result.engine == "pillow"
    assert "code 3" in (result.fallback_reason or "")


def test_browser_timeout_falls_back(cubes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    fake = tmp_path / "fake-browser"
    fake.write_text("")

    def hang(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise subprocess.TimeoutExpired(cmd="x", timeout=0.1)

    monkeypatch.setattr(vr.subprocess, "run", hang)
    result = vr.render_dashboard(cubes, tmp_path / "d.png", "chromium", browser_path=fake, timeout_seconds=0.1)
    assert result.engine == "pillow"
    assert "TimeoutExpired" in (result.fallback_reason or "")


def test_browser_success_path_copies_screenshot(cubes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    fake = tmp_path / "fake-browser"
    fake.write_text("")

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        shot = next(a for a in command if a.startswith("--screenshot=")).split("=", 1)[1]
        assert any(a.startswith("--user-data-dir=") for a in command), "isolated profile expected"
        Image.new("RGB", (10, 10), "white").save(shot, format="PNG")
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(vr.subprocess, "run", fake_run)
    result = vr.render_dashboard(cubes, tmp_path / "d.png", "auto", browser_path=fake)
    assert result.engine == "chromium" and result.fallback_reason is None


def test_unknown_engine_is_rejected(cubes, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        vr.render_dashboard(cubes, tmp_path / "d.png", engine="gpu")


def test_html_is_escaped_and_complete(cubes) -> None:  # type: ignore[no-untyped-def]
    html_text = vr.build_dashboard_html(cubes, as_of_label="<b>as of</b>")
    assert "&lt;b&gt;as of&lt;/b&gt;" in html_text
    assert html_text.count("<table>") == len(vr.dashboard_tables(cubes))
    assert "Open orders" in html_text


def test_value_formatting() -> None:
    assert vr.format_value("Breach rate", 0.1234) == "12.3%"
    assert vr.format_value("Value", 1234.5) == "1,234.50"
    assert vr.format_value("Orders", 12345) == "12,345"
    assert vr.format_value("x", None) == ""
    assert vr.format_kpi("breach_rate", 0.5) == "50.0%"
    assert vr.format_kpi("open_orders", 1200) == "1,200"
