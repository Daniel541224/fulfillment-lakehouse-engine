from __future__ import annotations

import dataclasses
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from openpyxl import load_workbook

from fulfillment_lakehouse.cli import main
from fulfillment_lakehouse.config import Settings, normalize_header
from fulfillment_lakehouse.logging_config import JsonFormatter, KeyValueFormatter
from fulfillment_lakehouse.pipeline import PipelineResult, run_pipeline


def test_full_run_produces_every_deliverable(full_run: tuple[Settings, PipelineResult]) -> None:
    settings, result = full_run
    out = settings.output_dir
    assert (out / "orders_backlog.xlsx").exists()
    assert (out / "executive_summary.xlsx").exists()
    assert (out / "dashboard.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (out / "parity_report.json").exists()
    assert list((out / "satellites").glob("*.xlsx"))
    assert (settings.gold_dir / "orders_gold.parquet").exists()
    assert result.render == {"engine": "pillow", "fallback_reason": None}
    assert result.ingestion["repaired_files"] == 1
    assert result.parity is not None and result.parity.passed
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["parity"]["passed"] is True
    assert set(summary["timings_seconds"]) >= {"ingest", "sync", "enrich", "partition", "total"}


def test_satellite_workbooks_add_up_to_the_backlog(full_run: tuple[Settings, PipelineResult]) -> None:
    settings, result = full_run
    total = 0
    for path in (settings.output_dir / "satellites").glob("*.xlsx"):
        sheet = load_workbook(path, read_only=True)["Data"]
        total += sum(1 for _ in sheet.iter_rows(min_row=2, values_only=True))
    assert total == result.kpis["open_orders"]


def test_fast_mode_skips_workbooks_but_still_verifies(settings: Settings) -> None:
    result = run_pipeline(settings, "fast")
    assert result.render is None
    assert not (settings.output_dir / "orders_backlog.xlsx").exists()
    assert (settings.gold_dir / "orders_gold.parquet").exists()
    assert result.parity is not None and result.parity.passed


def test_second_run_is_idempotent(settings: Settings) -> None:
    first = run_pipeline(settings, "fast")
    second = run_pipeline(settings, "fast")
    assert second.sync["inserted"] == 0 and second.sync["updated"] == 0
    assert second.kpis == first.kpis


def test_as_of_override_changes_sla_results(settings: Settings) -> None:
    base = run_pipeline(settings, "fast")
    later = run_pipeline(dataclasses.replace(settings, as_of=base.as_of + timedelta(days=10)), "fast")
    assert later.kpis["sla_breached"] > base.kpis["sla_breached"]
    assert later.as_of > base.as_of


def test_unknown_mode_and_missing_inputs(settings: Settings, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        run_pipeline(settings, "turbo")
    empty = dataclasses.replace(settings, data_dir=tmp_path / "nothing")
    with pytest.raises(FileNotFoundError):
        run_pipeline(empty, "fast")


def test_cli_run_report_and_backtest(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    common = [
        "--data-dir",
        str(settings.data_dir),
        "--lakehouse-dir",
        str(settings.lakehouse_dir),
        "--output-dir",
        str(settings.output_dir),
        "--render-engine",
        "pillow",
        "--log-level",
        "ERROR",
    ]
    assert main(["run", "--mode", "fast", "--update-golden", *common]) == 0
    assert "parity backtest: PASSED" in capsys.readouterr().out
    assert settings.golden_path.exists()
    assert main(["report", *common]) == 0
    assert (settings.output_dir / "dashboard.png").exists()
    assert main(["backtest", *common]) == 0


def test_cli_reports_missing_gold_layer(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "backtest",
            "--lakehouse-dir",
            str(settings.lakehouse_dir),
            "--output-dir",
            str(settings.output_dir),
            "--log-level",
            "ERROR",
        ]
    )
    assert code == 2
    assert "gold layer missing" in capsys.readouterr().err


def test_settings_from_env_parsing() -> None:
    cfg = Settings.from_env(
        {
            "FLH_LOOKBACK_DAYS": "5",
            "FLH_AS_OF": "2026-01-01T10:00:00",
            "FLH_RENDER_ENGINE": "PILLOW",
            "FLH_BROWSER_PATH": "browser",
        }
    )
    assert cfg.lookback_days == 5
    assert cfg.as_of == datetime(2026, 1, 1, 10)
    assert cfg.render_engine == "pillow"
    assert cfg.browser_path == Path("browser")
    assert Settings.from_env({}).data_dir == Path("data")
    with pytest.raises(ValueError):
        Settings.from_env({"FLH_RENDER_ENGINE": "gpu"})


def test_normalize_header() -> None:
    assert normalize_header("  Order No. ") == "order_no"
    assert normalize_header("Unit-Price (USD)") == "unit_price_usd"


def test_log_formatters_render_extra_fields() -> None:
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello", (), None)
    record.rows = 3
    assert json.loads(JsonFormatter().format(record))["rows"] == 3
    assert "rows=3" in KeyValueFormatter().format(record)
