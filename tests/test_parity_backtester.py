from __future__ import annotations

import dataclasses
from pathlib import Path

import polars as pl
import pytest

from fulfillment_lakehouse.output.ooxml_injector import inject_table
from fulfillment_lakehouse.output.summary_cubes import SummaryCubes, build_cubes
from fulfillment_lakehouse.output.workbook_writer import write_executive_workbook
from fulfillment_lakehouse.quality.parity_backtester import (
    load_golden,
    read_workbook_kpis,
    read_workbook_totals,
    reference_kpis,
    run_backtest,
    save_golden,
)
from generate_mock_data import write_template


def test_reference_kpis_equal_vectorized_kpis(tiny_gold: pl.DataFrame) -> None:
    cubes = build_cubes(tiny_gold)
    expected = reference_kpis(tiny_gold)
    assert expected.keys() == cubes.kpis.keys()
    for key, value in expected.items():
        assert cubes.kpis[key] == pytest.approx(value), key


def test_consistent_inputs_pass_every_check(tiny_gold: pl.DataFrame) -> None:
    report = run_backtest(tiny_gold, build_cubes(tiny_gold))
    assert report.passed
    assert len(report.checks) >= 8 + 6
    assert report.to_dict()["failed_checks"] == 0


def test_tampered_kpi_is_detected(tiny_gold: pl.DataFrame) -> None:
    cubes = build_cubes(tiny_gold)
    kpis = dict(cubes.kpis)
    kpis["total_value"] = kpis["total_value"] + 0.5
    broken = SummaryCubes(kpis, cubes.tables)
    report = run_backtest(tiny_gold, broken)
    assert not report.passed
    assert [c.name for c in report.failures] == ["kpi.total_value"]
    assert report.failures[0].abs_diff == pytest.approx(0.5)


def test_tolerance_is_respected(tiny_gold: pl.DataFrame) -> None:
    cubes = build_cubes(tiny_gold)
    kpis = dict(cubes.kpis)
    kpis["avg_age_days"] += 1e-9
    nudged = SummaryCubes(kpis, cubes.tables)
    assert run_backtest(tiny_gold, nudged, tolerance=1e-6).passed
    assert not run_backtest(tiny_gold, nudged, tolerance=1e-12).passed


def test_golden_file_round_trip_and_drift(tiny_gold: pl.DataFrame, tmp_path: Path) -> None:
    cubes = build_cubes(tiny_gold)
    golden = tmp_path / "golden.json"
    assert run_backtest(tiny_gold, cubes, golden_path=golden).skipped
    save_golden(cubes.kpis, golden)
    assert load_golden(golden) is not None
    assert run_backtest(tiny_gold, cubes, golden_path=golden).passed

    drifted = tiny_gold.with_columns(
        pl.when(pl.col("order_id") == tiny_gold["order_id"][0]).then(0).otherwise(pl.col("quantity")).alias("quantity")
    )
    report = run_backtest(drifted, build_cubes(drifted), golden_path=golden)
    assert not report.passed
    assert any(c.name == "golden.total_units" for c in report.failures)


def test_injected_and_summary_workbooks_are_verified(tiny_gold: pl.DataFrame, tmp_path: Path) -> None:
    template = tmp_path / "t.xlsx"
    write_template(template)
    data_path = tmp_path / "backlog.xlsx"
    inject_table(template, data_path, tiny_gold)
    cubes = build_cubes(tiny_gold)
    summary = write_executive_workbook(cubes, tmp_path / "summary.xlsx")

    totals = read_workbook_totals(data_path)
    assert totals["rows"] == tiny_gold.height
    assert set(read_workbook_kpis(summary)) == set(cubes.kpis)

    report = run_backtest(
        tiny_gold, cubes, data_workbooks={"backlog": (data_path, tiny_gold)}, summary_workbook=summary
    )
    assert report.passed
    assert any(c.name.startswith("workbook.backlog") for c in report.checks)
    assert any(c.name.startswith("summary_workbook.") for c in report.checks)


def test_truncated_workbook_fails_the_row_count_check(tiny_gold: pl.DataFrame, tmp_path: Path) -> None:
    template = tmp_path / "t.xlsx"
    write_template(template)
    truncated = tmp_path / "short.xlsx"
    inject_table(template, truncated, tiny_gold.head(2))
    report = run_backtest(tiny_gold, build_cubes(tiny_gold), data_workbooks={"backlog": (truncated, tiny_gold)})
    assert not report.passed
    assert "workbook.backlog.rows" in {c.name for c in report.failures}


def test_missing_golden_key_counts_as_failure(tiny_gold: pl.DataFrame, tmp_path: Path) -> None:
    golden = tmp_path / "golden.json"
    golden.write_text('{"unknown_metric": 1}', encoding="utf-8")
    report = run_backtest(tiny_gold, build_cubes(tiny_gold), golden_path=golden)
    assert not report.passed


def test_report_is_serialized(tiny_gold: pl.DataFrame, tmp_path: Path) -> None:
    report = run_backtest(tiny_gold, build_cubes(tiny_gold))
    path = report.write_json(tmp_path / "sub" / "report.json")
    assert path.exists() and '"passed": true' in path.read_text(encoding="utf-8")
    assert dataclasses.is_dataclass(report.checks[0])
