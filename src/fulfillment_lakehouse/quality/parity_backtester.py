"""Automated numeric parity checks between independent computation paths.

The backtester recomputes headline KPIs with plain Python loops (no Polars), then
compares them against the vectorized cubes, the written workbooks and an optional
golden KPI file.  Any drift in business rules or in the output writers shows up
as a failed check.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import polars as pl
from openpyxl import load_workbook

from fulfillment_lakehouse.output.summary_cubes import (
    CrossTabTable,
    ForecastCrossTab,
    HierarchyTable,
    SimpleTable,
    SummaryCubes,
)
from fulfillment_lakehouse.output.workbook_writer import (
    KPI_FIRST_ROW,
    KPI_LABELS,
    OVERVIEW_SHEET,
)


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One numeric comparison."""

    name: str
    expected: float
    actual: float
    passed: bool
    abs_diff: float


@dataclass(slots=True)
class ParityReport:
    """Aggregate outcome of a backtest run."""

    tolerance: float
    checks: list[CheckResult] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """``True`` when every executed check passed."""
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        """The failed checks."""
        return [c for c in self.checks if not c.passed]

    def add(self, name: str, expected: float, actual: float) -> None:
        """Record a comparison using a tolerance relative to the expected magnitude."""
        diff = abs(float(expected) - float(actual))
        limit = self.tolerance * max(1.0, abs(float(expected)))
        self.checks.append(CheckResult(name, float(expected), float(actual), diff <= limit, diff))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "total_checks": len(self.checks),
            "failed_checks": len(self.failures),
            "skipped": self.skipped,
            "checks": [
                {"name": c.name, "expected": c.expected, "actual": c.actual, "passed": c.passed, "abs_diff": c.abs_diff}
                for c in self.checks
            ],
        }

    def write_json(self, path: Path) -> Path:
        """Persist the report as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


# --------------------------------------------------------------------------- #
# Independent reference computation
# --------------------------------------------------------------------------- #


def reference_kpis(backlog: pl.DataFrame) -> dict[str, float | int]:
    """Recompute the headline KPIs with row-by-row Python.

    Args:
        backlog: Gold backlog frame.

    Returns:
        Same keys and rounding rules as :func:`summary_cubes.compute_kpis`.
    """
    orders = units = breached = at_risk = critical = 0
    value = age_total = 0.0
    for row in backlog.iter_rows(named=True):
        orders += 1
        units += row["quantity"] or 0
        value += row["order_value"] or 0.0
        age_total += row["age_days"] or 0
        breached += row["sla_state"] == "breached"
        at_risk += row["sla_state"] == "at_risk"
        critical += row.get("classification") == "critical_sla_breach"
    return {
        "open_orders": orders,
        "total_units": units,
        "total_value": round(value, 2),
        "sla_breached": breached,
        "sla_at_risk": at_risk,
        "breach_rate": round(breached / orders, 6) if orders else 0.0,
        "avg_age_days": round(age_total / orders, 4) if orders else 0.0,
        "critical_breaches": critical,
    }


def read_workbook_totals(path: Path, sheet: str = "Data") -> dict[str, float]:
    """Read row count and numeric column sums from an injected workbook.

    Args:
        path: Workbook produced by the injector.
        sheet: Sheet holding the table.

    Returns:
        ``{"rows", "quantity", "order_value"}``.
    """
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook[sheet].iter_rows(values_only=True)
        header = [str(c) for c in next(rows)]
        q_idx, v_idx = header.index("quantity"), header.index("order_value")
        count, quantity, value = 0, 0.0, 0.0
        for row in rows:
            if row[0] is None:
                continue
            count += 1
            quantity += row[q_idx] or 0
            value += row[v_idx] or 0.0
        return {"rows": count, "quantity": quantity, "order_value": value}
    finally:
        workbook.close()


def read_workbook_kpis(path: Path) -> dict[str, float]:
    """Read the KPI block of the executive workbook by label."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook[OVERVIEW_SHEET]
        by_label = {label: key for key, label in KPI_LABELS.items()}
        found: dict[str, float] = {}
        for label, value in sheet.iter_rows(
            min_row=KPI_FIRST_ROW,
            max_row=KPI_FIRST_ROW + len(KPI_LABELS) - 1,
            max_col=2,
            values_only=True,
        ):
            if label in by_label:
                found[by_label[label]] = float(value)
        return found
    finally:
        workbook.close()


# --------------------------------------------------------------------------- #
# Golden file handling
# --------------------------------------------------------------------------- #


def save_golden(kpis: Mapping[str, float | int], path: Path) -> Path:
    """Store KPIs as the new golden reference."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(kpis), indent=2, sort_keys=True), encoding="utf-8")
    return path


def load_golden(path: Path) -> dict[str, float] | None:
    """Load golden KPIs, returning ``None`` when the file does not exist."""
    if not path.exists():
        return None
    return {k: float(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


# --------------------------------------------------------------------------- #
# Backtest
# --------------------------------------------------------------------------- #


def run_backtest(
    backlog: pl.DataFrame,
    cubes: SummaryCubes,
    tolerance: float = 1e-6,
    data_workbooks: Mapping[str, tuple[Path, pl.DataFrame]] | None = None,
    summary_workbook: Path | None = None,
    golden_path: Path | None = None,
) -> ParityReport:
    """Run every parity check.

    Args:
        backlog: Gold backlog frame.
        cubes: Cubes computed from ``backlog``.
        tolerance: Relative tolerance for each comparison.
        data_workbooks: ``label -> (injected workbook, frame it was built from)``.
        summary_workbook: Executive workbook to compare against the cube KPIs.
        golden_path: Golden KPI file; skipped if absent.

    Returns:
        The populated :class:`ParityReport`.
    """
    report = ParityReport(tolerance)
    expected = reference_kpis(backlog)
    for key, value in expected.items():
        report.add(f"kpi.{key}", value, cubes.kpis[key])

    total = expected["open_orders"]
    for table in cubes.tables:
        if isinstance(table, SimpleTable):
            report.add(f"cube.{table.title}.orders", total, cast(int | float, table.total[1]))
        elif isinstance(table, CrossTabTable):
            report.add(f"cube.{table.title}.grand_total", total, table.grand_total)
        elif isinstance(table, HierarchyTable):
            report.add(f"cube.{table.title}.leaf_orders", total, sum(r.orders for r in table.leaves))
            report.add(
                f"cube.{table.title}.leaf_value",
                expected["total_value"],
                sum(r.value for r in table.leaves),
            )
        elif isinstance(table, ForecastCrossTab):
            report.add(f"cube.{table.title}.orders", total, sum(sum(r) for r in table.orders))
            report.add(
                f"cube.{table.title}.value",
                expected["total_value"],
                sum(sum(r) for r in table.values),
            )

    for label, (path, frame) in (data_workbooks or {}).items():
        totals = read_workbook_totals(path)
        report.add(f"workbook.{label}.rows", frame.height, totals["rows"])
        report.add(f"workbook.{label}.quantity", float(frame["quantity"].sum() or 0), totals["quantity"])
        report.add(f"workbook.{label}.order_value", float(frame["order_value"].sum() or 0.0), totals["order_value"])

    if summary_workbook is not None:
        for key, value in read_workbook_kpis(summary_workbook).items():
            report.add(f"summary_workbook.{key}", cubes.kpis[key], value)

    if golden_path is not None:
        golden = load_golden(golden_path)
        if golden is None:
            report.skipped.append(f"golden file not found: {golden_path.name}")
        else:
            for key, value in golden.items():
                report.add(f"golden.{key}", value, cubes.kpis.get(key, float("nan")))
    return report
