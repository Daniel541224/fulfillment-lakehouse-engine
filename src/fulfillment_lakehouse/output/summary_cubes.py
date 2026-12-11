"""Pre-computed summary cubes: simple, cross-tab, hierarchy and forecast tables."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import polars as pl

from fulfillment_lakehouse.config import AGE_BUCKETS, HORIZON_BUCKETS

UNASSIGNED = "UNASSIGNED"


def _num(value: object) -> float:
    """Coerce a Polars scalar aggregate to ``float`` (``None`` becomes 0.0)."""
    return float(value) if isinstance(value, (int, float)) else 0.0


class TabularCube(Protocol):
    """Common read interface shared by every cube type."""

    @property
    def title(self) -> str:
        """Display title of the table."""
        ...

    def headers(self) -> list[str]:
        """Column headers, first one being the row label."""
        ...

    def rows(self) -> list[list[object]]:
        """Body rows including totals."""
        ...

    def emphasized_rows(self) -> set[int]:
        """Indexes (within :meth:`rows`) rendered in bold."""
        ...


@dataclass(frozen=True, slots=True)
class SimpleTable:
    """One-dimensional aggregate with a grand-total row."""

    title: str
    header_labels: tuple[str, ...]
    body: tuple[tuple[object, ...], ...]
    total: tuple[object, ...]

    def headers(self) -> list[str]:
        return list(self.header_labels)

    def rows(self) -> list[list[object]]:
        return [list(r) for r in (*self.body, self.total)]

    def emphasized_rows(self) -> set[int]:
        return {len(self.body)}


@dataclass(frozen=True, slots=True)
class CrossTabTable:
    """Two-dimensional count matrix with row, column and grand totals."""

    title: str
    row_label: str
    row_keys: tuple[str, ...]
    col_keys: tuple[str, ...]
    matrix: tuple[tuple[int, ...], ...]

    @property
    def row_totals(self) -> tuple[int, ...]:
        """Sum of each row."""
        return tuple(sum(r) for r in self.matrix)

    @property
    def col_totals(self) -> tuple[int, ...]:
        """Sum of each column."""
        return tuple(sum(col) for col in zip(*self.matrix, strict=True)) if self.matrix else ()

    @property
    def grand_total(self) -> int:
        """Sum of every cell."""
        return sum(self.row_totals)

    def headers(self) -> list[str]:
        return [self.row_label, *self.col_keys, "Total"]

    def rows(self) -> list[list[object]]:
        body = [[k, *r, sum(r)] for k, r in zip(self.row_keys, self.matrix, strict=True)]
        return [*body, ["Total", *self.col_totals, self.grand_total]]

    def emphasized_rows(self) -> set[int]:
        return {len(self.row_keys)}


@dataclass(frozen=True, slots=True)
class HierarchyRow:
    """One line of a :class:`HierarchyTable`."""

    level: int
    label: str
    orders: int
    units: int
    value: float
    breached: int


@dataclass(frozen=True, slots=True)
class HierarchyTable:
    """Region -> warehouse drill-down with subtotals and a grand total."""

    title: str
    lines: tuple[HierarchyRow, ...]

    def headers(self) -> list[str]:
        return ["Region / Warehouse", "Orders", "Units", "Value", "SLA breached"]

    def rows(self) -> list[list[object]]:
        return [[("    " * ln.level) + ln.label, ln.orders, ln.units, ln.value, ln.breached] for ln in self.lines]

    def emphasized_rows(self) -> set[int]:
        return {i for i, ln in enumerate(self.lines) if ln.level == 0}

    @property
    def leaves(self) -> tuple[HierarchyRow, ...]:
        """Warehouse-level lines only."""
        return tuple(ln for ln in self.lines if ln.level == 1)


@dataclass(frozen=True, slots=True)
class ForecastCrossTab:
    """Orders and value by promise horizon and region."""

    title: str
    row_keys: tuple[str, ...]
    col_keys: tuple[str, ...]
    orders: tuple[tuple[int, ...], ...]
    values: tuple[tuple[float, ...], ...]

    def headers(self) -> list[str]:
        return ["Promise horizon", *self.col_keys, "Total", "Value"]

    def rows(self) -> list[list[object]]:
        body = [
            [k, *r, sum(r), round(sum(v), 2)] for k, r, v in zip(self.row_keys, self.orders, self.values, strict=True)
        ]
        col_totals = [sum(c) for c in zip(*self.orders, strict=True)] if self.orders else []
        grand_value = round(sum(sum(v) for v in self.values), 2)
        return [*body, ["Total", *col_totals, sum(sum(r) for r in self.orders), grand_value]]

    def emphasized_rows(self) -> set[int]:
        return {len(self.row_keys)}


@dataclass(frozen=True, slots=True)
class SummaryCubes:
    """All derived tables plus headline KPIs."""

    kpis: dict[str, float | int]
    tables: tuple[TabularCube, ...]

    def table(self, title: str) -> TabularCube:
        """Look up a table by title.

        Raises:
            KeyError: If no table has that title.
        """
        for item in self.tables:
            if item.title == title:
                return item
        raise KeyError(title)


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #


def _prepare(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.col("region").fill_null(UNASSIGNED))


def compute_kpis(frame: pl.DataFrame) -> dict[str, float | int]:
    """Compute the headline KPIs of an enriched backlog frame."""
    open_orders = frame.height
    breached = frame.filter(pl.col("sla_state") == "breached").height
    return {
        "open_orders": open_orders,
        "total_units": int(_num(frame["quantity"].sum())),
        "total_value": round(_num(frame["order_value"].sum()), 2),
        "sla_breached": breached,
        "sla_at_risk": frame.filter(pl.col("sla_state") == "at_risk").height,
        "breach_rate": round(breached / open_orders, 6) if open_orders else 0.0,
        "avg_age_days": round(_num(frame["age_days"].mean()), 4) if open_orders else 0.0,
        "critical_breaches": frame.filter(pl.col("classification") == "critical_sla_breach").height
        if "classification" in frame.columns
        else 0,
    }


def _simple_by_region(frame: pl.DataFrame) -> SimpleTable:
    grouped = (
        frame.group_by("region")
        .agg(
            pl.len().alias("orders"),
            pl.col("quantity").sum().alias("units"),
            pl.col("order_value").sum().alias("value"),
            pl.col("age_days").mean().alias("avg_age"),
            (pl.col("sla_state") == "breached").sum().alias("breached"),
        )
        .sort("region")
    )
    body = tuple(
        (
            r["region"],
            r["orders"],
            r["units"],
            round(r["value"], 2),
            round(r["avg_age"], 2),
            r["breached"],
            round(r["breached"] / r["orders"], 4),
        )
        for r in grouped.iter_rows(named=True)
    )
    n = frame.height
    breached = int(grouped["breached"].sum()) if n else 0
    total = (
        "Total",
        n,
        int(_num(frame["quantity"].sum())),
        round(_num(frame["order_value"].sum()), 2),
        round(_num(frame["age_days"].mean()), 2) if n else 0.0,
        breached,
        round(breached / n, 4) if n else 0.0,
    )
    return SimpleTable(
        "Backlog by region",
        ("Region", "Orders", "Units", "Value", "Avg age (days)", "SLA breached", "Breach rate"),
        body,
        total,
    )


def _crosstab(
    frame: pl.DataFrame,
    title: str,
    row_label: str,
    row_col: str,
    col_col: str,
    row_keys: Sequence[str] | None = None,
    col_keys: Sequence[str] | None = None,
) -> CrossTabTable:
    counts = {
        (r[row_col], r[col_col]): r["n"]
        for r in frame.group_by(row_col, col_col).agg(pl.len().alias("n")).iter_rows(named=True)
    }
    rows = tuple(row_keys) if row_keys else tuple(sorted(frame[row_col].unique().to_list()))
    cols = tuple(col_keys) if col_keys else tuple(sorted(frame[col_col].unique().to_list()))
    matrix = tuple(tuple(counts.get((r, c), 0) for c in cols) for r in rows)
    return CrossTabTable(title, row_label, rows, cols, matrix)


def _hierarchy(frame: pl.DataFrame) -> HierarchyTable:
    metrics = (
        pl.len().alias("orders"),
        pl.col("quantity").sum().alias("units"),
        pl.col("order_value").sum().alias("value"),
        (pl.col("sla_state") == "breached").sum().alias("breached"),
    )
    leaves = (
        frame.with_columns(pl.col("warehouse_code").fill_null("UNKNOWN"))
        .group_by("region", "warehouse_code")
        .agg(*metrics)
        .sort("region", "warehouse_code")
    )
    lines: list[HierarchyRow] = []
    for region in sorted(leaves["region"].unique().to_list()):
        part = leaves.filter(pl.col("region") == region)
        lines.append(
            HierarchyRow(
                0,
                region,
                int(part["orders"].sum()),
                int(part["units"].sum()),
                round(_num(part["value"].sum()), 2),
                int(part["breached"].sum()),
            )
        )
        for r in part.iter_rows(named=True):
            lines.append(
                HierarchyRow(1, r["warehouse_code"], r["orders"], r["units"], round(r["value"], 2), r["breached"])
            )
    lines.append(
        HierarchyRow(
            0,
            "Total",
            frame.height,
            int(_num(frame["quantity"].sum())),
            round(_num(frame["order_value"].sum()), 2),
            frame.filter(pl.col("sla_state") == "breached").height,
        )
    )
    return HierarchyTable("Region and warehouse drill-down", tuple(lines))


def _forecast(frame: pl.DataFrame) -> ForecastCrossTab:
    regions = tuple(sorted(frame["region"].unique().to_list()))
    agg = {
        (r["promise_horizon"], r["region"]): (r["n"], r["v"])
        for r in frame.group_by("promise_horizon", "region")
        .agg(pl.len().alias("n"), pl.col("order_value").sum().alias("v"))
        .iter_rows(named=True)
    }
    orders = tuple(tuple(agg.get((h, g), (0, 0.0))[0] for g in regions) for h in HORIZON_BUCKETS)
    values = tuple(tuple(round(agg.get((h, g), (0, 0.0))[1], 2) for g in regions) for h in HORIZON_BUCKETS)
    return ForecastCrossTab("Delivery promise forecast", HORIZON_BUCKETS, regions, orders, values)


def build_cubes(backlog: pl.DataFrame) -> SummaryCubes:
    """Build every summary cube from the enriched, classified backlog.

    Args:
        backlog: Gold frame (open orders only).

    Returns:
        KPIs and the ordered list of tables.
    """
    frame = _prepare(backlog)
    tables: tuple[TabularCube, ...] = (
        _simple_by_region(frame),
        _crosstab(frame, "Aging by region", "Age bucket", "age_bucket", "region", AGE_BUCKETS),
        _crosstab(frame, "Classification by priority", "Classification", "classification", "priority_tier"),
        _hierarchy(frame),
        _forecast(frame),
    )
    return SummaryCubes(compute_kpis(frame), tables)
