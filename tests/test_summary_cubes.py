from __future__ import annotations

import polars as pl
import pytest

from fulfillment_lakehouse.config import AGE_BUCKETS, HORIZON_BUCKETS
from fulfillment_lakehouse.output.summary_cubes import (
    CrossTabTable,
    ForecastCrossTab,
    HierarchyTable,
    SimpleTable,
    build_cubes,
    compute_kpis,
)


def test_kpis_match_manual_expectations(tiny_gold: pl.DataFrame) -> None:
    kpis = compute_kpis(tiny_gold)
    assert kpis["open_orders"] == 5
    assert kpis["total_units"] == 10
    assert kpis["total_value"] == pytest.approx(100.0)
    assert 0 <= kpis["breach_rate"] <= 1
    assert kpis["sla_breached"] == tiny_gold.filter(pl.col("sla_state") == "breached").height


def test_every_table_reconciles_to_the_same_total(tiny_gold: pl.DataFrame) -> None:
    cubes = build_cubes(tiny_gold)
    total = cubes.kpis["open_orders"]
    simple = cubes.table("Backlog by region")
    aging = cubes.table("Aging by region")
    classes = cubes.table("Classification by priority")
    hierarchy = cubes.table("Region and warehouse drill-down")
    forecast = cubes.table("Delivery promise forecast")
    assert isinstance(simple, SimpleTable) and simple.total[1] == total
    assert isinstance(aging, CrossTabTable) and aging.grand_total == total
    assert isinstance(classes, CrossTabTable) and classes.grand_total == total
    assert isinstance(hierarchy, HierarchyTable) and sum(r.orders for r in hierarchy.leaves) == total
    assert isinstance(forecast, ForecastCrossTab) and sum(map(sum, forecast.orders)) == total


def test_crosstab_axes_follow_declared_bucket_order(tiny_gold: pl.DataFrame) -> None:
    cubes = build_cubes(tiny_gold)
    aging = cubes.table("Aging by region")
    assert aging.row_keys == AGE_BUCKETS
    assert cubes.table("Delivery promise forecast").row_keys == HORIZON_BUCKETS
    assert aging.col_totals == tuple(sum(col) for col in zip(*aging.matrix, strict=True))


def test_hierarchy_has_region_subtotals_and_grand_total(tiny_gold: pl.DataFrame) -> None:
    table = build_cubes(tiny_gold).table("Region and warehouse drill-down")
    levels = [line.level for line in table.lines]
    assert levels[0] == 0 and levels[-1] == 0
    assert table.lines[-1].label == "Total"
    region_lines = [line for line in table.lines[:-1] if line.level == 0]
    assert sum(line.orders for line in region_lines) == table.lines[-1].orders
    assert table.emphasized_rows() >= {0, len(table.lines) - 1}


def test_rows_and_headers_are_aligned(tiny_gold: pl.DataFrame) -> None:
    for table in build_cubes(tiny_gold).tables:
        width = len(table.headers())
        assert all(len(row) == width for row in table.rows()), table.title


def test_empty_backlog_produces_zeroed_cubes(tiny_gold: pl.DataFrame) -> None:
    cubes = build_cubes(tiny_gold.clear())
    assert cubes.kpis["open_orders"] == 0
    assert cubes.kpis["breach_rate"] == 0.0
    assert cubes.table("Backlog by region").total[1] == 0


def test_missing_region_is_reported_as_unassigned(tiny_gold: pl.DataFrame) -> None:
    frame = tiny_gold.with_columns(pl.lit(None, dtype=pl.String).alias("region"))
    simple = build_cubes(frame).table("Backlog by region")
    assert [row[0] for row in simple.body] == ["UNASSIGNED"]


def test_unknown_table_title_raises(tiny_gold: pl.DataFrame) -> None:
    with pytest.raises(KeyError):
        build_cubes(tiny_gold).table("missing")
