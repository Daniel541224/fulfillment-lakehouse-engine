"""Vectorized enrichment: dimension joins, SLA aging and free-text parsing."""

from __future__ import annotations

from datetime import datetime
from typing import cast

import polars as pl

from fulfillment_lakehouse.config import CLOSED_STATUSES

DEFAULT_SLA_HOURS = 72

#: Patterns applied to the free-text ``notes`` column.
RESCHEDULE_PATTERN = r"(?i)resched(?:uled)?\s*(?:x|\*)\s*(\d+)"
DELAY_REASON_PATTERN = r"(?i)reason\s*[:=]\s*([a-z_]+)"
CARRIER_REF_PATTERN = r"(?i)carrier[_ ]ref\s*[:=]\s*([a-z0-9-]+)"


def resolve_as_of(frame: pl.DataFrame, configured: datetime | None) -> datetime:
    """Choose the evaluation timestamp.

    Args:
        frame: Frame with a ``last_update_at`` column.
        configured: Explicit timestamp from the settings, if any.

    Returns:
        ``configured`` when given, otherwise the newest update in the data (which
        keeps runs reproducible).

    Raises:
        ValueError: If neither a configured value nor data is available.
    """
    if configured is not None:
        return configured
    newest = frame["last_update_at"].max() if frame.height else None
    if newest is None:
        raise ValueError("cannot infer as_of from an empty frame")
    return cast(datetime, newest)


def parse_notes(notes: pl.Expr) -> list[pl.Expr]:
    """Build expressions extracting structured fields from free text.

    Args:
        notes: Expression selecting the notes column.

    Returns:
        Expressions producing ``reschedule_count``, ``delay_reason`` and
        ``carrier_ref``.
    """
    return [
        notes.str.extract(RESCHEDULE_PATTERN, 1).cast(pl.Int64, strict=False).fill_null(0).alias("reschedule_count"),
        notes.str.extract(DELAY_REASON_PATTERN, 1).str.to_lowercase().alias("delay_reason"),
        notes.str.extract(CARRIER_REF_PATTERN, 1).str.to_uppercase().alias("carrier_ref"),
    ]


def enrich(
    orders: pl.DataFrame,
    warehouses: pl.DataFrame,
    sla_table: pl.DataFrame,
    as_of: datetime,
    at_risk_hours: float = 12.0,
    include_closed: bool = False,
) -> pl.DataFrame:
    """Enrich the order history into the analytical backlog table.

    Every step is a columnar expression; there are no row-wise loops.

    Args:
        orders: Silver table.
        warehouses: Dimension with ``warehouse_code``, ``site_name`` and ``region``.
        sla_table: Dimension with ``priority_tier`` and ``sla_hours``.
        as_of: Evaluation timestamp for aging and SLA calculations.
        at_risk_hours: Remaining-hours threshold below which an order is at risk.
        include_closed: Keep delivered/cancelled orders when true.

    Returns:
        Enriched frame (without the ``classification`` column).
    """
    frame = orders if include_closed else orders.filter(~pl.col("status").is_in(CLOSED_STATUSES))
    dims = warehouses.select("warehouse_code", "site_name", pl.col("region").alias("_dim_region"))
    frame = frame.join(dims, on="warehouse_code", how="left").join(
        sla_table.select("priority_tier", "sla_hours"), on="priority_tier", how="left"
    )

    as_of_lit = pl.lit(as_of, dtype=pl.Datetime("us"))
    age_days = ((as_of_lit - pl.col("created_at")).dt.total_seconds() / 86_400).floor().cast(pl.Int64)
    deadline = pl.col("created_at") + pl.duration(hours=pl.col("sla_hours"))
    remaining = ((deadline - as_of_lit).dt.total_seconds() / 3600).round(1)
    to_promise = (pl.col("promised_date") - as_of.date()).dt.total_days().cast(pl.Int64)

    frame = frame.with_columns(
        pl.coalesce("region", "_dim_region").alias("region"),
        pl.col("sla_hours").fill_null(DEFAULT_SLA_HOURS).cast(pl.Int64),
        (pl.col("quantity") * pl.col("unit_value")).round(2).alias("order_value"),
        age_days.clip(lower_bound=0).alias("age_days"),
        *parse_notes(pl.col("notes")),
    ).drop("_dim_region")

    frame = frame.with_columns(
        remaining.alias("sla_remaining_hours"),
        to_promise.alias("days_to_promise"),
    )
    frame = frame.with_columns(
        pl.when(pl.col("age_days") <= 1)
        .then(pl.lit("0-1d"))
        .when(pl.col("age_days") <= 3)
        .then(pl.lit("2-3d"))
        .when(pl.col("age_days") <= 7)
        .then(pl.lit("4-7d"))
        .when(pl.col("age_days") <= 14)
        .then(pl.lit("8-14d"))
        .otherwise(pl.lit("15d+"))
        .alias("age_bucket"),
        pl.when(pl.col("sla_remaining_hours") < 0)
        .then(pl.lit("breached"))
        .when(pl.col("sla_remaining_hours") <= at_risk_hours)
        .then(pl.lit("at_risk"))
        .otherwise(pl.lit("on_track"))
        .alias("sla_state"),
        pl.when(pl.col("days_to_promise").is_null())
        .then(pl.lit("unscheduled"))
        .when(pl.col("days_to_promise") < 0)
        .then(pl.lit("overdue"))
        .when(pl.col("days_to_promise") == 0)
        .then(pl.lit("today"))
        .when(pl.col("days_to_promise") <= 7)
        .then(pl.lit("1-7d"))
        .when(pl.col("days_to_promise") <= 14)
        .then(pl.lit("8-14d"))
        .otherwise(pl.lit("15d+"))
        .alias("promise_horizon"),
    )
    return frame
