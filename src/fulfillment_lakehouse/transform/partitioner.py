"""Multi-rule classification and satellite table splitting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from fulfillment_lakehouse.logging_config import get_logger
from fulfillment_lakehouse.transform.reference_hub import atomic_write_parquet

LOGGER = get_logger("transform.partitioner")

UNCLASSIFIED = "unclassified"


@dataclass(frozen=True, slots=True)
class PartitionRule:
    """One classification rule.

    Attributes:
        name: Label written to the ``classification`` column and used as satellite name.
        description: Human-readable explanation, surfaced in reports.
        predicate: Polars boolean expression evaluated against the enriched frame.
    """

    name: str
    description: str
    predicate: pl.Expr


@dataclass(slots=True)
class PartitionResult:
    """Output of :func:`partition`.

    Attributes:
        classified: Input frame plus a ``classification`` column.
        satellites: One frame per rule name that matched at least one row.
        counts: Rows per classification, including ``unclassified``.
        unclassified_sample: Up to ten order ids that no rule claimed.
    """

    classified: pl.DataFrame
    satellites: dict[str, pl.DataFrame]
    counts: dict[str, int]
    unclassified_sample: list[str] = field(default_factory=list)


def default_rules() -> list[PartitionRule]:
    """Return the built-in rule set, ordered by precedence (first match wins)."""
    reason = pl.col("delay_reason")
    return [
        PartitionRule(
            "critical_sla_breach",
            "Critical-priority orders already past their SLA deadline.",
            (pl.col("sla_state") == "breached") & (pl.col("priority_tier") == "critical"),
        ),
        PartitionRule(
            "inventory_shortage",
            "Orders waiting for stock or held for allocation reasons.",
            reason.is_in(["stockout", "backorder", "allocation_failed"]) | (pl.col("status") == "on_hold"),
        ),
        PartitionRule(
            "address_issue",
            "Orders blocked by incomplete or invalid delivery addresses.",
            reason.is_in(["address_incomplete", "address_invalid"]),
        ),
        PartitionRule(
            "customer_unavailable",
            "Orders delayed by customer absence or customer-requested changes.",
            reason.is_in(["customer_absent", "customer_requested"]),
        ),
        PartitionRule(
            "carrier_delay",
            "Shipments stuck in transit or flagged by the carrier.",
            (reason == "carrier_delay") | ((pl.col("status") == "in_transit") & (pl.col("sla_state") != "on_track")),
        ),
        PartitionRule(
            "general_sla_breach",
            "Remaining orders past their SLA deadline.",
            pl.col("sla_state") == "breached",
        ),
        PartitionRule(
            "stale_order",
            "Orders open for more than two weeks without a recognised cause.",
            pl.col("age_days") > 14,
        ),
    ]


def classify(frame: pl.DataFrame, rules: Sequence[PartitionRule] | None = None) -> pl.DataFrame:
    """Add a ``classification`` column using first-match-wins semantics.

    Args:
        frame: Enriched frame.
        rules: Rules in precedence order. Defaults to :func:`default_rules`.

    Returns:
        ``frame`` with the extra column; unmatched rows are labelled ``unclassified``.
    """
    chosen = list(default_rules() if rules is None else rules)
    expr: Any
    if not chosen:
        return frame.with_columns(pl.lit(UNCLASSIFIED).alias("classification"))
    expr = pl.when(chosen[0].predicate.fill_null(False)).then(pl.lit(chosen[0].name))
    for rule in chosen[1:]:
        expr = expr.when(rule.predicate.fill_null(False)).then(pl.lit(rule.name))
    return frame.with_columns(expr.otherwise(pl.lit(UNCLASSIFIED)).alias("classification"))


def partition(frame: pl.DataFrame, rules: Sequence[PartitionRule] | None = None) -> PartitionResult:
    """Classify the backlog and split it into satellite tables.

    Args:
        frame: Enriched frame.
        rules: Optional custom rules (see :func:`default_rules`).

    Returns:
        Classified frame, satellites and diagnostics.
    """
    classified = classify(frame, rules)
    counts_frame = classified.group_by("classification").len().sort("classification")
    counts = dict(zip(counts_frame["classification"], counts_frame["len"], strict=True))
    satellites = {
        key[0]: part
        for key, part in classified.partition_by("classification", as_dict=True, maintain_order=True).items()
    }
    sample = classified.filter(pl.col("classification") == UNCLASSIFIED)["order_id"].head(10).to_list()
    if counts.get(UNCLASSIFIED):
        LOGGER.warning("unclassified orders", extra={"count": counts[UNCLASSIFIED], "sample": sample})
    return PartitionResult(classified, satellites, counts, sample)


def write_satellites(result: PartitionResult, directory: Path) -> dict[str, Path]:
    """Persist each satellite as ``<name>.parquet``.

    Args:
        result: Output of :func:`partition`.
        directory: Destination folder (created if needed).

    Returns:
        Mapping of satellite name to written path.
    """
    written: dict[str, Path] = {}
    for name, part in result.satellites.items():
        path = directory / f"{name}.parquet"
        atomic_write_parquet(part, path)
        written[name] = path
    return written
