from __future__ import annotations

from datetime import date, datetime

import polars as pl
import pytest

from conftest import AS_OF
from fulfillment_lakehouse.transform.enrichment_engine import enrich, parse_notes, resolve_as_of


def _enrich(rows, make_frame, dimensions, **kwargs):  # type: ignore[no-untyped-def]
    warehouses, sla = dimensions
    return enrich(make_frame(rows), warehouses, sla, AS_OF, **kwargs)


def test_sla_states_buckets_and_aging(order_factory, make_frame, dimensions) -> None:  # type: ignore[no-untyped-def]
    rows = [
        order_factory(priority_tier="express", created_at=datetime(2026, 6, 30, 8, 0)),  # 4h old
        order_factory(created_at=datetime(2026, 6, 26, 18, 0)),  # 6h left on a 96h SLA
        order_factory(priority_tier="critical", created_at=datetime(2026, 6, 28, 12, 0)),  # 24h late
        order_factory(created_at=datetime(2026, 6, 1, 12, 0)),
    ]
    out = _enrich(rows, make_frame, dimensions).sort("order_id")
    assert out["sla_state"].to_list() == ["on_track", "at_risk", "breached", "breached"]
    assert out["age_bucket"].to_list() == ["0-1d", "2-3d", "2-3d", "15d+"]
    assert out["sla_remaining_hours"].to_list()[:3] == [44.0, 6.0, -24.0]
    assert out["age_days"].to_list()[:3] == [0, 3, 2]


def test_closed_orders_are_excluded_unless_requested(order_factory, make_frame, dimensions) -> None:  # type: ignore[no-untyped-def]
    rows = [order_factory(status="delivered"), order_factory(status="cancelled"), order_factory()]
    assert _enrich(rows, make_frame, dimensions).height == 1
    assert _enrich(rows, make_frame, dimensions, include_closed=True).height == 3


def test_dimension_join_fills_region_and_defaults(order_factory, make_frame, dimensions) -> None:  # type: ignore[no-untyped-def]
    rows = [
        order_factory(region=None, warehouse_code="WH-2"),
        order_factory(region=None, warehouse_code="WH-UNKNOWN"),
        order_factory(priority_tier="mystery"),
    ]
    out = _enrich(rows, make_frame, dimensions).sort("order_id")
    assert out["region"].to_list() == ["SOUTH", None, "NORTH"]
    assert out["site_name"].to_list()[0] == "South Hub"
    assert out["sla_hours"].to_list()[2] == 72, "unknown tiers fall back to the default SLA"


def test_free_text_notes_are_parsed(order_factory, make_frame, dimensions) -> None:  # type: ignore[no-untyped-def]
    rows = [
        order_factory(notes="Reason: Stockout | rescheduled x2 | carrier_ref: crr-123"),
        order_factory(notes="nothing structured here"),
        order_factory(notes=None),
    ]
    out = _enrich(rows, make_frame, dimensions).sort("order_id")
    assert out["delay_reason"].to_list() == ["stockout", None, None]
    assert out["reschedule_count"].to_list() == [2, 0, 0]
    assert out["carrier_ref"].to_list() == ["CRR-123", None, None]


def test_promise_horizon_buckets(order_factory, make_frame, dimensions) -> None:  # type: ignore[no-untyped-def]
    promised = [date(2026, 6, 29), date(2026, 6, 30), date(2026, 7, 3), date(2026, 7, 10), date(2026, 8, 1), None]
    rows = [order_factory(promised_date=p) for p in promised]
    out = _enrich(rows, make_frame, dimensions).sort("order_id")
    assert out["promise_horizon"].to_list() == ["overdue", "today", "1-7d", "8-14d", "15d+", "unscheduled"]


def test_at_risk_threshold_is_configurable(order_factory, make_frame, dimensions) -> None:  # type: ignore[no-untyped-def]
    rows = [order_factory(created_at=datetime(2026, 6, 28, 12, 0))]  # 48h left
    assert _enrich(rows, make_frame, dimensions)["sla_state"][0] == "on_track"
    assert _enrich(rows, make_frame, dimensions, at_risk_hours=60)["sla_state"][0] == "at_risk"


def test_parse_notes_expressions_are_vectorized() -> None:
    frame = pl.DataFrame({"notes": ["REASON=carrier_delay", "Rescheduled*3"]})
    out = frame.with_columns(parse_notes(pl.col("notes")))
    assert out["delay_reason"].to_list() == ["carrier_delay", None]
    assert out["reschedule_count"].to_list() == [0, 3]


def test_resolve_as_of(order_factory, make_frame) -> None:  # type: ignore[no-untyped-def]
    frame = make_frame(
        [order_factory(last_update_at=datetime(2026, 1, 2)), order_factory(last_update_at=datetime(2026, 1, 5))]
    )
    assert resolve_as_of(frame, None) == datetime(2026, 1, 5)
    assert resolve_as_of(frame, AS_OF) == AS_OF
    with pytest.raises(ValueError):
        resolve_as_of(frame.clear(), None)
