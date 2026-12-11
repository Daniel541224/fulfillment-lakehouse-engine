"""Shared fixtures: synthetic datasets, small order factories and pipeline runs."""

from __future__ import annotations

import dataclasses
import shutil
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest

from fulfillment_lakehouse.config import SILVER_SCHEMA, Settings
from fulfillment_lakehouse.pipeline import PipelineResult, run_pipeline
from generate_mock_data import generate_dataset

AS_OF = datetime(2026, 6, 30, 12, 0)
ROWS = 1_500


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Synthetic dataset (exports, dimensions, snapshot, template) shared by the session."""
    out = tmp_path_factory.mktemp("dataset")
    generate_dataset(out, rows=ROWS, seed=7)
    return out


@pytest.fixture()
def settings(dataset_dir: Path, tmp_path: Path) -> Settings:
    """Settings pointing at the shared dataset with an isolated lakehouse/output."""
    data_copy = tmp_path / "data"
    shutil.copytree(dataset_dir, data_copy)
    return Settings(
        data_dir=data_copy,
        lakehouse_dir=tmp_path / "lakehouse",
        output_dir=tmp_path / "output",
        render_engine="pillow",
    )


@pytest.fixture(scope="session")
def full_run(dataset_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[Settings, PipelineResult]:
    """One full pipeline execution reused by read-only assertions."""
    base = tmp_path_factory.mktemp("full_run")
    cfg = Settings(
        data_dir=dataset_dir,
        lakehouse_dir=base / "lakehouse",
        output_dir=base / "output",
        render_engine="pillow",
    )
    return cfg, run_pipeline(cfg, "full")


@pytest.fixture()
def order_factory() -> Callable[..., dict[str, object]]:
    """Build one silver-schema order dictionary with overridable fields."""
    counter = {"n": 0}

    def make(**overrides: object) -> dict[str, object]:
        counter["n"] += 1
        row: dict[str, object] = {
            "order_id": f"ORD-{counter['n']:04d}",
            "customer_ref": "CUST-00001",
            "customer_segment": "consumer",
            "region": "NORTH",
            "warehouse_code": "WH-1",
            "product_family": "routers",
            "priority_tier": "standard",
            "status": "picking",
            "status_reason": None,
            "created_at": datetime(2026, 6, 29, 12, 0),
            "last_update_at": datetime(2026, 6, 29, 18, 0),
            "promised_date": date(2026, 7, 3),
            "quantity": 2,
            "unit_value": 10.0,
            "notes": None,
        }
        row.update(overrides)
        return row

    return make


@pytest.fixture()
def make_frame() -> Callable[[list[dict[str, object]]], pl.DataFrame]:
    """Turn order dictionaries into a frame with the canonical schema."""

    def build(rows: list[dict[str, object]]) -> pl.DataFrame:
        return pl.DataFrame(rows, schema=SILVER_SCHEMA)

    return build


@pytest.fixture()
def dimensions() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Tiny warehouse and SLA dimension tables."""
    warehouses = pl.DataFrame(
        {"warehouse_code": ["WH-1", "WH-2"], "site_name": ["North Hub", "South Hub"], "region": ["NORTH", "SOUTH"]}
    )
    sla = pl.DataFrame({"priority_tier": ["standard", "express", "critical"], "sla_hours": [96, 48, 24]})
    return warehouses, sla


@pytest.fixture()
def tiny_gold(
    order_factory: Callable[..., dict[str, object]],
    make_frame: Callable[[list[dict[str, object]]], pl.DataFrame],
    dimensions: tuple[pl.DataFrame, pl.DataFrame],
) -> pl.DataFrame:
    """Enriched and classified mini backlog covering several rules and regions."""
    from fulfillment_lakehouse.config import GOLD_COLUMNS
    from fulfillment_lakehouse.transform.enrichment_engine import enrich
    from fulfillment_lakehouse.transform.partitioner import classify

    rows = [
        order_factory(priority_tier="critical", created_at=datetime(2026, 6, 27, 12, 0)),
        order_factory(notes="reason: stockout", warehouse_code="WH-2", region="SOUTH"),
        order_factory(notes="reason: address_invalid | rescheduled x2"),
        order_factory(created_at=datetime(2026, 6, 30, 6, 0)),
        order_factory(
            status="in_transit",
            notes="carrier_ref: abc-1",
            warehouse_code="WH-2",
            region="SOUTH",
            created_at=datetime(2026, 6, 24, 12, 0),
        ),
        order_factory(status="delivered"),
    ]
    warehouses, sla = dimensions
    gold = enrich(make_frame(rows), warehouses, sla, AS_OF)
    return classify(gold).select(GOLD_COLUMNS)


def with_settings(base: Settings, **changes: object) -> Settings:
    """Return ``base`` with some fields replaced."""
    return dataclasses.replace(base, **changes)
