"""Typed runtime settings and the canonical column contracts of the pipeline."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl

# --------------------------------------------------------------------------- #
# Column contracts
# --------------------------------------------------------------------------- #

#: Canonical schema of the cleaned order snapshot (silver layer).
SILVER_SCHEMA: dict[str, pl.DataType] = {
    "order_id": pl.String(),
    "customer_ref": pl.String(),
    "customer_segment": pl.String(),
    "region": pl.String(),
    "warehouse_code": pl.String(),
    "product_family": pl.String(),
    "priority_tier": pl.String(),
    "status": pl.String(),
    "status_reason": pl.String(),
    "created_at": pl.Datetime("us"),
    "last_update_at": pl.Datetime("us"),
    "promised_date": pl.Date(),
    "quantity": pl.Int64(),
    "unit_value": pl.Float64(),
    "notes": pl.String(),
}

#: Columns that must be present (and non-null) for a row to survive ingestion.
REQUIRED_COLUMNS: tuple[str, ...] = ("order_id", "last_update_at")

#: Accepted header spellings per canonical column (after header normalization).
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "order_id": ("order_id", "order_no", "order_number", "order_ref", "id"),
    "customer_ref": ("customer_ref", "customer_id", "client_ref", "customer"),
    "customer_segment": ("customer_segment", "segment", "client_segment"),
    "region": ("region", "sales_region", "area"),
    "warehouse_code": ("warehouse_code", "warehouse", "wh_code", "site_code"),
    "product_family": ("product_family", "family", "category", "product_category"),
    "priority_tier": ("priority_tier", "priority", "service_level", "tier"),
    "status": ("status", "order_status", "state"),
    "status_reason": ("status_reason", "reason", "state_reason"),
    "created_at": ("created_at", "created", "creation_date", "created_on"),
    "last_update_at": ("last_update_at", "last_update", "updated_at", "modified_at"),
    "promised_date": ("promised_date", "promise_date", "due_date", "delivery_promise"),
    "quantity": ("quantity", "qty", "units"),
    "unit_value": ("unit_value", "unit_price", "price", "unit_cost"),
    "notes": ("notes", "comments", "remarks", "free_text"),
}

#: Statuses that mean the order no longer belongs to the open backlog.
CLOSED_STATUSES: tuple[str, ...] = ("delivered", "cancelled")

#: Ordered aging buckets used by the enrichment engine and the summary cubes.
AGE_BUCKETS: tuple[str, ...] = ("0-1d", "2-3d", "4-7d", "8-14d", "15d+")

#: Ordered promise horizons used by the forecast cube.
HORIZON_BUCKETS: tuple[str, ...] = ("overdue", "today", "1-7d", "8-14d", "15d+", "unscheduled")

#: Columns of the enriched backlog table (gold layer), in output order.
GOLD_COLUMNS: tuple[str, ...] = (
    "order_id",
    "customer_ref",
    "customer_segment",
    "region",
    "warehouse_code",
    "site_name",
    "product_family",
    "priority_tier",
    "status",
    "status_reason",
    "created_at",
    "last_update_at",
    "promised_date",
    "quantity",
    "unit_value",
    "order_value",
    "age_days",
    "age_bucket",
    "sla_hours",
    "sla_remaining_hours",
    "sla_state",
    "days_to_promise",
    "promise_horizon",
    "reschedule_count",
    "delay_reason",
    "carrier_ref",
    "classification",
)


def normalize_header(raw: str) -> str:
    """Normalize a spreadsheet header to ``snake_case`` ASCII.

    Args:
        raw: Header text as found in the source file.

    Returns:
        Lower-case header with runs of non-alphanumerics collapsed to ``_``.
    """
    collapsed = re.sub(r"[^0-9a-zA-Z]+", "_", raw.strip().lower())
    return collapsed.strip("_")


def build_alias_lookup() -> dict[str, str]:
    """Invert :data:`COLUMN_ALIASES` into ``normalized header -> canonical name``."""
    lookup: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            lookup[alias] = canonical
    return lookup


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable pipeline settings, usually built with :meth:`from_env`."""

    data_dir: Path = Path("data")
    lakehouse_dir: Path = Path("lakehouse")
    output_dir: Path = Path("output")
    lookback_days: int = 2
    at_risk_hours: float = 12.0
    as_of: datetime | None = None
    render_engine: str = "auto"
    browser_path: Path | None = None
    render_timeout_seconds: float = 30.0
    parity_tolerance: float = 1e-6
    log_level: str = "INFO"
    log_format: str = "json"

    # -- derived locations ------------------------------------------------- #
    @property
    def raw_dir(self) -> Path:
        """Folder holding the raw spreadsheet exports."""
        return self.data_dir / "raw"

    @property
    def reference_dir(self) -> Path:
        """Folder holding dimension tables and the historical snapshot."""
        return self.data_dir / "reference"

    @property
    def template_path(self) -> Path:
        """Workbook template that receives the injected tables."""
        return self.data_dir / "templates" / "backlog_template.xlsx"

    @property
    def bronze_path(self) -> Path:
        """Consolidated raw ingestion result."""
        return self.lakehouse_dir / "bronze" / "orders_bronze.parquet"

    @property
    def silver_path(self) -> Path:
        """Incrementally maintained order history."""
        return self.lakehouse_dir / "silver" / "orders_silver.parquet"

    @property
    def watermark_path(self) -> Path:
        """Sync state of the silver layer."""
        return self.lakehouse_dir / "silver" / "watermark.json"

    @property
    def gold_dir(self) -> Path:
        """Folder with the enriched backlog and its satellites."""
        return self.lakehouse_dir / "gold"

    @property
    def golden_path(self) -> Path:
        """Reference KPI file used by the parity backtester."""
        return self.reference_dir / "golden_kpis.json"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``FLH_*`` environment variables.

        Args:
            env: Mapping to read from. Defaults to :data:`os.environ`.

        Returns:
            A fully populated :class:`Settings` instance.

        Raises:
            ValueError: If a value cannot be parsed or the renderer is unknown.
        """
        source = os.environ if env is None else env

        def get(name: str, default: str) -> str:
            value = source.get(f"FLH_{name}", "").strip()
            return value if value else default

        engine = get("RENDER_ENGINE", "auto").lower()
        if engine not in {"auto", "chromium", "pillow"}:
            raise ValueError(f"FLH_RENDER_ENGINE must be auto, chromium or pillow; got {engine!r}")
        as_of_raw = get("AS_OF", "")
        browser_raw = get("BROWSER_PATH", "")
        return cls(
            data_dir=Path(get("DATA_DIR", "data")),
            lakehouse_dir=Path(get("LAKEHOUSE_DIR", "lakehouse")),
            output_dir=Path(get("OUTPUT_DIR", "output")),
            lookback_days=int(get("LOOKBACK_DAYS", "2")),
            at_risk_hours=float(get("AT_RISK_HOURS", "12")),
            as_of=datetime.fromisoformat(as_of_raw) if as_of_raw else None,
            render_engine=engine,
            browser_path=Path(browser_raw) if browser_raw else None,
            render_timeout_seconds=float(get("RENDER_TIMEOUT_SECONDS", "30")),
            parity_tolerance=float(get("PARITY_TOLERANCE", "1e-6")),
            log_level=get("LOG_LEVEL", "INFO").upper(),
            log_format=get("LOG_FORMAT", "json").lower(),
        )
