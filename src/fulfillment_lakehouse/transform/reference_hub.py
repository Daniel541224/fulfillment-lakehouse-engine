"""Incremental Parquet synchronization driven by a persisted watermark."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import polars as pl

from fulfillment_lakehouse.config import SILVER_SCHEMA
from fulfillment_lakehouse.logging_config import get_logger

LOGGER = get_logger("transform.reference_hub")


def atomic_write_parquet(frame: pl.DataFrame, path: Path) -> None:
    """Write a Parquet file so readers never observe a partial result.

    Args:
        frame: Data to persist.
        path: Final destination; parent folders are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(handle)
    try:
        frame.write_parquet(tmp_name, compression="zstd")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_write_text(text: str, path: Path) -> None:
    """Write a text file atomically (temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


@dataclass(frozen=True, slots=True)
class SyncResult:
    """Counters produced by one :meth:`ReferenceHub.sync` call."""

    delta_rows: int
    inserted: int
    updated: int
    unchanged: int
    silver_rows: int
    watermark_before: datetime | None
    watermark_after: datetime | None

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-friendly dictionary."""
        data = asdict(self)
        for key in ("watermark_before", "watermark_after"):
            data[key] = data[key].isoformat() if data[key] else None
        return data


class ReferenceHub:
    """Maintain the silver order history and the dimension tables.

    Args:
        silver_path: Parquet file holding one row per order (latest version).
        watermark_path: JSON file with the newest ``last_update_at`` already merged.
        lookback_days: Overlap re-read behind the watermark to absorb late updates.
    """

    def __init__(self, silver_path: Path, watermark_path: Path, lookback_days: int = 2) -> None:
        self.silver_path = silver_path
        self.watermark_path = watermark_path
        self.lookback = timedelta(days=lookback_days)

    # -- watermark ----------------------------------------------------------- #
    def read_watermark(self) -> datetime | None:
        """Return the stored watermark, or ``None`` before the first sync."""
        if not self.watermark_path.exists():
            return None
        payload = json.loads(self.watermark_path.read_text(encoding="utf-8"))
        return datetime.fromisoformat(payload["watermark"])

    def _write_watermark(self, watermark: datetime, rows: int) -> None:
        payload = {
            "watermark": watermark.isoformat(),
            "rows": rows,
            "synced_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        atomic_write_text(json.dumps(payload, indent=2), self.watermark_path)

    # -- silver access --------------------------------------------------------- #
    def read_silver(self) -> pl.DataFrame:
        """Return the silver table, or an empty frame with the canonical schema."""
        if not self.silver_path.exists():
            return pl.DataFrame(schema=SILVER_SCHEMA)
        return pl.read_parquet(self.silver_path)

    def bootstrap(self, snapshot_path: Path) -> bool:
        """Seed an empty hub from a historical snapshot.

        Args:
            snapshot_path: Parquet snapshot following the silver schema.

        Returns:
            ``True`` if the hub was seeded, ``False`` if it already had data or the
            snapshot does not exist.
        """
        if self.silver_path.exists() or not snapshot_path.exists():
            return False
        snapshot = pl.read_parquet(snapshot_path).select(list(SILVER_SCHEMA))
        snapshot = snapshot.cast(pl.Schema(SILVER_SCHEMA)).sort("order_id")
        atomic_write_parquet(snapshot, self.silver_path)
        if snapshot.height:
            self._write_watermark(cast(datetime, snapshot["last_update_at"].max()), snapshot.height)
        LOGGER.info("hub bootstrapped", extra={"rows": snapshot.height})
        return True

    # -- synchronization ---------------------------------------------------------- #
    def sync(self, bronze: pl.DataFrame) -> SyncResult:
        """Merge new bronze rows into silver using the watermark.

        Only rows at or after ``watermark - lookback`` are considered.  A row is
        applied when its order is new or its ``last_update_at`` is strictly newer
        than the stored version, which makes the operation idempotent.

        Args:
            bronze: Consolidated export frame following the silver schema.

        Returns:
            Counters and the watermark movement.
        """
        silver = self.read_silver()
        before = self.read_watermark()
        delta = bronze
        if before is not None:
            delta = bronze.filter(pl.col("last_update_at") >= before - self.lookback)

        known = silver.select("order_id", pl.col("last_update_at").alias("_known_at"))
        joined = delta.join(known, on="order_id", how="left")
        is_new = pl.col("_known_at").is_null()
        is_newer = pl.col("last_update_at") > pl.col("_known_at")
        inserted = joined.filter(is_new).height
        updated = joined.filter(~is_new & is_newer).height
        applied = joined.filter(is_new | is_newer).drop("_known_at")

        merged = (
            pl.concat(
                [silver.join(applied.select("order_id"), on="order_id", how="anti"), applied],
                how="vertical",
            )
            .cast(pl.Schema(SILVER_SCHEMA))
            .sort("order_id")
        )
        atomic_write_parquet(merged, self.silver_path)

        after = cast("datetime | None", merged["last_update_at"].max() if merged.height else None)
        if before is not None and after is not None:
            after = max(before, after)
        if after is not None:
            self._write_watermark(after, merged.height)

        result = SyncResult(
            delta_rows=delta.height,
            inserted=inserted,
            updated=updated,
            unchanged=delta.height - inserted - updated,
            silver_rows=merged.height,
            watermark_before=before,
            watermark_after=after,
        )
        LOGGER.info("silver synchronized", extra=result.as_dict())
        return result

    # -- dimensions ------------------------------------------------------------------- #
    @staticmethod
    def load_dimension(reference_dir: Path, name: str) -> pl.DataFrame:
        """Load a dimension table stored as ``<name>.parquet``.

        Args:
            reference_dir: Folder with the reference tables.
            name: Table name without extension.

        Returns:
            The dimension frame.

        Raises:
            FileNotFoundError: If the table is absent.
        """
        path = reference_dir / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"reference table not found: {path}")
        return pl.read_parquet(path)
