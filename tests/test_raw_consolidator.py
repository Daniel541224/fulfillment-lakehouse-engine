from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
from openpyxl import Workbook

from conftest import ROWS
from fulfillment_lakehouse.config import SILVER_SCHEMA
from fulfillment_lakehouse.ingestion.raw_consolidator import (
    IngestionError,
    consolidate_exports,
    discover_exports,
    normalize_schema,
    read_export,
)


def test_consolidation_reads_every_variant_and_repairs_the_malformed_file(dataset_dir: Path) -> None:
    frame, stats = consolidate_exports(discover_exports(dataset_dir / "raw"))
    assert stats.files == 4
    assert stats.repaired_files == 1
    assert stats.rows_out == ROWS == frame.height
    assert stats.duplicates_removed > 0, "stale duplicate versions must be collapsed"
    assert frame.schema == pl.Schema(SILVER_SCHEMA)
    assert frame["order_id"].n_unique() == frame.height


def test_all_header_spellings_and_date_formats_are_normalized(dataset_dir: Path) -> None:
    for name in ("orders_export_1.xlsx", "orders_export_2.xlsx", "orders_export_3.xlsx"):
        frame, repaired = read_export(dataset_dir / "raw" / name)
        assert not repaired
        assert frame.height > 100
        assert frame["created_at"].null_count() == 0, name
        assert frame["last_update_at"].null_count() == 0, name
        assert (frame["created_at"] <= frame["last_update_at"]).all(), name
        assert set(frame["status"].unique()) <= {
            "created",
            "allocated",
            "picking",
            "packed",
            "in_transit",
            "on_hold",
            "delivered",
            "cancelled",
        }, name
        assert set(frame["priority_tier"].unique()) <= {"standard", "express", "critical"}, name


def test_dirty_values_become_nulls_instead_of_failures() -> None:
    raw = pl.DataFrame(
        {
            "Order No": [" a-1 ", "a-2", None, "a-4"],
            "Qty": ["5", "n/a", "7", "1,200"],
            "Updated At": ["2026-01-02 10:00:00", "02/01/2026 10:30", "garbage", "2026-01-04"],
            "Created": ["2026-01-01 00:00:00"] * 4,
            "Due Date": ["2026-02-01", None, "", "2026-02-03"],
            "Unit Price": ["1.5", "2", "3", None],
        }
    )
    out = normalize_schema(raw)
    assert out["order_id"].to_list() == ["A-1", "A-2", None, "A-4"]
    assert out["quantity"].to_list() == [5, None, 7, 1200]
    assert out["last_update_at"].to_list() == [
        datetime(2026, 1, 2, 10, 0),
        datetime(2026, 1, 2, 10, 30),
        None,
        datetime(2026, 1, 4),
    ]
    assert out["promised_date"].to_list() == [date(2026, 2, 1), None, None, date(2026, 2, 3)]
    assert out["unit_value"].to_list() == [1.5, 2.0, 3.0, None]
    assert out["region"].null_count() == 4, "absent columns are created as nulls"


def test_excel_serial_numbers_are_converted() -> None:
    raw = pl.DataFrame({"order_id": ["x"], "last_update_at": [46023.5], "created_at": [46023.0]})
    out = normalize_schema(raw)
    assert out["created_at"][0] == datetime(2026, 1, 1, 0, 0)
    assert out["last_update_at"][0] == datetime(2026, 1, 1, 12, 0)


def _write(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    workbook = Workbook()
    workbook.active.append(header)
    for row in rows:
        workbook.active.append(row)
    workbook.save(path)
    return path


def test_rows_without_keys_are_dropped_and_newest_duplicate_wins(tmp_path: Path) -> None:
    header = ["order_id", "status", "created_at", "last_update_at", "quantity"]
    path = _write(
        tmp_path / "in.xlsx",
        header,
        [
            ["K-1", "created", datetime(2026, 1, 1), datetime(2026, 1, 2), 1],
            ["K-1", "delivered", datetime(2026, 1, 1), datetime(2026, 1, 5), 1],
            [None, "created", datetime(2026, 1, 1), datetime(2026, 1, 2), 1],
            ["K-2", "created", datetime(2026, 1, 1), None, 1],
        ],
    )
    frame, stats = consolidate_exports([path])
    assert stats.rows_dropped_invalid == 2
    assert stats.duplicates_removed == 1
    assert frame["status"].to_list() == ["delivered"]


def test_file_without_recognizable_header_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "bad.xlsx", ["alpha", "beta"], [[1, 2]])
    with pytest.raises(IngestionError):
        read_export(path)


def test_empty_input_list_is_rejected() -> None:
    with pytest.raises(IngestionError):
        consolidate_exports([])


def test_discover_ignores_lock_files(tmp_path: Path) -> None:
    (tmp_path / "a.xlsx").write_bytes(b"x")
    (tmp_path / "~$a.xlsx").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in discover_exports(tmp_path)] == ["a.xlsx"]
