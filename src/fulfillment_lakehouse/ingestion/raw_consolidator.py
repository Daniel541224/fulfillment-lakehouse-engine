"""Fast spreadsheet ingestion (FastExcel + Polars) with schema normalization."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import fastexcel
import polars as pl

from fulfillment_lakehouse.config import (
    REQUIRED_COLUMNS,
    SILVER_SCHEMA,
    build_alias_lookup,
    normalize_header,
)
from fulfillment_lakehouse.ingestion.ooxml_sanitizer import sanitize_xlsx
from fulfillment_lakehouse.logging_config import get_logger

LOGGER = get_logger("ingestion.consolidator")

_PROBE_ROWS = 15
_MIN_HEADER_MATCHES = 4
_EXCEL_EPOCH = pl.datetime(1899, 12, 30)
_DATETIME_FORMATS = (
    "%Y-%m-%d %H:%M:%S%.f",
    "%Y-%m-%dT%H:%M:%S%.f",
    "%Y-%m-%d %H:%M",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%m/%d/%Y %H:%M:%S",
    "%Y-%m-%d",
    "%d/%m/%Y",
)
_LOWER_COLUMNS = ("customer_segment", "priority_tier", "status", "status_reason")
_UPPER_COLUMNS = ("region", "warehouse_code", "order_id")


class IngestionError(RuntimeError):
    """Raised when a file cannot be mapped onto the canonical schema."""


@dataclass(frozen=True, slots=True)
class IngestionStats:
    """Counters describing one consolidation run."""

    files: int = 0
    repaired_files: int = 0
    rows_read: int = 0
    rows_dropped_invalid: int = 0
    duplicates_removed: int = 0
    rows_out: int = 0

    def as_dict(self) -> dict[str, int]:
        """Return the counters as a plain dictionary."""
        return asdict(self)


def discover_exports(directory: Path) -> list[Path]:
    """List ``.xlsx`` exports in a directory, sorted by name.

    Args:
        directory: Folder to scan (non-recursive).

    Returns:
        Sorted file paths, ignoring temporary lock files.
    """
    return sorted(p for p in directory.glob("*.xlsx") if not p.name.startswith("~$"))


def _find_header_row(book: fastexcel.ExcelReader, lookup: dict[str, str]) -> int:
    """Locate the header row by counting known column aliases in the first rows."""
    probe = book.load_sheet(0, header_row=None, n_rows=_PROBE_ROWS, dtypes="string").to_polars()
    for index, row in enumerate(probe.iter_rows()):
        hits = {lookup[normalize_header(str(c))] for c in row if c and normalize_header(str(c)) in lookup}
        if len(hits) >= _MIN_HEADER_MATCHES:
            return index
    raise IngestionError("no header row with enough known columns in the first rows")


def _text(column: str) -> pl.Expr:
    stripped = pl.col(column).cast(pl.String, strict=False).str.strip_chars()
    return pl.when(stripped == "").then(None).otherwise(stripped)


def _datetime_expr(column: str, dtype: pl.DataType) -> pl.Expr:
    col = pl.col(column)
    if dtype == pl.Datetime or isinstance(dtype, pl.Datetime):
        return col.cast(pl.Datetime("us"))
    if dtype == pl.Date:
        return col.cast(pl.Datetime("us"))
    if dtype.is_numeric():
        micros = (col.cast(pl.Float64) * 86_400_000_000).round(0).cast(pl.Int64, strict=False)
        return _EXCEL_EPOCH + pl.duration(microseconds=micros)
    text = _text(column)
    return pl.coalesce([text.str.to_datetime(f, strict=False, time_unit="us") for f in _DATETIME_FORMATS])


def _coerce(frame: pl.DataFrame, column: str, target: pl.DataType) -> pl.Expr:
    """Build the expression converting ``column`` to the canonical dtype."""
    source = frame.schema[column]
    if target == pl.String:
        expr = _text(column)
        if column in _LOWER_COLUMNS:
            expr = expr.str.to_lowercase().str.replace_all(r"[\s-]+", "_")
        if column in _UPPER_COLUMNS:
            expr = expr.str.to_uppercase()
        return expr.alias(column)
    if isinstance(target, pl.Datetime):
        return _datetime_expr(column, source).alias(column)
    if target == pl.Date:
        return _datetime_expr(column, source).dt.date().alias(column)
    numeric = _text(column).str.replace_all(",", "") if source == pl.String else pl.col(column)
    if target == pl.Int64:
        return numeric.cast(pl.Float64, strict=False).round(0).cast(pl.Int64, strict=False).alias(column)
    return numeric.cast(pl.Float64, strict=False).alias(column)


def normalize_schema(raw: pl.DataFrame) -> pl.DataFrame:
    """Map an arbitrary export onto :data:`SILVER_SCHEMA`.

    Headers are normalized and resolved through the alias table, unknown columns
    are dropped, missing ones become null, and every column is cast leniently
    (unparseable values become null instead of aborting the run).

    Args:
        raw: Frame as read from a spreadsheet.

    Returns:
        Frame with exactly the canonical columns and dtypes.
    """
    lookup = build_alias_lookup()
    renamed: dict[str, str] = {}
    for header in raw.columns:
        canonical = lookup.get(normalize_header(header))
        if canonical and canonical not in renamed.values():
            renamed[header] = canonical
    frame = raw.select(list(renamed)).rename(renamed)
    for name, dtype in SILVER_SCHEMA.items():
        if name not in frame.columns:
            frame = frame.with_columns(pl.lit(None, dtype=dtype).alias(name))
    coerced = frame.with_columns([_coerce(frame, n, t) for n, t in SILVER_SCHEMA.items()])
    return coerced.select(list(SILVER_SCHEMA))


def read_export(path: Path) -> tuple[pl.DataFrame, bool]:
    """Read one export with automatic style repair and header detection.

    Args:
        path: Spreadsheet file.

    Returns:
        ``(normalized_frame, was_repaired)``.

    Raises:
        IngestionError: If no usable header row exists.
    """
    result = sanitize_xlsx(path)
    book = fastexcel.read_excel(result.data)
    header_row = _find_header_row(book, build_alias_lookup())
    raw = book.load_sheet(0, header_row=header_row).to_polars()
    return normalize_schema(raw), result.repaired


def consolidate_exports(paths: Iterable[Path]) -> tuple[pl.DataFrame, IngestionStats]:
    """Combine many exports into one deduplicated bronze table.

    Rows without the required keys are dropped; for duplicate order ids the row
    with the newest ``last_update_at`` wins.

    Args:
        paths: Export files to read.

    Returns:
        The consolidated frame and run statistics.

    Raises:
        IngestionError: If ``paths`` is empty.
    """
    selected: Sequence[Path] = list(paths)
    if not selected:
        raise IngestionError("no input files to consolidate")

    frames: list[pl.DataFrame] = []
    repaired = 0
    for path in selected:
        frame, was_repaired = read_export(path)
        repaired += int(was_repaired)
        frames.append(frame)
        LOGGER.info(
            "export read",
            extra={"file": path.name, "rows": frame.height, "repaired": was_repaired},
        )

    combined = pl.concat(frames, how="vertical")
    valid = combined.drop_nulls(list(REQUIRED_COLUMNS))
    deduped = valid.sort("last_update_at", maintain_order=True).unique(
        subset="order_id", keep="last", maintain_order=True
    )
    stats = IngestionStats(
        files=len(selected),
        repaired_files=repaired,
        rows_read=combined.height,
        rows_dropped_invalid=combined.height - valid.height,
        duplicates_removed=valid.height - deduped.height,
        rows_out=deduped.height,
    )
    return deduped, stats
