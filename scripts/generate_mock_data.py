"""Generate a fully synthetic, deterministic dataset for the lakehouse pipeline.

Creates, under ``--out`` (default ``data``):

* ``raw/``        several ``.xlsx`` exports with different header spellings, one with a
                  banner above the header, one with intentionally corrupted style
                  metadata (to exercise the OOXML sanitizer);
* ``reference/``  dimension tables and a historical Parquet snapshot;
* ``templates/``  the workbook template with a structured table and formulas;
* ``manifest.json`` with the generation parameters and row counts.

All values are random and fictional.  No network access is required.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo

from fulfillment_lakehouse.config import GOLD_COLUMNS, SILVER_SCHEMA

BASE_TIME = datetime(2026, 6, 30, 18, 0, 0)
CUTOFF = BASE_TIME - timedelta(days=4)

REGIONS = ("NORTH", "SOUTH", "COAST", "HIGHLANDS", "CENTRAL")
WAREHOUSES = [(f"WH-{region[:2]}{n}", region, f"{region.title()} Hub {n}") for region in REGIONS for n in (1, 2)]
SLA_HOURS = {"standard": 96, "express": 48, "critical": 24}
SEGMENTS = ("consumer", "small_business", "enterprise", "partner")
FAMILIES = ("routers", "modems", "sensors", "batteries", "cables", "gateways", "cameras")
OPEN_STATUSES = ("created", "allocated", "picking", "packed", "in_transit", "on_hold")
DELAY_REASONS = (
    "stockout",
    "backorder",
    "address_incomplete",
    "address_invalid",
    "customer_absent",
    "customer_requested",
    "carrier_delay",
    "allocation_failed",
)

HEADER_VARIANTS = {
    "snake": [
        "order_id",
        "customer_ref",
        "customer_segment",
        "region",
        "warehouse_code",
        "product_family",
        "priority_tier",
        "status",
        "status_reason",
        "created_at",
        "last_update_at",
        "promised_date",
        "quantity",
        "unit_value",
        "notes",
    ],
    "short": [
        "Order No",
        "Client Ref",
        "Segment",
        "Sales Region",
        "WH Code",
        "Family",
        "Priority",
        "Order Status",
        "Reason",
        "Created",
        "Updated At",
        "Due Date",
        "Qty",
        "Unit Price",
        "Comments",
    ],
    "title": [
        "Order ID",
        "Customer",
        "Customer Segment",
        "Area",
        "Warehouse",
        "Product Category",
        "Service Level",
        "State",
        "State Reason",
        "Creation Date",
        "Last Update",
        "Promise Date",
        "Units",
        "Price",
        "Remarks",
    ],
}
CANONICAL = HEADER_VARIANTS["snake"]


def _hours(rng: np.random.Generator, low: float, high: float, size: int) -> np.ndarray:
    return rng.uniform(low, high, size) * 3600.0


def _to_datetimes(base: datetime, offsets_seconds: np.ndarray) -> list[datetime]:
    return [base + timedelta(seconds=float(s)) for s in offsets_seconds]


def build_orders(rows: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Create the ``(recent_orders, snapshot_versions, history_orders)`` frames."""
    rng = np.random.default_rng(seed)

    def common(n: int, start_id: int) -> dict[str, list]:
        wh = rng.integers(0, len(WAREHOUSES), n)
        return {
            "order_id": [f"ORD-{start_id + i:07d}" for i in range(n)],
            "customer_ref": [f"CUST-{x:05d}" for x in rng.integers(1, 9000, n)],
            "customer_segment": rng.choice(SEGMENTS, n, p=[0.45, 0.25, 0.2, 0.1]).tolist(),
            "warehouse_code": [WAREHOUSES[i][0] for i in wh],
            "region": [WAREHOUSES[i][1] for i in wh],
            "product_family": rng.choice(FAMILIES, n).tolist(),
            "priority_tier": rng.choice(list(SLA_HOURS), n, p=[0.6, 0.28, 0.12]).tolist(),
            "quantity": rng.integers(1, 21, n).tolist(),
            "unit_value": np.round(rng.uniform(5, 500, n), 2).tolist(),
        }

    # --- recent orders (appear in the raw exports) -------------------------- #
    n = rows
    data = common(n, 1)
    last_update = _to_datetimes(CUTOFF - timedelta(hours=12), _hours(rng, 0, 4 * 24 + 12, n))
    status = rng.choice(
        ["created", "allocated", "picking", "packed", "in_transit", "on_hold", "delivered", "cancelled"],
        n,
        p=[0.05, 0.1, 0.1, 0.08, 0.17, 0.05, 0.38, 0.07],
    ).tolist()
    is_open = np.array([s in OPEN_STATUSES for s in status])
    age_s = np.clip(rng.exponential(np.where(is_open, 1.6, 4.0) * 86400, n), 3600, 40 * 86400)
    created = [lu - timedelta(seconds=float(a)) for lu, a in zip(last_update, age_s, strict=True)]
    promised = [
        None if rng.random() < 0.03 else (c + timedelta(days=int(d))).date()
        for c, d in zip(created, rng.integers(2, 21, n), strict=True)
    ]
    notes, reasons = [], []
    for s in status:
        parts, reason = [], ""
        if s in OPEN_STATUSES and rng.random() < 0.5:
            reason = str(rng.choice(DELAY_REASONS))
            parts.append(f"reason: {reason}")
        if rng.random() < 0.2:
            parts.append(f"rescheduled x{int(rng.integers(1, 4))}")
        if s == "in_transit" and rng.random() < 0.8:
            parts.append(f"carrier_ref: CRR-{int(rng.integers(10000, 99999))}")
        notes.append(" | ".join(parts) if parts else None)
        reasons.append(reason.replace("_", " ") if reason else None)
    recent = pl.DataFrame(
        {
            **data,
            "status": status,
            "status_reason": reasons,
            "created_at": created,
            "last_update_at": last_update,
            "promised_date": promised,
            "notes": notes,
        }
    )

    # --- older snapshot versions of some recent orders -------------------------- #
    eligible = [i for i, c in enumerate(created) if c < CUTOFF - timedelta(days=1)]
    picked = [i for i in eligible if rng.random() < 0.7]
    old = _take(recent, picked).with_columns(
        pl.Series("status", rng.choice(["created", "allocated", "picking"], len(picked)).tolist()),
        pl.lit(None, dtype=pl.String).alias("status_reason"),
        pl.lit(None, dtype=pl.String).alias("notes"),
    )
    old_updates = [
        c + (CUTOFF - timedelta(hours=12) - c) * float(rng.uniform(0.1, 0.9)) for c in old["created_at"].to_list()
    ]
    old = old.with_columns(pl.Series("last_update_at", old_updates, dtype=pl.Datetime("us")))

    # --- history (snapshot only) -------------------------------------------------- #
    h = max(rows // 2, 1)
    hist_data = common(h, rows + 1)
    h_update = _to_datetimes(CUTOFF - timedelta(days=1), -_hours(rng, 24, 60 * 24, h))
    h_age = np.clip(rng.exponential(5 * 86400, h), 3600, 60 * 86400)
    h_status = rng.choice(
        ["delivered", "cancelled", "in_transit", "on_hold", "picking"], h, p=[0.84, 0.13, 0.01, 0.01, 0.01]
    ).tolist()
    history = pl.DataFrame(
        {
            **hist_data,
            "status": h_status,
            "status_reason": [None] * h,
            "created_at": [u - timedelta(seconds=float(a)) for u, a in zip(h_update, h_age, strict=True)],
            "last_update_at": h_update,
            "promised_date": [(u + timedelta(days=3)).date() for u in h_update],
            "notes": [None] * h,
        }
    )
    return recent, old, history


def _take(frame: pl.DataFrame, indices: list[int]) -> pl.DataFrame:
    """Select rows by position."""
    return frame.select(pl.all().gather(indices))


def _typed(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.select(list(SILVER_SCHEMA)).cast(SILVER_SCHEMA)


def _file_rows(frame: pl.DataFrame, variant: str, rng: np.random.Generator) -> list[list]:
    """Convert canonical rows to the cell values written for a given header variant."""
    out: list[list] = []
    for r in frame.select(CANONICAL).iter_rows():
        row = list(r)
        if variant == "short":
            row[7] = str(row[7]).replace("_", " ").title()  # "In Transit"
            row[3] = row[3] if rng.random() > 0.08 else None  # region sometimes blank
            if rng.random() < 0.002:
                row[12] = "n/a"  # dirty quantity
        elif variant == "title":
            row[9] = row[9].strftime("%d/%m/%Y %H:%M")
            row[10] = row[10].strftime("%d/%m/%Y %H:%M")
            row[11] = row[11].strftime("%Y-%m-%d") if row[11] else None
            row[2] = str(row[2]).replace("_", " ").title()
            row[6] = str(row[6]).upper()
        out.append(row)
    return out


def _write_export(path: Path, header: list[str], rows: list[list], banner: bool = False) -> None:
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Export")
    if banner:
        sheet.append(["Legacy export - generated automatically"])
        sheet.append([])
    sheet.append(header)
    for row in rows:
        sheet.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def _add_dangling_style_refs(sheet_xml: bytes, every: int = 11) -> bytes:
    """Give every `every`-th unstyled cell a style index that does not exist."""
    seen = 0

    def patch(match: re.Match[bytes]) -> bytes:
        nonlocal seen
        seen += 1
        return match.group(0) + b' s="63"' if seen % every == 0 else match.group(0)

    return re.sub(rb'<c r="[A-Z]+\d+"(?![^>]*\bs=)', patch, sheet_xml)


def corrupt_style_metadata(path: Path) -> None:
    """Rewrite an XLSX so its style table is inconsistent.

    The declared ``cellXfs`` count is shrunk and a number of cells point to style
    indexes that do not exist, which makes strict readers fail.
    """
    source = path.read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(source)) as archive, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        for info in archive.infolist():
            data = archive.read(info.filename)
            if info.filename == "xl/styles.xml":
                data = re.sub(rb'(<cellXfs\b[^>]*?count=")\d+(")', rb"\g<1>1\g<2>", data, count=1)
            elif info.filename.startswith("xl/worksheets/sheet"):
                data = _add_dangling_style_refs(data)
            target.writestr(info, data)
    path.write_bytes(buffer.getvalue())


def write_template(path: Path) -> None:
    """Create the workbook template (structured table, formats and live formulas)."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Data"
    sample = {
        "created_at": datetime(2026, 1, 1, 8, 0),
        "last_update_at": datetime(2026, 1, 1, 9, 0),
        "promised_date": datetime(2026, 1, 5).date(),
        "quantity": 1,
        "unit_value": 1.0,
        "order_value": 1.0,
        "age_days": 0,
        "sla_hours": 24,
        "sla_remaining_hours": 1.0,
        "days_to_promise": 1,
        "reschedule_count": 0,
    }
    formats = {
        "created_at": "yyyy-mm-dd hh:mm",
        "last_update_at": "yyyy-mm-dd hh:mm",
        "promised_date": "yyyy-mm-dd",
        "quantity": "#,##0",
        "unit_value": "#,##0.00",
        "order_value": "#,##0.00",
        "sla_remaining_hours": "#,##0.0",
    }
    for col, name in enumerate(GOLD_COLUMNS, start=1):
        head = sheet.cell(row=1, column=col, value=name)
        head.font = Font(name="Arial", bold=True, color="FFFFFF")
        head.fill = PatternFill("solid", fgColor="1F3A5F")
        head.alignment = Alignment(horizontal="center")
        cell = sheet.cell(row=2, column=col, value=sample.get(name, "sample"))
        cell.font = Font(name="Arial", size=10)
        if name in formats:
            cell.number_format = formats[name]
        sheet.column_dimensions[head.column_letter].width = max(14, len(name) + 4)
    last = sheet.cell(row=1, column=len(GOLD_COLUMNS)).coordinate
    table = Table(displayName="tblBacklog", ref=f"A1:{last[:-1]}2")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    sheet.add_table(table)
    sheet.freeze_panes = "A2"

    summary = workbook.create_sheet("Live Summary")
    summary["A1"] = "Live formulas over the injected table"
    summary["A1"].font = Font(name="Arial", size=14, bold=True)
    summary["A3"], summary["B3"] = "Orders in table", "=ROWS(tblBacklog[order_id])"
    summary["A4"], summary["B4"] = "Total value", "=SUM(tblBacklog[order_value])"
    summary["A5"], summary["B5"] = "SLA breached", '=COUNTIF(tblBacklog[sla_state],"breached")'
    summary.column_dimensions["A"].width = 24
    summary.column_dimensions["B"].width = 18
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)


def generate_dataset(out: Path, rows: int = 20_000, seed: int = 42) -> dict[str, object]:
    """Generate the complete synthetic dataset.

    Args:
        out: Target data directory.
        rows: Number of rows spread over the raw exports.
        seed: Random seed (same seed, same data).

    Returns:
        The manifest that is also written to ``manifest.json``.
    """
    rng = np.random.default_rng(seed + 1)
    recent, old_versions, history = build_orders(rows, seed)
    raw_dir, ref_dir = out / "raw", out / "reference"
    for folder in (raw_dir, ref_dir):
        folder.mkdir(parents=True, exist_ok=True)
        for stale in folder.glob("*"):
            stale.unlink()

    order = rng.permutation(recent.height)
    malformed_count = max(recent.height // 50, 1)
    malformed_idx, rest_idx = order[:malformed_count], order[malformed_count:]
    chunks = np.array_split(rest_idx, 3)
    variants = ("snake", "short", "title")
    files: list[str] = []
    for position, (chunk, variant) in enumerate(zip(chunks, variants, strict=True), start=1):
        part = _take(recent, chunk.tolist())
        name = f"orders_export_{position}.xlsx"
        extra = []
        if position == 2:  # stale duplicate versions of rows that live in another file
            donors = _take(recent, chunks[0][: max(len(chunks[0]) // 40, 1)].tolist())
            stale = donors.with_columns(
                pl.max_horizontal(pl.col("created_at"), pl.col("last_update_at") - pl.duration(hours=3)).alias(
                    "last_update_at"
                ),
                pl.lit("allocated").alias("status"),
            )
            extra = _file_rows(stale, variant, rng)
        _write_export(
            raw_dir / name, HEADER_VARIANTS[variant], _file_rows(part, variant, rng) + extra, banner=(position == 1)
        )
        files.append(name)

    malformed_name = "orders_export_legacy_malformed.xlsx"
    _write_export(raw_dir / malformed_name, CANONICAL, _file_rows(_take(recent, malformed_idx.tolist()), "snake", rng))
    corrupt_style_metadata(raw_dir / malformed_name)
    files.append(malformed_name)

    snapshot = pl.concat([_typed(old_versions), _typed(history)])
    snapshot.write_parquet(ref_dir / "orders_snapshot.parquet", compression="zstd")
    pl.DataFrame(
        {
            "warehouse_code": [w[0] for w in WAREHOUSES],
            "region": [w[1] for w in WAREHOUSES],
            "site_name": [w[2] for w in WAREHOUSES],
        }
    ).write_parquet(ref_dir / "dim_warehouse.parquet")
    pl.DataFrame({"priority_tier": list(SLA_HOURS), "sla_hours": list(SLA_HOURS.values())}).write_parquet(
        ref_dir / "dim_sla.parquet"
    )
    write_template(out / "templates" / "backlog_template.xlsx")

    manifest = {
        "seed": seed,
        "raw_rows": rows,
        "snapshot_rows": snapshot.height,
        "raw_files": files,
        "malformed_file": malformed_name,
        "as_of_hint": (CUTOFF - timedelta(hours=12)).isoformat(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--rows", type=int, default=20_000, help="rows across raw exports (10k-100k typical)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = generate_dataset(args.out, args.rows, args.seed)
    print(
        f"generated {manifest['raw_rows']:,} raw rows in {len(manifest['raw_files'])} files "
        f"+ {manifest['snapshot_rows']:,} snapshot rows -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
