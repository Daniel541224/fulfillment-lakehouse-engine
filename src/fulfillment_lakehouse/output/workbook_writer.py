"""Styled executive workbook built with OpenPyXL from the summary cubes."""

from __future__ import annotations

import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from fulfillment_lakehouse.output.summary_cubes import SummaryCubes, TabularCube

KPI_LABELS: dict[str, str] = {
    "open_orders": "Open orders",
    "total_units": "Units in backlog",
    "total_value": "Backlog value",
    "sla_breached": "SLA breached orders",
    "sla_at_risk": "SLA at-risk orders",
    "breach_rate": "SLA breach rate",
    "avg_age_days": "Average age (days)",
    "critical_breaches": "Critical SLA breaches",
}

OVERVIEW_SHEET = "Overview"
KPI_FIRST_ROW = 4

_HEADER_FILL = PatternFill("solid", fgColor="1F3A5F")
_ZEBRA_FILL = PatternFill("solid", fgColor="EEF2F7")
_TOTAL_FILL = PatternFill("solid", fgColor="D5DEEA")
_THIN = Side(style="thin", color="B8C2CF")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_FONT = "Arial"


def _number_format(header: str, value: object) -> str | None:
    lowered = header.lower()
    if "rate" in lowered:
        return "0.0%"
    if isinstance(value, float):
        return "#,##0.00"
    if isinstance(value, int) and not isinstance(value, bool):
        return "#,##0"
    return None


def _sheet_title(title: str) -> str:
    return re.sub(r"[\\/*?:\[\]]", " ", title)[:31]


def _write_table(sheet: Worksheet, cube: TabularCube, top: int) -> int:
    """Write one cube starting at row ``top`` and return the next free row."""
    sheet.cell(row=top, column=1, value=cube.title).font = Font(name=_FONT, size=13, bold=True)
    header_row = top + 1
    for col, text in enumerate(cube.headers(), start=1):
        cell = sheet.cell(row=header_row, column=col, value=text)
        cell.font = Font(name=_FONT, bold=True, color="FFFFFF")
        cell.fill = _HEADER_FILL
        cell.border = _BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    emphasized = cube.emphasized_rows()
    headers = cube.headers()
    rows = cube.rows()
    for offset, row in enumerate(rows):
        for col, value in enumerate(row, start=1):
            cell = sheet.cell(row=header_row + 1 + offset, column=col, value=value)
            cell.font = Font(name=_FONT, bold=offset in emphasized)
            cell.border = _BORDER
            if offset in emphasized:
                cell.fill = _TOTAL_FILL
            elif offset % 2 == 1:
                cell.fill = _ZEBRA_FILL
            if col > 1:
                fmt = _number_format(headers[col - 1], value)
                if fmt:
                    cell.number_format = fmt
                cell.alignment = Alignment(horizontal="right")
    return header_row + len(rows) + 3


def _fit_columns(sheet: Worksheet) -> None:
    widths: dict[int, int] = {}
    for row in sheet.iter_rows():
        for cell in row:
            if cell.value is not None and cell.row > 2:
                widths[cell.column] = max(widths.get(cell.column, 0), len(str(cell.value)))
    for column, width in widths.items():
        sheet.column_dimensions[get_column_letter(column)].width = min(max(width + 3, 12), 46)


def write_executive_workbook(cubes: SummaryCubes, path: Path, as_of_label: str = "") -> Path:
    """Create the executive workbook.

    The ``Overview`` sheet carries the KPI block (labels in column A, values in
    column B from row 4) followed by the first table; every other table gets its
    own sheet.

    Args:
        cubes: Output of :func:`build_cubes`.
        path: Destination ``.xlsx`` file.
        as_of_label: Optional text shown under the title.

    Returns:
        ``path``.
    """
    workbook = Workbook()
    overview = workbook.active
    overview.title = OVERVIEW_SHEET
    overview.sheet_view.showGridLines = False
    overview["A1"] = "Fulfillment backlog - executive summary"
    overview["A1"].font = Font(name=_FONT, size=16, bold=True, color="1F3A5F")
    overview["A2"] = f"As of {as_of_label}" if as_of_label else ""
    overview["A2"].font = Font(name=_FONT, italic=True, color="5A6675")
    for col, text in enumerate(("KPI", "Value"), start=1):
        cell = overview.cell(row=KPI_FIRST_ROW - 1, column=col, value=text)
        cell.font = Font(name=_FONT, bold=True, color="FFFFFF")
        cell.fill = _HEADER_FILL
    for index, (key, label) in enumerate(KPI_LABELS.items()):
        row = KPI_FIRST_ROW + index
        overview.cell(row=row, column=1, value=label).font = Font(name=_FONT)
        value_cell = overview.cell(row=row, column=2, value=cubes.kpis[key])
        value_cell.font = Font(name=_FONT, bold=True)
        value_cell.number_format = _number_format(key, cubes.kpis[key]) or "General"
        value_cell.alignment = Alignment(horizontal="right")

    next_row = KPI_FIRST_ROW + len(KPI_LABELS) + 2
    tables = list(cubes.tables)
    if tables:
        _write_table(overview, tables[0], next_row)
    for cube in tables[1:]:
        sheet = workbook.create_sheet(_sheet_title(cube.title))
        sheet.sheet_view.showGridLines = False
        _write_table(sheet, cube, 1)
        sheet.freeze_panes = "B3"
        _fit_columns(sheet)
    _fit_columns(overview)
    overview.column_dimensions["A"].width = 30

    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path
