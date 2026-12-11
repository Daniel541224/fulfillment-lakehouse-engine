"""Surgical OpenXML injection: write a DataFrame into a template workbook's table.

The template is treated as a ZIP archive.  Only three kinds of parts are touched:
the worksheet that hosts the table (its ``<sheetData>`` block and ``<dimension>``),
the table definition (``ref`` / ``autoFilter``) and the workbook calculation flag.
Styles, pivot caches, slicers, charts, defined names and every other part are
copied byte-for-byte.  No spreadsheet application and no DOM of the full sheet are
ever needed.
"""

from __future__ import annotations

import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from posixpath import dirname, join, normpath

import polars as pl
from openpyxl.utils import column_index_from_string, get_column_letter

from fulfillment_lakehouse.logging_config import get_logger

LOGGER = get_logger("output.injector")

_MAIN_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_SHEET_DATA = re.compile(r"<sheetData\b[^>]*?(?:/>|>.*?</sheetData>)", re.DOTALL)
_ROW = re.compile(r"<row\b[^>]*?(?:/>|>.*?</row>)", re.DOTALL)
_CELL_STYLE = re.compile(r"<c\b[^>]*?\br=\"([A-Z]+)\d+\"[^>]*?>", re.DOTALL)
_ILLEGAL_XML = r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]"
_EXCEL_EPOCH_OFFSET_DAYS = 25_569  # days between 1899-12-30 and 1970-01-01


class InjectionError(RuntimeError):
    """Raised when the template does not have the expected sheet or table."""


@dataclass(frozen=True, slots=True)
class InjectionResult:
    """Summary of one injection."""

    path: Path
    rows: int
    columns: int
    seconds: float


def _parse(archive: zipfile.ZipFile, name: str) -> ET.Element:
    return ET.fromstring(archive.read(name))


def _resolve_sheet_part(archive: zipfile.ZipFile, sheet_name: str) -> str:
    workbook = _parse(archive, "xl/workbook.xml")
    rel_id = None
    for sheet in workbook.iter(f"{_MAIN_NS}sheet"):
        if sheet.get("name") == sheet_name:
            rel_id = sheet.get(f"{_REL_NS}id")
    if rel_id is None:
        raise InjectionError(f"sheet {sheet_name!r} not found in template")
    for rel in _parse(archive, "xl/_rels/workbook.xml.rels").iter(f"{_PKG_REL_NS}Relationship"):
        if rel.get("Id") == rel_id:
            target = rel.get("Target", "")
            return target.lstrip("/") if target.startswith("/") else normpath(join("xl", target))
    raise InjectionError(f"relationship {rel_id!r} missing for sheet {sheet_name!r}")


def _resolve_table_part(archive: zipfile.ZipFile, sheet_part: str, table_name: str) -> str:
    rels_name = f"{dirname(sheet_part)}/_rels/{sheet_part.rsplit('/', 1)[-1]}.rels"
    if rels_name not in archive.namelist():
        raise InjectionError(f"sheet {sheet_part} has no tables")
    for rel in _parse(archive, rels_name).iter(f"{_PKG_REL_NS}Relationship"):
        if not rel.get("Type", "").endswith("/table"):
            continue
        target = rel.get("Target", "")
        part = target.lstrip("/") if target.startswith("/") else normpath(join(dirname(sheet_part), target))
        root = _parse(archive, part)
        if table_name in (root.get("name"), root.get("displayName")):
            return part
    raise InjectionError(f"table {table_name!r} not found on sheet {sheet_part}")


def _template_styles(sheet_xml: str, header_row: int) -> dict[str, str]:
    """Return ``column letter -> style id`` taken from the first body row."""
    styles: dict[str, str] = {}
    for row in _ROW.findall(_SHEET_DATA.search(sheet_xml).group(0)):  # type: ignore[union-attr]
        number = re.search(r"\br=\"(\d+)\"", row)
        if number and int(number.group(1)) == header_row + 1:
            for match in _CELL_STYLE.finditer(row):
                style = re.search(r"\bs=\"(\d+)\"", match.group(0))
                if style:
                    styles[match.group(1)] = style.group(1)
    return styles


def _head_rows(sheet_xml: str, header_row: int) -> list[str]:
    block = _SHEET_DATA.search(sheet_xml)
    assert block is not None
    kept = []
    for row in _ROW.findall(block.group(0)):
        number = re.search(r"\br=\"(\d+)\"", row)
        if number and int(number.group(1)) <= header_row:
            kept.append(row)
    return kept


def _column_fragments(series: pl.Series) -> list[str | None]:
    """Convert a column to XML value fragments (``None`` means empty cell).

    Each fragment is ``"<kind>|<payload>"`` where kind selects the cell type.
    """
    dtype = series.dtype
    if dtype == pl.String:
        cleaned = series.str.replace_all(_ILLEGAL_XML, "").str.replace_all("&", "&amp;")
        cleaned = cleaned.str.replace_all("<", "&lt;").str.replace_all(">", "&gt;")
        return [None if v is None else "s|" + v for v in cleaned.to_list()]
    if dtype == pl.Boolean:
        return [None if v is None else f"b|{int(v)}" for v in series.to_list()]
    if dtype == pl.Date:
        serial = series.dt.epoch("d") + _EXCEL_EPOCH_OFFSET_DAYS
        return [None if v is None else f"n|{v}" for v in serial.to_list()]
    if isinstance(dtype, pl.Datetime):
        serial = series.dt.epoch("us") / 86_400_000_000 + _EXCEL_EPOCH_OFFSET_DAYS
        return [None if v is None else f"n|{v:.9f}".rstrip("0").rstrip(".") for v in serial.to_list()]
    if dtype.is_float():
        return [
            None if v is None or v != v or v in (float("inf"), float("-inf")) else f"n|{v!r}" for v in series.to_list()
        ]
    if dtype.is_integer():
        return [None if v is None else f"n|{v}" for v in series.to_list()]
    return _column_fragments(series.cast(pl.String))


def _render_rows(
    frame: pl.DataFrame,
    column_letters: list[str],
    column_names: list[str],
    styles: dict[str, str],
    first_row: int,
) -> list[str]:
    fragments: list[list[str | None]] = [
        _column_fragments(frame[name]) if name in frame.columns else [None] * frame.height for name in column_names
    ]
    style_attr = [f' s="{styles[c]}"' if c in styles else "" for c in column_letters]
    rows: list[str] = []
    for offset, values in enumerate(zip(*fragments, strict=True) if fragments else []):
        number = first_row + offset
        cells: list[str] = []
        for letter, style, value in zip(column_letters, style_attr, values, strict=True):
            if value is None:
                if style:
                    cells.append(f'<c r="{letter}{number}"{style}/>')
                continue
            kind, payload = value.split("|", 1)
            if kind == "n":
                cells.append(f'<c r="{letter}{number}"{style}><v>{payload}</v></c>')
            elif kind == "b":
                cells.append(f'<c r="{letter}{number}"{style} t="b"><v>{payload}</v></c>')
            else:
                cells.append(
                    f'<c r="{letter}{number}"{style} t="inlineStr"><is><t xml:space="preserve">{payload}</t></is></c>'
                )
        rows.append(f'<row r="{number}">{"".join(cells)}</row>')
    return rows


def _force_recalculation(workbook_xml: str) -> str:
    if "<calcPr" in workbook_xml:
        if "fullCalcOnLoad" in workbook_xml:
            return re.sub(r'fullCalcOnLoad="[^"]*"', 'fullCalcOnLoad="1"', workbook_xml)
        return workbook_xml.replace("<calcPr", '<calcPr fullCalcOnLoad="1"', 1)
    for marker in ("<oleSize", "<customWorkbookViews", "<pivotCaches", "<extLst", "</workbook>"):
        position = workbook_xml.find(marker)
        if position != -1:
            return workbook_xml[:position] + '<calcPr fullCalcOnLoad="1"/>' + workbook_xml[position:]
    return workbook_xml


def inject_table(
    template: Path,
    output: Path,
    frame: pl.DataFrame,
    sheet_name: str = "Data",
    table_name: str = "tblBacklog",
) -> InjectionResult:
    """Write ``frame`` into the table ``table_name`` of ``template``.

    Table columns are matched to frame columns by name, so the template defines
    layout and formatting while the frame supplies the data.  Column styles are
    inherited from the first body row of the template.

    Args:
        template: Source workbook containing the sheet and structured table.
        output: Destination ``.xlsx`` (written atomically).
        frame: Data to inject.
        sheet_name: Worksheet hosting the table.
        table_name: Name of the structured table to resize and fill.

    Returns:
        Row/column counts and elapsed seconds.

    Raises:
        InjectionError: If the sheet or table cannot be located.
    """
    started = time.perf_counter()
    with zipfile.ZipFile(template) as source:
        sheet_part = _resolve_sheet_part(source, sheet_name)
        table_part = _resolve_table_part(source, sheet_part, table_name)
        table_root = _parse(source, table_part)
        ref = table_root.get("ref", "")
        match = re.fullmatch(r"([A-Z]+)(\d+):([A-Z]+)(\d+)", ref)
        if match is None:
            raise InjectionError(f"unsupported table reference {ref!r}")
        first_col = column_index_from_string(match.group(1))
        header_row = int(match.group(2))
        names = [c.get("name", "") for c in table_root.iter(f"{_MAIN_NS}tableColumn")]
        letters = [get_column_letter(first_col + i) for i in range(len(names))]

        sheet_xml = source.read(sheet_part).decode("utf-8")
        if _SHEET_DATA.search(sheet_xml) is None:
            raise InjectionError(f"no sheetData block in {sheet_part}")
        styles = _template_styles(sheet_xml, header_row)
        body = _render_rows(frame, letters, names, styles, header_row + 1)
        last_row = header_row + max(frame.height, 1)
        last_ref = f"{letters[-1]}{last_row}"
        new_ref = f"{match.group(1)}{header_row}:{last_ref}"

        sheet_data = "<sheetData>" + "".join([*_head_rows(sheet_xml, header_row), *body]) + "</sheetData>"
        new_sheet = _SHEET_DATA.sub(lambda _m: sheet_data, sheet_xml, count=1)
        new_sheet = re.sub(r"<dimension\b[^>]*/>", f'<dimension ref="A1:{last_ref}"/>', new_sheet, count=1)
        new_table = source.read(table_part).decode("utf-8").replace(f'ref="{ref}"', f'ref="{new_ref}"')
        workbook_xml = _force_recalculation(source.read("xl/workbook.xml").decode("utf-8"))
        replacements = {
            sheet_part: new_sheet.encode("utf-8"),
            table_part: new_table.encode("utf-8"),
            "xl/workbook.xml": workbook_xml.encode("utf-8"),
        }

        output.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp_name = tempfile.mkstemp(dir=output.parent, suffix=".tmp")
        os.close(handle)
        try:
            with zipfile.ZipFile(tmp_name, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as target:
                for info in source.infolist():
                    data = replacements.get(info.filename)
                    target.writestr(info, source.read(info.filename) if data is None else data)
            os.replace(tmp_name, output)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    seconds = time.perf_counter() - started
    LOGGER.info("table injected", extra={"output": output.name, "rows": frame.height, "seconds": round(seconds, 3)})
    return InjectionResult(output, frame.height, len(names), seconds)


def excel_serial(value: date) -> int:
    """Convert a date to an Excel serial number (1900 date system)."""
    return (value - date(1899, 12, 30)).days
