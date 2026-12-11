from __future__ import annotations

import io
import re
import zipfile
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
from openpyxl import load_workbook

from fulfillment_lakehouse.output.ooxml_injector import InjectionError, inject_table
from generate_mock_data import write_template


@pytest.fixture()
def template(tmp_path: Path) -> Path:
    path = tmp_path / "template.xlsx"
    write_template(path)
    return path


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "order_id": ["A-1", "A-2", "A-3"],
            "region": ["NORTH", None, "R&D <x>"],
            "created_at": [datetime(2026, 1, 1, 12, 0), datetime(2026, 1, 2, 6, 30), None],
            "promised_date": [date(2026, 1, 5), None, date(2026, 2, 1)],
            "quantity": [1, 2, 3],
            "order_value": [10.5, 20.25, 0.1],
            "carrier_ref": ["ok", "bell\x07char", "  padded  "],
        }
    )


def _parts(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_injected_values_round_trip_through_openpyxl(template: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.xlsx"
    result = inject_table(template, out, _frame())
    assert result.rows == 3
    sheet = load_workbook(out)["Data"]
    rows = list(sheet.iter_rows(min_row=2, max_row=4, values_only=True))
    header = [c.value for c in sheet[1]]
    col = {name: i for i, name in enumerate(header)}
    assert rows[0][col["order_id"]] == "A-1"
    assert rows[2][col["region"]] == "R&D <x>"
    assert rows[1][col["region"]] is None
    assert rows[0][col["created_at"]] == datetime(2026, 1, 1, 12, 0)
    assert rows[1][col["created_at"]] == datetime(2026, 1, 2, 6, 30)
    assert rows[0][col["promised_date"]] == datetime(2026, 1, 5)
    assert rows[0][col["quantity"]] == 1
    assert rows[1][col["order_value"]] == pytest.approx(20.25)
    assert rows[1][col["carrier_ref"]] == "bellchar", "control characters are stripped"
    assert rows[2][col["carrier_ref"]] == "  padded  ", "whitespace is preserved"
    assert sheet.max_row == 4, "sample rows of the template are replaced"


def test_table_reference_dimension_and_styles_follow_the_data(template: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.xlsx"
    inject_table(template, out, _frame())
    sheet = load_workbook(out)["Data"]
    table = sheet.tables["tblBacklog"]
    assert table.ref.endswith("4") and table.ref.startswith("A1:")
    created_col = [c.value for c in sheet[1]].index("created_at") + 1
    assert sheet.cell(row=2, column=created_col).number_format == "yyyy-mm-dd hh:mm"
    assert sheet.cell(row=2, column=[c.value for c in sheet[1]].index("order_value") + 1).number_format == "#,##0.00"


def test_untouched_parts_are_copied_byte_for_byte(template: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.xlsx"
    inject_table(template, out, _frame())
    before, after = _parts(template), _parts(out)
    assert before.keys() == after.keys()
    changed = {name for name in before if before[name] != after[name]}
    assert changed <= {"xl/worksheets/sheet1.xml", "xl/tables/table1.xml", "xl/workbook.xml"}
    assert {"xl/worksheets/sheet1.xml", "xl/tables/table1.xml"} <= changed
    assert after["xl/styles.xml"] == before["xl/styles.xml"]
    assert after["xl/worksheets/sheet2.xml"] == before["xl/worksheets/sheet2.xml"], "formula sheet kept"


def test_recalculation_is_forced_on_open(template: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.xlsx"
    inject_table(template, out, _frame())
    workbook_xml = _parts(out)["xl/workbook.xml"].decode()
    assert re.search(r'<calcPr[^>]*fullCalcOnLoad="1"', workbook_xml)


def test_all_xml_parts_stay_well_formed(template: Path, tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    out = tmp_path / "out.xlsx"
    inject_table(template, out, _frame())
    for name, data in _parts(out).items():
        if name.endswith((".xml", ".rels")):
            ET.fromstring(data)


def test_empty_frame_keeps_a_valid_table(template: Path, tmp_path: Path) -> None:
    out = tmp_path / "empty.xlsx"
    result = inject_table(template, out, _frame().clear())
    assert result.rows == 0
    assert load_workbook(out)["Data"].max_row >= 1


def test_large_frame_uses_all_rows(template: Path, tmp_path: Path) -> None:
    n = 5_000
    frame = pl.DataFrame({"order_id": [f"O{i}" for i in range(n)], "quantity": list(range(n))})
    out = tmp_path / "big.xlsx"
    inject_table(template, out, frame)
    sheet = load_workbook(out, read_only=True)["Data"]
    assert sum(1 for _ in sheet.iter_rows(min_row=2, values_only=True)) == n


def test_missing_sheet_or_table_raises(template: Path, tmp_path: Path) -> None:
    with pytest.raises(InjectionError, match="sheet"):
        inject_table(template, tmp_path / "a.xlsx", _frame(), sheet_name="Nope")
    with pytest.raises(InjectionError, match="table"):
        inject_table(template, tmp_path / "b.xlsx", _frame(), table_name="tblMissing")


def test_output_is_written_atomically(template: Path, tmp_path: Path) -> None:
    out = tmp_path / "nested" / "out.xlsx"
    inject_table(template, out, _frame())
    assert out.exists()
    assert not list(out.parent.glob("*.tmp"))
    with zipfile.ZipFile(io.BytesIO(out.read_bytes())) as archive:
        assert archive.testzip() is None
