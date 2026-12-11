from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from openpyxl import load_workbook

from fulfillment_lakehouse.ingestion.ooxml_sanitizer import (
    SanitizerError,
    inspect_styles,
    repair_styles_xml,
    sanitize_xlsx,
)

MALFORMED = "orders_export_legacy_malformed.xlsx"


def _read_all(data: bytes) -> int:
    workbook = load_workbook(io.BytesIO(data))
    return sum(1 for _ in workbook.active.iter_rows(values_only=True))


def test_malformed_fixture_breaks_strict_reader(dataset_dir: Path) -> None:
    payload = (dataset_dir / "raw" / MALFORMED).read_bytes()
    with pytest.raises(Exception):  # noqa: B017 - any strict-reader failure proves the point
        _read_all(payload)


def test_diagnostics_report_every_inconsistency(dataset_dir: Path) -> None:
    with zipfile.ZipFile(dataset_dir / "raw" / MALFORMED) as archive:
        diagnostics = inspect_styles(archive)
    assert diagnostics.needs_repair
    assert diagnostics.declared_count == 1
    assert diagnostics.actual_count > 1
    assert diagnostics.max_referenced_index == 63
    assert len(diagnostics.issues) == 2


def test_sanitize_repairs_in_memory_and_keeps_data(dataset_dir: Path) -> None:
    path = dataset_dir / "raw" / MALFORMED
    before = path.read_bytes()
    result = sanitize_xlsx(path)
    assert result.repaired
    assert path.read_bytes() == before, "the file on disk must never be modified"
    assert _read_all(result.data) > 10
    with zipfile.ZipFile(io.BytesIO(result.data)) as archive:
        assert not inspect_styles(archive).needs_repair


def test_clean_workbook_is_returned_untouched(dataset_dir: Path) -> None:
    path = dataset_dir / "raw" / "orders_export_1.xlsx"
    result = sanitize_xlsx(path)
    assert not result.repaired
    assert result.data == path.read_bytes()


def test_non_zip_input_raises() -> None:
    with pytest.raises(SanitizerError):
        sanitize_xlsx(b"this is not an archive")


def test_repair_rewrites_count_and_pads_entries() -> None:
    xml = (
        b'<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<cellXfs count="9"><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>'
    )
    fixed = repair_styles_xml(xml, max_referenced_index=4).decode()
    assert 'count="5"' in fixed
    assert fixed.count("<xf ") == 5
    assert 'numFmtId="14"' in fixed, "original entries must be preserved"


def test_repair_handles_self_closing_and_missing_tables() -> None:
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    empty = repair_styles_xml(f'<styleSheet {ns}><cellXfs count="0"/></styleSheet>'.encode(), 2).decode()
    assert 'count="3"' in empty
    missing = repair_styles_xml(f"<styleSheet {ns}><cellStyles/></styleSheet>".encode(), 0).decode()
    assert missing.index("<cellXfs") < missing.index("<cellStyles")


def test_unparseable_styles_are_replaced_by_minimal_stylesheet() -> None:
    fixed = repair_styles_xml(b"<styleSheet><broken", max_referenced_index=2).decode()
    assert fixed.count("<xf numFmtId") >= 3
    assert '<cellXfs count="3">' in fixed
