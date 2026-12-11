"""In-memory repair of ``xl/styles.xml`` for malformed XLSX exports.

Some legacy exporters write a ``cellXfs`` table whose declared ``count`` does not
match the number of ``<xf>`` entries, or emit cells that point to a style index
that does not exist.  Strict readers (for example OpenPyXL) abort on such files.
This module inspects the archive, patches only the style table and returns the
repaired bytes without touching the file system.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from fulfillment_lakehouse.logging_config import get_logger

LOGGER = get_logger("ingestion.sanitizer")

STYLES_PART = "xl/styles.xml"
_SHEET_PART = re.compile(r"^xl/worksheets/[^/]+\.xml$")
_STYLE_REF = re.compile(rb"<(?:c|row)\b[^>]*?\ss=\"(\d+)\"")
_CELL_XFS = re.compile(r"<cellXfs\b([^>]*?)(/>|>(.*?)</cellXfs>)", re.DOTALL)
_XF_OPEN = re.compile(r"<xf\b")
_COUNT_ATTR = re.compile(r"\scount=\"[^\"]*\"")
_DEFAULT_XF = '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_INSERT_BEFORE = ("<cellStyles", "<dxfs", "<tableStyles", "<colors", "<extLst", "</styleSheet>")


class SanitizerError(RuntimeError):
    """Raised when the archive cannot be repaired (for example, not a ZIP file)."""


@dataclass(frozen=True, slots=True)
class StyleDiagnostics:
    """Findings of :func:`inspect_styles`.

    Attributes:
        declared_count: Value of the ``count`` attribute of ``cellXfs`` if present.
        actual_count: Number of ``<xf>`` entries physically present.
        max_referenced_index: Highest style index used by any cell or row (-1 if none).
        issues: Human-readable list of detected problems.
    """

    declared_count: int | None
    actual_count: int
    max_referenced_index: int
    issues: tuple[str, ...]

    @property
    def needs_repair(self) -> bool:
        """Whether the style table must be rewritten."""
        return bool(self.issues)


@dataclass(frozen=True, slots=True)
class SanitizeResult:
    """Outcome of :func:`sanitize_xlsx`.

    Attributes:
        data: Archive bytes, repaired when :attr:`repaired` is true.
        repaired: Whether the style table had to be rewritten.
        diagnostics: Findings computed before the repair.
    """

    data: bytes
    repaired: bool
    diagnostics: StyleDiagnostics


def _max_style_reference(archive: zipfile.ZipFile) -> int:
    highest = -1
    for name in archive.namelist():
        if _SHEET_PART.match(name):
            for match in _STYLE_REF.finditer(archive.read(name)):
                highest = max(highest, int(match.group(1)))
    return highest


def _style_table_stats(styles_xml: str) -> tuple[int | None, int, bool]:
    """Return ``(declared_count, actual_count, table_present)`` for ``cellXfs``."""
    match = _CELL_XFS.search(styles_xml)
    if match is None:
        return None, 0, False
    declared = re.search(r"\scount=\"(\d+)\"", match.group(1))
    inner = match.group(3) or ""
    return (int(declared.group(1)) if declared else None), len(_XF_OPEN.findall(inner)), True


def inspect_styles(archive: zipfile.ZipFile) -> StyleDiagnostics:
    """Inspect the style table of an opened workbook archive.

    Args:
        archive: Workbook opened for reading.

    Returns:
        Diagnostics describing every inconsistency found.
    """
    highest = _max_style_reference(archive)
    if STYLES_PART not in archive.namelist():
        missing_issues = ("styles part is missing",) if highest >= 0 else ()
        return StyleDiagnostics(None, 0, highest, missing_issues)

    raw = archive.read(STYLES_PART)
    issues: list[str] = []
    try:
        ET.fromstring(raw)
    except ET.ParseError as exc:
        issues.append(f"styles part is not well-formed XML ({exc})")
    text = raw.decode("utf-8", errors="replace")
    declared, actual, present = _style_table_stats(text)
    if not present:
        issues.append("cellXfs table is missing")
    else:
        if declared is not None and declared != actual:
            issues.append(f"cellXfs count={declared} but {actual} entries found")
        if declared is None:
            issues.append("cellXfs has no count attribute")
        if highest >= actual:
            issues.append(f"cells reference style {highest} but only {actual} exist")
    return StyleDiagnostics(declared, actual, highest, tuple(issues))


def _minimal_stylesheet(xf_count: int) -> bytes:
    xfs = _DEFAULT_XF * xf_count
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<styleSheet xmlns="{_NS}">'
        '<fonts count="1"><font><sz val="11"/><name val="Arial"/></font></fonts>'
        '<fills count="2"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        f'<cellXfs count="{xf_count}">{xfs}</cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    ).encode()


def repair_styles_xml(styles_xml: bytes, max_referenced_index: int = -1) -> bytes:
    """Return a consistent ``styles.xml``.

    The declared ``count`` is rewritten to the real number of entries and default
    entries are appended until every referenced index resolves.  Unparseable input
    is replaced by a minimal stylesheet.

    Args:
        styles_xml: Original part content.
        max_referenced_index: Highest style index referenced by worksheets.

    Returns:
        Repaired part content.
    """
    required = max(max_referenced_index + 1, 1)
    try:
        ET.fromstring(styles_xml)
    except ET.ParseError:
        return _minimal_stylesheet(required)

    text = styles_xml.decode("utf-8")
    match = _CELL_XFS.search(text)
    if match is None:
        block = f'<cellXfs count="{required}">{_DEFAULT_XF * required}</cellXfs>'
        position = min(
            (text.find(marker) for marker in _INSERT_BEFORE if text.find(marker) != -1),
            default=-1,
        )
        if position == -1:
            return _minimal_stylesheet(required)
        return (text[:position] + block + text[position:]).encode("utf-8")

    inner = match.group(3) or ""
    actual = len(_XF_OPEN.findall(inner))
    padding = _DEFAULT_XF * max(required - actual, 0)
    total = max(actual, required)
    attrs = _COUNT_ATTR.sub("", match.group(1))
    rebuilt = f'<cellXfs count="{total}"{attrs}>{inner}{padding}</cellXfs>'
    return (text[: match.start()] + rebuilt + text[match.end() :]).encode("utf-8")


def sanitize_xlsx(source: Path | str | bytes) -> SanitizeResult:
    """Repair a workbook entirely in memory.

    Args:
        source: Path to an ``.xlsx`` file or its raw bytes.

    Returns:
        The (possibly repaired) workbook bytes and the diagnostics.

    Raises:
        SanitizerError: If the input is not a readable ZIP archive.
    """
    payload = source if isinstance(source, bytes) else Path(source).read_bytes()
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            diagnostics = inspect_styles(archive)
            if not diagnostics.needs_repair:
                return SanitizeResult(payload, False, diagnostics)

            repaired_styles = repair_styles_xml(
                archive.read(STYLES_PART) if STYLES_PART in archive.namelist() else b"",
                diagnostics.max_referenced_index,
            )
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
                for info in archive.infolist():
                    if info.filename == STYLES_PART:
                        continue
                    target.writestr(info, archive.read(info.filename))
                target.writestr(STYLES_PART, repaired_styles)
    except zipfile.BadZipFile as exc:
        raise SanitizerError(f"not a valid ZIP/XLSX archive: {exc}") from exc

    LOGGER.info("styles repaired", extra={"issues": list(diagnostics.issues)})
    return SanitizeResult(buffer.getvalue(), True, diagnostics)
