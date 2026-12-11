"""Dual-engine dashboard renderer: headless Chromium with a pure Pillow fallback."""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from fulfillment_lakehouse.logging_config import get_logger
from fulfillment_lakehouse.output.summary_cubes import SummaryCubes, TabularCube
from fulfillment_lakehouse.output.workbook_writer import KPI_LABELS

LOGGER = get_logger("output.renderer")

PAGE_WIDTH = 1400
_BROWSER_NAMES = (
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "chrome",
    "msedge",
    "microsoft-edge",
)
_WINDOWS_BROWSERS = (
    ("PROGRAMFILES", "Google/Chrome/Application/chrome.exe"),
    ("PROGRAMFILES(X86)", "Google/Chrome/Application/chrome.exe"),
    ("PROGRAMFILES", "Microsoft/Edge/Application/msedge.exe"),
    ("PROGRAMFILES(X86)", "Microsoft/Edge/Application/msedge.exe"),
)
_REGULAR_FONTS = ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Helvetica.ttc")
_BOLD_FONTS = ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
_NAVY = (31, 58, 95)
_INK = (33, 43, 54)
_MUTED = (90, 102, 117)
_ZEBRA = (238, 242, 247)
_TOTAL = (213, 222, 234)
_WHITE = (255, 255, 255)


@dataclass(frozen=True, slots=True)
class RenderResult:
    """Outcome of :func:`render_dashboard`.

    Attributes:
        path: Written PNG file.
        engine: Engine that produced the image (``chromium`` or ``pillow``).
        fallback_reason: Why Chromium was not used, when it was requested/available.
    """

    path: Path
    engine: str
    fallback_reason: str | None = None


# --------------------------------------------------------------------------- #
# Shared formatting
# --------------------------------------------------------------------------- #


def format_value(header: str, value: object) -> str:
    """Format a table cell for display."""
    if isinstance(value, bool) or value is None:
        return "" if value is None else str(value)
    if "rate" in header.lower() and isinstance(value, float):
        return f"{value:.1%}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def format_kpi(key: str, value: float | int) -> str:
    """Format a KPI value for a dashboard card."""
    if key == "breach_rate":
        return f"{value:.1%}"
    if key == "total_value":
        return f"{value:,.0f}"
    if isinstance(value, float):
        return f"{value:,.1f}"
    return f"{value:,}"


def dashboard_tables(cubes: SummaryCubes) -> list[TabularCube]:
    """Select the tables shown on the dashboard (all but the long drill-down)."""
    return [t for t in cubes.tables if "drill-down" not in t.title.lower()]


# --------------------------------------------------------------------------- #
# Chromium engine
# --------------------------------------------------------------------------- #


def build_dashboard_html(cubes: SummaryCubes, as_of_label: str = "") -> str:
    """Render the dashboard as a standalone HTML document."""
    cards = "".join(
        f'<div class="card"><div class="label">{html.escape(KPI_LABELS[k])}</div>'
        f'<div class="value">{html.escape(format_kpi(k, v))}</div></div>'
        for k, v in cubes.kpis.items()
        if k in KPI_LABELS
    )
    sections = []
    for table in dashboard_tables(cubes):
        emphasized = table.emphasized_rows()
        head = "".join(f"<th>{html.escape(h)}</th>" for h in table.headers())
        body = []
        headers = table.headers()
        for index, row in enumerate(table.rows()):
            cls = ' class="total"' if index in emphasized else ""
            cells = "".join(f"<td>{html.escape(format_value(headers[i], v))}</td>" for i, v in enumerate(row))
            body.append(f"<tr{cls}>{cells}</tr>")
        sections.append(
            f"<h2>{html.escape(table.title)}</h2><table><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>"
        )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Fulfillment backlog</title>
<style>
body {{ font-family: Arial, Helvetica, sans-serif; margin: 0; background: #fff; color: #212b36; }}
header {{ background: #1f3a5f; color: #fff; padding: 22px 32px; }}
header h1 {{ margin: 0; font-size: 28px; }} header p {{ margin: 6px 0 0; opacity: .8; }}
main {{ padding: 24px 32px; }}
.cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 8px; }}
.card {{ border: 1px solid #b8c2cf; border-radius: 8px; padding: 14px 18px; }}
.label {{ color: #5a6675; font-size: 13px; }} .value {{ font-size: 30px; font-weight: bold; color: #1f3a5f; }}
h2 {{ font-size: 18px; margin: 26px 0 8px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
th {{ background: #1f3a5f; color: #fff; padding: 7px 10px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
td {{ padding: 6px 10px; text-align: right; border-bottom: 1px solid #dde3ea; }}
tbody tr:nth-child(even) {{ background: #eef2f7; }} tr.total td {{ background: #d5deea; font-weight: bold; }}
</style></head><body>
<header><h1>Fulfillment backlog dashboard</h1><p>{html.escape(as_of_label)}</p></header>
<main><div class="cards">{cards}</div>{"".join(sections)}</main></body></html>"""


def find_browser(explicit: Path | None = None) -> Path | None:
    """Locate a Chromium-compatible browser.

    Args:
        explicit: Configured path, tried first.

    Returns:
        Executable path or ``None`` when nothing usable is installed.
    """
    if explicit is not None:
        return explicit if explicit.exists() else None
    for name in _BROWSER_NAMES:
        found = shutil.which(name)
        if found:
            return Path(found)
    for variable, relative in _WINDOWS_BROWSERS:
        base = os.environ.get(variable)
        if base and (Path(base) / relative).exists():
            return Path(base) / relative
    return None


class ChromiumUnavailableError(RuntimeError):
    """Raised when the browser engine cannot produce an image."""


def _render_with_chromium(html_text: str, output: Path, browser: Path, timeout: float, height: int) -> None:
    with tempfile.TemporaryDirectory(prefix="flh-render-") as work:
        page = Path(work) / "dashboard.html"
        page.write_text(html_text, encoding="utf-8")
        shot = Path(work) / "shot.png"
        command = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={Path(work) / 'profile'}",
            f"--window-size={PAGE_WIDTH},{height}",
            f"--screenshot={shot}",
            page.as_uri(),
        ]
        try:
            completed = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
        except (subprocess.TimeoutExpired, OSError) as exc:
            raise ChromiumUnavailableError(f"browser failed: {type(exc).__name__}") from exc
        if completed.returncode != 0 or not shot.exists() or shot.stat().st_size == 0:
            raise ChromiumUnavailableError(f"browser exited with code {completed.returncode}")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shot, output)


# --------------------------------------------------------------------------- #
# Pillow engine
# --------------------------------------------------------------------------- #


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow without sized default font
        return ImageFont.load_default()


def render_with_pillow(cubes: SummaryCubes, output: Path, as_of_label: str = "") -> Path:
    """Draw the dashboard natively with Pillow (no browser needed).

    Args:
        cubes: Summary cubes to display.
        output: Destination PNG path.
        as_of_label: Subtitle text.

    Returns:
        ``output``.
    """
    regular, bold = _load_font(_REGULAR_FONTS, 15), _load_font(_BOLD_FONTS, 15)
    title_font, big_font = _load_font(_BOLD_FONTS, 30), _load_font(_BOLD_FONTS, 30)
    section_font, small_font = _load_font(_BOLD_FONTS, 20), _load_font(_REGULAR_FONTS, 13)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    margin, row_h, pad = 32, 30, 12

    kpi_items = [(KPI_LABELS[k], format_kpi(k, v)) for k, v in cubes.kpis.items() if k in KPI_LABELS]
    card_w = (PAGE_WIDTH - 2 * margin - 3 * 16) // 4
    card_rows = (len(kpi_items) + 3) // 4
    tables = dashboard_tables(cubes)

    layouts = []
    height = 96 + margin + card_rows * 96 + 10
    for table in tables:
        headers = table.headers()
        body = [[format_value(headers[i], v) for i, v in enumerate(r)] for r in table.rows()]
        widths = [
            int(max(probe.textlength(str(cell), font=bold) for cell in column)) + 2 * pad
            for column in zip(headers, *body, strict=True)
        ]
        scale = max(1.0, sum(widths) / (PAGE_WIDTH - 2 * margin))
        widths = [int(w / scale) if scale > 1 else w for w in widths]
        stretch = (PAGE_WIDTH - 2 * margin) - sum(widths)
        widths[0] += max(stretch, 0)
        layouts.append((table, headers, body, widths, height))
        height += 40 + row_h * (len(body) + 1) + 24
    height += margin

    image = Image.new("RGB", (PAGE_WIDTH, height), _WHITE)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, PAGE_WIDTH, 96], fill=_NAVY)
    draw.text((margin, 18), "Fulfillment backlog dashboard", font=title_font, fill=_WHITE)
    draw.text((margin, 62), as_of_label, font=regular, fill=(200, 212, 228))

    for index, (label, value) in enumerate(kpi_items):
        x = margin + (index % 4) * (card_w + 16)
        y = 96 + margin + (index // 4) * 96
        draw.rounded_rectangle([x, y, x + card_w, y + 80], radius=8, outline=(184, 194, 207), width=1)
        draw.text((x + 16, y + 10), label, font=small_font, fill=_MUTED)
        draw.text((x + 16, y + 34), value, font=big_font, fill=_NAVY)

    for table, headers, body, widths, top in layouts:
        draw.text((margin, top), table.title, font=section_font, fill=_INK)
        y = top + 36
        x = margin
        for h_index, (header, width) in enumerate(zip(headers, widths, strict=True)):
            draw.rectangle([x, y, x + width, y + row_h], fill=_NAVY)
            _text_in_cell(draw, header, bold, x, y, width, row_h, pad, _WHITE, h_index == 0)
            x += width
        emphasized = table.emphasized_rows()
        for r_index, row in enumerate(body):
            y += row_h
            fill = _TOTAL if r_index in emphasized else (_ZEBRA if r_index % 2 else _WHITE)
            draw.rectangle([margin, y, PAGE_WIDTH - margin, y + row_h], fill=fill)
            draw.line([margin, y + row_h, PAGE_WIDTH - margin, y + row_h], fill=(221, 227, 234))
            x = margin
            for c_index, (cell, width) in enumerate(zip(row, widths, strict=True)):
                font = bold if r_index in emphasized else regular
                _text_in_cell(draw, cell, font, x, y, width, row_h, pad, _INK, c_index == 0)
                x += width

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PNG", optimize=True)
    return output


def _text_in_cell(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    x: int,
    y: int,
    width: int,
    height: int,
    pad: int,
    fill: tuple[int, int, int],
    align_left: bool,
) -> None:
    length = draw.textlength(text, font=font)
    left = x + pad if align_left else x + width - pad - length
    draw.text((left, y + (height - 15) // 2 - 1), text, font=font, fill=fill)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def render_dashboard(
    cubes: SummaryCubes,
    output: Path,
    engine: str = "auto",
    browser_path: Path | None = None,
    timeout_seconds: float = 30.0,
    as_of_label: str = "",
) -> RenderResult:
    """Render the dashboard PNG using the requested engine with automatic fallback.

    Args:
        cubes: Summary cubes to display.
        output: Destination PNG path.
        engine: ``"auto"`` (browser if available), ``"chromium"`` (browser, falling
            back to Pillow on any failure) or ``"pillow"`` (native only).
        browser_path: Explicit browser executable.
        timeout_seconds: Hard limit for the browser process.
        as_of_label: Subtitle text.

    Returns:
        The engine actually used and, if applicable, why the browser was skipped.

    Raises:
        ValueError: If ``engine`` is unknown.
    """
    if engine not in {"auto", "chromium", "pillow"}:
        raise ValueError(f"unknown render engine: {engine!r}")

    reason: str | None = None
    if engine != "pillow":
        browser = find_browser(browser_path)
        if browser is None:
            reason = "no Chromium-compatible browser found"
        else:
            rows = sum(len(t.rows()) + 3 for t in dashboard_tables(cubes))
            height = 260 + rows * 34
            try:
                _render_with_chromium(
                    build_dashboard_html(cubes, as_of_label), output, browser, timeout_seconds, height
                )
                return RenderResult(output, "chromium")
            except ChromiumUnavailableError as exc:
                reason = str(exc)
    if reason:
        LOGGER.warning("falling back to Pillow renderer", extra={"reason": reason})
    render_with_pillow(cubes, output, as_of_label)
    return RenderResult(output, "pillow", reason)
