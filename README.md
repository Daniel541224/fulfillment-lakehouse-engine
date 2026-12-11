# Fulfillment Lakehouse Engine

Columnar Bronze/Silver/Gold fulfillment analytics pipeline built with **Polars**, **FastExcel**, **Parquet**, and **direct OpenXML ZIP injection**—replacing fragile spreadsheet/VBA workflows and Excel COM automation with reproducible, cross-platform Python.

---

## 1. Executive Overview

Operations teams often inherit multi-megabyte `.xlsx` exports from legacy systems with inconsistent headers, mixed date serials, malformed `styles.xml` tables, and slow manual workbook refreshes.

**Fulfillment Lakehouse Engine** eliminates those bottlenecks:

- **In-memory OOXML Sanitization:** Repairs inconsistent `cellXfs` counts and dangling style references directly inside the ZIP byte stream (`ooxml_sanitizer.py`) without modifying source files on disk.
- **Rust-Accelerated Ingestion & Normalization:** Reads raw `.xlsx` exports via `fastexcel`, auto-detects header rows across varying layouts, and normalizes schemas into typed Polars DataFrames (`raw_consolidator.py`).
- **Incremental Watermark Lakehouse:** Maintains a deduplicated Silver layer in Zstd-compressed Parquet (`reference_hub.py`) using atomic writes and a configurable lookback window (`FLH_LOOKBACK_DAYS`).
- **Vectorized Enrichment & Multi-Rule Partitioning:** Computes SLA remaining hours, aging buckets, promise horizons, and regex-extracted note attributes with zero row-wise Python loops (`enrichment_engine.py`, `partitioner.py`), splitting the Gold backlog into actionable domain satellites.
- **Zero-COM Surgical OpenXML Injection:** Writes thousands of rows directly into styled `.xlsx` template tables (`ooxml_injector.py`), preserving formulas, formatting, and untouched XML parts byte-for-byte without requiring Excel or Windows COM.
- **Dual-Engine Visual Dashboards & Parity Backtesting:** Renders summary cubes into styled executive workbooks (`workbook_writer.py`) and PNG dashboards (`visual_renderer.py` using isolated headless Chromium with transparent fallback to native Pillow), then verifies 100% numeric parity (`parity_backtester.py`).

---

## 2. Architecture

```mermaid
flowchart LR
    A["Raw XLSX Exports"] --> B["OOXML Sanitizer<br/>In-Memory styles.xml Repair"]
    B --> C["Polars / FastExcel<br/>Bronze Consolidation"]
    C --> D[("Parquet Lakehouse<br/>Silver Watermark Sync")]
    D --> E["Vectorized Enrichment<br/>& Rule Partitioner"]
    E --> F[("Gold Backlog<br/>& Satellites")]
    F --> G["Summary Cubes<br/>Simple / CrossTab / Hierarchy / Forecast"]
    F --> H["Zero-COM OpenXML<br/>Table Injector"]
    G --> I["Executive Workbook<br/>OpenPyXL"]
    G --> J["Dual-Engine PNG Renderer<br/>Chromium → Pillow Fallback"]
    H --> K["Parity Backtester<br/>Pure-Python & Golden Checks"]
    I --> K
    G --> K
```

---

## 3. Tech Stack

- **Language & Runtime:** Python 3.11+ (PEP 604 union types, `dataclasses`, `src/` layout)
- **Columnar Engine & Storage:** Polars, FastExcel (Rust `calamine` bindings), PyArrow / Parquet (Zstd)
- **Spreadsheet & Graphics:** OpenPyXL, `xml.etree.ElementTree` + `zipfile`, Pillow (PIL), Headless Chromium (optional)
- **Quality & Tooling:** Pytest, Ruff, Mypy

---

## 4. Synthetic Performance Benchmarks

Measured locally via `scripts/benchmark_pipeline.py --rows 50000 --repeat 3` (50,000 raw order rows across 4 exports including 1 malformed `.xlsx` fixture + historical Parquet snapshot; Python 3.12.6, Polars 2.2.0, Windows AMD64):

| Scenario | Median (s) | Min (s) | Speed-up vs naive |
|---|---:|---:|---:|
| `parquet-only` (`--mode fast`) | 1.38 | 1.36 | 10.6x |
| `full-ooxml-injection` (`--mode full`) | 13.98 | 13.97 | 1.1x |
| `naive-openpyxl` (baseline, no enrichment) | 14.70 | 14.34 | 1.0x |

Stage medians for `full-ooxml-injection`:
- `ingest`: 1.16 s | `sync`: 0.07 s | `enrich`: 0.01 s | `partition`: 0.03 s | `cubes`: 0.01 s
- `inject_workbooks` (main + 8 satellites + executive summary): 2.23 s | `render_dashboard`: 0.21 s
- `parity_backtest` (full OpenPyXL read-back verification across all generated workbooks): 10.28 s

> **Note:** Core lakehouse processing (`ingest` through `cubes`) finishes in **~1.28 s**, and full artifact generation (`ingest` through `render_dashboard`) finishes in **~3.72 s**; the remaining time in `--mode full` is spent re-reading every generated workbook in OpenPyXL to guarantee zero numeric drift.

---

## 5. One-Command Quickstart

Run completely offline with synthetic data (no external databases, credentials, or Excel installation required):

```bash
# 1. Create virtual environment and install package + dev tools
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Generate synthetic exports (including an intentionally malformed .xlsx), dimensions, and template
python scripts/generate_mock_data.py --out data --rows 20000

# 3. Execute the full Lakehouse DAG (Bronze -> Silver -> Gold -> OpenXML Workbooks -> PNG -> Parity Backtest)
python -m fulfillment_lakehouse run --mode full

# 4. Run the test suite
pytest
```

### Additional CLI Commands

```bash
# Fast BI mode (Parquet layers + summary cubes + parity check, skips workbook injection)
python -m fulfillment_lakehouse run --mode fast

# Rebuild executive workbook and PNG dashboard from stored Gold Parquet
python -m fulfillment_lakehouse report

# Run parity backtester against stored Gold outputs (and optionally update golden KPIs)
python -m fulfillment_lakehouse backtest --update-golden

# Reproduce synthetic benchmarks
python scripts/benchmark_pipeline.py --rows 50000 --repeat 3
```
