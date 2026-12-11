"""Reproducible end-to-end benchmark.

Compares three ways of turning the same synthetic exports into a spreadsheet
deliverable:

* ``parquet-only``          ``run --mode fast``: ingest, sync, enrich, partition, cubes, parity
* ``full-ooxml-injection``  ``run --mode full``: the above + injected workbooks + PNG dashboard
* ``naive-openpyxl``        baseline: read every export with OpenPyXL, concatenate rows in
                            Python, write one workbook cell by cell (no enrichment at all, so
                            it *under*-states the work the other two scenarios do)

Usage::

    python scripts/benchmark_pipeline.py --rows 50000 --repeat 3
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import platform
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
from openpyxl import Workbook, load_workbook

from fulfillment_lakehouse import __version__
from fulfillment_lakehouse.config import Settings
from fulfillment_lakehouse.ingestion.ooxml_sanitizer import sanitize_xlsx
from fulfillment_lakehouse.ingestion.raw_consolidator import discover_exports
from fulfillment_lakehouse.pipeline import run_pipeline
from generate_mock_data import generate_dataset

_HEADER_FIRST_CELLS = ("order_id", "Order No", "Order ID")


def _timed(func: Callable[[], Any]) -> tuple[float, Any]:
    started = time.perf_counter()
    result = func()
    return time.perf_counter() - started, result


def run_naive(raw_dir: Path, output: Path) -> int:
    """Baseline: OpenPyXL in, OpenPyXL out, pure-Python row handling."""
    rows: list[tuple] = []
    for path in discover_exports(raw_dir):
        workbook = load_workbook(io.BytesIO(sanitize_xlsx(path).data), read_only=True, data_only=True)
        started = False
        for row in workbook.active.iter_rows(values_only=True):
            if not started:
                started = bool(row) and row[0] in _HEADER_FIRST_CELLS
                continue
            if row and row[0] is not None:
                rows.append(row)
        workbook.close()
    out = Workbook()
    sheet = out.active
    for row in rows:
        sheet.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.save(output)
    return len(rows)


def scenario_pipeline(base: Settings, mode: str, work: Path, tag: str) -> tuple[float, dict[str, float]]:
    """Run one pipeline scenario on a fresh lakehouse and return (seconds, stage timings)."""
    settings = dataclasses.replace(
        base,
        lakehouse_dir=work / f"lakehouse_{tag}",
        output_dir=work / f"output_{tag}",
        render_engine="pillow",
    )
    seconds, result = _timed(lambda: run_pipeline(settings, mode))
    assert result.parity is not None and result.parity.passed, "parity backtest failed"
    shutil.rmtree(settings.lakehouse_dir, ignore_errors=True)
    shutil.rmtree(settings.output_dir, ignore_errors=True)
    return seconds, result.timings


def main() -> int:
    """Run the benchmark and print a Markdown table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=Path, default=None, help="optional path for raw results")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="flh-bench-") as tmp:
        work = Path(tmp)
        gen_seconds, _ = _timed(lambda: generate_dataset(work / "data", args.rows, args.seed))
        base = Settings(data_dir=work / "data")
        names = ("parquet-only", "full-ooxml-injection", "naive-openpyxl")
        results: dict[str, list[float]] = {name: [] for name in names}
        stages: list[dict[str, float]] = []

        for i in range(args.repeat):
            seconds, _ = scenario_pipeline(base, "fast", work, f"fast{i}")
            results["parquet-only"].append(seconds)
            seconds, timings = scenario_pipeline(base, "full", work, f"full{i}")
            results["full-ooxml-injection"].append(seconds)
            stages.append(timings)
            seconds, _ = _timed(lambda i=i: run_naive(base.raw_dir, work / f"naive{i}" / "out.xlsx"))
            results["naive-openpyxl"].append(seconds)

    medians = {name: statistics.median(values) for name, values in results.items()}
    naive = medians["naive-openpyxl"]
    print(
        f"\nRows per run: {args.rows:,} raw (+ history snapshot) | repeats: {args.repeat} | "
        f"data generation: {gen_seconds:.1f}s (not counted)"
    )
    print(
        f"Python {platform.python_version()} | polars {pl.__version__} | "
        f"engine {__version__} | {platform.system()} {platform.machine()}\n"
    )
    print("| Scenario | Median (s) | Min (s) | Speed-up vs naive |")
    print("|---|---:|---:|---:|")
    for name in names:
        print(f"| {name} | {medians[name]:.2f} | {min(results[name]):.2f} | {naive / medians[name]:.1f}x |")

    full_stage = {stage: statistics.median(run[stage] for run in stages) for stage in stages[0]}
    print("\nStage medians, full-ooxml-injection (s): " + ", ".join(f"{k}={v:.2f}" for k, v in full_stage.items()))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "rows": args.rows,
                    "repeat": args.repeat,
                    "medians": medians,
                    "runs": results,
                    "full_stage_medians": full_stage,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
