"""Command-line interface: ``run``, ``report``, ``backtest`` and ``benchmark``."""

from __future__ import annotations

import argparse
import dataclasses
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from fulfillment_lakehouse import __version__
from fulfillment_lakehouse.config import Settings
from fulfillment_lakehouse.logging_config import configure_logging
from fulfillment_lakehouse.pipeline import (
    MODES,
    PipelineResult,
    backtest_stored_gold,
    rebuild_reports,
    run_pipeline,
)


def _common_options() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--data-dir", type=Path, help="input data folder (FLH_DATA_DIR)")
    parent.add_argument("--lakehouse-dir", type=Path, help="Parquet layers folder (FLH_LAKEHOUSE_DIR)")
    parent.add_argument("--output-dir", type=Path, help="deliverables folder (FLH_OUTPUT_DIR)")
    parent.add_argument("--as-of", type=datetime.fromisoformat, help="fixed evaluation timestamp (ISO 8601)")
    parent.add_argument("--render-engine", choices=("auto", "chromium", "pillow"))
    parent.add_argument("--log-level", help="DEBUG, INFO, WARNING or ERROR")
    return parent


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    common = _common_options()
    parser = argparse.ArgumentParser(
        prog="fulfillment-lakehouse",
        description="Spreadsheet exports to Parquet lakehouse, OpenXML workbooks and dashboards.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", parents=[common], help="execute the full DAG")
    run.add_argument("--mode", choices=MODES, default="full", help="full = workbooks + PNG; fast = Parquet only")
    run.add_argument("--update-golden", action="store_true", help="store the resulting KPIs as golden values")

    commands.add_parser("report", parents=[common], help="rebuild workbook and dashboard from gold")

    backtest = commands.add_parser("backtest", parents=[common], help="verify numeric parity")
    backtest.add_argument("--update-golden", action="store_true")

    bench = commands.add_parser("benchmark", help="run scripts/benchmark_pipeline.py")
    bench.add_argument("--rows", type=int, default=50_000)
    bench.add_argument("--repeat", type=int, default=3)
    return parser


def _settings_from(args: argparse.Namespace) -> Settings:
    base = Settings.from_env()
    overrides: dict[str, Any] = {
        "data_dir": getattr(args, "data_dir", None),
        "lakehouse_dir": getattr(args, "lakehouse_dir", None),
        "output_dir": getattr(args, "output_dir", None),
        "as_of": getattr(args, "as_of", None),
        "render_engine": getattr(args, "render_engine", None),
        "log_level": (getattr(args, "log_level", None) or "").upper() or None,
    }
    return dataclasses.replace(base, **{k: v for k, v in overrides.items() if v is not None})


def _print_run(result: PipelineResult) -> None:
    print(f"mode={result.mode} as_of={result.as_of:%Y-%m-%d %H:%M}")
    print(f"ingestion: {result.ingestion}")
    print(
        f"silver sync: inserted={result.sync['inserted']} updated={result.sync['updated']} "
        f"rows={result.sync['silver_rows']}"
    )
    print("kpis:")
    for key, value in result.kpis.items():
        print(f"  {key:<18} {value:,}")
    print("timings (s):")
    for stage, seconds in result.timings.items():
        print(f"  {stage:<18} {seconds:8.3f}")
    if result.render:
        print(
            f"dashboard engine: {result.render['engine']}"
            + (f" (fallback: {result.render['fallback_reason']})" if result.render["fallback_reason"] else "")
        )
    if result.parity is not None:
        status = "PASSED" if result.parity.passed else "FAILED"
        print(f"parity backtest: {status} ({len(result.parity.checks)} checks, {len(result.parity.failures)} failed)")


def main(argv: Sequence[str] | None = None) -> int:
    """Program entry point.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (``1`` when a parity check fails).
    """
    args = build_parser().parse_args(argv)
    if args.command == "benchmark":
        script = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_pipeline.py"
        if not script.exists():
            print(f"benchmark script not found: {script}", file=sys.stderr)
            return 2
        return subprocess.call([sys.executable, str(script), "--rows", str(args.rows), "--repeat", str(args.repeat)])

    settings = _settings_from(args)
    configure_logging(settings.log_level, settings.log_format)
    try:
        if args.command == "run":
            result = run_pipeline(settings, args.mode, args.update_golden)
            _print_run(result)
            return 0 if result.parity is None or result.parity.passed else 1
        if args.command == "report":
            for name, value in rebuild_reports(settings).items():
                print(f"{name}: {value}")
            return 0
        report = backtest_stored_gold(settings, args.update_golden)
        print(
            f"parity backtest: {'PASSED' if report.passed else 'FAILED'} "
            f"({len(report.checks)} checks, {len(report.failures)} failed)"
        )
        for failure in report.failures:
            print(f"  FAIL {failure.name}: expected={failure.expected} actual={failure.actual}")
        return 0 if report.passed else 1
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
