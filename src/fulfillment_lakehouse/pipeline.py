"""DAG orchestration: ingest -> sync -> enrich -> partition -> deliver -> verify."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import polars as pl

from fulfillment_lakehouse.config import GOLD_COLUMNS, Settings
from fulfillment_lakehouse.ingestion.raw_consolidator import consolidate_exports, discover_exports
from fulfillment_lakehouse.logging_config import get_logger
from fulfillment_lakehouse.output.ooxml_injector import inject_table
from fulfillment_lakehouse.output.summary_cubes import SummaryCubes, build_cubes
from fulfillment_lakehouse.output.visual_renderer import RenderResult, render_dashboard
from fulfillment_lakehouse.output.workbook_writer import write_executive_workbook
from fulfillment_lakehouse.quality.parity_backtester import ParityReport, run_backtest, save_golden
from fulfillment_lakehouse.transform.enrichment_engine import enrich, resolve_as_of
from fulfillment_lakehouse.transform.partitioner import (
    PartitionResult,
    PartitionRule,
    partition,
    write_satellites,
)
from fulfillment_lakehouse.transform.reference_hub import (
    ReferenceHub,
    atomic_write_parquet,
    atomic_write_text,
)

LOGGER = get_logger("pipeline")
MODES = ("full", "fast")


@dataclass(slots=True)
class PipelineResult:
    """Everything a run produced, suitable for printing or JSON export."""

    mode: str
    as_of: datetime
    ingestion: dict[str, int]
    sync: dict[str, object]
    classification_counts: dict[str, int]
    kpis: dict[str, float | int]
    timings: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    render: dict[str, str | None] | None = None
    parity: ParityReport | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable summary."""
        return {
            "mode": self.mode,
            "as_of": self.as_of.isoformat(),
            "ingestion": self.ingestion,
            "sync": self.sync,
            "classification_counts": self.classification_counts,
            "kpis": self.kpis,
            "timings_seconds": {k: round(v, 3) for k, v in self.timings.items()},
            "artifacts": self.artifacts,
            "render": self.render,
            "parity": None
            if self.parity is None
            else {
                "passed": self.parity.passed,
                "checks": len(self.parity.checks),
                "failed": len(self.parity.failures),
            },
        }


@contextmanager
def _timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = time.perf_counter() - started
        LOGGER.info("stage finished", extra={"stage": stage, "seconds": round(timings[stage], 3)})


def _label(as_of: datetime) -> str:
    return f"As of {as_of:%Y-%m-%d %H:%M}"


def _write_gold(settings: Settings, result: PartitionResult) -> dict[str, Path]:
    atomic_write_parquet(result.classified, settings.gold_dir / "orders_gold.parquet")
    satellite_dir = settings.gold_dir / "satellites"
    if satellite_dir.exists():
        shutil.rmtree(satellite_dir)
    return write_satellites(result, satellite_dir)


def _deliver_workbooks(
    settings: Settings, result: PartitionResult, cubes: SummaryCubes, as_of: datetime
) -> tuple[dict[str, tuple[Path, pl.DataFrame]], Path, dict[str, str]]:
    out = settings.output_dir
    main_path = out / "orders_backlog.xlsx"
    inject_table(settings.template_path, main_path, result.classified)
    data_workbooks: dict[str, tuple[Path, pl.DataFrame]] = {"backlog": (main_path, result.classified)}
    artifacts = {"backlog_workbook": str(main_path)}
    for name, part in result.satellites.items():
        path = out / "satellites" / f"{name}.xlsx"
        inject_table(settings.template_path, path, part)
        data_workbooks[name] = (path, part)
    summary = write_executive_workbook(cubes, out / "executive_summary.xlsx", _label(as_of))
    artifacts["executive_summary"] = str(summary)
    artifacts["satellite_workbooks"] = str(out / "satellites")
    return data_workbooks, summary, artifacts


def run_pipeline(
    settings: Settings,
    mode: str = "full",
    update_golden: bool = False,
    rules: Sequence[PartitionRule] | None = None,
) -> PipelineResult:
    """Execute the whole DAG.

    Args:
        settings: Runtime settings.
        mode: ``"full"`` also produces workbooks and the dashboard; ``"fast"`` stops
            after the Parquet layers and verifies the cubes only.
        update_golden: Store the resulting KPIs as the new golden reference.
        rules: Optional custom partition rules.

    Returns:
        The populated :class:`PipelineResult`.

    Raises:
        ValueError: If ``mode`` is unknown.
        FileNotFoundError: If no raw exports exist.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    timings: dict[str, float] = {}
    artifacts: dict[str, str] = {}

    with _timed(timings, "ingest"):
        exports = discover_exports(settings.raw_dir)
        if not exports:
            raise FileNotFoundError(f"no .xlsx exports in {settings.raw_dir}")
        bronze, ingestion = consolidate_exports(exports)
        atomic_write_parquet(bronze, settings.bronze_path)

    with _timed(timings, "sync"):
        hub = ReferenceHub(settings.silver_path, settings.watermark_path, settings.lookback_days)
        hub.bootstrap(settings.reference_dir / "orders_snapshot.parquet")
        sync = hub.sync(bronze)
        silver = hub.read_silver()

    with _timed(timings, "enrich"):
        warehouses = hub.load_dimension(settings.reference_dir, "dim_warehouse")
        sla_table = hub.load_dimension(settings.reference_dir, "dim_sla")
        as_of = resolve_as_of(silver, settings.as_of)
        backlog = enrich(silver, warehouses, sla_table, as_of, settings.at_risk_hours)

    with _timed(timings, "partition"):
        result = partition(backlog, rules)
        result.classified = result.classified.select(GOLD_COLUMNS).sort("order_id")
        result.satellites = {k: v.select(GOLD_COLUMNS) for k, v in result.satellites.items()}
        _write_gold(settings, result)
        artifacts["gold"] = str(settings.gold_dir)

    with _timed(timings, "cubes"):
        cubes = build_cubes(result.classified)

    data_workbooks: dict[str, tuple[Path, pl.DataFrame]] = {}
    summary_path: Path | None = None
    render_info: dict[str, str | None] | None = None
    if mode == "full":
        with _timed(timings, "inject_workbooks"):
            data_workbooks, summary_path, extra = _deliver_workbooks(settings, result, cubes, as_of)
            artifacts.update(extra)
        with _timed(timings, "render_dashboard"):
            rendered: RenderResult = render_dashboard(
                cubes,
                settings.output_dir / "dashboard.png",
                engine=settings.render_engine,
                browser_path=settings.browser_path,
                timeout_seconds=settings.render_timeout_seconds,
                as_of_label=_label(as_of),
            )
            artifacts["dashboard"] = str(rendered.path)
            render_info = {"engine": rendered.engine, "fallback_reason": rendered.fallback_reason}

    with _timed(timings, "parity_backtest"):
        if update_golden:
            save_golden(cubes.kpis, settings.golden_path)
        report = run_backtest(
            result.classified,
            cubes,
            settings.parity_tolerance,
            data_workbooks,
            summary_path,
            settings.golden_path,
        )
        report_path = report.write_json(settings.output_dir / "parity_report.json")
        artifacts["parity_report"] = str(report_path)

    outcome = PipelineResult(
        mode=mode,
        as_of=as_of,
        ingestion=ingestion.as_dict(),
        sync=sync.as_dict(),
        classification_counts=result.counts,
        kpis=cubes.kpis,
        timings=timings,
        artifacts=artifacts,
        render=render_info,
        parity=report,
    )
    outcome.timings["total"] = sum(v for k, v in timings.items() if k != "total")
    atomic_write_text(json.dumps(outcome.to_dict(), indent=2), settings.output_dir / "run_summary.json")
    return outcome


def rebuild_reports(settings: Settings) -> dict[str, str]:
    """Regenerate the executive workbook and dashboard from the stored gold layer.

    Args:
        settings: Runtime settings.

    Returns:
        Mapping of artifact name to path.

    Raises:
        FileNotFoundError: If the gold table does not exist yet.
    """
    gold_path = settings.gold_dir / "orders_gold.parquet"
    if not gold_path.exists():
        raise FileNotFoundError(f"gold layer missing, run the pipeline first: {gold_path}")
    gold = pl.read_parquet(gold_path)
    cubes = build_cubes(gold)
    silver = ReferenceHub(settings.silver_path, settings.watermark_path).read_silver()
    label = _label(resolve_as_of(silver, settings.as_of))
    summary = write_executive_workbook(cubes, settings.output_dir / "executive_summary.xlsx", label)
    rendered = render_dashboard(
        cubes,
        settings.output_dir / "dashboard.png",
        settings.render_engine,
        settings.browser_path,
        settings.render_timeout_seconds,
        label,
    )
    return {"executive_summary": str(summary), "dashboard": str(rendered.path), "engine": rendered.engine}


def backtest_stored_gold(settings: Settings, update_golden: bool = False) -> ParityReport:
    """Run the parity backtest against the stored gold layer.

    Args:
        settings: Runtime settings.
        update_golden: Overwrite the golden KPI file with the current values first.

    Returns:
        The parity report (also written to ``parity_report.json``).

    Raises:
        FileNotFoundError: If the gold table does not exist yet.
    """
    gold_path = settings.gold_dir / "orders_gold.parquet"
    if not gold_path.exists():
        raise FileNotFoundError(f"gold layer missing, run the pipeline first: {gold_path}")
    gold = pl.read_parquet(gold_path)
    cubes = build_cubes(gold)
    if update_golden:
        save_golden(cubes.kpis, settings.golden_path)
    summary = settings.output_dir / "executive_summary.xlsx"
    report = run_backtest(
        gold,
        cubes,
        settings.parity_tolerance,
        summary_workbook=summary if summary.exists() else None,
        golden_path=settings.golden_path,
    )
    report.write_json(settings.output_dir / "parity_report.json")
    return report
