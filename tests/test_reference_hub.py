from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import polars as pl

from fulfillment_lakehouse.transform.reference_hub import ReferenceHub, atomic_write_parquet


def _hub(tmp_path: Path, lookback: int = 2) -> ReferenceHub:
    return ReferenceHub(tmp_path / "silver" / "orders.parquet", tmp_path / "silver" / "wm.json", lookback)


def test_first_sync_inserts_everything_and_sets_watermark(tmp_path, order_factory, make_frame) -> None:  # type: ignore[no-untyped-def]
    hub = _hub(tmp_path)
    bronze = make_frame([order_factory(), order_factory(last_update_at=datetime(2026, 6, 30))])
    result = hub.sync(bronze)
    assert (result.inserted, result.updated, result.unchanged) == (2, 0, 0)
    assert result.watermark_before is None
    assert hub.read_watermark() == datetime(2026, 6, 30)
    assert hub.read_silver().height == 2


def test_sync_is_idempotent(tmp_path, order_factory, make_frame) -> None:  # type: ignore[no-untyped-def]
    hub = _hub(tmp_path)
    bronze = make_frame([order_factory(), order_factory()])
    hub.sync(bronze)
    before = hub.read_silver()
    again = hub.sync(bronze)
    assert (again.inserted, again.updated) == (0, 0)
    assert again.unchanged == 2
    assert hub.read_silver().equals(before)


def test_newer_versions_replace_older_and_stale_ones_are_ignored(tmp_path, order_factory, make_frame) -> None:  # type: ignore[no-untyped-def]
    hub = _hub(tmp_path)
    original = order_factory(last_update_at=datetime(2026, 6, 28), status="picking")
    hub.sync(make_frame([original]))
    newer = {**original, "last_update_at": datetime(2026, 6, 29), "status": "delivered"}
    result = hub.sync(make_frame([newer]))
    assert (result.inserted, result.updated) == (0, 1)
    assert hub.read_silver()["status"].to_list() == ["delivered"]

    stale = {**original, "last_update_at": datetime(2026, 6, 28, 12)}
    result = hub.sync(make_frame([stale]))
    assert result.updated == 0 and result.unchanged == 1
    assert hub.read_silver()["status"].to_list() == ["delivered"]


def test_rows_older_than_the_lookback_window_are_skipped(tmp_path, order_factory, make_frame) -> None:  # type: ignore[no-untyped-def]
    hub = _hub(tmp_path, lookback=2)
    hub.sync(make_frame([order_factory(last_update_at=datetime(2026, 6, 30))]))
    late = order_factory(last_update_at=datetime(2026, 6, 27, 23))  # before 06-28 00:00
    inside = order_factory(last_update_at=datetime(2026, 6, 28, 1))
    result = hub.sync(make_frame([late, inside]))
    assert result.delta_rows == 1
    assert result.inserted == 1
    assert hub.read_watermark() == datetime(2026, 6, 30), "the watermark never moves backwards"


def test_watermark_file_is_valid_json(tmp_path, order_factory, make_frame) -> None:  # type: ignore[no-untyped-def]
    hub = _hub(tmp_path)
    hub.sync(make_frame([order_factory()]))
    payload = json.loads(hub.watermark_path.read_text(encoding="utf-8"))
    assert payload["rows"] == 1 and payload["watermark"].startswith("2026-06-29")
    assert not list(hub.silver_path.parent.glob("*.tmp"))


def test_bootstrap_seeds_once(tmp_path, order_factory, make_frame) -> None:  # type: ignore[no-untyped-def]
    snapshot = tmp_path / "snapshot.parquet"
    atomic_write_parquet(make_frame([order_factory(), order_factory()]), snapshot)
    hub = _hub(tmp_path)
    assert hub.bootstrap(snapshot) is True
    assert hub.read_silver().height == 2
    assert hub.read_watermark() == datetime(2026, 6, 29, 18)
    assert hub.bootstrap(snapshot) is False
    assert _hub(tmp_path / "other").bootstrap(tmp_path / "absent.parquet") is False


def test_load_dimension(tmp_path: Path) -> None:
    pl.DataFrame({"a": [1]}).write_parquet(tmp_path / "dim_x.parquet")
    assert ReferenceHub.load_dimension(tmp_path, "dim_x").height == 1
    try:
        ReferenceHub.load_dimension(tmp_path, "nope")
    except FileNotFoundError as exc:
        assert "nope" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected FileNotFoundError")
