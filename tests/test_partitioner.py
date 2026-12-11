from __future__ import annotations

from pathlib import Path

import polars as pl

from fulfillment_lakehouse.transform.partitioner import (
    UNCLASSIFIED,
    PartitionRule,
    classify,
    default_rules,
    partition,
    write_satellites,
)


def test_default_rules_cover_the_test_backlog(tiny_gold: pl.DataFrame) -> None:
    by_id = dict(zip(tiny_gold["order_id"], tiny_gold["classification"], strict=True))
    labels = list(by_id.values())
    assert labels[0] == "critical_sla_breach"
    assert labels[1] == "inventory_shortage"
    assert labels[2] == "address_issue"
    assert labels[3] == UNCLASSIFIED
    assert labels[4] == "carrier_delay"


def test_first_matching_rule_wins() -> None:
    frame = pl.DataFrame({"v": [1, 5, 10]})
    rules = [
        PartitionRule("big", "v > 4", pl.col("v") > 4),
        PartitionRule("any", "v > 0", pl.col("v") > 0),
    ]
    out = classify(frame, rules)
    assert out["classification"].to_list() == ["any", "big", "big"]


def test_null_predicates_do_not_match() -> None:
    frame = pl.DataFrame({"v": [None, 3]}, schema={"v": pl.Int64})
    out = classify(frame, [PartitionRule("pos", "v > 0", pl.col("v") > 0)])
    assert out["classification"].to_list() == [UNCLASSIFIED, "pos"]


def test_no_rules_means_everything_is_unclassified() -> None:
    out = classify(pl.DataFrame({"v": [1]}), [])
    assert out["classification"].to_list() == [UNCLASSIFIED]


def test_partition_counts_satellites_and_diagnostics(tiny_gold: pl.DataFrame) -> None:
    unclassified_input = tiny_gold.drop("classification")
    result = partition(unclassified_input)
    assert sum(result.counts.values()) == unclassified_input.height
    assert sum(part.height for part in result.satellites.values()) == unclassified_input.height
    assert set(result.satellites) == set(result.counts)
    assert (
        result.unclassified_sample
        == [
            oid
            for oid, c in zip(result.classified["order_id"], result.classified["classification"], strict=True)
            if c == UNCLASSIFIED
        ][:10]
    )
    assert {r.name for r in default_rules()} >= set(result.counts) - {UNCLASSIFIED}


def test_write_satellites_creates_one_parquet_per_group(tiny_gold: pl.DataFrame, tmp_path: Path) -> None:
    result = partition(tiny_gold.drop("classification"))
    written = write_satellites(result, tmp_path / "sat")
    assert set(written) == set(result.satellites)
    for name, path in written.items():
        assert pl.read_parquet(path).height == result.satellites[name].height
