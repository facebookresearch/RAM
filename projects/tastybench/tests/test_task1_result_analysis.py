# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest

A = runpy.run_path(str(Path(__file__).parents[1] / "scripts/analyze_task1_results.py"))


@pytest.fixture
def snapshot(tmp_path):
    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    for family in A["FAMILIES"]:
        directory = tmp_path / family
        directory.mkdir()
        fleet = directory / "fleet_manifest.json"
        records = []
        for planner in A["PLANNERS"]:
            for task, values in (
                ("PRIVATE-T0", [0, 0, 0, 0, 0]),
                ("PRIVATE-T1", [0, 0, 0, 0.5, 1]),
            ):
                records += [
                    dict(
                        planner_slot=planner,
                        task_id=task,
                        idea_index=i,
                        outcome="completed",
                        normalized_reward=s,
                    )
                    for i, s in enumerate(values)
                ]
        write(fleet, {"records": records})
        # A generic non-selector-specific filename must not be read even if malformed.
        (directory / "score_task1.json").write_text(
            "not a score input", encoding="utf-8"
        )
    directory = tmp_path / "airsbench"
    for slot in ("gpt_5_6_sol", "muse_wonder"):
        rows = []
        fields = A["STORED_AGG"]
        agg = {
            name: {}
            for name in (
                *fields.values(),
                "n_groups_by_planner",
                "n_multi_order_groups_by_planner",
                "pick_flip_rate_by_planner",
                "picked_position_counts_by_planner",
            )
        }
        for planner in A["PLANNERS"]:
            complete = slot == "gpt_5_6_sol"
            agg["n_groups_by_planner"][planner] = 2 if complete else 1
            agg["n_multi_order_groups_by_planner"][planner] = 0
            agg["picked_position_counts_by_planner"][planner] = {
                "0": 1,
                **({"4": 1} if complete else {}),
            }
            agg[fields["hit_at_1"]][planner] = 1.0
            agg[fields["regret"]][planner] = 0.0
            if complete:
                agg[fields["kendall_tau"]][planner] = (7 / 10) ** 0.5
            for task, ok in (("PRIVATE-T0", True), ("PRIVATE-T1", complete)):
                tied = task.endswith("T0")
                row = dict(
                    planner_slot=planner,
                    task_id=task,
                    config=A["CONFIG"],
                    order_index=0,
                    selector_prompt_variant="v2",
                    n_ideas=5,
                    presentation_order=list(range(5)),
                    predicted_ranking=(
                        (list(range(5)) if tied else list(range(4, -1, -1)))
                        if ok
                        else []
                    ),
                    picked_position=(0 if tied else 4) if ok else None,
                    outcome="ok" if ok else "selector_error",
                    error_message="PRIVATE-ERROR-TEXT",
                    hit_at_1=1 if ok else None,
                    regret=0 if ok else None,
                    kendall_tau=None if tied or not ok else (7 / 10) ** 0.5,
                    spearman_rho=None if tied or not ok else 0.8944271909999159,
                    pairwise_agreement=None if tied or not ok else 1,
                )
                rows.append(row)
        write(
            directory / f"score_task1__{slot}.json",
            dict(
                selector_slot=slot,
                selector_model_id="PRIVATE-MODEL-ALIAS",
                n_orders=1,
                order_seed=0,
                selector_prompt_variant="v2",
                fleet_manifest_path=str(directory / "fleet_manifest.json"),
                aggregates={
                    A["CONFIG"]: dict(format="pairwise", prompt="structured", **agg)
                },
                per_group=rows,
            ),
        )
    return tmp_path


def test_audit_ties_coverage_and_sanitization(snapshot):
    report = A["analyze"](snapshot)
    assert report["axis"] == "normalized_reward"
    assert report["n_tasks"] == 6
    assert report["n_expected_groups_per_selector"] == 30
    airs = report["families"]["airsbench"]
    assert airs["n_all_tied_groups"] == 5
    assert airs["n_unique_top_groups"] == 5
    gpt, wonder = airs["selectors"]
    assert (gpt["n_ok"], gpt["coverage"]) == (10, "complete")
    assert (wonder["n_ok"], wonder["coverage"], wonder["n_selector_error"]) == (
        5,
        "partial",
        5,
    )
    planner = gpt["by_planner"][0]
    assert planner["metrics"]["hit_at_1"] == {"mean": 1.0, "n": 2}
    assert planner["metrics"]["chance_hit_at_1"] == {"mean": 0.6, "n": 2}
    assert planner["metrics"]["kendall_tau"]["n"] == 1
    assert (
        planner["random_baselines"]["hit_at_1"] == planner["metrics"]["chance_hit_at_1"]
    )
    baseline = planner["random_baselines"]["picked_normalized_reward"]
    assert baseline["mean"] == pytest.approx(0.15) and baseline["n"] == 2
    assert planner["random_baselines"]["pairwise_agreement"] == {"mean": 0.5, "n": 1}
    assert wonder["by_planner"][0]["random_baselines"]["pairwise_agreement"] == {
        "mean": None,
        "n": 0,
    }
    assert planner["non_all_tied"]["chance_hit_at_1"] == {"mean": 0.2, "n": 1}
    assert planner["picked_position_counts"] == [1, 0, 0, 0, 1]
    assert planner["pick_flip_rate"] is None
    assert airs["matched_successful_subset"][0]["n_common"] == 1
    assert report["families"]["mlebench"]["selectors"] == []
    assert all(word not in json.dumps(report) for word in ("PRIVATE-", str(snapshot)))


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda d: d["per_group"][0].update(hit_at_1=0), "row metrics"),
        (lambda d: d["per_group"].append(d["per_group"][0]), "duplicate"),
        (lambda d: d.update(n_orders=2), "unsupported"),
        (
            lambda d: d["aggregates"]["pairwise-structured"][
                "mean_regret_by_planner"
            ].update(gpt_5_6_sol=0.99),
            "aggregate",
        ),
    ],
)
def test_rejects_corrupted_score_snapshot(snapshot, change, match):
    path = snapshot / "airsbench/score_task1__gpt_5_6_sol.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        A["analyze"](snapshot)


def test_rejects_missing_normalization(snapshot):
    path = snapshot / "airsbench/fleet_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["records"][0].update(normalized_reward=None, raw_metric_value=0.3)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="finite normalized"):
        A["analyze"](snapshot)


def test_reports_unobserved_group_without_a_fake_score(snapshot):
    path = snapshot / "airsbench/score_task1__muse_wonder.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["per_group"][1]
    path.write_text(json.dumps(data), encoding="utf-8")
    row = A["analyze"](snapshot)["families"]["airsbench"]["selectors"][1]["by_planner"][
        0
    ]
    assert row["n_ok"] == 1
    assert row["n_missing"] == 1
    assert row["n_selector_error"] == 0
    assert row["metrics"]["hit_at_1"]["n"] == 1


def test_rejects_source_output_and_symlink(snapshot, capsys):
    with pytest.raises(SystemExit) as exc:
        A["main"](["--run-root", str(snapshot), "--output-dir", str(snapshot / "new")])
    assert exc.value.code == 2
    assert not (snapshot / "new").exists()
    assert str(snapshot) not in capsys.readouterr().err
    score = snapshot / "airsbench/score_task1__gpt_5_6_sol.json"
    moved = score.with_suffix(".bak")
    score.rename(moved)
    score.symlink_to(moved)
    with pytest.raises(ValueError, match="non-symlink"):
        A["analyze"](snapshot)


def test_detects_input_change(snapshot, monkeypatch):
    old = Path.read_bytes
    score = snapshot / "airsbench/score_task1__gpt_5_6_sol.json"
    n = 0

    def read(path):
        nonlocal n
        data = old(path)
        if path == score:
            n += 1
            if n > 1:
                return data + b" "
        return data

    monkeypatch.setattr(Path, "read_bytes", read)
    with pytest.raises(ValueError, match="changed"):
        A["analyze"](snapshot)


def test_final_snapshot_pairwise_slice_does_not_pool_sweep(snapshot):
    directory = snapshot / "airsbench"
    score = directory / "score_task1__gpt_5_6_sol.json"
    data = json.loads(score.read_text())
    for slot in ("muse_spark_1_2", "muse_spark_1_3", "kimi_k31_pro"):
        (directory / f"score_task1__{slot}.json").write_text(
            json.dumps({**data, "selector_slot": slot})
        )
    for config in sorted(A["SWEEP_CONFIGS"] - {A["CONFIG"]}):
        data["aggregates"][config] = {}
        data["per_group"].extend(
            {**row, "config": config} for row in data["per_group"][:10]
        )
    score.write_text(json.dumps(data))
    report = A["analyze"](snapshot)
    rows = {s["selector"]: s for s in report["families"]["airsbench"]["selectors"]}
    assert rows["GPT-5.6 Sol"]["source_configurations"] == sorted(A["SWEEP_CONFIGS"])
    for label in ("GPT-5.6 Sol", "Muse Spark 1.2", "Muse Spark 1.3", "Kimi-K3.1-Pro"):
        assert rows[label]["n_ok"] == 10
        assert rows[label]["by_planner"][1]["planner"] == "Kimi K3"
    with pytest.raises(ValueError, match="requested selector score file is missing"):
        A["analyze"](snapshot, selectors=["muse_spark_1_2"])
    spark = json.loads((directory / "score_task1__muse_spark_1_2.json").read_text())
    for family in ("mlgym", "mlebench"):
        folder = snapshot / family
        (folder / "score_task1__muse_spark_1_2.json").write_text(
            json.dumps(
                {**spark, "fleet_manifest_path": str(folder / "fleet_manifest.json")}
            )
        )
    frozen = A["analyze"](snapshot, selectors=["muse_spark_1_2"])
    assert frozen["selector_scope"] == ["Muse Spark 1.2"]
    assert [
        row["selector"] for row in frozen["families"]["airsbench"]["selectors"]
    ] == ["Muse Spark 1.2"]
    with pytest.raises(ValueError, match="distinct supported"):
        A["analyze"](snapshot, selectors=["muse_spark_1_2"] * 2)
    data["per_group"][0]["config"] = "unknown"
    score.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="not declared"):
        A["analyze"](snapshot)


def test_selection_metrics_are_bound_to_fleet_rewards(snapshot):
    path = snapshot / "airsbench/fleet_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    row = next(row for row in data["records"] if row["idea_index"] == 1)
    row["normalized_reward"] = 0.75
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="row metrics"):
        A["analyze"](snapshot)


def test_family_selector_does_not_require_or_add_other_families(snapshot):
    source = snapshot / "airsbench/score_task1__gpt_5_6_sol.json"
    data = json.loads(source.read_text())
    for family in A["FAMILIES"]:
        folder = snapshot / family
        common = {**data, "fleet_manifest_path": str(folder / "fleet_manifest.json")}
        (folder / source.name).write_text(json.dumps(common))
        if family == "mlgym":
            (folder / "score_task1__opus_5_5.json").write_text(
                json.dumps({**common, "selector_slot": "opus_5_5"})
            )
    report = A["analyze"](
        snapshot, selectors=["gpt_5_6_sol"], family_selectors=[("mlgym", "opus_5_5")]
    )
    assert report["family_selector_additions"] == {"mlgym": ["Opus 5.5"]}
    assert [r["selector"] for r in report["families"]["mlgym"]["selectors"]] == [
        "GPT-5.6 Sol",
        "Opus 5.5",
    ]
    assert len(report["families"]["mlebench"]["selectors"]) == 1
    with pytest.raises(ValueError, match="requested selector score file is missing"):
        A["analyze"](
            snapshot,
            selectors=["gpt_5_6_sol"],
            family_selectors=[("mlebench", "opus_5_5")],
        )
    with pytest.raises(ValueError, match="distinct FAMILY=SLOT"):
        A["analyze"](
            snapshot,
            selectors=["gpt_5_6_sol"],
            family_selectors=[("mlgym", "gpt_5_6_sol")],
        )


def test_fleet_pointer_accepts_only_exact_project_relative_path(tmp_path):
    fleet = tmp_path / "runs" / "snapshot" / "mlgym" / "fleet_manifest.json"
    matches = A["_matches_fleet_pointer"]
    assert matches(str(fleet), fleet)
    assert matches("runs/snapshot/mlgym/fleet_manifest.json", fleet)
    for invalid in (
        "runs/another/mlgym/fleet_manifest.json",
        "runs/snapshot/mlebench/fleet_manifest.json",
        "./runs/snapshot/mlgym/fleet_manifest.json",
        "runs/snapshot/mlgym/../mlgym/fleet_manifest.json",
        "fleet_manifest.json",
    ):
        assert not matches(invalid, fleet)


def test_merge_complete_reports_preserves_frozen_results(snapshot):
    original = json.loads(
        (snapshot / "airsbench/score_task1__gpt_5_6_sol.json").read_bytes()
    )
    for family in A["FAMILIES"]:
        folder = snapshot / family
        for slot in ("gpt_5_6_sol", "opus_5_5"):
            data = {
                **original,
                "selector_slot": slot,
                "fleet_manifest_path": str(folder / "fleet_manifest.json"),
            }
            (folder / f"score_task1__{slot}.json").write_text(json.dumps(data))
    frozen = A["analyze"](
        snapshot, selectors=["gpt_5_6_sol"], family_selectors=[("mlgym", "opus_5_5")]
    )
    replay = A["analyze"](snapshot, selectors=["opus_5_5"])
    full = A["analyze"](snapshot, selectors=["gpt_5_6_sol", "opus_5_5"])
    merge = A["merge_complete_reports"]
    assert merge(frozen, replay) == full
    assert merge(full, replay) == full

    different_fleet = deepcopy(replay)
    different_fleet["families"]["airsbench"]["fleet_sha256"] = "other-fleet"
    with pytest.raises(ValueError, match="different fleet evidence"):
        merge(frozen, different_fleet)
    different_orders = {**replay, "n_orders": 3}
    with pytest.raises(ValueError, match="different protocols or cohorts"):
        merge(frozen, different_orders)
    partial = deepcopy(replay)
    partial["families"]["mlebench"]["selectors"][0]["coverage"] = "partial"
    with pytest.raises(ValueError, match="without complete matched coverage"):
        merge(frozen, partial)
    conflicting = deepcopy(replay)
    conflicting["families"]["mlgym"]["selectors"][0]["score_sha256"] = "other-score"
    with pytest.raises(ValueError, match="disagrees with the frozen selector"):
        merge(frozen, conflicting)


def test_selector_subdirectory_is_explicit_and_preserves_fleet_binding(snapshot):
    source = snapshot / "airsbench/score_task1__gpt_5_6_sol.json"
    original = json.loads(source.read_bytes())
    for family in A["FAMILIES"]:
        folder = snapshot / family
        selected = folder / "single-order"
        selected.mkdir()
        data = {**original, "fleet_manifest_path": str(folder / "fleet_manifest.json")}
        (selected / source.name).write_text(json.dumps(data))
    report = A["analyze"](
        snapshot,
        selectors=["gpt_5_6_sol"],
        selector_subdirs=[("gpt_5_6_sol", "single-order")],
    )
    assert all(row["selectors"][0]["n_ok"] == 10 for row in report["families"].values())
    with pytest.raises(ValueError, match="single directory name"):
        A["analyze"](
            snapshot,
            selectors=["gpt_5_6_sol"],
            selector_subdirs=[("gpt_5_6_sol", "../single-order")],
        )


def test_opus_transport_projects_only_documented_aggregate_fields():
    data = {
        "cli_transport": {
            "binary": "claude",
            "system_prompt": "You are a helpful assistant.",
            "safe_mode": True,
            "disallowed_tools": ["Bash", "Read"],
            "driver": "do-not-export",
            "stats": {"calls": 20, "json_repaired": 18, "retried_calls": 1},
        }
    }
    parsed = A["_cli_transport"](data, "opus_5_5")["cli_transport"]
    assert set(parsed) == {
        "transport",
        "system_prompt",
        "safe_mode",
        "n_disallowed_tools",
        "stats",
    }
    assert parsed["n_disallowed_tools"] == 2 and parsed["stats"]["json_repaired"] == 18
    with pytest.raises(ValueError, match="unexpected selector transport"):
        A["_cli_transport"](data, "gpt_5_6_sol")
