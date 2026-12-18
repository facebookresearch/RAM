# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import copy
import hashlib
import json
import subprocess
import sys

import pytest

from scripts import analyze_diversity_results as adapter


@pytest.fixture
def saved(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    prompt = root / "diversity_judge_cluster_methods.md"
    prompt.write_text("Authored synthetic approach partition prompt", encoding="utf-8")
    scope = root / "scope.json"
    scope.write_text(
        json.dumps(
            {
                "schema_version": "tastybench-plan-scope-v1",
                "name": "synthetic-scope",
                "reason": "Authored scope",
                "exclude_tasks": {},
            }
        ),
        encoding="utf-8",
    )
    for family in adapter.FAMILIES:
        directory = root / "run" / family
        directory.mkdir(parents=True)
        groups, ideas, fleet = [], [], []
        for planner in adapter.PLANNERS:
            groups.append(
                {
                    "planner_slot": planner,
                    "task_id": "synthetic-task",
                    "n_ideas": 5,
                    "judged_indices": [2, 5, 9, 12, 30],
                    "n_distinct_approaches": 2,
                    "approach_diversity_of_n": 0.4,
                    "clusters": [[0, 2], [1, 3, 4]],
                    "labels": ["SECRET_FREE_LABEL", "linear"],
                    "split_axes": ["representation"],
                    "rationale": "DO_NOT_EXPORT_RATIONALE",
                    "outcome": "ok",
                    "error_message": "DO_NOT_EXPORT_ERROR",
                    "n_retries": 0,
                }
            )
            for pos, index in enumerate([2, 5, 9, 12, 30]):
                cluster = 0 if pos in [0, 2] else 1
                ideas.append(
                    {
                        "planner_slot": planner,
                        "task_id": "synthetic-task",
                        "idea_index": index,
                        "cluster_index": cluster,
                        "cluster_label": ["SECRET_FREE_LABEL", "linear"][cluster],
                    }
                )
                fleet.append(
                    {
                        "planner_slot": planner,
                        "task_id": "synthetic-task",
                        "idea_index": index,
                        "plan_hash": "a" * 40,
                        "raw_metric_value": "DO_NOT_READ_REWARD",
                        "trial_json_path": "DO_NOT_READ_TRIAL",
                    }
                )
        summary = {
            planner: {
                "n_groups": 1,
                "mean_approach_diversity_of_n": 0.4,
                "mean_n_distinct_approaches": 2.0,
                "pct_groups_all_one_approach": 0.0,
                "pct_groups_all_distinct": 0.0,
            }
            for planner in adapter.PLANNERS
        }
        run = {
            "run_dir": str(directory),
            "family": family,
            "judge_slot": "gpt_5_6_sol",
            "judge_model_id": "synthetic-model",
            "prompt_version": "approach_diversity_v3",
            "tag": "",
            "generated_utc": "2026-12-03T16:00:00Z",
            "n_groups": 5,
            "n_ok": 5,
            "per_group": groups,
            "per_idea": ideas,
            "per_planner": summary,
            "overall": {
                "mean_approach_diversity_of_n": 0.4,
                "mean_n_distinct_approaches": 2.0,
                "outcomes": {"ok": 5},
            },
        }
        (directory / adapter.SCORE_FILENAME).write_text(
            json.dumps(run), encoding="utf-8"
        )
        (directory / "fleet_manifest.json").write_text(
            json.dumps({"records": fleet}), encoding="utf-8"
        )
    return root / "run", prompt, scope


def read_run(saved, family="mlebench"):
    path = saved[0] / family / adapter.SCORE_FILENAME
    return path, json.loads(path.read_text(encoding="utf-8"))


def analyze(saved):
    root, prompt, scope = saved
    return adapter.analyze(root, prompt=prompt, scope=scope)


def test_adapter_validates_independent_manual_fixture_and_identity_only_annotations(
    saved,
):
    summary, annotations = analyze(saved)
    assert summary["totals"] == {
        "n_tasks": 3,
        "n_groups": 15,
        "n_ok": 15,
        "n_annotations": 75,
    }
    for family in adapter.FAMILIES:
        row = summary["families"][family]
        assert row["selected"]["mean_approach_diversity_of_n"] == 0.4
        assert row["selected"]["mean_n_distinct_approaches"] == 2
        assert row["selected"]["k_histogram"]["2"] == 5
        assert row["scope_matched_exclusions"] == 0
    for item in annotations:
        assert (
            item["plan_hash"] == "a" * 40 and item["binding_level"] == "identity_only"
        )
        assert item["snapshot"]["judged_plan_hash_available"] is False
        assert item["snapshot"]["judged_prompt_payload_hash_available"] is False
    encoded = json.dumps(summary)
    for forbidden in [
        "SECRET_FREE_LABEL",
        "DO_NOT_EXPORT",
        "synthetic-task",
        "synthetic-model",
        "trial_json_path",
        "raw_metric_value",
    ]:
        assert forbidden not in encoded
    assert "gpt_5_6_sol" not in encoded
    assert "cluster_label" not in encoded
    for row in summary["pooled_group_counts"]["by_planner"]:
        assert row["n_ok"] == row["n_groups_total"] == 3
        assert row["k_histogram"] == {"1": 0, "2": 3, "3": 0, "4": 0, "5": 0}
        assert sum(row["family_n_ok"].values()) == row["n_ok"]
    assert "not independent" in summary["pooled_group_counts"]["composition"]


@pytest.mark.parametrize(
    "change",
    [
        "family",
        "judge",
        "model",
        "prompt",
        "n_ok",
        "planner_metric",
        "overall_metric",
        "unknown_status",
        "partition",
        "annotation_missing",
        "annotation_extra",
        "annotation_duplicate",
        "annotation_label",
        "missing_split_axes",
        "empty_split_axes",
        "duplicate_split_axis",
        "unknown_split_axis",
        "replica_tag",
    ],
)
def test_snapshot_corruption_or_protocol_disagreement_fails_closed(saved, change):
    path, data = read_run(saved)
    if change == "family":
        data["family"] = "mlgym"
    elif change == "judge":
        data["judge_slot"] = "other-judge"
    elif change == "model":
        data["judge_model_id"] = "foreign-model"
    elif change == "prompt":
        data["prompt_version"] = "different-prompt"
    elif change == "n_ok":
        data["n_ok"] = 0
    elif change == "planner_metric":
        data["per_planner"]["gpt_5_6_sol"]["mean_approach_diversity_of_n"] = 0.8
    elif change == "overall_metric":
        data["overall"]["mean_n_distinct_approaches"] = float("nan")
    elif change == "unknown_status":
        data["per_group"][0]["outcome"] = "unrecognized"
    elif change == "partition":
        data["per_group"][0]["clusters"] = [[0, 1, 2], [2, 3, 4]]
    elif change == "missing_split_axes":
        data["per_group"][0].pop("split_axes")
    elif change == "empty_split_axes":
        data["per_group"][0]["split_axes"] = []
    elif change == "duplicate_split_axis":
        data["per_group"][0]["split_axes"] = ["family", "family"]
    elif change == "unknown_split_axis":
        data["per_group"][0]["split_axes"] = ["hyperparameter"]
    elif change == "replica_tag":
        data["tag"] = "replica"
    elif change == "annotation_missing":
        data["per_idea"].pop()
    elif change == "annotation_extra":
        data["per_idea"].append({**data["per_idea"][0], "idea_index": 99})
    elif change == "annotation_duplicate":
        data["per_idea"].append(data["per_idea"][0])
    else:
        data["per_idea"][0]["cluster_label"] = "wrong"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        analyze(saved)


@pytest.mark.parametrize(
    "change",
    ["missing", "extra", "duplicate", "foreign_task", "foreign_family", "foreign_hash"],
)
def test_matching_task2_fleet_identity_population_is_required(saved, change):
    path = saved[0] / "mlebench/fleet_manifest.json"
    data = json.loads(path.read_text())
    if change == "missing":
        data["records"].pop()
    elif change == "extra":
        data["records"].append({**data["records"][0], "idea_index": 99})
    elif change == "duplicate":
        data["records"].append(data["records"][0])
    elif change == "foreign_task":
        data["records"][0]["task_id"] = "foreign"
    elif change == "foreign_family":
        data["family"] = "airsbench"
    else:
        data["records"][0]["plan_hash"] = "invalid"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        analyze(saved)


def test_scope_intersection_is_explicit_and_absent_exclusions_do_not_hide_source(saved):
    root, prompt, scope = saved
    data = json.loads(scope.read_text())
    data["exclude_tasks"] = {"mlebench": ["absent-source-task"]}
    scope.write_text(json.dumps(data), encoding="utf-8")
    summary, rows = analyze(saved)
    assert summary["families"]["mlebench"]["scope_requested_exclusions"] == 1
    assert summary["families"]["mlebench"]["scope_matched_exclusions"] == 0
    assert len(rows) == 75
    data["exclude_tasks"] = {"mlebench": ["synthetic-task"]}
    scope.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="empties"):
        analyze(saved)


@pytest.mark.parametrize(
    "scope_value",
    [
        {"unknown-family": []},
        {"mlebench": ["duplicate", "duplicate"]},
        {"mlebench": [True]},
        {"mlebench": "all"},
    ],
)
def test_invalid_scope_not_a_silent_filter(saved, scope_value):
    data = json.loads(saved[2].read_text())
    data["exclude_tasks"] = scope_value
    saved[2].write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        analyze(saved)


def test_changed_source_during_read_is_rejected(saved, monkeypatch):
    original = adapter._read
    reads = {}

    def changing(path):
        result = original(path)
        reads[str(path)] = reads.get(str(path), 0) + 1
        if str(path) == str(saved[2]) and reads[str(path)] == 2:
            return result + b" "
        return result

    monkeypatch.setattr(adapter, "_read", changing)
    with pytest.raises(ValueError, match="changed"):
        analyze(saved)


def test_after_analysis_change_to_prompt_or_scope_is_detected(saved):
    summary, _ = analyze(saved)
    saved[1].write_text(saved[1].read_text() + " changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        adapter.verify_sources(
            saved[0],
            prompt=saved[1],
            scope=saved[2],
            expected_hashes=summary["source_hashes"],
        )


def test_default_cli_label_free_export_and_opt_in_annotations(
    saved, tmp_path, monkeypatch
):
    def no_plot(summary, output):
        return []

    monkeypatch.setattr(adapter, "render", no_plot)
    args = [
        "--run-dir",
        str(saved[0]),
        "--prompt",
        str(saved[1]),
        "--scope",
        str(saved[2]),
        "--output-dir",
        str(tmp_path / "output"),
    ]
    assert adapter.main(args) == 0
    assert (tmp_path / "output/approach_diversity_summary.json").exists()
    assert not (tmp_path / "output/approach_diversity_annotations.jsonl").exists()
    args[-1] = str(tmp_path / "annotated")
    assert adapter.main(args + ["--annotations-output"]) == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "annotated/approach_diversity_annotations.jsonl")
        .read_text()
        .splitlines()
    ]
    assert len(rows) == 75 and rows[0]["binding_level"] == "identity_only"
    assert rows[0]["cluster_label"]
    with pytest.raises(SystemExit):
        adapter.main(args)


def test_output_cannot_write_inside_inputs(saved, monkeypatch):
    with pytest.raises(SystemExit):
        adapter.main(
            [
                "--run-dir",
                str(saved[0]),
                "--prompt",
                str(saved[1]),
                "--scope",
                str(saved[2]),
                "--output-dir",
                str(saved[0] / "new-output"),
            ]
        )


def test_snapshot_run_directory_and_timestamp_provenance_are_not_silently_accepted(
    saved,
):
    path, original = read_run(saved)
    for field, value in [
        ("run_dir", None),
        ("run_dir", "/tmp/foreign-snapshot/mlebench"),
        ("run_dir", "relative/mlebench"),
        ("generated_utc", {}),
        ("generated_utc", ""),
        ("generated_utc", "2026-12-03T16:00:00"),
    ]:
        changed = copy.deepcopy(original)
        changed[field] = value
        path.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ValueError):
            analyze(saved)
    path.write_text(json.dumps(original), encoding="utf-8")
    summary, _ = analyze(saved)
    assert summary["totals"]["n_ok"] == 15


def test_matplotlib_render_creates_two_png_svg_pairs(saved, tmp_path):
    pytest.importorskip("matplotlib")
    summary, _ = analyze(saved)
    paths = adapter.render(summary, tmp_path)
    assert len(paths) == 4
    for path in paths:
        assert path.is_file() and path.stat().st_size > 1000
    assert {path.suffix for path in paths} == {".png", ".svg"}


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'])
def test_source_json_duplicates_and_nonfinite_rejected(text):
    with pytest.raises(ValueError):
        adapter.strict_json(text)


def test_offline_imports_do_not_import_models_providers_or_plotting():
    code = "import sys; import tastybench.diversity; import scripts.analyze_diversity_results; assert not any(n.startswith(('tastybench.providers','harbor','huggingface_hub','matplotlib')) for n in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


def test_matched_count_agreement_uses_plan_identity_and_not_label_strings():
    def annotations(group_counts):
        return [
            dict(
                family="mlgym",
                planner_slot="p",
                task_id=f"t{i}",
                idea_index=j,
                plan_hash=f"p{j}",
                cluster_index=j % k,
                cluster_label="unpublished",
            )
            for i, k in enumerate(group_counts)
            for j in range(5)
        ]

    reference = annotations((1, 2, 3, 4))
    compared = annotations((1, 2, 4, 2))
    result = adapter.count_agreement(reference, compared)
    assert (result["n_groups"], result["n_exact"], result["n_within_one"]) == (4, 2, 3)
    assert result["kappa"] == pytest.approx(1 / 3)
    assert result["quadratic_weighted_kappa"] == pytest.approx(1 / 2)
    assert "unpublished" not in str(result)
    compared[0]["plan_hash"] = "changed"
    with pytest.raises(ValueError, match="same fleet ideas"):
        adapter.count_agreement(reference, compared)
