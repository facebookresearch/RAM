# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
from pathlib import Path

import pytest

from tastybench.plan_analysis import analyze_bank, plan_features, summarize
from tastybench.schemas import Plan


def fixture_bank(tmp_path):
    bank = tmp_path / "bank"
    for family in ("mlgym", "airsbench", "mlebench"):
        folder = bank / family
        folder.mkdir(parents=True)
        tasks = ["a", "b", "c"] if family == "mlebench" else ["a"]
        plans, audits = [], []
        for task in tasks:
            for index in range(2):
                plan = Plan(
                    problem_statement="some problem",
                    proposed_method="method",
                    steps=["do one step"],
                    expected_effect="effect",
                    references=["a reference"],
                )
                path = f"{task}-{index}.json"
                (folder / path).write_text(plan.model_dump_json(), encoding="utf-8")
                row = dict(
                    planner_slot="p",
                    task_id=task,
                    idea_index=index,
                    plan_path=path,
                    outcome="ok",
                    plan_hash=plan.hash(),
                )
                plans.append(row)
                audits.append(
                    {
                        **row,
                        "outcome": "feasible" if index == 0 else "infeasible",
                        "feasible": index == 0,
                        "safety_flags": [],
                        "error_kind": "",
                    }
                )
        pm = dict(
            planner_slots=["p"], task_ids=tasks, n_ideas_per_task=2, records=plans
        )
        am = dict(
            records=audits,
            auditor_slot="toy",
            auditor_model_id="toy",
            auditor_prompt="toy",
            stats=dict(
                n_feasible=len(tasks),
                n_infeasible=len(tasks),
                n_safety_flag=0,
                n_auditor_error=0,
            ),
        )
        (folder / "plan_manifest.json").write_text(json.dumps(pm), encoding="utf-8")
        (folder / "audit_manifest.json").write_text(json.dumps(am), encoding="utf-8")
    groups = {"groups": {"Low": ["a"], "Medium": ["b"], "High": ["c"]}}
    return bank, groups


def test_features_count_all_content_not_json_keys():
    plan = Plan(
        problem_statement="one two",
        proposed_method="three",
        steps=["four five", "six"],
        expected_effect="seven",
        references=["eight nine"],
    )
    assert plan_features(plan) == {"total_words": 9, "n_steps": 2}


def test_all_generated_plans_not_only_feasible(tmp_path):
    bank, groups = fixture_bank(tmp_path)
    report = analyze_bank(bank, groups)
    assert report["n_plans"] == 10
    assert report["n_tasks"] == 5
    assert report["family_summary"]["mlebench"]["feasible_pct"] == 50
    assert len(report["per_task_planner"]) == 5
    assert all(r["n_plans"] == 2 for r in report["per_task_planner"])
    assert [r["mle_group"] for r in report["mle_group_planner"]] == [
        "High",
        "Low",
        "Medium",
    ]
    assert not report["ordering_checks"][0]["median_steps_ml_gym_lt_airs_lt_mle"]


def scope_for(exclusions):
    return {
        "schema_version": "tastybench-plan-scope-v1",
        "name": "synthetic-selection",
        "reason": "test",
        "exclude_tasks": exclusions,
    }


def test_explicit_scope_removes_complete_task_groups_without_changing_inputs(tmp_path):
    bank, groups = fixture_bank(tmp_path)
    baseline = analyze_bank(bank, groups)
    selected = analyze_bank(bank, groups, scope=scope_for({"mlebench": ["c"]}))
    assert selected["n_tasks"] == 4 and selected["n_plans"] == 8
    assert selected["populations"]["mlebench"]["n_tasks"] == 2
    assert selected["selection"]["excluded_n_tasks"] == 1
    assert selected["selection"]["excluded_n_plans"] == 2
    assert selected["selection"]["source_n_plans"] == 10
    assert selected["source_inventory_sha256"] == baseline["source_inventory_sha256"]
    assert selected["manifest_sha256"] == baseline["manifest_sha256"]
    assert all(
        not (r["family"] == "mlebench" and r["task_id"] == "c")
        for r in selected["per_task_planner"]
    )
    assert selected["mle_complexity_provenance"]["groups"]["High"] == []
    assert groups["groups"]["High"] == ["c"]
    assert any(
        r["family"] == "airsbench" and r["task_id"] == "a"
        for r in selected["per_task_planner"]
    )


@pytest.mark.parametrize(
    "exclusions",
    [
        {"mlebench": ["missing"]},
        {"mlebench": ["c", "c"]},
        {"mlgym": ["a"]},
        {"unknown": ["a"]},
    ],
)
def test_invalid_or_empty_scope_fails_closed(tmp_path, exclusions):
    bank, groups = fixture_bank(tmp_path)
    with pytest.raises(ValueError):
        analyze_bank(bank, groups, scope=scope_for(exclusions))


def test_excluded_records_are_validated_before_selection(tmp_path):
    bank, groups = fixture_bank(tmp_path)
    path = bank / "mlebench/plan_manifest.json"
    data = json.loads(path.read_text())
    next(r for r in data["records"] if r["task_id"] == "c")["plan_hash"] = "bad"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hashes"):
        analyze_bank(bank, groups, scope=scope_for({"mlebench": ["c"]}))


def test_scope_hash_changes_with_selection_reason(tmp_path):
    bank, groups = fixture_bank(tmp_path)
    a = scope_for({"mlebench": ["c"]})
    before = analyze_bank(bank, groups, scope=a)
    a["reason"] = "another declared reason"
    after = analyze_bank(bank, groups, scope=a)
    assert before["selection"]["scope_sha256"] != after["selection"]["scope_sha256"]


def test_scope_render_handles_an_empty_selected_tier(tmp_path):
    pytest.importorskip("matplotlib")
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts/analyze_plans.py"
    spec = importlib.util.spec_from_file_location("render_scoped_plans", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bank, groups = fixture_bank(tmp_path)
    selected = analyze_bank(bank, groups, scope=scope_for({"mlebench": ["c"]}))
    output = tmp_path / "figures"
    module.render(selected, output)
    assert (output / "plan_feasibility_by_task.png").is_file()
    assert (
        json.loads((output / "plan_analysis_summary.json").read_text())["n_plans"] == 8
    )


def test_median_even_count_and_safety_error_denominators():
    rows = [
        dict(family="toy", task_id="a", total_words=w, n_steps=s, audit_outcome=v)
        for w, s, v in [
            (1, 1, "feasible"),
            (3, 3, "infeasible"),
            (5, 5, "safety_flag"),
            (7, 7, "auditor_error"),
        ]
    ]
    result = summarize(rows)
    assert result["median_total_words"] == 4
    assert result["median_steps"] == 4
    assert result["feasible_pct"] == 25


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "missing_audit",
        "wrong_plan_hash",
        "wrong_audit_hash",
        "unknown_verdict",
        "wrong_stats",
        "missing_candidate",
        "wrong_tier",
    ],
)
def test_inconsistent_inputs_fail_closed(tmp_path, change):
    bank, groups = fixture_bank(tmp_path)
    pm_path, am_path = (
        bank / "airsbench/plan_manifest.json",
        bank / "airsbench/audit_manifest.json",
    )
    pm, am = json.loads(pm_path.read_text()), json.loads(am_path.read_text())
    if change == "duplicate":
        pm["records"].append(pm["records"][0])
    elif change == "missing_audit":
        am["records"].pop()
    elif change == "wrong_plan_hash":
        pm["records"][0]["plan_hash"] = "bad"
    elif change == "wrong_audit_hash":
        am["records"][0]["plan_hash"] = "bad"
    elif change == "unknown_verdict":
        am["records"][0]["outcome"] = "unknown"
    elif change == "wrong_stats":
        am["stats"]["n_feasible"] = 999
    elif change == "missing_candidate":
        pm["records"].pop()
        am["records"].pop()
    else:
        groups["groups"]["High"] = ["unlisted"]
    pm_path.write_text(json.dumps(pm))
    am_path.write_text(json.dumps(am))
    with pytest.raises(ValueError):
        analyze_bank(bank, groups)


def test_source_symlink_escape_rejected(tmp_path):
    bank, groups = fixture_bank(tmp_path)
    source = bank / "airsbench/a-0.json"
    outside = tmp_path / "outside.json"
    outside.write_bytes(source.read_bytes())
    source.unlink()
    source.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        analyze_bank(bank, groups)


def test_groups_are_disjoint(tmp_path):
    bank, groups = fixture_bank(tmp_path)
    groups["groups"]["High"].append("a")
    with pytest.raises(ValueError, match="overlapping"):
        analyze_bank(bank, groups)


def test_default_scope_matches_final_settled_bank():
    root = Path(__file__).resolve().parents[1]
    scope = json.loads((root / "scripts/plan_scope.json").read_text())
    expected = {
        "vinbigdata-chest-xray-abnormalities-detection",
        "rsna-breast-cancer-detection",
        "rsna-2022-cervical-spine-fracture-detection",
        "google-research-identify-contrails-reduce-global-warming",
    }
    expected |= {
        "3d-object-detection-for-autonomous-vehicles",
        "alaska2-image-steganalysis",
        "h-and-m-personalized-fashion-recommendations",
        "herbarium-2020-fgvc7",
        "hms-harmful-brain-activity-classification",
        "hotel-id-2021-fgvc8",
        "inaturalist-2019-fgvc6",
        "iwildcam-2020-fgvc7",
        "siim-isic-melanoma-classification",
    }
    assert set(scope["exclude_tasks"]) == {"mlebench"}
    assert len(scope["exclude_tasks"]["mlebench"]) == 13
    assert set(scope["exclude_tasks"]["mlebench"]) == expected
    groups = json.loads((root / "scripts/mlebench_groups.json").read_text())["groups"]
    assert [
        len(set(groups[tier]) - expected) for tier in ("Low", "Medium", "High")
    ] == [21, 32, 9]
    report = json.loads((root / "assets/plan_analysis_summary.json").read_text())
    release = json.loads((root / "assets/release_tasks.json").read_text())
    assert report["selection"]["scope"] == scope
    assert release["scope_sha256"] == report["selection"]["scope_sha256"]
    assert release["scope"] == scope["name"]
    for family, tasks in release["tasks"].items():
        assert tasks == sorted(
            {
                row["task_id"]
                for row in report["per_task_planner"]
                if row["family"] == family
            }
        )
    assert (
        set(release["tasks"]["mlebench"])
        == {task for tasks in groups.values() for task in tasks} - expected
    )


@pytest.mark.parametrize("counter", [3, 2, 1, 4])
def test_prefiltered_mode_checks_scope_and_records_stale_counter(tmp_path, counter):
    bank, groups = fixture_bank(tmp_path)
    scope = scope_for({"mlebench": ["c"]})
    with pytest.raises(ValueError, match="prefiltered MLE bank"):
        analyze_bank(bank, groups, scope=scope, prefiltered=True)
    family = bank / "mlebench"
    for filename in ("plan_manifest.json", "audit_manifest.json"):
        p = family / filename
        data = json.loads(p.read_text())
        data["records"] = [r for r in data["records"] if r["task_id"] != "c"]
        if filename == "plan_manifest.json":
            data["task_ids"].remove("c")
        else:
            data["stats"]["n_feasible"] = counter
        p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="pinned three complexity groups"):
        analyze_bank(bank, groups, scope=scope)
    if counter < 2:
        with pytest.raises(ValueError, match="invalid pre-filter audit counter"):
            analyze_bank(bank, groups, scope=scope, prefiltered=True)
    elif counter > 3:
        with pytest.raises(ValueError, match="exceed the excluded candidate grid"):
            analyze_bank(bank, groups, scope=scope, prefiltered=True)
    else:
        report = analyze_bank(bank, groups, scope=scope, prefiltered=True)
        assert report["n_plans"] == 8
        assert report["selection"]["preexcluded_n_tasks"] == 1
        assert report["selection"]["excluded_n_tasks"] == 0
        assert report["selection"]["audit_counts_source"] == "enumerated_rows"
        assert report["family_summary"]["mlebench"]["audit_outcomes"]["infeasible"] == 2
