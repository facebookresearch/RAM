# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import analyze_task2_results as adapter
from tastybench.schemas import Plan


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def mutate(path, action):
    value = json.loads(path.read_bytes())
    action(value)
    write(path, value)


@pytest.fixture
def saved(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "synthetic-scoring-snapshot"
    bank = tmp_path / "bank"
    monkeypatch.setattr(
        adapter,
        "FAMILIES",
        {key: (label, 1) for key, (label, _) in adapter.FAMILIES.items()},
    )
    task = "not-for-export"
    policy = "a" * 40
    stamps = {"started_at": "2026-01-01T00:00:00Z", "ended_at": "2026-01-01T01:00:00Z"}
    # Independently computed: [0, 0, 1, 0, 0], [A,A,B,B,zero] unit trigrams.
    metrics = {
        "max_of_n": 1.0,
        "mean_of_n": 0.2,
        "stdev_of_n": 0.4,
        "diversity_of_n": (4 * math.sqrt(2) + 4) / 10,
    }
    for family in adapter.FAMILIES:
        canonical, results = bank / family, run / family
        fleet, plans, audits, scores = [], [], [], {}
        for planner in adapter.PLANNERS:
            scores[planner] = {
                "planner_id": planner,
                "iteration": 0,
                "per_problem": {task: {"problem_id": task, "n": 5, **metrics}},
                "aggregates": {"mean_" + key: val for key, val in metrics.items()},
            }
            for index, (method, outcome, value, steps) in enumerate(
                [
                    ("ALPHA beta gamma", "audit-excluded", None, 0),
                    ("alpha  beta gamma", "completed", 0.0, 1),
                    ("delta epsilon zeta", "completed", 1.0, 3),
                    ("DELTA epsilon zeta", "aborted-timeout", None, 0),
                    ("empty vector", "aborted-runtime-error", None, 1),
                ]
            ):
                plan = Plan(
                    problem_statement="PRIVATE_PROBLEM_BODY",
                    proposed_method=method,
                    steps=["PRIVATE_STEP"],
                    expected_effect="PRIVATE_EFFECT",
                )
                identity = {
                    "planner_slot": planner,
                    "task_id": task,
                    "idea_index": index,
                    "plan_hash": plan.hash(),
                }
                plan_path = Path("plans", planner, task, f"idea_{index}.json")
                trial_path = (
                    f"trials/{planner}/{task}/{index}.trial.json" if index else None
                )
                audit = "feasible" if index else "infeasible"
                write(canonical / plan_path, plan.model_dump())
                plans.append({**identity, "outcome": "ok", "plan_path": str(plan_path)})
                audits.append(
                    {
                        **identity,
                        "outcome": audit,
                        "plan_path": str(plan_path),
                        "reasons": ["PRIVATE_AUDIT"],
                    }
                )
                results_fields = {
                    "n_executor_steps": steps,
                    "raw_metric_value": value,
                    "normalized_reward": value,
                    "metric_kind": None,
                }
                fleet.append(
                    {
                        **identity,
                        **stamps,
                        **results_fields,
                        "trial_json_path": trial_path,
                        "outcome": outcome,
                        "audit_outcome": audit,
                    }
                )
                if trial_path:
                    trial_fields = dict(results_fields)
                    if value is None:
                        trial_fields.pop("normalized_reward")  # optional on aborts
                    write(
                        canonical / trial_path,
                        {
                            **stamps,
                            **trial_fields,
                            "status": outcome,
                            "plan_hash": plan.hash(),
                            "plan": plan.model_dump(),
                            "planner_id": planner,
                            "task_id": task,
                            "problem_id": task,
                            "idea_index": index,
                            "judge_policy_name": "fixture_plan_fidelity_v1",
                            "judge_policy_hash": policy,
                        },
                    )
        write(
            canonical / "fleet_manifest.json",
            {
                "ended_at": stamps["ended_at"],
                "task_population": [task],
                "records": fleet,
                "judge_policy_name": "fixture_plan_fidelity_v1",
                "judge_policy_hash": policy,
            },
        )
        write(
            canonical / "plan_manifest.json",
            {
                "benchmark": family,
                "ended_at": stamps["ended_at"],
                "task_ids": [task],
                "n_ideas_per_task": 5,
                "records": plans,
            },
        )
        write(
            canonical / "audit_manifest.json",
            {"benchmark": family, "ended_at": stamps["ended_at"], "records": audits},
        )
        write(results / "fleet_manifest.json", {"records": fleet})
        write(
            results / "score_task2.json",
            {
                "fleet_manifest_path": f"runs/{run.name}/{family}/fleet_manifest.json",
                "n_trials_considered": 25,
                "planners": scores,
            },
        )
        (results / "plans").symlink_to(canonical / "plans", target_is_directory=True)
    return run, bank


def test_exact_family_replay_sanitizes_and_ignores_cwd(saved, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = adapter.analyze(*saved)
    coverage = {
        "n_initial_audit_passed": 20,
        "n_initial_audit_excluded": 5,
        "n_marked_completed": 10,
        "n_completed_with_measured_reward": 10,  # includes five measured zeros
        "n_grading_failure_zero_labels": 0,
        "n_submission_failure_floor": 0,
        "n_post_audit_failure_floor": 10,
        "n_post_audit_timeout_floor": 5,
        "n_post_audit_other_failure_floor": 5,
        "n_failure_floor_total": 15,
    }
    assert all(
        row["execution_coverage"] == coverage for row in report["families"].values()
    )
    assert report["totals"] == {
        "n_tasks": 3,
        "n_candidates": 75,
        "n_scored": 75,
        "n_canonical_trials_checked": 60,
        "n_audit_exclusions_without_trial": 15,
        "execution_coverage": {name: 3 * value for name, value in coverage.items()},
    }
    arm = report["families"]["mlgym"]["by_planner"][0]
    assert arm["mean_max_of_n"] == 1.0
    assert arm["mean_mean_of_n"] == 0.2
    assert arm["mean_stdev_of_n"] == 0.4
    assert arm["mean_diversity_of_n"] == pytest.approx((4 * math.sqrt(2) + 4) / 10)
    assert arm["scoring_disposition"] == {
        "normalized_reward": 2,
        "audit_floor": 1,
        "timeout_floor": 1,
        "started_error_floor": 1,
    }
    assert (
        report["input_inventory_sha256"]
        == adapter.analyze(*saved)["input_inventory_sha256"]
    )
    serialized = json.dumps(report)
    assert not any(
        token in serialized
        for token in (
            "not-for-export",
            "PRIVATE_",
            str(tmp_path),
            "gpt_5_6_sol",
            "plan_hash",
            "per_problem",
        )
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("plan_hash", "b" * 40),
        ("outcome", "aborted-timeout"),
        ("n_executor_steps", True),
        ("n_executor_steps", 19),
        ("normalized_reward", 0.75),
        ("raw_metric_value", 0.75),
        ("trial_json_path", "../foreign.json"),
        ("ended_at", "stale"),
    ],
)
def test_material_fleet_changes_fail(saved, field, value):
    path = saved[0] / "mlgym/fleet_manifest.json"
    mutate(path, lambda d: d["records"][1].__setitem__(field, value))
    with pytest.raises(ValueError):
        adapter.analyze(*saved)


@pytest.mark.parametrize(
    "location",
    [
        "duplicate",
        "missing",
        "foreign_identity",
        "plan_hash",
        "audit_label",
        "trial_status",
        "trial_plan",
        "trial_policy",
        "trial_steps",
        "trial_normalization_missing",
        "trial_missing",
    ],
)
def test_bank_candidate_and_trial_integrity(saved, location):
    bank = saved[1] / "mlgym"
    if location in {"duplicate", "missing", "foreign_identity"}:

        def break_grid(d):
            rows = d["records"]
            if location == "duplicate":
                rows.append(copy.deepcopy(rows[0]))
            elif location == "missing":
                rows.pop()
            else:
                rows[0]["task_id"] = "other-task"

        mutate(bank / "plan_manifest.json", break_grid)
    elif location == "plan_hash":
        mutate(
            bank / "plans/gpt_5_6_sol/not-for-export/idea_1.json",
            lambda d: d.__setitem__("proposed_method", "changed method content"),
        )
    elif location == "audit_label":
        mutate(
            bank / "audit_manifest.json",
            lambda d: d["records"][1].__setitem__("outcome", "infeasible"),
        )
    else:
        trial = bank / "trials/gpt_5_6_sol/not-for-export/1.trial.json"
        if location == "trial_missing":
            trial.unlink()
        else:

            def change_trial(d):
                if location == "trial_plan":
                    d["plan"]["proposed_method"] = "a different method"
                elif location == "trial_normalization_missing":
                    d.pop("normalized_reward")
                else:
                    field, value = {
                        "trial_status": ("status", "aborted-timeout"),
                        "trial_policy": ("judge_policy_hash", "b" * 40),
                        "trial_steps": ("n_executor_steps", 3),
                    }[location]
                    d[field] = value

            mutate(trial, change_trial)
    with pytest.raises((ValueError, OSError)):
        adapter.analyze(*saved)


@pytest.mark.parametrize(
    "change",
    [
        "foreign_fleet",
        "parent_traversal",
        "wrong_num",
        "wrong_n",
        "bad_task",
        "bad_mean",
        "bad_diversity",
        "bad_aggregate",
        "bool",
        "nan",
    ],
)
def test_saved_reference_must_match_every_score_and_population(saved, change):
    path = saved[0] / "mlgym/score_task2.json"

    def break_reference(d):
        arm = d["planners"]["gpt_5_6_sol"]
        problem = arm["per_problem"]["not-for-export"]
        if change == "foreign_fleet":
            d["fleet_manifest_path"] = d["fleet_manifest_path"].replace(
                "/mlgym/", "/airsbench/"
            )
        elif change == "parent_traversal":
            d["fleet_manifest_path"] = "../" + d["fleet_manifest_path"]
        elif change == "wrong_num":
            d["n_trials_considered"] = 24
        elif change == "wrong_n":
            problem["n"] = 4
        elif change == "bad_task":
            problem["problem_id"] = "other-task"
        elif change == "bad_aggregate":
            arm["aggregates"]["mean_stdev_of_n"] = 0.5
        else:
            field, value = {
                "bad_mean": ("mean_of_n", 0.4),
                "bad_diversity": ("diversity_of_n", 1),
                "bool": ("max_of_n", True),
                "nan": ("max_of_n", float("nan")),
            }[change]
            problem[field] = value

    mutate(path, break_reference)
    with pytest.raises(ValueError):
        adapter.analyze(*saved)


def test_foreign_plan_link_and_unexpected_snapshot_trial_rejected(saved):
    run, bank = saved
    link = run / "mlgym/plans"
    link.unlink()
    link.symlink_to(bank / "airsbench/plans", target_is_directory=True)
    with pytest.raises(ValueError, match="link"):
        adapter.analyze(*saved)
    link.unlink()
    link.symlink_to(bank / "mlgym/plans", target_is_directory=True)
    write(run / "mlgym/trials/gpt_5_6_sol/not-for-export/1.trial.json", {})
    with pytest.raises(ValueError, match="unexpected trial"):
        adapter.analyze(*saved)


def test_files_must_remain_stable_and_no_outputs_on_failed_render_validation(
    saved, tmp_path, monkeypatch
):
    run, bank = saved
    output = tmp_path / "output"

    def mutate_after_read(_report, _output):
        path = run / "mlgym/score_task2.json"
        path.write_bytes(path.read_bytes() + b" ")

    monkeypatch.setattr(adapter, "render", mutate_after_read)
    with pytest.raises(SystemExit) as result:
        adapter.main(
            ["--run-dir", str(run), "--bank", str(bank), "--output-dir", str(output)]
        )
    assert result.value.code == 2 and not output.exists()


def test_cli_output_guards_and_no_plot(saved, tmp_path):
    run, bank = saved
    base = ["--run-dir", str(run), "--bank", str(bank), "--no-plot", "--output-dir"]
    output = tmp_path / "output"
    assert adapter.main(base + [str(output)]) == 0
    assert [p.name for p in output.iterdir()] == ["task2_summary.json"]
    for invalid in (output, bank / "new-output", run / "new-output"):
        with pytest.raises(SystemExit):
            adapter.main(base + [str(invalid)])


def test_render_four_metric_panels(saved, tmp_path):
    pytest.importorskip("matplotlib")
    adapter.render(adapter.analyze(*saved), tmp_path)
    assert (tmp_path / "task2_results.png").read_bytes().startswith(b"\x89PNG")
    assert "Lexical diversity (word trigrams)" in (
        tmp_path / "task2_results.svg"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "raw", [b'{"key": 1, "key": 2}', b'{"key": 1e999}', b'{"key": NaN}']
)
def test_strict_json(raw):
    with pytest.raises(ValueError):
        adapter._json(raw)


def test_model_free_import():
    script = Path(__file__).resolve().parents[1] / "scripts/analyze_task2_results.py"
    code = (
        "import runpy, sys; runpy.run_path(sys.argv[1]); "
        "assert not {'harbor', 'matplotlib', 'tastybench.providers'} & sys.modules.keys()"
    )
    subprocess.run(
        [sys.executable, "-I", "-c", code, str(script)], check=True, timeout=20
    )


def test_none_coverage_and_no_reward_zero_substitution():
    base = {
        "outcome": "completed",
        "audit_outcome": "feasible",
        "n_executor_steps": 1,
        "raw_metric_value": 0.1,
        "normalized_reward": None,
    }
    assert adapter._score(base) == (None, "normalization_gap")
    assert adapter._score({**base, "raw_metric_value": None}) == (
        0.0,
        "completed_ungraded_floor",
    )
    assert adapter._score(
        {
            **base,
            "raw_metric_value": None,
            "outcome": "launch-error",
            "n_executor_steps": 0,
        }
    ) == (None, "infrastructure_excluded")
    assert adapter._problem([(None, "alpha beta gamma")]) == {
        "n": 1,
        **dict.fromkeys(adapter.METRICS),
    }
    assert (
        adapter._problem([(1, "alpha beta gamma"), (None, "other unrelated method")])[
            "diversity_of_n"
        ]
        is None
    )


def test_grading_failure_zero_is_not_counted_as_measured(saved):
    run, bank = saved
    for root in (run, bank):
        path = root / "mlebench/fleet_manifest.json"
        mutate(
            path, lambda payload: payload["records"][1].update(raw_metric_value=-1e30)
        )
    row = json.loads((bank / "mlebench/fleet_manifest.json").read_bytes())["records"][1]
    mutate(
        bank / "mlebench" / row["trial_json_path"],
        lambda trial: trial.update(raw_metric_value=-1e30),
    )
    report = adapter.analyze(*saved)
    coverage = report["families"]["mlebench"]["execution_coverage"]
    assert coverage["n_marked_completed"] == 10
    assert coverage["n_completed_with_measured_reward"] == 9
    assert coverage["n_grading_failure_zero_labels"] == 1
    assert coverage["n_failure_floor_total"] == 15
    assert report["families"]["mlebench"]["by_planner"][0]["mean_mean_of_n"] == 0.2


def test_optional_fleet_task_header_does_not_replace_exact_join(saved):
    run, bank = saved
    path = bank / "mlebench/fleet_manifest.json"
    mutate(path, lambda doc: doc.pop("task_population"))
    assert adapter.analyze(run, bank)["families"]["mlebench"]["n_scored"] == 25
    mutate(path, lambda doc: doc["records"].pop())
    with pytest.raises(ValueError, match="exact five-planner/five-candidate"):
        adapter.analyze(run, bank)


@pytest.mark.parametrize(
    "receipt", ["agent: invalid_submission", "harness: nonfinite_score"]
)
def test_completed_submission_floor_requires_canonical_agreement(saved, receipt):
    run, bank = saved
    for root in (run, bank):

        def change_fleet(doc):
            doc["records"][1].update(raw_metric_value=None, normalized_reward=None)
            if root == bank:
                doc["records"][1]["grading_failure"] = receipt

        mutate(root / "mlebench/fleet_manifest.json", change_fleet)
    row = json.loads((bank / "mlebench/fleet_manifest.json").read_bytes())["records"][1]
    mutate(
        bank / "mlebench" / row["trial_json_path"],
        lambda trial: trial.update(
            raw_metric_value=None, normalized_reward=None, grading_failure=receipt
        ),
    )
    if "harness" in receipt:
        with pytest.raises(ValueError, match="confirmed submission-fault evidence"):
            adapter.analyze(*saved)
    else:
        coverage = adapter.analyze(*saved)["families"]["mlebench"]["execution_coverage"]
        assert coverage["n_submission_failure_floor"] == 1
        assert coverage["n_completed_with_measured_reward"] == 9
        assert coverage["n_failure_floor_total"] == 16
