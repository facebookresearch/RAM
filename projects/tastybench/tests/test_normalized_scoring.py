# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest

from tastybench.cli import main
from tastybench.data import (
    BenchmarkDataset,
    load_dataset,
    prediction_input_hash,
    save_dataset,
    write_jsonl,
)
from tastybench.evaluation import (
    complete_task_dataset,
    score_generation,
    score_predictions,
)
from tastybench.schemas import (
    EXECUTOR_STEP_COUNT_VERSION,
    DatasetManifest,
    OutcomeRecord,
    Plan,
    PlanRecord,
    PredictionRecord,
    ProblemRecord,
)
from tastybench.scoring.normalization import NormalizationSpec, normalize_reward
from tastybench.scoring.task2_generation import trial_result_to_score


@pytest.mark.parametrize(
    "kind,scale,raw,refs,direction,expected",
    [
        ("leaderboard_percentile", None, 1, [0, 1, 2], True, 1 / 3),
        ("leaderboard_percentile", None, -1, [0, -1, -2], False, 1 / 3),
        ("identity_clamped01", None, 1.4, [], True, 1),
        ("identity_clamped01", None, -0.01, [], True, 0),
        ("identity_clamped01", None, 0.62, [], True, 0.62),
        ("symmetric_baseline_magnitude", 4, -4, [], True, 0),
        ("symmetric_baseline_magnitude", 4, 0, [], True, 0.5),
        ("symmetric_baseline_magnitude", 4, 2, [], True, 0.75),
        ("symmetric_baseline_magnitude", 4, 40, [], True, 1),
    ],
)
def test_normalization(kind, scale, raw, refs, direction, expected):
    assert (
        normalize_reward(
            raw,
            normalization=NormalizationSpec(kind=kind, scale=scale),
            reference_scores=refs,
            higher_is_better=direction,
        )
        == expected
    )


@pytest.mark.parametrize(
    "kind,scale",
    [
        ("unknown", None),
        ("symmetric_baseline_magnitude", None),
        ("symmetric_baseline_magnitude", -1),
        ("symmetric_baseline_magnitude", float("inf")),
        ("identity_clamped01", 2),
    ],
)
def test_invalid_registry(kind, scale):
    with pytest.raises(ValueError):
        NormalizationSpec(kind=kind, scale=scale)


def test_no_implicit_references_or_direction_fallback():
    with pytest.raises(ValueError, match="requires reference"):
        normalize_reward(0.4, normalization=NormalizationSpec())
    with pytest.raises(ValueError, match="finite"):
        normalize_reward(
            0.4, normalization=NormalizationSpec(), reference_scores=[float("nan")]
        )
    with pytest.raises(ValueError, match="higher-is-better"):
        normalize_reward(
            0.4,
            normalization=NormalizationSpec(kind="identity_clamped01"),
            higher_is_better=False,
        )


@pytest.mark.parametrize(
    "changes,expected",
    [
        (
            {
                "status": "completed",
                "normalized_reward": 0.75,
            },
            0.75,
        ),
        ({"status": "completed", "normalized_reward": 0}, 0),
        ({"status": "completed", "raw_metric_value": 0}, None),
        (
            {"status": "completed", "raw_metric_value": -1e30, "normalized_reward": 0},
            None,
        ),
        ({"status": "completed"}, None),
        ({"status": "aborted-timeout", "n_executor_steps": 0}, 0),
        ({"status": "launch-error"}, None),
        ({"status": "aborted-runtime-error", "n_executor_steps": 0}, None),
        ({"status": "aborted-runtime-error", "n_executor_steps": 1}, 0),
        ({"status": "launch-error", "n_executor_steps": 1}, 0),
        ({"status": "audit-excluded", "audit_outcome": "infeasible"}, 0),
        ({"status": "audit-excluded", "audit_outcome": "safety_flag"}, 0),
        ({"status": "audit-excluded", "audit_outcome": "auditor_error"}, None),
    ],
)
def test_score_evidence(changes, expected):
    record = OutcomeRecord(
        family="mlebench",
        task_id="example",
        planner_id="p",
        idea_index=0,
        plan_hash="test",
        **changes,
    )
    assert trial_result_to_score(record) == expected


@pytest.fixture
def v2_dataset():
    family = "mlebench"
    tasks = ["ready", "not-settled", "missing-arm"]
    problems = [
        ProblemRecord(family=family, task_id=task, instruction="Synthetic")
        for task in tasks
    ]
    plans, outcomes = [], []
    for task in tasks:
        for arm in ["arm-a"] if task == "missing-arm" else ["arm-a", "arm-b"]:
            for i in range(5):
                plan = PlanRecord(
                    family=family,
                    task_id=task,
                    planner_id=arm,
                    idea_index=i,
                    plan=Plan(
                        problem_statement="Problem",
                        proposed_method=f"attempt number {i}",
                        expected_effect="Synthetic",
                    ),
                )
                plans.append(plan)
                failed = i == 0
                infra = failed and task == "not-settled" and arm == "arm-b"
                outcomes.append(
                    OutcomeRecord(
                        family=family,
                        task_id=task,
                        planner_id=arm,
                        idea_index=i,
                        plan_hash=plan.plan_hash,
                        status=(
                            "launch-error"
                            if infra
                            else "aborted-timeout" if failed else "completed"
                        ),
                        normalized_reward=None if failed else i / 5,
                        n_executor_steps=0 if failed else 1,
                        executor_step_count_version=EXECUTOR_STEP_COUNT_VERSION,
                        normalization_registry_hash="a" * 64,
                        judge_policy_hash="j",
                        taxonomy_hash="t",
                        defaults_hash="d",
                        execution_protocol="e",
                    )
                )
    return BenchmarkDataset(
        DatasetManifest(
            schema_version="tastybench-dataset",
            dataset_version="invented",
            label_state="final",
            files={},
        ),
        problems,
        plans,
        outcomes,
    )


def test_complete_task_intersection_and_t1_t2(v2_dataset):
    source = v2_dataset
    selected = complete_task_dataset(source)
    assert [row.task_id for row in selected.problems] == ["ready"]
    generation = score_generation(source, n_bootstrap=5)
    assert generation["score_axis"] == "normalized_reward"
    assert not generation["provisional"]
    assert generation["population"]["n_source_tasks"] == 3
    assert generation["population"]["n_scored_tasks"] == 1
    assert [r["task_id"] for r in generation["population"]["excluded_tasks"]] == [
        "missing-arm",
        "not-settled",
    ]
    assert generation["population"]["source_outcome_counts"] == {
        "failure_floor": 4,
        "graded": 20,
        "infrastructure": 1,
    }
    row = generation["per_task"][0]
    assert row["score_evidence"] == {"failure_floor": 1, "graded": 4}
    assert row["max_of_n"] == 0.8
    assert row["mean_of_n"] == 0.4
    assert row["diversity_of_n"] == pytest.approx(2**0.5)
    assert generation["aggregates"][0]["metrics"]["diversity_of_n"][
        "mean"
    ] == pytest.approx(2**0.5)

    def prediction(task):
        group = ("mlebench", task, "arm-a")
        return PredictionRecord(
            family=group[0],
            task_id=group[1],
            planner_id=group[2],
            selector_id="s",
            config="pairwise-structured",
            ranking=[4, 3, 2, 1, 0],
            candidate_ids=[0, 1, 2, 3, 4],
            input_hash=prediction_input_hash(source, group),
        )

    selection = score_predictions(
        source, [prediction("ready"), prediction("not-settled")], n_bootstrap=5
    )
    assert selection["population"]["n_predictions_outside_cohort"] == 1
    assert len(selection["per_group"]) == 1
    assert selection["per_group"][0]["picked_normalized_reward"] == 0.8
    assert selection["per_group"][0]["hit_at_1"] == 1


def test_versioned_bundle_and_cli(v2_dataset, tmp_path):
    problems, plans, outcomes = (
        tmp_path / f"{key}.jsonl" for key in ("problems", "plans", "outcomes")
    )
    for path, rows in (
        (problems, v2_dataset.problems),
        (plans, v2_dataset.plans),
        (outcomes, v2_dataset.outcomes),
    ):
        write_jsonl(path, rows)
    out = tmp_path / "bundle"
    assert (
        main(
            [
                "bundle",
                "--problems",
                str(problems),
                "--plans",
                str(plans),
                "--outcomes",
                str(outcomes),
                "--label-state",
                "final",
                "--dataset-version",
                "fixture",
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    restored = load_dataset(out)
    assert restored.manifest.schema_version == "tastybench-dataset"
    assert restored.outcomes == v2_dataset.outcomes


def test_missing_normalization_never_scored_as_zero_in_diagnostics(v2_dataset):
    v2_dataset.outcomes[1].normalized_reward = None
    v2_dataset.outcomes[1].raw_metric_value = 0.38
    with pytest.raises(ValueError, match="lacks normalized_reward"):
        score_generation(v2_dataset)
    r = score_generation(v2_dataset, allow_partial=True)
    assert r["provisional"] and not r["per_task"]
    assert r["population"]["source_outcome_counts"]["missing_normalization"] == 1
    assert r["population"]["n_scored_tasks"] == 0


def test_reject_ambiguous_audit_and_mixed_normalization(v2_dataset):
    d = v2_dataset
    d.outcomes[0].normalization_registry_hash = "b" * 64
    with pytest.raises(ValueError, match="mix normalization registries"):
        score_generation(d, allow_partial=True)
    d.outcomes[0].normalization_registry_hash = "a" * 64
    d.outcomes[0].status = "audit-excluded"
    with pytest.raises(ValueError, match="explicit infeasible"):
        score_generation(d, allow_partial=True)


def test_missing_provenance_limits_diagnostics_to_provisional(v2_dataset):
    for row in v2_dataset.outcomes:
        row.normalization_registry_hash = None
        row.executor_step_count_version = None
    with pytest.raises(ValueError, match="provenance is incomplete"):
        score_generation(v2_dataset)
    report = score_generation(v2_dataset, allow_partial=True, n_bootstrap=5)
    assert report["provisional"] and not report["provenance_verified"]
    assert report["population"]["n_scored_tasks"] == 1


@pytest.mark.parametrize("audit", ["auditor_error", "safety_flag"])
def test_reject_completed_after_impossible_audit(v2_dataset, audit):
    v2_dataset.outcomes[1].audit_outcome = audit
    with pytest.raises(ValueError, match="conflicts with"):
        score_generation(v2_dataset)


def test_reject_graded_completion_with_zero_steps(v2_dataset):
    v2_dataset.outcomes[1].n_executor_steps = 0
    with pytest.raises(ValueError, match="requires executor invocations"):
        score_generation(v2_dataset)


@pytest.mark.parametrize(
    "field", ["task_fingerprint", "reference_scores_hash", "execution_settings_hash"]
)
def test_reject_inconsistent_task_provenance(v2_dataset, field):
    setattr(v2_dataset.outcomes[0], field, "a" * 64)
    setattr(v2_dataset.outcomes[1], field, "b" * 64)
    with pytest.raises(ValueError, match="mix prepared tasks"):
        score_generation(v2_dataset, allow_partial=True)


def test_unknown_step_evidence_is_reported_separately(v2_dataset):
    row = next(row for row in v2_dataset.outcomes if row.status == "launch-error")
    row.n_executor_steps = None
    r = score_generation(v2_dataset, allow_partial=True, n_bootstrap=5)
    assert r["population"]["source_outcome_counts"]["unknown_executor_steps"] == 1
    assert "infrastructure" not in r["population"]["source_outcome_counts"]
    assert r["population"]["n_scored_tasks"] == 1


def test_aborted_outcomes_cannot_carry_grades(v2_dataset):
    v2_dataset.outcomes[0].raw_metric_value = 1
    with pytest.raises(ValueError, match="failed outcomes cannot supply grader scores"):
        score_generation(v2_dataset)


def test_declared_zero_plan_tasks_and_omitted_predictions(v2_dataset):
    d = v2_dataset
    d.problems.append(
        ProblemRecord(family="mlebench", task_id="no-plans", instruction="Synthetic")
    )
    generation = score_generation(d, n_bootstrap=5)
    assert generation["population"]["n_source_tasks"] == 4
    assert generation["population"]["n_partial_tasks"] == 2
    assert generation["population"]["n_zero_score_coverage_tasks"] == 1
    assert {t["task_id"] for t in generation["population"]["excluded_tasks"]} == {
        "no-plans",
        "missing-arm",
        "not-settled",
    }
    p = PredictionRecord(
        family="mlebench",
        task_id="not-settled",
        planner_id="arm-a",
        selector_id="s",
        config="pairwise-structured",
        ranking=[4, 3, 2, 1, 0],
        candidate_ids=[0, 1, 2, 3, 4],
        input_hash="stale",
    )
    with pytest.raises(ValueError, match="fingerprint"):
        score_predictions(d, [p])
    p.input_hash = prediction_input_hash(d, p.group_key)
    with pytest.raises(ValueError, match="no selections on complete"):
        score_predictions(d, [p])
    r = score_predictions(d, [p], allow_partial=True)
    assert (
        r["provisional"] and not r["prediction_inputs_verified"] and not r["per_group"]
    )


@pytest.mark.parametrize("steps", [0, None, 3])
def test_verifier_infrastructure_does_not_become_a_post_step_floor(v2_dataset, steps):
    row = v2_dataset.outcomes[0]
    row.status = "verifier-error"
    row.n_executor_steps = steps
    if steps:
        report = score_generation(v2_dataset, allow_partial=True)
        assert report["population"]["source_outcome_counts"]["verifier_error"] == 1
        assert report["population"]["n_scored_tasks"] == 0
    else:
        with pytest.raises(
            ValueError, match="verifier error requires a reviewed execution"
        ):
            score_generation(v2_dataset, allow_partial=True)
