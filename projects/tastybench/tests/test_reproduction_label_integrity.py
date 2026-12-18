# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pytest

from examples.reproduction_fixture import fixture
from tastybench.evaluation import score_generation, score_predictions
from tastybench.scoring.task2_generation import (
    normalized_outcome,
    trial_result_to_score,
)


@pytest.fixture
def authored():
    dataset, predictions, _ = fixture()
    return dataset, predictions


def test_completed_raw_metric_without_normalization_cannot_be_scored_as_zero(authored):
    dataset, predictions = authored
    row = dataset.outcomes[1]
    assert row.status == "completed" and row.raw_metric_value is not None
    row.normalized_reward = None
    for score in (
        lambda: score_generation(dataset),
        lambda: score_predictions(dataset, predictions),
    ):
        with pytest.raises(ValueError, match="normalized_reward"):
            score()
    report = score_generation(dataset, allow_partial=True, n_bootstrap=10)
    assert report["provisional"]
    assert report["population"]["source_outcome_counts"]["missing_normalization"] == 1
    assert row.task_id not in {
        entry["task_id"]
        for entry in report["per_task"]
        if entry["family"] == row.family
    }


@pytest.mark.parametrize("kind", ["submission_missing", "invalid_submission"])
def test_measured_zero_and_assigned_floors_have_distinct_evidence(authored, kind):
    dataset, _ = authored
    row = dataset.outcomes[1]
    row.normalized_reward = 0.0
    ungraded = dataset.outcomes[2]
    ungraded.normalized_reward = None
    ungraded.raw_metric_value = None
    ungraded.submission_failure = kind
    result = score_generation(dataset, n_bootstrap=10)
    assert not result["provisional"]
    evidence = result["per_task"][0]["score_evidence"]
    assert evidence == {"failure_floor": 1, "graded": 3, "submission_floor": 1}
    assert normalized_outcome(row) == (0.0, "graded")
    assert normalized_outcome(dataset.outcomes[0]) == (0.0, "failure_floor")
    assert normalized_outcome(ungraded) == (0.0, "submission_floor")


def test_completed_without_grading_or_fault_evidence_is_not_a_floor(authored):
    dataset, predictions = authored
    row = dataset.outcomes[1]
    row.raw_metric_value = row.normalized_reward = None
    assert normalized_outcome(row) == (None, "missing_normalization")
    for score in (
        lambda **kw: score_generation(dataset, **kw),
        lambda **kw: score_predictions(dataset, predictions, **kw),
    ):
        with pytest.raises(ValueError, match="normalized_reward"):
            score(n_bootstrap=10)
        report = score(allow_partial=True, n_bootstrap=10)
        assert report["provisional"]
        assert (
            report["population"]["source_outcome_counts"]["missing_normalization"] == 1
        )
        assert {"family": row.family, "task_id": row.task_id} in report["population"][
            "excluded_tasks"
        ]


@pytest.mark.parametrize(
    "conflict",
    [
        {"normalized_reward": 0.0},
        {"raw_metric_value": -1e30},
        {"status": "verifier-error"},
        {"n_executor_steps": 0},
        {"n_executor_steps": None},
        {"audit_outcome": "infeasible"},
    ],
)
def test_submission_failure_cannot_override_grade_or_execution_evidence(
    authored, conflict
):
    dataset, _ = authored
    row = dataset.outcomes[1].model_copy(
        update={
            "normalized_reward": None,
            "raw_metric_value": None,
            "submission_failure": "invalid_submission",
            **conflict,
        },
    )
    with pytest.raises(ValueError, match="submission failure requires"):
        normalized_outcome(row)


def test_auditor_errors_exclude_task_instead_of_becoming_plan_zero(authored):
    dataset, _ = authored
    row = dataset.outcomes[0]
    row.audit_outcome = "auditor_error"
    assert trial_result_to_score(row) is None
    report = score_generation(dataset, n_bootstrap=10)
    assert report["population"]["source_outcome_counts"]["audit_error"] == 1
    assert {"family": row.family, "task_id": row.task_id} in report["population"][
        "excluded_tasks"
    ]
