# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import math

import pytest

from examples.reproduction_fixture import fixture
from examples.reproduction_fixture import main as fixture_main
from tastybench import reproduction
from tastybench.data import BenchmarkDataset, load_dataset, prediction_input_hash
from tastybench.reproduction import (
    METRIC_DEFINITION,
    REFERENCE_SCHEMA,
    main,
    predictions_hash,
    reference_hash,
    reproduce,
    source_dataset_hash,
)


@pytest.fixture
def frozen():
    return fixture(n_bootstrap=20)


def reseal(reference):
    reference["reference_hash"] = reference_hash(reference)
    return reference


def run(frozen, **options):
    dataset, predictions, reference = frozen
    kwargs = dict(predictions=predictions, reference=reference, n_bootstrap=20)
    return reproduce(dataset, **(kwargs | options))


def test_fixture_reproduces_independent_values_evidence_and_complete_cohort(
    frozen,
):
    dataset, predictions, reference = frozen
    report = run(frozen)
    assert (
        report["verdict"] == report["t1"]["status"] == report["t2"]["status"] == "pass"
    )
    assert report["schema_version"] == "tastybench-reproduction-report"
    assert report["bundle_schema_version"] == "tastybench-dataset"
    assert report["metric_definition"] == METRIC_DEFINITION
    assert report["score_axis"] == "normalized_reward"
    assert (
        report["source_dataset_hash"]
        == source_dataset_hash(dataset)
        != report["scored_dataset_hash"]
    )
    assert report["scored_dataset_hash"] == reference["scored_dataset_hash"]
    assert report["predictions_hash"] == predictions_hash(predictions)
    population = report["population"]
    assert population["scored_tasks"] == reference["scored_tasks"]
    assert population["excluded_tasks"] == [
        {"family": "synthetic-alpha", "task_id": "task-incomplete"}
    ]
    assert population["n_source_tasks"] == 5
    assert population["n_scored_tasks"] == 4
    assert population["n_source_plans"] == 25
    assert population["n_scored_plans"] == 20
    assert report["t1"]["coverage"]["n_required"] == 8
    assert report["t1"]["coverage"]["complete"]
    assert report["t1"]["projection"]["per_group"][0]["picked_normalized_reward"] == 1.0
    assert (
        report["t2"]["actual"]["population"]["source_outcome_counts"]["infrastructure"]
        == 1
    )
    row = report["t2"]["projection"]["per_task"][0]
    assert row["score_evidence"] == {"graded": 4, "failure_floor": 1}
    assert row["graded_ids"] == [0, 1, 2, 3, 4]
    assert row["mean_of_n"] == 0.5
    assert row["stdev_of_n"] == pytest.approx(1 / math.sqrt(8))
    assert row["diversity_of_n"] == pytest.approx(math.sqrt(2))
    estimate = report["t2"]["projection"]["aggregates"][0]["metrics"]["diversity_of_n"]
    assert estimate["n_tasks"] == 2
    assert estimate["ci95"] == pytest.approx([math.sqrt(2)] * 2)


def test_fixture_population_and_expectations_do_not_call_the_evaluator(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail(
            "fixture must not derive expected metrics or cohort using the evaluator"
        )

    for function in ("complete_task_dataset", "score_generation", "score_predictions"):
        monkeypatch.setattr(reproduction, function, unexpected)
    dataset, predictions, reference = fixture()
    assert len(dataset.plans) == 25 and len(predictions) == 8
    assert reference["origin"] == "independent-manual"
    assert reference["expected"]["t2"]["per_task"][0]["diversity_of_n"] == math.sqrt(2)


@pytest.mark.parametrize(
    "field",
    ["schema_version", "metric_definition", "score_axis", "bundle_schema_version"],
)
def test_reference_semantic_discriminators_are_strict(frozen, field):
    reference = frozen[2]
    reference[field] = "unsupported-or-wrong"
    with pytest.raises(ValueError, match="reference schema"):
        run(frozen, reference=reseal(reference))


@pytest.mark.parametrize(
    "field",
    ["source_dataset_hash", "scored_dataset_hash", "predictions_hash", "scored_tasks"],
)
def test_reference_binds_entire_dataset_predictions_and_actual_cohort(frozen, field):
    reference = frozen[2]
    reference[field] = reference[field][:-1] if field == "scored_tasks" else "0" * 64
    report = run(frozen, reference=reseal(reference))
    assert report["verdict"] == "fail"
    assert report["binding_differences"] == [field]


def test_changing_excluded_task_still_breaks_full_source_binding(frozen):
    dataset, _, reference = frozen
    problem = next(row for row in dataset.problems if row.task_id == "task-incomplete")
    problem.instruction += " Still excluded, but changed source."
    report = run(frozen)
    assert report["verdict"] == "fail"
    assert report["binding_differences"] == ["source_dataset_hash"]
    assert report["scored_dataset_hash"] == reference["scored_dataset_hash"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("normalized_reward", 0.375),
        ("n_executor_steps", 2),
        ("audit_outcome", "feasible"),
        ("raw_metric_value", 0.375),
    ],
)
def test_hash_binds_new_scoring_evidence(frozen, field, value):
    dataset, _, _ = frozen
    before = source_dataset_hash(dataset)
    row = next(row for row in dataset.outcomes if row.status == "completed")
    setattr(row, field, value)
    assert source_dataset_hash(dataset) != before
    report = run(frozen)
    assert report["verdict"] == "fail"
    assert set(report["binding_differences"]) == {
        "source_dataset_hash",
        "scored_dataset_hash",
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("normalized_reward", float("nan")),
        ("normalized_reward", True),
        ("normalized_reward", "0.5"),
        ("n_executor_steps", True),
        ("n_executor_steps", -1),
    ],
)
def test_mutated_evidence_fails_closed_before_json_roundtrip(frozen, field, value):
    dataset = frozen[0]
    setattr(
        next(row for row in dataset.outcomes if row.status == "completed"), field, value
    )
    with pytest.raises(ValueError):
        run(frozen)


def test_missing_normalization_blocks_even_when_bad_task_already_excluded(
    frozen, monkeypatch
):
    dataset = frozen[0]
    row = next(
        row
        for row in dataset.outcomes
        if row.task_id == "task-incomplete" and row.status == "completed"
    )
    row.normalized_reward = None
    assert row.raw_metric_value is not None

    def unexpected(*args, **kwargs):
        pytest.fail("strict replay cannot certify a hidden normalization gap")

    monkeypatch.setattr(reproduction, "score_generation", unexpected)
    monkeypatch.setattr(reproduction, "score_predictions", unexpected)
    with pytest.raises(ValueError, match="lack normalized_reward"):
        run(frozen, reference=None)
    report = run(frozen, reference=None, allow_partial=True)
    assert report["verdict"] == "blocked" and report["provisional"]
    assert report["missing_normalized_labels"] == [list(row.key)]
    assert report["population"]["n_scored_tasks"] == 4
    assert report["t1"]["actual"] is report["t2"]["actual"] is None


def test_empty_complete_cohort_explicitly_blocks_without_scoring(frozen, monkeypatch):
    dataset = frozen[0]
    for row in dataset.outcomes:
        if row.idea_index == 0:
            row.status = "launch-error"
            row.n_executor_steps = 0
            row.audit_outcome = None
    monkeypatch.setattr(
        reproduction,
        "score_generation",
        lambda *args, **kwargs: pytest.fail("empty cohort must not score"),
    )
    report = run(frozen, reference=None)
    assert report["verdict"] == "blocked" and report["provisional"]
    assert report["population"]["n_scored_tasks"] == 0
    assert report["population"]["n_excluded_tasks"] == 5
    assert "no complete tasks" in report["t2"]["reasons"][0]


def test_pending_source_with_no_outcomes_reports_empty_cohort(frozen):
    dataset, _, _ = frozen
    dataset.manifest.label_state = "pending"
    dataset.outcomes.clear()
    report = run(frozen, predictions=None, reference=None)
    assert report["verdict"] == "blocked"
    assert report["population"]["n_scored_plans"] == 0
    assert "no complete tasks" in report["t2"]["reasons"][0]


def test_replay_refuses_mixed_registry_in_an_excluded_task(frozen):
    dataset, _, _ = frozen
    bad = next(row for row in dataset.outcomes if row.task_id == "task-incomplete")
    bad.normalization_registry_hash = "3" * 64
    with pytest.raises(ValueError, match="mix normalization registries"):
        run(frozen, reference=None, allow_partial=True)


def test_t2_cannot_silently_omit_a_scored_group(frozen, monkeypatch):
    scorer = reproduction.score_generation

    def omit_group(*args, **kwargs):
        actual = scorer(*args, **kwargs)
        actual["per_task"].pop()
        return actual

    monkeypatch.setattr(reproduction, "score_generation", omit_group)
    with pytest.raises(ValueError, match="omitted complete-task groups"):
        run(frozen)


def test_prediction_outside_complete_cohort_is_not_silently_filtered(frozen):
    dataset, predictions, reference = frozen
    outside = predictions[0].model_copy(update={"task_id": "task-incomplete"})
    outside.input_hash = prediction_input_hash(
        dataset, outside.group_key, outside.candidate_ids
    )
    supplied = [*predictions, outside]
    reference["predictions_hash"] = predictions_hash(supplied)
    with pytest.raises(ValueError, match="outside the scored complete-task cohort"):
        run(frozen, predictions=supplied, reference=reseal(reference))


@pytest.mark.parametrize(
    "change,error",
    [
        ("stale_input", "input fingerprint"),
        ("missing_input", "no input binding"),
        ("candidate_subset", "candidate set"),
        ("missing_order", "presentation order"),
        ("incomplete_order", "presentation order"),
        ("duplicate", "duplicate prediction"),
    ],
)
def test_prediction_bindings_and_order_coverage_fail_closed(frozen, change, error):
    dataset, predictions, reference = frozen
    row = predictions[0]
    if change == "stale_input":
        row.input_hash = "0" * 64
    elif change == "missing_input":
        row.input_hash = ""
    elif change == "candidate_subset":
        row.candidate_ids = [0, 1, 2, 3]
        row.input_hash = prediction_input_hash(
            dataset, row.group_key, row.candidate_ids
        )
    elif change == "missing_order":
        row.presentation_order = []
    elif change == "incomplete_order":
        row.presentation_order = [0, 1, 2, 3]
    else:
        predictions.append(row)
    reference["predictions_hash"] = predictions_hash(predictions)
    with pytest.raises(ValueError, match=error):
        run(frozen, reference=reseal(reference))


def test_resealed_partial_order_population_still_blocks(frozen):
    _, predictions, reference = frozen
    predictions.pop()
    reference["predictions_hash"] = predictions_hash(predictions)
    report = run(frozen, reference=reseal(reference))
    assert report["t1"]["status"] == "blocked"
    assert report["t1"]["coverage"]["missing_predictions"]
    assert report["verdict"] == "blocked"


@pytest.mark.parametrize(
    "field",
    ["normalization_registry_hash", "n_executor_steps", "executor_step_count_version"],
)
def test_missing_provenance_is_only_provisional(frozen, field):
    dataset, _, reference = frozen
    for row in dataset.outcomes:
        setattr(row, field, None)
    selected = BenchmarkDataset(
        dataset.manifest,
        *(
            [row for row in rows if row.task_id != "task-incomplete"]
            for rows in (dataset.problems, dataset.plans, dataset.outcomes)
        ),
    )
    reference.update(
        source_dataset_hash=source_dataset_hash(dataset),
        scored_dataset_hash=source_dataset_hash(selected),
    )
    with pytest.raises(ValueError, match="provenance"):
        run(frozen, reference=reseal(reference))
    report = run(frozen, allow_partial=True)
    assert report["provisional"] and report["verdict"] == "unverified"
    for task in ("t1", "t2"):
        assert report[task]["comparison_status"] == "match"
        assert report[task]["status"] == "unverified"


def test_partial_flag_never_certifies_even_when_all_inputs_match(frozen):
    report = run(frozen, allow_partial=True)
    assert report["provisional"] and report["verdict"] == "unverified"


@pytest.mark.parametrize(
    "change",
    [
        "wrong_t1_metric",
        "omit_diversity",
        "bad_evidence",
        "no_predictions_hash",
        "duplicate_scope",
    ],
)
def test_reference_requires_axis_specific_metrics_and_explicit_population(
    frozen, change
):
    reference = frozen[2]
    t1 = reference["expected"]["t1"]
    t2 = reference["expected"]["t2"]
    if change == "wrong_t1_metric":
        row = t1["per_group"][0]
        row["picked_raw_metric"] = row.pop("picked_normalized_reward")
    elif change == "omit_diversity":
        del t2["aggregates"][0]["metrics"]["diversity_of_n"]
    elif change == "bad_evidence":
        t2["per_task"][0]["score_evidence"]["graded"] = 5
    elif change == "no_predictions_hash":
        reference["predictions_hash"] = None
    else:
        reference["scored_tasks"].append(reference["scored_tasks"][0])
    with pytest.raises(ValueError, match="reference schema"):
        run(frozen, reference=reseal(reference))


def test_resealed_numeric_or_evidence_mismatch_is_not_a_pass(frozen):
    reference = frozen[2]
    row = reference["expected"]["t2"]["per_task"][0]
    row["score_evidence"] = {"graded": 3, "failure_floor": 2}
    row["diversity_of_n"] = 1.25
    report = run(frozen, reference=reseal(reference))
    assert report["verdict"] == "fail" and report["t2"]["status"] == "fail"
    differences = report["t2"]["differences"]
    assert any("diversity_of_n" in diff["path"] for diff in differences)
    assert any("score_evidence" in diff["path"] for diff in differences)


def test_cli_fixture_and_replay_verify_external_pin(tmp_path):
    root = tmp_path / "fixture"
    assert fixture_main([str(root)]) == 0
    reference_path = root / "reference.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    assert reference["schema_version"] == REFERENCE_SCHEMA
    dataset = load_dataset(root / "dataset")
    assert source_dataset_hash(dataset) == reference["source_dataset_hash"]
    out = tmp_path / "replayed.json"
    args = [
        "--dataset",
        str(root / "dataset"),
        "--predictions",
        str(root / "predictions.jsonl"),
        "--reference",
        str(reference_path),
        "--reference-sha256",
        reference["reference_hash"],
        "--output",
        str(out),
    ]
    assert main(args) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["verdict"] == "pass"
    assert report["reference_trust"] == "externally pinned reference_hash verified"
    reference["expected"]["t2"]["per_task"][0]["mean_of_n"] = 0.75
    reference_path.write_text(json.dumps(reseal(reference)), encoding="utf-8")
    args[-1] = str(tmp_path / "bad-pin.json")
    assert main(args) == 2
    assert not (tmp_path / "bad-pin.json").exists()
