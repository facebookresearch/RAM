# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import subprocess
import sys

import pytest

from examples.reproduction_fixture import fixture, write_fixture
from tastybench import reproduction
from tastybench.data import BenchmarkDataset
from tastybench.reproduction import (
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


def test_manual_fixture_reproduces_task_metrics_population_means_and_ci(frozen):
    dataset, predictions, reference = frozen
    report = reproduce(
        dataset, predictions=predictions, reference=reference, n_bootstrap=20
    )
    assert report["verdict"] == "pass"
    assert report["t1"]["status"] == report["t2"]["status"] == "pass"
    assert report["t1"]["coverage"]["complete"]
    assert len(report["t1"]["projection"]["per_group"]) == 8
    assert report["t1"]["projection"]["aggregates"][0]["n_predictions"] == 4
    alpha, beta = report["t2"]["projection"]["aggregates"]
    assert alpha["family"] == "synthetic-alpha" and beta["family"] == "synthetic-beta"
    assert alpha["metrics"]["max_of_n"]["mean"] == 1.0
    assert beta["metrics"]["max_of_n"]["mean"] == 0.5
    assert alpha["metrics"]["mean_of_n"]["ci95"] == [0.5, 0.5]
    assert beta["metrics"]["mean_of_n"]["ci95"] == [0.25, 0.25]
    assert "paired-planner" in report["not_reproduced"][0]


@pytest.mark.parametrize(
    "change",
    ["version", "problem", "environment", "outcome", "record_order", "predictions"],
)
def test_reference_binds_all_input_content_not_just_values_or_counts(frozen, change):
    dataset, predictions, reference = frozen
    if change == "version":
        dataset.manifest.dataset_version += "-changed"
    elif change == "problem":
        dataset.problems[0].instruction += " changed"
        # New predictions bind the changed inputs, but old golden dataset/reference does not.
        from tastybench.data import prediction_input_hash

        for row in predictions:
            row.input_hash = prediction_input_hash(
                dataset, row.group_key, row.candidate_ids
            )
    elif change == "environment":
        dataset.problems[0].installed_packages += " changed"
        from tastybench.data import prediction_input_hash

        for row in predictions:
            row.input_hash = prediction_input_hash(
                dataset, row.group_key, row.candidate_ids
            )
    elif change == "outcome":
        dataset.outcomes[1].normalized_reward = 0.375
    elif change == "record_order":
        dataset.plans = list(reversed(dataset.plans))
    else:
        predictions[0].ranking = [0, 1, 2, 3, 4]
    report = reproduce(
        dataset, predictions=predictions, reference=reference, n_bootstrap=20
    )
    assert report["verdict"] == "fail"
    assert report["binding_differences"]


def test_sorted_prediction_digest_is_order_independent(frozen):
    dataset, predictions, reference = frozen
    reverse = list(reversed(predictions))
    assert predictions_hash(reverse) == predictions_hash(predictions)
    assert (
        reproduce(dataset, predictions=reverse, reference=reference, n_bootstrap=20)[
            "verdict"
        ]
        == "pass"
    )


@pytest.mark.parametrize(
    "change", ["reference_value", "reference_seed", "reference_bootstrap"]
)
def test_reference_edit_without_new_seal_is_rejected(frozen, change):
    dataset, predictions, reference = frozen
    if change == "reference_value":
        reference["expected"]["t2"]["per_task"][0]["mean_of_n"] = 0.6
    elif change == "reference_seed":
        reference["seed"] = 1
    else:
        reference["n_bootstrap"] = 21
    with pytest.raises(ValueError, match="seal mismatch"):
        reproduce(dataset, predictions=predictions, reference=reference, n_bootstrap=20)


@pytest.mark.parametrize("field", ["seed", "n_bootstrap"])
def test_resealed_reference_cannot_change_scoring_settings_silently(frozen, field):
    dataset, predictions, reference = frozen
    reference[field] += 1
    report = reproduce(
        dataset, predictions=predictions, reference=reseal(reference), n_bootstrap=20
    )
    assert report["verdict"] == "fail"
    assert field in report["binding_differences"]


def test_per_task_numeric_and_population_mismatch_fails_even_if_aggregate_is_right(
    frozen,
):
    dataset, predictions, reference = frozen
    reference["expected"]["t2"]["per_task"][0]["mean_of_n"] += 0.01
    reference["expected"]["t2"]["per_task"][0]["candidate_ids"] = [0, 1]
    report = reproduce(
        dataset, predictions=predictions, reference=reseal(reference), n_bootstrap=20
    )
    assert report["t2"]["status"] == "fail"
    assert any("mean_of_n" in item["path"] for item in report["t2"]["differences"])
    assert any("candidate_ids" in item["path"] for item in report["t2"]["differences"])


def test_declared_ci_is_compared_and_cannot_be_omitted(frozen):
    dataset, predictions, reference = frozen
    reference["expected"]["t2"]["aggregates"][0]["metrics"]["mean_of_n"]["ci95"] = [
        0.4,
        0.6,
    ]
    assert (
        reproduce(
            dataset,
            predictions=predictions,
            reference=reseal(reference),
            n_bootstrap=20,
        )["t2"]["status"]
        == "fail"
    )
    for task in ["t1", "t2"]:
        for aggregate in reference["expected"][task]["aggregates"]:
            for estimate in aggregate["metrics"].values():
                estimate.pop("ci95", None)
    with pytest.raises(ValueError, match="reference schema"):
        reproduce(
            dataset,
            predictions=predictions,
            reference=reseal(reference),
            n_bootstrap=20,
        )


@pytest.mark.parametrize("caller_tolerance", [0.0, 1e-9, 1.0, 1e9])
def test_caller_tolerance_cannot_widen_sealed_comparison(frozen, caller_tolerance):
    dataset, predictions, reference = frozen
    reference["expected"]["t2"]["per_task"][0]["mean_of_n"] += 0.4
    reseal(reference)
    assert (
        reproduce(
            dataset, predictions=predictions, reference=reference, n_bootstrap=20
        )["verdict"]
        == "fail"
    )
    with pytest.raises(ValueError, match="sealed reference"):
        reproduce(
            dataset,
            predictions=predictions,
            reference=reference,
            n_bootstrap=20,
            absolute_tolerance=caller_tolerance,
        )
    report = reproduce(
        dataset,
        predictions=predictions,
        reference=reference,
        n_bootstrap=20,
        absolute_tolerance=1e-12,
    )
    assert report["verdict"] == "fail" and report["absolute_tolerance"] == 1e-12


def test_missing_t1_and_unreferenced_metrics_never_claim_global_pass(frozen):
    dataset, predictions, reference = frozen
    no_reference = reproduce(dataset, predictions=predictions, n_bootstrap=20)
    assert no_reference["verdict"] == "unverified"
    assert no_reference["t1"]["status"] == no_reference["t2"]["status"] == "unverified"
    reference["expected"].pop("t1")
    reference["predictions_hash"] = None
    report = reproduce(dataset, reference=reseal(reference), n_bootstrap=20)
    assert report["t2"]["status"] == "pass"
    assert report["t1"]["status"] == report["verdict"] == "blocked"


def test_partially_cached_t1_population_explicitly_blocked(frozen):
    dataset, predictions, reference = frozen
    predictions = predictions[:-1]
    reference["predictions_hash"] = predictions_hash(predictions)
    report = reproduce(
        dataset, predictions=predictions, reference=reseal(reference), n_bootstrap=20
    )
    assert report["t1"]["status"] == "blocked"
    assert report["t1"]["coverage"]["missing_predictions"]
    assert report["verdict"] != "pass"


def test_reference_omitting_a_family_or_task_cannot_pass(frozen):
    dataset, predictions, reference = frozen
    reference["expected"]["t1"]["arms"] = reference["expected"]["t1"]["arms"][:1]
    report = reproduce(
        dataset, predictions=predictions, reference=reseal(reference), n_bootstrap=20
    )
    assert report["verdict"] != "pass"
    assert report["t1"]["coverage"]["uncovered_groups"]


@pytest.mark.parametrize("partial", [False, True])
def test_completed_missing_normalized_label_not_scored_as_zero(
    frozen, monkeypatch, partial
):
    dataset, predictions, _ = frozen
    dataset.outcomes[1].normalized_reward = None

    def unexpected(*args, **kwargs):
        pytest.fail("missing normalized label must not call frozen numerical functions")

    monkeypatch.setattr(reproduction, "score_generation", unexpected)
    monkeypatch.setattr(reproduction, "score_predictions", unexpected)
    if not partial:
        with pytest.raises(ValueError, match="normalized"):
            reproduce(dataset, predictions=predictions, n_bootstrap=20)
    else:
        report = reproduce(
            dataset, predictions=predictions, allow_partial=True, n_bootstrap=20
        )
        assert report["verdict"] == "blocked" and report["provisional"]
        assert report["t1"]["actual"] is report["t2"]["actual"] is None
        assert len(report["missing_normalized_labels"]) == 1


def test_unverified_provenance_allows_arithmetic_but_never_pass(frozen):
    dataset, predictions, reference = frozen
    for outcome in dataset.outcomes:
        for field in [
            "judge_policy_hash",
            "taxonomy_hash",
            "defaults_hash",
            "execution_protocol",
        ]:
            setattr(outcome, field, None)
    dataset.manifest.label_state = "pending"
    scored_task_ids = {
        (row["family"], row["task_id"]) for row in reference["scored_tasks"]
    }
    scored = BenchmarkDataset(
        dataset.manifest,
        [row for row in dataset.problems if row.key in scored_task_ids],
        [row for row in dataset.plans if row.key[:2] in scored_task_ids],
        [row for row in dataset.outcomes if row.key[:2] in scored_task_ids],
    )
    reference["source_dataset_hash"] = source_dataset_hash(dataset)
    reference["scored_dataset_hash"] = source_dataset_hash(scored)
    with pytest.raises(ValueError):
        reproduce(
            dataset,
            predictions=predictions,
            reference=reseal(reference),
            n_bootstrap=20,
        )
    report = reproduce(
        dataset,
        predictions=predictions,
        reference=reference,
        allow_partial=True,
        n_bootstrap=20,
    )
    assert report["verdict"] == "unverified"
    assert (
        report["t2"]["status"] == "unverified"
        and report["t2"]["comparison_status"] == "match"
    )
    assert report["t2"]["actual"]["provisional"]


@pytest.mark.parametrize("missing_label", [False, True])
def test_mixed_policies_are_fatal_even_in_partial_blocked_mode(frozen, missing_label):
    dataset, predictions, _ = frozen
    dataset.outcomes[0].judge_policy_hash = "other-policy"
    if missing_label:
        dataset.outcomes[1].normalized_reward = None
    with pytest.raises(ValueError, match="mix execution"):
        reproduce(dataset, predictions=predictions, allow_partial=True, n_bootstrap=20)


@pytest.mark.parametrize(
    "change",
    [
        "plan_content",
        "duplicate_plan",
        "duplicate_prediction",
        "stale_prediction",
        "boolean_label",
        "nan_label",
    ],
)
def test_invalid_mutated_records_fail_closed(frozen, change):
    dataset, predictions, _ = frozen
    if change == "plan_content":
        dataset.plans[0].plan.proposed_method += " altered"
    elif change == "duplicate_plan":
        dataset.plans.append(dataset.plans[0])
    elif change == "duplicate_prediction":
        predictions.append(predictions[0])
    elif change == "stale_prediction":
        predictions[0].input_hash = "0" * 64
    elif change == "boolean_label":
        dataset.outcomes[1].normalized_reward = True
    else:
        dataset.outcomes[1].normalized_reward = float("nan")
    with pytest.raises(ValueError):
        reproduce(dataset, predictions=predictions, allow_partial=True, n_bootstrap=20)


@pytest.mark.parametrize("bad", [True, float("nan"), "0.5"])
def test_reference_numeric_types_are_strict(frozen, bad):
    dataset, predictions, reference = frozen
    reference["expected"]["t2"]["per_task"][0]["mean_of_n"] = bad
    with pytest.raises(ValueError, match="reference schema"):
        reproduce(dataset, predictions=predictions, reference=reference, n_bootstrap=20)


@pytest.mark.parametrize(
    "change", ["empty_scope", "extra_weight", "wrong_metric_definition"]
)
def test_reference_scope_and_metric_definition_are_allowlisted(frozen, change):
    dataset, predictions, reference = frozen
    if change == "empty_scope":
        reference["expected"] = {}
    elif change == "extra_weight":
        reference["expected"]["t2"]["weights"] = {"synthetic-alpha": 100}
    else:
        reference["metric_definition"] = "pooled-family-weighted-custom"
    with pytest.raises(ValueError, match="reference schema"):
        reproduce(
            dataset,
            predictions=predictions,
            reference=reseal(reference),
            n_bootstrap=20,
        )


def test_cli_new_output_external_pin_and_independent_fixture(tmp_path):
    paths = write_fixture(tmp_path / "fixture")
    args = [
        "--dataset",
        str(paths["dataset"]),
        "--predictions",
        str(paths["predictions"]),
        "--reference",
        str(paths["reference"]),
        "--reference-sha256",
        paths["reference_hash"],
        "--output",
        str(tmp_path / "report.json"),
    ]
    assert main(args) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert (
        report["verdict"] == "pass"
        and report["reference_trust"] == "externally pinned reference_hash verified"
    )
    with pytest.raises(SystemExit):
        main(args)
    reference = json.loads(paths["reference"].read_text())
    reference["expected"]["t2"]["per_task"][0]["mean_of_n"] += 1e-15
    paths["reference"].write_text(json.dumps(reseal(reference)))
    args[-1] = str(tmp_path / "other-report.json")
    assert main(args) == 2
    assert not (tmp_path / "other-report.json").exists()


def test_fixture_and_cli_refuse_existing_or_frozen_directory_writes(tmp_path):
    paths = write_fixture(tmp_path / "fixture")
    with pytest.raises(FileExistsError):
        write_fixture(tmp_path / "fixture")
    with pytest.raises(SystemExit):
        main(
            [
                "--dataset",
                str(paths["dataset"]),
                "--output",
                str(paths["dataset"] / "report.json"),
            ]
        )
    assert not (paths["dataset"] / "report.json").exists()


@pytest.mark.parametrize("text", ['{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}'])
def test_json_boundary_rejects_duplicates_and_nonfinite_constants(text):
    with pytest.raises(ValueError):
        reproduction._strict_json(text)


def test_offline_import_never_loads_providers_hf_or_harbor():
    code = "import sys; import tastybench.reproduction; assert not any(n.startswith(('tastybench.providers','huggingface_hub','harbor')) for n in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("ci", [None, [], [0.5], [0.6, 0.4], [float("nan"), 0.5]])
def test_invalid_or_dropped_ci_cannot_reduce_comparison_scope(frozen, ci):
    dataset, predictions, reference = frozen
    reference["expected"]["t2"]["aggregates"][0]["metrics"]["mean_of_n"]["ci95"] = ci
    with pytest.raises(ValueError, match="reference schema"):
        reproduce(dataset, predictions=predictions, reference=reference, n_bootstrap=20)


def test_undefined_estimate_requires_zero_tasks_and_null_ci():
    assert (
        reproduction.Estimate.model_validate(
            {"mean": None, "n_tasks": 0, "ci95": None}
        ).mean
        is None
    )
    for value in [
        {"mean": None, "n_tasks": 2, "ci95": None},
        {"mean": 0.5, "n_tasks": 0, "ci95": [0.5, 0.5]},
    ]:
        with pytest.raises(ValueError):
            reproduction.Estimate.model_validate(value)


@pytest.mark.parametrize("tolerance", [None, True, -1.0, float("inf"), float("nan")])
def test_reference_tolerance_must_be_declared_and_finite_nonnegative(frozen, tolerance):
    dataset, predictions, reference = frozen
    if tolerance is None:
        reference.pop("absolute_tolerance")
    else:
        reference["absolute_tolerance"] = tolerance
    with pytest.raises(ValueError, match="reference schema"):
        reproduce(dataset, predictions=predictions, reference=reference, n_bootstrap=20)


def test_cli_cannot_overskip_using_a_high_unbound_tolerance(tmp_path):
    paths = write_fixture(tmp_path / "fixture")
    reference = json.loads(paths["reference"].read_text())
    reference["expected"]["t2"]["per_task"][0]["mean_of_n"] += 0.4
    paths["reference"].write_text(json.dumps(reseal(reference)))
    args = [
        "--dataset",
        str(paths["dataset"]),
        "--predictions",
        str(paths["predictions"]),
        "--reference",
        str(paths["reference"]),
        "--output",
        str(tmp_path / "report.json"),
        "--absolute-tolerance",
        "1000000000",
    ]
    assert main(args) == 2
    assert not (tmp_path / "report.json").exists()
