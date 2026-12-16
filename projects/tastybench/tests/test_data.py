# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest
from pydantic import ValidationError

from tastybench.data import (
    BenchmarkDataset,
    import_outcomes,
    load_dataset,
    save_dataset,
)
from tastybench.schemas import (
    AuditorVerdict,
    AuditRecord,
    OutcomeRecord,
    Plan,
    PlanRecord,
    PredictionRecord,
)


def test_plan_contract_and_hash():
    plan = Plan(problem_statement=" x ", proposed_method="y", expected_effect="z")
    assert plan.problem_statement == "x"
    assert plan.steps == []
    assert plan.hash() == Plan.model_validate_json(plan.model_dump_json()).hash()
    with pytest.raises(ValidationError):
        Plan(
            problem_statement="x",
            proposed_method="y",
            expected_effect="z",
            executor_prompt="bad",
        )


def test_plan_hash_mismatch(dataset):
    with pytest.raises(ValidationError, match="plan_hash"):
        PlanRecord(**{**dataset.plans[0].model_dump(), "plan_hash": "wrong"})


def test_bundle_roundtrip(dataset, bundle):
    loaded = load_dataset(bundle)
    assert loaded.plans == dataset.plans
    assert loaded.outcomes == dataset.outcomes
    assert loaded.manifest.dataset_version == "synthetic-1"


def test_checksum_mismatch(bundle):
    with (bundle / "plans.jsonl").open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        load_dataset(bundle)


def test_no_overwrite(dataset, bundle):
    with pytest.raises(FileExistsError):
        save_dataset(dataset, bundle)


def test_manifest_path_escape(bundle):
    manifest = json.loads((bundle / "dataset.json").read_text())
    manifest["files"]["../secret.jsonl"] = "bad"
    (bundle / "dataset.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported"):
        load_dataset(bundle)


def test_duplicate_and_orphan_records(dataset):
    with pytest.raises(ValueError, match="duplicate"):
        BenchmarkDataset(
            dataset.manifest, dataset.problems, dataset.plans * 2, dataset.outcomes
        )
    with pytest.raises(ValueError, match="unknown problem"):
        BenchmarkDataset(dataset.manifest, [], dataset.plans, dataset.outcomes)


def test_final_requires_complete_outcomes(dataset):
    with pytest.raises(ValueError, match="every plan"):
        BenchmarkDataset(
            dataset.manifest, dataset.problems, dataset.plans, dataset.outcomes[:1]
        )


def test_outcome_hash_join(dataset):
    bad = dataset.outcomes[0].model_copy(update={"plan_hash": "bad"})
    with pytest.raises(ValueError, match="matching plan/hash"):
        BenchmarkDataset(dataset.manifest, dataset.problems, dataset.plans, [bad])


def test_external_outcomes_are_not_final(dataset):
    imported = import_outcomes(dataset, dataset.outcomes)
    assert imported.manifest.label_state == "pending"


def test_audit_runtime_error_not_verdict(dataset):
    identity = {
        k: getattr(dataset.plans[0], k)
        for k in ["family", "task_id", "planner_id", "idea_index", "plan_hash"]
    }
    assert AuditRecord(**identity, error_kind="network").verdict is None
    with pytest.raises(ValidationError, match="exactly one"):
        AuditRecord(**identity)
    with pytest.raises(ValidationError, match="exactly one"):
        AuditRecord(
            **identity, verdict=AuditorVerdict(feasible=False), error_kind="network"
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
def test_normalized_reward_validation(dataset, value):
    with pytest.raises(ValidationError):
        OutcomeRecord(
            **{**dataset.outcomes[0].model_dump(), "normalized_reward": value}
        )


def test_prediction_validation():
    base = dict(
        family="synthetic",
        task_id="toy",
        planner_id="p",
        selector_id="s",
        config="top1-bare",
    )
    with pytest.raises(ValidationError):
        PredictionRecord(**base, ranking=[0, 1])
    with pytest.raises(ValidationError):
        PredictionRecord(**base, ranking=[-1])
    with pytest.raises(ValidationError):
        PredictionRecord(**{**base, "config": "listwise-bare"}, ranking=[0, 0])


def test_bundle_preserves_unicode_line_separator_in_instructions(dataset, tmp_path):
    dataset.problems[0].instruction = "Before\u2028after"
    save_dataset(dataset, tmp_path / "unicode")
    assert (
        load_dataset(tmp_path / "unicode").problems[0].instruction
        == "Before\u2028after"
    )
