# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest

from tastybench.data import load_dataset
from tastybench.export import ExportScope, export_collection, prepare_export
from tastybench.scoring.task2_generation import normalized_outcome


def fixture_collection(dataset, tmp_path):
    source = tmp_path / "source"
    bank = source / "synthetic"
    bank.mkdir(parents=True)
    task_root = tmp_path / "tasks"
    (task_root / "toy").mkdir(parents=True)
    (task_root / "toy" / "instruction.md").write_text(dataset.problems[0].instruction)
    records = []
    audits = []
    for plan in dataset.plans:
        filename = f"idea_{plan.idea_index}.json"
        (bank / filename).write_text(plan.plan.model_dump_json())
        row = dict(
            planner_slot=plan.planner_id,
            task_id=plan.task_id,
            idea_index=plan.idea_index,
            outcome="ok",
            plan_path=filename,
            plan_hash=plan.plan_hash,
        )
        records.append(row)
        audits.append({**row, "outcome": "feasible", "error_kind": ""})
    (bank / "plan_manifest.json").write_text(json.dumps({"records": records}))
    (bank / "audit_manifest.json").write_text(json.dumps({"records": audits}))
    scope = ExportScope(
        dataset_version="synthetic-draft",
        tasks={"synthetic": ["toy"]},
        planner_ids=["toy-planner"],
        n_ideas=len(dataset.plans),
    )
    return source, bank, task_root, scope


def test_dry_run_is_read_only(dataset, tmp_path):
    source, bank, task_root, scope = fixture_collection(dataset, tmp_path)
    before = {p.name: p.read_bytes() for p in bank.iterdir()}
    result = export_collection(source, scope, task_roots={"synthetic": task_root})
    assert result["n_plans"] == len(dataset.plans) and not result["written"]
    assert {p.name: p.read_bytes() for p in bank.iterdir()} == before


def test_export_pending_and_no_source_write(dataset, tmp_path):
    source, bank, task_root, scope = fixture_collection(dataset, tmp_path)
    out = tmp_path / "export"
    result = export_collection(
        source, scope, task_roots={"synthetic": task_root}, destination=out
    )
    assert result["written"] and result["label_state"] == "pending"
    assert not (out / "outcomes.jsonl").exists()
    with pytest.raises(ValueError, match="outside"):
        export_collection(
            source,
            scope,
            task_roots={"synthetic": task_root},
            destination=source / "export",
        )


def test_incomplete_group_refused(dataset, tmp_path):
    source, bank, task_root, scope = fixture_collection(dataset, tmp_path)
    pm = json.loads((bank / "plan_manifest.json").read_text())
    pm["records"].pop()
    (bank / "plan_manifest.json").write_text(json.dumps(pm))
    with pytest.raises(ValueError, match="complete"):
        export_collection(source, scope, task_roots={"synthetic": task_root})


def test_private_reference_refused(dataset, tmp_path):
    source, bank, task_root, scope = fixture_collection(dataset, tmp_path)
    (task_root / "toy" / "instruction.md").write_text("Read /checkpoint/private/data")
    with pytest.raises(ValueError, match="internal-only"):
        export_collection(source, scope, task_roots={"synthetic": task_root})


def test_final_requires_terminal_fleet(dataset, tmp_path):
    source, bank, task_root, scope = fixture_collection(dataset, tmp_path)
    (bank / "fleet_manifest.json").write_text(
        json.dumps({"ended_at": None, "records": []})
    )
    with pytest.raises(ValueError, match="still open"):
        export_collection(
            source, scope, task_roots={"synthetic": task_root}, include_outcomes=True
        )


def test_manifest_path_traversal_refused(dataset, tmp_path):
    source, bank, task_root, scope = fixture_collection(dataset, tmp_path)
    pm = json.loads((bank / "plan_manifest.json").read_text())
    pm["records"][0]["plan_path"] = "../../secret"
    (bank / "plan_manifest.json").write_text(json.dumps(pm))
    with pytest.raises(ValueError, match="escapes"):
        export_collection(source, scope, task_roots={"synthetic": task_root})


def save_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def change_json(path, mutate):
    data = json.loads(path.read_bytes())
    mutate(data)
    save_json(path, data)


@pytest.fixture
def final_collection(dataset, tmp_path):
    source, bank, task_root, scope = fixture_collection(dataset, tmp_path)
    plans = json.loads((bank / "plan_manifest.json").read_bytes())["records"]
    change_json(
        bank / "audit_manifest.json",
        lambda doc: doc["records"][1].update(
            outcome="auditor_error", error_kind="network"
        ),
    )
    common = {
        "judge_policy_name": "example-policy",
        "judge_policy_hash": "policy-hash",
        "taxonomy_hash": "taxonomy-hash",
        "defaults_hash": "defaults-hash",
        "execution_protocol": "example-protocol",
    }
    grade = {
        "normalized_reward": 0.7,
        "raw_metric_value": 0.7,
        "n_executor_steps": 3,
    }
    rows = [
        {
            **plans[0],
            **grade,
            "outcome": "completed",
            "audit_outcome": "feasible",
            "trial_json_path": "trial.json",
        },
        {
            **plans[1],
            "outcome": "audit-excluded",
            "audit_outcome": "auditor_error",
            "trial_json_path": None,
            "n_executor_steps": 0,
        },
        {
            **plans[2],
            "outcome": "launch-error",
            "audit_outcome": "feasible",
            "trial_json_path": None,
        },
    ]
    rows.extend(
        {
            **plan,
            "outcome": "launch-error",
            "audit_outcome": "feasible",
            "trial_json_path": None,
        }
        for plan in plans[3:]
    )
    save_json(
        bank / "fleet_manifest.json",
        {
            **common,
            "ended_at": "2026-01-01T10:00:00Z",
            "executor_step_count_version": "reviewed_executor_invocations_v1",
            "records": rows,
        },
    )
    plan = dataset.plans[0]
    save_json(
        bank / "trial.json",
        {
            **grade,
            "status": "completed",
            "task_id": plan.task_id,
            "planner_id": plan.planner_id,
            "idea_index": 0,
            "plan_hash": plan.plan_hash,
            "plan": plan.plan.model_dump(),
            "normalization_registry_hash": "a" * 64,
            "executor_step_count_version": None,
            "metric_kind": "synthetic",
            "judge_policy_hash": None,
        },
    )
    return source, bank, task_root, scope


def test_normalized_export_preserves_observed_labels_and_no_trial_exclusions(
    final_collection, tmp_path
):
    source, _, root, scope = final_collection
    dest = tmp_path / "out"
    report = export_collection(
        source,
        scope,
        task_roots={"synthetic": root},
        include_outcomes=True,
        destination=dest,
    )
    observed = load_dataset(dest)
    assert (
        report["schema_version"]
        == observed.manifest.schema_version
        == "tastybench-dataset"
    )
    completed, audit, *launches = sorted(observed.outcomes, key=lambda o: o.idea_index)
    assert (
        completed.status == "completed"
        and completed.normalized_reward == completed.raw_metric_value == 0.7
    )
    assert completed.normalization_registry_hash == "a" * 64
    assert (
        completed.n_executor_steps == 3
        and completed.executor_step_count_version is None
    )
    assert completed.audit_outcome == "feasible" and completed.judge_policy_hash is None
    assert (
        audit.status == "audit-excluded"
        and audit.audit_outcome == "auditor_error"
        and audit.n_executor_steps == 0
    )
    assert audit.normalized_reward is None and audit.normalization_registry_hash is None
    assert len(launches) == len(observed.plans) - 2
    assert all(
        launch.status == "launch-error"
        and launch.n_executor_steps is None
        and launch.normalized_reward is None
        for launch in launches
    )


@pytest.mark.parametrize("kind", ["invalid_submission", "submission_missing"])
def test_final_export_preserves_only_typed_terminal_submission_fault(
    final_collection, tmp_path, kind
):
    source, bank, root, scope = final_collection
    receipt = f"agent: {kind} | /checkpoint/private/diagnostic"
    fault = {"normalized_reward": None, "raw_metric_value": None}
    change_json(
        bank / "trial.json", lambda doc: doc.update(**fault, grading_failure=receipt)
    )
    # The compact fleet projection may omit the receipt.
    change_json(
        bank / "fleet_manifest.json", lambda doc: doc["records"][0].update(fault)
    )
    out = tmp_path / "scored-export"
    export_collection(
        source,
        scope,
        task_roots={"synthetic": root},
        destination=out,
        include_outcomes=True,
    )
    row = next(o for o in load_dataset(out).outcomes if o.idea_index == 0)
    assert row.submission_failure == kind
    assert row.normalized_reward is None and row.raw_metric_value is None
    assert normalized_outcome(row) == (0.0, "submission_floor")
    assert receipt not in (out / "outcomes.jsonl").read_text()


@pytest.mark.parametrize(
    ("trial_receipt", "fleet_receipt", "match"),
    [
        (None, None, "missing normalized reward"),
        (
            "harness: grader_timeout",
            "harness: grader_timeout",
            "missing normalized reward",
        ),
        ("agent: unclassified", "agent: unclassified", "missing normalized reward"),
        (None, "agent: submission_missing", "conflicting grading failure"),
        (
            "agent: invalid_submission",
            "agent: submission_missing",
            "conflicting grading failure",
        ),
    ],
)
def test_final_export_does_not_invent_a_submission_floor(
    final_collection, trial_receipt, fleet_receipt, match
):
    source, bank, root, scope = final_collection
    fault = {"normalized_reward": None, "raw_metric_value": None}
    change_json(
        bank / "trial.json",
        lambda doc: doc.update(**fault, grading_failure=trial_receipt),
    )
    change_json(
        bank / "fleet_manifest.json",
        lambda doc: doc["records"][0].update(**fault, grading_failure=fleet_receipt),
    )
    with pytest.raises(ValueError, match=match):
        prepare_export(
            source, scope, task_roots={"synthetic": root}, include_outcomes=True
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_normalization",
        "missing_trial_and_fleet_normalization",
        "wrong_normalization",
        "wrong_status",
        "wrong_steps",
        "bool_id",
        "stale_plan",
        "wrong_fleet_audit",
        "audit_trial",
        "fake_steps",
        "missing_trial",
        "malformed_json",
    ],
)
def test_normalized_export_refuses_ambiguous_grade_and_material_disagreement(
    final_collection, mutation
):
    source, bank, root, scope = final_collection
    trial = bank / "trial.json"
    fleet = bank / "fleet_manifest.json"
    if mutation in {"missing_normalization", "missing_trial_and_fleet_normalization"}:
        change_json(trial, lambda d: d.pop("normalized_reward"))
        if mutation == "missing_trial_and_fleet_normalization":
            change_json(fleet, lambda d: d["records"][0].pop("normalized_reward"))
    elif mutation == "stale_plan":
        change_json(trial, lambda d: d["plan"].update(proposed_method="stale"))
    elif mutation == "missing_trial":
        trial.unlink()
    elif mutation == "malformed_json":
        trial.write_text(
            '{"status":"completed","status":"aborted-timeout"}', encoding="utf-8"
        )
    elif mutation in {"wrong_fleet_audit", "audit_trial", "fake_steps"}:
        index, field, value = {
            "wrong_fleet_audit": (1, "audit_outcome", "feasible"),
            "audit_trial": (1, "trial_json_path", "trial.json"),
            "fake_steps": (2, "n_executor_steps", 1),
        }[mutation]
        change_json(fleet, lambda d: d["records"][index].__setitem__(field, value))
    else:
        field, value = {
            "wrong_normalization": ("normalized_reward", 0.8),
            "wrong_status": ("status", "aborted-timeout"),
            "wrong_steps": ("n_executor_steps", 4),
            "bool_id": ("idea_index", False),
        }[mutation]
        change_json(trial, lambda d: d.__setitem__(field, value))
    with pytest.raises(ValueError):
        prepare_export(
            source, scope, task_roots={"synthetic": root}, include_outcomes=True
        )


@pytest.mark.parametrize(
    "location,field,value",
    [
        ("fleet", "ended_at", "date unknown"),
        ("row", "started_at", "2026-01-01T10:00:00"),
        ("trial", "ended_at", []),
        ("trial", "judge_policy_hash", "different-known-policy"),
        ("row", "executor_step_count_version", "foreign-known-version"),
        ("fleet", "normalization_registry_hash", "b" * 64),
        ("audit", "feasible", False),
        ("audit", "feasible", "true"),
        ("audit", "safety_flags", ["contradicts feasible"]),
    ],
)
def test_normalized_export_rejects_malformed_time_and_known_provenance_conflict(
    final_collection, location, field, value
):
    source, bank, root, scope = final_collection
    paths = {
        "fleet": "fleet_manifest.json",
        "row": "fleet_manifest.json",
        "trial": "trial.json",
        "audit": "audit_manifest.json",
    }

    def change(doc):
        row = doc["records"][0] if location in {"row", "audit"} else doc
        row[field] = value

    change_json(bank / paths[location], change)
    with pytest.raises(ValueError, match="timestamp|audit|provenance"):
        prepare_export(
            source, scope, task_roots={"synthetic": root}, include_outcomes=True
        )


def test_source_plan_trial_and_instruction_revalidation(final_collection, monkeypatch):
    from tastybench import export

    source, bank, root, scope = final_collection
    for target in (
        bank / "trial.json",
        bank / "idea_0.json",
        root / "toy/instruction.md",
    ):
        calls = 0
        original = export._Snapshot._read

        def rewrite(path):
            nonlocal calls
            value = original(path)
            if path == target:
                calls += 1
                if calls > 1:
                    return value + b" "
            return value

        with monkeypatch.context() as patch:
            patch.setattr(export._Snapshot, "_read", staticmethod(rewrite))
            with pytest.raises(ValueError, match="changed during export"):
                prepare_export(
                    source, scope, task_roots={"synthetic": root}, include_outcomes=True
                )


def test_export_scope_rejects_unknown_schema_id(final_collection):
    source, _, root, scope = final_collection
    foreign = scope.model_copy(update={"schema_version": "unrecognized-schema"})
    with pytest.raises(ValueError, match="tastybench-dataset"):
        prepare_export(
            source, foreign, task_roots={"synthetic": root}, include_outcomes=True
        )


def test_launch_with_positive_step_evidence_requires_and_accepts_a_terminal_trial(
    final_collection,
):
    source, bank, root, scope = final_collection
    trial = json.loads((bank / "trial.json").read_bytes())
    trial.update(
        status="launch-error",
        n_executor_steps=3,
        normalized_reward=None,
        raw_metric_value=None,
    )
    change_json(
        bank / "fleet_manifest.json",
        lambda d: d["records"][0].update(
            outcome="launch-error",
            normalized_reward=None,
            raw_metric_value=None,
        ),
    )
    save_json(bank / "trial.json", trial)
    result = prepare_export(
        source, scope, task_roots={"synthetic": root}, include_outcomes=True
    )
    assert (
        result.outcomes[0].status == "launch-error"
        and result.outcomes[0].n_executor_steps == 3
    )
