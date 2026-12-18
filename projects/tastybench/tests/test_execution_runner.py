# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from tastybench.data import BenchmarkDataset
from tastybench.execution.models import ExecutionSettings, LoopResult
from tastybench.execution.policy import resolve_policy
from tastybench.execution.runner import run_fleet
from tastybench.execution.tasks import PreparedTaskSpec
from tastybench.providers import ProviderConfig
from tastybench.schemas import DatasetManifest, Plan, PlanRecord, ProblemRecord


@pytest.fixture
def full_fixture(tmp_path):
    fixture = Path(__file__).parents[1] / "examples/full_synthetic_task"
    root = tmp_path / "task"
    shutil.copytree(fixture / "task", root)
    declaration = json.loads(
        (fixture / "prepared_task.json").read_text(encoding="utf-8")
    )
    declaration["task_dir"] = root
    spec = PreparedTaskSpec(**declaration)
    problem = ProblemRecord(
        family=spec.family,
        task_id=spec.task_id,
        instruction=(root / "instruction.md").read_text(encoding="utf-8"),
        installed_packages=spec.installed_packages,
    )
    plans = [
        PlanRecord(
            family=spec.family,
            task_id=spec.task_id,
            planner_id="synthetic",
            idea_index=i,
            plan=Plan(
                problem_statement="synthetic",
                proposed_method="affine",
                steps=["write submission.py"],
                expected_effect="toy",
            ),
        )
        for i in range(2)
    ]
    data = BenchmarkDataset(
        DatasetManifest(
            dataset_version="full-synthetic", label_state="pending", files={}
        ),
        [problem],
        plans,
        [],
    )
    cfg = ProviderConfig(model="synthetic", api_key_env="SYNTHETIC_FULL_KEY", retries=0)
    audit_file = tmp_path / "authored-auditor.md"
    executor_file = tmp_path / "authored-executor.md"
    audit_file.write_text(
        "Audit this authored synthetic task's stated contract; return the strict verdict JSON.",
        encoding="utf-8",
    )
    executor_file.write_text(
        "Authored synthetic execution\n{problem}\n{proposed_method}\n{steps}\n{defaults}\n{container_spec}\n{per_call_limit}\n{trial_wall_limit}\n{submission_rule}",
        encoding="utf-8",
    )
    settings = ExecutionSettings(
        executor=cfg,
        auditor=cfg,
        reviewer=cfg,
        cpus=1,
        memory_mb=1024,
        auditor_prompt_file=str(audit_file),
        executor_prompt_file=str(executor_file),
    )
    return data, spec, settings


def good_loop(inputs):
    policy = resolve_policy(inputs.settings)
    return LoopResult(
        status="completed",
        n_plan_steps_completed=len(inputs.plan_record.plan.steps),
        n_executor_steps=1,
        judge_policy_name=policy.name,
        judge_policy_hash=policy.hash(),
        taxonomy_hash=policy.taxonomy.hash(),
        defaults_hash=policy.defaults_hash(),
        environment_hash="synthetic-environment",
    )


def test_full_dryrun_calls_nothing(full_fixture, tmp_path):
    data, spec, settings = full_fixture

    async def forbidden(*args, **kwargs):
        raise AssertionError("must not call")

    out = tmp_path / "out"
    report = asyncio.run(
        run_fleet(data, [spec], settings, output_dir=out, trial_runner=forbidden)
    )
    assert report["dry_run"] and report["n_trials"] == 2 and not out.exists()


def test_full_success_labels_and_resume(full_fixture, tmp_path):
    data, spec, settings = full_fixture
    calls = []

    async def run(inputs, **kwargs):
        calls.append(inputs.plan_record.key)
        return good_loop(inputs), {"reward": 1.0}

    out = tmp_path / "out"
    first = asyncio.run(
        run_fleet(
            data, [spec], settings, output_dir=out, execute=True, trial_runner=run
        )
    )
    assert first["n_completed"] == 2 and len(calls) == 2
    second = asyncio.run(
        run_fleet(
            data,
            [spec],
            settings,
            output_dir=out,
            execute=True,
            resume=True,
            trial_runner=run,
        )
    )
    assert second["n_completed"] == 2 and len(calls) == 2
    rows = [
        json.loads(line)
        for line in (out / "outcomes-replica-0.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert all(row["normalized_reward"] == 0.5 for row in rows)
    assert all(
        row["n_executor_steps"] == 1
        and row["executor_step_count_version"] == "reviewed_executor_invocations_v1"
        for row in rows
    )
    assert all(
        row["normalization_registry_hash"] == spec.normalization_registry_hash()
        for row in rows
    )
    manifest = json.loads((out / "run_manifest.json").read_bytes())
    assert manifest["schema_version"] == "tastybench-dataset"
    assert manifest["protocol"] == "tastybench-full-run-v3"
    assert all(
        row["execution_protocol"].startswith("public_harbor_opencode_v3:")
        for row in rows
    )
    assert all(row["reference_scores_hash"] and row["task_fingerprint"] for row in rows)


@pytest.mark.parametrize(
    "loop,rewards,expected",
    [
        ("aborted-infeasible", {}, "aborted-infeasible"),
        ("aborted-taxonomy-gap", {}, "aborted-taxonomy-gap"),
        ("completed", {}, "verifier-error"),
        ("completed", {"reward": float("nan")}, "verifier-error"),
        ("completed", {"reward": -1e30}, "verifier-error"),
        ("completed", {"reward": 0.0}, "completed"),
    ],
)
def test_full_status_mapping(full_fixture, tmp_path, loop, rewards, expected):
    data, spec, settings = full_fixture

    async def run(inputs, **kwargs):
        return good_loop(inputs).model_copy(update={"status": loop}), rewards

    out = tmp_path / "out"
    asyncio.run(
        run_fleet(
            data, [spec], settings, output_dir=out, execute=True, trial_runner=run
        )
    )
    rows = [
        json.loads(line)
        for line in (out / "outcomes-replica-0.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert all(row["status"] == expected for row in rows)
    assert all(row["n_executor_steps"] == 1 for row in rows)
    if expected != "completed":
        assert all(row["normalized_reward"] is None for row in rows)


def test_identity_run_preserves_audit_and_reference_evidence(full_fixture, tmp_path):
    from tastybench.schemas import AuditorVerdict

    data, spec, settings = full_fixture
    spec = dataclasses.replace(
        spec,
        higher_is_better=True,
        normalization={"kind": "identity_clamped01"},
        reference_scores=[],
    )

    async def run(inputs, **kwargs):
        if inputs.plan_record.idea_index == 0:
            return good_loop(inputs).model_copy(
                update={"original_auditor_verdict": AuditorVerdict(feasible=True)}
            ), {"reward": 0.65}
        return (
            LoopResult(status="aborted-runtime-error", audit_error_kind="network"),
            {},
        )

    out = tmp_path / "run"
    asyncio.run(
        run_fleet(
            data, [spec], settings, output_dir=out, execute=True, trial_runner=run
        )
    )
    first, second = [
        json.loads(line)
        for line in (out / "outcomes-replica-0.jsonl").read_text().splitlines()
    ]
    assert first["normalized_reward"] == 0.65
    assert (
        first["audit_outcome"] == "feasible" and first["reference_scores_hash"] is None
    )
    assert (
        second["audit_outcome"] == "auditor_error" and second["n_executor_steps"] == 0
    )
    assert second["normalized_reward"] is None


@pytest.mark.parametrize(
    "change",
    [
        "foreign_manifest",
        "registry",
        "outcome_reward",
        "outcome_steps",
        "outcome_audit",
        "step_version",
    ],
)
def test_resume_rejects_changed_protocol_registry_or_resealed_outcome(
    full_fixture, tmp_path, change
):
    from tastybench.execution.runner import _hash

    data, spec, settings = full_fixture
    out = tmp_path / "run"

    async def run(inputs, **kwargs):
        return good_loop(inputs), {"reward": 0.65}

    opts = dict(output_dir=out, execute=True, trial_runner=run)
    asyncio.run(run_fleet(data, [spec], settings, **opts))
    if change == "foreign_manifest":
        path = out / "run_manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["protocol"] = "foreign-run-protocol"
        path.write_text(json.dumps(manifest), encoding="utf-8")
    elif change == "registry":
        spec = dataclasses.replace(spec, reference_scores=[0.0, 1.0, 2.0])
    else:
        path = next(
            p
            for p in out.iterdir()
            if p.suffix == ".json" and p.name != "run_manifest.json"
        )
        value = json.loads(path.read_bytes())
        field, replacement = {
            "outcome_reward": ("normalized_reward", 0.01),
            "outcome_steps": ("n_executor_steps", 19),
            "outcome_audit": ("audit_outcome", "safety_flag"),
            "step_version": ("executor_step_count_version", None),
        }[change]
        value["outcome"][field] = replacement
        value.pop("result_hash")
        value["result_hash"] = _hash(value)
        path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint|evidence|provenance"):
        asyncio.run(run_fleet(data, [spec], settings, resume=True, **opts))


def test_unknown_lifecycle_timeout_keeps_missing_steps_and_excludes(
    full_fixture, tmp_path
):
    from tastybench.schemas import OutcomeRecord
    from tastybench.scoring.task2_generation import normalized_outcome

    data, spec, settings = full_fixture

    async def run(*args, **kwargs):
        raise TimeoutError("unspecified stage")

    out = tmp_path / "run"
    asyncio.run(
        run_fleet(
            data, [spec], settings, output_dir=out, execute=True, trial_runner=run
        )
    )
    for line in (
        (out / "outcomes-replica-0.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        outcome = OutcomeRecord.model_validate_json(line)
        assert (
            outcome.status == "aborted-runtime-error"
            and outcome.n_executor_steps is None
        )
        assert normalized_outcome(outcome) == (None, "unknown_executor_steps")


@pytest.mark.parametrize("contradiction", ["safety", "audit_error"])
@pytest.mark.parametrize("resume", [False, True])
def test_inconsistent_completion_cannot_grade_write_or_resume(
    full_fixture, tmp_path, monkeypatch, contradiction, resume
):
    from tastybench.execution import runner as implementation
    from tastybench.schemas import AuditorVerdict

    data, spec, settings = full_fixture
    out = tmp_path / "run"
    update = (
        {
            "original_auditor_verdict": AuditorVerdict(
                feasible=True, safety_flags=["unsafe"]
            )
        }
        if contradiction == "safety"
        else {"audit_error_kind": "timeout", "n_executor_steps": 0}
    )

    async def run(inputs, **kwargs):
        loop = good_loop(inputs)
        return (loop if resume else loop.model_copy(update=update)), {"reward": 1.0}

    opts = dict(output_dir=out, execute=True, trial_runner=run)
    if resume:
        asyncio.run(run_fleet(data, [spec], settings, **opts))
        for path in sorted(out.iterdir()):
            if path.suffix != ".json" or path.name == "run_manifest.json":
                continue
            payload = json.loads(path.read_bytes())
            loop = LoopResult.model_validate(payload["loop"]).model_copy(update=update)
            payload["loop"] = loop.model_dump()
            payload["outcome"]["n_executor_steps"] = loop.n_executor_steps
            payload["outcome"]["audit_outcome"] = (
                "safety_flag" if contradiction == "safety" else "auditor_error"
            )
            payload.pop("result_hash")
            payload["result_hash"] = implementation._hash(payload)
            path.write_text(json.dumps(payload), encoding="utf-8")

    def forbidden(*args, **kwargs):
        pytest.fail("contradictory completion reached grading")

    monkeypatch.setattr(implementation, "grade_prepared_reward", forbidden)
    with pytest.raises(ValueError, match="auditor"):
        asyncio.run(run_fleet(data, [spec], settings, resume=resume, **opts))
    if not resume:
        assert [path.name for path in out.iterdir()] == ["run_manifest.json"]


def test_stale_policy_completion_refused(full_fixture, tmp_path):
    data, spec, settings = full_fixture

    async def run(inputs, **kwargs):
        return good_loop(inputs).model_copy(update={"judge_policy_hash": "wrong"}), {
            "reward": 0
        }

    report = asyncio.run(
        run_fleet(
            data,
            [spec],
            settings,
            output_dir=tmp_path / "out",
            execute=True,
            trial_runner=run,
        )
    )
    assert report["n_completed"] == 0 and report["n_aborted"] == 2


def test_changed_settings_resume_refused(full_fixture, tmp_path):
    data, spec, settings = full_fixture

    async def run(inputs, **kwargs):
        return good_loop(inputs), {"reward": 0}

    out = tmp_path / "out"
    asyncio.run(
        run_fleet(
            data, [spec], settings, output_dir=out, execute=True, trial_runner=run
        )
    )
    with pytest.raises(ValueError, match="fingerprint"):
        asyncio.run(
            run_fleet(
                data,
                [spec],
                settings.model_copy(update={"trial_timeout_sec": 123}),
                output_dir=out,
                execute=True,
                resume=True,
                trial_runner=run,
            )
        )


def test_replica_outputs_not_duplicate_plan_ids(full_fixture, tmp_path):
    data, spec, settings = full_fixture

    async def run(inputs, **kwargs):
        return good_loop(inputs), {"reward": 0}

    out = tmp_path / "out"
    report = asyncio.run(
        run_fleet(
            data,
            [spec],
            settings,
            output_dir=out,
            execute=True,
            replicas=3,
            workers=2,
            trial_runner=run,
        )
    )
    assert report["n_trials"] == 6
    assert all(
        len(
            (out / f"outcomes-replica-{i}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        == 2
        for i in range(3)
    )


def test_task_changed_during_run_refused(full_fixture, tmp_path):
    data, spec, settings = full_fixture

    async def run(inputs, **kwargs):
        (Path(spec.task_dir) / "instruction.md").write_text("changed", encoding="utf-8")
        return good_loop(inputs), {"reward": 0}

    with pytest.raises(ValueError):
        asyncio.run(
            run_fleet(
                data,
                [spec],
                settings,
                output_dir=tmp_path / "out",
                execute=True,
                trial_runner=run,
            )
        )


def test_output_inside_source_refused(full_fixture):
    data, spec, settings = full_fixture
    with pytest.raises(ValueError, match="outside"):
        asyncio.run(
            run_fleet(
                data,
                [spec],
                settings,
                output_dir=Path(spec.task_dir) / "out",
                execute=True,
                trial_runner=None,
            )
        )


def test_worker_limit_is_bounded(full_fixture, tmp_path):
    data, spec, settings = full_fixture
    with pytest.raises(ValueError):
        asyncio.run(
            run_fleet(data, [spec], settings, output_dir=tmp_path / "out", workers=33)
        )


def test_source_credentials_not_stored(full_fixture, tmp_path, monkeypatch):
    data, spec, settings = full_fixture
    monkeypatch.setenv("SYNTHETIC_FULL_KEY", "synthetic-full-secret-value")

    async def run(inputs, **kwargs):
        return good_loop(inputs), {"reward": 0}

    out = tmp_path / "out"
    asyncio.run(
        run_fleet(
            data, [spec], settings, output_dir=out, execute=True, trial_runner=run
        )
    )
    assert "synthetic-full-secret-value" not in (out / "run_manifest.json").read_text(
        encoding="utf-8"
    )


def test_native_launch_refused_before_creating_outputs(full_fixture, tmp_path):
    data, spec, settings = full_fixture
    out = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="Omit --execute"):
        asyncio.run(run_fleet(data, [spec], settings, output_dir=out, execute=True))
    assert not out.exists()
