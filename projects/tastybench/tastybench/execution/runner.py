# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit full-run orchestration. Dry-run before opt-in environments/model calls."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from tastybench.data import BenchmarkDataset, save_dataset
from tastybench.execution import harbor_runtime
from tastybench.execution.api_check import validate_admission_evidence
from tastybench.execution.grading import (
    GradeResult,
    GradingError,
    grade_prepared_reward,
)
from tastybench.execution.harbor_runtime import execution_protocol
from tastybench.execution.loop import validate_final_execution
from tastybench.execution.models import ExecutionInputs, ExecutionSettings, LoopResult
from tastybench.execution.policy import resolve_policy
from tastybench.execution.tasks import (
    PreparedTaskRegistry,
    PreparedTaskSpec,
    _toml,
    validate_prepared_task,
)
from tastybench.providers import Provider
from tastybench.schemas import (
    EXECUTOR_STEP_COUNT_VERSION,
    SCHEMA_VERSION,
    OutcomeRecord,
)


def _hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def _settings_evidence(settings):
    result = settings.model_dump(mode="json")
    for role in ["executor", "auditor", "reviewer"]:
        result[role] = Provider(getattr(settings, role)).provenance()
    for name in [
        "taxonomy_file",
        "auditor_prompt_file",
        "reviewer_prompt_file",
        "executor_prompt_file",
        "family_prompts_file",
    ]:
        path = getattr(settings, name)
        result.pop(name, None)
        if path:
            result[name + "_hash"] = _hash(Path(path).read_text(encoding="utf-8"))
    return result


def _json_file(path, value):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("run output cannot be a symlink")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _checkpoint_records(path, records):
    if path.is_symlink():
        raise ValueError("run output cannot be a symlink")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.writelines(r.model_dump_json() + "\n" for r in records)
    temporary.replace(path)


def _execution_evidence(loop: LoopResult, task: PreparedTaskSpec) -> dict:
    verdict = loop.original_auditor_verdict
    if (
        verdict is not None
        and verdict.safety_flags
        and (loop.status in {"completed", "verifier-error"} or loop.n_executor_steps)
    ):
        raise ValueError(
            "execution evidence conflicts with the original auditor safety flag"
        )
    if loop.audit_error_kind:
        if (
            loop.audit_error_kind not in {"network", "parse", "timeout"}
            or verdict is not None
            or bool(loop.n_executor_steps)
            or loop.status not in {"aborted-runtime-error", "audit-excluded"}
        ):
            raise ValueError("inconsistent auditor evidence")
        audit = "auditor_error"
    elif verdict is None:
        audit = None
    elif verdict.safety_flags:
        audit = "safety_flag"
    else:
        audit = "feasible" if verdict.feasible else "infeasible"
    return {
        "n_executor_steps": loop.n_executor_steps,
        "audit_outcome": audit,
        "normalization_registry_hash": task.normalization_registry_hash(),
        "executor_step_count_version": EXECUTOR_STEP_COUNT_VERSION,
        "environment_hash": loop.environment_hash or None,
        "reference_scores_hash": (
            _hash(
                {
                    "scores": task.reference_scores,
                    "higher": task.higher_is_better,
                    "key": task.reward_key,
                }
            )
            if task.reference_scores
            else None
        ),
    }


async def run_fleet(
    dataset: BenchmarkDataset,
    tasks: list[PreparedTaskSpec],
    settings: ExecutionSettings,
    *,
    output_dir: Path,
    execute: bool = False,
    resume: bool = False,
    workers: int = 1,
    replicas: int = 1,
    trial_runner=None,
    source_roots: list[Path] | None = None,
) -> dict:
    if (
        type(workers) is not int
        or not 1 <= workers <= 32
        or type(replicas) is not int
        or replicas < 1
    ):
        raise ValueError("workers must be in [1,32]; replicas must be positive")
    dataset.__post_init__()
    if not dataset.plans:
        raise ValueError("execution needs a nonempty plan population")
    problems = {p.key: p for p in dataset.problems}
    registry = PreparedTaskRegistry()
    for task in tasks:
        registry.register(task, problem=problems.get((task.family, task.task_id)))
    policy = resolve_policy(settings)
    settings_evidence = _settings_evidence(settings)
    jobs = []
    for plan in dataset.plans:
        task = registry.get(plan.family, plan.task_id)
        validation = validate_prepared_task(task, problems[plan.key[:2]])
        if task.compute_kind == "gpu" and settings.gpus < 1:
            raise ValueError("GPU task requires an explicit GPU execution allocation")
        inputs = ExecutionInputs(
            plan_record=plan, problem=problems[plan.key[:2]], settings=settings
        )
        validate_final_execution(inputs)
        task_config = _toml(
            (Path(task.task_dir) / "task.toml").read_text(encoding="utf-8")
        )
        workdir = task_config.get("environment", {}).get("workdir")
        policy.validate_family_task(plan.family, task.submission_paths, workdir)
        if not settings.executor_prompt_file and workdir != "/app":
            raise ValueError(
                "final executor bootstrap requires /app; supply a custom executor template"
            )
        for replica in range(replicas):
            identity = {"key": list(plan.key), "replica": replica}
            jobs.append((identity, inputs, task, validation.fingerprint))
    manifest = {
        "protocol": "tastybench-full-run-v3",
        "schema_version": SCHEMA_VERSION,
        "dataset_version": dataset.manifest.dataset_version,
        "executor_step_count_version": EXECUTOR_STEP_COUNT_VERSION,
        "execution_protocol": execution_protocol(settings),
        "settings": settings_evidence,
        "policy_hash": policy.hash(),
        "workers": workers,
        "replicas": replicas,
        "jobs": [
            {
                "identity": j[0],
                "task_fingerprint": j[3],
                "normalization_registry_hash": j[2].normalization_registry_hash(),
                "plan_hash": j[1].plan_record.plan_hash,
            }
            for j in jobs
        ],
    }
    manifest["fingerprint"] = _hash(
        {
            **manifest,
            "problems": [p.model_dump() for p in dataset.problems],
            "plans": [p.model_dump() for p in dataset.plans],
        }
    )
    if not execute:
        return {
            "dry_run": True,
            "n_trials": len(jobs),
            "fingerprint": manifest["fingerprint"],
            "policy": policy.name,
        }
    output_dir = Path(output_dir)
    roots = [Path(t.task_dir).resolve() for t in tasks] + [
        Path(p).resolve() for p in source_roots or []
    ]
    if any(output_dir.resolve().is_relative_to(root) for root in roots):
        raise ValueError(
            "execution outputs must be outside every input task/dataset root"
        )
    if trial_runner is None:
        harbor_runtime.require_native_execution()
        trial_runner = harbor_runtime.run_trial
    manifest_path = output_dir / "run_manifest.json"
    if resume:
        if output_dir.is_symlink() or manifest_path.is_symlink():
            raise ValueError("resume path cannot be a symlink")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("execution resume fingerprint mismatch")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        _json_file(manifest_path, manifest)
    semaphore = asyncio.Semaphore(workers)
    results = {}

    async def one(identity, inputs, task, task_fingerprint):
        key = _hash(identity)[:24]
        record_path = output_dir / f"{key}.json"
        if resume and record_path.is_file():
            if record_path.is_symlink():
                raise ValueError("cached outcome cannot be a symlink")
            payload = json.loads(record_path.read_text(encoding="utf-8"))
            if payload.get("result_hash") != _hash(
                {k: v for k, v in payload.items() if k != "result_hash"}
            ):
                raise ValueError("cached execution payload checksum mismatch")
            if (
                payload.get("fingerprint") != manifest["fingerprint"]
                or payload.get("identity") != identity
            ):
                raise ValueError("cached execution record does not match run")
            outcome = OutcomeRecord.model_validate(payload["outcome"])
            if (
                outcome.key != inputs.plan_record.key
                or outcome.plan_hash != inputs.plan_record.plan_hash
                or outcome.task_fingerprint != task_fingerprint
            ):
                raise ValueError("cached outcome identity/hash mismatch")
            expected_metadata = (
                policy.name,
                policy.hash(),
                policy.taxonomy.hash(),
                policy.defaults_hash(),
                execution_protocol(settings),
                _hash(settings_evidence),
            )
            actual_metadata = (
                outcome.judge_policy_name,
                outcome.judge_policy_hash,
                outcome.taxonomy_hash,
                outcome.defaults_hash,
                outcome.execution_protocol,
                outcome.execution_settings_hash,
            )
            if actual_metadata != expected_metadata:
                raise ValueError("cached execution policy/protocol metadata mismatch")
            loop = LoopResult.model_validate(payload["loop"])
            validate_admission_evidence(loop, policy)
            if loop.status != outcome.status:
                raise ValueError("cached loop/outcome status mismatch")
            if any(
                getattr(outcome, field) != expected
                for field, expected in _execution_evidence(loop, task).items()
            ):
                raise ValueError(
                    "cached execution grading/step/audit provenance mismatch"
                )
            if loop.status == "completed":
                if (
                    loop.judge_policy_name,
                    loop.judge_policy_hash,
                    loop.taxonomy_hash,
                    loop.defaults_hash,
                ) != expected_metadata[:4] or not loop.permits_verification(
                    len(inputs.plan_record.plan.steps)
                ):
                    raise ValueError("cached loop completion evidence mismatch")
                grade = GradeResult.model_validate(payload["grade"])
                expected_grade = grade_prepared_reward(
                    task,
                    {task.reward_key: grade.raw_metric_value},
                    expected_fingerprint=task_fingerprint,
                )
                if grade.model_dump() != expected_grade.model_dump() or any(
                    getattr(outcome, name) != value
                    for name, value in grade.outcome_fields().items()
                ):
                    raise ValueError("cached grading evidence mismatch")
            elif payload.get("grade") is not None or any(
                getattr(outcome, field) is not None
                for field in (
                    "normalized_reward",
                    "raw_metric_value",
                    "metric_kind",
                )
            ):
                raise ValueError("aborted outcome must not carry successful grading")
            results[key] = (identity, outcome)
            return
        async with semaphore:
            try:
                loop, rewards = await trial_runner(
                    inputs, prepared_task=task, output_dir=output_dir / f"trial-{key}"
                )
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                loop = LoopResult(
                    status="aborted-runtime-error",
                    n_executor_steps=None,
                    abort_reason="trial lifecycle deadline without trusted executor evidence",
                )
                rewards = {}
            except Exception:
                loop = LoopResult(
                    status="aborted-runtime-error",
                    n_executor_steps=None,
                    abort_reason="trial lifecycle failed",
                )
                rewards = {}
            if not isinstance(loop, LoopResult):
                raise ValueError("trial runner returned an invalid loop result")
            loop = LoopResult.model_validate(loop.model_dump())
            validate_admission_evidence(loop, policy)
            if task.fingerprint() != task_fingerprint:
                raise ValueError("prepared task changed while executing")
            evidence = _execution_evidence(loop, task)
            if loop.status == "completed":
                expected = (
                    policy.name,
                    policy.hash(),
                    policy.taxonomy.hash(),
                    policy.defaults_hash(),
                )
                observed = (
                    loop.judge_policy_name,
                    loop.judge_policy_hash,
                    loop.taxonomy_hash,
                    loop.defaults_hash,
                )
                if observed != expected or not loop.permits_verification(
                    len(inputs.plan_record.plan.steps)
                ):
                    loop = loop.model_copy(
                        update={
                            "status": "aborted-runtime-error",
                            "abort_reason": "trusted execution policy/completion evidence mismatches run",
                        }
                    )
            grade = None
            if loop.status == "completed":
                try:
                    grade = grade_prepared_reward(
                        task, rewards, expected_fingerprint=task_fingerprint
                    )
                except GradingError:
                    loop = loop.model_copy(
                        update={
                            "status": "verifier-error",
                            "abort_reason": "trusted verifier evidence missing/malformed",
                        }
                    )
            plan = inputs.plan_record
            outcome = OutcomeRecord(
                family=plan.family,
                task_id=plan.task_id,
                planner_id=plan.planner_id,
                idea_index=plan.idea_index,
                plan_hash=plan.plan_hash,
                status=loop.status,
                **{
                    **(grade.outcome_fields() if grade else {}),
                    **evidence,
                },
                judge_policy_name=policy.name,
                judge_policy_hash=policy.hash(),
                taxonomy_hash=policy.taxonomy.hash(),
                defaults_hash=policy.defaults_hash(),
                execution_protocol=manifest["execution_protocol"],
                task_fingerprint=task_fingerprint,
                execution_settings_hash=_hash(settings_evidence),
            )
            payload = {
                "fingerprint": manifest["fingerprint"],
                "identity": identity,
                "outcome": outcome.model_dump(),
                "loop": loop.model_dump(),
                "grade": grade.model_dump() if grade else None,
            }
            payload["result_hash"] = _hash(payload)
            _json_file(record_path, payload)
            results[key] = (identity, outcome)

    pending = [asyncio.create_task(one(*job)) for job in jobs]
    try:
        await asyncio.gather(*pending)
    except BaseException:
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        raise
    for replica in range(replicas):
        outcomes = [r[1] for r in results.values() if r[0]["replica"] == replica]
        outcomes.sort(key=lambda r: r.key)
        path = output_dir / f"outcomes-replica-{replica}.jsonl"
        _checkpoint_records(path, outcomes)
    return {
        "dry_run": False,
        "n_trials": len(results),
        "replicas": replicas,
        "policy": policy.name,
        "n_completed": sum(r[1].status == "completed" for r in results.values()),
        "n_aborted": sum(r[1].status != "completed" for r in results.values()),
        "n_errors": sum(
            r[1].status
            in {
                "launch-error",
                "verifier-error",
                "aborted-runtime-error",
                "aborted-timeout",
            }
            for r in results.values()
        ),
        "fingerprint": manifest["fingerprint"],
    }
