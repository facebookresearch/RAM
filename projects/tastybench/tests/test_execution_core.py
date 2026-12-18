# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import dataclasses
import hashlib
import json

import httpx
import pytest

from tastybench.execution.loop import run_reviewed_plan
from tastybench.execution.models import (
    AuditResult,
    ExecutionInputs,
    ExecutionSettings,
    ReviewerVerdict,
    ReviewResult,
    StepObservation,
)
from tastybench.execution.policy import ReviewerGuard, resolve_policy
from tastybench.execution.roles import AsyncProvider, RoleClients
from tastybench.providers import (
    MalformedResponseError,
    NetworkProviderError,
    ProviderConfig,
)
from tastybench.schemas import AuditorVerdict, Plan, PlanRecord, ProblemRecord


@pytest.fixture
def inputs():
    provider = ProviderConfig(
        model="synthetic", api_key_env="SYNTHETIC_TOKEN", retries=0
    )
    settings = ExecutionSettings(executor=provider, auditor=provider, reviewer=provider)
    plan = PlanRecord(
        family="synthetic",
        task_id="toy",
        planner_id="synthetic",
        idea_index=0,
        plan=Plan(
            problem_statement="toy",
            proposed_method="fixed method",
            steps=["step A", "step B"],
            expected_effect="toy",
        ),
    )
    return ExecutionInputs(
        plan_record=plan,
        problem=ProblemRecord(
            family="synthetic",
            task_id="toy",
            instruction="Authored toy task. submission.pkl must be ≤ 20 MB. 5-hour wall-clock.",
            installed_packages="Python",
        ),
        settings=settings,
    )


def run(inputs, verdicts, audit=None, execution_error=None):
    calls = []

    async def auditor(value):
        return audit or AuditResult(verdict=AuditorVerdict(feasible=True))

    async def executor(prompt, timeout, turn, step):
        calls.append((prompt, turn, step, timeout))
        if execution_error:
            raise execution_error
        return StepObservation(
            step_index=turn, plan_step_index=step, assistant_text="done"
        )

    async def reviewer(value, step):
        return (
            verdicts.pop(0)
            if verdicts
            else ReviewResult(verdict=ReviewerVerdict(verdict="compliant"))
        )

    result = asyncio.run(
        run_reviewed_plan(
            inputs,
            execute_step=executor,
            auditor=auditor,
            reviewer=reviewer,
            environment_block="Python==3.12",
        )
    )
    return result, calls


def verdict(label, **kwargs):
    return ReviewResult(verdict=ReviewerVerdict(verdict=label, **kwargs))


def test_success_calls_exactly_each_plan_step(inputs):
    result, calls = run(inputs, [])
    assert result.status == "completed" and result.n_plan_steps_completed == 2
    assert [c[2] for c in calls] == [0, 1]
    assert result.environment_hash and result.judge_policy_hash and result.taxonomy_hash


@pytest.mark.parametrize(
    "audit,status",
    [
        (AuditResult(error_kind="network"), "aborted-runtime-error"),
        (AuditResult(error_kind="parse"), "aborted-runtime-error"),
        (AuditResult(verdict=AuditorVerdict(feasible=False)), "aborted-infeasible"),
        (
            AuditResult(verdict=AuditorVerdict(feasible=True, safety_flags=["bad"])),
            "aborted-safety-flag",
        ),
        (
            AuditResult(verdict=AuditorVerdict(feasible=False, safety_flags=["bad"])),
            "aborted-infeasible",
        ),
    ],
)
def test_audit_gate_never_executes(inputs, audit, status):
    result, calls = run(inputs, [], audit=audit)
    assert result.status == status and not calls


def test_same_step_corrective_retry(inputs):
    result, calls = run(
        inputs,
        [
            verdict(
                "non_compliant",
                deviations=["wrong method"],
                corrective_action="Use fixed method",
            ),
            verdict("compliant"),
        ],
    )
    assert result.status == "completed"
    assert [c[2] for c in calls] == [0, 0, 1]
    assert "Use fixed method" in calls[1][0]


@pytest.mark.parametrize("r,k", [(1, 12), (4, 1), (2, 12)])
def test_disjunctive_retry_limits(inputs, r, k):
    inputs.settings.retry_r_consecutive = r
    inputs.settings.retry_k_total = k
    result, calls = run(
        inputs, [verdict("non_compliant", deviations=["wrong method"])] * 5
    )
    assert result.status == "aborted-non-compliant"
    assert len(calls) == min(r, k)
    assert result.n_executor_steps == len(calls)


def test_taxonomy_gap_immediate_zero_status(inputs):
    result, calls = run(
        inputs, [verdict("rules_underspecified", taxonomy_gap_description="unknown")]
    )
    assert result.status == "aborted-taxonomy-gap" and len(calls) == 1


def test_reviewer_errors_not_planner_fault(inputs):
    result, calls = run(inputs, [ReviewResult(error_kind="network")])
    assert result.status == "aborted-runtime-error" and result.reviewer_error_count == 1


def test_error_below_ceiling_retries_same_step(inputs):
    inputs.settings.max_reviewer_errors = 2
    result, calls = run(
        inputs, [ReviewResult(error_kind="parse"), verdict("compliant")]
    )
    assert result.status == "completed" and [c[2] for c in calls] == [0, 0, 1]


@pytest.mark.parametrize(
    "error,status",
    [
        (asyncio.TimeoutError(), "aborted-timeout"),
        (RuntimeError("safe"), "aborted-runtime-error"),
    ],
)
def test_executor_failures(inputs, error, status):
    result, calls = run(inputs, [], execution_error=error)
    assert result.status == status


def test_nonzero_executor_return_not_reviewed(inputs):
    async def audit(value):
        return AuditResult(verdict=AuditorVerdict(feasible=True))

    async def execute(prompt, timeout, turn, step):
        return StepObservation(step_index=turn, plan_step_index=step, return_code=1)

    async def review(value, step):
        raise AssertionError("must not review failed execution")

    result = asyncio.run(
        run_reviewed_plan(inputs, execute_step=execute, auditor=audit, reviewer=review)
    )
    assert result.status == "aborted-runtime-error"


def test_cancellation_propagates(inputs):
    async def audit(value):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            run_reviewed_plan(inputs, execute_step=None, auditor=audit, reviewer=None)
        )


def test_wall_budget_includes_audit(inputs):
    now = [0.0]

    async def audit(value):
        now[0] = value.settings.trial_timeout_sec + 1
        return AuditResult(verdict=AuditorVerdict(feasible=True))

    result = asyncio.run(
        run_reviewed_plan(
            inputs,
            execute_step=None,
            auditor=audit,
            reviewer=None,
            clock=lambda: now[0],
        )
    )
    assert result.status == "aborted-runtime-error"
    assert result.n_executor_steps == 0 and result.audit_error_kind == "timeout"


def test_no_steps_rejected(inputs):
    inputs.plan_record.plan.steps = []
    inputs.plan_record.plan_hash = inputs.plan_record.plan.hash()
    result, calls = run(inputs, [])
    assert result.status == "aborted-infeasible" and not calls


def test_final_wrong_contract_fails_before_models(inputs):
    inputs.problem.instruction = "Toy task without a declared budget or submission cap"
    with pytest.raises(ValueError, match="final execution"):
        run(inputs, [])


def test_hash_changes_for_every_judge_component(inputs):
    base = resolve_policy(inputs.settings)
    for field, value in [
        ("retry_r_consecutive", 1),
        ("retry_k_total", 1),
        ("max_reviewer_errors", 2),
        ("dedup_repeat_jaccard", 0),
        ("seed", 1),
    ]:
        cfg = inputs.settings.model_copy(update={field: value})
        changed = resolve_policy(cfg)
        assert changed.hash() != base.hash() and changed.name.endswith("+custom")
    assert (
        resolve_policy(inputs.settings).taxonomy.hash()
        == "8cfcdd4b55d25b5e3980c90adf1e5d95144afc54"
    )


def test_cross_step_dedup_once_then_count_retries(inputs):
    guard = ReviewerGuard(resolve_policy(inputs.settings))
    fault = verdict("non_compliant", deviations=["changed learning rate value"])
    assert (
        guard.observe(StepObservation(step_index=0, plan_step_index=0), fault) is None
    )
    guard.observe(
        StepObservation(step_index=1, plan_step_index=0), verdict("compliant")
    )
    guard.observe(StepObservation(step_index=2, plan_step_index=1), fault)
    assert guard.deduped == 1 and guard.total == 1
    guard.observe(StepObservation(step_index=3, plan_step_index=1), fault)
    guard.observe(StepObservation(step_index=4, plan_step_index=1), fault)
    assert guard.deduped == 1 and guard.total == 3


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"verdict": ReviewerVerdict(verdict="compliant"), "error_kind": "network"}],
)
def test_runtime_vs_model_result_boundary(kwargs):
    with pytest.raises(ValueError):
        ReviewResult(**kwargs)


def test_role_repair_and_redaction(inputs, monkeypatch):
    monkeypatch.setenv("SYNTHETIC_TOKEN", "synthetic-private-key")

    class Fake:
        def __init__(self):
            self.prompts = []

        async def complete(self, prompt):
            self.prompts.append(prompt)
            return json.dumps({"verdict": "non_compliant", "deviations": []})

    fake = Fake()
    clients = RoleClients(
        inputs.settings, resolve_policy(inputs.settings), reviewer=fake
    )
    step = StepObservation(
        step_index=0, plan_step_index=0, assistant_text="synthetic-private-key"
    )
    result = asyncio.run(clients.review(inputs, step))
    assert result.error_kind == "no_evidence" and len(fake.prompts) == 2
    assert all("synthetic-private-key" not in p for p in fake.prompts)


def test_role_advisory_indices_not_abort(inputs):
    class Fake:
        async def complete(self, prompt):
            return json.dumps(
                {
                    "verdict": "compliant_with_note",
                    "deviations": ["note"],
                    "matched_rules": [-1, 999, 0, 0],
                    "deviation_rules": [[999, 0]],
                    "plan_decision_underspecified": True,
                }
            )

    clients = RoleClients(
        inputs.settings, resolve_policy(inputs.settings), reviewer=Fake()
    )
    result = asyncio.run(
        clients.review(inputs, StepObservation(step_index=0, plan_step_index=0))
    )
    assert result.label == "compliant_with_note" and result.verdict.matched_rules == [0]


def test_async_transport_public_answer_only(monkeypatch):
    monkeypatch.setenv("SYNTHETIC_TOKEN", "synthetic-token")
    cfg = ProviderConfig(model="toy", api_key_env="SYNTHETIC_TOKEN", retries=0)

    def reply(request):
        return httpx.Response(
            200,
            json={
                "output": [
                    {"type": "reasoning", "text": "hidden"},
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "visible"}],
                    },
                ]
            },
        )

    async def run_call():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            return await AsyncProvider(cfg, client=client).complete("toy")

    assert asyncio.run(run_call()) == "visible"


@pytest.mark.parametrize(
    "status,error",
    [
        (401, NetworkProviderError),
        (429, NetworkProviderError),
        (500, NetworkProviderError),
        (200, MalformedResponseError),
    ],
)
def test_async_transport_failures_sanitized(monkeypatch, status, error):
    monkeypatch.setenv("SYNTHETIC_TOKEN", "synthetic-token")

    def reply(request):
        return httpx.Response(status, text="secret raw body")

    async def call():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            return await AsyncProvider(
                ProviderConfig(model="toy", api_key_env="SYNTHETIC_TOKEN", retries=0),
                client=client,
            ).complete("toy")

    with pytest.raises(error) as exc:
        asyncio.run(call())
    assert "secret raw body" not in str(exc.value)
