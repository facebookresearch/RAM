# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""One accepted plan step at a time, with synchronous review between invocations."""

from __future__ import annotations

import asyncio
import hashlib
import time

from tastybench.execution.api_check import (
    CHECK_TIMEOUT_SEC,
    APICheckRecord,
    clears_infeasible,
)
from tastybench.execution.models import (
    AuditResult,
    ExecutionInputs,
    ExecutionSettings,
    LoopResult,
    ReviewResult,
    StepObservation,
)
from tastybench.execution.policy import ReviewerGuard, resolve_policy
from tastybench.prompts import require_final_contract


def validate_final_execution(inputs):
    settings = ExecutionSettings.model_validate_json(inputs.settings.model_dump_json())
    compatible = settings.trial_timeout_sec == 18000
    try:
        require_final_contract(inputs.problem, "audit")
    except ValueError:
        compatible = False
    if not compatible and not (
        settings.auditor_prompt_file and settings.executor_prompt_file
    ):
        raise ValueError(
            "final execution requires the explicit five-hour pickle-cap/package contract; incompatible tasks require custom auditor AND executor templates"
        )
    resolve_policy(settings)


async def run_reviewed_plan(
    inputs: ExecutionInputs,
    *,
    execute_step,
    auditor,
    reviewer,
    environment_block: str = "",
    api_checker=None,
    clock=time.monotonic,
) -> LoopResult:
    """No environments or models are constructed here; all effects are injected.

    The host owns status classification. A model cannot emit an infrastructure
    error, label itself complete, or decide whether the trusted verifier runs.
    """
    validate_final_execution(inputs)
    inputs = ExecutionInputs.model_validate_json(inputs.model_dump_json())
    policy = resolve_policy(inputs.settings)
    guard = ReviewerGuard(policy)
    started = clock()
    deadline = started + inputs.settings.trial_timeout_sec
    trace = []
    completed = attempts = 0
    original_audit = None
    api_record = None

    def remaining():
        return deadline - clock()

    def result(status, reason="", audit_error=""):
        return LoopResult(
            original_auditor_verdict=original_audit,
            api_check=api_record,
            status=status,
            n_executor_steps=attempts,
            n_plan_steps_completed=completed,
            reviewer_non_compliant_count=guard.non_compliant_raw,
            reviewer_deduped_non_compliant_count=guard.deduped,
            reviewer_error_count=guard.reviewer_errors,
            reviewer_taxonomy_gap_count=guard.taxonomy_gaps,
            audit_error_kind=audit_error,
            abort_reason=reason,
            judge_policy_name=policy.name,
            judge_policy_hash=policy.hash(),
            taxonomy_hash=policy.taxonomy.hash(),
            defaults_hash=policy.defaults_hash(),
            executor_prompt_hash=hashlib.sha256(
                policy.executor_prompt().encode()
            ).hexdigest(),
            environment_hash=hashlib.sha256(environment_block.encode()).hexdigest(),
            step_trace=trace,
        )

    async def bounded(awaitable, seconds):
        if seconds <= 0:
            if hasattr(awaitable, "close"):
                awaitable.close()
            raise asyncio.TimeoutError
        value = await asyncio.wait_for(awaitable, timeout=seconds)
        if remaining() <= 0:
            raise asyncio.TimeoutError
        return value

    try:
        audit = await bounded(auditor(inputs), remaining())
    except (asyncio.TimeoutError, TimeoutError):
        return result(
            "aborted-runtime-error", "trial budget exhausted during audit", "timeout"
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        return result("aborted-runtime-error", "auditor callback failed", "network")
    if not isinstance(audit, AuditResult):
        return result("aborted-runtime-error", "invalid auditor result", "parse")
    if audit.error_kind:
        return result(
            "aborted-runtime-error", "auditor infrastructure failure", audit.error_kind
        )
    original_audit = audit.verdict.model_copy(deep=True)
    if not audit.verdict.feasible:
        api_record = APICheckRecord(
            checker_source_hash=policy.checker_source_hash,
            checker_error="not_available",
        )
        if (
            not audit.verdict.safety_flags
            and policy.api_check
            and api_checker is not None
        ):
            try:
                value = await bounded(
                    api_checker(
                        original_audit.model_copy(deep=True),
                        environment_block,
                        min(CHECK_TIMEOUT_SEC, remaining()),
                    ),
                    min(CHECK_TIMEOUT_SEC, remaining()),
                )
                if not isinstance(value, APICheckRecord):
                    api_record.checker_error = "parse"
                else:
                    api_record = APICheckRecord.model_validate(value.model_dump())
                    if api_record.checker_source_hash != policy.checker_source_hash:
                        api_record = api_record.model_copy(
                            update={"checker_error": "environment", "cleared": False}
                        )
                    else:
                        api_record.cleared = clears_infeasible(
                            original_audit.reasons, api_record
                        )
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                api_record = APICheckRecord(
                    attempted=True,
                    checker_error="timeout",
                    checker_source_hash=policy.checker_source_hash,
                )
            except Exception:
                api_record = APICheckRecord(
                    attempted=True,
                    checker_error="runtime",
                    checker_source_hash=policy.checker_source_hash,
                )
        if not api_record.cleared:
            return result("aborted-infeasible", "auditor rejected feasibility")
    if audit.verdict.safety_flags:
        return result("aborted-safety-flag", "auditor raised safety flags")
    if not inputs.plan_record.plan.steps:
        return result("aborted-infeasible", "plan has no execution steps")
    correction = ""
    original_plan_hash = inputs.plan_record.plan_hash
    while completed < len(inputs.plan_record.plan.steps):
        if inputs.plan_record.plan.hash() != original_plan_hash:
            return result(
                "aborted-runtime-error", "host plan content changed during execution"
            )
        timeout = min(inputs.settings.per_step_timeout_sec, remaining())
        if timeout <= 0:
            return result(
                "aborted-timeout" if attempts else "aborted-runtime-error",
                "trial wall-clock budget exhausted",
            )
        turn_remaining = remaining()
        family_phase = policy.family_phase(
            inputs.problem.family, turn_index=attempts, remaining=turn_remaining
        )
        prompt = policy.step_prompt(
            step_index=completed,
            total_steps=len(inputs.plan_record.plan.steps),
            this_step=inputs.plan_record.plan.steps[completed],
            corrective_action=correction,
            remaining=turn_remaining,
            timeout=timeout,
            family=inputs.problem.family,
            turn_index=attempts,
        )
        turn = attempts
        attempts += 1
        try:
            step = await bounded(
                execute_step(prompt, timeout, turn, completed), timeout
            )
        except asyncio.TimeoutError:
            return result("aborted-timeout", "executor invocation timed out")
        except asyncio.CancelledError:
            raise
        except Exception:
            return result("aborted-runtime-error", "executor invocation failed")
        if (
            not isinstance(step, StepObservation)
            or step.step_index != turn
            or step.plan_step_index != completed
        ):
            return result(
                "aborted-runtime-error", "executor returned mismatched turn identity"
            )
        if step.return_code != 0:
            return result("aborted-runtime-error", "executor command failed")
        try:
            verdict = await bounded(reviewer(inputs, step), remaining())
        except asyncio.TimeoutError:
            return result("aborted-timeout", "trial budget exhausted during review")
        except asyncio.CancelledError:
            raise
        except Exception:
            verdict = ReviewResult(error_kind="network")
        if not isinstance(verdict, ReviewResult):
            verdict = ReviewResult(error_kind="parse")
        trace.append(
            {
                "turn": turn,
                "plan_step": completed,
                "verdict": verdict.label,
                "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
                "tool_call_count": len(step.tool_calls),
                "family_overlay_hash": policy.family_overlay_hash(
                    inputs.problem.family
                ),
                "family_phase": family_phase,
            }
        )
        abort = guard.observe(step, verdict)
        if abort:
            return result(abort, "reviewer policy abort")
        if verdict.label in {"compliant", "compliant_with_note"}:
            completed += 1
            correction = ""
        elif verdict.label == "non_compliant":
            correction = verdict.verdict.corrective_action
        else:
            # Below an explicitly raised reviewer-error ceiling, retry the
            # same step; missing review is never a license to advance.
            correction = "Repeat the same step; the previous review failed."
    return result("completed")
