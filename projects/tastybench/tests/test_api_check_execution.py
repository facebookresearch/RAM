# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import dataclasses
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_execution_core import inputs

from tastybench.execution import api_check, apicheck
from tastybench.execution.api_check import (
    APICheckRecord,
    APIPremise,
    can_clear,
    checker_hash,
    claim_results,
    clears_infeasible,
    parse_premises,
)
from tastybench.execution.loop import run_reviewed_plan
from tastybench.execution.models import (
    AuditResult,
    ExecutionSettings,
    ReviewerVerdict,
    ReviewResult,
    StepObservation,
)
from tastybench.execution.policy import resolve_policy
from tastybench.execution.roles import RoleClients
from tastybench.schemas import AuditorVerdict

REASON = "json.JSONEncoder has no attribute encode"


def premise(
    reason=REASON,
    *,
    kind="missing_attribute",
    target="json.JSONEncoder",
    name="encode",
    index=0,
):
    return APIPremise(
        reason_index=index, kind=kind, target=target, name=name, quote=reason
    )


def record(reasons=None, *, status="refuted"):
    premises = [premise()] if reasons is None else reasons
    result = APICheckRecord(
        attempted=True,
        premises=claim_results(premises),
        checker_source_hash=checker_hash(),
        environment_hash="a" * 64,
        request_hash="b" * 64,
        premises_prompt_hash="c" * 64,
    )
    result.premises = [
        row.model_copy(update={"status": status, "evidence": "exists"})
        for row in result.premises
    ]
    return result


def envelope(result, *, output=None):
    answer = {
        "request_hash": result.request_hash,
        "environment_hash": result.environment_hash,
        "sandbox_ok": True,
        "results": [
            {"claim_id": row.claim_id, "status": "refuted", "evidence": "exists"}
            for row in result.premises
        ],
    }
    return json.dumps(
        {"cleanup_ok": True, "answer": json.dumps(answer) if output is None else output}
    )


def test_new_default_policy_binds_prompt_checker_and_security(inputs):
    policy = resolve_policy(inputs.settings)
    assert (
        inputs.settings.policy_name == policy.name == "plan_fidelity_with_api_checks_v1"
    )
    assert policy.api_check is True
    assert policy.checker_source_hash == checker_hash()
    assert policy.premises_template
    assert (
        dataclasses.replace(
            policy, premises_template=policy.premises_template + "x"
        ).hash()
        != policy.hash()
    )
    assert (
        dataclasses.replace(policy, checker_source_hash="a" * 64).hash()
        != policy.hash()
    )
    values = inputs.settings.model_dump(mode="json")
    values["policy_name"] = "final_v2"
    with pytest.raises(ValueError):
        ExecutionSettings.model_validate_json(json.dumps(values))


def test_exact_quote_and_every_reason_required():
    assert can_clear([premise()], [REASON])
    with pytest.raises(ValueError):
        parse_premises(
            '{"premises":[{"reason_index":0,"kind":"missing_attribute","target":"json.JSONEncoder","name":"encode","quote":"invented"}]}',
            [REASON],
        )
    mixed = REASON + " and requires 10 GB RAM"
    assert not can_clear([premise(mixed)], [mixed])
    assert not can_clear([premise()], [REASON, "requires more memory"])
    assert not can_clear([premise(), premise()], [REASON])
    assert not can_clear([premise(kind="other")], [REASON])


@pytest.mark.parametrize(
    "reason,kind,target,name",
    [
        (
            "json.JSONEncoder has no method item_separator",
            "missing_attribute",
            "json.JSONEncoder",
            "item_separator",
        ),
        (
            "JSONEncoder has no attribute encode",
            "missing_attribute",
            "json.JSONEncoder",
            "encode",
        ),
        (
            "json.JSONDecoder has no parameter raw_decode",
            "missing_attribute",
            "json.JSONDecoder",
            "raw_decode",
        ),
        (
            "json.JSONEncoder has no method indent",
            "missing_parameter",
            "json.JSONEncoder",
            "indent",
        ),
        (
            "json.dump does not support json.dumps",
            "missing_callable",
            "json.dumps",
            None,
        ),
        ("json is not supported", "missing_package", "json", None),
        (
            "json.JSONEncoder has no parameter encode",
            "missing_attribute",
            "json.JSONEncoder",
            "encode",
        ),
        ("JSONDecoder has no attribute raw_decode", "missing_package", "json", None),
        (
            "other.JSONEncoder has no attribute encode",
            "missing_attribute",
            "json.JSONEncoder",
            "encode",
        ),
        (
            "json.JSONEncoder.fit has no parameter indent",
            "missing_parameter",
            "json.JSONEncoder",
            "indent",
        ),
        (
            "json.JSONEncoder has no parameter indent and other=2",
            "missing_parameter",
            "json.JSONEncoder",
            "indent",
        ),
    ],
)
def test_kind_subject_object_and_parameter_identity_do_not_cross_clear(
    reason, kind, target, name
):
    assert not can_clear(
        [premise(reason, kind=kind, target=target, name=name)], [reason]
    )


@pytest.mark.parametrize(
    "field",
    ["environment_hash", "request_hash", "checker_source_hash", "premises_prompt_hash"],
)
def test_no_clear_without_all_content_bindings(field):
    value = record()
    setattr(value, field, "")
    assert not clears_infeasible([REASON], value)
    with pytest.raises(ValueError):
        APICheckRecord.model_validate({**value.model_dump(), "cleared": True})


def test_trusted_stdlib_static_checks_and_implicit_receivers():
    assert apicheck.trusted_check(
        "missing_attribute", "json.JSONEncoder", "encode"
    ) == ("refuted", "exists")
    assert apicheck.trusted_check(
        "missing_parameter", "json.JSONEncoder", "indent"
    ) == ("refuted", "exists")
    assert apicheck.trusted_check("missing_callable", "json.dumps", None) == (
        "refuted",
        "exists",
    )
    assert (
        apicheck.trusted_check("missing_parameter", "json.JSONEncoder", "self")[0]
        == "uncheckable"
    )
    assert (
        apicheck.trusted_check("missing_parameter", "json.JSONEncoder.encode", "self")[
            0
        ]
        == "uncheckable"
    )
    for name in ("scan_once", "object_hook", "missing_instance_field"):
        assert (
            apicheck.trusted_check("missing_attribute", "json.JSONDecoder", name)[0]
            == "uncheckable"
        )


@pytest.mark.parametrize(
    "mutate",
    [
        "nonzero",
        "duplicates",
        "unknown_id",
        "missing_id",
        "wrong_hash",
        "sandbox",
        "cleanup",
        "extra",
        "nan",
    ],
)
def test_first_checker_parse_identity_exit_and_cleanup_fail_closed(mutate):
    value = record()
    answer = json.loads(json.loads(envelope(value))["answer"])
    if mutate == "duplicates":
        output = (
            '{"request_hash":"'
            + value.request_hash
            + '","request_hash":"bad","environment_hash":"'
            + value.environment_hash
            + '","sandbox_ok":true,"results":[]}'
        )
        raw = envelope(value, output=output)
    elif mutate == "nan":
        raw = envelope(value, output='{"request_hash":NaN}')
    else:
        if mutate == "unknown_id":
            answer["results"][0]["claim_id"] = "other"
        elif mutate == "missing_id":
            answer["results"] = []
        elif mutate == "wrong_hash":
            answer["environment_hash"] = "bad"
        elif mutate == "sandbox":
            answer["sandbox_ok"] = False
        elif mutate == "extra":
            answer["results"][0]["raw_text"] = "SECRET_PROVIDER_BODY"
        raw = envelope(value, output=json.dumps(answer))
        if mutate == "cleanup":
            raw = json.dumps({"cleanup_ok": False, "answer": json.dumps(answer)})
    parsed = api_check._parse_check(raw, value)
    if mutate != "nonzero":
        assert parsed.checker_error
        assert not clears_infeasible([REASON], parsed)
    else:

        class Environment:
            async def exec(self, **kwargs):
                return SimpleNamespace(return_code=3, stdout=raw)

        checked = asyncio.run(
            api_check.check_in_environment(
                Environment(), value, snapshot={}, timeout_sec=1
            )
        )
        assert checked.checker_error == "runtime"
    assert "SECRET_PROVIDER_BODY" not in parsed.model_dump_json()


def test_extraction_gets_only_reasons_actual_packages_not_plan(inputs):
    class Fake:
        prompts = []

        async def complete(self, prompt):
            self.prompts.append(prompt)
            return json.dumps({"premises": [premise().model_dump()]})

    fake = Fake()
    clients = RoleClients(
        inputs.settings, resolve_policy(inputs.settings), auditor=fake
    )
    result = asyncio.run(clients.extract_premises([REASON], "numpy==2.0"))
    assert result.extraction_error == "" and result.premises_prompt_hash
    assert REASON in fake.prompts[0] and "numpy==2.0" in fake.prompts[0]
    assert inputs.plan_record.plan.proposed_method not in fake.prompts[0]
    assert inputs.problem.instruction not in fake.prompts[0]


@pytest.mark.parametrize(
    "outcome",
    [
        "cleared",
        "confirmed",
        "timeout",
        "failure",
        "invalid",
        "no_callback",
        "foreign_checker",
        "missing_bindings",
    ],
)
def test_loop_preserves_original_verdict_and_check_failures_are_infeasible(
    inputs, outcome
):
    calls = []
    original = AuditorVerdict(feasible=False, reasons=[REASON])

    async def audit(value):
        return AuditResult(verdict=original)

    async def executor(prompt, limit, turn, step):
        calls.append(step)
        return StepObservation(
            step_index=turn, plan_step_index=step, assistant_text="done"
        )

    async def reviewer(value, step):
        return ReviewResult(verdict=ReviewerVerdict(verdict="compliant"))

    async def checker(verdict, block, limit):
        assert verdict == original and limit <= 60
        if outcome == "timeout":
            raise asyncio.TimeoutError
        if outcome == "failure":
            raise RuntimeError("SECRET_PROVIDER_BODY")
        if outcome == "invalid":
            return {}
        checked = record(status="confirmed" if outcome == "confirmed" else "refuted")
        if outcome == "foreign_checker":
            checked.checker_source_hash = "e" * 64
        if outcome == "missing_bindings":
            checked.request_hash = ""
        return checked

    result = asyncio.run(
        run_reviewed_plan(
            inputs,
            execute_step=executor,
            auditor=audit,
            reviewer=reviewer,
            api_checker=None if outcome == "no_callback" else checker,
        )
    )
    assert result.original_auditor_verdict == original
    assert original.feasible is False
    if outcome == "cleared":
        assert (
            result.status == "completed"
            and result.api_check.cleared
            and len(calls) == 2
        )
    else:
        assert (
            result.status == "aborted-infeasible"
            and result.n_executor_steps == 0
            and not calls
        )
        assert not result.api_check.cleared
    assert "SECRET_PROVIDER_BODY" not in result.model_dump_json()


@pytest.mark.parametrize("kind", ["feasible", "safety", "infra"])
def test_nonqualifying_audits_do_not_request_check(inputs, kind):
    async def audit(value):
        return (
            AuditResult(error_kind="network")
            if kind == "infra"
            else AuditResult(
                verdict=AuditorVerdict(
                    feasible=kind == "feasible",
                    reasons=[REASON],
                    safety_flags=["unsafe"] if kind == "safety" else [],
                )
            )
        )

    async def checker(*args):
        pytest.fail("check must not run")

    async def executor(prompt, limit, turn, step):
        return StepObservation(step_index=turn, plan_step_index=step)

    async def review(value, step):
        return ReviewResult(verdict=ReviewerVerdict(verdict="compliant"))

    result = asyncio.run(
        run_reviewed_plan(
            inputs,
            execute_step=executor,
            auditor=audit,
            reviewer=review,
            api_checker=checker,
        )
    )
    assert result.api_check is None or not result.api_check.attempted


def test_check_cancellation_propagates(inputs):
    async def audit(value):
        return AuditResult(verdict=AuditorVerdict(feasible=False, reasons=[REASON]))

    async def checker(*args):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            run_reviewed_plan(
                inputs,
                execute_step=None,
                auditor=audit,
                reviewer=None,
                api_checker=checker,
            )
        )


def test_actual_isolated_stdlib_check_or_fail_closed_without_security(monkeypatch):
    # Fixed stdlib claims only, no third-party imports, root execution without
    # sandbox, real containers, endpoints, models or benchmark data.
    snapshot_run = subprocess.run(
        shlex.split(
            api_check.SNAPSHOT_COMMAND.replace("python ", sys.executable + " ", 1)
        ),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert snapshot_run.returncode == 0
    snapshot = json.loads(snapshot_run.stdout)
    snapshot["packages"] = {}
    value = record()
    payload = {
        "claims": [
            {
                "claim_id": "claim-0",
                "kind": "missing_attribute",
                "target": "json.JSONEncoder",
                "name": "encode",
            }
        ],
        "snapshot": snapshot,
        "environment_hash": api_check.digest(snapshot),
    }
    value.environment_hash = payload["environment_hash"]
    value.request_hash = api_check.digest(payload)
    payload["request_hash"] = value.request_hash
    scratch = "/tmp/tastybench-apicheck-" + uuid4().hex
    command = api_check.check_command(payload, scratch=scratch, timeout_sec=10)
    argv = shlex.split(command[: -len(" </dev/null")])
    argv[0] = sys.executable
    run = subprocess.run(argv, capture_output=True, text=True, timeout=15)
    assert run.returncode == 0 and not Path(scratch).exists()
    checked = api_check._parse_check(run.stdout, value)
    if checked.checker_error == "sandbox":
        assert not clears_infeasible([REASON], checked)
        pytest.skip(
            "kernel sandbox/privilege filesystem prerequisites unavailable; fail-closed path verified"
        )
    assert checked.checker_error == "", run.stdout
    assert clears_infeasible([REASON], checked)


def test_third_party_packages_never_execute_or_refute(monkeypatch, tmp_path):
    # Static metadata is allowed to be read; no model-chosen import is performed.
    class Dist:
        metadata = {"Name": "synthetic-pkg"}
        version = "1.0"

        def read_text(self, name):
            return "synthetic_pkg"

    monkeypatch.setattr(
        apicheck.importlib.metadata, "distributions", lambda **kwargs: [Dist()]
    )
    (tmp_path / "synthetic_pkg.py").write_text(
        "raise AssertionError('must never execute')\ndef exists(): pass\n",
        encoding="utf-8",
    )
    assert apicheck.static_package_check(
        "missing_callable",
        "synthetic_pkg.exists",
        None,
        {"synthetic-pkg": "1.0"},
        [str(tmp_path)],
    ) == ("uncheckable", "static_only")


@pytest.mark.parametrize(
    "status,steps,completed",
    [
        ("aborted-infeasible", 1, 0),
        ("aborted-runtime-error", 0, 0),
        ("aborted-infeasible", 0, 1),
    ],
)
def test_unresolved_api_admission_rejects_inconsistent_cached_state(
    status, steps, completed
):
    from tastybench.execution.models import ExecutionSettings, LoopResult
    from tastybench.execution.policy import resolve_policy
    from tastybench.providers import ProviderConfig
    from tastybench.schemas import AuditorVerdict

    cfg = ProviderConfig(model="synthetic")
    policy = resolve_policy(ExecutionSettings(executor=cfg, auditor=cfg, reviewer=cfg))
    loop = LoopResult(
        status=status,
        n_executor_steps=steps,
        n_plan_steps_completed=completed,
        original_auditor_verdict=AuditorVerdict(feasible=False, reasons=[REASON]),
        api_check=APICheckRecord(attempted=True, checker_error="cleanup"),
    )
    with pytest.raises(ValueError, match="unresolved API admission"):
        api_check.validate_admission_evidence(loop, policy)
    loop.status = "aborted-infeasible"
    loop.n_executor_steps = loop.n_plan_steps_completed = 0
    api_check.validate_admission_evidence(loop, policy)
