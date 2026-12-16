# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import base64
import json
import shlex
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")

from harbor.environments.factory import EnvironmentFactory
from test_api_check_execution import REASON, record
from test_harbor_execution import inputs, mock_sdk_lifecycle, prepared

from tastybench.execution import harbor_agent, harbor_runtime
from tastybench.execution.api_check import SNAPSHOT_COMMAND
from tastybench.execution.models import AuditResult, ReviewerVerdict, ReviewResult
from tastybench.schemas import AuditorVerdict


def setup_api_roles(monkeypatch, *, wait=False):
    class Roles:
        def __init__(self, *args):
            pass

        async def audit(self, value, block):
            return AuditResult(verdict=AuditorVerdict(feasible=False, reasons=[REASON]))

        async def extract_premises(self, reasons, block):
            assert reasons == [REASON] and block == "numpy==2.0\n"
            if wait:
                await asyncio.Event().wait()
            return record()

        async def review(self, value, step):
            return ReviewResult(verdict=ReviewerVerdict(verdict="compliant"))

    monkeypatch.setattr(harbor_agent, "RoleClients", Roles)


@pytest.mark.parametrize("failure", [None, "nonzero", "cleanup", "snapshot"])
def test_sdk_api_admission_runs_host_probe_before_first_executor_and_preserves_failures(
    tmp_path,
    prepared,
    inputs,
    monkeypatch,
    failure,
):
    environments, verification = mock_sdk_lifecycle(monkeypatch)
    setup_api_roles(monkeypatch)
    factory = EnvironmentFactory.create_environment
    events = []

    def create(*args, **kwargs):
        env = factory(*args, **kwargs)
        execute = env.exec

        async def exec_checked(command, **options):
            if command == SNAPSHOT_COMMAND:
                events.append("snapshot")
                return SimpleNamespace(
                    return_code=1 if failure == "snapshot" else 0,
                    stdout=json.dumps(
                        {
                            "python_version": "3.12.15",
                            "python_executable": "/usr/bin/python",
                            "library_roots": ["/usr/lib/python3.12"],
                        }
                    ),
                )
            if "tastybench-apicheck-" in command:
                events.append("probe")
                argv = shlex.split(command)
                payload = json.loads(base64.b64decode(argv[argv.index("-c") + 4]))
                answer = {
                    "request_hash": payload["request_hash"],
                    "environment_hash": payload["environment_hash"],
                    "sandbox_ok": True,
                    "results": [
                        {
                            "claim_id": row["claim_id"],
                            "status": "refuted",
                            "evidence": "exists",
                        }
                        for row in payload["claims"]
                    ],
                }
                return SimpleNamespace(
                    return_code=2 if failure == "nonzero" else 0,
                    stdout=json.dumps(
                        {
                            "cleanup_ok": failure != "cleanup",
                            "answer": json.dumps(answer),
                        }
                    ),
                )
            if command.startswith("timeout "):
                events.append("execute")
            return await execute(command, **options)

        env.exec = exec_checked
        return env

    monkeypatch.setattr(EnvironmentFactory, "create_environment", create)
    result, rewards = asyncio.run(
        harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "out"
        )
    )
    assert result.original_auditor_verdict.feasible is False
    assert result.original_auditor_verdict.reasons == [REASON]
    assert events[0] == "snapshot"
    if failure is None:
        assert result.status == "completed" and result.api_check.cleared
        assert events == ["snapshot", "probe", "execute", "execute"]
        assert rewards and verification
    else:
        assert result.status == "aborted-infeasible" and not result.api_check.cleared
        assert result.n_executor_steps == 0 and "execute" not in events
        assert not rewards and not verification
    assert environments[0].stops == [True]


def test_sdk_timeout_during_api_check_stays_infeasible_without_steps(
    tmp_path, prepared, inputs, monkeypatch
):
    environments, verification = mock_sdk_lifecycle(monkeypatch)
    setup_api_roles(monkeypatch, wait=True)
    inputs.settings.trial_timeout_sec = 0.02
    result, rewards = asyncio.run(
        harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "out"
        )
    )
    assert result.status == "aborted-infeasible"
    assert result.api_check.checker_error == "timeout"
    assert result.original_auditor_verdict.feasible is False
    assert result.n_executor_steps == 0 and not rewards and not verification
    assert environments[0].stops == [True]


def test_sdk_user_cancellation_during_api_check_propagates_and_cleans(
    tmp_path, prepared, inputs, monkeypatch
):
    environments, verification = mock_sdk_lifecycle(monkeypatch)
    setup_api_roles(monkeypatch, wait=True)

    async def scenario():
        task = asyncio.create_task(
            harbor_runtime._run_sdk_trial(
                inputs, prepared_task=prepared, output_dir=tmp_path / "out"
            )
        )
        while not environments or not environments[0].started:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert environments[0].stops == [True] and not verification

    asyncio.run(scenario())
