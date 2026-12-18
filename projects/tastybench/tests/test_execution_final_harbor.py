# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import hashlib
import json
import shlex

import pytest

pytest.importorskip("harbor")

from harbor.models.agent.context import AgentContext
from test_execution_runner import full_fixture
from test_harbor_execution import fake_roles, inputs, make_agent, make_env, prepared

from tastybench.execution import harbor_runtime
from tastybench.execution.harbor_agent import METADATA_KEY
from tastybench.execution.opencode import ExecutionBridgeError
from tastybench.execution.runner import run_fleet


def use_default_final(inputs):
    inputs.settings.auditor_prompt_file = None
    inputs.settings.executor_prompt_file = None
    inputs.problem.instruction = (
        "Authored unit task. submission.pkl must be ≤ 20 MB. 5-hour wall-clock."
    )
    inputs.problem.installed_packages = "numpy==2.0"


def test_default_source_system_and_step_payload_hashes_are_post_redaction(
    inputs, tmp_path, monkeypatch
):
    use_default_final(inputs)
    # Direct fake-agent unit exercise only; no real RPC/Harbor allocation.
    inputs.plan_record.plan.steps[0] += " EXECUTOR_SECRET"
    inputs.plan_record.plan_hash = inputs.plan_record.plan.hash()
    fake_roles(monkeypatch)

    async def scenario():
        agent = make_agent(tmp_path, inputs)
        env = make_env(tmp_path, inputs.settings)
        await agent.setup(env)
        context = AgentContext()
        await agent.run(inputs.problem.instruction, env, context)
        metadata = context.metadata[METADATA_KEY]
        calls = [
            (command, kwargs)
            for command, kwargs in env.commands
            if command.startswith("timeout ")
        ]
        assert len(calls) == 2
        for index, (command, kwargs) in enumerate(calls):
            config = json.loads(kwargs["env"]["OPENCODE_CONFIG_CONTENT"])
            bootstrap = config["agent"]["tastybench"]["prompt"]
            assert bootstrap == agent._bootstrap()
            assert bootstrap.startswith(
                "You will be given an AI problem and an idea and plan to solve it."
            )
            assert "COMPLETE OpenCode tool-calling turn" in bootstrap
            assert "EXECUTOR_SECRET" not in bootstrap
            assert (
                metadata["bootstrap_payload_hash"]
                == hashlib.sha256(bootstrap.encode()).hexdigest()
            )
            argv = shlex.split(command)
            payload = argv[argv.index("--") + 1]
            assert payload.startswith(f"You are now on **plan step {index} of 2**")
            assert "You will be given an AI problem" not in payload
            assert "EXECUTOR_SECRET" not in payload
            assert (
                metadata["step_payload_hashes"][index]["sha256"]
                == hashlib.sha256(payload.encode()).hexdigest()
            )
            assert (
                kwargs["env"]["PIP_NO_INDEX"] == kwargs["env"]["HF_HUB_OFFLINE"] == "1"
            )
        assert not env._merge_env(None)
        assert (
            agent.loop_result.executor_prompt_hash != metadata["bootstrap_payload_hash"]
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("mismatch", ["workspace", "shared_memory"])
def test_default_source_environment_assumptions_fail_closed_before_model(
    inputs, tmp_path, mismatch
):
    use_default_final(inputs)

    async def scenario():
        agent = make_agent(tmp_path, inputs)
        env = make_env(tmp_path, inputs.settings)
        if mismatch == "workspace":
            env.task_env_config.workdir = "/workspace"
        else:
            env.shared_memory_bytes = 32 * 1024 * 1024
        with pytest.raises(ExecutionBridgeError):
            await agent.setup(env)
        assert agent.loop_result.status == "aborted-runtime-error"
        assert not any(
            command.startswith("timeout ") or "opencode --version" in command
            for command, _ in env.commands
        )

    asyncio.run(scenario())


def test_invalid_final_runtime_contract_stops_before_sdk_or_output(
    inputs, prepared, tmp_path, monkeypatch
):
    inputs.settings.auditor_prompt_file = inputs.settings.executor_prompt_file = None

    def forbidden():
        pytest.fail("SDK must not load for an incompatible final contract")

    monkeypatch.setattr(harbor_runtime, "_sdk", forbidden)
    with pytest.raises(ValueError, match="custom auditor AND executor"):
        asyncio.run(
            harbor_runtime._run_sdk_trial(
                inputs, prepared_task=prepared, output_dir=tmp_path / "out"
            )
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("execute", [False, True])
def test_invalid_final_fleet_contract_stops_before_preflight_success_or_writes(
    full_fixture, tmp_path, execute
):
    data, spec, settings = full_fixture
    settings.auditor_prompt_file = settings.executor_prompt_file = None

    async def forbidden(*args, **kwargs):
        pytest.fail("incompatible final task must not invoke a runner")

    with pytest.raises(ValueError, match="custom auditor AND executor"):
        asyncio.run(
            run_fleet(
                data,
                [spec],
                settings,
                output_dir=tmp_path / "out",
                execute=execute,
                trial_runner=forbidden,
            )
        )
    assert not (tmp_path / "out").exists()
