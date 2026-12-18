# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")

from harbor.agents.factory import AgentFactory
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.factory import EnvironmentFactory
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import EnvironmentConfig as TaskEnvironmentConfig
from harbor.models.trial.config import AgentConfig
from harbor.models.trial.paths import TrialPaths
from harbor.models.verifier.result import VerifierResult
from harbor.trial.single_step import SingleStepTrial
from harbor.trial.trial import Trial

from tastybench.execution import harbor_agent, harbor_runtime
from tastybench.execution.harbor_agent import (
    METADATA_KEY,
    ReviewedExecutionAborted,
    ReviewedPlanAgent,
)
from tastybench.execution.models import (
    AuditResult,
    ExecutionInputs,
    ExecutionSettings,
    ReviewerVerdict,
    ReviewResult,
)
from tastybench.execution.opencode import (
    AUTHORITATIVE_PACKAGES_PREFIX,
    ExecutionBridgeError,
)
from tastybench.execution.tasks import PreparedTaskSpec, validate_prepared_task
from tastybench.providers import ProviderConfig
from tastybench.schemas import AuditorVerdict, Plan, PlanRecord, ProblemRecord


@pytest.fixture
def prepared(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec_path = root / "examples/full_synthetic_task/prepared_task.json"
    data = json.loads(spec_path.read_text())
    source = spec_path.parent / data["task_dir"]
    target = tmp_path / "task"
    for name in data["file_manifest"]:
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, dest)
    # SDK lifecycle tests permit model networking structurally but mock every
    # environment/model effect. The published synthetic task stays no-network.
    config_path = target / "task.toml"
    text = config_path.read_text()
    head, rest = text.split("[verifier]", 1)
    head = head.replace('network_mode = "no-network"', 'network_mode = "public"')
    config_path.write_text(head + "[verifier]" + rest)
    data["task_dir"] = target
    return PreparedTaskSpec(**data)


@pytest.fixture
def inputs(prepared, monkeypatch, tmp_path):
    configs = {}
    for role in ["executor", "auditor", "reviewer"]:
        name = "TEST_" + role.upper() + "_KEY"
        monkeypatch.setenv(name, role.upper() + "_SECRET")
        configs[role] = ProviderConfig(model="synthetic-public", api_key_env=name)
    problem = ProblemRecord(
        family=prepared.family,
        task_id=prepared.task_id,
        instruction=(Path(prepared.task_dir) / "instruction.md").read_text(),
        installed_packages=prepared.installed_packages,
    )
    plan = PlanRecord(
        family=prepared.family,
        task_id=prepared.task_id,
        planner_id="synthetic-planner",
        idea_index=0,
        plan=Plan(
            problem_statement="Affine prediction",
            proposed_method="Fit affine model",
            steps=["Implement predictor", "Save submission"],
            expected_effect="Fit the relation",
        ),
    )
    audit_file = tmp_path / "authored-auditor.md"
    executor_file = tmp_path / "authored-executor.md"
    audit_file.write_text(
        "Audit this authored synthetic task and return the strict feasibility JSON.",
        encoding="utf-8",
    )
    executor_file.write_text(
        "Authored synthetic execution\n{problem}\n{proposed_method}\n{steps}\n{defaults}\n{container_spec}\n{per_call_limit}\n{trial_wall_limit}\n{submission_rule}",
        encoding="utf-8",
    )
    return ExecutionInputs(
        plan_record=plan,
        problem=problem,
        settings=ExecutionSettings(
            **configs,
            auditor_prompt_file=str(audit_file),
            executor_prompt_file=str(executor_file),
        ),
    )


class FakeEnvironment(BaseEnvironment):
    """Real SDK BaseEnvironment constructor, fake environment effects only."""

    def __init__(self, *args, **kwargs):
        self.commands = []
        self.stops = []
        self.snapshot_code = 0
        self.step_code = 0
        self.error_event = False
        self.started = False
        self.shared_memory_bytes = 64 * 1024 * 1024
        super().__init__(*args, **kwargs)

    @staticmethod
    def type():
        return "synthetic-sdk-environment"

    @property
    def capabilities(self):
        return EnvironmentCapabilities(disable_internet=True, mounted=False)

    def _validate_definition(self):
        pass

    async def start(self, force_build=False):
        self.started = True

    async def stop(self, delete=True):
        self.stops.append(delete)

    async def upload_file(self, source_path, target_path):
        pass

    async def upload_dir(self, source_dir, target_dir):
        pass

    async def download_file(self, source_path, target_path):
        pass

    async def download_dir(self, source_dir, target_dir):
        pass

    async def exec(self, command, timeout_sec=None, **kwargs):
        if kwargs.get("env") is not None:
            kwargs["env"] = self._merge_env(kwargs["env"])
        self.commands.append((command, kwargs))
        if "os.statvfs('/dev/shm')" in command:
            return ExecResult(
                return_code=0, stdout=str(self.shared_memory_bytes) + "\n"
            )
        if "opencode --version" in command:
            return ExecResult(return_code=0, stdout="1.19.5\n")
        if "command -v opencode" in command:
            return ExecResult(return_code=0, stdout="/usr/bin/opencode\n")
        if "command -v bash" in command:
            return ExecResult(
                return_code=0, stdout="/bin/bash\n/usr/bin/timeout\n/usr/bin/python\n"
            )
        if command == "python -m pip freeze":
            return ExecResult(
                return_code=self.snapshot_code,
                stdout="numpy==2.0\n",
                stderr="PRIVATE_PROVIDER_BODY",
            )
        if command.startswith("timeout "):
            if self.error_event:
                stdout = json.dumps(
                    {
                        "type": "error",
                        "sessionID": "ses_synthetic",
                        "error": {"message": "PRIVATE_PROVIDER_BODY EXECUTOR_SECRET"},
                    }
                )
            else:
                stdout = "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "reasoning",
                                "sessionID": "ses_synthetic",
                                "part": {
                                    "type": "reasoning",
                                    "text": "HIDDEN_REASONING",
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "type": "text",
                                "sessionID": "ses_synthetic",
                                "part": {
                                    "type": "text",
                                    "text": "done EXECUTOR_SECRET AUDITOR_SECRET REVIEWER_SECRET",
                                },
                            }
                        ),
                        json.dumps(
                            {
                                "type": "tool_use",
                                "sessionID": "ses_synthetic",
                                "part": {
                                    "type": "tool",
                                    "tool": "edit",
                                    "state": {
                                        "status": "completed",
                                        "input": {"filePath": "/app/submission.py"},
                                        "output": "saved",
                                        "metadata": {"diff": "+ EXECUTOR_SECRET"},
                                    },
                                },
                            }
                        ),
                    ]
                )
            return ExecResult(return_code=self.step_code, stdout=stdout)
        return ExecResult(return_code=0, stdout="")


def make_env(tmp_path, settings, *, original_cpus=1, original_memory=256):
    return FakeEnvironment(
        environment_dir=tmp_path,
        environment_name="synthetic",
        session_id="synthetic-env",
        trial_paths=TrialPaths(trial_dir=tmp_path / "sdk-trial"),
        task_env_config=TaskEnvironmentConfig(
            cpus=original_cpus, memory_mb=original_memory, gpus=0, workdir="/app"
        ),
        override_cpus=settings.cpus,
        override_memory_mb=settings.memory_mb,
        override_gpus=settings.gpus,
        cpu_enforcement_policy="limit",
        memory_enforcement_policy="limit",
    )


def make_agent(tmp_path, inputs):
    config = AgentConfig(
        import_path=harbor_runtime.AGENT_IMPORT_PATH,
        kwargs={
            "execution_inputs": inputs.model_dump(mode="json"),
            "environment_configuration": {"synthetic": True},
            "task_fingerprint": "synthetic-fingerprint",
        },
    )
    AgentFactory.run_preflight(config)
    return AgentFactory.create_agent_from_config(config, logs_dir=tmp_path / "agent")


def fake_roles(monkeypatch, *, verdict="compliant", feasible=True, wait_audit=False):
    evidence = []

    class FakeRoles:
        def __init__(self, settings, policy):
            pass

        async def audit(self, inputs, environment_block=""):
            evidence.append(("audit", environment_block))
            if wait_audit:
                await asyncio.Event().wait()
            return AuditResult(verdict=AuditorVerdict(feasible=feasible))

        async def review(self, inputs, step):
            evidence.append(("review", step.model_dump_json()))
            return ReviewResult(
                verdict=ReviewerVerdict(
                    verdict=verdict,
                    deviations=["changed method"] if verdict == "non_compliant" else [],
                )
            )

    monkeypatch.setattr(harbor_agent, "RoleClients", FakeRoles)
    monkeypatch.setattr(
        harbor_agent.ReviewedPlanAgent,
        "_open_executor_session",
        lambda agent: harbor_agent.OpenCodeSession(
            agent.inputs.settings.executor,
            broker_base_url="http://127.0.0.1:19838/v1",
            trial_token="synthetic-trial-token",
            redactor=agent.redactor,
        ),
    )
    return evidence


def test_actual_factory_serialized_kwargs_and_effective_resource_constructor(
    tmp_path, inputs, monkeypatch
):
    evidence = fake_roles(monkeypatch)

    async def scenario():
        agent = make_agent(tmp_path, inputs)
        assert isinstance(agent, ReviewedPlanAgent)
        assert isinstance(agent.inputs.settings.executor, ProviderConfig)
        env = make_env(tmp_path, inputs.settings, original_cpus=1, original_memory=256)
        assert env._effective_cpus == 2 and env._effective_memory_mb == 8192
        await agent.setup(env)
        context = AgentContext()
        await agent.run(inputs.problem.instruction, env, context)
        assert agent.loop_result.status == "completed"
        assert agent.loop_result.n_plan_steps_completed == 2
        meta = context.metadata[METADATA_KEY]
        effective = meta["environment_configuration"]["effective_task_environment"]
        assert effective["cpus"] == 2 and effective["memory_mb"] == 8192
        assert meta["actual_installed_packages"] == "numpy==2.0\n"
        assert meta["package_snapshot_hash"] and agent.loop_result.environment_hash
        serialized = json.dumps(meta)
        for secret in [
            "EXECUTOR_SECRET",
            "AUDITOR_SECRET",
            "REVIEWER_SECRET",
            "HIDDEN_REASONING",
            "PRIVATE_PROVIDER_BODY",
        ]:
            assert secret not in serialized
        commands = [
            command for command, _ in env.commands if command.startswith("timeout ")
        ]
        assert len(commands) == 2
        assert (
            "--session" not in commands[0] and "--session ses_synthetic" in commands[1]
        )
        assert [phase for phase, _ in evidence] == ["audit", "review", "review"]
        assert all("SECRET" not in text for _, text in evidence)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "failure",
    ["snapshot", "authoritative_mismatch", "nonzero", "error_event", "infeasible"],
)
def test_agent_aborts_with_trusted_memory_result_no_provider_body(
    tmp_path, inputs, monkeypatch, failure
):
    fake_roles(monkeypatch, feasible=failure != "infeasible")
    if failure == "authoritative_mismatch":
        inputs.problem.installed_packages = (
            AUTHORITATIVE_PACKAGES_PREFIX + "pandas==2.0\n"
        )

    async def scenario():
        agent = make_agent(tmp_path, inputs)
        env = make_env(tmp_path, inputs.settings)
        env.snapshot_code = 1 if failure == "snapshot" else 0
        env.step_code = 3 if failure == "nonzero" else 0
        env.error_event = failure == "error_event"
        if failure in {"snapshot", "authoritative_mismatch"}:
            with pytest.raises(ExecutionBridgeError):
                await agent.setup(env)
            assert agent.loop_result.status == "aborted-runtime-error"
        else:
            await agent.setup(env)
            context = AgentContext()
            with pytest.raises(ReviewedExecutionAborted):
                await agent.run(inputs.problem.instruction, env, context)
            assert (
                context.metadata[METADATA_KEY]["loop_result"]["status"] != "completed"
            )
        assert "PRIVATE_PROVIDER_BODY" not in agent.loop_result.model_dump_json()

    asyncio.run(scenario())


def mock_sdk_lifecycle(monkeypatch, *, failure=None, wait_audit=False):
    environments, verification = [], []
    fake_roles(monkeypatch, feasible=failure != "infeasible", wait_audit=wait_audit)

    def create_environment(*args, **kwargs):
        env = FakeEnvironment(**kwargs)
        if failure == "snapshot":
            env.snapshot_code = 1
        if failure == "nonzero":
            env.step_code = 2
        environments.append(env)
        return env

    monkeypatch.setattr(EnvironmentFactory, "create_environment", create_environment)

    async def no_logs(self):
        pass

    async def no_artifacts(self, **kwargs):
        pass

    async def verifier(self, **kwargs):
        verification.append(kwargs)
        return VerifierResult(rewards={"reward": 0.25})

    monkeypatch.setattr(Trial, "_download_agent_logs", no_logs)
    monkeypatch.setattr(Trial, "_upload_agent_logs", no_logs)
    monkeypatch.setattr(SingleStepTrial, "_collect_artifacts", no_artifacts)
    monkeypatch.setattr(Trial, "_run_separate_verifier", verifier)
    return environments, verification


@pytest.mark.parametrize("failure", [None, "snapshot", "nonzero", "infeasible"])
def test_actual_sdk_trial_create_run_lifecycle_and_abort_blocks_verification(
    tmp_path, prepared, inputs, monkeypatch, failure
):
    environments, verification = mock_sdk_lifecycle(monkeypatch, failure=failure)

    async def scenario():
        loop, rewards = await harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "output"
        )
        if failure is None:
            assert loop.status == "completed"
            assert rewards == {"reward": 0.25}
            assert len(verification) == 1
        else:
            assert loop.status != "completed"
            assert rewards == {}
            assert verification == []
        assert len(environments) == 1
        assert environments[0].stops == [True]
        config = json.loads((tmp_path / "output/config.json").read_text())
        assert config["agent"]["import_path"] == harbor_runtime.AGENT_IMPORT_PATH
        assert not config.get("environment", {}).get("mounts")
        assert config.get("user_agent") is None

    asyncio.run(scenario())


def test_actual_sdk_outer_agent_timeout_blocks_verification_and_cleans(
    tmp_path, prepared, inputs, monkeypatch
):
    environments, verification = mock_sdk_lifecycle(monkeypatch, wait_audit=True)
    inputs.settings.trial_timeout_sec = 0.02

    async def scenario():
        loop, rewards = await harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "output"
        )
        assert (
            loop.status == "aborted-runtime-error"
            and loop.audit_error_kind == "timeout"
        )
        assert loop.n_executor_steps == 0
        assert rewards == {} and verification == []
        assert environments[0].stops == [True]

    asyncio.run(scenario())


@pytest.mark.parametrize("typed", [True, False])
def test_separate_verifier_timeout_is_not_charged_to_the_planner(
    tmp_path, prepared, inputs, monkeypatch, typed
):
    from harbor.trial.errors import VerifierTimeoutError

    environments, verification = mock_sdk_lifecycle(monkeypatch)

    async def verifier(self, **kwargs):
        verification.append(kwargs)
        raise (VerifierTimeoutError if typed else TimeoutError)("PRIVATE_PROVIDER_BODY")

    monkeypatch.setattr(Trial, "_run_separate_verifier", verifier)
    loop, rewards = asyncio.run(
        harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "output"
        )
    )
    assert loop.status == "verifier-error"
    assert loop.n_executor_steps == loop.n_plan_steps_completed == 2
    assert not rewards and len(verification) == 1 and environments[0].stops == [True]
    assert "PRIVATE_PROVIDER_BODY" not in loop.model_dump_json()


def test_setup_clock_is_not_an_executor_timeout(
    tmp_path, prepared, inputs, monkeypatch
):
    environments, verification = mock_sdk_lifecycle(monkeypatch)

    async def setup(self, *args, **kwargs):
        raise TimeoutError("PRIVATE_PROVIDER_BODY")

    monkeypatch.setattr(harbor_agent.OpenCodeSession, "setup", setup)
    loop, rewards = asyncio.run(
        harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "output"
        )
    )
    assert loop.status == "aborted-runtime-error" and loop.n_executor_steps == 0
    assert not rewards and not verification and environments[0].stops == [True]


@pytest.mark.parametrize("contradiction", ["safety", "audit_error"])
def test_pinned_sdk_blocks_contradictory_host_completion(
    tmp_path, prepared, inputs, monkeypatch, contradiction
):
    environments, verification = mock_sdk_lifecycle(monkeypatch)
    original = ReviewedPlanAgent.run

    async def malformed(self, *args, **kwargs):
        await original(self, *args, **kwargs)
        if contradiction == "safety":
            self.loop_result.original_auditor_verdict = AuditorVerdict(
                feasible=True, safety_flags=["unsafe"]
            )
        else:
            self.loop_result.audit_error_kind = "timeout"

    monkeypatch.setattr(ReviewedPlanAgent, "run", malformed)
    loop, rewards = asyncio.run(
        harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "output"
        )
    )
    assert loop.status != "completed"
    assert not rewards and not verification and environments[0].stops == [True]


def test_actual_sdk_caller_cancellation_cleans_and_never_verifies(
    tmp_path, prepared, inputs, monkeypatch
):
    environments, verification = mock_sdk_lifecycle(monkeypatch, wait_audit=True)

    async def scenario():
        task = asyncio.create_task(
            harbor_runtime._run_sdk_trial(
                inputs, prepared_task=prepared, output_dir=tmp_path / "output"
            )
        )
        while not environments or not environments[0].started:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert verification == []
        assert environments[0].stops == [True]

    asyncio.run(scenario())


def test_shared_verifier_rejected_before_sdk_or_output(
    tmp_path, prepared, inputs, monkeypatch
):
    path = Path(prepared.task_dir) / "task.toml"
    path.write_text(
        path.read_text().replace(
            'environment_mode = "separate"', 'environment_mode = "shared"'
        )
    )

    async def unexpected(config):
        pytest.fail("shared verifier must not create a trial")

    monkeypatch.setattr(Trial, "create", unexpected)
    with pytest.raises(ValueError, match="separate"):
        asyncio.run(
            harbor_runtime._run_sdk_trial(
                inputs, prepared_task=prepared, output_dir=tmp_path / "output"
            )
        )
    assert not (tmp_path / "output").exists()


def test_protocol_is_task_independent_and_changes_with_model_policy_budget(inputs):
    before = harbor_runtime.execution_protocol(inputs.settings)
    inputs.problem.instruction += "changed task"
    inputs.problem.installed_packages += "changed packages"
    assert harbor_runtime.execution_protocol(inputs.settings) == before
    settings = inputs.settings.model_copy(update={"per_step_timeout_sec": 1000})
    assert harbor_runtime.execution_protocol(settings) != before


def test_harbor_creation_failure_is_a_zero_step_launch_error(
    tmp_path, prepared, inputs, monkeypatch
):
    async def fail(config):
        raise RuntimeError("PRIVATE_PROVIDER_BODY")

    monkeypatch.setattr(Trial, "create", fail)
    loop, rewards = asyncio.run(
        harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "output"
        )
    )
    assert loop.status == "launch-error" and loop.n_executor_steps == 0
    assert rewards == {} and "PRIVATE_PROVIDER_BODY" not in loop.model_dump_json()


@pytest.mark.parametrize(
    "value", [None, {}, {"reward": True}, {"reward": "0.25"}, {"reward": float("nan")}]
)
def test_invalid_rewards_are_not_fabricated_or_coerced(value):
    with pytest.raises(ExecutionBridgeError):
        harbor_runtime._rewards(value)


@pytest.mark.parametrize(
    "status",
    [
        "aborted-infeasible",
        "aborted-safety-flag",
        "aborted-non-compliant",
        "aborted-taxonomy-gap",
    ],
)
@pytest.mark.parametrize("timeout", [False, True])
def test_sdk_fake_late_failure_preserves_known_planner_fault(
    tmp_path, prepared, inputs, monkeypatch, status, timeout
):
    original = harbor_runtime._failure(inputs, "established planner fault").model_copy(
        update={"status": status}
    )

    class FakeTrial:
        agent = SimpleNamespace(loop_result=original, loop_status_established=True)

        def add_hook(self, event, hook):
            pass

        async def run(self):
            if timeout:
                raise TimeoutError("PRIVATE_PROVIDER_BODY")
            raise RuntimeError("PRIVATE_PROVIDER_BODY")

    async def create(config):
        return FakeTrial()

    monkeypatch.setattr(Trial, "create", create)
    loop, rewards = asyncio.run(
        harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "output"
        )
    )
    assert loop.status == status
    assert loop.abort_reason == "established planner fault"
    assert loop.cleanup_error_kind == ("timeout" if timeout else "runtime")
    assert rewards == {}
    assert "PRIVATE_PROVIDER_BODY" not in loop.model_dump_json()


@pytest.mark.parametrize("timeout", [False, True])
def test_actual_sdk_finalize_failure_preserves_infeasible_classification(
    tmp_path, prepared, inputs, monkeypatch, timeout
):
    environments, verification = mock_sdk_lifecycle(monkeypatch, failure="infeasible")
    original = Trial._finalize

    async def fail_after_cleanup(self):
        await original(self)
        if timeout:
            raise TimeoutError("PRIVATE_PROVIDER_BODY")
        raise RuntimeError("PRIVATE_PROVIDER_BODY")

    monkeypatch.setattr(Trial, "_finalize", fail_after_cleanup)
    loop, rewards = asyncio.run(
        harbor_runtime._run_sdk_trial(
            inputs, prepared_task=prepared, output_dir=tmp_path / "output"
        )
    )
    assert loop.status == "aborted-infeasible"
    assert loop.cleanup_error_kind == ("timeout" if timeout else "runtime")
    assert loop.abort_reason == "auditor rejected feasibility"
    assert rewards == {} and verification == []
    assert environments[0].stops == [True]


def test_no_network_rejected_before_sdk_import_or_output(
    tmp_path, prepared, inputs, monkeypatch
):
    path = Path(prepared.task_dir) / "task.toml"
    text = path.read_text()
    head, rest = text.split("[verifier]", 1)
    head = head.replace('network_mode = "public"', 'network_mode = "no-network"')
    path.write_text(head + "[verifier]" + rest)

    def unexpected():
        pytest.fail("incompatible network must be rejected before SDK lifecycle/import")

    monkeypatch.setattr(harbor_runtime, "_sdk", unexpected)
    with pytest.raises(ExecutionBridgeError, match="no-network"):
        asyncio.run(
            harbor_runtime._run_sdk_trial(
                inputs, prepared_task=prepared, output_dir=tmp_path / "output"
            )
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "hosts,allowed",
    [
        (["api.openai.com"], True),
        (["*.openai.com"], True),
        (["registry.npmjs.org"], False),
        ([], False),
    ],
)
def test_agent_allowlist_must_permit_model_hostname(hosts, allowed):
    config = {
        "environment": {"network_mode": "no-network"},
        "agent": {"network_mode": "allowlist", "allowed_hosts": hosts},
    }
    if allowed:
        harbor_runtime.validate_model_network(config, ProviderConfig(model="public"))
    else:
        with pytest.raises(ExecutionBridgeError, match="model hostname"):
            harbor_runtime.validate_model_network(
                config, ProviderConfig(model="public")
            )
