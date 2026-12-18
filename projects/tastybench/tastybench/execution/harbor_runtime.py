# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Opt-in public Harbor trial launcher. SDK imports are strictly lazy."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

from tastybench.execution.api_check import validate_admission_evidence
from tastybench.execution.loop import validate_final_execution
from tastybench.execution.models import ExecutionInputs, ExecutionSettings, LoopResult
from tastybench.execution.opencode import (
    OPENCODE_VERSION,
    ExecutionBridgeError,
    SecretRedactor,
)
from tastybench.execution.policy import resolve_policy
from tastybench.execution.tasks import PreparedTaskSpec, _toml, validate_prepared_task
from tastybench.providers import Provider
from tastybench.schemas import EXECUTOR_STEP_COUNT_VERSION
from tastybench.scoring.normalization import GRADING_FAILURE_SENTINEL

AGENT_IMPORT_PATH = "tastybench.execution.harbor_agent:ReviewedPlanAgent"
HARBOR_VERSION = "0.24.0"


def execution_protocol(settings: ExecutionSettings) -> str:
    """Stable across tasks/packages; changes in models/budgets/policy are labeled."""
    policy = resolve_policy(settings)
    payload = {
        "implementation": "public_harbor_opencode_v3",
        "score_protocol": "normalized_reward_v2",
        "executor_step_count_version": EXECUTOR_STEP_COUNT_VERSION,
        "harbor_version": HARBOR_VERSION,
        "opencode_version": settings.opencode_version,
        "policy_hash": policy.hash(),
        "roles": {
            role: Provider(getattr(settings, role)).provenance()
            for role in ("executor", "auditor", "reviewer")
        },
        "budgets": {
            name: getattr(settings, name)
            for name in (
                "trial_timeout_sec",
                "per_step_timeout_sec",
                "setup_timeout_sec",
                "verifier_timeout_sec",
                "cpus",
                "memory_mb",
                "gpus",
                "backend",
            )
        },
        "permission_protocol": "isolated_task_tools_no_web_or_external_directories_v1",
        "verifier_environment_mode": "separate",
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return "public_harbor_opencode_v3:" + digest


def _sdk():
    if sys.version_info < (3, 12):
        raise ExecutionBridgeError("full Harbor execution requires Python >=3.12")
    try:
        version = importlib.metadata.version("harbor")
    except importlib.metadata.PackageNotFoundError:
        raise ExecutionBridgeError(
            "install tastybench[execution] to use public Harbor execution"
        ) from None
    if version != HARBOR_VERSION:
        raise ExecutionBridgeError(
            "this execution bridge requires public Harbor 0.24.0"
        )
    from harbor.models.task.config import TaskConfig
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig
    from harbor.models.trial.config import TaskConfig as TrialTaskConfig
    from harbor.models.trial.config import TrialConfig, VerifierConfig
    from harbor.trial.hooks import TrialEvent
    from harbor.trial.trial import Trial

    return (
        TaskConfig,
        AgentConfig,
        EnvironmentConfig,
        TrialTaskConfig,
        TrialConfig,
        VerifierConfig,
        TrialEvent,
        Trial,
    )


def validate_model_network(task_config: dict, provider) -> None:
    """Honor caller-prepared network restrictions; never widen model access."""
    baseline = task_config.get("environment", {})
    agent = task_config.get("agent", {})
    mode = agent.get("network_mode") or baseline.get("network_mode", "public")
    hosts = (
        agent.get("allowed_hosts")
        if agent.get("network_mode")
        else baseline.get("allowed_hosts")
    )
    if mode == "no-network":
        raise ExecutionBridgeError(
            "remote OpenCode model requires an explicitly permitted agent network; no-network is incompatible"
        )
    if mode == "allowlist":
        hostname = (urlsplit(provider.base_url).hostname or "").lower()
        if not any(
            hostname == host.lower()
            or (host.startswith("*.") and hostname.endswith(host[1:].lower()))
            for host in hosts or []
        ):
            raise ExecutionBridgeError(
                "agent network allowlist must explicitly permit the configured model hostname"
            )


def _validate_bridge_config(task_config, file_manifest: list[str]) -> None:
    if task_config.steps:
        raise ExecutionBridgeError(
            "public bridge does not support Harbor multi-step tasks"
        )
    if task_config.verifier.environment_mode != "separate":
        raise ExecutionBridgeError(
            "task.toml must explicitly require a separate verifier environment"
        )
    configurations = [task_config.environment]
    if task_config.verifier.environment is not None:
        configurations.append(task_config.verifier.environment)
    for config in configurations:
        if config.os != "linux":
            raise ExecutionBridgeError("public bridge supports Linux task images only")
        if config.mcp_servers or config.skills_dir:
            raise ExecutionBridgeError(
                "MCP servers and external skills are unsupported"
            )
        if any(
            "${" in value
            or re.search(r"(?i)KEY|TOKEN|PASSWORD|SECRET|AUTHORIZATION", key)
            for key, value in config.env.items()
        ):
            raise ExecutionBridgeError(
                "host/task credential forwarding is unsupported by this bridge"
            )
    if any(
        "${" in value or re.search(r"(?i)KEY|TOKEN|PASSWORD|SECRET|AUTHORIZATION", key)
        for key, value in task_config.verifier.env.items()
    ):
        raise ExecutionBridgeError("verifier credential forwarding is unsupported")
    workdir = task_config.environment.workdir
    if (
        not workdir
        or not workdir.startswith("/")
        or workdir == "/"
        or ".." in Path(workdir).parts
    ):
        raise ExecutionBridgeError(
            "task requires an explicit non-root absolute workspace directory"
        )
    compose_names = {
        "docker-compose.yml",
        "docker-compose.yaml",
        "compose.yml",
        "compose.yaml",
    }
    if any(Path(filename).name in compose_names for filename in file_manifest):
        raise ExecutionBridgeError(
            "compose tasks can add host mounts and are unsupported by this bridge"
        )


def _failure(
    inputs: ExecutionInputs,
    reason: str,
    *,
    launch_error: bool = False,
) -> LoopResult:
    policy = resolve_policy(inputs.settings)
    return LoopResult(
        status="launch-error" if launch_error else "aborted-runtime-error",
        n_executor_steps=0 if launch_error else None,
        abort_reason=reason,
        judge_policy_name=policy.name,
        judge_policy_hash=policy.hash(),
        taxonomy_hash=policy.taxonomy.hash(),
        defaults_hash=policy.defaults_hash(),
        executor_prompt_hash=hashlib.sha256(
            policy.executor_prompt().encode()
        ).hexdigest(),
    )


def _rewards(value) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise ExecutionBridgeError("trusted verifier returned no reward mapping")
    result = {}
    for key, reward in value.items():
        if not isinstance(key, str) or type(reward) not in (int, float):
            raise ExecutionBridgeError(
                "trusted verifier rewards must be numeric, not bool/string"
            )
        try:
            reward = float(reward)
        except (ValueError, OverflowError):
            raise ExecutionBridgeError(
                "trusted verifier returned non-finite reward"
            ) from None
        if not math.isfinite(reward):
            raise ExecutionBridgeError("trusted verifier returned non-finite reward")
        if reward == GRADING_FAILURE_SENTINEL:
            raise ExecutionBridgeError(
                "verifier reported a grading failure, not a measured reward"
            )
        result[key] = reward
    return result


def _late_failure(
    loop: LoopResult,
    *,
    timeout: bool,
    established: bool,
    redactor: SecretRedactor,
    known_status: str | None = None,
) -> LoopResult:
    update = {"cleanup_error_kind": "timeout" if timeout else "runtime"}
    if known_status is not None or loop.status == "completed" or not established:
        update.update(
            status=known_status or "aborted-runtime-error",
            abort_reason=(
                "public Harbor trial timed out"
                if timeout
                else "public Harbor trial failed"
            ),
        )
    return LoopResult.model_validate(redactor.value({**loop.model_dump(), **update}))


def require_native_execution() -> None:
    """Enforce the read-only preflight contract before any launch side effects."""
    raise ValueError("This command supports preflight. Omit --execute.")


async def run_trial(inputs, *, prepared_task, output_dir):
    require_native_execution()
    return await _run_sdk_trial(
        inputs, prepared_task=prepared_task, output_dir=output_dir
    )


async def _run_sdk_trial(
    inputs: ExecutionInputs,
    *,
    prepared_task: PreparedTaskSpec,
    output_dir: Path | str,
) -> tuple[LoopResult, dict[str, float]]:
    """Run one validated local task, returning host loop state and verifier rewards.

    Never creates outcome labels or downloads source tasks. No provider or
    environment is constructed until this coroutine is explicitly awaited.
    """
    inputs = ExecutionInputs.model_validate_json(inputs.model_dump_json())
    validate_final_execution(inputs)
    validation = validate_prepared_task(prepared_task, inputs.problem)
    task_path = Path(prepared_task.task_dir).resolve()
    task_text = (task_path / "task.toml").read_text(encoding="utf-8")
    raw_task_config = _toml(task_text)
    resolve_policy(inputs.settings).validate_family_task(
        inputs.problem.family,
        prepared_task.submission_paths,
        raw_task_config.get("environment", {}).get("workdir"),
    )
    if (
        not inputs.settings.executor_prompt_file
        and raw_task_config.get("environment", {}).get("workdir") != "/app"
    ):
        raise ExecutionBridgeError(
            "final executor bootstrap requires /app; use a custom executor template"
        )
    validate_model_network(raw_task_config, inputs.settings.executor)
    sdk = _sdk()
    (
        TaskConfig,
        AgentConfig,
        EnvironmentConfig,
        TrialTaskConfig,
        TrialConfig,
        VerifierConfig,
        TrialEvent,
        Trial,
    ) = sdk
    task_config = TaskConfig.model_validate_toml(task_text)
    _validate_bridge_config(task_config, prepared_task.file_manifest)
    if inputs.settings.opencode_version != OPENCODE_VERSION:
        raise ExecutionBridgeError("this bridge requires OpenCode 1.19.5")
    configs = [
        inputs.settings.executor,
        inputs.settings.auditor,
        inputs.settings.reviewer,
    ]
    secrets = tuple(os.environ.get(config.api_key_env, "") for config in configs)
    serialized = inputs.model_dump_json()
    if any(secret and secret in serialized for secret in secrets):
        raise ExecutionBridgeError("execution inputs must not contain role credentials")
    redactor = SecretRedactor(secrets)
    root = Path(output_dir).absolute()
    if (
        root == task_path
        or root.is_relative_to(task_path)
        or task_path.is_relative_to(root)
    ):
        raise ExecutionBridgeError(
            "trial output must be separate from the prepared task tree"
        )
    for parent in (root, *root.parents):
        if parent.is_symlink():
            raise ExecutionBridgeError(
                "trial output and ancestors must not be symlinks"
            )
    environment = EnvironmentConfig(
        type=inputs.settings.backend,
        delete=True,
        stream=False,
        override_cpus=inputs.settings.cpus,
        override_memory_mb=inputs.settings.memory_mb,
        override_gpus=inputs.settings.gpus,
        cpu_enforcement_policy="limit",
        memory_enforcement_policy="limit",
    )
    configuration = {
        "harbor_environment": environment.model_dump(mode="json"),
        "task_environment": task_config.environment.model_dump(mode="json"),
        "verifier_environment": task_config.verifier.model_dump(mode="json"),
        "execution_protocol": execution_protocol(inputs.settings),
        "submission_paths": list(prepared_task.submission_paths),
    }
    config = TrialConfig(
        task=TrialTaskConfig(path=task_path),
        trials_dir=root.parent,
        trial_name=root.name,
        agent=AgentConfig(
            import_path=AGENT_IMPORT_PATH,
            model_name="tastybench_public/" + inputs.settings.executor.model,
            override_timeout_sec=inputs.settings.trial_timeout_sec,
            override_setup_timeout_sec=inputs.settings.setup_timeout_sec,
            kwargs={
                "execution_inputs": inputs.model_dump(mode="json"),
                "environment_configuration": configuration,
                "task_fingerprint": validation.fingerprint,
            },
        ),
        environment=environment,
        verifier=VerifierConfig(
            override_timeout_sec=inputs.settings.verifier_timeout_sec
        ),
    )
    root.mkdir(parents=True, exist_ok=False)
    try:
        trial = await Trial.create(config)
    except asyncio.CancelledError:
        raise
    except Exception:
        return (
            _failure(inputs, "public Harbor trial creation failed", launch_error=True),
            {},
        )

    from harbor.trial.errors import AgentTimeoutError, VerifierTimeoutError

    from tastybench.execution.harbor_agent import ReviewedExecutionAborted

    verifier_started = False

    async def require_completed_loop(event):
        # SDK may fall through after an agent timeout or nonzero exit. Recheck
        # admission and positive host-owned step evidence before verification.
        nonlocal verifier_started
        loop = getattr(trial.agent, "loop_result", None)
        try:
            if not isinstance(loop, LoopResult):
                raise ValueError("missing host loop")
            loop = LoopResult.model_validate(loop.model_dump())
            validate_admission_evidence(loop, resolve_policy(inputs.settings))
            if not loop.permits_verification(len(inputs.plan_record.plan.steps)):
                raise ValueError("inconsistent reviewed completion")
        except ValueError:
            raise ReviewedExecutionAborted(
                "verification blocked for incomplete reviewed plan"
            ) from None
        verifier_started = True

    def recognized_timeout(loop, error_type):
        if (
            error_type == VerifierTimeoutError.__name__
            and verifier_started
            and loop.permits_verification(len(inputs.plan_record.plan.steps))
        ):
            return "verifier-error"
        if (
            error_type == AgentTimeoutError.__name__
            and loop.status == "aborted-runtime-error"
            and not loop.audit_error_kind
            and bool(loop.n_executor_steps)
            and getattr(trial.agent, "execution_phase", None) in {"executor", "review"}
        ):
            return "aborted-timeout"
        return None

    trial.add_hook(TrialEvent.VERIFICATION_START, require_completed_loop)
    total_timeout = (
        inputs.settings.trial_timeout_sec
        + inputs.settings.setup_timeout_sec
        + inputs.settings.verifier_timeout_sec
        + task_config.environment.build_timeout_sec
    )
    try:
        result = await asyncio.wait_for(trial.run(), timeout=total_timeout)
    except asyncio.CancelledError:
        # Public Trial.run owns cancellation recovery, deletion and finalization.
        raise
    except (asyncio.TimeoutError, TimeoutError) as error:
        loop = getattr(trial.agent, "loop_result", None)
        if isinstance(loop, LoopResult):
            kind = (
                VerifierTimeoutError.__name__
                if isinstance(error, VerifierTimeoutError)
                else (
                    AgentTimeoutError.__name__
                    if isinstance(error, AgentTimeoutError)
                    else None
                )
            )
            return (
                _late_failure(
                    loop,
                    timeout=True,
                    established=getattr(trial.agent, "loop_status_established", True),
                    redactor=redactor,
                    known_status=recognized_timeout(loop, kind)
                    or (
                        "verifier-error"
                        if verifier_started and loop.status == "completed"
                        else None
                    ),
                ),
                {},
            )
        return (
            _failure(
                inputs,
                "public Harbor lifecycle timed out without trusted step evidence",
            ),
            {},
        )
    except Exception:
        # No raw SDK/provider exception body escapes into our public records.
        loop = getattr(trial.agent, "loop_result", None)
        if isinstance(loop, LoopResult):
            return (
                _late_failure(
                    loop,
                    timeout=False,
                    established=getattr(trial.agent, "loop_status_established", True),
                    redactor=redactor,
                    known_status=(
                        "verifier-error"
                        if verifier_started and loop.status == "completed"
                        else None
                    ),
                ),
                {},
            )
        return _failure(inputs, "public Harbor trial failed"), {}
    loop = getattr(trial.agent, "loop_result", None)
    if not isinstance(loop, LoopResult):
        return _failure(inputs, "trusted host loop result is unavailable"), {}
    loop = LoopResult.model_validate(redactor.value(loop.model_dump()))
    error_type = (
        result.exception_info.exception_type
        if result.exception_info is not None
        else None
    )
    known_status = recognized_timeout(loop, error_type)
    if known_status is not None:
        return (
            loop.model_copy(
                update={
                    "status": known_status,
                    "abort_reason": (
                        "separate verifier timed out"
                        if known_status == "verifier-error"
                        else "reviewed executor budget elapsed"
                    ),
                }
            ),
            {},
        )
    if loop.status != "completed":
        return loop, {}
    if (
        not loop.permits_verification(len(inputs.plan_record.plan.steps))
        or not verifier_started
    ):
        return (
            loop.model_copy(
                update={
                    "status": "aborted-runtime-error",
                    "abort_reason": "host loop completion is inconsistent",
                }
            ),
            {},
        )
    if error_type is not None:
        return (
            loop.model_copy(
                update={
                    "status": "verifier-error",
                    "abort_reason": "public Harbor verification failed",
                }
            ),
            {},
        )
    if result.verifier_environment_mode != "separate" or result.verifier_result is None:
        return (
            loop.model_copy(
                update={
                    "status": "verifier-error",
                    "abort_reason": "trusted separate verifier result is missing",
                }
            ),
            {},
        )
    try:
        rewards = _rewards(result.verifier_result.rewards)
    except ExecutionBridgeError:
        return (
            loop.model_copy(
                update={
                    "status": "verifier-error",
                    "abort_reason": "trusted verifier reward is invalid",
                }
            ),
            {},
        )
    return loop, rewards
