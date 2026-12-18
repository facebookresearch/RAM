# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Public Harbor BaseAgent plugin; this module is imported only by full execution.

Loop authority lives in this host-side agent instance and AgentContext.metadata,
never in agent-writable logs. Ordinary abort exceptions bypass SingleStepTrial's
caught timeout/installed-agent error types and prevent verification.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shlex

from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.models.agent.context import AgentContext
from pydantic import Field

from tastybench.execution.api_check import (
    SNAPSHOT_COMMAND,
    APICheckRecord,
    check_in_environment,
    clears_infeasible,
    package_pins,
    strict_json,
)
from tastybench.execution.loop import run_reviewed_plan, validate_final_execution
from tastybench.execution.models import (
    AuditResult,
    ExecutionInputs,
    LoopResult,
    ReviewerVerdict,
    ReviewResult,
)
from tastybench.execution.opencode import (
    ExecutionBridgeError,
    OpenCodeSession,
    SecretRedactor,
    normalized_packages,
    validate_package_snapshot,
)
from tastybench.execution.policy import FAMILY_OVERLAY_MODE, resolve_policy
from tastybench.execution.roles import RoleClients
from tastybench.schemas import AuditorVerdict

METADATA_KEY = "tastybench_execution"


class ReviewedExecutionAborted(ExecutionBridgeError):
    """Not an SDK installed-agent/timeout error: verification must not proceed."""


class ReviewedAgentOptions(AgentOptions):
    execution_inputs: ExecutionInputs
    environment_configuration: dict = Field(default_factory=dict)
    task_fingerprint: str = ""


class ReviewedPlanAgent(BaseAgent):
    options_model = ReviewedAgentOptions

    @classmethod
    def parse_options(cls, kwargs=None, env=None):
        options = dict(kwargs or {})
        if "execution_inputs" in options:
            value = options["execution_inputs"]
            try:
                serialized = (
                    value.model_dump_json()
                    if isinstance(value, ExecutionInputs)
                    else (
                        value
                        if isinstance(value, str)
                        else json.dumps(value, allow_nan=False)
                    )
                )
                options["execution_inputs"] = ExecutionInputs.model_validate_json(
                    serialized
                )
            except (ValueError, TypeError):
                raise ExecutionBridgeError(
                    "invalid serialized execution inputs"
                ) from None
        return super().parse_options(options, env)

    def __init__(
        self,
        *args,
        execution_inputs,
        environment_configuration=None,
        task_fingerprint="",
        **kwargs,
    ):
        super().__init__(
            *args,
            execution_inputs=execution_inputs,
            environment_configuration=environment_configuration or {},
            task_fingerprint=task_fingerprint,
            **kwargs,
        )
        self.inputs = ExecutionInputs.model_validate_json(
            self.options.execution_inputs.model_dump_json()
        )
        configs = [
            self.inputs.settings.executor,
            self.inputs.settings.auditor,
            self.inputs.settings.reviewer,
        ]
        self.redactor = SecretRedactor(
            tuple(os.environ.get(config.api_key_env, "") for config in configs)
        )
        self.policy = resolve_policy(self.inputs.settings)
        self.family_overlay = self.policy.family_overlay(self.inputs.problem.family)
        self.runner: OpenCodeSession | None = None
        self.actual_packages = ""
        self.api_snapshot = None
        self.api_snapshot_error = ""
        self.admission_original_verdict = None
        self.admission_record = None
        self.environment_hash = ""
        self.package_snapshot_hash = ""
        self.environment_configuration = dict(self.options.environment_configuration)
        self.declared_snapshot_authoritative = False
        self._observations = []
        self.bootstrap_payload_hash = ""
        self.step_payload_hashes = []
        self.loop_status_established = False
        self.execution_phase = "setup"
        self.loop_result = self._failure(
            "aborted-runtime-error", "agent has not completed execution"
        )

    @staticmethod
    def name() -> str:
        return "tastybench-reviewed-plan"

    def version(self) -> str:
        return "public_harbor_opencode_v3"

    def _failure(self, status: str, reason: str) -> LoopResult:
        return LoopResult(
            status=status,
            abort_reason=reason,
            judge_policy_name=self.policy.name,
            judge_policy_hash=self.policy.hash(),
            taxonomy_hash=self.policy.taxonomy.hash(),
            defaults_hash=self.policy.defaults_hash(),
            executor_prompt_hash=hashlib.sha256(
                self.policy.executor_prompt().encode()
            ).hexdigest(),
            environment_hash=self.environment_hash,
        )

    def _publish(self, context: AgentContext) -> None:
        context.metadata = {
            METADATA_KEY: self.redactor.value(
                {
                    "loop_result": self.loop_result.model_dump(),
                    "task_fingerprint": self.options.task_fingerprint,
                    "environment_configuration": self.environment_configuration,
                    "actual_installed_packages": self.actual_packages,
                    "package_snapshot_hash": self.package_snapshot_hash,
                    "declared_snapshot_authoritative": self.declared_snapshot_authoritative,
                    "implementation": self.version(),
                    "bootstrap_payload_hash": self.bootstrap_payload_hash,
                    "step_payload_hashes": self.step_payload_hashes,
                    "family_overlay_mode": (
                        FAMILY_OVERLAY_MODE if self.family_overlay else "none"
                    ),
                    "family_overlay_hash": self.policy.family_overlay_hash(
                        self.inputs.problem.family
                    ),
                }
            )
        }

    def _open_executor_session(self) -> OpenCodeSession:
        # Only a trusted host integration can supply a per-trial broker. Never
        # resolve an upstream API key as a fallback for the container.
        raise ExecutionBridgeError("host-side executor broker is unavailable")

    async def setup(self, environment) -> None:
        try:
            validate_final_execution(self.inputs)
            settings = self.inputs.settings
            actual_config = environment.task_env_config.model_dump(
                mode="json", exclude={"env"}
            )
            actual_config.update(
                cpus=environment._effective_cpus,
                memory_mb=environment._effective_memory_mb,
                gpus=environment._effective_gpus,
            )
            for key, expected in {
                "cpus": settings.cpus,
                "memory_mb": settings.memory_mb,
                "gpus": settings.gpus,
            }.items():
                if actual_config.get(key) != expected:
                    raise ExecutionBridgeError(
                        "effective environment resources do not match execution settings"
                    )
            if (
                not settings.executor_prompt_file
                and actual_config.get("workdir") != "/app"
            ):
                raise ExecutionBridgeError(
                    "final executor bootstrap requires /app; use a custom executor template"
                )
            if not settings.executor_prompt_file:
                shared_memory = await asyncio.wait_for(
                    environment.exec(
                        command="python -c \"import os; s=os.statvfs('/dev/shm'); print(s.f_frsize*s.f_blocks)\"",
                        timeout_sec=settings.setup_timeout_sec,
                    ),
                    timeout=settings.setup_timeout_sec,
                )
                if shared_memory.return_code != 0 or (
                    shared_memory.stdout or ""
                ).strip() != str(64 * 1024 * 1024):
                    raise ExecutionBridgeError(
                        "final executor bootstrap requires 64 MiB shared memory; use a custom executor template"
                    )
            self.environment_configuration["effective_task_environment"] = actual_config
            self.runner = self._open_executor_session()
            if self.family_overlay:
                if getattr(
                    self.runner, "supported_family_overlay_mode", None
                ) != FAMILY_OVERLAY_MODE or not callable(
                    getattr(self.runner, "configure_family_overlay", None)
                ):
                    raise ExecutionBridgeError(
                        "runner lacks reviewed family continuation/shutdown capability"
                    )
                self.runner.configure_family_overlay(
                    FAMILY_OVERLAY_MODE, self.family_overlay
                )
                self.policy.validate_family_task(
                    self.inputs.problem.family,
                    self.environment_configuration.get("submission_paths", []),
                    actual_config.get("workdir"),
                )
                script = "import json; from pathlib import Path; i=Path('instruction.md'); t=Path('timer.sh'); assert i.is_file() and t.is_file() and not i.is_symlink() and not t.is_symlink(); print(json.dumps(i.read_text(encoding='utf-8')))"
                probe = await asyncio.wait_for(
                    environment.exec(
                        command="python -c " + shlex.quote(script),
                        timeout_sec=settings.setup_timeout_sec,
                    ),
                    timeout=settings.setup_timeout_sec,
                )
                if (
                    probe.return_code != 0
                    or json.loads(probe.stdout or "null")
                    != self.inputs.problem.instruction
                ):
                    raise ExecutionBridgeError(
                        "family overlay requires prepared matching instruction.md and timer.sh before model execution"
                    )
            await asyncio.wait_for(
                self.runner.setup(environment, timeout_sec=settings.setup_timeout_sec),
                timeout=settings.setup_timeout_sec,
            )
            snapshot = await asyncio.wait_for(
                environment.exec(
                    command="python -m pip freeze",
                    timeout_sec=settings.setup_timeout_sec,
                ),
                timeout=settings.setup_timeout_sec,
            )
            if snapshot.return_code != 0 or not isinstance(snapshot.stdout, str):
                raise ExecutionBridgeError(
                    "actual installed-package snapshot could not be captured"
                )
            actual = normalized_packages(snapshot.stdout)
            self.package_snapshot_hash = hashlib.sha256(actual.encode()).hexdigest()
            payload = {
                "configuration": self.environment_configuration,
                "installed_packages": actual,
            }
            self.environment_hash = hashlib.sha256(
                json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            self.actual_packages = self.redactor.text(actual)
            self.declared_snapshot_authoritative = validate_package_snapshot(
                actual, self.inputs.problem.installed_packages
            )
            self.loop_result = self._failure(
                "aborted-runtime-error", "agent setup completed; execution pending"
            )
        except asyncio.CancelledError:
            self.loop_status_established = True
            self.loop_result = self._failure(
                "aborted-runtime-error", "agent setup cancelled"
            )
            raise
        except (asyncio.TimeoutError, TimeoutError):
            self.loop_status_established = True
            self.loop_result = self._failure(
                "aborted-runtime-error", "agent setup timed out"
            )
            raise ExecutionBridgeError("agent setup timed out") from None
        except Exception:
            self.loop_status_established = True
            self.loop_result = self._failure(
                "aborted-runtime-error", "agent setup failed"
            )
            raise ExecutionBridgeError("agent setup failed") from None

    def _bootstrap(self) -> str:
        return self.redactor.text(self.policy.bootstrap_prompt(self.inputs))

    async def _api_check_admission(
        self, clients, environment, context, verdict, environment_block, timeout_sec
    ):
        self.admission_original_verdict = verdict.model_copy(deep=True)
        self.admission_record = APICheckRecord(
            checker_source_hash=self.policy.checker_source_hash
        )
        self.loop_result = self.loop_result.model_copy(
            update={
                "status": "aborted-infeasible",
                "original_auditor_verdict": self.admission_original_verdict,
                "api_check": self.admission_record,
            }
        )
        self._publish(context)
        started = asyncio.get_running_loop().time()
        try:
            self.admission_record = await clients.extract_premises(
                verdict.reasons, environment_block
            )
            if self.admission_record.extraction_error:
                return self.admission_record
            capture = await environment.exec(
                command=SNAPSHOT_COMMAND,
                timeout_sec=max(
                    0.001, timeout_sec - (asyncio.get_running_loop().time() - started)
                ),
            )
            if capture.return_code != 0:
                self.admission_record = self.admission_record.model_copy(
                    update={"checker_error": "environment"}
                )
                return self.admission_record
            snapshot = strict_json(capture.stdout or "")
            if not isinstance(snapshot, dict) or set(snapshot) != {
                "python_version",
                "python_executable",
                "library_roots",
            }:
                return self.admission_record.model_copy(
                    update={"checker_error": "environment"}
                )
            snapshot["packages"] = package_pins(self.actual_packages)
            self.api_snapshot = snapshot
            self.admission_record = await check_in_environment(
                environment,
                self.admission_record,
                snapshot=snapshot,
                timeout_sec=max(
                    0.001, timeout_sec - (asyncio.get_running_loop().time() - started)
                ),
            )
            self.admission_record.cleared = clears_infeasible(
                verdict.reasons, self.admission_record
            )
            return self.admission_record
        except asyncio.CancelledError:
            self.admission_record = self.admission_record.model_copy(
                update={"checker_error": "timeout", "cleared": False}
            )
            raise
        except Exception:
            self.admission_record = self.admission_record.model_copy(
                update={"checker_error": "runtime", "cleared": False}
            )
            return self.admission_record
        finally:
            self.loop_result = self.loop_result.model_copy(
                update={
                    "original_auditor_verdict": self.admission_original_verdict,
                    "api_check": self.admission_record,
                }
            )
            self._publish(context)

    async def run(self, instruction, environment, context) -> None:
        self.execution_phase = "pre_executor"
        deadline = (
            asyncio.get_running_loop().time() + self.inputs.settings.trial_timeout_sec
        )
        self._publish(context)
        try:
            if instruction != self.inputs.problem.instruction:
                raise ExecutionBridgeError(
                    "Harbor instruction differs from the bound public problem"
                )
            if self.runner is None or not self.environment_hash:
                raise ExecutionBridgeError("agent setup is incomplete")
            clients = RoleClients(self.inputs.settings, self.policy)
            bootstrap = self._bootstrap()
            self.bootstrap_payload_hash = hashlib.sha256(
                bootstrap.encode("utf-8")
            ).hexdigest()
            self.runner.system_prompt = bootstrap

            async def execute_step(prompt, timeout_sec, step_index, plan_step_index):
                payload = self.redactor.text(prompt)
                self.step_payload_hashes.append(
                    {
                        "step_index": step_index,
                        "plan_step_index": plan_step_index,
                        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
                    }
                )
                self._publish(context)
                flags = (
                    {}
                    if self.inputs.settings.executor_prompt_file
                    and not self.family_overlay
                    else {"PIP_NO_INDEX": "1", "HF_HUB_OFFLINE": "1"}
                )
                with environment.scoped_exec_env(flags):
                    # Count only invocations handed to the executor, after host preparation.
                    self.loop_result.n_executor_steps = step_index + 1
                    self.loop_result.n_plan_steps_completed = plan_step_index
                    self.execution_phase = "executor"
                    self._publish(context)
                    observation = await self.runner.execute_step(
                        environment,
                        payload,
                        timeout_sec,
                        step_index,
                        plan_step_index,
                    )
                self._observations.append(observation.model_dump())
                return observation

            async def audit(inputs):
                self.execution_phase = "audit"
                result = await clients.audit(inputs, self.actual_packages)
                self.execution_phase = "pre_executor"
                if result.verdict is not None:
                    verdict = AuditorVerdict.model_validate(
                        self.redactor.value(result.verdict.model_dump())
                    )
                    self.loop_result.original_auditor_verdict = verdict.model_copy(
                        deep=True
                    )
                    return AuditResult(verdict=verdict)
                return result

            async def review(inputs, step):
                self.execution_phase = "review"
                result = await clients.review(inputs, step)
                if result.verdict is not None:
                    return ReviewResult(
                        verdict=ReviewerVerdict.model_validate(
                            self.redactor.value(result.verdict.model_dump())
                        )
                    )
                return result

            result = await run_reviewed_plan(
                self.inputs,
                execute_step=execute_step,
                auditor=audit,
                reviewer=review,
                environment_block=self.actual_packages,
                api_checker=lambda verdict, block, limit: self._api_check_admission(
                    clients, environment, context, verdict, block, limit
                ),
            )
            trace = list(result.step_trace)
            by_turn = {entry.get("turn"): entry for entry in trace}
            for observation in self._observations:
                turn = observation["step_index"]
                if turn not in by_turn:
                    by_turn[turn] = {
                        "turn": turn,
                        "plan_step": observation["plan_step_index"],
                        "verdict": "executor_error",
                    }
                    trace.append(by_turn[turn])
                by_turn[turn]["observation"] = observation
            self.loop_status_established = True
            self.loop_result = LoopResult.model_validate(
                self.redactor.value(
                    {
                        **result.model_dump(),
                        "n_executor_steps": self.loop_result.n_executor_steps,
                        "step_trace": trace,
                        "environment_hash": self.environment_hash,
                    }
                )
            )
            self._publish(context)
            if self.loop_result.status != "completed":
                raise ReviewedExecutionAborted("reviewed plan did not complete")
        except asyncio.CancelledError:
            self.loop_status_established = True
            if (
                self.admission_original_verdict is not None
                and self.admission_record is not None
                and not self.admission_record.cleared
                and self.loop_result.n_executor_steps == 0
            ):
                self.loop_result = self.loop_result.model_copy(
                    update={
                        "status": "aborted-infeasible",
                        "abort_reason": "auditor rejected feasibility",
                        "api_check": self.admission_record.model_copy(
                            update={"checker_error": "timeout", "cleared": False}
                        ),
                    }
                )
            else:
                # Outer lifecycle cancellation does not prove that the advertised
                # executor budget elapsed. Keep positive counts, when observed.
                known_deadline = (
                    self.execution_phase in {"executor", "review"}
                    and bool(self.loop_result.n_executor_steps)
                    and asyncio.get_running_loop().time() >= deadline
                )
                self.loop_result = self.loop_result.model_copy(
                    update={
                        "status": (
                            "aborted-timeout"
                            if known_deadline
                            else "aborted-runtime-error"
                        ),
                        "audit_error_kind": (
                            "timeout" if self.execution_phase == "audit" else ""
                        ),
                        "abort_reason": "reviewed execution cancelled",
                    }
                )
            self._publish(context)
            # Runtime's pre-verification hook blocks SDK timeout fallthrough;
            # genuine caller cancellation must retain its cancellation signal.
            raise
        except ReviewedExecutionAborted:
            raise
        except Exception:
            self.loop_status_established = True
            self.loop_result = self.loop_result.model_copy(
                update={
                    "status": "aborted-runtime-error",
                    "abort_reason": "reviewed execution failed",
                }
            )
            self._publish(context)
            raise ReviewedExecutionAborted("reviewed execution failed") from None

    def populate_context_post_run(self, context: AgentContext) -> None:
        # Never read agent-writable logs to determine host loop status.
        self._publish(context)
