# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Async host-only auditor/reviewer clients; no secret or raw-response logging."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os

import httpx
from pydantic import ValidationError

from tastybench.execution.api_check import (
    APICheckRecord,
    can_clear,
    claim_results,
    parse_premises,
)
from tastybench.execution.loop import validate_final_execution
from tastybench.execution.models import (
    AuditResult,
    ExecutionInputs,
    ReviewerVerdict,
    ReviewResult,
    StepObservation,
)
from tastybench.execution.policy import JudgePolicy
from tastybench.prompts import parse_json
from tastybench.providers import (
    MalformedResponseError,
    NetworkProviderError,
    ProviderConfig,
    _answer_text,
)
from tastybench.schemas import AuditorVerdict


class AsyncProvider:
    def __init__(
        self, config: ProviderConfig, *, client: httpx.AsyncClient | None = None
    ):
        self.config = config
        self.client = client

    async def complete(self, prompt: str):
        key = os.environ.get(self.config.api_key_env)
        if not key or not key.strip():
            raise NetworkProviderError("API-key environment variable is unset or empty")
        if self.client is not None:
            return await self._call(self.client, prompt, key)
        async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
            return await self._call(client, prompt, key)

    async def _call(self, client, prompt, key):
        cfg = self.config
        route = "responses" if cfg.transport == "responses" else "chat/completions"
        body = {"model": cfg.model}
        if cfg.transport == "responses":
            body.update(input=prompt, max_output_tokens=cfg.max_output_tokens)
        else:
            body.update(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=cfg.max_output_tokens,
            )
        if cfg.temperature is not None:
            body["temperature"] = cfg.temperature
        failure = "provider request failed"
        for attempt in range(cfg.retries + 1):
            retry = False
            try:
                response = await client.post(
                    f"{cfg.base_url.rstrip('/')}/{route}",
                    json=body,
                    headers={"Authorization": f"Bearer {key}"},
                    timeout=cfg.timeout_seconds,
                    follow_redirects=False,
                )
            except httpx.TransportError:
                retry = True
            else:
                if 200 <= response.status_code < 300:
                    return _answer_text(response, cfg.transport)
                failure = f"provider HTTP status {response.status_code}"
                retry = (
                    response.status_code in {408, 429} or response.status_code >= 500
                )
            if not retry or attempt == cfg.retries:
                break
            await asyncio.sleep(min(60, cfg.retry_backoff_seconds * 2**attempt))
        raise NetworkProviderError(failure)


class RoleClients:
    def __init__(self, settings, policy: JudgePolicy, *, auditor=None, reviewer=None):
        self.settings = settings
        self.policy = policy
        self.auditor = auditor or AsyncProvider(settings.auditor)
        self.reviewer = reviewer or AsyncProvider(settings.reviewer)

    def redact(self, text: str):
        for config in [
            self.settings.executor,
            self.settings.auditor,
            self.settings.reviewer,
        ]:
            key = os.environ.get(config.api_key_env)
            if key:
                text = text.replace(key, "[REDACTED]")
        return text

    async def audit(
        self, inputs: ExecutionInputs, environment_block: str = ""
    ) -> AuditResult:
        validate_final_execution(inputs)
        packages = (environment_block or inputs.problem.installed_packages).strip()
        package_section = f"## Installed packages\n\n{packages}\n\n" if packages else ""
        prompt = (
            f"{self.policy.auditor_template.strip()}\n\n{package_section}"
            f"## Task instruction\n\n{inputs.problem.instruction}\n\n"
            f"## Plan JSON\n\n```json\n{inputs.plan_record.plan.model_dump_json(indent=2)}\n```\n"
            f"\nHost resource allocation: {inputs.settings.cpus} CPU, {inputs.settings.memory_mb} MB RAM, {inputs.settings.gpus} GPU; "
            f"trial budget {inputs.settings.trial_timeout_sec} seconds.\n"
        )
        try:
            text = await self.auditor.complete(self.redact(prompt))
            verdict = AuditorVerdict.model_validate(parse_json(text), strict=True)
            return AuditResult(verdict=verdict)
        except NetworkProviderError:
            return AuditResult(error_kind="network")
        except (MalformedResponseError, ValueError, ValidationError):
            return AuditResult(error_kind="parse")

    async def extract_premises(
        self, reasons: list[str], environment_block: str
    ) -> APICheckRecord:
        # The extraction gets only auditor reasons and actual package evidence;
        # not the Plan, planner identity, task content or model-hidden reasoning.
        prompt = self.redact(
            self.policy.premises_template.format(
                packages=environment_block.strip(),
                reasons=json.dumps(reasons, ensure_ascii=False),
            )
        )
        record = APICheckRecord(
            premises_prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            checker_source_hash=self.policy.checker_source_hash,
        )
        try:
            text = await self.auditor.complete(prompt)
            premises = parse_premises(text, reasons)
            record.premises = claim_results(premises)
            if not can_clear(premises, reasons):
                record.extraction_error = "blocked"
        except asyncio.CancelledError:
            raise
        except NetworkProviderError:
            record.extraction_error = "network"
        except (MalformedResponseError, ValueError, TypeError):
            record.extraction_error = "parse"
        return record

    async def _review_call(self, prompt):
        try:
            text = await self.reviewer.complete(self.redact(prompt))
            verdict = ReviewerVerdict.model_validate(parse_json(text), strict=True)
            n = len(self.policy.taxonomy.rules)
            verdict = verdict.model_copy(
                update={
                    "matched_rules": [i for i in verdict.matched_rules if i < n],
                    "deviation_rules": [
                        [i for i in row if i < n] for row in verdict.deviation_rules
                    ],
                }
            )
            return ReviewResult(verdict=verdict)
        except NetworkProviderError:
            return ReviewResult(error_kind="network")
        except (MalformedResponseError, ValueError, ValidationError):
            return ReviewResult(error_kind="parse")

    async def review(
        self, inputs: ExecutionInputs, step: StepObservation
    ) -> ReviewResult:
        plan = inputs.plan_record.plan
        rendered = self.policy.reviewer_template.format(
            plan=plan.model_dump_json(indent=2),
            taxonomy=self.policy.render_taxonomy(),
            defaults=self.policy.render_defaults(inputs.problem.family),
        )
        target = (
            plan.steps[step.plan_step_index]
            if 0 <= step.plan_step_index < len(plan.steps)
            else "INVALID STEP INDEX"
        )
        prompt = f"{rendered}\n\n{self.policy.retry_instruction()}\n\nOriginal task: {inputs.problem.instruction}\nTarget plan step {step.plan_step_index}: {target}\nObserved turn:\n{step.model_dump_json(indent=2)}"
        result = await self._review_call(prompt)

        def unsupported(value):
            return (
                value.verdict is not None
                and value.verdict.verdict == "non_compliant"
                and not any(d.strip() for d in value.verdict.deviations)
            )

        if not unsupported(result):
            return result
        repair = (
            "\n\nRepair the same verdict JSON's evidence. A non-compliant finding must cite concrete Plan deviations. "
            "If no deviation can be cited, use the truthful compliant/compliant_with_note label. Return complete JSON, not extra commentary."
        )
        result = await self._review_call(prompt + repair)
        return ReviewResult(error_kind="no_evidence") if unsupported(result) else result
