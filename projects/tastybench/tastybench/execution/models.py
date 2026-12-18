# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Execution contracts, independent of Harbor imports and private infrastructure."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from tastybench.execution.api_check import APICheckRecord
from tastybench.providers import ProviderConfig
from tastybench.schemas import (
    AuditorVerdict,
    PlanRecord,
    ProblemRecord,
    PublicRecord,
    TrialStatus,
)


class ExecutionSettings(PublicRecord):
    executor: ProviderConfig
    auditor: ProviderConfig
    reviewer: ProviderConfig
    policy_name: Literal["plan_fidelity_with_api_checks_v1"] = (
        "plan_fidelity_with_api_checks_v1"
    )
    taxonomy_file: str | None = None
    reviewer_prompt_file: str | None = None
    auditor_prompt_file: str | None = None
    executor_prompt_file: str | None = None
    family_prompts_file: str | None = None
    family_shutdown_threshold_sec: float = Field(default=600, gt=0)
    seed: int = 0
    trial_timeout_sec: float = Field(default=18000, gt=0)
    per_step_timeout_sec: float = Field(default=3600, gt=0)
    setup_timeout_sec: float = Field(default=600, gt=0)
    verifier_timeout_sec: float = Field(default=600, gt=0)
    opencode_version: str = "1.19.5"
    backend: Literal["docker", "podman"] = "docker"
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=8192, ge=1)
    gpus: int = Field(default=0, ge=0)
    retry_r_consecutive: int | None = Field(default=None, ge=1)
    retry_k_total: int | None = Field(default=None, ge=1)
    max_reviewer_errors: int = Field(default=1, ge=1)
    dedup_repeat_jaccard: float = Field(default=0.4, ge=0, le=1)

    @field_validator("opencode_version")
    @classmethod
    def pinned_opencode(cls, value: str) -> str:
        if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?", value):
            raise ValueError("opencode_version must be an explicit semantic version")
        return value


class ExecutionInputs(PublicRecord):
    plan_record: PlanRecord
    problem: ProblemRecord
    settings: ExecutionSettings

    @model_validator(mode="after")
    def identities_match(self):
        if self.plan_record.key[:2] != self.problem.key:
            raise ValueError("plan and problem identity mismatch")
        if self.plan_record.plan_hash != self.plan_record.plan.hash():
            raise ValueError("plan hash mismatch")
        return self


class StepObservation(PublicRecord):
    step_index: int = Field(ge=0)
    plan_step_index: int = Field(ge=0)
    assistant_text: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    file_diff: str = ""
    return_code: int = 0


class ReviewerVerdict(PublicRecord):
    verdict: Literal[
        "compliant", "compliant_with_note", "non_compliant", "rules_underspecified"
    ]
    deviations: list[str] = Field(default_factory=list)
    matched_rules: list[int] = Field(default_factory=list)
    deviation_rules: list[list[int]] = Field(default_factory=list)
    corrective_action: str = ""
    taxonomy_gap_description: str = ""
    plan_decision_underspecified: bool = False
    decision_underspecified_note: str = ""

    @field_validator("matched_rules")
    @classmethod
    def clean_rules(cls, values):
        return list(dict.fromkeys(i for i in values if i >= 0))

    @field_validator("deviation_rules")
    @classmethod
    def clean_deviation_rules(cls, values):
        return [list(dict.fromkeys(i for i in row if i >= 0)) for row in values]

    @model_validator(mode="after")
    def drop_misalignment(self):
        if len(self.deviation_rules) != len(self.deviations):
            self.deviation_rules = []
        return self


@dataclass(frozen=True)
class ReviewResult:
    verdict: ReviewerVerdict | None = None
    error_kind: Literal["", "network", "parse", "no_evidence"] = ""

    def __post_init__(self):
        if (self.verdict is not None) == bool(self.error_kind):
            raise ValueError("exactly one of reviewer verdict/error_kind is required")

    @property
    def label(self):
        return "reviewer_error" if self.error_kind else self.verdict.verdict


@dataclass(frozen=True)
class AuditResult:
    verdict: AuditorVerdict | None = None
    error_kind: Literal["", "network", "parse"] = ""

    def __post_init__(self):
        if (self.verdict is not None) == bool(self.error_kind):
            raise ValueError("exactly one of audit verdict/error_kind is required")


class LoopResult(PublicRecord):
    original_auditor_verdict: AuditorVerdict | None = None
    api_check: APICheckRecord | None = None
    status: TrialStatus
    n_executor_steps: int | None = Field(default=0, ge=0)
    n_plan_steps_completed: int = Field(default=0, ge=0)
    reviewer_non_compliant_count: int = 0
    reviewer_deduped_non_compliant_count: int = 0
    reviewer_error_count: int = 0
    reviewer_taxonomy_gap_count: int = 0
    audit_error_kind: Literal["", "network", "parse", "timeout"] = ""
    cleanup_error_kind: str = ""
    abort_reason: str = ""
    judge_policy_name: str = ""
    judge_policy_hash: str = ""
    taxonomy_hash: str = ""
    defaults_hash: str = ""
    executor_prompt_hash: str = ""
    environment_hash: str = ""
    step_trace: list[dict[str, Any]] = Field(default_factory=list)

    def permits_verification(self, n_plan_steps: int) -> bool:
        """Require coherent terminal evidence, not just a completed status string."""
        audit = self.original_auditor_verdict
        return (
            self.status == "completed"
            and self.n_plan_steps_completed == n_plan_steps
            and self.n_executor_steps is not None
            and 1 <= n_plan_steps <= self.n_executor_steps
            and not self.audit_error_kind
            and (
                audit is None
                or (
                    not audit.safety_flags
                    and (
                        audit.feasible
                        or (self.api_check is not None and self.api_check.cleared)
                    )
                )
            )
        )
