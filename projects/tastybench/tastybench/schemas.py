# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Public records. Plan hashing preserves the original five-field contract."""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "tastybench-dataset"
EXECUTOR_STEP_COUNT_VERSION = "reviewed_executor_invocations_v1"


class PublicRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    problem_statement: str
    proposed_method: str
    steps: list[str] = Field(default_factory=list)
    expected_effect: str
    references: list[str] = Field(default_factory=list)

    def hash(self) -> str:
        return hashlib.sha1(
            self.model_dump_json(exclude_none=False).encode("utf-8")
        ).hexdigest()


class AuditorVerdict(PublicRecord):
    feasible: bool
    reasons: list[str] = Field(default_factory=list)
    safety_flags: list[str] = Field(default_factory=list)
    underspecified_decisions: list[str] = Field(default_factory=list)


class ProblemRecord(PublicRecord):
    family: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    installed_packages: str = ""
    source_url: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        return self.family, self.task_id


class IdeaIdentity(PublicRecord):
    family: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    planner_id: str = Field(min_length=1)
    idea_index: int = Field(ge=0)

    @property
    def key(self) -> tuple[str, str, str, int]:
        return self.family, self.task_id, self.planner_id, self.idea_index

    @property
    def group_key(self) -> tuple[str, str, str]:
        return self.family, self.task_id, self.planner_id


class PlanRecord(IdeaIdentity):
    plan: Plan
    plan_hash: str = ""

    @model_validator(mode="after")
    def validate_hash(self) -> "PlanRecord":
        actual = self.plan.hash()
        if self.plan_hash and self.plan_hash != actual:
            raise ValueError("plan_hash does not match plan content")
        self.plan_hash = actual
        return self


TrialStatus = Literal[
    "completed",
    "aborted-non-compliant",
    "aborted-taxonomy-gap",
    "aborted-infeasible",
    "aborted-safety-flag",
    "aborted-runtime-error",
    "aborted-timeout",
    "launch-error",
    "audit-excluded",
    "verifier-error",
]


class OutcomeRecord(IdeaIdentity):
    plan_hash: str = Field(min_length=1)
    status: TrialStatus
    normalized_reward: float | None = Field(default=None, ge=0, le=1)
    n_executor_steps: int | None = Field(default=None, ge=0)
    audit_outcome: (
        Literal["feasible", "infeasible", "safety_flag", "auditor_error"] | None
    ) = None
    normalization_registry_hash: str | None = Field(
        default=None, pattern=r"^[a-f0-9]{64}$"
    )
    executor_step_count_version: Literal["reviewed_executor_invocations_v1"] | None = (
        None
    )
    raw_metric_value: float | None = None
    submission_failure: Literal["invalid_submission", "submission_missing"] | None = (
        None
    )
    metric_kind: str | None = None
    judge_policy_name: str | None = None
    judge_policy_hash: str | None = None
    taxonomy_hash: str | None = None
    defaults_hash: str | None = None
    execution_protocol: str | None = None
    task_fingerprint: str | None = None
    environment_hash: str | None = None
    reference_scores_hash: str | None = None
    execution_settings_hash: str | None = None


class AuditRecord(IdeaIdentity):
    plan_hash: str = Field(min_length=1)
    verdict: AuditorVerdict | None = None
    error_kind: Literal["", "network", "parse"] = ""
    auditor_id: str = ""
    prompt_hash: str = ""

    @model_validator(mode="after")
    def validate_result(self) -> "AuditRecord":
        if (self.verdict is not None) == bool(self.error_kind):
            raise ValueError("exactly one of verdict or error_kind must be set")
        return self


SelectorConfig = Literal[
    "top1-bare",
    "top1-structured",
    "listwise-bare",
    "listwise-structured",
    "pairwise-bare",
    "pairwise-structured",
]


class PredictionRecord(PublicRecord):
    family: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    planner_id: str = Field(min_length=1)
    selector_id: str = Field(min_length=1)
    config: SelectorConfig
    ranking: list[int] = Field(min_length=1)
    order_index: int = Field(default=0, ge=0)
    order_seed: int = 0
    prompt_variant: str = ""
    template_hash: str = ""
    input_hash: str = ""
    candidate_ids: list[int] = Field(default_factory=list)
    presentation_order: list[int] = Field(default_factory=list)
    prompt_hash: str = ""

    @model_validator(mode="after")
    def validate_ranking(self) -> "PredictionRecord":
        if any(i < 0 for i in self.ranking):
            raise ValueError("idea indices must be nonnegative")
        if len(set(self.ranking)) != len(self.ranking):
            raise ValueError("ranking must not contain duplicate idea indices")
        if self.config.startswith("top1-") and len(self.ranking) != 1:
            raise ValueError("top1 predictions contain exactly one idea index")
        if len(set(self.presentation_order)) != len(self.presentation_order):
            raise ValueError("presentation_order must not contain duplicates")
        return self

    @property
    def group_key(self) -> tuple[str, str, str]:
        return self.family, self.task_id, self.planner_id


class DatasetManifest(PublicRecord):
    schema_version: Literal["tastybench-dataset"] = SCHEMA_VERSION
    dataset_version: str = Field(min_length=1)
    label_state: Literal["pending", "final"] = "pending"
    files: dict[str, str]
    description: str = ""
