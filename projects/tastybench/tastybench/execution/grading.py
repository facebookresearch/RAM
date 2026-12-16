# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Normalize trusted separate-verifier rewards; never treat an audit as a grade."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from pydantic import Field, model_validator

from tastybench.execution.tasks import (
    PreparedTaskSpec,
    finite_number,
    normalization_registry_hash,
)
from tastybench.schemas import PublicRecord
from tastybench.scoring.normalization import (
    GRADING_FAILURE_SENTINEL,
    NormalizationSpec,
    normalize_reward,
)


class GradingError(ValueError):
    """Missing, malformed or undefined verifier evidence; never a successful zero."""


def _number(value: Any, label: str) -> float:
    try:
        return finite_number(value, label)
    except ValueError as exc:
        raise GradingError(str(exc)) from exc


def verifier_reward(
    rewards: Mapping[str, Any] | None, *, reward_key: str = "reward"
) -> float:
    """Extract the required numeric key from a flat, finite Harbor reward mapping."""
    if not isinstance(reward_key, str) or not reward_key:
        raise GradingError("reward_key must be an explicit nonempty string")
    if not isinstance(rewards, Mapping) or reward_key not in rewards:
        raise GradingError(f"missing verifier reward key: {reward_key}")
    for key, value in rewards.items():
        if not isinstance(key, str) or not key:
            raise GradingError("verifier rewards require nonempty string keys")
        _number(value, f"verifier reward {key}")
    value = _number(rewards[reward_key], "verifier reward")
    if value == GRADING_FAILURE_SENTINEL:
        raise GradingError("verifier reported a grading failure, not a measured reward")
    return value


class GradeResult(PublicRecord):
    normalized_reward: float = Field(ge=0, le=1)
    raw_metric_value: float
    metric_kind: str = Field(min_length=1)
    reward_key: str = Field(min_length=1)
    normalization: NormalizationSpec
    normalization_registry_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    higher_is_better: bool
    reference_scores: list[float]
    task_fingerprint: str = Field(min_length=1)
    grading_fingerprint: str = Field(min_length=1)
    qualified_task_id: str = Field(min_length=1)
    upstream_url: str | None
    upstream_revision: str | None
    dataset_revision: str | None
    image_reference: str | None
    image_digest: str | None
    reference_url: str | None
    reference_revision: str | None

    @model_validator(mode="after")
    def consistent_result(self) -> GradeResult:
        if self.raw_metric_value == GRADING_FAILURE_SENTINEL:
            raise ValueError("grade contains a verifier failure sentinel")
        expected = normalize_reward(
            self.raw_metric_value,
            normalization=self.normalization,
            reference_scores=self.reference_scores,
            higher_is_better=self.higher_is_better,
        )
        fingerprint = normalization_registry_hash(
            qualified_task_id=self.qualified_task_id,
            metric_kind=self.metric_kind,
            reward_key=self.reward_key,
            normalization=self.normalization,
            higher_is_better=self.higher_is_better,
            reference_scores=self.reference_scores,
            reference_url=self.reference_url,
            reference_revision=self.reference_revision,
        )
        if (self.normalized_reward, self.normalization_registry_hash) != (
            expected,
            fingerprint,
        ):
            raise ValueError(
                "raw metric, normalized reward, or registry binding disagrees"
            )
        return self

    def outcome_fields(self) -> dict[str, Any]:
        """Score fields for OutcomeRecord; registry metadata stays in the sidecar."""
        return {
            "normalized_reward": self.normalized_reward,
            "normalization_registry_hash": self.normalization_registry_hash,
            "raw_metric_value": self.raw_metric_value,
            "metric_kind": self.metric_kind,
        }


def grade_prepared_reward(
    spec: PreparedTaskSpec,
    rewards: Mapping[str, Any] | None,
    *,
    expected_fingerprint: str | None = None,
) -> GradeResult:
    """Apply the declared task normalizer to a finite raw verifier reward."""
    spec.validate_metadata()
    raw_metric = verifier_reward(rewards, reward_key=spec.reward_key)
    fingerprint = spec.fingerprint()
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise GradingError("prepared task changed since pre-execution validation")
    normalization = NormalizationSpec.model_validate(spec.normalization.model_dump())
    try:
        normalized = normalize_reward(
            raw_metric,
            normalization=normalization,
            reference_scores=spec.reference_scores,
            higher_is_better=spec.higher_is_better,
        )
    except ValueError as exc:
        raise GradingError("declared normalization cannot grade this reward") from exc
    registry_hash = spec.normalization_registry_hash()
    grading_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "protocol": "trusted-verifier-normalization-v3",
                "task_fingerprint": fingerprint,
                "normalization_registry_hash": registry_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return GradeResult(
        normalized_reward=normalized,
        raw_metric_value=raw_metric,
        metric_kind=spec.metric_kind,
        reward_key=spec.reward_key,
        normalization=normalization,
        normalization_registry_hash=registry_hash,
        higher_is_better=spec.higher_is_better,
        reference_scores=[_number(x, "reference score") for x in spec.reference_scores],
        task_fingerprint=fingerprint,
        grading_fingerprint=grading_fingerprint,
        qualified_task_id=spec.qualified_id,
        upstream_url=spec.upstream_url,
        upstream_revision=spec.upstream_revision,
        dataset_revision=spec.dataset_revision,
        image_reference=spec.image_reference,
        image_digest=spec.image_digest,
        reference_url=spec.reference_url,
        reference_revision=spec.reference_revision,
    )
