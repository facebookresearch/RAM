# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pure task-specific mappings for the normalized-reward scoring protocol."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import Field, model_validator

from tastybench.schemas import PublicRecord

# Grader failure marker; not a measured reward or an assigned floor.
GRADING_FAILURE_SENTINEL = -1e30


def submission_failure_kind(receipt: object) -> str | None:
    """Project only allowlisted submission faults from a trusted saved receipt.

    Unknown, harness, and unclassified failures are not candidate floors. Never
    use this parser to establish receipt integrity or publish raw receipt text.
    """
    if not isinstance(receipt, str):
        return None
    branch = receipt.split(" | ", 1)[0]
    return {
        "agent: invalid_submission": "invalid_submission",
        "agent: submission_missing": "submission_missing",
    }.get(branch)


class NormalizationSpec(PublicRecord):
    kind: Literal[
        "leaderboard_percentile", "identity_clamped01", "symmetric_baseline_magnitude"
    ] = "leaderboard_percentile"
    scale: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_scale(self) -> NormalizationSpec:
        if (self.kind == "symmetric_baseline_magnitude") != (self.scale is not None):
            raise ValueError(
                "a scale is required only for symmetric_baseline_magnitude"
            )
        return self


def _finite(value: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("score and references must be finite numbers")
    return float(value)


def normalize_reward(
    raw_score: float,
    *,
    normalization: NormalizationSpec,
    reference_scores: Sequence[float] = (),
    higher_is_better: bool = True,
) -> float:
    """Return a higher-is-better score; percentile references use the raw direction."""
    normalization = NormalizationSpec.model_validate(normalization.model_dump())
    raw = _finite(raw_score)
    if type(higher_is_better) is not bool:
        raise ValueError("score direction must be explicit")
    if not isinstance(reference_scores, Sequence) or isinstance(
        reference_scores, (str, bytes, bytearray)
    ):
        raise ValueError("reference scores must be a finite numeric sequence")
    refs = [_finite(value) for value in reference_scores]
    if normalization.kind == "leaderboard_percentile":
        if not refs:
            raise ValueError("leaderboard_percentile requires reference scores")
        beaten = sum(raw > ref if higher_is_better else raw < ref for ref in refs)
        return beaten / len(refs)
    if not higher_is_better:
        raise ValueError("non-percentile normalization expects higher-is-better inputs")
    if normalization.kind == "identity_clamped01":
        return max(0.0, min(1.0, raw))
    scale = normalization.scale
    assert scale is not None
    if raw <= -scale:
        return 0.0
    if raw >= scale:
        return 1.0
    return 0.5 + 0.5 * (raw / scale)
