# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Generation aggregates: planner faults are zero; infrastructure aborts excluded."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from tastybench.schemas import OutcomeRecord
from tastybench.scoring.normalization import GRADING_FAILURE_SENTINEL

_PLANNER_FAULT_STATUSES = frozenset(
    {
        "aborted-non-compliant",
        "aborted-taxonomy-gap",
        "aborted-infeasible",
        "aborted-safety-flag",
    }
)


def normalized_outcome(trial: OutcomeRecord) -> tuple[float | None, str]:
    """Return the normalized score and the evidence used to assign or exclude it."""
    trial = OutcomeRecord.model_validate(trial.model_dump())
    if trial.submission_failure is not None:
        if (
            trial.status != "completed"
            or not trial.n_executor_steps
            or trial.audit_outcome not in (None, "feasible")
            or trial.raw_metric_value is not None
            or trial.normalized_reward is not None
        ):
            raise ValueError(
                "submission failure requires completed execution with no grader scores"
            )
        return 0.0, "submission_floor"
    if trial.status != "completed" and any(
        value is not None
        for value in (
            trial.normalized_reward,
            trial.raw_metric_value,
        )
    ):
        raise ValueError("failed outcomes cannot supply grader scores")
    if trial.audit_outcome == "auditor_error":
        if trial.status not in {
            "audit-excluded",
            "aborted-runtime-error",
            "launch-error",
        }:
            raise ValueError("outcome conflicts with a failed audit call")
        if trial.n_executor_steps:
            raise ValueError("failed audit cannot have executor invocations")
        return None, "audit_error"
    if trial.status == "completed":
        if trial.audit_outcome == "safety_flag":
            raise ValueError("completion conflicts with the recorded audit outcome")
        if trial.n_executor_steps == 0 and any(
            value is not None
            for value in (
                trial.normalized_reward,
                trial.raw_metric_value,
            )
        ):
            raise ValueError("completed grading evidence requires executor invocations")
        if trial.raw_metric_value == GRADING_FAILURE_SENTINEL:
            return None, "missing_normalization"
        if trial.normalized_reward is not None:
            return trial.normalized_reward, "graded"
        return None, "missing_normalization"
    if trial.status == "audit-excluded":
        if trial.n_executor_steps:
            raise ValueError("audit exclusion cannot have executor steps")
        if trial.audit_outcome in ("infeasible", "safety_flag"):
            return 0.0, "failure_floor"
        raise ValueError(
            "audit exclusion requires explicit infeasible, safety_flag or auditor_error evidence"
        )
    if trial.status in _PLANNER_FAULT_STATUSES or trial.status == "aborted-timeout":
        return 0.0, "failure_floor"
    if trial.status == "verifier-error":
        if not trial.n_executor_steps or trial.audit_outcome in {
            "auditor_error",
            "safety_flag",
        }:
            raise ValueError(
                "verifier error requires a reviewed execution before verification"
            )
        return None, "verifier_error"
    if trial.status in {"aborted-runtime-error", "launch-error"}:
        if trial.n_executor_steps is None:
            return None, "unknown_executor_steps"
        if trial.n_executor_steps == 0:
            return None, "infrastructure"
        return 0.0, "failure_floor"
    raise ValueError(f"unknown TrialStatus: {trial.status!r}")


def trial_result_to_score(trial: OutcomeRecord) -> float | None:
    """Return the normalized reward or policy floor; exclude missing evidence."""
    return normalized_outcome(trial)[0]


def lexical_method_embeddings(methods: list[str]) -> np.ndarray:
    """Group-local lowercased bag-of-word trigrams, with L2-normalized rows."""
    counts = []
    for method in methods:
        words = method.lower().split()
        counts.append(Counter(zip(words, words[1:], words[2:])))
    vocab = sorted({word for row in counts for word in row})
    result = np.array([[row[w] for w in vocab] for row in counts], dtype=float)
    if not counts:
        return np.empty((0, 0))
    norms = np.linalg.norm(result, axis=1)
    norms[norms == 0] = 1
    return result / norms[:, None]


@dataclass(frozen=True)
class PerProblemGenScore:
    problem_id: str
    n: int
    max_of_n: float | None
    mean_of_n: float | None
    stdev_of_n: float | None
    diversity_of_n: float | None


@dataclass(frozen=True)
class PlannerGenerationScore:
    planner_id: str
    iteration: int
    per_problem: dict[str, PerProblemGenScore] = field(default_factory=dict)

    def _mean(self, attr: str) -> float | None:
        values = [
            getattr(p, attr)
            for p in self.per_problem.values()
            if getattr(p, attr) is not None
        ]
        return float(np.mean(values)) if values else None

    @property
    def mean_max_of_n(self) -> float | None:
        return self._mean("max_of_n")

    @property
    def mean_mean_of_n(self) -> float | None:
        return self._mean("mean_of_n")

    @property
    def mean_stdev_of_n(self) -> float | None:
        return self._mean("stdev_of_n")

    @property
    def mean_diversity_of_n(self) -> float | None:
        return self._mean("diversity_of_n")


def _pairwise_mean_distance(vecs: np.ndarray) -> float | None:
    if vecs.shape[0] < 2:
        return None
    return float(
        np.mean(
            [
                np.linalg.norm(vecs[i] - vecs[j])
                for i in range(vecs.shape[0])
                for j in range(i + 1, vecs.shape[0])
            ]
        )
    )


def score_per_problem(
    *,
    problem_id: str,
    scores: list[float | None],
    idea_embeddings: np.ndarray | None = None,
) -> PerProblemGenScore:
    if idea_embeddings is not None and idea_embeddings.shape[0] != len(scores):
        raise ValueError("embeddings must be row-aligned with scores")
    indices = [i for i, score in enumerate(scores) if score is not None]
    graded = [scores[i] for i in indices]
    if graded and not np.all(np.isfinite(graded)):
        raise ValueError("generation scores must be finite")
    return PerProblemGenScore(
        problem_id=problem_id,
        n=len(scores),
        max_of_n=float(max(graded)) if graded else None,
        mean_of_n=float(np.mean(graded)) if graded else None,
        stdev_of_n=float(np.std(graded, ddof=0)) if graded else None,
        diversity_of_n=(
            _pairwise_mean_distance(idea_embeddings[indices])
            if idea_embeddings is not None and indices
            else None
        ),
    )


def iteration_delta(
    curr: PlannerGenerationScore, prev: PlannerGenerationScore
) -> dict[str, float | None]:
    """Unpaired across each iteration's own task population, as in the source."""
    if curr.planner_id != prev.planner_id:
        raise ValueError("planner mismatch")
    result = {}
    for short in ["max", "mean", "stdev", "diversity"]:
        attr = f"mean_{short}_of_n"
        a, b = getattr(curr, attr), getattr(prev, attr)
        result[f"delta_{short}_of_n"] = (
            a - b if a is not None and b is not None else None
        )
    return result
