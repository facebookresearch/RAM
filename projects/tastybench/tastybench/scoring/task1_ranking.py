# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Ranking metrics with raw ground-truth ties preserved."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import fmean

import numpy as np
from scipy import stats

SELECTION_METRICS = (
    "hit_at_1",
    "picked_normalized_reward",
    "regret",
    "kendall_tau",
    "spearman_rho",
    "pairwise_agreement",
)


def random_selection_baselines(
    rewards: Iterable[float], *, full_ranking: bool = True
) -> dict[str, float | None]:
    """Exact expectations for a uniform pick or a uniform full permutation."""
    values = tuple(rewards)
    if not values:
        return dict.fromkeys(SELECTION_METRICS)
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values):
        raise ValueError("random baselines require normalized rewards in [0, 1]")
    best = max(values)
    all_tied = min(values) == best
    mean = best if all_tied else fmean(values)
    has_ordering = full_ranking and not all_tied
    return {
        "hit_at_1": sum(value == best for value in values) / len(values),
        "picked_normalized_reward": mean,
        "regret": fmean(best - value for value in values),
        "kendall_tau": 0.0 if has_ordering else None,
        "spearman_rho": 0.0 if has_ordering else None,
        "pairwise_agreement": 0.5 if has_ordering else None,
    }


@dataclass(frozen=True)
class RankingScore:
    kendall_tau: float
    spearman_rho: float
    pairwise_agreement: float
    n_ideas: int


def rank_ideas_by_reward(idea_ids: list[str], rewards: list[float]) -> list[str]:
    if len(idea_ids) != len(rewards):
        raise ValueError("len mismatch")
    order = np.argsort(-np.asarray(rewards, dtype=float), kind="stable")
    return [idea_ids[i] for i in order]


def score_ranking(
    pi_ranker: list[str], ground_truth_rewards: dict[str, float]
) -> RankingScore:
    if len(set(pi_ranker)) != len(pi_ranker):
        raise ValueError("pi_ranker must not contain duplicate ids")
    if set(pi_ranker) != set(ground_truth_rewards):
        raise ValueError("ranking and ground-truth keys must match")
    n = len(pi_ranker)
    if n < 2:
        return RankingScore(float("nan"), float("nan"), float("nan"), n)
    xs = np.arange(n, dtype=float)
    ys = np.asarray([ground_truth_rewards[i] for i in pi_ranker], dtype=float)
    if not np.all(np.isfinite(ys)):
        raise ValueError("ground-truth scores must be finite")
    if np.all(ys == ys[0]):
        return RankingScore(float("nan"), float("nan"), float("nan"), n)
    tau = stats.kendalltau(-xs, ys, variant="b")
    rho = stats.spearmanr(-xs, ys)
    agree = disagree = 0
    for a in range(n):
        for b in range(a + 1, n):
            delta = ys[a] - ys[b]
            if delta > 0:
                agree += 1
            elif delta < 0:
                disagree += 1
    pairs = agree + disagree
    return RankingScore(
        float(tau.statistic),
        float(rho.statistic),
        agree / pairs if pairs else float("nan"),
        n,
    )
