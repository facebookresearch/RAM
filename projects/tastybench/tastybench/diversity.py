# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Pure validation of group-local approach partitions and identity-only joins.

Approach diversity is K / the number of ideas actually judged. It is unrelated
 to Task 2 rewards or the lexical diversity field. Free-text labels are local
 descriptors, not a taxonomy or cross-group clustering identity.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Literal

from pydantic import Field, field_validator, model_validator

from tastybench.schemas import PublicRecord

PROMPT_VERSION = "approach_diversity_v3"
PROMPT_FILENAME = "diversity_judge_cluster_methods.md"
TOLERANCE = 1e-12
OUTCOMES = ("ok", "judge_error", "unparseable", "too_few_ideas")


def partition(
    clusters: list[list[int]], labels: list[str], n: int
) -> tuple[list[list[int]], list[str]]:
    """Validate an exact position partition, then canonicalize clusters and labels."""
    if type(n) is not int or not 1 <= n <= 128:
        raise ValueError("partition size must be an integer in [1,128]")
    if type(clusters) is not list or not clusters:
        raise ValueError("clusters must be a nonempty list of nonempty integer lists")
    if type(labels) is not list or len(labels) != len(clusters):
        raise ValueError("one label per cluster is required")
    if any(
        type(label) is not str or not label.strip() or len(label) > 2048
        for label in labels
    ):
        raise ValueError("labels must be nonempty bounded strings")
    if any(
        type(cluster) is not list
        or not cluster
        or any(type(pos) is not int for pos in cluster)
        for cluster in clusters
    ):
        raise ValueError(
            "cluster positions must be integers, not bool/string/bare singletons"
        )
    positions = [pos for cluster in clusters for pos in cluster]
    if sorted(positions) != list(range(n)):
        raise ValueError("clusters must cover every judged position exactly once")
    ordered = sorted(zip(clusters, labels), key=lambda pair: min(pair[0]))
    return [sorted(cluster) for cluster, _ in ordered], [label for _, label in ordered]


class GroupDiversity(PublicRecord):
    planner_slot: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    n_ideas: int = Field(ge=0, le=128)
    judged_indices: list[int]
    n_distinct_approaches: int | None
    approach_diversity_of_n: float | None
    clusters: list[list[int]] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    split_axes: list[Literal["representation", "family", "formulation"]] | None = None
    rationale: str = ""
    outcome: Literal["ok", "judge_error", "unparseable", "too_few_ideas"] = "ok"
    error_message: str = ""
    n_retries: int = Field(default=0, ge=0, le=2)

    @field_validator("approach_diversity_of_n", mode="before")
    @classmethod
    def strict_ratio(cls, value):
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value)
        ):
            raise ValueError("diversity ratio must be finite numeric, not bool/string")
        return value

    @model_validator(mode="after")
    def validate_result(self):
        if any(type(index) is not int or index < 0 for index in self.judged_indices):
            raise ValueError("judged idea IDs must be nonnegative integers")
        if (
            self.judged_indices != sorted(set(self.judged_indices))
            or len(self.judged_indices) > self.n_ideas
        ):
            raise ValueError(
                "judged_indices must be ascending distinct actual IDs within nominal population"
            )
        n = len(self.judged_indices)
        if self.split_axes is not None:
            if len(set(self.split_axes)) != len(self.split_axes):
                raise ValueError("split_axes must be unique")
            has_split = self.outcome == "ok" and len(self.clusters) > 1
            if bool(self.split_axes) != has_split:
                raise ValueError(
                    "split_axes must describe a multi-cluster partition only"
                )
        if self.outcome == "ok":
            if n < 2:
                raise ValueError(
                    "successful diversity is undefined below two judged ideas"
                )
            clusters, labels = partition(self.clusters, self.labels, n)
            if self.clusters != clusters or self.labels != labels:
                raise ValueError(
                    "saved clusters/labels must be ordered by minimum position"
                )
            if type(
                self.n_distinct_approaches
            ) is not int or self.n_distinct_approaches != len(clusters):
                raise ValueError("stored K disagrees with partition")
            if self.approach_diversity_of_n is None or not math.isclose(
                self.approach_diversity_of_n,
                len(clusters) / n,
                rel_tol=0,
                abs_tol=TOLERANCE,
            ):
                raise ValueError(
                    "stored approach diversity must be K / len(judged_indices)"
                )
        elif (
            self.n_distinct_approaches is not None
            or self.approach_diversity_of_n is not None
            or self.clusters
            or self.labels
        ):
            raise ValueError(
                "failed groups must not carry numeric diversity or a partition"
            )
        elif (self.outcome == "too_few_ideas") != (n < 2):
            raise ValueError("error outcome disagrees with judged candidate count")
        return self

    @property
    def key(self) -> tuple[str, str]:
        return self.planner_slot, self.task_id


class IdeaAnnotation(PublicRecord):
    planner_slot: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    idea_index: int = Field(ge=0)
    cluster_index: int = Field(ge=0)
    cluster_label: str = Field(min_length=1, max_length=2048)

    @property
    def key(self) -> tuple[str, str, int]:
        return self.planner_slot, self.task_id, self.idea_index


class FleetIdentity(PublicRecord):
    planner_slot: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    idea_index: int = Field(ge=0)
    plan_hash: str = Field(pattern=r"^[0-9a-f]{40}$")

    @property
    def key(self) -> tuple[str, str, int]:
        return self.planner_slot, self.task_id, self.idea_index


def annotate_group(group: GroupDiversity) -> list[IdeaAnnotation]:
    """Map judge positions to actual idea IDs; cluster numbers stay group-local."""
    group = GroupDiversity.model_validate(group.model_dump())
    if group.outcome != "ok":
        return []
    by_position = {
        position: cluster
        for cluster, positions in enumerate(group.clusters)
        for position in positions
    }
    return [
        IdeaAnnotation(
            planner_slot=group.planner_slot,
            task_id=group.task_id,
            idea_index=idea,
            cluster_index=by_position[position],
            cluster_label=group.labels[by_position[position]],
        )
        for position, idea in enumerate(group.judged_indices)
    ]


def _unique(rows, name):
    indexed = {row.key: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"duplicate {name} identity")
    return indexed


def validate_annotations(
    groups: list[GroupDiversity], annotations: list[IdeaAnnotation]
) -> None:
    annotations = [
        IdeaAnnotation.model_validate(row.model_dump()) for row in annotations
    ]
    _unique(groups, "diversity group")
    expected = _unique(
        [row for group in groups for row in annotate_group(group)],
        "expected annotation",
    )
    observed = _unique(annotations, "per-idea annotation")
    if expected != observed:
        raise ValueError(
            "per-idea annotations must exactly match successful group partitions/labels/actual IDs"
        )


def join_fleet(
    family: str,
    groups: list[GroupDiversity],
    annotations: list[IdeaAnnotation],
    fleet: list[FleetIdentity],
) -> list[dict]:
    """Exact snapshot identity join. Fleet hashes do NOT prove judged Plan content."""
    if not isinstance(family, str) or not family:
        raise ValueError("trusted family identity is required")
    validate_annotations(groups, annotations)
    groups = [GroupDiversity.model_validate(row.model_dump()) for row in groups]
    annotations = [
        IdeaAnnotation.model_validate(row.model_dump()) for row in annotations
    ]
    fleet = [FleetIdentity.model_validate(row.model_dump()) for row in fleet]
    identities = _unique(fleet, "Task 2 fleet")
    by_group = defaultdict(set)
    for row in fleet:
        by_group[(row.planner_slot, row.task_id)].add(row.idea_index)
    if {group.key for group in groups} != set(by_group):
        raise ValueError("diversity and Task 2 fleet group populations differ")
    for group in groups:
        if group.n_ideas != len(by_group[group.key]) or not set(
            group.judged_indices
        ).issubset(by_group[group.key]):
            raise ValueError(
                "nominal or judged diversity candidates disagree with Task 2 fleet"
            )
    return [
        {
            "family": family,
            **row.model_dump(),
            "plan_hash": identities[row.key].plan_hash,
            "binding_level": "identity_only",
            "judged_plan_content_verified": False,
        }
        for row in sorted(annotations, key=lambda row: row.key)
    ]


def summarize_groups(groups: list[GroupDiversity]) -> dict:
    """Equal successful-group averages; failures/missing readable ideas are coverage."""
    _unique(groups, "diversity group")
    groups = [GroupDiversity.model_validate(group.model_dump()) for group in groups]
    good = [group for group in groups if group.outcome == "ok"]
    n = len(good)
    total_k = sum(group.n_distinct_approaches for group in good)
    histogram = Counter(group.n_distinct_approaches for group in good)
    return {
        "n_groups_total": len(groups),
        "n_ok": n,
        "outcomes": dict(sorted(Counter(group.outcome for group in groups).items())),
        "n_ideas_nominal": sum(group.n_ideas for group in groups),
        "n_ideas_judged": sum(len(group.judged_indices) for group in groups),
        "n_successful_annotations": sum(len(group.judged_indices) for group in good),
        "n_unreadable_or_unjudged": sum(
            group.n_ideas - len(group.judged_indices) for group in groups
        ),
        "mean_approach_diversity_of_n": (
            sum(
                group.n_distinct_approaches / len(group.judged_indices)
                for group in good
            )
            / n
            if n
            else None
        ),
        "mean_n_distinct_approaches": total_k / n if n else None,
        "pct_groups_all_one_approach": (
            100 * sum(group.n_distinct_approaches == 1 for group in good) / n
            if n
            else None
        ),
        "pct_groups_all_distinct": (
            100
            * sum(
                group.n_distinct_approaches == len(group.judged_indices)
                for group in good
            )
            / n
            if n
            else None
        ),
        "k_histogram": {
            str(k): histogram[k]
            for k in range(1, max(5, max(histogram, default=0)) + 1)
        },
        "judged_n_histogram": {
            str(k): value
            for k, value in sorted(
                Counter(len(group.judged_indices) for group in good).items()
            )
        },
        "label_word_limit_diagnostic": {
            "limit": 8,
            "n_labels_over_limit": sum(
                len(label.split()) > 8 for group in good for label in group.labels
            ),
        },
    }


def source_planner_summary(groups: list[GroupDiversity]) -> dict:
    by_planner = defaultdict(list)
    for group in groups:
        if group.outcome == "ok":
            by_planner[group.planner_slot].append(group)
    keys = (
        "mean_approach_diversity_of_n",
        "mean_n_distinct_approaches",
        "pct_groups_all_one_approach",
        "pct_groups_all_distinct",
    )
    return {
        planner: {
            "n_groups": len(rows),
            **{key: summarize_groups(rows)[key] for key in keys},
        }
        for planner, rows in sorted(by_planner.items())
    }


def compare_source_aggregate(actual, stored) -> None:
    """Reconcile shape/counts/finite metrics at the fixed source tolerance."""
    if isinstance(actual, dict):
        if not isinstance(stored, dict) or set(stored) != set(actual):
            raise ValueError(
                "stored diversity aggregate has incorrect fields/population"
            )
        for key in actual:
            compare_source_aggregate(actual[key], stored[key])
    elif actual is None:
        if stored is not None:
            raise ValueError("empty diversity aggregate must be undefined")
    elif type(actual) is int:
        if type(stored) is not int or actual != stored:
            raise ValueError("stored diversity aggregate count disagrees")
    elif (
        type(stored) not in (int, float)
        or not math.isfinite(stored)
        or not math.isclose(actual, stored, rel_tol=0, abs_tol=TOLERANCE)
    ):
        raise ValueError("stored diversity aggregate metric disagrees")
