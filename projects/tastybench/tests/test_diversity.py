# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import copy
import math

import pytest

from tastybench.diversity import (
    FleetIdentity,
    GroupDiversity,
    IdeaAnnotation,
    annotate_group,
    compare_source_aggregate,
    join_fleet,
    partition,
    summarize_groups,
    validate_annotations,
)


def group(**kwargs):
    values = dict(
        planner_slot="planner",
        task_id="task",
        n_ideas=3,
        judged_indices=[2, 5, 9],
        n_distinct_approaches=2,
        approach_diversity_of_n=2 / 3,
        clusters=[[0, 2], [1]],
        labels=["trees", "linear"],
    )
    values.update(kwargs)
    return GroupDiversity.model_validate(values)


def fleet():
    return [
        FleetIdentity(
            planner_slot="planner", task_id="task", idea_index=idea, plan_hash="a" * 40
        )
        for idea in [2, 5, 9]
    ]


def test_ratio_is_k_over_actually_judged_n_not_nominal_or_shifted():
    value = group(n_ideas=5)
    assert summarize_groups([value])["mean_approach_diversity_of_n"] == 2 / 3
    assert value.approach_diversity_of_n != (2 - 1) / (3 - 1)
    identical = group(
        clusters=[[0, 1, 2]],
        labels=["same"],
        n_distinct_approaches=1,
        approach_diversity_of_n=1 / 3,
    )
    assert summarize_groups([identical])["mean_approach_diversity_of_n"] == 1 / 3


def test_canonical_partition_preserves_label_alignment():
    clusters, labels = partition([[2], [1, 0]], ["singleton", "pair"], 3)
    assert clusters == [[0, 1], [2]] and labels == ["pair", "singleton"]


@pytest.mark.parametrize(
    "clusters",
    [
        [],
        [[]],
        [0, [1, 2]],
        [["0", 1], [2]],
        [[False, 1], [2]],
        [[0, 1]],
        [[0, 1], [1, 2]],
        [[0, 1], [3]],
        [[-1, 0], [1, 2]],
    ],
)
def test_corrupt_partitions_are_not_coerced_or_repaired(clusters):
    with pytest.raises(ValueError):
        partition(clusters, ["label"] * len(clusters), 3)


@pytest.mark.parametrize(
    "labels", [[], ["only"], [True, "label"], ["", "label"], ["x" * 2049, "label"]]
)
def test_label_shape_is_strict_but_not_a_controlled_vocabulary(labels):
    with pytest.raises(ValueError):
        partition([[0, 2], [1]], labels, 3)


def test_identical_labels_never_merge_clusters_or_other_groups():
    a = group(labels=["same free label", "same free label"])
    b = group(task_id="other", labels=["same free label", "different spelling"])
    summary = summarize_groups([a, b])
    assert summary["mean_n_distinct_approaches"] == 2
    assert summary["k_histogram"]["2"] == 2
    long_label = "one two three four five six seven eight nine"
    diagnostic = summarize_groups([group(labels=[long_label, "tree"])])
    assert diagnostic["label_word_limit_diagnostic"]["n_labels_over_limit"] == 1
    assert diagnostic["mean_n_distinct_approaches"] == 2


def test_annotations_map_position_not_actual_id_and_cluster_indices_are_local():
    rows = annotate_group(group())
    assert [(row.idea_index, row.cluster_index, row.cluster_label) for row in rows] == [
        (2, 0, "trees"),
        (5, 1, "linear"),
        (9, 0, "trees"),
    ]
    joined = join_fleet("mlebench", [group()], rows, fleet())
    assert len(joined) == 3
    assert all(
        row["plan_hash"] == "a" * 40
        and row["binding_level"] == "identity_only"
        and row["judged_plan_content_verified"] is False
        for row in joined
    )


@pytest.mark.parametrize(
    "mutate",
    [
        "missing",
        "extra",
        "duplicate",
        "cluster",
        "label",
        "foreign_task",
        "foreign_idea",
    ],
)
def test_per_idea_bijection_and_partition_label_must_match(mutate):
    rows = annotate_group(group())
    if mutate == "missing":
        rows.pop()
    elif mutate == "duplicate":
        rows.append(rows[0])
    elif mutate == "extra":
        rows.append(
            IdeaAnnotation(
                planner_slot="other",
                task_id="task",
                idea_index=2,
                cluster_index=0,
                cluster_label="trees",
            )
        )
    else:
        field, value = {
            "cluster": ("cluster_index", 1),
            "label": ("cluster_label", "wrong"),
            "foreign_task": ("task_id", "other"),
            "foreign_idea": ("idea_index", 99),
        }[mutate]
        rows[0] = rows[0].model_copy(update={field: value})
    with pytest.raises(ValueError):
        validate_annotations([group()], rows)


@pytest.mark.parametrize(
    "mutate", ["missing", "extra", "duplicate", "foreign_task", "nominal"]
)
def test_task2_identity_join_rejects_missing_extra_duplicate_candidates(mutate):
    rows = fleet()
    value = group()
    if mutate == "missing":
        rows.pop()
    elif mutate == "duplicate":
        rows.append(rows[0])
    elif mutate == "extra":
        rows.append(rows[0].model_copy(update={"idea_index": 99}))
    elif mutate == "foreign_task":
        rows[0] = rows[0].model_copy(update={"task_id": "foreign"})
    else:
        value = group(n_ideas=5)
    with pytest.raises(ValueError):
        join_fleet("mlebench", [value], annotate_group(value), rows)


@pytest.mark.parametrize(
    "outcome,n", [("judge_error", 3), ("unparseable", 3), ("too_few_ideas", 1)]
)
def test_error_rows_are_coverage_not_fabricated_zero(outcome, n):
    error = group(
        task_id="error",
        judged_indices=list(range(n)),
        clusters=[],
        labels=[],
        n_distinct_approaches=None,
        approach_diversity_of_n=None,
        outcome=outcome,
    )
    summary = summarize_groups([group(), error])
    assert summary["n_groups_total"] == 2 and summary["n_ok"] == 1
    assert summary["mean_approach_diversity_of_n"] == 2 / 3
    assert summary["outcomes"][outcome] == 1
    assert annotate_group(error) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("judged_indices", [2, 2, 9]),
        ("judged_indices", [2, True, 9]),
        ("judged_indices", [9, 5, 2]),
        ("n_distinct_approaches", 1),
        ("n_distinct_approaches", True),
        ("approach_diversity_of_n", 0.5),
        ("approach_diversity_of_n", float("nan")),
        ("outcome", "unknown"),
    ],
)
def test_group_boundary_strict_counts_values_and_known_status(field, value):
    with pytest.raises(ValueError):
        group(**{field: value})


def test_summary_independent_manual_histogram_and_denominator():
    values = [
        group(),
        group(
            task_id="second",
            clusters=[[0], [1], [2]],
            labels=["one", "two", "three"],
            n_distinct_approaches=3,
            approach_diversity_of_n=1.0,
        ),
    ]
    summary = summarize_groups(values)
    assert summary["mean_n_distinct_approaches"] == 2.5
    assert math.isclose(summary["mean_approach_diversity_of_n"], 5 / 6)
    assert summary["pct_groups_all_distinct"] == 50
    assert summary["k_histogram"] == {"1": 0, "2": 1, "3": 1, "4": 0, "5": 0}
    with pytest.raises(ValueError, match="duplicate"):
        summarize_groups([values[0], values[0]])


@pytest.mark.parametrize("stored", [float("nan"), float("inf"), True, "0.4", 0.6])
def test_aggregate_reconciliation_rejects_false_or_nonfinite_metric(stored):
    with pytest.raises(ValueError):
        compare_source_aggregate(0.4, stored)
