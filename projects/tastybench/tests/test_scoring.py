# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
from itertools import permutations
from statistics import fmean

import numpy as np
import pytest

from tastybench.data import BenchmarkDataset, import_outcomes, prediction_input_hash
from tastybench.evaluation import bootstrap_mean, score_generation, score_predictions
from tastybench.schemas import OutcomeRecord, PredictionRecord
from tastybench.scoring.task1_ranking import (
    random_selection_baselines,
    rank_ideas_by_reward,
    score_ranking,
)
from tastybench.scoring.task2_generation import score_per_problem, trial_result_to_score


def test_tie_aware_ranking():
    score = score_ranking(["a", "b", "c"], {"a": 1.0, "b": 1.0, "c": 0.0})
    assert score.pairwise_agreement == 1.0
    assert 0 < score.kendall_tau < 1
    assert math.isnan(score_ranking(["a", "b"], {"a": 0, "b": 0}).kendall_tau)
    assert rank_ideas_by_reward(["a", "b"], [1, 1]) == ["a", "b"]


def test_random_selection_baselines_match_enumerated_permutations():
    truth = {"a": 1.0, "b": 1.0, "c": 0.25, "d": 0.0, "e": 0.25}
    orders = list(permutations(truth))
    picks = [truth[order[0]] for order in orders]
    expected = random_selection_baselines(truth.values())
    assert expected["hit_at_1"] == pytest.approx(
        fmean(score == max(truth.values()) for score in picks)
    )
    assert expected["picked_normalized_reward"] == pytest.approx(fmean(picks))
    assert expected["regret"] == pytest.approx(
        fmean(max(truth.values()) - score for score in picks)
    )
    ranking_scores = [score_ranking(list(order), truth) for order in orders]
    for metric in ("kendall_tau", "spearman_rho", "pairwise_agreement"):
        assert expected[metric] == pytest.approx(
            fmean(getattr(r, metric) for r in ranking_scores)
        )


def test_random_selection_baselines_respect_undefined_metrics():
    assert set(random_selection_baselines(()).values()) == {None}
    tied = random_selection_baselines([0.11] * 5)
    assert tied == {
        "hit_at_1": 1,
        "picked_normalized_reward": 0.11,
        "regret": 0,
        "kendall_tau": None,
        "spearman_rho": None,
        "pairwise_agreement": None,
    }
    one = random_selection_baselines([0.5])
    assert one["pairwise_agreement"] is None and one["hit_at_1"] == 1
    for invalid in (float("nan"), float("inf"), -0.01, 1.01):
        with pytest.raises(ValueError, match="normalized rewards"):
            random_selection_baselines([invalid])


@pytest.mark.parametrize("ranking,truth", [(["a", "a"], {"a": 1}), (["a"], {"b": 1})])
def test_invalid_ranking(ranking, truth):
    with pytest.raises(ValueError):
        score_ranking(ranking, truth)


@pytest.mark.parametrize(
    "status,expected",
    [
        ("completed", 0.5),
        ("aborted-infeasible", 0),
        ("aborted-safety-flag", 0),
        ("aborted-non-compliant", 0),
        ("aborted-taxonomy-gap", 0),
        ("aborted-runtime-error", None),
        ("aborted-timeout", 0),
    ],
)
def test_failure_semantics(status, expected):
    trial = OutcomeRecord(
        family="synthetic",
        task_id="toy",
        planner_id="p",
        idea_index=0,
        plan_hash="toy",
        status=status,
        normalized_reward=0.5 if status == "completed" else None,
    )
    assert trial_result_to_score(trial) == expected


def test_unknown_status_fails(dataset):
    with pytest.raises(ValueError):
        trial_result_to_score(
            dataset.outcomes[0].model_copy(update={"status": "unknown"})
        )


def test_exclusion_and_embedding_alignment():
    score = score_per_problem(
        problem_id="toy",
        scores=[0, None, 1],
        idea_embeddings=np.array([[0], [100], [2]]),
    )
    assert score.n == 3
    assert score.mean_of_n == 0.5
    assert score.diversity_of_n == 2
    assert score_per_problem(problem_id="toy", scores=[None]).max_of_n is None
    with pytest.raises(ValueError):
        score_per_problem(
            problem_id="toy", scores=[1], idea_embeddings=np.array([[0], [1]])
        )


def test_generation_report(dataset):
    report = score_generation(dataset, n_bootstrap=20)
    assert report["per_task"][0]["max_of_n"] == 0.9
    assert report["per_task"][0]["mean_of_n"] == 0.5
    assert not report["provisional"]
    assert report["random_baseline"] is None
    assert report["aggregates"][0]["metrics"]["mean_of_n"]["n_tasks"] == 1


def test_pending_labels_require_explicit_optin(dataset):
    pending = import_outcomes(dataset, dataset.outcomes[:1])
    with pytest.raises(ValueError, match="pending"):
        score_generation(pending)
    report = score_generation(pending, allow_partial=True, n_bootstrap=10)
    assert report["provisional"]
    assert not report["per_task"]
    assert report["population"]["n_unlabelled"] == 4


def test_mixed_policy_refused(dataset):
    changed = dataset.outcomes[-1].model_copy(update={"judge_policy_hash": "other"})
    mixed = BenchmarkDataset(
        dataset.manifest,
        dataset.problems,
        dataset.plans,
        dataset.outcomes[:-1] + [changed],
    )
    with pytest.raises(ValueError, match="mix"):
        score_generation(mixed, allow_partial=True)


def test_missing_provenance_is_provisional(dataset):
    labels = [
        o.model_copy(update={"judge_policy_hash": None}) for o in dataset.outcomes
    ]
    unverified = BenchmarkDataset(
        dataset.manifest, dataset.problems, dataset.plans, labels
    )
    with pytest.raises(ValueError, match="provenance"):
        score_generation(unverified)
    assert score_generation(unverified, allow_partial=True, n_bootstrap=10)[
        "provisional"
    ]


def prediction(dataset, **overrides):
    record = PredictionRecord(
        **{
            **dict(
                family="synthetic",
                task_id="toy",
                planner_id="toy-planner",
                selector_id="toy-selector",
                config="listwise-bare",
                ranking=[2, 4, 3, 1, 0],
            ),
            **overrides,
        }
    )
    ids = [p.idea_index for p in dataset.groups()[record.group_key]]
    return record.model_copy(
        update={
            "candidate_ids": ids,
            "input_hash": prediction_input_hash(dataset, record.group_key, ids),
        }
    )


def test_selection_report_and_chance(dataset):
    report = score_predictions(
        dataset,
        [
            prediction(
                dataset,
            )
        ],
        n_bootstrap=10,
    )
    row = report["per_group"][0]
    assert row["hit_at_1"] == 1
    assert row["regret"] == 0
    assert row["chance_hit_at_1"] == pytest.approx(1 / 5)
    assert row["kendall_tau"] == pytest.approx(1)
    assert row["random_baselines"] == pytest.approx(
        {
            "hit_at_1": 0.2,
            "picked_normalized_reward": 0.5,
            "regret": 0.4,
            "kendall_tau": 0,
            "spearman_rho": 0,
            "pairwise_agreement": 0.5,
        }
    )
    aggregate = report["aggregates"][0]
    assert (
        aggregate["random_baselines"]["hit_at_1"]
        == aggregate["metrics"]["chance_hit_at_1"]
    )
    top = score_predictions(
        dataset, [prediction(dataset, config="top1-bare", ranking=[2])], n_bootstrap=10
    )
    assert top["per_group"][0]["kendall_tau"] is None
    assert top["per_group"][0]["random_baselines"]["pairwise_agreement"] is None
    assert top["aggregates"][0]["random_baselines"]["kendall_tau"]["n_tasks"] == 0


def test_order_replicas_not_independent_tasks(dataset):
    report = score_predictions(
        dataset,
        [prediction(dataset, order_index=0), prediction(dataset, order_index=1)],
        n_bootstrap=10,
    )
    assert report["aggregates"][0]["metrics"]["hit_at_1"]["n_tasks"] == 1
    assert report["aggregates"][0]["n_predictions"] == 2


def test_rendered_hashes_do_not_split_task_aggregates(dataset):
    first = prediction(
        dataset,
        prompt_hash="rendered-task-1",
        template_hash="template",
        prompt_variant="custom",
    )
    second_plans = [p.model_copy(update={"task_id": "toy2"}) for p in dataset.plans]
    second_outcomes = [
        o.model_copy(update={"task_id": "toy2"}) for o in dataset.outcomes
    ]
    combined = BenchmarkDataset(
        dataset.manifest,
        dataset.problems + [dataset.problems[0].model_copy(update={"task_id": "toy2"})],
        dataset.plans + second_plans,
        dataset.outcomes + second_outcomes,
    )
    second = prediction(
        combined,
        task_id="toy2",
        prompt_hash="rendered-task-2",
        template_hash="template",
        prompt_variant="custom",
    )
    report = score_predictions(combined, [first, second], n_bootstrap=10)
    assert len(report["aggregates"]) == 1
    assert report["aggregates"][0]["metrics"]["hit_at_1"]["n_tasks"] == 2


def test_prompt_variants_evaluate_separately(dataset):
    report = score_predictions(
        dataset,
        [
            prediction(dataset, prompt_variant="v1", template_hash="v1"),
            prediction(dataset, prompt_variant="v2", template_hash="v2"),
        ],
        n_bootstrap=10,
    )
    assert len(report["aggregates"]) == 2


def test_unknown_and_duplicate_predictions_fail(dataset):
    with pytest.raises(ValueError, match="unknown"):
        score_predictions(dataset, [prediction(dataset, ranking=[100])])
    with pytest.raises(ValueError, match="duplicate"):
        score_predictions(
            dataset,
            [
                prediction(
                    dataset,
                ),
                prediction(
                    dataset,
                ),
            ],
        )


def test_seeded_bootstrap():
    assert bootstrap_mean([0, 1, 0.5], seed=3, n_bootstrap=10) == bootstrap_mean(
        [0, 1, 0.5], seed=3, n_bootstrap=10
    )
    with pytest.raises(ValueError):
        bootstrap_mean([1], n_bootstrap=0)


def test_selection_bootstrap_invariant_under_prediction_row_order(dataset):
    from tastybench.reproduction import predictions_hash

    old_problem, old_plans, old_outcomes = (
        dataset.problems[0],
        dataset.plans[:],
        dataset.outcomes[:],
    )
    for i in range(1, 17):
        task_id = f"toy-{i:02d}"
        dataset.problems.append(old_problem.model_copy(update={"task_id": task_id}))
        dataset.plans.extend(
            p.model_copy(update={"task_id": task_id}) for p in old_plans
        )
        dataset.outcomes.extend(
            o.model_copy(
                update={
                    "task_id": task_id,
                    "normalized_reward": o.normalized_reward * i / 17,
                }
            )
            for o in old_outcomes
        )
    picks = [prediction(dataset, task_id=p.task_id) for p in dataset.problems]
    reverse = picks[::-1]
    assert predictions_hash(picks) == predictions_hash(reverse)
    assert (
        score_predictions(dataset, picks, n_bootstrap=251)["aggregates"]
        == score_predictions(dataset, reverse, n_bootstrap=251)["aggregates"]
    )
