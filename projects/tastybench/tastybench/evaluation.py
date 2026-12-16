# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline reports with explicit label, policy, and effective-sample boundaries."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations

import numpy as np
from scipy.stats import wilcoxon

from tastybench.data import BenchmarkDataset, prediction_input_hash
from tastybench.schemas import EXECUTOR_STEP_COUNT_VERSION, PredictionRecord
from tastybench.scoring.task1_ranking import (
    SELECTION_METRICS,
    random_selection_baselines,
    score_ranking,
)
from tastybench.scoring.task2_generation import (
    lexical_method_embeddings,
    normalized_outcome,
    score_per_problem,
    trial_result_to_score,
)


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def bootstrap_mean(
    values: list[float], *, seed: int = 0, n_bootstrap: int = 1000
) -> dict:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    if not values:
        return {"mean": None, "ci95": None, "n_tasks": 0}
    xs = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(xs)):
        raise ValueError("bootstrap inputs must be finite")
    rng = np.random.default_rng(seed)
    draws = [
        float(np.mean(rng.choice(xs, size=len(xs), replace=True)))
        for _ in range(n_bootstrap)
    ]
    return {
        "mean": float(np.mean(xs)),
        "ci95": [float(x) for x in np.quantile(draws, [0.025, 0.975])],
        "n_tasks": len(xs),
    }


def complete_task_dataset(dataset: BenchmarkDataset) -> BenchmarkDataset:
    """Select Group A: every arm has ideas 0–4 and all five are scored."""
    plans_by_task = defaultdict(lambda: defaultdict(list))
    planners_by_family = defaultdict(set)
    outcomes = {row.key: normalized_outcome(row)[0] for row in dataset.outcomes}
    for plan in dataset.plans:
        task = (plan.family, plan.task_id)
        plans_by_task[task][plan.planner_id].append(plan)
        planners_by_family[plan.family].add(plan.planner_id)
    tasks = {
        task
        for task, arms in plans_by_task.items()
        if arms.keys() == planners_by_family[task[0]]
        and all(
            {plan.idea_index for plan in group} == set(range(5))
            and all(outcomes.get(plan.key) is not None for plan in group)
            for group in arms.values()
        )
    }
    return BenchmarkDataset(
        dataset.manifest,
        [row for row in dataset.problems if row.key in tasks],
        [row for row in dataset.plans if row.group_key[:2] in tasks],
        [row for row in dataset.outcomes if row.group_key[:2] in tasks],
    )


def _coverage(source, selected):
    tasks = {row.key for row in source.problems}
    keep = {(row.family, row.task_id) for row in selected.plans}
    outcomes = [
        (row.group_key[:2], *normalized_outcome(row)) for row in source.outcomes
    ]
    tasks_with_scores = {task for task, score, _ in outcomes if score is not None}
    return {
        "policy": "complete_tasks_all_planners_five_scored_candidates_v1",
        "n_source_tasks": len(tasks),
        "n_scored_tasks": len(keep),
        "n_partial_tasks": len(tasks_with_scores - keep),
        "n_zero_score_coverage_tasks": len(tasks - tasks_with_scores),
        "excluded_tasks": [
            {"family": family, "task_id": task} for family, task in sorted(tasks - keep)
        ],
        "source_outcome_counts": dict(
            sorted(Counter(evidence for _, _, evidence in outcomes).items())
        ),
        "n_unlabelled": len(source.plans) - len(source.outcomes),
    }


def validate_scoring_dataset(
    dataset: BenchmarkDataset, *, allow_partial: bool = False
) -> bool:
    dataset.__post_init__()
    if dataset.manifest.label_state != "final" and not allow_partial:
        raise ValueError(
            "labels are pending; use allow_partial explicitly for provisional analysis"
        )
    policies = {
        (o.judge_policy_hash, o.taxonomy_hash, o.defaults_hash, o.execution_protocol)
        for o in dataset.outcomes
    }
    if len(policies) > 1:
        raise ValueError(
            "outcomes mix execution/judge/default provenance; evaluate separately"
        )
    verified = bool(policies) and all(all(p) for p in policies)
    registries = defaultdict(set)
    task_provenance = defaultdict(set)
    complete = True
    for row in dataset.outcomes:
        _, evidence = normalized_outcome(row)
        if evidence == "missing_normalization" and not allow_partial:
            raise ValueError("completed outcome lacks normalized_reward evidence")
        registries[row.group_key[:2]].add(row.normalization_registry_hash)
        for field in (
            "task_fingerprint",
            "reference_scores_hash",
            "execution_settings_hash",
        ):
            task_provenance[(row.group_key[:2], field)].add(getattr(row, field))
        complete &= (
            evidence != "missing_normalization"
            and row.normalization_registry_hash is not None
            and row.n_executor_steps is not None
            and row.executor_step_count_version == EXECUTOR_STEP_COUNT_VERSION
        )
    if any(len(hashes) > 1 for hashes in registries.values()):
        raise ValueError("outcomes mix normalization registries for the same task")
    if any(len(values - {None}) > 1 for values in task_provenance.values()):
        raise ValueError(
            "outcomes mix prepared tasks, references, or execution settings for the same task"
        )
    if any(len(values) > 1 for values in task_provenance.values()):
        complete = False
    verified = verified and complete
    if not verified and not allow_partial:
        raise ValueError(
            "outcome provenance is incomplete; provisional analysis requires allow_partial"
        )
    return verified


def score_generation(
    dataset: BenchmarkDataset,
    *,
    allow_partial: bool = False,
    seed: int = 0,
    n_bootstrap: int = 1000,
) -> dict:
    verified = validate_scoring_dataset(dataset, allow_partial=allow_partial)
    source = dataset
    dataset = complete_task_dataset(dataset)
    if not dataset.plans and not allow_partial:
        raise ValueError("no complete normalized-reward tasks")
    generation_metrics = ["max_of_n", "mean_of_n", "stdev_of_n", "diversity_of_n"]
    outcomes = {o.key: o for o in dataset.outcomes}
    rows = []
    aggregates = defaultdict(list)
    for key, plans in dataset.groups().items():
        family, task_id, planner = key
        labels = [outcomes.get(p.key) for p in plans]
        if any(o is None for o in labels) and not allow_partial:
            raise ValueError(f"missing outcomes for group {key}")
        scores = [trial_result_to_score(o) if o is not None else None for o in labels]
        lexical = lexical_method_embeddings([p.plan.proposed_method for p in plans])
        record = {
            "family": family,
            "task_id": task_id,
            "planner_id": planner,
            **asdict(
                score_per_problem(
                    problem_id=task_id, scores=scores, idea_embeddings=lexical
                )
            ),
            "score_evidence": dict(
                sorted(
                    Counter(
                        normalized_outcome(o)[1] for o in labels if o is not None
                    ).items()
                )
            ),
            "n_labelled": sum(o is not None for o in labels),
            "n_graded": sum(s is not None for s in scores),
            "n_infra_excluded": sum(
                o is not None and s is None for o, s in zip(labels, scores)
            ),
            "n_missing": sum(o is None for o in labels),
        }
        rows.append(record)
        aggregates[(family, planner)].append(record)
    summary = []
    for (family, planner), group in sorted(aggregates.items()):
        summary.append(
            {
                "family": family,
                "planner_id": planner,
                "n_tasks_total": len(group),
                "n_ideas_total": sum(r["n"] for r in group),
                "n_missing": sum(r["n_missing"] for r in group),
                "n_infra_excluded": sum(r["n_infra_excluded"] for r in group),
                "metrics": {
                    metric: bootstrap_mean(
                        [r[metric] for r in group if r[metric] is not None],
                        seed=seed,
                        n_bootstrap=n_bootstrap,
                    )
                    for metric in generation_metrics
                },
            }
        )
    paired = []
    families = sorted({r["family"] for r in rows})
    for family in families:
        arms = sorted({r["planner_id"] for r in rows if r["family"] == family})
        for arm_a, arm_b in combinations(arms, 2):
            left = {
                r["task_id"]: r
                for r in rows
                if r["family"] == family and r["planner_id"] == arm_a
            }
            right = {
                r["task_id"]: r
                for r in rows
                if r["family"] == family and r["planner_id"] == arm_b
            }
            for metric in ["max_of_n", "mean_of_n"]:
                tasks = sorted(
                    t
                    for t in left.keys() & right.keys()
                    if left[t][metric] is not None and right[t][metric] is not None
                )
                deltas = [left[t][metric] - right[t][metric] for t in tasks]
                pvalue = (
                    float(wilcoxon(deltas).pvalue)
                    if deltas and any(deltas)
                    else (1.0 if deltas else None)
                )
                paired.append(
                    {
                        "family": family,
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "metric": metric,
                        "paired_tasks": tasks,
                        "difference_a_minus_b": bootstrap_mean(
                            deltas, seed=seed, n_bootstrap=n_bootstrap
                        ),
                        "wilcoxon_pvalue": pvalue,
                    }
                )
    return {
        "dataset_version": dataset.manifest.dataset_version,
        "score_axis": "normalized_reward",
        "population": _coverage(source, dataset),
        "provisional": dataset.manifest.label_state != "final" or not verified,
        "provenance_verified": verified,
        "random_baseline": None,
        "weighting": "equal task weight, reported separately by family and planner",
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "per_task": rows,
        "aggregates": summary,
        "paired_comparisons": paired,
    }


def score_predictions(
    dataset: BenchmarkDataset,
    predictions: list[PredictionRecord],
    *,
    allow_partial: bool = False,
    seed: int = 0,
    n_bootstrap: int = 1000,
) -> dict:
    verified = validate_scoring_dataset(dataset, allow_partial=allow_partial)
    source = dataset
    dataset = complete_task_dataset(dataset)
    if not dataset.plans and not allow_partial:
        raise ValueError("no complete normalized-reward tasks")
    omitted_predictions = 0
    groups = dataset.groups()
    source_groups = source.groups()
    outcomes = {o.key: o for o in source.outcomes}
    seen = set()
    rows = []
    task_metrics = defaultdict(lambda: defaultdict(list))
    inputs_verified = True
    for prediction in predictions:
        identity = (
            prediction.selector_id,
            prediction.config,
            prediction.group_key,
            prediction.order_index,
            prediction.order_seed,
            prediction.prompt_variant,
            prediction.template_hash,
        )
        if identity in seen:
            raise ValueError("duplicate prediction identity")
        seen.add(identity)
        plans = source_groups.get(prediction.group_key)
        if plans is None:
            raise ValueError("prediction refers to unknown plan group")
        all_ids = {p.idea_index for p in plans}
        labels = {p.idea_index: outcomes.get(p.key) for p in plans}
        if any(o is None for o in labels.values()) and not allow_partial:
            raise ValueError("prediction group has missing outcomes")
        gt = {i: trial_result_to_score(o) for i, o in labels.items() if o is not None}
        gt = {i: score for i, score in gt.items() if score is not None}
        ranking = prediction.ranking
        if not set(ranking).issubset(all_ids):
            raise ValueError("prediction names an unknown idea")
        if not prediction.config.startswith("top1-") and set(ranking) not in [
            all_ids,
            set(gt),
        ]:
            raise ValueError(
                "full ranking must cover the group or all graded candidates"
            )
        if prediction.presentation_order and set(prediction.presentation_order) not in [
            all_ids,
            set(gt),
        ]:
            raise ValueError("presentation order must cover the candidate set")
        if prediction.input_hash:
            candidates = prediction.candidate_ids
            if set(candidates) not in [all_ids, set(gt)] or not candidates:
                raise ValueError(
                    "bound prediction candidate set does not match dataset"
                )
            if prediction.input_hash != prediction_input_hash(
                source, prediction.group_key, candidates
            ):
                raise ValueError(
                    "prediction input fingerprint does not match problem/plan content"
                )
        else:
            inputs_verified = False
            if not allow_partial:
                raise ValueError(
                    "prediction has no input binding; provisional analysis requires allow_partial"
                )
        if prediction.group_key not in groups:
            omitted_predictions += 1
            continue
        row = {
            "family": prediction.family,
            "task_id": prediction.task_id,
            "planner_id": prediction.planner_id,
            "selector_id": prediction.selector_id,
            "config": prediction.config,
            "order_index": prediction.order_index,
            "prompt_hash": prediction.prompt_hash,
            "template_hash": prediction.template_hash,
            "prompt_variant": prediction.prompt_variant,
            "order_seed": prediction.order_seed,
            "n_candidates": len(plans),
            "n_graded": len(gt),
            "n_missing": sum(o is None for o in labels.values()),
            "n_infra_excluded": sum(
                o is not None and trial_result_to_score(o) is None
                for o in labels.values()
            ),
            "hit_at_1": None,
            "picked_normalized_reward": None,
            "regret": None,
            "kendall_tau": None,
            "spearman_rho": None,
            "pairwise_agreement": None,
            "chance_hit_at_1": None,
            "random_baselines": random_selection_baselines(()),
            "unique_top": False,
            "outcome": "no_ground_truth",
        }
        if gt and ranking[0] in gt:
            best = max(gt.values())
            picked = gt[ranking[0]]
            n_best = sum(v == best for v in gt.values())
            full_ranking = not prediction.config.startswith("top1-")
            baselines = random_selection_baselines(
                gt.values(), full_ranking=full_ranking
            )
            row.update(
                outcome="ok",
                hit_at_1=int(picked == best),
                picked_normalized_reward=picked,
                regret=best - picked,
                chance_hit_at_1=baselines["hit_at_1"],
                random_baselines=baselines,
                unique_top=n_best == 1,
            )
            if full_ranking:
                metric = score_ranking(
                    [str(i) for i in ranking if i in gt],
                    {str(i): v for i, v in gt.items()},
                )
                row.update(
                    {
                        name: finite_or_none(getattr(metric, name))
                        for name in [
                            "kendall_tau",
                            "spearman_rho",
                            "pairwise_agreement",
                        ]
                    }
                )
        elif gt:
            row["outcome"] = "picked_excluded"
        rows.append(row)
        key = (
            prediction.family,
            prediction.planner_id,
            prediction.selector_id,
            prediction.config,
            prediction.prompt_variant,
            prediction.template_hash,
            prediction.order_seed,
        )
        task_metrics[key][prediction.task_id].append(row)
    if not rows:
        inputs_verified = False
        if not allow_partial:
            raise ValueError("no selections on complete normalized-reward tasks")
    aggregates = []
    for (
        family,
        planner,
        selector,
        config,
        prompt_variant,
        template_hash,
        order_seed,
    ), tasks in sorted(task_metrics.items()):

        def estimate(metric: str, *, baseline: bool = False) -> dict:
            means = []
            for task_id in sorted(tasks):
                replicas = sorted(tasks[task_id], key=lambda row: row["order_index"])
                values = [
                    (row["random_baselines"] if baseline else row)[metric]
                    for row in replicas
                    if row[metric] is not None
                ]
                if values:
                    means.append(float(np.mean(values)))
            return bootstrap_mean(means, seed=seed, n_bootstrap=n_bootstrap)

        metrics = {
            metric: estimate(metric)
            for metric in (*SELECTION_METRICS, "chance_hit_at_1")
        }
        baseline_estimates = {
            metric: estimate(metric, baseline=True) for metric in SELECTION_METRICS
        }
        aggregates.append(
            {
                "family": family,
                "planner_id": planner,
                "selector_id": selector,
                "config": config,
                "prompt_variant": prompt_variant,
                "template_hash": template_hash,
                "order_seed": order_seed,
                "n_tasks_total": len(tasks),
                "n_predictions": sum(len(rs) for rs in tasks.values()),
                "metrics": metrics,
                "random_baselines": baseline_estimates,
            }
        )
    return {
        "dataset_version": dataset.manifest.dataset_version,
        "score_axis": "normalized_reward",
        "population": {
            **_coverage(source, dataset),
            "n_predictions_outside_cohort": omitted_predictions,
        },
        "provisional": dataset.manifest.label_state != "final"
        or not verified
        or not inputs_verified,
        "prediction_inputs_verified": inputs_verified,
        "provenance_verified": verified,
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "weighting": "equal task weight within each family/planner/selector/config/prompt; average replicas inside task",
        "per_group": rows,
        "aggregates": aggregates,
    }
