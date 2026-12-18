# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Authored normalized-reward fixture; expected numbers are manual arithmetic.

No benchmark data, model output, or calls to scoring/reproduce() build the
reference. Hash helpers only seal the explicitly authored inputs/expectations.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
from pathlib import Path

from tastybench.data import (
    BenchmarkDataset,
    prediction_input_hash,
    save_dataset,
    write_jsonl,
)
from tastybench.reproduction import (
    METRIC_DEFINITION,
    REFERENCE_SCHEMA,
    predictions_hash,
    reference_hash,
    source_dataset_hash,
)
from tastybench.schemas import (
    EXECUTOR_STEP_COUNT_VERSION,
    SCHEMA_VERSION,
    DatasetManifest,
    OutcomeRecord,
    Plan,
    PlanRecord,
    PredictionRecord,
    ProblemRecord,
)


def fixture(*, seed: int = 0, n_bootstrap: int = 1000):
    """Four scored tasks, one excluded task, and two cached orders per group."""
    config = "pairwise-structured"
    candidate_ids = list(range(5))
    ranking = candidate_ids[::-1]
    included_tasks = ["task-a", "task-b"]
    excluded_task = "task-incomplete"
    families = [("synthetic-alpha", 1.0), ("synthetic-beta", 0.5)]
    problems, plans, outcomes = [], [], []
    for family, scale in families:
        alpha = family == "synthetic-alpha"
        for task in included_tasks + ([excluded_task] if alpha else []):
            problems.append(
                ProblemRecord(
                    family=family,
                    task_id=task,
                    instruction="Authored synthetic task; no execution or benchmark data.",
                    installed_packages="Synthetic fixture; no runtime packages needed.",
                )
            )
            for idea in candidate_ids:
                record = PlanRecord(
                    family=family,
                    task_id=task,
                    planner_id="fixture-planner",
                    idea_index=idea,
                    plan=Plan(
                        problem_statement="Synthetic comparison",
                        proposed_method=f"Authored method {idea}",
                        steps=["Synthetic step"],
                        expected_effect="Authored expected effect",
                    ),
                )
                plans.append(record)
                if idea > 0:
                    status, score, steps = "completed", scale * idea / 4, 1
                elif task == excluded_task:
                    status, score, steps = "launch-error", None, 0
                elif alpha:
                    status, score, steps = "audit-excluded", None, 0
                else:
                    status, score, steps = "aborted-timeout", None, 1
                outcomes.append(
                    OutcomeRecord(
                        family=family,
                        task_id=task,
                        planner_id=record.planner_id,
                        idea_index=idea,
                        plan_hash=record.plan_hash,
                        status=status,
                        normalized_reward=score,
                        raw_metric_value=score,
                        n_executor_steps=steps,
                        audit_outcome=(
                            "infeasible" if status == "audit-excluded" else None
                        ),
                        normalization_registry_hash=("1" if alpha else "2") * 64,
                        executor_step_count_version=EXECUTOR_STEP_COUNT_VERSION,
                        judge_policy_hash="fixture-policy",
                        taxonomy_hash="fixture-taxonomy",
                        defaults_hash="fixture-defaults",
                        execution_protocol="authored-synthetic-no-execution",
                    )
                )
    dataset = BenchmarkDataset(
        DatasetManifest(
            schema_version=SCHEMA_VERSION,
            dataset_version="authored-reproduction-fixture",
            label_state="final",
            files={},
        ),
        problems,
        plans,
        outcomes,
    )
    # Independently authored fixture population; do not call cohort/scoring helpers.
    selected = BenchmarkDataset(
        dataset.manifest,
        [row for row in problems if row.task_id in included_tasks],
        [row for row in plans if row.task_id in included_tasks],
        [row for row in outcomes if row.task_id in included_tasks],
    )
    predictions, arms, t1_rows, t1_aggregates, t2_rows, t2_aggregates = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for family, scale in families:
        identity = dict(
            family=family,
            planner_id="fixture-planner",
            selector_id="fixture-selector",
            config=config,
            prompt_variant="authored-fixture",
            template_hash="a" * 64,
            order_seed=0,
        )
        arms.append({**identity, "order_indices": [0, 1]})
        # [0, s/4, s/2, 3s/4, s] has variance s²/8. Distinct unit
        # trigrams have pairwise Euclidean distance sqrt(2).
        generation = {
            "max_of_n": scale,
            "mean_of_n": scale / 2,
            "stdev_of_n": scale / math.sqrt(8),
            "diversity_of_n": math.sqrt(2),
        }
        selection = {
            "hit_at_1": 1.0,
            "picked_normalized_reward": scale,
            "regret": 0.0,
            "kendall_tau": 1.0,
            "spearman_rho": 1.0,
            "pairwise_agreement": 1.0,
            "chance_hit_at_1": 1.0 / 5,
        }

        def estimates(values):
            # Both tasks have the same values, so every bootstrap draw has
            # this mean and these CI endpoints, independently of the RNG.
            return {
                key: {"mean": value, "n_tasks": 2, "ci95": [value, value]}
                for key, value in values.items()
            }

        t1_aggregates.append(
            {
                **identity,
                "n_tasks_total": 2,
                "n_predictions": 4,
                "metrics": estimates(selection),
            }
        )
        t2_aggregates.append(
            {
                "family": family,
                "planner_id": "fixture-planner",
                "n_tasks_total": 2,
                "n_ideas_total": 10,
                "n_missing": 0,
                "n_infra_excluded": 0,
                "metrics": estimates(generation),
            }
        )
        for task in included_tasks:
            t2_rows.append(
                {
                    "family": family,
                    "task_id": task,
                    "planner_id": "fixture-planner",
                    "n": 5,
                    "n_labelled": 5,
                    "n_graded": 5,
                    "n_missing": 0,
                    "n_infra_excluded": 0,
                    "candidate_ids": candidate_ids,
                    "graded_ids": candidate_ids,
                    "missing_ids": [],
                    "infra_excluded_ids": [],
                    "score_evidence": {"graded": 4, "failure_floor": 1},
                    **generation,
                }
            )
            for order_index, order in enumerate([candidate_ids, ranking]):
                predictions.append(
                    PredictionRecord(
                        **identity,
                        task_id=task,
                        ranking=ranking,
                        order_index=order_index,
                        prompt_hash=("b" if order_index == 0 else "c") * 64,
                        candidate_ids=candidate_ids,
                        presentation_order=order,
                        input_hash=prediction_input_hash(
                            dataset, (family, task, "fixture-planner"), candidate_ids
                        ),
                    )
                )
                t1_rows.append(
                    {
                        **identity,
                        "task_id": task,
                        "order_index": order_index,
                        "n_candidates": 5,
                        "n_graded": 5,
                        "n_missing": 0,
                        "n_infra_excluded": 0,
                        "candidate_ids": candidate_ids,
                        "ranking": ranking,
                        "presentation_order": order,
                        **selection,
                        "hit_at_1": 1,
                        "unique_top": True,
                        "outcome": "ok",
                    }
                )
    reference = {
        "schema_version": REFERENCE_SCHEMA,
        "metric_definition": METRIC_DEFINITION,
        "bundle_schema_version": SCHEMA_VERSION,
        "score_axis": "normalized_reward",
        "source_dataset_hash": source_dataset_hash(dataset),
        "predictions_hash": predictions_hash(predictions),
        "scored_dataset_hash": source_dataset_hash(selected),
        "scored_tasks": [
            {"family": family, "task_id": task}
            for family, _ in families
            for task in included_tasks
        ],
        "seed": seed,
        "n_bootstrap": n_bootstrap,
        "absolute_tolerance": 1e-12,
        "origin": "independent-manual",
        "expected": {
            "t1": {"arms": arms, "per_group": t1_rows, "aggregates": t1_aggregates},
            "t2": {"per_task": t2_rows, "aggregates": t2_aggregates},
        },
    }
    reference["reference_hash"] = reference_hash(reference)
    return dataset, predictions, reference


def write_fixture(output_dir: Path | str):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    dataset, predictions, reference = fixture()
    save_dataset(dataset, root / "dataset")
    write_jsonl(root / "predictions.jsonl", predictions)
    with (root / "reference.json").open("x", encoding="utf-8") as stream:
        stream.write(
            json.dumps(reference, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    return {
        "dataset": root / "dataset",
        "predictions": root / "predictions.jsonl",
        "reference": root / "reference.json",
        "reference_hash": reference["reference_hash"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Explicit NEW fixture directory")
    args = parser.parse_args(argv)
    paths = write_fixture(args.output_dir)
    print(f"Synthetic fixture written to {args.output_dir}")
    print(f"Reference seal: {paths['reference_hash']}")
    print(
        shlex.join(
            [
                "python",
                "-m",
                "tastybench.reproduction",
                "--dataset",
                str(paths["dataset"]),
                "--predictions",
                str(paths["predictions"]),
                "--reference",
                str(paths["reference"]),
                "--reference-sha256",
                paths["reference_hash"],
                "--output",
                str(args.output_dir / "report.json"),
            ]
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
