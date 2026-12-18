# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import pytest

from tastybench.data import BenchmarkDataset, save_dataset
from tastybench.schemas import (
    EXECUTOR_STEP_COUNT_VERSION,
    DatasetManifest,
    OutcomeRecord,
    Plan,
    PlanRecord,
    ProblemRecord,
)


@pytest.fixture
def dataset():
    problem = ProblemRecord(
        family="synthetic",
        task_id="toy",
        instruction="Choose the best synthetic method.",
    )
    plans = [
        PlanRecord(
            family="synthetic",
            task_id="toy",
            planner_id="toy-planner",
            idea_index=i,
            plan=Plan(
                problem_statement="A synthetic task",
                proposed_method=f"method {i}",
                steps=["Solve the synthetic task"],
                expected_effect="Synthetic demonstration",
            ),
        )
        for i in range(5)
    ]
    outcomes = [
        OutcomeRecord(
            **{
                k: getattr(p, k)
                for k in ["family", "task_id", "planner_id", "idea_index", "plan_hash"]
            },
            status="completed",
            normalized_reward=reward,
            normalization_registry_hash="a" * 64,
            n_executor_steps=1,
            executor_step_count_version=EXECUTOR_STEP_COUNT_VERSION,
            judge_policy_hash="synthetic-policy",
            taxonomy_hash="synthetic-taxonomy",
            defaults_hash="synthetic-defaults",
            execution_protocol="synthetic-fixture",
        )
        for p, reward in zip(plans, [0.1, 0.3, 0.9, 0.4, 0.8])
    ]
    return BenchmarkDataset(
        DatasetManifest(dataset_version="synthetic-1", label_state="final", files={}),
        [problem],
        plans,
        outcomes,
    )


@pytest.fixture
def bundle(dataset, tmp_path):
    root = tmp_path / "dataset"
    save_dataset(dataset, root)
    return root
