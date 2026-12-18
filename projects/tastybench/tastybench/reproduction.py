# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Offline, input-bound reproduction against independently supplied references.

A reference seal detects edits, not authorship. Pin reference_hash externally
for an independent trust anchor. This module never generates its own expected
scores, downloads data, imports providers, or constructs models/endpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tastybench.data import BenchmarkDataset, load_dataset, prediction_input_hash
from tastybench.evaluation import (
    complete_task_dataset,
    score_generation,
    score_predictions,
    validate_scoring_dataset,
)
from tastybench.schemas import (
    SCHEMA_VERSION,
    DatasetManifest,
    OutcomeRecord,
    PlanRecord,
    PredictionRecord,
    ProblemRecord,
    SelectorConfig,
)
from tastybench.scoring.task2_generation import normalized_outcome

METRIC_DEFINITION = "tastybench-frozen-metrics"
REFERENCE_SCHEMA = "tastybench-reproduction-reference"
_SCORE_AXIS = "normalized_reward"
_SHA256 = r"^[0-9a-f]{64}$"
_T1_ID = (
    "family",
    "planner_id",
    "selector_id",
    "config",
    "prompt_variant",
    "template_hash",
    "order_seed",
)


class ReferenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Estimate(ReferenceModel):
    mean: float | None
    n_tasks: int = Field(ge=0)
    ci95: list[float] | None

    @model_validator(mode="after")
    def validate_interval(self):
        if self.mean is None:
            if self.n_tasks != 0 or self.ci95 is not None:
                raise ValueError("undefined mean requires n_tasks=0 and ci95=null")
        elif self.n_tasks == 0 or self.ci95 is None:
            raise ValueError(
                "defined mean requires positive n_tasks and a declared CI95"
            )
        if self.ci95 is not None and (
            len(self.ci95) != 2 or self.ci95[0] > self.ci95[1]
        ):
            raise ValueError("ci95 requires ordered lower/upper bounds")
        return self


class T1Estimates(ReferenceModel):
    hit_at_1: Estimate
    picked_normalized_reward: Estimate
    regret: Estimate
    kendall_tau: Estimate
    spearman_rho: Estimate
    pairwise_agreement: Estimate
    chance_hit_at_1: Estimate


class T2Estimates(ReferenceModel):
    max_of_n: Estimate
    mean_of_n: Estimate
    stdev_of_n: Estimate
    diversity_of_n: Estimate


class ArmIdentity(ReferenceModel):
    family: str
    planner_id: str
    selector_id: str
    config: SelectorConfig
    prompt_variant: str
    template_hash: str
    order_seed: int


class T1Arm(ArmIdentity):
    order_indices: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_orders(self):
        if any(i < 0 for i in self.order_indices) or self.order_indices != sorted(
            set(self.order_indices)
        ):
            raise ValueError(
                "order_indices must be sorted distinct nonnegative integers"
            )
        return self


class T1Row(ArmIdentity):
    task_id: str
    order_index: int = Field(ge=0)
    n_candidates: int = Field(ge=1)
    n_graded: int = Field(ge=0)
    n_missing: int = Field(ge=0)
    n_infra_excluded: int = Field(ge=0)
    candidate_ids: list[int]
    ranking: list[int]
    presentation_order: list[int]
    hit_at_1: int | None
    picked_normalized_reward: float | None
    regret: float | None
    kendall_tau: float | None
    spearman_rho: float | None
    pairwise_agreement: float | None
    chance_hit_at_1: float | None
    unique_top: bool
    outcome: str


class T1Aggregate(ArmIdentity):
    n_tasks_total: int = Field(ge=1)
    n_predictions: int = Field(ge=1)
    metrics: T1Estimates


class T1Projection(ReferenceModel):
    arms: list[T1Arm] = Field(min_length=1)
    per_group: list[T1Row] = Field(min_length=1)
    aggregates: list[T1Aggregate] = Field(min_length=1)


class T2Row(ReferenceModel):
    family: str
    task_id: str
    planner_id: str
    n: int = Field(ge=1)
    n_labelled: int = Field(ge=0)
    n_graded: int = Field(ge=0)
    n_missing: int = Field(ge=0)
    n_infra_excluded: int = Field(ge=0)
    candidate_ids: list[int]
    graded_ids: list[int]
    infra_excluded_ids: list[int]
    missing_ids: list[int]
    max_of_n: float | None
    mean_of_n: float | None
    stdev_of_n: float | None
    diversity_of_n: float | None
    score_evidence: dict[
        Literal["graded", "failure_floor", "submission_floor"],
        Annotated[int, Field(gt=0)],
    ]

    @model_validator(mode="after")
    def validate_evidence(self):
        if sum(self.score_evidence.values()) != self.n_graded:
            raise ValueError(
                "score_evidence counts must match the scored candidate count"
            )
        return self


class T2Aggregate(ReferenceModel):
    family: str
    planner_id: str
    n_tasks_total: int = Field(ge=1)
    n_ideas_total: int = Field(ge=1)
    n_missing: int = Field(ge=0)
    n_infra_excluded: int = Field(ge=0)
    metrics: T2Estimates


class T2Projection(ReferenceModel):
    per_task: list[T2Row] = Field(min_length=1)
    aggregates: list[T2Aggregate] = Field(min_length=1)


class Expected(ReferenceModel):
    t1: T1Projection | None = None
    t2: T2Projection | None = None

    @model_validator(mode="after")
    def nonempty_scope(self):
        if self.t1 is None and self.t2 is None:
            raise ValueError("reference must declare an expected comparison scope")
        return self


class ScoredTask(ReferenceModel):
    family: str = Field(min_length=1)
    task_id: str = Field(min_length=1)


class ReproductionReference(ReferenceModel):
    schema_version: Literal["tastybench-reproduction-reference"]
    metric_definition: Literal["tastybench-frozen-metrics"]
    bundle_schema_version: Literal["tastybench-dataset"]
    score_axis: Literal["normalized_reward"]
    source_dataset_hash: str = Field(pattern=_SHA256)
    predictions_hash: str | None = Field(pattern=_SHA256)
    scored_dataset_hash: str = Field(pattern=_SHA256)
    scored_tasks: list[ScoredTask] = Field(min_length=1)
    seed: int
    n_bootstrap: int = Field(ge=1)
    absolute_tolerance: float = Field(ge=0, le=1e-9)
    origin: Literal["independent-manual", "independent-frozen"]
    expected: Expected
    reference_hash: str = Field(pattern=_SHA256)

    @model_validator(mode="after")
    def validate_scope(self):
        keys = [(task.family, task.task_id) for task in self.scored_tasks]
        if keys != sorted(set(keys)):
            raise ValueError("scored_tasks must be sorted and distinct")
        if self.expected.t1 is not None and self.predictions_hash is None:
            raise ValueError("T1 reference requires a predictions_hash")
        return self


def _canonical(value) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _hash(value) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def source_dataset_hash(dataset: BenchmarkDataset) -> str:
    """Bind ordered record contents/version; file serialization is checked by load_dataset."""
    return _hash(
        {
            "schema_version": dataset.manifest.schema_version,
            "dataset_version": dataset.manifest.dataset_version,
            "label_state": dataset.manifest.label_state,
            "problems": [row.model_dump(mode="json") for row in dataset.problems],
            "plans": [row.model_dump(mode="json") for row in dataset.plans],
            # Keep existing seals stable when the new optional evidence is absent.
            "outcomes": [
                row.model_dump(
                    mode="json",
                    exclude=(
                        {"submission_failure"}
                        if row.submission_failure is None
                        else None
                    ),
                )
                for row in dataset.outcomes
            ],
        }
    )


def predictions_hash(predictions: list[PredictionRecord] | None) -> str | None:
    if predictions is None:
        return None
    return _hash(sorted(_canonical(row.model_dump(mode="json")) for row in predictions))


def reference_hash(reference: dict) -> str:
    """Seal supplied reference content, excluding its seal; does not compute expectations."""
    return _hash(
        {key: value for key, value in reference.items() if key != "reference_hash"}
    )


def _arm(row) -> tuple:
    return tuple(row[key] for key in _T1_ID)


def _prediction_id(row) -> tuple:
    return _arm(row) + (row["task_id"], row["order_index"])


def _sorted(rows, key):
    return sorted(rows, key=key)


def _t2_projection(actual, scored_groups):
    rows = []
    seen = set()
    for row in actual["per_task"]:
        key = (row["family"], row["task_id"], row["planner_id"])
        if key not in scored_groups or key in seen:
            raise ValueError(
                "generation scoring returned an unexpected complete-task group"
            )
        seen.add(key)
        ids = [plan.idea_index for plan in scored_groups[key]]
        if (
            row["n"] != len(ids)
            or row["n_graded"] != len(ids)
            or row["n_labelled"] != len(ids)
            or row["n_missing"] != 0
            or row["n_infra_excluded"] != 0
        ):
            raise ValueError(
                "generation scoring did not score every complete-task idea"
            )
        fields = {name: row[name] for name in T2Row.model_fields if name in row}
        fields.update(
            candidate_ids=ids, graded_ids=ids, infra_excluded_ids=[], missing_ids=[]
        )
        rows.append(fields)
    if seen != set(scored_groups):
        raise ValueError("generation scoring omitted complete-task groups")
    return {
        "per_task": _sorted(
            rows, lambda row: (row["family"], row["planner_id"], row["task_id"])
        ),
        "aggregates": _sorted(
            actual["aggregates"], lambda row: (row["family"], row["planner_id"])
        ),
    }


def _t1_projection(actual, predictions):
    by_identity = {_prediction_id(row.model_dump()): row for row in predictions}
    rows, orders = [], {}
    for row in actual["per_group"]:
        prediction = by_identity[_prediction_id(row)]
        fields = {name: row[name] for name in T1Row.model_fields if name in row}
        fields.update(
            candidate_ids=prediction.candidate_ids,
            ranking=prediction.ranking,
            presentation_order=prediction.presentation_order,
        )
        rows.append(fields)
        orders.setdefault(_arm(row), set()).add(row["order_index"])
    return {
        "arms": [
            {**dict(zip(_T1_ID, key)), "order_indices": sorted(indices)}
            for key, indices in sorted(orders.items())
        ],
        "per_group": _sorted(rows, _prediction_id),
        # The sealed reference covers the existing metric projection; additional
        # diagnostic baseline estimates remain available on the full report.
        "aggregates": _sorted(
            [
                {name: row[name] for name in T1Aggregate.model_fields}
                for row in actual["aggregates"]
            ],
            _arm,
        ),
    }


def _t1_coverage(projection, scored_groups, arms=None):
    arms = projection["arms"] if arms is None else arms
    required = set()
    covered_groups = set()
    for arm in arms:
        for key in scored_groups:
            if key[0] == arm["family"] and key[2] == arm["planner_id"]:
                covered_groups.add(key)
                required.update(
                    _arm(arm) + (key[1], index) for index in arm["order_indices"]
                )
    actual = {_prediction_id(row) for row in projection["per_group"]}
    uncovered = sorted(scored_groups.keys() - covered_groups)
    return {
        "complete": not (required - actual or actual - required or uncovered),
        "missing_predictions": [list(key) for key in sorted(required - actual)],
        "unexpected_predictions": [list(key) for key in sorted(actual - required)],
        "uncovered_groups": [list(key) for key in uncovered],
        "n_required": len(required),
        "n_observed": len(actual),
    }


def _compare(actual, expected, tolerance, path=""):
    differences = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [{"path": path, "reason": "shape mismatch"}]
        for key, value in expected.items():
            if key not in actual:
                differences.append(
                    {"path": path + "/" + key, "reason": "missing field"}
                )
            else:
                differences.extend(
                    _compare(actual[key], value, tolerance, path + "/" + key)
                )
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [{"path": path, "reason": "population/list length mismatch"}]
        for index, (left, right) in enumerate(zip(actual, expected)):
            differences.extend(_compare(left, right, tolerance, path + f"/{index}"))
    elif type(expected) is float:
        if type(actual) not in (float, int):
            differences.append({"path": path, "expected": expected, "actual": actual})
        elif type(actual) is float and not math.isfinite(actual):
            differences.append({"path": path, "reason": "non-finite actual metric"})
        elif abs(actual - expected) > tolerance:
            differences.append({"path": path, "expected": expected, "actual": actual})
    elif type(actual) is not type(expected) or actual != expected:
        differences.append({"path": path, "expected": expected, "actual": actual})
    return differences


def _validated_reference(value: dict) -> dict:
    try:
        validated = ReproductionReference.model_validate(value)
    except ValueError:
        raise ValueError("invalid reproduction reference schema") from None
    if reference_hash(value) != validated.reference_hash:
        raise ValueError("reproduction reference seal mismatch")
    return validated.model_dump(exclude_unset=True)


def _scored_tasks(dataset: BenchmarkDataset) -> list[dict[str, str]]:
    return [
        {"family": family, "task_id": task_id}
        for family, task_id in sorted({plan.key[:2] for plan in dataset.plans})
    ]


def _scored_population(source: BenchmarkDataset, scored: BenchmarkDataset) -> dict:
    tasks = _scored_tasks(scored)
    selected = {(row["family"], row["task_id"]) for row in tasks}
    excluded = [
        {"family": family, "task_id": task_id}
        for family, task_id in sorted(
            {problem.key for problem in source.problems} - selected
        )
    ]
    return {
        "scope": "complete_tasks",
        "scored_tasks": tasks,
        "excluded_tasks": excluded,
        "n_source_tasks": len(source.problems),
        "n_scored_tasks": len(tasks),
        "n_excluded_tasks": len(excluded),
        "n_source_groups": len(source.groups()),
        "n_scored_groups": len(scored.groups()),
        "n_source_plans": len(source.plans),
        "n_scored_plans": len(scored.plans),
    }


def reproduce(
    dataset: BenchmarkDataset,
    *,
    predictions: list[PredictionRecord] | None = None,
    reference: dict | None = None,
    allow_partial: bool = False,
    seed: int = 0,
    n_bootstrap: int = 1000,
    absolute_tolerance: float | None = None,
) -> dict:
    """Compare sealed headline projections/populations; partial scope cannot PASS."""
    if type(seed) is not int or type(n_bootstrap) is not int or n_bootstrap < 1:
        raise ValueError("seed must be an integer and n_bootstrap a positive integer")
    if absolute_tolerance is not None and (
        type(absolute_tolerance) not in (int, float)
        or not math.isfinite(absolute_tolerance)
        or absolute_tolerance < 0
    ):
        raise ValueError("absolute_tolerance must be finite and nonnegative")
    dataset.__post_init__()
    if dataset.manifest.schema_version != SCHEMA_VERSION:
        raise ValueError("unsupported reproduction dataset schema")
    for row in dataset.outcomes:
        for value in (row.raw_metric_value, row.normalized_reward):
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value)
            ):
                raise ValueError("outcome numbers must be finite, not bool/string")
        if row.n_executor_steps is not None and type(row.n_executor_steps) is not int:
            raise ValueError("n_executor_steps must be an integer, not bool")
    for row in dataset.plans + dataset.outcomes:
        if type(row.idea_index) is not int:
            raise ValueError("idea_index must be an integer, not bool")
    for row in predictions or []:
        if type(row.order_index) is not int or type(row.order_seed) is not int:
            raise ValueError("prediction order fields must be integers, not bool")
        if any(
            type(index) is not int
            for field in (row.ranking, row.candidate_ids, row.presentation_order)
            for index in field
        ):
            raise ValueError("prediction indices must be integers, not bool")
    source_dataset_hash(
        dataset
    )  # Reject non-finite values before JSON serializers can turn them into null.
    dataset = BenchmarkDataset(
        DatasetManifest.model_validate_json(dataset.manifest.model_dump_json()),
        [
            ProblemRecord.model_validate_json(row.model_dump_json())
            for row in dataset.problems
        ],
        [
            PlanRecord.model_validate_json(row.model_dump_json())
            for row in dataset.plans
        ],
        [
            OutcomeRecord.model_validate_json(row.model_dump_json())
            for row in dataset.outcomes
        ],
    )
    predictions = (
        None
        if predictions is None
        else [
            PredictionRecord.model_validate_json(row.model_dump_json())
            for row in predictions
        ]
    )
    # Validate all source evidence, including tasks that cannot enter the cohort.
    missing_normalized = [
        list(row.key)
        for row in dataset.outcomes
        if normalized_outcome(row)[1] == "missing_normalization"
    ]
    scored = complete_task_dataset(dataset)
    validate_scoring_dataset(
        dataset,
        allow_partial=allow_partial or bool(missing_normalized) or not scored.plans,
    )
    scored_population = _scored_population(dataset, scored)
    source_groups = dataset.groups()
    scored_groups = scored.groups()
    seen_predictions = set()
    for prediction in predictions or []:
        identity = _prediction_id(prediction.model_dump())
        if identity in seen_predictions:
            raise ValueError("duplicate prediction identity")
        seen_predictions.add(identity)
        plans = source_groups.get(prediction.group_key)
        if plans is None:
            raise ValueError("prediction refers to unknown group")
        ids = [plan.idea_index for plan in plans]
        if (
            scored_groups
            and not missing_normalized
            and prediction.group_key not in scored_groups
        ):
            raise ValueError("prediction is outside the scored complete-task cohort")
        if (prediction.presentation_order or not allow_partial) and set(
            prediction.presentation_order
        ) != set(ids):
            raise ValueError(
                "prediction presentation order does not cover the scored candidate set"
            )
        if prediction.input_hash:
            if prediction.candidate_ids != ids:
                raise ValueError(
                    "bound prediction candidate set must contain sorted complete-task idea IDs"
                )
            if prediction.input_hash != prediction_input_hash(
                dataset, prediction.group_key, prediction.candidate_ids
            ):
                raise ValueError(
                    "prediction input fingerprint does not match problem/plan content"
                )
        elif not allow_partial:
            raise ValueError(
                "prediction has no input binding; provisional analysis requires allow_partial"
            )
    bindings = {
        "source_dataset_hash": source_dataset_hash(dataset),
        "predictions_hash": predictions_hash(predictions),
        "metric_definition": METRIC_DEFINITION,
        "bundle_schema_version": dataset.manifest.schema_version,
        "score_axis": _SCORE_AXIS,
        "scored_dataset_hash": source_dataset_hash(scored),
        "scored_tasks": scored_population["scored_tasks"],
        "seed": seed,
        "n_bootstrap": n_bootstrap,
    }
    ref = None if reference is None else _validated_reference(reference)
    if ref is not None:
        if (
            absolute_tolerance is not None
            and absolute_tolerance != ref["absolute_tolerance"]
        ):
            raise ValueError("absolute_tolerance does not match the sealed reference")
        absolute_tolerance = ref["absolute_tolerance"]
    elif absolute_tolerance is None:
        absolute_tolerance = 1e-12
    binding_differences = (
        []
        if ref is None
        else [key for key, value in bindings.items() if ref.get(key) != value]
    )
    report = {
        "schema_version": "tastybench-reproduction-report",
        **bindings,
        "absolute_tolerance": absolute_tolerance,
        "reference_hash": None if ref is None else ref["reference_hash"],
        "reference_origin": None if ref is None else ref["origin"],
        "reference_trust": (
            "not supplied"
            if ref is None
            else "self-sealed; pin externally for authenticity"
        ),
        "binding_differences": binding_differences,
        "population": scored_population,
        "not_reproduced": [
            "paired-planner comparison metrics: outside the headline reference schema"
        ],
        "t1": {
            "status": "blocked",
            "reasons": ["cached T1 predictions are absent"],
            "actual": None,
            "projection": None,
        },
        "t2": {"status": "blocked", "reasons": [], "actual": None, "projection": None},
    }
    if missing_normalized:
        if not allow_partial:
            raise ValueError(
                "completed outcomes lack normalized_reward; a registry gap cannot be certified"
            )
        report["missing_normalized_labels"] = missing_normalized
        for task in ("t1", "t2"):
            report[task]["reasons"] = [
                "completed outcomes lack normalized labels; numeric scoring blocked"
            ]
        report["verdict"] = "fail" if binding_differences else "blocked"
        report["provisional"] = True
        return report
    if not scored_groups:
        for task in ("t1", "t2"):
            report[task]["reasons"] = [
                "no complete tasks in the normalized-reward cohort"
            ]
        report["verdict"] = "fail" if binding_differences else "blocked"
        report["provisional"] = True
        return report
    generation = score_generation(
        dataset, allow_partial=allow_partial, seed=seed, n_bootstrap=n_bootstrap
    )
    report["t2"].update(
        actual=generation,
        projection=_t2_projection(generation, scored_groups),
    )
    if predictions:
        selection = score_predictions(
            dataset,
            predictions,
            allow_partial=allow_partial,
            seed=seed,
            n_bootstrap=n_bootstrap,
        )
        report["t1"].update(
            actual=selection,
            projection=_t1_projection(selection, predictions),
            reasons=[],
        )
    report["provisional"] = (
        allow_partial
        or generation["provisional"]
        or bool(report["t1"]["actual"] and report["t1"]["actual"]["provisional"])
    )
    for task in ("t1", "t2"):
        result = report[task]
        if result["actual"] is None:
            continue
        actual_provisional = result["actual"]["provisional"]
        expected = None if ref is None else ref["expected"].get(task)
        if binding_differences:
            result.update(
                status="fail", reasons=["reference input/settings binding mismatch"]
            )
            continue
        if task == "t1":
            coverage = _t1_coverage(
                result["projection"],
                scored_groups,
                None if expected is None else expected["arms"],
            )
            result["coverage"] = coverage
            if not coverage["complete"]:
                result.update(
                    status="blocked",
                    reasons=[
                        "cached T1 prediction population/order coverage is incomplete"
                    ],
                )
                continue
        if expected is None:
            result.update(
                status="unverified", reasons=["no independent expected scope supplied"]
            )
            continue
        if task == "t1" and not _t1_coverage(expected, scored_groups)["complete"]:
            result.update(
                status="fail",
                reasons=["reference itself omits expected T1 population/orders"],
            )
            continue
        numeric = any(
            metric["mean"] is not None
            for aggregate in expected["aggregates"]
            for metric in aggregate["metrics"].values()
        )
        if not numeric:
            result.update(
                status="blocked",
                reasons=["expected scope contains no scoreable numeric metrics"],
            )
            continue
        differences = _compare(result["projection"], expected, absolute_tolerance)
        result.update(
            status=(
                "fail"
                if differences
                else ("unverified" if actual_provisional or allow_partial else "pass")
            ),
            comparison_status="mismatch" if differences else "match",
            reasons=(
                [
                    "arithmetic comparison is provisional; labels/provenance/input binding are unverified"
                ]
                if actual_provisional
                else (
                    [
                        "diagnostic allow_partial mode does not certify a frozen reference"
                    ]
                    if allow_partial
                    else []
                )
            ),
            differences=differences,
        )
    statuses = [report[task]["status"] for task in ("t1", "t2")]
    report["verdict"] = (
        "fail"
        if binding_differences or "fail" in statuses
        else (
            "pass"
            if statuses == ["pass", "pass"]
            else ("blocked" if "blocked" in statuses else "unverified")
        )
    )
    return report


def _strict_json(text: str):
    def constant(value):
        raise ValueError("non-finite JSON constant")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    return json.loads(text, parse_constant=constant, object_pairs_hook=unique)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--reference-sha256",
        help="Externally pinned reference_hash (not JSON file whitespace hash)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--absolute-tolerance",
        type=float,
        default=None,
        help="Must match sealed reference tolerance when a reference is supplied",
    )
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error("output must be a new file")
    if args.output.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("output must be outside the frozen dataset directory")
    if args.reference_sha256 and args.reference is None:
        parser.error("--reference-sha256 requires --reference")
    try:
        reference = (
            None
            if args.reference is None
            else _strict_json(args.reference.read_text(encoding="utf-8"))
        )
        if args.reference_sha256 and reference_hash(reference) != args.reference_sha256:
            raise ValueError("externally pinned reference hash mismatch")
        predictions = (
            None
            if args.predictions is None
            else [
                PredictionRecord.model_validate(_strict_json(line))
                for line in args.predictions.read_text(encoding="utf-8").split("\n")
                if line.strip()
            ]
        )
        report = reproduce(
            load_dataset(args.dataset),
            predictions=predictions,
            reference=reference,
            allow_partial=args.allow_partial,
            seed=args.seed,
            n_bootstrap=args.bootstrap,
            absolute_tolerance=args.absolute_tolerance,
        )
        if args.reference_sha256:
            report["reference_trust"] = "externally pinned reference_hash verified"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(
                json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
            )
    except (OSError, ValueError, TypeError) as error:
        print(f"reproduction error: {error}", file=sys.stderr)
        return 2
    print(
        f"reproduction {report['verdict']}: T1={report['t1']['status']} T2={report['t2']['status']}"
    )
    return {"pass": 0, "fail": 1, "blocked": 2, "unverified": 2}[report["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
