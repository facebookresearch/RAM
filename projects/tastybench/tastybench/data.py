# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Validated, hash-checked public dataset bundles. Network access is opt-in."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from tastybench.schemas import DatasetManifest, OutcomeRecord, PlanRecord, ProblemRecord

T = TypeVar("T", bound=BaseModel)
_ALLOWED_FILES = {"problems.jsonl", "plans.jsonl", "outcomes.jsonl"}


def read_jsonl(path: Path, model: type[T]) -> list[T]:
    records = []
    for line_no, line in enumerate(
        Path(path).read_text(encoding="utf-8").split("\n"), 1
    ):
        if not line.strip():
            continue
        try:
            records.append(model.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"{Path(path).name}:{line_no}: invalid record") from exc
    return records


def write_jsonl(path: Path, records: list[BaseModel]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(record.model_dump_json() + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class BenchmarkDataset:
    manifest: DatasetManifest
    problems: list[ProblemRecord]
    plans: list[PlanRecord]
    outcomes: list[OutcomeRecord]

    def __post_init__(self) -> None:
        problem_map = {p.key: p for p in self.problems}
        plan_map = {p.key: p for p in self.plans}
        outcome_map = {o.key: o for o in self.outcomes}
        for name, rows, mapping in [
            ("problems", self.problems, problem_map),
            ("plans", self.plans, plan_map),
            ("outcomes", self.outcomes, outcome_map),
        ]:
            if len(rows) != len(mapping):
                raise ValueError(f"duplicate identity in {name}")
        for plan in self.plans:
            if plan.plan_hash != plan.plan.hash():
                raise ValueError(f"plan content changed after hashing: {plan.key}")
            if (plan.family, plan.task_id) not in problem_map:
                raise ValueError(f"plan refers to unknown problem: {plan.key}")
        for outcome in self.outcomes:
            plan = plan_map.get(outcome.key)
            if plan is None or plan.plan_hash != outcome.plan_hash:
                raise ValueError(f"outcome has no matching plan/hash: {outcome.key}")
        if self.manifest.label_state == "final" and len(plan_map) != len(outcome_map):
            raise ValueError("final dataset must contain an outcome for every plan")

    def groups(self) -> dict[tuple[str, str, str], list[PlanRecord]]:
        groups: dict[tuple[str, str, str], list[PlanRecord]] = {}
        for plan in self.plans:
            groups.setdefault(plan.group_key, []).append(plan)
        return {
            key: sorted(plans, key=lambda p: p.idea_index)
            for key, plans in sorted(groups.items())
        }


def load_dataset(root: Path) -> BenchmarkDataset:
    root = Path(root).resolve()
    manifest_path = (root / "dataset.json").resolve()
    if not manifest_path.is_relative_to(root):
        raise ValueError("dataset manifest escapes bundle root")
    manifest = DatasetManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    if not {"problems.jsonl", "plans.jsonl"}.issubset(manifest.files):
        raise ValueError("dataset manifest must declare problems.jsonl and plans.jsonl")
    for name, expected in manifest.files.items():
        if name not in _ALLOWED_FILES:
            raise ValueError(f"unsupported dataset file: {name}")
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("dataset file escapes bundle root")
        if sha256(path) != expected:
            raise ValueError(f"checksum mismatch: {name}")
    return BenchmarkDataset(
        manifest=manifest,
        problems=read_jsonl(root / "problems.jsonl", ProblemRecord),
        plans=read_jsonl(root / "plans.jsonl", PlanRecord),
        outcomes=(
            read_jsonl(root / "outcomes.jsonl", OutcomeRecord)
            if "outcomes.jsonl" in manifest.files
            else []
        ),
    )


def save_dataset(dataset: BenchmarkDataset, root: Path) -> None:
    """Write a new bundle only; never overwrite a source or existing dataset."""
    dataset.__post_init__()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    records = {
        "problems.jsonl": dataset.problems,
        "plans.jsonl": dataset.plans,
    }
    if dataset.outcomes or dataset.manifest.label_state == "final":
        records["outcomes.jsonl"] = dataset.outcomes
    for name, rows in records.items():
        write_jsonl(root / name, rows)
    manifest = dataset.manifest.model_copy(
        update={"files": {name: sha256(root / name) for name in records}}
    )
    with (root / "dataset.json").open("x", encoding="utf-8") as stream:
        stream.write(manifest.model_dump_json(indent=2) + "\n")


def download_dataset(
    *,
    repo_id: str,
    revision: str,
    local_dir: Path,
    token: str | bool | None = None,
) -> BenchmarkDataset:
    """Download a strict scoring bundle using the user's HF credentials."""
    if repo_id.casefold() == "facebook/tastybench":
        raise ValueError(
            "facebook/TastyBench is a scored release, not a strict scoring bundle; "
            "use `hf download facebook/TastyBench --repo-type dataset` "
            "and `python -m scripts.replay_scored_release`"
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Install tastybench[hf] to download Hugging Face data"
        ) from exc
    local_dir = Path(local_dir)
    if local_dir.exists():
        raise FileExistsError("download destination must be a new directory")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        local_dir=str(local_dir),
        token=token,
        allow_patterns=["dataset.json", *_ALLOWED_FILES],
    )
    return load_dataset(local_dir)


def prediction_input_hash(
    dataset: BenchmarkDataset,
    group_key: tuple[str, str, str],
    candidate_ids: list[int] | None = None,
) -> str:
    """Bind model inputs, not outcomes: pending-to-final label updates remain valid."""
    problem = next((p for p in dataset.problems if p.key == group_key[:2]), None)
    plans = dataset.groups().get(group_key)
    if problem is None or plans is None:
        raise ValueError("prediction refers to an unknown group")
    by_index = {p.idea_index: p for p in plans}
    candidates = sorted(by_index) if candidate_ids is None else sorted(candidate_ids)
    if len(set(candidates)) != len(candidates) or not set(candidates).issubset(
        by_index
    ):
        raise ValueError("prediction has invalid candidate identities")
    payload = {
        "group": list(group_key),
        "instruction": problem.instruction,
        "installed_packages": problem.installed_packages,
        "plans": [
            {"idea_index": i, "plan_hash": by_index[i].plan.hash()} for i in candidates
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def import_outcomes(
    dataset: BenchmarkDataset, records: list[OutcomeRecord]
) -> BenchmarkDataset:
    """External outcomes are pending, never automatically canonical or final."""
    manifest = dataset.manifest.model_copy(
        update={"label_state": "pending", "files": {}}
    )
    return BenchmarkDataset(manifest, dataset.problems, dataset.plans, records)
