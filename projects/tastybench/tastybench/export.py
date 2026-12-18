# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit-scope, read-only collection export. No publishing or model calls."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import Field

from tastybench.data import BenchmarkDataset, save_dataset
from tastybench.schemas import (
    DatasetManifest,
    OutcomeRecord,
    Plan,
    PlanRecord,
    ProblemRecord,
    PublicRecord,
)
from tastybench.scoring.normalization import (
    GRADING_FAILURE_SENTINEL,
    submission_failure_kind,
)
from tastybench.scoring.task2_generation import normalized_outcome


class ExportScope(PublicRecord):
    dataset_version: str = Field(min_length=1)
    schema_version: Literal["tastybench-dataset"] = "tastybench-dataset"
    tasks: dict[str, list[str]]
    planner_ids: list[str] = Field(min_length=1)
    n_ideas: int = Field(ge=1)
    source_urls: dict[str, str] = Field(default_factory=dict)
    installed_packages: dict[str, str] = Field(default_factory=dict)


def _source_file(root: Path, relative: str) -> Path:
    if (
        type(relative) is not str
        or not relative
        or "\\" in relative
        or "\x00" in relative
        or PurePosixPath(relative).is_absolute()
        or any(part in {"", ".", ".."} for part in relative.split("/"))
    ):
        raise ValueError("source manifest path escapes collection root or is ambiguous")
    path = root / relative
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("source manifest path escapes collection root")
    if resolved != path:
        raise ValueError("source collection paths cannot contain symlinks")
    return path


def _strict_json(data: bytes):
    def unique(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError("duplicate field in source JSON")
            fields[key] = value
        return fields

    def finite(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("non-finite value in source JSON")
        return result

    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=unique,
        parse_float=finite,
        parse_constant=finite,
    )


class _Snapshot:
    def __init__(self):
        self.digests = {}

    @staticmethod
    def _read(path):
        if path.resolve() != path or not path.is_file():
            raise ValueError("expected a contained regular source file")
        return path.read_bytes()

    def read(self, path):
        data = self._read(path)
        digest = hashlib.sha256(data).hexdigest()
        if self.digests.setdefault(path, digest) != digest:
            raise ValueError("source changed during export")
        return data

    def json(self, path):
        return _strict_json(self.read(path))

    def verify(self):
        if any(
            hashlib.sha256(self._read(path)).hexdigest() != digest
            for path, digest in self.digests.items()
        ):
            raise ValueError("source changed during export; use an immutable snapshot")


def _check_public_text(text: str) -> None:
    private_markers = [
        "internalmeta.com",
        "internalfb.com",
        "fbinfra.net",
        "api.meta.ai",
        "fairinternal/",
        "/checkpoint/",
        "/storage/home/",
        "fburl.com/",
    ]
    if any(marker in text for marker in private_markers):
        raise ValueError(
            "export contains internal-only references; review the source, do not rewrite executed plans"
        )
    if re.search(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\b(?:hf_|sk-)[A-Za-z0-9_-]{20,}|\bAKIA[A-Z0-9]{16}\b",
        text,
    ):
        raise ValueError("export contains a possible credential")


def _rows(manifest, label):
    if not isinstance(manifest, dict) or not isinstance(manifest.get("records"), list):
        raise ValueError(f"invalid {label} manifest")
    result = {}
    for row in manifest["records"]:
        if not isinstance(row, dict):
            raise ValueError(f"invalid {label} row")
        key = (row.get("planner_slot"), row.get("task_id"), row.get("idea_index"))
        if (
            any(type(part) is not str or not part for part in key[:2])
            or type(key[2]) is not int
            or key[2] < 0
        ):
            raise ValueError(f"invalid {label} identity")
        if key in result:
            raise ValueError(
                f"duplicate {label} identity; reconcile shards before export"
            )
        result[key] = row
    return result


def _timestamp_window(row):
    parsed = {}
    for name in ("started_at", "ended_at"):
        raw = row.get(name)
        if raw is None:
            continue
        if type(raw) is not str:
            raise ValueError("source timestamp must be timezone-aware ISO text")
        try:
            value = datetime.fromisoformat(
                raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            )
        except ValueError:
            raise ValueError(
                "source timestamp must be timezone-aware ISO text"
            ) from None
        if value.utcoffset() is None:
            raise ValueError("source timestamp must be timezone-aware ISO text")
        parsed[name] = value
    if len(parsed) == 2 and parsed["ended_at"] < parsed["started_at"]:
        raise ValueError("source timestamps are out of order")


def _audit_label(value):
    return "safety_flag" if value == "safety-flag" else value


def _selected_audit(audit):
    if audit is None:
        raise ValueError("selected plan has no model audit evidence")
    label = _audit_label(audit.get("outcome"))
    feasible = audit.get("feasible")
    flags = audit.get("safety_flags")
    if feasible is not None and type(feasible) is not bool:
        raise ValueError("audit feasibility must be an explicit boolean or null")
    if (label == "feasible" and feasible is False) or (
        label == "infeasible" and feasible is True
    ):
        raise ValueError("audit feasibility contradicts the recorded audit outcome")
    if flags is not None and (
        type(flags) is not list
        or any(type(flag) is not str or not flag.strip() for flag in flags)
    ):
        raise ValueError("malformed audit safety evidence")
    if label == "safety_flag" and flags == []:
        raise ValueError("safety-flag audit has an explicitly empty safety list")
    if label == "auditor_error":
        if feasible is not None or flags:
            raise ValueError(
                "audit infrastructure failure must not carry a model judgment"
            )
    elif label not in ("feasible", "infeasible", "safety_flag") or audit.get(
        "error_kind"
    ):
        raise ValueError("selected plan has no successful model audit")
    elif label != "safety_flag" and flags:
        raise ValueError("audit safety flags contradict the recorded audit outcome")
    return label


_GRADE_FIELDS = ("raw_metric_value", "normalized_reward")
_PROVENANCE = (
    "judge_policy_name",
    "judge_policy_hash",
    "taxonomy_hash",
    "defaults_hash",
    "execution_protocol",
    "task_fingerprint",
    "environment_hash",
    "reference_scores_hash",
    "execution_settings_hash",
)


def _consistent(left, right):
    return (type(left) is type(right) and left == right) or (
        type(left) in (int, float) and type(right) in (int, float) and left == right
    )


def _provenance(trial, row, fleet, name):
    # Explicit null in the most specific record stays unknown. Known declarations
    # at any scope must agree even when a null suppresses inheritance.
    sources = (trial, row, fleet)
    known = [source[name] for source in sources if source.get(name) is not None]
    if known and any(not _consistent(value, known[0]) for value in known[1:]):
        raise ValueError("contradictory source trial/row/fleet provenance")
    return next((source[name] for source in sources if name in source), None)


def _project_outcome(snapshot, bank, fleet, row, plan, audit):
    if row is None or row.get("plan_hash") != plan.plan_hash:
        raise ValueError("missing or stale fleet result")
    audit_label = _selected_audit(audit)
    _timestamp_window(row)
    if "audit_outcome" in row and _audit_label(row["audit_outcome"]) != audit_label:
        raise ValueError("fleet audit outcome disagrees with the selected audit")
    pointer = row.get("trial_json_path")
    fleet_status = row.get("outcome")
    trial = {}
    if pointer is not None:
        if fleet_status == "audit-excluded":
            raise ValueError("audit exclusion must not have a trial")
        trial = snapshot.json(_source_file(bank, pointer))
        if not isinstance(trial, dict) or trial.get("plan_hash") != plan.plan_hash:
            raise ValueError("trial hash does not match plan")
        if (
            trial.get("task_id"),
            trial.get("planner_id"),
            trial.get("idea_index"),
        ) != (plan.task_id, plan.planner_id, plan.idea_index) or type(
            trial.get("idea_index")
        ) is not int:
            raise ValueError("trial identity does not match manifest")
        if "problem_id" in trial and trial["problem_id"] != plan.task_id:
            raise ValueError("trial problem identity does not match manifest")
        if (
            "plan" in trial
            and Plan.model_validate(trial["plan"]).hash() != plan.plan_hash
        ):
            raise ValueError("embedded trial Plan does not match manifest")
        status = trial["status"]
        if status != fleet_status:
            raise ValueError("fleet and trial statuses disagree")
        if status == "audit-excluded":
            raise ValueError("audit exclusion cannot be a trial status")
        _timestamp_window(trial)
        for name in (*_GRADE_FIELDS, "n_executor_steps"):
            if (
                name in trial
                and name in row
                and not _consistent(trial[name], row[name])
            ):
                raise ValueError(
                    "fleet and trial material reward or executor steps disagree"
                )
        if (
            row.get("normalized_reward") is not None
            and "normalized_reward" not in trial
        ):
            raise ValueError("fleet normalization has no corresponding trial evidence")
        if (
            "audit_outcome" in trial
            and _audit_label(trial["audit_outcome"]) != audit_label
        ):
            raise ValueError("trial audit outcome disagrees with the selected audit")
    elif fleet_status == "audit-excluded":
        if audit_label not in ("infeasible", "safety_flag", "auditor_error"):
            raise ValueError(
                "audit exclusion requires an explicit rejection or auditor error"
            )
        status = "audit-excluded"
    elif fleet_status == "launch-error":
        status = "launch-error"
    else:
        raise ValueError("selected result has no terminal trial record")

    reward = trial.get("normalized_reward")
    raw = trial.get("raw_metric_value")
    if raw == GRADING_FAILURE_SENTINEL:
        raise ValueError(
            "verifier failure sentinel cannot be exported as a final grade"
        )
    steps = trial.get("n_executor_steps", row.get("n_executor_steps"))
    if not trial and (
        (steps is not None and (type(steps) is not int or steps != 0))
        or any(row.get(key) is not None for key in _GRADE_FIELDS)
    ):
        raise ValueError("no-trial outcome cannot carry invocation or grade evidence")
    # Only a bound terminal trial can establish a submission fault. A fleet
    # projection may omit the receipt, but must not contradict it.
    receipt = trial.get("grading_failure")
    fleet_receipt = row.get("grading_failure")
    if any(
        value is not None and not isinstance(value, str)
        for value in (receipt, fleet_receipt)
    ) or (fleet_receipt and fleet_receipt != receipt):
        raise ValueError("invalid or conflicting grading failure evidence")
    if receipt and (
        status not in ("completed", "verifier-error")
        or raw is not None
        or reward is not None
    ):
        raise ValueError(
            "grading failure conflicts with terminal status or grader scores"
        )
    submission_failure = submission_failure_kind(receipt)
    if (
        status == "completed"
        and reward is None
        and (
            submission_failure is None
            or any(row.get(key) is not None for key in _GRADE_FIELDS)
        )
    ):
        raise ValueError(
            "completed trial is missing normalized reward or confirmed submission failure evidence"
        )
    values = {name: _provenance(trial, row, fleet, name) for name in _PROVENANCE}
    outcome = OutcomeRecord(
        family=plan.family,
        task_id=plan.task_id,
        planner_id=plan.planner_id,
        idea_index=plan.idea_index,
        plan_hash=plan.plan_hash,
        status=status,
        raw_metric_value=raw,
        submission_failure=submission_failure,
        normalized_reward=reward,
        metric_kind=trial.get("metric_kind"),
        n_executor_steps=steps,
        audit_outcome=audit_label,
        normalization_registry_hash=_provenance(
            trial, row, fleet, "normalization_registry_hash"
        ),
        executor_step_count_version=_provenance(
            trial, row, fleet, "executor_step_count_version"
        ),
        **values,
    )
    normalized_outcome(outcome)
    return outcome


def prepare_export(
    source_root: Path,
    scope: ExportScope,
    *,
    task_roots: dict[str, Path],
    include_outcomes: bool = False,
) -> BenchmarkDataset:
    """Project selected identities only; preserve observed grades and provenance."""
    scope = ExportScope.model_validate(scope.model_dump())
    if not scope.tasks or any(
        not ids or len(ids) != len(set(ids)) for ids in scope.tasks.values()
    ):
        raise ValueError("scope must explicitly list distinct tasks for every family")
    if len(scope.planner_ids) != len(set(scope.planner_ids)):
        raise ValueError("scope planner_ids must be distinct")
    source_root = Path(source_root).resolve()
    snapshot = _Snapshot()
    problems, plans, outcomes = [], [], []
    for family, task_ids in sorted(scope.tasks.items()):
        if family not in task_roots:
            raise ValueError(f"explicit task root required for {family}")
        bank = _source_file(source_root, family)
        generation = _rows(
            snapshot.json(_source_file(bank, "plan_manifest.json")), "plan"
        )
        audits = _rows(
            snapshot.json(_source_file(bank, "audit_manifest.json")), "audit"
        )
        for task_id in task_ids:
            instruction_path = _source_file(
                Path(task_roots[family]).resolve(), f"{task_id}/instruction.md"
            )
            problem = ProblemRecord(
                family=family,
                task_id=task_id,
                instruction=snapshot.read(instruction_path).decode("utf-8"),
                installed_packages=scope.installed_packages.get(family, ""),
                source_url=scope.source_urls.get(f"{family}/{task_id}"),
            )
            _check_public_text(problem.model_dump_json())
            problems.append(problem)
        selected = []
        for key, row in generation.items():
            planner, task_id, idea = key
            if planner not in scope.planner_ids or task_id not in task_ids:
                continue
            if row.get("outcome") != "ok" or not row.get("plan_hash"):
                raise ValueError(
                    "selected group has unsuccessful or unhashed generation"
                )
            audit = audits.get(key)
            _selected_audit(audit)
            record = PlanRecord(
                family=family,
                task_id=task_id,
                planner_id=planner,
                idea_index=idea,
                plan=Plan.model_validate(
                    snapshot.json(_source_file(bank, row["plan_path"]))
                ),
                plan_hash=row["plan_hash"],
            )
            if audit.get("plan_hash") != record.plan_hash:
                raise ValueError("audit hash does not match selected plan")
            if "plan_path" in audit and audit["plan_path"] != row["plan_path"]:
                raise ValueError("audit Plan path does not match selected plan")
            _check_public_text(record.model_dump_json())
            selected.append(record)
        required = {
            (planner, task, idea)
            for planner in scope.planner_ids
            for task in task_ids
            for idea in range(scope.n_ideas)
        }
        if {(p.planner_id, p.task_id, p.idea_index) for p in selected} != required:
            raise ValueError("scope must contain complete candidate groups")
        plans.extend(selected)
        if include_outcomes:
            fleet = snapshot.json(_source_file(bank, "fleet_manifest.json"))
            if not fleet.get("ended_at"):
                raise ValueError("fleet is still open; final labels must wait")
            _timestamp_window(fleet)
            rows = _rows(fleet, "fleet")
            trial_pointers = set()
            for plan in selected:
                key = (plan.planner_id, plan.task_id, plan.idea_index)
                row = rows.get(key)
                pointer = row.get("trial_json_path") if row else None
                if pointer is not None:
                    trial_path = _source_file(bank, pointer)
                    if trial_path in trial_pointers:
                        raise ValueError("duplicate trial pointer in selected fleet")
                    trial_pointers.add(trial_path)
                outcome = _project_outcome(
                    snapshot, bank, fleet, row, plan, audits[key]
                )
                _check_public_text(outcome.model_dump_json())
                outcomes.append(outcome)
    snapshot.verify()
    return BenchmarkDataset(
        DatasetManifest(
            schema_version=scope.schema_version,
            dataset_version=scope.dataset_version,
            label_state="final" if include_outcomes else "pending",
            files={},
        ),
        problems,
        plans,
        outcomes,
    )


def export_collection(
    source_root: Path,
    scope: ExportScope,
    *,
    task_roots: dict[str, Path],
    destination: Path | None = None,
    include_outcomes: bool = False,
) -> dict:
    """Without a destination this is a read-only preflight, not an export write."""
    dataset = prepare_export(
        source_root, scope, task_roots=task_roots, include_outcomes=include_outcomes
    )
    if destination is not None:
        destination = Path(destination)
        if destination.is_symlink():
            raise ValueError("export destination cannot be a symlink")
        destination = destination.resolve()
        roots = [
            Path(source_root).resolve(),
            *(Path(p).resolve() for p in task_roots.values()),
        ]
        if any(destination.is_relative_to(root) for root in roots):
            raise ValueError("export destination must be outside all source roots")
        save_dataset(dataset, destination)
    return {
        "schema_version": dataset.manifest.schema_version,
        "dataset_version": dataset.manifest.dataset_version,
        "label_state": dataset.manifest.label_state,
        "n_problems": len(dataset.problems),
        "n_plans": len(dataset.plans),
        "n_outcomes": len(dataset.outcomes),
        "written": destination is not None,
    }
