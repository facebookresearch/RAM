# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Handlers for prepared-task and run-configuration preflight."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tastybench.data import BenchmarkDataset, load_dataset
from tastybench.execution.models import ExecutionSettings
from tastybench.execution.runner import run_fleet
from tastybench.execution.tasks import PreparedTaskSpec


def _load_spec(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate field in prepared task specification")
            result[key] = value
        return result

    value = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("task specification must be a JSON object")
    task_dir = Path(value.get("task_dir", ""))
    if not task_dir.is_absolute():
        value["task_dir"] = str((Path(path).resolve().parent / task_dir).resolve())
    try:
        return PreparedTaskSpec(**value)
    except TypeError:
        raise ValueError(
            "prepared task specification has unsupported/missing fields"
        ) from None


def dispatch(args):
    specs = [args.task_spec] if args.command == "task-info" else args.task_spec
    tasks = [_load_spec(path) for path in specs]
    if args.command == "task-info":
        validation = tasks[0].validate()
        return {
            "task": tasks[0].qualified_id,
            "fingerprint": validation.fingerprint,
            "resources": validation.resources,
            "normalization": tasks[0].normalization.model_dump(mode="json"),
            "normalization_registry_hash": tasks[0].normalization_registry_hash(),
        }
    settings = ExecutionSettings.model_validate_json(
        args.execution_config.read_text(encoding="utf-8")
    )
    dataset = load_dataset(args.dataset)
    plans = [
        p
        for p in dataset.plans
        if all(
            [
                args.family is None or p.family == args.family,
                args.task_id is None or p.task_id == args.task_id,
                args.planner_id is None or p.planner_id == args.planner_id,
                args.idea_index is None or p.idea_index == args.idea_index,
            ]
        )
    ]
    if not plans or args.command == "run-trial" and len(plans) != 1:
        raise ValueError(
            "execution selection must identify the intended nonempty plan population"
        )
    keys = {p.key for p in plans}
    problems = [p for p in dataset.problems if p.key in {row.key[:2] for row in plans}]
    manifest = dataset.manifest.model_copy(
        update={"label_state": "pending", "files": {}}
    )
    selected = BenchmarkDataset(
        manifest, problems, plans, [o for o in dataset.outcomes if o.key in keys]
    )
    replicas = args.replicas if args.command == "replicate" else 1
    return asyncio.run(
        run_fleet(
            selected,
            tasks,
            settings,
            output_dir=args.output_dir,
            execute=args.execute,
            resume=args.resume,
            workers=args.workers,
            replicas=replicas,
            source_roots=[args.dataset],
        )
    )
