# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CLI: offline by default; provider calls require an explicit model command."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

from tastybench.data import (
    BenchmarkDataset,
    download_dataset,
    import_outcomes,
    load_dataset,
    read_jsonl,
    save_dataset,
)
from tastybench.evaluation import score_generation, score_predictions
from tastybench.export import ExportScope, export_collection
from tastybench.schemas import (
    DatasetManifest,
    OutcomeRecord,
    PlanRecord,
    PredictionRecord,
    ProblemRecord,
)


def _write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


def _provider_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    parser.add_argument(
        "--approved-host",
        action="append",
        help="Exact HTTPS provider hostname; repeat if needed (default: api.openai.com)",
    )
    parser.add_argument(
        "--transport", choices=["responses", "chat_completions"], default="responses"
    )
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--timeout-seconds", type=float, default=120)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prompt-override", type=Path)


def _add_execution_commands(commands):
    task = commands.add_parser(
        "task-info",
        help="Validate/fingerprint a prepared task; no environments/model calls",
    )
    task.add_argument("--task-spec", type=Path, required=True)
    for name in ["run-trial", "run-fleet", "replicate"]:
        parser = commands.add_parser(
            name, help="Validate prepared tasks and the run configuration"
        )
        parser.add_argument("dataset", type=Path)
        parser.add_argument("--task-spec", type=Path, action="append", required=True)
        parser.add_argument("--execution-config", type=Path, required=True)
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument(
            "--execute",
            action="store_true",
            help=argparse.SUPPRESS,
        )
        parser.add_argument("--resume", action="store_true")
        parser.add_argument("--workers", type=int, default=1)
        parser.add_argument("--family")
        parser.add_argument("--task-id")
        parser.add_argument("--planner-id")
        parser.add_argument("--idea-index", type=int)
        if name == "replicate":
            parser.add_argument("--replicas", type=int, default=3)
        if name == "run-trial":
            for action in parser._actions:
                if action.dest in {"family", "task_id", "planner_id", "idea_index"}:
                    action.required = True


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TastyBench: offline scoring, model workflows, and prepared-task validation"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser(
        "validate", help="Validate a local bundle and report coverage"
    )
    validate.add_argument("dataset", type=Path)
    bundle = commands.add_parser(
        "bundle", help="Package explicit public JSONL records; no source discovery"
    )
    bundle.add_argument("--problems", type=Path, required=True)
    bundle.add_argument("--plans", type=Path, required=True)
    bundle.add_argument("--outcomes", type=Path)
    bundle.add_argument("--dataset-version", required=True)
    bundle.add_argument(
        "--label-state", choices=["pending", "final"], default="pending"
    )
    bundle.add_argument("--output-dir", type=Path, required=True)
    download = commands.add_parser(
        "download", help="Download a strict scoring bundle from Hugging Face"
    )
    download.add_argument(
        "--repo-id", required=True, help="Dataset repo with dataset.json"
    )
    download.add_argument("--revision", required=True)
    download.add_argument("--output-dir", type=Path, required=True)
    imported = commands.add_parser(
        "import-outcomes", help="Import external outcomes into a new provisional bundle"
    )
    imported.add_argument("dataset", type=Path)
    imported.add_argument("--outcomes", type=Path, required=True)
    imported.add_argument("--output-dir", type=Path, required=True)
    score = commands.add_parser("score", help="Offline cached-label metrics")
    scoring = score.add_subparsers(dest="task", required=True)
    for task in ["generation", "selection"]:
        child = scoring.add_parser(task)
        child.add_argument("dataset", type=Path)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument(
            "--allow-partial",
            action="store_true",
            help="Provisional analysis only: allow pending/unverified labels",
        )
        child.add_argument("--seed", type=int, default=0)
        child.add_argument("--bootstrap", type=int, default=1000)
        if task == "selection":
            child.add_argument("--predictions", type=Path, required=True)
    for operation in ["generate", "audit", "select"]:
        child = commands.add_parser(
            operation, help=f"Explicit model-calling {operation} workflow"
        )
        child.add_argument("dataset", type=Path)
        _provider_args(child)
        if operation == "generate":
            child.add_argument("--planner-id", required=True)
            child.add_argument("--n-ideas", type=int, default=5)
        elif operation == "audit":
            child.add_argument("--auditor-id", required=True)
            child.add_argument(
                "--plans",
                type=Path,
                help="Audit generated plans instead of the bundle's existing plans",
            )
        else:
            child.add_argument("--selector-id", required=True)
            child.add_argument(
                "--config",
                choices=["pairwise-structured"],
                default="pairwise-structured",
            )
            child.add_argument("--n-orders", type=int, default=1)
            child.add_argument("--order-seed", type=int, default=0)
    export = commands.add_parser(
        "export",
        help="Read-only preflight by default; explicit scoped source projection",
    )
    export.add_argument("source", type=Path)
    export.add_argument("--scope", type=Path, required=True)
    export.add_argument(
        "--task-root",
        action="append",
        required=True,
        help="FAMILY=PATH; repeat for each family",
    )
    export.add_argument(
        "--output-dir", type=Path, help="Omit for a read-only preflight"
    )
    export.add_argument(
        "--include-outcomes",
        action="store_true",
        help="Requires reconciled terminal execution records",
    )
    _add_execution_commands(commands)
    return parser


def _dispatch(args) -> dict:
    if args.command in {"task-info", "run-trial", "run-fleet", "replicate"}:
        return import_module("tastybench.execution.cli").dispatch(args)
    if args.command == "bundle":
        data = BenchmarkDataset(
            DatasetManifest(
                dataset_version=args.dataset_version,
                label_state=args.label_state,
                files={},
            ),
            read_jsonl(args.problems, ProblemRecord),
            read_jsonl(args.plans, PlanRecord),
            read_jsonl(args.outcomes, OutcomeRecord) if args.outcomes else [],
        )
        save_dataset(data, args.output_dir)
        return {
            "dataset_version": args.dataset_version,
            "label_state": args.label_state,
            "n_plans": len(data.plans),
        }
    if args.command == "download":
        data = download_dataset(
            repo_id=args.repo_id, revision=args.revision, local_dir=args.output_dir
        )
        return {
            "dataset_version": data.manifest.dataset_version,
            "n_plans": len(data.plans),
        }
    if args.command == "export":
        roots = {}
        for entry in args.task_root:
            family, separator, path = entry.partition("=")
            if not separator or not family or not path or family in roots:
                raise ValueError("each task root must be a distinct FAMILY=PATH")
            roots[family] = Path(path)
        scope = ExportScope.model_validate_json(args.scope.read_text(encoding="utf-8"))
        return export_collection(
            args.source,
            scope,
            task_roots=roots,
            destination=args.output_dir,
            include_outcomes=args.include_outcomes,
        )
    data = load_dataset(args.dataset)
    if args.command == "validate":
        return {
            "dataset_version": data.manifest.dataset_version,
            "label_state": data.manifest.label_state,
            "n_problems": len(data.problems),
            "n_plans": len(data.plans),
            "n_outcomes": len(data.outcomes),
        }
    if args.command == "import-outcomes":
        imported = import_outcomes(data, read_jsonl(args.outcomes, OutcomeRecord))
        save_dataset(imported, args.output_dir)
        return {"label_state": "pending", "n_outcomes": len(imported.outcomes)}
    if args.command == "score":
        options = dict(
            allow_partial=args.allow_partial, seed=args.seed, n_bootstrap=args.bootstrap
        )
        if args.task == "generation":
            report = score_generation(data, **options)
        else:
            report = score_predictions(
                data, read_jsonl(args.predictions, PredictionRecord), **options
            )
        _write_report(report, args.output)
        return {
            "provisional": report["provisional"],
            "dataset_version": report["dataset_version"],
        }
    # Keep provider modules out of help and offline scoring commands.
    return import_module("tastybench.model_cli").dispatch(args, data)


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = _dispatch(args)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"tastybench: {exc}\n")
    except RuntimeError:
        # Provider errors deliberately don't carry raw response bodies or credentials.
        parser.exit(
            2,
            "tastybench: model workflow failed; inspect the sanitized run checkpoint\n",
        )
    print(json.dumps(result, allow_nan=False))
    return 1 if result.get("n_errors", 0) else 0


if __name__ == "__main__":
    sys.exit(main())
