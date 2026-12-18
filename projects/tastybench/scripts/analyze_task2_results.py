# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Replay the saved final Group A Task 2 normalized-reward research scores offline.

This audit compares saved metrics against their normalized outcome evidence. It does
not rerun execution. Only sanitized family/planner aggregates are emitted.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath

from tastybench.schemas import Plan
from tastybench.scoring.normalization import (
    GRADING_FAILURE_SENTINEL,
    submission_failure_kind,
)

FAMILIES = {
    "mlgym": ("MLGym", 14),
    "airsbench": ("AIRS-Bench", 17),
    "mlebench": ("MLE-bench", 62),
}
PLANNERS = {
    "gpt_5_6_sol": "GPT-5.6 Sol",
    "kimi_k3": "Kimi K3",
    "muse_spark_1_2": "Muse Spark 1.2",
    "muse_spark_1_3": "Muse Spark 1.3",
    "muse_wonder": "Muse Wonder",
}
COLORS = ("#345eac", "#e59638", "#368b6a", "#9a61b4", "#db6271")
FLOOR = {
    "aborted-infeasible",
    "aborted-safety-flag",
    "aborted-non-compliant",
    "aborted-taxonomy-gap",
    "aborted-timeout",
}
AMBIGUOUS = {"aborted-runtime-error", "launch-error"}
METRICS = ("max_of_n", "mean_of_n", "stdev_of_n", "diversity_of_n")
FIELDS = (
    "plan_hash",
    "outcome",
    "audit_outcome",
    "trial_json_path",
    "n_executor_steps",
    "raw_metric_value",
    "normalized_reward",
    "metric_kind",
    "started_at",
    "ended_at",
)
TRIAL_FIELDS = {
    "planner_id": "planner_slot",
    "task_id": "task_id",
    "problem_id": "task_id",
    "idea_index": "idea_index",
    "plan_hash": "plan_hash",
    "status": "outcome",
    "n_executor_steps": "n_executor_steps",
    "raw_metric_value": "raw_metric_value",
    "normalized_reward": "normalized_reward",
}
TOLERANCE = 1e-12


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _json(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _need(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    def finite(text):
        value = float(text)
        _need(math.isfinite(value), "non-finite JSON value")
        return value

    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=unique,
        parse_float=finite,
        parse_constant=finite,
    )


def _relative(value):
    _need(
        type(value) is str and value and "\\" not in value and "\x00" not in value,
        "invalid relative input path",
    )
    path = PurePosixPath(value)
    _need(
        not path.is_absolute()
        and value == str(path)
        and all(part not in {".", ".."} for part in path.parts)
        and path.parts,
        "unsafe relative input path",
    )
    return path


def _canonical_file(path):
    _need(
        path.is_file() and path.resolve(strict=True) == path,
        "expected a contained regular input file without symlinks",
    )
    with path.open("rb") as stream:
        result = stream.read(32 * 1024 * 1024 + 1)
    _need(len(result) <= 32 * 1024 * 1024, "input exceeds supported size")
    return result


class Inputs:
    def __init__(self):
        self.files = {}
        self.links = {}
        self.absent = set()

    def read(self, path, bucket):
        data = _canonical_file(path)
        digest = hashlib.sha256(data).hexdigest()
        key = (bucket, path)
        _need(
            self.files.setdefault(key, digest) == digest,
            "input changed during analysis",
        )
        return _json(data)

    def verify(self):
        for (_, path), digest in self.files.items():
            _need(
                hashlib.sha256(_canonical_file(path)).hexdigest() == digest,
                "input changed during analysis",
            )
        for path, expected in self.links.items():
            _need(
                path.is_symlink() and path.resolve(strict=True) == expected,
                "snapshot plans link changed",
            )
        for path in self.absent:
            _need(
                not path.exists() and path.resolve() == path,
                "snapshot trial fallback evidence changed",
            )

    def fingerprints(self, run, bank):
        groups = defaultdict(dict)
        for (bucket, path), digest in self.files.items():
            root = run if bucket.startswith("snapshot/") else bank
            groups[bucket][path.relative_to(root).as_posix()] = digest
        return {
            bucket: {
                "n_files": len(items),
                "sha256": hashlib.sha256(
                    json.dumps(items, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            }
            for bucket, items in sorted(groups.items())
        }


def _identity(row):
    planner, task, idea = (
        row[name] for name in ("planner_slot", "task_id", "idea_index")
    )
    _need(
        type(planner) is str
        and planner in PLANNERS
        and type(task) is str
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", task)
        and type(idea) is int
        and 0 <= idea < 5,
        "invalid planner/task/candidate identity",
    )
    _need(
        type(row["plan_hash"]) is str
        and re.fullmatch(r"[a-f0-9]{40}", row["plan_hash"]),
        "invalid Plan hash",
    )
    return planner, task, idea


def _index(document):
    rows = document["records"]
    _need(
        type(rows) is list and all(type(row) is dict for row in rows),
        "invalid manifest records",
    )
    result = {_identity(row): row for row in rows}
    _need(len(result) == len(rows), "duplicate candidate identity")
    return result


def _timestamp(raw):
    _need(type(raw) is str, "expected an explicit timestamp")
    value = datetime.fromisoformat(
        raw.removesuffix("Z") + "+00:00" if raw.endswith("Z") else raw
    )
    _need(value.utcoffset() is not None, "expected a timezone-aware timestamp")
    return value


def _window(row):
    start, end = (_timestamp(row[key]) for key in ("started_at", "ended_at"))
    _need(start <= end, "run timestamps out of order")
    return start, end


def _same(left, right):
    return (type(left) is type(right) and left == right) or (
        _number(left) and _number(right) and left == right
    )


def _score(row):
    outcome, audit, steps = (
        row[key] for key in ("outcome", "audit_outcome", "n_executor_steps")
    )
    raw, normalized = (
        row.get(key) for key in ("raw_metric_value", "normalized_reward")
    )
    _need(type(steps) is int and steps >= 0, "missing or invalid executor steps")
    _need(raw is None or _number(raw), "invalid raw metric")
    _need(
        normalized is None or (_number(normalized) and 0 <= normalized <= 1),
        "invalid normalized reward",
    )
    if outcome == "audit-excluded":
        _need(
            audit in {"infeasible", "safety_flag", "auditor_error"}
            and steps == 0
            and raw is None
            and normalized is None
            and row["trial_json_path"] is None,
            "invalid audit exclusion",
        )
        return (
            (None, "auditor_error")
            if audit == "auditor_error"
            else (0.0, "audit_floor")
        )
    _need(audit == "feasible", "executed row lacks a feasible audit")
    if outcome == "completed":
        if normalized is not None:
            return float(normalized), "normalized_reward"
        if raw is not None:
            return None, "normalization_gap"
        return 0.0, "completed_ungraded_floor"
    _need(
        raw is None and normalized is None,
        "aborted row carries grading evidence",
    )
    if outcome in FLOOR:
        return 0.0, (
            "timeout_floor" if outcome == "aborted-timeout" else "planner_fault_floor"
        )
    if outcome in AMBIGUOUS:
        return (
            (0.0, "started_error_floor") if steps else (None, "infrastructure_excluded")
        )
    raise ValueError("unknown fleet outcome")


def _method_vector(text):
    words = text.lower().split()
    counts = Counter(zip(words, words[1:], words[2:]))
    norm = math.sqrt(sum(count**2 for count in counts.values()))
    return {gram: count / norm for gram, count in counts.items()}


def _distance(left, right):
    return math.sqrt(
        math.fsum(
            (left.get(key, 0) - right.get(key, 0)) ** 2
            for key in left.keys() | right.keys()
        )
    )


def _problem(rows):
    included = [
        (score, _method_vector(method)) for score, method in rows if score is not None
    ]
    scores = [score for score, _ in included]
    return {
        "n": len(rows),
        "max_of_n": max(scores) if scores else None,
        "mean_of_n": statistics.fmean(scores) if scores else None,
        "stdev_of_n": statistics.pstdev(scores) if scores else None,
        "diversity_of_n": (
            statistics.fmean(
                _distance(left[1], right[1])
                for left, right in itertools.combinations(included, 2)
            )
            if len(included) >= 2
            else None
        ),
    }


def _match(actual, saved):
    if type(actual) is dict:
        _need(
            type(saved) is dict and actual.keys() == saved.keys(),
            "saved scores have different fields or populations",
        )
        for key, value in actual.items():
            _match(value, saved[key])
    elif type(actual) is float:
        _need(
            _number(saved)
            and math.isclose(actual, saved, rel_tol=0, abs_tol=TOLERANCE),
            "saved score disagrees with independent replay",
        )
    else:
        _need(
            type(actual) is type(saved) and actual == saved,
            "saved score identity/count disagrees with replay",
        )


def _fleet_reference(value, directory):
    _need(type(value) is str, "missing saved fleet reference")
    ref = PurePosixPath(value)
    if ref.is_absolute():
        valid = value == (directory / "fleet_manifest.json").as_posix()
    else:
        valid = _relative(value).parts == (
            "runs",
            directory.parent.name,
            directory.name,
            "fleet_manifest.json",
        )
    _need(valid, "saved score references another fleet")


def _execution_coverage(
    outcomes, dispositions, *, n_candidates, n_trials, n_grading_failures
):
    audit_excluded = outcomes["audit-excluded"]
    completed = outcomes["completed"]
    timeouts = outcomes["aborted-timeout"]
    without_completion = n_trials - completed
    other_floor = (
        dispositions["planner_fault_floor"] + dispositions["started_error_floor"]
    )
    _need(
        n_candidates == sum(outcomes.values()) == sum(dispositions.values())
        and n_candidates == n_trials + audit_excluded
        and audit_excluded == dispositions["audit_floor"]
        and completed
        == dispositions["normalized_reward"] + dispositions["submission_floor"]
        and 0 <= n_grading_failures <= completed
        and timeouts == dispositions["timeout_floor"]
        and without_completion == timeouts + other_floor,
        "execution coverage does not reconcile with validated outcomes and scores",
    )
    return {
        "n_initial_audit_passed": n_trials,
        "n_initial_audit_excluded": audit_excluded,
        "n_marked_completed": completed,
        "n_completed_with_measured_reward": dispositions["normalized_reward"]
        - n_grading_failures,
        "n_submission_failure_floor": dispositions["submission_floor"],
        "n_grading_failure_zero_labels": n_grading_failures,
        "n_post_audit_failure_floor": without_completion,
        "n_post_audit_timeout_floor": timeouts,
        "n_post_audit_other_failure_floor": other_floor,
        "n_failure_floor_total": audit_excluded
        + without_completion
        + dispositions["submission_floor"],
    }


def _family(inputs, folder, canonical, n_tasks):
    family = folder.name
    for root in (folder, canonical):
        _need(
            root.is_dir() and root.resolve(strict=True) == root,
            "family directory is not a direct contained directory",
        )
    snapshot = f"snapshot/{family}"
    bank = f"bank/{family}"
    run_rows = _index(
        inputs.read(folder / "fleet_manifest.json", snapshot + "/manifests")
    )
    bank_fleet = inputs.read(canonical / "fleet_manifest.json", bank + "/manifests")
    bank_rows = _index(bank_fleet)
    plan_manifest = inputs.read(canonical / "plan_manifest.json", bank + "/manifests")
    audit_manifest = inputs.read(canonical / "audit_manifest.json", bank + "/manifests")
    plans, audits = _index(plan_manifest), _index(audit_manifest)
    _need(
        plan_manifest["benchmark"] == audit_manifest["benchmark"] == family
        and type(plan_manifest["n_ideas_per_task"]) is int
        and plan_manifest["n_ideas_per_task"] == 5,
        "bank manifests have another family or candidate protocol",
    )
    _need(
        bank_fleet["ended_at"]
        and plan_manifest["ended_at"]
        and audit_manifest["ended_at"],
        "bank manifests are not finalized",
    )
    tasks = set(plan_manifest["task_ids"])
    _need(
        len(tasks) == len(plan_manifest["task_ids"]) == n_tasks,
        "plan task population count disagrees with final snapshot",
    )
    expected = set(itertools.product(PLANNERS, tasks, range(5)))
    _need(
        run_rows.keys()
        == bank_rows.keys()
        == plans.keys()
        == audits.keys()
        == expected,
        "not an exact five-planner/five-candidate snapshot/bank population",
    )
    # Some exported fleets omit the redundant task header. The exact task ×
    # planner × candidate join above still binds all rows to the plan manifest.
    if "task_population" in bank_fleet:
        _need(
            set(bank_fleet["task_population"]) == tasks
            and len(bank_fleet["task_population"]) == n_tasks,
            "bank fleet task declaration disagrees with records",
        )
    policy = (bank_fleet["judge_policy_name"], bank_fleet["judge_policy_hash"])
    _need(
        type(policy[0]) is str
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}", policy[0])
        and type(policy[1]) is str
        and re.fullmatch(r"[a-f0-9]{40}", policy[1]),
        "invalid saved run policy name or fingerprint",
    )
    run_plans, bank_plans = folder / "plans", canonical / "plans"
    linked = run_plans.is_symlink()
    if linked:
        _need(
            run_plans.resolve(strict=True) == bank_plans,
            "snapshot Plan link must target this exact canonical family",
        )
        inputs.links[run_plans] = bank_plans
    else:
        _need(
            run_plans.is_dir() and run_plans.resolve(strict=True) == run_plans,
            "snapshot has no contained Plan tree",
        )
    grouped = defaultdict(list)
    outcomes, rules = defaultdict(Counter), defaultdict(Counter)
    trial_paths = set()
    missing_fleet_kind = reused_differences = timestamp_differences = 0
    n_grading_failures = 0
    for identity in sorted(expected):
        planner, task, idea = identity
        row, bank_row, gen, audit = (
            records[identity] for records in (run_rows, bank_rows, plans, audits)
        )
        _need(
            all(_same(row.get(key), bank_row.get(key)) for key in FIELDS),
            "snapshot and canonical fleet material fields disagree",
        )
        reused_differences += row.get("reused") != bank_row.get("reused")
        _need(
            row["plan_hash"] == gen["plan_hash"] == audit["plan_hash"]
            and gen["outcome"] == "ok"
            and audit["outcome"] == row["audit_outcome"],
            "Plan/audit/fleet identities or labels disagree",
        )
        plan_rel = Path("plans", planner, task, f"idea_{idea}.json")
        _need(
            _relative(gen["plan_path"]) == _relative(audit["plan_path"]) == plan_rel,
            "Plan manifests reference another candidate",
        )
        plan = Plan.model_validate(inputs.read(canonical / plan_rel, bank + "/plans"))
        _need(plan.hash() == row["plan_hash"], "canonical Plan body hash disagrees")
        if not linked:
            stored = Plan.model_validate(
                inputs.read(folder / plan_rel, snapshot + "/plans")
            )
            _need(stored == plan, "snapshot Plan body disagrees with bank")
        score, rule = _score(row)
        if row.get("raw_metric_value") == GRADING_FAILURE_SENTINEL:
            _need(
                row["outcome"] == "completed" and score == 0,
                "unexpected grading-failure label",
            )
            n_grading_failures += 1
        trial_rel = row["trial_json_path"]
        if trial_rel is not None:
            relative = _relative(trial_rel)
            _need(
                relative.parts[0] == "trials" and relative not in trial_paths,
                "unsafe or duplicate trial path",
            )
            trial_paths.add(relative)
            run_trial = folder / relative
            _need(
                not run_trial.exists() and run_trial.resolve() == run_trial,
                "unexpected trial in a fleet-only research snapshot",
            )
            inputs.absent.add(run_trial)
            trial = inputs.read(canonical / relative, bank + "/trials")
            # Ungraded trial rows omit normalized_reward; compare
            # missing as null for this grade field only, never for identity/steps.
            _need(
                all(
                    (key == "normalized_reward" or key in trial and other in row)
                    and _same(trial.get(key), row.get(other))
                    for key, other in TRIAL_FIELDS.items()
                ),
                "canonical trial and fleet material fields disagree",
            )
            _need(
                Plan.model_validate(trial["plan"]) == plan,
                "canonical trial embedded Plan disagrees",
            )
            _need(
                (trial["judge_policy_name"], trial["judge_policy_hash"]) == policy,
                "mixed or missing run judge policy evidence",
            )
            if rule == "completed_ungraded_floor":
                # Verify attribution in the canonical trial and fleet, not just
                # a status or a zero in the score snapshot.
                failure = trial.get("grading_failure")
                _need(
                    submission_failure_kind(failure) is not None
                    and bank_row.get("grading_failure") == failure
                    and row.get("grading_failure") in (None, "", failure),
                    "completed trial lacks confirmed submission-fault evidence",
                )
                rule = "submission_floor"
            stamp = _window(row)
            trial_stamp = _window(trial)
            timestamp_differences += stamp != trial_stamp
            if row.get("metric_kind") is None and trial.get("metric_kind") is not None:
                missing_fleet_kind += 1
            else:
                _need(
                    row.get("metric_kind") == trial.get("metric_kind"),
                    "declared fleet and canonical trial metric kinds disagree",
                )
        else:
            _need(
                row["outcome"] == "audit-excluded",
                "missing canonical trial reference for an executed candidate",
            )
        _need(
            score is not None and rule != "completed_ungraded_floor",
            "the benchmark snapshot requires a terminal score label for every candidate",
        )
        grouped[planner, task].append((score, plan.proposed_method))
        outcomes[planner][row["outcome"]] += 1
        rules[planner][rule] += 1
    score_file = inputs.read(folder / "score_task2.json", snapshot + "/manifests")
    _need(
        set(score_file) == {"fleet_manifest_path", "n_trials_considered", "planners"},
        "invalid saved score structure",
    )
    _fleet_reference(score_file["fleet_manifest_path"], folder)
    reference = {}
    report_planners = []
    for planner, display in PLANNERS.items():
        problems = {
            task: {"problem_id": task, **_problem(grouped[planner, task])}
            for task in sorted(tasks)
        }
        means = {
            "mean_" + metric: statistics.fmean(row[metric] for row in problems.values())
            for metric in METRICS
        }
        reference[planner] = {
            "planner_id": planner,
            "iteration": 0,
            "per_problem": problems,
            "aggregates": means,
        }
        report_planners.append(
            {
                "planner": display,
                "n_tasks": n_tasks,
                "n_candidates": n_tasks * 5,
                "n_scored": sum(rules[planner].values()),
                "outcomes": dict(outcomes[planner]),
                "scoring_disposition": dict(rules[planner]),
                **means,
            }
        )
    _match(len(expected), score_file["n_trials_considered"])
    _match(reference, score_file["planners"])
    family_outcomes, family_dispositions = Counter(), Counter()
    for planner in PLANNERS:
        family_outcomes.update(outcomes[planner])
        family_dispositions.update(rules[planner])
    coverage = _execution_coverage(
        family_outcomes,
        family_dispositions,
        n_candidates=len(expected),
        n_trials=len(trial_paths),
        n_grading_failures=n_grading_failures,
    )
    return {
        "n_tasks": n_tasks,
        "n_candidates": len(expected),
        "n_scored": len(expected),
        "n_canonical_trials_checked": len(trial_paths),
        "n_audit_exclusions_without_trial": len(expected) - len(trial_paths),
        "n_fleet_projection_reuse_flag_differences": reused_differences,
        "n_trial_windows_different_from_fleet_wrapper": timestamp_differences,
        "n_fleet_metric_kind_absent_with_trial_kind": missing_fleet_kind,
        "execution_coverage": coverage,
        "by_planner": report_planners,
    }, policy


def _analyze(run_dir, bank):
    run = Path(run_dir).resolve(strict=True)
    bank = Path(bank).resolve(strict=True)
    _need(
        run.is_dir() and bank.is_dir(),
        "expected snapshot and canonical bank directories",
    )
    inputs = Inputs()
    reports, policies = {}, set()
    for family, (label, n_tasks) in FAMILIES.items():
        result, policy = _family(inputs, run / family, bank / family, n_tasks)
        reports[family] = {"family": label, **result}
        policies.add(policy)
    _need(len(policies) == 1, "families disagree on saved judge policy")
    name, digest = policies.pop()
    inputs.verify()
    fingerprints = inputs.fingerprints(run, bank)
    coverage_totals = Counter()
    for row in reports.values():
        coverage_totals.update(row["execution_coverage"])
    return {
        "schema_version": "tastybench-final-task2-replay-v1",
        "snapshot": run.name,
        "score_axis": "normalized_reward",
        "scope": "exact saved Group A cohort; no release-scope filter",
        "comparison_absolute_tolerance": TOLERANCE,
        "judge_policy": {"name": name, "hash": digest},
        "families": reports,
        "totals": {
            **{
                key: sum(row[key] for row in reports.values())
                for key in (
                    "n_tasks",
                    "n_candidates",
                    "n_scored",
                    "n_canonical_trials_checked",
                    "n_audit_exclusions_without_trial",
                )
            },
            "execution_coverage": dict(coverage_totals),
        },
        "input_fingerprints": fingerprints,
        "input_inventory_sha256": hashlib.sha256(
            json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "limitations": [
            "Cached arithmetic only; normalized values are reconciled to the bank, not independently derived from grading registries.",
            "The research snapshot uses its fleet fallback; canonical terminal trial documents were checked separately. Fleet and trial timestamp windows describe different layers and are counted, not assumed identical.",
            "Lexical diversity is mean pairwise Euclidean distance of L2-normalized word-trigram count vectors, not judge-partition approach diversity.",
            "This replay checks saved score labels and evidence categories; it does not certify a new run, uncertainty estimates, or complete execution provenance.",
        ],
    }, inputs


def analyze(run_dir, bank):
    return _analyze(run_dir, bank)[0]


def render(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = (
        "Best of five",
        "Mean of five",
        "Within-group population stdev",
        "Lexical diversity (word trigrams)",
    )
    with plt.rc_context(
        {
            "svg.hashsalt": "tastybench-final-task2-v1",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
        try:
            for ax, metric, title in zip(axes.flat, METRICS, titles):
                for index, (label, color) in enumerate(zip(PLANNERS.values(), COLORS)):
                    rows = list(report["families"].values())
                    ax.bar(
                        [x + (index - 2) * 0.15 for x in range(len(rows))],
                        [r["by_planner"][index]["mean_" + metric] for r in rows],
                        width=0.145,
                        label=label,
                        color=color,
                    )
                ax.set_title(title)
                ax.set_xticks(
                    range(len(rows)),
                    [f"{r['family']}\n(n={r['n_tasks']} tasks)" for r in rows],
                )
                ax.set_ylabel(
                    "Mean group distance"
                    if metric == "diversity_of_n"
                    else "Normalized reward"
                )
                ax.set_axisbelow(True)
                ax.grid(axis="y", alpha=0.2)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(
                handles, labels, loc="outside lower center", ncols=5, frameon=False
            )
            fig.suptitle(
                "Task 2 · Saved final Group A · Equal task weight within each family"
            )
            fig.savefig(output / "task2_results.png", dpi=180)
            svg = output / "task2_results.svg"
            fig.savefig(svg, metadata={"Date": None})
            svg.write_text(
                "\n".join(
                    line.rstrip()
                    for line in svg.read_text(encoding="utf-8").splitlines()
                )
                + "\n",
                encoding="utf-8",
            )
        finally:
            plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Write aggregate JSON without the optional analysis extra",
    )
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if (
        args.output_dir.is_symlink()
        or output.exists()
        or any(
            output.is_relative_to(path.resolve()) for path in (args.run_dir, args.bank)
        )
    ):
        parser.error("output must be new and outside the run and bank")
    try:
        report, inputs = _analyze(args.run_dir, args.bank)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            stage = Path(temporary)
            if not args.no_plot:
                render(report, stage)
            (stage / "task2_summary.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            inputs.verify()
            output.mkdir(exist_ok=False)
            for file in stage.iterdir():
                file.rename(output / file.name)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        ImportError,
        OverflowError,
    ) as error:
        parser.exit(
            2,
            f"Task 2 replay failed ({type(error).__name__}); check source integrity, paths and optional plotting dependencies.\n",
        )
    print(json.dumps(report["totals"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
