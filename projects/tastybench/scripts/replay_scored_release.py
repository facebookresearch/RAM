# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Recompute benchmark metrics from downloaded score labels and saved decisions.

Run as `python -m scripts.replay_scored_release` from the TastyBench directory.
This is arithmetic replay of the reported labels, not a new grading run or a
strict scoring-bundle certification. No model, network, or Harbor calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from scripts import analyze_diversity_results as diversity
from scripts import analyze_task1_results as selection
from scripts import analyze_task2_results as generation
from tastybench.plan_analysis import plan_features
from tastybench.schemas import PlanRecord

SELECTOR_SLOTS = (
    "gpt_5_6_sol",
    "muse_spark_1_2",
    "muse_spark_1_3",
    "muse_wonder",
    "opus_5_5",
)
FILES = {f"data/{f}/{p}.jsonl" for f in selection.FAMILIES for p in selection.PLANNERS}
SCHEMA = "tastybench-scored-plans-v1"
KIMI_SELECTOR_SLOT = "kimi_k31_pro"
KIMI_SELECTOR_FILE = "replay_task1_kimi_k31_pro.jsonl"
TIERS = ("Low", "Medium", "High")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(blob):
    return [selection._json(line) for line in blob.split(b"\n") if line.strip()]


def _load_kimi_rankings(root, digest, decisions):
    path = root / KIMI_SELECTOR_FILE
    require(path.resolve() == path and path.is_file(), "invalid Kimi replay input path")
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == digest, "Kimi replay checksum mismatch")
    seen = set()
    for row in read_rows(blob):
        require(
            set(row) == {"family", "planner_id", "task_id", "plan_hashes", "ranking"},
            "unexpected Kimi replay row fields",
        )
        key = (row["family"], row["planner_id"], row["task_id"])
        require(
            key in decisions and key not in seen,
            "unexpected or duplicate Kimi replay group",
        )
        require(
            row["plan_hashes"] == decisions[key]["plan_hashes"],
            "Kimi replay plan hashes disagree",
        )
        ranking = row["ranking"]
        require(
            isinstance(ranking, list)
            and all(type(i) is int for i in ranking)
            and sorted(ranking) == list(range(5)),
            "invalid Kimi saved ranking",
        )
        decisions[key]["rankings"][KIMI_SELECTOR_SLOT] = ranking
        seen.add(key)
    require(seen == decisions.keys(), "missing Kimi replay groups")


def load(root):
    path = root / "replay_manifest.json"
    require(path.resolve() == path, "replay manifest cannot be a symlink")
    manifest = selection._json(path.read_bytes())
    require(
        manifest["schema"] == SCHEMA
        and set(manifest["files"]) == FILES | {"replay.jsonl"},
        "unexpected replay manifest",
    )
    contents = {}
    for name, digest in manifest["files"].items():
        path = root / name
        require(path.resolve() == path and path.is_file(), "invalid replay input path")
        contents[name] = path.read_bytes()
        require(
            hashlib.sha256(contents[name]).hexdigest() == digest,
            "replay input checksum mismatch",
        )
    groups = defaultdict(dict)
    for name in sorted(FILES):
        _, family, filename = name.split("/")
        planner = filename.removesuffix(".jsonl")
        for row in read_rows(contents[name]):
            reward = row.pop("normalized_reward")
            evidence = row.pop("reward_evidence")
            status = row.pop("execution_status")
            audit = row.pop("initial_audit")
            record = PlanRecord.model_validate(row)
            require(
                record.plan_hash == row["plan_hash"]
                and (record.family, record.planner_id) == (family, planner),
                "plan identity or hash disagrees with its shard",
            )
            require(
                type(reward) in (float, int)
                and math.isfinite(reward)
                and 0 <= reward <= 1,
                "invalid normalized score",
            )
            require(
                evidence
                in {
                    "measured",
                    "status_floor",
                    "submission_floor",
                    "grading_failure_zero",
                },
                "unknown reward evidence",
            )
            require(
                (evidence == "measured" or reward == 0)
                and (status == "completed") == (evidence != "status_floor"),
                "inconsistent reward evidence",
            )
            require(
                status
                in {"completed", "audit-excluded", "aborted-runtime-error"}
                | selection.FLOOR,
                "unknown execution status",
            )
            require(
                (status == "audit-excluded" and audit in {"infeasible", "safety_flag"})
                or (status != "audit-excluded" and audit == "feasible"),
                "inconsistent audit evidence",
            )
            group = groups[family, planner, record.task_id]
            require(record.idea_index not in group, "duplicate plan identity")
            group[record.idea_index] = (record, float(reward), evidence, status, audit)
    decisions = {}
    for row in read_rows(contents["replay.jsonl"]):
        require(
            set(row)
            == {
                "family",
                "planner_id",
                "task_id",
                "plan_hashes",
                "rankings",
                "approach_counts",
                "difficulty",
            },
            "unexpected replay row fields",
        )
        key = (row["family"], row["planner_id"], row["task_id"])
        require(
            key in groups and key not in decisions,
            "unexpected or duplicate replay group",
        )
        require(
            set(groups[key]) == set(range(5))
            and row["plan_hashes"] == [groups[key][i][0].plan_hash for i in range(5)],
            "replay does not bind all five plans",
        )
        require(
            set(row["rankings"]) == set(SELECTOR_SLOTS), "missing selector rankings"
        )
        require(
            set(row["approach_counts"]) == set(diversity.JUDGES)
            and all(
                type(k) is int and 1 <= k <= 5 for k in row["approach_counts"].values()
            ),
            "invalid judged approach counts",
        )
        require(
            row["difficulty"] in (TIERS if key[0] == "mlebench" else (None,)),
            "invalid MLE-bench difficulty tier",
        )
        decisions[key] = row
    require(decisions.keys() == groups.keys(), "missing replay groups")
    if "task1_selector_extensions" in manifest:
        extra = manifest["task1_selector_extensions"]
        require(
            isinstance(extra, dict) and set(extra) == {KIMI_SELECTOR_FILE},
            "unexpected Task 1 selector extension",
        )
        _load_kimi_rankings(root, extra[KIMI_SELECTOR_FILE], decisions)
    for family, (_, n) in generation.FAMILIES.items():
        sets = [
            {t for f, p, t in groups if (f, p) == (family, planner)}
            for planner in selection.PLANNERS
        ]
        require(
            all(tasks == sets[0] and len(tasks) == n for tasks in sets),
            "incomplete family population",
        )
    return groups, decisions


def task1(keys, groups, decisions):
    reports = {}
    slots = SELECTOR_SLOTS
    if KIMI_SELECTOR_SLOT in next(iter(decisions.values()))["rankings"]:
        slots = (*slots, KIMI_SELECTOR_SLOT)
    for slot in slots:
        results = {}
        for key in keys:
            ranking = decisions[key]["rankings"][slot]
            require(
                isinstance(ranking, list) and len(ranking) == 5, "invalid saved ranking"
            )
            truth = {i: row[1] for i, row in groups[key].items()}
            results[key] = selection._evaluate(
                {
                    "predicted_ranking": ranking,
                    "presentation_order": list(range(5)),
                    "picked_position": ranking[0],
                },
                truth,
                check_saved=False,
            )
        reports[selection.SELECTORS[slot]] = {
            "pooled": selection._summarize(list(results.values())),
            "by_planner": {
                label: selection._summarize(
                    [v for k, v in results.items() if k[1] == p]
                )
                for p, label in selection.PLANNERS.items()
            },
        }
    return reports


def _coverage(rows):
    statuses = Counter(row[3] for row in rows)
    evidence = Counter(row[2] for row in rows)
    audits = Counter(row[4] for row in rows)
    return {
        "n_initial_audit_passed": audits["feasible"],
        "n_initial_audit_excluded": len(rows) - audits["feasible"],
        "n_marked_completed": statuses["completed"],
        "n_completed_with_measured_reward": evidence["measured"],
        "n_grading_failure_zero_labels": evidence["grading_failure_zero"],
        "n_submission_failure_floor": evidence["submission_floor"],
        "n_post_audit_failure_floor": audits["feasible"] - statuses["completed"],
        "n_post_audit_timeout_floor": statuses["aborted-timeout"],
        "n_post_audit_other_failure_floor": audits["feasible"]
        - statuses["completed"]
        - statuses["aborted-timeout"],
        "n_failure_floor_total": evidence["status_floor"]
        + evidence["submission_floor"],
    }


def task2(keys, groups, decisions):
    metrics = {
        k: generation._problem(
            [
                (row[1], row[0].plan.proposed_method)
                for i, row in sorted(groups[k].items())
            ]
        )
        for k in keys
    }

    def means(selected):
        return {
            "mean_" + m: fmean(metrics[k][m] for k in selected)
            for m in generation.METRICS
        }

    def approaches(selected, judge):
        counts = Counter(decisions[k]["approach_counts"][judge] for k in selected)
        mean = sum(k * n for k, n in counts.items()) / len(selected)
        return {
            "n_groups": len(selected),
            "mean_k": mean,
            "mean_k_over_5": mean / 5,
            "histogram": {k: counts[k] for k in range(1, 6)},
        }

    rows = [row for k in keys for row in groups[k].values()]
    return {
        "mean_metrics": means(keys),
        "execution_coverage": _coverage(rows),
        "approach_diversity": {
            label: approaches(keys, judge) for judge, label in diversity.JUDGES.items()
        },
        "by_planner": {
            label: {
                **means(selected := [k for k in keys if k[1] == p]),
                "approach_diversity": {
                    jlabel: approaches(selected, judge)
                    for judge, jlabel in diversity.JUDGES.items()
                },
            }
            for p, label in selection.PLANNERS.items()
        },
    }


def _plan_summary(rows):
    features = [plan_features(row[0].plan) for row in rows]
    audits = Counter(row[4] for row in rows)
    return {
        "n_plans": len(rows),
        "feasible_pct": 100 * audits["feasible"] / len(rows),
        "median_total_words": median(f["total_words"] for f in features),
        "median_steps": median(f["n_steps"] for f in features),
        "audit_outcomes": dict(audits),
    }


def replay(root, task):
    groups, decisions = load(Path(root).resolve(strict=True))
    reduce = task1 if task == "1" else task2
    all_keys = sorted(groups)
    mle = [k for k in all_keys if k[0] == "mlebench"]
    incomplete_tasks = {
        (f, t)
        for (f, _, t), ideas in groups.items()
        if any(row[2] == "grading_failure_zero" for row in ideas.values())
    }
    clean = [k for k in mle if (k[0], k[2]) not in incomplete_tasks]
    report = {
        "task": task,
        "n_tasks": len({(f, t) for f, _, t in all_keys}),
        "n_groups": len(all_keys),
        "families": {
            f: reduce([k for k in all_keys if k[0] == f], groups, decisions)
            for f in selection.FAMILIES
        },
        "mlebench_by_difficulty": {
            tier: reduce(
                [k for k in mle if decisions[k]["difficulty"] == tier],
                groups,
                decisions,
            )
            for tier in TIERS
        },
        "complete_task_diagnostic": {
            "n_tasks_omitted": len(incomplete_tasks),
            "mlebench": reduce(clean, groups, decisions),
        },
    }
    if task == "2":
        report["plan_analysis"] = {
            f: {
                "overall": _plan_summary(
                    [row for k in all_keys if k[0] == f for row in groups[k].values()]
                ),
                "by_planner": {
                    label: _plan_summary(
                        [
                            row
                            for k in all_keys
                            if k[:2] == (f, slot)
                            for row in groups[k].values()
                        ]
                    )
                    for slot, label in selection.PLANNERS.items()
                },
            }
            for f in selection.FAMILIES
        }
        report["mlebench_plan_analysis_by_tier"] = {
            tier: {
                label: _plan_summary(
                    [
                        row
                        for k in mle
                        if k[1] == slot and decisions[k]["difficulty"] == tier
                        for row in groups[k].values()
                    ]
                )
                for slot, label in selection.PLANNERS.items()
            }
            for tier in TIERS
        }
        report["plan_analysis_by_task_and_planner"] = [
            {
                "family": k[0],
                "planner_id": k[1],
                "task_id": k[2],
                **_plan_summary(list(groups[k].values())),
            }
            for k in all_keys
        ]
        report["execution_coverage"] = _coverage(
            [row for ideas in groups.values() for row in ideas.values()]
        )
        report["pooled_approach_counts_by_planner"] = {
            label: dict(
                sorted(
                    Counter(
                        decisions[key]["approach_counts"][diversity.DEFAULT_JUDGE]
                        for key in all_keys
                        if key[1] == slot
                    ).items()
                )
            )
            for slot, label in selection.PLANNERS.items()
        }
        report["judge_count_agreement"] = diversity._count_agreement(
            {k: v["approach_counts"]["gpt_5_6_sol"] for k, v in decisions.items()},
            {k: v["approach_counts"]["muse_wonder"] for k, v in decisions.items()},
        )
    return report


def _table(title, headers, rows):
    widths = [max(map(len, column)) for column in zip(headers, *rows)]

    def line(cells):
        return "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(cells, widths))
        )

    return "\n".join(
        [title, line(headers), line(["-" * width for width in widths])]
        + [line(row) for row in rows]
    )


def format_tables(report):
    """Format comparable headline and difficulty tables from the replay report."""
    families = report["families"]
    order = ("airsbench", "mlgym", "mlebench")
    by_tier = report["mlebench_by_difficulty"]

    def cell(value, spec):
        return "—" if value is None else format(value, spec)

    if report["task"] == "1":
        selectors = list(families[order[0]])

        def group_count(scores):
            return scores[selectors[0]]["pooled"]["n_ok"]

        def metric(scores, selector, key):
            return scores[selector]["pooled"]["metrics"][key]["mean"]

        headline = _table(
            "Task 1 — Hit@1",
            ["Selector"]
            + [
                f"{selection.FAMILIES[f]} ({group_count(families[f])} groups)"
                for f in order
            ],
            [
                [name]
                + [cell(metric(families[f], name, "hit_at_1"), ".1%") for f in order]
                for name in selectors
            ]
            + [
                ["Tie-aware chance"]
                + [
                    cell(metric(families[f], selectors[0], "chance_hit_at_1"), ".1%")
                    for f in order
                ]
            ],
        )
        metrics = (
            ("Hit@1", "hit_at_1", ".1%"),
            ("Tie-aware chance", "chance_hit_at_1", ".1%"),
            ("Picked normalized reward", "picked_normalized_reward", ".3f"),
            ("Regret (lower is better)", "regret", ".3f"),
            ("Kendall’s τ-b", "kendall_tau", ".3f"),
            ("Spearman’s ρ", "spearman_rho", ".3f"),
            ("Pairwise agreement", "pairwise_agreement", ".1%"),
        )

        def tier_value(scores, key):
            values = [metric(scores, selector, key) for selector in selectors]
            defined = [value for value in values if value is not None]
            return fmean(defined) if defined else None

        n_planners = len(selection.PLANNERS)
        tier_sizes = {tier: group_count(by_tier[tier]) // n_planners for tier in TIERS}
    else:
        headline = _table(
            "Task 2 — Mean best-of-five normalized reward",
            ["Planner"]
            + [
                f"{selection.FAMILIES[f]} ({generation.FAMILIES[f][1]} tasks)"
                for f in order
            ],
            [
                [name]
                + [
                    cell(families[f]["by_planner"][name]["mean_max_of_n"], ".3f")
                    for f in order
                ]
                for name in selection.PLANNERS.values()
            ],
        )
        metrics = (
            ("Mean best-of-five reward", "mean_max_of_n", ".3f"),
            ("Mean-of-five reward", "mean_mean_of_n", ".3f"),
            ("Within-group reward std. dev.", "mean_stdev_of_n", ".3f"),
            ("Lexical method diversity", "mean_diversity_of_n", ".3f"),
            ("Completion after audit", "completion", ".1%"),
        )

        def tier_value(scores, key):
            if key != "completion":
                return scores["mean_metrics"][key]
            coverage = scores["execution_coverage"]
            n = coverage["n_initial_audit_passed"]
            return coverage["n_marked_completed"] / n if n else None

        judge = diversity.JUDGES[diversity.DEFAULT_JUDGE]
        tier_sizes = {
            tier: by_tier[tier]["approach_diversity"][judge]["n_groups"]
            // len(selection.PLANNERS)
            for tier in TIERS
        }

    difficulty = _table(
        "MLE-bench by task difficulty",
        ["Metric"] + [f"{tier} ({tier_sizes[tier]} tasks)" for tier in TIERS],
        [
            [label] + [cell(tier_value(by_tier[tier], key), spec) for tier in TIERS]
            for label, key, spec in metrics
        ],
    )
    return f"{headline}\n\n{difficulty}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--task", choices=("1", "2"), required=True)
    parser.add_argument(
        "--output", type=Path, help="Write the complete JSON report to a new file"
    )
    parser.add_argument(
        "--table", action="store_true", help="Print comparison tables to the terminal"
    )
    args = parser.parse_args(argv)
    if args.output is None and not args.table:
        parser.error("choose --output, --table, or both")
    report = replay(args.directory, args.task)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.table:
        print(format_tables(report))


if __name__ == "__main__":
    main()
