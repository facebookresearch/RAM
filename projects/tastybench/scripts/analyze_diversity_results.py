# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Read only three named approach-diversity scores, their fleets, prompt and scope.

Default exports are label-free aggregate JSON and plots. Per-idea free labels
are opt-in annotations, with an identity-only (NOT judged-content) join label.
No Plans, trials, rewards, judges, endpoints or source scoring script are read/run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from importlib.resources import files
from pathlib import Path

from tastybench.diversity import (
    PROMPT_FILENAME,
    PROMPT_VERSION,
    FleetIdentity,
    GroupDiversity,
    IdeaAnnotation,
    compare_source_aggregate,
    join_fleet,
    source_planner_summary,
    summarize_groups,
)

FAMILIES = {"mlgym": "MLGym", "airsbench": "AIRS-Bench", "mlebench": "MLE-bench"}
PLANNERS = {
    "gpt_5_6_sol": "GPT-5.6 Sol",
    "kimi_k3": "Kimi K3",
    "muse_spark_1_2": "Muse Spark 1.2",
    "muse_spark_1_3": "Muse Spark 1.3",
    "muse_wonder": "Muse Wonder",
}
DEFAULT_JUDGE = "gpt_5_6_sol"
JUDGES = {DEFAULT_JUDGE: "GPT-5.6 Sol", "muse_wonder": "Muse Wonder"}
SCORE_FILENAME = f"score_approach_diversity__{DEFAULT_JUDGE}__{PROMPT_VERSION}.json"
DEFAULT_SCOPE = Path(__file__).with_name("plan_scope.json")
COLORS = ("#3465A4", "#E69F00", "#009E73", "#56B4E9", "#CC79A7")
_MAX_INPUT_BYTES = 16 * 1024 * 1024
_RUN_FIELDS = {
    "run_dir",
    "family",
    "judge_slot",
    "judge_model_id",
    "prompt_version",
    "generated_utc",
    "tag",
    "n_groups",
    "n_ok",
    "per_group",
    "per_idea",
    "per_planner",
    "overall",
}


def strict_json(data):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def finite(value):
        raise ValueError("non-finite JSON constant")

    return json.loads(data, object_pairs_hook=unique, parse_constant=finite)


def _read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("analysis inputs must be regular nonsymlink files")
    if path.stat().st_size > _MAX_INPUT_BYTES:
        raise ValueError("analysis input exceeds bounded supported file size")
    return path.read_bytes()


def _paths(root, prompt, scope, judge=DEFAULT_JUDGE):
    if judge not in JUDGES:
        raise ValueError("unsupported diversity judge slot")
    root = Path(root).resolve(strict=True)
    inputs = {}
    for family in FAMILIES:
        directory = root / family
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(
                "named family directories must be immediate nonsymlink directories"
            )
        inputs[family + "/score.json"] = (
            directory / f"score_approach_diversity__{judge}__{PROMPT_VERSION}.json"
        )
        inputs[family + "/fleet.json"] = directory / "fleet_manifest.json"
    inputs["prompt"] = Path(prompt)
    inputs["scope"] = Path(scope)
    return inputs


def _scope(document):
    if (
        not isinstance(document, dict)
        or set(document) != {"schema_version", "name", "reason", "exclude_tasks"}
        or document["schema_version"] != "tastybench-plan-scope-v1"
    ):
        raise ValueError("scope must be an explicit named plan-scope-v1 declaration")
    if not all(
        type(document[key]) is str and document[key].strip()
        for key in ("name", "reason")
    ):
        raise ValueError("scope name and reason are required")
    exclusions = document["exclude_tasks"]
    if not isinstance(exclusions, dict) or set(exclusions) - set(FAMILIES):
        raise ValueError("scope exclusions must be family-qualified")
    for tasks in exclusions.values():
        if (
            not isinstance(tasks, list)
            or any(type(task) is not str or not task for task in tasks)
            or len(set(tasks)) != len(tasks)
        ):
            raise ValueError(
                "scope task exclusions must be unique nonempty identifiers"
            )
    return {family: set(exclusions.get(family, [])) for family in FAMILIES}


def _run(document, family, directory, judge=DEFAULT_JUDGE):
    if not isinstance(document, dict) or set(document) != _RUN_FIELDS:
        raise ValueError("unsupported diversity run fields")
    run_dir = document["run_dir"]
    generated = document["generated_utc"]
    if (
        not isinstance(run_dir, str)
        or not run_dir
        or not Path(run_dir).is_absolute()
        or Path(run_dir).resolve() != Path(directory).resolve()
    ):
        raise ValueError(
            "saved run_dir must match the exact selected family snapshot directory"
        )
    if not isinstance(generated, str) or not generated:
        raise ValueError(
            "saved generation timestamp must be a timezone-aware ISO string"
        )
    stamp = datetime.fromisoformat(generated.replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("saved generation timestamp must include a timezone")
    if (
        document["family"] != family
        or document["tag"] != ""
        or document["judge_slot"] != judge
        or document["prompt_version"] != PROMPT_VERSION
    ):
        raise ValueError(
            "saved family/judge/prompt protocol disagrees with named snapshot"
        )
    if (
        not isinstance(document["judge_model_id"], str)
        or not document["judge_model_id"]
    ):
        raise ValueError("judge model identity is required for snapshot consistency")
    groups = [GroupDiversity.model_validate(row) for row in document["per_group"]]
    if any(group.split_axes is None for group in groups):
        raise ValueError("v3 saved groups must include split_axes")
    annotations = [IdeaAnnotation.model_validate(row) for row in document["per_idea"]]
    summary = summarize_groups(groups)
    compare_source_aggregate(summary["n_groups_total"], document["n_groups"])
    compare_source_aggregate(summary["n_ok"], document["n_ok"])
    compare_source_aggregate(source_planner_summary(groups), document["per_planner"])
    compare_source_aggregate(
        {
            key: summary[key]
            for key in (
                "mean_approach_diversity_of_n",
                "mean_n_distinct_approaches",
                "outcomes",
            )
        },
        document["overall"],
    )
    return groups, annotations


def _fleet(document, family):
    if not isinstance(document, dict) or not isinstance(document.get("records"), list):
        raise ValueError("fleet must contain a records list")
    if any(document.get(key) not in (None, family) for key in ("family", "benchmark")):
        raise ValueError("fleet family disagrees with trusted family directory")
    # Read just identity fields, never outcome/reward/status/Plan/trial metadata.
    identities = [
        FleetIdentity.model_validate(
            {key: row[key] for key in FleetIdentity.model_fields}
        )
        for row in document["records"]
    ]
    by_planner = defaultdict(set)
    candidates = defaultdict(set)
    for row in identities:
        if row.planner_slot not in PLANNERS:
            raise ValueError(
                "unrecognized planner; review display labels before analysis"
            )
        by_planner[row.planner_slot].add(row.task_id)
        candidates[(row.planner_slot, row.task_id)].add(row.idea_index)
    task_sets = [by_planner[planner] for planner in PLANNERS]
    if not task_sets[0] or any(tasks != task_sets[0] for tasks in task_sets):
        raise ValueError(
            "fleet must contain all five planner arms on the same nonempty task set"
        )
    if any(len(ids) != 5 for ids in candidates.values()):
        raise ValueError(
            "this saved-run adapter expects five nominal ideas per planner/task"
        )
    return identities


def verify_sources(root, *, prompt, scope, expected_hashes, judge=DEFAULT_JUDGE):
    for key, path in _paths(root, prompt, scope, judge).items():
        if hashlib.sha256(_read(path)).hexdigest() != expected_hashes[key]:
            raise ValueError(
                "analysis input changed during read/render; snapshot is not immutable"
            )


def analyze(root, *, prompt, scope=DEFAULT_SCOPE, judge=DEFAULT_JUDGE):
    """Validate complete sources BEFORE scope selection; return aggregates+annotations."""
    paths = _paths(root, prompt, scope, judge)
    contents = {key: _read(path) for key, path in paths.items()}
    hashes = {key: hashlib.sha256(value).hexdigest() for key, value in contents.items()}
    exclusions = _scope(strict_json(contents["scope"]))
    reports, annotations, protocol = {}, [], set()
    for family in FAMILIES:
        source = strict_json(contents[family + "/score.json"])
        groups, ideas = _run(
            source, family, paths[family + "/score.json"].parent, judge
        )
        protocol.add(
            (source["judge_slot"], source["judge_model_id"], source["prompt_version"])
        )
        fleet = _fleet(strict_json(contents[family + "/fleet.json"]), family)
        joined = join_fleet(family, groups, ideas, fleet)
        retained = [
            group for group in groups if group.task_id not in exclusions[family]
        ]
        if not retained:
            raise ValueError("scope empties a diversity family")
        selected_tasks = {group.task_id for group in retained}
        observed_tasks = {group.task_id for group in groups}
        reports[family] = {
            "family": FAMILIES[family],
            "n_tasks": len(selected_tasks),
            "source_n_tasks": len(observed_tasks),
            "source_n_groups": len(groups),
            "source_n_annotations": len(ideas),
            "scope_requested_exclusions": len(exclusions[family]),
            "scope_matched_exclusions": len(observed_tasks & exclusions[family]),
            "selected": summarize_groups(retained),
            "by_planner": [
                {
                    "planner": label,
                    **summarize_groups(
                        [row for row in retained if row.planner_slot == planner]
                    ),
                }
                for planner, label in PLANNERS.items()
            ],
        }
        snapshot = {
            "judge": JUDGES[judge],
            "prompt_version": PROMPT_VERSION,
            "observed_prompt_sha256": hashes["prompt"],
            "source_score_sha256": hashes[family + "/score.json"],
            "source_fleet_sha256": hashes[family + "/fleet.json"],
            "scope_sha256": hashes["scope"],
            "source_generated_utc": source["generated_utc"],
            "judged_plan_hash_available": False,
            "judged_prompt_payload_hash_available": False,
        }
        annotations.extend(
            {**row, "snapshot": snapshot}
            for row in joined
            if row["task_id"] in selected_tasks
        )
    if len(protocol) != 1:
        raise ValueError("cannot combine mixed diversity judges/models/prompt versions")
    summary = {
        "schema_version": "tastybench-approach-diversity-analysis-v1",
        "metric": "approach_diversity_of_n = K / len(judged_indices)",
        "weighting": "equal successful planner-task group weight within each family/planner; no cross-family pooled mean",
        "judge": JUDGES[judge],
        "prompt_version": PROMPT_VERSION,
        "source_hashes": hashes,
        "inventory_sha256": hashlib.sha256(
            json.dumps(hashes, sort_keys=True).encode()
        ).hexdigest(),
        "binding_level": "identity_only",
        "judged_plan_content_verified": False,
        "label_semantics": "free-text descriptors and cluster_index are group-local; no controlled taxonomy or cross-task label pooling",
        "scope": {
            "name": strict_json(contents["scope"])["name"],
            "sha256": hashes["scope"],
        },
        "families": reports,
        "totals": {
            "n_tasks": sum(row["n_tasks"] for row in reports.values()),
            "n_groups": sum(
                row["selected"]["n_groups_total"] for row in reports.values()
            ),
            "n_ok": sum(row["selected"]["n_ok"] for row in reports.values()),
            "n_annotations": len(annotations),
        },
        "limitations": [
            "Saved diversity outputs do not bind judged Plan contents or exact prompt payloads; fleet Plan hashes are observed join evidence only.",
            "The observed prompt-file hash does not prove the bytes used by the saved judge pass.",
            "Source context may fall back to the first idea's author restatement; original instruction provenance is not established.",
            "Descriptive approach partitions are distinct from Task 2 lexical method-embedding diversity and reward stdev; no reward correlation, CIs or superiority claim is computed.",
        ],
    }
    # Pool COUNTS only, weighted by the actual successful task-group population;
    # never pool label strings or present the pool as a mean of families.
    summary["pooled_group_counts"] = {
        "composition": "sum of successful planner-task groups across families; not independent of family panels",
        "by_planner": [
            {
                "planner": label,
                "n_ok": sum(
                    reports[family]["by_planner"][index]["n_ok"] for family in FAMILIES
                ),
                "n_groups_total": sum(
                    reports[family]["by_planner"][index]["n_groups_total"]
                    for family in FAMILIES
                ),
                "family_n_ok": {
                    FAMILIES[family]: reports[family]["by_planner"][index]["n_ok"]
                    for family in FAMILIES
                },
                "k_histogram": {
                    str(k): sum(
                        reports[family]["by_planner"][index]["k_histogram"].get(
                            str(k), 0
                        )
                        for family in FAMILIES
                    )
                    for k in range(1, 6)
                },
            }
            for index, label in enumerate(PLANNERS.values())
        ],
    }
    for family in reports.values():
        for row in family["by_planner"]:
            if (
                set(row["k_histogram"]) != {str(k) for k in range(1, 6)}
                or sum(row["k_histogram"].values()) != row["n_ok"]
            ):
                raise ValueError(
                    "this snapshot count plot requires K bins 1..5 summing to successful groups"
                )
    for row in summary["pooled_group_counts"]["by_planner"]:
        if sum(row["k_histogram"].values()) != row["n_ok"]:
            raise ValueError(
                "pooled approach count bins disagree with group population"
            )
    verify_sources(
        root, prompt=prompt, scope=scope, expected_hashes=hashes, judge=judge
    )
    return summary, annotations


def count_agreement(reference, compared):
    """Compare K on identical, fully judged idea sets; never export labels or IDs."""

    def counts(annotations):
        groups = defaultdict(dict)
        for row in annotations:
            key = row["family"], row["planner_slot"], row["task_id"]
            idea = row["idea_index"]
            if idea in groups[key]:
                raise ValueError("duplicate diversity annotation")
            groups[key][idea] = (row["plan_hash"], row["cluster_index"])
        if not groups or any(set(items) != set(range(5)) for items in groups.values()):
            raise ValueError("count agreement requires five judged ideas per group")
        return (
            {
                key: {i: value[0] for i, value in rows.items()}
                for key, rows in groups.items()
            },
            {key: len({v[1] for v in rows.values()}) for key, rows in groups.items()},
        )

    left_identity, left = counts(reference)
    right_identity, right = counts(compared)
    if left_identity != right_identity:
        raise ValueError("diversity passes do not cover the same fleet ideas")
    return _count_agreement(left, right)


def _count_agreement(left, right):
    pairs = Counter((left[key], right[key]) for key in left)
    n = len(left)

    def kappa(distance):
        a, b = Counter(left.values()), Counter(right.values())
        observed = sum(n_pair * distance(x, y) for (x, y), n_pair in pairs.items()) / n
        expected = (
            sum(nx * ny * distance(x, y) for x, nx in a.items() for y, ny in b.items())
            / n**2
        )
        return 1 - observed / expected if expected else None

    return {
        "n_groups": n,
        "n_exact": sum(v for (x, y), v in pairs.items() if x == y),
        "n_within_one": sum(v for (x, y), v in pairs.items() if abs(x - y) <= 1),
        "mean_reference_k": sum(left.values()) / n,
        "mean_compared_k": sum(right.values()) / n,
        "kappa": kappa(lambda x, y: x != y),
        "quadratic_weighted_kappa": kappa(lambda x, y: (x - y) ** 2),
        "count_pairs": [[x, y, pairs[x, y]] for x in range(1, 6) for y in range(1, 6)],
    }


def render(summary, output_dir):
    """Optional Matplotlib figures; category counts do not pool free-text labels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for column, family in enumerate(FAMILIES):
        report = summary["families"][family]
        for row, (metric, title, limit) in enumerate(
            [
                ("mean_n_distinct_approaches", "Mean distinct approaches K", 5),
                ("mean_approach_diversity_of_n", "Mean approach ratio K / judged N", 1),
            ]
        ):
            ax = axes[row, column]
            values = [data[metric] for data in report["by_planner"]]
            x = list(range(len(values)))
            bars = ax.bar(x, [value or 0 for value in values], color=COLORS)
            ax.set_ylim(0, limit + limit * 0.14)
            ax.set_title(report["family"] + " — " + title)
            ax.set_xticks(
                x,
                [data["planner"].replace("Muse ", "") for data in report["by_planner"]],
                rotation=25,
                ha="right",
            )
            for bar, data, value in zip(bars, report["by_planner"], values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + limit * 0.025,
                    "undefined" if value is None else f"{value:.2f}\nn={data['n_ok']}",
                    ha="center",
                    fontsize=9,
                )
    fig.suptitle(
        f"Judge-partitioned approach diversity — {summary['judge']} · {summary['prompt_version'].rsplit('_', 1)[-1]}"
    )
    paths = []
    for extension in ("png", "svg"):
        path = output_dir / ("approach_diversity_means." + extension)
        fig.savefig(path, dpi=180)
        paths.append(path)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    panels = [
        (
            summary["families"][family]["family"],
            summary["families"][family]["by_planner"],
        )
        for family in FAMILIES
    ]
    panels.append(
        ("Pooled — task-group counts", summary["pooled_group_counts"]["by_planner"])
    )
    for ax, (title, rows) in zip(axes.flat, panels):
        for index, (row, color) in enumerate(zip(rows, COLORS)):
            counts = [row["k_histogram"][str(k)] for k in range(1, 6)]
            if (
                any(type(count) is not int or count < 0 for count in counts)
                or sum(counts) != row["n_ok"]
            ):
                raise ValueError("K count plot population mismatch")
            offset = (index - 2) * 0.15
            ax.bar(
                [k + offset for k in range(1, 6)],
                counts,
                width=0.145,
                color=color,
                label=f"{row['planner']} (n={row['n_ok']})",
            )
        ax.set_title(title)
        ax.set_xlabel("Distinct approaches K")
        ax.set_ylabel("Number of successful judged groups")
        ax.set_xticks(range(1, 6))
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Approach diversity by prompt source and pooled — raw group counts, colors are source planners"
    )
    fig.supxlabel(
        "Pooled panel sums the same family groups (not an independent replicate or a mean of families); failures stay in coverage.",
        fontsize=10,
    )
    for extension in ("png", "svg"):
        path = output_dir / ("approach_diversity_distribution." + extension)
        fig.savefig(path, dpi=180)
        paths.append(path)
    plt.close(fig)
    # Matplotlib leaves trailing blanks in multiline SVG path attributes.
    for path in paths:
        if path.suffix == ".svg":
            path.write_text(
                "\n".join(
                    line.rstrip()
                    for line in path.read_text(encoding="utf-8").splitlines()
                )
                + "\n",
                encoding="utf-8",
            )
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--prompt",
        type=Path,
        default=Path(
            str(files("tastybench").joinpath("prompt_templates", PROMPT_FILENAME))
        ),
    )
    parser.add_argument("--scope", type=Path, default=DEFAULT_SCOPE)
    parser.add_argument("--judge", choices=JUDGES, default=DEFAULT_JUDGE)
    parser.add_argument(
        "--compare-judge",
        choices=JUDGES,
        help="Reference judge for matched cluster-count agreement",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--annotations-output",
        action="store_true",
        help="Explicitly export group-local free labels as identity-only per-idea annotations",
    )
    args = parser.parse_args(argv)
    output = args.output_dir.absolute()
    roots = [
        args.run_dir.resolve(),
        args.prompt.resolve().parent,
        args.scope.resolve().parent,
    ]
    if (
        output.exists()
        or output.is_symlink()
        or any(output.resolve().is_relative_to(root) for root in roots)
    ):
        parser.error("output must be a NEW directory outside all input trees")
    if args.compare_judge == args.judge:
        parser.error("choose different judges for count agreement")
    summary, annotations = analyze(
        args.run_dir, prompt=args.prompt, scope=args.scope, judge=args.judge
    )
    if args.compare_judge:
        reference, reference_annotations = analyze(
            args.run_dir, prompt=args.prompt, scope=args.scope, judge=args.compare_judge
        )
        if (
            reference["totals"]["n_groups"] != reference["totals"]["n_ok"]
            or summary["totals"]["n_groups"] != summary["totals"]["n_ok"]
        ):
            raise ValueError("count agreement requires complete judge coverage")
        summary["count_agreement"] = {
            "reference_judge": reference["judge"],
            "reference_inventory_sha256": reference["inventory_sha256"],
            **count_agreement(reference_annotations, annotations),
        }
        verify_sources(
            args.run_dir,
            prompt=args.prompt,
            scope=args.scope,
            judge=args.compare_judge,
            expected_hashes=reference["source_hashes"],
        )
    output.mkdir(parents=True, exist_ok=False)
    render(summary, output)
    verify_sources(
        args.run_dir,
        prompt=args.prompt,
        scope=args.scope,
        expected_hashes=summary["source_hashes"],
        judge=args.judge,
    )
    with (output / "approach_diversity_summary.json").open(
        "x", encoding="utf-8"
    ) as stream:
        stream.write(
            json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    if args.annotations_output:
        with (output / "approach_diversity_annotations.jsonl").open(
            "x", encoding="utf-8"
        ) as stream:
            stream.writelines(
                json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
                for row in annotations
            )
    print(json.dumps(summary["totals"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
