# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Audit and plot a Group A Task 1 snapshot without reading plans or trials.

Use only selector-specific score JSON and its family fleet manifest. Export
aggregates and coverage, not input paths, task IDs, error text or model aliases.
This adapter validates the research v2 pairwise-structured, canonical-order protocol,
by projecting the pairwise configuration from the declared score file.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from tastybench.scoring.task1_ranking import random_selection_baselines

FAMILIES = {"airsbench": "AIRS-Bench", "mlgym": "MLGym", "mlebench": "MLE-bench"}
PLANNERS = {
    "gpt_5_6_sol": "GPT-5.6 Sol",
    "kimi_k3": "Kimi K3",
    "muse_spark_1_2": "Muse Spark 1.2",
    "muse_spark_1_3": "Muse Spark 1.3",
    "muse_wonder": "Muse Wonder",
}
SELECTORS = {
    "gpt_5_6_sol": "GPT-5.6 Sol",
    "muse_wonder": "Muse Wonder",
    "muse_spark_1_2": "Muse Spark 1.2",
    "muse_spark_1_3": "Muse Spark 1.3",
    "kimi_k31_pro": "Kimi-K3.1-Pro",
    "opus_5_5": "Opus 5.5",
}
CONFIG = "pairwise-structured"
SWEEP_CONFIGS = {
    f"{format_}-{prompt}"
    for format_ in ("top1", "listwise", "pairwise")
    for prompt in ("bare", "structured")
}
METRICS = (
    "hit_at_1",
    "picked_normalized_reward",
    "regret",
    "kendall_tau",
    "spearman_rho",
    "pairwise_agreement",
)
CHANCE = "chance_hit_at_1"
# The saved regret independently checks the chosen reward: best minus pick.
# Ground truth comes directly from the exact joined fleet manifest.
STORED_ROW = tuple(metric for metric in METRICS if metric != "picked_normalized_reward")
STORED_AGG = {
    "hit_at_1": "hit_at_1_rate_by_planner",
    "regret": "mean_regret_by_planner",
    "kendall_tau": "mean_kendall_tau_by_planner",
}
FLOOR = {
    "aborted-non-compliant",
    "aborted-taxonomy-gap",
    "aborted-infeasible",
    "aborted-safety-flag",
    "aborted-timeout",
}


def _json(contents):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def no_constants(_):
        raise ValueError("non-finite JSON constant")

    return json.loads(contents, object_pairs_hook=unique, parse_constant=no_constants)


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _equal(left, right):
    return (
        left is right
        if left is None or right is None
        else (
            _number(left)
            and _number(right)
            and math.isclose(left, right, rel_tol=0, abs_tol=1e-12)
        )
    )


def _eligible_score(row):
    status = row["outcome"]
    if status == "completed":
        reward = row.get("normalized_reward")
        if reward is None and row.get("raw_metric_value") is None:
            reward = 0.0
    elif status == "audit-excluded":
        audit = row.get("audit_outcome")
        if audit not in ("infeasible", "safety_flag", "auditor_error"):
            raise ValueError("ambiguous audit exclusion")
        reward = None if audit == "auditor_error" else 0.0
    elif status in FLOOR:
        reward = 0.0
    elif status in {"aborted-runtime-error", "launch-error"}:
        steps = row.get("n_executor_steps")
        if steps is not None and (type(steps) is not int or steps < 0):
            raise ValueError("invalid executor step count")
        reward = 0.0 if steps else None
    else:
        raise ValueError("unknown fleet outcome")
    if not _number(reward) or not 0 <= reward <= 1:
        raise ValueError(
            "Group A must have a finite normalized outcome or policy floor for every candidate"
        )
    return reward


def _fleet(data):
    groups = defaultdict(dict)
    for row in data["records"]:
        planner, task, idea = (
            row[k] for k in ("planner_slot", "task_id", "idea_index")
        )
        if (
            planner not in PLANNERS
            or not isinstance(task, str)
            or not task
            or type(idea) is not int
        ):
            raise ValueError("invalid fleet planner/task/idea identity")
        group = groups[planner, task]
        if idea in group:
            raise ValueError("duplicate fleet candidate")
        group[idea] = _eligible_score(row)
    task_sets = [{task for p, task in groups if p == planner} for planner in PLANNERS]
    if not task_sets[0] or any(tasks != task_sets[0] for tasks in task_sets[1:]):
        raise ValueError(
            "Group A must contain all planners on the same nonempty task set"
        )
    if any(set(truth) != set(range(5)) for truth in groups.values()):
        raise ValueError("Group A must contain five candidates per planner/task")
    return groups, len(task_sets[0])


def _evaluate(row, truth, *, check_saved=True):
    ranking = row["predicted_ranking"]
    if (
        not all(type(i) is int for i in ranking)
        or sorted(ranking) != list(range(5))
        or row["presentation_order"] != list(range(5))
        or type(row["picked_position"]) is not int
        or row["picked_position"] != ranking[0]
    ):
        raise ValueError("invalid canonical order, ranking, or picked position")
    ordered = [truth[i] for i in ranking]
    best, picked = max(ordered), ordered[0]
    wins = sum(a > b for a, b in itertools.combinations(ordered, 2))
    losses = sum(a < b for a, b in itertools.combinations(ordered, 2))
    pairs = wins + losses
    if pairs:
        ranks = [
            sum(a > b for b in ordered) + (1 + ordered.count(a)) / 2 for a in ordered
        ]
        rho = statistics.correlation(range(5, 0, -1), ranks)
    else:
        rho = None
    result = {
        "hit_at_1": int(picked == best),
        CHANCE: ordered.count(best) / 5,
        "picked_normalized_reward": picked,
        "regret": best - picked,
        "kendall_tau": (wins - losses) / math.sqrt(10 * pairs) if pairs else None,
        "spearman_rho": rho,
        "pairwise_agreement": wins / pairs if pairs else None,
        "all_tied": not pairs,
        "unique_top": ordered.count(best) == 1,
        "picked_position": ranking[0],
        "random_baselines": random_selection_baselines(ordered),
    }
    if check_saved and any(not _equal(result[key], row[key]) for key in STORED_ROW):
        raise ValueError("stored row metrics disagree with recomputation")
    return result


def _estimate(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return {"mean": statistics.fmean(values) if values else None, "n": len(values)}


def _summarize(rows):
    varying = [r for r in rows if not r["all_tied"]]
    unique = [r for r in rows if r["unique_top"]]
    return {
        "n_ok": len(rows),
        "n_all_tied": len(rows) - len(varying),
        "n_unique_top": len(unique),
        "metrics": {key: _estimate(rows, key) for key in (*METRICS, CHANCE)},
        "random_baselines": {
            key: _estimate(
                [row["random_baselines"] for row in rows if row[key] is not None], key
            )
            for key in METRICS
        },
        "non_all_tied": {key: _estimate(varying, key) for key in ("hit_at_1", CHANCE)},
        "unique_top_hit_at_1": _estimate(unique, "hit_at_1"),
        "picked_position_counts": [
            sum(row["picked_position"] == i for row in rows) for i in range(5)
        ],
        "n_multi_order_groups": 0,
        "pick_flip_rate": None,
    }


def _pairwise_slice(data):
    """Project the shared protocol without claiming to verify the other metrics."""
    configs = set(data["aggregates"])
    if configs not in ({CONFIG}, SWEEP_CONFIGS):
        raise ValueError("unsupported selector configuration inventory")
    if {row["config"] for row in data["per_group"]} - configs:
        raise ValueError("selector row configuration is not declared in aggregates")
    return {
        **data,
        "aggregates": {CONFIG: data["aggregates"][CONFIG]},
        "per_group": [row for row in data["per_group"] if row["config"] == CONFIG],
    }


def _selector(data, groups, slot):
    if (
        data["selector_slot"] != slot
        or type(data["n_orders"]) is not int
        or data["n_orders"] != 1
        or type(data["order_seed"]) is not int
        or data["order_seed"] != 0
        or data["selector_prompt_variant"] != "v2"
        or set(data["aggregates"]) != {CONFIG}
    ):
        raise ValueError("unsupported selector slot, order settings or prompt protocol")
    agg = data["aggregates"][CONFIG]
    if (agg["format"], agg["prompt"]) != ("pairwise", "structured"):
        raise ValueError("unexpected aggregate protocol")
    seen, good, errors = set(), {}, Counter()
    for row in data["per_group"]:
        key = row["planner_slot"], row["task_id"]
        if key in seen or key not in groups:
            raise ValueError("duplicate or unknown selector group")
        seen.add(key)
        if (
            row["config"],
            row["selector_prompt_variant"],
            row["order_index"],
            row["n_ideas"],
        ) != (CONFIG, "v2", 0, 5):
            raise ValueError("selector row settings disagree with snapshot protocol")
        if row["outcome"] == "ok":
            good[key] = _evaluate(row, groups[key])
        elif (
            row["outcome"] == "selector_error"
            and not row["predicted_ranking"]
            and all(row[k] is None for k in STORED_ROW)
        ):
            errors[key[0]] += 1
        else:
            raise ValueError(
                "unexpected selector outcome or metrics on failed selection"
            )
    # A score file may have explicit selector errors or omit unevaluated groups.
    # Both count against coverage, not as artificial zero scores.
    per_planner = []
    for planner, label in PLANNERS.items():
        n_expected = sum(p == planner for p, _ in groups)
        n_observed = sum(p == planner for p, _ in seen)
        results = [val for (p, _), val in good.items() if p == planner]
        out = _summarize(results)
        stored_pos = agg["picked_position_counts_by_planner"].get(planner, {})
        if (
            agg["n_groups_by_planner"].get(planner, 0) != len(results)
            or agg["n_multi_order_groups_by_planner"].get(planner, 0) != 0
            or planner in agg["pick_flip_rate_by_planner"]
            or stored_pos
            != {str(i): n for i, n in enumerate(out["picked_position_counts"]) if n}
            or any(
                not _equal(out["metrics"][k]["mean"], agg[field].get(planner))
                for k, field in STORED_AGG.items()
            )
        ):
            raise ValueError("stored planner aggregate disagrees with recomputation")
        per_planner.append(
            {
                "planner": label,
                "n_expected": n_expected,
                "n_observed": n_observed,
                "n_selector_error": errors[planner],
                "n_missing": n_expected - n_observed,
                **out,
            }
        )
    return per_planner, good


def _inventory(root, selectors=None, family_selectors=(), selector_subdirs=None):
    selector_subdirs = selector_subdirs or {}
    found = {}
    for family in FAMILIES:
        directory = root / family
        if directory.resolve() != directory or not directory.is_dir():
            raise ValueError(
                "each named family must be an immediate directory, not a symlink"
            )
        extra = tuple(slot for slug, slot in family_selectors if slug == family)
        if selectors is None and not family_selectors:
            scores = tuple(sorted(directory.glob("score_task1__*.json")))
        else:
            scores = tuple(
                directory / selector_subdirs.get(slot, "") / f"score_task1__{slot}.json"
                for slot in sorted((*selectors, *extra))
            )
            if any(not path.is_file() for path in scores):
                raise ValueError("a requested selector score file is missing")
        for path in scores:
            if path.parent.resolve() != path.parent or path.resolve() != path:
                raise ValueError("expected non-symlink selector score paths")
            if path.stem.removeprefix("score_task1__") not in SELECTORS:
                raise ValueError(
                    "unrecognized selector file; review display labels and scope first"
                )
        found[family] = (directory / "fleet_manifest.json", *scores)
    return found


def _matches_fleet_pointer(value, fleet):
    if not isinstance(value, str) or not value:
        return False
    pointer = Path(value)
    if pointer.is_absolute():
        return pointer.resolve() == fleet
    # Some score writers store the path relative to the research project root.
    # Match only the exact runs/<snapshot>/<family>/fleet_manifest.json shape.
    runs = fleet.parents[2]
    return runs.name == "runs" and value == fleet.relative_to(runs.parent).as_posix()


def _cli_transport(data, slot):
    if "cli_transport" not in data:
        return {}
    metadata = data["cli_transport"]
    if (
        slot != "opus_5_5"
        or not isinstance(metadata, dict)
        or metadata.get("binary") != "claude"
        or metadata.get("system_prompt") != "You are a helpful assistant."
        or type(metadata.get("safe_mode")) is not bool
        or not isinstance(metadata.get("disallowed_tools"), list)
        or not all(isinstance(tool, str) for tool in metadata["disallowed_tools"])
        or not isinstance(metadata.get("stats"), dict)
    ):
        raise ValueError("unexpected selector transport metadata")
    stats = {
        k: metadata["stats"][k] for k in ("calls", "json_repaired", "retried_calls")
    }
    if (
        not all(type(v) is int and v >= 0 for v in stats.values())
        or not stats["calls"]
        or max(stats["json_repaired"], stats["retried_calls"]) > stats["calls"]
    ):
        raise ValueError("invalid CLI call counters")
    return {
        "cli_transport": {
            "transport": "Claude CLI",
            "system_prompt": "You are a helpful assistant.",
            "safe_mode": metadata["safe_mode"],
            "n_disallowed_tools": len(set(metadata["disallowed_tools"])),
            "stats": stats,
        }
    }


def analyze(root, *, selectors=None, family_selectors=(), selector_subdirs=()):
    selector_subdirs = tuple(selector_subdirs)
    subdirectories = dict(selector_subdirs)
    if len(selector_subdirs) != len(subdirectories) or any(
        slot not in (selectors or ())
        or name in {".", ".."}
        or not name
        or not all(c.isascii() and (c.isalnum() or c in "_.-") for c in name)
        for slot, name in subdirectories.items()
    ):
        raise ValueError(
            "selector subdirectory requires an explicit common slot and a single directory name"
        )
    family_selectors = tuple(family_selectors)
    if family_selectors and selectors is None:
        raise ValueError("family selectors require an explicit common selector roster")
    if selectors is not None:
        selectors = tuple(selectors)
        if (
            not selectors
            or len(set(selectors)) != len(selectors)
            or set(selectors) - SELECTORS.keys()
        ):
            raise ValueError("expected distinct supported selector slots")
    if len(set(family_selectors)) != len(family_selectors) or any(
        family not in FAMILIES or slot not in SELECTORS or slot in (selectors or ())
        for family, slot in family_selectors
    ):
        raise ValueError(
            "expected distinct FAMILY=SLOT additions outside the common roster"
        )
    root = Path(root).resolve(strict=True)
    inventory = _inventory(root, selectors, family_selectors, subdirectories)
    inputs = {}
    for path in itertools.chain.from_iterable(inventory.values()):
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected a regular, non-symlink score/fleet file")
        inputs[path] = path.read_bytes()
    reports = {}
    for family, (fleet, *scores) in inventory.items():
        groups, n_tasks = _fleet(_json(inputs[fleet]))
        good = {}
        selector_rows = {}
        for path in scores:
            slot = path.stem.removeprefix("score_task1__")
            data = _json(inputs[path])
            if not _matches_fleet_pointer(data["fleet_manifest_path"], fleet):
                raise ValueError(
                    "score file does not reference the matching fleet manifest"
                )
            checked = _pairwise_slice(data)
            planner_rows, good[slot] = _selector(checked, groups, slot)
            selector_rows[slot] = {
                "selector": SELECTORS[slot],
                "score_sha256": hashlib.sha256(inputs[path]).hexdigest(),
                "source_configurations": sorted(data["aggregates"]),
                "n_expected": len(groups),
                "n_ok": len(good[slot]),
                "n_observed": sum(row["n_observed"] for row in planner_rows),
                "n_selector_error": sum(
                    row["n_selector_error"] for row in planner_rows
                ),
                "coverage": "complete" if len(good[slot]) == len(groups) else "partial",
                "by_planner": planner_rows,
                **_cli_transport(data, slot),
            }
        matched = []
        if len(good) > 1:
            common = set.intersection(*(set(rows) for rows in good.values()))
            for planner, label in PLANNERS.items():
                keys = sorted(k for k in common if k[0] == planner)
                matched.append(
                    {
                        "planner": label,
                        "n_common": len(keys),
                        "selectors": [
                            {
                                "selector": SELECTORS[slot],
                                **_summarize([rows[k] for k in keys]),
                            }
                            for slot, rows in good.items()
                        ],
                    }
                )
        reports[family] = {
            "family": FAMILIES[family],
            "n_tasks": n_tasks,
            "n_expected_groups": len(groups),
            "n_all_tied_groups": sum(
                len(set(t.values())) == 1 for t in groups.values()
            ),
            "n_unique_top_groups": sum(
                list(t.values()).count(max(t.values())) == 1 for t in groups.values()
            ),
            "fleet_sha256": hashlib.sha256(inputs[fleet]).hexdigest(),
            "selectors": [
                selector_rows[slot] for slot in SELECTORS if slot in selector_rows
            ],
            "matched_successful_subset": matched,
        }
    if _inventory(
        root, selectors, family_selectors, subdirectories
    ) != inventory or any(
        path.is_symlink() or path.read_bytes() != prior
        for path, prior in inputs.items()
    ):
        raise ValueError(
            "input files or inventory changed during audit; use a stable snapshot"
        )
    return {
        "schema_version": "tastybench-task1-analysis-v1",
        "axis": "normalized_reward",
        **(
            {"selector_scope": [SELECTORS[slot] for slot in selectors]}
            if selectors is not None
            else {}
        ),
        **(
            {
                "family_selector_additions": {
                    family: [
                        SELECTORS[slot]
                        for slug, slot in family_selectors
                        if slug == family
                    ]
                    for family in FAMILIES
                    if any(slug == family for slug, _ in family_selectors)
                }
            }
            if family_selectors
            else {}
        ),
        "population": "Group A: all five generated ideas have scores on the same tasks for every planner, within each family",
        "config": CONFIG,
        "prompt_variant": "v2",
        "n_orders": 1,
        "order_seed": 0,
        "order_policy": "One canonical presentation order per group, with both orientations per pair. Pick-flip rate is undefined.",
        "chance_definition": "Mean fraction of generated ideas tied for maximum reward on the same successful groups",
        "random_baseline_policy": "Exact expectations for a uniform pick or permutation on the same groups as each metric",
        "denominator_policy": "Hit, chance, picked reward and regret use successful selections; ranking metrics exclude all-tied groups. Failed and missing selections count only against coverage.",
        "n_tasks": sum(r["n_tasks"] for r in reports.values()),
        "n_expected_groups_per_selector": sum(
            r["n_expected_groups"] for r in reports.values()
        ),
        "families": reports,
    }


def merge_complete_reports(frozen, replayed):
    """Add replayed selectors to a verified complete-cohort report.

    A frozen aggregate is carried forward, not revalidated from raw selections.
    Complete coverage on the same fleet makes the matched subsets identical.
    """
    metadata = {"selector_scope", "family_selector_additions", "families"}
    if {k: v for k, v in frozen.items() if k not in metadata} != {
        k: v for k, v in replayed.items() if k not in metadata
    } or frozen["families"].keys() != replayed["families"].keys():
        raise ValueError("frozen summary and replay use different protocols or cohorts")
    families = {}
    present = {}
    slot_by_label = {label: slot for slot, label in SELECTORS.items()}
    family_metadata = {"selectors", "matched_successful_subset"}
    for family, new in replayed["families"].items():
        old = frozen["families"][family]
        common = {k: v for k, v in old.items() if k not in family_metadata}
        if common != {k: v for k, v in new.items() if k not in family_metadata}:
            raise ValueError("frozen summary and replay have different fleet evidence")
        selectors = {}
        for source in (old, new):
            for row in source["selectors"]:
                label = row["selector"]
                n_expected = common["n_expected_groups"]
                n_tasks = common["n_tasks"]
                planners = row["by_planner"]
                if (
                    label not in SELECTORS.values()
                    or row["coverage"] != "complete"
                    or not row["n_ok"]
                    == row["n_expected"]
                    == n_expected
                    == n_tasks * len(PLANNERS)
                    or [p["planner"] for p in planners] != list(PLANNERS.values())
                    or any(
                        not p["n_ok"] == p["n_expected"] == n_tasks for p in planners
                    )
                ):
                    raise ValueError(
                        "cannot merge a selector without complete matched coverage"
                    )
                if selectors.setdefault(label, row) != row:
                    raise ValueError(
                        "replayed result disagrees with the frozen selector"
                    )
        ordered = [
            selectors[label] for label in SELECTORS.values() if label in selectors
        ]
        planner_metadata = {
            "planner",
            "n_expected",
            "n_observed",
            "n_selector_error",
            "n_missing",
        }
        matched = (
            [
                {
                    "planner": label,
                    "n_common": n_tasks,
                    "selectors": [
                        {
                            "selector": row["selector"],
                            **{
                                k: v
                                for k, v in row["by_planner"][i].items()
                                if k not in planner_metadata
                            },
                        }
                        for row in sorted(
                            ordered, key=lambda row: slot_by_label[row["selector"]]
                        )
                    ],
                }
                for i, label in enumerate(PLANNERS.values())
            ]
            if len(ordered) > 1
            else []
        )
        present[family] = set(selectors)
        families[family] = {
            **common,
            "selectors": ordered,
            "matched_successful_subset": matched,
        }
    shared = set.intersection(*present.values())
    order = dict.fromkeys(
        [
            *frozen.get("selector_scope", []),
            *replayed.get("selector_scope", []),
            *SELECTORS.values(),
        ]
    )
    additions = {
        family: [label for label in order if label in labels - shared]
        for family, labels in present.items()
        if labels - shared
    }
    return {
        **{k: v for k, v in frozen.items() if k not in metadata},
        "selector_scope": [label for label in order if label in shared],
        **({"family_selector_additions": additions} if additions else {}),
        "families": families,
    }


# Scale order matches METRICS. Both correlations within a figure share an
# axis range; the Hit@1 range also includes its plotted chance points.
_PLOT_SCALES = {
    "airsbench": (
        (0.15, 0.60, [0.20, 0.30, 0.40, 0.50, 0.60]),
        (0.20, 0.55, [0.20, 0.30, 0.40, 0.50]),
        (0.00, 0.45, [0.00, 0.10, 0.20, 0.30, 0.40]),
        (-0.25, 0.40, [-0.20, 0, 0.20, 0.40]),
        (-0.25, 0.40, [-0.20, 0, 0.20, 0.40]),
        (0.30, 0.75, [0.30, 0.40, 0.50, 0.60, 0.70]),
    ),
    "mlgym": (
        (0.40, 0.85, [0.40, 0.50, 0.60, 0.70, 0.80]),
        (0.05, 0.35, [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]),
        (0.00, 0.35, [0.00, 0.10, 0.20, 0.30]),
        (-0.25, 0.50, [-0.20, 0, 0.20, 0.40]),
        (-0.25, 0.50, [-0.20, 0, 0.20, 0.40]),
        (0.35, 0.75, [0.40, 0.50, 0.60, 0.70]),
    ),
    "mlebench": (
        (0.35, 0.60, [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]),
        (0.10, 0.35, [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]),
        (0.00, 0.25, [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]),
        (-0.15, 0.25, [-0.10, 0, 0.10, 0.20]),
        (-0.15, 0.25, [-0.10, 0, 0.10, 0.20]),
        (0.40, 0.65, [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]),
    ),
}


def render(report, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "svg.fonttype": "none",
            "svg.hashsalt": "tastybench-task1-v1",
        }
    )
    colors = {
        "GPT-5.6 Sol": "#2853A6",
        "Opus 5.5": "#A23266",
        "Muse Wonder": "#137D69",
        "Muse Spark 1.2": "#854CA5",
        "Muse Spark 1.3": "#B35317",
        "Kimi-K3.1-Pro": "#007C87",
    }
    markers = {
        "GPT-5.6 Sol": "o",
        "Opus 5.5": "s",
        "Muse Wonder": "^",
        "Muse Spark 1.2": "D",
        "Muse Spark 1.3": "v",
        "Kimi-K3.1-Pro": "P",
    }
    labels = ["GPT-5.6\nSol", "Kimi\nK3", "Spark\n1.2", "Spark\n1.3", "Muse\nWonder"]
    titles = [
        "Hit@1 and tie-aware chance",
        "Picked normalized reward",
        "Regret (lower is better)",
        "Kendall τ-b",
        "Spearman ρ",
        "Pairwise agreement",
        "Selection coverage",
        "Picked slot in canonical order",
    ]
    for slug, family in report["families"].items():
        fig, axes = plt.subplots(4, 2, figsize=(13, 13.2))
        axs = list(axes.flat)
        fig.suptitle(
            f"Task 1 · {family['family']}",
            fontsize=23,
            x=0.093,
            y=0.975,
            ha="left",
            fontweight="bold",
        )
        fig.text(
            0.093,
            0.934,
            f"Group A · {family['n_tasks']} tasks · {family['n_expected_groups']} planner–task groups · {family['n_all_tied_groups']} all tied",
            color="#394455",
            fontsize=13,
        )
        selectors = family["selectors"]
        show_coverage = not selectors or any(
            not 0 < row["n_ok"] == row["n_expected"]
            for selector in selectors
            for row in (selector, *selector["by_planner"])
        )
        handles = [
            Line2D(
                [],
                [],
                color=colors[s["selector"]],
                marker=markers[s["selector"]],
                linestyle="none",
                label=f'{s["selector"]}: {s["n_ok"]}/{s["n_expected"]} successful',
            )
            for s in selectors
        ]
        handles.append(
            Line2D(
                [],
                [],
                color="#343A45",
                marker="_",
                markersize=13,
                linestyle="none",
                label="Tie-aware chance",
            )
        )
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.086, 0.933),
            ncol=3 if len(handles) > 6 else 2,
            frameon=False,
            fontsize=11,
        )
        for a, title in zip(axs, titles):
            a.set_title(title, loc="left", pad=10)
            a.set_axisbelow(True)
            a.grid(axis="y", alpha=0.18)
            a.set_xticks(
                range(5), labels if a is not axs[7] else [str(i + 1) for i in range(5)]
            )
            a.set_xlim(-0.48, 4.48)
        for a in (axs[0], axs[5], axs[6]):
            a.set_ylim(0, 1.08)
            a.set_yticks([0, 0.25, 0.5, 0.75, 1])
            a.yaxis.set_major_formatter(PercentFormatter(1))
        for a in axs[1:3]:
            a.set_ylim(0, 1.08)
            a.set_yticks([0, 0.25, 0.5, 0.75, 1])
        for a in axs[3:5]:
            a.set_ylim(-1, 1)
            a.axhline(0, color="#98A1B2", linewidth=0.9)
        for j, s in enumerate(selectors):
            label = s["selector"]
            color, marker = colors[label], markers[label]
            offset = (j - (len(selectors) - 1) / 2) * 0.19
            x = [i + offset for i in range(5)]
            rows = s["by_planner"]
            for i, metric in enumerate(METRICS):
                y = [r["metrics"][metric]["mean"] for r in rows]
                axs[i].scatter(x, y, s=42, color=color, marker=marker, zorder=4)
                if metric == "hit_at_1":
                    axs[i].scatter(
                        x,
                        [r["metrics"][CHANCE]["mean"] for r in rows],
                        marker="_",
                        s=115,
                        color=color,
                        zorder=3,
                    )
            if show_coverage:
                coverage = [r["n_ok"] / r["n_expected"] for r in rows]
                axs[6].scatter(x, coverage, s=42, color=color, marker=marker, zorder=4)
                axs[6].set_ylabel("Successful / expected")
                for i, r in enumerate(rows):
                    if r["n_ok"] != r["n_expected"]:
                        axs[6].annotate(
                            f'{r["n_ok"]}/{r["n_expected"]}',
                            (x[i], coverage[i]),
                            xytext=(0, -15),
                            textcoords="offset points",
                            ha="center",
                            color=color,
                            fontsize=9,
                        )
        # Use readable family-specific scales. Expand back to the full default
        # range when future observations do not fit these windows.
        scales = _PLOT_SCALES.get(slug, ())
        rows = [row for selector in selectors for row in selector["by_planner"]]
        for i, (metric, (lower, upper, ticks)) in enumerate(zip(METRICS, scales)):
            if metric == "hit_at_1":
                displayed = (metric, CHANCE)
            elif metric in ("kendall_tau", "spearman_rho"):
                displayed = ("kendall_tau", "spearman_rho")
            else:
                displayed = (metric,)
            values = [
                row["metrics"][key]["mean"]
                for row in rows
                for key in displayed
                if row["metrics"][key]["mean"] is not None
            ]
            if values and all(lower < value < upper for value in values):
                axs[i].set_yticks(ticks)
                axs[i].set_ylim(lower, upper)
                if metric in ("hit_at_1", "pairwise_agreement"):
                    axs[i].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        # Keep one distribution per selector and source planner.
        a = axs[7]
        a.clear()
        if not show_coverage:
            grid_spec = a.get_subplotspec().get_gridspec()
            axs[6].remove()
            a.set_subplotspec(grid_spec[3, :])
        a.set_title(titles[7], loc="left", pad=10)
        if selectors:
            rows = [(s["selector"], r) for s in selectors for r in s["by_planner"]]
            grid = [
                [n / r["n_ok"] if r["n_ok"] else 0 for n in r["picked_position_counts"]]
                for _, r in rows
            ]
            a.imshow(list(zip(*grid)), vmin=0, vmax=1, cmap="Blues", aspect="auto")
            shorts = {
                "GPT-5.6 Sol": "GPT",
                "Opus 5.5": "Opus 5.5",
                "Muse Wonder": "Wonder",
                "Kimi K3": "Kimi K3",
                "Kimi-K3.1-Pro": "K3.1-Pro",
                "Muse Spark 1.2": "Spark 1.2",
                "Muse Spark 1.3": "Spark 1.3",
            }
            a.set_yticks(range(5), range(1, 6))
            a.set_ylabel("Presentation slot")
            full_width = a.get_subplotspec().colspan.start == 0
            compact = {"Kimi K3": "Kimi", "Spark 1.2": "S1.2", "Spark 1.3": "S1.3"}
            if not full_width:
                compact.update(
                    {
                        "Kimi K3": "K3",
                        "Spark 1.2": "1.2",
                        "Spark 1.3": "1.3",
                        "Wonder": "MW",
                    }
                )
            planner_labels = [shorts[r["planner"]] for _, r in rows]
            a.set_xticks(
                range(len(rows)),
                [compact.get(label, label) for label in planner_labels],
                fontsize=7.5 if full_width else 6.5,
            )
            start = 0
            for selector in selectors:
                stop = start + len(selector["by_planner"])
                if start:
                    a.axvline(start - 0.5, color="#C9D0DA", linewidth=1)
                a.annotate(
                    shorts[selector["selector"]],
                    ((start + stop - 1) / 2, 0),
                    xycoords=a.get_xaxis_transform(),
                    xytext=(0, -24),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=9,
                    fontweight="bold",
                    annotation_clip=False,
                )
                start = stop
            for i, (_, r) in enumerate(rows):
                for j, n in enumerate(r["picked_position_counts"]):
                    a.text(
                        i,
                        j,
                        str(n) if r["n_ok"] else "–",
                        va="center",
                        ha="center",
                        fontsize=8,
                        color="white" if grid[i][j] > 0.65 else "#263246",
                    )
        else:
            a.text(
                0.5, 0.5, "No selector result file", ha="center", transform=a.transAxes
            )
            a.set_axis_off()
        fig.text(
            0.093,
            0.063,
            "Metric x-axis: source planner. Dashes in Hit@1 show chance on the same groups. Ranking metrics omit all-tied groups.",
            color="#394455",
            fontsize=10,
        )
        fig.text(
            0.093,
            0.043,
            "One canonical candidate order (v2 pairwise-structured, both orientations per pair). Pick-flip rate is undefined.",
            color="#394455",
            fontsize=10,
        )
        fig.text(
            0.093,
            0.023,
            (
                "Metric y-axis ranges vary by family. See aggregate JSON for metric-specific sample sizes."
                if not show_coverage
                else "Metric y-axis ranges vary by family. The coverage panel marks incomplete results."
            ),
            color="#394455",
            fontsize=10,
        )
        fig.subplots_adjust(
            left=0.093,
            right=0.97,
            top=0.835,
            bottom=0.112,
            wspace=0.33,
            hspace=0.57,
        )
        fig.savefig(output / f"task1_{slug}.png", dpi=150)
        fig.savefig(output / f"task1_{slug}.svg", metadata={"Date": None})
        svg_path = output / f"task1_{slug}.svg"
        svg_path.write_text(
            "\n".join(
                line.rstrip()
                for line in svg_path.read_text(encoding="utf-8").splitlines()
            )
            + "\n",
            encoding="utf-8",
        )
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--selector",
        action="append",
        choices=SELECTORS,
        help="Limit input to this saved selector slot; repeat for a fixed comparison roster.",
    )
    parser.add_argument(
        "--family-selector",
        action="append",
        default=[],
        metavar="FAMILY=SLOT",
        help="Add a saved selector result for one named family; requires --selector.",
    )
    parser.add_argument(
        "--frozen-summary",
        type=Path,
        help="Carry forward a verified complete-cohort aggregate on the same fleet; replay only the selected raw inputs.",
    )
    parser.add_argument(
        "--selector-subdir",
        action="append",
        default=[],
        metavar="SLOT=DIR",
        help="Read a requested selector score file from this immediate subdirectory of each family.",
    )
    args = parser.parse_args(argv)
    if args.frozen_summary and not args.selector:
        parser.error("--frozen-summary requires explicit --selector inputs")
    try:
        root = args.run_root.resolve(strict=True)
        output = args.output_dir.resolve()
        if output.is_relative_to(root) or args.output_dir.is_symlink():
            raise ValueError("output must be a new directory outside the source root")
        family_selectors = [item.split("=", 1) for item in args.family_selector]
        if any(len(item) != 2 for item in family_selectors):
            raise ValueError("expected FAMILY=SLOT")
        subdirs = [item.split("=", 1) for item in args.selector_subdir]
        if any(len(item) != 2 for item in subdirs):
            raise ValueError("expected SLOT=DIR")
        report = analyze(
            root,
            selectors=args.selector,
            family_selectors=map(tuple, family_selectors),
            selector_subdirs=map(tuple, subdirs),
        )
        if args.frozen_summary:
            report = merge_complete_reports(
                _json(args.frozen_summary.read_bytes()), report
            )
        output.mkdir(parents=True, exist_ok=False)
        render(report, output)
        (output / "task1_summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (OSError, KeyError, ValueError, TypeError) as error:
        # The CLI does not echo exceptions that may contain a private path or input field.
        parser.exit(
            2,
            f"Task 1 analysis failed ({type(error).__name__}); check input format, coverage and paths.\n",
        )
    print(
        f'Validated {report["n_tasks"]} Group A tasks and {report["n_expected_groups_per_selector"]} planner–task groups across families. See individual selector coverage.'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
