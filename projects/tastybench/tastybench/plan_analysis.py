# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Plan-only descriptive analysis. Read explicit generation/audit inputs, never trials."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from tastybench.schemas import Plan

FAMILIES = ("mlgym", "airsbench", "mlebench")
VERDICTS = {"feasible", "infeasible", "safety_flag", "auditor_error"}


def plan_features(plan: Plan) -> dict:
    """Whitespace word count of all five content fields, no JSON keys/punctuation."""
    content = [
        plan.problem_statement,
        plan.proposed_method,
        *plan.steps,
        plan.expected_effect,
        *plan.references,
    ]
    return {
        "total_words": sum(len(text.split()) for text in content),
        "n_steps": len(plan.steps),
    }


def _unique_records(records, name):
    result = {}
    for record in records:
        key = (record["planner_slot"], record["task_id"], record["idea_index"])
        if key in result:
            raise ValueError(f"duplicate {name} identity")
        if type(key[2]) is not int or key[2] < 0:
            raise ValueError(f"invalid {name} idea index")
        result[key] = record
    return result


def summarize(rows):
    if not rows:
        raise ValueError("cannot summarize an empty plan group")
    verdicts = Counter(row["audit_outcome"] for row in rows)
    n = len(rows)
    return {
        "n_plans": n,
        "n_tasks": len({(r["family"], r["task_id"]) for r in rows}),
        "n_feasible": verdicts["feasible"],
        "feasible_pct": 100.0 * verdicts["feasible"] / n,
        "audit_outcomes": dict(sorted(verdicts.items())),
        "median_total_words": float(median(r["total_words"] for r in rows)),
        "median_steps": float(median(r["n_steps"] for r in rows)),
    }


def analyze_bank(
    bank: Path,
    mle_groups: dict,
    *,
    scope: dict | None = None,
    prefiltered: bool = False,
) -> dict:
    """Validate the complete source bank before applying explicit family-qualified exclusions."""
    if scope is not None:
        if (
            not isinstance(scope, dict)
            or set(scope) != {"schema_version", "name", "reason", "exclude_tasks"}
            or scope["schema_version"] != "tastybench-plan-scope-v1"
            or not isinstance(scope["name"], str)
            or not scope["name"]
            or not isinstance(scope["reason"], str)
            or not scope["reason"]
            or not isinstance(scope["exclude_tasks"], dict)
        ):
            raise ValueError("invalid plan scope")
        for family, tasks in scope["exclude_tasks"].items():
            if (
                family not in FAMILIES
                or not isinstance(tasks, list)
                or not tasks
                or any(not isinstance(task, str) or not task for task in tasks)
                or len(set(tasks)) != len(tasks)
            ):
                raise ValueError("invalid family-qualified plan exclusions")
        scope = json.loads(json.dumps(scope))
    if prefiltered and (scope is None or set(scope["exclude_tasks"]) != {"mlebench"}):
        raise ValueError(
            "prefiltered bank requires an explicit MLE-only exclusion scope"
        )
    exclusions = {
        (family, task)
        for family, tasks in (scope or {}).get("exclude_tasks", {}).items()
        for task in tasks
    }
    stale_audit_counts = {}
    bank = Path(bank).resolve()
    tier_map = {}
    for group, tasks in mle_groups["groups"].items():
        if (
            group not in {"Low", "Medium", "High"}
            or not tasks
            or len(tasks) != len(set(tasks))
        ):
            raise ValueError("invalid MLE complexity group")
        for task in tasks:
            if task in tier_map:
                raise ValueError("overlapping MLE complexity groups")
            tier_map[task] = group
    evidence = {}

    def read(relative):
        path = (bank / relative).resolve()
        if not path.is_relative_to(bank):
            raise ValueError("input path escapes plan bank")
        data = path.read_bytes()
        evidence[str(relative)] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    rows, populations, audit_configs = [], {}, []
    for family in FAMILIES:
        pm = read(Path(family) / "plan_manifest.json")
        am = read(Path(family) / "audit_manifest.json")
        plans = _unique_records(pm["records"], "plan")
        audits = _unique_records(am["records"], "audit")
        if plans.keys() != audits.keys():
            raise ValueError(
                "every generated plan must have exactly one matching audit"
            )
        slots, tasks, ideas = (
            pm["planner_slots"],
            pm["task_ids"],
            pm["n_ideas_per_task"],
        )
        if (
            not slots
            or len(slots) != len(set(slots))
            or not tasks
            or len(tasks) != len(set(tasks))
        ):
            raise ValueError("invalid generation population")
        if type(ideas) is not int or ideas < 1:
            raise ValueError("invalid candidate count")
        expected = {
            (slot, task, i) for slot in slots for task in tasks for i in range(ideas)
        }
        if plans.keys() != expected:
            raise ValueError(
                "generation manifest does not cover its declared complete population"
            )
        if family == "mlebench" and prefiltered:
            missing = {task for _, task in exclusions}
            if (
                not missing <= tier_map.keys()
                or set(tasks) != tier_map.keys() - missing
            ):
                raise ValueError("prefiltered MLE bank does not match the pinned scope")
        elif family == "mlebench" and set(tasks) != set(tier_map):
            raise ValueError(
                "MLE task bank does not match the pinned three complexity groups"
            )
        populations[family] = {
            "n_tasks": len(tasks),
            "planner_ids": slots,
            "n_plans": len(plans),
            "n_ideas_per_task": ideas,
        }
        config = {
            k: am.get(k)
            for k in (
                "auditor_slot",
                "auditor_model_id",
                "auditor_prompt",
                "environment_image",
            )
        }
        config["family"] = family
        audit_configs.append(config)
        for key, record in sorted(plans.items()):
            if record.get("outcome") != "ok":
                raise ValueError(
                    "generated Plan record is not successful; no silent exclusion"
                )
            audit = audits[key]
            verdict = audit.get("outcome")
            if verdict not in VERDICTS:
                raise ValueError("unknown audit outcome")
            if verdict != "auditor_error" and (type(audit.get("feasible")) is not bool):
                raise ValueError("audit feasibility must be a model boolean")
            if verdict == "feasible" and (
                not audit["feasible"]
                or audit.get("safety_flags")
                or audit.get("error_kind")
            ):
                raise ValueError(
                    "feasible audit has conflicting feasibility/safety/runtime fields"
                )
            if verdict == "infeasible" and (
                audit["feasible"] or audit.get("error_kind")
            ):
                raise ValueError("infeasible audit has conflicting fields")
            path = Path(record["plan_path"])
            plan = Plan.model_validate(read(Path(family) / path))
            if plan.hash() != record["plan_hash"] or plan.hash() != audit["plan_hash"]:
                raise ValueError("generation/audit/content Plan hashes do not match")
            rows.append(
                {
                    "family": family,
                    "task_id": key[1],
                    "planner_id": key[0],
                    "idea_index": key[2],
                    "mle_group": tier_map.get(key[1]) if family == "mlebench" else None,
                    "audit_outcome": verdict,
                    **plan_features(plan),
                }
            )
        observed = Counter(a["outcome"] for a in audits.values())
        for outcome, field in {
            "feasible": "n_feasible",
            "infeasible": "n_infeasible",
            "safety_flag": "n_safety_flag",
            "auditor_error": "n_auditor_error",
        }.items():
            declared = am.get("stats", {}).get(field)
            if type(declared) is not int:
                raise ValueError("audit stats must be integer counts")
            if declared != observed[outcome]:
                if not (prefiltered and family == "mlebench"):
                    raise ValueError("audit stats disagree with enumerated records")
                if declared < observed[outcome]:
                    raise ValueError("invalid pre-filter audit counter")
                stale_audit_counts[field] = {
                    "declared_before_filter": declared,
                    "enumerated": observed[outcome],
                }
        if (
            prefiltered
            and family == "mlebench"
            and sum(
                row["declared_before_filter"] - row["enumerated"]
                for row in stale_audit_counts.values()
            )
            > len(exclusions) * len(slots) * ideas
        ):
            raise ValueError(
                "pre-filter audit counters exceed the excluded candidate grid"
            )

    source_populations = populations
    source_n_plans = len(rows)
    excluded_rows = []
    if scope is not None and not prefiltered:
        observed_tasks = {(row["family"], row["task_id"]) for row in rows}
        if not exclusions.issubset(observed_tasks):
            raise ValueError(
                "scope exclusion does not exist in the validated source bank"
            )
        excluded_rows = [r for r in rows if (r["family"], r["task_id"]) in exclusions]
        rows = [r for r in rows if (r["family"], r["task_id"]) not in exclusions]
        populations = {}
        for family in FAMILIES:
            kept = [r for r in rows if r["family"] == family]
            if not kept:
                raise ValueError("scope excludes an entire task family")
            populations[family] = {
                **source_populations[family],
                "n_tasks": len({r["task_id"] for r in kept}),
                "n_plans": len(kept),
            }

    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["family"], row["planner_id"], row["task_id"])].append(row)
    per_task = [
        {
            "family": key[0],
            "planner_id": key[1],
            "task_id": key[2],
            "mle_group": group[0]["mle_group"],
            **summarize(group),
        }
        for key, group in sorted(grouped.items())
    ]
    by_family_planner = defaultdict(list)
    by_tier_planner = defaultdict(list)
    for row in rows:
        by_family_planner[(row["family"], row["planner_id"])].append(row)
        if row["family"] == "mlebench":
            by_tier_planner[(row["mle_group"], row["planner_id"])].append(row)
    arms = [
        {"family": key[0], "planner_id": key[1], **summarize(group)}
        for key, group in sorted(by_family_planner.items())
    ]
    tiers = [
        {"mle_group": key[0], "planner_id": key[1], **summarize(group)}
        for key, group in sorted(by_tier_planner.items())
    ]
    overall = {
        family: summarize([r for r in rows if r["family"] == family])
        for family in FAMILIES
    }
    ordering = []
    for planner in sorted({r["planner_id"] for r in rows}):
        values = {r["family"]: r for r in arms if r["planner_id"] == planner}
        if set(values) != set(FAMILIES):
            raise ValueError("planners must have all three task-family populations")
        ordering.append(
            {
                "planner_id": planner,
                "median_steps_ml_gym_lt_airs_lt_mle": values["mlgym"]["median_steps"]
                < values["airsbench"]["median_steps"]
                < values["mlebench"]["median_steps"],
                "median_words_ml_gym_lt_airs_lt_mle": values["mlgym"][
                    "median_total_words"
                ]
                < values["airsbench"]["median_total_words"]
                < values["mlebench"]["median_total_words"],
            }
        )
    for relative, expected_hash in evidence.items():
        path = (bank / relative).resolve()
        if (
            not path.is_relative_to(bank)
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash
        ):
            raise ValueError(
                "source changed during analysis; use an immutable snapshot"
            )
    source_digest = hashlib.sha256(
        json.dumps(evidence, sort_keys=True).encode()
    ).hexdigest()
    return {
        "schema_version": (
            "tastybench-plan-analysis-v2"
            if scope is not None
            else "tastybench-plan-analysis-v1"
        ),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "population": (
            "All generated plans on the explicitly selected task scope; excluded tasks omitted, no feasibility/execution-success filter."
            if scope is not None
            else "All generated plans in the supplied bank; no feasibility or execution-success filter."
        ),
        "selection": {
            "scope": scope,
            "scope_sha256": (
                hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
                if scope is not None
                else None
            ),
            **(
                {
                    "prefiltered_bank": True,
                    "audit_counts_source": "enumerated_rows",
                    "preexcluded_n_tasks": len(exclusions),
                }
                if prefiltered
                else {}
            ),
            "source_n_plans": source_n_plans,
            "source_n_tasks": sum(p["n_tasks"] for p in source_populations.values()),
            "source_populations": source_populations,
            "excluded_n_plans": len(excluded_rows),
            "excluded_n_tasks": len(
                {(r["family"], r["task_id"]) for r in excluded_rows}
            ),
        },
        "definitions": {
            "feasible_pct": "100 * audits with outcome=feasible / generated plans on the selected task scope in the group; safety flags and audit errors stay in denominator",
            "total_words": "sum of whitespace-delimited words over problem_statement, proposed_method, every steps string, expected_effect, and references; no JSON keys",
            "n_steps": "len(plan.steps)",
            "medians": "median over individual plans, separately for each family/planner or MLE complexity/planner; not a median of task medians",
            "difficulty": "Auditor-estimated feasibility only; not execution success or intrinsic task difficulty",
        },
        "n_plans": len(rows),
        "n_tasks": sum(p["n_tasks"] for p in populations.values()),
        "populations": populations,
        "auditor_configs": audit_configs,
        "source_inventory_sha256": source_digest,
        "manifest_sha256": {
            k: v for k, v in evidence.items() if k.endswith("manifest.json")
        },
        "mle_complexity_provenance": (
            {
                **mle_groups,
                "groups": {
                    group: [
                        task for task in tasks if ("mlebench", task) not in exclusions
                    ]
                    for group, tasks in mle_groups["groups"].items()
                },
                "source_mapping_sha256": hashlib.sha256(
                    json.dumps(mle_groups, sort_keys=True).encode()
                ).hexdigest(),
            }
            if scope is not None
            else mle_groups
        ),
        "family_summary": overall,
        "family_planner": arms,
        "mle_group_planner": tiers,
        "per_task_planner": per_task,
        "ordering_checks": ordering,
    }
