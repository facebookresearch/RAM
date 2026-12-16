# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Final live prompt rendering and safe JSON-fence extraction.

The live role templates plus API-check premise extraction, approach-diversity judging, and three family overlays are packaged. Source/package
hashes and minimal public sanitation are recorded in prompt_templates/provenance.json.
"""

from __future__ import annotations

import hashlib
import json
import re
from importlib.resources import files
from pathlib import Path
from typing import Any

from .schemas import Plan, ProblemRecord

SELECTOR_CONFIGS = ("pairwise-structured",)


FINAL_PROMPT_NAMES = frozenset(
    {
        "planner_generate_plan",
        "auditor_screen_plan",
        "executor_system_context",
        "executor_implement_step",
        "reviewer_check_step_fidelity",
        "auditor_extract_missing_api_claims",
        "diversity_judge_cluster_methods",
        "selector_compare_plan_pair",
    }
)
FINAL_PROMPT_SET = "final_v2"


def load_prompt(name: str) -> str:
    if name not in FINAL_PROMPT_NAMES:
        raise ValueError(
            "unknown or retired prompt name; only final live prompts are available"
        )
    return (
        files("tastybench")
        .joinpath("prompt_templates", name + ".md")
        .read_text(encoding="utf-8")
    )


_STAGE_PROMPT_NAMES = {
    "planner_generation": "planner_generate_plan",
    "planner_auditor": "auditor_screen_plan",
    "selector_pairwise_structured": "selector_compare_plan_pair",
}


def prompt_name(stage: str) -> str:
    """Resolve a workflow stage independently of the saved protocol version."""
    try:
        return _STAGE_PROMPT_NAMES[stage]
    except KeyError:
        raise ValueError("unknown final prompt stage") from None


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _submission_caps(instruction: str) -> list[float]:
    caps = []
    bound = r"(?:≤|<=|at most|(?:hard\s+)?cap(?:\s+(?:of|is))?|limit(?:\s+(?:of|is))?|maximum(?:\s+(?:of|is))?)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*MB\b"
    for line in instruction.splitlines():
        if re.search(r"submission\.pkl", line, re.I):
            caps.extend(float(value) for value in re.findall(bound, line, re.I))
    if not caps or len(set(caps)) != 1 or caps[0] <= 0:
        raise ValueError(
            "final prompt requires one unambiguous submission.pkl MB cap; use prompt_override"
        )
    return caps


def _check_final_budget(evidence: str, *, required: bool) -> None:
    if re.search(
        r"(?:do\s+not\s+use|never\s+use|not\s+allowed)[^\n.;]{0,45}5\s*[- ]?\s*(?:hours?\b|h\b)",
        evidence,
        re.I,
    ):
        raise ValueError(
            "final prompt has negated execution-budget evidence; use prompt_override"
        )
    durations = re.findall(
        r"\b(\d+(?:\.\d+)?)\s*[- ]?\s*(hours?\b|h\b|minutes?\b|mins?\b|seconds?\b|secs?\b|s\b)",
        evidence,
        re.I,
    )
    # Conservative: any explicit competing time limit needs a custom prompt.
    for value, unit in durations:
        hours = float(value) / (
            60
            if unit.lower().startswith(("min",))
            else 3600 if unit.lower().startswith(("sec",)) or unit.lower() == "s" else 1
        )
        if hours != 5:
            raise ValueError(
                "final prompt requires an unambiguous 5-hour runtime; use prompt_override"
            )
    budget = re.search(
        r"(?:\b5\s*[- ]?\s*(?:hours?\b|h\b)[^\n.;]{0,50}(?:wall|budget|runtime|execution|trial)|(?:wall|budget|runtime|execution|trial)[^\n.;]{0,50}\b5\s*[- ]?\s*(?:hours?\b|h\b))",
        evidence,
        re.I,
    )
    if required and (not durations or not budget):
        raise ValueError(
            "final prompt requires an explicit 5-hour execution budget; use prompt_override"
        )


def require_final_contract(problem: ProblemRecord, stage: str) -> None:
    """Conservative contract guard, not a general task/resource parser."""
    if stage not in {"generation", "audit", "selector"}:
        raise ValueError("unknown final contract stage")
    if stage in {"generation", "audit"}:
        text = problem.instruction + "\n" + problem.installed_packages
        if re.search(
            r"(?:internet|network)(?:\s+access)?\s+(?:is\s+)?(?:required|enabled|available|allowed)|(?:must|required\s+to)\s+(?:download|network-fetch)|(?:must|required\s+to)\s+(?:initialize|start|load)[^\n.;]{0,60}pretrained",
            text,
            re.I,
        ):
            raise ValueError(
                "final prompt conflicts with network/checkpoint requirements; use prompt_override"
            )
        if re.search(
            r"(?:no|missing|unknown|not\s+provided|unavailable)\s+(?:installed\s+)?packages|packages\s+(?:not\s+provided|unknown|unavailable)",
            problem.installed_packages,
            re.I,
        ):
            raise ValueError(
                "final prompt requires known installed_packages; use prompt_override"
            )
    if stage == "generation" and re.search(
        r"(?:do\s+not\s+use|not\s+under|never\s+use|not\s+in)[^\n.;]{0,40}data/split/",
        problem.instruction,
        re.I,
    ):
        raise ValueError(
            "final generation has a contradictory data/split/ contract; use prompt_override"
        )
    caps = _submission_caps(problem.instruction)
    if stage == "generation" and (
        caps[0] != 5 or "data/split/" not in problem.instruction
    ):
        raise ValueError(
            "final generation requires the 5 MB/data/split/ contract; use prompt_override"
        )
    _check_final_budget(problem.instruction, required=stage == "audit")
    if stage != "selector" and not problem.installed_packages.strip():
        raise ValueError(
            "final prompt requires installed_packages; use prompt_override"
        )


def require_final_selector_contract(problem: ProblemRecord, config: str) -> None:
    """Structured final selectors pin 5 hours/single-H200/5 MB; bare ones do not."""
    if not config.endswith("-structured"):
        return
    evidence = problem.instruction + "\n" + problem.installed_packages
    _check_final_budget(evidence, required=True)
    hardware = re.findall(
        r"\b(single|one|\d+)[-\s]+(?:NVIDIA\s+)?H200\b|\bH200\s*[x×]\s*(\d+)\b",
        evidence,
        re.I,
    )
    counts = [left.lower() or right for left, right in hardware]
    counts.extend(re.findall(r"\bH200\s*[x×]\s*(\d+)\b", evidence, re.I))
    incompatible = re.search(
        r"\b(?:CPU[- ]only|(?:do\s+not\s+use|never\s+use)[^\n.;]{0,30}H200|(?:no|not|without)\s+(?:(?:a|single|one|1)\s+)?(?:GPU|H200)|(?:A100|H100|V100|T4|RTX)\b)",
        evidence,
        re.I,
    )
    if (
        not counts
        or any(count not in {"single", "one", "1"} for count in counts)
        or incompatible
    ):
        raise ValueError(
            "final selectors require unambiguous single-H200 evidence; use prompt_override"
        )
    require_final_contract(problem, "selector")
    if _submission_caps(problem.instruction)[0] != 5:
        raise ValueError(
            "structured final selectors assume a 5 MB cap; use prompt_override"
        )


def generation_prompt(
    problem: ProblemRecord,
    prompt_override: Path | str | None = None,
) -> str:
    if prompt_override is None:
        require_final_contract(problem, "generation")
        template = load_prompt("planner_generate_plan")
    else:
        template = Path(prompt_override).read_text(encoding="utf-8")
    return template.format(
        task_instruction=problem.instruction,
        installed_packages=problem.installed_packages,
    )


def audit_prompt(
    plan: Plan,
    problem: ProblemRecord,
    prompt_override: Path | str | None = None,
) -> str:
    if prompt_override is None:
        require_final_contract(problem, "audit")
        template = load_prompt("auditor_screen_plan")
    else:
        template = Path(prompt_override).read_text(encoding="utf-8")
    packages = problem.installed_packages.strip()
    section = f"## Installed packages\n\n{packages}\n\n" if packages else ""
    return (
        f"{template.strip()}\n\n{section}"
        f"## Task instruction\n\n{problem.instruction}\n\n"
        f"## Plan JSON\n\n```json\n{plan.model_dump_json(indent=2)}\n```\n"
    )


def plans_block(plans: list[Plan]) -> str:
    return "\n\n".join(
        f"**Plan {i}:**\n\n```json\n{plan.model_dump_json(indent=2)}\n```"
        for i, plan in enumerate(plans)
    )


def selector_prompt(template: str, instruction: str, plans: list[Plan]) -> str:
    return template.format(task_instruction=instruction, plans_block=plans_block(plans))


def pairwise_prompt(template: str, instruction: str, plan_a: Plan, plan_b: Plan) -> str:
    return template.format(
        task_instruction=instruction,
        plan_a=plan_a.model_dump_json(indent=2),
        plan_b=plan_b.model_dump_json(indent=2),
    )


def _reject_constant(value: str) -> None:
    raise ValueError("non-finite JSON constant")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _loads(candidate: str) -> Any:
    return json.loads(
        candidate, parse_constant=_reject_constant, object_pairs_hook=_unique_object
    )


def strip_json_fence(text: str) -> str:
    """Preserve source extraction order, including literal backticks in strings.

    Return only a complete JSON candidate; never evaluate code or attach raw
    responses to an error. Ambiguous duplicate keys and non-finite JSON fail.
    """
    stripped = text.strip()
    candidates = [stripped]
    fence = stripped.find("```")
    if fence != -1:
        after = stripped[fence + 3 :]
        newline = after.find("\n")
        body = after[newline + 1 :] if newline != -1 else after
        first, last = body.find("```"), body.rfind("```")
        candidates.append(body[:first].strip() if first != -1 else body.strip())
        if last != first:
            candidates.append(body[:last].strip())
        lo, hi = body.find("{"), body.rfind("}")
        if lo != -1 and hi > lo:
            candidates.append(body[lo : hi + 1].strip())
    else:
        lo, hi = stripped.find("{"), stripped.rfind("}")
        if lo != -1 and hi > lo:
            candidates.append(stripped[lo : hi + 1].strip())
    for candidate in candidates:
        try:
            _loads(candidate)
        except (ValueError, RecursionError):
            continue
        return candidate
    raise ValueError("model answer contains no valid JSON document")


def parse_json(text: str) -> Any:
    return _loads(strip_json_fence(text))
