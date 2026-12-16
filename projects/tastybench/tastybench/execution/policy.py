# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Named, content-hashed judge policies and retry accounting."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path, PurePosixPath
from posixpath import normpath
from string import Formatter
from typing import Literal

from pydantic import Field

from tastybench.execution.api_check import (
    CHECK_TIMEOUT_SEC,
    SECURITY_CONTRACT,
    checker_hash,
    implementation_hash,
)
from tastybench.execution.models import (
    ExecutionInputs,
    ExecutionSettings,
    ReviewResult,
    StepObservation,
)
from tastybench.prompts import load_prompt
from tastybench.schemas import PublicRecord

FAMILY_OVERLAY_MODE = "public_reviewed_family_overlay_v1"
FAMILY_PROMPT_NAMES = ("airsbench", "mlebench", "mlgym")


class FamilyPromptOverlay(PublicRecord):
    system_prompt_append: str = Field(min_length=1)
    continue_msg: str = Field(min_length=1)
    shutdown_msg: str = Field(min_length=1)
    submission_rule: str = Field(min_length=1)


def load_family_overlays(override_file: str | None = None) -> dict[str, dict]:
    import yaml

    overlays = {}
    for family in FAMILY_PROMPT_NAMES:
        document = yaml.safe_load(
            files("tastybench")
            .joinpath("prompt_templates", family + ".yaml")
            .read_text(encoding="utf-8")
        )
        if not isinstance(document, dict) or set(document) != {"prompts"}:
            raise ValueError("family overlay must contain only the prompts mapping")
        overlays[family] = FamilyPromptOverlay.model_validate(
            document["prompts"]
        ).model_dump()
    if override_file:
        document = yaml.safe_load(Path(override_file).read_text(encoding="utf-8"))
        if (
            not isinstance(document, dict)
            or set(document) != {"families"}
            or not isinstance(document["families"], dict)
        ):
            raise ValueError(
                "custom family overlays require an explicit families mapping"
            )
        for family, value in document["families"].items():
            if not isinstance(family, str) or not re.fullmatch(
                r"[A-Za-z0-9_.-]+", family
            ):
                raise ValueError("invalid custom family overlay identity")
            if value is None:
                overlays.pop(family, None)
            else:
                overlays[family] = FamilyPromptOverlay.model_validate(
                    value
                ).model_dump()
    return overlays


class TaxonomyEntry(PublicRecord):
    when: str
    verdict: Literal["compliant", "compliant_with_note", "non_compliant"]
    rationale: str
    does_not_apply_when: list[str] = Field(default_factory=list)


class Taxonomy(PublicRecord):
    version: str
    rules: list[TaxonomyEntry]

    def hash(self):
        payload = self.model_dump()
        for rule in payload["rules"]:
            if not rule["does_not_apply_when"]:
                del rule["does_not_apply_when"]
        return hashlib.sha1(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()


def _resource(name: str) -> str:
    return (
        files("tastybench")
        .joinpath("execution", "policies", name)
        .read_text(encoding="utf-8")
    )


def _text_override(path: str | None, default: str) -> str:
    return Path(path).read_text(encoding="utf-8") if path else default


@dataclass(frozen=True)
class JudgePolicy:
    name: str
    taxonomy: Taxonomy
    reviewer_template: str
    auditor_template: str
    premises_template: str
    checker_source_hash: str
    executor_template: str
    executor_step_template: str
    family_overlays: dict[str, dict]
    bundled_family_overlays: dict[str, dict]
    family_shutdown_threshold_sec: float
    defaults: dict
    retry_r_consecutive: int
    retry_k_total: int
    max_reviewer_errors: int
    dedup_repeat_jaccard: float

    @property
    def api_check(self):
        return True

    def defaults_hash(self):
        return hashlib.sha1(
            json.dumps(self.defaults, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def hash(self):
        payload = {
            "policy": self.name,
            "taxonomy": self.taxonomy.hash(),
            "defaults": self.defaults_hash(),
            "reviewer": self.reviewer_template,
            "auditor": self.auditor_template,
            "api_check": True,
            "premises_prompt": self.premises_template,
            "checker_source_hash": self.checker_source_hash,
            "api_check_implementation_hash": implementation_hash(),
            "api_check_timeout_sec": CHECK_TIMEOUT_SEC,
            "api_check_security_contract": SECURITY_CONTRACT,
            "executor": self.executor_template,
            "executor_step": self.executor_step_template,
            "family_overlays": self.family_overlays,
            "bundled_family_overlays": self.bundled_family_overlays,
            "family_overlay_mode": FAMILY_OVERLAY_MODE,
            "family_shutdown_threshold_sec": self.family_shutdown_threshold_sec,
            "family_scope_instruction": self.family_scope_instruction(),
            "host_retry_instruction": self.retry_instruction(),
            "host_budget_instruction": self.budget_instruction(),
            "renderer_version": "final_templates_host_v1",
            "r": self.retry_r_consecutive,
            "k": self.retry_k_total,
            "max_reviewer_errors": self.max_reviewer_errors,
            "dedup": self.dedup_repeat_jaccard,
            "retry_accounting_version": "public_guard_v1",
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def render_taxonomy(self):
        lines = [
            f"Taxonomy {self.taxonomy.version} (hash {self.taxonomy.hash()})",
            "Check does-not-apply conditions before matching. Highest severity wins: non_compliant > compliant_with_note > compliant.",
            "If no rule fits, return rules_underspecified, not a fabricated rule.",
        ]
        for i, rule in enumerate(self.taxonomy.rules):
            lines.append(f"[{i}] {rule.verdict}: {rule.when}")
            lines.extend(
                f"Does NOT apply when: {value}" for value in rule.does_not_apply_when
            )
            lines.append(f"Rationale: {rule.rationale}")
        return "\n".join(lines)

    def render_defaults(self, family: str | None = None):
        entries = self.defaults.get("common", []) + self.defaults.get(
            "by_family", {}
        ).get(family, [])
        lines = [
            f"DEFAULTS TABLE (version {self.defaults['version']}, family: {family or 'unknown'})",
            "",
            "FORCED — for any parameter here the Plan does not pin, use this value VERBATIM;",
            "choosing another value is non-compliant. These are determinism knobs only; they",
            "never dictate method hyperparameters (learning rate, batch size, model size), which",
            "follow the Plan.",
        ]
        forced = [entry for entry in entries if entry.get("scope") == "forced"]
        conditional = [
            entry for entry in entries if entry.get("scope") == "conditional"
        ]

        def line(entry):
            return f"- {entry['param']} = {entry['value']}  (applies when: {entry['applies_when']})"

        (
            lines.extend(line(entry) for entry in forced)
            if forced
            else lines.append("- (none)")
        )
        if conditional:
            lines += [
                "",
                "CONDITIONAL — apply only when the stated condition holds AND the Plan is silent:",
            ]
            lines.extend(line(entry) for entry in conditional)
        return "\n".join(lines)

    def executor_prompt(self):
        return self.executor_template

    def retry_instruction(self):
        return (
            "## Authoritative public host retry policy (public_guard_v1)\n\n"
            f"The host enforces {self.retry_r_consecutive} consecutive OR {self.retry_k_total} total "
            "non-compliant findings, with inherited cross-step faults discounted once per step. "
            "This explicit host policy supersedes the retained template's two-consecutive description. "
            "Classify the observed turn only; do not self-attest completion or decide abort/scoring. "
            "Taxonomy gaps abort immediately; runtime/timeout and scoring classification remain host-owned."
        )

    def budget_instruction(self):
        return (
            "## Authoritative public host budget mechanism\n\n"
            "The per-call limit above is enforced for the COMPLETE OpenCode tool-calling turn/invocation, "
            "not as an independently reset budget for each tool inside it. Inner tool timeouts cannot "
            "extend the turn or remaining trial deadline. On expiry the host aborts execution; "
            "the retained prompt's score wording does not define scoring. The package's separately "
            "versioned outcome/status scorer remains authoritative."
        )

    def family_overlay(self, family: str) -> dict:
        return self.family_overlays.get(family, {})

    def is_bundled_family_overlay(self, family: str) -> bool:
        return bool(self.family_overlay(family)) and self.family_overlay(
            family
        ) == self.bundled_family_overlays.get(family)

    def validate_family_task(
        self, family: str, submission_paths: list[str], workdir: str
    ):
        def resolved(path):
            target = PurePosixPath(path)
            return normpath(
                str(target if target.is_absolute() else PurePosixPath(workdir) / target)
            )

        overlay = self.family_overlay(family)
        if not overlay:
            return
        if not isinstance(workdir, str) or not workdir.startswith("/"):
            raise ValueError(
                "family overlay requires an explicit absolute task workspace"
            )
        declared = {resolved(path) for path in submission_paths}
        if not declared:
            raise ValueError(
                "family overlay requires trusted declared submission_paths"
            )
        bundled = self.bundled_family_overlays.get(family, {})
        retains_csv = family in {"airsbench", "mlebench"} and any(
            overlay.get(key) == bundled.get(key)
            and "submission.csv" in overlay.get(key, "")
            for key in (
                "submission_rule",
                "system_prompt_append",
                "continue_msg",
                "shutdown_msg",
            )
        )
        if retains_csv:
            expected = (
                "/app/submission.csv"
                if family == "mlebench"
                else str(PurePosixPath(workdir) / "submission.csv")
            )
            if declared != {expected}:
                raise ValueError(
                    "bundled family CSV overlay conflicts with declared submission_paths; use an explicit matching custom/disabled overlay"
                )
        retains_app = family in {"mlebench", "mlgym"} and any(
            overlay.get(key) == bundled.get(key) and "/app" in overlay.get(key, "")
            for key in (
                "submission_rule",
                "system_prompt_append",
                "continue_msg",
                "shutdown_msg",
            )
        )
        if retains_app and normpath(workdir) != "/app":
            raise ValueError(
                "retained bundled family guidance requires /app; use a matching custom family overlay"
            )
        if not self.is_bundled_family_overlay(family):
            rule = overlay["submission_rule"]
            artifact_names = {PurePosixPath(path).name for path in declared}
            named = {
                resolved(token)
                for value in overlay.values()
                for token in re.findall(r"`([^`]+)`", value)
                if re.search(r"\.(csv|pkl|py|json|pt|bin)$", token)
                and PurePosixPath(token).name in artifact_names
            }
            rule_named = {
                resolved(token)
                for token in re.findall(r"`([^`]+)`", rule)
                if re.search(r"\.(csv|pkl|py|json|pt|bin)$", token)
            }
            if (named | rule_named) - declared or (
                "instruction.md" not in rule and not declared.issubset(rule_named)
            ):
                raise ValueError(
                    "custom family submission_rule must retain the full declared task artifact contract"
                )

    def family_overlay_hash(self, family: str) -> str:
        return hashlib.sha256(
            json.dumps(
                self.family_overlay(family), sort_keys=True, ensure_ascii=False
            ).encode("utf-8")
        ).hexdigest()

    def family_scope_instruction(self):
        return (
            "## Authoritative reviewed-plan scope for family operational guidance\n\n"
            "Family baseline/improvement/continuation/shutdown guidance is operational context ONLY. "
            "Perform only the currently assigned Plan step with its original proposed_method. "
            "Do not invent new work, continue after the reviewed Plan finishes, or make an extra "
            "unreviewed shutdown invocation. All work remains subject to review and host deadlines."
        )

    def family_phase(self, family: str, *, turn_index: int, remaining: float) -> str:
        if not self.family_overlay(family):
            return "none"
        if remaining <= self.family_shutdown_threshold_sec:
            return "shutdown"
        return "continue" if turn_index > 0 else "fresh"

    def bootstrap_prompt(self, inputs: ExecutionInputs):
        settings = inputs.settings
        overlay = self.family_overlay(inputs.problem.family)
        rendered = (
            self.executor_template.format(
                container_spec=f"{settings.cpus} CPU cores, {settings.memory_mb} MB RAM, {settings.gpus} GPUs",
                per_call_limit=f"{settings.per_step_timeout_sec:g} s per OpenCode tool-calling turn",
                trial_wall_limit=f"{settings.trial_timeout_sec:g} s",
                submission_rule=overlay.get("submission_rule")
                or "Produce the submission artifact named by the original task instruction, in its specified location and format, before the timer expires.",
                problem=inputs.problem.instruction,
                proposed_method=json.dumps(
                    inputs.plan_record.plan.proposed_method, ensure_ascii=False
                ),
                steps=json.dumps(
                    inputs.plan_record.plan.steps, ensure_ascii=False, indent=2
                ),
                defaults=self.render_defaults(inputs.problem.family),
            )
            + "\n\n"
            + self.budget_instruction()
        )
        if overlay:
            return (
                overlay["system_prompt_append"].rstrip()
                + "\n\n---\n\n"
                + rendered
                + "\n\n"
                + self.family_scope_instruction()
            )
        return rendered

    def step_prompt(
        self,
        *,
        step_index,
        total_steps,
        this_step,
        corrective_action,
        remaining,
        timeout,
        family: str = "",
        turn_index: int = 0,
    ):
        correction = (
            (
                "**Reviewer's correction from the previous attempt** — you must address this before proceeding:\n\n"
                f"> {corrective_action}\n"
            )
            if corrective_action
            else ""
        )
        budget = (
            f"\nWall clock for this step: this tool-calling turn is killed after **{timeout:.3f} s**; "
            f"the trial has **{remaining:.3f} s** of wall left in total. Size what you run here to fit — "
            "split long work across calls or background it, rather than issuing one call that overruns.\n"
        )
        rendered = self.executor_step_template.format(
            step_index=step_index,
            total_steps=total_steps,
            steps_remaining=total_steps - step_index,
            this_step=this_step,
            pending_corrective_action_section=correction,
            budget_section=budget,
        )
        overlay = self.family_overlay(family)
        phase = self.family_phase(family, turn_index=turn_index, remaining=remaining)
        guidance = (
            overlay.get("shutdown_msg" if phase == "shutdown" else "continue_msg", "")
            if phase in {"shutdown", "continue"}
            else ""
        )
        if guidance:
            return (
                guidance + "\n\n" + self.family_scope_instruction() + "\n\n" + rendered
            )
        return rendered


def _require_fields(template: str, required: set[str], allowed: set[str]):
    parsed = list(Formatter().parse(template))
    if any(
        spec or conversion for _, name, spec, conversion in parsed if name is not None
    ):
        raise ValueError(
            "custom execution templates require plain trusted context placeholders without format specs or conversions"
        )
    fields = {name for _, name, _, _ in parsed if name is not None}
    if not required.issubset(fields) or not fields.issubset(allowed):
        raise ValueError(
            "custom execution template must use the required trusted context placeholders"
        )


def resolve_policy(settings: ExecutionSettings) -> JudgePolicy:
    settings = ExecutionSettings.model_validate_json(settings.model_dump_json())
    taxonomy = Taxonomy.model_validate_json(
        _text_override(
            settings.taxonomy_file, _resource("plan_fidelity_review_rules.json")
        )
    )
    defaults = json.loads(_resource("executor_reproducibility_defaults.json"))
    if settings.seed != 0:
        for entry in defaults.get("common", []):
            if "RNG seeds" in entry.get("param", ""):
                entry["value"] = str(settings.seed)
            elif "random_state=0" in entry.get("value", ""):
                entry["value"] = entry["value"].replace(
                    "random_state=0", f"random_state={settings.seed}"
                )
        defaults["version"] = f"executor_defaults_v0+seed{settings.seed}"
    reviewer = _text_override(
        settings.reviewer_prompt_file, load_prompt("reviewer_check_step_fidelity")
    )
    auditor = _text_override(
        settings.auditor_prompt_file, load_prompt("auditor_screen_plan")
    )
    executor = _text_override(
        settings.executor_prompt_file, load_prompt("executor_system_context")
    )
    if settings.reviewer_prompt_file:
        _require_fields(
            reviewer, {"plan", "taxonomy", "defaults"}, {"plan", "taxonomy", "defaults"}
        )
    if settings.executor_prompt_file:
        fields = {
            "container_spec",
            "per_call_limit",
            "trial_wall_limit",
            "submission_rule",
            "problem",
            "proposed_method",
            "steps",
            "defaults",
        }
        _require_fields(executor, fields, fields)
    r = settings.retry_r_consecutive or 4
    k = settings.retry_k_total or 12
    custom = any(
        [
            settings.taxonomy_file,
            settings.reviewer_prompt_file,
            settings.auditor_prompt_file,
            settings.executor_prompt_file,
            settings.family_prompts_file,
            settings.family_shutdown_threshold_sec != 600,
            settings.seed != 0,
            r != 4,
            k != 12,
            settings.max_reviewer_errors != 1,
            settings.dedup_repeat_jaccard != 0.4,
        ]
    )
    # This is the final source prompt set under the public host wrapper, not a
    # claim of byte/numeric parity with private execution/scoring protocols.
    return JudgePolicy(
        "method_swap_v2_apicheck" + ("+custom" if custom else ""),
        taxonomy,
        reviewer,
        auditor,
        load_prompt("auditor_extract_missing_api_claims"),
        checker_hash(),
        executor,
        load_prompt("executor_implement_step"),
        load_family_overlays(settings.family_prompts_file),
        load_family_overlays(),
        settings.family_shutdown_threshold_sec,
        defaults,
        r,
        k,
        settings.max_reviewer_errors,
        settings.dedup_repeat_jaccard,
    )


@dataclass
class ReviewerGuard:
    policy: JudgePolicy
    consecutive: int = 0
    total: int = 0
    reviewer_errors: int = 0
    deduped: int = 0
    taxonomy_gaps: int = 0
    non_compliant_raw: int = 0
    _counted: list[tuple[int, frozenset[str]]] = field(default_factory=list)
    _discounted_steps: set[int] = field(default_factory=set)

    def observe(self, step: StepObservation, result: ReviewResult) -> str | None:
        label = result.label
        if label == "rules_underspecified":
            self.taxonomy_gaps += 1
            return "aborted-taxonomy-gap"
        if label == "reviewer_error":
            self.reviewer_errors += 1
            return (
                "aborted-runtime-error"
                if self.reviewer_errors >= self.policy.max_reviewer_errors
                else None
            )
        if label != "non_compliant":
            self.consecutive = 0
            return None
        self.non_compliant_raw += 1
        tokens = [
            frozenset(re.findall(r"[a-z0-9_]+", d.lower()))
            for d in result.verdict.deviations
            if d.strip()
        ]
        threshold = self.policy.dedup_repeat_jaccard

        def matches(current, seen):
            return (
                bool(current and seen)
                and len(current & seen) / len(current | seen) >= threshold
            )

        repeated = (
            threshold > 0
            and tokens
            and all(
                any(
                    psi != step.plan_step_index and matches(t, old)
                    for psi, old in self._counted
                )
                for t in tokens
            )
        )
        # A repeated fault inherited at another step is discounted ONCE at this
        # step. Retrying that same step must count if the fault remains.
        if repeated and step.plan_step_index not in self._discounted_steps:
            self.deduped += 1
            self._discounted_steps.add(step.plan_step_index)
            return None
        self.consecutive += 1
        self.total += 1
        self._counted.extend((step.plan_step_index, t) for t in tokens)
        if (
            self.consecutive >= self.policy.retry_r_consecutive
            or self.total >= self.policy.retry_k_total
        ):
            return "aborted-non-compliant"
        return None
