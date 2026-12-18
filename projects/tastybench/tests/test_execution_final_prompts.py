# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import dataclasses
import json
import re
from importlib.resources import files

import pytest
from test_execution_core import inputs, run

from tastybench.execution.loop import validate_final_execution
from tastybench.execution.models import (
    ExecutionSettings,
    ReviewerVerdict,
    StepObservation,
)
from tastybench.execution.policy import resolve_policy
from tastybench.execution.roles import RoleClients
from tastybench.prompts import load_prompt


@pytest.mark.parametrize(
    "unknown", ["", "unsupported-policy", "plan_fidelity_with_api_checks_v1+custom"]
)
def test_unknown_execution_policy_names_are_rejected(inputs, unknown):
    values = inputs.settings.model_dump(mode="json")
    values["policy_name"] = unknown
    with pytest.raises(ValueError):
        ExecutionSettings.model_validate_json(json.dumps(values))
    with pytest.raises(ValueError):
        resolve_policy(inputs.settings.model_copy(update={"policy_name": unknown}))


def test_final_policy_loads_only_live_source_templates(inputs):
    policy = resolve_policy(inputs.settings)
    assert (
        policy.name == inputs.settings.policy_name == "plan_fidelity_with_api_checks_v1"
    )
    assert (policy.retry_r_consecutive, policy.retry_k_total) == (4, 12)
    assert policy.auditor_template == load_prompt("auditor_screen_plan")
    assert policy.reviewer_template == load_prompt("reviewer_check_step_fidelity")
    assert policy.executor_template == load_prompt("executor_system_context")
    assert policy.executor_step_template == load_prompt("executor_implement_step")
    assert {
        path.name
        for path in files("tastybench").joinpath("execution", "policies").iterdir()
    } == {"executor_reproducibility_defaults.json", "plan_fidelity_review_rules.json"}
    assert policy.taxonomy.version == "plan_fidelity_rules_v1"
    assert policy.defaults["version"] == "executor_reproducibility_v1"
    assert (
        dataclasses.replace(
            policy, executor_step_template=policy.executor_step_template + "\nchanged"
        ).hash()
        != policy.hash()
    )


def test_bootstrap_is_actual_source_format_with_trusted_host_context(inputs):
    policy = resolve_policy(inputs.settings)
    expected = load_prompt("executor_system_context").format(
        container_spec="2 CPU cores, 8192 MB RAM, 0 GPUs",
        per_call_limit="3600 s per OpenCode tool-calling turn",
        trial_wall_limit="18000 s",
        submission_rule="Produce the submission artifact named by the original task instruction, in its specified location and format, before the timer expires.",
        problem=inputs.problem.instruction,
        proposed_method=json.dumps(
            inputs.plan_record.plan.proposed_method, ensure_ascii=False
        ),
        steps=json.dumps(inputs.plan_record.plan.steps, ensure_ascii=False, indent=2),
        defaults=policy.render_defaults(inputs.problem.family),
    )
    rendered = policy.bootstrap_prompt(inputs)
    assert rendered == expected + "\n\n" + policy.budget_instruction()
    assert (
        re.findall(r"```json\n(.*?)\n```", rendered, re.S)[0]
        == inputs.problem.instruction
    )
    assert "COMPLETE OpenCode tool-calling turn" in rendered
    assert (
        "separately versioned outcome/status scorer remains authoritative" in rendered
    )
    assert "FORCED" in rendered and "random.seed" in rendered
    for name in [
        "container_spec",
        "per_call_limit",
        "trial_wall_limit",
        "problem",
        "proposed_method",
        "steps",
        "defaults",
    ]:
        assert "{" + name + "}" not in rendered


def test_live_step_template_tracks_correction_and_remaining_steps(inputs):
    policy = resolve_policy(inputs.settings)
    first = policy.step_prompt(
        step_index=0,
        total_steps=2,
        this_step="step A",
        corrective_action="",
        remaining=100.125,
        timeout=50.25,
    )
    assert first.startswith("You are now on **plan step 0 of 2** (2 remaining).")
    assert "Reviewer's correction" not in first
    assert "**50.250 s**" in first and "**100.125 s**" in first
    retry = policy.step_prompt(
        step_index=1,
        total_steps=2,
        this_step="step B",
        corrective_action="Undo method change",
        remaining=40,
        timeout=30,
    )
    assert "(1 remaining)" in retry and "> Undo method change" in retry
    assert (
        "{budget_section}" not in retry
        and "{pending_corrective_action_section}" not in retry
    )


def test_review_keeps_source_text_and_appends_hashed_host_policy(inputs):
    class Fake:
        prompts = []

        async def complete(self, prompt):
            self.prompts.append(prompt)
            return json.dumps(
                {
                    "verdict": "compliant",
                    "plan_decision_underspecified": True,
                    "decision_underspecified_note": "Metric/split/tie-break not pinned",
                }
            )

    fake = Fake()
    policy = resolve_policy(inputs.settings)
    result = asyncio.run(
        RoleClients(inputs.settings, policy, reviewer=fake).review(
            inputs, StepObservation(step_index=0, plan_step_index=0)
        )
    )
    expected = load_prompt("reviewer_check_step_fidelity").format(
        plan=inputs.plan_record.plan.model_dump_json(indent=2),
        taxonomy=policy.render_taxonomy(),
        defaults=policy.render_defaults(inputs.problem.family),
    )
    assert fake.prompts[0].startswith(expected)
    assert "Two consecutive `non_compliant` verdicts" in fake.prompts[0]
    assert "host enforces 4 consecutive OR 12 total" in fake.prompts[0]
    assert result.verdict.plan_decision_underspecified
    assert (
        result.verdict.decision_underspecified_note
        == "Metric/split/tie-break not pinned"
    )
    source_shape = json.loads(
        re.search(r"```json\n(.*?)\n```", expected, re.S).group(1)
    )
    assert set(source_shape) == set(ReviewerVerdict.model_fields)


def test_unknown_reviewer_fields_are_parse_error_not_ignored(inputs):
    class Fake:
        async def complete(self, prompt):
            return '{"verdict":"compliant","invented_advisory":true}'

    result = asyncio.run(
        RoleClients(
            inputs.settings, resolve_policy(inputs.settings), reviewer=Fake()
        ).review(inputs, StepObservation(step_index=0, plan_step_index=0))
    )
    assert result.error_kind == "parse" and result.verdict is None


@pytest.mark.parametrize("change", ["budget", "cap", "packages"])
def test_final_contract_never_silently_falls_back(inputs, change):
    if change == "budget":
        inputs.settings.trial_timeout_sec = 3600
    elif change == "cap":
        inputs.problem.instruction = "Authored task. 5-hour wall-clock. Output is CSV."
    else:
        inputs.problem.installed_packages = ""
    with pytest.raises(ValueError, match="custom auditor AND executor"):
        run(inputs, [])


def test_incompatible_task_requires_explicit_complete_custom_files(inputs, tmp_path):
    inputs.problem.instruction = "Authored generic CSV task with a 2-hour budget."
    inputs.settings.trial_timeout_sec = 7200
    auditor = tmp_path / "auditor.md"
    executor = tmp_path / "executor.md"
    auditor.write_text("Audit the explicit generic task contract.", encoding="utf-8")
    executor.write_text(
        "{problem}\n{proposed_method}\n{steps}\n{defaults}\n{container_spec}\n{per_call_limit}\n{trial_wall_limit}\n{submission_rule}",
        encoding="utf-8",
    )
    inputs.settings.auditor_prompt_file = str(auditor)
    with pytest.raises(ValueError):
        validate_final_execution(inputs)
    inputs.settings.executor_prompt_file = str(executor)
    validate_final_execution(inputs)
    assert (
        resolve_policy(inputs.settings).name
        == "plan_fidelity_with_api_checks_v1+custom"
    )
    result, _ = run(inputs, [])
    assert result.status == "completed"
    executor.write_text(
        "Custom policy without the Plan or trusted budget context", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="trusted context"):
        validate_final_execution(inputs)


def test_default_audit_uses_final_source_and_actual_packages(inputs):
    class Fake:
        prompts = []

        async def complete(self, prompt):
            self.prompts.append(prompt)
            return '{"feasible":true}'

    fake = Fake()
    result = asyncio.run(
        RoleClients(
            inputs.settings, resolve_policy(inputs.settings), auditor=fake
        ).audit(inputs, "numpy==2.0")
    )
    assert result.verdict.feasible
    assert fake.prompts[0].startswith(load_prompt("auditor_screen_plan").strip())
    assert "## Installed packages\n\nnumpy==2.0" in fake.prompts[0]
    assert "## Task instruction\n\n" + inputs.problem.instruction in fake.prompts[0]


@pytest.mark.parametrize("role", ["reviewer", "executor"])
@pytest.mark.parametrize("invalid", ["{plan:{unknown}}", "{plan:invalid}", "{plan!q}"])
def test_custom_format_specs_and_conversions_rejected_in_preflight(
    inputs, tmp_path, role, invalid
):
    if role == "reviewer":
        text = "{plan}\n{taxonomy}\n{defaults}".replace("{plan}", invalid)
        field = "reviewer_prompt_file"
    else:
        text = "{problem}\n{proposed_method}\n{steps}\n{defaults}\n{container_spec}\n{per_call_limit}\n{trial_wall_limit}\n{submission_rule}".replace(
            "{problem}", invalid.replace("plan", "problem")
        )
        field = "executor_prompt_file"
    path = tmp_path / (role + ".md")
    path.write_text(text, encoding="utf-8")
    setattr(inputs.settings, field, str(path))
    with pytest.raises(ValueError, match="without format specs or conversions"):
        validate_final_execution(inputs)
