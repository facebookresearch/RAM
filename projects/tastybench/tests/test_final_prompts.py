# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Final prompt roster, parser, and installed-resource integrity regressions."""

import hashlib
import inspect
import json
from importlib.resources import files

import pytest

from tastybench import cli, workflows
from tastybench.prompts import (
    FINAL_PROMPT_NAMES,
    FINAL_PROMPT_SET,
    load_prompt,
    prompt_name,
)


def test_exact_final_prompt_roster():
    expected = {
        "planner_generate_plan",
        "auditor_screen_plan",
        "executor_system_context",
        "executor_implement_step",
        "reviewer_check_step_fidelity",
        "selector_compare_plan_pair",
        "auditor_extract_missing_api_claims",
        "diversity_judge_cluster_methods",
    }
    assert FINAL_PROMPT_NAMES == expected
    root = files("tastybench").joinpath("prompt_templates")
    assert {p.name for p in root.iterdir() if p.name.endswith(".md")} == {
        name + ".md" for name in expected
    }
    assert not files("tastybench").joinpath("reference_prompts").is_dir()
    assert FINAL_PROMPT_SET == "final_v2"
    for name in expected:
        assert load_prompt(name).strip()


@pytest.mark.parametrize(
    "name",
    [
        "planner_generation",
        "planner_auditor",
        "reviewer_step",
        "executor_public_v1",
        "selector_top1_bare",
        "../planner_generate_plan",
        "planner_generation_v2",
        "planner_auditor_v2",
        "auditor_premises",
        "executor_bootstrap",
        "executor_step_msg",
        "reviewer_step_v2",
        "selector_pairwise_structured_v2",
        "approach_diversity_v3",
        "public_task_generation_v1",
        "selector_top1_bare_v2",
        "selector_top1_structured_v2",
        "selector_listwise_bare_v2",
        "selector_listwise_structured_v2",
        "selector_pairwise_bare_v2",
    ],
)
def test_retired_or_unsafe_prompt_names_rejected(name):
    with pytest.raises(ValueError, match="retired"):
        load_prompt(name)


def test_provenance_matches_all_live_resources():
    root = files("tastybench").joinpath("prompt_templates")
    provenance = json.loads(
        root.joinpath("provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["kind"] == "final_live_prompt_set"
    assert {p["file"] for p in provenance["templates"]} == {
        p + ".md" for p in FINAL_PROMPT_NAMES
    } | {"airsbench.yaml", "mlebench.yaml", "mlgym.yaml"}
    for row in provenance["templates"]:
        data = root.joinpath(row["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["package_sha256"]
        assert (row["source_sha256"] != row["package_sha256"]) == bool(
            row["sanitations"]
        )
        assert b"opus_5_0" not in data


def test_no_unsupported_runtime_selector_api():
    for f in [workflows.generate, workflows.audit, workflows.select]:
        assert "prompt_variant" not in inspect.signature(f).parameters
    assert list(inspect.signature(prompt_name).parameters) == ["stage"]
    assert prompt_name("planner_generation") == "planner_generate_plan"
    with pytest.raises(ValueError):
        prompt_name("executor_public_v1")
    with pytest.raises(SystemExit):
        cli._parser().parse_args(
            [
                "select",
                "unused",
                "--model",
                "synthetic",
                "--selector-id",
                "s",
                "--output-dir",
                "unused",
                "--reference-prompts",
                "v1",
            ]
        )


def test_final_executor_templates_render_without_unfilled_fields():
    bootstrap = load_prompt("executor_system_context").format(
        container_spec="2 CPU, 8GB RAM, no GPU",
        per_call_limit="60 seconds",
        trial_wall_limit="300 seconds",
        submission_rule="Write submission.csv",
        problem='"synthetic"',
        proposed_method='"synthetic method"',
        steps='["synthetic step"]',
        defaults="{}",
    )
    step = load_prompt("executor_implement_step").format(
        step_index=0,
        total_steps=1,
        steps_remaining=0,
        this_step="synthetic step",
        pending_corrective_action_section="",
        budget_section="Budget: 300 seconds\n",
    )
    assert "{container_spec}" not in bootstrap
    assert "synthetic method" in bootstrap
    assert "synthetic step" in step
    review = load_prompt("reviewer_check_step_fidelity").format(
        plan="{}", taxonomy="synthetic taxonomy", defaults="{}"
    )
    assert '"plan_decision_underspecified": false' in review
    assert "synthetic taxonomy" in review


def test_api_premise_prompt_has_only_package_and_reason_slots():
    from string import Formatter

    template = load_prompt("auditor_extract_missing_api_claims")
    fields = {
        field for _, field, _, _ in Formatter().parse(template) if field is not None
    }
    assert fields == {"packages", "reasons"}
    rendered = template.format(
        packages="numpy==1.26.4", reasons='["numpy.fake_api is absent"]'
    )
    assert "numpy==1.26.4" in rendered
    assert '"premises"' in rendered


@pytest.mark.parametrize(
    "stage,instruction,packages",
    [
        (
            "generation",
            "submission.pkl must be <= 5 MB; final hard cap is 20 MB. data/split/",
            "numpy",
        ),
        (
            "audit",
            "submission.pkl <= 20 MB. Calibrated at 5 hours; actual execution budget is 2h.",
            "numpy",
        ),
        ("audit", "submission.pkl <= 20 MB. Preprocessing took 5 hours.", "numpy"),
        ("audit", "submission.pkl <= 0 MB. 5-hour wall-clock.", "numpy"),
        (
            "generation",
            "submission.pkl <= 5 MB. Do not use data/split/; training is under /input/.",
            "numpy",
        ),
        (
            "generation",
            "submission.pkl <= 5 MB. data/split/. Internet access is required.",
            "numpy",
        ),
        (
            "audit",
            "submission.pkl <= 20 MB. 5-hour execution budget. Must initialize from a pretrained checkpoint.",
            "numpy",
        ),
        (
            "audit",
            "submission.pkl <= 20 MB. 5-hour wall-clock.",
            "packages not provided",
        ),
    ],
)
def test_contradictory_final_resource_evidence_rejected(stage, instruction, packages):
    from tastybench.prompts import require_final_contract
    from tastybench.schemas import ProblemRecord

    problem = ProblemRecord(
        family="toy",
        task_id="toy",
        instruction=instruction,
        installed_packages=packages,
    )
    with pytest.raises(ValueError, match="final"):
        require_final_contract(problem, stage)


def test_final_generation_does_not_invent_five_hour_requirement():
    from tastybench.prompts import generation_prompt
    from tastybench.schemas import ProblemRecord

    problem = ProblemRecord(
        family="toy",
        task_id="toy",
        instruction="submission.pkl <= 5 MB. Training data is under data/split/.",
        installed_packages="numpy",
    )
    assert "numpy" in generation_prompt(problem)


@pytest.mark.parametrize(
    "statement",
    [
        "Do not use the 5-hour execution budget.",
        "Execution budget: 5 hours. Actual execution budget is 120s.",
    ],
)
def test_budget_negation_and_seconds_reject(statement):
    from tastybench.prompts import require_final_contract
    from tastybench.schemas import ProblemRecord

    problem = ProblemRecord(
        family="toy",
        task_id="toy",
        instruction="submission.pkl <= 20 MB. " + statement,
        installed_packages="numpy",
    )
    with pytest.raises(ValueError, match="final"):
        require_final_contract(problem, "audit")


@pytest.mark.parametrize(
    "hardware", ["Do not use one H200", "Use one H200 x 2", "Use one H200 × 2"]
)
def test_structured_hardware_negation_or_multiplicity_reject(hardware):
    from tastybench.prompts import require_final_selector_contract
    from tastybench.schemas import ProblemRecord

    problem = ProblemRecord(
        family="toy",
        task_id="toy",
        instruction="submission.pkl <= 5 MB. 5-hour execution budget.",
        installed_packages=hardware,
    )
    with pytest.raises(ValueError, match="final"):
        require_final_selector_contract(problem, "pairwise-structured")
