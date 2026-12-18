# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import dataclasses
import json
import shlex
from importlib.resources import files

import pytest
import yaml
from test_execution_core import inputs, run

from tastybench.execution.policy import (
    FAMILY_OVERLAY_MODE,
    load_family_overlays,
    resolve_policy,
)


@pytest.mark.parametrize("family", ["airsbench", "mlebench", "mlgym"])
def test_packaged_family_prompt_values_are_consumed_exactly(inputs, family):
    overlay = load_family_overlays()[family]
    source = yaml.safe_load(
        files("tastybench").joinpath("prompt_templates", family + ".yaml").read_text()
    )
    assert overlay == source["prompts"]
    inputs.problem.family = inputs.plan_record.family = family
    policy = resolve_policy(inputs.settings)
    system = policy.bootstrap_prompt(inputs)
    assert system.startswith(overlay["system_prompt_append"])
    assert overlay["submission_rule"] in system
    assert policy.family_scope_instruction() in system
    assert "evals/researchtaste" not in system
    first = policy.step_prompt(
        step_index=0,
        total_steps=2,
        this_step="step A",
        corrective_action="",
        remaining=1000,
        timeout=100,
        family=family,
        turn_index=0,
    )
    continued = policy.step_prompt(
        step_index=1,
        total_steps=2,
        this_step="step B",
        corrective_action="",
        remaining=1000,
        timeout=100,
        family=family,
        turn_index=1,
    )
    shutdown = policy.step_prompt(
        step_index=1,
        total_steps=2,
        this_step="step B",
        corrective_action="",
        remaining=600,
        timeout=100,
        family=family,
        turn_index=1,
    )
    assert first.startswith("You are now on **plan step")
    assert continued.startswith(overlay["continue_msg"])
    assert shutdown.startswith(overlay["shutdown_msg"])
    assert (
        policy.family_scope_instruction() in continued
        and policy.family_scope_instruction() in shutdown
    )
    assert "Do exactly this step now" in shutdown


def test_unknown_family_does_not_borrow_any_overlay(inputs):
    policy = resolve_policy(inputs.settings)
    assert policy.family_overlay("unknown") == {}
    assert policy.family_phase("unknown", turn_index=2, remaining=1) == "none"
    system = policy.bootstrap_prompt(inputs)
    assert (
        "AIRS-Bench" not in system
        and "MLE-bench" not in system
        and "ML-GYM" not in system
    )
    assert "submission artifact named by the original task instruction" in system


def test_all_family_values_are_protocol_bound_even_when_selected_family_differs(inputs):
    policy = resolve_policy(inputs.settings)
    overlays = {name: dict(value) for name, value in policy.family_overlays.items()}
    overlays["mlebench"]["shutdown_msg"] += " Changed operational guidance."
    modified = dataclasses.replace(policy, family_overlays=overlays)
    assert modified.hash() != policy.hash()
    assert modified.family_overlay_hash("airsbench") == policy.family_overlay_hash(
        "airsbench"
    )


def test_family_continuation_never_adds_unreviewed_calls_after_plan(inputs):
    inputs.problem.family = inputs.plan_record.family = "mlgym"
    result, calls = run(inputs, [])
    assert result.status == "completed" and len(calls) == 2
    assert "Continue improving your solution" not in calls[0][0]
    assert "Continue improving your solution for this ML-GYM task" in calls[1][0]
    assert [row["family_phase"] for row in result.step_trace] == ["fresh", "continue"]
    assert all(row["family_overlay_hash"] for row in result.step_trace)


def test_explicit_custom_family_override_is_hashed_and_null_disables(inputs, tmp_path):
    path = tmp_path / "families.yaml"
    path.write_text("families:\n  airsbench: null\n", encoding="utf-8")
    original = resolve_policy(inputs.settings)
    inputs.settings.family_prompts_file = str(path)
    custom = resolve_policy(inputs.settings)
    assert (
        custom.name == "plan_fidelity_with_api_checks_v1+custom"
        and custom.hash() != original.hash()
    )
    assert custom.family_overlay("airsbench") == {}
    assert custom.family_overlay("mlgym") == original.family_overlay("mlgym")


@pytest.mark.parametrize(
    "invalid",
    [
        "families: []",
        "unexpected: true",
        "families:\n  test:\n    continue_msg: only-one-key",
    ],
)
def test_custom_family_config_fails_closed(inputs, tmp_path, invalid):
    path = tmp_path / "bad.yaml"
    path.write_text(invalid, encoding="utf-8")
    inputs.settings.family_prompts_file = str(path)
    with pytest.raises(ValueError):
        resolve_policy(inputs.settings)


def test_supported_open_code_capability_and_actual_overlay_payloads(
    tmp_path, monkeypatch
):
    pytest.importorskip("harbor")
    from harbor.environments.base import ExecResult
    from harbor.models.agent.context import AgentContext
    from test_harbor_execution import fake_roles, make_agent, make_env

    from tastybench.execution.harbor_agent import METADATA_KEY
    from tastybench.execution.models import ExecutionInputs, ExecutionSettings
    from tastybench.providers import ProviderConfig
    from tastybench.schemas import Plan, PlanRecord, ProblemRecord

    cfg = ProviderConfig(model="synthetic", api_key_env="TEST_FAMILY_KEY")
    monkeypatch.setenv("TEST_FAMILY_KEY", "synthetic-family-secret")
    auditor = tmp_path / "auditor.md"
    executor = tmp_path / "executor.md"
    auditor.write_text("Audit this explicitly authored CSV task.", encoding="utf-8")
    executor.write_text(
        "{problem}\n{proposed_method}\n{steps}\n{defaults}\n{container_spec}\n{per_call_limit}\n{trial_wall_limit}\n{submission_rule}",
        encoding="utf-8",
    )
    execution = ExecutionInputs(
        problem=ProblemRecord(
            family="airsbench",
            task_id="authored",
            instruction="Authored CSV task.",
            installed_packages="numpy==2.0",
        ),
        plan_record=PlanRecord(
            family="airsbench",
            task_id="authored",
            planner_id="toy",
            idea_index=0,
            plan=Plan(
                problem_statement="toy",
                proposed_method="fixed",
                steps=["step A", "step B"],
                expected_effect="toy",
            ),
        ),
        settings=ExecutionSettings(
            executor=cfg,
            auditor=cfg,
            reviewer=cfg,
            auditor_prompt_file=str(auditor),
            executor_prompt_file=str(executor),
        ),
    )
    fake_roles(monkeypatch)

    async def scenario():
        agent = make_agent(tmp_path, execution)
        agent.environment_configuration["submission_paths"] = [
            "/home/agent/task/submission.csv"
        ]
        env = make_env(tmp_path, execution.settings)
        env.task_env_config.workdir = "/home/agent/task"
        original = env.exec

        async def exec_with_prepared_files(command, **kwargs):
            if "Path('instruction.md')" in shlex.split(command)[-1]:
                return ExecResult(
                    return_code=0, stdout=json.dumps(execution.problem.instruction)
                )
            return await original(command, **kwargs)

        env.exec = exec_with_prepared_files
        await agent.setup(env)
        context = AgentContext()
        await agent.run(execution.problem.instruction, env, context)
        assert agent.loop_result.status == "completed"
        calls = [
            (command, kwargs)
            for command, kwargs in env.commands
            if command.startswith("timeout ")
        ]
        assert len(calls) == 2
        system = json.loads(calls[0][1]["env"]["OPENCODE_CONFIG_CONTENT"])["agent"][
            "tastybench"
        ]["prompt"]
        assert system.startswith(agent.family_overlay["system_prompt_append"])
        second = shlex.split(calls[1][0])
        assert agent.family_overlay["continue_msg"] in second[second.index("--") + 1]
        assert "--session" in second and "--continue" not in second
        assert (
            context.metadata[METADATA_KEY]["family_overlay_mode"] == FAMILY_OVERLAY_MODE
        )
        assert context.metadata[METADATA_KEY][
            "family_overlay_hash"
        ] == agent.policy.family_overlay_hash("airsbench")

    asyncio.run(scenario())


@pytest.mark.parametrize("family", ["airsbench", "mlebench"])
def test_bundled_csv_overlay_rejects_pkl_only_artifact_contract(inputs, family):
    policy = resolve_policy(inputs.settings)
    with pytest.raises(ValueError, match="CSV overlay conflicts"):
        policy.validate_family_task(family, ["/app/submission.pkl"], "/app")
    policy.validate_family_task(family, ["/app/submission.csv"], "/app")


def test_explicit_custom_overlay_can_match_alternate_workspace_and_artifact(
    inputs, tmp_path
):
    override = {
        "families": {
            "mlebench": {
                "system_prompt_append": "Use the caller's declared workspace and artifact.",
                "continue_msg": "Continue only the assigned plan step.",
                "shutdown_msg": "Finish only the assigned step within the host budget.",
                "submission_rule": "Produce `/workspace/submission.pkl` exactly as instruction.md states.",
            }
        }
    }
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(override), encoding="utf-8")
    inputs.settings.family_prompts_file = str(path)
    policy = resolve_policy(inputs.settings)
    assert not policy.is_bundled_family_overlay("mlebench")
    policy.validate_family_task("mlebench", ["/workspace/submission.pkl"], "/workspace")
    with pytest.raises(ValueError, match="artifact contract"):
        policy.validate_family_task("mlebench", ["/workspace/other.pkl"], "/workspace")
    with pytest.raises(ValueError, match="artifact contract"):
        policy.validate_family_task("mlebench", ["/other/submission.pkl"], "/workspace")
    policy.validate_family_task("mlebench", ["submission.pkl"], "/workspace")


def test_partial_custom_overlay_preserves_bundled_workspace_constraint(
    inputs, tmp_path
):
    overlay = dict(load_family_overlays()["mlgym"])
    overlay["continue_msg"] = "Continue only the assigned step."
    path = tmp_path / "partial.yaml"
    path.write_text(yaml.safe_dump({"families": {"mlgym": overlay}}), encoding="utf-8")
    inputs.settings.family_prompts_file = str(path)
    policy = resolve_policy(inputs.settings)
    assert not policy.is_bundled_family_overlay("mlgym")
    with pytest.raises(ValueError, match="requires /app"):
        policy.validate_family_task(
            "mlgym", ["/workspace/submission.pkl"], "/workspace"
        )
    policy.validate_family_task("mlgym", ["/app/submission.pkl"], "/app")


def test_disabled_overlay_uses_only_declared_task_contract(inputs, tmp_path):
    path = tmp_path / "disabled.yaml"
    path.write_text("families:\n  airsbench: null\n", encoding="utf-8")
    inputs.settings.family_prompts_file = str(path)
    policy = resolve_policy(inputs.settings)
    policy.validate_family_task(
        "airsbench", ["/workspace/submission.pkl"], "/workspace"
    )
    assert policy.family_overlay("airsbench") == {}


@pytest.mark.parametrize("execute", [False, True])
def test_fleet_csv_artifact_mismatch_stops_before_any_writes(tmp_path, execute):
    from test_execution_runner import full_fixture

    from tastybench.execution.runner import run_fleet
    from tastybench.execution.tasks import PreparedTaskSpec

    # Author a regular prepared fixture in a fresh location, changing identity
    # and declared artifact together; no source task or live model is touched.
    data, spec, settings = full_fixture.__wrapped__(tmp_path)
    for problem in data.problems:
        problem.family = "mlebench"
    for plan in data.plans:
        plan.family = "mlebench"
    declaration = {
        **spec.public_metadata(),
        "family": "mlebench",
        "task_dir": spec.task_dir,
    }
    spec = PreparedTaskSpec(**declaration)

    async def forbidden(*args, **kwargs):
        pytest.fail("artifact mismatch must not invoke a runner")

    with pytest.raises(ValueError, match="CSV overlay conflicts"):
        asyncio.run(
            run_fleet(
                data,
                [spec],
                settings,
                execute=execute,
                output_dir=tmp_path / "out",
                trial_runner=forbidden,
            )
        )
    assert not (tmp_path / "out").exists()
