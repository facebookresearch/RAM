# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import json
from pathlib import Path

import pytest

from tastybench.cli import main
from tastybench.data import BenchmarkDataset, save_dataset
from tastybench.execution.cli import _load_spec
from tastybench.execution.models import ExecutionSettings
from tastybench.providers import ProviderConfig
from tastybench.schemas import DatasetManifest, Plan, PlanRecord, ProblemRecord


@pytest.fixture
def execution_inputs(tmp_path):
    spec_file = (
        Path(__file__).parents[1] / "examples/full_synthetic_task/prepared_task.json"
    )
    spec = _load_spec(spec_file)
    problem = ProblemRecord(
        family=spec.family,
        task_id=spec.task_id,
        instruction=(Path(spec.task_dir) / "instruction.md").read_text(
            encoding="utf-8"
        ),
        installed_packages=spec.installed_packages,
    )
    plans = [
        PlanRecord(
            family=spec.family,
            task_id=spec.task_id,
            planner_id="synthetic",
            idea_index=0,
            plan=Plan(
                problem_statement="toy",
                proposed_method="affine",
                steps=["write submission"],
                expected_effect="toy",
            ),
        )
    ]
    bundle = tmp_path / "data"
    save_dataset(
        BenchmarkDataset(
            DatasetManifest(dataset_version="toy", files={}), [problem], plans, []
        ),
        bundle,
    )
    role = ProviderConfig(model="synthetic", api_key_env="SYNTHETIC_KEY")
    auditor_file = tmp_path / "authored-auditor.md"
    executor_file = tmp_path / "authored-executor.md"
    auditor_file.write_text(
        "Audit the authored synthetic task contract.", encoding="utf-8"
    )
    executor_file.write_text(
        "Authored synthetic execution\n{problem}\n{proposed_method}\n{steps}\n{defaults}\n{container_spec}\n{per_call_limit}\n{trial_wall_limit}\n{submission_rule}",
        encoding="utf-8",
    )
    settings = ExecutionSettings(
        executor=role,
        auditor=role,
        reviewer=role,
        auditor_prompt_file=str(auditor_file),
        executor_prompt_file=str(executor_file),
    )
    config = tmp_path / "settings.json"
    config.write_text(settings.model_dump_json(), encoding="utf-8")
    return bundle, spec_file, config


def test_task_info_single_path_supported(capsys):
    spec = Path(__file__).parents[1] / "examples/full_synthetic_task/prepared_task.json"
    assert main(["task-info", "--task-spec", str(spec)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["task"] == "synthetic/affine"
    assert report["normalization"] == {"kind": "leaderboard_percentile", "scale": None}
    assert len(report["normalization_registry_hash"]) == 64


def test_task_info_loads_an_explicit_no_reference_normalizer(
    execution_inputs, capsys, tmp_path
):
    _, authored_spec, _ = execution_inputs
    value = json.loads(authored_spec.read_bytes())
    value.pop("reference_scores")
    value["task_dir"] = str((authored_spec.parent / value["task_dir"]).resolve())
    value.update(higher_is_better=True, normalization={"kind": "identity_clamped01"})
    spec = tmp_path / "identity-task.json"
    spec.write_text(json.dumps(value), encoding="utf-8")
    assert main(["task-info", "--task-spec", str(spec)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["normalization"] == {"kind": "identity_clamped01", "scale": None}
    assert len(report["normalization_registry_hash"]) == 64


def test_task_info_rejects_duplicate_normalization_fields(tmp_path):
    from tastybench.execution.cli import _load_spec

    spec = tmp_path / "ambiguous-task.json"
    spec.write_text(
        '{"normalization":{"kind":"leaderboard_percentile","kind":"identity_clamped01"}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        _load_spec(spec)


@pytest.mark.parametrize("operation", ["run-fleet", "replicate", "run-trial"])
def test_full_cli_default_is_dry_run(execution_inputs, tmp_path, operation, capsys):
    bundle, spec, config = execution_inputs
    out = tmp_path / "out"
    args = [
        operation,
        str(bundle),
        "--task-spec",
        str(spec),
        "--execution-config",
        str(config),
        "--output-dir",
        str(out),
    ]
    if operation == "run-trial":
        args += [
            "--family",
            "synthetic",
            "--task-id",
            "affine",
            "--planner-id",
            "synthetic",
            "--idea-index",
            "0",
        ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"]
    assert not out.exists()


def test_full_cli_empty_selection_fails(execution_inputs, tmp_path):
    bundle, spec, config = execution_inputs
    with pytest.raises(SystemExit):
        main(
            [
                "run-fleet",
                str(bundle),
                "--task-spec",
                str(spec),
                "--execution-config",
                str(config),
                "--output-dir",
                str(tmp_path / "out"),
                "--planner-id",
                "not-a-planner",
            ]
        )


def test_role_settings_json_roundtrip(execution_inputs):
    _, _, config = execution_inputs
    settings = ExecutionSettings.model_validate_json(config.read_text(encoding="utf-8"))
    assert settings.executor.model == "synthetic"


def test_help_does_not_load_harbor():
    import subprocess
    import sys

    script = "import sys; from tastybench.cli import _parser; _parser().format_help(); assert 'harbor' not in sys.modules; assert 'tastybench.execution.harbor_agent' not in sys.modules"
    subprocess.run([sys.executable, "-c", script], check=True)
