# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tastybench.cli import _parser, main
from tastybench.data import load_dataset, prediction_input_hash
from tastybench.schemas import PredictionRecord


def test_help_does_not_import_model_providers():
    script = "import sys; from tastybench.cli import _parser; _parser().format_help(); assert 'tastybench.providers' not in sys.modules; assert 'huggingface_hub' not in sys.modules; assert 'harbor' not in sys.modules"
    subprocess.run([sys.executable, "-c", script], check=True)


def test_offline_scoring_does_not_load_model_or_optional_backends(bundle, tmp_path):
    code = """
import sys
from tastybench.cli import main
assert main(["score", "generation", sys.argv[1], "--bootstrap", "5", "--output", sys.argv[2]]) == 0
assert not {"tastybench.providers", "tastybench.model_cli", "harbor", "huggingface_hub"} & sys.modules.keys()
"""
    subprocess.run(
        [sys.executable, "-c", code, str(bundle), str(tmp_path / "offline.json")],
        check=True,
    )


def test_download_requires_bundle_repo_and_redirects_scored_release(tmp_path, capsys):
    out = tmp_path / "download"
    args = ["download", "--revision", "revision", "--output-dir", str(out)]
    with pytest.raises(SystemExit) as missing:
        main(args)
    assert missing.value.code == 2
    assert "--repo-id" in capsys.readouterr().err
    with pytest.raises(SystemExit) as scored:
        main([*args, "--repo-id", "facebook/TastyBench"])
    assert scored.value.code == 2
    assert (
        "hf download facebook/TastyBench --repo-type dataset" in capsys.readouterr().err
    )
    assert not out.exists()


def test_download_explicit_bundle_repo(bundle, tmp_path, monkeypatch, capsys):
    import shutil
    from types import SimpleNamespace

    out = tmp_path / "download"

    def snapshot_download(**kwargs):
        assert kwargs["repo_id"] == "example/scoring-bundle"
        assert kwargs["revision"] == "pinned"
        assert kwargs["repo_type"] == "dataset"
        assert set(kwargs["allow_patterns"]) == {
            "dataset.json",
            "problems.jsonl",
            "plans.jsonl",
            "outcomes.jsonl",
        }
        shutil.copytree(bundle, kwargs["local_dir"])

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(snapshot_download=snapshot_download),
    )
    assert (
        main(
            [
                "download",
                "--repo-id",
                "example/scoring-bundle",
                "--revision",
                "pinned",
                "--output-dir",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["n_plans"] == 5


def test_validate_and_score(bundle, tmp_path, capsys):
    assert main(["validate", str(bundle)]) == 0
    assert json.loads(capsys.readouterr().out)["n_plans"] == 5
    output = tmp_path / "report.json"
    assert (
        main(
            [
                "score",
                "generation",
                str(bundle),
                "--output",
                str(output),
                "--bootstrap",
                "10",
            ]
        )
        == 0
    )
    assert (
        json.loads(output.read_text(encoding="utf-8"))["per_task"][0]["max_of_n"] == 0.9
    )
    with pytest.raises(SystemExit):
        main(["score", "generation", str(bundle), "--output", str(output)])


def test_bundle_and_external_import(bundle, tmp_path):
    out = tmp_path / "copy"
    args = [
        "bundle",
        "--problems",
        str(bundle / "problems.jsonl"),
        "--plans",
        str(bundle / "plans.jsonl"),
        "--dataset-version",
        "new",
        "--output-dir",
        str(out),
    ]
    assert main(args) == 0
    assert load_dataset(out).manifest.label_state == "pending"
    external = tmp_path / "external"
    assert (
        main(
            [
                "import-outcomes",
                str(out),
                "--outcomes",
                str(bundle / "outcomes.jsonl"),
                "--output-dir",
                str(external),
            ]
        )
        == 0
    )
    assert load_dataset(external).manifest.label_state == "pending"


def test_select_dispatch_defaults_to_final_prompt_set(
    bundle, tmp_path, monkeypatch, capsys
):
    from tastybench import workflows

    called = {}

    def select(data, **kwargs):
        called.update(kwargs)
        return []

    monkeypatch.setattr(workflows, "select", select)
    monkeypatch.setattr("tastybench.model_cli.make_provider", lambda args: object())
    assert (
        main(
            [
                "select",
                str(bundle),
                "--model",
                "synthetic",
                "--selector-id",
                "synthetic",
                "--output-dir",
                str(tmp_path / "run"),
            ]
        )
        == 0
    )
    assert called["prompt_override"] is None
    assert "prompt_variant" not in called
    assert called["config"] == "pairwise-structured"
    assert called["n_orders"] == 1
    assert json.loads(capsys.readouterr().out)["prompt_policy"] == "tastybench_default"


def test_generation_dispatch_defaults_to_final_and_no_execution(
    bundle, tmp_path, monkeypatch, capsys
):
    from tastybench import workflows

    captured = {}
    monkeypatch.setattr("tastybench.model_cli.make_provider", lambda args: object())
    monkeypatch.setattr(
        workflows, "generate", lambda problems, **kwargs: captured.update(kwargs) or []
    )
    assert (
        main(
            [
                "generate",
                str(bundle),
                "--model",
                "synthetic",
                "--planner-id",
                "new",
                "--output-dir",
                str(tmp_path / "generated"),
            ]
        )
        == 0
    )
    assert captured["prompt_override"] is None
    assert "prompt_variant" not in captured
    assert json.loads(capsys.readouterr().out)["prompt_policy"] == "tastybench_default"
    assert not (tmp_path / "generated/outcomes.jsonl").exists()


def test_selection_predictions_cli(bundle, tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    record = PredictionRecord(
        family="synthetic",
        task_id="toy",
        planner_id="toy-planner",
        selector_id="synthetic",
        config="top1-bare",
        ranking=[2],
    )
    record = record.model_copy(
        update={
            "candidate_ids": list(range(5)),
            "input_hash": prediction_input_hash(load_dataset(bundle), record.group_key),
        }
    )
    predictions.write_text(record.model_dump_json() + "\n", encoding="utf-8")
    out = tmp_path / "selection.json"
    assert (
        main(
            [
                "score",
                "selection",
                str(bundle),
                "--predictions",
                str(predictions),
                "--output",
                str(out),
                "--bootstrap",
                "10",
            ]
        )
        == 0
    )
    assert json.loads(out.read_text(encoding="utf-8"))["per_group"][0]["hit_at_1"] == 1


def model_arguments(operation, bundle, output):
    identity_flag = {
        "generate": "--planner-id",
        "audit": "--auditor-id",
        "select": "--selector-id",
    }[operation]
    return [
        operation,
        str(bundle),
        "--model",
        "synthetic",
        identity_flag,
        "synthetic",
        "--output-dir",
        str(output),
    ]


@pytest.mark.parametrize("operation", ["generate", "audit", "select"])
@pytest.mark.parametrize("unsupported_set", ["v1", "v2", "tastybench_default"])
def test_unsupported_reference_prompts_cli_flag_rejected_before_model_or_writes(
    bundle, tmp_path, monkeypatch, capsys, operation, unsupported_set
):
    def forbidden_provider(args):
        pytest.fail("unsupported flags must fail before creating a model provider")

    monkeypatch.setattr("tastybench.model_cli.make_provider", forbidden_provider)
    output = tmp_path / "unsupported"
    with pytest.raises(SystemExit) as error:
        main(
            model_arguments(operation, bundle, output)
            + ["--reference-prompts", unsupported_set]
        )
    assert error.value.code == 2
    assert "unrecognized arguments: --reference-prompts" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("operation", ["generate", "audit", "select"])
def test_model_cli_help_exposes_custom_override_but_no_unsupported_selector(
    operation, capsys
):
    with pytest.raises(SystemExit) as error:
        main([operation, "--help"])
    assert error.value.code == 0
    text = capsys.readouterr().out
    assert "--prompt-override" in text
    assert "--reference-prompts" not in text


@pytest.mark.parametrize("operation", ["generate", "audit", "select"])
def test_cli_parser_has_only_explicit_custom_prompt_override(
    bundle, tmp_path, operation
):
    args = _parser().parse_args(model_arguments(operation, bundle, tmp_path / "run"))
    assert args.prompt_override is None
    assert not hasattr(args, "reference_prompts")
    assert not hasattr(args, "prompt_variant")


def test_audit_dispatch_defaults_to_final_prompt_set(
    bundle, tmp_path, monkeypatch, capsys
):
    from tastybench import workflows

    captured = {}
    provider = object()
    monkeypatch.setattr("tastybench.model_cli.make_provider", lambda args: provider)
    monkeypatch.setattr(
        workflows,
        "audit",
        lambda plans, problems, **kwargs: captured.update(kwargs) or [],
    )
    assert main(model_arguments("audit", bundle, tmp_path / "audit")) == 0
    assert captured["prompt_override"] is None
    assert captured["provider"] is provider
    assert "prompt_variant" not in captured
    assert json.loads(capsys.readouterr().out)["prompt_policy"] == "tastybench_default"


@pytest.mark.parametrize("operation", ["generate", "audit", "select"])
def test_explicit_authored_prompt_override_dispatch_is_custom(
    bundle, tmp_path, monkeypatch, capsys, operation
):
    from tastybench import workflows

    templates = {
        "generate": 'Authored planning template\n{task_instruction}\n{installed_packages}\nReturn {{"problem_statement": "task", "proposed_method": "method", "steps": [], "expected_effect": "effect", "references": []}}',
        "audit": 'Authored audit template. Return {"feasible": true, "reasons": [], "safety_flags": [], "underspecified_decisions": []}',
        "select": 'Authored pairwise template. Return {{"winner": 0}}\n{task_instruction}\nA: {plan_a}\nB: {plan_b}',
    }
    path = tmp_path / "authored-custom.md"
    path.write_text(templates[operation], encoding="utf-8")
    captured = {}
    provider = object()
    monkeypatch.setattr("tastybench.model_cli.make_provider", lambda args: provider)
    monkeypatch.setattr(
        workflows, operation, lambda *inputs, **kwargs: captured.update(kwargs) or []
    )
    assert (
        main(
            model_arguments(operation, bundle, tmp_path / "custom")
            + ["--prompt-override", str(path)]
        )
        == 0
    )
    assert captured["prompt_override"] == path
    assert captured["provider"] is provider
    assert "prompt_variant" not in captured
    assert json.loads(capsys.readouterr().out)["prompt_policy"] == "custom"


@pytest.mark.parametrize("operation", ["generate", "audit", "select"])
def test_final_default_does_not_silently_fall_back_for_generic_task_contract(
    bundle, tmp_path, monkeypatch, capsys, operation
):
    class ForbiddenProvider:
        def provenance(self):
            return {"model": "synthetic"}

        def complete(self, prompt):
            pytest.fail("invalid final task contract must fail before any model call")

    monkeypatch.setattr(
        "tastybench.model_cli.make_provider", lambda args: ForbiddenProvider()
    )
    output = tmp_path / "invalid-final"
    with pytest.raises(SystemExit) as error:
        main(model_arguments(operation, bundle, output))
    assert error.value.code == 2
    assert "prompt_override" in capsys.readouterr().err
    assert not output.exists()


NONLIVE_MODEL_SELECTOR_CONFIGS = (
    "top1-bare",
    "top1-structured",
    "listwise-bare",
    "listwise-structured",
    "pairwise-bare",
)


@pytest.mark.parametrize("config", NONLIVE_MODEL_SELECTOR_CONFIGS)
@pytest.mark.parametrize("custom", [False, True])
def test_nonlive_selector_cli_configs_rejected_before_provider_or_outputs(
    bundle, tmp_path, monkeypatch, capsys, config, custom
):
    def forbidden_provider(args):
        pytest.fail("nonlive selector configs must not create a model provider")

    monkeypatch.setattr("tastybench.model_cli.make_provider", forbidden_provider)
    output = tmp_path / "nonlive"
    argv = model_arguments("select", bundle, output) + ["--config", config]
    if custom:
        template = tmp_path / "authored-pairwise.md"
        template.write_text(
            'Authored override: {{"winner": 0}}\n{task_instruction}\n{plan_a}\n{plan_b}',
            encoding="utf-8",
        )
        argv += ["--prompt-override", str(template)]
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    "config", (*NONLIVE_MODEL_SELECTOR_CONFIGS, "pairwise-structured")
)
def test_saved_offline_prediction_records_require_known_configs(config):
    # Cached-record schema is broader than the single supported live model call.
    record = PredictionRecord(
        family="synthetic",
        task_id="toy",
        planner_id="cached-planner",
        selector_id="cached-selector",
        config=config,
        ranking=[0] if config.startswith("top1") else [0, 1, 2],
    )
    assert (
        PredictionRecord.model_validate_json(record.model_dump_json()).config == config
    )


def test_missing_model_arguments_fail(bundle):
    with pytest.raises(SystemExit):
        main(["generate", str(bundle)])
