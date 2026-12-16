# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import random
from importlib.resources import files

import httpx
import pytest

from tastybench.data import BenchmarkDataset, prediction_input_hash
from tastybench.prompts import (
    FINAL_PROMPT_NAMES,
    SELECTOR_CONFIGS,
    load_prompt,
    parse_json,
    prompt_hash,
    prompt_name,
)
from tastybench.providers import (
    MalformedResponseError,
    NetworkProviderError,
    Provider,
    ProviderConfig,
)
from tastybench.schemas import (
    DatasetManifest,
    OutcomeRecord,
    Plan,
    PlanRecord,
    ProblemRecord,
)
from tastybench.workflows import audit, generate, presentation_order_for, select


class FakeProvider:
    def __init__(self, answers=(), *, automatic=False):
        self.answers = iter(answers)
        self.prompts = []
        self.automatic = automatic
        self.settings = {"model": "synthetic-test-only"}

    def provenance(self):
        return dict(self.settings)

    def complete(self, prompt):
        self.prompts.append(prompt)
        if self.automatic:
            return '{"winner": 0}'
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return answer


def workflow_call(operation, problem, plans, dataset, provider, output_dir, **options):
    if operation == "generate":
        return generate(
            [problem],
            planner_id="p",
            provider=provider,
            n_ideas=1,
            output_dir=output_dir,
            **options,
        )
    if operation == "audit":
        return audit(
            plans[:1],
            [problem],
            auditor_id="a",
            provider=provider,
            output_dir=output_dir,
            **options,
        )
    return select(
        dataset, selector_id="s", provider=provider, output_dir=output_dir, **options
    )


def workflow_provider(operation, plans):
    if operation == "generate":
        return FakeProvider([plans[0].plan.model_dump_json()])
    if operation == "audit":
        return FakeProvider(['{"feasible": true}'])
    return FakeProvider(automatic=True)


NONLIVE_SELECTOR_CONFIGS = (
    "top1-bare",
    "top1-structured",
    "listwise-bare",
    "listwise-structured",
    "pairwise-bare",
)


def authored_selector_template(tmp_path):
    """Only the supported pairwise/winner override; all bytes authored here."""
    path = tmp_path / "custom-pairwise.md"
    path.write_text(
        'AUTHORED_CUSTOM_PAIRWISE\nReturn {{"winner": 0}}\n{task_instruction}\nA: {plan_a}\nB: {plan_b}',
        encoding="utf-8",
    )
    return path


SELECTOR_RESOURCE_MISMATCHES = [
    (
        "Synthetic task. submission.pkl must be ≤ 5 MB. 2-hour wall-clock.",
        "Hardware: single H200",
    ),
    (
        "Synthetic task. submission.pkl must be ≤ 5 MB. 5-hour wall-clock.",
        "Hardware: CPU only",
    ),
    ("Synthetic task. submission.pkl must be ≤ 5 MB.", "Hardware: single H200"),
    (
        "Synthetic task. submission.pkl must be ≤ 5 MB. 5-hour wall-clock.",
        "Hardware: H200",
    ),
    (
        "Synthetic task. submission.pkl must be ≤ 5 MB. 5-hour wall-clock.",
        "Hardware: 2 H200",
    ),
    (
        "Synthetic task. submission.pkl must be ≤ 5 MB. 5-hour wall-clock.",
        "Hardware: CPU-only, not single H200",
    ),
]


@pytest.fixture
def problem():
    return ProblemRecord(
        family="synthetic",
        task_id="RAW_TASK_METADATA",
        instruction="Synthetic classification task. data/split/train.pkl. submission.pkl must be ≤ 5 MB. 5-hour wall-clock.",
        installed_packages="INSTALLED_ENV: numpy==2.0; sklearn==1.5; Hardware: single H200",
        source_url="https://example.invalid/RAW_SOURCE_METADATA",
    )


@pytest.fixture
def plans(problem):
    return [
        PlanRecord(
            family=problem.family,
            task_id=problem.task_id,
            planner_id="RAW_PLANNER_METADATA",
            idea_index=index,
            plan=Plan(
                problem_statement="Synthetic classification",
                proposed_method=f"METHOD_{index}",
                steps=["Fit classifier"],
                expected_effect="Test improvement",
            ),
        )
        for index in [2, 5, 9]
    ]


@pytest.fixture
def dataset(problem, plans):
    return BenchmarkDataset(
        DatasetManifest(dataset_version="synthetic-v1", files={}),
        [problem],
        plans,
        [
            OutcomeRecord(
                **{
                    k: getattr(plan, k)
                    for k in [
                        "family",
                        "task_id",
                        "planner_id",
                        "idea_index",
                        "plan_hash",
                    ]
                },
                status="completed",
                normalized_reward=score,
                metric_kind="SECRET_OUTCOME_METADATA",
            )
            for plan, score in zip(plans, [0.1234567, 0.7654321, 0.9876543])
        ],
    )


@pytest.fixture
def complete_dataset(dataset):
    plans, outcomes = [], []
    for i in range(5):
        original = dataset.plans[i % len(dataset.plans)]
        plan = original.plan.model_copy(update={"proposed_method": f"METHOD_{i}"})
        plans.append(
            original.model_copy(
                update={"idea_index": i, "plan": plan, "plan_hash": plan.hash()}
            )
        )
        outcomes.append(
            dataset.outcomes[i % len(dataset.outcomes)].model_copy(
                update={"idea_index": i, "plan_hash": plan.hash()}
            )
        )
    return BenchmarkDataset(dataset.manifest, dataset.problems, plans, outcomes)


def test_live_pairwise_selector_is_label_blind_and_maps_orders(tmp_path, dataset):
    config = "pairwise-structured"
    provider = FakeProvider(automatic=True)
    records = select(
        dataset,
        selector_id="synthetic-selector",
        provider=provider,
        config=config,
        n_orders=2,
        order_seed=87,
        output_dir=tmp_path / "run",
    )
    assert len(records) == 2
    assert records[0].presentation_order == [2, 5, 9]
    for record in records:
        expected = presentation_order_for(
            idea_indices=[2, 5, 9],
            order_index=record.order_index,
            order_seed=87,
            planner="RAW_PLANNER_METADATA",
            task="RAW_TASK_METADATA",
        )
        assert record.presentation_order == expected
        assert record.candidate_ids == sorted(expected)
        assert record.input_hash == prediction_input_hash(
            dataset, record.group_key, sorted(expected)
        )
        assert record.order_seed == 87
        assert record.prompt_variant == "final_v2"
        assert record.template_hash
        assert record.prompt_hash
        # Always choosing A contradicts across swapped labels, so every pair ties.
        assert record.ranking == expected
        assert record.config == "pairwise-structured"
    assert records[0].template_hash == records[1].template_hash
    combined = "\n".join(provider.prompts)
    for forbidden in [
        "0.1234567",
        "0.7654321",
        "0.9876543",
        "SECRET_OUTCOME_METADATA",
        "RAW_TASK_METADATA",
        "RAW_PLANNER_METADATA",
        "RAW_SOURCE_METADATA",
        "INSTALLED_ENV",
    ]:
        assert forbidden not in combined
    assert len(provider.prompts) == 12
    settings = json.loads(
        (tmp_path / "run/run_manifest.json").read_text(encoding="utf-8")
    )["settings"]
    assert settings["prompt_set"] == "final_v2"
    assert settings["prompt_source"] == "final"
    assert "prompt_variant" not in settings
    assert records[0].template_hash == prompt_hash(
        load_prompt("selector_compare_plan_pair")
    )


@pytest.mark.parametrize("operation", ["generate", "audit", "select"])
@pytest.mark.parametrize("variant", ["v1", "v2", "final_v2", None])
def test_retired_workflow_prompt_variant_argument_is_rejected_before_side_effects(
    tmp_path, problem, plans, dataset, operation, variant
):
    provider = FakeProvider()
    output = tmp_path / "retired-api"
    with pytest.raises(TypeError, match="prompt_variant"):
        workflow_call(
            operation, problem, plans, dataset, provider, output, prompt_variant=variant
        )
    assert provider.prompts == []
    assert not output.exists()


@pytest.mark.parametrize("operation", ["generate", "audit", "select"])
@pytest.mark.parametrize("retired_set", ["v1", "v2", "public_task_v1/custom"])
def test_resume_rejects_retired_manifest_prompt_sets_without_calls_or_writes(
    tmp_path, problem, plans, dataset, operation, retired_set
):
    provider = workflow_provider(operation, plans)
    output = tmp_path / "run"
    workflow_call(operation, problem, plans, dataset, provider, output)
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["settings"]["prompt_set"] == "final_v2"
    assert manifest["settings"]["prompt_source"] == "final"
    manifest["settings"].pop("prompt_set")
    manifest["settings"]["prompt_variant"] = retired_set
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    count = len(provider.prompts)
    with pytest.raises(ValueError, match="fingerprint"):
        workflow_call(operation, problem, plans, dataset, provider, output, resume=True)
    assert len(provider.prompts) == count
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before


@pytest.mark.parametrize(
    "retired_name",
    [
        "planner_generation_v1",
        "planner_auditor_v1",
        "public_task_generation_v1",
        "public_task_auditor_v1",
        "public_task_selector_pairwise_v1",
        "public_task_selector_listwise_v1",
        "public_task_selector_top1_v1",
        *[
            "selector_" + config.replace("-", "_") + "_v1"
            for config in (*NONLIVE_SELECTOR_CONFIGS, "pairwise-structured")
        ],
        *[
            "selector_" + config.replace("-", "_") + "_v2"
            for config in NONLIVE_SELECTOR_CONFIGS
        ],
    ],
)
def test_retired_prompt_names_are_not_aliases_for_final_templates(retired_name):
    with pytest.raises(ValueError, match="retired"):
        load_prompt(retired_name)


def test_prompt_name_no_longer_accepts_a_variant_argument():
    with pytest.raises(TypeError):
        prompt_name("planner_generation", "v1")


@pytest.mark.parametrize("operation", ["generate", "audit", "select"])
def test_missing_custom_prompt_fails_before_provider_calls_or_outputs(
    tmp_path, problem, plans, dataset, operation
):
    provider = FakeProvider()
    output = tmp_path / "run"
    with pytest.raises(FileNotFoundError):
        workflow_call(
            operation,
            problem,
            plans,
            dataset,
            provider,
            output,
            prompt_override=tmp_path / "missing.md",
        )
    assert provider.prompts == []
    assert not output.exists()


def test_presentation_order_matches_source_seed():
    args = dict(idea_indices=[0, 1, 2, 3, 4], order_seed=43, planner="p", task="t")
    assert presentation_order_for(**args, order_index=0) == args["idea_indices"]
    expected = list(args["idea_indices"])
    random.Random("43|p|t|2").shuffle(expected)
    assert presentation_order_for(**args, order_index=2) == expected
    assert presentation_order_for(**args, order_index=2) == expected


@pytest.mark.parametrize("answers", [[0, 1], [1, 0], [0, 0], [None, 1], ["bad", 0]])
def test_pairwise_calibration_consensus_and_failed_ties(tmp_path, dataset, answers):
    dataset = BenchmarkDataset(
        dataset.manifest, dataset.problems, dataset.plans[:2], []
    )
    replies = [
        json.dumps({"winner": value}) if value != "bad" else "HIDDEN_REASONING garbage"
        for value in answers
    ]
    provider = FakeProvider(replies)
    record = select(
        dataset, selector_id="s", provider=provider, output_dir=tmp_path / "run"
    )[0]
    assert record.ranking == ([5, 2] if answers == [1, 0] else [2, 5])
    assert len(provider.prompts) == 2
    assert provider.prompts[0].index("METHOD_2") < provider.prompts[0].index("METHOD_5")
    assert provider.prompts[1].index("METHOD_5") < provider.prompts[1].index("METHOD_2")


def test_pairwise_network_outage_is_not_a_tie(tmp_path, dataset):
    provider = FakeProvider([NetworkProviderError("safe failure")])
    with pytest.raises(NetworkProviderError):
        select(dataset, selector_id="s", provider=provider, output_dir=tmp_path / "run")
    assert (tmp_path / "run/predictions.jsonl").read_text(encoding="utf-8") == ""
    assert (
        json.loads((tmp_path / "run/errors.jsonl").read_text(encoding="utf-8"))[
            "error_kind"
        ]
        == "network"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"winner": True},
        {"winner": 0.5},
        {"winner": -1},
        {"winner": 2},
        {"winner": None},
        {"winner": 1, "reasoning": "HIDDEN_REASONING"},
        {"winner": [0]},
        {"winner": {"pick": 0}},
        {"pick": 0},
        [0, 1],
        {"winner": float("nan")},
        {"winner": float("inf")},
    ],
)
def test_malformed_live_pairwise_answers_split_ties_without_raw_output(
    tmp_path, dataset, payload
):
    provider = FakeProvider([json.dumps(payload)] * 6)
    records = select(
        dataset,
        selector_id="s",
        provider=provider,
        config="pairwise-structured",
        output_dir=tmp_path / "run",
    )
    assert records[0].ranking == [2, 5, 9]
    assert len(provider.prompts) == 6
    assert "HIDDEN_REASONING" not in (tmp_path / "run/predictions.jsonl").read_text(
        encoding="utf-8"
    )
    assert "HIDDEN_REASONING" not in (tmp_path / "run/run_manifest.json").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    "answer",
    [
        "HIDDEN_REASONING garbage",
        '{"winner": 0, "winner": 1}',
        '{"winner": NaN}',
    ],
)
def test_unsafe_pairwise_json_splits_ties_without_leaking_model_text(
    tmp_path, dataset, answer
):
    provider = FakeProvider([answer] * 6)
    record = select(
        dataset,
        selector_id="s",
        provider=provider,
        config="pairwise-structured",
        output_dir=tmp_path / "run",
    )[0]
    assert record.ranking == [2, 5, 9]
    assert len(provider.prompts) == 6
    assert "HIDDEN_REASONING" not in (tmp_path / "run/predictions.jsonl").read_text(
        encoding="utf-8"
    )


def test_generate_audit_with_httpx_mock_and_resume(
    tmp_path, monkeypatch, problem, plans
):
    monkeypatch.setenv("TEST_MODEL_KEY", "TEST_SECRET")
    prompts = []

    def handler(request):
        data = json.loads(request.content)
        prompt = data["input"]
        prompts.append(prompt)
        if "## Plan JSON" in prompt:
            text = '{"feasible": true, "reasons": [], "safety_flags": [], "underspecified_decisions": []}'
        else:
            text = "Prose\n```json\n" + plans[0].plan.model_dump_json() + "\n```"
        return httpx.Response(200, json={"output_text": text})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = Provider(
            ProviderConfig(model="public-test-model", api_key_env="TEST_MODEL_KEY"),
            client=client,
        )
        generated = generate(
            [problem],
            planner_id="new-planner",
            provider=provider,
            n_ideas=2,
            output_dir=tmp_path / "generation",
        )
        assert [record.idea_index for record in generated] == [0, 1]
        assert all(record.plan_hash == record.plan.hash() for record in generated)
        assert (
            generate(
                [problem],
                planner_id="new-planner",
                provider=provider,
                n_ideas=2,
                output_dir=tmp_path / "generation",
                resume=True,
            )
            == generated
        )
        audited = audit(
            generated,
            [problem],
            auditor_id="a",
            provider=provider,
            output_dir=tmp_path / "audit",
        )
        assert all(
            record.verdict.feasible and not record.error_kind for record in audited
        )
        assert (
            audit(
                generated,
                [problem],
                auditor_id="a",
                provider=provider,
                output_dir=tmp_path / "audit",
                resume=True,
            )
            == audited
        )
    assert len(prompts) == 4
    assert all(
        problem.instruction in text and problem.installed_packages in text
        for text in prompts
    )
    for directory in ["generation", "audit"]:
        content = (tmp_path / directory / "run_manifest.json").read_text(
            encoding="utf-8"
        )
        assert "TEST_SECRET" not in content
        assert "Authorization" not in content
        assert not (tmp_path / directory / "outcomes.jsonl").exists()


def test_generation_partial_resume_retries_only_missing(tmp_path, problem, plans):
    provider = FakeProvider(
        [plans[0].plan.model_dump_json(), "HIDDEN_REASONING garbage"]
    )
    kwargs = dict(
        planner_id="p", provider=provider, n_ideas=2, output_dir=tmp_path / "run"
    )
    with pytest.raises(MalformedResponseError):
        generate([problem], **kwargs)
    assert (
        len((tmp_path / "run/plans.jsonl").read_text(encoding="utf-8").splitlines())
        == 1
    )
    assert "HIDDEN_REASONING" not in (tmp_path / "run/errors.jsonl").read_text(
        encoding="utf-8"
    )
    resumed = FakeProvider([plans[1].plan.model_dump_json()])
    kwargs["provider"] = resumed
    assert len(generate([problem], **kwargs, resume=True)) == 2
    assert len(resumed.prompts) == 1


@pytest.mark.parametrize(
    "answer,kind",
    [
        (NetworkProviderError("error"), "network"),
        ("garbage", "parse"),
        ('{"feasible": "true"}', "parse"),
    ],
)
def test_auditor_failure_is_error_not_infeasible_outcome(
    tmp_path, problem, plans, answer, kind
):
    records = audit(
        plans[:1],
        [problem],
        auditor_id="a",
        provider=FakeProvider([answer]),
        output_dir=tmp_path / "run",
    )
    assert records[0].verdict is None
    assert records[0].error_kind == kind
    assert not (tmp_path / "run/outcomes.jsonl").exists()


@pytest.mark.parametrize("stage", ["generate", "audit", "select"])
def test_existing_directory_requires_explicit_matching_resume(
    tmp_path, problem, plans, dataset, stage
):
    provider = FakeProvider(automatic=True)
    path = tmp_path / "existing"
    path.mkdir()
    with pytest.raises(FileExistsError):
        if stage == "generate":
            generate(
                [problem], planner_id="p", provider=provider, n_ideas=1, output_dir=path
            )
        elif stage == "audit":
            audit(plans, [problem], auditor_id="a", provider=provider, output_dir=path)
        else:
            select(dataset, selector_id="s", provider=provider, output_dir=path)
    assert provider.prompts == []
    assert list(path.iterdir()) == []


@pytest.mark.parametrize(
    "change",
    [
        "instruction",
        "environment",
        "dataset_version",
        "plans",
        "outcomes",
        "provider",
        "seed",
        "prompt_source",
        "orders",
    ],
)
def test_selection_full_resume_fingerprint_invalidates(tmp_path, dataset, change):
    provider = FakeProvider(automatic=True)
    kwargs = dict(selector_id="s", provider=provider, output_dir=tmp_path / "run")
    select(dataset, **kwargs)
    if change == "instruction":
        dataset.problems[0] = dataset.problems[0].model_copy(
            update={
                "instruction": dataset.problems[0].instruction + " Changed instruction"
            }
        )
    elif change == "environment":
        dataset.problems[0] = dataset.problems[0].model_copy(
            update={
                "installed_packages": dataset.problems[0].installed_packages
                + " Changed environment"
            }
        )
    elif change == "dataset_version":
        dataset.manifest = dataset.manifest.model_copy(
            update={"dataset_version": "synthetic-v2"}
        )
    elif change == "plans":
        old = dataset.plans[0]
        dataset.plans[0] = PlanRecord(
            **{
                k: getattr(old, k)
                for k in ["family", "task_id", "planner_id", "idea_index"]
            },
            plan=old.plan.model_copy(update={"proposed_method": "changed"}),
        )
    elif change == "outcomes":
        dataset.outcomes[0] = dataset.outcomes[0].model_copy(
            update={"normalized_reward": 0.8}
        )
    elif change == "provider":
        provider.settings["model"] = "different-model"
    elif change == "seed":
        kwargs["order_seed"] = 1
    elif change == "prompt_source":
        template = tmp_path / "same-final-bytes-custom-source.md"
        template.write_text(load_prompt("selector_compare_plan_pair"), encoding="utf-8")
        kwargs["prompt_override"] = template
    else:
        kwargs["n_orders"] = 2
    before = len(provider.prompts)
    with pytest.raises(ValueError, match="fingerprint"):
        select(dataset, **kwargs, resume=True)
    assert len(provider.prompts) == before


@pytest.mark.parametrize("stage", ["generate", "audit"])
def test_problem_environment_invalidates_generation_and_audit(
    tmp_path, problem, plans, stage
):
    provider = FakeProvider(
        [plans[0].plan.model_dump_json()]
        if stage == "generate"
        else ['{"feasible": true}']
    )
    if stage == "generate":
        call = lambda problems, resume: generate(
            problems,
            planner_id="p",
            provider=provider,
            n_ideas=1,
            output_dir=tmp_path / "run",
            resume=resume,
        )
    else:
        call = lambda problems, resume: audit(
            plans[:1],
            problems,
            auditor_id="a",
            provider=provider,
            output_dir=tmp_path / "run",
            resume=resume,
        )
    call([problem], False)
    changed = problem.model_copy(
        update={"installed_packages": "different-package-stack"}
    )
    with pytest.raises(ValueError, match="fingerprint"):
        call([changed], True)
    assert len(provider.prompts) == 1


def test_selection_resume_and_template_fingerprint(tmp_path, dataset):
    template = authored_selector_template(tmp_path)
    provider = FakeProvider(automatic=True)
    kwargs = dict(
        selector_id="s",
        provider=provider,
        config="pairwise-structured",
        prompt_override=template,
        output_dir=tmp_path / "run",
    )
    records = select(dataset, **kwargs)
    assert records[0].prompt_variant == "custom"
    assert records[0].template_hash == prompt_hash(template.read_text(encoding="utf-8"))
    assert select(dataset, **kwargs, resume=True) == records
    assert len(provider.prompts) == 6
    template.write_text(
        template.read_text(encoding="utf-8") + "\nchanged", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="fingerprint"):
        select(dataset, **kwargs, resume=True)


@pytest.mark.parametrize(
    "status",
    [
        "aborted-runtime-error",
        "aborted-timeout",
        "aborted-taxonomy-gap",
        "aborted-infeasible",
        "aborted-safety-flag",
        "aborted-non-compliant",
    ],
)
def test_final_selection_includes_scored_failure_floors(
    tmp_path, complete_dataset, status
):
    complete_dataset.manifest = complete_dataset.manifest.model_copy(
        update={"label_state": "final"}
    )
    complete_dataset.outcomes[0] = complete_dataset.outcomes[0].model_copy(
        update={
            "status": status,
            "n_executor_steps": 1,
            "normalized_reward": None,
            "metric_kind": None,
        }
    )
    provider = FakeProvider(automatic=True)
    record = select(
        complete_dataset,
        selector_id="s",
        provider=provider,
        config="pairwise-structured",
        output_dir=tmp_path / "final",
    )[0]
    assert record.presentation_order == list(range(5))
    assert record.candidate_ids == list(range(5))
    assert len(provider.prompts) == 20
    assert any("METHOD_0" in prompt for prompt in provider.prompts)
    assert all(
        status not in prompt and "SECRET_OUTCOME_METADATA" not in prompt
        for prompt in provider.prompts
    )


@pytest.mark.parametrize(
    "instruction,packages",
    [
        ("data/split/ submission.pkl must be ≤ 20 MB; max_features=5", "numpy"),
        ("data/split/ submission.pkl must be ≤ 10 MB; model weights 5 MB", "numpy"),
        ("data/split/ max_features=5 MB", "numpy"),
        ("data/split/ submission.pkl must be ≤ 5 MB. 2-hour wall-clock", "numpy"),
        ("other_data/ submission.pkl must be ≤ 5 MB", "numpy"),
        ("data/split/ submission.pkl must be ≤ 5 MB", ""),
    ],
)
def test_final_generation_contract_guard_before_any_call_or_write(
    tmp_path, problem, instruction, packages
):
    problem = problem.model_copy(
        update={"instruction": instruction, "installed_packages": packages}
    )
    provider = FakeProvider()
    with pytest.raises(ValueError, match="final.*prompt_override"):
        generate(
            [problem],
            planner_id="p",
            provider=provider,
            n_ideas=1,
            output_dir=tmp_path / "run",
        )
    assert provider.prompts == []
    assert not (tmp_path / "run").exists()


def test_named_generation_override_for_generic_public_task(tmp_path, problem, plans):
    template = tmp_path / "custom.md"
    template.write_text(
        "Public task\n{task_instruction}\n{installed_packages}", encoding="utf-8"
    )
    generic = problem.model_copy(
        update={"instruction": "Generic public task", "installed_packages": ""}
    )
    records = generate(
        [generic],
        planner_id="p",
        provider=FakeProvider([plans[0].plan.model_dump_json()]),
        n_ideas=1,
        prompt_override=template,
        output_dir=tmp_path / "run",
    )
    assert len(records) == 1
    assert (
        json.loads((tmp_path / "run/run_manifest.json").read_text(encoding="utf-8"))[
            "settings"
        ]["prompt_source"]
        == "custom"
    )


def test_final_audit_needs_execution_budget_but_generation_does_not(
    tmp_path, problem, plans
):
    no_budget = problem.model_copy(
        update={
            "instruction": "Synthetic task. data/split/train.pkl. submission.pkl must be ≤ 5 MB."
        }
    )
    generator = FakeProvider([plans[0].plan.model_dump_json()])
    generated = generate(
        [no_budget],
        planner_id="p",
        provider=generator,
        n_ideas=1,
        output_dir=tmp_path / "generation",
    )
    assert len(generated) == 1
    auditor = FakeProvider()
    with pytest.raises(ValueError, match="final.*5.*hour"):
        audit(
            generated,
            [no_budget],
            auditor_id="a",
            provider=auditor,
            output_dir=tmp_path / "audit",
        )
    assert auditor.prompts == []
    assert not (tmp_path / "audit").exists()


def test_named_audit_override_for_generic_public_task(tmp_path, problem, plans):
    template = tmp_path / "authored-audit.md"
    template.write_text(
        "AUTHORED_CUSTOM_AUDIT: use the supplied task's actual constraints.",
        encoding="utf-8",
    )
    generic = problem.model_copy(
        update={
            "instruction": "Authored CPU task with a two-hour budget.",
            "installed_packages": "",
        }
    )
    provider = FakeProvider(['{"feasible": true}'])
    records = audit(
        plans[:1],
        [generic],
        auditor_id="a",
        provider=provider,
        prompt_override=template,
        output_dir=tmp_path / "audit",
    )
    assert records[0].verdict.feasible
    assert "AUTHORED_CUSTOM_AUDIT" in provider.prompts[0]
    settings = json.loads(
        (tmp_path / "audit/run_manifest.json").read_text(encoding="utf-8")
    )["settings"]
    assert settings["prompt_set"] == "final_v2"
    assert settings["prompt_source"] == "custom"


@pytest.mark.parametrize(
    "text,expected",
    [
        (' {"x": "literal ``` fence"} ', {"x": "literal ``` fence"}),
        ('Prose\n```json\n{"x": "literal ``` fence"}\n```', {"x": "literal ``` fence"}),
        ('Prose {"x": 1}', {"x": 1}),
        ('```\n{"x": 1}\n```', {"x": 1}),
        ('```json\n{"x": 1}', {"x": 1}),
    ],
)
def test_source_json_fence_shapes(text, expected):
    assert parse_json(text) == expected


@pytest.mark.parametrize(
    "text", ['{"x": NaN}', '{"x": 1, "x": 2}', "not JSON", "```json\nnot JSON\n```"]
)
def test_unsafe_or_invalid_json_rejected(text):
    with pytest.raises(ValueError):
        parse_json(text)


def test_exact_six_final_markdown_templates_and_live_selector_inventory():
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
    assert SELECTOR_CONFIGS == ("pairwise-structured",)
    assert FINAL_PROMPT_NAMES == expected
    root = files("tastybench").joinpath("prompt_templates")
    assert {
        entry.name.removesuffix(".md")
        for entry in root.iterdir()
        if entry.name.endswith(".md")
    } == expected
    for name in expected:
        assert load_prompt(name).strip()
    for stage, name in {
        "planner_generation": "planner_generate_plan",
        "planner_auditor": "auditor_screen_plan",
        "selector_pairwise_structured": "selector_compare_plan_pair",
    }.items():
        assert prompt_name(stage) == name
        with pytest.raises(ValueError, match="retired"):
            load_prompt(stage)


def test_final_provenance_hashes_match_six_templates_and_three_family_overlays():
    root = files("tastybench").joinpath("prompt_templates")
    provenance = json.loads(
        root.joinpath("provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["kind"] == "final_live_prompt_set"
    assert provenance["protocol"] == "final_v2"
    assert len(provenance["templates"]) == 11
    assert {entry["file"] for entry in provenance["templates"]} == {
        *(name + ".md" for name in FINAL_PROMPT_NAMES),
        "airsbench.yaml",
        "mlgym.yaml",
        "mlebench.yaml",
    }
    for entry in provenance["templates"]:
        package_hash = hashlib.sha256(
            root.joinpath(entry["file"]).read_bytes()
        ).hexdigest()
        assert package_hash == entry["package_sha256"]
        assert "public_sha256" not in entry
        if entry["file"].endswith(".md"):
            assert entry["source_sha256"] == package_hash
            assert entry["sanitations"] == []
        else:
            assert (entry["source_sha256"] != package_hash) == bool(
                entry["sanitations"]
            )


@pytest.mark.parametrize("config", ("pairwise-structured",))
def test_authored_custom_override_for_live_pairwise_selector(tmp_path, dataset, config):
    template = authored_selector_template(tmp_path)
    provider = FakeProvider(automatic=True)
    records = select(
        dataset,
        selector_id="s",
        provider=provider,
        config=config,
        prompt_override=str(template),
        output_dir=tmp_path / "run",
    )
    assert records[0].prompt_variant == "custom"
    assert records[0].template_hash == prompt_hash(template.read_text(encoding="utf-8"))
    assert "submission.pkl" not in template.read_text(encoding="utf-8")
    assert "single H200" not in template.read_text(encoding="utf-8")


@pytest.mark.parametrize("status", ["aborted-runtime-error", "verifier-error"])
def test_final_incomplete_task_is_refused_before_calls_or_writes(
    tmp_path, complete_dataset, status
):
    complete_dataset.manifest = complete_dataset.manifest.model_copy(
        update={"label_state": "final"}
    )
    complete_dataset.outcomes[0] = complete_dataset.outcomes[0].model_copy(
        update={
            "status": status,
            "n_executor_steps": int(status == "verifier-error"),
            "normalized_reward": None,
            "metric_kind": None,
        }
    )
    provider = FakeProvider()
    with pytest.raises(ValueError, match="no complete normalized-reward tasks"):
        select(
            complete_dataset,
            selector_id="s",
            provider=provider,
            output_dir=tmp_path / "run",
        )
    assert provider.prompts == []
    assert not (tmp_path / "run").exists()


def test_resume_rejects_tampered_prediction_metadata(tmp_path, dataset):
    provider = FakeProvider(automatic=True)
    kwargs = dict(selector_id="s", provider=provider, output_dir=tmp_path / "run")
    select(dataset, **kwargs)
    path = tmp_path / "run/predictions.jsonl"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["order_seed"] = 999
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint content"):
        select(dataset, **kwargs, resume=True)


def test_deep_malformed_json_is_a_parse_failure():
    with pytest.raises(ValueError):
        parse_json("[" * 2000 + "0")


@pytest.mark.parametrize("change", ["instruction", "environment", "plan"])
def test_prediction_binding_detects_stale_source_content(tmp_path, dataset, change):
    record = select(
        dataset,
        selector_id="s",
        provider=FakeProvider(automatic=True),
        output_dir=tmp_path / "run",
    )[0]
    assert record.input_hash == prediction_input_hash(
        dataset, record.group_key, record.candidate_ids
    )
    if change == "plan":
        old = dataset.plans[0]
        dataset.plans[0] = PlanRecord(
            **{
                key: getattr(old, key)
                for key in ["family", "task_id", "planner_id", "idea_index"]
            },
            plan=old.plan.model_copy(update={"proposed_method": "new method"}),
        )
    else:
        field = "instruction" if change == "instruction" else "installed_packages"
        dataset.problems[0] = dataset.problems[0].model_copy(
            update={field: getattr(dataset.problems[0], field) + " changed"}
        )
    assert record.input_hash != prediction_input_hash(
        dataset, record.group_key, record.candidate_ids
    )


def test_prediction_binding_survives_label_only_and_pending_to_final_update(
    tmp_path, complete_dataset
):
    dataset = complete_dataset
    record = select(
        dataset,
        selector_id="s",
        provider=FakeProvider(automatic=True),
        output_dir=tmp_path / "pending",
    )[0]
    dataset.outcomes = [
        outcome.model_copy(
            update={"normalized_reward": 1.0 - outcome.normalized_reward}
        )
        for outcome in dataset.outcomes
    ]
    dataset.manifest = dataset.manifest.model_copy(
        update={"label_state": "final", "dataset_version": "label-update-v2"}
    )
    assert record.input_hash == prediction_input_hash(
        dataset, record.group_key, record.candidate_ids
    )
    new_record = select(
        dataset,
        selector_id="s",
        provider=FakeProvider(automatic=True),
        output_dir=tmp_path / "final",
    )[0]
    assert new_record.input_hash == record.input_hash
    assert new_record.candidate_ids == record.candidate_ids
    assert new_record.ranking == record.ranking


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_hash", ""),
        ("input_hash", "stale-hash"),
        ("candidate_ids", []),
        ("candidate_ids", [9, 5, 2]),
        ("candidate_ids", [2, 5]),
    ],
)
def test_resume_checks_binding_and_sorted_candidate_ids(
    tmp_path, dataset, field, value
):
    provider = FakeProvider(automatic=True)
    kwargs = dict(selector_id="s", provider=provider, output_dir=tmp_path / "run")
    select(dataset, **kwargs)
    path = tmp_path / "run/predictions.jsonl"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint content"):
        select(dataset, **kwargs, resume=True)
    assert len(provider.prompts) == 6


@pytest.mark.parametrize("config", ("pairwise-structured",))
@pytest.mark.parametrize("instruction,environment", SELECTOR_RESOURCE_MISMATCHES)
def test_final_structured_selector_resource_contract_fail_closed_before_writes(
    tmp_path, dataset, config, instruction, environment
):
    dataset.problems[0] = dataset.problems[0].model_copy(
        update={"instruction": instruction, "installed_packages": environment}
    )
    provider = FakeProvider()
    with pytest.raises(ValueError, match="final.*prompt_override"):
        select(
            dataset,
            selector_id="s",
            provider=provider,
            config=config,
            output_dir=tmp_path / "run",
        )
    assert provider.prompts == []
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("config", NONLIVE_SELECTOR_CONFIGS)
@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("generic_contract", [False, True])
def test_nonlive_selector_configs_rejected_before_calls_or_writes(
    tmp_path, dataset, config, custom, generic_contract
):
    if generic_contract:
        dataset.problems[0] = dataset.problems[0].model_copy(
            update={
                "instruction": "Authored CPU task without a pickle or budget preset.",
                "installed_packages": "",
            }
        )
    provider = FakeProvider()
    output = tmp_path / "nonlive"
    override = authored_selector_template(tmp_path) if custom else None
    with pytest.raises(ValueError, match="selector config"):
        select(
            dataset,
            selector_id="s",
            provider=provider,
            config=config,
            prompt_override=override,
            output_dir=output,
        )
    assert provider.prompts == []
    assert not output.exists()


@pytest.mark.parametrize("config", ("pairwise-structured",))
def test_custom_live_pairwise_selector_exempt_from_final_resource_guards(
    tmp_path, dataset, config
):
    dataset.problems[0] = dataset.problems[0].model_copy(
        update={
            "instruction": "Public CPU classification task with a 2-hour budget.",
            "installed_packages": "CPU-only numpy",
        }
    )
    template = authored_selector_template(tmp_path)
    provider = FakeProvider(automatic=True)
    records = select(
        dataset,
        selector_id="s",
        provider=provider,
        config=config,
        prompt_override=str(template),
        output_dir=tmp_path / "run",
    )
    assert records[0].input_hash == prediction_input_hash(
        dataset, records[0].group_key, [2, 5, 9]
    )
    assert records[0].candidate_ids == [2, 5, 9]
    assert records[0].prompt_variant == "custom"
    assert "H200" not in "\n".join(provider.prompts)


@pytest.mark.parametrize("config", ("pairwise-structured",))
def test_structured_final_selector_rejects_mismatched_size_cap(
    tmp_path, dataset, config
):
    dataset.problems[0] = dataset.problems[0].model_copy(
        update={
            "instruction": "Synthetic task. submission.pkl must be ≤ 20 MB. 5-hour wall-clock. model_weights=5 MB."
        }
    )
    provider = FakeProvider()
    with pytest.raises(ValueError, match="5 MB cap"):
        select(
            dataset,
            selector_id="s",
            provider=provider,
            config=config,
            output_dir=tmp_path / "run",
        )
    assert provider.prompts == []
    assert not (tmp_path / "run").exists()
