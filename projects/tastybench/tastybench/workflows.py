# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit opt-in model workflows. No execution or outcome-label inference."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .data import prediction_input_hash
from .evaluation import complete_task_dataset
from .prompts import (
    FINAL_PROMPT_SET,
    SELECTOR_CONFIGS,
    audit_prompt,
    generation_prompt,
    load_prompt,
    pairwise_prompt,
    parse_json,
    prompt_hash,
    prompt_name,
    require_final_selector_contract,
    selector_prompt,
)
from .providers import MalformedResponseError, NetworkProviderError
from .schemas import (
    SCHEMA_VERSION,
    AuditorVerdict,
    AuditRecord,
    Plan,
    PlanRecord,
    PredictionRecord,
    ProblemRecord,
)

if TYPE_CHECKING:
    from .data import BenchmarkDataset

T = TypeVar("T", bound=BaseModel)
_PROTOCOL = "tastybench-model-workflow-v1"


class ModelProvider(Protocol):
    def complete(self, prompt: str) -> str: ...

    def provenance(self) -> dict: ...


def _digest(value: object) -> str:
    return prompt_hash(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )


def _atomic_text(path: Path, text: str) -> None:
    if path.is_symlink():
        raise ValueError("run output must not be a symlink")
    fd, temporary = tempfile.mkstemp(prefix=".checkpoint-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_records(path: Path, records: list[BaseModel]) -> None:
    _atomic_text(path, "".join(record.model_dump_json() + "\n" for record in records))


class _Run:
    """Atomic serial checkpoints; concurrent writers to the same run are unsupported."""

    def __init__(
        self,
        output_dir: Path | str,
        operation: str,
        filename: str,
        inputs: dict,
        settings: dict,
        prompt_hashes: list[str],
        resume: bool,
    ):
        self.root = Path(output_dir)
        self.path = self.root / filename
        self.manifest_path = self.root / "run_manifest.json"
        self.manifest = {
            "protocol": _PROTOCOL,
            "schema_version": SCHEMA_VERSION,
            "operation": operation,
            "output_file": filename,
            "fingerprint": _digest(
                {
                    "protocol": _PROTOCOL,
                    "schema_version": SCHEMA_VERSION,
                    "operation": operation,
                    "inputs": inputs,
                    "settings": settings,
                    "prompt_hashes": prompt_hashes,
                }
            ),
            "settings": settings,
            "prompt_hashes": prompt_hashes,
        }
        if resume:
            if (
                self.root.is_symlink()
                or self.manifest_path.is_symlink()
                or self.path.is_symlink()
            ):
                raise ValueError("resume paths must not be symlinks")
            try:
                previous = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise ValueError(
                    "resume requires an existing valid run manifest"
                ) from None
            if previous != self.manifest:
                raise ValueError("resume fingerprint mismatch: use a new run directory")
            if not self.path.is_file():
                raise ValueError("resume requires its record checkpoint")
        else:
            self.root.mkdir(parents=True, exist_ok=False)
            _atomic_text(self.manifest_path, json.dumps(self.manifest, indent=2) + "\n")
            _atomic_text(self.path, "")

    def records(self, model: type[T]) -> list[T]:
        try:
            return [
                model.model_validate_json(line)
                for line in self.path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except ValueError:
            raise ValueError("invalid run record checkpoint") from None

    def failure(self, identity: dict, error: Exception, prompt_digest: str) -> None:
        path = self.root / "errors.jsonl"
        if path.is_symlink():
            raise ValueError("run output must not be a symlink")
        previous = path.read_text(encoding="utf-8") if path.exists() else ""
        record = dict(
            identity,
            error_kind=(
                "network" if isinstance(error, NetworkProviderError) else "parse"
            ),
            prompt_hash=prompt_digest,
        )
        _atomic_text(path, previous + json.dumps(record) + "\n")


def _problem_map(problems: list[ProblemRecord]) -> dict[tuple[str, str], ProblemRecord]:
    result = {problem.key: problem for problem in problems}
    if len(result) != len(problems):
        raise ValueError("duplicate problem identity")
    return result


def _check_plans(plans: list[PlanRecord], problems: dict) -> None:
    if len({plan.key for plan in plans}) != len(plans):
        raise ValueError("duplicate plan identity")
    if any((plan.family, plan.task_id) not in problems for plan in plans):
        raise ValueError("plan refers to an unknown problem")
    if any(plan.plan_hash != plan.plan.hash() for plan in plans):
        raise ValueError("plan hash does not match plan content")


def _identity(plan: PlanRecord) -> dict:
    return {
        "family": plan.family,
        "task_id": plan.task_id,
        "planner_id": plan.planner_id,
        "idea_index": plan.idea_index,
    }


def _validated_answer(text: str, model: type[T]) -> T:
    try:
        return model.model_validate(parse_json(text), strict=True)
    except (ValueError, ValidationError):
        raise MalformedResponseError(
            "model answer does not match the public schema"
        ) from None


def generate(
    problems: list[ProblemRecord],
    *,
    planner_id: str,
    provider: ModelProvider,
    n_ideas: int,
    output_dir: Path | str,
    resume: bool = False,
    prompt_override: Path | str | None = None,
) -> list[PlanRecord]:
    """Generate independently sampled plans, never executable code or outcomes.

    Successful plans are checkpointed after each call. A failed call is recorded
    without raw output and raised; matching resume retries only missing plans.
    """
    problems = list(problems)
    _problem_map(problems)
    if (
        not problems
        or not planner_id.strip()
        or type(n_ideas) is not int
        or n_ideas < 1
    ):
        raise ValueError(
            "nonempty problems/planner_id and positive integer n_ideas required"
        )
    prompts = {
        problem.key: generation_prompt(problem, prompt_override) for problem in problems
    }
    expected = {
        (problem.family, problem.task_id, planner_id, idea)
        for problem in problems
        for idea in range(n_ideas)
    }
    run = _Run(
        output_dir,
        "generate",
        "plans.jsonl",
        {"problems": [p.model_dump() for p in problems]},
        {
            "planner_id": planner_id,
            "n_ideas": n_ideas,
            "prompt_set": FINAL_PROMPT_SET,
            "prompt_source": "custom" if prompt_override is not None else "final",
            "provider": provider.provenance(),
        },
        [prompt_hash(prompts[p.key]) for p in problems],
        resume,
    )
    records = run.records(PlanRecord)
    done = {record.key for record in records}
    if len(done) != len(records) or not done.issubset(expected):
        raise ValueError("generation checkpoint identities do not match the run")
    for problem in problems:
        prompt = prompts[problem.key]
        for idea in range(n_ideas):
            identity = dict(
                family=problem.family,
                task_id=problem.task_id,
                planner_id=planner_id,
                idea_index=idea,
            )
            if (problem.family, problem.task_id, planner_id, idea) in done:
                continue
            try:
                plan = _validated_answer(provider.complete(prompt), Plan)
            except (NetworkProviderError, MalformedResponseError) as error:
                run.failure(identity, error, prompt_hash(prompt))
                raise
            records.append(PlanRecord(**identity, plan=plan))
            _write_records(run.path, records)
    return records


def audit(
    plans: list[PlanRecord],
    problems: list[ProblemRecord],
    *,
    auditor_id: str,
    provider: ModelProvider,
    output_dir: Path | str,
    resume: bool = False,
    prompt_override: Path | str | None = None,
) -> list[AuditRecord]:
    """Record feasibility verdict XOR infrastructure error; neither is an outcome."""
    plans, problems = list(plans), list(problems)
    problem_map = _problem_map(problems)
    _check_plans(plans, problem_map)
    if not plans or not auditor_id.strip():
        raise ValueError("nonempty plans and auditor_id required")
    prompts = {
        plan.key: audit_prompt(
            plan.plan,
            problem_map[(plan.family, plan.task_id)],
            prompt_override,
        )
        for plan in plans
    }
    plan_map = {plan.key: plan for plan in plans}
    run = _Run(
        output_dir,
        "audit",
        "audits.jsonl",
        {
            "problems": [p.model_dump() for p in problems],
            "plans": [p.model_dump() for p in plans],
        },
        {
            "auditor_id": auditor_id,
            "prompt_set": FINAL_PROMPT_SET,
            "prompt_source": "custom" if prompt_override is not None else "final",
            "provider": provider.provenance(),
        },
        [prompt_hash(prompts[p.key]) for p in plans],
        resume,
    )
    records = run.records(AuditRecord)
    done = {record.key for record in records}
    if len(done) != len(records) or not done.issubset(plan_map):
        raise ValueError("audit checkpoint identities do not match the run")
    for record in records:
        if (
            record.plan_hash != plan_map[record.key].plan_hash
            or record.auditor_id != auditor_id
            or record.prompt_hash != prompt_hash(prompts[record.key])
        ):
            raise ValueError("audit checkpoint content does not match the run")
    for plan in plans:
        if plan.key in done:
            continue
        prompt = prompts[plan.key]
        verdict, error_kind = None, ""
        try:
            verdict = _validated_answer(provider.complete(prompt), AuditorVerdict)
        except NetworkProviderError:
            error_kind = "network"
        except MalformedResponseError:
            error_kind = "parse"
        records.append(
            AuditRecord(
                **_identity(plan),
                plan_hash=plan.plan_hash,
                auditor_id=auditor_id,
                prompt_hash=prompt_hash(prompt),
                verdict=verdict,
                error_kind=error_kind,
            )
        )
        _write_records(run.path, records)
    return records


def presentation_order_for(
    *,
    idea_indices: list[int],
    order_index: int,
    order_seed: int,
    planner: str,
    task: str,
) -> list[int]:
    """Source's per-group seeded order; replica zero is canonical identity."""
    if order_index < 0 or len(set(idea_indices)) != len(idea_indices):
        raise ValueError("invalid presentation order inputs")
    order = sorted(idea_indices)
    if order_index:
        random.Random(f"{order_seed}|{planner}|{task}|{order_index}").shuffle(order)
    return order


def _object_answer(text: str, field: str) -> object:
    try:
        payload = parse_json(text)
    except ValueError:
        raise MalformedResponseError("selector answer is not valid JSON") from None
    if not isinstance(payload, dict) or set(payload) != {field}:
        raise MalformedResponseError("selector answer has incorrect fields")
    return payload[field]


def _position(value: object, n: int) -> int:
    # bool and fractional floats must not silently turn into valid plan indices.
    if type(value) is not int or not 0 <= value < n:
        raise MalformedResponseError("selector position must be a valid JSON integer")
    return value


def _predict(
    prompts: list[str], provider: ModelProvider, fmt: str, n: int
) -> list[int]:
    if fmt == "top1":
        return [_position(_object_answer(provider.complete(prompts[0]), "pick"), n)]
    if fmt == "listwise":
        ranking = _object_answer(provider.complete(prompts[0]), "ranking")
        if not isinstance(ranking, list) or len(ranking) != n:
            raise MalformedResponseError("selector ranking must contain every plan")
        ranking = [_position(value, n) for value in ranking]
        if sorted(ranking) != list(range(n)):
            raise MalformedResponseError("selector ranking must be a full permutation")
        return ranking
    wins = [0.0] * n
    call_index = 0
    for i in range(n):
        for j in range(i + 1, n):
            answers = []
            for prompt in prompts[call_index : call_index + 2]:
                try:
                    answers.append(
                        _position(
                            _object_answer(provider.complete(prompt), "winner"), 2
                        )
                    )
                except MalformedResponseError:
                    answers.append(None)
            call_index += 2
            forward, reverse = answers
            if forward is None or reverse is None or forward == reverse:
                wins[i] += 0.5
                wins[j] += 0.5
            elif forward == 0:
                wins[i] += 1.0
            else:
                wins[j] += 1.0
    return sorted(range(n), key=lambda i: -wins[i])


def select(
    dataset: BenchmarkDataset,
    *,
    selector_id: str,
    provider: ModelProvider,
    config: str = "pairwise-structured",
    n_orders: int = 1,
    order_seed: int = 0,
    output_dir: Path | str,
    resume: bool = False,
    prompt_override: Path | str | None = None,
) -> list[PredictionRecord]:
    """Rank plans with label-blind prompts and map positions to actual idea indices.

    Final datasets select only on the scorer's complete-task cohort, including
    all five candidates and valid failure floors. Pending datasets rank their
    full plan groups. Scores/statuses never enter the model prompt. Pairwise
    parse failures/contradictions split ties;
    network/provider failures raise rather than fabricate an OK ranking.
    """
    if config not in SELECTOR_CONFIGS:
        raise ValueError("unknown selector config")
    if type(n_orders) is not int or n_orders < 1 or type(order_seed) is not int:
        raise ValueError("n_orders must be positive and order_seed must be an integer")
    if not selector_id.strip() or not dataset.plans:
        raise ValueError("nonempty plans and selector_id required")
    # Match the scorer's final-data cohort. The provider gets the plans, not
    # the scores or the statuses behind that cohort decision.
    if dataset.manifest.label_state == "final":
        dataset = complete_task_dataset(dataset)
        if not dataset.plans:
            raise ValueError("no complete normalized-reward tasks for selection")
    problem_map = _problem_map(dataset.problems)
    _check_plans(dataset.plans, problem_map)
    if prompt_override is None:
        for problem in problem_map.values():
            require_final_selector_contract(problem, config)
    name = prompt_name("selector_" + config.replace("-", "_"))
    template = (
        load_prompt(name)
        if prompt_override is None
        else Path(prompt_override).read_text(encoding="utf-8")
    )
    variant_label = "custom" if prompt_override is not None else FINAL_PROMPT_SET
    template_digest = prompt_hash(template)
    fmt = config.split("-")[0]
    jobs = {}
    for group_key, plans in dataset.groups().items():
        family, task, planner = group_key
        by_index = {plan.idea_index: plan.plan for plan in plans}
        candidate_ids = sorted(by_index)
        input_digest = prediction_input_hash(dataset, group_key, candidate_ids)
        for order_index in range(n_orders):
            order = presentation_order_for(
                idea_indices=list(by_index),
                order_index=order_index,
                order_seed=order_seed,
                planner=planner,
                task=task,
            )
            shown = [by_index[index] for index in order]
            instruction = problem_map[(family, task)].instruction
            if fmt == "pairwise":
                prompts = []
                for i in range(len(shown)):
                    for j in range(i + 1, len(shown)):
                        prompts.extend(
                            [
                                pairwise_prompt(
                                    template, instruction, shown[i], shown[j]
                                ),
                                pairwise_prompt(
                                    template, instruction, shown[j], shown[i]
                                ),
                            ]
                        )
            else:
                prompts = [selector_prompt(template, instruction, shown)]
            jobs[(*group_key, order_index)] = (
                order,
                prompts,
                _digest(prompts),
                input_digest,
            )
    run = _Run(
        output_dir,
        "select",
        "predictions.jsonl",
        {
            "manifest": dataset.manifest.model_dump(),
            "problems": [p.model_dump() for p in dataset.problems],
            "plans": [p.model_dump() for p in dataset.plans],
            "outcomes": [o.model_dump() for o in dataset.outcomes],
        },
        {
            "selector_id": selector_id,
            "config": config,
            "n_orders": n_orders,
            "order_seed": order_seed,
            "prompt_set": FINAL_PROMPT_SET,
            "prompt_source": "custom" if prompt_override is not None else "final",
            "provider": provider.provenance(),
        },
        [prompt_hash(template)] + [job[2] for job in jobs.values()],
        resume,
    )
    records = run.records(PredictionRecord)
    done = set()
    for record in records:
        key = (*record.group_key, record.order_index)
        if key not in jobs or key in done:
            raise ValueError("selection checkpoint identities do not match the run")
        order, _, digest, input_digest = jobs[key]
        if (
            record.input_hash != input_digest
            or record.candidate_ids != sorted(order)
            or record.selector_id != selector_id
            or record.config != config
            or record.order_seed != order_seed
            or record.prompt_variant != variant_label
            or record.template_hash != template_digest
            or record.presentation_order != order
            or record.prompt_hash != digest
            or not set(record.ranking).issubset(order)
            or (fmt != "top1" and sorted(record.ranking) != sorted(order))
        ):
            raise ValueError("selection checkpoint content does not match the run")
        done.add(key)
    for key, (order, prompts, digest, input_digest) in jobs.items():
        if key in done:
            continue
        family, task, planner, order_index = key
        identity = dict(
            family=family,
            task_id=task,
            planner_id=planner,
            selector_id=selector_id,
            config=config,
            order_index=order_index,
        )
        try:
            ranking = _predict(prompts, provider, fmt, len(order))
        except (NetworkProviderError, MalformedResponseError) as error:
            run.failure(identity, error, digest)
            raise
        records.append(
            PredictionRecord(
                **identity,
                input_hash=input_digest,
                candidate_ids=sorted(order),
                ranking=[order[position] for position in ranking],
                order_seed=order_seed,
                prompt_variant=variant_label,
                template_hash=template_digest,
                presentation_order=order,
                prompt_hash=digest,
            )
        )
        _write_records(run.path, records)
    return records
