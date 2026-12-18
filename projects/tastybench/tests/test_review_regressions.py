# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import subprocess
import sys

import pytest
from test_export import fixture_collection

from tastybench.data import (
    BenchmarkDataset,
    load_dataset,
    prediction_input_hash,
    save_dataset,
)
from tastybench.evaluation import score_generation, score_predictions
from tastybench.export import export_collection
from tastybench.schemas import Plan, PredictionRecord


def bound_prediction(dataset):
    key = ("synthetic", "toy", "toy-planner")
    return PredictionRecord(
        family=key[0],
        task_id=key[1],
        planner_id=key[2],
        selector_id="synthetic",
        config="top1-bare",
        ranking=[2],
        candidate_ids=list(range(5)),
        input_hash=prediction_input_hash(dataset, key),
    )


def test_stale_predictions_cannot_score_even_provisionally(dataset):
    prediction = bound_prediction(dataset)
    altered = dataset.plans[-1].model_copy(
        update={
            "plan": Plan(
                problem_statement="different",
                proposed_method="different",
                expected_effect="different",
            )
        }
    )
    altered.plan_hash = altered.plan.hash()
    labels = dataset.outcomes[:-1] + [
        dataset.outcomes[-1].model_copy(update={"plan_hash": altered.plan_hash})
    ]
    changed = BenchmarkDataset(
        dataset.manifest.model_copy(update={"dataset_version": "changed"}),
        dataset.problems,
        dataset.plans[:-1] + [altered],
        labels,
    )
    with pytest.raises(ValueError, match="fingerprint"):
        score_predictions(changed, [prediction], allow_partial=True)


def test_stale_problem_invalidates_prediction(dataset):
    changed = BenchmarkDataset(
        dataset.manifest,
        [dataset.problems[0].model_copy(update={"instruction": "changed"})],
        dataset.plans,
        dataset.outcomes,
    )
    with pytest.raises(ValueError, match="fingerprint"):
        score_predictions(changed, [bound_prediction(dataset)])


def test_label_version_update_keeps_input_binding(dataset):
    prediction = bound_prediction(dataset)
    changed = BenchmarkDataset(
        dataset.manifest.model_copy(update={"dataset_version": "final-2"}),
        dataset.problems,
        dataset.plans,
        [o.model_copy(update={"normalized_reward": 0.5}) for o in dataset.outcomes],
    )
    assert not score_predictions(changed, [prediction], n_bootstrap=10)["provisional"]


def test_unbound_predictions_require_provisional_optin(dataset):
    prediction = bound_prediction(dataset).model_copy(
        update={"input_hash": "", "candidate_ids": []}
    )
    with pytest.raises(ValueError, match="binding"):
        score_predictions(dataset, [prediction])
    report = score_predictions(
        dataset, [prediction], allow_partial=True, n_bootstrap=10
    )
    assert report["provisional"] and not report["prediction_inputs_verified"]


@pytest.mark.parametrize(
    "filename", ["plan_manifest.json", "audit_manifest.json", "fleet_manifest.json"]
)
def test_fixed_manifest_symlink_escape_refused(dataset, tmp_path, filename):
    source, bank, tasks, scope = fixture_collection(dataset, tmp_path)
    outside = tmp_path / "outside.json"
    if (bank / filename).exists():
        outside.write_bytes((bank / filename).read_bytes())
        (bank / filename).unlink()
    else:
        outside.write_text('{"ended_at": "done", "records": []}', encoding="utf-8")
    (bank / filename).symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        export_collection(
            source,
            scope,
            task_roots={"synthetic": tasks},
            include_outcomes=filename == "fleet_manifest.json",
        )


def terminal_collection(dataset, tmp_path):
    source, bank, tasks, scope = fixture_collection(dataset, tmp_path)
    rows = []
    for outcome in dataset.outcomes:
        filename = f"trial_{outcome.idea_index}.json"
        trial = outcome.model_dump(exclude_none=True)
        (bank / filename).write_text(json.dumps(trial), encoding="utf-8")
        rows.append(
            dict(
                planner_slot=outcome.planner_id,
                task_id=outcome.task_id,
                idea_index=outcome.idea_index,
                plan_hash=outcome.plan_hash,
                outcome="completed",
                trial_json_path=filename,
            )
        )
    fleet = {
        "ended_at": "2026-01-01T10:00:00Z",
        "records": rows,
        "execution_protocol": "synthetic-fixture",
        "judge_policy_hash": "synthetic-policy",
        "taxonomy_hash": "synthetic-taxonomy",
        "defaults_hash": "synthetic-defaults",
    }
    (bank / "fleet_manifest.json").write_text(json.dumps(fleet), encoding="utf-8")
    return source, bank, tasks, scope


def test_protocol_survives_final_export(dataset, tmp_path):
    source, bank, tasks, scope = terminal_collection(dataset, tmp_path)
    out = tmp_path / "out"
    export_collection(
        source,
        scope,
        task_roots={"synthetic": tasks},
        destination=out,
        include_outcomes=True,
    )
    data = load_dataset(out)
    assert data.outcomes[0].execution_protocol == "synthetic-fixture"
    assert not score_generation(data, n_bootstrap=10)["provisional"]


def test_explicit_null_is_unknown_not_fleet_fallback(dataset, tmp_path):
    source, bank, tasks, scope = terminal_collection(dataset, tmp_path)
    path = bank / "trial_0.json"
    trial = json.loads(path.read_text(encoding="utf-8"))
    trial["execution_protocol"] = None
    path.write_text(json.dumps(trial), encoding="utf-8")
    out = tmp_path / "out"
    export_collection(
        source,
        scope,
        task_roots={"synthetic": tasks},
        destination=out,
        include_outcomes=True,
    )
    data = load_dataset(out)
    assert data.outcomes[0].execution_protocol is None
    with pytest.raises(ValueError, match="mix"):
        score_generation(data, allow_partial=True)


def test_absent_protocol_uses_declared_fleet_evidence(dataset, tmp_path):
    source, bank, tasks, scope = terminal_collection(dataset, tmp_path)
    path = bank / "trial_0.json"
    trial = json.loads(path.read_text(encoding="utf-8"))
    del trial["execution_protocol"]
    path.write_text(json.dumps(trial), encoding="utf-8")
    out = tmp_path / "out"
    export_collection(
        source,
        scope,
        task_roots={"synthetic": tasks},
        destination=out,
        include_outcomes=True,
    )
    assert load_dataset(out).outcomes[0].execution_protocol == "synthetic-fixture"


def test_utf8_read_under_ascii_locale(dataset, tmp_path):
    plans = [
        p.model_copy(
            update={
                "plan": Plan(
                    problem_statement="caf\u00e9",
                    proposed_method="size \u2264 5 MB",
                    expected_effect="synthetic",
                )
            }
        )
        for p in dataset.plans
    ]
    for plan in plans:
        plan.plan_hash = plan.plan.hash()
    outcomes = [
        o.model_copy(update={"plan_hash": p.plan_hash})
        for o, p in zip(dataset.outcomes, plans)
    ]
    data = BenchmarkDataset(dataset.manifest, dataset.problems, plans, outcomes)
    root = tmp_path / "utf8"
    save_dataset(data, root)
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"from tastybench.data import load_dataset; load_dataset({str(root)!r})",
        ],
        env=env,
        check=True,
    )


def test_dataset_manifest_symlink_escape_refused(bundle, tmp_path):
    outside = tmp_path / "outside-manifest.json"
    outside.write_bytes((bundle / "dataset.json").read_bytes())
    (bundle / "dataset.json").unlink()
    (bundle / "dataset.json").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        load_dataset(bundle)
