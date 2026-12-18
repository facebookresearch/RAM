# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import json
import re
from pathlib import Path

import pytest

from scripts import replay_scored_release as replay
from tastybench.schemas import Plan, PlanRecord
from tastybench.scoring.normalization import submission_failure_kind


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _seal(root):
    names = replay.FILES | {"replay.jsonl"}
    data = {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names}
    (root / "replay_manifest.json").write_text(
        json.dumps({"schema": replay.SCHEMA, "files": data}), encoding="utf-8"
    )


@pytest.fixture
def scored(tmp_path, monkeypatch):
    family_tasks = {
        "airsbench": ("a",),
        "mlgym": ("g",),
        "mlebench": ("m0", "m1", "m2", "m3"),
    }
    monkeypatch.setattr(
        replay.generation,
        "FAMILIES",
        {f: (f, len(tasks)) for f, tasks in family_tasks.items()},
    )
    decisions = []
    for family, tasks in family_tasks.items():
        for slot, planner in enumerate(replay.selection.PLANNERS):
            rows = []
            for j, task in enumerate(tasks):
                hashes = []
                for idea in range(5):
                    record = PlanRecord(
                        family=family,
                        planner_id=planner,
                        task_id=task,
                        idea_index=idea,
                        plan=Plan(
                            problem_statement="Synthetic",
                            proposed_method=f"Idea {idea} from a fixture",
                            expected_effect="Synthetic",
                        ),
                    )
                    failed = (family, planner, task, idea) == (
                        "mlebench",
                        "gpt_5_6_sol",
                        "m0",
                        0,
                    )
                    rows.append(
                        {
                            **record.model_dump(),
                            "normalized_reward": idea / 4,
                            "reward_evidence": (
                                "grading_failure_zero" if failed else "measured"
                            ),
                            "execution_status": "completed",
                            "initial_audit": "feasible",
                        }
                    )
                    hashes.append(record.plan_hash)
                decisions.append(
                    {
                        "family": family,
                        "planner_id": planner,
                        "task_id": task,
                        "plan_hashes": hashes,
                        "rankings": {s: [4, 3, 2, 1, 0] for s in replay.SELECTOR_SLOTS},
                        "approach_counts": {
                            "gpt_5_6_sol": 1 + slot % 2,
                            "muse_wonder": 1,
                        },
                        "difficulty": (
                            replay.TIERS[j % 3] if family == "mlebench" else None
                        ),
                    }
                )
            _write_rows(tmp_path / f"data/{family}/{planner}.jsonl", rows)
    _write_rows(tmp_path / "replay.jsonl", decisions)
    _seal(tmp_path)
    return tmp_path


def test_downloaded_replay_scores_both_tasks(scored):
    first = replay.replay(scored, "1")
    second = replay.replay(scored, "2")
    assert first["n_tasks"] == second["n_tasks"] == 6
    assert first["n_groups"] == second["n_groups"] == 30
    hit = first["families"]["mlebench"]["Opus 5.5"]["pooled"]["metrics"]
    assert hit["hit_at_1"] == {"mean": 1, "n": 20}
    assert hit["chance_hit_at_1"] == {"mean": 0.2, "n": 20}
    assert second["families"]["mlebench"]["mean_metrics"]["mean_mean_of_n"] == 0.5
    assert second["execution_coverage"]["n_grading_failure_zero_labels"] == 1
    assert second["execution_coverage"]["n_completed_with_measured_reward"] == 149
    assert second["complete_task_diagnostic"]["n_tasks_omitted"] == 1
    assert second["judge_count_agreement"]["n_exact"] == 18


def _write_kimi(scored, defect=None):
    base = replay.read_rows((scored / "replay.jsonl").read_bytes())
    fields = ("family", "planner_id", "task_id", "plan_hashes")
    rows = [{**{k: r[k] for k in fields}, "ranking": [0, 1, 2, 3, 4]} for r in base]
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows.append(rows[0])
    elif defect == "wrong_plan":
        rows[0]["plan_hashes"][0] = "0" * 64
    elif defect == "bad_rank":
        rows[0]["ranking"][0] = True
    path = scored / replay.KIMI_SELECTOR_FILE
    _write_rows(path, rows)
    manifest = scored / "replay_manifest.json"
    meta = json.loads(manifest.read_bytes())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    meta["task1_selector_extensions"] = {
        path.name: "0" * 64 if defect == "checksum" else digest
    }
    manifest.write_text(json.dumps(meta), encoding="utf-8")


def test_optional_kimi_rankings_keep_existing_results(scored):
    before = replay.replay(scored, "1")
    task2 = replay.replay(scored, "2")
    _write_kimi(scored)
    after = replay.replay(scored, "1")
    for family, selectors in after["families"].items():
        kimi = selectors.pop("Kimi-K3.1-Pro")["pooled"]
        assert kimi["metrics"]["hit_at_1"] == {"mean": 0, "n": kimi["n_ok"]}
        assert selectors == before["families"][family]
    assert "Kimi-K3.1-Pro" in after["mlebench_by_difficulty"]["Low"]
    assert "Kimi-K3.1-Pro" in after["complete_task_diagnostic"]["mlebench"]
    assert replay.replay(scored, "2") == task2
    assert "Kimi-K3.1-Pro" in replay.format_tables(replay.replay(scored, "1"))


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "wrong_plan", "bad_rank", "checksum"]
)
def test_invalid_kimi_rankings_are_rejected(scored, defect):
    _write_kimi(scored, defect)
    with pytest.raises(ValueError, match="Kimi"):
        replay.replay(scored, "1")


@pytest.mark.parametrize(
    "bad_input",
    ["unsealed_change", "foreign_rank", "wrong_plan_binding", "missing_group"],
)
def test_downloaded_replay_rejects_bad_inputs(scored, bad_input):
    path = scored / "replay.jsonl"
    rows = replay.read_rows(path.read_bytes())
    if bad_input == "foreign_rank":
        rows[0]["rankings"]["opus_5_5"] = [0, 1, 2, 3, 5]
    elif bad_input == "wrong_plan_binding":
        rows[0]["plan_hashes"][0] = "0" * 40
    else:
        rows.pop()
    _write_rows(path, rows)
    if bad_input != "unsealed_change":
        _seal(scored)
    with pytest.raises(ValueError):
        replay.replay(scored, "1")


@pytest.mark.parametrize(
    ("task", "title", "headline_row", "tier_row"),
    [
        (
            "1",
            "Task 1 — Hit@1",
            ["Tie-aware chance", "20.0%", "20.0%", "20.0%"],
            "Pairwise agreement",
        ),
        (
            "2",
            "Task 2 — Mean best-of-five normalized reward",
            ["Kimi K3", "1.000", "1.000", "1.000"],
            "Completion after audit",
        ),
    ],
)
def test_table_only(scored, capsys, task, title, headline_row, tier_row):
    before = set(scored.iterdir())
    replay.main([str(scored), "--task", task, "--table"])
    out = capsys.readouterr().out
    assert out.startswith(title + "\n")
    assert "MLE-bench by task difficulty" in out
    assert "Low (2 tasks)" in out and tier_row in out
    assert headline_row in [re.split(r"\s{2,}", line) for line in out.splitlines()]
    assert set(scored.iterdir()) == before


def test_table_preserves_json_report(scored, capsys):
    output = scored / "report.json"
    both = scored / "report-with-table.json"
    replay.main([str(scored), "--task", "2", "--output", str(output)])
    assert not capsys.readouterr().out
    replay.main([str(scored), "--task", "2", "--table", "--output", str(both)])
    assert "Task 2 —" in capsys.readouterr().out
    assert output.read_bytes() == both.read_bytes()


def test_replay_requires_an_output_mode(capsys):
    with pytest.raises(SystemExit, match="2"):
        replay.main(["nonexistent", "--task", "1"])
    assert "choose --output, --table, or both" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("receipt", "kind"),
    [
        ("agent: invalid_submission | diagnostic", "invalid_submission"),
        ("agent: submission_missing", "submission_missing"),
        ("harness: nonfinite_score", None),
        ("unknown: invalid_submission", None),
        (None, None),
    ],
)
def test_only_confirmed_submission_faults_are_floor_evidence(receipt, kind):
    assert submission_failure_kind(receipt) == kind


def test_completed_submission_floor_is_not_a_measured_grade(scored):
    shard = scored / "data/mlebench/gpt_5_6_sol.jsonl"
    rows = replay.read_rows(shard.read_bytes())
    assert rows[0]["reward_evidence"] == "grading_failure_zero"
    rows[0]["reward_evidence"] = "submission_floor"
    _write_rows(shard, rows)
    _seal(scored)
    report = replay.replay(scored, "2")
    assert report["execution_coverage"]["n_submission_failure_floor"] == 1
    assert report["execution_coverage"]["n_grading_failure_zero_labels"] == 0
    assert report["execution_coverage"]["n_completed_with_measured_reward"] == 149
    assert report["complete_task_diagnostic"]["n_tasks_omitted"] == 0
