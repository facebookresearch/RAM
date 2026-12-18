# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import math
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

if sys.version_info < (3, 11):
    pytest.importorskip(
        "tomli", reason="prepared-task tests need the execution extra on Python 3.10"
    )

from tastybench.execution.grading import (
    GradeResult,
    GradingError,
    grade_prepared_reward,
    verifier_reward,
)
from tastybench.execution.tasks import PreparedTaskSpec
from tastybench.scoring.normalization import NormalizationSpec, normalize_reward


def percentile(value, refs, *, higher_is_better):
    return normalize_reward(
        value,
        normalization=NormalizationSpec(),
        reference_scores=refs,
        higher_is_better=higher_is_better,
    )


EXAMPLE = Path(__file__).parents[1] / "examples/full_synthetic_task"


@pytest.fixture
def spec(tmp_path):
    values = json.loads((EXAMPLE / "prepared_task.json").read_text())
    directory = tmp_path / "task"
    for filename in values["file_manifest"]:
        target = directory / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(EXAMPLE / "task" / filename, target)
    values["task_dir"] = directory
    return PreparedTaskSpec(**values)


@pytest.mark.parametrize(
    "value,refs,higher,expected",
    [
        (2.0, [1.0, 2.0, 3.0], True, 1 / 3),
        (2.0, [1.0, 2.0, 3.0], False, 1 / 3),
        (1.0, [1.0, 1.0, 2.0], True, 0.0),
        (1.0, [1.0, 1.0, 2.0], False, 1 / 3),
        (2.0, [1.0, 1.0, 2.0], True, 2 / 3),
        (10.0, [1.0, 2.0, 3.0], True, 1.0),
        (10.0, [1.0, 2.0, 3.0], False, 0.0),
        (-10.0, [1.0, 2.0, 3.0], False, 1.0),
        (-10.0, [1.0, 2.0, 3.0], True, 0.0),
        (0.0, [0.0], True, 0.0),
        (0.0, [0.0], False, 0.0),
        (0.1, [0.0], True, 1.0),
        (-0.1, [0.0], True, 0.0),
        (0.25, [0.1, 0.5, 0.9], True, 1 / 3),
        (-2.0, [-3.0, -2.0, -1.0], True, 1 / 3),
    ],
)
def test_strict_reference_fraction_ties_and_both_directions(
    value, refs, higher, expected
):
    assert percentile(value, refs, higher_is_better=higher) == expected


def test_no_rounding_or_tolerance_turns_near_ties_into_ties():
    above = math.nextafter(1.0, math.inf)
    below = math.nextafter(1.0, -math.inf)
    assert percentile(above, [1.0], higher_is_better=True) == 1.0
    assert percentile(below, [1.0], higher_is_better=False) == 1.0
    assert percentile(1.0, [1.0], higher_is_better=True) == 0.0


def test_lower_metric_and_explicit_direction_normalization_are_equivalent():
    raw = [0.1, 0.3, 0.5, 0.5]
    assert percentile(0.3, raw, higher_is_better=False) == percentile(
        -0.3,
        [-x for x in raw],
        higher_is_better=True,
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        "0.0",
        [],
        {},
        float("nan"),
        float("inf"),
        -float("inf"),
        10**400,
    ],
)
def test_missing_malformed_or_nonfinite_reward_rejected(value):
    with pytest.raises(GradingError):
        verifier_reward({"reward": value})


@pytest.mark.parametrize(
    "refs",
    [
        [],
        None,
        "0.0",
        [None],
        [True],
        ["0.0"],
        [float("inf")],
        [float("nan")],
        [0.0, float("inf")],
    ],
)
def test_malformed_reference_distribution_is_not_ignored(spec, refs):
    with pytest.raises(ValueError):
        replace(spec, reference_scores=refs)


@pytest.mark.parametrize("orientation", [None, 0, 1, "higher", "lower"])
def test_direction_required_and_not_coerced(spec, orientation):
    with pytest.raises(ValueError):
        replace(spec, higher_is_better=orientation)


def test_missing_direction_argument_is_an_error():
    with pytest.raises(TypeError):
        percentile(0.5, [0.0])


@pytest.mark.parametrize(
    "rewards",
    [
        None,
        {},
        [],
        0.0,
        "0.0",
        {"other": 0.0},
        {"reward": None},
        {"reward": True},
        {"reward": "0.0"},
        {"reward": float("nan")},
        {"reward": float("inf")},
        {"reward": [0.0]},
        {"reward": {"score": 0.0}},
        {"reward": 0.0, "other": float("nan")},
        {"reward": 0.0, 1: 0.0},
    ],
)
def test_reward_mapping_strict_evidence(rewards):
    with pytest.raises(GradingError):
        verifier_reward(rewards)


def test_selected_reward_key_is_exact_no_implicit_fallback():
    assert verifier_reward({"score": 0.5}, reward_key="score") == 0.5
    assert verifier_reward({"reward": 0.0}) == 0.0  # Real zero is valid evidence.
    with pytest.raises(GradingError):
        verifier_reward({"score": 0.5})


def test_raw_reward_in_unit_interval_is_still_normalized(spec):
    prepared = replace(spec, higher_is_better=True, reference_scores=[0.0, 0.5, 1.0])
    result = grade_prepared_reward(prepared, {"reward": 0.5})
    assert result.raw_metric_value == 0.5
    assert result.normalized_reward == 1 / 3
    assert result.task_fingerprint == prepared.fingerprint()
    assert result.outcome_fields() == {
        "normalized_reward": 1 / 3,
        "normalization_registry_hash": prepared.normalization_registry_hash(),
        "raw_metric_value": 0.5,
        "metric_kind": spec.metric_kind,
    }


@pytest.mark.parametrize(
    "normalization,refs,raw,expected",
    [
        ({"kind": "identity_clamped01"}, [], 0.25, 0.25),
        ({"kind": "identity_clamped01"}, [0.4], 0.25, 0.25),
        ({"kind": "identity_clamped01"}, [], -1.0, 0.0),
        ({"kind": "symmetric_baseline_magnitude", "scale": 2.0}, [], -1.0, 0.25),
        ({"kind": "symmetric_baseline_magnitude", "scale": 2.0}, [0.0], 0.0, 0.5),
        ({"kind": "symmetric_baseline_magnitude", "scale": 2.0}, [], 4.0, 1.0),
    ],
)
def test_prepared_normalization_applies_selected_transform(
    spec, normalization, refs, raw, expected
):
    task = replace(
        spec, higher_is_better=True, normalization=normalization, reference_scores=refs
    )
    result = grade_prepared_reward(task, {"reward": raw})
    assert result.raw_metric_value == raw
    assert result.normalized_reward == expected
    assert result.normalization_registry_hash == task.normalization_registry_hash()
    assert result.normalization.model_dump(exclude_none=True) == normalization
    assert len(result.normalization_registry_hash) == 64


@pytest.mark.parametrize(
    "normalization",
    [
        {"kind": "unknown"},
        {"kind": "identity_clamped01", "scale": 1.0},
        {"kind": "symmetric_baseline_magnitude"},
        {"kind": "symmetric_baseline_magnitude", "scale": True},
        {"kind": "symmetric_baseline_magnitude", "scale": float("inf")},
    ],
)
def test_invalid_prepared_normalization_fails_before_environment(spec, normalization):
    with pytest.raises(ValueError, match="normalization"):
        replace(spec, normalization=normalization)


def test_normalization_direction_and_registry_boundaries(spec):
    with pytest.raises(ValueError, match="higher-is-better"):
        replace(spec, normalization={"kind": "identity_clamped01"})
    with pytest.raises(ValueError, match="nonempty"):
        replace(spec, reference_scores=[])
    a = replace(
        spec,
        higher_is_better=True,
        normalization={"kind": "symmetric_baseline_magnitude", "scale": 2.0},
    )
    different = [
        replace(
            a, normalization={"kind": "symmetric_baseline_magnitude", "scale": 3.0}
        ),
        replace(a, reference_scores=list(reversed(a.reference_scores))),
        replace(a, reference_revision="other-revision"),
        replace(a, reward_key="other"),
    ]
    for changed in different:
        assert changed.fingerprint() != a.fingerprint()
        assert changed.normalization_registry_hash() != a.normalization_registry_hash()
        with pytest.raises(GradingError, match="changed"):
            grade_prepared_reward(
                changed, {changed.reward_key: 0.0}, expected_fingerprint=a.fingerprint()
            )


@pytest.mark.parametrize(
    "field,value",
    [
        ("normalized_reward", 0.13),
        ("normalization_registry_hash", "b" * 64),
        ("normalization", {"kind": "identity_clamped01"}),
    ],
)
def test_grade_rejects_forged_normalization_binding(spec, field, value):
    data = grade_prepared_reward(spec, {"reward": 0.0}).model_dump()
    data[field] = value
    with pytest.raises(ValidationError):
        GradeResult.model_validate(data)


def test_grade_rejects_changed_pre_execution_fingerprint(spec):
    expected = spec.fingerprint()
    assert (
        grade_prepared_reward(
            spec, {"reward": 0.0}, expected_fingerprint=expected
        ).task_fingerprint
        == expected
    )
    changed = replace(spec, reference_scores=[1.0, 2.0])
    with pytest.raises(GradingError, match="changed"):
        grade_prepared_reward(changed, {"reward": 0.0}, expected_fingerprint=expected)


def test_grade_requires_the_selected_reward_key(spec):
    with pytest.raises(GradingError):
        grade_prepared_reward(spec, {"raw_metric": 0.0})
    result = grade_prepared_reward(
        replace(spec, reward_key="raw_metric"), {"raw_metric": 0.0}
    )
    assert result.normalized_reward == 0.75


@pytest.mark.parametrize(
    "family,metric,refs,higher,reward,expected",
    [
        ("airsbench", "raw_rouge1", [0.2, 0.5, 0.8], True, 0.5, 1 / 3),
        ("airsbench", "raw_mase", [0.5, 1.0, 1.5], False, 1.0, 1 / 3),
        ("mlgym", "baseline_relative_delta", [0.0], True, 0.01, 1.0),
        ("mlgym", "baseline_relative_delta", [0.0], True, 0.0, 0.0),
        ("mlgym", "raw_loss", [1.0, 2.0], False, 1.0, 0.5),
        ("mlebench", "raw_rmse", [0.1, 0.2, 0.3], False, 0.2, 1 / 3),
        ("mlebench", "negative_rmse", [-0.1, -0.2, -0.3], True, -0.2, 1 / 3),
    ],
)
def test_selected_family_semantics_explicit_not_inferred(
    spec, family, metric, refs, higher, reward, expected
):
    prepared = replace(
        spec,
        family=family,
        metric_kind=metric,
        reference_scores=refs,
        higher_is_better=higher,
    )
    result = grade_prepared_reward(prepared, {"reward": reward})
    assert result.normalized_reward == expected
    assert result.metric_kind == metric
    assert result.qualified_task_id == f"{family}/affine"


def test_full_provenance_and_metadata_unknowns_are_explicit(spec):
    prepared = replace(
        spec,
        upstream_url="https://github.com/example/task",
        upstream_revision="v1.0.0",
        reference_url="https://github.com/example/reference",
        reference_revision="v2.0.0",
    )
    result = grade_prepared_reward(prepared, {"reward": 0.0})
    metadata = result.model_dump()
    assert result.normalized_reward == 0.75
    assert metadata["upstream_revision"] == "v1.0.0"
    assert metadata["dataset_revision"] == "authored-synthetic-affine-v1"
    assert metadata["image_digest"] is None
    assert metadata["higher_is_better"] is False
    assert metadata["reference_scores"] == [0.0, 1.0, 5.0, 10.0]
    assert str(spec.task_dir) not in json.dumps(metadata)
    assert GradeResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    "update",
    [
        {"normalized_reward": float("nan")},
        {"normalized_reward": -0.1},
        {"normalized_reward": 1.1},
        {"normalized_reward": 0.5},
        {"unexpected_score_axis": 1.1},
        {"raw_metric_value": None},
        {"reference_scores": []},
        {"raw_metric_value": float("inf")},
        {"reference_scores": [float("nan")]},
    ],
)
def test_grade_result_cannot_fabricate_inconsistent_success(spec, update):
    data = grade_prepared_reward(spec, {"reward": 0.0}).model_dump()
    data.update(update)
    with pytest.raises(ValidationError):
        GradeResult.model_validate(data)


def test_synthetic_artifact_execution_and_metric_only_under_tmp(tmp_path):
    program = tmp_path / "submission.py"
    shutil.copyfile(EXAMPLE / "example_submission.py", program)
    completed = subprocess.run(
        [sys.executable, "-I", "-B", str(program)],
        input=b'{"inputs": [-3, 0, 4, 8]}',
        capture_output=True,
        cwd=tmp_path,
        timeout=5,
        check=True,
    )
    # Load authored pure metric code without creating __pycache__ in a task tree.
    namespace = {"__name__": "synthetic_metric_test"}
    source = EXAMPLE / "task/tests/verify.py"
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    assert namespace["mean_absolute_error"](completed.stdout) == 0.0
    with pytest.raises(RuntimeError, match="separate image"):
        namespace["execute_submission"](program)


def load_authored_script(filename):
    source = EXAMPLE / filename
    namespace = {"__name__": "synthetic_script_test", "__file__": str(source)}
    exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("engine", ["docker", "podman"])
def test_model_free_smoke_engine_selection_and_cleanup_are_mocked(
    tmp_path, monkeypatch, engine
):
    namespace = load_authored_script("smoke.py")
    commands = []

    def fake_command(selected, *args, check=True):
        commands.append((selected, args, check))
        if args[0] == "cp":
            target = Path(args[-1])
            assert target.is_relative_to(tmp_path)
            if args[1].endswith("submission.py"):
                target.write_bytes((EXAMPLE / "example_submission.py").read_bytes())
            else:
                target.write_text('{"reward": 0.0}', encoding="utf-8")

    monkeypatch.setitem(namespace, "container_command", fake_command)
    output = tmp_path / "output"
    namespace["run"](output, engine=engine)
    assert all(selected == engine for selected, _, _ in commands)
    creates = [args for _, args, _ in commands if args[0] == "create"]
    assert len(creates) == 2
    names = []
    for args in creates:
        names.append(args[args.index("--name") + 1])
        assert args[args.index("--network") + 1] == "none"
        assert args[args.index("--cap-drop") + 1] == "ALL"
        assert args[args.index("--mount") + 1].endswith(",readonly")
        assert args[args.index("--memory") + 1] == "256m"
    assert all(name.startswith("tastybench-synthetic-") for name in names)
    assert commands[-2][1] == ("rm", "-f", *names)
    assert commands[-1][1] == ("image", "rm", *(name + ":v1" for name in names))
    result = json.loads((output / "grading.json").read_text(encoding="utf-8"))
    assert result["normalized_reward"] == 0.75


def test_model_free_smoke_failure_cleans_only_named_resources(tmp_path, monkeypatch):
    namespace = load_authored_script("smoke.py")
    commands = []

    def fake_command(engine, *args, check=True):
        commands.append((engine, args))
        if args[0] == "start":
            raise RuntimeError("synthetic mocked container failure")

    monkeypatch.setitem(namespace, "container_command", fake_command)
    output = tmp_path / "failed-output"
    with pytest.raises(RuntimeError, match="mocked"):
        namespace["run"](output, engine="podman")
    assert commands[-2][1][:2] == ("rm", "-f")
    assert commands[-1][1][:2] == ("image", "rm")
    assert all(name.startswith("tastybench-synthetic-") for name in commands[-2][1][2:])
    assert not (output / "reward.json").exists()
    assert not (output / "grading.json").exists()


def test_smoke_default_engine_and_invalid_engine(tmp_path):
    import inspect

    namespace = load_authored_script("smoke.py")
    assert inspect.signature(namespace["run"]).parameters["engine"].default == "docker"
    with pytest.raises(ValueError, match="engine"):
        namespace["run"](tmp_path / "output", engine="unknown")
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("timeout", [False, True])
def test_guarded_verifier_restores_scratch_ownership_with_mocked_process(
    tmp_path, monkeypatch, timeout
):
    namespace = load_authored_script("task/tests/verify.py")
    source = tmp_path / "submission.py"
    source.write_bytes((EXAMPLE / "example_submission.py").read_bytes())
    ownership = []
    killed = []
    original_directory = namespace["tempfile"].TemporaryDirectory
    monkeypatch.setitem(namespace, "_require_verifier_container", lambda: None)
    monkeypatch.setattr(
        namespace["tempfile"],
        "TemporaryDirectory",
        lambda **kwargs: original_directory(dir=tmp_path, prefix="synthetic-"),
    )
    monkeypatch.setattr(
        namespace["os"],
        "chown",
        lambda *args, **kwargs: ownership.append((args, kwargs)),
    )
    monkeypatch.setattr(
        namespace["os"], "killpg", lambda pid, sig: killed.append((pid, sig))
    )

    class FakeProcess:
        pid = 12345
        returncode = 0

        def __init__(self, args, **kwargs):
            assert kwargs["start_new_session"] is True
            assert kwargs["cwd"] == "/work"
            self.stdout = kwargs["stdout"]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, data, timeout):
            assert json.loads(data) == {"inputs": [-3, 0, 4, 8]}
            if timeout == 5 and should_timeout:
                raise subprocess.TimeoutExpired("synthetic", timeout)
            self.stdout.write(b"[-5,1,9,17]")

    should_timeout = timeout
    monkeypatch.setattr(namespace["subprocess"], "Popen", FakeProcess)
    if timeout:
        with pytest.raises(subprocess.TimeoutExpired):
            namespace["execute_submission"](source)
    else:
        assert namespace["execute_submission"](source) == b"[-5,1,9,17]"
    assert ownership[0][0][1:] == (65534, 65534)
    assert ownership[-1][0][1:] == (0, 0)
    assert ownership[-1][1] == {"follow_symlinks": False}
    assert len(killed) == 1


def test_guarded_preexec_enters_private_scratch_only_after_uid_drop(
    tmp_path, monkeypatch
):
    namespace = load_authored_script("task/tests/verify.py")
    order = []
    monkeypatch.setitem(namespace, "_drop_privileges", lambda: order.append("drop"))
    monkeypatch.setattr(
        namespace["os"], "chdir", lambda path: order.append(("chdir", path))
    )
    namespace["_drop_and_enter"](tmp_path)
    assert order == ["drop", ("chdir", tmp_path)]


def test_huge_synthetic_prediction_is_rejected():
    namespace = {"__name__": "synthetic_metric_test"}
    source = EXAMPLE / "task/tests/verify.py"
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    with pytest.raises(ValueError, match="nonfinite"):
        namespace["mean_absolute_error"](json.dumps([10**400, 1, 9, 17]).encode())


@pytest.mark.parametrize(
    "output",
    [
        b"null",
        b"{}",
        b"[]",
        b"[true, 1, 9, 17]",
        b"[NaN, 1, 9, 17]",
        b"[1, 2, 3, 1e309]",
        b"not-json",
    ],
)
def test_synthetic_verifier_rejects_malformed_outputs(output):
    namespace = {"__name__": "synthetic_metric_test"}
    source = EXAMPLE / "task/tests/verify.py"
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    with pytest.raises(ValueError):
        namespace["mean_absolute_error"](output)
