# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import ast
import builtins
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

if sys.version_info < (3, 11):
    pytest.importorskip(
        "tomli", reason="prepared-task tests need the execution extra on Python 3.10"
    )

from tastybench.execution import tasks
from tastybench.execution.tasks import (
    PUBLIC_FAMILIES,
    PreparedTaskError,
    PreparedTaskRegistry,
    PreparedTaskSpec,
    family_task_id,
    validate_prepared_task,
    validate_public_url,
)
from tastybench.schemas import ProblemRecord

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


def problem_for(spec):
    return ProblemRecord(
        family=spec.family,
        task_id=spec.task_id,
        instruction=(Path(spec.task_dir) / "instruction.md").read_text(),
        installed_packages=spec.installed_packages,
    )


def rewrite_config(spec, old, new):
    config = Path(spec.task_dir) / "task.toml"
    text = config.read_text()
    assert old in text
    config.write_text(text.replace(old, new))


def test_synthetic_validates_and_metadata_has_no_working_path(spec):
    result = validate_prepared_task(spec, problem_for(spec))
    assert len(result.fingerprint) == 64
    assert result.verifier_environment_mode == "separate"
    assert result.resources == {
        "cpus": 1,
        "memory_mb": 256,
        "gpus": 0,
        "storage_mb": 256,
    }
    assert set(result.file_hashes) == set(spec.file_manifest)
    assert "task_dir" not in spec.public_metadata()
    assert str(spec.task_dir) not in json.dumps(spec.public_metadata())
    assert spec.image_digest is None  # A tag is not a fabricated resolved digest.


@pytest.mark.parametrize("task_id", ["affine", "synthetic/affine", "synthetic:affine"])
def test_qualified_identity_and_medium_compatibility(spec, task_id):
    changed = replace(spec, task_id=task_id)
    assert changed.task_id == "affine"
    assert changed.qualified_id == "synthetic/affine"
    changed.validate(problem_for(spec))
    changed.validate(problem_for(spec).model_copy(update={"task_id": task_id}))


@pytest.mark.parametrize(
    "family, task_id",
    [
        ("synthetic", "mlgym/affine"),
        ("synthetic", "../affine"),
        ("synthetic", "a/b"),
        ("", "affine"),
        ("synthetic", ""),
    ],
)
def test_invalid_identity(family, task_id):
    with pytest.raises(PreparedTaskError):
        family_task_id(family, task_id)


def test_fingerprint_stable_across_paths_manifest_order_and_json_load(spec, tmp_path):
    before = spec.fingerprint()
    directory = tmp_path / "relocated"
    for filename in spec.file_manifest:
        target = directory / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(spec.task_dir) / filename, target)
    other = replace(
        spec, task_dir=directory, file_manifest=list(reversed(spec.file_manifest))
    )
    assert other.fingerprint() == before
    assert (
        PreparedTaskSpec(task_dir=directory, **spec.public_metadata()).fingerprint()
        == before
    )


@pytest.mark.parametrize(
    "filename",
    [
        "instruction.md",
        "task.toml",
        "environment/Dockerfile",
        "environment/inputs.json",
        "tests/test.sh",
        "tests/verify.py",
        "tests/Dockerfile",
    ],
)
def test_each_explicit_file_affects_hash(spec, filename):
    before = spec.fingerprint()
    path = Path(spec.task_dir) / filename
    # Preserve valid TOML/Dockerfile and valid instruction by appending a comment.
    path.write_bytes(path.read_bytes() + b"\n# authored content change\n")
    assert spec.fingerprint() != before


@pytest.mark.parametrize(
    "update",
    [
        {"reference_scores": [0.0, 2.0]},
        {"higher_is_better": True},
        {"reward_key": "metric"},
        {"metric_kind": "synthetic_error"},
        {"normalization": {"kind": "identity_clamped01"}, "higher_is_better": True},
        {"dataset_revision": "synthetic-v2"},
        {"image_digest": "sha256:" + "a" * 64},
        {
            "upstream_url": "https://github.com/example/synthetic",
            "upstream_revision": "v1.0.0",
        },
        {
            "reference_url": "https://github.com/example/references",
            "reference_revision": "v1.0.0",
        },
        {"preparation_recipe": "A newly authored synthetic preparation."},
    ],
)
def test_grading_and_provenance_affect_hash(spec, update):
    assert replace(spec, **update).fingerprint() != spec.fingerprint()


def test_executable_permission_is_fingerprinted(spec):
    before = spec.fingerprint()
    path = Path(spec.task_dir) / "tests/test.sh"
    path.chmod(0o755)
    assert spec.fingerprint() != before


@pytest.mark.parametrize(
    "field,value",
    [
        ("reference_scores", []),
        ("reference_scores", [float("nan")]),
        ("reference_scores", [float("inf")]),
        ("reference_scores", ["0.5"]),
        ("reference_scores", [True]),
        ("reference_scores", [10**400]),
        ("higher_is_better", None),
        ("higher_is_better", 1),
        ("metric_kind", ""),
        ("reward_key", ""),
        ("normalization", {"kind": "unknown"}),
        ("compute_kind", "tpu"),
        ("image_digest", "unknown"),
        ("image_digest", "sha256:" + "A" * 64),
        ("image_reference", "python:latest"),
        ("image_reference", "python"),
        ("image_reference", "registry.internalmeta.com/private:v1"),
        ("upstream_revision", "main"),
        ("dataset_revision", "latest"),
        ("reference_revision", ""),
        ("file_manifest", []),
        ("file_manifest", ["../secret"]),
        ("file_manifest", ["/tests/test.sh"]),
        ("file_manifest", ["a\\b"]),
        ("file_manifest", ["a//b"]),
        ("file_manifest", ["a/./b"]),
        ("file_manifest", ["a", "a"]),
    ],
)
def test_invalid_metadata_rejected(spec, field, value):
    with pytest.raises(PreparedTaskError):
        replace(spec, **{field: value})


@pytest.mark.parametrize(
    "path",
    [
        "/logs",
        "/logs/verifier/reward.json",
        "/tests/test.sh",
        "tests/x",
        "../submission.py",
        "/app/../logs/x",
        "/",
        "//app/x",
        ".",
        "C:\\a",
        "/app/*.py",
        "/app/./x",
        "/app//x",
        "/proc/self/mem",
    ],
)
def test_invalid_submission_paths(spec, path):
    with pytest.raises(PreparedTaskError):
        replace(spec, submission_paths=[path])


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/example/repo",
        "https://internalmeta.com/x",
        "https://foo.fburl.com/x",
        "https://localhost/x",
        "https://127.0.0.1/x",
        "https://[::1]/x",
        "https://10.0.0.1/x",
        "https://private.example.com/x",
        "https://user:password@github.com/example/repo",
        "https://github.com/example/repo?token=redacted",
        "https://github.com/example/repo#token",
        "file:///home/private/data",
        "https://%69nternalmeta.com/x",
    ],
)
def test_private_or_signed_provenance_urls(url):
    with pytest.raises(ValueError):
        validate_public_url(url)


@pytest.mark.parametrize(
    "recipe",
    [
        "Use /checkpoint/private/data",
        "https://foo.internalmeta.com/tasks",
        "https://private.example.com/data",
        "token from api_key=abc",
        "Read ${API_KEY}",
        "file:///private/data",
    ],
)
def test_secret_or_private_preparation_recipes(spec, recipe):
    with pytest.raises(PreparedTaskError):
        replace(spec, preparation_recipe=recipe)


def test_url_optional_unknown_and_public_metadata(spec):
    assert validate_public_url("https://github.com/facebookresearch/airs-bench")
    assert spec.upstream_url is None
    assert spec.upstream_revision is None
    assert set(PUBLIC_FAMILIES) == {"airsbench", "mlgym", "mlebench"}
    for family in PUBLIC_FAMILIES.values():
        validate_public_url(family.upstream_url)
        assert family.preparation_entrypoint and family.reference_contract


@pytest.mark.parametrize(
    "name", ["instruction.md", "tests/test.sh", "environment/inputs.json"]
)
def test_file_symlink_even_with_internal_target(spec, name):
    path = Path(spec.task_dir) / name
    backup = path.with_name(path.name + ".authored")
    path.rename(backup)
    path.symlink_to(backup)
    with pytest.raises(PreparedTaskError, match="symlink"):
        spec.validate()


def test_unlisted_symlink_is_rejected_without_descending(spec, tmp_path):
    (Path(spec.task_dir) / "tests/secret-link").symlink_to(tmp_path / "missing")
    with pytest.raises(PreparedTaskError):
        spec.validate()


@pytest.mark.parametrize("component", ["task", "tests", "environment"])
def test_directory_symlinks(spec, tmp_path, component):
    path = (
        Path(spec.task_dir) if component == "task" else Path(spec.task_dir) / component
    )
    real = tmp_path / (component + "-real")
    path.rename(real)
    path.symlink_to(real, target_is_directory=True)
    with pytest.raises(PreparedTaskError, match="symlink"):
        spec.validate()


def test_ancestor_symlink_rejected(spec, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(PreparedTaskError, match="symlink"):
        replace(spec, task_dir=alias / "task").validate()


def test_explicit_parent_escape_in_task_dir_rejected(spec):
    with pytest.raises(PreparedTaskError, match="parent"):
        replace(spec, task_dir=Path(spec.task_dir) / "../task").validate()


def test_no_recursive_walk_unknown_tree_or_data_discovery(spec, monkeypatch):
    root = Path(spec.task_dir)
    (root / "unknown").mkdir()
    (root / "unknown/do-not-read").write_text("synthetic unknown bytes")
    calls = []
    original = tasks.os.scandir

    def bounded_scandir(path):
        calls.append(Path(path))
        assert Path(path) != root / "unknown"
        return original(path)

    monkeypatch.setattr(tasks.os, "scandir", bounded_scandir)
    with pytest.raises(PreparedTaskError, match="unlisted"):
        spec.validate()
    assert calls == [root]


def test_unlisted_file_rejected_and_listed_extra_is_hashed(spec):
    path = Path(spec.task_dir) / "environment/extra.txt"
    before = spec.fingerprint()
    path.write_text("authored extra")
    with pytest.raises(PreparedTaskError, match="unlisted"):
        spec.validate()
    extra = replace(spec, file_manifest=spec.file_manifest + ["environment/extra.txt"])
    assert extra.fingerprint() != before


@pytest.mark.parametrize(
    "missing",
    ["instruction.md", "task.toml", "environment/Dockerfile", "tests/test.sh"],
)
def test_required_file_not_omittable(spec, missing):
    (Path(spec.task_dir) / missing).unlink()
    with pytest.raises(PreparedTaskError):
        spec.validate()
    with pytest.raises(PreparedTaskError):
        replace(
            spec, file_manifest=[x for x in spec.file_manifest if x != missing]
        ).validate()


def test_fifo_manifest_rejected_without_opening(spec):
    import os

    path = Path(spec.task_dir) / "environment/inputs.json"
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(PreparedTaskError, match="regular"):
        spec.validate()


def test_malformed_toml_and_invalid_instruction(spec):
    rewrite_config(spec, 'schema_version = "1.4"', "schema_version = [")
    with pytest.raises(PreparedTaskError, match="malformed"):
        spec.validate()


@pytest.mark.parametrize(
    "instruction",
    ["", "\nTask", "<!-- canary synthetic -->\nTask", "# canary marker\nTask"],
)
def test_empty_or_harbor_transformed_instruction(spec, instruction):
    (Path(spec.task_dir) / "instruction.md").write_text(instruction)
    with pytest.raises(PreparedTaskError, match="instruction"):
        spec.validate()


@pytest.mark.parametrize(
    "update",
    [
        {"instruction": "different problem"},
        {"installed_packages": "different packages"},
        {"family": "mlgym"},
        {"task_id": "other"},
    ],
)
def test_problem_record_mismatch(spec, update):
    with pytest.raises(PreparedTaskError, match="match"):
        spec.validate(problem_for(spec).model_copy(update=update))


@pytest.mark.parametrize("mode", ["shared", "unknown", ""])
def test_verifier_must_be_explicit_separate(spec, mode):
    if mode:
        rewrite_config(
            spec, 'environment_mode = "separate"', f'environment_mode = "{mode}"'
        )
    else:
        rewrite_config(
            spec,
            'environment_mode = "separate"',
            "# omitted mode, even though verifier environment is present",
        )
    with pytest.raises(PreparedTaskError, match="separate"):
        spec.validate()


def test_multistep_explicitly_unsupported(spec):
    rewrite_config(
        spec,
        'schema_version = "1.4"',
        'schema_version = "1.4"\nsteps = [{name = "one"}]',
    )
    with pytest.raises(PreparedTaskError, match="multi-step"):
        spec.validate()


@pytest.mark.parametrize(
    "old,new",
    [
        ("cpus = 1", "cpus = 0"),
        ("cpus = 1", "cpus = true"),
        ("memory_mb = 256", "memory_mb = -1"),
        ("gpus = 0", "gpus = -1"),
        ("gpus = 0", "gpus = 1"),
        ("gpus = 0", "# GPU count undeclared"),
        ("storage_mb = 256", "storage_mb = 0"),
        ("build_timeout_sec = 120", "build_timeout_sec = nan"),
    ],
)
def test_invalid_resource_information(spec, old, new):
    rewrite_config(spec, old, new)
    with pytest.raises(PreparedTaskError):
        spec.validate()


def test_gpu_orientation_explicit_not_guessed_from_family(spec):
    rewrite_config(spec, "gpus = 0", "gpus = 1")
    with pytest.raises(PreparedTaskError, match="CPU/GPU"):
        spec.validate()
    assert (
        replace(spec, compute_kind="gpu", family="mlgym").validate().resources["gpus"]
        == 1
    )


@pytest.mark.parametrize(
    "field,changed", [("installed_packages", ""), ("submission_paths", [])]
)
def test_required_environment_and_submission_declarations(spec, field, changed):
    with pytest.raises(PreparedTaskError, match="declarations"):
        replace(spec, **{field: changed}).validate()


def test_installed_package_declaration_consistency(spec):
    rewrite_config(spec, spec.installed_packages, "another package list")
    with pytest.raises(PreparedTaskError, match="installed_packages"):
        spec.validate()


@pytest.mark.parametrize(
    "artifact",
    [
        '{source="/tests/test.sh"}',
        '{source="/app/../logs/reward.json"}',
        '{source="/app/submission.py", destination="../escape"}',
        '{source="/app/submission.py", destination="/absolute"}',
        '{source="/app/submission.py", destination="manifest.json"}',
        '{source="/app/submission.py", service="sidecar"}',
        '{source="/app/submission.py", exclude=["*"]}',
        '{destination="missing-source"}',
    ],
)
def test_artifact_config_rejection(spec, artifact):
    rewrite_config(
        spec, '{source = "/app/submission.py", destination = "submission.py"}', artifact
    )
    with pytest.raises(PreparedTaskError):
        spec.validate()


def test_artifacts_exactly_match_spec(spec):
    with pytest.raises(PreparedTaskError, match="exactly match"):
        replace(spec, submission_paths=["/app/other.py"]).validate()


def test_nonempty_pinned_public_dockerfile(spec):
    path = Path(spec.task_dir) / "environment/Dockerfile"
    path.write_text("FROM python:latest\n")
    with pytest.raises(PreparedTaskError, match="version tag"):
        spec.validate()
    path.write_text("RUN echo no-base\n")
    with pytest.raises(PreparedTaskError, match="FROM"):
        spec.validate()


def test_image_metadata_conflict(spec):
    with pytest.raises(PreparedTaskError, match="image_reference"):
        replace(spec, image_reference="python:3.12.7-slim-bookworm").validate()
    with pytest.raises(PreparedTaskError, match="digest mismatch"):
        replace(
            spec,
            image_reference="python@sha256:" + "b" * 64,
            image_digest="sha256:" + "a" * 64,
        )


@pytest.mark.parametrize("family", ["airsbench", "mlgym", "mlebench", "synthetic"])
def test_registry_family_semantics_and_collision_isolation(spec, family):
    registry = PreparedTaskRegistry()
    changed = replace(spec, family=family)
    registered = registry.register(changed)
    assert registry.list() == [f"{family}/affine"]
    assert registry.get(family, "affine").fingerprint() == registered.fingerprint
    assert registry.get(family, f"{family}/affine").qualified_id == f"{family}/affine"
    with pytest.raises(PreparedTaskError, match="already registered"):
        registry.register(changed)


def test_registry_same_local_id_multiple_families(spec):
    registry = PreparedTaskRegistry()
    registry.register(replace(spec, family="mlgym"))
    registry.register(replace(spec, family="mlebench"))
    assert registry.list() == ["mlebench/affine", "mlgym/affine"]
    assert registry.list("mlgym") == ["mlgym/affine"]
    with pytest.raises(KeyError):
        registry.get("airsbench", "affine")


def test_registry_explicit_only_and_no_mutation_through_caller(spec):
    registry = PreparedTaskRegistry()
    assert registry.list() == []
    registry.register(spec)
    spec.reference_scores.append(1000.0)
    assert registry.get("synthetic", "affine").reference_scores == [0.0, 1.0, 5.0, 10.0]
    returned = registry.get("synthetic", "affine")
    returned.reference_scores.clear()
    assert registry.get("synthetic", "affine").reference_scores
    path = Path(spec.task_dir) / "environment/inputs.json"
    path.write_text("authored changed data")
    with pytest.raises(PreparedTaskError, match="changed"):
        registry.get("synthetic", "affine")


def test_registry_rejects_unknown_family_and_can_disable_synthetic(spec):
    with pytest.raises(PreparedTaskError, match="family"):
        PreparedTaskRegistry().register(replace(spec, family="unknown"))
    with pytest.raises(PreparedTaskError, match="family"):
        PreparedTaskRegistry(allow_synthetic=False).register(spec)


@pytest.mark.parametrize(
    "declaration",
    [
        'env = "not-a-table"',
        'env = {OPENAI_API_KEY = "secret-value"}',
        "env = {VALUE = 1}",
    ],
)
def test_malformed_or_secret_environment_variables(spec, declaration):
    rewrite_config(spec, 'workdir = "/app"', 'workdir = "/app"\n' + declaration)
    with pytest.raises(PreparedTaskError, match="env"):
        spec.validate()


def test_metadata_provenance_cannot_conflict(spec):
    rewrite_config(
        spec,
        "[metadata]",
        '[metadata]\nupstream_url = "https://internalmeta.com/private"',
    )
    with pytest.raises(PreparedTaskError, match="provenance"):
        spec.validate()


def test_ssh_private_recipe_link_rejected(spec):
    with pytest.raises(PreparedTaskError):
        replace(spec, preparation_recipe="ssh://private.example.com/task")


def test_actual_public_harbor_config_and_task_api_no_container_run(spec):
    pytest.importorskip("harbor")
    from importlib.metadata import version

    if version("harbor") != "0.24.0":
        pytest.skip("contract targets optional public Harbor 0.24.0")
    from harbor.models.task.config import TaskConfig
    from harbor.models.task.task import Task
    from harbor.models.task.verifier_mode import resolve_verifier_environment_definition

    config = TaskConfig.model_validate_toml(
        (Path(spec.task_dir) / "task.toml").read_text()
    )
    assert config.verifier.environment_mode.value == "separate"
    # Known tiny synthetic tree only, after explicit-manifest validation.
    spec.validate()
    task = Task(spec.task_dir)
    assert task.instruction == problem_for(spec).instruction
    definition = resolve_verifier_environment_definition(task.config, task.paths)
    assert definition.bundled_tests
    assert definition.directory == Path(spec.task_dir) / "tests"


def test_python310_toml_fallback_without_harbor(monkeypatch):
    tomllib = pytest.importorskip("tomllib")

    original = builtins.__import__

    def fallback_import(name, *args, **kwargs):
        if name == "tomllib":
            raise ImportError("simulate Python 3.10")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fallback_import)
    monkeypatch.setitem(sys.modules, "tomli", SimpleNamespace(loads=tomllib.loads))
    assert tasks._toml('value = "synthetic"') == {"value": "synthetic"}


def test_python310_missing_optional_parser_is_clear(monkeypatch):
    original = builtins.__import__

    def no_parser(name, *args, **kwargs):
        if name in {"tomllib", "tomli"}:
            raise ImportError("simulate no public TOML parser")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_parser)
    with pytest.raises(RuntimeError, match="Python 3.10.*tomli"):
        tasks._toml('value = "synthetic"')


def test_python310_syntax_and_no_harbor_import_needed():
    for filename in ("tasks.py", "grading.py"):
        source = (Path(tasks.__file__).parent / filename).read_text()
        ast.parse(source, feature_version=(3, 10))
        assert "from harbor" not in source
        assert "import harbor" not in source
