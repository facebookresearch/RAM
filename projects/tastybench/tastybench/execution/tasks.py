# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Caller-prepared public task boundary; no upstream data download or conversion.

Harbor is deliberately not imported here. Python 3.10 can use the optional
``tomli`` parser; Python 3.11+ uses the standard-library TOML parser.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import stat
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlsplit

from tastybench.schemas import ProblemRecord
from tastybench.scoring.normalization import NormalizationSpec

MAX_MANIFEST_FILES = 4096
MAX_METADATA_BYTES = 262144
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_PRIVATE_HOSTS = (
    "internalmeta.com",
    "fb.com",
    "fburl.com",
    "fbcdn.net",
    "facebook.net",
    "internalfb.com",
    "workplace.com",
    "localhost",
    "local",
    "internal",
    "corp",
)
_SECRET = re.compile(
    r"(?i)(?:api[_-]?key|access[_-]?token|password|secret|authorization)\s*[=:]|\b(?:hf_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_-]{12,})\b"
)


class PreparedTaskError(ValueError):
    """An invalid or unsupported prepared-task declaration."""


@dataclass(frozen=True)
class PublicFamily:
    family: str
    upstream_url: str
    preparation_entrypoint: str
    reference_contract: str


# Entry points, not a task bank or evidence that any original converter ran.
PUBLIC_FAMILIES = {
    "airsbench": PublicFamily(
        "airsbench",
        "https://github.com/facebookresearch/airs-bench",
        "Select an upstream revision; inspect airsbench/tasks/rad/<task>/metadata.yaml, "
        "prepare.py and evaluate_prepare.py. Follow that revision's README preparation steps "
        "outside this package; keep evaluation labels and evaluate.py verifier-only.",
        "Use task-specific scores in the same declared metric space as the verifier. "
        "The AIRS verifier must explicitly declare the normalization of its raw reward.",
    ),
    "mlgym": PublicFamily(
        "mlgym",
        "https://github.com/facebookresearch/MLGym",
        "Select an upstream revision and one configs/tasks/<task>.yaml; prepare its "
        "declared datasets and submission format outside this package. Record CPU/GPU "
        "requirements, baseline_scores and the exact scorer's reward transformation.",
        "A baseline_relative_delta reward may use a single explicit baseline reference "
        "[0.0] with higher_is_better=True. Raw accuracy/loss must instead use matching raw references.",
    ),
    "mlebench": PublicFamily(
        "mlebench",
        "https://github.com/openai/mle-bench",
        "Select an upstream revision; upstream `mlebench prepare -c <competition-id>` "
        "prepares one competition outside this package. Keep prepared/public agent-visible "
        "and prepared/private verifier-only; consult competition config/description/leaderboard.",
        "Reference scores must match the verifier's raw or explicitly transformed "
        "competition metric. Declare direction; do not infer it from a family name.",
    ),
}


def family_task_id(family: str, task_id: str) -> str:
    """Normalize local IDs or an explicitly matching family/id (or family:id)."""
    if not isinstance(family, str) or not _ID.fullmatch(family):
        raise PreparedTaskError("family must be a portable identifier")
    if not isinstance(task_id, str):
        raise PreparedTaskError("task_id must be a string")
    for prefix in (family + "/", family + ":"):
        if task_id.startswith(prefix):
            task_id = task_id[len(prefix) :]
            break
    if not _ID.fullmatch(task_id) or task_id in {".", ".."}:
        raise PreparedTaskError("task_id must be local or qualified by its own family")
    return task_id


def finite_number(value: Any, name: str) -> float:
    """Reject coercion of strings/bools and any undefined numeric value."""
    if type(value) not in (int, float):
        raise PreparedTaskError(
            f"{name} must be a finite number, not a string/bool/container"
        )
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise PreparedTaskError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise PreparedTaskError(f"{name} must be finite")
    return number


def validate_public_url(value: str) -> str:
    """Reject private/credential-bearing links, without fetching any link."""
    if not isinstance(value, str) or any(c.isspace() for c in value):
        raise PreparedTaskError("public provenance URL must be a plain HTTPS URL")
    parsed = urlsplit(value)
    host = (parsed.hostname or "").lower().rstrip(".")
    if (
        parsed.scheme != "https"
        or not host
        or "." not in host
        or not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", host)
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.port not in (None, 443)
        or re.fullmatch(r"[0-9.]+", host)
        or ":" in host
        or any(
            host == suffix or host.endswith("." + suffix) for suffix in _PRIVATE_HOSTS
        )
        or any(
            label in {"intern", "internal", "intranet", "private", "corp"}
            for label in host.split(".")
        )
    ):
        raise PreparedTaskError(
            "private, signed, credential-bearing or non-HTTPS provenance URL"
        )
    if _SECRET.search(unquote(value)) or "${" in value:
        raise PreparedTaskError("secret-bearing public provenance URL")
    return value


def _public_text(value: str, name: str) -> None:
    if not isinstance(value, str) or _SECRET.search(value) or "${" in value:
        raise PreparedTaskError(f"{name} contains secret/private template material")
    if any(
        marker in value.lower()
        for marker in (
            "/checkpoint/",
            "internalmeta.com",
            "fburl.com",
            "fwdproxy",
            "sandoq",
            "agentbox",
        )
    ):
        raise PreparedTaskError(f"{name} contains a private preparation reference")
    for url in re.findall(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s<>\"'`]+", value):
        validate_public_url(url.rstrip(".,);]"))


def _revision(value: str | None, name: str) -> None:
    if value is not None:
        if (
            not isinstance(value, str)
            or not value.strip()
            or value.lower() in {"main", "master", "head", "latest", "unknown"}
        ):
            raise PreparedTaskError(
                f"{name} must be a pinned revision or None (unknown)"
            )
        _public_text(value, name)


def _relative_file(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise PreparedTaskError("manifest paths must be relative POSIX file paths")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or any(p in ("", ".", "..") for p in value.split("/"))
        or ":" in value
    ):
        raise PreparedTaskError("manifest path escape or ambiguous path")
    return path


def _submission_path(value: str, *, destination: bool = False) -> None:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise PreparedTaskError("submission artifact path must be a POSIX path")
    path = PurePosixPath(value)
    if str(path) != value:
        raise PreparedTaskError("submission artifact path must be canonical")
    if ".." in path.parts or ":" in value or any(c in value for c in "*?[]"):
        raise PreparedTaskError("submission artifact path escape/glob is not supported")
    if (
        value.startswith("//")
        or path == PurePosixPath("/")
        or not path.parts
        or value == "."
    ):
        raise PreparedTaskError(
            "submission artifact path must name a file or directory"
        )
    if destination and (path.is_absolute() or path.parts[0] == "manifest.json"):
        raise PreparedTaskError(
            "artifact destination must be a nonreserved relative path"
        )
    parts = path.parts[1:] if path.is_absolute() else path.parts
    if parts[0] in {"logs", "tests", "solution", "proc", "sys", "dev"}:
        raise PreparedTaskError(
            "submission must not overlap protected /logs, /tests or system paths"
        )


def _image(value: str) -> None:
    _public_text(value, "image reference")
    if (
        not value
        or any(c.isspace() for c in value)
        or "://" in value
        or "@" in value
        and not _DIGEST.fullmatch(value.split("@", 1)[1])
    ):
        raise PreparedTaskError("invalid public image reference")
    registry = value.split("/", 1)[0]
    if "/" in value and ("." in registry or ":" in registry):
        validate_public_url("https://" + registry)
    if "@" not in value and (
        ":" not in value.rsplit("/", 1)[-1]
        or value.rsplit(":", 1)[-1] in {"latest", "main", "master"}
    ):
        raise PreparedTaskError(
            "image reference needs a version tag or digest, not latest"
        )


def normalization_registry_hash(
    *,
    qualified_task_id: str,
    metric_kind: str,
    reward_key: str,
    normalization: NormalizationSpec,
    higher_is_better: bool,
    reference_scores: list[float],
    reference_url: str | None,
    reference_revision: str | None,
) -> str:
    """Fingerprint this task's explicitly declared raw-score normalization."""
    payload = {
        "version": "prepared-task-normalization-v1",
        "qualified_task_id": qualified_task_id,
        "metric_kind": metric_kind,
        "reward_key": reward_key,
        "normalization": normalization.model_dump(mode="json"),
        "higher_is_better": higher_is_better,
        "reference_scores": [
            finite_number(x, "reference score") for x in reference_scores
        ],
        "reference_url": reference_url,
        "reference_revision": reference_revision,
    }
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class PreparedTaskSpec:
    family: str
    task_id: str
    task_dir: Path | str
    metric_kind: str
    higher_is_better: bool
    reference_scores: list[float] = field(default_factory=list)
    file_manifest: list[str] = field(default_factory=list)
    reward_key: str = "reward"
    installed_packages: str = ""
    submission_paths: list[str] = field(default_factory=list)
    compute_kind: str = "cpu"
    upstream_url: str | None = None
    upstream_revision: str | None = None
    image_reference: str | None = None
    image_digest: str | None = None
    dataset_revision: str | None = None
    reference_url: str | None = None
    reference_revision: str | None = None
    preparation_recipe: str = ""
    normalization: NormalizationSpec = field(default_factory=NormalizationSpec)

    def __post_init__(self) -> None:
        config = self.normalization
        if isinstance(config, NormalizationSpec):
            config = config.model_dump()
        try:
            config = NormalizationSpec.model_validate(config)
        except ValueError as exc:
            raise PreparedTaskError("invalid task normalization declaration") from exc
        object.__setattr__(self, "normalization", config)
        object.__setattr__(self, "task_id", family_task_id(self.family, self.task_id))
        if not isinstance(self.task_dir, (str, Path)):
            raise PreparedTaskError("task_dir must be a working path")
        self.validate_metadata()

    @property
    def qualified_id(self) -> str:
        return f"{self.family}/{self.task_id}"

    def validate_metadata(self) -> None:
        family_task_id(self.family, self.task_id)
        if type(self.higher_is_better) is not bool:
            raise PreparedTaskError("higher_is_better must be an explicit bool")
        for name in ("metric_kind", "reward_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise PreparedTaskError(f"{name} must be nonempty")
        if not isinstance(self.reference_scores, list):
            raise PreparedTaskError("reference_scores must be an explicit list")
        for score in self.reference_scores:
            finite_number(score, "reference score")
        try:
            normalization = NormalizationSpec.model_validate(
                self.normalization.model_dump()
            )
        except (AttributeError, ValueError) as exc:
            raise PreparedTaskError("invalid task normalization declaration") from exc
        if normalization.kind == "leaderboard_percentile" and not self.reference_scores:
            raise PreparedTaskError(
                "leaderboard_percentile requires a nonempty reference_scores list"
            )
        if normalization.kind != "leaderboard_percentile" and not self.higher_is_better:
            raise PreparedTaskError(
                "non-percentile normalization expects higher-is-better verifier output"
            )
        if (
            not isinstance(self.file_manifest, list)
            or not 1 <= len(self.file_manifest) <= MAX_MANIFEST_FILES
        ):
            raise PreparedTaskError(
                "file_manifest must be an explicit bounded nonempty file list"
            )
        for filename in self.file_manifest:
            _relative_file(filename)
        if len(set(self.file_manifest)) != len(self.file_manifest):
            raise PreparedTaskError("file_manifest contains duplicate paths")
        if self.compute_kind not in {"cpu", "gpu"}:
            raise PreparedTaskError("compute_kind must be cpu or gpu")
        if not isinstance(self.submission_paths, list):
            raise PreparedTaskError("submission_paths must be a list")
        for path in self.submission_paths:
            _submission_path(path)
        if len(set(self.submission_paths)) != len(self.submission_paths):
            raise PreparedTaskError("duplicate submission_paths")
        for name in ("upstream_url", "reference_url"):
            value = getattr(self, name)
            if value is not None:
                validate_public_url(value)
        for name in ("upstream_revision", "dataset_revision", "reference_revision"):
            _revision(getattr(self, name), name)
        if self.image_reference is not None:
            _image(self.image_reference)
        if self.image_digest is not None and (
            not isinstance(self.image_digest, str)
            or not _DIGEST.fullmatch(self.image_digest)
        ):
            raise PreparedTaskError(
                "image_digest must be sha256:<64 lowercase hex> or None"
            )
        if (
            self.image_reference
            and "@" in self.image_reference
            and self.image_digest not in (None, self.image_reference.split("@", 1)[1])
        ):
            raise PreparedTaskError("image reference/digest mismatch")
        _public_text(self.preparation_recipe, "preparation_recipe")
        if not isinstance(self.installed_packages, str):
            raise PreparedTaskError("installed_packages must be a declaration string")
        _public_text(self.installed_packages, "installed_packages")

    def validate(self, problem: ProblemRecord | None = None) -> PreparedTaskValidation:
        return validate_prepared_task(self, problem)

    def fingerprint(self) -> str:
        return self.validate().fingerprint

    def normalization_registry_hash(self) -> str:
        self.validate_metadata()
        return normalization_registry_hash(
            qualified_task_id=self.qualified_id,
            metric_kind=self.metric_kind,
            reward_key=self.reward_key,
            normalization=self.normalization,
            higher_is_better=self.higher_is_better,
            reference_scores=self.reference_scores,
            reference_url=self.reference_url,
            reference_revision=self.reference_revision,
        )

    def public_metadata(self) -> dict[str, Any]:
        """Serializable declarations; deliberately exclude the host working path."""
        result = asdict(self)
        result["normalization"] = self.normalization.model_dump(mode="json")
        del result["task_dir"]
        result["task_id"] = family_task_id(self.family, self.task_id)
        result["file_manifest"] = sorted(self.file_manifest)
        result["reference_scores"] = [
            finite_number(x, "reference score") for x in self.reference_scores
        ]
        return result


@dataclass(frozen=True)
class PreparedTaskValidation:
    fingerprint: str
    instruction: str
    file_hashes: dict[str, str]
    resources: dict[str, int]
    verifier_environment_mode: str = "separate"


def _manifest_paths(spec: PreparedTaskSpec) -> tuple[Path, dict[str, Path]]:
    raw = Path(spec.task_dir)
    if ".." in raw.parts:
        raise PreparedTaskError("task_dir must not contain parent escapes")
    root = raw.absolute()
    for part in (root, *root.parents):
        if part.is_symlink():
            raise PreparedTaskError("task_dir and its ancestors must not be symlinks")
    if not root.is_dir():
        raise PreparedTaskError("task_dir must be an existing directory")
    expected: dict[PurePosixPath, set[str]] = {PurePosixPath("."): set()}
    paths = {}
    for filename in spec.file_manifest:
        rel = _relative_file(filename)
        current = PurePosixPath(".")
        for component in rel.parts:
            expected.setdefault(current, set()).add(component)
            current /= component
        for parent in rel.parents:
            expected.setdefault(parent, set())
        path = root.joinpath(*rel.parts)
        # Check components before following any of them.
        candidate = root
        for component in rel.parts:
            candidate /= component
            if candidate.is_symlink():
                raise PreparedTaskError("task manifest must not contain symlinks")
        if not stat.S_ISREG(path.stat().st_mode):
            raise PreparedTaskError(f"manifest entry is not a regular file: {filename}")
        paths[filename] = path
    # Not a walk: list only directories named by the caller's bounded manifest.
    # Reject unknown entries without descending into an unknown directory.
    for directory, children in expected.items():
        seen = set()
        with os.scandir(root.joinpath(*directory.parts)) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise PreparedTaskError("task directory must not contain symlinks")
                if entry.name not in children:
                    raise PreparedTaskError(
                        "unlisted task entry; explicitly extend file_manifest"
                    )
                seen.add(entry.name)
        if seen != children:
            raise PreparedTaskError("missing manifest entry")
    return root, paths


def _read_text(path: Path) -> str:
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise PreparedTaskError("task metadata/recipe exceeds supported size")
    return path.read_text(encoding="utf-8")


def _toml(text: str) -> dict[str, Any]:
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError as exc:
            raise RuntimeError(
                "Python 3.10 prepared-task validation requires public tomli (execution extra)"
            ) from exc
    try:
        return tomllib.loads(text)
    except ValueError as exc:
        raise PreparedTaskError("malformed task.toml") from exc


def _public_env(values: Any) -> None:
    if not isinstance(values, dict):
        raise PreparedTaskError("environment env must be a TOML table")
    for key, value in values.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise PreparedTaskError("environment env requires string keys and values")
        _public_text(f"{key}={value}", "environment env")


def _resources(environment: dict[str, Any]) -> dict[str, int]:
    if not isinstance(environment, dict):
        raise PreparedTaskError("environment must be a TOML table")
    resources = {}
    for key, minimum in (("cpus", 1), ("memory_mb", 1), ("gpus", 0)):
        value = environment.get(key)
        if type(value) is not int or value < minimum:
            raise PreparedTaskError(
                f"environment.{key} requires an explicit integer >= {minimum}"
            )
        resources[key] = value
    if "storage_mb" in environment:
        if type(environment["storage_mb"]) is not int or environment["storage_mb"] < 1:
            raise PreparedTaskError("storage_mb must be a positive integer")
        resources["storage_mb"] = environment["storage_mb"]
    if environment.get("os", "linux") != "linux" or environment.get("tpu"):
        raise PreparedTaskError("only Linux CPU/GPU prepared tasks are supported")
    for key in ("build_timeout_sec",):
        if key in environment and finite_number(environment[key], key) <= 0:
            raise PreparedTaskError(f"{key} must be positive")
    if environment.get("mcp_servers"):
        raise PreparedTaskError("prepared-task MCP environments are not supported")
    _public_env(environment.get("env", {}))
    if environment.get("docker_image"):
        _image(environment["docker_image"])
    return resources


def _validate_prepared_task(
    spec: PreparedTaskSpec, problem: ProblemRecord | None = None
) -> PreparedTaskValidation:
    """Read-only validation and path-independent SHA256 over explicit files/declarations.

    Does not download, run, instantiate Harbor, check installed packages in a real
    image, or certify numerical parity. Revalidate immediately before execution;
    use an immutable caller-owned prepared directory to avoid concurrent mutation.
    """
    spec.validate_metadata()
    if not spec.installed_packages.strip() or not spec.submission_paths:
        raise PreparedTaskError(
            "installed_packages and submission_paths require explicit declarations"
        )
    _, paths = _manifest_paths(spec)
    required = {
        "instruction.md",
        "task.toml",
        "environment/Dockerfile",
        "tests/test.sh",
    }
    if not required.issubset(paths):
        raise PreparedTaskError(
            "manifest requires instruction.md, task.toml, environment/Dockerfile, tests/test.sh"
        )
    config = _toml(_read_text(paths["task.toml"]))
    if config.get("steps") or config.get("multi_step_reward_strategy"):
        raise PreparedTaskError(
            "multi-step Harbor tasks require explicit bridge support; not supported here"
        )
    verifier = config.get("verifier", {})
    if not isinstance(verifier, dict) or verifier.get("environment_mode") != "separate":
        raise PreparedTaskError(
            "task.toml requires verifier.environment_mode='separate'"
        )
    for section in (verifier, config.get("agent", {})):
        if not isinstance(section, dict):
            raise PreparedTaskError("agent/verifier must be TOML tables")
        if (
            "timeout_sec" in section
            and finite_number(section["timeout_sec"], "timeout_sec") <= 0
        ):
            raise PreparedTaskError("timeout_sec must be positive")
        _public_env(section.get("env", {}))
    resources = _resources(config.get("environment", {}))
    if (resources["gpus"] > 0) != (spec.compute_kind == "gpu"):
        raise PreparedTaskError("CPU/GPU declaration conflicts with environment.gpus")
    if "environment" in verifier:
        _resources(verifier["environment"])
    instruction = _read_text(paths["instruction.md"])
    if not instruction.strip():
        raise PreparedTaskError("instruction.md must not be empty")
    first = instruction.splitlines()[0]
    if (
        not first.strip()
        or "canary" in first.lower()
        and first.lstrip().startswith(("#", "<!--"))
    ):
        raise PreparedTaskError(
            "instruction would be transformed by Harbor; provide the exact effective instruction"
        )
    if problem is not None:
        if (problem.family, family_task_id(problem.family, problem.task_id)) != (
            spec.family,
            spec.task_id,
        ):
            raise PreparedTaskError("prepared task and ProblemRecord identity mismatch")
        if problem.instruction != instruction:
            raise PreparedTaskError(
                "instruction.md does not match ProblemRecord.instruction"
            )
        if problem.installed_packages != spec.installed_packages:
            raise PreparedTaskError("installed_packages does not match ProblemRecord")
    metadata = config.get("metadata", {})
    if not isinstance(metadata, dict):
        raise PreparedTaskError("metadata must be a TOML table")
    if (
        "installed_packages" in metadata
        and metadata["installed_packages"] != spec.installed_packages
    ):
        raise PreparedTaskError(
            "task.toml installed_packages declaration conflicts with spec"
        )
    for name in (
        "upstream_url",
        "upstream_revision",
        "dataset_revision",
        "image_reference",
        "image_digest",
        "reference_url",
        "reference_revision",
        "preparation_recipe",
    ):
        if name in metadata and metadata[name] != getattr(spec, name):
            raise PreparedTaskError(f"task.toml {name} provenance conflicts with spec")
    if config.get("source"):
        validate_public_url(config["source"])
    artifacts = config.get("artifacts", [])
    if not isinstance(artifacts, list):
        raise PreparedTaskError("artifacts must be a list")
    sources = []
    for artifact in artifacts:
        if isinstance(artifact, str):
            source = artifact
        elif isinstance(artifact, dict) and isinstance(artifact.get("source"), str):
            source = artifact["source"]
            if artifact.get("service", "main") != "main":
                raise PreparedTaskError(
                    "sidecar artifact collection requires explicit bridge support"
                )
            if artifact.get("destination") is not None:
                _submission_path(artifact["destination"], destination=True)
            if artifact.get("exclude"):
                raise PreparedTaskError(
                    "artifact exclusions require explicit bridge support"
                )
        else:
            raise PreparedTaskError("malformed submission artifact declaration")
        _submission_path(source)
        sources.append(source)
    if set(sources) != set(spec.submission_paths) or len(sources) != len(
        spec.submission_paths
    ):
        raise PreparedTaskError(
            "task.toml artifacts must exactly match submission_paths"
        )
    if verifier.get("collect"):
        raise PreparedTaskError(
            "verifier collect hooks require explicit bridge support"
        )
    for name in ("environment/Dockerfile", "tests/Dockerfile"):
        if name not in paths:
            continue
        recipe = _read_text(paths[name])
        _public_text(recipe, name)
        images = re.findall(r"(?im)^\s*FROM\s+(?:--platform=\S+\s+)?(\S+)", recipe)
        if not images:
            raise PreparedTaskError(
                "Dockerfile must declare a pinned public FROM image"
            )
        for image in images:
            _image(image)
        if name == "environment/Dockerfile":
            declared = config["environment"].get("docker_image", images[0])
            if spec.image_reference and declared != spec.image_reference:
                raise PreparedTaskError(
                    "image_reference conflicts with task environment"
                )
            if "@" in declared and spec.image_digest not in (
                None,
                declared.split("@", 1)[1],
            ):
                raise PreparedTaskError("image_digest conflicts with task environment")
    file_hashes = {}
    executable = {}
    for name, path in sorted(paths.items()):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        file_hashes[name] = digest.hexdigest()
        executable[name] = bool(path.stat().st_mode & 0o111)
    payload = {
        "protocol": "prepared-task-v1",
        "files": file_hashes,
        "executable": executable,
        "declarations": spec.public_metadata(),
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return PreparedTaskValidation(fingerprint, instruction, file_hashes, resources)


def validate_prepared_task(
    spec: PreparedTaskSpec, problem: ProblemRecord | None = None
) -> PreparedTaskValidation:
    """Read-only validation; filesystem/encoding failures are invalid task evidence."""
    try:
        return _validate_prepared_task(spec, problem)
    except (OSError, UnicodeError) as exc:
        raise PreparedTaskError(
            "prepared task files are missing, unreadable or malformed"
        ) from exc


class PreparedTaskRegistry:
    """Explicit registrations only; no discovery/download/private default bank."""

    def __init__(self, *, allow_synthetic: bool = True):
        self.allow_synthetic = allow_synthetic
        self._tasks: dict[str, tuple[PreparedTaskSpec, str]] = {}

    def register(
        self, spec: PreparedTaskSpec, problem: ProblemRecord | None = None
    ) -> PreparedTaskValidation:
        if spec.family not in PUBLIC_FAMILIES and not (
            self.allow_synthetic and spec.family == "synthetic"
        ):
            raise PreparedTaskError("unsupported prepared-task family")
        validated = spec.validate(problem)
        if spec.qualified_id in self._tasks:
            raise PreparedTaskError(
                "prepared task already registered; use a fresh registry for a new revision"
            )
        self._tasks[spec.qualified_id] = (copy.deepcopy(spec), validated.fingerprint)
        return validated

    def get(self, family: str, task_id: str) -> PreparedTaskSpec:
        qualified = f"{family}/{family_task_id(family, task_id)}"
        spec, fingerprint = self._tasks[qualified]
        if spec.fingerprint() != fingerprint:
            raise PreparedTaskError(
                "registered prepared task changed; explicit re-registration required"
            )
        return copy.deepcopy(spec)

    def list(self, family: str | None = None) -> list[str]:
        return sorted(
            key
            for key in self._tasks
            if family is None or key.split("/", 1)[0] == family
        )


PREPARED_TASKS = PreparedTaskRegistry()


def register_prepared_task(
    spec: PreparedTaskSpec, problem: ProblemRecord | None = None
) -> PreparedTaskValidation:
    return PREPARED_TASKS.register(spec, problem)


def get_prepared_task(family: str, task_id: str) -> PreparedTaskSpec:
    return PREPARED_TASKS.get(family, task_id)
