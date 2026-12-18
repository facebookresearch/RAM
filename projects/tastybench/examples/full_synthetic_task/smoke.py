# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Operator-invoked Docker/Podman smoke: authored artifacts, no model calls.

Not run by the unit tests. This command builds two images (possibly pulling the
version-tagged public Python base) and creates two separate local containers.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import uuid
from dataclasses import replace
from pathlib import Path

from tastybench.execution.grading import grade_prepared_reward
from tastybench.execution.tasks import PreparedTaskSpec

ROOT = Path(__file__).resolve().parent


def container_command(engine: str, *args: str, check: bool = True) -> None:
    subprocess.run([engine, *args], check=check)


def run(output_dir: Path, *, engine: str = "docker") -> None:
    if engine not in {"docker", "podman"}:
        raise ValueError("engine must be docker or podman")
    if ".." in output_dir.parts or any(c in str(output_dir) for c in ",\x00"):
        raise ValueError(
            "output path must not contain parent escapes or mount delimiters"
        )
    output_dir = output_dir.absolute()
    if output_dir.exists():
        raise FileExistsError("choose a new output directory")
    for path in (output_dir, *output_dir.parents):
        if path.is_symlink():
            raise ValueError("output path must not traverse symlinks")
    spec = replace(
        PreparedTaskSpec(
            **json.loads((ROOT / "prepared_task.json").read_text(encoding="utf-8"))
        ),
        task_dir=ROOT / "task",
    )
    preflight = spec.validate()
    output_dir.mkdir(parents=True)
    identifier = "tastybench-synthetic-" + uuid.uuid4().hex
    agent, verifier = identifier + "-agent", identifier + "-verifier"
    agent_image, verifier_image = agent + ":v1", verifier + ":v1"
    try:
        container_command(
            engine, "build", "-t", agent_image, str(ROOT / "task/environment")
        )
        container_command(
            engine, "build", "-t", verifier_image, str(ROOT / "task/tests")
        )
        container_command(
            engine,
            "create",
            "--name",
            agent,
            "--network",
            "none",
            "--cpus",
            "1",
            "--memory",
            "256m",
            "--pids-limit",
            "32",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--mount",
            f"type=bind,source={ROOT / 'example_submission.py'},target=/tmp/example_submission.py,readonly",
            agent_image,
            "sh",
            "-c",
            "cp /tmp/example_submission.py /app/submission.py",
        )
        container_command(engine, "start", "--attach", agent)
        submission = output_dir / "submission.py"
        container_command(engine, "cp", f"{agent}:/app/submission.py", str(submission))
        container_command(
            engine,
            "create",
            "--name",
            verifier,
            "--network",
            "none",
            "--cpus",
            "1",
            "--memory",
            "256m",
            "--pids-limit",
            "32",
            "--cap-drop",
            "ALL",
            "--cap-add",
            "SETUID",
            "--cap-add",
            "SETGID",
            "--cap-add",
            "CHOWN",
            "--cap-add",
            "KILL",
            "--security-opt",
            "no-new-privileges",
            "--mount",
            f"type=bind,source={submission},target=/artifacts/submission.py,readonly",
            verifier_image,
            "sh",
            "/tests/test.sh",
        )
        container_command(engine, "start", "--attach", verifier)
        reward_path = output_dir / "reward.json"
        container_command(
            engine, "cp", f"{verifier}:/logs/verifier/reward.json", str(reward_path)
        )
        result = grade_prepared_reward(
            spec,
            json.loads(reward_path.read_text(encoding="utf-8")),
            expected_fingerprint=preflight.fingerprint,
        )
        if result.normalized_reward != 0.75:
            raise RuntimeError(
                "synthetic percentile grading must beat three references"
            )
        (output_dir / "grading.json").write_text(
            result.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        print("Synthetic verifier reward:", result.raw_metric_value)
        print("Synthetic normalized reward:", result.normalized_reward)
    finally:
        # Only the uniquely named containers/images belonging to this invocation.
        container_command(engine, "rm", "-f", agent, verifier, check=False)
        container_command(
            engine, "image", "rm", agent_image, verifier_image, check=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--engine", choices=("docker", "podman"), default="docker")
    args = parser.parse_args()
    run(args.output_dir, engine=args.engine)
