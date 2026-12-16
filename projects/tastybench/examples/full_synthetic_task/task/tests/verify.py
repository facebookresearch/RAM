# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tiny authored verifier. Run only inside the separate synthetic verifier image."""

from __future__ import annotations

import ctypes
import json
import math
import os
import resource
import signal
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

INPUTS = [-3, 0, 4, 8]
EXPECTED = [-5, 1, 9, 17]
MAX_SUBMISSION_BYTES = 16384
MAX_OUTPUT_BYTES = 65536


def mean_absolute_error(output: bytes) -> float:
    predictions = json.loads(output)
    if not isinstance(predictions, list) or len(predictions) != len(EXPECTED):
        raise ValueError("submission must return one prediction per input")
    if any(type(x) not in (float, int) for x in predictions):
        raise ValueError("predictions must be real numbers, not strings/bools")
    try:
        values = [float(x) for x in predictions]
    except OverflowError as exc:
        raise ValueError("nonfinite predictions") from exc
    if not all(math.isfinite(x) for x in values):
        raise ValueError("nonfinite predictions")
    score = sum(abs(x - y) for x, y in zip(values, EXPECTED)) / len(EXPECTED)
    if not math.isfinite(score):
        raise ValueError("undefined metric")
    return score


def _drop_privileges() -> None:
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    # Prevent gaining privileges through setuid binaries in the image.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # Linux PR_SET_NO_NEW_PRIVS
        raise RuntimeError("cannot set no_new_privs")
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024**2, 128 * 1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _drop_and_enter(scratch: Path) -> None:
    _drop_privileges()
    os.chdir(scratch)


def _require_verifier_container() -> None:
    if os.geteuid() != 0 or os.environ.get("TASTYBENCH_SYNTHETIC_VERIFIER") != "1":
        raise RuntimeError("synthetic verifier must run as root in its separate image")
    for path in (Path("/tests"), Path("/logs"), Path("/logs/verifier")):
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o077:
            raise RuntimeError("verifier code and reward directories must be root-only")


def execute_submission(source: Path) -> bytes:
    _require_verifier_container()
    info = source.lstat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_SUBMISSION_BYTES:
        raise ValueError("submission must be a nonempty bounded regular file")
    # Copy only the declared artifact, never an agent tree, into fresh scratch space.
    with tempfile.TemporaryDirectory(dir="/work", prefix="submission-") as directory:
        scratch = Path(directory)
        program = scratch / "submission.py"
        program.write_bytes(source.read_bytes())
        program.chmod(0o444)
        os.chown(scratch, 65534, 65534)
        try:
            with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
                with subprocess.Popen(
                    [sys.executable, "-I", "-B", str(program)],
                    stdin=subprocess.PIPE,
                    stdout=stdout,
                    stderr=stderr,
                    # CPython enters cwd before preexec_fn; keep the launcher
                    # in root-owned /work and enter private scratch after UID drop.
                    cwd="/work",
                    env={"PATH": "/usr/local/bin:/usr/bin:/bin"},
                    preexec_fn=lambda: _drop_and_enter(scratch),
                    start_new_session=True,
                ) as process:
                    try:
                        process.communicate(
                            json.dumps({"inputs": INPUTS}).encode(), timeout=5
                        )
                    finally:
                        # Kill the entire submission group, including descendants even
                        # if the direct child returned. The container is also ephemeral.
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    if process.returncode != 0:
                        raise ValueError("submission execution failed")
                stdout.seek(0)
                output = stdout.read(MAX_OUTPUT_BYTES + 1)
                if len(output) > MAX_OUTPUT_BYTES:
                    raise ValueError("submission output too large")
                return output
        finally:
            # Restore ownership before cleanup without granting DAC_OVERRIDE.
            # /work is root-owned, so the submission cannot replace this directory.
            os.chown(scratch, 0, 0, follow_symlinks=False)


def main() -> None:
    _require_verifier_container()
    reward = Path("/logs/verifier/reward.json")
    # No stale/fabricated success on missing, failed, or malformed submissions.
    reward.unlink(missing_ok=True)
    try:
        metric = mean_absolute_error(
            execute_submission(Path("/artifacts/submission.py"))
        )
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        # Fixed error kind/errno only; never echo submitted code or captured output.
        kind = type(exc).__name__
        if isinstance(exc, OSError):
            kind += f" errno={exc.errno}"
        print(
            f"synthetic verifier failed ({kind}); no reward produced", file=sys.stderr
        )
        raise SystemExit(1)
    temporary = reward.with_suffix(".tmp")
    temporary.write_text(json.dumps({"reward": metric}, allow_nan=False) + "\n")
    os.replace(temporary, reward)


if __name__ == "__main__":
    main()
