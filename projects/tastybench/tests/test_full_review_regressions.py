# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import json

import pytest
from test_execution_runner import full_fixture, good_loop

from tastybench.execution.runner import _hash, run_fleet


@pytest.mark.parametrize(
    "field,value",
    [
        ("judge_policy_hash", "stale"),
        ("execution_protocol", "stale"),
        ("execution_settings_hash", "stale"),
        ("defaults_hash", "stale"),
    ],
)
def test_cached_policy_rejected_even_with_recomputed_payload_hash(
    full_fixture, tmp_path, field, value
):
    data, spec, settings = full_fixture

    async def runner(inputs, **kwargs):
        return good_loop(inputs), {"reward": 0}

    out = tmp_path / "out"
    asyncio.run(
        run_fleet(
            data, [spec], settings, output_dir=out, execute=True, trial_runner=runner
        )
    )
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    identity = manifest["jobs"][0]["identity"]
    path = out / (_hash(identity)[:24] + ".json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["outcome"][field] = value
    payload["result_hash"] = _hash(
        {k: v for k, v in payload.items() if k != "result_hash"}
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="metadata"):
        asyncio.run(
            run_fleet(
                data,
                [spec],
                settings,
                output_dir=out,
                execute=True,
                resume=True,
                trial_runner=runner,
            )
        )


def test_cached_outcome_checksum_rejects_plain_edit(full_fixture, tmp_path):
    data, spec, settings = full_fixture

    async def runner(inputs, **kwargs):
        return good_loop(inputs), {"reward": 0}

    out = tmp_path / "out"
    asyncio.run(
        run_fleet(
            data, [spec], settings, output_dir=out, execute=True, trial_runner=runner
        )
    )
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    path = out / (_hash(manifest["jobs"][0]["identity"])[:24] + ".json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["outcome"]["normalized_reward"] = 1.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        asyncio.run(
            run_fleet(
                data,
                [spec],
                settings,
                output_dir=out,
                execute=True,
                resume=True,
                trial_runner=runner,
            )
        )


def test_cached_grade_metadata_not_just_claimed_fingerprint(full_fixture, tmp_path):
    data, spec, settings = full_fixture

    async def runner(inputs, **kwargs):
        return good_loop(inputs), {"reward": 0}

    out = tmp_path / "out"
    asyncio.run(
        run_fleet(
            data, [spec], settings, output_dir=out, execute=True, trial_runner=runner
        )
    )
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    path = out / (_hash(manifest["jobs"][0]["identity"])[:24] + ".json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["grade"]["task_fingerprint"] = "stale"
    payload["result_hash"] = _hash(
        {k: v for k, v in payload.items() if k != "result_hash"}
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="grading"):
        asyncio.run(
            run_fleet(
                data,
                [spec],
                settings,
                output_dir=out,
                execute=True,
                resume=True,
                trial_runner=runner,
            )
        )
