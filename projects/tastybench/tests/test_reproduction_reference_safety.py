# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
import runpy
from pathlib import Path

import pytest

from tastybench.reproduction import main, reference_hash


@pytest.mark.parametrize("tolerance", [1.0, 1e9, 1e-8])
def test_resealed_vacuous_reference_tolerance_cannot_pass(tmp_path, tolerance):
    fixture = runpy.run_path(
        str(Path(__file__).parents[1] / "examples/reproduction_fixture.py")
    )
    paths = fixture["write_fixture"](tmp_path / "fixture")
    reference_path = paths["reference"]
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    reference["absolute_tolerance"] = tolerance
    reference["expected"]["t2"]["per_task"][0]["max_of_n"] += 0.4
    reference["reference_hash"] = reference_hash(reference)
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    result = main(
        [
            "--dataset",
            str(paths["dataset"]),
            "--predictions",
            str(paths["predictions"]),
            "--reference",
            str(reference_path),
            "--output",
            str(tmp_path / "report.json"),
        ]
    )
    assert result == 2
    assert not (tmp_path / "report.json").exists()
