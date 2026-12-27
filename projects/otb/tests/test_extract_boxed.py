# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.overthink_eval import _extract_boxed as extract_overthink
from evals.underthink_eval import _extract_boxed as extract_underthink

CASES = [
    ("The answer is \\boxed{\\frac{1}{2}}.", "\\frac{1}{2}"),
    ("\\boxed{\\text{Paris}}", "\\text{Paris}"),
    ("\\boxed{\\{1, 2\\}}", "\\{1, 2\\}"),
    ("\\boxed{$\\dfrac{183}{458}$}", "$\\dfrac{183}{458}$"),
    ("\\boxed{42}", "42"),
]


@pytest.mark.parametrize("text,expected", CASES)
def test_nested_braces_overthink(text, expected):
    assert extract_overthink(text) == expected


@pytest.mark.parametrize("text,expected", CASES)
def test_nested_braces_underthink(text, expected):
    assert extract_underthink(text) == expected
    assert extract_underthink(text, find_last_box=True) == expected


def test_first_vs_last_box():
    text = "\\boxed{\\frac{1}{2}} then \\boxed{\\frac{3}{4}}"
    assert extract_overthink(text) == "\\frac{1}{2}"
    assert extract_underthink(text) == "\\frac{1}{2}"
    assert extract_underthink(text, find_last_box=True) == "\\frac{3}{4}"


def test_no_box_returns_input():
    assert extract_overthink("no box here") == "no box here"
    assert extract_underthink("no box here") == "no box here"
    assert extract_underthink("no box here", find_last_box=True) == "no box here"


def test_unclosed_box_returns_rest():
    assert extract_overthink("\\boxed{42") == "42"
    assert extract_underthink("\\boxed{\\frac{1}{2}") == "\\frac{1}{2}"
