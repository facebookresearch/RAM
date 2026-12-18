# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""A deterministic authored artifact, not a model call or benchmark result."""

import json
import sys

request = json.load(sys.stdin)
print(json.dumps([2 * x + 1 for x in request["inputs"]]))
