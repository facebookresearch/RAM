# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

FROM docker.io/library/python:3.12.8-slim-bookworm
RUN mkdir -p /app && chown 1000:1000 /app
COPY inputs.json /app/inputs.json
WORKDIR /app
USER 1000:1000
