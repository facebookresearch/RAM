# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

FROM docker.io/library/python:3.12.8-slim-bookworm
ENV TASTYBENCH_SYNTHETIC_VERIFIER=1
RUN mkdir -p /tests /logs/verifier /work \
    && chmod 700 /tests /logs /logs/verifier \
    && chmod 755 /work
COPY test.sh verify.py /tests/
RUN chmod 700 /tests/test.sh /tests/verify.py
WORKDIR /work
USER root
