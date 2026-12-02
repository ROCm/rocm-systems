# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Build from the repository root. This image replays saved inputs without a GPU.
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
RUN python -m pip install --no-cache-dir pytest==8.4.2 ruamel.yaml==0.18.16
WORKDIR /review/sdk
COPY projects/rocprofiler-sdk/source/share/rocprofiler-sdk/config.yaml source/share/rocprofiler-sdk/config.yaml
COPY projects/rocprofiler-sdk/tests/gfx1100-cycle-metrics tests/gfx1100-cycle-metrics
ENTRYPOINT ["python", "-m", "pytest", "-q", "tests/gfx1100-cycle-metrics/validate.py"]
