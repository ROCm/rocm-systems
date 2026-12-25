# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Backend identities shared by ML profiling and analysis."""

from typing import Dict, Tuple

# The display label of each framework that --trace-ml-api traces.
ML_API_BACKEND_LABELS: Dict[str, str] = {
    "torch": "PyTorch",
    "triton": "Triton",
    "jax": "JAX",
}
KNOWN_ML_API_BACKENDS: Tuple[str, ...] = tuple(ML_API_BACKEND_LABELS)
USER_REGION_BACKEND: str = "user"

# Backends accepted by --list-operators and --operator.
OPERATOR_BACKENDS: Tuple[str, ...] = (*KNOWN_ML_API_BACKENDS, USER_REGION_BACKEND)
