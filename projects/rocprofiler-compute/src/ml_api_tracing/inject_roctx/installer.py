# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Workload-time installation of the ML API tracing backends.

Each backend is the module backends/<name>.py with an install() function. A
backend module is imported only when its framework is selected, so the workload
never loads a framework that it does not trace.
"""

import importlib
import sys
from pathlib import Path
from typing import List

from ml_api_tracing.inject_roctx import marker_ranges
from utils.logger import console_log, console_warning

_BACKENDS_PACKAGE = f"{__package__}.backends"


def install_global_wraps(frameworks: List[str]) -> None:
    """Load the ROCTX bindings, then install the backend of each framework.

    The ROCTX bindings load before any framework. A backend that fails to
    install is skipped after a warning.
    """
    if not frameworks or not _load_roctx():
        return
    for name in dict.fromkeys(frameworks):
        try:
            importlib.import_module(f"{_BACKENDS_PACKAGE}.{name}").install()
        except Exception as exc:
            console_warning(
                "inject_roctx",
                f"backend {name!r} install failed; continuing: {exc}",
            )


def _load_roctx() -> bool:
    """Load the ROCTX Python bindings. Return False after a warning if missing."""
    python = f"python{sys.version_info.major}.{sys.version_info.minor}"
    console_log("ml api trace", f"Workload Python Version: {python}")
    if not marker_ranges.ensure_python_tier():
        console_warning(
            "ml api trace",
            f"ROCTX bindings not found in {marker_ranges.roctx_candidate_paths()}; "
            "skipping ML API instrumentation.",
        )
        return False
    range_push = marker_ranges.get_python_tier_io()[0]
    code = getattr(range_push, "__code__", None)
    roctx_path = Path(code.co_filename).parent if code is not None else "<unknown>"
    console_log("ml api trace", f"ROCTX module loaded from: {roctx_path}")
    return True
