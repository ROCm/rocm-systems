# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT
"""Record gfx1100 capture provenance without changing original counter data."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

CAPTURE_FILE = "metric_capture.json"
CONTRACTS = {
    "MeanOccupancyPerActiveCU": ("MeanOccupancyPerActiveWGP", "waves", True),
    "MeanOccupancyPerCU": ("MeanOccupancyPerCU", "waves", True),
    "OccupancyPercent": ("OccupancyPercent", "percent", True),
    "SIMD_UTILIZATION": ("WGPBusyFraction", "fraction", True),
    "MemUnitBusy": ("MaxTABusyPercentInCapture", "percent", False),
    "ALUStalledByLDS": ("MeanWaveLDSIssueWaitPercent", "percent", True),
    "VALUBusy": ("VALUExecCycleDensity", "percent", True),
    "ValuPipeIssueUtil": ("VALUExecCycleDensity", "percent", True),
    "TA_TA_BUSY": ("TA_TA_BUSY", "cycles", False),
    "TA_BUSY_min": ("TA_BUSY_min", "cycles", False),
    "TA_BUSY_max": ("TA_BUSY_max", "cycles", False),
    "TA_BUSY_avr": ("TA_BUSY_avr", "cycles", False),
}


def capture_context(
    architecture: str, mode: str, scope: str, origin: str = "external_declared"
) -> Dict[str, Any]:
    """Validate explicit scope; an unknown backend is not a kernel certificate."""
    if mode not in ("dispatch", "agent", "unknown"):
        raise ValueError(f"Invalid capture mode: {mode}")
    if scope not in ("kernel", "capture"):
        raise ValueError(f"Invalid analysis scope: {scope}")
    if architecture == "gfx1100" and scope == "kernel" and mode != "dispatch":
        raise ValueError("gfx1100 kernel analysis requires dispatch collection")
    return {
        "schema_version": 1,
        "architecture": architecture,
        "capture_mode": mode,
        "analysis_scope": scope,
        "capture_origin": origin,
    }


def profiler_context(
    architecture: str, backend: str, options: Union[Dict[str, object], List[str]]
) -> Dict[str, Any]:
    """Use the configured collection service, not a default function argument."""
    if backend == "rocprofiler-sdk" and isinstance(options, dict):
        enabled = str(options.get("ROCPROF_COUNTER_COLLECTION", "")).lower()
        if enabled in ("1", "true"):
            return capture_context(
                architecture, "dispatch", "kernel", "sdk_counter_collection"
            )
    elif isinstance(options, list) and "-i" in options:
        return capture_context(
            architecture, "dispatch", "kernel", "rocprofv3_pmc_input"
        )
    return capture_context(architecture, "unknown", "capture", "unverified_backend")


def write_context(directory: Path, context: Dict[str, Any]) -> None:
    """Keep different collection contexts out of the same workload directory."""
    directory.mkdir(parents=True, exist_ok=True)
    previous = read_context(directory)
    if previous is not None and previous != context:
        raise ValueError("Cannot mix metric capture contexts in one directory")
    (directory / CAPTURE_FILE).write_text(
        json.dumps(context, indent=2) + "\n", encoding="utf-8"
    )


def read_context(directory: Path) -> Optional[Dict[str, Any]]:
    """Accept legacy files without inventing provenance for them."""
    file = directory / CAPTURE_FILE
    if not file.is_file():
        return None
    data = json.loads(file.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported metric capture schema")
    return capture_context(
        data["architecture"],
        data["capture_mode"],
        data["analysis_scope"],
        data.get("capture_origin", "external_declared"),
    )
