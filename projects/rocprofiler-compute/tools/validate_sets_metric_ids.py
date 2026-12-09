#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Pre-commit hook: verify gfx*_sets.yaml files.

Checks:
  1. Every metric ID maps to the correct metric name in the metric views.
  2. Each set's counters fit within a single profiling pass (per-block limits
     from perfmon_config in mi_gpu_spec.yaml).
  3. Each metric library set has the title of its set here and the metrics its
     metric IDs select, so the two copies of the sets agree until --set reads
     the library's.

Metric ID format X.Y.Z:
  X = panel_config_id // 100
  Y = metric_table_id % 100  (metric_table_id = X*100 + Y)
  Z = 0-indexed position of the metric within that table's ordered metric dict
"""

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SETS_DIR = PROJECT_ROOT / "src" / "rocprof_compute_soc" / "profile_configs" / "sets"
GPU_SPEC_PATH = PROJECT_ROOT / "src" / "utils" / "mi_gpu_spec.yaml"

# Make src/ importable so we can reuse the canonical counter definitions.
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from rocprof_compute_soc.metric_library import loader
from rocprof_compute_soc.metric_library.loader import Collectables
from rocprof_compute_soc.metric_views.analysis_views import arch_panel_configs
from rocprof_compute_soc.metric_views.loader import (
    METRIC_TABLE,
    iter_view_metrics,
    load_views,
)
from utils.utils_counter_defs import (
    counter_to_block,
    extract_counters_and_variables,
    metric_expressions,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def resolve_metric_id(metric_id: str) -> tuple[int | None, int | None]:
    """Parse 'X.Y.Z' into (metric_table_id, metric_index)."""
    tokens = metric_id.split(".")
    if len(tokens) < 3:
        return None, None
    try:
        x, y, z = int(tokens[0]), int(tokens[1]), int(tokens[2])
    except ValueError:
        return None, None
    return x * 100 + y, z


def load_view_tables(arch: str) -> Dict[int, Dict[str, Any]]:
    """Return {metric_table_id: metric_table} of the metric tables of *arch*'s
    views that show metrics.

    Metric names keep the views' order, so list(result[table_id]["metric"]) gives
    the names for index-based lookups.
    """
    return {
        source[METRIC_TABLE]["id"]: source[METRIC_TABLE]
        for panel_config in arch_panel_configs(arch).values()
        for source in panel_config["data source"]
        if source.get(METRIC_TABLE, {}).get("metric")
    }


def library_set_errors(arch: str, sets: List[Dict[str, Any]]) -> List[str]:
    """Report each metric library set of arch that lacks the title of its set in
    sets, or the metrics its metric IDs select (check 3)."""
    view_metrics = dict(iter_view_metrics(load_views(arch)))
    numeric_sets = {
        entry["set_option"]: {
            "title": entry["title"],
            "metrics": [
                metric_id
                for item in entry["metric"]
                for position in item
                if str(position) in view_metrics
                for metric_id in [view_metrics[str(position)]["metric"]]
            ],
        }
        for entry in sets
    }
    library = loader.MetricLibrary.load(loader.default_metric_library_dir(), arch)
    return [
        f"[{arch}] metric library set '{set_option}' is not the set here"
        for set_option in sorted(set(numeric_sets) | set(library.sets))
        if numeric_sets.get(set_option) != library.sets.get(set_option)
    ]


def load_perfmon_configs() -> dict[str, dict[str, int]]:
    """Return {gpu_arch: {block: max_counters}} from mi_gpu_spec.yaml."""
    data = yaml.safe_load(GPU_SPEC_PATH.read_text())
    result: dict[str, dict[str, int]] = {}
    for series in data.get("mi_gpu_spec", []):
        for arch_entry in series.get("gpu_archs", []):
            arch = arch_entry.get("gpu_arch")
            perfmon = arch_entry.get("perfmon_config", {})
            if arch and perfmon:
                # Filter out non-block entries like TCC_channels
                result[arch] = {
                    k: v
                    for k, v in perfmon.items()
                    if isinstance(v, int) and "_" not in k
                }
    return result


def load_gpu_series_mapping() -> dict[str, str]:
    """Return {gpu_arch: gpu_series} mapping from mi_gpu_spec.yaml."""
    data = yaml.safe_load(GPU_SPEC_PATH.read_text())
    result: dict[str, str] = {}
    for series in data.get("mi_gpu_spec", []):
        gpu_series = series.get("gpu_series")
        if not gpu_series:
            continue
        for arch_entry in series.get("gpu_archs", []):
            arch = arch_entry.get("gpu_arch")
            if arch:
                # Store uppercase to match mi_gpu_specs.get_gpu_series() behavior
                result[arch] = gpu_series.upper()
    return result


# ---------------------------------------------------------------------------
# Validation (single pass over all sets files)
# ---------------------------------------------------------------------------


def validate() -> list[str]:
    """Run all checks, return error messages."""
    errors: list[str] = []
    perfmon_configs = load_perfmon_configs()
    gpu_series_map = load_gpu_series_mapping()
    shared_arch_expansions = {
        "gfx115x": ["gfx1150", "gfx1151", "gfx1152", "gfx1153"],
        "gfx120x": ["gfx1200", "gfx1201"],
    }

    for sets_path in sorted(SETS_DIR.glob("gfx*_sets.yaml")):
        arch = sets_path.stem.replace("_sets", "")
        sets_data = yaml.safe_load(sets_path.read_text())
        analysis = load_view_tables(arch)
        target_arches = shared_arch_expansions.get(arch, [arch])
        errors.extend(library_set_errors(arch, sets_data.get("sets", [])))

        for s in sets_data.get("sets", []):
            set_option = s.get("set_option", "<unknown>")
            expressions: list[str] = []

            for entry in s.get("metric", []):
                for metric_id_raw, expected_name in entry.items():
                    metric_id = str(metric_id_raw)
                    expected_name = str(expected_name)
                    table_id, idx = resolve_metric_id(metric_id)

                    # --- Check 1: metric ID maps to correct name ---
                    if table_id is None or idx is None:
                        errors.append(
                            f"[{arch}] set '{set_option}': metric ID "
                            f"'{metric_id}' is not fully qualified (need X.Y.Z)"
                        )
                        continue

                    if table_id not in analysis:
                        errors.append(
                            f"[{arch}] set '{set_option}': metric_table "
                            f"{table_id} not found in the metric views "
                            f"(metric ID {metric_id})"
                        )
                        continue

                    table = analysis[table_id]
                    metric_names = list(table["metric"])
                    if idx >= len(metric_names):
                        errors.append(
                            f"[{arch}] set '{set_option}': index {idx} out of "
                            f"range for table {table_id} which has "
                            f"{len(metric_names)} metrics (metric ID {metric_id}). "
                            f"Metrics: {metric_names}"
                        )
                        continue

                    actual = metric_names[idx]
                    # Allow the sets file to use a qualified name that
                    # includes context from the panel/table title
                    # (e.g. "vL1D Cache Utilization" matches "Utilization"
                    # when the table is under the vL1D Cache panel).
                    if actual != expected_name and not expected_name.endswith(
                        " " + actual
                    ):
                        errors.append(
                            f"[{arch}] set '{set_option}': metric ID "
                            f"{metric_id} is labeled '{expected_name}' but "
                            f"the metric views (table {table_id}) have "
                            f"'{actual}' at index {idx}. "
                            f"Full table: {metric_names}"
                        )

                    # Expressions for the single-pass check
                    expressions.extend(
                        metric_expressions(table, table["metric"][actual])
                    )

            if not expressions:
                continue

            for target_arch in target_arches:
                gpu_series = gpu_series_map.get(target_arch)
                if not gpu_series:
                    errors.append(
                        f"[{target_arch}] arch missing from mi_gpu_spec.yaml; "
                        f"add it under mi_gpu_spec.<series>.gpu_archs"
                    )
                    continue

                limits = perfmon_configs.get(target_arch)
                if limits is None:
                    continue

                counters, _ = extract_counters_and_variables(
                    "\n".join(expressions), Collectables.of_arch(target_arch)
                )
                # *_ACCUM is the per-bucket alias for SQ_ACCUM_PREV_HIRES, which is
                # injected automatically by the profiler for level counters
                counters = {c for c in counters if not c.endswith("_ACCUM")}
                block_counters: dict[str, set[str]] = defaultdict(set)
                for c in counters:
                    block_counters[counter_to_block(c)].add(c)

                for block, block_ctrs in sorted(block_counters.items()):
                    if block not in limits:
                        continue
                    if len(block_ctrs) > limits[block]:
                        errors.append(
                            f"[{target_arch}] set '{set_option}': block {block} needs "
                            f"{len(block_ctrs)} counters but limit is "
                            f"{limits[block]}. "
                            f"Counters: {sorted(block_ctrs)}"
                        )

    return errors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    errors = validate()
    if errors:
        print("Sets metric ID validation failed:\n")
        for e in errors:
            print(f"  ERROR: {e}")
        print(f"\n{len(errors)} error(s) found.")
        return 1
    print("Sets metric ID validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
