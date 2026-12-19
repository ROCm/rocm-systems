# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Integration tests for --list-metrics."""

import re
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
from common import ROOT

from rocprof_compute_soc.metric_views.analysis_views import arch_panel_configs
from rocprof_compute_soc.metric_views.loader import (
    MetricIdMap,
    get_arch_panel_id_to_alias,
)
from utils.mi_gpu_spec import mi_gpu_specs

# Profiled with filter_blocks cu_ins and cu_pipe (blocks 10 and 11) on gfx90a
FILTERED_WORKLOAD = Path(ROOT) / "tests" / "workloads" / "ipblocks_SQ" / "MI200"


def first_column_ids(output: str) -> List[str]:
    """Return the block ids in the first column of the block table of output."""
    return re.findall(r"^\| ([0-9.]+) +\|", output, flags=re.MULTILINE)


def metric_rows(output: str) -> List[Tuple[str, str]]:
    """Return the (metric library id, metric view id) of each metric in output."""
    return re.findall(
        r"^\| ([a-z][a-z0-9_.]*) +\| ([0-9.]+) +\|",
        output,
        flags=re.MULTILINE,
    )


def arch_panels_from_views(arch: str) -> Dict[str, str]:
    """Return {panel_id_str: title} of arch's views."""
    return {
        str(panel_id // 100): panel["title"]
        for panel_id, panel in arch_panel_configs(arch).items()
    }


# =============================================================================
# TESTS FOR MODELESS COMMAND LINE OPTIONS
# =============================================================================


def list_metrics_supported_archs() -> List[str]:
    """Return the GPU archs in mi_gpu_spec.yaml."""
    return list(mi_gpu_specs.get_gpu_series_dict().keys())


@pytest.mark.parametrize("arch", list_metrics_supported_archs())
def test_list_metrics(binary_handler_analyze_rocprof_compute, capsys, arch):
    """The block table lists the blocks of arch's views with their aliases and
    titles."""
    args = ["--list-metrics", "--debug-list-metrics-gfx-id", arch]
    if arch in mi_gpu_specs.get_experimental_archs():
        args.append("--experimental")
    assert binary_handler_analyze_rocprof_compute(args) == 0

    output = capsys.readouterr().out
    assert f"Platform: {arch}" in output
    block_entries = {
        block_id: (alias, name)
        for block_id, alias, name in re.findall(
            r"^\| ([0-9]+) +\| (\S*) +\| (.+?) +\|$", output, flags=re.MULTILINE
        )
    }
    expected_panels = arch_panels_from_views(arch)
    assert list(block_entries) == list(expected_panels)

    expected_aliases = get_arch_panel_id_to_alias(arch)
    for panel_id, expected_name in expected_panels.items():
        assert block_entries[panel_id] == (expected_aliases[panel_id], expected_name)


def test_list_metrics_selected_blocks(binary_handler_analyze_rocprof_compute, capsys):
    """Aliases select blocks, each table gets a heading, and per-channel
    tables, which list no metrics, are left out."""
    return_code = binary_handler_analyze_rocprof_compute([
        "--list-metrics",
        "sol",
        "l2_per_channel",
        "--debug-list-metrics-gfx-id",
        "gfx950",
    ])
    assert return_code == 0

    output = capsys.readouterr().out
    assert "\n2. System Speed-of-Light (alias: sol)\n2.1 GPU Speed-of-Light\n" in output
    (sol_view_id,) = [
        view_id
        for view_id in MetricIdMap.for_arch("gfx950").view_ids("compute.valu_flops")
        if view_id.startswith("2.")
    ]
    assert re.search(
        rf"\| compute\.valu_flops +\| {re.escape(sol_view_id)} +\| VALU FLOPs +\| "
        r"GFLOP/s +\| The total floating",
        output,
    )
    assert "\n18.1 Aggregate Stats (All channels)\n" in output
    assert "\n18.2 " not in output
    assert {view_id.split(".")[0] for _, view_id in metric_rows(output)} == {
        "2",
        "18",
    }


def test_list_metrics_selects_a_metric_id_in_every_table(
    binary_handler_analyze_rocprof_compute, capsys
):
    """A metric id lists each metric that shows it on gfx950."""
    return_code = binary_handler_analyze_rocprof_compute([
        "--list-metrics",
        "compute.salu_util",
        "--debug-list-metrics-gfx-id",
        "gfx950",
    ])
    assert return_code == 0

    view_ids = MetricIdMap.for_arch("gfx950").view_ids("compute.salu_util")
    assert len(view_ids) > 1
    assert metric_rows(capsys.readouterr().out) == [
        ("compute.salu_util", view_id) for view_id in view_ids
    ]


def test_list_metrics_lists_a_per_channel_metric_id_as_its_block(
    binary_handler_analyze_rocprof_compute, capsys
):
    """A metric id shown only in a per-channel table lists that table, whose channels
    exist only with a workload."""
    return_code = binary_handler_analyze_rocprof_compute([
        "--list-metrics",
        "l2.chan_atomic",
        "--debug-list-metrics-gfx-id",
        "gfx950",
    ])
    assert return_code == 0

    assert "18. L2 Cache (per Channel)" in capsys.readouterr().out


def test_list_metrics_defaults_to_current_gpu(
    binary_handler_analyze_rocprof_compute, capsys
):
    return_code = binary_handler_analyze_rocprof_compute(["--list-metrics"])
    assert return_code == 0

    output = capsys.readouterr().out
    assert "Platform: gfx" in output
    assert re.search(r"\| Block_ID +\| Alias +\| Block +\|", output)


def test_list_metrics_from_workload(binary_handler_analyze_rocprof_compute, capsys):
    """analyze -p lists the workload's arch and only the blocks it profiled."""
    return_code = binary_handler_analyze_rocprof_compute([
        "analyze",
        "-p",
        str(FILTERED_WORKLOAD),
        "--list-metrics",
    ])
    assert return_code == 0

    output = capsys.readouterr().out
    assert "Platform: gfx90a (MI200)" in output
    assert first_column_ids(output) == ["0", "1", "10", "11"]
