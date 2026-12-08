# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Integration tests for --list-metrics."""

import re
from pathlib import Path

import pytest
import yaml
from common import ROOT, SRC

import utils.utils_common as utils_common
from utils.mi_gpu_spec import mi_gpu_specs

ANALYSIS_CONFIGS = Path(SRC) / "rocprof_compute_soc" / "analysis_configs"
# Profiled with filter_blocks cu_ins and cu_pipe (blocks 10 and 11) on gfx90a
FILTERED_WORKLOAD = Path(ROOT) / "tests" / "workloads" / "ipblocks_SQ" / "MI200"


def first_column_ids(output: str) -> list[str]:
    """Return the ids in the first column of the table rows of output."""
    return re.findall(r"^\| ([0-9.]+) +\|", output, flags=re.MULTILINE)


# =============================================================================
# TESTS FOR MODELESS COMMAND LINE OPTIONS
# =============================================================================


def list_metrics_supported_archs() -> list[str]:
    """Return sorted arch names from analysis_configs/gfx* directories."""
    return list(mi_gpu_specs.get_gpu_series_dict().keys())


def arch_panels_from_disk(arch: str) -> dict[str, str]:
    """Return {panel_id_str: title} from per-arch yaml Panel Configs."""
    panels: dict[str, str] = {}
    for yaml_path in sorted((ANALYSIS_CONFIGS / arch).glob("*.yaml")):
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not data or "Panel Config" not in data:
            continue
        panel_config = data["Panel Config"]
        panels[str(panel_config["id"] // 100)] = panel_config["title"]
    return panels


def all_template_aliases_by_panel_id() -> dict[str, set[str]]:
    """Return {panel_id_str: {alias, ...}} from all *_config_template.yaml."""
    aliases: dict[str, set[str]] = {}
    for tpl in sorted(ANALYSIS_CONFIGS.glob("*_config_template.yaml")):
        data = yaml.safe_load(tpl.read_text(encoding="utf-8")) or {}
        for panel in data.get("panels") or []:
            alias = panel.get("panel_alias")
            if alias:
                pid = str(panel.get("panel_id"))
                aliases.setdefault(pid, set()).add(alias)
    return aliases


@pytest.mark.parametrize("arch", list_metrics_supported_archs())
def test_list_metrics(binary_handler_analyze_rocprof_compute, capsys, arch):
    """The block table lists the on-disk panels of arch with their titles, and
    each alias is declared in a config template."""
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
    expected_panels = arch_panels_from_disk(
        utils_common.canonical_config_arch(arch) or arch
    )
    assert list(block_entries) == list(expected_panels)

    valid_aliases = all_template_aliases_by_panel_id()
    for panel_id, expected_name in expected_panels.items():
        actual_alias, actual_name = block_entries[panel_id]
        assert actual_name == expected_name, f"{arch} block {panel_id}"
        if actual_alias:
            assert actual_alias in valid_aliases.get(panel_id, set()), (
                f"{arch} block {panel_id}: alias {actual_alias!r} is in no template"
            )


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
    assert (
        "\n2. System Speed-of-Light (alias: sol)\n2.1 System Speed-of-Light\n" in output
    )
    assert re.search(
        r"\| 2\.1\.0 +\| VALU FLOPs +\| GFLOP/s +\| The total floating", output
    )
    assert "\n18.1 Aggregate Stats (All channels)\n" in output
    assert "\n18.2 " not in output
    assert {metric_id.split(".")[0] for metric_id in first_column_ids(output)} == {
        "2",
        "18",
    }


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
