# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""The HTML memory chart page and the values it shows."""

import common
import pandas as pd
import pytest

from membw_analysis.engine import load_membw_spec
from memory_chart.loader import Layouts
from memory_chart.mem_chart_html import (
    MODEL_ID,
    KernelView,
    chart_view,
    kernel_views,
    mem_chart_document,
)
from memory_chart.render import LEGEND_ENTRIES
from rocprof_compute_soc.metric_library.loader import (
    MetricLibrary,
    default_metric_library_dir,
)
from utils.html_report.report_shell import truncate_kernel_name
from utils.parser import KernelTables

MEMORY_CHART_ARCHS = common.memory_chart_archs()
# Longer than the kernel list shows
LONG_KERNEL_NAME = "kernel_b" * 40


def metric_table(values):
    """An evaluated memory chart table holding these metric values."""
    return pd.DataFrame({"Metric_ID": list(values), "Value": list(values.values())})


@pytest.mark.parametrize("arch", MEMORY_CHART_ARCHS)
def test_page_shows_what_the_terminal_chart_shows(arch):
    """Every value, stall and legend entry on the page reads as in the terminal
    chart."""
    values = common.memory_chart_values(arch)
    layout = Layouts.for_arch(arch)
    level = next((b.stall_level for b in layout.blocks() if b.stall_level), None)
    membw = common.membw_result(common.bottleneck("Busy", level)) if level else None
    terminal = common.memory_chart_text(arch, values, membw)

    view = chart_view(arch, values, common.memory_chart_units(arch), membw)

    assert set(view["values"]) == layout.metrics()
    for shown in view["values"].values():
        assert shown["text"] in terminal
    stalls = [stall for rows in view["stalls"].values() for stall in rows]
    assert len(stalls) == (1 if level else 0)
    for stall in stalls:
        assert f"[!] {stall['label']} {stall['text']}" in terminal
    legend = terminal.splitlines()[-1]
    shown = [key for _, label, key in LEGEND_ENTRIES if label in legend]
    assert view["legend"] == shown


def test_page_shows_guidance_or_the_status_line_as_the_terminal_does():
    """Active stalls with guidance show it; otherwise the page shows the status."""
    values = common.memory_chart_values("gfx950")
    units = common.memory_chart_units("gfx950")
    guided = common.membw_result(
        common.bottleneck("Busy", "GL2"), guidance_blocks=("[GL2] Busy\n  Impact: x",)
    )
    idle = common.membw_result(common.bottleneck("Busy", "GL2", state="inactive"))

    with_guidance = chart_view("gfx950", values, units, guided)
    without_stalls = chart_view("gfx950", values, units, idle)
    without_membw = chart_view("gfx950", values, units, None)

    assert (with_guidance["status"], with_guidance["guidance"]) == (
        None,
        ["[GL2] Busy\n  Impact: x"],
    )
    assert without_stalls["status"].startswith("Memory Bandwidth Analysis: No ")
    assert without_stalls["guidance"] == []
    assert (without_membw["status"], without_membw["guidance"]) == (None, [])


def test_each_stall_links_to_its_guidance_block():
    """A stall points at the block rendered from its guidance id, if any."""
    membw = common.membw_result(
        common.bottleneck("Write stall", "GL2", guidance_id="write"),
        common.bottleneck("Hit rate", "GL2", guidance_id="no_template"),
        guidance_blocks=("[GL2] Write\n  Impact: x",),
        guidance_block_ids=("write",),
    )

    view = chart_view(
        "gfx950",
        common.memory_chart_values("gfx950"),
        common.memory_chart_units("gfx950"),
        membw,
    )

    assert [(s["label"], s["guidance"]) for s in view["stalls"]["l2"]] == [
        ("Write stall", 0),
        ("Hit rate", None),
    ]


def test_kernel_views_read_each_kernel_from_its_own_tables():
    """Each kernel's view has its own values and its own memory bandwidth
    analysis, in the given order; without a membw spec no kernel has one."""
    values = common.memory_chart_values("gfx950")
    units = common.memory_chart_units("gfx950")
    quiet = {metric: 1.0 for metric in common.UTCL1_HBM_WORKLOAD}
    quiet["L2 Cache Efficiency"] = 95.0
    stalled = {301: metric_table(values)}
    stalled.update(common.membw_panel_dfs(common.UTCL1_HBM_WORKLOAD))
    idle = {301: metric_table({metric: 0.0 for metric in values})}
    idle.update(common.membw_panel_dfs(quiet))
    kernel_tables = {
        5: KernelTables("kernel_b", idle),
        3: KernelTables("kernel_a", stalled),
    }

    views = kernel_views(
        "gfx950", [301], units, kernel_tables, load_membw_spec("gfx950")
    )
    without_spec = kernel_views("gfx950", [301], units, kernel_tables, None)

    assert [(view.kernel_id, view.name) for view in views] == [
        (5, "kernel_b"),
        (3, "kernel_a"),
    ]
    idle_view, stalled_view = (view.view for view in views)
    assert stalled_view["values"] == chart_view("gfx950", values, units, None)["values"]
    assert idle_view["values"] != stalled_view["values"]
    assert any(stalled_view["stalls"].values())
    assert stalled_view["guidance"]
    assert not any(idle_view["stalls"].values())
    assert idle_view["status"].startswith("Memory Bandwidth Analysis: No ")
    for view in without_spec:
        assert (view.view["status"], view.view["guidance"]) == (None, [])


def test_document_describes_each_value_and_groups_the_arrows():
    """Each value carries its metric library name and description, and the edges
    between columns hold every arrow between main-row blocks."""
    view = chart_view(
        "gfx950",
        common.memory_chart_values("gfx950"),
        common.memory_chart_units("gfx950"),
        None,
    )

    model = common.embedded_model(
        mem_chart_document(
            "gfx950",
            common.MEMORY_CHART_TITLE,
            view,
            [KernelView(0, "kernel_a", view), KernelView(3, LONG_KERNEL_NAME, view)],
        ),
        MODEL_ID,
    )

    library = MetricLibrary.load(default_metric_library_dir(), "gfx950").metrics
    layout = Layouts.for_arch("gfx950")
    blocks = {block.id: block for block in layout.blocks()}
    grouped = [i for edge in model["edges"] for group in edge for i in group["arrows"]]
    assert model["heading"] == common.MEMORY_CHART_TITLE
    # Each value names its metric and describes it, as the metric library does
    assert set(model["metrics"]) == layout.metrics()
    assert (
        model["metrics"]["dispatch.vgprs"]["name"] == library["dispatch.vgprs"]["name"]
    )
    assert all(metric["description"] for metric in model["metrics"].values())
    # The kernel list shows each -k id and the name shortened, as roofline does
    assert [
        (kernel["id"], kernel["name"], kernel["label"])
        for kernel in model["views"]["kernels"]
    ] == [
        (0, "kernel_a", "[0] kernel_a"),
        (3, LONG_KERNEL_NAME, f"[3] {truncate_kernel_name(LONG_KERNEL_NAME)}"),
    ]
    # Arrows to blocks attached above or below are drawn vertically, not in edges
    assert sorted(grouped) == [
        i for i, arrow in enumerate(layout.arrows) if blocks[arrow.target].row == 0
    ]
