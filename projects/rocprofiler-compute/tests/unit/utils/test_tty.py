# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Unit tests for src/utils/tty.py."""

import argparse
import sys
from io import StringIO
from types import SimpleNamespace
from typing import Optional

import common
import pandas as pd
import pytest

from membw_analysis.models import BottleneckNode, MemBwAnalysisResult
from utils import schema
from utils.tty import (
    _render_membw_guidance,
    convert_time_columns,
    format_table_output,
    has_time_data,
    process_table_data,
    show_all,
    show_pc_sampling,
)
from utils.utils_common import strip_ansi

TIME_UNITS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}


def make_args(**overrides) -> argparse.Namespace:
    """Minimal args for the plain-table render path, plus any overrides."""
    defaults = {
        "debug_table_decimal": 2,
        "debug_table_view": False,
    }
    return argparse.Namespace(**{**defaults, **overrides})


def make_membw_panel(*, include_panel: bool = True) -> SimpleNamespace:
    """Arch configs and runs holding the single EA Interface table of panel 3000."""
    metric_dataframe = pd.DataFrame({
        "Metric": ["EA read request fraction - HBM"],
        "Avg": [50.0],
        "Unit": ["Percent"],
    })
    table_config = {
        "id": 3013,
        "title": "EA Interface",
        "header": {"metric": "Metric", "value": "Avg", "unit": "Unit"},
    }
    panel_configs = (
        {
            3000: {
                "id": 3000,
                "title": "Memory Bandwidth Analysis",
                "data source": [{"metric_table": table_config}],
            }
        }
        if include_panel
        else {}
    )
    arch_configs = schema.ArchConfig(panel_configs=panel_configs)
    runs = {
        "fixture": SimpleNamespace(
            pc_sampling=pd.DataFrame(),
            mem_chart_html_path=None,
            dfs={3013: metric_dataframe},
            sys_info=pd.DataFrame([{"gpu_arch": "gfx950"}]),
        )
    }
    return SimpleNamespace(
        metric_dataframe=metric_dataframe, arch_configs=arch_configs, runs=runs
    )


def make_roofline_panel(*, html_path: Optional[str] = None) -> SimpleNamespace:
    """Arch configs and runs holding the single rates table of roofline panel 400."""
    metric_dataframe = pd.DataFrame({"Metric": ["Metric A"], "Value": [1]})
    table_config = {
        "id": 401,
        "title": "Roofline Performance Rates",
        "header": {"metric": "Metric", "value": "Value"},
    }
    arch_configs = schema.ArchConfig(
        panel_configs={
            400: {
                "id": 400,
                "title": "Roofline",
                "data source": [{"metric_table": table_config}],
            }
        }
    )
    runs = {
        "fixture": SimpleNamespace(
            pc_sampling=pd.DataFrame(),
            mem_chart_html_path=None,
            dfs={401: metric_dataframe},
            sys_info=pd.DataFrame([{"gpu_arch": "gfx950"}]),
            roofline_peaks=pd.DataFrame([{"peak": 1.0}]),
            roofline_html_path=html_path,
        )
    }
    return SimpleNamespace(
        metric_dataframe=metric_dataframe, arch_configs=arch_configs, runs=runs
    )


def render_roofline_panel(panel: SimpleNamespace, debug_table_view: bool) -> str:
    """Run show_all over a make_roofline_panel fixture and return its output."""
    rendered_output = StringIO()
    show_all(
        make_args(
            filter_metrics=None,
            membw_analysis=False,
            path=[["fixture"]],
            time_unit="ns",
            debug_table_view=debug_table_view,
        ),
        panel.runs,
        panel.arch_configs,
        rendered_output,
        profiling_config={"filter_blocks": []},
    )
    return rendered_output.getvalue()


def sample_time_data() -> pd.DataFrame:
    """Metric table mixing a time row, a cycle row, and a count row."""
    return pd.DataFrame({
        "Metric_ID": ["7.2.0", "7.2.1", "7.2.2"],
        "Metric": ["Kernel Time", "Kernel Time (Cycles)", "Non-Time Metric"],
        "Avg": [3446.64, 64499.39, 1000.0],
        "Min": [1769.25, 17269.25, 500.0],
        "Max": [12532.12, 337030.50, 2000.0],
        "Unit": ["ns", "Cycle", "Count"],
    })


def original_ns_values() -> dict[str, float]:
    """Original nanosecond values for the time row of sample_time_data."""
    return {"Avg": 3446.64, "Min": 1769.25, "Max": 12532.12}


def test_format_table_output_suppresses_empty_column() -> None:
    """A table with an all-'N/A' column is suppressed."""
    df = pd.DataFrame({"Metric": ["a", "b"], "Value": ["N/A", "N/A"]})
    content = format_table_output(
        make_args(),
        {"id": 1101, "title": "Some Table"},
        df,
        "metric_table",
        runs={"only": object()},
    )
    assert content == ""


def test_show_pc_sampling_prints_heading_stall_link_and_table() -> None:
    """The PC sampling table follows its heading and the stall reason link."""
    workload = SimpleNamespace(
        pc_sampling=pd.DataFrame({
            "Kernel_Name": ["vecCopy", "vecAdd"],
            "count": [3, 1],
        })
    )
    rendered_output = StringIO()

    show_pc_sampling(make_args(), workload, rendered_output)

    text = rendered_output.getvalue()
    assert text.index("PC Sampling") < text.index("Stall reason definitions:")
    assert text.index("Stall reason definitions:") < text.index("vecCopy")


def test_process_table_data_scales_bandwidth_before_rounding() -> None:
    df = pd.DataFrame({
        "Metric": ["sL1D-GL1 Read Bandwidth"],
        "Value": [0.0505],
        "Unit": ["GB/s"],
        "Peak": [2866.176],
    })
    runs = {"run": SimpleNamespace(dfs={1301: df})}

    scaled = process_table_data(
        make_args(time_unit=None),
        runs,
        {"id": 1301},
        "metric_table",
        ["Value", "Peak"],
        scale_bandwidth=True,
    )

    assert scaled.iloc[0][["Value", "Unit", "Peak"]].tolist() == [
        50.5,
        "MB/s",
        2866176.0,
    ]


def test_has_time_data_detection() -> None:
    """has_time_data is True only when a 'ns' Unit column is present."""
    assert has_time_data(sample_time_data())

    no_time_data = pd.DataFrame({
        "Metric": ["Non-Time Metric"],
        "Avg": [1000.0],
        "Unit": ["Count"],
    })
    assert not has_time_data(no_time_data)

    no_unit_column = pd.DataFrame({"Metric": ["Some Metric"], "Avg": [1000.0]})
    assert not has_time_data(no_unit_column)


def test_default_unit_is_nanoseconds() -> None:
    """The fixture's time row defaults to nanoseconds."""
    time_data = sample_time_data()
    time_rows = time_data["Unit"].str.lower().str.contains("ns", na=False)
    assert time_rows.any()
    assert time_data.loc[0, "Unit"] == "ns"


def test_conversion_to_seconds() -> None:
    """Converting to seconds divides the time row and leaves others untouched."""
    ns_values = original_ns_values()
    converted_df = convert_time_columns(sample_time_data(), "s")

    assert converted_df.loc[0, "Unit"] == "s"
    assert converted_df.loc[0, "Avg"] == pytest.approx(
        ns_values["Avg"] / TIME_UNITS["s"], abs=1e-10
    )
    assert converted_df.loc[0, "Min"] == pytest.approx(
        ns_values["Min"] / TIME_UNITS["s"], abs=1e-10
    )
    assert converted_df.loc[0, "Max"] == pytest.approx(
        ns_values["Max"] / TIME_UNITS["s"], abs=1e-10
    )
    assert converted_df.loc[1, "Unit"] == "Cycle"
    assert converted_df.loc[2, "Unit"] == "Count"


def test_conversion_to_milliseconds() -> None:
    """Converting to milliseconds divides the time row by 10^6."""
    ns_values = original_ns_values()
    converted_df = convert_time_columns(sample_time_data(), "ms")

    assert converted_df.loc[0, "Unit"] == "ms"
    assert converted_df.loc[0, "Avg"] == pytest.approx(
        ns_values["Avg"] / TIME_UNITS["ms"], abs=1e-6
    )
    assert converted_df.loc[0, "Min"] == pytest.approx(
        ns_values["Min"] / TIME_UNITS["ms"], abs=1e-6
    )
    assert converted_df.loc[0, "Max"] == pytest.approx(
        ns_values["Max"] / TIME_UNITS["ms"], abs=1e-6
    )


def test_conversion_to_microseconds() -> None:
    """Converting to microseconds divides the time row by 10^3."""
    ns_values = original_ns_values()
    converted_df = convert_time_columns(sample_time_data(), "us")

    assert converted_df.loc[0, "Unit"] == "us"
    assert converted_df.loc[0, "Avg"] == pytest.approx(
        ns_values["Avg"] / TIME_UNITS["us"], abs=1e-3
    )
    assert converted_df.loc[0, "Min"] == pytest.approx(
        ns_values["Min"] / TIME_UNITS["us"], abs=1e-3
    )
    assert converted_df.loc[0, "Max"] == pytest.approx(
        ns_values["Max"] / TIME_UNITS["us"], abs=1e-3
    )


def test_conversion_to_nanoseconds() -> None:
    """Converting to nanoseconds leaves the time row unchanged."""
    ns_values = original_ns_values()
    converted_df = convert_time_columns(sample_time_data(), "ns")

    assert converted_df.loc[0, "Unit"] == "ns"
    assert converted_df.loc[0, "Avg"] == pytest.approx(ns_values["Avg"], abs=1e-10)
    assert converted_df.loc[0, "Min"] == pytest.approx(ns_values["Min"], abs=1e-10)
    assert converted_df.loc[0, "Max"] == pytest.approx(ns_values["Max"], abs=1e-10)


def test_non_time_rows_unchanged() -> None:
    """Cycle and Count rows keep their unit and value after conversion."""
    converted_df = convert_time_columns(sample_time_data(), "ms")

    assert converted_df.loc[1, "Unit"] == "Cycle"
    assert converted_df.loc[2, "Unit"] == "Count"
    assert converted_df.loc[1, "Avg"] == 64499.39
    assert converted_df.loc[2, "Avg"] == 1000.0


def test_invalid_time_unit_is_noop() -> None:
    """An unrecognised target unit leaves the frame unchanged."""
    time_data = sample_time_data()
    original_df = time_data.copy()
    converted_df = convert_time_columns(time_data, "invalid_unit")
    pd.testing.assert_frame_equal(converted_df, original_df)


def test_missing_unit_column_is_noop() -> None:
    """A frame with no Unit column is returned unchanged."""
    df_no_unit = pd.DataFrame({"Metric": ["Test Metric"], "Avg": [1000.0]})
    converted_df = convert_time_columns(df_no_unit, "ms")
    pd.testing.assert_frame_equal(converted_df, df_no_unit)


def test_conversion_with_missing_columns() -> None:
    """Conversion works when Min/Max columns are absent."""
    ns_values = original_ns_values()
    df_partial = sample_time_data()[["Metric_ID", "Metric", "Avg", "Unit"]].copy()
    converted_df = convert_time_columns(df_partial, "ms")

    assert converted_df.loc[0, "Unit"] == "ms"
    assert converted_df.loc[0, "Avg"] == pytest.approx(
        ns_values["Avg"] / TIME_UNITS["ms"], abs=1e-6
    )


def test_mathematical_correctness_all_units() -> None:
    """Every supported unit divides the time row by the correct factor."""
    ns_values = original_ns_values()
    for target_unit, divisor in TIME_UNITS.items():
        converted_df = convert_time_columns(sample_time_data(), target_unit)

        assert converted_df.loc[0, "Avg"] == pytest.approx(
            ns_values["Avg"] / divisor, abs=1e-10
        )
        assert converted_df.loc[0, "Min"] == pytest.approx(
            ns_values["Min"] / divisor, abs=1e-10
        )
        assert converted_df.loc[0, "Max"] == pytest.approx(
            ns_values["Max"] / divisor, abs=1e-10
        )
        assert converted_df.loc[0, "Unit"] == target_unit


def test_integration_conversion_flow() -> None:
    """has_time_data gates convert_time_columns in the show_all flow."""
    args = argparse.Namespace(time_unit="ms", debug_table_decimal=2)

    sample_df = pd.DataFrame({
        "Metric_ID": ["7.2.0"],
        "Metric": ["Kernel Time"],
        "Avg": [3446640.0],
        "Min": [1769250.0],
        "Max": [12532120.0],
        "Unit": ["ns"],
    })

    if has_time_data(sample_df):
        converted_df = convert_time_columns(sample_df, args.time_unit)
    else:
        converted_df = sample_df

    assert converted_df.loc[0, "Unit"] == "ms"
    assert converted_df.loc[0, "Avg"] == pytest.approx(3.44664, abs=1e-5)
    assert converted_df.loc[0, "Min"] == pytest.approx(1.76925, abs=1e-5)
    assert converted_df.loc[0, "Max"] == pytest.approx(12.53212, abs=1e-5)


def test_show_all_with_time_unit_conversion() -> None:
    """Mixed-case 'Ns' unit converts correctly across every target unit."""
    test_data = pd.DataFrame({
        "Metric_ID": ["7.2.0"],
        "Metric": ["Kernel Time"],
        "Avg": [3446.64],
        "Min": [1769.25],
        "Max": [12532.12],
        "Unit": ["Ns"],
    })

    for time_unit in ["s", "ms", "us", "ns"]:
        converted_df = convert_time_columns(test_data, time_unit)
        assert converted_df.loc[0, "Unit"] == time_unit
        assert converted_df.loc[0, "Avg"] == pytest.approx(
            3446.64 / TIME_UNITS[time_unit], abs=1e-10
        )


@pytest.mark.parametrize(
    "membw_analysis",
    [
        pytest.param(False, id="disabled"),
        pytest.param(True, id="enabled"),
    ],
)
def test_show_all_membw_analysis_panel_gate(
    monkeypatch: pytest.MonkeyPatch,
    membw_analysis: bool,
) -> None:
    """Panel 3000 is rendered only when its table was built."""
    args = argparse.Namespace(
        debug_table_decimal=2,
        filter_metrics=None,
        path=[["fixture"]],
        time_unit="ns",
        debug_table_view=False,
    )
    metric_dataframe = pd.DataFrame({
        "Metric": ["EA read request fraction - HBM"],
        "Avg": [50.0],
        "Unit": ["Percent"],
    })
    table_config = {
        "id": 3013,
        "title": "EA Interface",
        "header": {"metric": "Metric", "value": "Avg", "unit": "Unit"},
    }
    arch_configs = schema.ArchConfig(
        panel_configs={
            3000: {
                "id": 3000,
                "title": "Memory Bandwidth Analysis",
                "data source": [{"metric_table": table_config}],
            }
        }
    )
    runs = {
        "fixture": SimpleNamespace(
            pc_sampling=pd.DataFrame(),
            mem_chart_html_path=None,
            dfs={3013: metric_dataframe} if membw_analysis else {},
            sys_info=pd.DataFrame([{"gpu_arch": "gfx950"}]),
        )
    }
    actual_calls: list[str] = []

    def record_process_table_data(*_args, **_kwargs):
        actual_calls.append("process_table_data")
        return metric_dataframe

    def record_format_table_output(*args, **kwargs):
        actual_calls.append("format_table_output")
        return format_table_output(*args, **kwargs)

    monkeypatch.setattr("utils.tty.process_table_data", record_process_table_data)
    monkeypatch.setattr("utils.tty.format_table_output", record_format_table_output)
    rendered_output = StringIO()

    show_all(
        args,
        runs,
        arch_configs,
        rendered_output,
        profiling_config={"filter_blocks": []},
    )

    output_lines = rendered_output.getvalue().splitlines()
    expected_calls = (
        ["process_table_data", "format_table_output"] if membw_analysis else []
    )
    assert actual_calls == expected_calls

    if not membw_analysis:
        assert output_lines == []
        return

    assert "30. Memory Bandwidth Analysis" in output_lines
    assert "30.13 EA Interface" in output_lines


def test_show_all_draws_the_memory_chart_from_raw_values_and_config_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chart gets the evaluated values, not the table values rounded for display,
    and the values and units by metric library id."""
    common.use_toy_memory_chart_view(monkeypatch, "gfx1250", "toy.rd_bw", "toy.hit")
    args = argparse.Namespace(
        debug_table_decimal=2,
        filter_metrics=None,
        membw_analysis=False,
        path=[["fixture"]],
        time_unit="ns",
        debug_table_view=False,
    )
    metric_dataframe = pd.DataFrame({
        "Metric_View_ID": ["3.1.0", "3.1.1"],
        "Metric_ID": ["toy.rd_bw", "toy.hit"],
        "Metric": ["DRAM Read Bandwidth", "L2 Hit"],
        "Value": [512.0, 34.2468],
        "Unit": ["GB/s", "Percent"],
    }).set_index("Metric_View_ID")
    table_config = {
        "id": 301,
        "title": "Instruction Cache",
        "header": {"metric": "Metric", "value": "Value", "unit": "Unit"},
        "metric": {
            "DRAM Read Bandwidth": {"value": "X", "unit": "GB/s"},
            "L2 Hit": {"value": "Y", "unit": "Percent"},
        },
    }
    arch_configs = schema.ArchConfig(
        panel_configs={
            300: {
                "id": 300,
                "title": "Memory Chart",
                "data source": [{"metric_table": table_config}],
            }
        }
    )
    runs = {
        "fixture": SimpleNamespace(
            pc_sampling=pd.DataFrame(),
            mem_chart_html_path=None,
            dfs={301: metric_dataframe},
            sys_info=pd.DataFrame([{"gpu_arch": "gfx1250"}]),
        )
    }
    calls: list[tuple[dict, str, str, dict]] = []

    def chart_stub(
        mem_data: dict, *, chart_title: str, gpu_arch: str, units: dict, membw=None
    ) -> str:
        calls.append((mem_data, chart_title, gpu_arch, units))
        return "rendered gfx1250 memory chart"

    monkeypatch.setattr("utils.tty.plot_mem_chart", chart_stub)
    rendered_output = StringIO()

    show_all(
        args,
        runs,
        arch_configs,
        rendered_output,
        profiling_config={"filter_blocks": []},
    )

    # Values are unscaled and unrounded; units are the config's, not the display's
    assert calls == [
        (
            {"toy.rd_bw": 512.0, "toy.hit": 34.2468},
            "3. Memory Chart",
            "gfx1250",
            {"toy.rd_bw": "GB/s", "toy.hit": "Percent"},
        )
    ]
    assert "rendered gfx1250 memory chart" in rendered_output.getvalue()


def test_show_all_renders_identically_to_file_and_stdout(
    tmp_path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """A report is the same whether analyze writes it to a .txt file or stdout."""
    args = make_args(
        filter_metrics=None,
        membw_analysis=True,
        path=[["fixture"]],
        time_unit="ns",
    )
    panel = make_membw_panel()
    monkeypatch.setattr(
        "utils.tty.process_table_data", lambda *_args, **_kwargs: panel.metric_dataframe
    )

    report_path = tmp_path / "analysis_report.txt"
    with open(report_path, "w", encoding="utf-8") as report_file:
        show_all(
            args,
            panel.runs,
            panel.arch_configs,
            report_file,
            profiling_config={"filter_blocks": []},
        )

    capsys.readouterr()
    show_all(
        args,
        panel.runs,
        panel.arch_configs,
        sys.stdout,
        profiling_config={"filter_blocks": []},
    )

    file_report = report_path.read_text(encoding="utf-8")
    assert file_report == capsys.readouterr().out
    assert "30. Memory Bandwidth Analysis" in file_report


def test_edge_cases_and_error_handling() -> None:
    """Empty, NaN, and mixed-case unit frames convert without error."""
    empty_df = pd.DataFrame()
    assert convert_time_columns(empty_df, "ms").empty

    nan_df = pd.DataFrame({
        "Avg": [float("nan"), 1000.0],
        "Unit": ["ns", "Count"],
    })
    result = convert_time_columns(nan_df, "ms")
    assert result.loc[0, "Unit"] == "ms"

    mixed_case_df = pd.DataFrame({
        "Avg": [1000.0, 2000.0],
        "Unit": ["ns", "NS"],
    })
    result = convert_time_columns(mixed_case_df, "ms")
    assert result.loc[0, "Unit"] == "ms"
    assert result.loc[1, "Unit"] == "ms"


# ---------------------------------------------------------------------------
# --debug-table-view
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "debug_table_view,gpu_arch,expect_chart",
    [
        pytest.param(False, "gfx950", True, id="default"),
        pytest.param(True, "gfx950", False, id="debug_table_view"),
        pytest.param(False, "gfx1030", False, id="arch_without_layout"),
    ],
)
def test_show_all_debug_table_view_replaces_memory_chart_panel(
    monkeypatch: pytest.MonkeyPatch,
    debug_table_view: bool,
    gpu_arch: str,
    expect_chart: bool,
) -> None:
    """A mem-chart-only panel emits the merged chart, or tables under
    --debug-table-view or on an architecture without a chart layout."""
    mem_chart_marker = "rendered memory chart"
    df = pd.DataFrame({
        "Metric_View_ID": ["3.1.0"],
        "Metric_ID": ["toy.a"],
        "Metric": ["Metric A"],
        "Value": [1],
    }).set_index("Metric_View_ID")
    monkeypatch.setattr("utils.tty.process_table_data", lambda *_a, **_k: df)
    monkeypatch.setattr(
        "utils.tty.plot_mem_chart",
        lambda *_a, **_k: mem_chart_marker,
    )
    rendered_output = StringIO()

    arch_configs = schema.ArchConfig(
        panel_configs={
            300: {
                "id": 300,
                "title": "Memory Chart",
                "data source": [
                    {
                        "metric_table": {
                            "id": 301,
                            "title": "Memory Chart",
                            "header": {"metric": "Metric", "value": "Value"},
                        }
                    }
                ],
            }
        }
    )
    runs = {
        "fixture": SimpleNamespace(
            pc_sampling=pd.DataFrame(),
            mem_chart_html_path=None,
            dfs={301: df},
            sys_info=pd.DataFrame([{"gpu_arch": gpu_arch}]),
        )
    }

    show_all(
        make_args(
            filter_metrics=None,
            membw_analysis=False,
            path=[["fixture"]],
            time_unit="ns",
            debug_table_view=debug_table_view,
        ),
        runs,
        arch_configs,
        rendered_output,
        profiling_config={"filter_blocks": []},
    )

    output = rendered_output.getvalue()
    assert (mem_chart_marker in output) is expect_chart
    assert ("3.1 Memory Chart" in output) is not expect_chart


@pytest.mark.parametrize(
    "debug_table_view,expect_roofline_called",
    [
        pytest.param(False, True, id="default"),
        pytest.param(True, False, id="debug_table_view"),
    ],
)
def test_show_all_debug_table_view_skips_per_kernel_roofline_layout(
    monkeypatch: pytest.MonkeyPatch,
    debug_table_view: bool,
    expect_roofline_called: bool,
) -> None:
    """--debug-table-view prints the roofline tables as plain tables instead of the
    per-kernel layout."""
    roofline_called = False

    def _spy(*_a, **_k) -> None:
        nonlocal roofline_called
        roofline_called = True

    monkeypatch.setattr("utils.tty.show_roofline", _spy)
    panel = make_roofline_panel()
    monkeypatch.setattr(
        "utils.tty.process_table_data", lambda *_a, **_k: panel.metric_dataframe
    )

    output = render_roofline_panel(panel, debug_table_view)

    assert roofline_called is expect_roofline_called
    if debug_table_view:
        assert "4.1 Roofline Performance Rates" in output
        assert "Metric A" in output


@pytest.mark.parametrize(
    "debug_table_view", [False, True], ids=["default", "debug_table_view"]
)
@pytest.mark.parametrize("html_path", [None, "wl/empirRoof_gpu-0.html"])
def test_show_all_prints_roofline_html_path_under_heading(
    monkeypatch: pytest.MonkeyPatch,
    debug_table_view: bool,
    html_path: Optional[str],
) -> None:
    """Both views name the saved roofline HTML right under the block heading."""
    panel = make_roofline_panel(html_path=html_path)
    monkeypatch.setattr(
        "utils.tty.process_table_data", lambda *_a, **_k: panel.metric_dataframe
    )

    output = render_roofline_panel(panel, debug_table_view)

    if html_path:
        assert (
            f"4. Roofline\n\nInteractive roofline plot saved to {html_path}\n" in output
        )
    else:
        assert "Interactive roofline plot" not in output


# ---------------------------------------------------------------------------
# _render_membw_guidance
# ---------------------------------------------------------------------------


def make_membw_result(
    availability="full",
    availability_reason=None,
    guidance_blocks=(),
    nodes=(),
):
    return MemBwAnalysisResult(
        arch="gfx950",
        availability=availability,
        availability_reason=availability_reason,
        nodes=nodes,
        guidance_blocks=guidance_blocks,
    )


class TestRenderMembwGuidance:
    def test_no_bottlenecks_shows_status_line(self):
        result = make_membw_result()
        output = _render_membw_guidance(result)
        assert "No bottlenecks detected (GL1 / GL2 / EA)" in output

    def test_active_bottleneck_shows_guidance_panel(self):
        active_node = BottleneckNode(
            id="gl1_tcp_utcl1_stall",
            label="TCP UTCL1 stall",
            level="GL1",
            state="active",
            supporting=(),
            children=(),
            guidance_id="g1",
        )
        result = make_membw_result(
            guidance_blocks=(
                "[GL1] TCP stalled by UTCL1\n"
                "  Condition : >= 10%\n"
                "  Measured  : 18.7%\n"
                "  Impact    : Address translation pressure",
            ),
            nodes=(active_node,),
        )
        output = _render_membw_guidance(result)
        plain = strip_ansi(output)
        assert "Memory Bandwidth Guided Analysis" in plain
        assert "TCP stalled by UTCL1" in plain
        assert "18.7%" in plain
        assert "╭" in output or "│" in output

    def test_unavailable_shows_unavailable_message(self):
        result = make_membw_result(
            availability="unavailable",
            availability_reason="no data",
        )
        output = _render_membw_guidance(result)
        assert "Unavailable" in output
        assert "no data" in output

    def test_partial_shows_partial_message(self):
        result = make_membw_result(
            availability="partial",
            availability_reason="missing: key1, key2",
        )
        output = _render_membw_guidance(result)
        assert "Partial data" in output
        assert "missing: key1, key2" in output

    def test_all_indeterminate_shows_inconclusive(self):
        indeterminate_node = BottleneckNode(
            id="n1",
            label="test",
            level="GL1",
            state="indeterminate",
            supporting=(),
            children=(),
        )
        result = make_membw_result(
            nodes=(indeterminate_node,),
        )
        output = _render_membw_guidance(result)
        assert "Inconclusive" in output
        assert "insufficient counter data" in output

    def test_active_node_without_guidance_shows_fallback(self):
        active_parent = BottleneckNode(
            id="gl2_mem_bw_bound",
            label="GL2 memory BW bound",
            level="GL2",
            state="active",
            supporting=(),
            children=(),
        )
        result = make_membw_result(nodes=(active_parent,), guidance_blocks=())
        output = _render_membw_guidance(result)
        assert "No bottlenecks detected" not in output
        assert "Bottlenecks detected" in output
