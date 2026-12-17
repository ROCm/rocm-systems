# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import argparse
import copy
import textwrap
from io import StringIO
from typing import Any, Container, Iterable, Optional, TextIO

import pandas as pd
from rich.console import Console as RichConsole
from rich.panel import Panel as RichPanel
from rich.table import Table as RichTable
from rich.text import Text as RichText
from tabulate import tabulate

import config
from membw_analysis.models import MemBwAnalysisResult
from membw_analysis.summary import status_line
from memory_chart.loader import Layouts
from memory_chart.render import plot_mem_chart
from memory_chart.units import panel_units
from rocprof_compute_soc.metric_views.loader import (
    MetricIdMap,
    selected_panel_ids,
    selects_roofline,
)
from utils import parser, schema
from utils.logger import console_log, console_warning
from utils.metrics.aggregation import calc_pct_of_peak
from utils.utils_analysis import (
    get_bw_scale_and_unit,
)
from utils.utils_common import (
    MEMORY_CHART_PANEL_ID,
    ROOFLINE_PANEL_ID,
    format_table_id,
    strip_ansi,
)

_GUIDANCE_PANEL_MIN_WIDTH = 100

KERNEL_NAME_WRAP_WIDTH = 40

# Columns whose GB/s values show in readable units
BANDWIDTH_VALUE_COLUMNS = ["Value", "Avg", "Min", "Max", "Peak", "Peak (Empirical)"]

PC_SAMPLING_STALL_REASON_REFERENCE = (
    "Stall reason definitions: https://rocm.docs.amd.com/projects/"
    "rocprofiler-sdk/en/latest/how-to/cdna3-cdna4-pc-sampling.html#stall-reasons"
)


def wrap_kernel_name(name: str) -> str:
    """Wrap a kernel name at KERNEL_NAME_WRAP_WIDTH for table display."""
    return textwrap.fill(str(name), width=KERNEL_NAME_WRAP_WIDTH)


def scale_bw_columns(
    df: pd.DataFrame, value_columns: list[str], decimal: int = 2
) -> pd.DataFrame:
    """Scale GB/s metrics to readable units and recalculate Percent of Peak."""
    if "Unit" not in df.columns:
        return df

    df_copy = df.copy()

    bw_rows = df_copy["Unit"].str.lower().eq("gb/s")
    if not bw_rows.any():
        return df_copy

    pct_cols = ["Percent of Peak"]
    value_col = "Value" if "Value" in df_copy.columns else "Avg"
    peak_col = "Peak (Empirical)" if "Peak (Empirical)" in df_copy.columns else "Peak"

    for idx in df_copy.index[bw_rows]:
        # Determine scale from the primary value column
        primary_value = None
        for col in ["Value", "Avg"]:
            if col in df_copy.columns:
                try:
                    val = df_copy.loc[idx, col]
                    if pd.notna(val) and val != "N/A":
                        primary_value = float(val)
                        break
                except (ValueError, TypeError):
                    continue

        if primary_value is None or primary_value == 0:
            continue

        divisor, unit = get_bw_scale_and_unit(primary_value)

        # Scale all numeric bandwidth columns with the same divisor
        for col in value_columns:
            if col not in df_copy.columns:
                continue
            try:
                val = df_copy.loc[idx, col]
                if pd.notna(val) and val != "N/A":
                    df_copy.loc[idx, col] = round(float(val) / divisor, decimal)
            except (ValueError, TypeError):
                pass

        for pct_col in pct_cols:
            if pct_col in df_copy.columns:
                pct = calc_pct_of_peak(
                    df_copy.loc[idx, value_col], df_copy.loc[idx, peak_col]
                )
                if pct is not None:
                    df_copy.loc[idx, pct_col] = round(pct, decimal)

        df_copy.loc[idx, "Unit"] = unit

    return df_copy


def get_table_string(
    df: pd.DataFrame, transpose: bool = False, decimal: int = 2
) -> str:
    """
    Convert DataFrame to a formatted table string, wrapping the Kernel_Name column.
    """
    df_to_show = df.transpose().copy() if transpose else df.copy()

    if "Kernel_Name" in df_to_show.columns:
        df_to_show["Kernel_Name"] = (
            df_to_show["Kernel_Name"].astype(str).apply(wrap_kernel_name)
        )
    df_with_index = df_to_show.reset_index()
    return tabulate(
        df_with_index.values,
        headers=list(df_with_index.columns),
        tablefmt="fancy_grid",
        floatfmt=f".{decimal}f",
    )


def convert_time_columns(df: pd.DataFrame, time_unit: str) -> pd.DataFrame:
    """
    Convert time column values based on the specified time unit.
    Uses the Unit column to identify which columns contain time data.
    """

    if time_unit not in config.TIME_UNITS or "Unit" not in df.columns:
        return df

    # Avoid modifying the original
    df_copy = df.copy()
    time_rows = (
        df_copy["Unit"].str.lower().str.contains(r"\bns\b", na=False, regex=True)
    )
    time_value_columns = ["Avg", "Min", "Max"]

    for col in time_value_columns:
        if col in df_copy.columns and time_rows.any():
            try:
                numeric_values = pd.to_numeric(
                    df_copy.loc[time_rows, col], errors="coerce"
                )
                df_copy.loc[time_rows, col] = (
                    numeric_values / config.TIME_UNITS[time_unit]
                )
            except Exception:
                pass

    # Update the Unit column
    if time_rows.any():
        df_copy.loc[time_rows, "Unit"] = time_unit

    return df_copy


def has_time_data(df: pd.DataFrame) -> bool:
    """
    Check if the dataframe contains time data by looking at the Unit column.
    """

    if "Unit" not in df.columns:
        return False
    # NOTE: "ns" / "NS" / "nS" / "Ns" are reserved for Nanosec time unit
    return bool(
        df["Unit"].str.lower().str.contains(r"\bns\b", na=False, regex=True).any()
    )


def saved_report_text(paths: Iterable[Optional[str]], report: str) -> str:
    """Lines naming where analyze saved a report, one per saved path; empty when
    it saved none."""
    return "".join(
        f"\nInteractive {report} saved to {path}\n" for path in paths if path
    )


def _print_roofline_html_path(runs: dict[str, Any], output: Optional[TextIO]) -> None:
    """Print where analyze saved the interactive roofline HTML, if it did."""
    text = saved_report_text(
        (workload.roofline_html_path for workload in runs.values()), "roofline plot"
    )
    if text:
        print(text, file=output)


def show_roofline(
    args: argparse.Namespace,
    runs: dict[str, Any],
    output: Optional[TextIO],
    gpu_arch: Optional[str],
) -> None:
    """Print the roofline section: its heading, the HTML path, and the per-kernel
    4.1 and 4.2 tables. Print nothing if the filter skips roofline or no run has
    roofline data."""
    if not selects_roofline(args.filter_metrics, gpu_arch):
        return

    # Check if any run has valid roofline data (already validated in analysis_base.py)
    # This check determines whether to display roofline section in the output report
    if not any(
        hasattr(workload, "roofline_peaks") and not workload.roofline_peaks.empty
        for workload in runs.values()
    ):
        # roofline_peaks is empty, meaning CSV validation failed earlier.
        # Skip displaying this section entirely (error already logged).
        return

    print(f"\n{'-' * 80}", file=output)
    print("4. Roofline", file=output)
    _print_roofline_html_path(runs, output)

    # Display roofline metrics for each run
    for run_path, workload in runs.items():
        if hasattr(workload, "roofline_metrics") and workload.roofline_metrics:
            print(
                "(4.1) Per-Kernel Roofline Metrics and (4.2) AI Plot Points",
                file=output,
            )

            kernel_top_df = workload.dfs.get(1, pd.DataFrame())

            # Display roofline metrics
            for kernel_id, metrics in workload.roofline_metrics.items():
                if not kernel_top_df.empty and kernel_id in kernel_top_df.index:
                    kernel_name = kernel_top_df.loc[kernel_id, "Kernel_Name"]
                    kernel_pct = (
                        kernel_top_df.loc[kernel_id, "Percent"]
                        if "Percent" in kernel_top_df.columns
                        else 0
                    )
                else:
                    kernel_name = metrics.get("name", f"Kernel {kernel_id}")
                    kernel_pct = 0

                print(
                    f"\nKernel {kernel_id}: "
                    f"{wrap_kernel_name(kernel_name)}"
                    f" ({kernel_pct:.1f}%)",
                    file=output,
                )

                base_indent = "  "
                table_indent_prefix = f"{base_indent}|   "
                print(f"{base_indent}|", file=output)

                tables = {
                    401: (
                        "4.1 Roofline Rate Metrics:",
                        metrics.get("ai_table", pd.DataFrame()),
                    ),
                    402: (
                        "4.2 Roofline AI Plot Points:",
                        metrics.get("calc_table", pd.DataFrame()),
                    ),
                }

                for table_id, (table_name, df) in tables.items():
                    if df.empty:
                        continue

                    print(f"{base_indent}├─ {table_name}", file=output)

                    table_string = get_table_string(
                        df, transpose=False, decimal=args.debug_table_decimal
                    )
                    indented_table = textwrap.indent(table_string, table_indent_prefix)
                    print(indented_table, file=output)

        else:
            print("\nNo per-kernel metrics available", file=output)


def _safe_round_value(
    value: object,
    decimal: int,
) -> object:
    """Round *value* to *decimal* places, returning ``"N/A"`` on failure."""
    if value == "N/A":
        return value
    try:
        return round(float(value), decimal)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return "N/A"


def process_table_data(
    args: argparse.Namespace,
    runs: dict[str, Any],
    table_config: dict[str, Any],
    table_type: str,
    comparable_columns: list[str],
    scale_bandwidth: bool = False,
) -> pd.DataFrame:
    """Return a table's values for every run, rounded. With scale_bandwidth, GB/s
    metrics show in readable units, such as MB/s or TB/s."""
    # take the 1st run as baseline
    base_run, base_data = next(iter(runs.items()))
    base_df = base_data.dfs[table_config["id"]]

    if args.time_unit and has_time_data(base_df):
        base_df = convert_time_columns(base_df, args.time_unit)
    if scale_bandwidth:
        base_df = scale_bw_columns(
            base_df, BANDWIDTH_VALUE_COLUMNS, args.debug_table_decimal
        )

    result_df = pd.DataFrame(index=base_df.index)

    for header in base_df.columns:
        if header not in comparable_columns:
            # Process columns that are not comparable across runs.
            if (
                table_type == "raw_csv_table"
                and table_config["source"]
                in ["pmc_kernel_top.csv", "pmc_dispatch_info.csv"]
                and header == "Kernel_Name"
            ):
                result_df = pd.concat([result_df, base_df["Kernel_Name"]], axis=1)
            elif table_type == "raw_csv_table" and header == "Info":
                for run_data in runs.values():
                    cur_df = run_data.dfs[table_config["id"]]
                    result_df = pd.concat([result_df, cur_df[header]], axis=1)
            else:
                result_df = pd.concat([result_df, base_df[header]], axis=1)
        else:
            # Process columns that can be compared across runs.
            for run_name, run_data in runs.items():
                cur_df = run_data.dfs[table_config["id"]]

                if args.time_unit and has_time_data(base_df):
                    cur_df = convert_time_columns(cur_df, args.time_unit)

                if header not in cur_df.columns:
                    continue

                if table_type in ("raw_csv_table", "metric_table"):
                    if run_name != base_run:
                        # Calculate percent difference between current and
                        # base dataframe.
                        base_series = pd.to_numeric(
                            base_df[header], errors="coerce"
                        ).fillna(0.0)
                        cur_series = pd.to_numeric(
                            cur_df[header], errors="coerce"
                        ).fillna(0.0)

                        # Calculate absolute and percent differences
                        absolute_diff = (cur_series - base_series).round(
                            args.debug_table_decimal
                        )
                        percent_diff = (
                            absolute_diff / base_series.replace(0, 1) * 100
                        ).round(args.debug_table_decimal)

                        if args.verbose >= 2:
                            console_log("---------", header, percent_diff)

                        # Format as "value (percent%)"
                        formatted_diff = (
                            cur_series.round(args.debug_table_decimal).astype(str)
                            + " ("
                            + percent_diff.astype(str)
                            + "%)"
                        )

                        result_df = pd.concat([result_df, formatted_diff], axis=1)
                    else:
                        # Base run - just add the rounded values
                        cur_df_copy = copy.deepcopy(cur_df)
                        cur_df_copy[header] = [
                            _safe_round_value(x, args.debug_table_decimal)
                            for x in base_df[header]
                        ]
                        result_df = pd.concat([result_df, cur_df_copy[header]], axis=1)

    return result_df


def format_table_output(
    args: argparse.Namespace,
    table_config: dict[str, Any],
    df: pd.DataFrame,
    table_type: str,
    runs: dict[str, Any],
) -> str:
    """Format table for output, handling special cases and saving to files if needed."""

    table_id_str = format_table_id(table_config["id"])
    content = ""

    # Check if any column in df is empty
    is_empty_columns_exist = any(
        df.replace(["", "N/A"], None).iloc[:, col_idx].isnull().all()
        for col_idx in range(len(df.columns))
    )

    # Do not print the table if any column is empty.
    if is_empty_columns_exist:
        title = table_config.get("title", "")
        console_log(f"Not showing table with empty column(s): {table_id_str} {title}")
        return content

    if table_config.get("title"):
        content += f"{table_id_str} {table_config['title']}\n"

    # Only show top N kernels (as specified in --max-kernel-num)
    # in "Top Stats" section
    if table_type == "raw_csv_table" and table_config["source"] in [
        "pmc_kernel_top.csv",
        "pmc_dispatch_info.csv",
    ]:
        df = df.head(args.max_stat_num)

    # NB:
    # "columnwise: True" is a special attr of a table/df
    # For raw_csv_table, such as system_info, we transpose the
    # df when load it, because we need those items in column.
    # For metric_table, we only need to show the data in column
    # fash for now.
    transpose = table_type != "raw_csv_table" and table_config.get("columnwise", False)

    content += (
        get_table_string(df, transpose=transpose, decimal=args.debug_table_decimal)
        + "\n"
    )

    return content


def _max_line_width(rendered: str) -> int:
    """Return the longest line width after stripping ANSI codes."""
    stripped = strip_ansi(rendered)
    if not stripped.strip():
        return 0
    return max(len(line) for line in stripped.splitlines())


def _render_membw_guidance(
    membw_result: MemBwAnalysisResult,
    chart_width: int = 0,
) -> str:
    """Render membw guidance text to append below the memory chart."""
    line = status_line(membw_result)
    if line is not None:
        return f"{line}\n"
    return _render_membw_guidance_panel(
        membw_result.guidance_blocks,
        chart_width=chart_width,
    )


def _style_guidance_block(block: str) -> RichText:
    """Apply Rich styling to a single guidance block."""
    text = RichText(block.rstrip())
    first_newline = block.find("\n")
    if first_newline > 0:
        text.stylize("bold indian_red", 0, first_newline)
    text.highlight_regex(
        r"  (Condition|Measured|Impact)\s*:",
        style="dim",
    )
    return text


def _render_membw_guidance_panel(
    guidance_blocks: tuple[str, ...],
    chart_width: int = 0,
) -> str:
    """Render active guidance blocks in a styled Rich panel."""
    sections = [_style_guidance_block(block) for block in guidance_blocks if block]
    if not sections:
        return ""

    panel_width = max(chart_width, _GUIDANCE_PANEL_MIN_WIDTH)
    col_gap = 4
    # 2 border + 2*2 padding = 6; minus column gap
    col_width = (panel_width - 6 - col_gap) // 2

    grid = RichTable.grid(padding=(1, col_gap))
    grid.add_column(width=col_width)
    grid.add_column(width=col_width)

    for i in range(0, len(sections), 2):
        left = sections[i]
        right = sections[i + 1] if i + 1 < len(sections) else RichText()
        grid.add_row(left, right)

    panel = RichPanel(
        grid,
        title="[bold]Memory Bandwidth Guided Analysis[/bold]",
        border_style="indian_red",
        width=panel_width,
        padding=(1, 2),
    )

    buf = StringIO()
    console = RichConsole(
        file=buf,
        force_terminal=True,
        width=panel_width,
    )
    console.print(panel)
    return buf.getvalue()


def mem_chart_tables(
    args: argparse.Namespace,
    runs: dict[str, Any],
    panel_id: int,
    panel: dict[str, Any],
    profiling_config: dict[str, Any],
) -> list[int]:
    """Ids of the tables of a panel that show_all draws as the memory chart.

    Empty when the panel draws no chart.
    """
    gpu_arch = _gpu_arch(runs)
    if not _draws_mem_chart(args, runs, gpu_arch, panel_id):
        return []
    filter_panel_ids = selected_panel_ids(
        profiling_config.get("filter_blocks", []), gpu_arch
    )
    return [
        table_config["id"]
        for data_source in panel["data source"]
        for table_config in data_source.values()
        if _table_in_every_run(runs, table_config)
        and not _hidden_by_profiling_filter(
            args, panel_id, table_config, filter_panel_ids
        )
    ]


def mem_chart_values(
    dfs: dict[int, pd.DataFrame], table_ids: Iterable[int]
) -> dict[str, Any]:
    """Metric library id -> value of the given memory chart tables.

    Values are as evaluated, not rounded to --decimal: the chart rounds each one
    once, for display.
    """
    values: dict[str, Any] = {}
    for table_id in table_ids:
        table_df = dfs[table_id]
        if (
            not table_df.empty
            and "Metric_ID" in table_df.columns
            and "Value" in table_df.columns
        ):
            values.update(zip(table_df["Metric_ID"], table_df["Value"]))
    return values


def _gpu_arch(runs: dict[str, Any]) -> Optional[str]:
    """GPU architecture of the first run, or None without system info."""
    first_run = next(iter(runs.values()))
    return (
        first_run.sys_info.iloc[0]["gpu_arch"]
        if hasattr(first_run, "sys_info") and not first_run.sys_info.empty
        else None
    )


def _table_in_every_run(runs: dict[str, Any], table_config: dict[str, Any]) -> bool:
    """True when build_dfs kept the table in every run, so no -b dropped it."""
    return all(table_config["id"] in run.dfs for run in runs.values())


def _hidden_by_profiling_filter(
    args: argparse.Namespace,
    panel_id: int,
    table_config: dict[str, Any],
    filter_panel_ids: Container[int],
) -> bool:
    """True for a table the profile's block filter left out.

    An analyze -b replaces that filter, and panels up to 100 are always shown.
    """
    return bool(
        not args.filter_metrics
        and filter_panel_ids
        and table_config["id"] not in filter_panel_ids
        and panel_id not in filter_panel_ids
        and panel_id > 100
    )


def _draws_mem_chart(
    args: argparse.Namespace,
    runs: dict[str, Any],
    gpu_arch: Optional[str],
    panel_id: int,
) -> bool:
    """True when the panel's tables are drawn as the memory chart, not as tables."""
    return (
        panel_id == MEMORY_CHART_PANEL_ID
        and not args.debug_table_view
        and len(runs) == 1
        and Layouts.for_arch(gpu_arch) is not None
    )


def show_all(
    args: argparse.Namespace,
    runs: dict[str, Any],
    arch_configs: schema.ArchConfig,
    output: Optional[TextIO],
    profiling_config: dict[str, Any],
) -> None:
    """
    Show all panels with their data in plain text mode.
    """
    comparable_columns = parser.build_comparable_columns(args.time_unit)

    first_run = next(iter(runs.values()))
    gpu_arch = (
        first_run.sys_info.iloc[0]["gpu_arch"]
        if hasattr(first_run, "sys_info") and not first_run.sys_info.empty
        else None
    )
    filter_panel_ids = selected_panel_ids(
        profiling_config.get("filter_blocks", []), gpu_arch
    )

    # Check for valid roofline data once (used to skip roofline tables in the loop)
    has_valid_roofline = any(
        hasattr(workload, "roofline_peaks") and not workload.roofline_peaks.empty
        for workload in runs.values()
    )
    roofline_warning_shown = False

    # True if roofline (block 4) is in the active filter
    # or no filter is applied
    roofline_in_filter = (
        selects_roofline(args.filter_metrics, gpu_arch)
        if args.filter_metrics
        else (not filter_panel_ids or ROOFLINE_PANEL_ID in filter_panel_ids)
    )

    for panel_id, panel in arch_configs.panel_configs.items():
        # The roofline panel has its own per-kernel layout.
        # With --debug-table-view, tables 401/402 render as normal tables.
        if panel_id == ROOFLINE_PANEL_ID and not args.debug_table_view:
            show_roofline(args, runs, output, gpu_arch)

        panel_content = ""  # store content of all data_source from one panel
        # The memory chart draws these tables as one chart, not as tables
        mem_chart_ids = mem_chart_tables(args, runs, panel_id, panel, profiling_config)
        mem_chart_data = mem_chart_values(first_run.dfs, mem_chart_ids)

        for data_source in panel["data source"]:
            for table_type, table_config in data_source.items():
                # Skip tables that were filtered out at build_dfs time
                # (e.g. analyze-mode -b dropped this block). In baseline mode
                # require the table in every run so per-run dfs[id] lookups
                # downstream stay safe.
                if not all(table_config["id"] in run.dfs for run in runs.values()):
                    continue
                if table_config["id"] in mem_chart_ids:
                    continue

                # Emit warnings for roofline tables (401, 402)
                # if roofline data is invalid
                if table_config["id"] in [401, 402] and not has_valid_roofline:
                    if not roofline_warning_shown and roofline_in_filter:
                        console_warning(
                            "Roofline",
                            "Not showing roofline table due to invalid roofline data",
                        )
                        roofline_warning_shown = True

                # Block-filter logic:
                # - If analysis used -b/--block, ignore profiling block filters
                # - If profiling had block filters, only show selected tables/panels
                # - Always show panels with id <= 100
                if (
                    not args.filter_metrics
                    and filter_panel_ids
                    and table_config["id"] not in filter_panel_ids
                    and panel_id not in filter_panel_ids
                    and panel_id > 100
                ):
                    table_id_str = format_table_id(table_config["id"])

                    console_log(
                        f"Not showing table not selected during profiling: "
                        f"{table_id_str} {table_config['title']}"
                    )
                    continue

                # Metrics baseline comparison mode: only show common metrics across runs
                # We cannot guarantee that all runs have the same metrics.
                if (
                    table_type == "metric_table"
                    and "Metric" in table_config["header"].values()
                    and len(runs) > 1
                ):
                    # Find common metrics across all runs
                    common_metrics: set[str] = set()
                    for run_data in runs.values():
                        run_metrics = set(run_data.dfs[table_config["id"]]["Metric"])
                        common_metrics = (
                            run_metrics
                            if not common_metrics
                            else common_metrics & run_metrics
                        )

                    # Apply common metrics across all runs
                    # Reindex all runs based on first run
                    initial_index = None
                    for run_data in runs.values():
                        run_data.dfs[table_config["id"]] = run_data.dfs[
                            table_config["id"]
                        ].loc[lambda df: df["Metric"].isin(common_metrics)]
                        if initial_index is None:
                            initial_index = run_data.dfs[table_config["id"]].index
                        else:
                            run_data.dfs[table_config["id"]].index = initial_index

                # One run shows bandwidth in readable units such as MB/s. A
                # comparison of runs keeps GB/s so that every run shows the same
                # unit and the values compare directly.
                scale_bandwidth = len(runs) == 1
                processed_df = process_table_data(
                    args,
                    runs,
                    table_config,
                    table_type,
                    comparable_columns,
                    scale_bandwidth=scale_bandwidth,
                )

                if processed_df.empty:
                    continue

                panel_content += format_table_output(
                    args,
                    table_config,
                    processed_df,
                    table_type,
                    runs,
                )

        # Emit the merged memory chart for the panel.
        if mem_chart_data:
            heading = f"{panel_id // 100}. Memory Chart"
            membw_result = getattr(first_run, "membw_result", None)
            chart_output = plot_mem_chart(
                mem_chart_data,
                chart_title=heading,
                gpu_arch=gpu_arch,
                units=panel_units(panel, MetricIdMap.for_arch(gpu_arch)),
                membw=membw_result,
            )
            panel_content += chart_output + "\n"
            if membw_result is not None:
                panel_content += _render_membw_guidance(
                    membw_result,
                    chart_width=_max_line_width(chart_output),
                )
            panel_content += saved_report_text(
                (workload.mem_chart_html_path for workload in runs.values()),
                "memory chart",
            )

        # Roofline printing is handled separately above in show_roofline.
        # With --debug-table-view, roofline tables (401/402) render as normal tables.
        if panel_content and (
            table_config["id"] not in [401, 402] or args.debug_table_view
        ):
            if not hasattr(output, "isatty") or not output.isatty():
                panel_content = strip_ansi(panel_content)
            # The memory chart carries its own heading
            if mem_chart_data:
                print(panel_content, file=output)
            else:
                print(f"\n{'-' * 80}", file=output)
                print(f"{panel_id // 100}. {panel['title']}", file=output)
                if panel_id == ROOFLINE_PANEL_ID:
                    _print_roofline_html_path(runs, output)
                print(panel_content, file=output)

    show_pc_sampling(args, first_run, output)


def show_pc_sampling(
    args: argparse.Namespace, workload: schema.Workload, output: Optional[TextIO]
) -> None:
    """Show the PC sampling table of a workload profiled with --pc-sampling."""
    if workload.pc_sampling.empty:
        return
    content = (
        f"{PC_SAMPLING_STALL_REASON_REFERENCE}\n"
        + get_table_string(workload.pc_sampling, decimal=args.debug_table_decimal)
        + "\n"
    )
    if not hasattr(output, "isatty") or not output.isatty():
        content = strip_ansi(content)
    print(f"\n{'-' * 80}", file=output)
    print("PC Sampling", file=output)
    print(content, file=output)


def show_kernel_stats(
    args: argparse.Namespace,
    runs: dict[str, Any],
    arch_configs: schema.ArchConfig,
    output: Optional[TextIO],
) -> None:
    """
    Show the kernels and dispatches from "Top Stats" section.
    """

    for panel_id, panel in arch_configs.panel_configs.items():
        for data_source in panel["data source"]:
            for table_type, table_config in data_source.items():
                for run, data in runs.items():
                    if table_config["id"] not in data.dfs:
                        continue
                    single_df = data.dfs[table_config["id"]]
                    # NB:
                    #   For pmc_kernel_top.csv, have to sort here if not
                    #   sorted when load_table_data.
                    if table_config["id"] == 1:
                        print(f"\n{'-' * 80}", file=output)
                        print(
                            "Detected Kernels (sorted descending by duration)",
                            file=output,
                        )
                        display_df = pd.DataFrame()
                        display_df = pd.concat(
                            [display_df, single_df["Kernel_Name"]], axis=1
                        )
                        print(
                            get_table_string(
                                display_df,
                                transpose=False,
                                decimal=args.debug_table_decimal,
                            ),
                            file=output,
                        )

                    if table_config["id"] == 2:
                        print(f"\n{'-' * 80}", file=output)
                        print("Dispatch list", file=output)
                        print(
                            get_table_string(
                                single_df,
                                transpose=False,
                                decimal=args.debug_table_decimal,
                            ),
                            file=output,
                        )
