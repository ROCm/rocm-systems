# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import copy
import gzip
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
import zlib
from pathlib import Path
from threading import Thread
from typing import Dict, List, Optional, Set
from unittest.mock import Mock

import pandas as pd

import config
from membw_analysis.models import BottleneckNode, MemBwAnalysisResult, SupportingMetric
from memory_chart.loader import Layouts
from memory_chart.render import plot_mem_chart
from memory_chart.units import display_unit, panel_units
from rocprof_compute_soc.metric_library import loader
from rocprof_compute_soc.metric_views.analysis_views import arch_panel_configs
from rocprof_compute_soc.metric_views.loader import BUILT_IN_VIEWS, MetricIdMap
from utils import csv_compression
from utils.utils_common import MEMORY_CHART_PANEL_ID, canonical_config_arch, strip_ansi

ROOT = os.path.dirname(os.path.dirname(__file__))
src_candidate = os.path.join(ROOT, "src")
SRC = src_candidate if os.path.isdir(src_candidate) else ROOT
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# Representative metric values for a UTCL1-stall + HBM-BW-bound workload
UTCL1_HBM_WORKLOAD = {
    "L1 Cache - TA stalled by TCP (aggregated)": 22.4,
    "L1 Cache - TCP stalled by UTCL1": 18.7,
    "L1 Cache - TCP stalled by UTCL2": 1.2,
    "L1 Cache - TCP stalled by TD": 0.5,
    "L1 Cache - TCP stalled by L2": 2.1,
    "L1 Cache - VMEM stalled by L1 Cache": 3.0,
    "L2 Back Pressure Indicator": 5.0,
    "L2 Memory BW Bound - Combined Credit Pressure": 15.0,
    "L2 Memory BW Bound - Read Credit Pressure": 12.0,
    "L2 Memory BW Bound - Write Credit Pressure": 3.0,
    "L2 Internal Resource Pressure - Latency FIFO": 2.0,
    "L2 Internal Resource Pressure - Source FIFO": 1.0,
    "L2 Cache Efficiency": 80.0,
    "L2 Remote Access Pressure (GMI)": 0.5,
    "EA IO BW Bound - Combined": 0.0,
    "EA Write Backpressure": 1.0,
    "EA HBM Atomic Pressure": 0.5,
}

SINGLE_PASS_SET = "launch_stats"
MEMORY_CHART_TITLE = "3. Memory Chart"

# Made-up metric views of one arch for the -b tests. toy.flops is in Speed of Light
# (2.1.1) and Roofline (4.1.1), toy.busy in Speed of Light (2.1.0) and Compute
# (11.1.0), toy.hit in Per Channel (18.1.0) and Memory Bandwidth Analysis (30.1.1),
# and table 18.2 repeats its metric toy.chan_rd for each channel.
_TOY_HEADER = {"metric": "Metric", "avg": "Avg", "unit": "Unit"}
TOY_VIEWS = {
    200: {
        "view": "Speed of Light",
        "alias": "sol",
        "tables": [
            {
                "title": "Speed of Light",
                "header": _TOY_HEADER,
                "metrics": [{"metric": "toy.busy"}, {"metric": "toy.flops"}],
            }
        ],
    },
    400: {
        "view": "Roofline",
        "alias": "roof",
        "tables": [
            {
                "title": "Roofline Rates",
                "header": _TOY_HEADER,
                "metrics": [{"metric": "toy.bw"}, {"metric": "toy.flops"}],
            }
        ],
    },
    1100: {
        "view": "Compute",
        "alias": "cu",
        "tables": [
            {
                "title": "Pipeline",
                "header": _TOY_HEADER,
                "metrics": [{"metric": "toy.busy"}],
            },
            {
                "title": "Per Unit",
                "header": _TOY_HEADER,
                "metrics": [{"metric": "toy.unit_avg"}, {"metric": "toy.unit_max"}],
            },
        ],
    },
    1800: {
        "view": "Per Channel",
        "alias": "per_channel",
        "tables": [
            {
                "title": "Aggregate",
                "header": _TOY_HEADER,
                "metrics": [{"metric": "toy.hit"}],
            },
            {
                "title": "Read Requests per Channel",
                "header": {"metric": "Metric", "expr": "Expression"},
                "placeholder_range": {"::_1": "$total_l2_chan"},
                "metrics": [{"metric": "toy.chan_rd", "label": "Channel ::_1"}],
            },
        ],
    },
    3000: {
        "view": "Memory Bandwidth Analysis",
        "alias": "membw",
        "tables": [
            {
                "title": "Stalls",
                "header": _TOY_HEADER,
                "metrics": [{"metric": "toy.stall"}, {"metric": "toy.hit"}],
            }
        ],
    },
}


def use_views(monkeypatch, views: dict, arch: str = "gfx942") -> None:
    """Make the metric id lookups of arch read views."""
    key = (canonical_config_arch(arch), config.metric_views_dir)
    monkeypatch.setattr(MetricIdMap, "_by_arch", {key: MetricIdMap(views)})


def use_toy_views(monkeypatch, arch: str = "gfx942") -> None:
    """Make the metric id lookups of arch read TOY_VIEWS."""
    use_views(monkeypatch, with_built_in_views(TOY_VIEWS), arch)


def use_toy_memory_chart_view(monkeypatch, arch: str, *metric_ids: str) -> None:
    """Make the metric id lookups of arch read a memory chart metric view whose
    metrics 3.1.0, 3.1.1 and so on are metric_ids."""
    view = {
        "view": "Memory Chart",
        "tables": [
            {
                "title": "Memory Chart",
                "header": {"metric": "Metric", "value": "Value", "unit": "Unit"},
                "metrics": [{"metric": metric_id} for metric_id in metric_ids],
            }
        ],
    }
    use_views(monkeypatch, with_built_in_views({300: view}), arch)


def with_built_in_views(views: dict) -> dict:
    """Return views with the built-in views that load_views() adds, sorted by panel
    id."""
    return dict(sorted({**copy.deepcopy(BUILT_IN_VIEWS), **views}.items()))


def embedded_model(document: str, model_id: str) -> dict:
    """The JSON model an HTML report embeds under *model_id*."""
    match = re.search(
        rf'<script id="{model_id}" type="application/json">(.*?)</script>',
        document,
        re.DOTALL,
    )
    assert match is not None
    return json.loads(match.group(1))


def memory_chart_archs() -> list[str]:
    """Metric library archs whose views have a memory chart panel."""
    return sorted(
        arch
        for arch in loader.METRIC_LIBRARY_PARENT_ARCH
        if MemoryChartPanels.for_arch(arch)
    )


def memory_chart_layout_data(arch: str) -> dict:
    """The parsed layout file of an arch's memory chart."""
    return json.loads(Layouts.for_arch(arch).path.read_text(encoding="utf-8"))


def memory_chart_units(arch: str) -> dict[str, str]:
    """The unit of each memory chart metric of an arch, by metric library id."""
    return panel_units(MemoryChartPanels.for_arch(arch), MetricIdMap.for_arch(arch))


def memory_chart_values(arch: str) -> Dict[str, float]:
    """A distinct, plausible value for every memory chart metric of an arch."""
    values = {}
    for metric_id, unit in memory_chart_units(arch).items():
        seed = zlib.crc32(metric_id.encode()) % 97
        kind = display_unit(unit).kind
        if kind == "percent":
            values[metric_id] = 1.5 + seed
        elif kind == "bandwidth":
            values[metric_id] = (seed + 1) * 4.25
        else:
            values[metric_id] = seed + 2.0
    return values


def memory_chart_text(arch, values=None, membw=None) -> str:
    """Plain-text terminal chart for a memory chart arch (a trailing x, as in
    gfx115x, stands for the GPU family), by default with memory_chart_values."""
    if values is None:
        values = memory_chart_values(arch)
    return strip_ansi(
        plot_mem_chart(
            values,
            chart_title=MEMORY_CHART_TITLE,
            gpu_arch=arch,
            units=memory_chart_units(arch),
            membw=membw,
        )
    )


def membw_panel_dfs(metric_values):
    """Build panel 3000 DataFrames from a flat metric dict."""
    table_3001_keys = [k for k in metric_values if k.startswith("L1")]
    table_3002_keys = [k for k in metric_values if k.startswith("L2")]
    table_3003_keys = [k for k in metric_values if k.startswith("EA")]

    dfs = {}
    for table_id, keys in [
        (3001, table_3001_keys),
        (3002, table_3002_keys),
        (3003, table_3003_keys),
    ]:
        if keys:
            dfs[table_id] = pd.DataFrame({
                "Metric": keys,
                "Avg": [metric_values[k] for k in keys],
                "Unit": ["Percent"] * len(keys),
            })
    return dfs


def bottleneck(
    label, level, state="active", value=18.7, children=(), guidance_id=None
) -> BottleneckNode:
    """A membw bottleneck node measured by one percentage."""
    supporting = (SupportingMetric(f"k_{label}", value, "Percent", f"{value}%"),)
    return BottleneckNode(label, label, level, state, supporting, children, guidance_id)


def membw_result(
    *nodes, guidance_blocks=(), guidance_block_ids=()
) -> MemBwAnalysisResult:
    """A full membw result with these root nodes."""
    return MemBwAnalysisResult(
        "gfx950", "full", None, nodes, guidance_blocks, guidance_block_ids
    )


def with_metric_change(data: dict, metric: str, **fields) -> dict:
    """A copy of layout *data* with *fields* set on every item and arrow whose
    metric_id is *metric*."""
    data = copy.deepcopy(data)
    items = [item for block in data["blocks"] for item in block.get("content", [])]
    for entry in (*items, *data["arrows"]):
        if entry["metric_id"] == metric:
            entry.update(fields)
    return data


def check_resource_allocation():
    """Check if CTEST resource allocation is enabled for parallel testing and set
    HIP_VISIBLE_DEVICES variable accordingly with assigned gpu index.
    """

    if "CTEST_RESOURCE_GROUP_COUNT" not in os.environ:
        return

    if "CTEST_RESOURCE_GROUP_0_GPUS" in os.environ:
        resource = os.environ["CTEST_RESOURCE_GROUP_0_GPUS"]
        # extract assigned gpu id from env var: example format -> 'id:0,slots:1'
        for item in resource.split(","):
            key, value = item.split(":")
            if key == "id":
                os.environ["HIP_VISIBLE_DEVICES"] = value
                return

    return


def check_file_pattern(pattern, file_path):
    """Check if the given pattern exists in the file.

    Callers pass compressed counter artifacts as well as plain files such as
    sysinfo.csv and profiling_config.yaml, so the reader follows the name.
    """
    if str(file_path).endswith(".gz"):
        opener = gzip.open(file_path, "rt", encoding="utf-8")
    else:
        opener = open(file_path, encoding="utf-8")
    with opener as f:
        content = f.read()
    return len(re.findall(pattern, content)) != 0


def write_gzip_csv(path, text):
    """Write text to a gzip CSV through the interface the source uses."""
    with csv_compression.open_gzip_csv_write(path) as f:
        f.write(text)
    return Path(path)


def write_result_csv(workload_dir, text, pass_index=0):
    """Write a compressed rocpd counter artifact into workload_dir."""
    return write_gzip_csv(workload_dir / f"results_pmc_perf_{pass_index}.csv.gz", text)


def get_output_dir(suffix="_output", clean_existing=True, param_id=None):
    """
    Provides a unique output directory based on the name of the calling test function
    with a suffix applied. For parametrized tests, pass param_id to ensure unique
    directory names and avoid NFS conflicts.

    Args:
        suffix (str, optional): suffix to append to output_dir.
            Defaults to "_output".
        clean_existing (bool, optional): Whether to remove existing directory if exists.
            Defaults to True.
        param_id (str, optional): Unique identifier for parametrized tests.
            When provided, appended to the directory name to ensure uniqueness.
            Defaults to None.
    """

    func_name = inspect.stack()[1].function

    param_suffix = ""
    if param_id:
        param_suffix = "_" + re.sub(r"[^\w\-]", "_", str(param_id))

    output_dir = func_name + param_suffix + suffix
    if clean_existing:
        if Path(output_dir).exists():
            shutil.rmtree(output_dir)
    return output_dir


def unique_output_param_id(prefix):
    """Return a get_output_dir param_id that no other pytest worker or run uses."""
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    return f"{prefix}_{worker}_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex}"


def clean_output_dir(cleanup, output_dir):
    """Remove output directory generated from rocprofiler-compute execution

    Args:
        cleanup (boolean): flag to enable/disable directory cleanup
        output_dir (string): name of directory to remove
    """
    if cleanup:
        if Path(output_dir).exists():
            try:
                shutil.rmtree(output_dir)
            except OSError:
                print(
                    "WARNING: shutil.rmdir(output_dir): directory may not be empty..."
                )
    return


def read_binary_file_tree(root: Path) -> dict[Path, bytes]:
    """Return binary contents keyed by each file's path relative to root."""
    return {
        file_path.relative_to(root): file_path.read_bytes()
        for file_path in root.rglob("*")
        if file_path.is_file()
    }


def _tee(pipe, sink, out) -> None:
    """Echo each line from pipe to sink while accumulating it in out."""
    with pipe:
        for line in pipe:
            print(line, end="", file=sink, flush=True)
            out.append(line)


def run_subprocess(
    command, capture_output=False, stream=False
) -> subprocess.CompletedProcess:
    """Run command in text mode and return a CompletedProcess.

    capture_output: capture stdout and stderr onto the returned object.
    stream: echo output line by line as the child produces it (requires
        capture_output); otherwise captured output is printed once at the end.
    """
    if not capture_output:
        return subprocess.run(command, text=True)

    if not stream:
        # Capture everything, then echo it in one shot after the child exits.
        process = subprocess.run(command, text=True, capture_output=True)
        if process.stdout:
            print(process.stdout, end="")
        if process.stderr:
            print(process.stderr, end="", file=sys.stderr)
        return process

    # Read each pipe on its own thread; reading serially can deadlock if one
    # fills its buffer while we block on the other.
    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    out_buf, err_buf = [], []
    # Tee to the real fds, not sys.stdout/stderr, which pytest's capsys swaps
    # for in-memory buffers that never reach the terminal.
    with os.fdopen(os.dup(1), "w", closefd=True) as real_out, os.fdopen(
        os.dup(2), "w", closefd=True
    ) as real_err:
        readers = [
            Thread(target=_tee, args=(proc.stdout, real_out, out_buf)),
            Thread(target=_tee, args=(proc.stderr, real_err, err_buf)),
        ]
        for r in readers:
            r.start()
        for r in readers:
            r.join()
        proc.wait()
    return subprocess.CompletedProcess(
        command, proc.returncode, "".join(out_buf), "".join(err_buf)
    )


def patch_console(monkeypatch, module, *names, **overrides):
    """Patch ``module.console_<name>`` with a Mock for each name; return {name: Mock}.

    Pass ``name=callable`` to substitute a specific mock (e.g. a record-and-raise
    stub for the console_error exit path).
    """
    mocks = {}
    for name in names:
        mock = overrides.get(name, Mock())
        monkeypatch.setattr(f"{module}.console_{name}", mock)
        mocks[name] = mock
    return mocks


_KERNEL_SUFFIX_RE = re.compile(r"(?:\s*(?:\[clone \.[^\]]+\]|\.kd))+\s*$")


def normalize_kernel_name(name: str) -> str:
    """Return ``name`` without trailing ``.kd`` or ``[clone ...]`` suffixes."""
    return _KERNEL_SUFFIX_RE.sub("", name).strip()


def normalize_kernel_names(names: Set[str]) -> Set[str]:
    """Return the normalized form of each name in ``names``."""
    return {normalize_kernel_name(name) for name in names}


def make_record(
    code_object_id: int,
    offset: int,
    inst_index: int,
    dispatch_id: int,
    wave_issued: bool = True,
    stall_reason: Optional[str] = None,
    inst_type: Optional[str] = None,
    exec_mask: Optional[int] = None,
    wave_cnt: Optional[int] = None,
) -> dict:
    """A stochastic sample of the rocprofiler-sdk tool results JSON."""
    snapshot = {}
    if stall_reason is not None:
        snapshot["stall_reason"] = stall_reason
    record = {
        "pc": {
            "code_object_id": code_object_id,
            "code_object_offset": offset,
        },
        "dispatch_id": dispatch_id,
        "wave_issued": wave_issued,
        "snapshot": snapshot,
    }
    if inst_type is not None:
        record["inst_type"] = inst_type
    if exec_mask is not None:
        record["exec_mask"] = exec_mask
    if wave_cnt is not None:
        record["wave_cnt"] = wave_cnt
    return {"inst_index": inst_index, "record": record}


def make_host_trap_record(
    code_object_id: int,
    offset: int,
    inst_index: int,
    dispatch_id: int,
    exec_mask: Optional[int] = None,
    wave_cnt: Optional[int] = None,
) -> dict:
    """A host trap sample, which has no wave_issued and no snapshot."""
    record = {
        "pc": {
            "code_object_id": code_object_id,
            "code_object_offset": offset,
        },
        "dispatch_id": dispatch_id,
    }
    if exec_mask is not None:
        record["exec_mask"] = exec_mask
    if wave_cnt is not None:
        record["wave_cnt"] = wave_cnt
    return {
        "inst_index": inst_index,
        "record": record,
    }


def make_dispatch(
    dispatch_id: int,
    kernel_id: int,
    agent_handle: int = 1,
    start: int = 0,
    end: int = 0,
) -> dict:
    """A kernel_dispatch buffer record mapping a dispatch to a kernel."""
    return {
        "start_timestamp": start,
        "end_timestamp": end,
        "dispatch_info": {
            "dispatch_id": dispatch_id,
            "kernel_id": kernel_id,
            "agent_id": {"handle": agent_handle},
        },
    }


def make_kernel_symbol(
    kernel_id: int,
    code_object_id: int,
    formatted_kernel_name: str,
) -> dict:
    """A kernel_symbols entry mapping kernel/code-object ids to a name."""
    return {
        "kernel_id": kernel_id,
        "code_object_id": code_object_id,
        "kernel_name": f"{formatted_kernel_name}.kd",
        "formatted_kernel_name": formatted_kernel_name,
        "truncated_kernel_name": formatted_kernel_name,
    }


def make_agent(handle: int, node_id: int, agent_type: int) -> dict:
    """An agents entry (type 1 == CPU, type 2 == GPU)."""
    return {"id": {"handle": handle}, "type": agent_type, "node_id": node_id}


def make_code_object(
    code_object_id: int,
    load_base: int = 0,
) -> dict:
    """A code_objects catalog entry carrying load_base."""
    return {"code_object_id": code_object_id, "load_base": load_base}


def make_tool_data(
    stochastic: Optional[list] = None,
    host_trap: Optional[list] = None,
    instructions: Optional[list] = None,
    comments: Optional[list] = None,
    kernel_symbols: Optional[list] = None,
    kernel_dispatch: Optional[list] = None,
    agents: Optional[list] = None,
    code_objects: Optional[list] = None,
    pid: Optional[int] = 42,
) -> dict:
    """Build one process record of the rocprofiler-sdk tool results JSON."""
    return {
        "metadata": {"pid": pid},
        "buffer_records": {
            "pc_sample_stochastic": stochastic if stochastic is not None else [],
            "pc_sample_host_trap": host_trap if host_trap is not None else [],
            "kernel_dispatch": kernel_dispatch if kernel_dispatch is not None else [],
        },
        "strings": {
            "pc_sample_instructions": (
                instructions if instructions is not None else []
            ),
            "pc_sample_comments": comments if comments is not None else [],
        },
        "kernel_symbols": kernel_symbols if kernel_symbols is not None else [],
        "agents": agents if agents is not None else [],
        "code_objects": code_objects if code_objects is not None else [],
    }


def make_multiprocess_dispatch_tool_data() -> List[Dict]:
    """Build colliding process-local dispatch IDs for one shared kernel."""
    first_tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(100, 5, "vecCopy")],
        kernel_dispatch=[
            make_dispatch(0, 100, start=10, end=20),
            make_dispatch(1, 100, start=30, end=50),
        ],
        pid=101,
    )
    second_tool_data = make_tool_data(
        kernel_symbols=[make_kernel_symbol(200, 7, "vecCopy")],
        kernel_dispatch=[make_dispatch(0, 200, start=60, end=90)],
        pid=202,
    )
    return [first_tool_data, second_tool_data]


class MemoryChartPanels:
    """The memory chart panel config of each arch, built once from its metric views
    and metric library."""

    _by_arch = {}

    @classmethod
    def for_arch(cls, arch):
        """Return the memory chart panel config of arch, or None if its views have no
        memory chart."""
        if arch not in cls._by_arch:
            cls._by_arch[arch] = arch_panel_configs(arch).get(MEMORY_CHART_PANEL_ID)
        return cls._by_arch[arch]
