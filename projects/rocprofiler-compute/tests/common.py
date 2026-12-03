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
from typing import Dict, Set
from unittest.mock import Mock

import pandas as pd

import config
from membw_analysis.models import BottleneckNode, MemBwAnalysisResult, SupportingMetric
from memory_chart.loader import Layouts, PanelConfigs
from memory_chart.render import plot_mem_chart
from memory_chart.units import display_unit, panel_units
from utils import csv_compression
from utils.utils_common import strip_ansi

ROOT = os.path.dirname(os.path.dirname(__file__))
src_candidate = os.path.join(ROOT, "src")
SRC = src_candidate if os.path.isdir(src_candidate) else ROOT
if SRC not in sys.path:
    sys.path.insert(0, SRC)

MEMORY_CHART_TITLE = "3. Memory Chart (Normalization: per_kernel)"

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
    """Analysis-config archs that have a memory chart panel."""
    return sorted(
        path.name
        for path in config.analysis_configs_dir.iterdir()
        if path.is_dir()
        and path.name.startswith("gfx")
        and PanelConfigs.for_arch(path.name)
    )


def memory_chart_layout_data(arch: str) -> dict:
    """The parsed layout file of an arch's memory chart."""
    return json.loads(Layouts.for_arch(arch).path.read_text(encoding="utf-8"))


def memory_chart_values(arch: str) -> Dict[str, float]:
    """A distinct, plausible value for every memory chart metric of an arch."""
    values = {}
    for metric_id, unit in panel_units(PanelConfigs.for_arch(arch)).items():
        seed = zlib.crc32(metric_id.encode()) % 97
        kind = display_unit(unit).kind
        if kind == "percent":
            values[metric_id] = 1.5 + seed
        elif kind == "bandwidth":
            values[metric_id] = (seed + 1) * 4.25e9
        else:
            values[metric_id] = seed + 2.0
    return values


def memory_chart_text(arch, values=None, membw=None) -> str:
    """Plain-text terminal chart for an analysis-config arch (a trailing x, as in
    gfx115x, stands for the GPU family), by default with memory_chart_values."""
    if values is None:
        values = memory_chart_values(arch)
    units = panel_units(PanelConfigs.for_arch(arch))
    return strip_ansi(
        plot_mem_chart(
            values,
            chart_title=MEMORY_CHART_TITLE,
            gpu_arch=arch,
            units=units,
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
