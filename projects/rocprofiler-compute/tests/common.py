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
from pathlib import Path
from threading import Thread
from typing import Set
from unittest.mock import Mock

import config
from memory_chart.loader import Layouts, PanelConfigs
from rocprof_compute_soc.metric_library import loader
from utils import csv_compression
from utils.utils_common import ViewRowIndex, canonical_config_arch, views_from_files

ROOT = os.path.dirname(os.path.dirname(__file__))
src_candidate = os.path.join(ROOT, "src")
SRC = src_candidate if os.path.isdir(src_candidate) else ROOT
if SRC not in sys.path:
    sys.path.insert(0, SRC)

SINGLE_PASS_SET = "launch_stats"

# Made-up view files of one arch for the -b id tests. toy.flops is in Speed of Light
# (2.1.1) and Roofline (4.1.1), toy.busy in Speed of Light (2.1.0) and Compute (11.1.0),
# row 11.2.0 shows a metric per column, and table 18.2 repeats its row per channel
# with a metric per column but none in its PCIe column.
_TOY_HEADER = {"metric": "Metric", "avg": "Avg", "unit": "Unit"}
TOY_VIEW_FILES = {
    Path("0200_speed_of_light.yaml"): {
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
    Path("0400_roofline.yaml"): {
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
    Path("1100_compute.yaml"): {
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
                "header": {"metric": "Metric", "avg": "Avg", "max": "Max"},
                "metrics": [
                    {
                        "label": "Unit 0",
                        "columns": {"avg": "toy.unit_avg", "max": "toy.unit_max"},
                    }
                ],
            },
        ],
    },
    Path("1800_per_channel.yaml"): {
        "view": "Per Channel",
        "alias": "per_channel",
        "tables": [
            {
                "title": "Aggregate",
                "header": _TOY_HEADER,
                "metrics": [{"metric": "toy.hit"}],
            },
            {
                "title": "Requests per Channel",
                "header": {
                    "metric": "Metric",
                    "read": "Read",
                    "write": "Write",
                    "pcie": "PCIe",
                },
                "placeholder_range": {"::_1": "$total_l2_chan"},
                "metrics": [
                    {
                        "label": "Channel ::_1",
                        "columns": {
                            "read": "toy.chan_rd",
                            "write": "toy.chan_wr",
                            "pcie": None,
                        },
                    }
                ],
            },
        ],
    },
    Path("3000_memory_bandwidth.yaml"): {
        "view": "Memory Bandwidth Analysis",
        "alias": "membw",
        "tables": [
            {
                "title": "Stalls",
                "header": _TOY_HEADER,
                "metrics": [{"metric": "toy.stall"}],
            }
        ],
    },
}


def use_views(monkeypatch, views: dict, arch: str = "gfx942") -> None:
    """Make the -b id lookups of arch read views."""
    key = (canonical_config_arch(arch), config.analysis_views_dir)
    monkeypatch.setattr(ViewRowIndex, "_by_arch", {key: ViewRowIndex(views)})


def use_toy_views(monkeypatch, arch: str = "gfx942") -> None:
    """Make the -b id lookups of arch read TOY_VIEW_FILES."""
    use_views(monkeypatch, views_from_files(TOY_VIEW_FILES), arch)


def use_toy_memory_chart_view(monkeypatch, arch: str, *metric_ids: str) -> None:
    """Make the view row lookups of arch read a memory chart view whose rows 3.1.0,
    3.1.1, ... show metric_ids."""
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
    views = views_from_files({Path("0300_memory_chart.yaml"): view})
    use_views(monkeypatch, views, arch)


SUPPORTED_ARCHS = {
    "gfx908": {"mi100": ["MI100"]},
    "gfx90a": {"mi200": ["MI210", "MI250", "MI250X"]},
    "gfx942": {"mi300": ["MI300A_A1", "MI300X_A1"]},
    "gfx950": {"mi350": ["MI350"]},
    "gfx1150": {"rdna35_point_1": ["RDNA35_POINT_1"]},
    "gfx1151": {"rdna35_halo": ["RDNA35_HALO"]},
    "gfx1152": {"rdna35_point_2": ["RDNA35_POINT_2"]},
    "gfx1153": {"rdna35_gorgon_point": ["RDNA35_GORGON_POINT"]},
    "gfx1200": {"navi44_1": ["NAVI44_1"], "navi44_2": ["NAVI44_2"]},
    "gfx1201": {"navi48_1": ["NAVI48_1"], "navi48_2": ["NAVI48_2"]},
    "gfx1250": {"gfx1250_series": ["gfx1250"]},
}


def memory_chart_archs() -> list[str]:
    """Metric library archs whose views have a memory chart panel."""
    return sorted(
        arch
        for arch in loader.METRIC_LIBRARY_PARENT_ARCH
        if PanelConfigs.for_arch(arch)
    )


def memory_chart_layout_data(arch: str) -> dict:
    """The parsed layout file of an arch's memory chart."""
    return json.loads(Layouts.for_arch(arch).path.read_text(encoding="utf-8"))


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
