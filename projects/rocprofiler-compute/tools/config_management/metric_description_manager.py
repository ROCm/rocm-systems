# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Write the metric description files of an arch from its views and metric library.

The staging file (metric_descriptions/<arch>.yaml) holds each metric's library text
(plain), the text the docs show (rst) and its unit. An rst that differs from plain was
edited by hand, and a sync keeps it. The docs file
(docs/data/metrics/<arch>_metrics.yaml) gets only rst and unit.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import yaml
from ruamel.yaml import YAML

from rocprof_compute_soc.metric_library.loader import (
    MetricLibrary,
    default_metric_library_dir,
)
from rocprof_compute_soc.metric_views.loader import load_views, metric_details

STAGING_DIR = Path(__file__).resolve().parent / "metric_descriptions"
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs" / "data" / "metrics"
# Writes the description files with their quotes and without wrapping long lines.
ROUND_TRIP_YAML = YAML(typ="rt")
ROUND_TRIP_YAML.preserve_quotes = True
ROUND_TRIP_YAML.width = 4096
ROUND_TRIP_YAML.indent(mapping=2, sequence=2, offset=0)

# The docs section of each table, by the table id that analyze shows. The docs leave
# out the tables not listed.
CDNA_SECTIONS: Dict[str, str] = {
    "2.1": "GPU Speed-of-Light",
    "2.2": "Compute Throughput",
    "2.3": "Memory Throughput",
    "3.1": "Memory chart",
    "4.1": "Roofline Performance Rates",
    "4.2": "Roofline Plot Points",
    "5.1": "Command processor fetcher (CPF)",
    "5.2": "Command processor packet processor (CPC)",
    "6.1": "Workgroup manager utilizations",
    "6.2": "Workgroup Manager - Resource Allocation",
    "7.1": "Wavefront launch stats",
    "7.2": "Wavefront runtime stats",
    "10.1": "Overall instruction mix",
    "10.2": "VALU arithmetic instruction mix",
    "10.4": "Matrix instruction mix",
    "11.1": "Compute Speed-of-Light",
    "11.2": "Pipeline statistics",
    "11.3": "Arithmetic operations",
    "12.1": "LDS Speed-of-Light",
    "12.2": "LDS Statistics",
    "13.1": "L1I Speed-of-Light",
    "13.2": "L1I cache accesses",
    "13.3": "L1I <-> L2 interface",
    "14.1": "Scalar L1D Speed-of-Light",
    "14.2": "Scalar L1D cache accesses",
    "14.3": "Scalar L1D Cache - L2 Interface",
    "15.1": "Busy / stall metrics",
    "15.2": "Instruction counts",
    "15.3": "Spill / stack metrics",
    "15.4": "Vector L1 data-return path or Texture Data (TD)",
    "16.1": "vL1D Speed-of-Light",
    "16.2": "vL1D cache stall metrics",
    "16.3": "vL1D cache access metrics",
    "16.5": "L1 Unified Translation Cache (UTCL1)",
    "17.1": "L2 Speed-of-Light",
    "17.2": "L2-Fabric interface metrics",
    "17.3": "L2 cache accesses",
    "17.5": "L2 - Fabric Interface stalls",
    "17.6": "L2 - Fabric interface detailed metrics",
}
GFX115X_SECTIONS: Dict[str, str] = {
    "2.1": "GPU Speed-of-Light",
    "2.2": "Compute Throughput",
    "2.3": "Memory Throughput",
    "3.1": "Memory chart - Instruction Cache",
    "3.2": "Memory chart - Scalar Data Cache",
    "3.3": "Memory chart - TCP Cache",
    "3.4": "Memory chart - LDS (Local Data Share)",
    "3.5": "Memory chart - TCP-GL1 Interface",
    "3.6": "Memory chart - GL1 Cache",
    "3.7": "Memory chart - GL1-GL2 Interface",
    "3.8": "Memory chart - GL2 Cache",
    "3.9": "Memory chart - GCEA to System Memory",
    "3.10": "Memory chart - Workgroup Processors (WGPs)",
    "4.1": "Roofline Performance Rates",
    "4.2": "Roofline Plot Points",
    "5.1": "CPC Utilization",
    "5.2": "CPC Interface Utilization",
    "5.3": "MEC Stall Cycles",
    "5.4": "CPC Memory Requests",
    "5.5": "MEC Instruction Cache",
    "6.1": "SPI Utilization",
    "6.2": "Wave Dispatch Statistics",
    "7.1": "WGP Utilization",
    "7.2": "Wavefront Launch Stats",
    "7.3": "Wave Dispatch",
    "7.4": "Wave Life",
    "7.5": "Wave Instruction Mix",
    "7.6": "VMEM Instruction Mix",
    "7.7": "LDS Instruction Mix",
    "7.8": "Wait State Analysis",
    "7.9": "Instruction Cache",
    "7.10": "Scalar Data Cache",
    "9.1": "GL0 Utilization",
    "9.2": "GL0 Request Statistics",
    "9.3": "GL0 Cache Performance",
    "9.4": "GL0-GL1 Interface",
    "9.5": "GL0 Stalls",
    "11.1": "GL1 Cache Utilization",
    "11.2": "GL1 Cache Request Statistics",
    "11.3": "GL1 Cache Performance",
    "11.4": "GL1-GL2 Interface",
    "11.5": "GL1 Cache Stalls",
    "13.1": "GL2 Cache Performance",
    "13.2": "GL2 Cache Request Statistics",
    "13.3": "GL2 Cache Bandwidth",
    "14.1": "DRAM Read Interface",
    "14.2": "DRAM Write Interface",
    "14.3": "System Arbiter (SARB)",
    "14.4": "Return Interface",
    "17.1": "GPU Utilization",
    "17.2": "Shader Engine Utilization",
}
GFX110X_SECTIONS: Dict[str, str] = {
    **GFX115X_SECTIONS,
    # Discrete gfx110x dGPUs expose VRAM on the GCEA path. gfx1103 Ryzen APUs
    # share this section map for docs, but use the gfx115x system-memory chart.
    "3.9": "Memory chart - GCEA to VRAM",
}

GFX120X_SECTIONS: Dict[str, str] = {
    "2.1": "GPU Speed-of-Light",
    "2.2": "Compute Throughput",
    "2.3": "Memory Throughput",
    "3.1": "Memory chart - Instruction Cache",
    "3.2": "Memory chart - Scalar Data Cache",
    "3.3": "Memory chart - GL0 Cache (Vector L0)",
    "3.4": "Memory chart - LDS (Local Data Share)",
    "3.5": "Memory chart - GL2 Cache (L2)",
    "3.6": "Memory chart - L2 to Memory",
    "3.7": "Memory chart - Workgroup Processors (WGPs)",
    "4.1": "Roofline Performance Rates",
    "4.2": "Roofline Plot Points",
    "6.1": "Wave Dispatch Statistics",
    "7.1": "WGP Utilization",
    "7.2": "WGP Wavefront Launch Stats",
    "7.3": "WGP Wavefront Dispatch",
    "7.4": "WGP Wavefront Life",
    "7.5": "WGP Wavefront Instruction Mix",
    "7.6": "WGP VMEM Instruction Mix",
    "7.7": "WGP LDS Instruction Mix",
    "7.8": "WGP VALU Instruction Mix",
    "7.9": "WGP WMMA Instruction FLOPs and IOPs Counting",
    "7.10": "WGP Instruction Cache",
    "7.11": "WGP Scalar Data Cache",
    "9.1": "GL0 Request Statistics",
    "9.2": "GL0 Cache Performance",
    "9.3": "GL0 Stalls",
    "11.1": "GL1 Cache Request Statistics",
    "13.1": "GL2 Cache Request Statistics",
    "13.2": "GL2 Cache Performance",
    "17.1": "GRBM Metrics",
}
GFX1250_SECTIONS: Dict[str, str] = {
    "2.1": "GPU Speed-of-Light",
    "2.2": "Compute Throughput",
    "2.3": "Memory Throughput",
    "3.1": "Memory chart - Instruction Cache",
    "3.2": "Memory chart - Scalar Data Cache",
    "3.3": "Memory chart - GL0 Cache (Vector L0)",
    "3.4": "Memory chart - LDS (Local Data Share)",
    "3.5": "Memory chart - GL0-GL1 Interface",
    "3.6": "Memory chart - GLARB (GL1-GL2 Arbiter)",
    "3.7": "Memory chart - GL2 Cache (L2)",
    "3.8": "Memory chart - EA to HBM",
    "3.9": "Memory chart - Workgroup Processors (WGPs)",
    "4.1": "Roofline Performance Rates",
    "4.2": "Roofline Plot Points",
    "5.1": "CPC Utilizations",
    "6.1": "SPI Utilization",
    "6.2": "SPI Wavefront Dispatch",
    "6.3": "SPI Resource Allocation",
    "6.4": "SPI CPC-SPI Interface",
    "7.1": "WGP Utilization",
    "7.2": "WGP Wavefront Launch Stats",
    "7.3": "WGP Wavefront Dispatch",
    "7.4": "WGP Wavefront Life",
    "7.5": "WGP Wavefront Instruction Mix",
    "7.6": "WGP VMEM Instruction Mix",
    "7.7": "WGP LDS Instruction Mix",
    "7.8": "WGP VALU Instruction Mix",
    "7.9": "WGP VALU FLOPs and IOPs Counting",
    "7.10": "WGP WMMA Instruction FLOPs and IOPs Counting",
    "7.11": "WGP Instruction Issue Stalls",
    "7.12": "WGP Compute Pipeline Utilization",
    "7.13": "WGP Latencies",
    "7.14": "WGP-TXA Interface",
    "7.15": "WGP-TXD Interface",
    "7.16": "WGP Instruction Cache",
    "7.17": "WGP Scalar Data Cache",
    "7.18": "WGP SQC-GL1 Interface",
    "8.1": "TXA Utilization",
    "8.2": "Shader-TXA Requests - LDS",
    "8.3": "Shader-TXA Requests - VMEM",
    "8.4": "Shader-TXA Requests - Async Load and Store",
    "8.5": "Shader-TXA Requests - TDM",
    "8.6": "Shader-TXA Requests - Block Load and Store",
    "8.7": "Shader-TXA Interface",
    "8.8": "TXA-VMW Interface",
    "8.9": "LDS and GL0 Data Bandwidth",
    "9.1": "WGP Cache Utilization (LDS + GL0)",
    "9.2": "Cache Requests",
    "9.3": "Cache Lookup",
    "9.4": "LDS Accesses",
    "9.5": "Set-Slot Dynamics",
    "9.6": "GL0-GL1 Interface: Requests and Bandwidth",
    "9.7": "GL0-GL1 Interface: Latency",
    "9.8": "GL0-GL1 Interface: Stalls",
    "9.9": "GL0-UTCL0 Interface",
    "9.10": "UTCL0-UTCL1 Interface",
    "9.11": "UTCL0 Lookup",
    "10.1": "TXD Utilization",
    "11.1": "GL1A Processing",
    "11.2": "GL1C Utilization",
    "11.3": "GL1C Request",
    "11.4": "GL1C Request Bandwidth",
    "11.5": "GL1C Multicast",
    "11.6": "GL1C-GLARB Interface",
    "12.1": "GLARBA Processing",
    "12.2": "GLARBC Utilization",
    "12.3": "GLARBC Request",
    "12.4": "GLARBC Request Bandwidth",
    "12.5": "GLARBC-GL2 Interface",
    "13.1": "GL2A Processing",
    "13.2": "GL2C Utilization",
    "13.3": "GL2C Cache Lookup",
    "13.4": "GL2C-EA Stalls",
    "13.5": "GL2C-EA Interface - Latencies",
    "13.6": "GL2C-EA Interface - HBM Bandwidth",
    "13.7": "GL2C-EA Interface - Host CPU Bandwidth",
    "13.8": "GL2C-EA Interface - PCIe Bandwidth",
    "13.9": "GL2C-EA Interface - Remote Node Bandwidth",
    "13.10": "GL2C-EA Interface - Remote Memory Bandwidth (Same Node)",
    "14.1": "EA Utilization",
    "14.2": "EA Traffic Bandwidth",
    "14.3": "EA-SDP Interface - Outstanding Requests",
    "14.4": "EA-SDP Interface - Stalls",
    "15.1": "CHA Utilization",
    "15.2": "CHA Arbitration",
    "15.3": "CHC Utilization",
    "15.4": "CHC Requests",
    "15.5": "CHC Bandwidth and Latency",
    "16.1": "UTCL1 Metrics",
    "17.1": "GRBM Metrics",
}
SECTIONS: Dict[str, Dict[str, str]] = {
    "gfx908": CDNA_SECTIONS,
    "gfx90a": CDNA_SECTIONS,
    "gfx942": CDNA_SECTIONS,
    "gfx950": CDNA_SECTIONS,
    "gfx110x": GFX110X_SECTIONS,
    "gfx115x": GFX115X_SECTIONS,
    "gfx120x": GFX120X_SECTIONS,
    "gfx1250": GFX1250_SECTIONS,
}


def sync_arch(arch: str, staging_dir: Path, docs_dir: Path) -> None:
    """Write the staging and docs files of an arch from its views and metric library."""
    library = MetricLibrary.load(default_metric_library_dir(), arch)
    details = metric_details(load_views(arch), library.metrics)
    staging_file = staging_dir / f"{arch}.yaml"
    staged = {}
    if staging_file.exists():
        staged = yaml.safe_load(staging_file.read_text(encoding="utf-8")) or {}
    descriptions = describe_metrics(SECTIONS[arch], details, staged)
    docs = {
        section: {
            name: {key: value for key, value in entry.items() if key != "plain"}
            for name, entry in metrics.items()
        }
        for section, metrics in descriptions.items()
    }
    _save_yaml(descriptions, staging_file)
    _save_yaml(docs, docs_dir / f"{arch}_metrics.yaml")


def describe_metrics(
    sections: Dict[str, str],
    details: Dict[str, Tuple[str, str, str]],
    staged: Dict[str, Dict[str, Dict[str, Any]]],
) -> Dict[str, Dict[str, Dict[str, str]]]:
    """Return the plain text, rst and unit of each metric in the docs, by section and
    metric name. A metric keeps its hand-edited rst from the staging file.

    Args:
        sections: The docs section of each table id.
        details: The arch's metric_details(): name, unit and description by id.
        staged: The staging file: the plain text and rst of the last sync.
    """
    descriptions: Dict[str, Dict[str, Dict[str, str]]] = {}
    for metric_id, (name, unit, plain) in details.items():
        # Only a metric id (block.table.metric) starts with a table id.
        section = sections.get(metric_id.rpartition(".")[0])
        if section is None:
            continue
        metrics = descriptions.setdefault(section, {})
        if name in metrics:
            raise ValueError(f"{section}: two metrics are named {name!r}")
        entry = {"plain": plain, "rst": plain}
        previous = staged.get(section, {}).get(name)
        if previous and previous["rst"] != previous["plain"]:
            entry["rst"] = previous["rst"]
        if unit:
            entry["unit"] = unit
        metrics[name] = entry
    return descriptions


def _save_yaml(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        ROUND_TRIP_YAML.dump(data, f)
