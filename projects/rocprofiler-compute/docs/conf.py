# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import re

import yaml

with open("../VERSION", encoding="utf-8") as f:
    match = re.search(r"([0-9.]+)[^0-9.]+", f.read())
    if not match:
        raise ValueError("VERSION not found!")
    version_number = match[1]

# project info
project = "ROCm Compute Profiler (rocprofiler-compute)"
author = "Advanced Micro Devices, Inc."
copyright = "Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved."
version = version_number
release = version_number

extensions = [
    "rocm_docs",
    "sphinx.ext.extlinks",
    "sphinxcontrib.datatemplates",
    "sphinx_jinja",
]
html_theme = "rocm_docs_theme"
html_theme_options = {
    "flavor": "rocm",
    "repository_url": "https://github.com/ROCm/rocm-systems",
    "path_to_docs": "projects/rocprofiler-compute/docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_download_button": True,
}
html_title = f"{project} {version_number}"
exclude_patterns = ["archive", "*/includes"]

html_static_path = ["sphinx/static/css"]
html_css_files = ["o_custom.css"]
# Generate llms.txt and llms-full.txt (requires the rocm-docs-core[llms] extra).
rocm_docs_generate_llms = True

# Load per-arch CDNA metrics YAMLs
arch_metrics = {}
for arch in ["gfx908", "gfx90a", "gfx942", "gfx950"]:
    with open(f"data/metrics/{arch}_metrics.yaml") as f:
        arch_metrics[arch] = yaml.safe_load(f)

# CDNA: jinja context id -> view title and table title
cdna_section_map = {
    "wavefront-launch-stats": ("Wavefront", "Wavefront Launch Stats"),
    "wavefront-runtime-stats": ("Wavefront", "Wavefront Runtime Stats"),
    "instruction-mix": ("Compute Units - Instruction Mix", "Overall Instruction Mix"),
    "valu-arith-instruction-mix": (
        "Compute Units - Instruction Mix",
        "VALU Arithmetic Instruction Mix",
    ),
    "matrix-instruction-mix": (
        "Compute Units - Instruction Mix",
        "MFMA Arithmetic Instruction Mix",
    ),
    "compute-speed-of-light": (
        "Compute Units - Compute Pipeline",
        "Compute Speed-of-Light",
    ),
    "pipeline-stats": ("Compute Units - Compute Pipeline", "Pipeline Statistics"),
    "arithmetic-operations": (
        "Compute Units - Compute Pipeline",
        "Arithmetic Operations",
    ),
    "lds-sol": ("Local Data Share (LDS)", "LDS Speed-of-Light"),
    "lds-stats": ("Local Data Share (LDS)", "LDS Statistics"),
    "vl1d-sol": ("Vector L1 Data Cache", "vL1D Speed-of-Light"),
    "ta-busy-stall": (
        "Address Processing Unit and Data Return Path (TA/TD)",
        "Busy and stall metrics",
    ),
    "ta-instruction-counts": (
        "Address Processing Unit and Data Return Path (TA/TD)",
        "Instruction counts",
    ),
    "ta-spill-stack": (
        "Address Processing Unit and Data Return Path (TA/TD)",
        "Spill and stack metrics",
    ),
    "desc-utcl1": ("Vector L1 Data Cache", "L1 Unified Translation Cache (UTCL1)"),
    "vl1d-cache-stall-metrics": ("Vector L1 Data Cache", "vL1D cache stall metrics"),
    "vl1d-cache-access-metrics": ("Vector L1 Data Cache", "vL1D cache access metrics"),
    "desc-td": (
        "Address Processing Unit and Data Return Path (TA/TD)",
        "Vector L1 data-return path or Texture Data (TD)",
    ),
    "l2-sol": ("L2 Cache", "L2 Speed-of-Light"),
    "l2-cache-accesses": ("L2 Cache", "L2 Cache Accesses"),
    "l2-fabric-metrics": ("L2 Cache", "L2-Fabric interface metrics"),
    "l2-detailed-metrics": ("L2 Cache", "L2 - Fabric interface detailed metrics"),
    "l2-fabric-stalls": ("L2 Cache", "L2 - Fabric Interface stalls"),
    "desc-sl1d-sol": ("Scalar L1 Data Cache", "Scalar L1D Speed-of-Light"),
    "desc-sl1d-stats": ("Scalar L1 Data Cache", "Scalar L1D cache accesses"),
    "desc-sl1d-l2-interface": (
        "Scalar L1 Data Cache",
        "Scalar L1D Cache - L2 Interface",
    ),
    "desc-l1i-sol": ("Instruction Cache", "L1I Speed-of-Light"),
    "desc-l1i-stats": ("Instruction Cache", "L1I cache accesses"),
    "desc-l1i-l2-interface": ("Instruction Cache", "L1I <-> L2 interface"),
    "spi-util": ("Workgroup Manager (SPI)", "Workgroup manager utilizations"),
    "spi-resc-util": (
        "Workgroup Manager (SPI)",
        "Workgroup Manager - Resource Allocation",
    ),
    "cpf-metrics": ("Command Processor (CPC/CPF)", "Command processor fetcher (CPF)"),
    "cpc-metrics": (
        "Command Processor (CPC/CPF)",
        "Command processor packet processor (CPC)",
    ),
    "sys-sol-gpu": ("System Speed-of-Light", "GPU Speed-of-Light"),
    "sys-sol-compute": ("System Speed-of-Light", "Compute Throughput"),
    "sys-sol-memory": ("System Speed-of-Light", "Memory Throughput"),
}

# Generate per-arch CDNA jinja contexts
jinja_contexts = {}
for context_name, (view_title, table_title) in cdna_section_map.items():
    for arch in ["gfx908", "gfx90a", "gfx942", "gfx950"]:
        tables = arch_metrics[arch].get(view_title, {})
        if table_title in tables:
            jinja_contexts[f"{context_name}-{arch}"] = {
                "data": tables[table_title],
            }

# Load per-arch RDNA metrics YAMLs
rdna_metrics = {}
for arch in ["gfx110x", "gfx115x", "gfx120x"]:
    with open(f"data/metrics/{arch}_metrics.yaml") as f:
        rdna_metrics[arch] = yaml.safe_load(f)

gfx110x_metrics = rdna_metrics["gfx110x"]
gfx115x_metrics = rdna_metrics["gfx115x"]
gfx120x_metrics = rdna_metrics["gfx120x"]

# RDNA gfx110x: jinja context id -> view title and table title
rdna_gfx110x_section_map = {
    "rdna3-sys-sol-gpu-gfx110x": ("System Speed-of-Light", "GPU Speed-of-Light"),
    "rdna3-sys-sol-compute-gfx110x": ("System Speed-of-Light", "Compute Throughput"),
    "rdna3-sys-sol-memory-gfx110x": ("System Speed-of-Light", "Memory Throughput"),
    "rdna3-wavefront-launch-stats-gfx110x": (
        "Workgroup Processor (WGP)",
        "Wavefront Launch Stats",
    ),
    "rdna3-wave-dispatch-gfx110x": ("Workgroup Processor (WGP)", "Wave Dispatch"),
    "rdna3-wave-life-gfx110x": ("Workgroup Processor (WGP)", "Wave Life"),
    "rdna3-wave-instruction-mix-gfx110x": (
        "Workgroup Processor (WGP)",
        "Wave Instruction Mix",
    ),
    "rdna3-vmem-instruction-mix-gfx110x": (
        "Workgroup Processor (WGP)",
        "VMEM Instruction Mix",
    ),
    "rdna3-lds-instruction-mix-gfx110x": (
        "Workgroup Processor (WGP)",
        "LDS Instruction Mix",
    ),
    "rdna3-wait-state-analysis-gfx110x": (
        "Workgroup Processor (WGP)",
        "Wait State Analysis",
    ),
    "rdna3-wgp-instruction-cache-gfx110x": (
        "Workgroup Processor (WGP)",
        "Instruction Cache",
    ),
    "rdna3-wgp-scalar-data-cache-gfx110x": (
        "Workgroup Processor (WGP)",
        "Scalar Data Cache",
    ),
    "rdna3-wgp-utilization-gfx110x": ("Workgroup Processor (WGP)", "WGP Utilization"),
    "rdna3-gpu-utilization-gfx110x": (
        "Graphics Register Bus Manager (GRBM)",
        "GPU Utilization",
    ),
    "rdna3-shader-engine-utilization-gfx110x": (
        "Graphics Register Bus Manager (GRBM)",
        "Shader Engine Utilization",
    ),
    "rdna3-spi-utilization-gfx110x": ("Workgroup Manager (SPI)", "SPI Utilization"),
    "rdna3-cpc-utilization-gfx110x": (
        "Command Processor Compute (CPC)",
        "CPC Utilization",
    ),
    "rdna3-cpc-interface-utilization-gfx110x": (
        "Command Processor Compute (CPC)",
        "CPC Interface Utilization",
    ),
    "rdna3-mec-stall-cycles-gfx110x": (
        "Command Processor Compute (CPC)",
        "MEC Stall Cycles",
    ),
    "rdna3-cpc-memory-requests-gfx110x": (
        "Command Processor Compute (CPC)",
        "CPC Memory Requests",
    ),
    "rdna3-mec-instruction-cache-gfx110x": (
        "Command Processor Compute (CPC)",
        "MEC Instruction Cache",
    ),
    "rdna3-gl0-utilization-gfx110x": ("GL0 Cache (TCP Cache)", "GL0 Utilization"),
    "rdna3-gl0-request-statistics-gfx110x": (
        "GL0 Cache (TCP Cache)",
        "GL0 Request Statistics",
    ),
    "rdna3-gl0-cache-performance-gfx110x": (
        "GL0 Cache (TCP Cache)",
        "GL0 Cache Performance",
    ),
    "rdna3-gl0-gl1-interface-gfx110x": ("GL0 Cache (TCP Cache)", "GL0-GL1 Interface"),
    "rdna3-gl0-stalls-gfx110x": ("GL0 Cache (TCP Cache)", "GL0 Stalls"),
    "rdna3-gl1-cache-utilization-gfx110x": ("GL1 Cache (L1)", "GL1 Cache Utilization"),
    "rdna3-gl1-cache-request-statistics-gfx110x": (
        "GL1 Cache (L1)",
        "GL1 Cache Request Statistics",
    ),
    "rdna3-gl1-cache-performance-gfx110x": ("GL1 Cache (L1)", "GL1 Cache Performance"),
    "rdna3-gl1-cache-stalls-gfx110x": ("GL1 Cache (L1)", "GL1 Cache Stalls"),
    "rdna3-gl1-gl2-interface-gfx110x": ("GL1 Cache (L1)", "GL1-GL2 Interface"),
    "rdna3-gl2-cache-performance-gfx110x": ("GL2 Cache (L2)", "GL2 Cache Performance"),
    "rdna3-gl2-cache-request-statistics-gfx110x": (
        "GL2 Cache (L2)",
        "GL2 Cache Request Statistics",
    ),
    "rdna3-gl2-cache-bandwidth-gfx110x": ("GL2 Cache (L2)", "GL2 Cache Bandwidth"),
    "rdna3-dram-read-interface-gfx110x": (
        "Graphics Core Efficiency Arbiter (GCEA)",
        "DRAM Read Interface",
    ),
    "rdna3-dram-write-interface-gfx110x": (
        "Graphics Core Efficiency Arbiter (GCEA)",
        "DRAM Write Interface",
    ),
    "rdna3-system-arbiter-sarb-gfx110x": (
        "Graphics Core Efficiency Arbiter (GCEA)",
        "System Arbiter (SARB)",
    ),
    "rdna3-return-interface-gfx110x": (
        "Graphics Core Efficiency Arbiter (GCEA)",
        "Return Interface",
    ),
    "rdna3-memory-chart-instruction-cache-gfx110x": (
        "Memory Chart",
        "Instruction Cache",
    ),
    "rdna3-memory-chart-scalar-data-cache-gfx110x": (
        "Memory Chart",
        "Scalar Data Cache",
    ),
    "rdna3-memory-chart-tcp-cache-gfx110x": (
        "Memory Chart",
        "TCP Cache (GL0 Vector Cache)",
    ),
    "rdna3-memory-chart-lds-local-data-share-gfx110x": (
        "Memory Chart",
        "LDS (Local Data Share)",
    ),
    "rdna3-memory-chart-tcp-gl1-interface-gfx110x": (
        "Memory Chart",
        "TCP-GL1 Interface",
    ),
    "rdna3-memory-chart-gl1-cache-gfx110x": ("Memory Chart", "GL1 Cache (L1)"),
    "rdna3-memory-chart-gl1-gl2-interface-gfx110x": (
        "Memory Chart",
        "GL1-GL2 Interface",
    ),
    "rdna3-memory-chart-gl2-cache-gfx110x": ("Memory Chart", "GL2 Cache (L2)"),
    "rdna3-memory-chart-gcea-to-vram-gfx110x": (
        "Memory Chart",
        "Graphics Core Efficiency Arbiter (GCEA) to Device Memory",
    ),
    "rdna3-memory-chart-wgps-gfx110x": ("Memory Chart", "Workgroup Processors (WGPs)"),
}

for context_name, (view_title, table_title) in rdna_gfx110x_section_map.items():
    jinja_contexts[context_name] = {"data": gfx110x_metrics[view_title][table_title]}

# RDNA gfx115x: jinja context id -> view title and table title
rdna_gfx115x_section_map = {
    "sys-sol-gpu-gfx115x": ("System Speed-of-Light", "GPU Speed-of-Light"),
    "sys-sol-compute-gfx115x": ("System Speed-of-Light", "Compute Throughput"),
    "sys-sol-memory-gfx115x": ("System Speed-of-Light", "Memory Throughput"),
    "rdna115x-roofline-performance-rates-gfx115x": (
        "Roofline",
        "Roofline Performance Rates",
    ),
    "rdna115x-roofline-plot-points-gfx115x": ("Roofline", "Roofline Plot Points"),
    "rdna115x-wavefront-launch-stats-gfx115x": (
        "Workgroup Processor (WGP)",
        "Wavefront Launch Stats",
    ),
    "rdna115x-wave-dispatch-gfx115x": ("Workgroup Processor (WGP)", "Wave Dispatch"),
    "rdna115x-wave-life-gfx115x": ("Workgroup Processor (WGP)", "Wave Life"),
    "rdna115x-wave-instruction-mix-gfx115x": (
        "Workgroup Processor (WGP)",
        "Wave Instruction Mix",
    ),
    "rdna115x-vmem-instruction-mix-gfx115x": (
        "Workgroup Processor (WGP)",
        "VMEM Instruction Mix",
    ),
    "rdna115x-lds-instruction-mix-gfx115x": (
        "Workgroup Processor (WGP)",
        "LDS Instruction Mix",
    ),
    "rdna115x-wait-state-analysis-gfx115x": (
        "Workgroup Processor (WGP)",
        "Wait State Analysis",
    ),
    "rdna115x-wgp-instruction-cache-gfx115x": (
        "Workgroup Processor (WGP)",
        "Instruction Cache",
    ),
    "rdna115x-wgp-scalar-data-cache-gfx115x": (
        "Workgroup Processor (WGP)",
        "Scalar Data Cache",
    ),
    "rdna115x-wgp-utilization-gfx115x": (
        "Workgroup Processor (WGP)",
        "WGP Utilization",
    ),
    "rdna115x-gpu-utilization-gfx115x": (
        "Graphics Register Bus Manager (GRBM)",
        "GPU Utilization",
    ),
    "rdna115x-shader-engine-utilization-gfx115x": (
        "Graphics Register Bus Manager (GRBM)",
        "Shader Engine Utilization",
    ),
    "rdna115x-spi-utilization-gfx115x": ("Workgroup Manager (SPI)", "SPI Utilization"),
    "rdna115x-wave-dispatch-statistics-gfx115x": (
        "Workgroup Manager (SPI)",
        "Wave Dispatch Statistics",
    ),
    "rdna115x-cpc-utilization-gfx115x": (
        "Command Processor Compute (CPC)",
        "CPC Utilization",
    ),
    "rdna115x-cpc-interface-utilization-gfx115x": (
        "Command Processor Compute (CPC)",
        "CPC Interface Utilization",
    ),
    "rdna115x-mec-stall-cycles-gfx115x": (
        "Command Processor Compute (CPC)",
        "MEC Stall Cycles",
    ),
    "rdna115x-cpc-memory-requests-gfx115x": (
        "Command Processor Compute (CPC)",
        "CPC Memory Requests",
    ),
    "rdna115x-mec-instruction-cache-gfx115x": (
        "Command Processor Compute (CPC)",
        "MEC Instruction Cache",
    ),
    "rdna115x-gl0-utilization-gfx115x": ("GL0 Cache (TCP Cache)", "GL0 Utilization"),
    "rdna115x-gl0-request-statistics-gfx115x": (
        "GL0 Cache (TCP Cache)",
        "GL0 Request Statistics",
    ),
    "rdna115x-gl0-cache-performance-gfx115x": (
        "GL0 Cache (TCP Cache)",
        "GL0 Cache Performance",
    ),
    "rdna115x-gl0-gl1-interface-gfx115x": (
        "GL0 Cache (TCP Cache)",
        "GL0-GL1 Interface",
    ),
    "rdna115x-gl0-stalls-gfx115x": ("GL0 Cache (TCP Cache)", "GL0 Stalls"),
    "rdna115x-gl1-cache-utilization-gfx115x": (
        "GL1 Cache (L1)",
        "GL1 Cache Utilization",
    ),
    "rdna115x-gl1-cache-request-statistics-gfx115x": (
        "GL1 Cache (L1)",
        "GL1 Cache Request Statistics",
    ),
    "rdna115x-gl1-cache-performance-gfx115x": (
        "GL1 Cache (L1)",
        "GL1 Cache Performance",
    ),
    "rdna115x-gl1-cache-stalls-gfx115x": ("GL1 Cache (L1)", "GL1 Cache Stalls"),
    "rdna115x-gl1-gl2-interface-gfx115x": ("GL1 Cache (L1)", "GL1-GL2 Interface"),
    "rdna115x-gl2-cache-performance-gfx115x": (
        "GL2 Cache (L2)",
        "GL2 Cache Performance",
    ),
    "rdna115x-gl2-cache-request-statistics-gfx115x": (
        "GL2 Cache (L2)",
        "GL2 Cache Request Statistics",
    ),
    "rdna115x-gl2-cache-bandwidth-gfx115x": ("GL2 Cache (L2)", "GL2 Cache Bandwidth"),
    "rdna115x-dram-read-interface-gfx115x": (
        "Graphics Core Efficiency Arbiter (GCEA)",
        "DRAM Read Interface",
    ),
    "rdna115x-dram-write-interface-gfx115x": (
        "Graphics Core Efficiency Arbiter (GCEA)",
        "DRAM Write Interface",
    ),
    "rdna115x-system-arbiter-sarb-gfx115x": (
        "Graphics Core Efficiency Arbiter (GCEA)",
        "System Arbiter (SARB)",
    ),
    "rdna115x-return-interface-gfx115x": (
        "Graphics Core Efficiency Arbiter (GCEA)",
        "Return Interface",
    ),
    "rdna115x-memory-chart-instruction-cache-gfx115x": (
        "Memory Chart",
        "Instruction Cache",
    ),
    "rdna115x-memory-chart-scalar-data-cache-gfx115x": (
        "Memory Chart",
        "Scalar Data Cache",
    ),
    "rdna115x-memory-chart-tcp-cache-gfx115x": (
        "Memory Chart",
        "TCP Cache (GL0 Vector Cache)",
    ),
    "rdna115x-memory-chart-lds-local-data-share-gfx115x": (
        "Memory Chart",
        "LDS (Local Data Share)",
    ),
    "rdna115x-memory-chart-tcp-gl1-interface-gfx115x": (
        "Memory Chart",
        "TCP-GL1 Interface",
    ),
    "rdna115x-memory-chart-gl1-cache-gfx115x": ("Memory Chart", "GL1 Cache (L1)"),
    "rdna115x-memory-chart-gl1-gl2-interface-gfx115x": (
        "Memory Chart",
        "GL1-GL2 Interface",
    ),
    "rdna115x-memory-chart-gl2-cache-gfx115x": ("Memory Chart", "GL2 Cache (L2)"),
    "rdna115x-memory-chart-gcea-to-system-memory-gfx115x": (
        "Memory Chart",
        "Graphics Core Efficiency Arbiter (GCEA) to System Memory",
    ),
}

# Generate gfx115x jinja contexts
for context_name, (view_title, table_title) in rdna_gfx115x_section_map.items():
    jinja_contexts[context_name] = {"data": gfx115x_metrics[view_title][table_title]}

rdna_gfx120x_section_map = {
    "rdna4-gl2-request-statistics-gfx120x": (
        "GL2 Cache (L2)",
        "GL2 Cache Request Statistics",
    ),
    "rdna4-gl2-cache-performance-gfx120x": ("GL2 Cache (L2)", "GL2 Cache Performance"),
    "rdna4-sys-sol-gpu-gfx120x": ("System Speed-of-Light", "GPU Speed-of-Light"),
    "rdna4-sys-sol-compute-gfx120x": ("System Speed-of-Light", "Compute Throughput"),
    "rdna4-sys-sol-memory-gfx120x": ("System Speed-of-Light", "Memory Throughput"),
    "rdna4-gl0-cache-performance-gfx120x": (
        "GL0 Cache (TCP Cache)",
        "GL0 Cache Performance",
    ),
    "rdna4-gl0-request-statistics-gfx120x": (
        "GL0 Cache (TCP Cache)",
        "GL0 Request Statistics",
    ),
    "rdna4-gl0-stalls-gfx120x": ("GL0 Cache (TCP Cache)", "GL0 Stalls"),
    "rdna4-gl1-request-statistics-gfx120x": (
        "GL1 Cache (L1)",
        "GL1 Cache Request Statistics",
    ),
    "rdna4-grbm-metrics-gfx120x": (
        "Graphics Register Bus Manager (GRBM)",
        "GRBM Metrics",
    ),
    "rdna4-lds-instruction-mix-gfx120x": (
        "Workgroup Processor (WGP)",
        "LDS Instruction Mix",
    ),
    "rdna4-valu-instruction-mix-gfx120x": (
        "Workgroup Processor (WGP)",
        "VALU Instruction Mix",
    ),
    "rdna4-vmem-instruction-mix-gfx120x": (
        "Workgroup Processor (WGP)",
        "VMEM Instruction Mix",
    ),
    "rdna4-wave-dispatch-gfx120x": ("Workgroup Processor (WGP)", "Wavefront Dispatch"),
    "rdna4-wave-dispatch-statistics-gfx120x": (
        "Workgroup Manager (SPI)",
        "Wave Dispatch Statistics",
    ),
    "rdna4-wave-instruction-mix-gfx120x": (
        "Workgroup Processor (WGP)",
        "Wavefront Instruction Mix",
    ),
    "rdna4-wave-life-gfx120x": ("Workgroup Processor (WGP)", "Wavefront Life"),
    "rdna4-wavefront-launch-stats-gfx120x": (
        "Workgroup Processor (WGP)",
        "Wavefront Launch Stats",
    ),
    "rdna4-wgp-instruction-cache-gfx120x": (
        "Workgroup Processor (WGP)",
        "Instruction Cache",
    ),
    "rdna4-wgp-scalar-data-cache-gfx120x": (
        "Workgroup Processor (WGP)",
        "Scalar Data Cache",
    ),
    "rdna4-wgp-utilization-gfx120x": ("Workgroup Processor (WGP)", "Utilization"),
    "rdna4-wmma-instruction-counting-gfx120x": (
        "Workgroup Processor (WGP)",
        "WMMA Instruction FLOPs and IOPs Counting",
    ),
    "rdna4-roofline-performance-rates-gfx120x": (
        "Roofline",
        "Roofline Performance Rates",
    ),
    "rdna4-roofline-plot-points-gfx120x": ("Roofline", "Roofline Plot Points"),
    "rdna4-memory-chart-instruction-cache-gfx120x": (
        "Memory Chart",
        "Instruction Cache",
    ),
    "rdna4-memory-chart-scalar-data-cache-gfx120x": (
        "Memory Chart",
        "Scalar Data Cache",
    ),
    "rdna4-memory-chart-gl0-cache-gfx120x": ("Memory Chart", "GL0 Cache (Vector L0)"),
    "rdna4-memory-chart-lds-gfx120x": ("Memory Chart", "LDS (Local Data Share)"),
    "rdna4-memory-chart-gl2-cache-gfx120x": ("Memory Chart", "GL2 Cache (L2)"),
    "rdna4-memory-chart-l2-to-memory-gfx120x": ("Memory Chart", "L2 to Memory"),
    "rdna4-memory-chart-wgps-gfx120x": ("Memory Chart", "Workgroup Processors (WGPs)"),
}

for context_name, (view_title, table_title) in rdna_gfx120x_section_map.items():
    jinja_contexts[context_name] = {"data": gfx120x_metrics[view_title][table_title]}

external_toc_path = "./sphinx/_toc.yml"
external_projects_current_project = "rocprofiler-compute"

# frequently used external resources
extlinks = {
    "dev-sample": (
        "https://github.com/ROCm/rocm-systems/tree/develop/projects/rocprofiler-compute/sample/%s",
        "%s",
    ),
    "prod-page": (
        "https://www.amd.com/en/products/accelerators/instinct/%s.html",
        "%s",
    ),
    "llvm-docs": ("https://llvm.org/docs/AMDGPUUsage.html#%s", "%s"),
    "amd-lab-note": ("https://gpuopen.com/learn/amd-lab-notes/%s", "%s"),
    "cdna2-white-paper": (
        "https://www.amd.com/system/files/documents/amd-cdna2-white-paper.pdf#page=%s",
        "CDNA2 white paper (page %s)",
    ),
    "gcn-crash-course": (
        "https://www.slideshare.net/DevCentralAMD/gs4106-the-amd-gcn-architecture-a-crash-course-by-layla-mah#%s",
        "The AMD GCN Architecture - A Crash Course (slide %s)",
    ),
    "hip-training-pdf": (
        "https://www.olcf.ornl.gov/wp-content/uploads/2019/09/AMD_GPU_HIP_training_20190906.pdf#page=%s",
        "Introduction to AMD GPU Programming with HIP (slide %s)",
    ),
    "mantor-gcn-pdf": (
        "https://old.hotchips.org/wp-content/uploads/hc_archives/hc24/HC24-3-ManyCore/HC24.28.315-AMD.GCN.mantor_v1.pdf#page=%s",
        "AMD Radeon HD7970 with GCN Architecture (slide %s)",
    ),
    "mantor-vega10-pdf": (
        "https://old.hotchips.org/wp-content/uploads/hc_archives/hc29/HC29.21-Monday-Pub/HC29.21.10-GPU-Gaming-Pub/HC29.21.120-Radeon-Vega10-Mantor-AMD-f1.pdf#page=%s",
        "AMD Radeon Next Generation GPU Architecture - Vega10 (slide %s)",
    ),
    "mi200-isa-pdf": (
        "https://www.amd.com/system/files/TechDocs/instinct-mi200-cdna2-instruction-set-architecture.pdf#page=%s",
        "AMD Instinct MI200 ISA Reference Guide (page %s)",
    ),
    "hsa-runtime-pdf": (
        "http://hsafoundation.com/wp-content/uploads/2021/02/HSA-Runtime-1.2.pdf#page=%s",
        "HSA Runtime Programmer's Reference Manual (page %s)",
    ),
}

# Uncomment if you encounter rate limits when building locally
# external_projects_remote_repository = ""
