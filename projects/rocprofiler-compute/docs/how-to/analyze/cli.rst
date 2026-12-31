.. meta::
   :description: ROCm Compute Profiler analysis: CLI analysis
   :keywords: ROCm Compute Profiler, ROCm, profiler, tool, Instinct, accelerator, command line, analyze, filtering, metrics, baseline, comparison

************
CLI analysis
************

This section provides an overview of ROCm Compute Profiler's CLI analysis features.

* :ref:`Derived metrics <cli-list-metrics>`: All of ROCm Compute Profiler's built-in metrics.

* :ref:`Baseline comparison <analysis-baseline-comparison>`: Compare multiple runs in a side-by-side manner.

* :ref:`Metric customization <cli-analysis-options>`: Isolate a subset of built-in metrics or build your own profiling configuration.

* :ref:`Filtering <cli-analysis-options>`: Hone in on a particular kernel, GPU ID, or dispatch ID via post-process filtering.

* :ref:`Per-kernel roofline analysis <per-kernel-roofline>`: Detailed arithmetic intensity and performance analysis for individual kernels.

* :ref:`Roofline HTML generation <roofline-html-generation>`: Generate interactive HTML roofline charts from profiling data.

* :ref:`Roofline detailed CSV export <roofline-detailed-csv>`: Per-kernel roofline metrics exported as CSV files, one per arithmetic precision.

Run ``rocprof-compute analyze -h`` for more details.

.. _cli-walkthrough:

Walkthrough
===========

1. To begin, generate a high-level analysis report using ROCm Compute Profiler's ``-b`` (or ``--block``) flag.

.. note::

   By default, analyze only evaluates the profiled blocks. Analyze-mode
   ``-b`` overrides this and might produce missing-counter warnings for blocks
   whose counters were not collected.

There are three high-level GPU analysis views:

* System Speed-of-Light: Key GPU performance metrics to show overall GPU performance and utilization.
* Memory chart: Shows memory transactions and throughput on each cache hierarchical level.
* Empirical hierarchical roofline: Roofline model that compares achieved throughput with attainable peak hardware limits, more specifically peak compute throughput and memory bandwidth. When combined with kernel filtering, provides detailed per-kernel arithmetic intensity analysis and performance breakdowns.

**System Speed-of-Light:**

.. code-block:: shell-session

   $ rocprof-compute analyze -p workloads/vcopy/MI350/ --speed-of-light

.. tip::

   ``--speed-of-light``, ``--memory-chart`` and ``--roofline`` show only the System
   Speed-of-Light, Memory Chart and Roofline panels, the same as ``-b 2``, ``-b 3``
   and ``-b 4``.

Output for the ``vcopy`` sample on gfx950:

.. code-block:: text

   2. System Speed-of-Light
   2.1 GPU Speed-of-Light
   ╒══════════════════╤════════════════════════╤══════════════════════════════════════╤══════════╤═════════════╤═════════╤═══════════════════╕
   │ Metric_View_ID   │ Metric_ID              │ Metric                               │      Avg │ Unit        │ Peak    │ Percent of Peak   │
   ╞══════════════════╪════════════════════════╪══════════════════════════════════════╪══════════╪═════════════╪═════════╪═══════════════════╡
   │ 2.1.0            │ lds.theoretical_bw     │ Theoretical LDS Bandwidth            │     0.00 │ GB/s        │ 72089.6 │ 0.0               │
   ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
   │ 2.1.1            │ vl1d.cache_bw          │ vL1D Cache Bandwidth                 │     6.17 │ TB/s        │ 36.04   │ 17.12             │
   ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
   │ 2.1.2            │ l2.bw                  │ L2 Cache Bandwidth                   │     4.41 │ TB/s        │ 36.04   │ 12.24             │
   ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
   │ 2.1.3            │ fabric.rd_bw           │ L2-Fabric Read Bandwidth             │     1.51 │ TB/s        │ 7.78    │ 19.41             │
   ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
   │ 2.1.4            │ fabric.wr_atomic_bw    │ L2-Fabric Write and Atomic Bandwidth │     1.51 │ TB/s        │ 7.78    │ 19.41             │
   ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
   │ 2.1.5            │ dispatch.kernel_time   │ Kernel Time                          │  5544.00 │ Nanoseconds │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
   │ 2.1.6            │ grbm.gui_active_cycles │ Kernel Time (Cycles)                 │ 27081.33 │ Cycles      │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
   │ 2.1.7            │ compute.cu_util        │ CU Utilization                       │    22.74 │ Percent     │ N/A     │ N/A               │
   ╘══════════════════╧════════════════════════╧══════════════════════════════════════╧══════════╧═════════════╧═════════╧═══════════════════╛
   2.2 Compute Throughput
   ╒══════════════════╤═════════════════════════╤════════════════════╤═══════╤════════════════════════╤═══════════╤═══════════════════╕
   │ Metric_View_ID   │ Metric_ID               │ Metric             │   Avg │ Unit                   │ Peak      │ Percent of Peak   │
   ╞══════════════════╪═════════════════════════╪════════════════════╪═══════╪════════════════════════╪═══════════╪═══════════════════╡
   │ 2.2.0            │ compute.valu_flops      │ VALU FLOPs         │  0.00 │ GFLOP/s                │ 72089.6   │ 0.0               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.1            │ compute.mfma_flops_f8   │ MFMA FLOPs (F8)    │  0.00 │ GFLOP/s                │ 4613734.4 │ 0.0               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.2            │ compute.mfma_flops_bf16 │ MFMA FLOPs (BF16)  │  0.00 │ GFLOP/s                │ 2306867.2 │ 0.0               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.3            │ compute.mfma_flops_f16  │ MFMA FLOPs (F16)   │  0.00 │ GFLOP/s                │ 2306867.2 │ 0.0               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.4            │ compute.mfma_flops_f32  │ MFMA FLOPs (F32)   │  0.00 │ GFLOP/s                │ 144179.2  │ 0.0               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.5            │ compute.mfma_flops_f64  │ MFMA FLOPs (F64)   │  0.00 │ GFLOP/s                │ 72089.6   │ 0.0               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.6            │ compute.mfma_flops_f6f4 │ MFMA FLOPs (F6F4)  │  0.00 │ GFLOP/s                │ 9480908.8 │ 0.0               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.7            │ compute.mfma_iops_int8  │ MFMA IOPs (INT8)   │  0.00 │ GIOP/s                 │ 4613734.4 │ 0.0               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.8            │ compute.salu_util       │ SALU Utilization   │  1.65 │ Percent                │ N/A       │ N/A               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.9            │ compute.valu_util       │ VALU Utilization   │  1.42 │ Percent                │ N/A       │ N/A               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.10           │ compute.mfma_util       │ MFMA Utilization   │  0.00 │ Percent                │ N/A       │ N/A               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.11           │ compute.vmem_util       │ VMEM Utilization   │  0.47 │ Percent                │ N/A       │ N/A               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.12           │ compute.branch_util     │ Branch Utilization │  0.47 │ Percent                │ N/A       │ N/A               │
   ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
   │ 2.2.13           │ compute.ipc             │ IPC                │  0.21 │ Instructions per Cycle │ 5.0       │ 4.16              │
   ╘══════════════════╧═════════════════════════╧════════════════════╧═══════╧════════════════════════╧═══════════╧═══════════════════╛
   2.3 Memory Throughput
   ╒══════════════════╤════════════════════════╤════════════════════════════════════════════╤════════╤═════════╤═════════╤═══════════════════╕
   │ Metric_View_ID   │ Metric_ID              │ Metric                                     │    Avg │ Unit    │ Peak    │ Percent of Peak   │
   ╞══════════════════╪════════════════════════╪════════════════════════════════════════════╪════════╪═════════╪═════════╪═══════════════════╡
   │ 2.3.0            │ vl1d.cache_bw          │ vL1D Cache Bandwidth                       │   6.17 │ TB/s    │ 36.04   │ 17.12             │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.1            │ vl1d.util              │ vL1D Utilization                           │  49.80 │ Percent │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.2            │ lds.theoretical_bw     │ Theoretical LDS Bandwidth                  │   0.00 │ GB/s    │ 72089.6 │ 0.0               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.3            │ lds.util               │ LDS Utilization                            │   0.00 │ Percent │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.4            │ l2.hit_rate            │ L2 Cache Hit Rate                          │  33.56 │ Percent │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.5            │ l2.bw                  │ L2 Cache Bandwidth                         │   4.41 │ TB/s    │ 36.04   │ 12.24             │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.6            │ l2.util                │ L2 Utilization                             │  30.70 │ Percent │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.7            │ fabric.rd_bw           │ L2-Fabric Read Bandwidth                   │   1.51 │ TB/s    │ 7.78    │ 19.41             │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.8            │ fabric.wr_atomic_bw    │ L2-Fabric Write and Atomic Bandwidth       │   1.51 │ TB/s    │ 7.78    │ 19.41             │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.9            │ sl1d.bw                │ sL1D Cache Bandwidth                       │ 760.20 │ GB/s    │ 18022.4 │ 4.22              │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.10           │ sl1d.hit_rate_excl_dup │ sL1D Hit Rate (Excluding Duplicate Misses) │  99.76 │ Percent │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.11           │ l1i.hit_rate_excl_dup  │ L1I Hit Rate (Excluding Duplicate Misses)  │  99.76 │ Percent │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.12           │ l1i.bw                 │ L1I Bandwidth                              │ 756.55 │ GB/s    │ 18022.4 │ 4.2               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.13           │ ta.busy                │ Address Processing Unit Busy               │  12.07 │ Percent │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.14           │ td.busy                │ Data-Return Busy                           │  16.74 │ Percent │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.15           │ l1i.l2_bw              │ L1I-L2 Bandwidth                           │   6.70 │ GB/s    │ N/A     │ N/A               │
   ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
   │ 2.3.16           │ sl1d.l2_bw             │ sL1D-L2 Bandwidth                          │   1.67 │ GB/s    │ N/A     │ N/A               │
   ╘══════════════════╧════════════════════════╧════════════════════════════════════════════╧════════╧═════════╧═════════╧═══════════════════╛

**Memory chart:**

.. code-block:: shell-session

   $ rocprof-compute analyze -p workloads/vcopy/MI350/ --memory-chart

.. code-block:: text

   3. Memory Chart
                                                                                                                                             ╭────────────────────╮
                                                                                                                                             │ xGMI (to Peer GPU) │
                                                                                                                                             ╰────────────────────╯
                                                                                                                                                ||  Read BW    0.000 GB/s
                                                                                                                                                ||  Write BW   0.000 GB/s
                                                                                                                                                ||  Atomic BW  0.000 GB/s
   |--------------------------------------------------------------- GPU (XCD) ---------------------------------------------------------------|-------------------------------------------------- Fabric / Memory ---------------------------------------------------|

   ╭─────── Compute Units ────────╮                        ╭───────── vL1D ─────────╮              ╭────────── L2 ──────────╮                ╭───── Data Fabric ──────╮                ╭───────── MALL ─────────╮╭───────── UMC ──────────╮╭───────── HBM ──────────╮
   │ Wavefront Occupancy 19.4%    │Non-buffer Request      │ Hit 62.5%              │Read BW       │ Hit 33.6%              │                │                        │                │                        ││                        ││ Read BW 1598.355 GB/s  │
   │ █░░░░░░░░░                   │Read   : 1.64e+04 instr │ ██████░░░░             │1569.627 GB/s │ ███░░░░░░░             │                │                        │                │                        ││                        ││                        │
   │ VGPRs 4                      │<---------------------- │                        │<------------ │                        │                │                        │                │                        ││                        ││ Write BW 1542.685 GB/s │
   │ SGPRs 16                     │Write  : 1.64e+04 instr │ Coalesce 25.0%         │              │                        │                │                        │                │                        ││                        ││                        │
   │ AGPRs 4                      │----------------------> │ ██░░░░░░░░             │Write BW      │                        │                │                        │                │                        ││                        ││ Atomic BW 0.000 GB/s   │
   │ Scratch Allocation 0 B       │Atomic :        0 instr │                        │1513.097 GB/s │                        │                │                        │                │                        ││                        ││                        │
   │ LDS Allocation 0 B           │<---------------------> │                        │------------> │                        │                │                        │                │                        ││                        ││                        │
   │ Workgroups per CU 62.1       │Buffer Request          │                        │              │                        │                │                        │                │                        ││                        ││                        │
   │                              │Read   :        0 instr │                        │Atomic BW     │                        │                │                        │                │                        ││                        ││                        │
   │                              │<---------------------- │                        │0.000 GB/s    │                        │                │                        │                │                        ││                        ││                        │
   │                              │Write  :        0 instr │                        │<-----------> │                        │                │                        │                │                        ││                        ││                        │
   │                              │----------------------> │                        │              │                        │                │                        │                │                        ││                        ││                        │
   │                              │Atomic :        0 instr │                        │              │                        │                │                        │                │                        ││                        ││                        │
   │                              │<---------------------> │                        │              │                        │Read BW         │                        │Read BW         │                        ││                        ││                        │
   │                              │                        ╰────────────────────────╯              │                        │1513.882 GB/s   │                        │1598.355 GB/s   │                        ││                        ││                        │
   │                              │                        ╭───────── LDS ──────────╮              │                        │<-------------- │                        │<-------------- │                        ││                        ││                        │
   │                              │Read   :        0 instr │ Util 0.0%              │              │                        │                │                        │                │                        ││                        ││                        │
   │                              │<---------------------- │ ░░░░░░░░░░             │              │                        │Write/Atomic BW │                        │Write/Atomic BW │                        ││                        ││                        │
   │                              │Write  :        0 instr │                        │              │                        │1513.097 GB/s   │                        │1513.097 GB/s   │                        ││                        ││                        │
   │                              │----------------------> │                        │              │                        │--------------> │                        │--------------> │                        ││                        ││                        │
   │                              │Atomic :        0 instr │                        │              │                        │                │                        │                │                        ││                        ││                        │
   │                              │<---------------------> │                        │              │                        │                │                        │                │                        ││                        ││                        │
   │                              │Instr  :        0 instr │                        │              │                        │                │                        │                │                        ││                        ││                        │
   │                              │<---------------------> │                        │              │                        │                │                        │                │                        ││                        ││                        │
   │                              │                        ╰────────────────────────╯              │                        │                │                        │                │                        ││                        ││                        │
   │                              │                        ╭───────── sL1D ─────────╮              │                        │                │                        │                │                        ││                        ││                        │
   │                              │SMEM                    │ Hit 93.1%              │Read BW       │                        │                │                        │                │                        ││                        ││                        │
   │                              │Read   :   6.55e+04 req │ █████████░             │1.674 GB/s    │                        │                │                        │                │                        ││                        ││                        │
   │                              │<---------------------- │                        │<------------ │                        │                │                        │                │                        ││                        ││                        │
   │                              │                        ╰────────────────────────╯              │                        │                │                        │                │                        ││                        ││                        │
   │                              │                        ╭───────── L1I ──────────╮              │                        │                │                        │                │                        ││                        ││                        │
   │                              │ICACHE                  │ Hit 93.2%              │Read BW       │                        │                │                        │                │                        ││                        ││                        │
   │                              │Read   :   6.55e+04 req │ █████████░             │6.696 GB/s    │                        │                │                        │                │                        ││                        ││                        │
   │                              │<---------------------- │                        │<------------ │                        │                │                        │                │                        ││                        ││                        │
   ╰──────────────────────────────╯                        ╰────────────────────────╯              ╰────────────────────────╯                ╰────────────────────────╯                ╰────────────────────────╯╰────────────────────────╯╰────────────────────────╯

                                                                                                                                                ||  Read BW    0.000 GB/s
                                                                                                                                                ||  Write BW   0.000 GB/s
                                                                                                                                                ||  Atomic BW  0.000 GB/s
                                                                                                                                             ╭─────────────────────────────────────────╮
                                                                                                                                             │ PCIe (to CPU or Non-xGMI connected GPU) │
                                                                                                                                             ╰─────────────────────────────────────────╯

   Legend: <---- Read  ----> Write  <---> Atomic  █ Util %  █ Hit %

.. _cli-memory-chart-viewing:

The memory chart is a wide diagram whose width follows its content. It does not
shrink to fit the terminal, so in a narrow window every chart line wraps and the
boxes, arrows, and bandwidth labels no longer line up. Widening the window until one
chart line fits on a single row fixes this. If you cannot resize, use one of the
following instead.

Pipe the output into ``less``. ``-S`` cuts long lines instead of wrapping them,
and ``-R`` shows the colored log lines above the chart as color rather than
escape codes. Use the left and right arrow keys to scroll across the chart:

.. code-block:: shell

   $ rocprof-compute analyze -p workloads/vcopy/MI200/ -b 3 | less -RS

You can also send the output to an editor, for example Visual Studio Code:

.. code-block:: shell

   $ rocprof-compute analyze -p workloads/vcopy/MI200/ -b 3 | code -

The chart is colored only when it is printed straight to a terminal, so it is
plain text in both of the preceding commands.

To print the block as tables instead of the diagram, use ``--debug-table-view``
(see :ref:`cli-debug-options`).

**Empirical hierarchical roofline:**

.. code-block:: shell-session

   $ rocprof-compute analyze -p workloads/rocflop/MI350/ --roofline

   --------------------------------------------------------------------------------
   4. Roofline

   Interactive roofline plot saved to /home/user/workloads/rocflop/MI350/empirRoof_gpu-0.html

   (4.1) Per-Kernel Roofline Metrics and (4.2) AI Plot Points

   Kernel 0: matmul_fp32_throughput(float*, float
   __vector(4)*, int) (25.8%)
     |
     ├─ 4.1 Roofline Rate Metrics:
     |   ╒══════════════════╤═════════════════════════╤═══════════════════════════╤═══════════╤═════════╤════════════════════╕
     |   │ Metric_View_ID   │ Metric_ID               │ Metric                    │     Value │ Unit    │   Peak (Empirical) │
     |   ╞══════════════════╪═════════════════════════╪═══════════════════════════╪═══════════╪═════════╪════════════════════╡
     |   │ 4.1.0            │ compute.valu_flops_f16  │ VALU FLOPs (F16)          │      0.00 │ GFLOP/s │          142517.68 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.1            │ compute.valu_flops_f32  │ VALU FLOPs (F32)          │      0.02 │ GFLOP/s │          138417.31 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.2            │ compute.valu_flops_f64  │ VALU FLOPs (F64)          │      0.00 │ GFLOP/s │           71032.25 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.3            │ compute.mfma_flops_f64  │ MFMA FLOPs (F64)          │      0.00 │ GFLOP/s │           71393.34 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.4            │ compute.mfma_flops_f32  │ MFMA FLOPs (F32)          │ 136910.24 │ GFLOP/s │          142306.03 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.5            │ compute.mfma_flops_f16  │ MFMA FLOPs (F16)          │      0.00 │ GFLOP/s │         1798006.02 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.6            │ compute.mfma_flops_bf16 │ MFMA FLOPs (BF16)         │      0.00 │ GFLOP/s │         1995155.48 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.7            │ compute.mfma_flops_f8   │ MFMA FLOPs (F8)           │      0.00 │ GFLOP/s │         2102411.64 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.8            │ compute.mfma_flops_mxf8 │ MFMA FLOPs (MXF8)         │      0.00 │ GFLOP/s │         4351567.55 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.9            │ compute.mfma_flops_f6f4 │ MFMA FLOPs (F6F4)         │      0.00 │ GFLOP/s │         7580984.79 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.10           │ compute.mfma_iops_int8  │ MFMA IOPs (INT8)          │      0.00 │ GIOP/s  │         4068095.74 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.11           │ fabric.hbm_bw           │ HBM Bandwidth             │      0.11 │ GB/s    │            7211.10 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.12           │ vl1d.l2_bw              │ L2 Cache Bandwidth        │      0.18 │ GB/s    │           31634.90 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.13           │ vl1d.cache_bw           │ vL1D Cache Bandwidth      │      0.11 │ GB/s    │           33926.07 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼───────────┼─────────┼────────────────────┤
     |   │ 4.1.14           │ lds.theoretical_bw      │ Theoretical LDS Bandwidth │      0.00 │ GB/s    │           62105.12 │
     |   ╘══════════════════╧═════════════════════════╧═══════════════════════════╧═══════════╧═════════╧════════════════════╛
     ├─ 4.2 Roofline AI Plot Points:
     |   ╒══════════════════╤═════════════════════╤══════════════════════╤════════════════════╤════════════╕
     |   │ Metric_View_ID   │ Metric_ID           │ Metric               │ Value              │ Unit       │
     |   ╞══════════════════╪═════════════════════╪══════════════════════╪════════════════════╪════════════╡
     |   │ 4.2.0            │ fabric.ai_hbm       │ AI HBM               │ 1198232.5845514394 │ FLOPs/Byte │
     |   ├──────────────────┼─────────────────────┼──────────────────────┼────────────────────┼────────────┤
     |   │ 4.2.1            │ l2.ai               │ AI L2                │ 762602.760461121   │ FLOPs/Byte │
     |   ├──────────────────┼─────────────────────┼──────────────────────┼────────────────────┼────────────┤
     |   │ 4.2.2            │ vl1d.ai             │ AI L1                │ 1198373.6291442553 │ FLOPs/Byte │
     |   ├──────────────────┼─────────────────────┼──────────────────────┼────────────────────┼────────────┤
     |   │ 4.2.3            │ lds.ai              │ AI LDS               │ N/A                │ FLOPs/Byte │
     |   ├──────────────────┼─────────────────────┼──────────────────────┼────────────────────┼────────────┤
     |   │ 4.2.4            │ compute.total_flops │ Performance (GFLOPs) │ 136910.2642160704  │ GFLOP/s    │
     |   ╘══════════════════╧═════════════════════╧══════════════════════╧════════════════════╧════════════╛

   ...

Open the saved HTML file in a browser for the interactive roofline plot. See :ref:`roofline-html-generation`.

.. note::
   * Visualized memory chart is only supported in single run analysis. In multiple runs comparison mode, it is switched back to basic table view.
   * Visualized memory chart is drawn at a fixed width and needs a wide terminal. See :ref:`cli-memory-chart-viewing` if it wraps.

.. _cli-list-metrics:

2. Use ``--list-metrics`` to list the blocks the workload profiled,
   and add block IDs or aliases to list their metrics. See :ref:`list-metrics`.

   .. code-block:: shell-session

      $ rocprof-compute analyze -p workloads/vcopy/MI200/ --list-metrics
      $ rocprof-compute analyze -p workloads/vcopy/MI200/ --list-metrics sol

   On MI300 and MI350 series GPUs, block **1 (System Info)** also reports compute
   and memory partition modes. See :doc:`/conceptual/cdna/compute-memory-partition`
   for how those fields affect metric normalization.

3. Choose your own customized subset of metrics with the ``-b`` (or ``--block``)
   option.
   The following snippet shows how to generate a report containing only metric 2
   (:doc:`System Speed-of-Light </conceptual/cdna/system-speed-of-light>`).

   .. code-block:: shell-session

      $ rocprof-compute analyze -p workloads/vcopy/MI200/ -b 2

      --------
      Analyze
      --------

      --------------------------------------------------------------------------------
      1. Top Stat
      ╒════╤══════════════════════════════════════════╤═════════╤═══════════╤════════════╤══════════════╤════════╕
      │    │ KernelName                               │   Count │   Sum(ns) │   Mean(ns) │   Median(ns) │    Pct │
      ╞════╪══════════════════════════════════════════╪═════════╪═══════════╪════════════╪══════════════╪════════╡
      │  0 │ vecCopy(double*, double*, double*, int,  │       1 │  20000.00 │   20000.00 │     20000.00 │ 100.00 │
      │    │ int) [clone .kd]                         │         │           │            │              │        │
      ╘════╧══════════════════════════════════════════╧═════════╧═══════════╧════════════╧══════════════╧════════╛


      --------------------------------------------------------------------------------
      2. System Speed-of-Light
      2.1 GPU Speed-of-Light
      ╒══════════════════╤════════════════════════╤══════════════════════════════════════╤══════════╤═════════════╤═════════╤═══════════════════╕
      │ Metric_View_ID   │ Metric_ID              │ Metric                               │      Avg │ Unit        │ Peak    │ Percent of Peak   │
      ╞══════════════════╪════════════════════════╪══════════════════════════════════════╪══════════╪═════════════╪═════════╪═══════════════════╡
      │ 2.1.0            │ lds.theoretical_bw     │ Theoretical LDS Bandwidth            │     0.00 │ GB/s        │ 72089.6 │ 0.0               │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.1            │ vl1d.cache_bw          │ vL1D Cache Bandwidth                 │     6.17 │ TB/s        │ 36.04   │ 17.12             │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.2            │ l2.bw                  │ L2 Cache Bandwidth                   │     4.41 │ TB/s        │ 36.04   │ 12.24             │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.3            │ fabric.rd_bw           │ L2-Fabric Read Bandwidth             │     1.51 │ TB/s        │ 7.78    │ 19.41             │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.4            │ fabric.wr_atomic_bw    │ L2-Fabric Write and Atomic Bandwidth │     1.51 │ TB/s        │ 7.78    │ 19.41             │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.5            │ dispatch.kernel_time   │ Kernel Time                          │  5544.00 │ Nanoseconds │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.6            │ grbm.gui_active_cycles │ Kernel Time (Cycles)                 │ 27081.33 │ Cycles      │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.7            │ compute.cu_util        │ CU Utilization                       │    22.74 │ Percent     │ N/A     │ N/A               │
      ╘══════════════════╧════════════════════════╧══════════════════════════════════════╧══════════╧═════════════╧═════════╧═══════════════════╛
      2.2 Compute Throughput
      ╒══════════════════╤═════════════════════════╤════════════════════╤═══════╤════════════════════════╤═══════════╤═══════════════════╕
      │ Metric_View_ID   │ Metric_ID               │ Metric             │   Avg │ Unit                   │ Peak      │ Percent of Peak   │
      ╞══════════════════╪═════════════════════════╪════════════════════╪═══════╪════════════════════════╪═══════════╪═══════════════════╡
      │ 2.2.0            │ compute.valu_flops      │ VALU FLOPs         │  0.00 │ GFLOP/s                │ 72089.6   │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.1            │ compute.mfma_flops_f8   │ MFMA FLOPs (F8)    │  0.00 │ GFLOP/s                │ 4613734.4 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.2            │ compute.mfma_flops_bf16 │ MFMA FLOPs (BF16)  │  0.00 │ GFLOP/s                │ 2306867.2 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.3            │ compute.mfma_flops_f16  │ MFMA FLOPs (F16)   │  0.00 │ GFLOP/s                │ 2306867.2 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.4            │ compute.mfma_flops_f32  │ MFMA FLOPs (F32)   │  0.00 │ GFLOP/s                │ 144179.2  │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.5            │ compute.mfma_flops_f64  │ MFMA FLOPs (F64)   │  0.00 │ GFLOP/s                │ 72089.6   │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.6            │ compute.mfma_flops_f6f4 │ MFMA FLOPs (F6F4)  │  0.00 │ GFLOP/s                │ 9480908.8 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.7            │ compute.mfma_iops_int8  │ MFMA IOPs (INT8)   │  0.00 │ GIOP/s                 │ 4613734.4 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.8            │ compute.salu_util       │ SALU Utilization   │  1.65 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.9            │ compute.valu_util       │ VALU Utilization   │  1.42 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.10           │ compute.mfma_util       │ MFMA Utilization   │  0.00 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.11           │ compute.vmem_util       │ VMEM Utilization   │  0.47 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.12           │ compute.branch_util     │ Branch Utilization │  0.47 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.13           │ compute.ipc             │ IPC                │  0.21 │ Instructions per Cycle │ 5.0       │ 4.16              │
      ╘══════════════════╧═════════════════════════╧════════════════════╧═══════╧════════════════════════╧═══════════╧═══════════════════╛
      2.3 Memory Throughput
      ╒══════════════════╤════════════════════════╤════════════════════════════════════════════╤════════╤═════════╤═════════╤═══════════════════╕
      │ Metric_View_ID   │ Metric_ID              │ Metric                                     │    Avg │ Unit    │ Peak    │ Percent of Peak   │
      ╞══════════════════╪════════════════════════╪════════════════════════════════════════════╪════════╪═════════╪═════════╪═══════════════════╡
      │ 2.3.0            │ vl1d.cache_bw          │ vL1D Cache Bandwidth                       │   6.17 │ TB/s    │ 36.04   │ 17.12             │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.1            │ vl1d.util              │ vL1D Utilization                           │  49.80 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.2            │ lds.theoretical_bw     │ Theoretical LDS Bandwidth                  │   0.00 │ GB/s    │ 72089.6 │ 0.0               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.3            │ lds.util               │ LDS Utilization                            │   0.00 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.4            │ l2.hit_rate            │ L2 Cache Hit Rate                          │  33.56 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.5            │ l2.bw                  │ L2 Cache Bandwidth                         │   4.41 │ TB/s    │ 36.04   │ 12.24             │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.6            │ l2.util                │ L2 Utilization                             │  30.70 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.7            │ fabric.rd_bw           │ L2-Fabric Read Bandwidth                   │   1.51 │ TB/s    │ 7.78    │ 19.41             │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.8            │ fabric.wr_atomic_bw    │ L2-Fabric Write and Atomic Bandwidth       │   1.51 │ TB/s    │ 7.78    │ 19.41             │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.9            │ sl1d.bw                │ sL1D Cache Bandwidth                       │ 760.20 │ GB/s    │ 18022.4 │ 4.22              │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.10           │ sl1d.hit_rate_excl_dup │ sL1D Hit Rate (Excluding Duplicate Misses) │  99.76 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.11           │ l1i.hit_rate_excl_dup  │ L1I Hit Rate (Excluding Duplicate Misses)  │  99.76 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.12           │ l1i.bw                 │ L1I Bandwidth                              │ 756.55 │ GB/s    │ 18022.4 │ 4.2               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.13           │ ta.busy                │ Address Processing Unit Busy               │  12.07 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.14           │ td.busy                │ Data-Return Busy                           │  16.74 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.15           │ l1i.l2_bw              │ L1I-L2 Bandwidth                           │   6.70 │ GB/s    │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.16           │ sl1d.l2_bw             │ sL1D-L2 Bandwidth                          │   1.67 │ GB/s    │ N/A     │ N/A               │
      ╘══════════════════╧════════════════════════╧════════════════════════════════════════════╧════════╧═════════╧═════════╧═══════════════════╛

   Alternatively, use the option ``-b`` (or ``--block``) with block alias(es).
   The following snippet shows how to generate a report containing only metric 2 with the alias equivalent of ``sol``

   .. code-block:: shell-session

      $ rocprof-compute analyze -p workloads/vcopy/MI200/ -b sol

      --------
      Analyze
      --------

      --------------------------------------------------------------------------------
      1. Top Stat
      ╒════╤══════════════════════════════════════════╤═════════╤═══════════╤════════════╤══════════════╤════════╕
      │    │ KernelName                               │   Count │   Sum(ns) │   Mean(ns) │   Median(ns) │    Pct │
      ╞════╪══════════════════════════════════════════╪═════════╪═══════════╪════════════╪══════════════╪════════╡
      │  0 │ vecCopy(double*, double*, double*, int,  │       1 │  20000.00 │   20000.00 │     20000.00 │ 100.00 │
      │    │ int) [clone .kd]                         │         │           │            │              │        │
      ╘════╧══════════════════════════════════════════╧═════════╧═══════════╧════════════╧══════════════╧════════╛


      --------------------------------------------------------------------------------
      2. System Speed-of-Light
      2.1 GPU Speed-of-Light
      ╒══════════════════╤════════════════════════╤══════════════════════════════════════╤══════════╤═════════════╤═════════╤═══════════════════╕
      │ Metric_View_ID   │ Metric_ID              │ Metric                               │      Avg │ Unit        │ Peak    │ Percent of Peak   │
      ╞══════════════════╪════════════════════════╪══════════════════════════════════════╪══════════╪═════════════╪═════════╪═══════════════════╡
      │ 2.1.0            │ lds.theoretical_bw     │ Theoretical LDS Bandwidth            │     0.00 │ GB/s        │ 72089.6 │ 0.0               │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.1            │ vl1d.cache_bw          │ vL1D Cache Bandwidth                 │     6.17 │ TB/s        │ 36.04   │ 17.12             │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.2            │ l2.bw                  │ L2 Cache Bandwidth                   │     4.41 │ TB/s        │ 36.04   │ 12.24             │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.3            │ fabric.rd_bw           │ L2-Fabric Read Bandwidth             │     1.51 │ TB/s        │ 7.78    │ 19.41             │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.4            │ fabric.wr_atomic_bw    │ L2-Fabric Write and Atomic Bandwidth │     1.51 │ TB/s        │ 7.78    │ 19.41             │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.5            │ dispatch.kernel_time   │ Kernel Time                          │  5544.00 │ Nanoseconds │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.6            │ grbm.gui_active_cycles │ Kernel Time (Cycles)                 │ 27081.33 │ Cycles      │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼──────────────────────────────────────┼──────────┼─────────────┼─────────┼───────────────────┤
      │ 2.1.7            │ compute.cu_util        │ CU Utilization                       │    22.74 │ Percent     │ N/A     │ N/A               │
      ╘══════════════════╧════════════════════════╧══════════════════════════════════════╧══════════╧═════════════╧═════════╧═══════════════════╛
      2.2 Compute Throughput
      ╒══════════════════╤═════════════════════════╤════════════════════╤═══════╤════════════════════════╤═══════════╤═══════════════════╕
      │ Metric_View_ID   │ Metric_ID               │ Metric             │   Avg │ Unit                   │ Peak      │ Percent of Peak   │
      ╞══════════════════╪═════════════════════════╪════════════════════╪═══════╪════════════════════════╪═══════════╪═══════════════════╡
      │ 2.2.0            │ compute.valu_flops      │ VALU FLOPs         │  0.00 │ GFLOP/s                │ 72089.6   │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.1            │ compute.mfma_flops_f8   │ MFMA FLOPs (F8)    │  0.00 │ GFLOP/s                │ 4613734.4 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.2            │ compute.mfma_flops_bf16 │ MFMA FLOPs (BF16)  │  0.00 │ GFLOP/s                │ 2306867.2 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.3            │ compute.mfma_flops_f16  │ MFMA FLOPs (F16)   │  0.00 │ GFLOP/s                │ 2306867.2 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.4            │ compute.mfma_flops_f32  │ MFMA FLOPs (F32)   │  0.00 │ GFLOP/s                │ 144179.2  │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.5            │ compute.mfma_flops_f64  │ MFMA FLOPs (F64)   │  0.00 │ GFLOP/s                │ 72089.6   │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.6            │ compute.mfma_flops_f6f4 │ MFMA FLOPs (F6F4)  │  0.00 │ GFLOP/s                │ 9480908.8 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.7            │ compute.mfma_iops_int8  │ MFMA IOPs (INT8)   │  0.00 │ GIOP/s                 │ 4613734.4 │ 0.0               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.8            │ compute.salu_util       │ SALU Utilization   │  1.65 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.9            │ compute.valu_util       │ VALU Utilization   │  1.42 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.10           │ compute.mfma_util       │ MFMA Utilization   │  0.00 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.11           │ compute.vmem_util       │ VMEM Utilization   │  0.47 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.12           │ compute.branch_util     │ Branch Utilization │  0.47 │ Percent                │ N/A       │ N/A               │
      ├──────────────────┼─────────────────────────┼────────────────────┼───────┼────────────────────────┼───────────┼───────────────────┤
      │ 2.2.13           │ compute.ipc             │ IPC                │  0.21 │ Instructions per Cycle │ 5.0       │ 4.16              │
      ╘══════════════════╧═════════════════════════╧════════════════════╧═══════╧════════════════════════╧═══════════╧═══════════════════╛
      2.3 Memory Throughput
      ╒══════════════════╤════════════════════════╤════════════════════════════════════════════╤════════╤═════════╤═════════╤═══════════════════╕
      │ Metric_View_ID   │ Metric_ID              │ Metric                                     │    Avg │ Unit    │ Peak    │ Percent of Peak   │
      ╞══════════════════╪════════════════════════╪════════════════════════════════════════════╪════════╪═════════╪═════════╪═══════════════════╡
      │ 2.3.0            │ vl1d.cache_bw          │ vL1D Cache Bandwidth                       │   6.17 │ TB/s    │ 36.04   │ 17.12             │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.1            │ vl1d.util              │ vL1D Utilization                           │  49.80 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.2            │ lds.theoretical_bw     │ Theoretical LDS Bandwidth                  │   0.00 │ GB/s    │ 72089.6 │ 0.0               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.3            │ lds.util               │ LDS Utilization                            │   0.00 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.4            │ l2.hit_rate            │ L2 Cache Hit Rate                          │  33.56 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.5            │ l2.bw                  │ L2 Cache Bandwidth                         │   4.41 │ TB/s    │ 36.04   │ 12.24             │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.6            │ l2.util                │ L2 Utilization                             │  30.70 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.7            │ fabric.rd_bw           │ L2-Fabric Read Bandwidth                   │   1.51 │ TB/s    │ 7.78    │ 19.41             │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.8            │ fabric.wr_atomic_bw    │ L2-Fabric Write and Atomic Bandwidth       │   1.51 │ TB/s    │ 7.78    │ 19.41             │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.9            │ sl1d.bw                │ sL1D Cache Bandwidth                       │ 760.20 │ GB/s    │ 18022.4 │ 4.22              │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.10           │ sl1d.hit_rate_excl_dup │ sL1D Hit Rate (Excluding Duplicate Misses) │  99.76 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.11           │ l1i.hit_rate_excl_dup  │ L1I Hit Rate (Excluding Duplicate Misses)  │  99.76 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.12           │ l1i.bw                 │ L1I Bandwidth                              │ 756.55 │ GB/s    │ 18022.4 │ 4.2               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.13           │ ta.busy                │ Address Processing Unit Busy               │  12.07 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.14           │ td.busy                │ Data-Return Busy                           │  16.74 │ Percent │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.15           │ l1i.l2_bw              │ L1I-L2 Bandwidth                           │   6.70 │ GB/s    │ N/A     │ N/A               │
      ├──────────────────┼────────────────────────┼────────────────────────────────────────────┼────────┼─────────┼─────────┼───────────────────┤
      │ 2.3.16           │ sl1d.l2_bw             │ sL1D-L2 Bandwidth                          │   1.67 │ GB/s    │ N/A     │ N/A               │
      ╘══════════════════╧════════════════════════╧════════════════════════════════════════════╧════════╧═════════╧═════════╧═══════════════════╛

   You can also pass metric ids to ``-b``. ``--list-metrics`` lists them. For
   example, ``-b compute.salu_util`` shows SALU Utilization in every table that
   includes it.

   .. important::

      Metric view ids, such as ``2.1.7``, are deprecated and will be removed in
      a future release. A metric view id is the position of a metric in the
      report, so it can change between releases. Analyze prints the metric id
      to use instead.

   .. note::

      Some cells may be blank indicating a missing or unavailable hardware
      counter or NULL value.

4. Optimize the application, iterate, and re-profile to inspect performance
   changes.

5. Redo a comprehensive analysis with ROCm Compute Profiler CLI at any optimization
   milestone.

.. _cli-analysis-options:

More analysis options
=====================

**Single run**

.. code-block:: shell

   $ rocprof-compute analyze -p workloads/vcopy/MI200/

**List top kernels and dispatches**

.. code-block:: shell

   $ rocprof-compute analyze -p workloads/vcopy/MI200/  --list-stats

.. note::

   ``--list-stats`` supports the default ``stdout`` output and ``--output-format txt``.
   Combining it with ``--output-format csv`` or ``--output-format db`` exits with an error.


**List metrics of selected blocks** (see :ref:`list-metrics`)

.. code-block:: shell

   $ rocprof-compute analyze -p workloads/vcopy/MI200/  --list-metrics sol 12

**Show System Speed-of-Light and CS_Busy blocks only**

.. code-block:: shell

   $ rocprof-compute analyze -p workloads/vcopy/MI200/  -b 2  5.1.0

.. note::

   You can filter a single metric or the whole hardware component by its ID. In
   this case, ``1`` is the ID for System Speed-of-Light and ``5.1.0`` the ID for
   GPU Busy Cycles metric.


**Filter kernels**

First, list the top kernels in your application using `--list-stats`.

.. code-block::

   $ rocprof-compute analyze -p workloads/vcopy/MI200/ --list-stats

   Analysis mode = cli
   [analysis] deriving rocprofiler-compute metrics...

   --------------------------------------------------------------------------------
   Detected Kernels (sorted descending by duration)
   ╒════╤══════════════════════════════════════════════╕
   │    │ Kernel_Name                                  │
   ╞════╪══════════════════════════════════════════════╡
   │  0 │ vecCopy(double*, double*, double*, int, int) │
   ╘════╧══════════════════════════════════════════════╛

   --------------------------------------------------------------------------------
   Dispatch list
   ╒════╤═══════════════╤══════════════════════════════════════════════╤══════════╕
   │    │   Dispatch_ID │ Kernel_Name                                  │   GPU_ID │
   ╞════╪═══════════════╪══════════════════════════════════════════════╪══════════╡
   │  0 │             1 │ vecCopy(double*, double*, double*, int, int) │        0 │
   ╘════╧═══════════════╧══════════════════════════════════════════════╧══════════╛

Second, select the index of the kernel you would like to filter; for example,
``vecCopy(double*, double*, double*, int, int) [clone .kd]`` at index ``0``.
Then, use this index to apply the filter via ``-k`` or ``--kernel``.

.. code-block:: shell-session

   $ rocprof-compute analyze -p workloads/vcopy/MI200/ -k 0

   Analysis mode = cli
   [analysis] deriving rocprofiler-compute metrics...

   --------------------------------------------------------------------------------
   0. Top Stats
   0.1 Top Kernels
   ╒════╤══════════════════════════════════════════╤═════════╤═══════════╤════════════╤══════════════╤════════╤═════╕
   │    │ Kernel_Name                              │   Count │   Sum(ns) │   Mean(ns) │   Median(ns) │    Pct │ S   │
   ╞════╪══════════════════════════════════════════╪═════════╪═══════════╪════════════╪══════════════╪════════╪═════╡
   │  0 │ vecCopy(double*, double*, double*, int,  │    1.00 │  18560.00 │   18560.00 │     18560.00 │ 100.00 │ *   │
   │    │ int)                                     │         │           │            │              │        │     │
   ╘════╧══════════════════════════════════════════╧═════════╧═══════════╧════════════╧══════════════╧════════╧═════╛
   ...

You should see your filtered kernels indicated by an asterisk in the **Top
Stats** table.

.. _per-kernel-roofline:

**Per-kernel roofline analysis**

When analyzing specific kernels, the roofline analysis provides detailed metrics for each filtered kernel:

.. code-block:: shell-session

   $ rocprof-compute analyze -p workloads/vcopy/MI350/ -k 0 -b 4

This generates enhanced roofline output showing per-kernel performance rates and arithmetic intensity calculations:

.. code-block:: text

   --------------------------------------------------------------------------------
   4. Roofline

   Interactive roofline plot saved to /home/user/workloads/vcopy/MI350/empirRoof_gpu-0_0.html

   (4.1) Per-Kernel Roofline Metrics and (4.2) AI Plot Points

   Kernel 0: vecCopy(double*, double*, double*, int,
   int) (100.0%)
     |
     ├─ 4.1 Roofline Rate Metrics:
     |   ╒══════════════════╤═════════════════════════╤═══════════════════════════╤═════════╤═════════╤════════════════════╕
     |   │ Metric_View_ID   │ Metric_ID               │ Metric                    │   Value │ Unit    │   Peak (Empirical) │
     |   ╞══════════════════╪═════════════════════════╪═══════════════════════════╪═════════╪═════════╪════════════════════╡
     |   │ 4.1.0            │ compute.valu_flops_f16  │ VALU FLOPs (F16)          │    0.00 │ GFLOP/s │          142357.14 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.1            │ compute.valu_flops_f32  │ VALU FLOPs (F32)          │    0.00 │ GFLOP/s │          138529.95 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.2            │ compute.valu_flops_f64  │ VALU FLOPs (F64)          │    0.00 │ GFLOP/s │           71059.89 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.3            │ compute.mfma_flops_f64  │ MFMA FLOPs (F64)          │    0.00 │ GFLOP/s │           71401.69 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.4            │ compute.mfma_flops_f32  │ MFMA FLOPs (F32)          │    0.00 │ GFLOP/s │          142281.12 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.5            │ compute.mfma_flops_f16  │ MFMA FLOPs (F16)          │    0.00 │ GFLOP/s │         1818561.42 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.6            │ compute.mfma_flops_bf16 │ MFMA FLOPs (BF16)         │    0.00 │ GFLOP/s │         1970839.20 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.7            │ compute.mfma_flops_f8   │ MFMA FLOPs (F8)           │    0.00 │ GFLOP/s │         2111071.31 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.8            │ compute.mfma_flops_mxf8 │ MFMA FLOPs (MXF8)         │    0.00 │ GFLOP/s │         4386388.47 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.9            │ compute.mfma_flops_f6f4 │ MFMA FLOPs (F6F4)         │    0.00 │ GFLOP/s │         7628924.40 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.10           │ compute.mfma_iops_int8  │ MFMA IOPs (INT8)          │    0.00 │ GIOP/s  │         4082246.48 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.11           │ fabric.hbm_bw           │ HBM Bandwidth             │ 2338.73 │ GB/s    │            6913.45 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.12           │ vl1d.l2_bw              │ L2 Cache Bandwidth        │ 3495.25 │ GB/s    │           31672.51 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.13           │ vl1d.cache_bw           │ vL1D Cache Bandwidth      │ 4686.37 │ GB/s    │           34012.90 │
     |   ├──────────────────┼─────────────────────────┼───────────────────────────┼─────────┼─────────┼────────────────────┤
     |   │ 4.1.14           │ lds.theoretical_bw      │ Theoretical LDS Bandwidth │    0.00 │ GB/s    │           62708.72 │
     |   ╘══════════════════╧═════════════════════════╧═══════════════════════════╧═════════╧═════════╧════════════════════╛
     ├─ 4.2 Roofline AI Plot Points:
     |   ╒══════════════════╤═════════════════════╤══════════════════════╤═════════╤════════════╕
     |   │ Metric_View_ID   │ Metric_ID           │ Metric               │ Value   │ Unit       │
     |   ╞══════════════════╪═════════════════════╪══════════════════════╪═════════╪════════════╡
     |   │ 4.2.0            │ fabric.ai_hbm       │ AI HBM               │ 0.0     │ FLOPs/Byte │
     |   ├──────────────────┼─────────────────────┼──────────────────────┼─────────┼────────────┤
     |   │ 4.2.1            │ l2.ai               │ AI L2                │ 0.0     │ FLOPs/Byte │
     |   ├──────────────────┼─────────────────────┼──────────────────────┼─────────┼────────────┤
     |   │ 4.2.2            │ vl1d.ai             │ AI L1                │ 0.0     │ FLOPs/Byte │
     |   ├──────────────────┼─────────────────────┼──────────────────────┼─────────┼────────────┤
     |   │ 4.2.3            │ lds.ai              │ AI LDS               │ N/A     │ FLOPs/Byte │
     |   ├──────────────────┼─────────────────────┼──────────────────────┼─────────┼────────────┤
     |   │ 4.2.4            │ compute.total_flops │ Performance (GFLOPs) │ 0.0     │ GFLOP/s    │
     |   ╘══════════════════╧═════════════════════╧══════════════════════╧═════════╧════════════╛

The per-kernel analysis uses YAML-based metric evaluation for accurate calculations.

Analyze multiple kernels for comparison:

.. code-block:: shell-session

   $ rocprof-compute analyze -p workloads/vcopy/MI200/ -k 0 1 2 -b 4

.. _roofline-html-generation:

**Roofline HTML generation**

Roofline HTML plots are generated during analyze mode. Profile mode creates
``roofline.csv`` containing microbenchmark data, and analyze mode uses this
data to produce interactive HTML roofline charts.

.. note::
   Matrix multiplication performance data will vary depending on which architecture is profiled:

   * gfx9 (CDNA1/2/3/4) supports Matrix Fused MultiplyAdd (MFMA).
   * gfx10+ (RDNA3+) supports Wave Matrix Multiply Accumulate (WMMA).

   CDNA4+ also supports Microscaling formats, which can be identified by the "MX" prefix in datatypes. More details and other resources about MX per CDNA architecture can be found at `AMD CDNA Architecture <https://www.amd.com/en/technologies/cdna.html>`_.

   Additionally, the cache level data available for analysis is dependent on the memory hierarchy levels of the architecture. See the :ref:`CDNA Performance Model <cdna-performance-model>` or :ref:`RDNA Performance Model <rdna-performance-model>` pages to view more information about the hardware blocks and cache levels supported in each architecture.

Two-step workflow:

.. code-block:: shell-session

   # Step 1: Profile to generate roofline.csv
   $ rocprof-compute profile --name vcopy --roofline -- tests/vcopy -n 1048576 -b 256

   # Step 2: Analyze to generate HTML roofline plots
   $ rocprof-compute analyze -p workloads/vcopy/MI300A_A1/ -b 4

Interactive Roofline HTML:

* Use the *AI axis* selector to choose one memory level per kernel, *All peaks* to plot every level at once, or *Limited by* to show each kernel's limiting memory-level point (falling back to its leftmost point when no memory-level limiter is available).
  Isolating one kernel shows it across all available memory levels.
* Use the *Precision* selector to choose one or more arithmetic precision's peak roofline to display on the plot.
* Use the *Kernels* and *Bandwidth rooflines* panels to isolate, multi-select, or reset plotted items. The *Runtime shown* slider filters to the heaviest kernels that reach the selected GPU resident-time cutoff.
* Hover over kernel dots and rooflines to see arithmetic intensity, throughput, roofline percentage, limiter, runtime, bandwidth, and compute-peak details.
* Drag to pan, scroll to zoom, double-click or use *Reset zoom* to re-frame the chart, use *Export PNG* to save the current view, and use *Theme toggle* to switch between light and dark modes.

Below is an example of the interactive HTML plot:

.. image:: ../../data/analyze/cli/roofline_html_interact.png
   :align: center
   :alt: HTML interactive plot
   :width: 800

.. _roofline-detailed-csv:

**Roofline detailed CSV export**

Analyze mode writes one CSV file per floating-point precision into the workload
directory. Each file is named ``roofline_detailed_<dtype>.csv``, where
``<dtype>`` is the precision label (for example ``FP32``, ``FP16``, ``FP8``).
A file is written only for precisions that have valid roofline ceiling data.

.. note::

   Integer datatypes (I8, I32, I64) are not included in the CSV export.
   The roofline analysis currently measures floating-point operations only,
   so integer CSVs are skipped to avoid reporting misleading values.

The CSV contains one row per profiled kernel. Columns fall into three groups:
kernel identity and timing, limiter and performance, and per-memory-level
bandwidth.

**Kernel identity and timing columns**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Column
     - Description
   * - Kernel
     - Kernel name.
   * - Total FLOPs
     - Estimated total floating-point operations, computed as
       ``Performance (GFLOPs/s) * Duration (ns)``.
   * - Dispatch Count (%)
     - Percentage of total application dispatches that this kernel represents.
   * - Dispatch Count
     - Number of dispatches of this kernel.
   * - Dispatch Count Total
     - Total dispatches across all kernels in the workload.
   * - Duration (%)
     - Percentage of total GPU time spent in this kernel.
   * - Duration (ns)
     - Aggregate wall time of this kernel in nanoseconds.
   * - Duration Total (ns)
     - Total GPU time across all kernels in the workload.

**Limiter and performance columns**

These five columns change per precision because they depend on the compute
ceiling, which varies by datatype. All other columns are identical across
the per-dtype files.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Column
     - Description
   * - Limiter Category
     - Whether the kernel is limited by ``Memory`` or ``Compute``.
   * - Limiter Detail
     - The specific limiter, for example ``HBM`` or ``FP32``.
   * - Performance (GFLOPs/s)
     - Achieved throughput of the kernel.
   * - Performance (%)
     - Achieved throughput as a percentage of the roofline peak for this
       precision.
   * - Roofline Peak (GFLOPs/s)
     - Peak throughput of the limiter ceiling for this precision.

**Per-memory-level columns**

The following four columns repeat for each memory level in the cache
hierarchy. The levels depend on the GPU architecture (for example ``L1``,
``L2``, ``HBM`` on CDNA, or ``L0``, ``VRAM`` on RDNA4). Each level name
replaces ``{Level}`` in the column header.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Column
     - Description
   * - {Level} AI
     - Arithmetic intensity at this memory level, in FLOPs per byte.
   * - {Level} Bandwidth Used (%)
     - Achieved bandwidth as a percentage of the peak bandwidth at this level.
   * - {Level} Bandwidth Used (GB/s)
     - Achieved bandwidth in GB/s, computed as
       ``Performance (GFLOPs/s) / AI``.
   * - {Level} Bandwidth Peak (GB/s)
     - Empirical peak bandwidth at this memory level.

The CSV is generated alongside the interactive HTML roofline plot during
analyze mode. No extra flags are needed.

.. code-block:: shell-session

   $ ls workloads/vcopy/MI350/roofline_detailed_*.csv
   workloads/vcopy/MI350/roofline_detailed_FP16.csv
   workloads/vcopy/MI350/roofline_detailed_FP32.csv
   workloads/vcopy/MI350/roofline_detailed_FP64.csv

.. _analysis-baseline-comparison:

**Baseline comparison**

Baseline comparison allows for checking A/B effect. Currently baseline comparison is limited to the same :ref:`SoC <def-soc>`. Cross-comparison between SoCs is in development.

For both the Current Workload and the Baseline Workload, you can independently setup the following filters to allow fine grained comparisons:

* Workload Name with ``--path``
* GPU ID filtering (multi-selection) with ``--gpu-id``
* Kernel Name filtering (multi-selection) with ``--kernel``
* Dispatch ID filtering (regex filtering) with ``--dispatch``
* ROCm Compute Profiler panels/blocks (multi-selection) with ``--block``

.. code-block:: shell

   rocprof-compute analyze -p [path1] [path2] ... [pathN]

.. code-block:: shell

   rocprof-compute analyze -p [path1] [options for path1] ... -p [pathN] [options for pathN]

Examples:

.. code-block:: shell

   rocprof-compute analyze -p workloads/workload_1/gpu_arch/ -k 0 -b 2 -p workloads/workload_2/gpu_arch/ -k 1 -b 2

.. code-block:: shell

   rocprof-compute analyze -p workloads/workload_1/gpu_arch/ workloads/workload_2/gpu_arch/ ... workloads/workload_7/gpu_arch/ -b 12

.. image:: ../../data/analyze/cli/baseline_comparison.png
   :align: center
   :alt: Baseline Comparison example of LDS block among 7 runs
   :width: 800


.. _analysis-output-format:

Analysis output format
======================

Use the ``--output-format <format>`` analyze mode option to specify the output format of the
analysis report. Supported formats are ``stdout``, ``txt``, ``csv``, and ``db``. The default output
format is ``stdout``.

``--list-stats`` is available only with ``stdout`` and ``txt`` output.

``--list-operators`` and ``--operator`` are available only with ``stdout``.

* ``stdout`` format:
   * Print analysis report to the terminal.
   * NOTE: This option will not generate any file or folder.

* ``txt`` format:
   * Generate a file named ``rocprof_compute_<uuid>.txt`` in the current working directory.
   * This file contains the entire analysis report as printed on the terminal.
   * This is useful in case of searching across long analysis reports.
   * NOTE: This option will disable output of analysis report to terminal.

* ``csv`` format:
   * Generate a folder named ``rocprof_compute_<uuid>`` in the current working directory.
   * This folder contains one CSV file per view defined in the :ref:`analysis database schema <analysis-database>`.
   * For a PC-sampled workload it also holds each kernel's disassembly and source, and the samples per source line; see :ref:`pc-sampling-per-kernel-csv` and :ref:`pc-sampling-per-source-line-csv`.
   * This is useful for further programmatic analysis of analysis reports.
   * NOTE: This option will disable output of analysis report to terminal.

* ``db`` format:
   * Generate a file named ``rocprof_compute_<uuid>.db`` in the current working directory.
   * This is a SQLite database file containing all the data in the analysis report structured according to :ref:`analysis database schema <analysis-database>`.
   * This is useful for further programmatic analysis of analysis reports.
   * NOTE: This option will disable output of analysis report to terminal.

Default file/folder name ``rocprof_compute_<uuid>`` can be overridden using ``--output-name <name>`` analyze mode option. For ``csv`` format the name is used as the output folder; for ``db`` format the name is used with a ``.db`` suffix.

.. _analysis-database:

Analysis database schema
========================

Analysis database tables

.. image:: ../../data/analyze/analysis_data_dump_schema.png
   :align: center
   :alt: Analysis database tables

Analysis database views

.. image:: ../../data/analyze/analysis_data_dump_views.png
   :align: center
   :alt: Analysis database views

Analysis database example

.. note::

   Some metrics cannot be calculated when corresponding counters are missing as shown in the warnings below

.. note::

   It is possible to merge the analysis data dump for multiple workload folders (resulting from multiple profiles) by repeating ``-p`` option for each workload

.. code-block:: shell-session

   $ rocprof-compute analyze --verbose --output-name test --output-format db -p workloads/nbody/MI300X_A1 -p workloads/nbody1/MI300X_A1
   DEBUG Execution mode = analyze

                                    __                                       _
   _ __ ___   ___ _ __  _ __ ___  / _|       ___ ___  _ __ ___  _ __  _   _| |_ ___
   | '__/ _ \ / __| '_ \| '__/ _ \| |_ _____ / __/ _ \| '_ ` _ \| '_ \| | | | __/ _ \
   | | | (_) | (__| |_) | | | (_) |  _|_____| (_| (_) | | | | | | |_) | |_| | ||  __/
   |_|  \___/ \___| .__/|_|  \___/|_|        \___\___/|_| |_| |_| .__/ \__,_|\__\___|
                  |_|                                           |_|

      INFO Analysis mode = db
      INFO ed45b0b189
   DEBUG [omnisoc init]
      INFO ed45b0b189
   DEBUG [omnisoc init]
   DEBUG [analysis] prepping to do some analysis
      INFO [analysis] deriving rocprofiler-compute metrics...
   DEBUG Collected roofline ceilings
   WARNING PC sampling data not found for /app/projects/rocprofiler-compute/workloads/nbody/MI300X_A1.
   WARNING PC sampling data not found for /app/projects/rocprofiler-compute/workloads/nbody1/MI300X_A1.
   DEBUG Collected dispatch data
   DEBUG Applied analysis mode filters
   DEBUG Calculated dispatch data
   DEBUG Collected metrics data
   WARNING Failed to evaluate expression for 3.1.39 - Value: to_round((to_avg(
      (pmc_df.get("pmc_perf_ACCUM") / pmc_df.get("SQC_ICACHE_REQ")).where((pmc_df.get("SQC_ICACHE_REQ") != 0), None)) * 100), 0) - unsupported operand type(s) for /: 'NoneType' and 'float'
   WARNING Failed to evaluate expression for 3.1.39 - Value: to_round((to_avg(
      (pmc_df.get("pmc_perf_ACCUM") / pmc_df.get("SQC_ICACHE_REQ")).where((pmc_df.get("SQC_ICACHE_REQ") != 0), None)) * 100), 0) - unsupported operand type(s) for /: 'NoneType' and 'float'
   DEBUG Calculated metric values
   DEBUG Calculated roofline data points
   DEBUG [analysis] generating analysis
   DEBUG SQLite database initialized with name: test.db
   DEBUG Initialized database: test.db
      INFO ed45b0b189
      INFO ed45b0b189
   DEBUG Completed writing database
   WARNING Created file: test.db


ML API operator analysis
========================

``--list-operators`` and ``--operator`` read a workload profiled with
:ref:`--trace-ml-api <ml-api-trace>`. Both options are experimental and need
``--experimental``. Each operator belongs to a group. There is one group for
each traced framework, such as ``torch``, and the ``user`` group holds user
ROCTx regions.

If you pass both ``--list-operators`` and ``--operator``, rocprof-compute
lists the operators and ignores ``--operator``.


.. _operator-call-tree:

List all operators
---------------------

``--list-operators`` accepts one or more groups, separated by spaces. For
example, ``--list-operators torch user`` lists both groups.
With no values, it lists every captured operator and user ROCTx region.

Display all PyTorch operators captured during profiling:

.. code-block:: shell-session

   $ rocprof-compute analyze --experimental --list-operators torch --path ./workload

   ================================================================================
   PyTorch Operator Call Tree: ./workload
   Sorted by total GPU kernel duration.
   ================================================================================

   nn.Module.SimpleNet.forward simple_net.py:126 args=(float32[5x10]) (calls: 1, dispatches: 5, total: 0.02 ms,
   dispatch_mean: 4.93 us, dispatch_min: 2.52 us, dispatch_max: 6.80 us)
   ├─ nn.Module.Linear.forward simple_net.py:57 args=(float32[5x10]) (calls: 1)
   |  └─ aten::linear args=(input=float32[5x10], weight=float32[20x10], bias=float32[20]) (calls: 1)
   |     └─ aten::addmm args=(self=float32[20], mat1=float32[5x10], mat2=float32[10x20], beta=Int, alpha=Int) (calls: 1,
   |        dispatches: 3, total: 0.02 ms, dispatch_mean: 5.39 us, dispatch_min: 3.72 us, dispatch_max: 6.80 us)
   |        ├─ __amd_rocclr_fillBufferUnAligned (id 1) (dispatches: 2, total: 0.01 ms)
   |        └─ Cijk_Alik_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT32x32x16... (id 3) (dispatches: 1, total: 5.64 us)
   ├─ nn.Module.Linear.forward simple_net.py:59 args=(float32[5x20]) (calls: 1)
   |  └─ aten::linear args=(input=float32[5x20], weight=float32[10x20], bias=float32[10]) (calls: 1)
   |     └─ aten::addmm args=(self=float32[10], mat1=float32[5x20], mat2=float32[20x10], beta=Int, alpha=Int) (calls: 1)
   |        └─ Cijk_Alik_Bljk_S_B_Bias_HA_S_SAV_UserArgs_MT16x16x64... (id 2) (dispatches: 1, total: 5.96 us)
   └─ torch.nn.functional.relu simple_net.py:58 args=(float32[5x20]) (calls: 1)
      └─ aten::relu args=(self=float32[5x20]) (calls: 1)
         └─ aten::clamp_min args=(self=float32[5x20], min=Int) (calls: 1)
            └─ vectorized_elementwise_kernel (id 5) (dispatches: 1, total: 2.52 us)

   - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

   nn.Module.SimpleNet.cuda simple_net.py:122 (calls: 1, dispatches: 4, total: 8.52 us, dispatch_mean: 2.13 us,
   dispatch_min: 1.76 us, dispatch_max: 2.60 us)
   └─ torch.Tensor.cuda simple_net.py:122 (calls: 4)
      args variants:
        1 call  (float32[10])
        1 call  (float32[10x20])
        1 call  (float32[20])
        1 call  (float32[20x10])
      └─ aten::to (calls: 4)
         ...

   Operator summary (Min/Max/Mean are per-dispatch over the subtree; sorted by Total):
   ╒══════════════════════════════════════════════════════════════════════════╤═════════╤══════════════╤═════════╤═══════════╤═════════════╤═════════╤═════════╤═════════╕
   │ Operator                                                                 │   Calls │   Dispatches │   Total │   % Total │   Mean/Call │    Mean │     Min │     Max │
   ╞══════════════════════════════════════════════════════════════════════════╪═════════╪══════════════╪═════════╪═══════════╪═════════════╪═════════╪═════════╪═════════╡
   │ nn.Module.SimpleNet.forward                                              │     1.0 │          5.0 │ 0.02 ms │     60.81 │     0.02 ms │ 4.93 us │ 2.52 us │ 6.80 us │
   ├──────────────────────────────────────────────────────────────────────────┼─────────┼──────────────┼─────────┼───────────┼─────────────┼─────────┼─────────┼─────────┤
   │ nn.Module.SimpleNet.forward/nn.Module.Linear.forward                     │     2.0 │          4.0 │ 0.02 ms │     54.59 │     0.01 ms │ 5.53 us │ 3.72 us │ 6.80 us │
   ├──────────────────────────────────────────────────────────────────────────┼─────────┼──────────────┼─────────┼───────────┼─────────────┼─────────┼─────────┼─────────┤
   │ nn.Module.SimpleNet.forward/nn.Module.Linear.forward/aten::linear        │     2.0 │          4.0 │ 0.02 ms │     54.59 │     0.01 ms │ 5.53 us │ 3.72 us │ 6.80 us │
   ├──────────────────────────────────────────────────────────────────────────┼─────────┼──────────────┼─────────┼───────────┼─────────────┼─────────┼─────────┼─────────┤
   │ nn.Module.SimpleNet.forward/nn.Module.Linear.forward/aten::linear/aten:: │     2.0 │          4.0 │ 0.02 ms │     54.59 │     0.01 ms │ 5.53 us │ 3.72 us │ 6.80 us │
   │ addmm                                                                    │         │              │         │           │             │         │         │         │
   ├──────────────────────────────────────────────────────────────────────────┼─────────┼──────────────┼─────────┼───────────┼─────────────┼─────────┼─────────┼─────────┤
   │ nn.Module.SimpleNet.cuda                                                 │     1.0 │          4.0 │ 8.52 us │     21.03 │     8.52 us │ 2.13 us │ 1.76 us │ 2.60 us │
   ├──────────────────────────────────────────────────────────────────────────┼─────────┼──────────────┼─────────┼───────────┼─────────────┼─────────┼─────────┼─────────┤
   │ nn.Module.SimpleNet.cuda/torch.Tensor.cuda                               │     4.0 │          4.0 │ 8.52 us │     21.03 │     2.13 us │ 2.13 us │ 1.76 us │ 2.60 us │
   ├──────────────────────────────────────────────────────────────────────────┼─────────┼──────────────┼─────────┼───────────┼─────────────┼─────────┼─────────┼─────────┤
   │ nn.Module.SimpleNet.cuda/torch.Tensor.cuda/aten::to                      │     4.0 │          4.0 │ 8.52 us │     21.03 │     2.13 us │ 2.13 us │ 1.76 us │ 2.60 us │
   ├──────────────────────────────────────────────────────────────────────────┼─────────┼──────────────┼─────────┼───────────┼─────────────┼─────────┼─────────┼─────────┤
   │ nn.Module.SimpleNet.cuda/torch.Tensor.cuda/aten::to/aten::_to_copy       │     4.0 │          4.0 │ 8.52 us │     21.03 │     2.13 us │ 2.13 us │ 1.76 us │ 2.60 us │
   ├──────────────────────────────────────────────────────────────────────────┼─────────┼──────────────┼─────────┼───────────┼─────────────┼─────────┼─────────┼─────────┤
   │ nn.Module.SimpleNet.cuda/torch.Tensor.cuda/aten::to/aten::_to_copy/aten: │     4.0 │          4.0 │ 8.52 us │     21.03 │     2.13 us │ 2.13 us │ 1.76 us │ 2.60 us │
   │ :copy_                                                                   │         │              │         │           │             │         │         │         │
   ╘══════════════════════════════════════════════════════════════════════════╧═════════╧══════════════╧═════════╧═══════════╧═════════════╧═════════╧═════════╧═════════╛

The call tree is sorted by GPU time. Repeated calls that ran the same
operators and kernels are shown once, with their combined counts. Each
operator shows the source file and line it was called from, when available,
and each kernel appears under the operator that launched it.

Each operator also shows the arguments of its calls. Tensors show their data
type and shape. For other values, PyTorch nodes show the type and Triton nodes
show the value. When all calls of an
operator had the same arguments, the arguments follow the operator name as
``args=(...)``. Otherwise, an ``args variants`` block lists the five most
common sets, each with its number of calls. The arguments show which input
shapes a slow call used. See :ref:`torch-operator-profiling` for how operators
are captured.

The flat **Operator summary** table below the call tree has one row per
operator that ran at least one GPU kernel. Time cells auto-switch between
milliseconds and microseconds per cell; missing values render as ``N/A``.

* **Operator**: the operator's full call path (for example
  ``nn.Module.SimpleNet.forward/nn.Module.Linear.forward``).
* **Calls**: how many times the operator was called.
* **Dispatches**: how many GPU kernels ran while the operator was on the
  call stack (kernels launched by operators it called also count).
* **Total**: total GPU time spent while the operator was on the call
  stack.
* **% Total**: share of the workload's total GPU time spent while this
  operator was on the call stack. Because the same kernel time is counted
  for an operator and for any operator that called it, the column can add
  up to more than 100%. ``N/A`` when no GPU time was recorded.
* **Mean/Call**: average GPU time per call to this operator.
* **Mean / Min / Max**: per-kernel-dispatch timings across all kernels
  launched while this operator was on the call stack.

When no operator has any recorded dispatches, the table is replaced by the
line ``Operator summary: (no operators with recorded dispatches)``.

.. _operator-filtering:

Filtering by Operator
---------------------

``--operator`` selects operators with shell-style glob patterns. Matching is
case-sensitive. A pattern can match an operator's name or its full call path,
such as ``nn.Module.SimpleNet.forward/nn.Module.Linear.forward``.

Put a group name and a colon before a pattern to limit it to that group, as
in ``torch:*relu*``.
A pattern without a prefix uses the most recent prefix. Before any prefix,
the pattern matches every traced framework and user ROCTx regions.
Separate patterns with spaces and quote them so the shell does not expand
them. A comma is part of the pattern; it does not separate patterns.

* **Wildcard**: ``*relu*`` matches any operator whose name contains ``relu``.
* **Call path**: ``*/aten::addmm`` matches ``aten::addmm`` when another
  operator calls it.
* **Exact**: ``aten::addmm``
* **Match all**: no arguments, or ``**``

rocprof-compute prints the call tree of the matching operators. The metric
tables then cover only the kernels that those operators launched. To narrow
the metric tables further:

* ``-k`` keeps only the listed kernels. Use the ``(id N)`` shown next to each
  kernel in the operator tree.
* ``-d`` keeps only the listed dispatches that the matching operators
  launched.
* ``--list-stats`` lists only the kernels that the matching operators
  launched.

These options do not change the printed operator tree. Kernel IDs depend on
``-d``, so use the same ``-d`` when you look up a kernel ID.

.. code-block:: shell-session

   # Match PyTorch operators only
   $ rocprof-compute analyze --experimental --operator 'torch:*relu*' --path ./workload

   # Match a call path in every traced framework
   $ rocprof-compute analyze --experimental --operator '*/aten::addmm' --path ./workload

   # Match every operator (no arguments)
   $ rocprof-compute analyze --experimental --operator --path ./workload

**Filter multiple operators.** Here ``*relu*`` uses the ``torch:`` prefix
before it:

.. code-block:: shell-session

   $ rocprof-compute analyze --experimental \
       --operator 'torch:*conv*' '*relu*' 'triton:*matmul*' --path ./workload


User ROCTx regions
------------------

Every ``--trace-ml-api`` run also records the ROCTx ranges that your
application adds. The ``user`` prefix selects them.

``--list-operators user`` lists each user ROCTx region with everything that
ran inside it. ``--operator 'user:PATTERN'`` selects the regions whose name
matches PATTERN. The result includes all operators and kernels inside each
region. A framework pattern such as ``torch:*relu*`` keeps only that
framework's operators below a match. Other patterns in the same command add
more operators. They never remove anything from a selected region.

.. code-block:: shell-session

   $ rocprof-compute analyze --experimental --list-operators user torch --path ./workload

   $ rocprof-compute analyze --experimental \
       --operator 'user:*UserDefined*' --path ./workload

   $ rocprof-compute analyze --experimental \
       --operator 'user:*UserDefined*' 'torch:*relu*' --path ./workload


Triton operator analysis
========================

After profiling with ``--experimental --trace-ml-api triton`` (see
:ref:`triton-trace`), use ``--list-operators triton`` and
``--operator 'triton:PATTERN'``, such as ``--operator 'triton:*rmsnorm_kernel*'``.
Each Triton node shows its kernel arguments by name. Scalar and
``tl.constexpr`` arguments show their value (see :ref:`operator-call-tree`).


JAX operator analysis
=====================

After profiling with ``--experimental --trace-ml-api jax`` (see
:ref:`jax-trace`), use ``--list-operators jax`` and
``--operator 'jax:PATTERN'``, such as ``--operator 'jax:*train_step*'``.
See :ref:`jax-trace` for an example call tree.


.. _cli-debug-options:

Debug options
=============

Debug options help you troubleshoot ROCm Compute Profiler itself, rather than
analyze your workload. They are hidden from the help output. To list them, run:

.. code-block:: shell

   $ rocprof-compute analyze --debug --help

To use a debug option, pass it on its own; ``--debug`` is not required:

.. code-block:: shell

   $ rocprof-compute analyze -p workloads/vcopy/MI200/ -b 3 --debug-table-view

Analyze mode has these debug options:

* ``--debug-metric-expression``: Print the counter data, and each metric's
  expression and inputs.

* ``--debug-pc-sampling-instruction-types``: Write
  ``debug_pc_sampling_instruction_types.csv`` into the folder
  ``rocprof_compute_<uuid>``, or ``<name>`` with ``--output-name <name>``, in
  the current working directory. It has one row for each sampled instruction
  with a ``Hardware instruction type`` (see :ref:`pc-sampling-per-kernel-csv`).
  Next to it, the file shows the instruction type that the compiler assigns to
  the instruction. Use it to check how accurate the compiler instruction types
  are against what the hardware reports.

* ``--debug-table-decimal <digits>``: Print the analyze tables with ``<digits>``
  decimals instead of 2. The memory chart sets the decimals of each unit itself.

* ``--debug-table-view``: Print every block as plain tables, including blocks
  that are normally drawn as a memory chart or a per-kernel roofline layout.

* ``--debug-verify-deps``: Check that the Python dependencies of analyze mode are
  installed, then exit. It doesn't need ``--path``.
