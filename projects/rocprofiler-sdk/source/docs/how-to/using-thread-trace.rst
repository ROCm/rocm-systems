.. meta::
  :description: Documentation of the usage of thread trace with rocprofv3 command-line tool
  :keywords: rocprofv3, rocprofv3 tool usage, Using rocprofv3, ROCprofiler-SDK command line tool, Thread Trace, SQTT, ATT, ROCprof Trace Decoder, ROCprof Compute Viewer

.. _using-thread-trace:

********************************
Using thread trace
********************************

Thread trace is a shader execution tracing technique capable of profiling wavefronts at the instruction timing level.
This is a low-level tracing and profiling feature that targets a single or a few kernel executions.

Thread trace features include:

* Near cycle-accurate instruction tracing
* Exact thread or wave execution path
* Wave scheduling and stall timing analysis
* Instruction and source level hotspots
* Extremely fast and granular counter collection (AMD Instinct™)

For a comparison of ATT against dispatch PMC and PC sampling — granularity, output size, and when to use each — see :ref:`How ATT differs from counter-based services <glance-att-comparison>` in the SDK overview.

.. _thread-trace-supported-devices:

Supported devices
===================

ATT support varies by GPU architecture. Full support includes both instruction trace and perfmon streaming; trace-only architectures don't support ``--att-perfcounters``.

.. list-table::
   :header-rows: 1

   * - Architecture
     - GPU family
     - Support
     - Notes
   * - CDNA4
     - AMD Instinct MI350 series
     - Full
     - gfx950
   * - CDNA3
     - AMD Instinct MI300 series
     - Full
     - gfx942
   * - CDNA2
     - AMD Instinct MI200 series
     - Full
     - gfx90a
   * - RDNA2
     - AMD Radeon™
     - Trace-only
     - gfx1030
   * - RDNA3
     - AMD Radeon (discrete)
     - Trace-only
     - gfx1100, gfx1101, gfx1102
   * - RDNA3.5
     - AMD Ryzen™ AI (APU)
     - Trace-only
     - gfx1150, gfx1151, gfx1152, gfx1153; strongest validation on gfx1151 and gfx1153
   * - RDNA4
     - AMD Radeon
     - Trace-only
     - gfx1200, gfx1201

.. note::

   MI100 (gfx908) is expected to work but hasn't been formally validated for ATT, so it isn't listed above.

Thread trace profiling is performed in the following steps:

1. Tracing (data collection) - Uses ROCprofiler-SDK thread trace service API
2. Decoding (analysis) - Uses :ref:`ROCprof Trace Decoder API <thread-trace>`
3. Visualization - Requires :doc:`ROCprof Compute Viewer <rocprof-compute-viewer:index>`

Tracing and decoding is handled by ``rocprofv3`` while visualization is handled by the :doc:`ROCprof Compute Viewer <rocprof-compute-viewer:index>`.

Continuous device markers in rocPD and Perfetto
================================================

On gfx94x, gfx95x and gfx12xx GPUs with multi-buffer thread trace support,
``rocprofv3 --att-markers`` captures device-side SQTT markers across dispatches.
CMake enables this mode when it finds rocprof-trace-decoder 0.3.0 or later. Set ``-DROCPROFILER_BUILD_ATT_MARKERS=OFF``
to disable it. The converter uses the SDK's existing Perfetto library.

Instrument the GPU code that emits markers using the ROCm LLVM SQTT marker pass.
For example, compile a HIP source that calls ``sqtt_marker_enter``, ``sqtt_marker_exit``
or ``sqtt_marker_data`` from ``<amd_sqtt_marker/sqtt_marker.h>``. Select the
architecture of the target GPU.

.. code-block:: bash

   rocm=/opt/rocm
   "$rocm/bin/hipcc" -O2 --offload-arch=gfx1201 \
       -DAMD_SQTT_MARKER_ENABLE=1 -I"$rocm/llvm/include" \
       -fpass-plugin="$rocm/llvm/lib/libsqtt-marker.so" \
       -Xclang -mllvm -Xclang -sqtt-marker-scope-cu=-1 application.hip -o application

Launch the instrumented application with its usual arguments. This example collects all
shader engines, HIP runtime calls and kernel dispatches, then writes ``timeline_results.pftrace``.

.. code-block:: bash

   rocprofv3 --att-markers --att-shader-engine-mask 0 --hip-runtime-trace \
       -d capture -o run -- ./application arg1 arg2
   rocpd convert -i capture/run_results.db -f pftrace -d capture -o timeline

Open the trace in Perfetto to see the number of waves inside each named scope.
Add ``--sqtt-wave-tracks`` to the conversion command to include per-wave-slot scopes,
points and payloads. In Perfetto, expand **Wave slots (SQTT)** below the API, counter
and kernel tracks to inspect individual wave slots. The additional tracks can
substantially increase the trace size.
For large exports, adjust ``--perfetto-buffer-size`` (KiB).

The default shader-engine mask is ``0x1``. Use ``--att-gpu-index`` to select GPUs
and ``--att-buffer-size`` to set the total GPU trace buffer size in bytes per selected
GPU (default 384 MiB). Marker collection implies ``--att-no-detail``. Passing it
explicitly has the same effect as omitting it. To select a different build of the
decoder, pass ``--att-library-path <directory>`` or set ``ROCPROF_ATT_LIBRARY_PATH``.
The directory must contain the decoder SONAME that rocprofv3 was linked against
(for example, ``librocprof-trace-decoder.so.0.3``). The command-line option takes
precedence. rocprofv3 prepends the resolved directory to the application's
``LD_LIBRARY_PATH``.

Collection spans the launched process. Marker data is finalized at process exit.
Attach/detach, ROCTx pause/resume with ``--selected-regions``, and timed collection
with ``--collection-period`` are unsupported for ``--att-markers``. Kernel dispatch tracing
is enabled by default. An uninstrumented application can still produce host and dispatch records.

rocprofv3 keeps the raw streams and code objects in a private ``*_sqtt_<pid>/``
directory alongside the database. At process shutdown it decodes these files and writes
the optional ``rocpd_sqtt_marker`` and ``rocpd_sqtt_counter`` views. Marker rows
include the wave coordinates, shader time, host-clock ``timestamp`` in nanoseconds,
marker flags, code object, name and raw 32-bit payload words. A NULL timestamp
indicates insufficient clock calibration. Join on ``guid`` and ``agent_id``
to correlate with kernel dispatches. Decode time, temporary memory for scope changes
and database size grow with the number of captured markers.

.. _thread-trace-parameters:

rocprofv3 parameters for thread tracing
========================================

To collect thread trace with default parameters, use:

.. code-block:: bash

  rocprofv3 --att -d <output_dir> -- <application_path>

The following table lists the parameters relevant to thread tracing:

+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| Parameter                   | Type    | Range   | Typical   | Description                                                  |
+=============================+=========+=========+===========+==============================================================+
| att-target-cu               | Integer | 0 - 15  | 1         | Defines the CU (WGP) used to gather detail tokens. -1 = Auto |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-shader-engine-mask      | Bitmask | 1 - ~0u | 0x1       | Defines the Shader Engines (SE) to be traced. Max 2^32 - 1   |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-simd-select             | Integer | 0 - 0xF | gfx9: 0xF | Defines one or more SIMDs to be traced, out of four.         |
|                             |         |         | gfx10+:   | Bitmask on gfx9 and SIMD_ID[0,3] on gfx10 and later.         |
|                             |         |         | 0x0       |                                                              |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| kernel-iteration-range      | List    |         |           | Defines dispatch iteration of the kernel to be profiled      |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| kernel-include-regex        | String  | Any     |           | Profiles kernel names matching the regex                     |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| kernel-exclude-regex        | String  | Any     |           | Doesn't profile kernel names matching the regex              |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-buffer-size             | Bytes   | >= 1MB  | 384MB     | Specifies the trace buffer size, split evenly among the SEs. |
|                             |         |         |           | Increase this value if the buffer tends to get full.         |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-resource-mode           | String  |         |code-object| Selects when thread trace resources are allocated per GPU.   |
|                             |         |         |           | Values: default, hsa, code-object. See below for details.    |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-serialize-all           | Bool    |         | False     | If set to "True", turns on serialization for untraced kernels|
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-no-detail               | Bool    |         | False     | Collects occupancy data without instruction-level detail.    |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-perfcounter-ctrl        | Integer | 1 - 32  | 2~8       | Available only in gfx9. Streams SQ performance counters to   |
|                             |         |         |           | the thread trace buffer in the given relative period. As     |
|                             |         |         |           | this uses high bandwidth, a value too low can cause or worsen|
|                             |         |         |           | "Data Lost" events and warnings.                             |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-perfcounters            | String  | SQ-only |           | Available only in gfx9. Specifies the list of SQ counters.   |
|                             |         |         |           | To list all counters, use ``rocprofv3 --list-avail``.        |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-activity                | Integer | 1 - 16  | 5~10      | Available only in gfx9.                                      |
|                             |         |         |           | Shorthand for att-perfcounter-ctrl and the att-perfcounters  |
|                             |         |         |           | related to compute unit activity such as VALU, SALU, etc.    |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-perfcounter-target-only | Bool    | True or |           | Enable performance counters only for the target_cu. This     |
|                             |         | False   |           | option allows for a low value in att-activity and *-ctrl.    |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-gpu-index               | Integer |         |           | Comma-separated list of integers. If enabled, only the GPU   |
|                             | (List)  |         |           | indexes in the list will be profiled by thread trace.        |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-consecutive-kernels     | Integer | >=0     |           | Starting at the targeted kernel, enables thread trace until  |
|                             |         |         |           | at least N kernel dispatches are captured, sharing a single  |
|                             |         |         |           | ATT file, stats.csv and UI dir. More dispatches may also be  |
|                             |         |         |           | in the trace. See --kernel-include-regex and                 |
|                             |         |         |           | --kernel-iteration-range. If multiple targeted kernels       |
|                             |         |         |           | overlap, the count for N next dispatches starts again from 0.|
|                             |         |         |           | Recommended use with --att-gpu-index due to thread trace     |
|                             |         |         |           | being enabled for all GPUs. Incompatible with                |
|                             |         |         |           | --selected-regions.                                          |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+
| att-no-intercept            | Bool    |         | False     | Implies --att. Traces without intercepting kernel dispatches.|
|                             |         |         |           | See "Thread tracing without dispatch interception" below.    |
+-----------------------------+---------+---------+-----------+--------------------------------------------------------------+

Use ``--att-resource-mode`` to choose when thread trace queues, signals, and memory are allocated for each GPU. It applies to both dispatch tracing and device-wide tracing, including ``--att-no-intercept``. Supported values are:

- ``default``: Lets the profiler select the mode; currently equivalent to ``code-object``.
- ``hsa``: Allocates resources during HSA initialization for configured GPUs visible to ROCr.
- ``code-object``: Defers allocation until a code object is registered for each configured GPU. GPUs that never load a code object do not allocate thread trace resources, even when ``ROCR_VISIBLE_DEVICES`` is unset. This is used when neither the option nor the environment variable is set.

For example:

.. code-block:: bash

  rocprofv3 --att --att-resource-mode code-object -- <application_path>

In JSON or YAML input, set ``att_resource_mode`` to the same string value. The equivalent environment variable is ``ROCPROF_ATT_PARAM_RESOURCE_MODE``; an explicit command-line or input-file value overrides it. For resource lifetime and deferred device-trace starts, see :ref:`thread-trace`.

For AMD Instinct accelerators, enable perfmon streaming using:

.. code-block:: bash

  rocprofv3 --att --att-activity 8 -- <application_path>

For AMD Radeon, the ``simd-select`` parameter is a SIMD ID defaulting to 3. For some applications it's best to use:

.. code-block:: bash

  rocprofv3 --att --att-simd-select 0x0 -- <application_path>


Thread trace environment variables
==================================

The following environment variables control advanced thread trace behavior:

.. list-table::
  :header-rows: 1
  :widths: 35 15 50

  * - Variable
    - Default
    - Description
  * - ``ROCPROFILER_SQTT_FORCE_HSA``
    - ``false``
    - Forces thread trace to use an HSA queue, HSA signals, and HSA-managed
      memory instead of KFD resources.

ROCprofiler-SDK prefers KFD resources for thread trace. If they are unavailable,
including when a direct SDMA queue cannot be created, it falls back to the ROCr/HSA
backend and emits a warning. Selecting the HSA backend explicitly does not emit the
fallback warning.


Using input file
=================

As explained in the preceding section, you can specify parameters on the command line or use a JSON input file:

.. code-block:: text

  {
      "jobs": [
          {
              "advanced_thread_trace": true,
              "att_target_cu": 1,
              "att_shader_engine_mask": "0x1",
              "att_simd_select": "0xF",
              "att_buffer_size": "0x6000000"
          }
      ]
  }

Thread tracing for multiple kernel instances
=============================================

By default, ``rocprofv3`` enables thread trace only once per kernel instance. This implies that if an application launches the same kernel multiple times, only the first instance will be traced.
To enable thread trace for multiple kernel instances, use the ``kernel-iteration-range`` parameter.
It's recommended to use ``kernel-include-regex`` parameter to filter the desired kernel names instead of tracing everything.

Typically, each kernel profile has its own ATT file output.
To compile multiple kernel profiles into a single output file, use the ``att-consecutive-kernels`` parameter.
When using this parameter, the ``rocprofv3`` tool begins profiling kernels after encountering a targeted kernel.
The tool then continues profiling subsequent kernels until a total of ``n`` kernels are profiled including the initial targeted kernel
where ``n`` is the non-negative integer passed to ``att-consecutive-kernels``.
Note that the subsequent kernels encountered after the initial targeted kernel do not themselves have to be targeted.
If the subsequent kernels are targeted kernels, the profiler will then profile another ``n - 1`` kernels after encountering this
new targeted kernel, so it is possible for a generated ATT file to have more than ``n`` kernels profiled.
All the profiled kernels are then compiled into a single ATT file.
If a new targeted kernel is encountered after the ``rocprofv3`` tool has finished profiling a batch of kernels,
the profiler will restart profiling when encountering this new targeted kernel and create another ATT file with multiple kernels.

Thread tracing without dispatch interception
============================================

``--att-no-intercept`` drops all queue interception and kernel dispatch tracing, which can give a lower kernel launch overhead while the trace is active compared to other methods, at the cost of some PCIe bandwidth.
Use it when you need to measure the gaps between waves of different dispatches, where kernel tracing and queue interception could interfere with the timing.
Thread trace runs continuously on each selected GPU, and the dispatches of targeted kernels are extracted from the trace on the host.
Kernel filtering options such as ``--kernel-include-regex`` and ``--kernel-iteration-range`` work as with ``--att``. Because the trace is device-wide, each capture can also contain other dispatches that ran concurrently.

.. code-block:: bash

  rocprofv3 --att-no-intercept --kernel-include-regex <kernel_name> -d <output_dir> -- <application_path>

Requirements and limitations:

* Requires a host CPU with AVX-512 support (AVX512F, AVX512BW, and AVX512VBMI).
* Supported on gfx942, gfx950, and gfx12xx.
* Requires KFD SDMA queues.
* Traces a single shader engine per device.
* ``--selected-regions`` doesn't control ``--att-no-intercept`` captures.
* Uses six host buffers of ``att-buffer-size`` bytes per traced GPU. Lower ``--att-buffer-size`` to reduce host memory usage.

If any of these limitations isn't acceptable, use ``--att --selected-regions`` instead.
It doesn't trace kernel dispatches either, so it also has a small per-launch overhead while the trace is active. See :ref:`thread-trace-marker-controlled`.

.. _thread-trace-marker-controlled:

Marker-controlled thread tracing
================================

Using ``--att`` with ``--selected-regions`` enables application-controlled thread trace collection with the help of ``roctxProfilerResume(0)`` and ``roctxProfilerPause(0)`` APIs.
Instead of targeting specific kernels by name or dispatch index, the application explicitly starts and stops thread trace collection at runtime.

When ``--att --selected-regions`` is used:

* Thread tracing is **disabled** when the profiler starts. No kernels are traced until ``roctxProfilerResume(0)`` is called.
* Calling ``roctxProfilerResume(0)`` starts GPU thread trace collection.
* Calling ``roctxProfilerPause(0)`` stops GPU thread trace collection.
* Multiple resume-pause cycles are supported. Each cycle produces a separate set of output files (ATT data, stats CSV, and UI output directory).
* Incompatible with ``--att-consecutive-kernels``.

**Example application:**

.. code-block:: c++

    #include <rocprofiler-sdk-roctx/roctx.h>
    #include <hip/hip_runtime.h>

    // This kernel will NOT be traced (launched before resume)
    hipLaunchKernelGGL(setup_kernel, grid, block, 0, 0, out, in, width);
    hipDeviceSynchronize();

    // Start thread trace collection
    roctxProfilerResume(0);

    // These kernels WILL be traced
    hipLaunchKernelGGL(compute_kernel_a, grid, block, 0, 0, out, in, width);
    hipLaunchKernelGGL(compute_kernel_b, grid, block, 0, 0, out, in, width);
    hipDeviceSynchronize();

    // Stop thread trace collection
    roctxProfilerPause(0);

    // This kernel will NOT be traced (launched after pause)
    hipLaunchKernelGGL(cleanup_kernel, grid, block, 0, 0, out, in, width);
    hipDeviceSynchronize();

To run, use:

.. code-block:: bash

    rocprofv3 --att --selected-regions -d <output_dir> -- <application_path>

For the preceding example code, the thread trace output will include only ``compute_kernel_a`` and ``compute_kernel_b``.
The ``setup_kernel`` and ``cleanup_kernel`` dispatches will be excluded because they are outside the resume-pause region.

For more details on ``--selected-regions``, ``roctxProfilerPause``, and ``roctxProfilerResume``, see :ref:`using-rocprofiler-sdk-roctx`.

.. _output-files:

rocprofv3 output files
=======================

After the application finishes executing, ROCprof Trace Decoder runs automatically and the following output files are generated:

- **stats_*.csv files:**

  * Contains a summary of instruction latency per kernel.

- **ui_output_agent_{agent_id}_dispatch_{dispatch_id} directory:**

  * Contains detailed tracing information in the form of .json files.

  * This directory can be opened using the `ROCprof Compute Viewer <https://rocm.docs.amd.com/projects/rocprof-compute-viewer/en/amd-mainline/>`_.

- **Raw files:**

  * .att - Raw SQTT data. Can be used with the ROCprof Trace Decoder for further analysis.

  * .out - Code object binaries (executable). Can be used with ISA analysis tools.

.. _csv-content:

Stats CSV
------------

Here is a sample stats_*.csv file that is generated by the rocprofv3 tool.

+---------+-------+---------------------------------------------+----------+---------+-------+------+-------------------+
| Codeobj | Vaddr | Instruction                                 | Hitcount | Latency | Stall | Idle | Source            |
+=========+=======+=============================================+==========+=========+=======+======+===================+
| 11      | 5888  | s_load_dwordx4 s[40:43], s[0:1], 0x18       | 48       | 276     | 96    | 48   | kernel.py:391     |
+---------+-------+---------------------------------------------+----------+---------+-------+------+-------------------+
| 11      | 5896  | s_load_dwordx2 s[38:39], s[0:1], 0x28       | 48       | 192     | 0     | 0    | kernel.py:391     |
+---------+-------+---------------------------------------------+----------+---------+-------+------+-------------------+
| 11      | 5904  | s_ashr_i32 s3, s2, 31                       | 48       | 260     | 0     | 0    | kernel.py:395     |
+---------+-------+---------------------------------------------+----------+---------+-------+------+-------------------+
| 11      | 5908  | s_add_i32 s7, s2, s3                        | 48       | 196     | 0     | 0    | kernel.py:395     |
+---------+-------+---------------------------------------------+----------+---------+-------+------+-------------------+

The columns of the stats_*.csv file are described here:

* **Codeobj:** The code object load ID assigned by ROCprofiler-SDK.

* **Vaddr:** ELF vaddr.

* **Hitcount:** The number of times a particular instruction is executed while adding all the traced waves.

* **Latency:** Total latency in cycles, defined as "Stall time + Issue time" for gfx9 or "Stall time + Execute time" for gfx10+.

* **Stall:** The total number of cycles the hardware pipe couldn't issue an instruction.

  * Usually caused when the hardware unit is busy, such as TCP or LDS backpressure.

* **Idle:** The total time gap between the completion of previous instruction and the beginning of the current instruction. The idle time can be caused by:

  * Arbiter loss

  * Source or destination register dependency

  * Instruction cache miss

* **Source:** The original source line of code assigned by the compiler.

  * Requires compiling with debug symbols.


Troubleshooting
================

For some applications, stats_*.csv file could be empty even for a valid kernel dispatch.
Thread trace is limited to a single CU per SE (``att-target-cu``). If a kernel dispatch doesn't launch enough waves to populate the whole GPU, there's a possibility of no wave getting assigned to the ``target_cu``. In such cases, there's nothing to be traced.
Here are some options to handle this:

* Launch more waves.

* Swap the ``target_cu``, or set ``--att-target-cu -1`` to select one automatically.

* Set the ``--att-shader-engine-mask`` to 0x11111111, or possibly to 0xFFFFFFFF

  * A number too high can cause packet losses and/or lead to a full buffer.

* Set the ``HSA_CU_MASK`` to mask out all CUs but the target. For more details, see `setting CUs <https://rocm.docs.amd.com/en/latest/reference/environment-variables/setting-cus.html>`_.

  * If only the ``target_cu`` (or a few CUs) are not masked out, then all or most waves will be assigned to the ``target_cu``.

  * This can potentially cause low performance in high-demanding kernels.
