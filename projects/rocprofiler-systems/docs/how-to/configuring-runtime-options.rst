.. meta::
   :description: ROCm Systems Profiler runtime options documentation and reference
   :keywords: rocprof-sys, rocprofiler-systems, Omnitrace, ROCm, runtime options, profiler, tracking, visualization, tool, Instinct, accelerator, AMD

****************************************************
Configuring runtime options
****************************************************

The ``rocprof-sys.cfg`` file maintains a list of the
`ROCm Systems Profiler <https://github.com/ROCm/rocm-systems/tree/develop/projects/rocprofiler-systems>`_ runtime
options. To create this configuration
file and view the current runtime options, use the ``rocprof-sys-avail`` executable.

The rocprof-sys-avail executable
========================================

The ``rocprof-sys-avail`` executable provides information about the runtime settings,
data collection capabilities, and, when built with PAPI support, the
available hardware counters. The executable is effectively
self-updating. As new capabilities and settings are added to the ROCm Systems Profiler source code, they are
propagated to ``rocprof-sys-avail``. ``rocprof-sys-avail`` should be viewed as the ultimate authority
in the event of any conflicts with this documentation.

It is recommended that you create a default configuration file in
``${HOME}/.rocprof-sys.cfg``. This can be done by
running the command ``rocprof-sys-avail -G ~/.rocprof-sys.cfg``. Alternatively,
use the ``rocprof-sys-avail -G ~/.rocprof-sys.cfg --all`` option
for a verbose configuration file with descriptions, categories, and additional information.

Modify ``${HOME}/.rocprof-sys.cfg`` as required. For example, enable `Perfetto <https://perfetto.dev/>`_,
`Timemory <https://github.com/ROCm/timemory>`_, sampling, and process-level sampling by default
and tweak the default sampling values.

.. code-block:: shell

   # ...
   ROCPROFSYS_TRACE                = true
   ROCPROFSYS_PROFILE              = true
   ROCPROFSYS_USE_SAMPLING         = true
   ROCPROFSYS_USE_PROCESS_SAMPLING = true
   # ...
   ROCPROFSYS_SAMPLING_FREQ        = 50
   ROCPROFSYS_SAMPLING_CPUS        = all
   ROCPROFSYS_SAMPLING_GPUS        = all

.. note::

   * ``ROCPROFSYS_SAMPLING_GPUS`` is further restricted to the GPUs that the ROCm runtime
     exposes, as controlled by ``ROCR_VISIBLE_DEVICES`` and ``HIP_VISIBLE_DEVICES``.
   * ``ROCPROFSYS_SAMPLING_GPUS`` accepts only ``all`` or numeric indices and ranges, not
     GPU UUIDs.

Use the configuration file
-----------------------------------

Tell rocprof-systems to use the modified settings by creating the environment variable ``ROCPROFSYS_CONFIG_FILE``

.. code-block:: shell

   export ROCPROFSYS_CONFIG_FILE=~/.rocprof-sys.cfg

See :ref:`creating a configuration file<creating-a-configuration-file>` for more details.

Exploring runtime settings
-----------------------------------

Use the following command to view the list of the available runtime settings, their current values, and descriptions
for each setting:

.. code-block:: shell

   rocprof-sys-avail --description

.. note::

   Use ``--brief`` to suppress printing the current value and/or ``-w 0 -W 0`` to suppress truncation of the descriptions.

Any Boolean setting (``rocprof-sys-avail --settings --value --brief --filter bool``)
accepts a case insensitive match for nearly all common Boolean logic expressions:
``ON``, ``OFF``, ``YES``, ``NO``, ``TRUE``, ``FALSE``, ``0``, ``1``, etc.

Exploring components
-----------------------------------

ROCm Systems Profiler uses `Timemory <https://github.com/ROCm/timemory>`_ extensively to provide
various capabilities and manage
data and resources. By default, with ``ROCPROFSYS_PROFILE=ON``, ROCm Systems Profiler only collects wall-clock
timing values. However, by modifying the ``ROCPROFSYS_TIMEMORY_COMPONENTS`` setting,
ROCm Systems Profiler can be configured to
collect hardware counters, CPU-clock timers, memory usage, context switches, page faults, network statistics,
and much more.

To view all possible components and their descriptions:

.. code-block:: shell

   rocprof-sys-avail --components --description

To restrict the output to available components and view the string identifiers for ``ROCPROFSYS_TIMEMORY_COMPONENTS``:

.. code-block:: shell

   rocprof-sys-avail --components --available --string --brief

Exploring hardware counters
-----------------------------------

ROCm Systems Profiler supports hardware counter collection via PAPI and ROCm.
Generally, PAPI is used to collect CPU-based hardware counters and ROCm is used to collect GPU-based hardware
counters. Although it is possible to install PAPI with ROCm support and use it to
collect GPU-based hardware counters, this is not recommended because PAPI
cannot simultaneously collect CPU and GPU hardware counters.

To view all possible hardware counters and their descriptions, use the following command:

.. code-block:: shell

   rocprof-sys-avail --hw-counters --description

Appending the ``-c CPU`` option restricts the list of hardware counters to
those available through PAPI, while ``-c GPU`` limits the list to those available from ROCm.

Enabling hardware counters
-----------------------------------

PAPI Hardware counters are configured with the ``ROCPROFSYS_PAPI_EVENTS`` configuration variable.
ROCm Hardware counters are configured with the ``ROCPROFSYS_ROCM_EVENTS`` configuration variable.
ROCm hardware counters are sampled through ROCprofiler-SDK, so no additional ``ROCPROFSYS_USE_*``
setting is required.

Here is a sample configuration for hardware counters:

.. code-block:: shell

   # using papi identifiers
   ROCPROFSYS_PAPI_EVENTS   = PAPI_TOT_CYC PAPI_TOT_INS

   # using perf identifiers
   ROCPROFSYS_PAPI_EVENTS   = perf::INSTRUCTIONS perf::CACHE-REFERENCES perf::CACHE-MISSES

.. _rocprof-sys_papi_events:

ROCPROFSYS_PAPI_EVENTS
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In order to collect the majority of hardware counters via PAPI, ensure the ``/proc/sys/kernel/perf_event_paranoid``
has a value <= 2. If you have ``sudo`` access, use the following command to modify the value:

.. code-block:: shell

   echo 0 | sudo tee /proc/sys/kernel/perf_event_paranoid

However this value is not retained upon reboot.
Use the following command to preserve this setting after a reboot:

.. code-block:: shell

   echo 'kernel.perf_event_paranoid=0' | sudo tee -a /etc/sysctl.conf

PAPI events use a concept similar to a namespace. All specified hardware
counters must be from the same namespace.
For hardware counters starting with the ``PAPI_`` prefix, these are high-level
aggregates of multiple hardware counters.
Otherwise, most events use two or three colons (``::`` or ``:::``) between the
component name and the counter name, for example,
``amd64_rapl::RAPL_ENERGY_PKG`` and ``perf::PERF_COUNT_HW_CPU_CYCLES``.

For example, the following is a valid configuration:

.. code-block:: shell

   ROCPROFSYS_PAPI_EVENTS = perf::INSTRUCTIONS  perf::CACHE-REFERENCES  perf::CACHE-MISSES

However, the following specification of a roughly equivalent set of hardware counters is an incorrect configuration because it mixes
PAPI components from different namespaces:

.. code-block:: shell

   ROCPROFSYS_PAPI_EVENTS = PAPI_TOT_INS        perf::CACHE-REFERENCES  perf::CACHE-MISSES

.. note::

   If ROCm Systems Profiler was configured with the default ``ROCPROFSYS_BUILD_PAPI=ON`` setting,
   standard PAPI command-line tools such as
   ``papi_avail`` and ``papi_event_chooser`` are not able to provide information
   about the PAPI library used by ROCm Systems Profiler
   (because ROCm Systems Profiler statically links to ``libpapi``). However, all of these tools are
   installed with the prefix ``rocprof-sys-`` with
   underscores replaced with hyphens, for example ``papi_avail`` becomes ``rocprof-sys-papi-avail``.

There are two distinct approaches for collecting PAPI-based hardware counters, each with different characteristics and use cases:

1. **Instrumentation-based collection:** Uses function instrumentation system to collect PAPI counters at function entry and exit points. This works with profiling mode via ``ROCPROFSYS_TIMEMORY_COMPONENTS``:

**Example 1: Using ``papi_array`` for a fixed list of events**

.. code-block:: shell

   # Enable profiling mode (required)
   export ROCPROFSYS_PROFILE=ON

   # Specify papi_array in the timemory component list
   export ROCPROFSYS_TIMEMORY_COMPONENTS="wall_clock,papi_array"

   # Specify which PAPI events to collect
   export ROCPROFSYS_PAPI_EVENTS="PAPI_TOT_CYC,PAPI_TOT_INS"


**Example 2: Using ``papi_vector`` for dynamically allocated array of events**

.. code-block:: shell

   # Include papi_vector for dynamic event lists
   export ROCPROFSYS_TIMEMORY_COMPONENTS="wall_clock,papi_vector"

   # Alternative: Use perf event names
   export ROCPROFSYS_PAPI_EVENTS="perf::INSTRUCTIONS,perf::CACHE-REFERENCES,perf::CACHE-MISSES"


2. **Sampling-based collection:** Periodically interrupts program execution to capture hardware counters along with call stack information. This works with the sampling mode.

.. code-block:: shell

   # Enable sampling mode (required)
   export ROCPROFSYS_USE_SAMPLING=ON

   # Specify PAPI events for sampling
   export ROCPROFSYS_PAPI_EVENTS="PAPI_TOT_CYC,PAPI_TOT_INS"

You can also enable overflow sampling for PAPI events with ``ROCPROFSYS_SAMPLING_OVERFLOW_EVENT``:

.. code-block:: shell

   export ROCPROFSYS_SAMPLING_OVERFLOW_EVENT="perf::PERF_COUNT_HW_CACHE_REFERENCES"

ROCPROFSYS_ROCM_EVENTS
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The available ROCm events depend on the installed GPUs and on ROCprofiler-SDK.
Use ``rocprof-sys-avail -H -c GPU`` to list them.
The output shows event names with a suffix of ``:device=N``
where ``N`` is the device number.
For example, if you have two devices, the output is:

.. code-block:: shell

   | SQ_WAVES:device=0                          |   GPU   |   true    | SQ_WAVES on device 0DIMENSION_SHADER_ENGINE[0:1]. ... |
   ...
   | SQ_WAVES:device=1                          |   GPU   |   true    | SQ_WAVES on device 1DIMENSION_SHADER_ENGINE[0:1]. ... |

To collect the event on all devices, specify the event,
such as ``SQ_WAVES``, without the ``:device=`` suffix.
To collect the event only on specific devices, use the ``:device=`` suffix.

The following example:

* Records the percentage of time the GPU was busy on all devices
* Counts the number of waves sent to SQs on device 0
* Counts the number of VALU instructions issued on device 1

.. code-block:: shell

   ROCPROFSYS_ROCM_EVENTS = GPUBusy     SQ_WAVES:device=0    SQ_INSTS_VALU:device=1

ROCPROFSYS_GPU_PERF_COUNTERS
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``ROCPROFSYS_GPU_PERF_COUNTERS`` collects GPU hardware counters by periodically polling
the device. It takes a comma-separated list of counter names. If the setting is empty,
no counters are polled.

``ROCPROFSYS_GPU_PERF_COUNTERS`` is separate from ``ROCPROFSYS_ROCM_EVENTS``.
``ROCPROFSYS_ROCM_EVENTS`` collects counters for each kernel dispatch, while
``ROCPROFSYS_GPU_PERF_COUNTERS`` samples counters for the device over time.
Do not use the two settings together.

This setting requires ROCprofiler-SDK 0.6.0 or later.

.. code-block:: shell

   ROCPROFSYS_GPU_PERF_COUNTERS = SQ_WAVES,SQ_BUSY_CYCLES

Each sample reports the counter values for that sample interval. Derived counters that
are ratios, such as ``MfmaUtil`` and ``GPU_UTIL``, are computed from their input
counters over the interval. Some derived counters cannot be computed this way. They are
not collected, and an error in the log names each one:

* counters whose expression uses ``accumulate()``, for example ``LdsLatency``
* counters whose ratio reads a hardware counter outside ``reduce()``, for example
  ``RDC_OPS_16_PER_SIMDCYCLE``, ``RDC_OPS_32_PER_SIMDCYCLE`` and
  ``RDC_OPS_64_PER_SIMDCYCLE``

Use ``ROCPROFSYS_ROCM_EVENTS`` to collect these counters for each kernel dispatch.

.. note::

   Starting with ROCm 10.3, collecting GPU performance counters with
   ``ROCPROFSYS_GPU_PERF_COUNTERS`` requires the ``CAP_PERFMON`` Linux capability
   (``CAP_SYS_ADMIN`` also satisfies this requirement). Without either capability,
   which is normal for an unprivileged account, the GPU cannot be locked for exclusive
   profiling and device-wide counter collection is degraded. If another process profiles
   the same GPU, the counter values might be inaccurate.

   To get exact counter values and complete device-wide collection, run the profiler
   with ``CAP_PERFMON``, for example as root:

   .. code-block:: shell

      sudo -E rocprof-sys-run ...

   Use ``capsh --print`` to list the capabilities of the current shell.

ROCPROFSYS_ROCM_GROUP_BY_QUEUE
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default, the Perfetto trace groups the kernel dispatch and memory copy
operations to tracks corresponding to their HIP Stream ID. However, with the
``ROCPROFSYS_ROCM_GROUP_BY_QUEUE=ON`` setting, the events are on separate tracks
and grouped by hardware queue.

Exploring GPU Metrics
---------------------

ROCm Systems Profiler supports GPU metrics collection, sampling, and API tracing via `ROCprofiler-SDK <https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/index.html>`_ and `AMD-SMI <https://rocm.docs.amd.com/projects/amdsmi/en/latest/>`_.
ROCprofiler-SDK supports application tracing to provide a big picture of the GPU application execution and kernel profiling to provide low-level hardware details from the performance counters.
The AMD-SMI library offers a unified tool for managing, monitoring, and retrieving information about the system's drivers and GPUs.

Sampling GPU metrics like utilization, temperature, power consumption, memory usage, etc., can be configured with ``ROCPROFSYS_AMD_SMI_METRICS``.
The ``ROCPROFSYS_USE_AMD_SMI`` setting should be enabled for GPU metric collection.

For example, the following is a valid configuration:

.. code-block:: shell

   ROCPROFSYS_AMD_SMI_METRICS=busy,temp,power,vcn_activity,mem_usage

Supported values for ``ROCPROFSYS_AMD_SMI_METRICS`` are: ``all`` (or empty), ``none``, ``busy``,
``gfx_clock``, ``jpeg_activity``, ``mem_clock``, ``mem_usage``, ``pcie``, ``power``,
``sdma_usage``, ``temp``, ``vcn_activity``, ``xgmi``.

.. note::

   The ``sdma_usage`` metric requires AMD GPU driver 31.40 or higher and an Instinct-family GPU.

API tracing is configured with the ``ROCPROFSYS_ROCM_DOMAINS`` setting. The domains are used to filter the events that are captured during profiling.
Supported values for this setting are those supported by ROCprofiler-SDK, which are returned by the API ``get_callback_tracing_names()`` and ``get_buffer_tracing_names()``. See the `ROCprofiler-SDK developer API documentation <https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/_doxygen/rocprofiler-sdk/html/>`_ to learn more about ROCprofiler-SDK APIs.
Use the following command to view the available domains:

.. code-block:: shell

   rocprof-sys-avail -bd -r ROCM_DOMAINS

.. note::

   Some settings can enable tracing for multiple domains, such as:

   * ``hip_api`` which will enable both ``hip_runtime_api`` and ``hip_compiler_api``.
   * ``hsa_api`` which will enable all hsa domains, ``hsa_core_api``, ``hsa_amd_ext_api``, ``hsa_image_ext_api``, and ``hsa_finalize_ext_api``.
   * ``kfd_events`` which will enable all Kernel Fusion Driver (KFD) domains,
     ``kfd_page_fault``, ``kfd_page_migrate``, ``kfd_queue``,
     ``kfd_event_queue``, ``kfd_event_unmap_from_gpu``, and
     ``kfd_event_dropped_events``. Requires ``HSA_XNACK=1``, an XNACK-capable
     GPU, and ROCm 7.13 or later. For standalone `ROCprofiler-SDK <https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/index.html>`_ installations, requires ROCprofiler-SDK 1.2.2 or later.

For example, the following is a valid configuration:

.. code-block:: shell

   ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api,kernel_dispatch,memory_copy,rocdecode_api,rocjpeg_api

Add ``hipfile_api`` to trace the hipFile (direct-to-GPU I/O) API:

.. code-block:: shell

   ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api,kernel_dispatch,memory_copy,hipfile_api

This traces individual hipFile API calls. To instead sample per-GPU hipFile I/O
counters, such as fastpath and fallback operation counts, bandwidth, and bytes
transferred, enable ``ROCPROFSYS_USE_HIPFILE`` and select metrics with
``ROCPROFSYS_HIPFILE_METRICS``. The two features are independent and can be used
together. For the full workflow, see
:doc:`hipFile Infinity Storage I/O telemetry <./hipfile-telemetry>`.


For KFD event tracing, first check whether your GPU supports XNACK by running
``rocminfo | grep xnack``. If the output contains ``xnack-``, XNACK is available
but disabled by default. Enable it by setting the environment variable
``HSA_XNACK=1``; running ``rocminfo`` again should then show ``xnack+``.

.. code-block:: shell

   export HSA_XNACK=1

Then add ``kfd_events`` to ``ROCPROFSYS_ROCM_DOMAINS`` in your configuration file
or on the command line. For example:

.. code-block:: shell

   ROCPROFSYS_ROCM_DOMAINS=kfd_events

ROCPROFSYS_USE_UNIFIED_MEMORY_PROFILING
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Enables generation of unified-memory profiling reports from KFD page-fault and
page-migration events. Two files are written alongside the usual Perfetto and
ROCpd outputs:

* ``unified_memory.txt`` -- human-readable per-GPU summary with fault counts,
  trigger breakdown (``gpu_page_fault``, ``cpu_page_fault``, ``prefetch``), and
  host-to-device / device-to-host effective migration throughput when migration
  events are present.
* ``unified_memory.json`` -- machine-readable equivalent with the same fields
  plus an ``xnack_enabled`` flag and an always-present
  ``device_to_device`` direction bucket for schema stability. Migration buckets
  can remain at zero on systems that do not generate KFD migration events.

The migration-throughput value is computed as migrated bytes divided by KFD
page-migration event duration. It is an end-to-end migration-service metric and
should not be interpreted as PCIe, XGMI, SDMA, HBM, or raw memory-subsystem
bandwidth.

On MI300A and other systems where CPU and GPU agents point to the same physical
HBM, page faults can occur without page migrations because there is no separate
CPU memory and GPU memory to migrate between. In that topology, the
unified-memory view is expected to be fault-only: page-fault totals and trigger
breakdowns can populate, migration counters remain zero, and the Perfetto
migration-throughput track is not shown.

Requires an XNACK-capable AMD GPU with ``HSA_XNACK=1`` and ROCm 7.13 or later. For standalone `ROCprofiler-SDK <https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/index.html>`_ installations, requires ROCprofiler-SDK 1.2.2 or later. The KFD tracing domains
(``kfd_page_fault``, ``kfd_page_migrate``) are enabled automatically when this
setting is on -- you do not need to add ``kfd_events`` to
``ROCPROFSYS_ROCM_DOMAINS`` separately.

.. code-block:: shell

   export HSA_XNACK=1
   export ROCPROFSYS_USE_UNIFIED_MEMORY_PROFILING=ON

By default, unified-memory reports are written next to the active trace backend
output. Set ``ROCPROFSYS_UNIFIED_MEMORY_OUTPUT_PATH`` to write
``unified_memory`` reports to a dedicated directory:

.. code-block:: shell

   export ROCPROFSYS_UNIFIED_MEMORY_OUTPUT_PATH=ump-output

For a step-by-step workflow with examples and sample output, see
:doc:`Unified memory profiling <./unified-memory-profiling>`.

ROCPROFSYS_SELECTED_REGIONS
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ``ROCPROFSYS_SELECTED_REGIONS`` setting limits tracing to activity that occurs inside
specific roctx regions. When set, only GPU kernel dispatches, HIP API calls, and other
traced events that occur while a matching roctx region is active are recorded.
Regions are matched against the message passed to ``roctxRangeStartA()`` /
``roctxRangeStop()`` (process-wide range markers).

The value is a comma-separated list of region names:

.. code-block:: shell

   ROCPROFSYS_SELECTED_REGIONS=Region1,Region2

When this variable is empty (the default), all activity is traced regardless of roctx regions.

Nested regions are supported. For example, if ``Region2`` is opened inside ``Region1``,
filtering on ``Region1`` captures activity in both ``Region1`` and the nested ``Region2``.
Filtering on ``Region2`` captures only activity inside the inner ``Region2`` scope.

.. note::

   ``ROCPROFSYS_SELECTED_REGIONS`` uses process-wide ``roctxRangeStartA`` / ``roctxRangeStop``
   markers, not thread-local ``roctxRangePush`` / ``roctxRangePop``.

   When combined with ``roctxProfilerPause`` / ``roctxProfilerResume``, a pause issued
   outside an active target region is ignored — each region entry resets the pause state.

.. note::

   Counter tracks may show a small latency between the region boundary and the
   closing zero-valued sentinel sample.  This is expected behavior — the sentinel
   is written by a callback that executes after ``roctxRangeStop()`` returns, so a
   gap of a few tens of microseconds is normal and does not indicate any problem
   with the trace.  Increasing the process-sampling frequency
   (``ROCPROFSYS_PROCESS_SAMPLING_FREQ``) will reduce this gap.

Example: trace only activity inside a region named ``Compute``:

.. code-block:: shell

   ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api,marker_api,kernel_dispatch \
   ROCPROFSYS_SELECTED_REGIONS=Compute \
   rocprof-sys-run -- ./my_app

rocprof-sys-avail examples
-----------------------------------

The following examples demonstrate how to use ``rocprof-sys-avail`` to perform several common
configuration tasks.

Generating a default configuration file
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: shell

   $ rocprof-sys-avail -G ~/.rocprofiler-systems.cfg
   [rocprof-sys-avail] Outputting text configuration file '/home/user/.rocprofiler-systems.cfg'...
   $ cat ~/.rocprofiler-systems.cfg
   # auto-generated by rocprof-sys-avail (version 1.11.0) on 2026-12-11 @ 23:04

   ROCPROFSYS_CONFIG_FILE                             =
   ROCPROFSYS_TRACE                                   = false
   ROCPROFSYS_TRACE_DELAY                             = 0
   ROCPROFSYS_TRACE_DURATION                          = 0
   ROCPROFSYS_TRACE_PERIOD_CLOCK_ID                   = realtime
   ROCPROFSYS_TRACE_PERIODS                           =
   ROCPROFSYS_PROFILE                                 = false
   ROCPROFSYS_USE_SAMPLING                            = false
   ROCPROFSYS_USE_PROCESS_SAMPLING                    = true
   ROCPROFSYS_USE_AMD_SMI                             = true
   ROCPROFSYS_USE_AINIC                               = false
   ROCPROFSYS_USE_KOKKOSP                             = false
   ROCPROFSYS_USE_CAUSAL                              = false
   ROCPROFSYS_USE_HIPFILE                             = false
   ROCPROFSYS_USE_MPIP                                = true
   ROCPROFSYS_USE_OPENSHMEM                           = false
   ROCPROFSYS_USE_PID                                 = true
   ROCPROFSYS_USE_RCCLP                               = false
   ROCPROFSYS_USE_ROCPD                               = true
   ROCPROFSYS_USE_UCX                                 = false
   ROCPROFSYS_USE_UNIFIED_MEMORY_PROFILING            = false
   ROCPROFSYS_OUTPUT_PATH                             = rocprofiler-systems-%tag%-output
   ROCPROFSYS_OUTPUT_PREFIX                           =
   ROCPROFSYS_AMD_SMI_METRICS                         = busy, temp, power, mem_usage
   ROCPROFSYS_CAUSAL_BACKEND                          = auto
   ROCPROFSYS_CAUSAL_BINARY_EXCLUDE                   =
   ROCPROFSYS_CAUSAL_BINARY_SCOPE                     = %MAIN%
   ROCPROFSYS_CAUSAL_DELAY                            = 0
   ...

When creating a new configuration file, the following recommendations apply:

* Use the ``--all`` option to view all descriptions, choices, and other information in the configuration file.
* To create a new configuration without inheriting from an existing ``${HOME}/.rocprof-sys.cfg`` file,
  set ``ROCPROFSYS_SUPPRESS_CONFIG=ON`` in the environment beforehand.
* To create a new configuration that makes minor changes to an existing configuration,
  set ``ROCPROFSYS_CONFIG_FILE=/path/to/existing/file`` and define the changes as environment
  variables before generating it.

Viewing the setting descriptions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: shell

   $ rocprof-sys-avail -S -bd
   |------------------------------------|-------------------------------------------------------------------|
   |        ENVIRONMENT VARIABLE        |                            DESCRIPTION                            |
   |------------------------------------|-------------------------------------------------------------------|
   | ROCPROFSYS_AMD_SMI_METRICS         | amd-smi metrics to collect: busy, temp, power, mem_usage, sdma... |
   | ROCPROFSYS_CAUSAL_BACKEND          | Backend for call-stack sampling. See https://rocm.docs.amd.com... |
   | ROCPROFSYS_CAUSAL_BINARY_EXCLUDE   | Excludes binaries matching the list of provided regexes from c... |
   | ROCPROFSYS_CAUSAL_BINARY_SCOPE     | Limits causal experiments to the binaries matching the provide... |
   | ROCPROFSYS_CAUSAL_DELAY            | Length of time to wait (in seconds) before starting the first ... |
   | ROCPROFSYS_CAUSAL_DURATION         | Length of time to perform causal experimentation (in seconds) ... |
   | ROCPROFSYS_CAUSAL_FUNCTION_EXCLUDE | Excludes functions matching the list of provided regexes from ... |
   | ROCPROFSYS_CAUSAL_FUNCTION_SCOPE   | List of <function> regex entries for causal profiling (separat... |
   | ROCPROFSYS_CAUSAL_MODE             | Perform causal experiments at the function-scope or line-scope... |
   | ROCPROFSYS_CAUSAL_RANDOM_SEED      | Seed for random number generator which selects speedups and ex... |
   | ROCPROFSYS_CAUSAL_SOURCE_EXCLUDE   | Excludes source files or source file + lineno pair (i.e. <file... |
   | ROCPROFSYS_CAUSAL_SOURCE_SCOPE     | Limits causal experiments to the source files or source file +... |
   ...

Viewing components
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: shell

   $ rocprof-sys-avail -C -bd
   |----------------------|-------------------------------------------------------------------|
   |      COMPONENT       |                            DESCRIPTION                            |
   |----------------------|-------------------------------------------------------------------|
   | allinea_map          | Controls the AllineaMAP sampler.                                  |
   | caliper_marker       | Generic forwarding of markers to Caliper instrumentation.         |
   | caliper_config       | Caliper configuration manager.                                    |
   | caliper_loop_marker  | Variant of caliper_marker with support for loop marking.          |
   | cpu_clock            | Total CPU time spent in both user- and kernel-mode.               |
   | cpu_util             | Percentage of CPU-clock time divided by wall-clock time.          |
   | craypat_counters     | Names and value of any counter events that have been set to co... |
   | craypat_flush_buffer | Writes all the recorded contents in the data buffer. Returns t... |
   | craypat_heap_stats   | Undocumented by 'pat_api.h'.                                      |
   | craypat_record       | Toggles CrayPAT recording on calling thread.                      |
   | craypat_region       | Adds region labels to CrayPAT output.                             |
   | current_peak_rss     | Absolute value of high-water mark of memory allocation in RAM.    |
   ...

Viewing hardware counters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: shell

   $ rocprof-sys-avail -H -bd
   |------------------|--------|-----------------------------------------------------|
   | HARDWARE COUNTER | DEVICE |                     DESCRIPTION                     |
   |------------------|--------|-----------------------------------------------------|
   | PAPI_BRU_IDL     | CPU    | Cycles branch units are idle                        |
   | PAPI_BR_CN       | CPU    | Conditional branch instructions                     |
   | PAPI_BR_INS      | CPU    | Branch instructions                                 |
   | PAPI_BR_MSP      | CPU    | Conditional branch instructions mispredicted        |
   | PAPI_BR_NTK      | CPU    | Conditional branch instructions not taken           |
   | PAPI_BR_PRC      | CPU    | Conditional branch instructions correctly predicted |
   | PAPI_BR_TKN      | CPU    | Conditional branch instructions taken               |
   | PAPI_BR_UCN      | CPU    | Unconditional branch instructions                   |
   | PAPI_BTAC_M      | CPU    | Branch target address cache misses                  |
   | PAPI_CA_CLN      | CPU    | Requests for exclusive access to clean cache line   |
   | PAPI_CA_INV      | CPU    | Requests for cache line invalidation                |
   | PAPI_CA_ITV      | CPU    | Requests for cache line intervention                |
   ...

.. _creating-a-configuration-file:

Creating a configuration file
========================================

ROCm Systems Profiler supports three configuration file formats: JSON, XML, and plain text.
Use ``rocprof-sys-avail -G <filename> -F txt json xml`` to generate default
configuration files in each format. Optionally
include the ``--all`` flag to include full descriptions and other information.
Configuration files are specified by the ``ROCPROFSYS_CONFIG_FILE`` environment variable
which by default looks for ``${HOME}/.rocprofiler-systems.cfg`` and ``${HOME}/.rocprofiler-systems.json``.
Multiple configuration files can be concatenated using the ``:`` symbol, for example:

.. code-block:: shell

   export ROCPROFSYS_CONFIG_FILE=~/.config/rocprofiler-systems.cfg:~/.config/rocprofiler-systems.json

If a configuration variable is specified in both a configuration file and in the environment,
the environment variable takes precedence.

Sample text configuration file
-----------------------------------

Text files support very basic variables and are case insensitive.
Variables are created when an lvalue starts with a ``$`` and are
de-referenced when they appear as rvalues.

Entries in the text configuration file which do not match a known setting
in ``rocprof-sys-avail`` but are prefixed with ``ROCPROFSYS_`` are interpreted as
environment variables. They are exported via ``setenv``
but do not override an existing value for the environment variable.

.. code-block:: shell

   # lvals starting with $ are variables
   $ENABLE                         = ON
   $SAMPLE                         = OFF

   # use fields
   ROCPROFSYS_TRACE                 = $ENABLE
   ROCPROFSYS_PROFILE               = $ENABLE
   ROCPROFSYS_USE_SAMPLING          = $SAMPLE
   ROCPROFSYS_USE_PROCESS_SAMPLING  = $SAMPLE

   # debug
   ROCPROFSYS_LOG_LEVEL             = info

   # output fields
   ROCPROFSYS_OUTPUT_PATH           = rocprof-sys-output
   ROCPROFSYS_OUTPUT_PREFIX         = %tag%/
   ROCPROFSYS_TIME_OUTPUT           = OFF
   ROCPROFSYS_USE_PID               = OFF

   # timemory fields
   ROCPROFSYS_PAPI_EVENTS           = PAPI_TOT_INS PAPI_FP_INS
   ROCPROFSYS_TIMEMORY_COMPONENTS   = wall_clock peak_rss trip_count
   ROCPROFSYS_MEMORY_UNITS          = MB
   ROCPROFSYS_TIMING_UNITS          = sec

   # sampling fields
   ROCPROFSYS_SAMPLING_FREQ         = 50
   ROCPROFSYS_SAMPLING_DELAY        = 0.1
   ROCPROFSYS_SAMPLING_GPUS         = all

   # misc env variables (see metadata JSON file after run)
   $env:ROCPROFSYS_SAMPLING_KEEP_DYNINST_SUFFIX  = OFF

Sample JSON configuration file
-----------------------------------

In a JSON configuration file, the settings are nested under a ``"rocprofiler-systems"`` root
object. A configuration file with any other root object, such as ``"rocprof-sys"``, is rejected with the
error ``Config file '<file>' is missing the expected 'rocprofiler-systems' root object and cannot be loaded``.
The following example sets ``ROCPROFSYS_SAMPLING_FREQ``:

.. code-block:: json

   {
      "rocprofiler-systems": {
         "settings": {
               "ROCPROFSYS_SAMPLING_FREQ": {
                  "value": 77
               }
         }
      }
   }

.. note::

   ``rocprof-sys-avail -G <filename> -F json`` writes the configuration in the hierarchical
   preset format (with top-level groups such as ``tracing``, ``sampling`` and ``output``). Load that file
   with the ``--preset=<filename>`` option of ``rocprof-sys-sample`` or ``rocprof-sys-run``, not with
   ``ROCPROFSYS_CONFIG_FILE``.

Sample XML configuration file
-----------------------------------

The full XML specification for a configuration value (generated by ``rocprof-sys-avail -G <filename> -F xml --all``)
contains the name, the environment variable, the description, the data type, and the initial and current values:

.. code-block:: xml

   <?xml version="1.0" encoding="utf-8"?>
   <timemory_xml>
      <rocprofiler-systems>
         <settings>
               <cereal_class_version>2</cereal_class_version>
               <!-- Full setting specification -->
               <ROCPROFSYS_SAMPLING_FREQ>
                  <name>sampling_freq</name>
                  <environ>ROCPROFSYS_SAMPLING_FREQ</environ>
                  <description>Number of software interrupts per second when ROCPROFSYS_USE_SAMPLING=ON</description>
                  <count>-1</count>
                  <max_count>-1</max_count>
                  <cmdline/>
                  <categories>
                     <value0>custom</value0>
                     <value1>librocprof-sys</value1>
                     <value2>process_sampling</value2>
                     <value3>rocprofsys</value3>
                     <value4>sampling</value4>
                  </categories>
                  <data_type>double</data_type>
                  <initial>300</initial>
                  <value>300</value>
                  <updated>default</updated>
                  <enabled>true</enabled>
               </ROCPROFSYS_SAMPLING_FREQ>
               <!-- etc. -->
         </settings>
      </rocprofiler-systems>
   </timemory_xml>

Without ``--all``, the generated file contains only the ``name`` and ``value`` of each setting. When
writing an XML configuration file, it is minimally acceptable to set the ``value``, for example
``ROCPROFSYS_SAMPLING_FREQ=77``:

.. code-block:: xml

   <?xml version="1.0" encoding="utf-8"?>
   <timemory_xml>
      <rocprofiler-systems>
         <settings>
               <ROCPROFSYS_SAMPLING_FREQ>
                  <value>77</value>
               </ROCPROFSYS_SAMPLING_FREQ>
         </settings>
      </rocprofiler-systems>
   </timemory_xml>
