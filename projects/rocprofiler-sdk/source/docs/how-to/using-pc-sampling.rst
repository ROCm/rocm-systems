.. meta::
  :description: Documentation of the usage of pc-sampling with rocprofv3 command-line tool
  :keywords: Sampling PC, Sampling program counter, rocprofv3, rocprofv3 tool usage, Using rocprofv3, ROCprofiler-SDK command line tool, PC sampling

.. _using-pc-sampling:

==================
Using PC sampling
*****************************
Using PC sampling
*****************************

PC (Program Counter) sampling is a GPU profiling technique that periodically samples the program counter during GPU kernel execution. PC sampling helps in understanding code execution patterns and identifying hotspots.

Here are the benefits of using PC sampling:

- Identify performance bottlenecks
- Understand kernel execution behavior
- Analyze code coverage
- Find heavily executed code paths

To try out the PC sampling feature, you can use the ``rocprofv3`` command-line tool or the ROCprofiler-SDK library on ROCm 6.4 or later.

For a comparison of the HOST_TRAP and STOCHASTIC sampling methods, see :ref:`Sampling methods <glance-pc-sampling-methods>` in the SDK overview.

.. _pc-sampling-supported-gpus:

Supported AMD Instinct GPUs
============================

The following table lists the AMD Instinct™ GPUs supporting PC sampling and shows whether they support stochastic PC sampling and host-trap PC sampling:

.. list-table::
  :header-rows: 1

  * - AMD Instinct GPU
    - Architecture
    - Stochastic PC sampling
    - Host-trap PC sampling

  * - MI355X
    - CDNA4
    - ✅
    - ✅

  * - MI350X
    - CDNA4
    - ✅
    - ✅

  * - MI350P
    - CDNA4
    - ✅
    - ✅

  * - MI325X
    - CDNA3
    - ✅
    - ✅

  * - MI300X
    - CDNA3
    - ✅
    - ✅

  * - MI300A
    - CDNA3
    - ✅
    - ✅

  * - MI250X
    - CDNA2
    - ❌
    - ✅

  * - MI250
    - CDNA2
    - ❌
    - ✅

  * - MI210
    - CDNA2
    - ❌
    - ✅

.. note::

   AMD Instinct MI100 (CDNA1, gfx908) is not listed because it lacks the hardware support that PC sampling requires.

PC sampling availability and configuration
===========================================

To check if the GPU supports PC sampling, use:

.. code-block:: bash

  rocprofv3 -L

Or

.. code-block:: bash

  rocprofv3 --list-avail

The output lists if ``rocprofv3`` supports PC sampling on the GPU and the supported configuration.

.. code-block:: bash

    GPU:0
    NAME:gfx90a
    configs:
       Method              :host_trap
       Unit                :time
       Min_Interval        :1
       Max_Interval        :18446744073709551615
       Flags               :none

The preceding output shows that the GPU supports PC sampling with the ``ROCPROFILER_PC_SAMPLING_METHOD_HOST_TRAP`` method and the ``ROCPROFILER_PC_SAMPLING_UNIT_TIME`` unit. The minimum and maximum intervals are also displayed.

.. note::
   Important firmware fixes to host-trap and stochastic PC-sampling for AMD Instinct MI300X have been made in ROCm 7.0.
   To ensure that you have the latest fixes, check if you have the correct firmware versions installed:

   For host-trap PC-sampling on MI300X: PSP TOS Firmware >= version 00.36.02.59 or 0x00360259
   For stochastic PC-sampling on MI300X  as described in the following section: MEC Firmware feature version: 50, firmware version >= 0x0000001a

To check the firmware versions, use:

.. code-block:: bash

  # To check PSP TOS Firmware:
  sudo cat /sys/kernel/debug/dri/0/amdgpu_firmware_info | grep SOS

  # To check MEC Firmware:
  sudo cat /sys/kernel/debug/dri/1/amdgpu_firmware_info | grep MEC

Based on the available PC-sampling configurations, use the following command to profile the application using PC-sampling:

.. code-block:: bash

  rocprofv3 --pc-sampling-beta-enabled --pc-sampling-method host_trap --pc-sampling-unit time --pc-sampling-interval 1 --output-format csv -- <application_path>

The preceding command enables PC sampling with the ``host_trap`` method, ``time`` unit, and an interval of ``1`` μs (microsecond). Replace ``<application_path>`` with the path to the application you want to profile.

This generates two files, ``agent_info.csv`` and ``pc_sampling_host_trap.csv``. Both files are prefixed with the process ID.

Here are the contents of ``pc_sampling_host_trap.csv`` file generated for MatrixTranspose sample application:

.. _pc_sampling_host_trap:

.. csv-table:: PC sampling host trap
   :file: /data/pc_sampling_host_trap.csv
   :widths: 20,10,10,10,10,20
   :header-rows: 1


For description of the fields in the output file, see :ref:`pc-sampling-fields`.

If you find the ``Instruction_Comment`` field in the output file to be empty, populate this field by compiling your application with debug symbols.
Enabling debug symbols while compiling the application maps back to the source line. This helps in understanding the code execution pattern and hotspots.

.. csv-table:: PC sampling host trap with debug symbols
   :file: /data/pc_sampling_host_trap_debug.csv
   :widths: 20,10,10,10,10,20
   :header-rows: 1


The preceding output shows the ``Instruction_Comment`` field populated with the source-line information.

.. _pc-sampling-fields:

PC sampling fields
===================

Here are the fields in the output file generated by PC sampling:

- ``Sample_Timestamp``: Timestamp when sample is generated
- ``Exec_Mask``: Active SIMD lanes when sampled
- ``Dispatch_Id``: Originating kernel dispatch ID
- ``Instruction``: Assembly instruction such as ``s_load_dword s8, s[1:2], 0x10``
- ``Instruction_Comment``: Instruction comment that maps back to the source-line if debug symbols were enabled when application was compiled
- ``Correlation_Id``: API launch call ID that matches dispatch ID

 To dump samples in a more comprehensive format, use JSON through ``--output-format json``:

.. code-block:: bash

  rocprofv3 --pc-sampling-beta-enabled --pc-sampling-method host_trap --pc-sampling-unit time --pc-sampling-interval 1 --output-format json -- <application_path>

The preceding command generates a JSON file with the comprehensive output. Here is a trimmed down output with multiple records:

.. code-block:: text

  {
    "pc_sample_host_trap": [
      {
        "record": {
          "hw_id": {
            "chiplet": 0,
            "wave_id": 0,
            "simd_id": 2,
            "pipe_id": 0,
            "cu_or_wgp_id": 1,
            "shader_array_id": 0,
            "shader_engine_id": 2,
            "workgroup_id": 0,
            "vm_id": 3,
            "queue_id": 2,
            "microengine_id": 1
          },
          "pc": {
            "code_object_id": 1,
            "code_object_offset": 20228
          },
          "exec_mask": 18446744073709551615,
          "timestamp": 51040126667689,
          "dispatch_id": 1,
          "corr_id": {
            "internal": 1,
            "external": 0
          },
          "wrkgrp_id": {
            "x": 182,
            "y": 0,
            "z": 0
          },
          "wave_in_grp": 1
        },
        "inst_index": 0
      },
      {
        "record": {
          "hw_id": {
            "chiplet": 0,
            "wave_id": 0,
            "simd_id": 2,
            "pipe_id": 0,
            "cu_or_wgp_id": 0,
            "shader_array_id": 0,
            "shader_engine_id": 2,
            "workgroup_id": 0,
            "vm_id": 3,
            "queue_id": 2,
            "microengine_id": 1
          },
          "pc": {
            "code_object_id": 1,
            "code_object_offset": 20236
          },
          "exec_mask": 18446744073709551615,
          "timestamp": 51040126667689,
          "dispatch_id": 1,
          "corr_id": {
            "internal": 1,
            "external": 0
          },
          "wrkgrp_id": {
            "x": 158,
            "y": 0,
            "z": 0
          },
          "wave_in_grp": 2
        },
        "inst_index": 1
      }
    ]
  }

For description of the fields in the JSON output, see :ref:`output-file-fields`.

Host-trap PC sampling and arbitrary sampling skid
==================================================

Host-trap PC sampling is a software-based technique that utilizes a background kernel thread
to periodically interrupt running waves to capture the program counter (PC).
This method is effective for gathering performance data without requiring specialized hardware
to snapshot the waves. However, this method has certain limitations due to the potential delay between
receiving and processing the interrupt by the wave to capture the PC.
This delay can lead to a sampling skid, where the PC samples might be attributed to the instructions
that are up to two instructions away from the actual source of latency.
This results in a non-precise intra-kernel sampling method.

When analyzing an application profile generated by host-trap PC sampling,
it is important to consider not only the costliest reported instruction but
also the instructions immediately preceding or following it.
If the costly instruction is near a branch instruction, it is important
to consider the instruction targeted by the branch and the one immediately following it as well.

To address the limitations of host-trap sampling, the hardware-based stochastic PC sampling method
has been developed. This method provides precise intra-kernel sampling with zero sampling skid,
offering more accurate performance insights.

It is important to note that the skid issue inherent in host-trap PC sampling is not likely to be resolved
in its current form. Therefore, to achieve more precise performance profiling, it is recommended to adopt stochastic PC sampling starting with the gfx942 architecture.

Hardware-based (stochastic) PC sampling method
===============================================

The ``ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC`` method has been introduced for the gfx942 architecture.
It employs a specific hardware for probing waves actively running on the GPU.
Besides the information already provided with ``ROCPROFILER_PC_SAMPLING_METHOD_HOST_TRAP`` useful for
determining hotspots within the kernel, this method delivers additional information, which helps to determine
whether a sampled wave issued an instruction represented with the specified PC.
If not, this method provides the reason for not issuing the instruction (stall reason).
Such information is particularly useful for understanding stalls during kernel execution.

To use this method on gfx942, it is recommended to list available PC sampling configurations to verify if the latest ROCm stack is installed on the system using:

.. code-block:: bash

  rocprofv3 -L

An output similar to the following indicates that the ``ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC`` method is available:

.. code-block:: bash

    GPU:1
    NAME:gfx942
    configs:
       Method              :stochastic
       Unit                :cycle
       Min_Interval        :256
       Max_Interval        :2147483648
       Flags               :interval pow2

.. note::

  On gfx942, ``ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC`` requires intervals to be specified in cycles with values as powers of 2.

To profile an application with ``ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC`` PC sampling enabled on gfx942, use:

.. code-block:: bash

  rocprofv3 --pc-sampling-beta-enabled --pc-sampling-method stochastic --pc-sampling-unit cycles --pc-sampling-interval 1048576 --output-format csv, json -- <application_path>

The preceding command serializes samples in both CSV and JSON output formats in the ``pc_sampling_stochastic.csv`` and ``out_results.json`` files, respectively.

On comparing the :ref:`pc_sampling_stochastic.csv <pc_sampling_stochastic>` to :ref:`pc_sampling_host_trap.csv <pc_sampling_host_trap>`, you can notice that the ``ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC`` method
generates the following additional fields:

- ``Wave_Issued_Instruction``: Indicates whether the wave issued an instruction represented with the specified PC. Value = 1 for yes and 0 for no.

- ``Instruction_Type``: If the value of ``Wave_Issued_Instruction`` is 1, this field indicates the type of the issued instruction. Otherwise, this field remains irrelevant.

- ``Stall_Reason``: If the value of ``Wave_Issued_Instruction`` is 0, this field indicates the reason for not issuing the instruction (stall reason). Otherwise, this field remains irrelevant.

- ``Wave_Count``: Total number of waves actively running on a compute unit when the sample is generated.

.. _pc_sampling_stochastic:

.. csv-table:: PC sampling stochastic with debug symbols
   :file: /data/pc_sampling_stochastic_debug.csv
   :widths: 20,10,10,10,10,20,10,20,20,10
   :header-rows: 1

Similarly, ``ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC`` method delivers additional information to every sample in the JSON output.

Here is a ``out_results.json`` file sample:

.. code-block:: text

  {
    "record": {
      "flags": {
        "has_mem_cnt": 0
      },
      "hw_id": {
        "chiplet": 4,
        "wave_id": 0,
        "simd_id": 2,
        "pipe_id": 3,
        "cu_or_wgp_id": 1,
        "shader_array_id": 0,
        "shader_engine_id": 3,
        "workgroup_id": 0,
        "vm_id": 3,
        "queue_id": 2,
        "microengine_id": 1
      },
      "pc": {
        "code_object_id": 2,
        "code_object_offset": 13880
      },
      "exec_mask": 18446744073709551615,
      "timestamp": 390705261924637,
      "dispatch_id": 29,
      "corr_id": {
        "internal": 29,
        "external": 0
      },
      "wrkgrp_id": {
        "x": 9,
        "y": 489,
        "z": 0
      },
      "wave_in_grp": 0,
      "wave_issued": 1,
      "inst_type": "ROCPROFILER_PC_SAMPLING_INSTRUCTION_TYPE_VALU",
      "wave_cnt": 6,
      "snapshot": {
        "stall_reason": "ROCPROFILER_PC_SAMPLING_INSTRUCTION_NOT_ISSUED_REASON_OTHER_WAIT",
        "dual_issue_valu": 0,
        "arb_state_issue_valu": 1,
        "arb_state_issue_matrix": 0,
        "arb_state_issue_lds": 0,
        "arb_state_issue_lds_direct": 0,
        "arb_state_issue_scalar": 0,
        "arb_state_issue_vmem_tex": 0,
        "arb_state_issue_flat": 0,
        "arb_state_issue_exp": 0,
        "arb_state_issue_misc": 0,
        "arb_state_issue_brmsg": 0,
        "arb_state_stall_valu": 0,
        "arb_state_stall_matrix": 0,
        "arb_state_stall_lds": 0,
        "arb_state_stall_lds_direct": 0,
        "arb_state_stall_scalar": 0,
        "arb_state_stall_vmem_tex": 0,
        "arb_state_stall_flat": 0,
        "arb_state_stall_exp": 0,
        "arb_state_stall_misc": 0,
        "arb_state_stall_brmsg": 0
      }
    },
    "inst_index": 1
  },

Fields starting with ``arb_state_`` are of particular interest as they indicate the state of the arbiter at the time of sampling.
For example, ``arb_state_issue_`` fields indicate the type of instructions issued by the arbiter at the time of sampling.
On the other hand, ``arb_state_stall_`` fields indicate the type of instructions stalled at the time of sampling.
This information is useful for understanding how many instructions per cycle (IPC) are issued.

.. note::

   The ``arb_state_issue_lds_direct``, ``arb_state_issue_brmsg``,
   ``arb_state_stall_lds_direct``, and ``arb_state_stall_brmsg`` fields shown above are
   part of the SDK JSON output only. The gfx9 rocpd PC-sampling blob and its
   ``rocpd_gpu_pc_sample_decoded`` view do not include these arbiter fields.

For information about how to analyze stochastic PC sampling data, see :ref:`cdna3-cdna4-pc-sampling`.

.. _pc-sampling-rocpd-output:

ROCPD output format
====================

PC sampling data can be written to a ROCPD SQLite database. ``rocpd`` is the
default output format, so it is used automatically when ``--output-format`` is
omitted (pass ``--output-format rocpd`` to request it explicitly). This format
stores samples alongside all other profiling data (kernel dispatches, memory
copies, API traces) in a single, queryable ``.db`` file.

.. code-block:: bash

  rocprofv3 --pc-sampling-beta-enabled \
            --pc-sampling-method host_trap \
            --pc-sampling-unit time \
            --pc-sampling-interval 1 \
            --output-format rocpd \
            -- <application_path>

The output file is named ``<pid>_results.db`` by default. You can specify a
custom base name with ``-o``; ``rocprofv3`` appends ``_results.db`` to it, so
``-o my_profile`` produces ``my_profile_results.db``:

.. code-block:: bash

  rocprofv3 --pc-sampling-beta-enabled \
            --pc-sampling-method stochastic \
            --pc-sampling-unit cycles \
            --pc-sampling-interval 1048576 \
            --output-format rocpd \
            -o my_profile \
            -- <application_path>

PC sampling tables in ROCPD
-----------------------------

The following tables are written when PC sampling is enabled:

- ``rocpd_gpu_pc_sample``: One row per sample. Key columns:

  - ``timestamp``: Sample timestamp in nanoseconds
  - ``dispatch_id``: Dispatch ID of the kernel being sampled
  - ``correlation_id``: User-assigned external correlation ID, matching the linked
    ``rocpd_event.correlation_id``. The internal ID is stored in that event's
    ``stack_id``.
  - ``exec_mask``: Active SIMD lanes at sample time (stored as TEXT to preserve
    the full 64-bit mask)
  - ``code_object_id``: ID of the loaded code object
  - ``code_object_offset``: Byte offset within the code object (the PC value)
  - ``agent_id``: GPU agent from the parent dispatch, or from the recorded code
    object when dispatch context is unavailable; NULL when neither is known
  - ``tid``: CPU thread that launched the parent dispatch; NULL when dispatch
    context is unavailable
  - ``event_id``: Foreign key into ``rocpd_event`` (links to the parent dispatch via ``parent_id``)
  - ``wave_issued``, ``inst_type``, ``stall_reason``, ``wave_count``: Stochastic-only fields; NULL for host-trap

- ``rocpd_blob_event``: Raw packed binary data per sample (architecture-specific
  hardware state such as HW ID fields and arbiter-state snapshot for stochastic
  sampling). Each row is linked to a ``rocpd_gpu_pc_sample`` row via ``event_id``.

- ``rocpd_info_blob_schema``: Describes the layout of the binary blob (name,
  total size, byte order, alignment).

- ``rocpd_info_blob_field``: One row per field in the blob schema (field name,
  offset, size, data type). Consumers can decode the binary without
  hard-coding struct layouts.

Parent-dispatch linkage
------------------------

Each PC sample event in ``rocpd_event`` has its ``parent_id`` set to the
``rocpd_event.id`` of the corresponding kernel dispatch. ``parent_id`` is
``NULL`` when the parent dispatch was not captured -- for example when
``--kernel-trace`` is not enabled or the sample was taken outside a tracked
dispatch -- so filter on ``parent_id IS NOT NULL`` when linkage is required.
The sample event's ``parent_stack_id`` contains the parent event's internal
``stack_id`` when dispatch context is available, and is otherwise ``NULL``.
When querying databases merged from multiple recordings, also match on ``guid``
(for example ``... AND K.guid = S.guid``) because ``dispatch_id`` and event ids
are only unique within a single ``guid``. This allows you to join samples to
dispatch metadata:

.. code-block:: sql

  -- All PC samples for a named kernel
    SELECT S.guid, S.timestamp, S.exec_mask, S.code_object_offset
  FROM rocpd_gpu_pc_sample S
    JOIN rocpd_event SE ON SE.id = S.event_id AND SE.guid = S.guid
    JOIN rocpd_event DE ON DE.id = SE.parent_id AND DE.guid = SE.guid
    JOIN rocpd_kernel_dispatch K ON K.event_id = DE.id AND K.guid = DE.guid
    JOIN rocpd_info_kernel_symbol KS ON KS.id = K.kernel_id AND KS.guid = K.guid
  WHERE KS.display_name LIKE '%MatrixTranspose%';

  -- Count samples per dispatch
    SELECT K.guid, K.dispatch_id,
         KS.display_name,
         COUNT(*) AS sample_count
  FROM rocpd_gpu_pc_sample S
    JOIN rocpd_event SE ON SE.id = S.event_id AND SE.guid = S.guid
    JOIN rocpd_event DE ON DE.id = SE.parent_id AND DE.guid = SE.guid
    JOIN rocpd_kernel_dispatch K ON K.event_id = DE.id AND K.guid = DE.guid
    JOIN rocpd_info_kernel_symbol KS ON KS.id = K.kernel_id AND KS.guid = K.guid
    GROUP BY K.guid, K.dispatch_id, KS.display_name
  ORDER BY sample_count DESC;

The ROCPD schema version containing PC sampling support is **3.1.0**. For the
full ROCPD format documentation, see :ref:`using-rocpd-output-format`.

.. _pc-sampling-kernel-replay:

Using PC sampling with kernel replay
====================================

Kernel replay (:ref:`using-kernel-replay-rocprofv3`) runs a selected kernel launch once per ``--pmc``
group, so that several counter groups are collected on that launch in one run of the application.

``rocprofv3`` doesn't combine PC sampling with ``--replay-mode kernel``. Collect PC samples in a
separate run.

PC sampling covers the whole GPU, so a tool built on ROCprofiler-SDK can't limit it to one pass of
a replayed launch. It samples every pass. On AMD Instinct MI200 and MI300 series GPUs, don't
collect dispatch counters and PC samples on the same pass. See
:ref:`kernel-replay-per-pass-services`.
