.. meta::
  :description: Using kernel replay with rocprofv3 to collect multiple counter groups in a single application run
  :keywords: rocprofv3, kernel replay, replay-mode, kernel-replay-beta-enabled, multi-pass counters, application replay, snapshot restore

.. _using-kernel-replay-rocprofv3:

======================================
Using kernel replay with rocprofv3
======================================

``rocprofv3 --replay-mode kernel --kernel-replay-beta-enabled`` collects several hardware-counter
groups in **one application run**. For each kernel dispatch the filters select, the profiler saves
a snapshot of that GPU's tracked device memory, runs the dispatch once per ``--pmc`` group, and
restores the snapshot between passes. Every group sees the same captured inputs.

.. code-block:: text

   one process, one dispatch of kernel K on one GPU

   snapshot                                  the application's device memory
   +-------------------------------+         +-------------------------------+
   | device memory first,          | <------ | hipMalloc / coarse-grained    |
   | pinned host memory for what   | ------> | __device__ and __constant__   |
   | does not fit                  |         +-------------------------------+
   +-------------------------------+           restored before pass 1, 2, ...
     kept for later replays                    left as the last pass wrote it

   GPU time -------------------------------------------------------------------->
   pass 0: execute K, counters = group 0
           restore what K changed
   pass 1: execute K, counters = group 1
           restore what K changed
   pass 2: execute K, counters = group 2
   application continues; it observes one completion, and the memory of the last pass

The snapshot covers every tracked coarse-grained allocation owned by that dispatch's GPU, plus
module-scope ``__device__`` and ``__constant__`` variables. It is the GPU's tracked footprint, which
is wider than the buffers the kernel's source names. The snapshot needs free memory of that size,
and the time to take it grows with the footprint. `What memory comes back`_ and `Cost`_ have the
details, and :ref:`kernel-replay-memory-snapshot` is the inventory.

Without ``--replay-mode kernel``, several ``--pmc`` groups use :ref:`using-application-replay`: the
whole application runs again from the start, once per group.

.. warning::

   Kernel replay is **experimental**. Pass ``--kernel-replay-beta-enabled`` together with
   ``--replay-mode kernel``. The behavior, the SDK header under ``rocprofiler-sdk/experimental/``,
   and the output schema can change.

How it compares
===============

.. list-table::
   :header-rows: 1
   :widths: 24 28 24 24

   * - Approach
     - What runs again
     - Memory
     - Cost
   * - :ref:`Application replay <using-application-replay>` (default)
     - The whole process, once per group
     - None. Each run is a new process
     - ``N`` times the application runtime
   * - **Kernel replay**
     - One dispatch, in place
     - Device snapshot and restore between passes
     - ``N`` times the kernel, plus one snapshot and ``N - 1`` restores
   * - Counter group rotation (``pmc_groups``)
     - Nothing. Later dispatches sample other groups
     - None
     - One application run. Groups are from different dispatches

Kernel replay collects counters. :ref:`using-spm` streams counter samples over time from hardware
ring buffers, which is a different measurement. :ref:`using-thread-trace`, :ref:`using-pc-sampling`,
and SPM are rejected on this command line. A custom tool can stop thread trace or place SPM on
selected passes (:ref:`using-kernel-replay`). PC sampling covers the whole GPU and cannot be
limited to a pass, so collect it in a separate run.

Collecting counters
===================

``--replay-mode kernel`` requires counter collection (``--pmc``, an input-file ``pmc`` line, or
``pmc_groups``) and ``--kernel-replay-beta-enabled``. The number of passes is the number of counter
groups that GPU can collect. There is no pass-count flag.

``--kernel-replay-beta-enabled`` only acknowledges the beta; it does not select kernel replay.
Passing it without ``--replay-mode kernel`` or an input-file job with ``replay_mode: kernel`` is
rejected rather than ignored, so a command line that asks only for the acknowledgement cannot
quietly fall back to application replay.

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES GRBM_COUNT --pmc GRBM_GUI_ACTIVE --replay-mode kernel --kernel-replay-beta-enabled -- <application_path>

Both groups are collected in one run of ``<application_path>``. Each targeted dispatch runs twice.
Pass 0 collects ``SQ_WAVES`` and ``GRBM_COUNT``. The snapshot is restored. Pass 1 collects
``GRBM_GUI_ACTIVE``.

A single ``--pmc`` group still works. The tool asks for one pass, and the dispatch takes the
ordinary path: no snapshot and no restore.

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES GRBM_COUNT --replay-mode kernel --kernel-replay-beta-enabled -- <application_path>

List counters with ``rocprofv3 --list-avail`` or ``rocprofv3-avail``, and check a group with
``rocprofv3-avail pmc-check`` before a long run. See :ref:`using-rocprofv3-avail`. Each ``--pmc``
group must fit in one hardware pass. Kernel replay does not split a group the hardware cannot
collect together.

An input file's jobs each describe a run of their own. ``rocprofv3`` runs those jobs as it would
without ``--replay-mode kernel``, and replay applies inside each job to the groups that job asks
for.

Output
======

All groups from one kernel-replay run are written together. There is no ``pass_n/`` directory per
group. ``pass_n`` is the :ref:`application replay <using-application-replay>` layout.

JSON
----

JSON counter records include ``replay_pass`` (0-based). Every pass of one dispatch shares
``dispatch_id``. ``replay_pass`` is what distinguishes them. The SDK reserves that dispatch id
before the first pass and reuses it.

CSV
---

``counter_collection.csv`` has the same columns as a non-replay run. There is no ``Replay_Pass``
column. Passes share ``Dispatch_Id``, and each pass contributes the counters from its group, so the
counter name identifies the pass when the groups request different counters. When the same counter
is repeated in several groups, those rows share both ``Dispatch_Id`` and ``Counter_Name``. Use
``--output-format json``, or JSON together with CSV, so ``replay_pass`` is explicit.

rocpd
-----

The default output format is ``rocpd``. Convert with ``rocpd convert`` as described in
:ref:`using-rocpd-output-format`.

The ``counters_collection`` view, which ``rocpd convert`` uses for counter CSV and Perfetto output,
has one row per dispatch and counter. A counter repeated across groups is collected by every pass
whose group lists it, and the view reports the mean of those passes, so a sanity counter such as
``SQ_WAVES`` in every group reads the same as it does in a single pass. The individual passes stay
in the database: a ``rocpd_pmc_event`` row from a pass after the first carries the pass index as
``replay_pass`` in its ``extdata`` column, and a row without it belongs to pass 0. The
``pmc_events`` view, which has one row per counter instance and pass, reports it as a
``replay_pass`` column.

The mean counts only passes that contain that counter. For a run without kernel replay, all PMC
rows are untagged, so ``counters_collection`` keeps its existing columns and continues to report
the sum across hardware instances.

What memory comes back
======================

Between passes, kernel replay restores:


* Coarse-grained device allocations from ``hipMalloc``, ``hsa_amd_memory_pool_allocate``, and
  ``hsa_memory_allocate``. See
  `HIP memory management <https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management.html>`_.
* Module-scope ``__device__`` and ``__constant__`` variables in loaded executables.

It leaves these as the application last wrote them:

* Fine-grained device memory, and unified and managed memory.
* ``hipMallocAsync`` and other stream-ordered pools.
* Host memory, another GPU's memory, kernarg, and executable allocations.
* Device state that is not exposed as a variable symbol, such as internal or static state.

The snapshot is a full copy of every tracked region. Restores copy back what the kernel changed, or
everything when that is cheaper. The last pass is left in place, so the application continues with
the memory that pass produced.

Dispatches that run once instead
--------------------------------

Kernel replay declines a dispatch it cannot replay safely. The dispatch runs once, as it would
without replay, and ``rocprofv3`` warns. This happens when:

* A kernel argument points to memory outside the snapshot, for example fine-grained, managed, or
  host memory.
* The kernarg buffer cannot be verified and read.
* The snapshot does not fit in the memory available for it (see `Cost`_).
* The loaded executable's module-scope variables cannot be listed.
* The SDK does not know the kernel.

The argument check is best effort. It reads the pointers the kernel's metadata describes, by-value
arguments of at least 16 bytes, and printf, hostcall, and heap pointers. It can miss an indirect
pointer or a pointer inside a small aggregate, and writes through such a pointer accumulate across
passes. A scalar that looks like a pointer can also decline a dispatch that would have been safe.
Some runtime copy and fill kernels skip the check, and an overlapping copy among them may not repeat
exactly. The warnings are diagnostics; the output has no per-dispatch field that says whether a
dispatch was replayed, other than the passes it reports.

When to use kernel replay
=========================

Use it when:

* You need several counter groups on the **same** dispatches.
* Re-running the whole application per group is too slow, or the run is not deterministic, so
  :ref:`application replay <using-application-replay>` would not compare the same work.
* The kernels of interest write coarse-grained ``hipMalloc`` buffers, and optionally module-scope
  device variables.

Prefer application replay or counter-group rotation when:

* The tracked device footprint is larger than the memory free for a snapshot, or the copies would
  dominate a short kernel. See `Cost`_.
* The application uses HIP graphs, unified memory, or ``hipMallocAsync`` for the buffers kernels write.
* The application allocates device memory as it runs and has little to spare. The snapshot is kept
  in device memory between replays.
* You only need one counter group, or later dispatches can sample other groups.

.. _kernel-replay-rocprofv3-advanced:

Advanced
========

Pass count
----------

The pass count is not a user-supplied integer. ``rocprofv3`` derives it per dispatch from the number
of counter groups collectable on **that dispatch's GPU**. Pass ``i`` maps to group ``i``. A GPU with
fewer collectable groups than the global ``--pmc`` list is replayed only as many times as it has
groups, so the pass index and the group stay aligned.

Filters
-------

``--kernel-include-regex``, ``--kernel-exclude-regex``, and ``--kernel-iteration-range`` choose
which dispatches are replayed. A dispatch they select is replayed once per group. Every other
dispatch runs once, without counters, a snapshot, or a queue drain. For example,
``--kernel-include-regex '^Cijk_'`` replays each matching GEMM kernel and runs the ``memset``
kernels around it once.

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES GRBM_COUNT --pmc GRBM_GUI_ACTIVE \
             --kernel-include-regex saxpy --kernel-iteration-range 2-3 \
             --replay-mode kernel --kernel-replay-beta-enabled -- <application_path>

The filters are asked once per launch, before the first pass, so ``--kernel-iteration-range``
counts the launches the application made and not the passes. The command above replays the second
and third launch of each kernel whose name matches ``saxpy``. Filtering is the main way to keep a
replay run short: see `Cost`_ and :ref:`kernel-filtering`.

``--selected-regions``
----------------------

A dispatch launched while ``roctxProfilerPause`` has stopped counter collection gets one pass. It
runs once, with no snapshot, no queue drain, and no counters, and it does not count toward
``--kernel-iteration-range``. Replay resumes on the next dispatch after ``roctxProfilerResume``.
``rocprofv3`` decides this once, when the dispatch is launched. To keep a kernel that is unsafe to
replay out of replay everywhere, exclude it with the kernel filters (:ref:`kernel-filtering`) rather
than relying on a pause. Marker ranges themselves are described in
:ref:`using-rocprofiler-sdk-roctx`.

Other services
--------------

``--att``, PC sampling, and ``--spm`` are rejected together with ``--replay-mode kernel``. The
command line has no per-pass switch, so any other service would stay enabled for every pass and
report each kernel once per pass, all under the one dispatch id replay reuses. Collect those in a
separate run. A custom tool can stop thread trace or place SPM on selected passes
(:ref:`using-kernel-replay`); PC sampling ignores per-pass control.

There is no ``--kernel-replay-passes`` flag, and no flag that chooses where the snapshot is kept.
The CLI does not wire an early-exit callback, the localized start/stop context callbacks, or the
snapshot options. Those are SDK tool APIs.

Cost
----

For one replayed dispatch the tool pays:

* One drain of that GPU's queues, then one snapshot of its tracked device memory.
* One restore before every pass after the first.
* The kernel itself, once per group.

The snapshot is kept in device memory first, and in pinned host memory for what does not fit.
``rocprofv3`` uses the SDK's defaults: at most half of the device's memory and at most half of the
host's available memory, with 5% of the free device memory left to the application. The SDK keeps
that memory for later replays, so it is allocated once and grows only when a snapshot outgrows it.
A snapshot that does not fit is declined, and the dispatch runs once.

The copies run on the GPU. Restores are queued with the pass, and they copy back only the 16 KiB
tiles the kernel changed, or everything when that is cheaper. A build of the SDK without
copy kernels for the GPU falls back to a snapshot in pinned host memory and copies from the host,
which is slower.

A phase of ``K`` replayed dispatches pays the snapshot once per dispatch, and a snapshot is a full
copy of the footprint. A short kernel over a large pool can still spend more time in the copy than
in the kernel. The filters above choose which dispatches pay it.
``rocprofv3 --log-level info`` logs, for each replayed dispatch, how the restores are done, the
snapshot's bytes in device and pinned host memory, and how many tiles a pass changed. It does not
log times. :ref:`kernel-replay-performance` describes the cost model.

Clocks and caches
-----------------

The tool does not pin GPU clocks and does not flush L1 or L2 between passes. A later pass can hit
in a cache the previous pass filled, and a long replay can run at a higher clock than the first
pass. Pin a performance level when you compare passes. See :ref:`gpu-performance-level`.
:ref:`Application replay <using-application-replay>` starts a new process, so its caches start cold.

Isolation
---------

The replay window holds that GPU's replay lock and drains its queues before the snapshot. Other
kernels on that GPU wait. Other GPUs use other locks.

These cases run once, with a warning, and are not replayed:

* A HIP graph launch.
* A submission that is more than one packet or more than one dispatch.

These cases are outside what the snapshot covers:

* An ``hsa_amd_memory_async_copy`` or a HIP async copy on another thread can write device memory
  during the window. The copy is not fenced.
* A kernel that participates in an inter-process collective. There is no MPI coordination, and
  replaying one rank's kernel leaves the other ranks waiting. Stay on application replay for that
  kernel, or filter it out.
* A drain, or one of the SDK's copy kernels, that does not finish. The process aborts after about
  60 seconds rather than continuing on a partial window.
* A restore that fails. The process aborts, because part of the snapshot has already been written
  back.

See also
========

* :ref:`using-application-replay` — one process per counter group
* :ref:`using-kernel-replay` — the same service from a custom tool
* :ref:`kernel-replay-sdk-api` — payload and operations
* :ref:`kernel-replay-callback-api` — API contract
* :ref:`kernel-replay-memory-snapshot` — what ``snap()`` and ``restore()`` capture
* :ref:`kernel-replay-performance` — the cost model
* :ref:`kernel-counter-collection` — ``--pmc``, input files, and group rotation
* :ref:`gpu-performance-level` — pinning clocks
* :ref:`using-rocprofiler-sdk-roctx` — markers and ``roctxProfilerPause``
* `HIP memory management <https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management.html>`_
