.. meta::
  :description: Using kernel replay with rocprofv3 to collect multiple counter groups in a single application run
  :keywords: rocprofv3, kernel replay, replay-mode, kernel-replay-beta-enabled, multi-pass counters, application replay, snapshot restore

.. _using-kernel-replay-rocprofv3:

======================================
Using kernel replay with rocprofv3
======================================

``rocprofv3 --replay-mode kernel --kernel-replay-beta-enabled`` collects several hardware-counter
groups in **one application run**. For each kernel dispatch, the profiler snapshots every tracked
coarse-grained allocation owned by that dispatch's agent -- not only the memory the kernel itself
can reach -- re-executes that dispatch once per ``--pmc`` group, and restores the snapshot between
passes so every group observes identical inputs. Host RAM use and copy time therefore scale with
the agent's whole tracked footprint rather than with the kernel's working set, as
`What is snapshotted`_ describes.

Without ``--replay-mode kernel``, multiple ``--pmc`` groups use *application replay*: the whole
application is re-run from start to finish once per group. Kernel replay is useful when those full
re-runs are expensive or non-deterministic.

This page is the command-line how-to. The SDK callback domain, ``replay_pass_count``, and localized
context control are documented in :ref:`using-kernel-replay`.

.. warning::

   Kernel replay is **experimental**. Use ``--replay-mode kernel`` together with
   ``--kernel-replay-beta-enabled`` to acknowledge that the behaviour may change in a future
   release. The SDK header lives under ``rocprofiler-sdk/experimental/``. Use it when you
   understand the limitations below.

How it compares
===============

Hardware has a limited number of counter registers per block. When the counters you want do not
fit in one hardware pass, ``rocprofv3`` has three ways to collect them:

.. list-table::
   :header-rows: 1
   :widths: 22 28 25 25

   * - Approach
     - Scope
     - Memory handling
     - Cost
   * - Application replay (default for multiple ``--pmc`` groups)
     - Whole application, re-run once per group
     - None; each run is a fresh process
     - ``O(N × application runtime)``
   * - **Kernel replay** (``--replay-mode kernel --kernel-replay-beta-enabled``)
     - One dispatch, re-executed in place
     - Device memory snapshot and restore between passes
     - ``O(N × kernel time + N × snap/restore)``
   * - Counter group rotation (``pmc_groups`` / ``pmc_group_interval``)
     - Amortized across successive dispatches
     - None; different dispatches sample different groups
     - ``O(1 × application runtime)``, but not the same dispatch

Kernel replay is **not** the same as :ref:`using-spm`. SPM streams counter samples over time from
hardware ring buffers; kernel replay re-executes a dispatch so each pass can collect a different
counter group against the same inputs.

Collecting counters with kernel replay
======================================

``--replay-mode kernel`` requires counter collection (``--pmc``, input-file ``pmc``, or
``pmc_groups``) and ``--kernel-replay-beta-enabled``. The number of replay passes is the number of
counter groups (one pass per group). There is no separate pass-count flag. ``rocprofv3`` uses
callback dispatch counting for counter records; ``replay_pass`` is emitted on that path.

``--kernel-replay-beta-enabled`` only acknowledges the beta; it does not select kernel replay.
Passing it without ``--replay-mode kernel`` or an input-file job with ``replay_mode: kernel`` is
rejected rather than ignored, so a command line that asks only for the acknowledgement cannot
quietly fall back to application replay.

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES GRBM_COUNT --pmc GRBM_GUI_ACTIVE --replay-mode kernel --kernel-replay-beta-enabled -- <application_path>

The preceding command collects both counter groups in a **single** run of ``<application_path>``.
Each targeted dispatch is replayed twice: pass 0 collects ``SQ_WAVES`` and ``GRBM_COUNT``; pass 1
collects ``GRBM_GUI_ACTIVE``. Device memory is restored between those passes.

A single ``--pmc`` group still works. In that case the tool asks the SDK for one pass, which does
not snapshot or restore — the dispatch takes the ordinary path.

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES GRBM_COUNT --replay-mode kernel --kernel-replay-beta-enabled -- <application_path>

Input files are unaffected by the flag. An input file's jobs each describe a run of their own --
their own output configuration, kernel filters and ranges -- so ``rocprofv3`` runs them exactly as
it would without ``--replay-mode kernel``, and replay applies within each job to the
counter groups that job asks for.

List counters first with ``rocprofv3 --list-avail`` or ``rocprofv3-avail list --pmc``. Each
individual ``--pmc`` group must still fit in one hardware pass; kernel replay does not split a
group that the hardware cannot collect together. Use ``rocprofv3-avail pmc-check`` to verify a
group before profiling.

Pass count
==========

The pass count is **not** a user-supplied integer. ``rocprofv3`` derives it per dispatch from the
number of counter groups collectable on **that dispatch's GPU agent**. Pass ``i`` maps to group
``i``. An agent with fewer collectable groups than the global ``--pmc`` list is replayed only as
many times as it has groups, so pass and group stay aligned.

There is no ``--kernel-replay-passes`` flag and no pass-count environment variable. The CLI does
not wire ``replay_continue`` or the localized start/stop context callbacks; those remain SDK
tool APIs (:ref:`using-kernel-replay`).

Output
======

All counter groups from one kernel-replay run are written together (there is no ``pass_n/``
directory per group, unlike application replay).

JSON
----

JSON counter records include a ``replay_pass`` field (0-based). All passes of one logical dispatch
share the same ``dispatch_id``; ``replay_pass`` is what distinguishes them. That identity is
enforced by the SDK: one dispatch id is reserved before the first pass and reused for every pass.

CSV
---

CSV ``counter_collection.csv`` uses the same columns as a non-replay run. There is **no**
``Replay_Pass`` column in this design. Passes of a replayed dispatch share ``Dispatch_Id``, and each
pass contributes the counters from its ``--pmc`` group, so a pass can be identified from
``Counter_Name`` only when the groups request distinct counters -- as in the example above. When a
counter is repeated across groups (a sanity counter such as ``SQ_WAVES`` in every group, which the
kernel-replay integration test does deliberately), the rows for one dispatch share both
``Dispatch_Id`` and ``Counter_Name``, and CSV alone cannot attribute them to a pass.

To attribute those rows, use ``--output-format json`` (or ``json`` together with ``csv``), where
``replay_pass`` is explicit.

Default ``rocpd``
-----------------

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

The mean counts only passes that contain that counter. A replay pass dedicated to another service,
such as ATT, has no PMC row and therefore does not change the counter's denominator. For a run
without kernel replay, all PMC rows are untagged, so ``counters_collection`` retains its existing
columns and continues to report the sum across hardware instances.

What is snapshotted
===================

Between passes, kernel replay restores tracked coarse-grained device VRAM and module-scope
``__device__`` / ``__constant__`` variables exposed as HSA variable symbols. Internal or static
state not exposed as symbols is not restored. Detected unsupported argument memory, failed
snapshot capture, or failed required memory checks cause the dispatch to run once without replay.
Capture is a full in-memory copy; cost is ``O(tracked_bytes × passes)``.

The guard is best effort: it checks metadata-described pointers, ``by_value`` arguments of at
least 16 bytes, and printf/hostcall/heap pointers. Other hidden arguments, smaller aggregates,
pointer fields off the eight-byte scan stride, and indirect pointers can be missed.
See :ref:`kernel-replay-memory-snapshot` and :ref:`using-kernel-replay`.

The last executed pass is **not** restored, so the application sees the memory the kernel actually
produced.

Limitations (CLI)
=================

* **Beta.** The flag, the SDK API, and the output schema may change.
* **Requires** ``--pmc``. The flag is an alternative to application replay for counter groups, not
  a general "replay my kernel N times" switch.
* **Each** ``--pmc`` **group must fit one hardware pass.**
* **Fixed pass count** equal to the number of collectable groups on that agent. No
  ``replay_continue`` and no per-pass local-context toggles from the CLI.
* **Counters only.** ``--att``, PC sampling, and ``--spm`` are rejected alongside
  ``--replay-mode kernel``. Because the CLI has no per-pass toggles, any other service
  would remain enabled for every pass and report each kernel once per pass, all under the single
  dispatch ID that replay reuses. The SDK itself is not restricted this way -- a custom tool can
  enable and disable services per pass through the local-context API (see
  :ref:`using-kernel-replay`) -- so this is a CLI limitation, not a hardware or SDK one.
* **HIP graph launches are not replayed.** A graph seen while replay is active warns once and
  runs un-replayed (not a hard error).
* **Only single-packet, single-dispatch submissions** are replayed.
* **Per process, no cross-process coordination.** Each MPI rank replays on its own, and the SDK
  never synchronizes ranks. Replaying a kernel that participates in an inter-process collective
  (RCCL, GPU-aware MPI) is unsafe, so keep those kernels out of replay with
  ``--kernel-exclude-regex`` or ``--kernel-include-regex``. See :ref:`kernel-replay-with-mpi`.
* **Async copies are not fenced** (SDK). An ``hsa_amd_memory_async_copy`` on another thread can
  mutate device memory during the replay window.
* **Stuck drains abort the process** (SDK, roughly 60 s).
* **Host RAM duplication** of the tracked device footprint. For large footprints, snapshot plus
  restore can cost more than re-running the application.

When to use kernel replay
=========================

Use it when:

* You need several counter groups on the **same** dispatches.
* Re-running the whole application per group is too slow, or the run is non-deterministic so
  application replay would not compare the same work.
* The kernels of interest write coarse-grained ``hipMalloc`` buffers (and optionally module-scope
  device variables), not unified/managed/async-pool memory.

Prefer application replay or counter-group rotation when:

* The tracked device footprint is huge (snapshot/restore bandwidth can dominate).
* The application uses HIP graphs, unified memory, or ``hipMallocAsync`` for the buffers kernels
  write.
* You only need one counter group, or you can rotate groups across successive dispatches.

See also
========

* :ref:`using-kernel-replay` — SDK callback how-to
* :ref:`kernel-replay-sdk-api` — payload and operations
* :ref:`kernel-replay-callback-api` — API contract

.. _kernel-replay-with-mpi:

Kernel replay with MPI
======================

``--replay-mode kernel`` works under ``mpirun``: place ``rocprofv3`` inside the launcher so every
rank gets its own tool instance, and give each rank its own output directory with ``%rank%``.

.. code-block:: bash

   mpirun -n 4 rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU --pmc SQ_WAVES GRBM_COUNT \
       --replay-mode kernel --kernel-replay-beta-enabled \
       --kernel-exclude-regex "^(nccl|rccl)" \
       -d out/rank.%rank% -o out -- <application_path>

A replay is a purely local operation: the rank snapshots its own device memory, runs one dispatch
once per counter group, and restores memory between the runs. The application sees one execution,
and the completion signal fires only after the last pass, so stream ordering across ranks is
unchanged. That is safe for any kernel whose effects stay inside the rank. It is not safe for a
kernel with effects outside the rank, because the peers do not re-execute their side:

* a collective communication kernel would run once per counter group on this rank while the peers
  run it once, which deadlocks or corrupts the exchange;
* device memory mapped into another process, such as an IPC handle or an xGMI peer buffer, would be
  rewound under the peer's feet by the restore.

Kernels that the kernel filters do not select are therefore never replayed. They run once, collect no
counters, and cost no snapshot. That covers a kernel excluded by ``--kernel-exclude-regex``, one
left out by ``--kernel-include-regex``, and a launch outside ``--kernel-iteration-range``. The
iteration range counts the launches of each kernel in the rank that makes them, so choose a range
that is the same on every rank when the ranks run the same program. To profile one rank only, add
``--profile-mpi-ranks``; the remaining ranks run the application unprofiled and still take part in
its collectives.

.. note::

   Releases before this change replayed every dispatch regardless of the kernel filters: an
   excluded kernel was snapshotted and re-run once per counter group and simply collected nothing.
   On those releases do not use kernel replay on a job whose collectives run as GPU kernels.
