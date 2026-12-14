.. meta::
  :description: What kernel replay and range replay are, what they are for, how they work, and where each part is documented
  :keywords: kernel replay, range replay, replay pass, snapshot, restore, counter groups, rocprofv3, ROCprofiler-SDK, rocpd

.. _kernel-replay-overview:

==============================
Kernel replay and range replay
==============================

Kernel replay is a service of ROCprofiler-SDK that runs a kernel launch ``N`` times inside one run
of the application. Each run of the kernel is a *pass*. Each pass collects one set of profiling
data that is chosen before the pass starts, for example one group of hardware counters.

Range replay does the same for a larger unit: a phase of the application that you mark in its
source, such as the time-step loop of a solver. See `Range replay: the same for a phase`_.

This page explains what the two services are, what they are for, and how they work. It ends with a
list of the pages that hold the details. For a complete run on one application, see
:ref:`replay-example-stream`.

.. warning::

   Both services are **experimental**. The command-line options, the headers under
   ``rocprofiler-sdk/experimental/``, and the output can change. See `Availability`_ for what is in
   a release.

Purpose
=======

A GPU has a limited number of counter registers, so it can count only a limited number of hardware
events during one execution of a kernel. A profile that needs more counters than fit has to
choose one set of counters at a time and run the work once per set.

Without replay, the work that runs again is the whole application: ``rocprofv3`` starts the
application once per ``--pmc`` group (:ref:`using-application-replay`). The groups then describe
different runs. The application pays its startup and its input once per group, and an
application that does not repeat exactly from one run to the next gives groups that do not
describe the same work.

Kernel replay collects every set in a single run of the application. All sets describe the same
kernel launch, started from the same memory contents, so they can be read together as one
profile of that launch.

How it works
============

Kernel replay is built on a snapshot and a restore:

#. When the application launches a kernel that the tool selected, the SDK waits for the work
   already queued on that GPU, then saves a copy of the GPU's device memory. This copy is the
   *snapshot*.
#. The kernel runs ``N`` times. The tool decides ``N`` and what each pass collects. With
   ``rocprofv3``, ``N`` is the number of ``--pmc`` groups: the first pass collects the first
   group, the second pass collects the second group, and so on.
#. Before every pass after the first, the SDK restores the snapshot, so that every pass starts
   from the same inputs.
#. After the last pass the application continues. It sees one completion of the kernel, and the
   results of one execution of it.

.. figure:: /data/kernel_replay_one_launch.png
   :alt: One kernel launch under kernel replay: save device memory, pass 0, restore, pass 1, restore, pass 2, then the application continues
   :width: 100%

   One kernel launch with three passes. Passes are numbered from 0.

The following output is from ``kernel-replay-basic``, one of the samples under
``samples/kernel_replay/``. Its tool asks for four passes of one kernel, ``bump``, that adds one to
a value in device memory. The first four lines are printed by the tool, one per pass. The last
line is printed by the application:

.. code-block:: text

   [basic] pass 0 / 4 dispatch_id=3
   [basic] pass 1 / 4 dispatch_id=3
   [basic] pass 2 / 4 dispatch_id=3
   [basic] pass 3 / 4 dispatch_id=3
   [basic] replayed=1 config_exits=1 passes_seen=4 expected_replays=1 expected_passes=4 pass_options_seen=0 bad_options=0
   [app] replayed_bump=1 opted_nudge=1

In the preceding output, the kernel ran four times and the value it increments is ``1``, because
the snapshot was restored before each pass after the first. The output is from a run of the sample
on an AMD Instinct MI325X on 14 December 2026, with ROCprofiler-SDK built from the ``develop``
branch. One log line that the SDK printed before these lines is not shown.

How the results of a pass are identified
----------------------------------------

Every pass of a kernel launch reports under the same dispatch ID, which is the ID of that launch.
The pass number tells the passes apart. A result is identified by the pair
(``dispatch_id``, ``replay_pass``), and not by the dispatch ID alone as in a run without replay.

There is no separate table for each pass. The pass number is a field of the records that the run
already writes:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Where
     - How the pass appears
   * - A custom tool
     - ``current_pass`` in the payload of the ``ROCPROFILER_KERNEL_REPLAY_PASS`` callback, with
       the dispatch ID in ``dispatch_info``. The pass number starts at 0.
   * - ``rocprofv3`` JSON
     - ``replay_pass`` in each ``counter_collection`` record, next to the record's
       ``dispatch_info``. The pass number starts at 0.
   * - ``rocprofv3`` rocpd
     - The ``replay_pass`` column of the ``pmc_events`` view. The ``counters_collection`` view has
       one row per dispatch and counter: the mean of the counter over the passes that collected
       it.
   * - ``rocprofv3`` CSV
     - ``counter_collection.csv`` has no column for the pass. When every group names different
       counters, the counter name identifies the pass.

``kernel_id`` is not the key. It identifies the kernel's code, and every launch of that kernel has
the same ``kernel_id``. Two launches of one kernel have two dispatch IDs, and each of them has its
own passes.

Range replay: the same for a phase
==================================

Kernel replay repeats one kernel launch. Range replay repeats a marked phase of the application:
its kernel launches, its copies, and the host code between them. The SDK takes one snapshot when
the phase starts, the application's own code runs the phase once per pass, and the SDK restores
the snapshot between passes.

Range replay differs from kernel replay in three ways:

* **The application's source changes.** Two calls mark the phase, and the code between them
  follows a few rules, because execution jumps back to the start of the phase for every pass after
  the first.
* **Every pass has its own launches.** The application's code launches each kernel again, so the
  passes of a phase do not share dispatch IDs. The pass number still tells them apart.
* **Pass 0 is the application's own run of the phase.**

To use range replay, see :ref:`using-range-replay-rocprofv3` for ``rocprofv3`` and
:ref:`using-range-replay` for your own tool. :ref:`replay-example-stream` marks the time-step loop
of an application and runs it.

Availability
============

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Part
     - Where it is
   * - Kernel replay service for tools (``rocprofiler-sdk/experimental/kernel_replay.h``) and
       ``rocprofv3 --replay-mode kernel``
     - Released as a beta. ROCprofiler-SDK 1.4.1 is the first version that has them.
   * - ``replay_pass`` in the JSON counter records
     - Released with kernel replay.
   * - ``replay_pass`` in rocpd (the ``pmc_events`` column, and the mean over passes in
       ``counters_collection``)
     - Not in a release yet. It is in the ``develop`` branch, from rocpd schema 3.0.6. In the
       releases before it, ``counters_collection`` adds the passes of a dispatch together.
   * - Range replay: ``rocprofiler-sdk/experimental/range_replay.h``,
       ``rocprofv3 --replay-mode range-host``, and ``--replay-mode range``
     - Not in a release, and not in the ``develop`` branch yet. The changes are in review. These
       pages describe range replay as it is on the branch that they are part of.

For more details
================

Kernel replay with rocprofv3
   :ref:`using-kernel-replay-rocprofv3` covers the command line: ``--replay-mode kernel``, the
   counter groups, the kernel filters, the output files, the cost, and MPI.
   :ref:`using-application-replay` covers the default way to collect several groups, which runs
   the application once per group.

Using the public API to build a tool
   :ref:`using-kernel-replay` shows how a tool subscribes to kernel replay, chooses the pass
   count for each kernel launch, and stops a replay early. :ref:`kernel-replay-sdk-api` is the
   reference for the payload and the operations. The samples under ``samples/kernel_replay/`` are
   complete tools.

Profiling with other services
   A pass is a place to collect something, and counters are one choice.
   :ref:`kernel-replay-per-pass-services` shows how a tool turns a service on for some passes and
   off for others, and which services follow that control: dispatch counters and SPM do, thread
   trace and kernel tracing can be turned off for a pass, and PC sampling cannot be controlled per
   pass. :ref:`kernel-replay-rocprofv3-services` lists what ``rocprofv3`` accepts together with
   ``--replay-mode kernel``.

Implementation details
   :ref:`kernel-replay-conceptual` describes the mechanism. :ref:`kernel-replay-memory-snapshot`
   lists the memory that the snapshot covers, :ref:`kernel-replay-concurrency` describes what
   happens to other work on the GPU during a replay, and :ref:`kernel-replay-performance` gives
   the cost model. :ref:`kernel-replay-limitations` lists the kernel launches that are not
   replayed.

ROCm Compute Profiler (rocprofiler-compute)
   ``rocprofiler-compute`` does not use kernel replay in this version. It collects its counter
   groups by running the application once per group, or in one run with its
   ``--iteration-multiplexing`` option, which spreads the groups over repeated launches of each
   kernel. :ref:`kernel-replay-downstream-tools` describes what would have to change for it to
   use kernel replay.

For range replay, the matching pages are :ref:`using-range-replay-rocprofv3`,
:ref:`using-range-replay`, :ref:`range-replay-sdk-api`, and :ref:`range-replay-conceptual`.
