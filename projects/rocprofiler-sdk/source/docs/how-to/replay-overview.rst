.. meta::
  :description: Replay in ROCprofiler-SDK: why a GPU needs several passes to collect its hardware counters, and how application replay and kernel replay differ
  :keywords: replay, hardware counters, counter groups, application replay, kernel replay, rocprofv3, multi-pass, pmc

.. _replay-overview:

===============
Replay overview
===============

A GPU can count only a limited number of hardware events during one execution of a kernel. A
*counter group* is a set of counters that the hardware can collect together in one pass. When you
ask for more counters than one group holds, the profiler has to run the work again, once for each
group. Replay is the name for that repetition, and ROCprofiler-SDK has two ways to do it.

.. figure:: /data/replay_modes_overview.png
   :alt: Timelines of one run with one counter group, application replay with three processes, and kernel replay with one process where kernel K runs three times
   :width: 100%

   Application replay (middle) runs the whole application once per counter group. Kernel replay
   (bottom) runs the application once and repeats only the kernel that you select.

The two modes
=============

**Application replay** is the default. ``rocprofv3`` starts the application once for each
``--pmc`` group, in a new process. Nothing is saved between the runs, so each run starts from
whatever the application does at startup. This works with any application, and it is released.
See :ref:`using-application-replay`.

**Kernel replay** stays inside one run of the application. Before a selected kernel launch, the
profiler saves the GPU's device memory. The kernel then runs once for each group, and before each
pass after the first the saved memory is restored, so that every pass starts from the same inputs.
It is a beta feature. It needs ``--replay-mode kernel`` and ``--kernel-replay-beta-enabled``. See
:ref:`kernel-replay-overview` for how it works.

The two modes answer different questions. Application replay repeats the whole program, so it
suits applications that behave the same way on every run. Kernel replay repeats one kernel
launch, so the groups describe the same work, but the snapshot costs memory and time.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * -
     - Application replay
     - Kernel replay (beta)
   * - What repeats
     - The whole application, once per ``--pmc`` group
     - Each selected kernel launch, once per group
   * - Processes
     - One per group
     - One
   * - State between passes
     - Not kept. Each process starts from the beginning.
     - Device memory is saved before the launch and restored before each later pass
   * - Application changes
     - None
     - None
   * - Needs the beta flag
     - No
     - Yes, ``--kernel-replay-beta-enabled``
   * - Released
     - Yes
     - Yes, as a beta in ROCprofiler-SDK 1.4.1 and later

Which mode to use
=================

Use application replay when the application is short, can run several times, and gives the same
work on each run. It is the safer choice when kernel replay is not available in your release.

Use kernel replay when the application is long, when startup or input is expensive, or when the
application does not repeat exactly from one run to the next. Select only the kernels you need,
because every replayed launch pays for a snapshot. See :ref:`using-kernel-replay-rocprofv3` for
the filters and the cost.

Replay and other services
=========================

Thread trace, SPM, and PC sampling collect while the kernel runs, so they interact with replay.
With kernel replay, a tool can turn thread trace and SPM on for selected passes. PC sampling covers
the whole GPU and cannot be limited to a pass. See :ref:`kernel-replay-per-pass-services`.

Where to go next
================

:ref:`using-application-replay`
   The default mode: one process per counter group, the output directories, and when to use it.

:ref:`kernel-replay-overview`
   What kernel replay is, why it needs a snapshot, and how the results of each pass are identified.

:ref:`kernel-replay-example-stream`
   A complete run of kernel replay on one application, with the source of the application and
   the tool.

:ref:`using-kernel-replay-rocprofv3`
   The ``rocprofv3`` command line for kernel replay: options, filters, output files, and cost.

:ref:`using-kernel-replay`
   Writing a tool that uses the kernel replay API.
