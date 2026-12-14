.. meta::
  :description: A worked example of range replay and kernel replay on a STREAM-style HIP application
  :keywords: range replay, kernel replay, example, BabelStream, STREAM, rocprofv3, rocpd, replay pass, counter groups

.. _replay-example-stream:

=====================================================
Example: Replay the time-step loop of an application
=====================================================

This example collects three groups of hardware counters for the time-step loop of a small HIP
application, in one run of the application. The application marks the loop in its source, and
``rocprofv3`` runs the loop once per counter group with range replay. The last section collects
the same counters with kernel replay, which needs no change to the source.

For what kernel replay and range replay are, see :ref:`kernel-replay-overview`.

.. warning::

   Range replay is **experimental**. It is not in a ROCm release and not in the ``develop``
   branch yet. This page describes it as it is on the branch that the page is part of.

.. note::

   The application of this example has been compiled, but it has not been run on a GPU yet.
   This page shows no output for it. The output on this page is from two other runs, and each
   block says what it is from. `Machine setup`_ lists those runs.

Scenario: look for an obvious GPU bottleneck
============================================

You have an application that spends its time in a loop of short GPU kernels, and you want a first
answer to the question "is anything obviously wrong on the GPU?". The questions are simple ones:
how much work each kernel launch does, whether the GPU is busy while the kernel runs, and whether
one of the kernels does something that the others do not.

The answers need more hardware counters than you want to collect in one execution of a kernel, so
the counters are split into groups. This example uses three small groups, so that the run has
three passes:

.. list-table::
   :header-rows: 1
   :widths: 10 36 54

   * - Group
     - Counters
     - What the counter in the last column is
   * - 1
     - ``SQ_WAVES`` ``SQ_INSTS_VALU`` ``GRBM_COUNT``
     - ``GRBM_COUNT`` counts clock cycles.
   * - 2
     - ``SQ_WAVES`` ``SQ_INSTS_VALU`` ``GRBM_GUI_ACTIVE``
     - ``GRBM_GUI_ACTIVE`` counts the cycles in which the GPU is active.
   * - 3
     - ``SQ_WAVES`` ``SQ_INSTS_VALU`` ``SQ_INSTS_SMEM``
     - ``SQ_INSTS_SMEM`` counts scalar memory read instructions.

``SQ_WAVES`` (the waves that a launch starts) and ``SQ_INSTS_VALU`` (the vector instructions that
it issues) are in every group on purpose. A counter that is collected on every pass shows whether
the passes did the same work. See `Validation methodology`_.

The application is written in the style of the BabelStream benchmark: five kernels (copy, mul,
add, triad, and dot) over three arrays, repeated for a number of time steps. Its kernels are
simple enough that their counters are easy to reason about, which makes it a good first check of
a profiling setup before you profile your own application the same way.

The example code
================

The source is ``tests/bin/range-replay-stream/range_replay_stream.cpp`` in the ROCprofiler-SDK
source tree. It is built with the SDK's tests as ``range-replay-stream``. The complete file is at
the end of this page.

One time step launches the five kernels, copies the parts of the dot product to the host, and
adds them up on the host:

.. literalinclude:: ../../../tests/bin/range-replay-stream/range_replay_stream.cpp
   :language: cpp
   :start-at: // One time step
   :end-before: bool

The time-step loop is the range. The application does three things to mark it:

.. literalinclude:: ../../../tests/bin/range-replay-stream/range_replay_stream.cpp
   :language: cpp
   :start-at: // All GPU work has to be complete before the range opens.
   :end-at: if(range_open) replay.end();
   :dedent: 4

#. It registers the host state that the loop reads and writes, ``g_host``, with
   ``rocprofiler_range_replay_host_track_memory``. The profiler restores registered host memory
   before every pass after the first.
#. It opens the range with ``sigsetjmp`` on the buffer that
   ``rocprofiler_range_replay_host_jmpbuf`` returns, followed by
   ``rocprofiler_range_replay_begin``. The ``sigsetjmp`` is the point that execution returns to
   for every pass after the first.
#. It closes the range with ``rocprofiler_range_replay_end``, after waiting for the GPU with
   ``hipDeviceSynchronize``.

The header ``rocprofiler-sdk/experimental/range_replay.h`` has a macro for the second step,
``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN``. This application writes the step out because it does not
link ROCprofiler-SDK. It looks the functions up when it runs:

.. literalinclude:: ../../../tests/bin/range-replay-stream/range_replay_stream.cpp
   :language: cpp
   :start-at: // The range replay functions.
   :end-before: // One time step

The functions are found when ``rocprofv3`` runs the application, because ``rocprofv3`` loads the
SDK into the process. Without a profiler they are not found, the range is not opened, and the
loop runs once. The same happens when the profiler does not use range replay: ``begin`` then
returns an error, and the application carries on.

Two details of the code matter for the result:

* Before the range, the application runs one time step as a warm-up and then sets the arrays to
  their start values. The warm-up makes HIP load the kernels before the range opens.
* After the range, the application computes on the host what one run of the loop produces, and
  compares its arrays and ``g_host`` with it. It prints a line that starts with
  ``[stream] PASS`` when they match, and fails otherwise. A replay that did not restore the
  memory between passes fails this check.

Machine setup
=============

To run the example you need:

* An AMD GPU that ROCprofiler-SDK can collect hardware counters on, and its ROCm installation.
* ROCprofiler-SDK built from the branch that this page is part of, with its tests
  (``-DROCPROFILER_BUILD_TESTS=ON``). The build gives ``rocprofv3`` and ``range-replay-stream``.
* No other work on the GPU during the run. The counters that the passes are compared on count
  what the GPU does.

The example application was compiled with ``hipcc`` from ROCm 7.2.4 for ``gfx942``. It has not
been run.

The output that this page shows is from the following two runs. Nothing else on this page is
measured.

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * -
     - Range replay record (`Raw data`_)
     - Kernel replay terminal output (`The same counters without changing the source`_)
   * - Application
     - BabelStream 4.0, Fortran, OpenMP target offload, with its timed loop marked as a range
     - ``kernel-replay``, the test program in ``tests/bin/kernel-replay``
   * - Profiler
     - A test tool built on the SDK's range replay API. It is not ``rocprofv3``.
     - ``rocprofv3 --replay-mode kernel``
   * - GPU
     - AMD Instinct MI300 series (``gfx942``)
     - AMD Instinct MI325X (``gfx942``)
   * - Software
     - ``amdflang`` from ROCm 7.14.0 with ``-fopenmp --offload-arch=gfx942``. A development build
       of ROCprofiler-SDK with range replay.
     - Ubuntu 22.04. ROCprofiler-SDK built from the ``develop`` branch.
   * - Environment
     - ``HSA_XNACK=0`` and ``LIBOMPTARGET_MEMORY_MANAGER_THRESHOLD=0``
     - Default
   * - Date
     - November 2026
     - 14 December 2026

How the example executes
========================

.. figure:: /data/replay_example_stream.png
   :alt: The application marks its time-step loop as a range. The profiler takes a snapshot, runs the loop once per counter group, restores the snapshot and jumps back between passes, and writes the pass number into the results.
   :width: 100%

   What happens to the application's source when ``rocprofv3`` runs it with three counter groups.

With three ``--pmc`` groups, the code between ``begin`` and ``end`` runs three times:

#. At ``begin``, the profiler saves the device memory and the registered host memory. This is the
   snapshot.
#. Pass 0 is the application's own run of the loop. Its kernel launches collect the first group.
#. At ``end``, the profiler restores the snapshot and execution jumps back to the ``sigsetjmp``.
   ``begin`` is not called again.
#. Pass 1 runs the loop again and collects the second group. Pass 2 does the same for the third
   group.
#. At the ``end`` of the last pass, the call returns and the application continues with the
   results of that pass. They are the results of one run of the loop, because every pass started
   from the snapshot.

Code before ``begin`` and after ``end`` runs once. Kernel launches outside the range collect the
first group.

Output
======

Build the SDK with its tests, then run the application under ``rocprofv3``:

.. code-block:: bash

   rocprofv3 --replay-mode range-host --kernel-replay-beta-enabled \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
       --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SMEM \
       --output-format csv json rocpd -d stream-out -o out \
       -- ./range-replay-stream 1048576 2

The arguments of the application are the array size and the number of time steps. The command
writes these files:

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - File
     - Contents
   * - ``stream-out/out_results.db``
     - The rocpd database
   * - ``stream-out/out_results.json``
     - All records, with ``replay_pass`` in each counter record
   * - ``stream-out/out_counter_collection.csv``
     - One row per kernel launch, pass, and counter. It has no column for the pass.
   * - ``stream-out/out_agent_info.csv``
     - The GPUs of the machine

The application prints one line when each pass ends, then the number of times the loop ran, and
then the ``[stream] PASS`` line. With two time steps it launches six kernels before the range
and ten kernels in each pass.

rocpd output
------------

The rocpd database is an SQLite file. The ``pmc_events`` view has the pass in its
``replay_pass`` column. This query prints one row per kernel launch, pass, and counter:

.. code-block:: bash

   sqlite3 -header stream-out/out_results.db \
       "SELECT dispatch_id, name, replay_pass, counter_name, SUM(counter_value) AS value
        FROM pmc_events
        GROUP BY dispatch_id, name, replay_pass, counter_name
        ORDER BY dispatch_id, replay_pass, counter_name"

The ``counters_collection`` view has one row per kernel launch and counter:

.. code-block:: bash

   sqlite3 -header stream-out/out_results.db \
       "SELECT dispatch_id, kernel_name, counter_name, value
        FROM counters_collection
        ORDER BY dispatch_id, counter_name"

``tests/rocprofv3/kernel-replay/print_replay_passes.py`` runs both queries, and prints the
counter records of the JSON file as well:

.. code-block:: bash

   python3 tests/rocprofv3/kernel-replay/print_replay_passes.py \
       --rocpd stream-out/out_results.db --json stream-out/out_results.json

.. admonition:: Output not recorded yet

   The rows that these commands print are **not shown**, because this example has not been run
   on a GPU yet, and this page shows only output from real runs. The rows are to be added from
   the first real run.

What to look for in the rows, from how ``rocprofv3`` writes them:

* The rows of the launches before the range, and of pass 0, have ``replay_pass`` 0 and the
  counters of the first group.
* The rows of pass 1 have ``replay_pass`` 1 and the counters of the second group, and the rows of
  pass 2 have ``replay_pass`` 2 and the counters of the third group.
* The launches of pass 1 and pass 2 have their own dispatch IDs, because the application's code
  launched those kernels again. This is different from kernel replay, where all passes of a launch
  have one dispatch ID.
* In ``counters_collection``, each launch of a range has one pass, so the ``value`` of a row is
  what that pass collected.

Raw data
--------

The JSON file holds the same records as the database. The script prints one line per counter
record: the dispatch ID, the kernel, the pass, and the counters of the record. As for the rocpd
rows, no output of this example is shown.

The following record **is from a real run, but not of this example**. It is from BabelStream 4.0
itself, in its Fortran version with OpenMP target offload. Its timed loop, 20 iterations of the
copy, mul, add, triad, and dot kernels, was marked as range 1 through the same functions of the
SDK that this example calls. The profiler was a test tool built on the SDK's range replay API,
not ``rocprofv3``. It asked for four passes, collected ``SQ_WAVES`` on every pass, and wrote one
JSON record when the range closed:

.. code-block:: text

   {"range_id": 1, "mode": "host", "passes_requested": 4, "status": "REPLAYED",
    "dispatch_count": 100, "divergence_count": 0, ...
    "counters": [
     {"pass": 0, "counter": "SQ_WAVES", "records": 100, "dispatches": 100, "sum": 486400},
     {"pass": 1, "counter": "SQ_WAVES", "records": 100, "dispatches": 100, "sum": 486400},
     {"pass": 2, "counter": "SQ_WAVES", "records": 100, "dispatches": 100, "sum": 486400},
     {"pass": 3, "counter": "SQ_WAVES", "records": 100, "dispatches": 100, "sum": 486400}]}

The preceding record is shown as the result file of that test stores it. Line breaks were added,
and ``...`` stands for two timing fields that are left out. Nothing else is changed. The record
says:

* ``status`` is ``REPLAYED``: the loop ran once per pass.
* Each pass recorded 100 kernel launches (20 iterations of five kernels) and one counter record
  for each of them.
* The sum of ``SQ_WAVES`` over the launches of a pass is the same on all four passes.
* ``divergence_count`` is 0. That run did not turn on the memory check that fills this field, so
  the field says nothing about it. See `Validation methodology`_.

The result file of the test also records that BabelStream's own check of its solution passed in
that run.

The fields are those of the test tool. ``rocprofv3`` does not write this record. It writes the
counter records with ``replay_pass``, as described under `rocpd output`_.

Validation methodology
======================

Counters from a replay are useful only if every pass did the same work as the application's own
run. Check that in this order:

#. **The application checks its own answer.** A replay must not change the results. This
   example compares its arrays and its host state with what one run of the loop produces, and
   it counts the runs of the loop in a variable that the profiler does not restore. A correct
   run reports that the loop ran three times and that the results are those of one run.
#. **The passes exist.** The pass numbers in the output are 0 to ``N - 1`` for ``N`` groups. If
   only pass 0 is there, the range was not replayed. See
   :ref:`using-range-replay-rocprofv3` for the reasons.
#. **A counter that is in every group agrees between the passes.** ``SQ_WAVES`` and
   ``SQ_INSTS_VALU`` are in all three groups. Compare them for the same kernel launch of each
   pass: the first launch of ``stream_copy`` in pass 0 with the first launch of ``stream_copy`` in
   pass 1, and so on.
#. **The memory at the end of the passes agrees.** Set ``ROCPROF_RANGE_REPLAY_VERIFY=1``. The
   SDK then hashes the device memory and the registered host memory after pass 0 and after the
   last pass. A custom tool reads the number of regions that differ in ``divergence_count``.
   The check compares bytes, so it suits kernels whose results do not depend on the order of
   execution.

The SDK's own tests use the same methods. For kernel replay with ``rocprofv3``,
``tests/rocprofv3/kernel-replay/validate.py`` checks that:

* Every replayed kernel launch has one record per pass, with the pass numbers 0 to ``N - 1``, and
  one dispatch ID for all of its passes.
* The counters that count instructions, such as ``SQ_INSTS_VALU``, are equal on every pass of a
  launch. ``SQ_WAVES`` may differ by up to 8 between passes. Other counters may differ by up to
  10 percent.
* Each pass collected the counter that only its group has.
* In rocpd, the rows have ``replay_pass``, and ``counters_collection`` reports the mean over the
  passes.

For range replay, the test in ``tests/range-replay-host`` has an application that checks that
every pass ends in the same device and host state, and a tool that checks the status of the
range, the order of the passes, ``divergence_count``, and the number of counter records.

Tips and best practices
=======================

* **Mark a phase that repeats exactly.** The code in the range runs once per pass. Reading a
  file, sending a message, or drawing a random number inside the range happens once per pass, and
  the profiler does not undo it.
* **Register all host state that the phase changes.** Host memory that is not registered keeps
  the value that the previous pass left. In this example an unregistered ``g_host.steps`` would
  end at three times the number of time steps.
* **Keep objects with destructors out of the range.** Execution jumps back without running
  destructors. Create such objects before the range or in a function that the phase calls. A
  local variable of the function that opens the range has to be ``volatile`` if the phase changes
  it. :ref:`range-replay-host-contract` has the full list of rules.
* **Wait for the GPU before** ``begin`` **and before** ``end``. ``hipDeviceSynchronize`` on each
  device that the phase uses is the usual call.
* **Warm up.** Launch each kernel of the phase once before the range, so that HIP has loaded
  them when the snapshot is taken.
* **Balance allocations.** A phase that allocates device memory and does not free it, or frees a
  buffer from before the phase, is not replayed. Runtimes that keep freed memory in a pool cause
  the same. BabelStream with OpenMP target offload was replayed only with
  ``LIBOMPTARGET_MEMORY_MANAGER_THRESHOLD=0``, which turns the pool of the OpenMP runtime off. With
  the pool on, the same tool reported the status ``ALLOCATION_CHANGED_IN_RANGE`` and the loop
  ran once.
* **Keep the phase small.** The snapshot covers the device memory of every GPU, and the profiler
  restores it once for every pass after the first. Mark the loop that you study, and not the
  whole program.
* **Repeat one or two counters in every group.** They cost little, and they are the evidence
  that the passes match.
* **Use the pass number to do once-only work once.**
  ``rocprofiler_range_replay_get_host_pass`` returns 0 during the application's own run and 1,
  2, and so on during the later passes.
* **Pin the performance level when you compare groups.** The profiler does not fix the clocks.
  See :ref:`gpu-performance-level`.

The same counters without changing the source
=============================================

Range replay needs the two markers in the source. When you cannot or do not want to change the
source, ``rocprofv3`` has two other ways to collect the three groups.

Kernel replay
-------------

``--replay-mode kernel`` repeats each kernel launch instead of the loop:

.. code-block:: bash

   rocprofv3 --replay-mode kernel --kernel-replay-beta-enabled \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
       --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SMEM \
       --output-format csv json rocpd -d stream-out -o out \
       -- ./range-replay-stream 1048576 2

The same executable works: with this option ``rocprofv3`` does not use range replay, so the
application's range is not opened and the loop runs once. Every kernel launch runs three times
in place, with the device memory restored between the passes. The differences from range replay
are:

* All three passes of a launch have the same dispatch ID. The queries under `rocpd output`_ work
  unchanged, and ``counters_collection`` reports the mean of a repeated counter over the passes.
* The copies and the host code between the kernels run once.
* There is one snapshot per kernel launch instead of one per run of the loop. For a loop of many
  short kernels over large arrays, that is the larger cost.

The following output is from a real kernel replay run with ``rocprofv3``, **but of a different
program**: ``kernel-replay``, the test program of the SDK, with five counter groups. The command
was:

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
       --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU \
       --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SMEM \
       --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_LDS \
       --replay-mode kernel --kernel-replay-beta-enabled \
       --output-format csv json rocpd -d kernel-replay -o out \
       -- kernel-replay 1048576 1

The program printed the following lines. The log lines of ``rocprofv3`` that came before them
are not shown:

.. code-block:: text

   vecAdd: n=1048576 iters=1 OK
   saxpy: n=1048576 iters=1 OK
   vecScale: n=1048576 iters=1 OK
   [rstest] launch=1/3 y[0]=102.000 expected=102.000 buffer_applications=1.000 device_counter=1 nonuniform=0
   [rstest] launch=2/3 y[0]=104.000 expected=104.000 buffer_applications=2.000 device_counter=2 nonuniform=0
   [rstest] launch=3/3 y[0]=106.000 expected=106.000 buffer_applications=3.000 device_counter=3 nonuniform=0
   [rstest] PASS: buffer and __device__ global each grew exactly once per launch over 3 launches (restore reverted inputs between passes)
   kernel-replay: all kernels completed

In the preceding output, every kernel ran five times, and the program's results are those of
one execution of each launch. The run wrote ``out_counter_collection.csv``,
``out_agent_info.csv``, ``out_results.json``, and ``out_results.db`` into the ``kernel-replay``
directory. The SDK's test then checked those files as described under
`Validation methodology`_.

For the options, the kernel filters, and the cost, see :ref:`using-kernel-replay-rocprofv3`.

Application replay
------------------

Without ``--replay-mode``, ``rocprofv3`` runs the whole application once per group. This needs
no beta option and works for any application, and each group then describes a different run.
See :ref:`using-application-replay`.

Complete source of the example
==============================

.. literalinclude:: ../../../tests/bin/range-replay-stream/range_replay_stream.cpp
   :language: cpp
   :start-at: // A HIP application in the style of the BabelStream benchmark
