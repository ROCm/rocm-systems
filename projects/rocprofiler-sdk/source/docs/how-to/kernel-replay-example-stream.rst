.. meta::
  :description: A worked example of kernel replay on a stream benchmark written in HIP, with a tool that uses the kernel replay API and with rocprofv3
  :keywords: kernel replay, example, BabelStream, STREAM, HIP, replay pass, counter groups, rocprofv3, rocpd

.. _kernel-replay-example-stream:

==============================================================
Example: Check a stream benchmark for bottlenecks in one run
==============================================================

This example collects three groups of hardware counters for every kernel launch of a small HIP
application, in one run of the application. A tool that uses the kernel replay API of
ROCprofiler-SDK runs each kernel launch three times and collects one group on each pass. The
application itself is not changed. The last section collects the same counters with ``rocprofv3``
instead of the tool.

For what kernel replay is and how it works, see :ref:`kernel-replay-overview`.

.. warning::

   Kernel replay is **experimental**. The header is under ``rocprofiler-sdk/experimental/``, and
   the behavior and the output can change.

.. note::

   The output in `Output`_ was recorded on 14 December 2026 on an AMD Instinct MI325X
   (``gfx942``). Each block says what was left out. The full test output is in
   `CDash build 4812049 <https://my.cdash.org/build/4812049>`_. One other block, under
   `The same counters with rocprofv3`_, is from a different program, and the text says so.

Scenario: look for an obvious GPU bottleneck
============================================

You have an application that spends its time in a loop of short GPU kernels, and you want a first
answer to the question "is anything obviously wrong on the GPU?". The questions are simple ones:
how much work each kernel launch does, whether the GPU is busy while the kernel runs, and whether
one of the kernels does something that the others do not.

The answers need more hardware counters than you want to collect in one execution of a kernel, so
the counters are split into groups. This example uses three small groups, so that every kernel
launch has three passes:

.. list-table::
   :header-rows: 1
   :widths: 10 10 36 44

   * - Group
     - Pass
     - Counters
     - What the last counter of the group is
   * - 1
     - 0
     - ``SQ_WAVES`` ``SQ_INSTS_VALU`` ``GRBM_COUNT``
     - ``GRBM_COUNT`` counts clock cycles.
   * - 2
     - 1
     - ``SQ_WAVES`` ``SQ_INSTS_VALU`` ``GRBM_GUI_ACTIVE``
     - ``GRBM_GUI_ACTIVE`` counts the cycles in which the GPU is active.
   * - 3
     - 2
     - ``SQ_WAVES`` ``SQ_INSTS_VALU`` ``SQ_INSTS_SMEM``
     - ``SQ_INSTS_SMEM`` counts scalar memory read instructions.

``SQ_WAVES`` (the waves that a launch starts) and ``SQ_INSTS_VALU`` (the vector instructions that
it issues) are in every group on purpose. A counter that is collected on every pass shows whether
the passes did the same work. See `Validation methodology`_.

The application is written in the style of the BabelStream benchmark: kernels that copy, scale,
add, and combine three arrays, and a dot product, repeated for a number of time steps. Its
kernels are simple enough that their counters are easy to reason about, which makes it a good
first check of a profiling setup before you profile your own application the same way.

The example code
================

The example has two source files in ``samples/kernel_replay`` of the ROCprofiler-SDK source
tree. Both complete files are at the end of this page.

.. list-table::
   :header-rows: 1
   :widths: 24 30 46

   * - File
     - Built as
     - What it is
   * - ``stream.cpp``
     - ``kernel-replay-stream``
     - The application. It contains no profiler code.
   * - ``stream_client.cpp``
     - ``libkernel-replay-stream-client.so``
     - The tool. It uses the kernel replay API and the counter collection API of
       ROCprofiler-SDK.

The tool is a shared library that is loaded into the application with ``LD_PRELOAD``. The
application is not linked with ROCprofiler-SDK. This is how every ROCprofiler-SDK tool reaches an
application, and it is the reason why kernel replay needs no change to the application's source.

The application
---------------

One time step launches six kernels and copies the parts of the dot product to the host, which
adds them up:

.. literalinclude:: ../../../samples/kernel_replay/stream.cpp
   :language: cpp
   :start-at: // The time-step loop
   :end-before: // What one run of every kernel produces
   :dedent: 4

``stream_nstream`` reads the array that it writes:

.. literalinclude:: ../../../samples/kernel_replay/stream.cpp
   :language: cpp
   :start-at: // a = a + b + scalar * c.
   :end-before: // partial[thread]

Running this kernel three times without restoring ``a`` in between would add to ``a`` three
times. After the loop, the application computes on the host what one run of every kernel
produces, and compares its arrays and the dot product with that. It prints a line that starts
with ``[stream] PASS`` when they match, and fails otherwise. A replay that did not restore the
memory between passes fails this check.

The tool
--------

The tool does three things with the kernel replay API.

**It asks for three passes of the application's kernels.** ROCprofiler-SDK calls the tool once
for each kernel launch, with the ``ROCPROFILER_KERNEL_REPLAY_CONFIG`` operation. The tool sets
``replay_pass_count`` to a function that returns the number of passes. It does that only for the
kernels of the application, which it knows by name. Every other kernel launch runs once. Before
each pass, the SDK calls the tool again with the ``ROCPROFILER_KERNEL_REPLAY_PASS`` operation,
and the tool notes the pass number, ``current_pass``:

.. literalinclude:: ../../../samples/kernel_replay/stream_client.cpp
   :language: cpp
   :start-at: // The number of passes for a launch of the application's kernels.
   :end-before: // Called for each pass of a kernel launch, before the kernel runs

**It chooses the counters of each pass.** The counter collection service calls the tool before
the kernel runs, once per pass. The tool answers with the counter group of the pass. It also
stores the pass number in the user data of the launch, because the callback that receives the
counters can run on another thread:

.. literalinclude:: ../../../samples/kernel_replay/stream_client.cpp
   :language: cpp
   :start-at: // Called for each pass of a kernel launch, before the kernel runs
   :end-before: // Called when a pass of a kernel launch has completed

**It records the counters of each pass.** The record callback receives the counters of one pass
together with the dispatch ID of the launch and the user data. The dispatch ID and the pass
number identify the result:

.. literalinclude:: ../../../samples/kernel_replay/stream_client.cpp
   :language: cpp
   :start-at: // Called when a pass of a kernel launch has completed
   :end-before: // The tool has two contexts

The tool registers these callbacks when it is loaded:

.. literalinclude:: ../../../samples/kernel_replay/stream_client.cpp
   :language: cpp
   :start-at: // The tool has two contexts
   :end-before: // Print the results

When the application ends, the tool prints one line for each kernel launch and pass. For the
API, see :ref:`using-kernel-replay` and :ref:`kernel-replay-sdk-api`.

Machine setup
=============

To run the example you need:

* An AMD GPU that ROCprofiler-SDK can collect hardware counters on, and its ROCm installation
  with HIP.
* ROCprofiler-SDK built from source with its samples. The example is not in a ROCm release.
* Enough free memory for the snapshot. Kernel replay saves the tracked device memory of the GPU
  for each replayed launch. With the default array size the application allocates three arrays
  of 8 MiB each and one small array.
* No other work on the GPU during the run. The counters that the passes are compared on count
  what the GPU does.

Build the SDK with the samples:

.. code-block:: bash

   cmake -B build -DROCPROFILER_BUILD_SAMPLES=ON -DCMAKE_PREFIX_PATH=/opt/rocm \
       projects/rocprofiler-sdk
   cmake --build build --parallel

The build gives ``build/bin/kernel-replay-stream``, ``build/lib/libkernel-replay-stream-client.so``,
and ``build/bin/rocprofv3``.

The example was compiled with ``hipcc`` from ROCm 7.2.4 for ``gfx942``, and the SDK's
continuous integration ran it on 14 December 2026. The output in `Output`_ is from that run:
Ubuntu 22.04, AMD Instinct MI325X (``gfx942``), tests ``kernel-replay-stream`` and
``rocprofv3-test-kernel-replay-stream-print-passes``. The full output is in
`CDash build 4812049 <https://my.cdash.org/build/4812049>`_.

One block on this page is from a different program. It is the terminal output under
`The same counters with rocprofv3`_, and it comes from the following run.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * -
     - Kernel replay terminal output (`The same counters with rocprofv3`_)
   * - Application
     - ``kernel-replay``, the test program in ``tests/bin/kernel-replay``. It is not the
       application of this example.
   * - Profiler
     - ``rocprofv3 --replay-mode kernel`` with five counter groups
   * - GPU
     - AMD Instinct MI325X (``gfx942``)
   * - Software
     - Ubuntu 22.04. ROCprofiler-SDK built from the ``develop`` branch.
   * - Date
     - 14 December 2026

How the example executes
========================

.. figure:: /data/kernel_replay_example_stream.png
   :alt: On the left, the application: stream_init, then a time-step loop of six kernel launches, then the check of the results. On the right, the eight steps of one kernel launch: the SDK asks the tool for the number of passes, snapshot, pass 0 with group 1, restore, pass 1 with group 2, restore, pass 2 with group 3, and the application continues. At the bottom, where the pass number is in the tool, JSON, rocpd, and CSV output.
   :width: 100%

   The application launches each kernel once. For each launch, the SDK takes a snapshot of the
   GPU's device memory, runs the kernel once per counter group, and restores the memory between
   the passes.

The preceding figure shows what happens to the application:

* The source is not changed and the application is not rebuilt. The host code runs once: the
  loop, the copy of the dot product, and the check at the end.
* Each kernel launch runs three times on the GPU. To the application it is one launch that
  takes longer.
* Before each pass after the first, the device memory is what it was before the launch. After
  the last pass it holds the results of one execution of the kernel, and the application
  continues with them.
* With the default arguments the application launches 13 kernels: ``stream_init`` once and six
  kernels in each of two time steps. Each launch has one dispatch ID and three passes, so the
  tool receives 39 sets of counters.
* The SDK waits for the work that is queued on the GPU before it takes the snapshot, so a
  replayed launch does not run at the same time as the launches before it.

Output
======

The result of one pass of one kernel launch is identified by the dispatch ID of the launch and
the pass number. This section shows it in two forms: as rows of a rocpd database, and as raw
data.

rocpd output
------------

The tool of this example prints text. A rocpd database is written by ``rocprofv3``, which
collects the same three groups for the same application with the following command. See
`The same counters with rocprofv3`_ for the options.

.. code-block:: bash

   ./build/bin/rocprofv3 --replay-mode kernel --kernel-replay-beta-enabled \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
       --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SMEM \
       --kernel-include-regex stream_ \
       --output-format csv json rocpd -d stream-out -o out \
       -- ./build/bin/kernel-replay-stream 1048576 2

The database is ``stream-out/out_results.db``. Its ``pmc_events`` view has one row for each
counter value, with the dispatch ID in ``dispatch_id`` and the pass in ``replay_pass``. A
counter can have several rows for one pass, one for each hardware instance, so the following
query adds them up. It gives one row per kernel launch, pass, and counter:

.. code-block:: bash

   rocpd query -i stream-out/out_results.db --query \
       "SELECT dispatch_id, name, replay_pass, counter_name, SUM(counter_value) AS value
        FROM pmc_events
        GROUP BY dispatch_id, name, replay_pass, counter_name
        ORDER BY dispatch_id, replay_pass, counter_name"

``rocpd query`` printed 117 rows. These are the header and the nine rows of dispatch 1,
``stream_init``. The rows of the other twelve kernel launches are left out, and so are the
lines ``Found 1 database files.`` and ``Done. Exiting...``.

.. code-block:: text

    dispatch_id                                                       name  replay_pass    counter_name     value
              1                stream_init(double*, double*, double*, int)            0      GRBM_COUNT  463121.0
              1                stream_init(double*, double*, double*, int)            0   SQ_INSTS_VALU  107520.0
              1                stream_init(double*, double*, double*, int)            0        SQ_WAVES    1024.0
              1                stream_init(double*, double*, double*, int)            1 GRBM_GUI_ACTIVE  276931.0
              1                stream_init(double*, double*, double*, int)            1   SQ_INSTS_VALU  107520.0
              1                stream_init(double*, double*, double*, int)            1        SQ_WAVES    1024.0
              1                stream_init(double*, double*, double*, int)            2   SQ_INSTS_SMEM    5120.0
              1                stream_init(double*, double*, double*, int)            2   SQ_INSTS_VALU  107520.0
              1                stream_init(double*, double*, double*, int)            2        SQ_WAVES    1024.0
   ...

The ``counters_collection`` view has one row per kernel launch and counter. For a counter that
several passes collected, such as ``SQ_WAVES`` in this example, ``value`` is the mean over
those passes:

.. code-block:: bash

   rocpd query -i stream-out/out_results.db --query \
       "SELECT dispatch_id, kernel_name, counter_name, value
        FROM counters_collection
        ORDER BY dispatch_id, counter_name"

``rocpd query`` printed 65 rows, five for each of the 13 kernel launches. These are the
header and the five rows of dispatch 1. ``SQ_WAVES`` and ``SQ_INSTS_VALU`` were collected on
every pass, and ``value`` is the mean of the passes. The other rows are left out, and so are
``Found 1 database files.`` and ``Done. Exiting...``.

.. code-block:: text

    dispatch_id                                                kernel_name    counter_name     value
              1                stream_init(double*, double*, double*, int)      GRBM_COUNT  463121.0
              1                stream_init(double*, double*, double*, int) GRBM_GUI_ACTIVE  276931.0
              1                stream_init(double*, double*, double*, int)   SQ_INSTS_SMEM    5120.0
              1                stream_init(double*, double*, double*, int)   SQ_INSTS_VALU  107520.0
              1                stream_init(double*, double*, double*, int)        SQ_WAVES    1024.0
   ...

``rocpd query`` needs the Python package ``pandas``. The database is an SQLite file, so the
``sqlite3`` command-line shell runs the same queries: ``sqlite3 -header
stream-out/out_results.db "SELECT ..."``.

The ``replay_pass`` column of ``pmc_events`` is in the ``develop`` branch and not in a release
yet. See the availability table in :ref:`kernel-replay-overview`.

Raw data
--------

**The tool.** Run the application with the tool loaded:

.. code-block:: bash

   LD_PRELOAD=./build/lib/libkernel-replay-stream-client.so ./build/bin/kernel-replay-stream

The same run is a test of the samples: ``ctest -R '^kernel-replay-stream$' -V`` in the build
directory.

The application prints four lines that start with ``[stream]`` when it finishes. The tool
prints one line for each kernel launch and pass as the counters come in, in this form, and a
last line with the number of kernel launches, replayed launches, and counter records:

.. code-block:: text

   [stream-tool] dispatch_id=<dispatch ID> kernel=<kernel name> pass=<pass> <counter>=<value> ...

The test ``kernel-replay-stream`` printed the following. The three lines of dispatch 1 are
shown, and the lines of the other twelve kernel launches are left out. One SDK log line before
these lines is left out. The application's four lines are last because its stdout is buffered
and flushes after the tool has printed.

.. code-block:: text

   [stream-tool] dispatch_id=1 kernel=stream_init pass=0 SQ_WAVES=1024 SQ_INSTS_VALU=107520 GRBM_COUNT=416793
   [stream-tool] dispatch_id=1 kernel=stream_init pass=1 SQ_WAVES=1024 SQ_INSTS_VALU=107520 GRBM_GUI_ACTIVE=277931
   [stream-tool] dispatch_id=1 kernel=stream_init pass=2 SQ_WAVES=1024 SQ_INSTS_VALU=107520 SQ_INSTS_SMEM=5120
   ...
   [stream-tool] 13 kernel launches, 13 of them ran 3 passes, 39 counter records
   [stream] array size 1048576, 2 time steps, 13 kernel launches
   [stream] a[0] = 3.686400000e-01 (expected 3.686400000e-01)
   [stream] dot  = 2.968681395e+04 (expected 2.968681395e+04)
   [stream] PASS: the results are those of one run of each kernel

**The JSON file of rocprofv3.** ``stream-out/out_results.json`` from the command under
`rocpd output`_ has one counter record for each kernel launch and pass, in
``callback_records.counter_collection``. Each record has the dispatch ID in
``dispatch_data.dispatch_info.dispatch_id`` and the pass in ``replay_pass``.

**The CSV file of rocprofv3.** ``stream-out/out_counter_collection.csv`` has no column for the
pass. Use the JSON or rocpd output when you need to tell the passes apart.

Validation methodology
======================

Counters from a replay are useful only if every pass did the same work as one execution of the
kernel. Check that in this order:

#. **The application checks its own answer.** A replay must not change the results. The
   application of this example compares its arrays and the dot product with what one run of
   every kernel produces. The ``stream_nstream`` kernel makes this a real check, because its
   result depends on how many times it ran on the same memory. Add such a check to your own
   application if it has none, or compare its output with a run without the profiler.
#. **The passes exist.** Every replayed launch has the pass numbers 0 to ``N - 1`` for ``N``
   groups, and one dispatch ID for all of them. The last line of the tool reports how many
   launches ran all three passes. A launch that has only pass 0 was not replayed. See
   *Dispatches that run once instead* in :ref:`using-kernel-replay-rocprofv3` for the reasons.
#. **A counter that is in every group agrees between the passes.** ``SQ_WAVES`` and
   ``SQ_INSTS_VALU`` are in all three groups. Compare them between the three passes of the same
   dispatch ID.
#. **Each pass collected the counter that only its group has.** ``GRBM_COUNT`` is in pass 0
   only, ``GRBM_GUI_ACTIVE`` in pass 1 only, and ``SQ_INSTS_SMEM`` in pass 2 only.

The SDK's own tests use the same methods. For kernel replay with ``rocprofv3``,
``tests/rocprofv3/kernel-replay/validate.py`` checks that:

* Every replayed kernel launch has one record per pass, with the pass numbers 0 to ``N - 1``, and
  one dispatch ID for all of its passes.
* The counters that count instructions, such as ``SQ_INSTS_VALU``, are equal on every pass of a
  launch. ``SQ_WAVES`` may differ by up to 8 between passes. Other counters may differ by up to
  10 percent.
* Each pass collected the counter that only its group has.
* The CSV has the rows of the JSON: for each dispatch ID, one row for every counter that each pass
  collected, and no others.
* In rocpd, the rows have ``replay_pass``, and ``counters_collection`` reports the mean over the
  passes.

The cycle counters ``GRBM_COUNT`` and ``GRBM_GUI_ACTIVE`` depend on how long a pass takes, so
they are not expected to repeat exactly from run to run.

Tips and best practices
=======================

* **Repeat one or two counters in every group.** They cost little, and they are the evidence
  that the passes match.
* **Replay only the kernels that you study.** Every replayed launch pays for a snapshot of the
  GPU's tracked device memory, which is more than the arrays that one kernel uses. The tool of
  this example asks for passes only for the kernels of the application. With ``rocprofv3``, use
  the kernel filters.
* **Start with a small problem size.** The cost of the snapshot grows with the device memory in
  use, and the counters of a kernel launch can usually be read from a small run.
* **Keep the data of a kernel in device memory that the snapshot covers.** Buffers from
  ``hipMalloc`` and global ``__device__`` variables are restored. Unified, managed, and host
  memory are not. A kernel that updates such memory in place sees its own changes on the next
  pass. See :ref:`kernel-replay-memory-snapshot`.
* **Carry the pass number in the user data.** In a tool, the callback that receives the counters
  can run on a different thread than the callback that chose them. A thread-local variable that
  holds the pass number is then not the one that was set.
* **Use separate passes for services that cannot run together.** A pass can collect counters,
  a thread trace, or another service. See :ref:`kernel-replay-per-pass-services`.
* **Do not read timings from a replayed run.** The application waits for three executions and
  for the snapshot of every launch, and a replayed launch does not run at the same time as the
  launches before it. Use a run without replay for timings.
* **Pin the performance level when you compare groups.** The profiler does not fix the clocks.
  See :ref:`gpu-performance-level`.

.. _kernel-replay-example-rocprofv3:

The same counters with rocprofv3
================================

``rocprofv3`` is itself a tool that uses the kernel replay API. It collects the three groups
without the tool of this example, and it writes the results to files:

.. code-block:: bash

   ./build/bin/rocprofv3 --replay-mode kernel --kernel-replay-beta-enabled \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
       --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SMEM \
       --kernel-include-regex stream_ \
       --output-format csv json rocpd -d stream-out -o out \
       -- ./build/bin/kernel-replay-stream 1048576 2

* ``--replay-mode kernel`` selects kernel replay, and ``--kernel-replay-beta-enabled``
  acknowledges that it is experimental. Both are needed.
* Each ``--pmc`` option is one counter group and one pass.
* ``--kernel-include-regex stream_`` replays only the kernels whose name matches, which is what
  the tool does with ``replay_pass_count``.
* The two arguments of the application are the array size and the number of time steps.

The run writes ``out_results.db`` (rocpd), ``out_results.json``, ``out_counter_collection.csv``,
and ``out_agent_info.csv`` into ``stream-out``. `Output`_ describes where the pass is in each of
them. The differences from the tool are:

* The tool decides in code which launches are replayed and what each pass collects. ``rocprofv3``
  decides from the command line or an input file.
* The tool prints its results. ``rocprofv3`` writes files that ``rocpd`` and other programs read.

The SDK's tests run this command as
``tests.integration.execute.rocprofv3-test-kernel-replay-stream-generate``, and
``rocprofv3-test-kernel-replay-stream-print-passes`` prints the rows of its output files. That
test only prints; the validate test of the same run checks the files.

The following output is from a real kernel replay run with ``rocprofv3``, **but of a different
program**: ``kernel-replay``, the test program of the SDK, with five counter groups. `Machine
setup`_ describes the run. The command was:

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

For the options, the kernel filters, the input file form, and the cost, see
:ref:`using-kernel-replay-rocprofv3`. To collect the groups without kernel replay, by running
the whole application once per group, see :ref:`using-application-replay`.

Complete source of the example
==============================

The application, ``samples/kernel_replay/stream.cpp``:

.. literalinclude:: ../../../samples/kernel_replay/stream.cpp
   :language: cpp
   :start-at: // A HIP application in the style of the BabelStream benchmark

The tool, ``samples/kernel_replay/stream_client.cpp``:

.. literalinclude:: ../../../samples/kernel_replay/stream_client.cpp
   :language: cpp
   :start-at: // A tool for the stream application
