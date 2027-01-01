.. meta::
  :description: Run kernel replay with rocprofv3 on a HIP application to collect three counter groups per kernel launch, and read the output files
  :keywords: kernel replay, rocprofv3, example, counter groups, replay-mode, rocpd, JSON, CSV

.. _kernel-replay-example-rocprofv3:

====================================================
Example: Collect three counter groups with rocprofv3
====================================================

This page runs ``rocprofv3`` with kernel replay on a small HIP application. It collects three
groups of hardware counters for every kernel launch in one run of the application, and writes
the results to files. You do not write any code.

The application and the three groups are the ones of :ref:`kernel-replay-example-stream`, which
also shows the same collection with a tool that uses the kernel replay API.

.. warning::

   Kernel replay is **experimental**. Pass ``--kernel-replay-beta-enabled`` together with
   ``--replay-mode kernel``. The behavior and the output can change.

Before you start
================

* An AMD GPU that ROCprofiler-SDK can collect hardware counters on, with ROCm and HIP installed.
* ROCprofiler-SDK built from source with its samples. The example is not in a ROCm release.
  This builds the application ``kernel-replay-stream`` and the command ``rocprofv3``:

  .. code-block:: bash

     cmake -B build -DROCPROFILER_BUILD_SAMPLES=ON -DCMAKE_PREFIX_PATH=/opt/rocm \
         projects/rocprofiler-sdk
     cmake --build build --parallel

* No other work on the GPU during the run.

Run the command
===============

Run this from the directory that contains ``build``. The last two arguments are the size of the
application's arrays and the number of time steps:

.. code-block:: bash

   ./build/bin/rocprofv3 --replay-mode kernel --kernel-replay-beta-enabled \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
       --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SMEM \
       --kernel-include-regex stream_ \
       --output-format csv json rocpd -d stream-out -o out \
       -- ./build/bin/kernel-replay-stream 1048576 2

What each part does
-------------------

* ``--replay-mode kernel --kernel-replay-beta-enabled`` selects kernel replay and acknowledges
  that it is experimental. Both are needed.
* Each ``--pmc`` option is one counter group. Every kernel launch that is replayed runs once per
  group, so this command makes three passes per launch.
* ``--kernel-include-regex stream_`` replays only the kernels whose names match ``stream_``.
* ``--output-format csv json rocpd -d stream-out -o out`` writes the results into the directory
  ``stream-out``, with the file names starting with ``out``.
* ``-- ./build/bin/kernel-replay-stream 1048576 2`` is the application and its two arguments: the
  size of its arrays and the number of time steps.

Check the run
=============

The application compares its results with the results of one run of each kernel. When they match,
it prints a line that starts with ``[stream] PASS``. Otherwise it reports a failure, which means
that the passes changed the results.

The output files
================

The run writes these files into ``stream-out``:

* ``out_results.db`` is a rocpd database. It has one row for each counter value of each pass.
* ``out_results.json`` has one counter record for each kernel launch and pass.
* ``out_counter_collection.csv`` has the counter values. It has no column for the pass, so use
  the JSON or the rocpd file to tell the passes apart.
* ``out_agent_info.csv`` describes the GPU.

To see the mean of each counter over the passes of each kernel launch, query the rocpd database:

.. code-block:: bash

   rocpd query -i stream-out/out_results.db --query \
       "SELECT dispatch_id, kernel_name, counter_name, value
        FROM counters_collection
        ORDER BY dispatch_id, counter_name"

Where to read more
==================

* :ref:`kernel-replay-example-stream` shows what each pass of a kernel launch contains, the
  output in detail, and the checks that show whether the passes did the same work.
* :ref:`using-kernel-replay-rocprofv3` describes all the ``rocprofv3`` options, the kernel
  filters, the input file form, and the cost of a replay.
* :ref:`kernel-replay-overview` explains what kernel replay is and why it is needed.
* :ref:`using-application-replay` describes how ``rocprofv3`` collects several counter groups
  without kernel replay, by running the whole application once per group.
