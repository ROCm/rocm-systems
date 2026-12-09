.. meta::
   :description: ROCm Compute Profiler basic usage
   :keywords: ROCm Compute Profiler, ROCm, profiler, tool, Instinct, accelerator, AMD,
              basics, usage, operations

***********
Basic usage
***********

The following section outlines basic ROCm Compute Profiler workflows, modes, options, and
operations.

.. important::

   Use the same ROCm Compute Profiler version to profile and to analyze.
   Analyzing a workload that a different version profiled is not supported.
   After you upgrade ROCm Compute Profiler, profile your application again.

Command line profiler
=====================

Launch and profile the target application using the command line profiler.

The command line profiler launches the target application and collects
hardware performance counter data for the specified kernels, dispatches, and
hardware components. By default, ROCm Compute Profiler collects all available
counters for all kernels and dispatches launched by the executable. Profiling
is performed using :doc:`ROCprofiler-SDK <rocprofiler-sdk:index>`; see
:ref:`core-install-rocprof-var` for details on backend selection and the
native counter collection tool.

To collect the default set of data for all kernels in the target
application, launch, for example:

.. code-block:: shell

   $ rocprof-compute profile -n vcopy_data -- ./vcopy -n 1048576 -b 256

This runs the app, launches each kernel, and generates profiling results. By
default, results are written to a subdirectory with your accelerator's name;
for example, ``./workloads/vcopy_data/MI200/``, where name is configurable
via the ``-n`` argument. When an MPI rank is detected, the default output
directory appends the rank (``./workloads/vcopy_data/<rank>/``) instead of
the gpu model. Use ``-d``, ``--output-directory`` to override the output
location.

.. note::

   To collect all requested profile information, ROCm Compute Profiler might replay kernels
   multiple times.

.. _basic-filter-data-collection:

Customize data collection
-------------------------

Options are available to specify for which kernels and metrics data should be
collected. Note that you can apply filtering in either the profiling or
analysis stage. Filtering at profiling collection often speeds up your
aggregate profiling run time.

Common filters to customize data collection include:

``-k``, ``--kernel``
   Enables filtering kernels by name.

``--kernel-iteration-range``
   In profile mode, selects which iterations of each kernel to profile.

``-d``, ``--dispatch``
   In analyze mode, selects which already-profiled dispatches to report on.

``-b``, ``--block``
   Enables collection metrics for only the specified analysis report blocks.

See :ref:`Filtering <filtering>` for an in-depth walkthrough.

.. _list-metrics:

List blocks and metrics
^^^^^^^^^^^^^^^^^^^^^^^

To view available metrics by hardware block, use the ``--list-metrics`` option.
It lists the blocks of the current GPU and their aliases.
Add block or metric IDs or aliases to list their metrics
with units and descriptions, or ``all`` to list every metric.
Each ID or alias adds to the list:
``rocprof-compute --list-metrics sol 12.1``
lists all of block 2 (``sol``) and table 12.1.

.. code-block:: shell

   $ rocprof-compute --list-metrics
   $ rocprof-compute --list-metrics sol 12 11.1.0
   $ rocprof-compute --list-metrics all

To list the blocks and metrics of another GPU, for example on a machine without
a GPU, add the debug option ``--debug-list-metrics-gfx-id <arch>`` to
``--list-metrics``.

The first command lists the blocks of gfx90a. The second lists the metrics of
block 2 (``sol``) on gfx90a:

.. code-block:: shell

   $ rocprof-compute --debug-list-metrics-gfx-id gfx90a --list-metrics
   $ rocprof-compute --debug-list-metrics-gfx-id gfx90a --list-metrics sol

To list the blocks and metrics of a profiled workload, use analyze mode:

.. code-block:: shell

   $ rocprof-compute analyze -p <workload_path> --list-metrics

The block table shows each block's ID and alias.
Each metric table shows the metric id, metric view id (deprecated), name, unit and
description of each metric.
For example, on a gfx950 GPU:

.. code-block:: shell-session

   $ rocprof-compute --list-metrics

   Platform: gfx950 (MI350)

   +----------+----------------+------------------------------------------------------+
   | Block_ID | Alias          | Block                                                |
   +----------+----------------+------------------------------------------------------+
   | 0        | topstats       | Top Stats                                            |
   +----------+----------------+------------------------------------------------------+
   | 1        | sysinfo        | System Info                                          |
   +----------+----------------+------------------------------------------------------+
   | 2        | sol            | System Speed-of-Light                                |
   +----------+----------------+------------------------------------------------------+
   ...

   $ rocprof-compute --list-metrics spi

   Platform: gfx950 (MI350)

   6. Workgroup Manager (SPI) (alias: spi)
   6.1 Workgroup manager utilizations
   +----------------------------------+----------------+---------------------------------+----------------------+------------------------------------------+
   | Metric_ID                        | Metric_View_ID | Metric                          | Unit                 | Description                              |
   +----------------------------------+----------------+---------------------------------+----------------------+------------------------------------------+
   | spi.schedule_pipe_wave_occupancy | 6.1.0          | Schedule-Pipe Wave Occupancy    | Wavefronts           | Total number of wavefronts occupying all |
   |                                  |                |                                 |                      | scheduler-pipe queues. The SPI has 4     |
   |                                  |                |                                 |                      | scheduler-pipes, each with 8 hardware    |
   |                                  |                |                                 |                      | queues.                                  |
   +----------------------------------+----------------+---------------------------------+----------------------+------------------------------------------+
   | spi.accelerator_util             | 6.1.1          | Accelerator Utilization         | Percent              | Percentage of cycles in the kernel where |
   |                                  |                |                                 |                      | the accelerator was actively doing any   |
   |                                  |                |                                 |                      | work.                                    |
   +----------------------------------+----------------+---------------------------------+----------------------+------------------------------------------+
   ...

.. note::

   ``--list-blocks`` and ``--list-available-metrics`` are deprecated
   and will be removed in a future release. Use ``--list-metrics`` instead.

.. _basic-analyze-cli:

Analyze in the command line
---------------------------

After generating a local output folder (for example,
``./workloads/vcopy_data/MI200``), use the command line tool to quickly
interface with profiling results. View different metrics derived from your
profiled results and get immediate access all metrics organized by hardware
blocks.

If you don't apply kernel, dispatch, or analysis report block filters at this stage,
analysis is reflective of the entirety of the profiling data.

To interact with profiling results from a different session, provide the
workload path.

``-p``, ``--path``
   Enables you to analyze existing profiling data in the ROCm Compute Profiler CLI.

See :doc:`analyze/cli` for more detailed information.

.. _modes:

Modes
=====

Modes change the fundamental behavior of the ROCm Compute Profiler command line tool.
Depending on which mode you choose, different command line options become
available.

.. _modes-profile:

Profile mode
------------

``profile``
   Launches the target application on the local system using
   :doc:`ROCprofiler-SDK <rocprofiler-sdk:index>`. Depending on the profiling options
   chosen, selected kernels, dispatches, and or hardware components used by the
   application are profiled. It stores results locally in an output folder:
   ``./workloads/\<name>`` (or rank-specific subdirectories when using MPI).

   .. code-block:: shell

      $ rocprof-compute profile --help

See :doc:`profile/mode` to learn about this mode in depth and to get started
profiling with ROCm Compute Profiler.

.. _modes-analyze:

Analyze mode
------------

``analyze``
   Loads profiling data from the ``--path`` (``-p``) directory into the ROCm Compute Profiler
   CLI analyzer where you have immediate access to profiling results and
   generated metrics. It generates metrics from the entirety of your profiled
   application or a subset identified through the ROCm Compute Profiler CLI analysis filters.

   .. code-block:: shell

      $ rocprof-compute analyze --help

See :doc:`analyze/mode` to learn about this mode in depth and to get started
with analysis using ROCm Compute Profiler.

.. _global-options:

Global options
==============

The ROCm Compute Profiler command line tool has a set of *global* utility options that are
available across all modes.

``-v``, ``--version``
   Prints the ROCm Compute Profiler version and exits.

``-V``, ``--verbose``
   Increases output verbosity. Use multiple times for higher levels of
   verbosity.

``-q``, ``--quiet``
   Reduces output verbosity and runs quietly.

``-s``, ``--specs``
   Prints system specs and exits.

.. note::

   ROCm Compute Profiler also recognizes the project variable, ``ROCPROFCOMPUTE_COLOR`` should you
   choose to disable colorful output. To disable default colorful behavior, set
   this variable to ``0``.

.. _basic-operations:

Basic operations
================

The following table lists ROCm Compute Profiler's basic operations, their
:ref:`modes <modes>`, and required arguments.

.. list-table::
   :header-rows: 1

   * - Operation description
     - Mode
     - Required arguments

   * - :doc:`Profile a workload </how-to/profile/mode>`
     - ``profile``
     - ``--name`` or ``--output-directory``, ``-- <profile_cmd>``

   * - :ref:`Standalone roofline analysis <standalone-roofline>`
     - ``profile``
     - ``--name`` or ``--output-directory``, ``--roofline``, ``-- <profile_cmd>``

   * - :doc:`Interact with profiling results from CLI </how-to/analyze/cli>`
     - ``analyze``
     - ``--path``
