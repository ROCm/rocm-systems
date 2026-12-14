.. meta::
  :description: Using kernel replay with rocprofv3 to collect multiple counter groups in a single application run
  :keywords: rocprofv3, kernel replay, replay-mode, kernel-replay-beta-enabled, multi-pass counters, application replay, snapshot restore, MPI, HPC

.. _using-kernel-replay-rocprofv3:

======================================
Using kernel replay with rocprofv3
======================================

Kernel replay is a GPU profiling technique that runs a kernel launch several times inside one run
of the application, restoring the kernel's device memory between runs, so that each run can collect
a different group of hardware counters. Without it, ``rocprofv3`` collects several ``--pmc`` groups
by running the whole application once per group (:ref:`using-application-replay`).

Here are the benefits of using kernel replay:

- Collect several counter groups on the same kernel launch
- Pay for application startup, input, and batch queue time once instead of once per group
- Compare counter groups on applications that don't repeat exactly from one run to the next
- Profile without changing or rebuilding the application
- Choose which kernels and which launches are replayed and, in your own tool, how many passes run and
  what each pass collects

To try out kernel replay, you can use the ``rocprofv3`` command-line tool, as described on this
page, or the ROCprofiler-SDK library, as described in :ref:`using-kernel-replay`.

.. warning::

   Kernel replay is **experimental**. Pass ``--kernel-replay-beta-enabled`` together with
   ``--replay-mode kernel``. The behavior, the SDK header under ``rocprofiler-sdk/experimental/``,
   and the output schema can change.

Why replay is needed
====================

A GPU can count only a limited number of hardware events during one execution of a kernel. A
``--pmc`` flag names one group of counters that fit together. When you want more counters than fit,
the kernel has to run more than once, and something has to make each run comparable to the others.
``rocprofv3`` offers two ways to do that.

.. figure:: /data/replay_modes_overview.png
   :alt: Timelines of one run with one counter group, application replay with three processes, and kernel replay with one process where kernel K runs three times
   :width: 100%

   One counter group needs one run. Application replay runs the whole application once per
   group. Kernel replay runs the application once and repeats only the kernel you are measuring.

* **Application replay** is the default. ``rocprofv3`` starts your application once per ``--pmc``
  group, each time as a new process. Nothing is saved or restored, so it works with any
  application, and you pay the full runtime once per group. See :ref:`using-application-replay`.
* **Kernel replay** keeps one process. When a kernel is launched, the profiler saves the device
  memory the kernel can change, runs the kernel once per group, and puts the memory back between
  runs. Startup, I/O, and every kernel you are not measuring run once.

How kernel replay works
=======================

.. figure:: /data/kernel_replay_one_launch.png
   :alt: One kernel launch under kernel replay: save device memory, pass 0, restore, pass 1, restore, pass 2, then the application continues
   :width: 100%

   One kernel launch with three ``--pmc`` groups. Each run of the kernel is a *pass*, numbered
   from 0.

The profiler calls one kernel launch a *dispatch*. Output fields such as ``dispatch_id`` use that
word, and so does the rest of this page.

For each kernel launch you select:

#. The profiler waits for work already queued on that GPU to finish, then saves a copy of the
   GPU's device memory. This copy is the *snapshot*.
#. The kernel runs once per counter group. Pass 0 collects the first ``--pmc`` group, pass 1 the
   second, and so on.
#. Before every pass after the first, the profiler restores the snapshot, so each pass starts from
   the inputs the application supplied. This matters for a kernel that overwrites its own input.
#. The application continues after the last pass. It sees one completed launch, and its memory
   holds the results of that last pass, as if the kernel had run once.

Three things to know before a large run:

* **The snapshot needs memory.** It covers the tracked device memory of that GPU, which is more
  than the buffers one kernel touches. If it does not fit, the launch runs once without replay and
  ``rocprofv3`` prints a warning. See `Cost`_.
* **Only some memory is restored.** Buffers from ``hipMalloc`` and global ``__device__`` variables
  are. Unified, managed, and host memory are not. See `What memory comes back`_.
* **Select the kernels you care about.** Every replayed launch pays for a snapshot. The kernel
  filters limit replay to the kernels and launches you name. See `Filters`_.

.. _kernel-replay-rocprofv3-customizing:

Customizing kernel replay
=========================

Kernel replay is a service you configure, not a fixed measurement. You choose what is replayed, how
many times, and what each pass collects. ``rocprofv3`` offers the choices most runs need. A tool
built on ROCprofiler-SDK has all of them, because the SDK asks the tool, for every kernel launch,
how many passes to run, and tells the tool when each pass starts.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - What you choose
     - With ``rocprofv3``
     - With your own tool
   * - Which kernels are replayed
     - ``--kernel-include-regex`` and ``--kernel-exclude-regex``. See :ref:`kernel-replay-rocprofv3-filters`.
     - Any test on the launch: the kernel, the GPU, the queue, or the grid and workgroup size.
   * - Which launches of a kernel
     - ``--kernel-iteration-range``
     - Any rule. The tool answers for each launch.
   * - Which part of the run
     - ``--selected-regions`` with ``roctxProfilerPause`` and ``roctxProfilerResume`` in the
       application
     - The tool's own state, for example a phase it tracks
   * - How many passes
     - One per ``--pmc`` group
     - Any number, per launch, or no fixed number
   * - When to stop
     - After the last group
     - After any pass, for example when a measurement has settled
   * - What each pass collects
     - One counter group per pass
     - Counters, a thread trace, SPM samples, timing, or nothing, chosen per pass. See
       :ref:`kernel-replay-rocprofv3-services`.
   * - Where the snapshot is kept
     - The SDK's default: device memory, then pinned host memory
     - Device memory, pinned host memory, or both
   * - Which processes
     - ``--profile-mpi-ranks``. See :ref:`kernel-replay-rocprofv3-hpc`.
     - The processes that load the tool
   * - Output
     - JSON, CSV, or rocpd
     - Whatever the tool writes

The left column is the rest of this page. The right column is :ref:`using-kernel-replay`, which has
a sample tool for each row.

.. _kernel-replay-rocprofv3-devices:

Supported devices
=================

Kernel replay has no device list of its own. ``rocprofv3`` uses it to collect counter groups, so it
applies to the GPUs on which ``rocprofv3`` collects dispatch counters. ``rocprofv3 --list-avail``
lists the counters of each GPU in the system.

The copies that save and restore device memory run on the GPU, in copy kernels the SDK is built with
for each GPU target. A build of the SDK without copy kernels for your GPU keeps the snapshot in
pinned host memory and copies from the host, which is slower. See `Cost`_.

Kernel replay availability and configuration
=============================================

To use kernel replay, add ``--replay-mode kernel`` and ``--kernel-replay-beta-enabled`` to a
``rocprofv3`` command that collects counters:

.. code-block:: bash

   rocprofv3 --pmc <group 1> --pmc <group 2> \
             --replay-mode kernel --kernel-replay-beta-enabled -- <application_path>

``--replay-mode kernel`` requires counter collection (``--pmc``, an input-file ``pmc`` line, or
``pmc_groups``) and ``--kernel-replay-beta-enabled``. The number of passes is the number of counter
groups that GPU can collect. There is no pass-count flag.

``--kernel-replay-beta-enabled`` only acknowledges the beta; it does not select kernel replay.
Passing it without ``--replay-mode kernel`` or an input-file job with ``replay_mode: kernel`` is
rejected rather than ignored, so a command line that asks only for the acknowledgement cannot
quietly fall back to application replay.

Here is an example with two groups:

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES GRBM_COUNT --pmc GRBM_GUI_ACTIVE --replay-mode kernel --kernel-replay-beta-enabled -- <application_path>

In the preceding example, both groups are collected in one run of ``<application_path>``. Each targeted dispatch runs twice.
Pass 0 collects ``SQ_WAVES`` and ``GRBM_COUNT``. The snapshot is restored. Pass 1 collects
``GRBM_GUI_ACTIVE``.

A single ``--pmc`` group still works. The tool asks for one pass, and the dispatch takes the
ordinary path: no snapshot and no restore.

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES GRBM_COUNT --replay-mode kernel --kernel-replay-beta-enabled -- <application_path>

To check the counters the GPU supports, use:

.. code-block:: bash

   rocprofv3 --list-avail

To check that the counters of one group can be collected together, use ``rocprofv3-avail pmc-check``
before a long run. See :ref:`using-rocprofv3-avail`. Each ``--pmc``
group must fit in one hardware pass. Kernel replay does not split a group the hardware cannot
collect together.

An input file's jobs each describe a run of their own. ``rocprofv3`` runs those jobs as it would
without ``--replay-mode kernel``, and replay applies inside each job to the groups that job asks
for.

CLI options
-----------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Option
     - Description
   * - ``--replay-mode kernel``
     - Replays each selected kernel launch once per counter group, in one run of the application.
       The default, ``--replay-mode application``, runs the application once per group.
   * - ``--kernel-replay-beta-enabled``
     - Acknowledges that kernel replay is experimental. Required with ``--replay-mode kernel``.
   * - ``--pmc <counters>``
     - One counter group. Repeat the option for each group. The number of groups is the number of
       passes.
   * - ``--kernel-include-regex``, ``--kernel-exclude-regex``
     - Choose the kernels to replay by name. Other kernels run once. See `Filters`_.
   * - ``--kernel-iteration-range``
     - Chooses which launches of the selected kernels to replay. See `Filters`_.
   * - ``--output-format``
     - ``json``, ``csv``, or ``rocpd`` (default). JSON carries the pass number of every record. See
       `rocprofv3 output files`_.

Using input file
----------------

You can select kernel replay in a JSON or YAML input file. ``replay_mode`` belongs to a job, and
the groups in the job's ``pmc_groups`` are the passes:

.. code-block:: text

  {
      "jobs": [
          {
              "pmc_groups": [["SQ_WAVES", "GRBM_COUNT"], ["GRBM_GUI_ACTIVE"]],
              "replay_mode": "kernel",
              "kernel_include_regex": "saxpy",
              "kernel_iteration_range": "[2-3]"
          }
      ]
  }

To run the job, give the acknowledgement on the command line. An input file can't give it:

.. code-block:: bash

   rocprofv3 -i input.json --kernel-replay-beta-enabled -- <application_path>

Each job in the file is a run of its own, so the acknowledgement applies to all of them: a file
can't mix jobs that select kernel replay with jobs that don't. ``rocprofv3`` checks every job before
it starts the first run. You can also keep ``replay_mode`` out of the file and pass
``--replay-mode kernel`` on the command line. Without ``replay_mode``, the same ``pmc_groups`` are
rotated across dispatches instead (see *Iteration based counter multiplexing* in :ref:`using-rocprofv3`).

Example: Vector addition and SAXPY using HIP
============================================

The following example demonstrates kernel replay on a HIP application, ``replay_demo.cpp``, that
launches two kernels on one million elements.

**Key steps:**

1. Allocate three device buffers with ``hipMalloc`` and copy the inputs to the GPU.

2. Launch ``vecAdd``, which writes a separate output buffer.

3. Launch ``saxpy``, which overwrites its own input ``y``. Running it three times without a restore
   would give the wrong answer.

4. Copy ``y`` back to the host and print the first element.

.. code-block:: cpp

   #include <hip/hip_runtime.h>

   #include <cstdio>
   #include <cstdlib>
   #include <vector>

   // Stop with a message if a HIP call fails.
   #define HIP_CHECK(call)                                                        \
       do                                                                         \
       {                                                                          \
           hipError_t err = (call);                                               \
           if(err != hipSuccess)                                                  \
           {                                                                      \
               fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(err)); \
               exit(1);                                                           \
           }                                                                      \
       } while(0)

   // c = a + b
   __global__ void
   vecAdd(const float* a, const float* b, float* c, int n)
   {
       const int stride = blockDim.x * gridDim.x;
       for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
           c[i] = a[i] + b[i];
   }

   // y = alpha * x + y, in place
   __global__ void
   saxpy(float alpha, const float* x, float* y, int n)
   {
       const int stride = blockDim.x * gridDim.x;
       for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
           y[i] = alpha * x[i] + y[i];
   }

   int
   main()
   {
       const int          n     = 1 << 20;
       const size_t       bytes = n * sizeof(float);
       std::vector<float> host_x(n, 1.0f), host_y(n, 2.0f);
       float *            x = nullptr, *y = nullptr, *z = nullptr;

       HIP_CHECK(hipMalloc(&x, bytes));
       HIP_CHECK(hipMalloc(&y, bytes));
       HIP_CHECK(hipMalloc(&z, bytes));
       HIP_CHECK(hipMemcpy(x, host_x.data(), bytes, hipMemcpyHostToDevice));
       HIP_CHECK(hipMemcpy(y, host_y.data(), bytes, hipMemcpyHostToDevice));

       vecAdd<<<1024, 1024>>>(x, y, z, n);  // z = x + y
       saxpy<<<512, 512>>>(2.0f, x, y, n);  // y = 2 * x + y
       HIP_CHECK(hipDeviceSynchronize());

       HIP_CHECK(hipMemcpy(host_y.data(), y, bytes, hipMemcpyDeviceToHost));
       printf("y[0] = %.1f (expected 4.0)\n", host_y[0]);

       HIP_CHECK(hipFree(x));
       HIP_CHECK(hipFree(y));
       HIP_CHECK(hipFree(z));
       return 0;
   }

Building the HIP application
----------------------------

To compile the application, use:

.. code-block:: bash

   hipcc -O2 replay_demo.cpp -o replay_demo

Profiling the application with rocprofv3
----------------------------------------

To collect three counter groups in one run, use the following command. ``SQ_WAVES`` and ``SQ_INSTS_VALU`` are repeated in
every group on purpose: a counter that every pass collects lets you check that the passes did the
same work.

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
             --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
             --pmc SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU \
             --replay-mode kernel --kernel-replay-beta-enabled \
             --output-format json csv -d replay_out -o demo -- ./replay_demo

Upon execution, ``rocprofv3`` generates one set of files for all three groups under
``replay_out/``, such as:

- demo_results.json
- demo_counter_collection.csv

The application's last line prints ``y[0]`` next to the value that one ``saxpy`` leaves there,
``4.0``. Each kernel runs three times, and ``y`` still has to hold one ``saxpy``. Without the
restore between passes, three runs of ``saxpy`` would leave ``8.0`` in ``y``. The line is not
shown here, because this example has not been run on a GPU.

Reading the results
-------------------

The JSON file has one counter record per pass. The following script, ``show_passes.py``, prints one
line per pass:

.. code-block:: python

   #!/usr/bin/env python3
   """Print one line per replay pass: show_passes.py <results.json> COUNTER [COUNTER ...]"""
   import collections
   import json
   import sys

   tool = json.load(open(sys.argv[1]))["rocprofiler-sdk-tool"]
   tool = tool[0] if isinstance(tool, list) else tool
   wanted = sys.argv[2:]

   counter_name = {c["id"]["handle"]: c["name"] for c in tool["counters"]}
   kernel_name = {k["kernel_id"]: k["formatted_kernel_name"] for k in tool["kernel_symbols"]}

   print("dispatch  kernel    pass" + "".join(f"{name:>16}" for name in wanted))
   for rec in tool["callback_records"]["counter_collection"]:
       info = rec["dispatch_data"]["dispatch_info"]
       total = collections.defaultdict(float)
       for sample in rec["records"]:
           total[counter_name[sample["counter_id"]["handle"]]] += sample["value"]
       kernel = kernel_name[info["kernel_id"]].split("(")[0]
       values = "".join(f"{total[name]:>16.0f}" for name in wanted)
       print(f"{info['dispatch_id']:>8}  {kernel:<8}{rec['replay_pass']:>6}{values}")

To print the two counters every pass collected, use:

.. code-block:: bash

   python3 show_passes.py replay_out/demo_results.json SQ_WAVES SQ_INSTS_VALU

Here is the layout of the output:

.. code-block:: text

   dispatch  kernel    pass        SQ_WAVES   SQ_INSTS_VALU
        ...  vecAdd       0             ...             ...
        ...  vecAdd       1             ...             ...
        ...  vecAdd       2             ...             ...
        ...  saxpy        0             ...             ...
        ...  saxpy        1             ...             ...
        ...  saxpy        2             ...             ...

.. note::

   The preceding output shows the layout only. This example has not been run on a GPU, so the page
   gives no counter values for it. Your values depend on the GPU and the compiler, and the dispatch
   IDs depend on what else the application launches.

In the preceding output:

* **One dispatch ID, several passes.** The three lines for ``vecAdd`` are one launch from the
  application. ``replay_pass`` tells the passes apart.
* **The repeated counters should agree.** Every pass starts from the same inputs, so a counter
  that depends only on the work done should be the same in every pass. The SDK's own test of
  kernel replay requires ``SQ_INSTS_VALU``, the vector instructions executed, to be equal in every
  pass of a launch, and allows ``SQ_WAVES``, the wavefronts launched, to differ by up to 8. A
  larger difference means the passes didn't do the same work.
* **The third counter of each group** is in the pass that collected it: ``GRBM_COUNT`` in pass 0,
  ``GRBM_GUI_ACTIVE`` in pass 1, and ``SQ_INSTS_SALU`` in pass 2. Add those names to the command
  to print them.

For the JSON, CSV, and rocpd formats, see `rocprofv3 output files`_.

Comparing the ways to collect several counter groups
====================================================

The table uses ``N`` for the number of ``--pmc`` groups.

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

rocprofv3 output files
======================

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

Range replay
============

``--replay-mode range`` and ``--replay-mode range-host`` repeat a marked phase instead of one
dispatch. Commands, the memory and GPU-execution diagrams, and the host-replay contract are in
:ref:`using-range-replay-rocprofv3`. That page starts from application replay.

When to use kernel replay
=========================

Use it when:

* You need several counter groups on the **same** kernel launches.
* Running the application again is the expensive part: startup, reading input, or queue time
  dominates, and the kernels you want to measure are a small part of the run.
* The run is not deterministic, so two executions of the application would not launch the same
  work and :ref:`application replay <using-application-replay>` would compare different launches.
* The kernels of interest write coarse-grained ``hipMalloc`` buffers, and optionally module-scope
  device variables.

Prefer application replay or counter-group rotation when:

* The tracked device footprint is larger than the memory free for a snapshot, or the copies would
  dominate a short kernel. See `Cost`_.
* The application uses HIP graphs, unified memory, or ``hipMallocAsync`` for the buffers kernels write.
* The application allocates device memory as it runs and has little to spare. The snapshot is kept
  in device memory between replays.
* You only need one counter group, or later launches of the same kernel can sample other groups.

.. _kernel-replay-rocprofv3-hpc:

Using kernel replay with MPI
============================

Kernel replay is a per-process feature. In an MPI job, each rank that is profiled replays its own
kernel launches. Put ``rocprofv3`` inside the launcher, as for any other ``rocprofv3`` run
(:ref:`using-rocprofv3-with-mpi`):

.. code-block:: bash

   srun -n 8 rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
                       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
                       --kernel-include-regex '<hot kernel>' --kernel-iteration-range 10-12 \
                       --replay-mode kernel --kernel-replay-beta-enabled -- <application_path>

Plan the run with these points in mind:

* **Replay a few launches of the kernels that matter.** A time-stepping code launches the same
  kernel thousands of times, and every replayed launch pays for a snapshot.
  ``--kernel-include-regex`` chooses the kernels and ``--kernel-iteration-range`` chooses which of
  their launches. Everything else runs once, at full speed. See `Filters`_.
* **Profile a few ranks.** ``--profile-mpi-ranks 0`` profiles rank 0 only. The other ranks run
  without the profiler, so they do not replay and write no output.
* **Ranks are not coordinated.** A rank that is replaying takes longer to finish its kernel, and
  ranks that wait for it in MPI calls wait longer. What the rank sends after the launch completes
  is the result of the last pass. See `Isolation`_ for the cases that are not covered.
* **Leave memory for the snapshot.** By default the snapshot can use up to half of the device's
  memory, and continues in pinned host memory when the device has no room. A problem sized to fill
  the GPU might not fit; the launch then runs once and ``rocprofv3`` warns. Ranks that share a GPU
  also share its free memory. A smaller problem, or fewer ranks per GPU, leaves more room. See
  `Cost`_.
* **Budget wall time.** Each replayed launch costs the kernel once per group, plus the snapshot and
  the restores. Add that to the job's time limit. A replay step that does not finish stops the
  process after about 60 seconds rather than continuing with partial data.
* **Several GPUs in a node.** Replay holds one GPU at a time. Kernels on that GPU wait until the
  passes finish. Other GPUs keep running.
* **Programming models.** The SDK's replay tests use HIP programs. A library built on HIP is
  replayed the same way when its buffers come from the allocators listed in
  `What memory comes back`_. OpenMP target offload is not covered by those tests. For any
  application, check the run for replay warnings, and repeat one counter in every group so you can
  compare it across passes.

Output goes to one directory per process, as it does without replay. :ref:`using-rocprofv3-with-mpi`
describes the directory names.

.. _kernel-replay-rocprofv3-services:

Using kernel replay with thread trace, SPM, and PC sampling
===========================================================

Kernel replay, thread trace (:ref:`using-thread-trace`), SPM (:ref:`using-spm`), and PC sampling
(:ref:`using-pc-sampling`) are separate services of ROCprofiler-SDK. Kernel replay decides how many
times a kernel launch runs. The other services decide what is collected while it runs. A pass is a
place to put one of them.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Service
     - With ``rocprofv3 --replay-mode kernel``
     - In your own tool
   * - Dispatch counters (``--pmc``)
     - One group per pass
     - Any counter configuration on any pass
   * - Thread trace (``--att``)
     - Rejected. Collect it in a separate run.
     - On the passes you choose. ``samples/kernel_replay/att_client.cpp`` collects counters on
       pass 0 and a thread trace on pass 1 of the same launch.
   * - SPM (``--spm``)
     - Rejected. Collect it in a separate run.
     - On the passes you choose. ``samples/kernel_replay/spm_client.cpp`` collects counters on
       pass 0 and SPM samples on pass 1.
   * - PC sampling
     - Rejected. Collect it in a separate run.
     - Not per pass. PC sampling covers the whole GPU and stays on for every pass.

``rocprofv3`` has no per-pass switch, so a second service would stay on for every pass and report
the kernel once per pass, all under the one dispatch ID that replay reuses. That is why the command
line rejects the combination.

To collect a thread trace and several counter groups for the same kernel launches with
``rocprofv3``, use the same kernel filters in two runs. Thread trace and kernel replay read the
filters the same way:

.. code-block:: bash

   rocprofv3 --pmc <group 1> --pmc <group 2> --replay-mode kernel --kernel-replay-beta-enabled \
             --kernel-include-regex <kernel_name> --kernel-iteration-range <range> \
             -d pmc_out -- <application_path>

   rocprofv3 --att --kernel-include-regex <kernel_name> --kernel-iteration-range <range> \
             -d att_out -- <application_path>

The preceding commands are two runs of the application. They measure the same launches only when
the application launches its kernels in the same order in both runs.

In your own tool, give each service its own context, and turn the contexts on and off at the start
of each pass. Keep these services on separate passes:

- Thread trace and SPM. Both add their own instrumentation around the launch.
- Dispatch counters and PC sampling on AMD Instinct MI200 and MI300 series GPUs. Counter collection
  turns clock gating on around the kernel, and PC sampling needs it off.

See :ref:`kernel-replay-per-pass-services` for the code.

Kernel replay in ROCprofiler-SDK
================================

.. figure:: /data/kernel_replay_sdk_parts.png
   :alt: The application, HIP runtime, ROCr runtime, and GPU on the left; rocprofv3, the ROCprofiler-SDK services used by kernel replay, and the output on the right
   :width: 100%

   The parts of ROCprofiler-SDK that take part in a replayed kernel launch.

``rocprofv3`` loads ROCprofiler-SDK into your application's process. Nothing in the application's
source or build changes. These parts of the SDK do the work:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Part
     - What it does during kernel replay
   * - ``rocprofv3``
     - Turns the command line into settings for the SDK: the ``--pmc`` groups, the replay mode,
       the kernel filters, and the output format.
   * - Dispatch interception
     - Sees each kernel launch at the point where the ROCr runtime places it on a GPU queue. This
       is why replay needs no change to the application.
   * - Tool callbacks
     - Answer, for each launch, how many passes to run. ``rocprofv3`` answers with the number of
       counter groups when the kernel filters select the launch, and with 1 otherwise.
   * - Kernel replay service
     - Waits for the GPU's queued work, runs the launch once per pass, and gives every pass the
       same dispatch ID.
   * - Memory snapshot
     - Saves the GPU's tracked device memory before pass 0 and restores it before each later
       pass. The copies run on the GPU.
   * - Counter collection service
     - Programs one counter group per pass and reads it when the pass completes.
   * - Output
     - Writes every pass of a launch to one set of files in JSON, CSV, or rocpd format.

The same service is available to your own tool, with more control than the command line offers:
:ref:`using-kernel-replay`. The design is described in :ref:`kernel-replay-callback-api`,
:ref:`kernel-replay-memory-snapshot`, and :ref:`kernel-replay-performance`.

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

.. _kernel-replay-rocprofv3-advanced:

Configuration and overheads
===========================

This part is reference material: how the pass count is chosen, how to limit replay to the launches
you want, what replay costs, and what it does not cover.

Pass count
----------

The pass count is not a user-supplied integer. ``rocprofv3`` derives it per dispatch from the number
of counter groups collectable on **that dispatch's GPU**. Pass ``i`` maps to group ``i``. A GPU with
fewer collectable groups than the global ``--pmc`` list is replayed only as many times as it has
groups, so the pass index and the group stay aligned.

.. _kernel-replay-rocprofv3-filters:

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

``--att``, PC sampling, and ``--spm`` are rejected together with ``--replay-mode kernel``. See
:ref:`kernel-replay-rocprofv3-services` for the reason and for what to do instead.

There is no ``--kernel-replay-passes`` flag, and no flag that chooses where the snapshot is kept.
``rocprofv3`` doesn't offer an early exit, a different service on each pass, or the snapshot
options. Those are available to a tool that uses the SDK. See
:ref:`kernel-replay-rocprofv3-customizing`.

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

Troubleshooting
===============

``rocprofv3`` rejects the command line
   ``--replay-mode kernel`` needs ``--kernel-replay-beta-enabled`` and at least one counter group
   (``--pmc``, or ``pmc`` or ``pmc_groups`` in an input file). ``--att``, PC sampling, and
   ``--spm`` can't be combined with it. Collect those in a separate run. See `Other services`_.

A kernel has only one pass in the output
   The launch ran once instead of being replayed. Here are the possible causes:

   * The kernel filters didn't select the launch, or counter collection was paused when it was
     launched. See `Filters`_ and the ``--selected-regions`` section.
   * There is only one counter group for that GPU. See `Pass count`_.
   * ``rocprofv3`` printed a warning that it declined the launch, for example because a kernel
     argument points to memory the snapshot doesn't cover, or the snapshot doesn't fit. See
     `Dispatches that run once instead`_.

The run takes much longer than a run without replay
   Every replayed launch pays for a snapshot of the GPU's tracked device memory. Use the kernel
   filters to replay only the kernels and launches of interest. See `Filters`_ and `Cost`_.

A repeated counter differs between passes
   A few counters, such as ``SQ_WAVES``, differ slightly from pass to pass. A large difference in
   an instruction counter means the passes didn't start from the same memory. Check whether the
   kernel reads memory the snapshot doesn't restore. See `What memory comes back`_.

The process stops during a replayed launch
   A replay step that doesn't finish stops the process after about 60 seconds, and a restore that
   fails stops it immediately, rather than continuing with partial data. See `Isolation`_.

See also
========

* :ref:`using-application-replay`: one process per counter group
* :ref:`using-kernel-replay`: the same service from a custom tool
* :ref:`kernel-replay-sdk-api` — payload and operations
* :ref:`kernel-replay-callback-api` — API contract
* :ref:`kernel-replay-memory-snapshot`: what ``snap()`` and ``restore()`` capture
* :ref:`kernel-replay-performance`: the cost model
* :ref:`kernel-counter-collection`: ``--pmc``, input files, and group rotation
* :ref:`gpu-performance-level`: pinning clocks
* :ref:`using-rocprofiler-sdk-roctx`: markers and ``roctxProfilerPause``
* `HIP memory management <https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management.html>`_
