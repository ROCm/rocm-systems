.. meta::
  :description: Using range replay with rocprofv3 to collect multiple counter groups over a marked phase in a single application run
  :keywords: rocprofv3, range replay, range-host, replay-mode, kernel replay, application replay, multi-pass counters, MPI, HPC

.. _using-range-replay-rocprofv3:

================================================
Using range replay with rocprofv3
================================================

Range replay is a GPU profiling technique that runs a marked phase of the application, such as a
time step, a solver iteration, or a training step, several times inside one run, restoring memory
between runs, so that each run can collect a different group of hardware counters over the whole
phase. :ref:`Kernel replay <using-kernel-replay-rocprofv3>` does the same for one kernel launch,
and application replay does it by running the whole application again.

Here are the benefits of using range replay:

- Collect several counter groups over a phase whose kernels feed each other
- Take one memory snapshot for the phase instead of one for every kernel launch in it
- Keep the copies, streams, and host computation of the phase in every pass, because the
  application's own code runs again
- Pay for application startup, input, and batch queue time once
- Choose what is repeated: you mark the phase, register the host memory to restore, and keep
  once-only work out of the repeats. A custom tool also chooses the pass count and what each pass
  collects

To try out range replay, you mark the phase in the application's source, then use the ``rocprofv3``
command-line tool, as described on this page, or the ROCprofiler-SDK library, as described in
:ref:`using-range-replay`.

.. warning::

   Range replay is **experimental**. Pass ``--kernel-replay-beta-enabled`` with
   ``--replay-mode range-host``. The flags and the SDK header
   ``rocprofiler-sdk/experimental/range_replay.h`` can change.

Why range replay is needed
==========================

A GPU can count only a limited number of hardware events during one execution of a kernel, so
collecting more counters than fit means running the work more than once.
:ref:`Kernel replay <using-kernel-replay-rocprofv3>` repeats one kernel launch at a time. That fits
a single kernel. It fits a phase less well, for two reasons:

* Every replayed launch pays for a snapshot of the GPU's device memory. A phase of a hundred
  launches pays a hundred times.
* The kernels of a phase feed each other. Kernel replay measures each kernel on its own, between
  the kernels around it. It does not repeat the phase as a whole, with its copies and host steps.

.. figure:: /data/range_replay_overview.png
   :alt: Timelines of kernel replay, where each of three kernels is saved, run, restored, and run again, and range replay, where one save is followed by two passes over all three kernels
   :width: 100%

   Kernel replay takes a snapshot for each kernel launch. Range replay takes one snapshot for the
   phase and runs the phase once per counter group.

How range replay works
======================

.. figure:: /data/range_replay_one_range.png
   :alt: The application's code between the begin macro and the end call on the left, and the order of events on the right: save, pass 0, restore and jump back, pass 1, continue
   :width: 100%

   One marked phase with two ``--pmc`` groups. Each run of the phase is a *pass*, numbered from 0.

For each phase you mark:

#. At the begin marker, the profiler saves a copy of every GPU's device memory, and of the host
   memory you registered. This copy is the *snapshot*.
#. Your code runs. This is pass 0, and it collects the first ``--pmc`` group.
#. At the end call, the profiler restores the snapshot and execution jumps back to the begin
   marker. Your code runs again and collects the next group. This repeats once per group.
#. After the last pass, the end call returns. The application continues with the results of that
   pass.

Three things to know before you start:

* **The application's source changes.** Two lines mark the phase, and the code between them has to
  follow a few rules, because execution jumps backward over it. See `Defining a range`_.
* **Only some memory is restored.** Device buffers from ``hipMalloc``, global ``__device__``
  variables, and host memory you register are. Files, sockets, and other host state are not. See
  `What memory is restored`_.
* **A phase that can't be repeated safely runs once.** The application's results are unchanged, and
  the extra counter groups are not collected. See `When a range is declined`_.

.. _range-replay-rocprofv3-customizing:

Customizing range replay
========================

Range replay is a service of ROCprofiler-SDK, and ``rocprofv3`` is one tool that uses it. The
application chooses what a phase is. The tool chooses what the passes are for. The following table
lists the choices, what ``rocprofv3`` offers for each, and what your own tool can do with
:ref:`using-range-replay`.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - What you choose
     - In the application, or with ``rocprofv3``
     - With your own tool
   * - Which code is repeated
     - The code between ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`` and
       ``rocprofiler_range_replay_end``
     - The same markers. The tool can also leave a phase alone, by its ``range_id``
   * - Which host memory is restored
     - The regions the application registers with ``rocprofiler_range_replay_host_track_memory``
     - The same
   * - Which work happens once
     - The application checks ``rocprofiler_range_replay_get_host_pass``
     - The same
   * - How many passes
     - One per ``--pmc`` group
     - Any number, chosen for each phase
   * - When to stop
     - After the last group
     - After any pass, for example when a measurement has converged
   * - What each pass collects
     - One counter group per pass
     - Any service the tool can start or stop for a pass
   * - Whether a phase is repeated
     - ``roctxProfilerPause`` before the phase, or one ``--pmc`` group
     - A pass count of 1
   * - What happens after a decline
     - The first group is reported, and the others aren't
     - The tool reads the reason and decides
   * - Output
     - JSON, CSV, or rocpd
     - Whatever the tool writes

Range replay availability and configuration
===========================================

To use range replay, add ``--replay-mode range-host`` and ``--kernel-replay-beta-enabled`` to a
``rocprofv3`` command that collects counters:

.. code-block:: bash

   rocprofv3 --pmc <group 1> --pmc <group 2> \
             --replay-mode range-host --kernel-replay-beta-enabled -- <application_path>

The number of passes is the number of ``--pmc`` groups. One group asks for one pass, and the phase
runs once with no snapshot. ``--att`` (:ref:`using-thread-trace`), PC sampling
(:ref:`using-pc-sampling`), and ``--spm`` (:ref:`using-spm`) are rejected with range replay, as
they are with kernel replay. See `Using range replay with thread trace, SPM, and PC sampling`_.

To check the counters the GPU supports, use:

.. code-block:: bash

   rocprofv3 --list-avail

CLI options
-----------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Option
     - Description
   * - ``--replay-mode range-host``
     - Repeats each phase the application marks with ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN``, once
       per counter group, in one run of the application.
   * - ``--replay-mode range``
     - Treats an outermost ROCTx range as the phase. In this version the phase is **not** repeated:
       it runs once and only the first counter group is collected. See the note that follows.
   * - ``--kernel-replay-beta-enabled``
     - Acknowledges that replay is experimental. Required with both modes.
   * - ``--pmc <counters>``
     - One counter group. Repeat the option for each group. The number of groups is the number of
       passes.
   * - ``--output-format``
     - ``json``, ``csv``, or ``rocpd`` (default). JSON carries the pass number of every record. See
       `rocprofv3 output files`_.

.. note::

   ``--replay-mode range`` was designed to repeat a phase marked with ``roctxRangePush`` and
   ``roctxRangePop`` by submitting the recorded kernel launches again, with no change to the
   application beyond the markers. The SDK in this version does not submit recorded launches
   again. A phase opened this way runs once, and ``rocprofv3`` doesn't print a warning. Use
   ``--replay-mode range-host``.

Defining a range
================

To mark the phase, open it with ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`` and close it with
``rocprofiler_range_replay_end``, in the same function and on the same thread:

.. code-block:: cpp

   #include <rocprofiler-sdk/experimental/range_replay.h>

   #include <setjmp.h>

   rocprofiler_status_t status = ROCPROFILER_STATUS_SUCCESS;
   hipDeviceSynchronize();
   ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(1, status);

   time_step();                      // the phase: this code runs once per counter group

   hipDeviceSynchronize();
   rocprofiler_range_replay_end();   // jumps back for each extra group, then returns

In the preceding code, ``1`` is an identifier you choose for the range, and ``status`` receives the
result of opening it. Here are the rules for the code between the two calls. The complete list is
under :ref:`range-replay-host-contract`.

- Wait for all GPU work before the begin marker, and before the end call on every pass.
  ``hipDeviceSynchronize`` on each device the phase uses is the usual call.
- Don't keep a C++ object with a destructor alive across the end call. Put such objects in a
  function the phase calls, or in a nested block that closes before the end call.
- Register host memory the phase reads and writes with
  ``rocprofiler_range_replay_host_track_memory(ptr, size)`` before the begin marker, so it is
  restored with the device memory.
- Keep work that must happen once, such as writing a file, on pass 0.
  ``rocprofiler_range_replay_get_host_pass`` returns the current pass.
- Don't let another thread launch kernels or copy into device memory while the phase is open.
- Launch every kernel of the phase once before the measured phase. HIP loads a module on the first
  launch of one of its kernels, and a library might allocate on first use.

Ranges are per thread and don't nest.

Example: A two-kernel phase using HIP
=====================================

The following example demonstrates range replay on a HIP application, ``range_demo.cpp``, whose
phase is two kernels that feed each other.

**Key steps:**

1. Allocate three device buffers with ``hipMalloc`` and copy the inputs to the GPU.

2. Run the phase once as a warmup, then reset ``y``.

3. Mark the phase. Inside it, ``saxpy`` updates ``y`` in place, and ``vecAdd`` reads the ``y`` that
   ``saxpy`` wrote.

4. Copy ``z`` back to the host and print the first element.

.. code-block:: cpp

   #include <hip/hip_runtime.h>
   #include <rocprofiler-sdk/experimental/range_replay.h>

   #include <setjmp.h>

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

   // y = alpha * x + y, in place
   __global__ void
   saxpy(float alpha, const float* x, float* y, int n)
   {
       const int stride = blockDim.x * gridDim.x;
       for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
           y[i] = alpha * x[i] + y[i];
   }

   // c = a + b
   __global__ void
   vecAdd(const float* a, const float* b, float* c, int n)
   {
       const int stride = blockDim.x * gridDim.x;
       for(int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += stride)
           c[i] = a[i] + b[i];
   }

   // The phase: vecAdd reads the y that saxpy wrote.
   static void
   phase(const float* x, float* y, float* z, int n)
   {
       saxpy<<<512, 512>>>(2.0f, x, y, n);  // y = 2 * x + y
       vecAdd<<<1024, 1024>>>(x, y, z, n);  // z = x + y
   }

   int
   main()
   {
       const int          n     = 1 << 20;
       const size_t       bytes = n * sizeof(float);
       std::vector<float> host_x(n, 1.0f), host_y(n, 2.0f), host_z(n, 0.0f);
       float *            x = nullptr, *y = nullptr, *z = nullptr;

       HIP_CHECK(hipMalloc(&x, bytes));
       HIP_CHECK(hipMalloc(&y, bytes));
       HIP_CHECK(hipMalloc(&z, bytes));
       HIP_CHECK(hipMemcpy(x, host_x.data(), bytes, hipMemcpyHostToDevice));
       HIP_CHECK(hipMemcpy(y, host_y.data(), bytes, hipMemcpyHostToDevice));

       // Warmup, so that the kernels are loaded before the measured phase.
       phase(x, y, z, n);
       HIP_CHECK(hipMemcpy(y, host_y.data(), bytes, hipMemcpyHostToDevice));
       HIP_CHECK(hipDeviceSynchronize());

       rocprofiler_status_t status = ROCPROFILER_STATUS_SUCCESS;
       ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(1, status);

       phase(x, y, z, n);

       HIP_CHECK(hipDeviceSynchronize());
       rocprofiler_range_replay_end();

       HIP_CHECK(hipMemcpy(host_z.data(), z, bytes, hipMemcpyDeviceToHost));
       printf("z[0] = %.1f (expected 5.0)\n", host_z[0]);

       HIP_CHECK(hipFree(x));
       HIP_CHECK(hipFree(y));
       HIP_CHECK(hipFree(z));
       return 0;
   }

In the preceding code, ``host_x``, ``host_y``, and ``host_z`` are created before the begin marker
and destroyed after the end call, so no object with a destructor is created inside the phase.

Building the HIP application
----------------------------

To compile the application and link it with ROCprofiler-SDK, use:

.. code-block:: bash

   hipcc -O2 range_demo.cpp -o range_demo -I/opt/rocm/include -L/opt/rocm/lib -lrocprofiler-sdk

Profiling the application with rocprofv3
----------------------------------------

To collect two counter groups over the phase in one run, use:

.. code-block:: bash

   rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
             --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
             --replay-mode range-host --kernel-replay-beta-enabled \
             --output-format json csv -d range_out -o demo -- ./range_demo

Upon execution, ``rocprofv3`` generates one set of files for both groups under ``range_out/``,
such as:

- demo_results.json
- demo_counter_collection.csv

The application's last line prints ``z[0]`` next to the value that one run of the phase leaves
there, ``5.0``. The phase runs twice, and ``z`` still has to hold the result of one run of it.
Without the restore between passes, the second ``saxpy`` would start from the ``y`` the first one
wrote, and ``z[0]`` would be ``7.0``. The line is not shown here, because this example has not
been run on a GPU.

Reading the results
-------------------

The JSON file has one counter record for each kernel launch in each pass, and each record carries
``replay_pass``. The following script, ``show_passes.py``, prints one line per record:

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

   python3 show_passes.py range_out/demo_results.json SQ_WAVES SQ_INSTS_VALU

Here is the layout of the output for the measured phase, without the warmup launches:

.. code-block:: text

   dispatch  kernel    pass        SQ_WAVES   SQ_INSTS_VALU
        ...  saxpy        0             ...             ...
        ...  vecAdd       0             ...             ...
        ...  saxpy        1             ...             ...
        ...  vecAdd       1             ...             ...

.. note::

   The preceding output shows the layout only. This example has not been run on a GPU, so the page
   gives no counter values for it.

In the preceding output:

* **Each pass has its own launches.** Unlike kernel replay, the passes of a phase don't share a
  dispatch ID, because the application's code launched each kernel again. ``replay_pass`` tells
  the passes apart, and the order of the launches within a pass matches the order in the code.
* **Pass 0 is the application's own run** of the phase and collects the first ``--pmc`` group.
  Pass 1 collects the second.
* **A counter repeated in every group** should agree between passes for the same kernel. Compare
  it before you trust the counters that differ between groups.

rocprofv3 output files
======================

One run writes one directory. There is no ``pass_n/`` directory per group. That layout belongs to
application replay.

JSON
   Counter records include ``replay_pass`` (0-based). Pass 0 is the application's run and the first
   ``--pmc`` group. Each execution of a kernel is its own dispatch, so ``dispatch_id`` is not shared
   across passes.

CSV
   ``counter_collection.csv`` has no ``Replay_Pass`` column. When each group names different
   counters, the counter name identifies the group. When the same counter appears in more than one
   group, use ``--output-format json``.

rocpd
   The default format. See :ref:`using-rocpd-output-format`.

A phase that is declined still produces pass 0, and the extra groups are absent. ``rocprofv3``
doesn't write the reason into the counter file. A custom tool reads it from the ``CLOSE`` callback
(:ref:`using-range-replay`).

Comparing the replay modes
==========================

.. list-table::
   :header-rows: 1
   :widths: 20 26 28 26

   * - ``--replay-mode``
     - What runs again
     - Memory
     - Change to the application
   * - ``application`` (default)
     - The whole process, once per group
     - Not copied. Each run is a new process
     - None
   * - ``kernel``
     - One kernel launch
     - That GPU's device memory, restored between passes
     - None
   * - ``range-host``
     - Your code between the markers
     - Every GPU's device memory, plus host memory you register
     - Two lines that mark the phase, and the rules under `Defining a range`_

When to use range replay
========================

Use range replay when:

* The unit you want to measure is a phase, not one kernel: its kernels read each other's output,
  or it includes copies, several streams, or host steps.
* The phase has many kernel launches, so a snapshot per launch would cost more than the kernels.
* Running the application again is the expensive part, and you can add two lines to its source.

Use :ref:`kernel replay <using-kernel-replay-rocprofv3>` when the unit you care about is one kernel
launch, or when you can't change the application.

Use application replay when the phase communicates with another process, when the code of the
phase can't follow the rules under `Defining a range`_, or when you want each group in a new
process.

Using range replay with MPI
===========================

Range replay is a per-process feature. Put ``rocprofv3`` inside the launcher, as for any other
``rocprofv3`` run (:ref:`using-rocprofv3-with-mpi`):

.. code-block:: bash

   srun -n 8 rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
                       --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
                       --replay-mode range-host --kernel-replay-beta-enabled -- <application_path>

Keep communication with other ranks outside the phase. A rank that jumps back into a send, a
receive, or a collective waits for a peer that has already moved on. Mark the computation between
two communication steps. When the phase can't be separated from the communication, use application
replay, so that every rank runs again.

.. _range-replay-rocprofv3-services:

Using range replay with thread trace, SPM, and PC sampling
==========================================================

``rocprofv3`` uses range replay for counter groups only. Thread trace, SPM, and PC sampling stay on
for a whole run, so with range replay they would report every kernel of the phase once per pass.
``rocprofv3`` rejects the combination. Collect them in a second run of the same application,
without the replay options:

.. code-block:: bash

   # Run 1: counter groups over the phase
   rocprofv3 --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
             --pmc SQ_WAVES SQ_INSTS_VALU GRBM_GUI_ACTIVE \
             --replay-mode range-host --kernel-replay-beta-enabled \
             --output-format json -d counters -- <application_path>

   # Run 2: thread trace of one kernel of the phase
   rocprofv3 --att --kernel-include-regex <kernel_name> -d trace -- <application_path>

The markers can stay in the application for the second run. Without a replay mode, the phase runs
once.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Service
     - With ``rocprofv3 --replay-mode range-host``
     - In your own tool
   * - Counters (``--pmc``)
     - One group per pass
     - Can be started or stopped for a pass
   * - Thread trace (:ref:`using-thread-trace`)
     - Rejected. Use a separate run
     - Uses the same per-pass control as under kernel replay. Not tested with range replay in this
       version
   * - SPM (:ref:`using-spm`)
     - Rejected. Use a separate run
     - Uses the same per-pass control as under kernel replay. Not tested with range replay in this
       version
   * - PC sampling (:ref:`using-pc-sampling`)
     - Rejected. Use a separate run
     - Collected for the whole GPU. Doesn't follow per-pass control

What memory is restored
=======================

Before each pass after the first, range replay restores:

* Coarse-grained device allocations, such as buffers from ``hipMalloc``, on every GPU.
* Module-scope ``__device__`` and ``__constant__`` variables.
* Host regions registered with ``rocprofiler_range_replay_host_track_memory``.

It leaves these as the previous pass wrote them:

* Unified memory, managed memory, and ``hipMallocAsync`` pools.
* Fine-grained device memory.
* Host memory you didn't register, files, sockets, the state of random-number generators, and the
  clock.

The last pass is your code as well, so there is no restore after it. Register a host region while
no range is open, and it is captured when the next range on that thread opens. Register it during
pass 0, and it is captured at the call. Registrations during later passes are ignored.

`HIP memory management <https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management.html>`_
describes the allocation kinds. The device snapshot is the one kernel replay uses:
:ref:`kernel-replay-memory-snapshot`.

When a range is declined
========================

Range replay declines a phase it can't repeat safely. The phase runs once, the application's
results are unchanged, and the extra counter groups are not collected. This happens when:

* Another thread launches kernels or copies into device memory while the phase is open.
* GPU work is still running at the begin marker, or at the end of a pass, when the wait for it
  times out. The wait is 60 seconds by default, and
  ``ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS`` changes it.
* The phase leaks a device allocation, or frees a buffer that existed before the phase. Balanced
  ``hipMalloc`` and ``hipFree`` pairs inside the phase are accepted.
* A module is unloaded inside the phase.
* The phase was not opened with ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN``.
* The snapshot can't be allocated.

:ref:`range-replay-soundness` explains each case and lists the status a custom tool reads.

.. _range-replay-rocprofv3-advanced:

Configuration and overheads
===========================

This part is reference material: the complete rules for the code in a phase, how the pass count is
chosen, how to check that the passes match, and what range replay costs.

.. _range-replay-host-contract:

The host-replay contract
------------------------

``siglongjmp`` restores registers and the stack pointer. It does not run C++ destructors. The code
between ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`` and ``rocprofiler_range_replay_end`` has to follow
these rules. :ref:`range-replay-host` is the same contract with the SDK calls named.

#. Same thread, same function. The frame that expanded the macro is still live at ``end``.
#. No C++ object with a destructor is live across the jump. Put those objects in a nested block
   that ends before ``end``, or in a function the phase calls.
#. A local of that function which the phase modifies is ``volatile``, or it is set again inside
   the phase. A counter declared inside the phase is fine.
#. Host memory the phase reads and writes is registered with
   ``rocprofiler_range_replay_host_track_memory``. Unregistered host memory, files, sockets, and
   random-number state are left as they are.
#. Before ``begin``, and before ``end`` on every pass, wait for all GPU work on every GPU the
   phase uses. That includes async copies and non-compute queues. ``hipDeviceSynchronize`` on each
   of those devices is the usual call. The SDK fences the compute queues of every GPU, not only the
   ones the phase uses; it does not wait for a copy it does not track. A fence waits at most
   ``ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS`` milliseconds in total, 60 seconds by default,
   and the phase is then declined with ``CONCURRENT_DISPATCH`` while the application keeps
   running. A lower value, for example ``ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS=1000``,
   turns a long kernel on another stream or GPU into a quick decline.
#. No other thread submits GPU work or copies into device memory while the phase is open.
#. ``hipMalloc`` / ``hipFree`` pairs inside the phase are balanced. ``hipMallocAsync`` caches
   across frees and is not a balanced pair.
#. Once-only work stays on pass 0. ``rocprofiler_range_replay_get_host_pass`` returns 0 during the
   application's run and 1, 2, ... during the extra passes.

Pass count on more than one GPU
-------------------------------

A range has one pass count, chosen when it opens, before any kernel in it has launched. ``rocprofv3`` uses
the widest counter-group list any GPU was given. Kernel replay can shorten the count per GPU.
Range replay cannot. Give every GPU in the phase the same groups. A GPU with a shorter list
repeats an earlier group on the extra passes.

``--selected-regions``
----------------------

The pass count is fixed when the range opens. A range opened while ``roctxProfilerPause`` has
stopped counter collection asks for one pass and is not replayed. Kernel replay makes this decision
per dispatch; range replay makes it once, at the marker. See :ref:`using-rocprofiler-sdk-roctx`.

Checking that the passes match
------------------------------

``ROCPROF_RANGE_REPLAY_VERIFY=1`` hashes device memory and registered host memory after pass 0 and
after the last pass. A custom tool reads ``divergence_count`` on ``CLOSE``.
A non-zero count means some region differed, so the passes did not see the same inputs.

The check is byte-exact. Kernels that use floating-point atomics, or reductions whose order follows
wave scheduling, can differ with identical inputs. Validate the phase with deterministic kernels,
then turn the variable off. It costs an extra read of the snapshot. :ref:`range-replay-soundness`
covers what a zero count does and does not prove.

Cost
----

Kernel replay pays one snapshot per replayed kernel launch. Range replay pays one per phase, so
the saving grows with the number of launches in the phase.

Range replay pays one snapshot of every GPU, held until the range closes, and one restore of that
snapshot plus a copy of each registered host region per extra pass. The passes themselves run at
the application's speed.

Shrink the phase until the snapshot is small next to the phase's runtime. Pools the phase does not
touch are still copied if they are tracked coarse-grained allocations on that GPU.

Clocks and caches
-----------------

The tool does not pin clocks and does not flush L1 or L2 between passes. A later pass can hit in a
cache the previous pass filled. Pin a performance level when you compare groups. See
:ref:`gpu-performance-level`.

Several GPUs
------------

Range replay restores every GPU's tracked device memory, and the phase's own thread can launch to
all of them, as long as no other thread does.

What this command line does not expose
--------------------------------------

``rocprofv3`` does not offer early exit, a pass count that differs from the number of counter
groups, or a different service on each pass. A tool that needs those, or that needs the reason a
phase was declined, uses :ref:`using-range-replay`. `Customizing range replay`_ lists the choices.

Troubleshooting
===============

Only the first counter group appears in the output
   The phase ran once. Here are the possible causes:

   * The command used ``--replay-mode range``, which doesn't repeat the phase in this version. Use
     ``--replay-mode range-host`` and mark the phase with ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN``.
   * The phase was declined. See `When a range is declined`_.
   * Counter collection was paused when the phase opened. See the ``--selected-regions`` section.

``rocprofv3`` rejects the command line
   Both range modes need ``--kernel-replay-beta-enabled`` and at least one counter group.
   ``--att``, PC sampling, and ``--spm`` can't be combined with them.

The application crashes or hangs after the first pass
   Execution jumped back over code that doesn't follow the rules: an object with a destructor that
   is alive across the end call, a local variable the phase modified, or communication with
   another process inside the phase. See :ref:`range-replay-host-contract`.

A repeated counter differs between passes
   The passes didn't start from the same memory. Check for host memory the phase changes but
   didn't register, and for memory the snapshot doesn't restore. See `What memory is restored`_
   and the ``ROCPROF_RANGE_REPLAY_VERIFY`` check under `Checking that the passes match`_.

See also
========

* :ref:`kernel-counter-collection`: counter collection, application replay, and input files
* :ref:`using-kernel-replay-rocprofv3`: one dispatch in process
* :ref:`using-range-replay`: the same service from a custom tool
* :ref:`using-thread-trace`, :ref:`using-spm`, :ref:`using-pc-sampling`: the services to collect in
  a separate run
* :ref:`range-replay-sdk-api`: payload and operations
* :ref:`range-replay-conceptual`: the mechanism
* :ref:`range-replay-host`: host replay implementation and tests
* :ref:`range-replay-soundness`: decline rules
* :ref:`range-replay-performance`: the cost model and the info-log lines
* :ref:`kernel-replay-memory-snapshot`: which allocations are copied
* :ref:`using-rocprofiler-sdk-roctx`: ``roctxRangePush`` and pause/resume
* :ref:`gpu-performance-level`: pinning clocks
* `HIP memory management <https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management.html>`_
