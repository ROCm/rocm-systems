.. meta::
   :description: Dynamic process attachment in ROCm Compute Profiler
   :keywords: ROCm Compute Profiler, Attach, Detach, Dynamic process attachment

***********************************************************
Dynamic process attachment in ROCm Compute Profiler
***********************************************************

Dynamic process attachment in ROCm Compute Profiler allows coupling with a workload process, without controlling its start or end. The application can already be running before the profiler application is invoked. The profiler simply attaches to the process, collects the required counters, and then detaches without altering the lifecycle of the workload.

You can also attach from the host to a process that runs in a container.

A specific attach is not repeatable, and it can only collect the set of counters that the hardware is capable of capturing in a single run. As such, in the current implementation, you must specify a subset of counter groups that can be collected within one run. This can be done either by using the ``--block`` option (for example, --block 3.1.1 5.1.1) or by providing a predefined set through the use of single pass counter collection ``--set``.

Detachment can be achieved in two ways:

a) By setting the ``--attach-duration-msec`` parameter to a specific duration (in milliseconds). In this case, the detachment occurs automatically after the specified time has elapsed since the profiling session started.
b) By pressing the Enter key after a successful attach within the same profiling terminal session. Upon a successful attach, a confirmation message is displayed in the terminal log of the workload process.

Profiling options
=================
For using live attach and detach the configuration needed are:

* ``--attach-pid``: The process ID of the workload. When you attach from the host to a process in a container, use the process ID that the host shows.
* ``--attach-duration-msec``: (Optional) This is for setting up the synchronized detach, and is optional. Its unit is in milliseconds. When setting up, the detach will happen after this time has elapsed since the profiling session started. For example, setting it to 60000 yields 1 minute.

**Sample command:**

.. code-block:: shell

   $ rocprof-compute profile -n try_live_attach_detach -b 3.1.1 5.1.1 -VVV --attach-pid <process id of workload>

   $ rocprof-compute profile -n try_live_attach_detach --set launch_stats -VVV --attach-pid <process id of workload>

   $ rocprof-compute profile -n try_live_attach_detach -b 3.1.1 5.1.1 -VVV --attach-pid <process id of workload> --attach-duration-msec <time before detach>

   $ rocprof-compute profile -n try_live_attach_detach --set launch_stats -VVV --attach-pid <process id of workload> --attach-duration-msec <time before detach>

Analysis options
================

The analyze options for Dynamic process attachment are completely compatible with other non-Dynamic process attachment options.

.. note::

  * To enable Dynamic process attachment, you need ROCm 7.1 or later, which includes the supported versions of :doc:`ROCprofiler-SDK <rocprofiler-sdk:index>` and ``rocprofiler-register``.
  * The process to attach to must run as the same user as ROCm Compute Profiler. For a process in a container, run the container as that user.
  * On many Linux systems, a process can only trace its own child processes. To attach, first run ``sudo sysctl kernel.yama.ptrace_scope=0``. This setting lets processes trace any process of the same user on the whole system.
  * To make the Dynamic process attachment feature work, you must use ``--block`` or ``--set`` to limit the number of counter input files to ensure single application run. You can also use "--iteration-multiplexing" to ensure single application run.
  * An attach allows a single run, so counters and ``--pc-sampling`` cannot be combined.
  * You can attach to the same process more than once. Every attach must use the same counters (``--block`` or ``--set``), the same kernel filters (``--kernel``, ``--kernel-iteration-range``) and the same PC sampling settings. To profile other counters, restart the process. For more about this restriction, see `Reattaching to the same process <https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3-process-attachment.html#reattaching-to-the-same-process>`_ in the ROCprofiler-SDK documentation.
  * An attach also profiles the child processes of the process. Child processes that start after the attach are not profiled.
  * Due to the limitation of ROCprofiler-SDK, the attach can now only happen before Heterogeneous System Architecture (HSA) initialization. HSA initialization happens before the execution of the first HIP kernel call. It only happens once to save all the kernels' function signature, such as the function name and other launch parameters. Attaching after this stage misses all crucial information of the HIP kernel and makes it impossible to store the output. This limitation will be solved in later releases of ROCprofiler-SDK.
