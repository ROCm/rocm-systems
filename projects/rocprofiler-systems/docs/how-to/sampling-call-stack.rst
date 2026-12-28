.. meta::
   :description: ROCm Systems Profiler call stack sampling documentation and reference
   :keywords: rocprofiler-systems,rocprofsys, ROCm, profiler, sampling, call stack, tracking, visualization, tool, Instinct, accelerator, AMD

****************************************************
Sampling the call stack
****************************************************

`ROCm Systems Profiler <https://github.com/ROCm/rocm-systems/tree/develop/projects/rocprofiler-systems>`_
can use call-stack sampling with ``rocprof-sys-run`` or with the ``rocprof-sys-sample``
executable. For sampling without instrumentation use ``rocprof-sys-sample``, as shown
in the examples below. To enable sampling with the experimental ``rocsys``,
see :doc:`using-rocsys`.

For example, all of the following commands are effectively equivalent:

* Binary rewrite with only the instrumentation necessary to start and stop sampling

  .. code-block:: shell

     rocprof-sys-instrument -M sampling -o foo.inst -- foo
     rocprof-sys-run -- ./foo.inst

* Runtime instrumentation with only the instrumentation necessary to start and stop sampling

  .. code-block:: shell

     rocprof-sys-instrument -M sampling -- foo

* No instrumentation required

  .. code-block:: shell

     rocprof-sys-sample -- foo

.. note::

   Set ``ROCPROFSYS_USE_SAMPLING=ON`` to activate call-stack sampling when executing an instrumented binary.

All ``rocprof-sys-instrument -M sampling`` (subsequently referred to as "instrumented-sampling")
does is wrap the ``main`` of the executable with initialization
before ``main`` starts and finalization after ``main`` ends.
This can be accomplished without instrumentation through a ``LD_PRELOAD``
of a library containing a dynamic symbol wrapper around ``__libc_start_main``.

The use of ``rocprof-sys-sample`` is **recommended** over
``rocprof-sys-instrument -M sampling`` when binary instrumentation
is not necessary. This is for a number of reasons:

* ``rocprof-sys-sample`` provides command-line options for controlling the ROCm Systems Profiler feature set instead of
  requiring configuration files or environment variables
* Despite the fact that instrumented-sampling only requires inserting snippets
  around one function (``main``), Dyninst
  does not have a feature for specifying that parsing and processing all the
  other symbols in the binary is unnecessary.
  In the best-case scenario when the target binary is relatively small,
  instrumented-sampling has a slightly slower launch time,
  but in the worst case scenarios it requires a significant amount of time and memory to launch.
* ``rocprof-sys-sample`` is fully compatible with MPI. For example,
  the command ``mpirun -n 2 rocprof-sys-sample -- foo`` is valid,
  whereas ``mpirun -n 2 rocprof-sys-instrument -M sampling -- foo``
  is incompatible with some MPI distributions (particularly OpenMPI). This is because
  MPI prohibits forking within an MPI rank.

  * When MPI and binary instrumentation are both involved, two steps are required:
    performing a binary rewrite of the executable and then using the instrumented executable
    in lieu of the original executable. ``rocprof-sys-sample`` is therefore much easier to use with MPI.

The rocprof-sys-sample executable
========================================

View the help menu of ``rocprof-sys-sample`` with the ``-h`` / ``--help`` option. Without
a value, ``--help`` prints a short quick-start. Use ``--help=<topic>`` to list the options of a single
topic and ``--help=all`` to list every option (including all of the ``--use-*`` and ``--sampling-*``
options that correspond to ``ROCPROFSYS_*`` settings):

.. code-block:: shell-session

   $ rocprof-sys-sample --help

   Usage: rocprof-sys-sample [OPTIONS] -- <command> [args...]

   QUICK START
     --preset=NAME          Load a profiling preset
     --list-presets         Show all available presets
     --explain=NAME         Show detailed info about a preset

   DOMAIN FLAGS (composable with presets)
     --gpu[=metrics]        GPU metrics (temp, power, busy, mem_usage)
     --rocm[=domains]       ROCm API tracing (hip, kernel, memory, hsa)
     --cpu[=hz]             CPU call-stack sampling (default 100 Hz)
     --parallel[=runtimes]  Parallel runtimes (mpi, openmp, kokkos, rccl)

   COMMON OPTIONS
     -o, --output PATH      Output directory
     -T, --trace            Enable/disable Perfetto tracing
     -P, --profile          Enable/disable call-stack profiling
     --export-config[=FILE] Export resolved config as JSON
     -v, --verbose          Increase verbosity

   HELP TOPICS (use --help=<topic> for details)

     Group topics:
       all          Full help output (all options)
       preset       Preset, domain, and export options
       general      General options (output, trace, profile)
       tracing      Tracing-specific options
       profiling    Profile output format options
       output       Output format selection (pftrace/rocpd/json/text)
       sampling     Sampling frequency and timer options
       process      Host/device process sampling options
       counters     Hardware counter options (CPU/GPU events)
       backend      Backend options (include/exclude)
       debug        Debug, logging, and verbosity options
       misc         Miscellaneous options

     Domain topics:
       gpu          GPU metrics, device sampling, GPU counters
       cpu          CPU sampling, timers, CPU counters
       rocm         ROCm API tracing options
       parallel     MPI, OpenMP, Kokkos, RCCL options

   EXAMPLES
     rocprof-sys-sample --preset=balanced -- ./myapp
     rocprof-sys-sample --preset=trace-hpc --rocm -- ./hpc_app
     rocprof-sys-sample --gpu=temp,power --cpu=50 -- ./myapp

.. dropdown:: ``rocprof-sys-sample --help=general``

   .. code-block:: shell-session

      rocprof-sys-sample --help=general

          [GENERAL OPTIONS]  These are options which are ubiquitously applied

          -c, --config                   Configuration file (min: 1, dtype: filepath)
          -o, --output                   Output path. Accepts 1-2 parameters corresponding to the output path and the output
                                         prefix (min: 1, dtype: path [prefix])
          -T, --trace                    Generate a detailed trace (perfetto output). See also --output-format. (max: 1, dtype:
                                         bool)
          -P, --profile                  Generate a call-stack-based profile (conflicts with --flat-profile). See also
                                         --output-format. (max: 1, dtype: bool)
          -F, --flat-profile             Generate a flat profile (conflicts with --profile) (max: 1, dtype: bool)
          -H, --host                     Enable sampling host-based metrics for the process. E.g. CPU frequency, memory usage,
                                         etc. (max: 1, dtype: bool)
          -D, --device                   Enable sampling device-based metrics for the process. E.g. GPU temperature, memory usage,
                                         etc. (max: 1, dtype: bool)
          -w, --wait                     This option is a combination of '--trace-wait' and '--sampling-wait'. See the
                                         descriptions for those two options. (count: 1, dtype: seconds)
          -d, --duration                 This option is a combination of '--trace-duration' and '--sampling-duration'. See the
                                         descriptions for those two options. (count: 1, dtype: seconds)
          --periods                      Similar to specifying delay and/or duration except in the form <DELAY>:<DURATION> or
                                         <DELAY>:<DURATION>:<REPEAT> (min: 1, dtype: period-spec(s))
          --rank-filter-id               Sets the name of environment variable to read rank from for MPI output filtering (max: 1,
                                         dtype: string)
          --rank-filter-output           Ranks for which file output is generated. Values should be separated by commas and can be
                                         explicit or ranges, e.g. 0,1,5-8. An empty value enables output for all ranks (max: 1,
                                         dtype: int and/or range)
          --rank-filter-logs             Ranks for which console output is generated. Values should be separated by commas and can
                                         be explicit or ranges, e.g. 0,1,5-8. An empty value enables output for all ranks (max: 1,
                                         dtype: int and/or range)


        See also (related topics):
          --help=preset
          --help=tracing
          --help=profiling

.. dropdown:: ``rocprof-sys-sample --help=sampling`` (abridged)

   .. code-block:: shell-session

      rocprof-sys-sample --help=sampling

          [GENERAL SAMPLING OPTIONS] General options for timer-based sampling per-thread

          -f, --sampling-freq            Set the default sampling frequency (number of interrupts per second) (count: 1, dtype:
                                         floating-point)
          -t, --tids                     Specify the default thread IDs for sampling, where 0 (zero) is the main thread and each
                                         thread created by the target application is assigned an atomically incrementing value.
                                         (min: 1, dtype: int and/or range)
          --sampling-wait                Set the default wait time (i.e. delay) before taking first sample (in seconds). This
                                         delay time is based on the clock of the sampler, i.e., a delay of 1 second for CPU-clock
                                         sampler may not equal 1 second of realtime (count: 1, dtype: seconds)
          --sampling-duration            Set the duration of the sampling (in seconds of realtime). I.e., it is possible
                                         (currently) to set a CPU-clock time delay that exceeds the real-time duration...
                                         resulting in zero samples being taken (count: 1, dtype: seconds)

          [SAMPLING TIMER OPTIONS] These options determine the heuristic for deciding when to take a sample

          --sample-cputime               Sample based on a CPU-clock timer (default). Accepts zero or more arguments:
                                             0. Enables sampling based on CPU-clock timer.
                                             1. Interrupts per second. E.g., 100 == sample every 10 milliseconds of CPU-time.
                                             2. Delay (in seconds of CPU-clock time). I.e., how long each thread should wait before taking first sample.
                                             3+ Thread IDs to target for sampling, starting at 0 (the main thread).
                                                May be specified as index or range, e.g., '0 2-4' will be interpreted as:
                                                   sample the main thread (0), do not sample the first child thread but sample the 2nd, 3rd, and 4th child threads (min: 0, dtype: [freq] [delay] [tids...])
          --sample-realtime              Sample based on a real-clock timer. Accepts zero or more arguments:
                                             0. Enables sampling based on real-clock timer.
                                             1. Interrupts per second. E.g., 100 == sample every 10 milliseconds of realtime.
                                             2. Delay (in seconds of real-clock time). I.e., how long each thread should wait before taking first sample.
                                             3+ Thread IDs to target for sampling, starting at 0 (the main thread).
                                                May be specified as index or range, e.g., '0 2-4' will be interpreted as:
                                                   sample the main thread (0), do not sample the first child thread but sample the 2nd, 3rd, and 4th child threads
                                                When sampling with a real-clock timer, please note that enabling this will cause threads which are typically "idle"
                                                to consume more resources since, while idle, the real-clock time increases (and therefore triggers taking samples)
                                                whereas the CPU-clock time does not. (min: 0, dtype: [freq] [delay] [tids...])
          --sample-overflow              Sample based on an overflow event. Accepts zero or more arguments:
                                             0. Enables sampling based on overflow.
                                             1. Overflow metric, e.g. PERF_COUNT_HW_INSTRUCTIONS
                                             2. Overflow value. E.g., if metric == PERF_COUNT_HW_INSTRUCTIONS, then 10000000 == sample every 10,000,000 instructions.
                                             3+ Thread IDs to target for sampling, starting at 0 (the main thread).
                                                May be specified as index or range, e.g., '0 2-4' will be interpreted as:
                                                   sample the main thread (0), do not sample the first child thread but sample the 2nd, 3rd, and 4th child threads (min: 0, dtype: [event] [freq] [tids...])

          ...

The ``-I`` / ``--include`` and ``-E`` / ``--exclude`` options accept the backends ``all``, ``amd-smi``,
``kokkosp``, ``mpip``, ``mutex-locks``, ``ompt``, ``rcclp``, ``rocm``, ``rw-locks`` and ``spin-locks``.
See ``--help=misc`` for ``--hsa-interrupt``, which sets ``HSA_ENABLE_INTERRUPT`` for
sampling with a real-clock timer on older ROCm versions.

The general syntax for separating ROCm Systems Profiler command-line arguments from the
following application arguments
is consistent with the LLVM style of using a stand-alone double hyphen (``--``).
All arguments preceding the double hyphen
are interpreted as belonging to ROCm Systems Profiler and all arguments following it
are interpreted as the
application and its arguments. The double hyphen is only necessary when passing
command-line arguments to a target
which also uses hyphens. For example, you can run ``rocprof-sys-sample ls``, but
to run ``ls -la``, use ``rocprof-sys-sample -- ls -la``.

:doc:`Configuring the ROCm Systems Profiler runtime options <./configuring-runtime-options>`
establishes the precedence of environment variable values over values specified
in the configuration files. This enables
you to configure the ROCm Systems Profiler runtime to your preferred default behavior
in a file such as ``~/.rocprofiler-systems.cfg`` and then easily override
those settings in the command line, for example, ``ROCPROFSYS_ENABLED=OFF rocprof-sys-sample -- foo``.
Similarly, the command-line arguments passed to ``rocprof-sys-sample`` take precedence
over environment variables.

All of the command-line options above correlate to one or more configuration
settings, for example, ``--cpu-events`` correlates to the ``ROCPROFSYS_PAPI_EVENTS`` configuration variable.
``rocprof-sys-sample`` processes the arguments and outputs a summary of its configuration
before running the target application.

The following snippets show the environment that ``rocprof-sys-sample`` prints before it
launches the application. The lines are sorted alphabetically. ``LD_LIBRARY_PATH``,
``ROCPROFSYS_ROOT`` and ``ROCPROFSYS_SCRIPT_PATH`` (and the library paths) depend on the
install location and are shown here for an installation in ``/opt/rocm``.

*  This snippet shows the environment updates when ``rocprof-sys-sample`` is invoked with no options:

   .. code-block:: shell

      $ rocprof-sys-sample -- ./parallel-overhead 30 4 100

      LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:/opt/rocm/llvm/lib
      LD_PRELOAD=/opt/rocm/lib/librocprof-sys-dl.so.1.11.0
      ROCPROFSYS_ROOT=/opt/rocm
      ROCPROFSYS_SCRIPT_PATH=/opt/rocm/libexec/rocprofiler-systems
      ROCPROFSYS_USE_SAMPLING=true

*  The next snippet shows the environment updates when ``rocprof-sys-sample`` enables
   profiling, tracing, device process-sampling, and does not enable host process-sampling:

   .. code-block:: shell

      $ rocprof-sys-sample -PTD -- ./parallel-overhead 30 4 100

      LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:/opt/rocm/llvm/lib
      LD_PRELOAD=/opt/rocm/lib/librocprof-sys-dl.so.1.11.0
      ROCPROFSYS_CPU_FREQ_ENABLED=false
      ROCPROFSYS_PROFILE=true
      ROCPROFSYS_ROOT=/opt/rocm
      ROCPROFSYS_SCRIPT_PATH=/opt/rocm/libexec/rocprofiler-systems
      ROCPROFSYS_TRACE=true
      ROCPROFSYS_USE_AMD_SMI=true
      ROCPROFSYS_USE_PROCESS_SAMPLING=true
      ROCPROFSYS_USE_SAMPLING=true

*  The next snippet shows the environment updates when ``rocprof-sys-sample`` enables
   profiling, tracing, device process-sampling, host process-sampling, and all the available backends:

   .. code-block:: shell

      $ rocprof-sys-sample -PTDH -I all -- ./parallel-overhead 30 4 100

      KOKKOS_TOOLS_LIBS=/opt/rocm/lib/librocprof-sys.so.1.11.0
      LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:/opt/rocm/llvm/lib
      LD_PRELOAD=/opt/rocm/lib/librocprof-sys-dl.so.1.11.0
      ROCPROFSYS_CPU_FREQ_ENABLED=true
      ROCPROFSYS_PROFILE=true
      ROCPROFSYS_ROOT=/opt/rocm
      ROCPROFSYS_SCRIPT_PATH=/opt/rocm/libexec/rocprofiler-systems
      ROCPROFSYS_TRACE=true
      ROCPROFSYS_TRACE_THREAD_LOCKS=true
      ROCPROFSYS_TRACE_THREAD_RW_LOCKS=true
      ROCPROFSYS_TRACE_THREAD_SPIN_LOCKS=true
      ROCPROFSYS_USE_AMD_SMI=true
      ROCPROFSYS_USE_KOKKOSP=true
      ROCPROFSYS_USE_MPIP=true
      ROCPROFSYS_USE_OMPT=true
      ROCPROFSYS_USE_PROCESS_SAMPLING=true
      ROCPROFSYS_USE_RCCLP=true
      ROCPROFSYS_USE_SAMPLING=true

*  The final snippet shows the environment updates when ``rocprof-sys-sample`` enables
   profiling, tracing, device process-sampling, and host process-sampling,
   sets the output path to ``rocprof-sys-output`` and the output prefix to ``%tag%``, and disables
   all the available backends:

   .. code-block:: shell

      $ rocprof-sys-sample -PTDH -E all -o rocprof-sys-output %tag% -- ./parallel-overhead 30 4 100

      LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:/opt/rocm/llvm/lib
      LD_PRELOAD=/opt/rocm/lib/librocprof-sys-dl.so.1.11.0
      ROCPROFSYS_CPU_FREQ_ENABLED=true
      ROCPROFSYS_OUTPUT_PATH=rocprof-sys-output
      ROCPROFSYS_OUTPUT_PREFIX=%tag%
      ROCPROFSYS_PROFILE=true
      ROCPROFSYS_ROOT=/opt/rocm
      ROCPROFSYS_SCRIPT_PATH=/opt/rocm/libexec/rocprofiler-systems
      ROCPROFSYS_TRACE=true
      ROCPROFSYS_TRACE_THREAD_LOCKS=false
      ROCPROFSYS_TRACE_THREAD_RW_LOCKS=false
      ROCPROFSYS_TRACE_THREAD_SPIN_LOCKS=false
      ROCPROFSYS_USE_AMD_SMI=true
      ROCPROFSYS_USE_KOKKOSP=false
      ROCPROFSYS_USE_MPIP=false
      ROCPROFSYS_USE_OMPT=false
      ROCPROFSYS_USE_PROCESS_SAMPLING=true
      ROCPROFSYS_USE_RCCLP=false
      ROCPROFSYS_USE_SAMPLING=true


A rocprof-sys-sample example
========================================

Here is the full output from the previous
``rocprof-sys-sample -PTDH -E all -o rocprof-sys-output %tag% -- ./parallel-overhead 30 4 100`` command.
The output is abridged: the ASCII banner and the repeated per-thread sampler messages are
omitted, and the process IDs, timestamps and paths differ on each run.

.. dropdown:: Full output of the ``rocprof-sys-sample`` example

   .. code-block:: shell-session

      $ rocprof-sys-sample -PTDH -E all -o rocprof-sys-output %tag% -- ./parallel-overhead 30 4 100

      LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib64:/opt/rocm/llvm/lib:/opt/rocm/lib
      LD_PRELOAD=/opt/rocm/lib/librocprof-sys-dl.so.1.11.0
      ROCPROFSYS_CPU_FREQ_ENABLED=true
      ROCPROFSYS_OUTPUT_PATH=rocprof-sys-output
      ROCPROFSYS_OUTPUT_PREFIX=%tag%
      ROCPROFSYS_PROFILE=true
      ROCPROFSYS_ROOT=/opt/rocm
      ROCPROFSYS_SCRIPT_PATH=/opt/rocm/libexec/rocprofiler-systems
      ROCPROFSYS_TRACE=true
      ROCPROFSYS_TRACE_THREAD_LOCKS=false
      ROCPROFSYS_TRACE_THREAD_RW_LOCKS=false
      ROCPROFSYS_TRACE_THREAD_SPIN_LOCKS=false
      ROCPROFSYS_USE_AMD_SMI=true
      ROCPROFSYS_USE_KOKKOSP=false
      ROCPROFSYS_USE_MPIP=false
      ROCPROFSYS_USE_OMPT=false
      ROCPROFSYS_USE_PROCESS_SAMPLING=true
      ROCPROFSYS_USE_RCCLP=false
      ROCPROFSYS_USE_SAMPLING=true
      [rocprof-sys][dl][476329] rocprofsys_main
      ...
      rocprof-sys v1.11.0 (rev: 9221159f8f9320e96dd718f6027594ff88db4af0, x86_64-unknown-linux-gnu, compiler: Clang v24.0.0, rocm: v10.3.0, profiler-hub: v0.3.0)
      [22:57:13.985][P:476329 T:476329][config.cpp:2115 get_sampling_signals][warning] Sampling enabled by cputime/realtime/overflow is not specified. Defaulting to cputime...
      [22:57:13.986][P:476329 T:476329][collector.hpp:89 setup][info] Enabled 0 CPU devices for PMC sampling
      [22:57:13.989][P:476329 T:476329][collector.hpp:89 setup][info] Enabled 1 GPU devices for PMC sampling
      [22:57:13.989][P:476329 T:476329][collector.hpp:89 setup][info] Enabled 0 NIC devices for PMC sampling
      [22:57:13.990][P:476329 T:476329][sampling.cpp:900 configure][info] [SIG27] Sampler for thread 0 will be triggered 300.0x per second of CPU-time (every 3.333e+00 milliseconds)...
      [parallel-overhead] Threads: 4
      [parallel-overhead] Iterations: 100
      [parallel-overhead] fibonacci(30)...
      [22:57:13.995][P:476329 T:476346][sampling.cpp:900 configure][info] [SIG27] Sampler for thread 1 will be triggered 300.0x per second of CPU-time (every 3.333e+00 milliseconds)...
      ...
      [1] number of iterations: 100
      [2] number of iterations: 100
      [3] number of iterations: 100
      [4] number of iterations: 100
      [5] number of iterations: 100
      [parallel-overhead] fibonacci(30) x 4 = 539059835
      [parallel-overhead] number of mutex locks = 0
      [22:57:14.451][P:476329 T:476329][library.cpp:1150 finalize_session][info] Finalizing rocprof-sys...
      [22:57:14.465][P:476329 T:476329][library.cpp:1360 finalize_session][info] rocprofsys/process/476329 : 0.461647 sec wall_clock,    2.756 MB peak_rss,    3.400 MB page_rss, 2.170000 sec cpu_clock,  470.1 % cpu_util [laps: 1]
      [22:57:14.477][P:476329 T:476329][data_types.cpp:98 print][info] Generating [rocpd, perfetto, wall_clock] format(s) with collected data from trace cache. This may take a while..
      [22:57:14.477][P:476329 T:476329][data_types.cpp:103 print][info]   - Using parallel processing for: rocpd, perfetto, wall_clock
      [22:57:14.477][P:476329 T:476329][cache_manager.cpp:70 post_process_bulk][info] Processing 1 trace cache configurations
      [062.585]       perfetto.cc:47616 Configured tracing session 1, #sources:1, duration:0 ms, #buffers:1, total buffer size:1024000 KB, total sessions:1, uid:0 session name: ""
      [22:57:14.494][P:476329 T:476358][rocpd_processor.cpp:1180 finalize_processing][info] Rocpd processor finalized successfully
      [22:57:14.494][P:476329 T:476358][wall_clock_processor.cpp:80 write_file][info] wall_clock output written to: /home/user/work/rocprof-sys-output/2026-12-11_22.57/parallel-overheadwall_clock-476329.txt
      [22:57:14.494][P:476329 T:476358][wall_clock_processor.cpp:80 write_file][info] wall_clock output written to: /home/user/work/rocprof-sys-output/2026-12-11_22.57/parallel-overheadwall_clock-476329.json
      [062.603]       perfetto.cc:49205 Tracing session 1 ended, total sessions:0
      [rocprofiler-systems][476329][metadata]> Outputting 'rocprof-sys-output/2026-12-11_22.57/parallel-overheadmetadata-476329.json' and 'rocprof-sys-output/2026-12-11_22.57/parallel-overheadfunctions-476329.json'
      Output Summary
        Run: 2026-12-12T03:57:14Z   Duration: 0.62s   Processes: 1   Total output: 0.40 MB
        Output dir: /home/user/work/rocprof-sys-output/2026-12-11_22.57
      Process tree
      ● [476329] parallel-overhead  main
        ├─ rocpd        0.37 MB  /home/user/work/rocprof-sys-output/2026-12-11_22.57/parallel-overheadrocpd-476329-0.db
        ├─ perfetto     0.01 MB  /home/user/work/rocprof-sys-output/2026-12-11_22.57/parallel-overheadperfetto-trace-476329.pftrace
        ├─ json         0.01 MB  /home/user/work/rocprof-sys-output/2026-12-11_22.57/parallel-overheadwall_clock-476329.json
        └─ text         0.00 MB  /home/user/work/rocprof-sys-output/2026-12-11_22.57/parallel-overheadwall_clock-476329.txt
        rocpd → sqlite3 / ROCm Optiq    perfetto → https://ui.perfetto.dev    json → jq    text → cat

The command writes the following files to ``rocprof-sys-output/<timestamp>/``. The ``%tag%`` prefix
(the name of the application) is prepended directly to each file name:

* ``parallel-overheadrocpd-<pid>-0.db``
* ``parallel-overheadperfetto-trace-<pid>.pftrace``
* ``parallel-overheadwall_clock-<pid>.json`` and ``parallel-overheadwall_clock-<pid>.txt``
* ``parallel-overheadmetadata-<pid>.json`` and ``parallel-overheadfunctions-<pid>.json``
