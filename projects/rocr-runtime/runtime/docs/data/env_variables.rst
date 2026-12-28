.. meta::
    :description: ROCR-Runtime environment variables
    :keywords: AMD, ROCR, environment variables, environment

.. _rocr-env:
.. list-table::
    :header-rows: 1
    :widths: 35,14,51

    * - Environment variable
      - Default value
      - Value

    * - | ``ROCR_VISIBLE_DEVICES``
        | Specifies which GPUs are exposed to applications, and in what order, as a list of device indices or UUIDs.
        | Devices are exposed in the order listed. When the variable is unset, all GPUs are exposed.
      - Unset (all GPUs are exposed)
      - | Comma-separated list of tokens, parsed left to right. Tokens are whitespace-trimmed, and UUID matching is case-insensitive. Each token is one of:

        - **Device index:** the 0-based position of the GPU in ROCr enumeration order. Indices can be decimal (``3``), hexadecimal (``0x3``), or octal when written with a leading zero. ``010`` is index 8, so do not zero-pad indices.
        - **Device UUID or unique UUID prefix:** a string that begins with ``GPU-``, followed by up to 16 hexadecimal digits, for example ``GPU-DEADBEEF``. The whole token, including ``GPU-``, must be 5 to 20 characters and must match exactly one GPU. ``GPU-`` alone, a prefix that matches more than one GPU, and a prefix that matches no GPU are all rejected.

        | Parsing stops at the first token it cannot add as a new device:

        - an out-of-range or invalid index,
        - a UUID that matches no GPU or more than one GPU, or
        - an index or UUID that resolves to a device an earlier token already added.

        | GPUs named by later tokens are not exposed.
        |
        | An empty value (``ROCR_VISIBLE_DEVICES=``) exposes no GPUs. CPU agents are still reported.
        |
        | Examples: ``1,0`` exposes GPU 1 and then GPU 0. ``GPU-DEADBEEF,0`` exposes the GPU whose UUID starts with ``GPU-DEADBEEF``, followed by GPU 0. On an 8-GPU system, ``0,8,1`` exposes only GPU 0, because index 8 is out of range.

    * - | ``HSA_NO_SCRATCH_RECLAIM``
        | Controls whether scratch memory allocations are permanently assigned to queues or can be reclaimed based on usage thresholds.
      - ``0``
      - | 0: Disable.
        | When dispatches need scratch memory that are lower than the threshold, the memory will be permanently assigned to the queue. For dispatches that exceed the threshold, a scratch-use-once mechanism will be used, resulting in the memory to be unassigned after the dispatch.
        | 1: Enable.
        | If a kernel dispatch needs scratch memory, runtime will allocate and permanently assign device memory to the queue handling the dispatch, even if the amount of scratch memory exceeds the default threshold. This memory will not be available to other queues or processes until this process exits.

    * - | ``HSA_SCRATCH_SINGLE_LIMIT``
        | Specifies the threshold for the amount of scratch memory allocated and reclaimed in kernel dispatches.
        | Enabling ``HSA_NO_SCRATCH_RECLAIM`` circumvents ``HSA_SCRATCH_SINGLE_LIMIT``, and treats ``HSA_SCRATCH_SINGLE_LIMIT`` as the maximum value.
        |
        | **NOTE:** In the 7.0 release the developer can use the HIP enumerator ``hipExtLimitScratchCurrent`` to programmatically change the default scratch memory allocation size. For more information, see `Global enums and defines <https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/global_defines_enums_structs_files.html>`_.
      - ``146800640``
      - 0 to 4GB per XCC

    * - | ``HSA_SCRATCH_SINGLE_LIMIT_ASYNC``
        | On GPUs that support asynchronous scratch reclaim, this variable is used instead of ``HSA_SCRATCH_SINGLE_LIMIT`` to specify the threshold for scratch memory allocation.
      - ``3221225472`` (3GB)
      - 0 to 4GB per XCC

    * - | ``HSA_ENABLE_SCRATCH_ASYNC_RECLAIM``
        | Controls asynchronous scratch memory reclamation on supported GPUs.
        | When enabled, if a device memory allocation fails, ROCr will attempt to reclaim scratch memory assigned to all queues and retry the allocation.
      - ``1``
      - | 0: Disable asynchronous scratch reclaim.
        | 1: Enable asynchronous scratch reclaim on supported GPUs.

    * - | ``HSA_XNACK``
        | Enables XNACK.
      - None
      - 1: Enable

    * - | ``HSA_CU_MASK``
        | Sets the mask on a lower level of queue creation in the driver.
        | This mask is also applied to the queues being profiled.
      - None
      - ``1:0-8``

    * - | ``HSA_ENABLE_IPC_MODE_LEGACY``
        | Selects the legacy KFD IPC path for ``hsa_amd_ipc_memory_create`` / ``hsa_amd_ipc_memory_attach`` instead of the dma-buf IPC path. The legacy path has no IPC socket server, so ``HSA_ENABLE_IPC_CROSS_USER`` does not apply to it, and imported device memory stays CPU-accessible (see ``HSA_DEVICE_MEM_NO_HOST_ACCESS``).
      - ``0``
      - | 0: Use the dma-buf IPC path.
        | 1: Use the legacy KFD IPC path.

    * - | ``HSA_ENABLE_IPC_CROSS_USER``
        | Linux only. Set in the **exporting** process. Controls whether it serves IPC memory (``hsa_amd_ipc_memory_create`` / ``hsa_amd_ipc_memory_attach``) to processes running as a different user.
        | This check applies to the dma-buf IPC path only. The legacy path (``HSA_ENABLE_IPC_MODE_LEGACY``, or a runtime that falls back from dma-buf) has no IPC socket server, so it is not checked here.
        | By default only processes with the same effective user ID as the exporter are served. When another user attempts to attach, the exporter prints ``IPC export: rejected a dma-buf request from a process running as a different user`` (once per process) and the importing process's ``hsa_amd_ipc_memory_attach`` fails with ``HSA_STATUS_ERROR_INVALID_ARGUMENT``.
        | Enable only when buffers are intentionally shared across users in a trusted environment, for example a root launcher with a non-root worker.
      - ``0``
      - | 0: Serve only processes with the exporter's user ID.
        | 1: Serve processes of any user.

    * - | ``HSA_ENABLE_SDMA``
        | Enables the use of direct memory access (DMA) engines in all copy directions (Host-to-Device, Device-to-Host, Device-to-Device), when using any of the following APIs:
        | ``hsa_memory_copy``,
        | ``hsa_amd_memory_fill``,
        | ``hsa_amd_memory_async_copy``,
        | ``hsa_amd_memory_async_copy_on_engine``.
      - ``1``
      - | 0: Disable
        | 1: Enable

    * - | ``HSA_ENABLE_PEER_SDMA``
        | **Note**: This environment variable is ignored if ``HSA_ENABLE_SDMA`` is set to 0.
        | Enables the use of DMA engines for Device-to-Device copies, when using any of the following APIs:
        | ``hsa_memory_copy``,
        | ``hsa_amd_memory_async_copy``,
        | ``hsa_amd_memory_async_copy_on_engine``.
      - ``1``
      - | 0: Disable
        | 1: Enable

    * - | ``HSA_ENABLE_SDMA_GPU_POLL``
        | Windows only, and only meaningful on a native SDMA user queue, which the device capability decides. Selects who executes the dependency ``POLL_REGMEM`` packets the copy writes into the ring: the SDMA engine, or a host thread in the thunk that waits the signals out, strips the packets, and only then submits the span.
        | Defaults to host-thread emulation. Set to 1 once the driver supports GPU-side polling.
      - ``0``
      - | 0: Emulate the polls on a host thread.
        | 1: Let the SDMA engine execute the polls.

    * - | ``HSA_ENABLE_MWAITX``
        | When mwaitx is enabled, on AMD CPUs, runtime will hint to the CPU to go into lower power-states when doing busy loops by using the mwaitx instruction.
      - ``1``
      - | 0: Disable
        | 1: Enable

    * - | ``HSA_ENABLE_YIELDING_POLL``
        | When enabled, waits on signals that have no interrupt event (for example the completion signal of a host-device copy) spin for a short window and then sleep between polls with an increasing interval, instead of spinning for the whole wait. Lowers CPU use for long waits; a wait that completes within the window keeps its latency.
        | The window is 200 us, or 10 ms for waits with the ``HSA_WAIT_STATE_ACTIVE`` hint (these also back off afterwards). After the window the sleep starts at 20 us and doubles up to 2 ms, so a completion is observed up to about 2 ms late; no sleep extends past the wait's timeout.
        | HIP (clr) waits with the active hint by default and currently re-arms each wait after about 4 ms, inside the 10 ms window, so those waits keep spinning until clr re-arms after the intended 4 s.
        | Only single-signal waits (``hsa_signal_wait_*``) back off. Multi-signal waits (``hsa_signal_wait_any``, ``hsa_amd_signal_wait_all``) still spin for the whole wait when any of the signals has no interrupt event.
        | Linux only in practice: on Windows ``os::uSleep`` has millisecond granularity, so short sleeps become a yield and longer ones can overshoot by a timer tick.
      - ``0``
      - | 0: Disable
        | 1: Enable

    * - | ``HSA_OVERRIDE_CPU_AFFINITY_DEBUG``
        | Controls the CPU affinity of ROCm helper threads.
      - ``1``
      - | 0: Helper threads inherit the exact CPU affinity mask of the thread that creates them, which should include enough cores for all threads.
        | 1: Helper threads may run on every CPU of the NUMA node(s) that the creating thread is allowed to run on. If the creating thread is unrestricted, helper threads may run on all CPUs. This keeps helper threads in the same NUMA domain(s) as an application that binds itself to specific cores.

    * - | ``HSA_ENABLE_DEBUG``
        | Enables additional debug information and validation in the runtime.
      - ``0``
      - | 0: Disable debug mode.
        | 1: Enable debug mode with additional validation and logging.

    * - | ``HSA_HOTSWAP_ENABLE``
        | Enables automatic loading of the HotSwap tool, which retargets code objects for ``gfx1250`` A0 agents. Automatic loading is disabled by default and only occurs when explicitly enabled and a supported agent is present. This variable does not prevent explicit loading through ``HSA_TOOLS_LIB``.
      - ``0``
      - | Unset, empty, 0, ``false``, ``off``, ``no``, ``n``, or ``f``: Skip automatic loading of the HotSwap tool.
        | Any other value: Automatically load the HotSwap tool when a supported agent is present.

    * - | ``HSA_DISABLE_GFX12_STRICT``
        | Controls reporting of the "strict" ISA variant on A0 silicon. Enabled by default, so the agent reports the strict variant and accepts native strict code objects. Set to 1 as an emergency kill switch to fall back to the base target.
      - ``0``
      - | 1: Keep the base target on A0 agents.
        | 0, unset, or any other value: Report the strict ISA variant on A0 agents.

    * - | ``HSA_HOTSWAP_VERBOSE``
        | Enables HotSwap diagnostic logging to stderr. Read by the HotSwap tool itself, not by the runtime, so it has no effect unless the tool is loaded. Errors are always reported regardless of this setting.
      - ``0``
      - | Unset, empty, or 0: Disable HotSwap diagnostic logging.
        | Any other value: Enable HotSwap diagnostic logging.

    * - | ``HSA_HOTSWAP_DUMP_SOURCE``
        | Writes the source code object to disk when the HotSwap tool refuses to translate it. Off by default because these objects are large and a failed translation is not memoized, so the same bytes fail again on every load. At most one artifact is written per source, for at most 32 distinct sources per process; an out-of-resources failure is never captured.
      - ``0``
      - | Unset, empty, or 0: Do not write refused code objects.
        | Any other value: Write each refused code object once.

    * - | ``HSA_HOTSWAP_DUMP_DIR``
        | Directory that receives the artifacts written by ``HSA_HOTSWAP_DUMP_SOURCE``. Naming a destination does not by itself enable capture.
      - ``TMPDIR``, else ``/tmp``
      - | Any non-empty path: Write artifacts there.
        | Unset or empty: Fall back to ``TMPDIR``, then ``/tmp``.

    * - | ``HSA_ENABLE_DXG_DETECTION``
        | Controls detection of the DXG driver (/dev/dxg) on WSL2.
      - ``1``
      - | 0: Disable DXG detection.
        | 1: Enable DXG detection, allowing ROCr to detect that it is running in WSL2.

Hardware Debugging Environment Variables
----------------------------------------

The following environment variables are intended for experienced users who are debugging hardware-specific issues.
These settings may impact performance and stability and should only be used when troubleshooting specific hardware problems.

.. _rocr-debug-env:
.. list-table::
    :header-rows: 1
    :widths: 35,14,51

    * - Environment variable
      - Default value
      - Value

    * - | ``HSA_DISABLE_FRAGMENT_ALLOCATOR``
        | Disables internal memory fragment caching to help debug memory faults.
      - ``0``
      - | 0: Fragment allocator enabled (normal operation).
        | 1: Fragment allocator disabled. Helps debug tools identify memory faults at their origin by preventing cached memory blocks from masking out-of-bounds writes.

    * - | ``HSA_DEVICE_MEM_NO_HOST_ACCESS``
        | Makes CPU access to GPU device-local memory fault, for example to check portability to platforms where device allocations are not host-accessible. Not intended for production performance runs.
      - ``0``
      - | 0: Normal operation.
        | 1: All GPU device-local pools (coarse-grain, fine-grain and extended-scope fine-grain, such as what ``hipMalloc`` returns) are mapped without CPU access, so CPU loads and stores to them raise SIGSEGV. Side effects while set:
        | - Device pools report no CPU access (``NEVER_ALLOWED``) and CPU-to-device-pool link info reports no link.
        | - Device pools are not signal capable. Together with the reported lack of CPU access, this makes HIP keep kernargs and signals in host memory, as with ``ROC_ENABLE_LARGE_BAR=0``. On large-BAR dGPUs this adds kernel launch latency; for example, RCCL all-reduce on MI300X measured about 20 µs slower per call from 512 KB message size up.
        | - Code objects are always loaded using DMA copies.
        | - Queues in device memory are unavailable.
        | - PC sampling uses the PM4 path.
        | - On large-BAR dGPUs, dmabuf export with ``HSA_AMD_DMABUF_MAPPING_TYPE_PCIE`` returns ``NOT_SUPPORTED``.
        | - Explicit CPU access granted through ``hsa_amd_vmem_set_access`` is still honored.
        | - ``HSA_USE_UDMABUF`` is ignored for device memory.
        | - Device memory imported from another process through legacy KFD IPC (``HSA_ENABLE_IPC_MODE_LEGACY``, or kernels without dma-buf IPC support) remains CPU-accessible; the default dma-buf IPC path does not map imported memory for the CPU.

    * - | ``HSAKMT_DEBUG_LEVEL``
        | Controls the verbosity level of debug messages from the ``libhsakmt.so`` driver layer.
      - ``3``
      - | 3: Only error messages (``pr_err``) are printed.
        | 4: Error and warning messages (``pr_err``, ``pr_warn``) are printed.
        | 5: Same as level 4 (notice level not implemented).
        | 6: Error, warning, and info messages (``pr_err``, ``pr_warn``, ``pr_info``) are printed.
        | 7: All debug messages including ``pr_debug`` are printed.

    * - | ``HSA_ENABLE_INTERRUPT``
        | Controls how completion signals are detected, useful for diagnosing interrupt storm issues.
      - ``1``
      - | 0: Disable hardware interrupts. Uses memory-based polling for completion signals instead of interrupts.
        | 1: Enable hardware interrupts (normal operation).

    * - | ``HSA_SVM_GUARD_PAGES``
        | Controls the use of guard pages in Shared Virtual Memory (SVM) allocations.
      - ``1``
      - | 0: Disable SVM guard pages (for debugging memory access patterns).
        | 1: Enable SVM guard pages (normal operation).

    * - | ``HSA_DISABLE_CACHE``
        | Controls GPU L2 cache utilization for all memory regions.
      - ``0``
      - | 0: Normal caching behavior (L2 cache enabled).
        | 1: Disables L2 cache entirely. Sets all memory regions as uncacheable (MTYPE=UC) in the GPU, bypassing the L2 cache. Useful for diagnosing cache-related performance or correctness issues.

Logging Environment Variables
-----------------------------

ROCR provides a logging system for debugging. Logging is disabled by default.

``hsa_amd_enable_logging()`` is the switch. Any client of ROCR selects categories and an output
stream through that API, and passing no flags turns logging back off. The call can only be made
once the runtime is loaded, so it overrides the ``HSA_LOG_*`` variables below. ROCR reads no
client's variable: for HIP applications ``AMD_LOG_LEVEL`` set to 7 or above gives unified CLR and
ROCR records on one output, but that variable is read by CLR, which then calls the API.

For standalone HSA applications, which do not use HIP or CLR, use the ``HSA_LOG_*`` variables
directly.

Thunk (libhsakmt) logging is a separate facility controlled by ``HSAKMT_DEBUG_LEVEL``, and its
output always goes to stderr. Nothing in ROCR changes the thunk level.

.. _rocr-log-env:
.. list-table::
    :header-rows: 1
    :widths: 35,14,51

    * - Environment variable
      - Default value
      - Value

    * - | ``HSA_LOG_LEVEL``
        | Controls log verbosity. Each level includes all lower-numbered levels.
      - ``0``
      - | 0: Disabled (default).
        | 1: ERROR - error and exception paths.
        | 2: WARNING - warnings and errors.
        | 3: INFO - general operational information.
        | 4: DEBUG - detailed debug information.
        | 5: TRACE - very detailed tracing.
        | 6: VERBOSE - function entry and exit with arguments.
        | ``help``: print usage information to stderr and continue with logging disabled.
        | Values outside 0 to 6 are clamped into that range.

    * - | ``HSA_LOG_MASK``
        | Bitmask selecting which categories are recorded. Combine values with a bitwise OR.
        | A record carrying more than one category is emitted when any of its categories is
        | selected.
      - all categories
      - | 0x1: MEM - memory allocation and free, IPC sharing, copies, scratch and pools.
        | 0x2: INFO - init and shutdown, queues, signals, agent discovery, AQL, SDMA, waits.
        | 0x4: ERROR - error paths, exception handlers and hang detection.

    * - | ``HSA_LOG_FILE``
        | Output file prefix. The process id is appended, so a value of ``/tmp/rocr`` writes to
        | ``/tmp/rocr.<PID>``. The file is opened for append, so a later hsa_init/hsa_shut_down
        | cycle in the same process keeps earlier output. If it cannot be opened, a notice is
        | printed and logging falls back to stderr.
      - None (stderr)
      - Path prefix for the log file.

**Logging examples:**

- Unified CLR and ROCR logging for HIP applications: ``AMD_LOG_LEVEL=7 ./app``
- Errors only: ``HSA_LOG_LEVEL=1 ./app``
- Debug memory and IPC activity: ``HSA_LOG_LEVEL=4 HSA_LOG_MASK=0x1 ./app``
- Info level for queues and signals: ``HSA_LOG_LEVEL=3 HSA_LOG_MASK=0x2 ./app``
- Full trace to a file: ``HSA_LOG_LEVEL=5 HSA_LOG_FILE=/tmp/rocr ./app``
- Print the usage text: ``HSA_LOG_LEVEL=help ./app``

**Health warnings:**

At WARNING level, which is ``HSA_LOG_LEVEL=2`` or above, the runtime reports:

- IPC leak detection when the live IPC attachment count exceeds 100.
- Queue saturation when queue depth exceeds 75 percent at the time of a queue exception.
