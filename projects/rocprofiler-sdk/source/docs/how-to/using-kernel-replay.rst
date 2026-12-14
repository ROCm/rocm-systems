.. meta::
  :description: Using the ROCprofiler-SDK kernel replay callback tracing domain from a custom tool
  :keywords: rocprofiler-sdk, kernel replay, callback tracing, KERNEL_REPLAY, replay_pass_count, local context

.. _using-kernel-replay:

===================
Using kernel replay
===================

Kernel replay is a ROCprofiler-SDK service that runs a kernel launch several times inside one run
of the application and restores the kernel's device memory between the runs. A tool that uses the
service decides, for every kernel launch, whether the launch is replayed, how many passes run, when
to stop, and what each pass collects.

Here are the benefits of using kernel replay from your own tool:

- Collect measurements that can't share one execution of a kernel, such as several counter groups,
  or counters and a thread trace, on the same launch
- Choose the launches to replay with your own rule, and leave every other launch untouched
- Stop as soon as the tool has what it needs
- Choose where the memory snapshot is kept
- Leave the application unchanged. It sees one completed launch.

To try out kernel replay without writing a tool, use ``rocprofv3``, as described in
:ref:`using-kernel-replay-rocprofv3`. ``rocprofv3`` is one tool built on this service: it runs one
pass per ``--pmc`` group. The default, one new process per counter group, is
:ref:`using-application-replay`.

The service is an experimental **callback tracing domain**. A tool subscribes to
``ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY`` and tells the SDK how many times to run a dispatch.
The SDK snapshots tracked device memory, runs that many passes, and restores the snapshot between
them so that every pass starts from the same inputs. The domain is not tied to hardware counters.
A tool can use it for counters, timing, thread trace, SPM, or any other per-pass work.

This page is the custom-tool how-to. The mechanism (the snapshot inventory, the per-GPU lock, the
pass loop) is described in :ref:`kernel-replay-conceptual` and :ref:`kernel-replay-sdk-api`.

.. warning::

   Kernel replay is **experimental**. The public header is
   ``<rocprofiler-sdk/experimental/kernel_replay.h>``. The domain, payload, and limitations
   below are expected to change before a stable release.

.. _kernel-replay-tool-customizing:

What a tool can customize
=========================

Every choice is made in the tool's callback for the domain, per kernel launch. The samples are
under ``samples/kernel_replay/`` and are built with ``-DROCPROFILER_BUILD_SAMPLES=ON``.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Choice
     - How the tool makes it
     - Sample
   * - Whether a launch is replayed
     - Leave ``replay_pass_count`` unset, or return 1 from it. The launch then runs once, with no
       snapshot. See `Set replay_pass_count`_.
     - ``opt_out_client.cpp``
   * - How many passes run
     - Return the number from ``replay_pass_count``. The callback receives the launch's kernel,
       GPU, queue, and sizes.
     - ``basic_client.cpp``
   * - When to stop
     - Set ``replay_continue``. It is asked after each pass, and it can end a fixed loop early or
       run a loop with no fixed length.
     - ``early_exit_client.cpp``
   * - What each pass collects
     - Call ``replay_start_context`` and ``replay_stop_context`` when a pass starts. See
       :ref:`kernel-replay-per-pass-services`.
     - ``counters_client.cpp``, ``att_client.cpp``, ``spm_client.cpp``
   * - State kept across the passes of a launch
     - Set ``user_data`` during ``CONFIG``. See `Carry state with user_data`_.
     - ``basic_client_with_user_data.cpp``
   * - Where the snapshot is kept
     - Set ``replay_options->flags`` during ``CONFIG``. See
       :ref:`kernel-replay-snapshot-placement`.
     - ``basic_client.cpp`` with ``KR_SNAPSHOT``

Configure the domain
====================

There is no dedicated ``rocprofiler_configure_kernel_replay_*`` entry point. Subscribe through
ordinary callback tracing:

.. code-block:: cpp

   rocprofiler_context_id_t ctx{};
   rocprofiler_create_context(&ctx);

   rocprofiler_configure_callback_tracing_service(
       ctx,
       ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY,
       nullptr,  // all operations: CONFIG and PASS
       0,
       tool_kernel_replay_callback,
       nullptr);

   rocprofiler_start_context(ctx);

Configuring the domain also enables the device-allocation tracker used for snapshot and restore.
A process that never configures the domain does not pay that tracking cost. Only one context may
subscribe; a second configure call returns ``ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED``.

Set replay_pass_count
=====================

``CONFIG`` ``PHASE_ENTER`` is where the tool installs the pass-count callback. The SDK calls
that callback after ``CONFIG`` ``PHASE_ENTER`` returns:

.. code-block:: cpp

   void
   tool_kernel_replay_callback(rocprofiler_callback_tracing_record_t record,
                               rocprofiler_user_data_t* /* user_data */,
                               void* /* callback_args */)
   {
       if(record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY) return;

       auto* payload =
           static_cast<rocprofiler_callback_tracing_kernel_replay_data_t*>(record.payload);

       if(record.operation == ROCPROFILER_KERNEL_REPLAY_CONFIG &&
          record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
       {
           payload->replay_pass_count = tool_pass_count_callback;
           // optionally: payload->replay_continue = tool_continue_callback;
       }
       else if(record.operation == ROCPROFILER_KERNEL_REPLAY_PASS &&
               record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
       {
           // payload->current_pass is 0-based; payload->total_passes is N (or 0 if indefinite)
       }
   }

   uint64_t
   tool_pass_count_callback(rocprofiler_kernel_dispatch_info_t dispatch_info,
                            rocprofiler_user_data_t /* user_data */)
   {
       // Return 1 to skip replay for this dispatch (ordinary single execution, no snapshot).
       // Return N > 1 for a fixed loop. Return 0 only with replay_continue set.
       return groups_for_agent(dispatch_info.agent_id);
   }

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - ``replay_pass_count``
     - ``replay_continue``
     - Behavior
   * - left ``NULL``
     - ignored
     - Not replayed. Ordinary path, no snapshot.
   * - returns ``1``
     - ignored
     - Not replayed. One pass needs no snapshot.
   * - returns ``N > 1``
     - ``NULL``
     - Exactly ``N`` passes.
   * - returns ``N > 1``
     - provided
     - Up to ``N`` passes; continue callback may break early.
   * - returns ``0``
     - provided
     - Indefinite loop until continue callback returns zero.
   * - returns ``0``
     - ``NULL``
     - Rejected: the SDK warns and the dispatch is not replayed.

One dispatch id is reserved before ``CONFIG`` and reused for every pass. The application observes
exactly one kernel completion regardless of pass count.

Advanced
========

A fixed pass count is enough for counter groups. The rest of this page is for a tool that changes
what a pass collects, stops early, or keeps state across the passes of one dispatch.

Carry state with user_data
==========================

The tracing callback receives a ``rocprofiler_user_data_t*`` for the current dispatch. Set it
during ``CONFIG PHASE_ENTER`` to carry state through the complete replay sequence:

* Use ``user_data->value`` for a small scalar such as a pass count or policy identifier.
* Use ``user_data->ptr`` for a state object that remains alive through ``CONFIG PHASE_EXIT``.

The SDK copies the union value after ``CONFIG PHASE_ENTER`` and supplies it to
``replay_pass_count``, ``replay_continue``, and every ``PASS`` callback.

Each pass gets its own copy, so replacing the union value during ``PASS PHASE_ENTER`` is scoped to
that one pass:

.. list-table::
   :header-rows: 1

   * - Observed from
     - Value delivered
   * - ``replay_pass_count``
     - the ``CONFIG PHASE_ENTER`` value
   * - ``PASS PHASE_ENTER``
     - the ``CONFIG PHASE_ENTER`` value, on every pass
   * - ``PASS PHASE_EXIT``
     - the write made during ``PASS PHASE_ENTER`` of the same pass
   * - ``replay_continue``
     - the ``CONFIG PHASE_ENTER`` value
   * - ``CONFIG PHASE_EXIT``
     - the ``CONFIG PHASE_ENTER`` value

``replay_continue`` runs after ``PASS PHASE_EXIT`` but still receives the ``CONFIG`` value, so a
tool cannot signal an early exit by overwriting ``user_data->value`` during a pass. Put anything
that has to influence the continue decision behind ``user_data->ptr`` instead: mutations to the
pointed-to object are visible from every callback, because the pointer itself never changes.

``samples/kernel_replay/basic_client_with_user_data.cpp`` demonstrates the pointer form. It stores
tool state in ``user_data.ptr``, reads the requested maximum from ``replay_pass_count``, lets a
``PASS PHASE_EXIT`` update stop the loop through ``replay_continue``, and asserts each row of the
table above.

.. _kernel-replay-per-pass-services:

Collect a different service on each pass
========================================

A pass is a place to put a measurement. Give each service its own context, start every context when
the tool initializes, and choose the contexts for a pass when that pass starts. During ``PASS``
``PHASE_ENTER`` the payload carries ``replay_start_context`` and ``replay_stop_context``. They turn
a context on or off for the replay of this launch only, without calling the global
``rocprofiler_start_context`` and ``rocprofiler_stop_context``.

The following callback, from ``samples/kernel_replay/att_client.cpp``, collects dispatch counters on
pass 0 and a thread trace on pass 1 of the same launch:

.. code-block:: cpp

   constexpr uint64_t kPasses  = 2;
   constexpr uint64_t kAttPass = kPasses - 1;

   // Created and started in tool_init: one context per service.
   rocprofiler_context_id_t g_replay_ctx{0};    // kernel replay domain
   rocprofiler_context_id_t g_counters_ctx{0};  // dispatch counting service
   rocprofiler_context_id_t g_att_ctx{0};       // dispatch thread trace service

   uint64_t
   replay_pass_count(rocprofiler_kernel_dispatch_info_t, rocprofiler_user_data_t)
   {
       return kPasses;
   }

   void
   kernel_replay_cb(rocprofiler_callback_tracing_record_t record, rocprofiler_user_data_t*, void*)
   {
       if(record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY) return;
       auto* p = static_cast<rocprofiler_callback_tracing_kernel_replay_data_t*>(record.payload);

       if(record.operation == ROCPROFILER_KERNEL_REPLAY_CONFIG &&
          record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
       {
           p->replay_pass_count = replay_pass_count;
           return;
       }

       if(record.operation != ROCPROFILER_KERNEL_REPLAY_PASS ||
          record.phase != ROCPROFILER_CALLBACK_PHASE_ENTER)
           return;

       const bool counters = p->current_pass != kAttPass;
       (counters ? p->replay_start_context : p->replay_stop_context)(g_counters_ctx);
       (counters ? p->replay_stop_context : p->replay_start_context)(g_att_ctx);
   }

In the preceding code:

- The choice is **sticky**. A context turned off on one pass stays off on the later passes of the
  same launch until the tool turns it on again, so a tool positions a context once.
- The choice is **scoped to the launch**. When the passes finish, every context returns to the
  state it had before the replay. Global context state is never changed.
- A local start only undoes a local stop. It can't start a context that is globally stopped.
- The two calls are valid only during ``PASS`` ``PHASE_ENTER``.

The services differ in how they follow the choice:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Service
     - Per-pass control
   * - Dispatch counter collection
     - Follows the choice on every pass. Each pass can also use a different counter configuration.
   * - SPM (:ref:`using-spm`)
     - Follows the choice on every pass.
   * - Dispatch thread trace (:ref:`using-thread-trace`)
     - Follows a local stop: a pass whose context is off is not traced.
   * - Kernel dispatch tracing
     - Follows a local stop.
   * - PC sampling (:ref:`using-pc-sampling`)
     - None. PC sampling covers the whole GPU, so it stays on for every pass. A call that names
       its context reports success and has no effect.
   * - Device counting
     - None. It is not tied to a dispatch.

Keep these services on separate passes:

- Thread trace and SPM. Both add their own instrumentation around the dispatch.
- Dispatch counters and PC sampling on AMD Instinct MI200 and MI300 series GPUs. Counter collection
  turns clock gating on around the kernel, and PC sampling needs it off, so sharing a pass can hang
  the GPU.

See :ref:`kernel-replay-callback-api` for the contract.

Samples and tests
=================

The samples are small tools, each a shared library that is preloaded onto one HIP application. Each
shows one choice from `What a tool can customize`_:

.. list-table::
   :header-rows: 1
   :widths: 34 12 54

   * - Sample
     - Passes
     - Shows
   * - ``basic_client.cpp``
     - 4
     - Replay only. The application still sees one completed launch.
   * - ``basic_client_with_user_data.cpp``
     - 4 asked, 2 run
     - Tool state carried through ``user_data.ptr``, and a ``PASS`` callback that stops the loop
       through ``replay_continue``.
   * - ``counters_client.cpp``
     - 3
     - Dispatch counters, with a different counter configuration on each pass.
   * - ``att_client.cpp``
     - 2
     - Counters on pass 0 and a thread trace on pass 1.
   * - ``spm_client.cpp``
     - 2
     - Counters on pass 0 and SPM samples on pass 1.
   * - ``opt_out_client.cpp``
     - 3 and 1
     - One kernel replayed and another left to run once.
   * - ``early_exit_client.cpp``
     - 4 asked, 2 run
     - ``replay_continue`` stops after pass 1.
   * - ``service_sequence_client.cpp``
     - 5
     - PC sampling, thread trace, SPM, and counters in a fixed order across the passes. Its tests
       are disabled until PC sampling follows per-pass control.

The tests exercise the same service:

* ``tests/kernel-replay-concurrency/`` — a client that replays one kernel and opts another out, and
  checks that work that is not replayed is not disturbed by the snapshot and restore.
* ``tests/kernel-replay-local-context/`` — a client that starts and stops per-service contexts
  across passes.
* ``source/lib/rocprofiler-sdk/kernel_replay/tests/`` — unit tests for configuration, per-pass
  contexts, and snapshot and restore.

What is snapshotted
===================

Between passes, kernel replay restores:

* Coarse-grained device (VRAM) allocations from ``hipMalloc`` /
  ``hsa_amd_memory_pool_allocate`` / ``hsa_memory_allocate``.
* Module-scope ``__device__`` and ``__constant__`` variables exposed as HSA variable symbols
  in loaded executables. Internal or static device state not exposed as symbols is not restored.

It does **not** restore:

* Fine-grained device memory.
* Unified or managed memory.
* ``hipMallocAsync`` and other pool-backed, stream-ordered allocations.
* Host memory, or another GPU's memory.
* Kernarg or executable allocations (excluded by design).
* HIP graph-managed memory.

Detected unsupported argument memory, failed snapshot capture, or failed required memory checks
cause the dispatch to run once without replay. The same applies if the kernarg buffer cannot be
verified and safely inspected. Kernels unknown to the SDK also run once without replay.

Argument-memory checks are best effort: indirect pointers and some aggregate fields can be missed,
allowing writes outside the snapshot to accumulate across passes. Scalar values can also cause
false declines. Selected runtime copy/fill kernels bypass the guard; overlapping copies are not
detected. Guard warnings are diagnostic, not a per-dispatch replay-status API.

Capture is a **full copy** of every tracked region, by default into device memory with pinned host
memory for what does not fit (see :ref:`kernel-replay-snapshot-placement`). Restores between passes
copy back what the kernel changed, or everything when that is cheaper. The last executed pass is
**not** restored, so the application sees the memory the kernel actually produced.

.. _kernel-replay-snapshot-placement:

Choose where the snapshot is kept
=================================

Keeping the snapshot in device memory makes restores fastest, but an application that allocates
device memory as it runs can then run out of it. A tool that knows this can keep the snapshot in
pinned host memory instead. During ``CONFIG`` ``PHASE_ENTER``, ``replay_options`` points to options
the SDK owns, holding its defaults, and the tool changes the flags through it:

.. code-block:: cpp

   if(record.operation == ROCPROFILER_KERNEL_REPLAY_CONFIG &&
      record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
   {
       payload->replay_pass_count = tool_pass_count_callback;
       // An older SDK's record ends before replay_options.
       if(payload->size >= offsetof(rocprofiler_callback_tracing_kernel_replay_data_t,
                                    replay_options) +
                               sizeof(payload->replay_options))
           payload->replay_options->flags = ROCPROFILER_KERNEL_REPLAY_OPTION_SNAPSHOT_HOST_PINNED;
   }

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - ``flags``
     - Snapshot
   * - ``ROCPROFILER_KERNEL_REPLAY_OPTION_NONE``
     - The SDK chooses: device memory first, pinned host memory for what does not fit, using at
       most half of the device's memory and half of the host's available memory. It keeps that
       memory for later replays.
   * - ``ROCPROFILER_KERNEL_REPLAY_OPTION_SNAPSHOT_HOST_PINNED``
     - Pinned host memory only, as much as the snapshot needs, so restores are usually slower.
       Pinned memory cannot be swapped out, so a large snapshot leaves the rest of the system that
       much less memory. The restore kernels still keep a work list in device memory between
       replays, about 0.2% of the snapshot's size and at least 2 MiB.
   * - ``ROCPROFILER_KERNEL_REPLAY_OPTION_SNAPSHOT_DEVICE``
     - Device memory only, as much as the snapshot needs, leaving the application 5% of what is
       free (memory kept from earlier replays counts as free) for the replayed kernel's scratch.
       This needs the SDK's copy kernels for the GPU. They are built into the SDK library for the
       GPUs in ``GPU_TARGETS`` that the SDK's compiler supports, or for every GPU it supports from
       gfx8 on when ``GPU_TARGETS`` is empty.
   * - ``SNAPSHOT_DEVICE | SNAPSHOT_HOST_PINNED``
     - Device memory first, as above, and pinned host memory for what does not fit, as much as
       the snapshot needs.
   * - ``ROCPROFILER_KERNEL_REPLAY_OPTION_SNAPSHOT_HOST_PAGEABLE`` or
       ``ROCPROFILER_KERNEL_REPLAY_OPTION_SNAPSHOT_DISK``
     - Not supported yet. Options that set either one are not honored.

With flags set, the SDK applies no limit of its own beyond that reserve, so the tool decides
whether the application can spare the memory. The SDK frees that memory when the replay ends,
including memory it kept there from earlier replays, so a tool that switches flags between
dispatches makes it allocate again. A replay limited to pinned host memory also frees device memory
kept by earlier replays. If the snapshot does not fit in the memory allowed, or the SDK cannot honor
the options (an unknown flag, or a flag for memory it cannot use yet), it warns and the dispatch
runs once without replay.
``samples/kernel_replay/basic_client.cpp`` sets the options from ``KR_SNAPSHOT``.

.. _kernel-replay-limitations:

Limitations
===========

* **Beta.** The domain, payload, and snapshot policy may change.
* **Single** ``KERNEL_REPLAY`` **subscriber.**
* **HIP graph launches are not replayed.** The interceptor warns once and the graph runs once on
  the ordinary path. A graph dispatch does **not** hard-error at the replay gate.
* **Only single-packet, single-dispatch submissions** are replayed. Multi-packet batches warn once
  and run once.
* **Writer lock serializes the agent** for the whole replay window. Different GPUs use different
  locks, so they replay concurrently (``test-kernel-replay-multi-agent`` replays on two at once),
  but there is no MPI coordination.
* **Tool callbacks must not allocate or free device memory during a replay.** The PASS callbacks,
  and the callbacks of services such as dispatch counting for the replayed passes, run while the
  SDK holds the allocation inventory's read lock, so such a call waits on that lock, and the replay
  hangs or aborts when its drain times out.
* **Async copies are not fenced.** ``hsa_amd_memory_async_copy`` (or HIP async memcpy) on another
  thread can mutate device memory during the replay window.
* **Stuck drains and internal blit kernels abort the process** rather than hanging (roughly 60 s
  bounds inside the window).
* **Snapshot memory** as large as the tracked device footprint, in device and pinned host memory by
  default (see :ref:`kernel-replay-snapshot-placement`), and kept for later replays unless the
  tool limits the snapshot to one memory. A snapshot that does not fit is declined and the dispatch
  runs once rather than aborting.

See also
========

* :ref:`using-application-replay` — one process per counter group
* :ref:`using-kernel-replay-rocprofv3` — the command-line form of this service
* :ref:`using-thread-trace`, :ref:`using-spm`, and :ref:`using-pc-sampling` — the services a pass
  can collect
* :ref:`kernel-replay-sdk-api` — payload, operations, dispatch counting pattern
* :ref:`kernel-replay-callback-api` — API contract and source map
* :ref:`kernel-replay-concurrency` — isolation model
* :ref:`kernel-replay-memory-snapshot` — what ``snap()`` / ``restore()`` actually do
