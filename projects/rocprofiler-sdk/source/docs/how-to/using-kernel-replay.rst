.. meta::
  :description: Using the ROCprofiler-SDK kernel replay callback tracing domain from a custom tool
  :keywords: rocprofiler-sdk, kernel replay, callback tracing, KERNEL_REPLAY, replay_pass_count, local context

.. _using-kernel-replay:

===================
Using kernel replay
===================

Kernel replay is an experimental ROCprofiler-SDK **callback tracing domain**. A custom tool
subscribes to ``ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY``, tells the SDK how many times to
re-execute a dispatch, and the SDK snapshots tracked device memory, runs that many passes, and
restores the snapshot between them so every pass observes identical captured inputs.

The domain is not tied to hardware counters. A tool can use it for counters, timing, PC sampling,
thread trace, or any other per-pass work.

This page is the SDK how-to: it covers subscribing to the replay domain from a custom tool.
Conceptual and API detail live under :ref:`kernel-replay-conceptual` and
:ref:`kernel-replay-sdk-api`. For the ``rocprofv3`` command-line option
(``--replay-mode kernel --kernel-replay-beta-enabled``), see the rocprofv3 how-to guide (:ref:`using-kernel-replay-rocprofv3`).

.. warning::

   Kernel replay is **experimental**. The public header is
   ``<rocprofiler-sdk/experimental/kernel_replay.h>``. The domain, payload, and limitations
   below are expected to change before a stable release.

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

Set ``replay_pass_count``
=========================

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

Carry state with ``user_data``
==============================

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

Localized context control
=========================

During ``PASS`` ``PHASE_ENTER`` the payload carries ``replay_start_context`` /
``replay_stop_context``. Use them to enable or disable override-aware contexts for that
pass (for example counters on selected passes and thread trace once) without calling global
``rocprofiler_start_context`` / ``rocprofiler_stop_context``. PC sampling is agent-wide and does
not currently honor these callbacks, so it cannot be isolated to one replay pass.

Overrides are sticky across passes and scoped to the replay loop. See
:ref:`kernel-replay-callback-api` for the contract.

Replacing a pass's dispatch
===========================

A pass can submit a different dispatch than the application's, for example a rewritten copy of the
kernel with extra kernel arguments or a padded grid. Load the replacement kernel through HSA (for
example during ``CONFIG`` ``PHASE_ENTER``), then during ``PASS`` ``PHASE_ENTER`` start from the
application's dispatch and change what the pass needs:

.. code-block:: cpp

    auto dispatch            = *payload->app_dispatch;
    dispatch.kernel_object   = my_kernel_object;
    dispatch.kernarg_address = my_kernargs;
    payload->replay_set_dispatch(&dispatch);

Call ``replay_set_dispatch`` on the thread running ``PASS`` ``PHASE_ENTER`` and check its return
status. The SDK copies the record and checks that the kernel is registered on the same agent.
The tool owns the replacement argument buffer. Supply the size and alignment required by the
kernel, ensure the agent can read it and keep it unchanged until ``PASS`` ``PHASE_EXIT``. The SDK
cannot verify that the pointer refers to valid memory. Tool allocations can fall outside the
application snapshot, so initialize their contents as needed on each pass.

Passes that do not call it submit the application's dispatch, and the application keeps the output
of the last pass, so end the loop with an original pass. Read results the replacement produced in
``PASS`` ``PHASE_EXIT``, before the restore, using host reads or ``hsa_memory_copy``; never launch
work on an application stream from a replay callback.

By default, the SDK can submit the restore after ``PASS`` ``PHASE_ENTER``. If that callback writes
device buffers covered by the snapshot or starts a device trace, set
``ROCPROFILER_KERNEL_REPLAY_OPTION_RESTORE_BEFORE_PASS_ENTER`` in ``replay_options->flags``
during ``CONFIG`` ``PHASE_ENTER``. The SDK then waits for the restore before entering the next pass.
This keeps the restore from overwriting those writes or appearing in the trace.

In-tree examples
================

* ``samples/kernel_replay/basic_client_with_user_data.cpp`` — threads mutable tool state through
  ``user_data.ptr`` without a dispatch-id side table.
* ``tests/kernel-replay-dispatch/`` — custom client that loads a substitute kernel through HSA and
  replaces one pass's dispatch with its own kernel arguments and a doubled grid.
* ``tests/kernel-replay-concurrency/`` — custom client that replays one kernel and opts another
  out, asserting concurrent non-replayed work is not corrupted by snapshot/restore.
* ``tests/kernel-replay-local-context/`` — custom client that starts/stops per-service contexts
  across passes.
* ``source/lib/rocprofiler-sdk/kernel_replay/tests/`` — unit tests for configure, local context,
  and snap/restore.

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

With snapshot placement flags set, the SDK applies no limit of its own beyond that reserve, so the tool decides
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

* :ref:`kernel-replay-sdk-api` — payload, operations, dispatch counting pattern
* :ref:`kernel-replay-callback-api` — API contract and source map
* :ref:`kernel-replay-concurrency` — isolation model
* :ref:`kernel-replay-memory-snapshot` — what ``snap()`` / ``restore()`` actually do
