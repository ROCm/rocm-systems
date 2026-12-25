.. meta::
    :description: ROCprofiler-SDK range replay callback tracing API for custom tools
    :keywords: ROCprofiler-SDK API reference, range replay, kernel replay, roctx, callback tracing, experimental

.. _range-replay-sdk-api:

ROCprofiler-SDK range replay (experimental)
============================================

Range replay re-executes **a phase of the application's own code** inside one application run,
restoring device memory (and registered host memory) to the phase's entry state before each
re-execution so every pass observes identical inputs. Where :ref:`kernel-replay-sdk-api` repeats one
dispatch, range replay repeats a phase — an iteration, a layer, a collective step — whose kernels
feed each other and therefore cannot be measured one at a time.

.. warning::

   This API is experimental. The tool-side public header is
   ``<rocprofiler-sdk/experimental/range_replay.h>``, and the primary application-side front-end is
   ``<rocprofiler-sdk-roctx/roctx.h>``. The domain, payload, and entry points are expected to change
   before a stable release.

For the model, the carve-outs, and the source map, see :ref:`range-replay-conceptual`. For the full
API contract see :ref:`range-replay-callback-api`; for what makes a range replayable and why one gets
declined see :ref:`range-replay-soundness`.

Configure the domain
--------------------

.. code-block:: cpp

    rocprofiler_context_id_t ctx{};
    rocprofiler_create_context(&ctx);

    rocprofiler_configure_callback_tracing_service(
        ctx,
        ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY,
        nullptr,  // all operations: CONFIG, PASS, and CLOSE
        0,
        tool_range_replay_callback,
        nullptr);

    rocprofiler_start_context(ctx);

The domain is single-subscriber: a second context configuring it gets
``ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED``, because a range runs one plan. Configuring
it also enables the device-allocation tracker used for snapshot and restore, enables HSA queue
interception, and wires the replayable ROCTx API table. A process that never configures the domain
pays none of those costs.

Mark a range (primary: ROCTx function-call API)
-----------------------------------------------

The primary application-facing workflow uses ordinary ROCTx calls from
``<rocprofiler-sdk-roctx/roctx.h>`` and links only ``librocprofiler-sdk-roctx`` — no experimental
SDK header, no ``<setjmp.h>``, and no explicit macro.

On x86-64 Linux with GCC or Clang (unless ``ROCTX_DISABLE_RANGE_REPLAY`` is defined),
``roctxRangePushA()`` binds to ``roctxRangePushAReplayable`` and is declared
``__attribute__((returns_twice))``. When a tool requests replay for that range, the assembly stub
(``roctx_stub.S``) tail-calls ``__sigsetjmp`` in the caller's stack frame so that the matching
``roctxRangePop()`` restores device memory and registered host memory and ``siglongjmp``\ s back for
each extra pass. Binaries compiled against an older ``roctx.h`` or with
``-DROCTX_DISABLE_RANGE_REPLAY`` bind to the plain ``roctxRangePushA`` symbol and are never
replayed.

.. code-block:: cpp

    #include <rocprofiler-sdk-roctx/roctx.h>

    roctxTrackHostMemory(&host_state, sizeof(host_state));
    hipDeviceSynchronize();  // every participating device; async copies included

    const int pass = roctxRangePushA("step_chain");
    {
        // Put C++ objects with non-trivial destructors in a nested block or helper function.
        // Guard once-only side effects with `if (pass == 0)`.
        // Nested roctxRangePushA / roctxRangePop calls run as ordinary markers.
        time_step();
        hipDeviceSynchronize();  // again on every pass, before pop
    }
    roctxRangePop();  // rewinds and replays passes 1..N-1, then closes and returns

When a range is opened through ``roctxRangePushA()``:

* The tool receives the range's string label in ``data->range_name`` on ``CONFIG``, ``PASS``, and
  ``CLOSE``, and an FNV-1a 64-bit hash of that label in ``data->range_id``.
* ``roctxRangePushA()`` returns ``0`` on the initial execution (pass 0) and the 1-based pass index
  on each replayed pass; when the range is not replayed it returns the ordinary nesting level.
* If the tool opts a range out (leaving ``pass_count_cb`` ``NULL`` or returning ``1``), the range
  closes immediately without discarding pending ``roctxTrackHostMemory()`` registrations and without
  blocking an inner ROCTx range from being replayed.
* Nested ``roctxRangePushA()`` / ``roctxRangePop()`` pairs inside an active replayed range execute
  as ordinary markers on every pass.

Side / removable option: ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`` macro
----------------------------------------------------------------------

.. note::

   The macro front-end is a **temporary, removable option** planned for removal in favor of the
   ROCTx function-call front-end above. Both ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`` and
   ``rocprofiler_range_replay_host_jmpbuf()`` are guarded by
   ``#if !defined(ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO)``. Define
   ``-DROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO`` to verify builds without the macro surface.

Applications that cannot use ``librocprofiler-sdk-roctx`` (or that target non-x86-64 platforms where
the ``roctx_stub.S`` trampoline is not active) can open a range with the macro in
``<rocprofiler-sdk/experimental/range_replay.h>`` and close it with
``rocprofiler_range_replay_end()``:

.. code-block:: cpp

    #include <rocprofiler-sdk/experimental/range_replay.h>
    #include <setjmp.h>

    rocprofiler_status_t status;
    rocprofiler_range_replay_host_track_memory(&host_state, sizeof(host_state));
    hipDeviceSynchronize();  // every device that will participate; copies included
    ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(iteration_index, status);  // CONFIG on first entry only

    // ... time steps: kernels, copies, memsets, graphs, host computation ...

    hipDeviceSynchronize();          // again on every pass, before end
    rocprofiler_range_replay_end();  // jumps back for passes 1..N-1, then CLOSE and return

``rocprofiler_range_replay_get_host_pass()`` tells host code which pass it is on (``0`` on pass 0,
``1..N-1`` on replayed passes), so once-only side effects stay on pass 0. Ranges opened via
``rocprofiler_range_replay_begin()`` set ``data->range_name`` to ``NULL`` and do not nest. Calling
``rocprofiler_range_replay_begin()`` directly without the macro observes the range but never
re-executes it: the application runs the range once and ``CLOSE`` reports
``ROCPROFILER_RANGE_REPLAY_STATUS_HOST_JMP_NOT_SET``.

Function-call vs. macro front-end
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Aspect
     - ROCTx function-call API (primary)
     - ``HOST_BEGIN`` macro (side / removable)
   * - Application header & link target
     - ``<rocprofiler-sdk-roctx/roctx.h>``, link ``librocprofiler-sdk-roctx``
     - ``<rocprofiler-sdk/experimental/range_replay.h>`` + ``<setjmp.h>``, link SDK or ``dlsym``
   * - Compiler / jump mechanism
     - ``roctxRangePushAReplayable`` with ``returns_twice`` + ``roctx_stub.S`` tail-call to
       ``__sigsetjmp``
     - ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`` expands ``sigsetjmp`` directly in caller frame
   * - Old-binary safety
     - Automatic: older binaries bind to plain ``roctxRangePushA`` and are never replayed
     - N/A (requires compiling new macro call sites)
   * - Compile-time opt-out
     - ``-DROCTX_DISABLE_RANGE_REPLAY``
     - ``-DROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO`` (removes macro + accessor)
   * - Range identification in tool
     - ``data->range_name`` (ROCTx string) and ``data->range_id`` (FNV-1a hash)
     - ``data->range_id`` (caller-chosen ``uint64_t``); ``data->range_name`` is ``NULL``
   * - Pass index in application
     - Return value of ``roctxRangePushA()`` (or ``rocprofiler_range_replay_get_host_pass()``)
     - ``rocprofiler_range_replay_get_host_pass()``
   * - Host memory registration
     - ``roctxTrackHostMemory(ptr, size)``
     - ``rocprofiler_range_replay_host_track_memory(ptr, size)``
   * - Nested ranges
     - Nested ``roctxRangePushA`` / ``roctxRangePop`` run as normal markers
     - Not allowed (``begin`` returns ``ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT``)
   * - Lifecycle status
     - Primary supported front-end
     - Temporary; planned for removal with macro samples/tests

See :ref:`range-replay-host` for the full application contract (same thread and frame, no C++
objects with non-trivial destructors live across the jump, ``volatile`` for modified enclosing
locals, GPU synchronization before push/pop, balanced allocations).

Operations and payload
----------------------

Cast ``record.payload`` to ``rocprofiler_callback_tracing_range_replay_data_t*``.

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Operation
     - Phase
     - Tool responsibility
   * - ``ROCPROFILER_RANGE_REPLAY_CONFIG``
     - ``PHASE_ENTER``
     - Inspect ``range_name`` / ``range_id`` and set ``pass_count_cb``. Optionally set
       ``replay_continue_cb``. May stash per-range state in ``user_data``, which every later
       callback for this range receives.
   * - ``ROCPROFILER_RANGE_REPLAY_CONFIG``
     - ``PHASE_EXIT``
     - Configuration exchange complete. Both phases run synchronously when the range opens
       (inside ``roctxRangePushA()`` or ``rocprofiler_range_replay_begin()``); the range has not
       executed yet.
   * - ``ROCPROFILER_RANGE_REPLAY_PASS``
     - ``PHASE_ENTER``
     - Read ``current_pass`` / ``total_passes`` / ``range_name``. Optionally call
       ``replay_local_start_context_cb`` / ``replay_local_stop_context_cb``.
   * - ``ROCPROFILER_RANGE_REPLAY_PASS``
     - ``PHASE_EXIT``
     - Pass complete; ``replay_continue_cb`` (if set) runs after this.
   * - ``ROCPROFILER_RANGE_REPLAY_CLOSE``
     - both
     - Read ``status``, ``dispatch_count``, ``divergence_count``, and ``range_name``. Delivered
       exactly once per opened range, including for a range that was declined before any pass ran.

``current_pass`` is 1-based: pass 0 is the application's own execution of the range, which the SDK
observes rather than drives, so it raises no ``PASS`` callback. A tool that wants a particular
counter group collected on the live run must have it active before the range opens.

Pass count
----------

Same semantics as kernel replay, with pass 0 reinterpreted as the application's own execution:

* ``NULL`` — the range is observed but never re-executed.
* returns ``1`` — same as ``NULL``.
* returns ``N > 1`` — the range is re-executed ``N - 1`` times; ``replay_continue_cb`` may still
  stop early.
* returns ``0`` — indefinite; ``replay_continue_cb`` is required.

An opt-out still produces a ``CLOSE`` callback, with status
``ROCPROFILER_RANGE_REPLAY_STATUS_NO_PASS_COUNT``, so a tool can tell its own decision apart from an
SDK decline.

Handling declines
-----------------

``roctxRangePop()`` and ``rocprofiler_range_replay_end()`` complete normally whether or not the
range was replayed. The outcome is the ``CLOSE`` callback's ``status``: ``REPLAYED`` when at least
one extra pass ran, otherwise the reason. A declined range is not an error — the application's own
execution is never altered — but a tool that aggregates per-pass measurements must drop a declined
range's data rather than treat its single pass as a complete set.

Host replay is the only replay path; legacy packet-replay decline statuses have been removed from
``rocprofiler_range_replay_status_t``. The statuses a tool is most likely to see in practice are:

* ``ROCPROFILER_RANGE_REPLAY_STATUS_FENCE_TIMEOUT`` — GPU work on some agent did not finish within
  ``ROCPROFILER_RANGE_REPLAY_HOST_FENCE_TIMEOUT_MS`` (default 60000 ms).
* ``ROCPROFILER_RANGE_REPLAY_STATUS_CONCURRENT_DISPATCH`` — another thread dispatched to a GPU while
  the range was open.
* ``ROCPROFILER_RANGE_REPLAY_STATUS_MEMORY_COPY_IN_RANGE`` — another thread copied into device
  memory while the range was open.
* ``ROCPROFILER_RANGE_REPLAY_STATUS_ALLOCATION_CHANGED_IN_RANGE`` — the range leaked, freed, or
  replaced a tracked device allocation across a pass.
* ``ROCPROFILER_RANGE_REPLAY_STATUS_CODE_OBJECT_CHANGED_IN_RANGE`` — a code object was unloaded
  while the range was open.
* ``ROCPROFILER_RANGE_REPLAY_STATUS_HOST_JMP_NOT_SET`` — on the removable direct-SDK path, the tool
  requested replay but the application called ``rocprofiler_range_replay_begin()`` without arming
  ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN``.

See :ref:`range-replay-soundness` for the complete status table.

Verifying a range once
----------------------

Setting ``ROCPROFILER_RANGE_REPLAY_VERIFY=1`` in the environment makes the SDK hash the snapshot
regions (device allocations and registered host regions) after the application's execution and again
after the final pass, reporting how many differ as ``divergence_count`` on ``CLOSE`` (or declining
with ``SNAPSHOT_FAILED`` if a verification snapshot cannot be captured). A non-zero value means the
range reads state the snapshot does not cover, so its passes describe different inputs even though
every eligibility check passed. Use it to validate a range during tool development and leave it off
afterwards.

Doxygen
-------

The payload is in the ``CALLBACK_TRACING_SERVICE`` group, and the ROCTx functions are in the
``range_group`` group:

* :ref:`callback_tracing_reference`
* :ref:`ranges_information_reference`
* Headers: ``source/include/rocprofiler-sdk-roctx/roctx.h``,
  ``source/include/rocprofiler-sdk/experimental/range_replay.h``

See also
--------

* :ref:`range-replay-conceptual` — the model and its carve-outs
* :ref:`range-replay-callback-api` — API contract
* :ref:`range-replay-soundness` — what makes a range replayable
* :ref:`range-replay-host` — host replay via ROCTx function calls and the removable ``HOST_BEGIN`` macro
* :ref:`kernel-replay-sdk-api` — the single-dispatch counterpart
