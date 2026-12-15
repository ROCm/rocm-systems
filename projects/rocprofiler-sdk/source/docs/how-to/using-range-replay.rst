.. meta::
  :description: Using the ROCprofiler-SDK range replay callback domain from a custom tool
  :keywords: rocprofiler-sdk, range replay, callback tracing, RANGE_REPLAY, host replay, custom tool

.. _using-range-replay:

==================
Using range replay
==================

Range replay is a ROCprofiler-SDK service that runs a marked phase of a GPU application more than
once inside one run of the application. A phase is the code between a begin marker and an end
marker, for example one time step or one training iteration. Before every pass after the first, the
SDK restores GPU memory, and the host memory the application registered, to what they held when the
phase began. Your tool decides how many passes there are and what each pass collects.

Here are the benefits of building range replay into your own tool:

- **One run:** The tool measures the same phase several ways without starting the application
  again.
- **Your choice of measurement:** The service isn't tied to hardware counters. A pass can collect
  counters, timing, or anything else the tool can turn on for a pass.
- **Your choice of phases and passes:** The tool sets the pass count for each phase, can stop
  early, and can leave a phase alone.
- **A reported outcome:** The SDK tells the tool whether each phase was repeated, and if not, why.

To use range replay from the command line without writing a tool, see
:ref:`using-range-replay-rocprofv3`. ``rocprofv3`` uses this service to collect one counter group
per pass. For how the service works inside the SDK, see :ref:`range-replay-conceptual`. For the
payload fields, see :ref:`range-replay-sdk-api`.

.. warning::

   Range replay is **experimental**. The public header is
   ``<rocprofiler-sdk/experimental/range_replay.h>``. The callback domain, the payload, and the
   functions can change.

What a tool can customize
=========================

.. list-table::
   :header-rows: 1
   :widths: 26 46 28

   * - What you choose
     - How
     - Tested by
   * - Which phases are repeated
     - Return 1 from ``pass_count_cb``, or leave it unset, for a ``range_id`` you want left alone.
     - ``samples/range_replay/opt_out_client.cpp``
   * - How many passes a phase gets
     - Return the number from ``pass_count_cb``. The count includes the application's own run.
     - ``samples/range_replay/basic_client.cpp``
   * - When to stop
     - Return 0 from ``pass_count_cb`` and set ``replay_continue_cb``. The SDK asks after every
       pass.
     - ``test-range-replay-host-continue-cb``
   * - What each pass collects
     - Start or stop a context from the ``PASS`` callback. See `Collect a different service on
       each pass`_.
     - ``test-range-replay-host-local-stop``
   * - State carried across the callbacks
     - Write ``user_data`` during ``CONFIG``. Every later callback for that phase receives it.
     - ---
   * - What happens when a phase can't be repeated
     - Read ``status`` on ``CLOSE`` and keep or drop the phase's results.
     - ``samples/range_replay/decline_client.cpp``
   * - A check that the passes matched
     - Set ``ROCPROF_RANGE_REPLAY_VERIFY=1`` and read ``divergence_count`` on ``CLOSE``.
     - ``range-replay-host`` sample test

The application chooses where a phase begins and ends, which host memory is restored, and which
work happens only once. See `Mark a phase in the application`_.

Configure the service
=====================

Range replay is a callback tracing domain, ``ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY``. There is
no separate configure function. Only one context can subscribe. A second call returns
``ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED``, because a phase has one pass count.

.. code-block:: cpp

   rocprofiler_context_id_t ctx{};
   rocprofiler_create_context(&ctx);

   rocprofiler_configure_callback_tracing_service(
       ctx,
       ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY,
       nullptr,  // CONFIG, PASS, and CLOSE
       0,
       tool_range_replay_callback,
       nullptr);

   rocprofiler_start_context(ctx);

Configuring the domain turns on the allocation tracker the snapshot uses, and turns on HSA queue
interception. A process that never configures the domain pays neither cost.

Set the pass count and ask for host replay
==========================================

The SDK calls the tool three times for a phase:

.. list-table::
   :header-rows: 1
   :widths: 16 30 54

   * - Operation
     - When
     - What the tool does
   * - ``CONFIG``
     - Once, when the application opens the phase
     - Sets ``pass_count_cb`` and ``host_replay``, and optionally ``replay_continue_cb``.
   * - ``PASS``
     - Before and after each repeated pass
     - Reads ``current_pass``, and starts or stops contexts for the pass.
   * - ``CLOSE``
     - Once, after the last pass
     - Reads ``status``, ``dispatch_count``, and ``divergence_count``.

.. code-block:: cpp

   uint64_t
   tool_pass_count(uint64_t /* range_id */, rocprofiler_user_data_t /* user_data */)
   {
       return 4;   // pass 0 is the application's run; passes 1 to 3 are repeated
   }

   void
   tool_range_replay_callback(rocprofiler_callback_tracing_record_t record,
                              rocprofiler_user_data_t* /* user_data */,
                              void* /* callback_args */)
   {
       if(record.kind != ROCPROFILER_CALLBACK_TRACING_RANGE_REPLAY) return;
       if(record.phase != ROCPROFILER_CALLBACK_PHASE_ENTER) return;

       auto* data =
           static_cast<rocprofiler_callback_tracing_range_replay_data_t*>(record.payload);

       switch(record.operation)
       {
           case ROCPROFILER_RANGE_REPLAY_CONFIG:
               data->pass_count_cb = tool_pass_count;
               data->host_replay   = 1;   // required for any repeated pass
               // optional: data->replay_continue_cb = tool_continue;
               break;
           case ROCPROFILER_RANGE_REPLAY_PASS:
               // data->current_pass is 1 on the first repeated pass.
               break;
           case ROCPROFILER_RANGE_REPLAY_CLOSE:
               // data->status, data->dispatch_count, data->divergence_count
               break;
           default: break;
       }
   }

``host_replay`` must be set. With host replay, every repeated pass runs the application's own code
between the markers again. The SDK in this version doesn't repeat a phase any other way: a tool that
leaves ``host_replay`` at 0 and asks for more than one pass gets one run of the phase and the status
``PACKET_REPLAY_UNSUPPORTED``.

Pass 0 is the application's own run of the phase. It is already under way when ``CONFIG`` arrives,
and it raises no ``PASS`` callback. Enable a service that must see pass 0 before the application
opens the phase.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``pass_count_cb``
     - What the SDK does
   * - Left ``NULL``, or returns 1
     - The phase runs once. ``CLOSE`` reports ``NO_PASS_COUNT``.
   * - Returns ``N`` greater than 1
     - The phase is repeated ``N - 1`` times. ``replay_continue_cb``, when set, can stop it sooner.
   * - Returns 0, with ``replay_continue_cb`` set
     - The phase is repeated until ``replay_continue_cb`` returns 0.
   * - Returns 0, with ``replay_continue_cb`` unset
     - The phase runs once.

Mark a phase in the application
===============================

The application opens a phase with the ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN`` macro and closes it
with ``rocprofiler_range_replay_end``. Use the macro, not ``rocprofiler_range_replay_begin``: the
macro places the return point for the repeated passes in the calling function. A phase opened
without it runs once, with the status ``HOST_JMP_NOT_SET``.

.. code-block:: cpp

   #include <rocprofiler-sdk/experimental/range_replay.h>

   rocprofiler_range_replay_host_track_memory(&step_count, sizeof(step_count));
   hipDeviceSynchronize();

   rocprofiler_status_t status = ROCPROFILER_STATUS_SUCCESS;
   ROCPROFILER_RANGE_REPLAY_HOST_BEGIN(1, status);    // 1 is the range_id the tool receives

   // ... the phase: kernel launches, copies, host code ...

   hipDeviceSynchronize();
   rocprofiler_range_replay_end();

``rocprofiler_range_replay_end`` doesn't return until the last pass has finished. After each
earlier pass it restores memory and execution continues from the begin macro.

The application also has three choices of its own:

- **Where the phase begins and ends.** A phase belongs to one thread and one function, and phases
  don't nest.
- **Which host memory is restored.** ``rocprofiler_range_replay_host_track_memory`` registers a
  region. Device memory is restored without registration.
- **Which work happens once.** ``rocprofiler_range_replay_get_host_pass`` returns 0 during the
  application's own run and 1, 2, and so on during the repeated passes, so the phase can skip
  output or communication on the repeats.

The code inside a phase has to follow rules, because execution jumps back to the begin macro. They
are listed in :ref:`range-replay-host-contract`. A complete application is in
:ref:`using-range-replay-rocprofv3`.

Read the outcome
================

``rocprofiler_range_replay_end`` returns success whether or not the phase was repeated. The outcome
is ``status`` in the ``CLOSE`` callback:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - ``status``
     - Meaning
   * - ``REPLAYED``
     - At least one repeated pass ran.
   * - ``NO_PASS_COUNT``
     - The tool asked for one pass.
   * - ``PACKET_REPLAY_UNSUPPORTED``
     - The tool asked for more than one pass and didn't set ``host_replay``.
   * - ``HOST_JMP_NOT_SET``
     - The application didn't open the phase with ``ROCPROFILER_RANGE_REPLAY_HOST_BEGIN``.
   * - ``CONCURRENT_DISPATCH``
     - Another thread launched work on the GPU during the phase, or GPU work didn't finish in
       time.
   * - ``ALLOCATION_CHANGED_IN_RANGE``
     - The phase allocated device memory it didn't free, or freed memory it didn't allocate.
   * - ``SNAPSHOT_FAILED``
     - The SDK couldn't save device memory, for example because there was no room.

The other values of ``rocprofiler_range_replay_status_t`` are in :ref:`range-replay-sdk-api`.

When the status isn't ``REPLAYED``, the phase ran once, as it would without the tool, and the
application's results are unchanged. Discard what the tool expected from the later passes. The
reasons a phase is declined are in :ref:`using-range-replay-rocprofv3` and
:ref:`range-replay-soundness`.

Collect a different service on each pass
========================================

During ``PASS`` with ``ROCPROFILER_CALLBACK_PHASE_ENTER``, the payload carries two functions,
``replay_local_start_context_cb`` and ``replay_local_stop_context_cb``. Each takes a context and
turns it on or off for the rest of the phase. With them, a tool gives each service its own context
and chooses the passes each one collects on.

The following callback collects counters during the application's own run and the first repeated
pass, then stops them:

.. code-block:: cpp

   case ROCPROFILER_RANGE_REPLAY_PASS:
       if(data->current_pass == 2 && data->replay_local_stop_context_cb != nullptr)
           data->replay_local_stop_context_cb(counters_ctx);
       break;

The rules are the same as for kernel replay (:ref:`kernel-replay-callback-api`):

- The functions can only be called from the ``PASS`` callback with
  ``ROCPROFILER_CALLBACK_PHASE_ENTER``.
- A change stays in effect for the later passes of the phase, until the tool changes it again.
- A change ends when the phase closes.
- A context that the tool has stopped with ``rocprofiler_stop_context`` can't be started this way.

In this version, the tests cover stopping dispatch counter collection on a pass. Dispatch thread
trace (:ref:`using-thread-trace`) and SPM (:ref:`using-spm`) use the same per-pass control under
kernel replay, but they aren't tested with range replay in this version. PC sampling
(:ref:`using-pc-sampling`) is collected for the whole GPU and doesn't follow these functions.

Samples and tests
=================

``samples/range_replay/`` has a HIP application and three tools, built with
``-DROCPROFILER_BUILD_SAMPLES=ON``. The tools are loaded into the application with
``LD_PRELOAD``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Sample test
     - What it shows
   * - ``range-replay-host``
     - ``basic_client.cpp`` with host replay. Four passes, three ``PASS`` callbacks, the status
       ``REPLAYED``, and a divergence count of 0.
   * - ``range-replay-basic``
     - ``basic_client.cpp`` without ``host_replay``. The phase runs once, with the status
       ``PACKET_REPLAY_UNSUPPORTED``.
   * - ``range-replay-opt-out``
     - ``opt_out_client.cpp``. ``pass_count_cb`` is left unset, and the status is
       ``NO_PASS_COUNT``.
   * - ``range-replay-decline``
     - ``decline_client.cpp``. A phase that isn't repeated, with the application's result
       unchanged.

``tests/range-replay-host/`` has a larger application, a time-stepping loop, with tests for a HIP
graph launch inside the phase, memory allocated and freed inside the phase, early exit, and a
per-pass stop of counter collection.

Configuration and overheads
===========================

Checking that the passes match
------------------------------

Set ``ROCPROF_RANGE_REPLAY_VERIFY=1`` while you develop a tool. ``divergence_count`` on ``CLOSE``
is then the number of saved memory regions that differed between the end of the application's own
run and the end of the last pass. A count of 0 means the last pass ended with the same memory as
the first.

The comparison is byte for byte, so a kernel that uses floating-point atomic operations can report
a difference even when its inputs matched. The check reads the saved memory one more time. Leave
the variable unset once the tool works. See :ref:`range-replay-soundness`.

What the application observes
-----------------------------

The repeated passes are more trips through the application's code. Anything the phase prints,
writes, or sends happens once per pass, unless the application guards it with
``rocprofiler_range_replay_get_host_pass``. A host timer around the phase measures all the passes.

After the phase, the application continues with the memory the last pass left.

Dispatch IDs are new on every pass. Kernel replay reuses one dispatch ID for all the passes of a
kernel launch; range replay doesn't. If the tool's output has to say which pass a record came
from, record ``current_pass`` from the ``PASS`` callback.

Cost
----

A repeated phase costs one copy of the tracked device memory of every GPU, kept until the phase
closes, and one restore of that copy plus the registered host regions before each repeated pass.
The passes themselves run at the application's speed. See :ref:`range-replay-performance`.

See also
========

* :ref:`using-range-replay-rocprofv3` --- the command line, a complete example, and the rules for
  code inside a phase
* :ref:`range-replay-sdk-api` --- operations and payload
* :ref:`range-replay-callback-api` --- the callback contract and the source map
* :ref:`range-replay-host` --- how host replay is implemented and tested
* :ref:`range-replay-soundness` --- why a phase is declined
* :ref:`using-kernel-replay` --- the service that repeats one kernel launch
* :ref:`kernel-replay-memory-snapshot` --- which memory is copied
* :ref:`using-thread-trace`, :ref:`using-spm`, :ref:`using-pc-sampling` --- the services a pass
  can collect
