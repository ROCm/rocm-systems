.. meta::
   :description: How RCCL handles errors and supports fault tolerance for multi-GPU and multi-node collective communication on AMD GPUs
   :keywords: RCCL, ROCm, AMD, fault tolerance, error handling, communicator abort, shrink, grow, revoke

.. _fault-tolerance:

***************************
Fault tolerance in RCCL
***************************

Large-scale jobs running across many AMD GPUs and nodes must survive failures
such as a network link going down, an ECC error, a node crash, or a process that
exits unexpectedly. RCCL provides APIs to detect these conditions, release the
affected resources, and keep running without restarting the whole job.

RCCL inherits the NCCL error-handling model and adds AMD-specific extensions on
top of it. The APIs are declared in ``rccl.h`` and use the standard NCCL
signatures.

.. note::

   Fault tolerance relies on communicators created in non-blocking mode. With
   ``config.blocking = 0``, every RCCL call (except :cpp:func:`ncclCommDestroy`
   and :cpp:func:`ncclCommAbort`) returns immediately, so the application can
   react to a hang or a failure instead of being stuck inside a collective.

.. _ft-error-codes:

Error handling and communicator abort
=====================================

Every RCCL call returns an ``ncclResult_t`` code. Set ``NCCL_DEBUG=WARN`` to
print a human-readable message on error, or ``NCCL_DEBUG=INFO`` to also print the
call stack.

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - Error
     - Description
     - Handling
   * - ``ncclSuccess``
     - No error.
     - None.
   * - ``ncclUnhandledCudaError``
     - Error during a HIP (ROCm runtime) call.
     - Fatal. Abort the communicator and re-create it.
   * - ``ncclSystemError``
     - Error during a system call, for example a network failure.
     - Fatal. Abort the communicator and re-create it.
   * - ``ncclInternalError``
     - A bug inside RCCL.
     - Fatal. Abort the communicator and report the issue to AMD.
   * - ``ncclInvalidArgument``
     - An argument is invalid, for example a ``NULL`` pointer.
     - Non-fatal. The call had no effect; the communicator is still usable.
   * - ``ncclInvalidUsage``
     - The sequence of RCCL calls is invalid.
     - Fatal. Abort the communicator and re-create it.
   * - ``ncclRemoteError``
     - A remote process exited or a network error occurred.
     - Use :ref:`ft-shrink` to keep the surviving ranks, or abort and re-create the communicator.
   * - ``ncclInProgress``
     - The call is still running (non-blocking mode).
     - Poll with :cpp:func:`ncclCommGetAsyncError`.
   * - ``ncclTimeout``
     - An operation exceeded its time limit, for example an unresponsive peer.
     - Use :ref:`ft-shrink` to keep the surviving ranks, or abort and re-create the communicator.

Stop issuing collectives on the affected communicator. Keep the parent handle
until recovery completes if you plan to shrink it. :cpp:func:`ncclCommAbort`
destroys the handle. After abort, recovery requires a new communicator.

.. _async-errors:

Asynchronous errors
===================

Network failures are not reported by the originating call; they surface later
through :cpp:func:`ncclCommGetAsyncError`. In non-blocking mode, poll it until the
communicator leaves the ``ncclInProgress`` state, yielding the CPU between checks.

.. code-block:: cpp

   #include <sched.h>

   // Wait for a non-blocking communicator to reach a terminal state.
   ncclResult_t waitForAsyncResult(ncclComm_t comm) {
       ncclResult_t state = ncclInProgress;
       while (state == ncclInProgress) {
           ncclResult_t err = ncclCommGetAsyncError(comm, &state);
           if (err != ncclSuccess) return err;   // failed to query the state
           if (state == ncclInProgress) sched_yield();
       }
       return state;
   }

When waiting for a collective to finish, query the stream and poll for
asynchronous errors at the same time, instead of blocking in
``hipStreamSynchronize``, which can hang forever if a peer has failed.

.. code-block:: cpp

   int streamSyncWithAbort(hipStream_t stream, ncclComm_t comm) {
       while (true) {
           hipError_t hipErr = hipStreamQuery(stream);
           if (hipErr == hipSuccess) return 0;                 // collective done
           if (hipErr != hipErrorNotReady) return 1;           // HIP failure

           ncclResult_t asyncErr = ncclSuccess;
           ncclResult_t rc = ncclCommGetAsyncError(comm, &asyncErr);
           if (rc != ncclSuccess || (asyncErr != ncclSuccess && asyncErr != ncclInProgress)) {
               ncclCommAbort(comm);
               return 2;
           }
           sched_yield();
       }
   }

.. _ft-symmetric-abort:

Aborting symmetric-memory collectives
=====================================

Collectives that run on symmetric memory are served by the built-in symmetric
kernels, which exchange data directly between peer GPUs instead of going through
a proxy thread. A rank that never reaches the collective therefore leaves its
peers parked inside a device-side spin loop, where the host cannot see them.

Because there is no proxy thread and no device-side timeout on this path, neither
:cpp:func:`ncclCommGetAsyncError` nor a communicator timeout will ever report the
missing peer. Deciding when to give up is therefore the caller's responsibility:
drive the abort from your own deadline or an out-of-band watchdog, not from a loop
waiting for an async error that never arrives.

:cpp:func:`ncclCommAbort` releases the parked kernels and the stream drains, with
a short delay because the abort flag is only sampled periodically. The same rules
as in :ref:`ft-recovery` apply: the communicator must be non-blocking and no
thread may be inside an RCCL call when :cpp:func:`ncclCommAbort` is invoked.

.. note::

   Symmetric memory requires ``NCCL_CUMEM_ENABLE=1`` and a host platform that
   supports virtual memory management. When symmetric memory is unavailable,
   collectives fall back to the general kernels, whose abort path is handled by
   the proxy thread instead.

.. _ft-recovery:

Recovering from a failure
=========================

RCCL offers several recovery strategies, depending on how much of the job you
want to preserve:

* **Abort and re-create** the whole communicator -- a coarse, job-wide restart.
* **Shrink** to drop the failed ranks and keep running with the survivors.
* **Grow** to bring replacement ranks back in and return to full size.
* **Revoke** (RCCL-specific) to abort in-flight work without destroying the
  communicator, so it can be reused as a parent for a later shrink or grow.

Abort requires non-blocking communicators, and no thread may be inside an RCCL
call when :cpp:func:`ncclCommAbort` is invoked.

.. _ft-shrink:

Shrinking a communicator
========================

:cpp:func:`ncclCommShrink` creates a new communicator by removing ranks from an
existing one. Only the ranks that remain call it; the excluded ranks must not.
Remaining ranks are renumbered contiguously, preserving their relative order.

All survivors must agree on the same list of ranks **in the parent communicator**.
A launcher can record each worker's rank when it starts, observe a process exit,
and send the exclusion list to the survivors over a separate control channel.
:cpp:func:`ncclCommGetAsyncError` reports a communicator's state. It does not
identify a failed rank. An incomplete ``rcclras -v`` snapshot means that data is
missing and can also result from loss of connectivity.

The example below runs on each survivor with a non-blocking parent. Once the
launcher has distributed the exclusion list, each survivor revokes the parent,
waits for revoke to finish, and then shrinks it. The asynchronous shrink is
started on the parent. Wait for its completion before reading the child handle.
The example uses ``waitForAsyncResult`` from :ref:`async-errors`. The caller
owns the output handle and coordinates cleanup or restart if recovery fails.
Use an application watchdog to bound recovery if another survivor stops responding.

.. code-block:: cpp

   ncclResult_t recoverSurvivors(ncclComm_t parent, int* excluded, int count,
                                 ncclComm_t* child) {
       ncclResult_t rc = ncclCommRevoke(parent, NCCL_REVOKE_DEFAULT);
       if (rc != ncclSuccess && rc != ncclInProgress) return rc;
       rc = waitForAsyncResult(parent);
       if (rc != ncclSuccess) return rc;

       rc = ncclCommShrink(parent, excluded, count, child, nullptr, NCCL_SHRINK_DEFAULT);
       if (rc != ncclSuccess && rc != ncclInProgress) return rc;
       for (;;) {
           rc = waitForAsyncResult(parent);
           if (rc != ncclSuccess) return rc;
           // The initialization thread publishes the child handle asynchronously.
           ncclComm_t ready = __atomic_load_n(child, __ATOMIC_ACQUIRE);
           if (ready != nullptr) return waitForAsyncResult(ready);
           sched_yield();
       }
   }

After this function returns ``ncclSuccess``, the survivors can call
:cpp:func:`ncclCommUserRank` and :cpp:func:`ncclCommCount` on the child and
resume collectives on it. If the launcher uses MPI, a barrier on the original
``MPI_COMM_WORLD`` still includes the failed process. Coordinate recovery on a
channel that can reach just the survivors.

Shrink flags:

* ``NCCL_SHRINK_DEFAULT`` -- the parent has no in-flight work, or it was already
  aborted by :cpp:func:`ncclCommRevoke`.
* ``NCCL_SHRINK_ABORT`` -- abort in-flight work on the parent first, then shrink.
  Use this when shrinking directly after a failure, without a preceding revoke.

Four-rank example
-----------------

In a single-node run with one process per GPU, parent ranks 0, 1, 2 and 3
contributed 1, 2, 3 and 4 to an all-reduce. All four received 10. The launcher
then stopped rank 2 **between collectives** and confirmed the exit of its child
process. The first ``rcclras -v`` snapshot after the exit showed ``INCOMPLETE``
and identified rank 2 on GPU 2. A later snapshot also showed ``DEAD`` for that
process, meaning that RAS could no longer reach it.

In this run, the launcher supplied ``{2}`` to all three survivors. They used
``NCCL_SHRINK_ABORT`` directly on the idle parent. Original ranks 0, 1 and 3
became child ranks 0, 1 and 2, on the same GPUs as before. Ten consecutive
all-reduces on the child returned ``1 + 2 + 4 = 7`` on every survivor.
Repeating the run with ``recoverSurvivors`` above gave the same ranks and sums.
In the direct-shrink run, ``rcclras -v`` showed both communicators:

.. code-block:: text

   Group     Comms     Nodes     Ranks     Ranks     Ranks    Status  Errors
       #  in group  per comm  per node  per comm  in group
       0         1         1         3         4         3   RUNNING  INCOMPLETE
       1         1         1         3         3         3   RUNNING      OK

.. _ft-grow:

Growing a communicator
======================

:cpp:func:`ncclCommGrow` creates a new communicator by adding ranks. A
coordinator generates a unique ID with :cpp:func:`ncclCommGetUniqueId` and
distributes it to the new ranks out of band (here using ``MPI_Bcast``).

* Existing root (coordinator): ``comm`` set, ``uniqueId = &growId``, ``rank = -1``.
* Existing non-root ranks: ``comm`` set, ``uniqueId = NULL``, ``rank = -1``.
* New ranks: ``comm = NULL``, ``uniqueId = &growId``, ``rank =`` the assigned rank
  (a non-NULL ``uniqueId`` is required here).

.. code-block:: cpp

   // Grow a communicator of `existing` ranks up to `newTotal` ranks.
   ncclComm_t newComm = nullptr;

   // 1. Coordinator generates the grow ID; the new ranks need it out of band.
   ncclUniqueId growId{};
   if (myRank == 0) {
       ncclCommGetUniqueId(comm, &growId);
   }
   MPI_Bcast(&growId, sizeof(growId), MPI_BYTE, 0, MPI_COMM_WORLD);

   // 2. Each rank calls grow with the arguments for its role.
   if (myRank == 0) {
       // Existing root: passes the ID.
       ncclCommGrow(comm, newTotal, &growId, -1, &newComm, nullptr);
   } else if (myRank < existing) {
       // Existing non-root: pass NULL (grow contract in rccl.h).
       ncclCommGrow(comm, newTotal, nullptr, -1, &newComm, nullptr);
   } else {
       // New rank: comm = NULL, passes the ID and its assigned rank.
       hipSetDevice(localDevice);
       ncclCommGrow(nullptr, newTotal, &growId, myRank, &newComm, nullptr);
   }

For a non-blocking grow, pass a config with ``blocking = 0`` and poll for
completion before using the new communicator.

.. code-block:: cpp

   ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
   config.blocking = 0;

   if (myRank == 0) {
       ncclCommGrow(comm, newTotal, &growId, -1, &newComm, &config);
   } else if (myRank < existing) {
       ncclCommGrow(comm, newTotal, nullptr, -1, &newComm, &config);
   } else {
       ncclCommGrow(nullptr, newTotal, &growId, myRank, &newComm, &config);
   }

   ncclResult_t asyncErr = ncclInProgress;
   while (asyncErr == ncclInProgress) {
       ncclCommGetAsyncError(newComm, &asyncErr);
   }
   // asyncErr == ncclSuccess once the grow has completed.

   ncclCommDestroy(comm);   // parent can be released after a successful grow

Notes:

* Existing ranks keep their rank numbers; new ranks are numbered from the parent
  size upward.
* The grow ID is single-use.
* The parent must have no outstanding operations when grow is called.

.. _ft-revoke:

Revoking a communicator
=======================

:cpp:func:`ncclCommRevoke` aborts in-flight collectives **without** destroying
the communicator, so it can recover from a peer that failed mid-collective.
Output buffers of an aborted collective contain undefined data.

After a peer fails during a collective, each survivor calls
:cpp:func:`ncclCommRevoke` on the parent and waits for completion. It can then
use ``NCCL_SHRINK_DEFAULT`` with the agreed exclusion list. The code in
:ref:`ft-shrink` shows both steps for a non-blocking communicator.

Behavior:

* New collectives on a revoked communicator return ``ncclInvalidUsage``.
* A revoked communicator stays valid as a parent for :cpp:func:`ncclCommSplit`
  and :cpp:func:`ncclCommShrink`, and can be torn down with
  :cpp:func:`ncclCommDestroy`.
* Revoking twice returns ``ncclInvalidArgument``.
* :cpp:func:`ncclCommFinalize` on a revoked communicator returns
  ``ncclInvalidUsage`` -- use :cpp:func:`ncclCommDestroy` instead.
* ``revokeFlags`` must be ``NCCL_REVOKE_DEFAULT``.

.. _ft-finalize-destroy:

Finalizing and destroying
=========================

For a clean shutdown, call :cpp:func:`ncclCommFinalize` to drain outstanding
operations, then :cpp:func:`ncclCommDestroy` to free resources.

.. code-block:: cpp

   // Clean shutdown: drain, then free.
   ncclCommFinalize(comm);                 // moves comm to ncclInProgress

   ncclResult_t state = ncclInProgress;
   while (state == ncclInProgress) {       // wait until globally quiescent
       ncclCommGetAsyncError(comm, &state);
   }

   ncclCommDestroy(comm);                  // non-blocking once state is ncclSuccess

Do not access a communicator after it is destroyed. Use
:cpp:func:`ncclCommAbort` instead when the communicator is in a bad state and
outstanding operations cannot be drained.
