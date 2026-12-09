.. meta::
   :description: Configure and use the RCCL device API with GPU-initiated networking
   :keywords: RCCL, ROCm, device API, GIN, GPU-initiated networking

.. _device-api-gin:

Use the RCCL device API and GIN
********************************

The experimental RCCL device API lets GPU kernels communicate through a
device communicator (``ncclDevComm``). GPU-initiated networking (GIN) extends
that API with one-sided puts, signals, counters, and barriers across nodes.
RCCL 2.31 incorporates Device API and GIN enhancements from upstream
NCCL 2.31.2. This page describes those APIs and the limits of the AMD
host-proxy backend.

To supply a GIN backend rather than consume one, see
:ref:`using-rccl-gin-plugin`.

``NCCL_GIN_TYPE`` values for AMD backends are **not compatible with 2.30.7**:
rocSHMEM GDA moved from 5 to 6 and Anvil SDMA from 6 to 7 because NCCL 2.31
placed EFA GDA at 5. The IB proxy remains ``NCCL_GIN_TYPE=2``.

Requirements
============

GIN requires a supported network backend, symmetric memory, and collective
communicator and window setup. The validated AMD path is ``GIN_IB_PROXY``:

.. code-block:: shell

   export NCCL_GIN_TYPE=2
   export NCCL_CUMEM_ENABLE=1
   export NCCL_DMABUF_ENABLE=1

NIC fusion does not have to be disabled, and enabling it has no effect on GIN
either way: GIN and the host RMA proxy build no vNICs of their own and keep
using the physical devices, so fusion aggregates bandwidth for the regular
transport only.

The ROCm runtime and NIC driver must support exporting and registering VMM
allocations. ``NCCL_DMABUF_ENABLE=1`` is the validated registration path;
peer-memory registration can also be available on supported systems. Full GIN
connections require cross-rail reachability, so do not force
``NCCL_CROSS_NIC=0`` for world-team operations. Leave ``ginQueueDepth`` at its
default value of zero; the AMD host-proxy backend does not support a custom QP
depth.

The following snippets abbreviate error handling with ``NCCLCHECK``. Replace it
with the application's normal ``ncclResult_t`` error handling.

Before using GIN, query communicator properties and confirm that the selected
backend and Device API are available:

.. code-block:: cpp

   ncclCommProperties properties = NCCL_COMM_PROPERTIES_INITIALIZER;
   NCCLCHECK(ncclCommQueryProperties(comm, &properties));
   if (!properties.deviceApiSupport ||
       properties.ginType != NCCL_GIN_TYPE_PROXY) {
     // Select a non-GIN path or report that this configuration is unsupported.
   }

Allocate and register every communication buffer collectively:

.. code-block:: cpp

   void* buffer = nullptr;
   ncclWindow_t window = nullptr;
   NCCLCHECK(ncclMemAlloc(&buffer, bytes));
   NCCLCHECK(ncclCommWindowRegister(
       comm, buffer, bytes, &window, NCCL_WIN_COLL_SYMMETRIC));

Create a device communicator
============================

Always initialize requirements with
``NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER``. The initializer records the header
version used to compile the application.

.. code-block:: cpp

   ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
   reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
   reqs.ginContextCount = 4;       // Hint; inspect devComm.ginContextCount.
   reqs.ginSignalCount = 1;
   reqs.ginCounterCount = 1;
   reqs.barrierCount = 1;          // Generic ncclBarrierSession.
   reqs.worldGinBarrierCount = 1;

   ncclDevComm devComm{};
   NCCLCHECK(ncclDevCommCreate(comm, &reqs, &devComm));

GIN contexts and their signal, counter, and queue resources are allocated per
device communicator. Two device communicators backed by the same host
communicator therefore don't alias those resources. ``reqs.ginContextCount`` is
a request. After ``ncclDevCommCreate`` returns, ``devComm.ginContextCount`` is
the number of contexts actually allocated. Size context loops, per-context
signal tables, and ``ncclGin`` context indexes from that returned value.

RCCL rounds the request up to a multiple of the GIN connection count
(``devComm.ginConnectionCount``). That count follows the local GIN NICs, or
``NCCL_GIN_NCONNECTIONS`` when set, and is raised to ``NCCL_GIN_PROXY_NTHREADS``
when the proxy thread count is larger. It is capped at 4, then reduced to the
minimum across ranks so every rank uses the same connection count. A request of 1
context on 4 connections allocates 4 contexts; a request of 4 contexts on 3
connections allocates 6. Each connection then owns
``devComm.ginContextCount / devComm.ginConnectionCount`` contexts. The returned
count can be larger than the request and is never smaller. The signal-shadow
region is sized from this allocated count, so a context index below
``devComm.ginContextCount`` stays inside that region on every backend, including
Anvil SDMA. Kernels that cycle with ``blockIdx.x % devComm.ginContextCount``,
and barriers built with ``ncclGinAllContexts``, cover every allocated context
only when they use this returned count. This matches NCCL 2.31.2
(NVIDIA/nccl#2301).

``ginTrafficClass`` overrides the host communicator traffic class for this
device communicator. The service level of the GIN connections comes from
``NCCL_IB_SL`` when it is set, otherwise from ``ginTrafficClass`` or the host
communicator. Their RoCE traffic class comes from ``NCCL_GIN_IB_TC`` when it is
set, then from ``NCCL_IB_TC``, and only then from ``ginTrafficClass`` or the
host communicator. Setting ``NCCL_GIN_IB_TC`` moves GIN traffic to its own RoCE
traffic class while the collective and point-to-point connections keep
``NCCL_IB_TC``. InfiniBand link layers don't carry the traffic class, so
``NCCL_GIN_IB_TC`` has no effect there; GIN traffic can be separated only
through the service level, by setting ``ginTrafficClass`` and leaving
``NCCL_IB_SL`` unset. Set these values only when the fabric administrator
provides appropriate values.

Connect GIN at a custom stride
==============================

``NCCL_GIN_CONNECTION_FULL`` connects every rank. ``NCCL_GIN_CONNECTION_RAIL``
connects only the rail team. ``NCCL_GIN_CONNECTION_CUSTOM_STRIDE`` connects each
rank to the ranks a fixed number of communicator ranks away, which is denser
than a rail when the stride is smaller than the rail-team stride. The stride
is ``ginCustomStride``.

Query ``ginMinStride`` before choosing it. That value is ``1`` when the
communicator has full GIN connectivity. Otherwise it is the number of
contiguous ranks on each host, or ``INT_MAX`` when that count is not the same
on every host. ``INT_MAX`` means a custom stride cannot be used. A usable
stride is positive, a multiple of ``ginMinStride``, and no larger than the
rail-team stride from ``ncclTeamRail``. Stride ``1`` is full connectivity. The
rail stride is railed connectivity. ``NCCL_CROSS_NIC=0`` keeps GIN on the rail,
so ``ginMinStride`` rises to the rail stride and a stride that would cross
rails is rejected.

.. code-block:: cpp

   ncclCommProperties properties = NCCL_COMM_PROPERTIES_INITIALIZER;
   NCCLCHECK(ncclCommQueryProperties(comm, &properties));
   if (properties.ginMinStride == INT_MAX) {
     // This communicator has no uniform GIN stride.
     return;
   }
   int stride = properties.ginMinStride;  // or another legal multiple

   ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
   reqs.ginConnectionType = NCCL_GIN_CONNECTION_CUSTOM_STRIDE;
   reqs.ginCustomStride = stride;
   reqs.ginSignalCount = 1;
   reqs.barrierCount = 1;

A stride of ``0`` fails device-communicator creation with ``ncclInvalidUsage``.
A stride larger than the rail team, or a stride that is not a multiple of
``ginMinStride``, fails creation with ``ncclInternalError``. Puts and gets are
valid only for peers on that stride.
A generic ``ncclBarrierSession`` on the world team, with a fence that includes
``ncclGinFenceLevel::Put``, synchronizes the local team and then the ranks
connected at ``ginCustomStride``.

Device code creates an ``ncclGin`` object for one returned context:

.. code-block:: cpp

   ncclGin gin{devComm, contextIndex, NCCL_GIN_RESOURCE_SHARING_GPU};

For example, a CTA can issue a put and wait for local queue completion:

.. code-block:: cpp

   __global__ void putKernel(
       ncclDevComm devComm, ncclWindow_t source, ncclWindow_t destination,
       size_t bytes, int peer) {
     ncclGin gin{devComm, /*contextIndex=*/0};
     if (threadIdx.x == 0) {
       gin.put(ncclTeamWorld(devComm), peer,
               destination, /*destinationOffset=*/0,
               source, /*sourceOffset=*/0, bytes,
               ncclGin_WeakSignalInc{/*signal=*/0});
     }
     gin.flush(ncclCoopCta());
   }

``flush`` makes the local source buffer reusable. It does not by itself prove
remote visibility; the peer must wait for the associated signal before using
the destination bytes.

``NCCL_GIN_RESOURCE_SHARING_GPU`` permits sharing across the GPU;
``NCCL_GIN_RESOURCE_SHARING_CTA`` limits sharing to a CTA. These modes select
resource-sharing behavior on direct device backends. The AMD GIN host-proxy
backend uses the same proxy queue behavior for both modes.

Choose strong or weak signal semantics
======================================

Explicit signal types state which earlier puts become visible when a peer
observes the signal:

* A **weak signal** guarantees visibility of only the put carrying that signal.
  Use it for independent per-operation completion, as in the example above. It
  makes no guarantee about earlier puts, although a backend can order them.
* A **strong signal** also guarantees visibility of every preceding put issued
  to the same peer through the same GIN context. Use it as a publication point
  for a sequence of puts.

For example, one strong signal can publish two buffers without attaching a
signal to the first put:

.. code-block:: cpp

   if (threadIdx.x == 0) {
     auto team = ncclTeamWorld(devComm);
     gin.put(team, peer, destination, 0, source, 0, firstBytes,
             ncclGin_None{});
     gin.put(team, peer, destination, secondOffset,
             source, secondOffset, secondBytes,
             ncclGin_StrongSignalInc{/*signal=*/0});
   }
   gin.flush(ncclCoopCta());

After the peer's ``waitSignal`` returns, both puts are visible. This ordering is
limited to the same peer and GIN context. A strong signal does not publish puts
issued through another context or to another peer.

The explicit indexed actions are ``ncclGin_StrongSignalInc``,
``ncclGin_StrongSignalAdd``, ``ncclGin_WeakSignalInc``, and
``ncclGin_WeakSignalAdd``. Equivalent ``StrongVASignal`` and ``WeakVASignal``
actions target a window and offset; their window must be registered with
``NCCL_WIN_STRICT_ORDERING``.

``ginStrongSignalsRequired`` defaults to ``true`` in
``NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER``. The runtime rejects device
communicator creation if the selected backend cannot provide strong signals.
A kernel that uses only weak signals can set the field to ``false`` to permit
such a backend:

.. code-block:: cpp

   ncclDevCommRequirements reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
   reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
   reqs.ginSignalCount = 1;
   reqs.ginStrongSignalsRequired = false; // Kernel issues only weak signals.

Do not issue a strong action from a device communicator created with
``ginStrongSignalsRequired=false``; that usage is undefined. The older
``ncclGin_SignalInc``, ``ncclGin_SignalAdd``, and VA equivalents are
deprecated. Their strength is selected globally by
``ginStrongSignalsRequired``; new code should use an explicit type.

Transfer strided tiles
======================

``putTile`` and ``getTile`` move a 1- to 4-dimensional strided sub-array in a
single call, instead of one ``put`` per row. They follow the rocSHMEM tile API
(``rocshmem_tile_put``): dimension ``ndim-1`` is the innermost, extents and
strides are counted in elements, and each side has its own strides.
``dstOffset`` and ``srcOffset`` are byte offsets of the tile origin within the
windows, as for ``put``.

.. code-block:: cpp

   // Send a 64 x 32 float block from a 40-column source array into a
   // 48-column destination array on the peer.
   const size_t extents[2]    = {64, 32};
   const size_t dstStrides[2] = {48, 1};
   const size_t srcStrides[2] = {40, 1};
   gin.putTile(team, peer,
               dstWin, dstOffset, dstStrides,
               srcWin, srcOffset, srcStrides,
               extents, /*ndim=*/2, sizeof(float),
               ncclGin_WeakSignalInc{/*signal=*/0}, ncclGin_None{},
               ncclCoopCta());
   gin.flush(ncclCoopCta());

Completion matches ``put``. The remote action is delivered after the whole
tile has landed, and the local action fires once the whole source tile has
been consumed. ``getTile`` completes on ``flush``, as ``get`` does. All
threads of ``coop`` must make the call with the same arguments. The stride and
extent arrays only need to be readable by those threads, so registers, LDS or
global memory all work.

Dimensions with extent 1 are dropped. Dimensions that are packed on both sides
are merged into longer contiguous runs, so a fully packed tile becomes a
single ``put``. How the remaining runs are moved depends on the backend:

* **Anvil SDMA (type 7)**. Tiles at or below ``NCCL_GIN_ANVIL_SDMA_THRESHOLD``
  bytes are copied with IPC stores spread over every ``coop`` thread. Larger
  tiles are sent as SDMA ``LINEAR_LARGE_SUB_WINDOW`` packets, one per 2-D or
  3-D box (a 4-D tile loops over its outermost dimension). Boxes are capped
  at 128 MiB each. When there is more than one box, the ``coop`` threads post
  them in parallel.
* **Other backends**. Thread 0 of ``coop`` issues one ``put`` or ``get`` per
  contiguous run. The signal and counter are attached to the last run only.

Windows backed by host memory (``ncclGin_SegmentMixed`` or
``ncclGin_SegmentHostNuma``) always take the per-run path through ``put``.

Stream capture
==============

``ncclDevCommCreate`` switches the calling thread to relaxed stream-capture
mode while it builds the device communicator, then restores the mode the
application had set. That restore also runs when GIN setup fails, so a failed
create does not leave the thread's HIP stream-capture mode changed. On failure
the device communicator was not created; check the returned ``ncclResult_t``
and leave the capture mode alone.

Use world-team barriers and timeouts
====================================

Reserve ``worldGinBarrierCount`` slots to construct a world-team GIN barrier
without manually allocating a barrier handle:

.. code-block:: cpp

   ncclGinBarrierSession<ncclCoopCta> barrier{
       ncclCoopCta(), gin, ncclTeamTagWorld{}, barrierIndex};

   ncclResult_t result = barrier.sync(
       ncclCoopCta(), cuda::memory_order_acq_rel,
       ncclGinFenceLevel::None, timeoutCycles);

The timeout overload returns ``ncclTimeout`` if all team members don't arrive
within ``timeoutCycles``. ``ncclGinFenceLevel`` is a bitmask: ``None`` is arrival
only, ``Put`` makes inbound (and self) puts visible, ``Get`` drains local gets,
and omitting the fence argument is ``Put | Get``. ``Relaxed`` is a deprecated
alias for ``None``. Pass ``ncclGinAllContexts(devComm)`` instead of a single
``ncclGin`` when puts or gets were issued on more than one GIN context.

Barrier resources for ``ncclGinBarrierSession``,
``ncclLsaBarrierSession``, and ``ncclBarrierSession`` are separate. Reserve
``barrierCount`` for generic ``ncclBarrierSession`` objects; use
``lsaBarrierCount``, ``railGinBarrierCount``, or ``worldGinBarrierCount`` for
the corresponding specialized session. ``barrierIndex`` must be smaller than
the selected count. Concurrent CTAs must use distinct indices, typically
``blockIdx.x``.

Destroy resources
=================

Destroy the device communicator before deregistering its application windows,
then free the backing allocations. These calls are collective where their
corresponding create or registration operation is collective.

.. code-block:: cpp

   NCCLCHECK(ncclDevCommDestroy(comm, &devComm));
   NCCLCHECK(ncclCommWindowDeregister(comm, window));
   NCCLCHECK(ncclMemFree(buffer));

Version and backend notes
=========================

``ncclDevComm`` is versioned. The upstream NCCL 2.30.3 and 2.30.4 release notes
require applications using GIN APIs to be rebuilt with the matching release.
The upstream NCCL 2.30.7 release notes describe explicit Strong and Weak
signals and add ``ncclGinFenceLevel`` semantics for GIN barriers (``None``,
``Put``, ``Get``, default ``Put | Get``). The explicit signal API is marked
available since NCCL 2.30.5. RCCL accepts compatible layouts within the 2.30
family, but applications using pre-2.30 GIN device code must be rebuilt with
compatible RCCL headers. The runtime rejects pre-2.30 requirements that request
indexed GIN resources.

``NCCL_GIN_IB_TC``, added in upstream NCCL 2.30.7, applies to the connections
of the IB proxy backend (``NCCL_GIN_TYPE=2``). The one-sided host RMA
operations run on the same backend and use the same traffic class. The
rocSHMEM GDA backend (``NCCL_GIN_TYPE=6``) also honors it: its RoCE queue
pairs take their traffic class from ``NCCL_GIN_IB_TC`` when set, then from
``NCCL_IB_TC``, and only then from the host communicator traffic class.
Unlike the IB proxy backend, the GDA backend does not consult the
device-communicator ``ginTrafficClass``, because its queue pairs are created
before that value is available. The ``ROCSHMEM_GDA_TRAFFIC_CLASS`` environment
variable no longer affects RCCL-driven GIN-GDA queue pairs.

The 128-byte, versioned GIN proxy descriptor and per-context proxy progress are
internal implementation details and require no application configuration.
The ``max_rd_atomic`` and ``max_dest_rd_atomic`` changes and the
``doca-gpunetio`` update in the NCCL 2.30 release apply to NVIDIA's GDAKI
backend, not the AMD GIN host-proxy backend.

The source includes experimental proxy ``get`` and nonblocking-flush paths, but
they are not yet validated for production use on the AMD host-proxy backend.
GIN access to elastic and multi-segment windows is also unavailable on that
backend until a complete multi-segment VMM range can be exported for DMA-BUF
registration. Use the validated put/signal path with single-segment symmetric
windows.
