# IB-CAST write-only GIN protocol

*RCCL IB-CAST GIN PROXY. Put stays `IBV_WR_RDMA_WRITE`. Signal and Get are
emulated with `IBV_WR_RDMA_WRITE_WITH_IMM` when the NIC cannot complete remote
READ or FETCH_AND_ADD.*

This is the in-tree record of the wire format and vtable switch. If it disagrees
with `src/transport/net_ib_cast/gin.cc`, the source wins.

## Why

Some RoCE NICs fail `IBV_WR_RDMA_READ` and/or `IBV_WR_ATOMIC_FETCH_AND_ADD` even
when `ibv_query_device` advertises the capability. GIN PROXY still has a host
progress thread on every rank (`ncclGinProxyProgress`). Write-only mode keeps
Put as a remote WRITE and turns Signal/Get into WRITE_WITH_IMM plus that
progress thread.

Flush (`iflush`) is a local GDR visibility fence (loopback READ of GPU memory).
WRITE_WITH_IMM cannot replace it. A write-only NIC that still completes RDMA
READ (only FETCH_ADD failed) keeps that READ. Otherwise RCCL has no fence of its
own for a GPU window: on AINIC with the default `NCCL_GDR_FLUSH_DISABLE=1` the
flush completes at once and relies on the driver's GDR flush, and anywhere else
it is declined. See [Flush](#flush).

## Native vs write-only verbs

| GIN op | Native IB-CAST | Write-only |
|---|---|---|
| Put | `IBV_WR_RDMA_WRITE` | unchanged |
| Signal / putSignal | unsignaled WRITE (payload) + `ATOMIC_FETCH_AND_ADD` | unsignaled WRITE (payload) + `WRITE_WITH_IMM` mailbox `ATOMIC`; target CPU `atomic_fetch_add` |
| Get | `IBV_WR_RDMA_READ` | `WRITE_WITH_IMM` mailbox `GET`; target reverse-WRITEs the payload with plain writes, then sends a `GET_DATA` mailbox slot |
| Flush | loopback `IBV_WR_RDMA_READ` of the signals MR | host window: no work request, completes at once; GPU window: the same loopback READ if this NIC passed the READ probe, else completes at once on AINIC with the default `NCCL_GDR_FLUSH_DISABLE=1` (relies on the driver's GDR flush), else declined with `ncclInvalidUsage` (see [Flush](#flush)) |

All-or-nothing: if **either** READ **or** FETCH_ADD is missing, **both** Get and
Signal take the write-only path. Do not mix native atomics with emulated Get.

Every rank of a communicator must pick the same mode. Asymmetric setups are not
supported: write-only changes the wire protocol and the QP access rights, so a
rank cannot talk native to a peer that talks write-only. `IbCastRmaAgreeWriteOnly`
therefore fails context creation with `ncclInvalidUsage` when the ranks' modes
differ, in auto mode as well. The remedy is to give every rank the same setting,
`RCCL_IB_WRITE_ONLY=1` for a job whose NICs differ.

## Operations and the immediate

The operation type is part of the payload: `IbCastGinMailboxSlot::op`, next to
the operands. The 32-bit immediate is **not** read. Every mailbox
`WRITE_WITH_IMM` carries the same dummy value, `IBCAST_GIN_IMM_DUMMY`, because
some NICs do not deliver `imm_data` reliably. The receive completion only tells
the target that the next slot in ring order has arrived. The dummy must be
nonzero, since a zero immediate makes the work request a plain `RDMA_WRITE`,
which raises no completion on the receiver.

| `op` | Value | Slot holds |
|---|---|---|
| `IBCAST_GIN_OP_ATOMIC` | 1 | signal cell VA + addend |
| `IBCAST_GIN_OP_GET` | 2 | reverse-write operands (source VA and the target's lkey for it, destination VA and rkey, size) |
| `IBCAST_GIN_OP_GET_DATA` | 3 | nothing: the payload of the oldest outstanding get has landed |

`op == 0` (a slot that was never written) and any other value are an error.

## Mailbox

Per RMA context, per peer: a host ring of `NCCL_NET_MAX_REQUESTS` (32)
cache-line slots (`IbCastGinMailboxSlot`). Origin fills `txStaging[writePos % N]`
and WRITEs it with IMM. Target consumes `rxMailbox[readPos % N]` from the
`RECV_RDMA_WITH_IMM` CQE (RC delivers IMM CQEs in QP order).

Flow control is a published **readPos** (MVAPICH sender tail), not a credit
count. They piggyback a credit *count*; we WRITE the tail itself.

- Origin `writePos` — next slot to fill.
- Target `readPos` — next slot to consume; increment after handler **and**
  `ibv_post_recv`.
- Origin `remoteReadPos` — last `readPos` the target published (silent RDMA
  WRITE of 8 bytes, no IMM).

Post iff `(writePos - remoteReadPos) < N`. Get also needs
`outstandingGetData < N`, which bounds the origin's `getFifo`, and new
operations wait while `pendingGetData > 0`, so held-back `GET_DATA` slots go
first.

The backpressure stays inside the plugin. `iput`, `iputSignal` and `iget` always
take the operation and return a request. One that cannot be posted yet goes on
a per-peer queue (`IbCastGinPeerCtrl::queue`), with nothing posted, not even the
data write that precedes the slot. Everything issued after it to the same peer
is queued behind it, including plain puts that need no slot, so the peer sees
operations in issue order. The progress loop posts from the head of the queue
after the held-back `GET_DATA` slots, while the head can go out. A queued get
enters `getFifo` only when its slot is posted. Until then `test` reports the
request not done, and an error from the deferred post is returned by
`rmaProgress` and `test`. The first progress failure on a context sticks: every
later `rmaProgress` and `test` call returns it, and `queryLastError` reports
it. The GIN proxy ignores what `rmaProgress` returns, and a failed pass may
have consumed the completion of a request that then never finishes. Nothing waits inside a post call. Each queued entry
holds a request, so the request pool bounds the queue, and the callers' own
in-flight limits (the GFD queue in the GIN proxy, `maxInflightRequests` in the
RMA proxy) stay in force unchanged. Neither limit can replace the ring check:
a request completes on its send CQE, but its slot is only freed when the target
CPU consumes it and returns credit.

`GET_DATA` is an ordinary slot on the target-to-origin ring, so it follows the
same flow control. The target cannot wait for ring space from inside the
handler, because the handler runs in the loop that consumes slots and returns
credit. It posts the data writes at once and counts the response in
`pendingGetData`. The progress loop sends the `GET_DATA` slots whenever
`writePos - remoteReadPos < N` and leaves the rest for a later pass. This cannot
deadlock: the origin consumes and publishes independently of what the target is
waiting for. The data writes precede the slot on the same QP, so RC ordering
places the data first.

Publish `readPos` into the origin's `remoteReadPos` once `readPos - lastPublished
>= N/4` (8 for N = 32). The check runs after each consumed slot, and progress does
not flush a partial batch. A producer waits on `remoteReadPos` only when
`writePos - remoteReadPos >= N`, and then at least `N - N/4 + 1` slots are pending,
so the consumer always reaches the next threshold and publishes. While traffic is
idle at most `N/4 - 1` consumed slots stay unpublished, and nothing waits on them.

The origin's view of the head lags the true head by at most `N/4 - 1` slots, so it
can post at least `3N/4 + 1` slots before it can stall. Each publish is an 8-byte
signaled RDMA WRITE with no IMM, so it consumes no receive entry; its send CQE has
`wr_id == NCCL_IB_RECV_WR_ID_DUMMY` and the poller skips it. Under light traffic
this costs one credit write per `N/4` mailbox messages.

## Sequences

### Put (unchanged)

```mermaid
sequenceDiagram
  participant Op as OriginProxy
  participant On as OriginNIC
  participant Tn as TargetNIC
  Op->>On: IBV_WR_RDMA_WRITE signaled
  On->>Tn: RDMA WRITE user payload
  On-->>Op: send CQE
```

### Signal

```mermaid
sequenceDiagram
  participant Op as OriginProxy
  participant On as OriginNIC
  participant Tn as TargetNIC
  participant Tp as TargetProxy
  participant Tg as TargetGPU
  Op->>On: WRITE_WITH_IMM mailbox slot op=ATOMIC
  On->>Tn: WRITE slot then IMM (dummy value)
  Tn-->>Tp: RECV_RDMA_WITH_IMM (slot at readPos says ATOMIC)
  On-->>Op: send CQE
  Tp->>Tg: CPU atomic_fetch_add on signal cell
  Tp->>Tn: silent RDMA WRITE remoteReadPos (once per N/4 consumed slots)
```

Put+signal is the same with an unsignaled payload WRITE first. RC QP order:
payload DMA finishes before the IMM CQE.

### Get

```mermaid
sequenceDiagram
  participant Op as OriginProxy
  participant On as OriginNIC
  participant Tn as TargetNIC
  participant Tp as TargetProxy
  Op->>On: WRITE_WITH_IMM mailbox slot op=GET
  On->>Tn: WRITE reverse-write operands then IMM (dummy value)
  Tn-->>Tp: RECV_RDMA_WITH_IMM (slot at readPos says GET)
  Note over Op: GET send CQE does not complete test
  Tp->>Tn: plain RDMA WRITE chunks into the origin buffer
  Tp->>Tn: WRITE_WITH_IMM mailbox slot op=GET_DATA (held back while the ring is full)
  Tn-->>Op: RECV_RDMA_WITH_IMM (slot at readPos says GET_DATA)
  Op->>Op: complete oldest get
```

## Vtable switch and env

`RCCL_IB_WRITE_ONLY` (`RCCL_PARAM IbCastWriteOnly`, default `-1`):

| Value | Meaning |
|---|---|
| `-1` | auto: write-only if a loopback probe on this rank reported READ or FETCH_ADD missing |
| `0` | force native READ/FETCH_ADD |
| `1` | force write-only (test path on mlx5 / ionic / bnxt_re) |

Probes live in `capability.cc` (`IbCastCapProbeRdmaRead`, `IbCastCapProbeAtomic`).
They always run at IB-CAST init (UD stays recovery-gated). Each records one of
three results in `rdmaReadSupported` / `atomicSupported`: `1` worked, `0` missing,
`-1` unknown. Unknown is not treated as missing, so auto mode stays native until
a probe has actually failed, and a device that is still unknown is probed again
at the next init.

| Probe step | Result when it fails |
|---|---|
| `alloc_pd`, `create_cq`, QP create, GID lookup, QP RTR and RTS, a CQ poll error | `-1`: the probe could not run, which says nothing about the NIC |
| `reg_mr` with the READ or atomic access flag, QP INIT with it, `post_send` of the op | `0`: the NIC refused what the op needs |
| completion with an error status, or success without the expected data | `0` |
| no completion within 100 ms | `0`: some NICs never complete the op, and that looks the same as a busy one |

The switch is made in `IbCastRmaIbProxyCreateContext`, which both users of the
IB-CAST RMA backend call: the GIN proxy (`gin_host_proxy.cc`) and the host RMA
proxy (`rma_proxy.cc`, which issues `iput`/`iputSignal` from
`rma_proxy_progress.cc`). So in auto mode a failed probe makes the RMA proxy
write-only too. Its plain `iput` is unchanged (still an RDMA WRITE), its
`iputSignal` becomes a CPU-applied mailbox slot, and `test` is the write-only
test; `RmaProxyUsage_PlainIputAndSignalPut_WorkOnAWriteOnlyBackend` covers those
calls.

Each rank stamps `ncclIbHandle.isRmaWriteOnly` before the GIN handle allgather.
If ranks disagree, connect fails with `ncclInvalidUsage` (do not silently OR).

On agreement, bind `IbCastRmaIbProxy.iputSignal` / `iget` / `test` /
`rmaProgress`. INFO line:

`NET/IB/GIN: write-only protocol enabled (RDMA READ/FETCH_ADD emulated with WRITE_WITH_IMM)`

Write-only data QPs request `REMOTE_WRITE` only and prepost zero-length recvs
(`max_recv_wr` is already `NET_IB_MAX_REQUESTS` on recv QPs). The loopback flush
QP is not used in write-only mode.

## Completion

In write-only mode every completion is drained by the context progress
(`IbCastRmaProgressContext`); `test` only runs that progress and then checks the
request's own `events[0]`. The stock `test` is not used: it polls the same CQs
and indexes `reqs[wr_id]`, but write-only mode also posts signaled WRs with
`wr_id == NCCL_IB_RECV_WR_ID_DUMMY` (read-position publish, `GET` data), which
would make it decrement `events[]` far outside the request array.

## Flush

Host windows need no fence: in write-only mode `iflush` posts no work request
for them, and the request completes on its first `test`.

For a GPU window, write-only mode keeps the native loopback READ when every
device behind the merged device passed the READ probe (write-only was selected
because FETCH_ADD failed, or forced with `RCCL_IB_WRITE_ONLY=1`). The flush QP
shares the recv comm's CQ, so the READ completion is reaped by the write-only
progress loop and matched to the recv comm's request.

Without a working READ RCCL has no fence of its own for a GPU window. WRITE_WITH_IMM
cannot replace the READ (it cannot snoop shader L2), and a device-to-host copy
of the window is not a fence either: it does not order earlier inbound PCIe
writes. What is left is the NIC driver. On AINIC the driver does the GDR flush,
and `NCCL_GDR_FLUSH_DISABLE` (default `1`) is the setting that says to rely on
it; the IB-CAST P2P path already does. The policy for a GPU window with no
working READ is:

| NIC and `NCCL_GDR_FLUSH_DISABLE` | GPU-window `iflush` |
|---|---|
| AINIC, `1` (default) | Completes on its first `test`. No work request, no copy. A one-time `INFO` per context says it relies on the driver's GDR flush. |
| AINIC with `0`, or any other NIC | Declined: `ncclInvalidUsage` and a `WARN`. No request is taken. |

(This table applies only when the READ probe did not pass. It does not depend on
`RCCL_IB_WRITE_ONLY`.)

Relying on the driver here is the same assumption the CPU-applied signals make:
they bump the signal after a host-memory completion, which by itself does not
show that relaxed-ordered payload writes into GPU memory have landed. Both
need the driver guarantee. Native GIN is unaffected: RMA comms always create
the flush QP, so it keeps the loopback READ on AINIC.

## CPU signal apply

The target's progress thread applies a `ATOMIC` mailbox slot to the signal cell.
A host cell is bumped with a host atomic add. How a GPU cell is applied is
selected by `RCCL_IB_WRITE_ONLY_SIGNAL_MODE`.

**Mode 0 (default).** A read-modify-write with `cudaMemcpyAsync` on a private
non-blocking stream (one per progress thread and device), under a process-wide
mutex because two contexts can signal the same cell. A blocking `cudaMemcpy`
would go through the legacy default stream and be ordered behind the kernel that
is polling the cell, so the kernel would wait for the signal and the signal
would wait for the kernel. Each signal costs two synchronous copies.

**Mode 1 (batched kernel).** During one progress pass the thread collects the
adds (up to 32). Adds to the same cell are summed into one entry. At the end of
the pass it launches `IbCastSigApplyKernel` (`src/device/common.cu`), one block
that applies each entry with a system-scope atomic add, on the same kind of
private stream. The launch is asynchronous: the thread never waits for the
kernel, so a pass costs one launch instead of two synchronous copies per signal.
The kernel still needs a free compute unit; if running kernels fill the GPU
while they wait for signals, the apply kernel is not scheduled.

**Mode 2 (batched SDMA).** The same batch is applied with host-driven SDMA
atomic adds (`src/gin/gin_anvil_sdma_host_inc.cc`), so no compute unit is
needed. The SDMA context of a device is created when write-only context setup
runs, never from the progress thread. If SDMA is not built in (it needs
`--rocshmem-gin`) or a context cannot be created, the batch goes to the kernel.

## Source

- Protocol and vtable: `src/transport/net_ib_cast/gin.cc`, `gin_cast.h`
- Probes: `src/transport/net_ib_cast/capability.cc`
- QP access / prepost: `src/transport/net_ib_cast/connect.cc`
- Host progress: `src/gin/gin_host_proxy.cc` (`rmaProgress` after issuing GFDs)
