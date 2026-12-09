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
WRITE_WITH_IMM cannot replace it, and the NICs that need write-only mode reject
that READ as well, so in write-only mode `iflush` posts no work request. See
[Flush](#flush).

## Native vs write-only verbs

| GIN op | Native IB-CAST | Write-only |
|---|---|---|
| Put | `IBV_WR_RDMA_WRITE` | unchanged |
| Signal / putSignal | unsignaled WRITE (payload) + `ATOMIC_FETCH_AND_ADD` | unsignaled WRITE (payload) + `WRITE_WITH_IMM` mailbox `ATOMIC`; target CPU `atomic_fetch_add` |
| Get | `IBV_WR_RDMA_READ` | `WRITE_WITH_IMM` mailbox `GET`; target reverse-WRITEs the payload with plain writes, then sends a `GET_DATA` mailbox slot |
| Flush | loopback `IBV_WR_RDMA_READ` of the signals MR | no work request; one-byte device-to-host copy of the local GPU window on a private stream (see [Flush](#flush)) |

All-or-nothing: if **either** remote READ **or** FETCH_ADD is missing on any
rank, **both** Get and Signal take the write-only path. Do not mix native
atomics with emulated Get.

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
| `IBCAST_GIN_OP_GET` | 2 | reverse-write operands (source VA, destination VA, size, rkey) |
| `IBCAST_GIN_OP_GET_DATA` | 3 | nothing: the payload of the oldest outstanding get has landed |

`op == 0` (a slot that was never written) and any other value are an error.

## Mailbox

Per RMA context, per peer: a host ring of `NCCL_NET_MAX_REQUESTS` (32)
cache-line slots (`IbCastGinMailboxSlot`). Origin fills `txStaging[writePos % N]`
and WRITEs it with IMM. Target consumes `rxMailbox[readPos % N]` from the
`RECV_RDMA_WITH_IMM` CQE (RC delivers IMM CQEs in QP order).

Flow control is a published **readPos** (MVAPICH sender tail), not a credit
count. Canonical paper: Jiuxing Liu et al., *High Performance RDMA-Based MPI
Implementation over InfiniBand*, ICS 2003, §4.1 / §4.4
([10.1145/782814.782855](https://dl.acm.org/doi/10.1145/782814.782855),
[PDF](https://mvapich.cse.ohio-state.edu/static/media/publications/abstract/liuj-ics03.pdf)).
They piggyback a credit *count*; we WRITE the tail itself.

- Origin `writePos` — next slot to fill.
- Target `readPos` — next slot to consume; increment after handler **and**
  `ibv_post_recv`.
- Origin `remoteReadPos` — last `readPos` the target published (silent RDMA
  WRITE of 8 bytes, no IMM).

Post iff `(writePos - remoteReadPos) < N`. Occupancy `== N` ⇒ stall the GFD
and progress incoming IMMs (do not return a NULL request). Get also keeps
`outstandingGetData < N`, which bounds the origin's `getFifo`.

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

`RCCL_IB_CAST_WRITE_ONLY` (`RCCL_PARAM IbCastWriteOnly`, default `-1`):

| Value | Meaning |
|---|---|
| `-1` | auto: write-only if a loopback probe on this rank reported READ or FETCH_ADD missing |
| `0` | force native READ/FETCH_ADD |
| `1` | force write-only (test path on mlx5 / ionic / bnxt_re) |

Probes live in `capability.cc` (`IbCastCapProbeRdmaRead`, `IbCastCapProbeAtomic`).
They always run at IB-CAST init (UD stays recovery-gated). Unprobed is not
treated as missing, so auto mode stays native until a probe has actually failed.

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

In write-only mode `iflush` posts no work request, because the NIC rejects the
loopback READ. For a GPU window it copies the first byte of the local window to
the host with `cudaMemcpyAsync` on a private non-blocking stream and waits for
it; the request carries no events and completes on its first `test`. Host
windows need no touch.

This is **not** equivalent to the READ fence: it does not order earlier inbound
PCIe writes, it only provides what is available without an RDMA READ. Not a
dummy RO=0 WRITE CQE, and not WRITE_WITH_IMM.

## CPU signal apply

The target's progress thread applies a `ATOMIC` mailbox slot to the signal cell.
For a GPU cell it does a read-modify-write with `cudaMemcpyAsync` on a private
non-blocking stream (one per progress thread and device), under a process-wide
mutex because two contexts can signal the same cell. A blocking `cudaMemcpy`
would go through the legacy default stream and be ordered behind the kernel that
is polling the cell, so the kernel would wait for the signal and the signal
would wait for the kernel.

## Source

- Protocol and vtable: `src/transport/net_ib_cast/gin.cc`, `gin_cast.h`
- Probes: `src/transport/net_ib_cast/capability.cc`
- QP access / prepost: `src/transport/net_ib_cast/connect.cc`
- Host progress: `src/gin/gin_host_proxy.cc` (`rmaProgress` after issuing GFDs)
