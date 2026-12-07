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
WRITE_WITH_IMM cannot replace it. Leave `iflush` as loopback READ; measure on
the target NIC (`GinMPIDeviceTests.GetFlush_*`) before considering a CPU GDR
load.

## Native vs write-only verbs

| GIN op | Native IB-CAST | Write-only |
|---|---|---|
| Put | `IBV_WR_RDMA_WRITE` | unchanged |
| Signal / putSignal | unsignaled WRITE (payload) + `ATOMIC_FETCH_AND_ADD` | unsignaled WRITE (payload) + `WRITE_WITH_IMM` mailbox `ATOMIC`; target CPU `atomic_fetch_add` |
| Get | `IBV_WR_RDMA_READ` | `WRITE_WITH_IMM` mailbox `GET`; target reverse-WRITEs payload; last chunk `WRITE_WITH_IMM` `GET_DATA` |
| Flush | loopback `IBV_WR_RDMA_READ` of the signals MR | unchanged |

All-or-nothing: if **either** remote READ **or** FETCH_ADD is missing on any
rank, **both** Get and Signal take the write-only path. Do not mix native
atomics with emulated Get.

## IMM opcodes

The 32-bit immediate is only a type tag (host endian via `htobe32`, same as
IB-CAST P2P). Operands live in the mailbox slot.

| Tag | Value | Meaning |
|---|---|---|
| `IBCAST_GIN_IMM_ATOMIC` | 1 | mailbox holds signal cell VA + addend |
| `IBCAST_GIN_IMM_GET` | 2 | mailbox holds reverse-write operands |
| `IBCAST_GIN_IMM_GET_DATA` | 3 | last Get payload chunk has landed (no mailbox slot) |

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
`outstandingGetData < N` so last-chunk `GET_DATA` cannot hit an empty origin RQ.

Publish `readPos` when `readPos - lastPublished >= N/4`, and flush the remainder
from `rmaProgress`.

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
  Op->>On: WRITE_WITH_IMM mailbox ATOMIC
  On->>Tn: WRITE slot then IMM
  Tn-->>Tp: RECV_RDMA_WITH_IMM ATOMIC
  On-->>Op: send CQE
  Tp->>Tg: CPU atomic_fetch_add on signal cell
  Tp->>Tn: silent RDMA WRITE remoteReadPos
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
  Op->>On: WRITE_WITH_IMM mailbox GET
  On->>Tn: WRITE reverse-write operands then IMM
  Tn-->>Tp: RECV_RDMA_WITH_IMM GET
  Note over Op: GET send CQE does not complete test
  Tp->>Tn: RDMA WRITE chunks, last WRITE_WITH_IMM GET_DATA
  Tn-->>Op: RECV_RDMA_WITH_IMM GET_DATA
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
(`max_recv_wr` is already `NET_IB_MAX_REQUESTS` on recv QPs). Flush QP may still
have `REMOTE_READ`.

## Flush non-goals

`iflush` stays a loopback READ. Candidates if that also fails on a given NIC
(measure first): CPU GDR load of one GPU word. Not a dummy RO=0 WRITE CQE, and
not WRITE_WITH_IMM.

## Source

- Protocol and vtable: `src/transport/net_ib_cast/gin.cc`, `gin_cast.h`
- Probes: `src/transport/net_ib_cast/capability.cc`
- QP access / prepost: `src/transport/net_ib_cast/connect.cc`
- Host progress: `src/gin/gin_host_proxy.cc` (`rmaProgress` after issuing GFDs)
