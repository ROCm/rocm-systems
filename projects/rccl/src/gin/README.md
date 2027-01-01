# GIN rocSHMEM Plugins for RCCL

GPU-Initiated Networking (GIN) enables RCCL collectives to issue network
operations directly from GPU kernels, bypassing host-side proxy threads.
This directory contains the AMD-specific GIN backends built on top of
rocSHMEM:

| Backend | `NCCL_GIN_TYPE` | Description |
|---------|----------------|-------------|
| rocSHMEM GDA (QueuePair) | 6 | GPU-initiated RDMA via IB QueuePairs posted from device code |
| Anvil SDMA | 7 | GPU-initiated DMA via the SDMA engine (Anvil) |

The upstream GIN framework also provides a host-side IB proxy backend
(`NCCL_GIN_TYPE=2`) that does not require rocSHMEM.

## Building

Building with `--rocshmem-gin` requires the
[rocm-systems](https://github.com/ROCm/rocm-systems) mono-repo, which
provides both `projects/rccl` and `projects/rocshmem` in a single tree.
`install.sh` auto-detects the sibling rocshmem project. It uses the rocSHMEM
**source** (headers and a small set of provider/SDMA `.cpp` files that rccl
compiles in itself) — it does **not** build or link the rocSHMEM library.

RCCL provides two rocSHMEM integration modes (mutually exclusive):

```
cd projects/rccl
./install.sh --rocshmem-gin --amdgpu_targets=gfx950
```

**`--rocshmem-gin`** produces a self-contained `librccl.so`: the GIN host code
it needs is compiled directly into the library (the GDA factory and mlx5
provider from `projects/rocshmem/src`, routed through rccl's own IB-verbs
shim), and the GIN device code is header-only. So `librocshmem.a` is neither
built nor linked, `librccl.so` leaves no rocSHMEM host symbol unresolved, and
nothing downstream needs to link rocSHMEM — a plain `dlopen("librccl.so")`
(e.g. from Python) just works.

**`--rocshmem`** (separate feature) is the only mode that builds and links
`librocshmem.a` into `librccl.so`, for the alltoall\_wg offload path. Does not
enable GIN plugins.

## Running

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NCCL_GIN_ENABLE` | `1` | Enable/disable GIN (all backends) |
| `NCCL_GIN_TYPE` | (auto) | Force a specific backend: `2`=IB proxy, `6`=rocSHMEM GDA, `7`=Anvil SDMA. **Not value-compatible with 2.30.7** (see below). |
| `RCCL_GIN_TYPE_LIST` | (unset) | RCCL-only. Comma-separated backend types that may be active together, e.g. `6,7` (GDA and SDMA) or `6,2` (GDA and IB proxy). Ignored when `NCCL_GIN_TYPE` is set. See [Mixing backends](#mixing-backends). |
| `NCCL_GIN_ANVIL_SDMA_THRESHOLD` | `128` | Minimum message size (bytes) to use SDMA; smaller messages fall back to the IB proxy |
| `NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL` | `0` | Enable fused signal mode for SDMA (experimental) |
| `RCCL_GIN_ARMED_MAX_QUEUES` | `12` | Most SDMA queues a process may hold on a GPU, the GIN backend's included, before it refuses another armed channel (see [Armed puts](#armed-puts-experimental-gfx1250)). Each channel takes an SDMA queue of its own, and a gfx1250 GPU time-slices all its SDMA queues once it has more than about 12. Checked only when a channel is created: a communicator created afterwards can still take the GPU past it |
| `NCCL_GIN_ANVIL_SDMA_SPLIT_MIN_BYTES` | `4194304` | Once ranks share SDMA queues (more peers than engines, e.g. 4P16G), split SDMA puts of at least this many bytes across the shared queues; `0` disables. Fused-signal puts stay on one queue: like every put over 128 MiB, they are still cut into segments, posted in order on that queue |
| `NCCL_GIN_ANVIL_SDMA_CONN_CHECK` | `1` | Validate LSA signal connectivity on first bind (LSA team only; skipped under `NCCL_GIN_CONNECTION_RAIL`); set exactly `0` to bypass |
| `RCCL_GIN_ALLREDUCE_FORCE_ENABLE` | `0` | GIN AllReduce is used only for messages >= 256 MiB by default on gfx950 (smaller sizes use DDA). Set to `1` to also use GIN AllReduce for smaller messages (LSA one-shot / LSA two-shot). |
| `NCCL_GIN_ALLREDUCE_GFX1250_ENABLE` | `0` | Opt in to GinScatter AllReduce on gfx1250 for symmetric `ncclSum` fp32/fp16/bf16 messages from 64 MiB through 4 GiB. `0` leaves gfx1250 on the pre-existing selectors. |
| `NCCL_GIN_ALLREDUCE_SCRATCH_BYTES` | `536870912` | GinScatter incoming scratch, in bytes (512 MiB, matching CE). `0` skips the allocation and GinScatter is not selected. |
| `NCCL_CUMEM_ENABLE` | `0` | Required: GIN needs `hipMemCreate`-based allocations |
| `NCCL_DMABUF_ENABLE` | `0` | Recommended: enables dmabuf-based MR registration |
| `NCCL_P2P_DISABLE` | `0` | Set to `1` to force inter-GPU traffic over the network (useful for single-node GIN testing) |
| `NCCL_IB_MERGE_NICS` | `1` | No effect on GIN: every backend keeps using physical devices and never receives a fused vNIC. Fusion applies to the regular transport only, so it does not need to be disabled |
| `RCCL_IB_WRITE_ONLY` | `-1` | IB-CAST GIN PROXY only. `-1` auto (write-only if a READ or FETCH_ADD probe failed), `0` force native verbs, `1` force WRITE_WITH_IMM emulation of Get/Signal. See [ib-cast-write-only-protocol](../../docs/contrib/GIN/ib-cast-write-only-protocol.md). |

### Example: AlltoAll with SDMA backend (8 GPUs, single node)

```sh
docker run -it --rm --shm-size 64G \
    --network host --device /dev/dri --device /dev/kfd \
    --device /dev/infiniband --ipc host \
    --group-add video --cap-add SYS_PTRACE \
    --security-opt seccomp=unconfined --privileged \
    rccl-gin \
    mpirun -n 8 -mca pml ob1 -mca btl ^openib \
        -x NCCL_GIN_ENABLE=1 \
        -x NCCL_GIN_TYPE=7 \
        -x NCCL_GIN_ANVIL_SDMA_THRESHOLD=128 \
        -x NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL=0 \
        -x NCCL_CUMEM_ENABLE=1 \
        -x NCCL_DMABUF_ENABLE=1 \
        -x NCCL_P2P_DISABLE=1 \
        -x NCCL_CROSS_NIC=1 \
        -x NCCL_MSCCL_ENABLE=0 \
        -x HSA_NO_SCRATCH_RECLAIM=1 \
        -x NCCL_DEBUG=INFO \
        -x NCCL_DEBUG_SUBSYS=INIT,NET \
        rccl-tests/alltoall_perf -b 128 -e 1024M -f 2 -g 1 -R 2 -D 3 -A 1
```

To use the rocSHMEM GDA backend instead, set `NCCL_GIN_TYPE=6`.

### Mixing backends

With `NCCL_GIN_TYPE` unset, Anvil SDMA and the IB proxy are both active by
default, and rocSHMEM GDA is off. `RCCL_GIN_TYPE_LIST` replaces that default set
with the listed types, so one communicator can host DevComms on different
backends:

| `RCCL_GIN_TYPE_LIST` | Active backends | Default (`backends[0]`) |
|------------------|-----------------|-------------------------|
| `6,7` | rocSHMEM GDA, Anvil SDMA | Anvil SDMA |
| `6,2` | rocSHMEM GDA, IB proxy | rocSHMEM GDA |
| `6,7,2` | all three | Anvil SDMA |

The default order is Anvil SDMA, then rocSHMEM GDA, then the IB proxy. A
DevComm that leaves `ncclDevCommRequirements::ginType` as
`NCCL_GIN_TYPE_NONE` gets the first backend that can serve it; set `ginType`
to `NCCL_GIN_TYPE_ROCSHMEM_GDA` (or `NCCL_GIN_TYPE_ANVIL_SDMA`,
`NCCL_GIN_TYPE_PROXY`) to pick one. Each backend still needs its own platform
requirements below. A backend whose plugin fails to initialize is dropped from
the set.

Connecting is different: the first GIN DevComm on a communicator connects every
listed backend together, and if any one of them fails to connect (for example,
rocSHMEM GDA cannot create its queue pairs), GIN fails on that communicator for
all of them. That includes the built-in Anvil SDMA alltoall and allreduce, which
then return the error instead of running on SDMA. List only backends the
platform supports.

Entries must be backend types `2` through `7`; any other entry is dropped with a
warning, and a list that leaves no backend registered also logs a warning. An
empty `NCCL_GIN_TYPE` counts as unset, so it does not override the list.

### Armed puts (experimental, gfx1250)

With the Anvil SDMA backend on gfx1250, a put can be posted ahead of time and
sent later with a single store, which takes building and submitting the SDMA
packet off the latency path (`nccl_device/gin/anvil_sdma/gin_anvil_sdma_armed.h`):

- Host: `ncclGinAnvilArmedChannelCreate(comm, peer, depth, &ch)` makes a channel
  to a peer: an SDMA queue of its own and a trigger word in host memory.
  `ncclGinAnvilArmedChannelDestroy` releases and drains it. The peer is on the
  same host, or on another host in an MI450 fabric pod where the Anvil SDMA
  backend spans hosts (`RCCL_GIN_ANVIL_FABRIC_POD=1` and
  `RCCL_GIN_ANVIL_FABRIC_MEM=1` on every rank, see
  [Platform requirements](#platform-requirements)): the queue is on this GPU, its
  puts and signals go to the peer's fabric-mapped memory, and the trigger stays
  in this host's memory. Peers on other hosts outside a pod are refused.
- Device: `rcclGinArmedPost(gin, ch, dstWin, dstOff, srcWin, srcOff, bytes,
  ncclGin_SignalInc{sig})` posts a put (same window arguments as `gin.put`);
  `rcclGinArmedSend(ch)` sends the next posted put, and
  `rcclGinArmedSendMany(chans, n, seqs)` the next one on each of several channels
  with one fence (much cheaper than a send per peer: on MI450 each store to host
  memory, where the triggers are, holds up the next). `rcclGinArmedDone(ch, seq)`
  reports local completion and remembers it, so it reads the queue's read index
  (about 3 us on MI450) only when it has to. The receiver uses `gin.waitSignal`
  as usual.
- Groups: `ncclGinAnvilArmedGroupCreate(comm, nPeers, peers, depth, &group)`
  makes one channel per peer (at most 8) sharing one trigger word.
  `rcclGinArmedGroupChannel(group, i)` gives member i for posting and
  `rcclGinArmedDone`; `rcclGinArmedGroupSend(group)` sends the next round (each
  member's next posted put) with one store, and only once every member has
  posted it. A member cannot be sent or destroyed on its own;
  `ncclGinAnvilArmedGroupDestroy` releases and drains them all.
- Puts are sent in the order they were posted, and their source, destination
  and size are fixed when posted. Other GPUs refuse channel creation.
- Destroying a channel or group sends every put still posted on it, so a peer
  must keep its destination windows and signals registered until this rank's
  destroy returns: destroy the armed channels before the peers deregister their
  windows or destroy their communicators.

### Platform requirements

rocSHMEM GDA (`NCCL_GIN_TYPE=6`) requires a supported GDA NIC provider (mlx5, bnxt,
or ionic) with the corresponding user-space RDMA driver and firmware.
See the [rocSHMEM GDA NIC dependencies](https://rocm.docs.amd.com/projects/rocSHMEM/en/latest/install.html#gda-nic-dependencies).

Anvil SDMA (`NCCL_GIN_TYPE=7`) requires an Anvil-capable GPU (MI300, MI350 or MI450
class) and `NCCL_CUMEM_ENABLE=1`. An SDMA engine can only copy into memory its GPU
can address, so how far the backend reaches depends on the system:

| System | Single-host communicator | Multi-host communicator |
|--------|--------------------------|-------------------------|
| MI300X (gfx942), MI350 (gfx950) | Anvil SDMA over xGMI or PCIe | Not available: no scale-up fabric between hosts, so PROXY or rocSHMEM GDA serves the communicator |
| MI450 (gfx1250) | Anvil SDMA | Anvil SDMA when every rank is in one fabric pod (MNNVL, one clique covering the communicator, cuMem), the communicator has at most 72 ranks, GIN connects every rank to every other (not `NCCL_CROSS_NIC=0`), and every rank sets `RCCL_GIN_ANVIL_FABRIC_POD=1` and `RCCL_GIN_ANVIL_FABRIC_MEM=1`; otherwise PROXY or rocSHMEM GDA |

The code does not list systems: a multi-host communicator keeps Anvil SDMA only
when its ranks form a fabric pod (`ginAnvilFabricMemCapable`), which MI300X and
MI350 never do. The 72-rank bound is an 18-host, 72-GPU pod. It fits a GIN
context's flush mask (`NCCL_GIN_ANVIL_SDMA_DIRTY_BITS`: two 64-bit words, one bit
per peer at one SDMA channel), and a communicator of up to 64 ranks only uses the
first word. The device reaches a peer's signals through the context's
`signal_remote_addrs` and its windows through each window handle (`vmmStride` or
`remote_vas`). Outside a pod Anvil SDMA serves at most 16 ranks
(`kGinAnvilSingleHostMaxRanks`): it has not run wider than that on one host, so
registration fails past it.

In an MI450 pod, peers on other hosts are written through their fabric-mapped
memory using this host's SDMA engines. Each such peer has its own SDMA queue: a
queue is an in-order ring, so a peer sharing one with a same-host peer would
serialize their copies. When Anvil SDMA cannot reach every rank,
RCCL removes it from the communicator's active backends and logs the reason at
`NCCL_DEBUG=INFO` (subsystem `INIT`). The policy is in `src/include/gin/gin_anvil_reach.h`.

### `NCCL_GIN_TYPE` remap (2.30.7 → 2.31)

NCCL 2.31 inserted EFA GDA at value 5, so AMD backends shifted:

| Backend | 2.30.7 | 2.31.2 |
|---------|--------|--------|
| IB proxy | 2 | 2 |
| GPI | 4 | 4 |
| EFA GDA (NVIDIA; not used on AMD) | — | 5 |
| rocSHMEM GDA | 5 | **6** |
| Anvil SDMA | 6 | **7** |

Scripts and jobs that still set `NCCL_GIN_TYPE=6` now select rocSHMEM GDA, not Anvil SDMA.

## Device-side provider dispatch

The rccl build copies `queue_pair_mux.hpp` with an override so QueuePair device
dispatch reads the GDA provider from the **QueuePair instance** (a per-QP member)
rather than rocSHMEM's `__constant__ constmem.gda_provider`. This removes all
`__constant__`/`__device__` globals from rccl's GIN device path, so a consumer
kernel that includes the GIN headers inherits no hidden device state and needs no
`hipMemcpyToSymbol` init (matching how the PROXY/GDAKI backends pass device state
through the GPU context). The old zero-initialized `constmem` stub and its
device-bitcode injection are gone.

## Resource sharing modes

`ncclGin` is constructed with a `ncclGinResourceSharingMode`
(`ncclGinResourceSharingMode` in `nccl_device/gin/gin_device_common.h`) that tells
the backend how a queue pair's send queue (SQ) is shared across the GPU threads
that post to it. It only changes the SQ's internal synchronization, not *who*
posts (a single elected lane still posts for the whole coop):

| Mode | Value | Meaning |
|------|-------|---------|
| `GPU` | 0 | SQ shared grid-wide; keep the SQ lock. Library default. |
| `CTA` | 1 | SQ shared within a CTA; keep the lock (no cheaper CTA-scope lock exists yet). |
| `THREAD` | 2 | Exclusive QP ownership; drop the SQ lock. |

`THREAD` elides a per-WQE lock (on rocSHMEM GDA, an agent-scope CAS + acquire/release
fence), so it is the fast path when a QP has a single poster. It is the RCCL/rocSHMEM
analogue of DOCA's `doca_gpu_dev_verbs_resource_sharing_mode`.

Each backend maps the mode onto its own QP primitive:

| Backend | How the mode is applied |
|---------|-------------------------|
| rocSHMEM GDA | `PostOpt{ThreadSafe<bool>}`: THREAD -> `ThreadSafe<false>` (no lock), GPU/CTA -> `ThreadSafe<true>` (lock). rocSHMEM has only an agent-scope lock, so CTA folds into GPU. |
| GDAKI (DOCA) | Templated on the DOCA `resource_sharing_mode` enum; all three modes map to distinct DOCA values. |
| Anvil SDMA, IB proxy | Ignored (no SQ lock to elide); correct regardless of the mode. |

### rocSHMEM GDA THREAD precondition (stronger than GDAKI)

At the moment, on the rocSHMEM GDA backend, **every logical context aliases the same per-peer QP
array** (`gin_plugin_rocshmem_gda.cc` sets `gpuCtx->qps = cctx->gpu_qp_ptrs` for
all contexts; only signals/counters are striped per `contextId`). So there is one
SQ per peer for the *whole grid* -- unlike GDAKI, where `handle[contextId].gdqp`
is a distinct QP per context.

Consequently `THREAD` is safe here only when a **single coop posts to each peer
across the entire grid** (e.g. all GIN confined to one CTA). The usual
GDAKI-friendly pattern of one context per CTA does **not** give each CTA its own
SQ on this backend, and a multi-CTA barrier that signals/flushes `qps[peer]` from
every CTA would race under THREAD -- such callers must use `GPU` mode. True
per-CTA QP parity is deferred to a GDA QP refactor.

## Writing tests that use the GIN device API

Test executables consume GIN entirely through `roc::rccl` — they need no
rocSHMEM `find_package`, no `roc::rocshmem` link, no `--whole-archive`, and no
`-rdynamic`, because `librccl.so` is self-contained. The GIN device backends
self-detect from the installed headers (`__has_include` of the GDA/SDMA device
entry headers), so no `-DENABLE_ROCSHMEM_GIN` define is needed on the consumer
either; a backend's device templates expand only if the test instantiates it.
The GIN device API is header-only (inline), so the test's own kernels compile
as ordinary whole-program device code — no `-fgpu-rdc`/`--hip-link` required.

## Source layout

| File | Role |
|------|------|
| `gin_host.cc` | GIN framework: backend selection, type negotiation |
| `gin_host_proxy.cc` | IB proxy backend (upstream, type 2) |
| `../transport/net_ib_cast/gin.cc` | IB-CAST RMA PROXY, including the write-only Signal/Get path |
| `gin_plugin_rocshmem_gda.cc` | rocSHMEM GDA plugin vtable (`NCCL_GIN_TYPE=6`) |
| `gin_plugin_anvil_sdma.cc` | Anvil SDMA plugin vtable (`NCCL_GIN_TYPE=7`) |
| `gin_rocshmem_gda_factory.cc` | QueuePair creation, MR registration, topology discovery |
| `gin_rocshmem_gda_ibv_shim.cc` | rccl-native IB verbs backend for the factory |
| `gin_anvil_conn_check_device.cc` | LSA signal connectivity self-test kernels (device-linked) |
