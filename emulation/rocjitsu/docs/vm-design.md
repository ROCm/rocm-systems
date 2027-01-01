# AMDGPU Virtual Machine Design

An AMDGPU virtual machine built on the simdojo simulation framework. Models
a complete SoC hierarchy, from command processors and shader engines down to
compute units, wavefronts, and register files. Runs within simdojo's unified
PDES epoch loop, supporting both interactive stepping and continuous
execution.

## File Overview

| File | Purpose |
|------|---------|
| `soc.h/cpp` | SoC: root of one GPU's hardware hierarchy, owning XCDs, IODs, and shared GPU memory. Installed as the topology root only by a caller driving the config loader directly, as the tests do |
| `virtual_machine.h/cpp` | VirtualMachine: the runtime topology root, owns the SoCs and the simulated KFD |
| `kmd/linux/simulated_kfd.h/cpp` | SimulatedKfd: the KMD interface, serving the KFD ioctl surface |
| `amdgpu/iod.h/cpp` | IOD: I/O die with memory-side cache and HBM controllers |
| `amdgpu/memory_side_cache.h/cpp` | Memory-side cache component between L2 and HBM |
| `amdgpu/hbm_controller.h` | HBM request adapter that routes VM-tagged traffic through GpuVm before accessing GpuMemory |
| `rj_vm.cpp` | C API: create, step, run, checkpoint |
| `amdgpu/command_processor.h/cpp` | CP: dispatch packets, doorbell loop |
| `amdgpu/cu/compute_unit.h/cpp` | CU: wavefront slots, register files, execution |
| `amdgpu/cu/shader_engine.h/cpp` | SE: container of compute units |
| `amdgpu/xcd.h/cpp` | XCD: CP + shader engines |
| `amdgpu/cu/wavefront.h/cpp` | Wavefront: ISA-specific thread state |
| `amdgpu/gpu_vm.h/cpp` | GpuVm: address-space identity, translation, permissions, lifetime, and physical-access routing |
| `kmd/linux/legacy_gpu_vm.h/cpp` | LegacyGpuVmAdapter: KFD-owned compatibility bindings registered with GpuVm |
| `amdgpu/legacy_address_space.h` | LegacyAddressSpace: interposer compatibility translation, passthrough, faults, and client-process access |
| `amdgpu/gpu_memory.h` | GpuMemory: physical sparse backing bytes only |
| `amdgpu/sdma_queue_scheduler.h/cpp` | SdmaQueueScheduler: SoC-owned SDMA queue scheduler and worker lifetime |
| `amdgpu/sdma_queue_binding_factory.h/cpp` | Reusable `GpuQueueRegistry` binding factory shared by KFD and PCI/MES SDMA frontends |
| `amdgpu/sdma_ring_consumer.h/cpp` | `SdmaRingConsumer`: per-queue ring cursor, fetch, retry, execution, and retirement publication |
| `amdgpu/sdma_packet_processor.h/cpp` | SdmaPacketProcessor: SDMA packet decoding and effects over caller-owned typed continuation state |
| `amdgpu/packet_processor.h` | Shared compile-time one-packet contract and validated protocol-independent result envelope |
| `amdgpu/aql/aql_packet_processor.h/cpp` | AqlPacketProcessor: fixed-size AQL decode and durable CP admission |
| `amdgpu/pm4/pm4_packet_processor.h/cpp` | Production PM4 fetch, opcode effects, register updates, IB traversal, and cursor publication |
| `amdgpu/pm4/pm4.h` | PM4 opcodes, registers, scratch leases, and persistent submission state |
| `amdgpu/dispatch_entry.h` | ComputeQueueRecord: CP-owned AQL/PM4 queues, nested command streams, shader dispatches and cursor publication |
| `amdgpu/gpu_queue_registry.h/cpp` | Frontend-neutral queue admission, lifetime, routing, and generation-safe handles |
| `amdgpu/compute_queue_binding_factory.h/cpp` | Reusable binding adapter from GpuQueueRegistry to the unified compute command processor |

---

## Component Hierarchy

```
SimulationEngine                           (simdojo - owns topology)
└── Topology
    └── VirtualMachine                     (CompositeComponent - topology root)
        ├── SimulatedKfd driver_            (owned member, not a child component)
        ├── PeerMemoryFabric ("fabric")        (VM-owned local peer transport)
        └── gpu[0..G] ("gpu0"..)           (CompositeComponent, one per GPU)
            ├── SoC ("soc")                 (owned, but its children were adopted
            │                                by the gpuN wrapper above, so it is
            │                                empty in the tree; every SoC is named
            │                                "soc", and find_child returns the first
            │                                match, so the wrapper is what keeps the
            │                                paths unique)
            ├── GpuVm                       (shared address-space service)
            ├── GpuMemory ("memory")        (physical sparse backing only)
            ├── SdmaQueueScheduler          (shared queue worker and scheduler)
            ├── Iod[0..I] ("iod0"..)       (CompositeComponent - memory-side cache + HBM controllers)
            └── Xcd[0..N] ("xcd0"..)       (CompositeComponent)
                ├── CommandProcessor ("cp") (Component - event-driven dispatch)
                └── ShaderEngine[0..M]      (CompositeComponent)
                    └── ComputeUnit[0..K]   (CompositeComponent - register files + wavefront slots)
```

The `VirtualMachine` is a `simdojo::CompositeComponent` set as the topology root,
and it owns the simulated KFD alongside its SoCs. The simulation infrastructure
(engine, topology, partitioning) is managed by `SimulationEngine`; the SoC
represents the hardware being modeled.

For unambiguous local ScaleUp or Infinity Fabric routes, the VM owns a
`PeerMemoryFabric` child that carries admitted peer effects through Simdojo
endpoints. Both link classes currently use unit-latency functional transport;
this does not model hardware-specific Infinity Fabric timing. Executing those
routes does not grant native XGMI discovery: explicit manifests still suppress
KFD hive and XGMI metadata while the stock driver uses UC PCIe peer BAR
mappings.

## Address spaces, translation, and backing

`GpuVm` is the frontend-neutral address-space authority. It owns identity,
generation, invalidation epochs, immutable access snapshots, translation,
permissions, and fault policy, but it does not own KFD process state or a
transport session. The KFD-owned `LegacyGpuVmAdapter` creates one isolated
`LegacyAddressSpace` compatibility binding per process registration and supplies
it to `GpuVm` as both translator and backing. The PCI path instead registers a
GFX12 page-table translator and a `PhysicalMemoryAccess` backing supplied by the
active PCI transport session. Both receive an `AddressSpaceHandle`, and queues,
dispatches, and wavefronts carry that handle rather than treating a numeric
VMID/PASID as lifetime identity.

An address-space slot generation changes when a slot is destroyed and reused.
Its translation epoch changes when a root is replaced or invalidated. A
`GpuVmAccess` selects an immutable translator/backing generation under the
registry lock. Ordinary snapshots share its retirement state; each pinned
snapshot has independent retirement state and survives root replacement.
Invalidation and unregistration revoke both kinds. Access methods hold a shared
revocation lease, allowing an in-flight access to finish without combining an
old root with a replacement backing. The captured handle and epoch provide
`VmCacheNamespace` for virtually indexed clean caches. Functional instruction
fetch reuses an ordinary snapshot within a quantum and checks `is_current()`
before reuse; the access method still takes a lease and checks for retirement.
Access results are
typed as complete, temporarily unavailable, faulted, or malformed; transport
availability is not encoded as a fake mapping in `GpuMemory`.

Queue execution owners separately retain a move-only `GpuVmBindingLease` for as
long as they may begin new access transactions. Unregister, reset, and GART-root
removal reject a binding while such a lease exists. This execution-lifetime pin
does not alter frontend-visible queue-reference counts: a frontend owns its
registry binding, while the CP or SDMA scheduler independently owns the right to
take future VM snapshots until queue detach completes.

`GpuMemory` owns only sparse physical bytes. It has no VMID-aware request port,
translation state, process mapping, or frontend policy. HBM controllers are the
simdojo memory-protocol adapters: they resolve VM-tagged requests through
`GpuVm` and issue VMID-zero physical requests directly to `GpuMemory`. The
generic simdojo message header carries an optional typed completion status, and
the HBM controller maps complete, unavailable, faulted, and malformed VM
outcomes into that response while preserving the existing response opcode.

Standalone model queues use a SoC-owned, handle-only identity address space.
`IdentityAddressSpaceTranslator` preserves their flat addresses, while
`GpuMemoryPhysicalAccess` adapts translated physical operations to the sparse
backing store. The binding is deliberately absent from numeric VMID routing, so
it can coexist with a frontend-owned VMID-0 GART binding. Command processors
substitute this handle only when an internal queue omits one; all packet fetch,
dependency, dispatch, cursor, and completion accesses then follow the same
`GpuVmAccess` path as frontend-created queues. `SoC::set_memory()` installs this
backing during configuration; it may reinstall the same backing after an
explicit VM reset, but it does not replace one live backing object with another.

PCI and VFIO remain transport and MMIO layers. They publish address-space and
queue operations to the shared `GpuVm`, queue registry, and queue-owner services and do not duplicate
translation, TLB/MMU policy, CP, MES, SDMA, or memory-backing behavior.

### Translated PCI cache boundary

The legacy scalar, vector, and L2 cache entries use numeric VMIDs and virtual
addresses. Translated PCI/VFIO vector loads can instead fill local cacheable
lines through V$ and L2 when `query_translated_local_line()` confirms the
backing, page-table policy, and line epoch. Their tags include the translated
address-space identity and physical backing information, so an old binding or
peer alias cannot reuse a local line. Translated scalar loads and atomics use
the `GpuVmAccess` path; contiguous lanes are grouped into block accesses and
atomics use the backing's indivisible operations. Translated stores also use
`GpuVmAccess::write()` and advance the local line epoch rather than allocating
a cache line. UC peer BAR traffic stays on the system/fabric path and does not
fill this translated-local cache.

Each CU caches up to 8 KiB of instruction bytes. An instruction fetch can
fill adjacent lines when one live local execute grant covers them. Translated
lines are clean and tagged with the full address-space handle generation and
translation epoch. Root replacement or slot reuse causes a miss.

Translated-local lines are clean fills. Their backing identity and epoch checks
prevent reuse after a mapping or coherence change; they do not turn a
translated store into a dirty cache line that could write back to a replacement
backing. Unsupported or uncacheable translations continue through
`GpuVmAccess` without a translated-local fill.

A functional worker can reuse completed decodes across CUs with the same
built-in decoder. Each dispatch pool worker owns a cache. During `rj_vm_run`,
each engine partition thread also owns one, including the calling thread
in a single-partition VM. Only a borrowed pointer is thread-local, so an
embedding host can unload the library while the calling thread is alive.

A worker retains up to 32 decode windows of up to 2,048 instructions each.
ISA family, concrete target, wave entry PC and VMID select the window. The
first kernel gets a window immediately. A new kernel uses the CU-local cache
until the worker sees it twice in succession. When all windows are occupied,
the worker reassigns the least recently used one. It clears that window if
the family or target changes because encoding legality depends on both.

The worker lends one window to one quantum at a time. Debugger quanta leave
worker cache residency unchanged. Clocked issue, direct steps, nested quanta
while a window is borrowed and replacement decoders use the CU-local cache.

Every lookup checks the complete freshly fetched word window and VMID. A decode
can outlive the issuing CU and its decoder. It holds no wave or CU references
between issues. Ordinary memory instructions return to the lending cache only
after synchronous writeback and wait-counter release. Retry and deferred
completion retain exclusive ownership in the pipeline. A completed tensor
transfer can return its decode and storage for reuse. An outstanding tensor
request keeps both until it finishes. Debugger execution bypasses reuse.

Each CU keeps separate slots for retired scalar, vector and tensor memory
state. Synchronous memory instructions can reuse these slots across different
decodes. Retirement hides the state from observers, releases the VM snapshot
and image-sampling state, and clears the transfer and request buffers. Each
new tensor issue reads its descriptor again. Resizing the cleared payload
zero-fills the masked bytes before the transfer publishes its tile to LDS.

Each scalar and vector buffer can retain up to 4 KiB of capacity. The two
scalar buffers and six vector buffers can therefore retain up to 32 KiB per
CU. The tensor slot can retain another 4 KiB of element records and 64 KiB
of payload. The combined limit is 100 KiB per CU, excluding fixed state,
decoded instructions and in-flight requests. Larger transfers still execute
normally and release oversized buffers at retirement.

### SDMA queue execution

`SdmaQueueScheduler` is owned by the SoC and runs one dedicated worker for all SDMA
queues. It owns scheduling, bounded root-packet turns, temporary-failure retries,
terminal queue state, and detach quiescence. Producer submission only raises the
monotonic service target; it does not transfer retry ownership back to a frontend.
`GpuQueueRegistry` provides generation-checked frontend lifetime, while the shared
SDMA binding factory translates frontend-neutral queue operations into scheduler operations.
Long-running copy, fill, or indirect packets retain resumable continuation state,
but the current functional model does not preempt them with an intra-packet work quantum.

Each scheduler-owned `SdmaRingConsumer` is the sole owner of one root ring's
transport-independent execution state. It captures one `GpuVmAccess` snapshot
for the head-packet transaction, fetches the one-dword framing prefix and only
the additional bytes requested by the processor, owns the typed SDMA
continuation supplied to `SdmaPacketProcessor`, resumes at the first uncommitted
packet effect without transferring the VM snapshot, and atomically publishes
the retired byte cursor. A packet such as `COND_EXE` may determine a retirement
extent larger than its decoded header; the consumer retains that completed
decision without re-evaluating it, but does not advance beyond the producer-visible
ring extent. An unavailable access retains the snapshot and exact progress for a
later retry; faulted or malformed work becomes terminal after any required cursor
publication.

The extended-count legacy SDMA layout used by CDNA4 accepts the plain
20-dword large sub-window copy packet (subopcode 36). It uses byte
strides, 32-bit coordinates and 48-bit slice pitches. Both this layout and
the 13-dword rectangle use the same range checks and resumable row copies.
Standalone atomic add packets support 32-bit counters (operation 15) and
64-bit operands (operation 47). Only the 64-bit form can publish an HSA
signal through the mailbox and interrupt callback.

`COPY_LINEAR_SWAP` supports disjoint, adjacent, and identical operand ranges.
Partially overlapping ranges are unsupported: the processor rejects them before
writing either operand and logs the packet operands `address_a` and `address_b`
and the byte count. ROCr places the API destination in A and source in B. The
queue becomes terminal and subsequent completion packets remain
unexecuted. ROCr may accept such submissions, but that acceptance does not
establish hardware overlap semantics. This conservative restriction is a
simulator limitation.

Malformed packet warnings label the root packet's starting byte cursor as
`root_cursor`; the reported header can belong to that root packet or an indirect
packet within it. A cursor-publication failure preserves this packet diagnostic,
including when the cursor store faults after an unavailable retry.

KFD and PCI/MES only adapt queue creation, producer notifications, interrupts,
and reset into `GpuQueueRegistry`. MES may supply the initial device cursor captured
from an MQD. KFD supplies the zero cursor it establishes during queue creation.
A legacy or restored queue without an explicit device cursor initializes from
its published read pointer. These front ends must not duplicate scheduling,
ring fetch, packet decoding, retry, or cursor-publication state. The command
processor serves compute queues only and has no SDMA implementation or state.

The AQL command processor and SDMA scheduler use the same compile-time
packet-processor interface and
`PacketProcessResult` envelope, not a common execution engine. SDMA may suspend
after a partial effect, so its ring consumer owns an opaque typed continuation
that only `SdmaPacketProcessor`
interprets; AQL blocks only before committing an effect and can restart
the same request. The common `required_bytes` field requests more head-packet
input; `retirement_bytes` reports the eventual cursor advance and can include a
protocol-defined skipped extent, which the ring owner must bound against its ring
and producer cursor. Ring ownership, VM snapshots, scheduling, consumer publication,
and completion remain outside packet processors. Guest-controlled AQL validation failures are
reported through the typed packet/admission result and fault only their queue;
internal invariant violations are asserted.
The firmware-free PM4 path supports the modeled compute-queue packet subset,
rather than general PM4. MES maps its MQD and address space, but submits the
queue through `GpuQueueRegistry` to a selected command processor. The binding
retains only a CP registration token; the CP-owned queue controller retains the
VM snapshot and retry-safe cursor publication state. The production packet
processor in `pm4/` performs ring traversal, opcode effects, register updates,
and nested IB traversal over that CP-owned state. CP supplies cache flushing,
dispatch admission, retry scheduling, and synchronous fault cancellation
callbacks. Temporary unavailability retains command and cursor-publication state
for retry; cancellation stops resident waves before submission resources are
released. A snapshot captured before GART publication is unready and must be
released before retrying, so the next turn can capture the published binding.
Once ready, the snapshot stays pinned through execution and retirement publication.
For native rings, CP captures `command_access`, initializes the consumer cursor,
builds root submissions from doorbells, and retries pending publication even when
execution is suspended. The processor traverses packets and nested IBs, captures
access for submitted streams as needed, and commits/publishes packet retirement
through `read_pointer_journal`. The retry callback sets `command_retry_pending`,
which CP clears before resuming. Dispatch admission appends to `dispatches.entries`;
CP retires these entries before packet processing continues. On terminal publication
failure, the processor sets `publication_faulted` before invoking cancellation.
The cancellation callback marks the queue faulted, cancels pending work, and notifies
failed submissions while preserving the publication failure.
The PCI/MMIO layer supplies only the narrow register-write sink. PM4 service
uses bounded queue turns for event-loop fairness and retains CP queue
serialization.

Graceful AQL removal is a publication barrier. The CP retains the registration
while a consumed ring cursor, dispatch completion, or queue-idle notification still
needs retry, and reports a terminal publication failure instead of silently
dropping it. Reset and rollback use a distinct force-cancel operation.

---

## Driver

The Driver models the kernel-mode driver (KMD) interface presented to a
user-mode driver (e.g., rocr). It is an abstract interface rather than a member
of `SoC`; the concrete implementation is the simulated KFD, which the
interception layer routes a guest process's driver syscalls to.

It therefore exposes a syscall surface rather than a dispatch entry point:

- `open()` / `close()` - open and close the driver device.
- `ioctl(request, arg)` - the KFD ioctl surface, including the queue creation
  path described under *Queue ownership and XCD fan-out* below.
- `mmap()` / `munmap()` - map driver-owned memory, such as the doorbell page.

Work does not reach the hardware through this interface. A process creates a HW
queue through `ioctl`, and thereafter submits by writing that queue's ring and
ringing its doorbell, which the owning XCD's command processor polls.

---

## Command Processor

The CP reads dispatch packets and distributes wavefronts across registered
compute units in round-robin order. Each XCD has its own CP, and a CP is wired
only to its own XCD's compute units.

### Queue ownership and XCD fan-out

`SoC::assign_queue_owner_cp()` rotates HW queues across the XCDs. The XCD it
returns *owns* the queue: it alone reads the ring, advances the read pointer, and
holds each dispatch's completion signal. It is not the only XCD that runs the
work.

`AqlQueueConfig::xcd_fanout` is the switch. A queue that sets it is replicated onto
every XCD at registration; a queue that does not keeps the whole grid on the CP
it was registered against. The KFD path sets it for supported AQL compute queues;
SDMA queues instead belong to the SoC scheduler. A test queue opts in through
`AqlQueue(..., xcd_fanout=true)` and leaves it clear otherwise. The creation path
is not itself the switch — either path can produce either kind of queue.

Each dispatch on a fanned-out queue is split so that **XCD i runs the grid chunks
congruent to i modulo the XCD count** — round-robin, one workgroup at a time. The
chunk is one workgroup, except for a clustered dispatch where it is a whole
cluster, so cluster peers stay co-resident on the XCD whose LDS they share.

For those dispatches, the rank is the XCD's own index rather than its position
relative to the queue's owner, so the workgroup-to-XCD mapping does not depend on
which XCD the queue landed on. That matters because kernels swizzle their
workgroup index for cache locality assuming exactly this permutation. A dispatch
that is not fanned out makes no such claim: it runs wholly on its owner.

A grid with fewer chunks than XCDs is still split; the XCDs that get nothing take
an empty share. Those empty shares are what keep every XCD's copy of the queue in
step, because `barrier_satisfied()` reads ordering from the entries sitting ahead
of a barrier'd packet, and an XCD that never heard about a packet would start the
next one early. An empty share is still a *kernel* dispatch -- `is_non_kernel()`
is false for it, since the packet kind is recorded rather than inferred from the
workgroup count -- and it completes immediately because its `total_wgs` is zero.
Like every other shard it is then held at the head until the grid retires.

Every packet on a fanned-out queue reaches every XCD; what differs is how. A
kernel dispatch is **divided** -- each XCD takes the chunks described above. A
packet that runs no shader has no grid to divide, so it is **copied** whole. The
full set as it stands:

| Packet | On a fanned-out queue |
|---|---|
| AQL kernel dispatch | Divided: XCD i takes the chunks congruent to i |
| AMD extended kernel dispatch (clustered) | Divided, with a whole cluster as the chunk |
| BarrierAND / BarrierOR | Copied whole to every XCD |
| AMD barrier-value | Copied whole to every XCD |
| AMD PM4 IB | Copied whole to every XCD |

`replicate_non_kernel_entry()` does the copying. A replica's entry list is
therefore the owner's whole sequence rather than a subsequence of it, and that is
what makes the ordering `barrier_satisfied()` reads from the entries sitting ahead
of a barrier'd packet a device-wide ordering rather than a local one. Adding a
packet type means deciding which column it belongs in; a type that is neither
divided nor copied would silently let a replica run ahead of the owner.

A copy carries no completion signal and no dispatch-level callbacks. A packet is
owed exactly one of each however many XCDs end up running it, and the XCD that
read the packet keeps that duty -- for a copied packet exactly as for a shard of a
divided one.

Replicas never read the ring and never poll a doorbell; shards arrive from the
owning XCD through the engine's cross-thread event queue, so the handoff is safe
when `partition_topology_by_xcds` has put each XCD on its own worker thread. A
packet's acquire fence travels with the shard and each XCD applies it to its own
caches on its own thread, since one XCD may not touch another's.

### Cross-XCD completion

A fanned-out dispatch retires once, after the last workgroup anywhere on the
device. Each XCD counts its own share, flushes its own caches, then publishes the
share to a `GridCompletion` counter shared by all shards. The owning XCD holds the
head of its queue until that counter covers the grid, then fires the completion
signal. Publishing releases and the owner's check acquires, so no XCD's results
are still sitting in its caches when the signal is written.

An XCD parked on a share it has already finished re-arms a re-check for as long as
the grid is still outstanding. Which timer carries that re-check depends on whether
the CP has a doorbell poll thread, and only one of the two paths uses the engine's
event queue: a CP that polls its own host-accessible queues just sets a pending flag
that the poll thread re-reads at its 100us cadence, while a CP with no poll thread --
an internal test queue, or a fan-out replica, which holds host-accessible queues but
never polls them -- schedules an event on its own queue instead. That event backs off
exponentially, up to a cap, and resets as soon as work arrives; at one tick it is a
spin, and with one replica per XCD waiting on every grid it was a 12x slowdown on
real workloads. The XCD that retires
the grid does wake every XCD, but that wake travels the engine's cross-thread
async queue, which neither contributes to LBTS nor counts as outstanding work
when the engine tests for termination: with one partition per XCD, every
partition can go quiescent in the same epoch the wake is deposited, and the run
ends before the next epoch delivers it. Unbounded one-tick polling also creates
unnecessary scheduler traffic. The re-check therefore uses bounded backoff to
keep the waiting partition's next-event time finite while leaving the wake an
optimization rather than the only thing standing between grid retirement and
signal publication.

A peer shard carries no completion signal and does not report the queue idle. The
packet-scoped plugin callbacks are emitted once for the packet rather than once per
share, but by two different mechanisms. `onAmdgpuDispatchPacketProcessed` and
`onAmdgpuDispatchExecutionEnd` belong to the owner: a peer skips them outright.
`onAmdgpuDispatchExecutionBegin` is not owner-only -- it is emitted by whichever XCD
first places a workgroup, and `GridCompletion::claim_execution_begin()` suppresses
every later caller. The distinction is load-bearing when the owner's own share is
empty: the callback is necessarily emitted by a peer there, and an owner-only rule
would drop it. The workgroup and wavefront callbacks are not skipped either: every
XCD still reports the work it actually ran.

Destroying a fan-out queue discards any share that has not yet been published:
the teardown runs on the caller's thread and so cannot flush a partition's compute
units, and publishing without that write-back would let the owner signal with an
XCD's results still cached. Dropping them is sound **only because a fan-out queue
is always destroyed on every XCD at once** — the KFD paths sweep every command
processor and an owner cascades to its replicas — so no XCD is ever left holding a
grid that can no longer retire. A future change that tears one XCD's copy down
alone would strand the owner.

A shard still sitting in a peer's inbox when its replica is destroyed is dropped
for the same reason and on the same argument. It has not run and its XCD's caches
have not been written back, so crediting it would be worse than losing it: the
owner would retire the grid and fire the completion signal for workgroups that
never executed. KFD teardown is what reaches this window, since it removes
replicas in XCD order while a later owner is still registered.

### Queue exceptions and debugger notification

A trap exception has one owner for its complete mask. The send site records
whether the debugger or ROCr owns it; trap completion preserves that decision.
Runtime delivery freezes all replicas of the logical queue before publishing
one shared exception status and interrupt. Status publication and acknowledgment
polling use checked atomic memory accesses. An inaccessible status or an unchanged
status at the runtime acknowledgment deadline is a failed delivery, so the
exception remains available to a later debugger. When a debugger was attached at
the send site, its retained queue status also survives a successful ROCr
acknowledgment and becomes queryable when a matching exception bit is enabled.
A debugger can recover a retained fatal stop through a valid CWSR suspend/resume.
While the runtime ownership result is pending, resume reports a queue error and
preserves the stopped waves, saved CWSR image, and exception gate. Once the result
is committed, the debugger can retry recovery. Successful recovery clears the
exception gate on every replica, preserves independent runtime and debugger
suspension reasons, and schedules deferred queue work when all gates open.

Debugger publication separates the event from the notifier transport. Queue
status stays hidden while a write is in flight so a failed publication can roll
back a debugger-only stop. If QUERY arrives after reading the wake but before
that write commits, or while an overlapping ROCr reservation hides the event,
the session records a replacement-wake obligation. Once
status is visible, the retry worker sends that wake under the session lock,
without hiding the event again. The recovery write is bounded and holds no CU
or allocation lock. Retained events, including queue creation, survive transport
failures until acknowledged. Process events are already queryable during a
write; their claims record which bits QUERY consumed so completion cannot mark
a later event as already notified.

The notifier uses a disposable child because another holder of the shared file
description can change its blocking mode. Application signal handlers are
blocked before cloning and remain blocked in the child; the parent restores
its original mask. A deadline bounds the parent's wait, and a process-owned
reaper handles a child that has not exited after cancellation.

### Event-Driven Dispatch

The CP is event-driven, and work reaches it only through a registered queue --
there is no submit entry point on the CP itself:

- `register_queue(AqlQueueConfig)` / `unregister_queue(...)` - attach and detach an AQL
  queue. A host-accessible queue also starts the doorbell poll thread -- unless it
  is a fan-out replica. Peer copies of a fanned-out queue are host-accessible too,
  but their work arrives as dispatch shards from the owning XCD; a replica that read
  the ring would dispatch the same packets once per XCD, so only the owner polls.
- `handle_doorbell(...)` - the doorbell event handler. It fetches newly written
  packets from each queue's ring, then runs the dispatch loop.
- `step()` - one engine step of that same dispatch loop, for the internal test
  queues that are driven by `run()`/`step()` rather than by a poll thread.

A producer writes an AQL packet into the ring and rings the doorbell; the poll
thread notices the change and fires the doorbell event. For each workgroup in
this XCD's share -- the whole grid unless the queue fans out, in which case the
owner hands each peer its shard through `accept_fanout_shard()` and every CP
walks only its own -- the CP selects a placement and calls `dispatch_wf()`
for each wave. In WGP mode it rotates across shader engines and eligible
CU pairs. Each pair alternates its preferred CU. All waves of a workgroup
still run on one CU, which owns the barriers and completion for that group.

A self-driven CU uses `schedule_work()` to schedule `execute_quantum()` when
it has runnable waves. With batched functional dispatch, the CP owns the
continuation event and runs one `run_quantum()` per CU due at that tick.
After the batch, the CP handles queue advancement, completion publication,
cache maintenance and cross-CU effects on its engine thread.

On WGP-capable targets, functional dispatch uses batches even with a single
CPU thread. That thread runs the CUs in sequence. With more threads the
SoC's shared pool runs the same batch in parallel. Each worker mutates
only the state of its assigned CU. Competing CU- and WGP-mode queues
see the same free pairs when the CP refills them. The CP limits each CU
to `kFunctionalQuantum` steps per batch even if its configured quantum
is larger or unbounded. This lets other CUs run and the CP publish
completion signals while a kernel is polling. Even a lone CU must yield
so the CP releases the lock that protects queue registration and teardown.

The pool is host acceleration machinery, not part of the modeled GPU topology.
Its thread budget includes the calling CP thread plus retained workers, and
changing that budget must not change the observable result of a race-free
workload. Hot-hook callback serialization is enforced inside
`ExecutionPluginGroup`; replacing a plugin group neither changes the dispatch
budget nor reconstructs the pool.

One pool is shared by all CPs in an SoC, so retained worker counts do not
multiply with the XCD count. Each submission owns its task index, results,
and worker join. A short pool mutex protects pending assignments
and worker ownership; it is released before CU execution. Simdojo's `num_threads`
can therefore drive concurrent submissions from separate XCD partitions. With
E engine threads and dispatch width D, at most E + D - 1 CU threads can execute
at once, subject to available work. Each CP keeps its own scratch storage alive
and applies stateful completion actions only after its submission joins.
Different SoCs own independent pools. The pool assigns preferred workers
using the distinct caller partitions on its own SoC. An active worker can
suspend a synchronous quantum to start the last unclaimed CU. The pool
uses the same partition count to skip handoffs when it expects a backlog.
A worker outside the preferred group can still claim work.

For an idle grid split across partitions, the owner can defer placement
to the next epoch at the same tick so peers can start alongside it.
Duplicate doorbells respect the deferral while the grid remains eligible.

A functional quantum is a number of CU `step()` iterations rather than a count
of individual instructions. Each step visits the runnable wavefronts resident
on that CU and can issue one instruction for each of them. A quantum executes up
to `kFunctionalQuantum` such iterations, but may yield early when a wavefront
requests it (for example, `s_sleep` or a vendor-dependency retry). The next CU
or CP continuation is scheduled at `now + max(1, last_quantum_executed_)` -- by
the work actually executed -- so an early yield resumes promptly instead of
leaping a full quantum, while `max(1, ...)` keeps the event strictly in the
future. The quantum allows CU events to interleave, guaranteeing forward
progress for inter-CU synchronization patterns such as spin-locks or semaphore
acquire/release on global memory.

In the built-in synchronous CU, a worker can advance up to 16 steps under
one wave-state lock. A pending notification, a yield or debugger activity
ends the batch. Workgroup completions and execution failures are delivered
after the lock is released.

A wavefront that reaches `s_endpgm` halts: it frees its SGPR/VGPR
resources immediately and notifies the CP of workgroup completion (there
is no separate lazy retirement pass). When a CU has no resident
wavefronts it stops scheduling and fires its `on_idle` callback. When all
CUs are idle and no packets remain, the CP signals completion via
`engine()->primary_release()`.

Each queue journals its completion-signal updates and idle notifications.
An idle notification writes the event ID to the queue event's mailbox when
present, delivers the targeted interrupt for a nonzero event ID, then delivers
the generic interrupt.
An unavailable translated backing pauses admission and advancement only for
the queue whose journal is incomplete; the CP continues fetching, dispatching,
and retiring independent queues. A later retry resumes at the first uncommitted
publication stage, so callbacks, signal updates, mailbox writes, and interrupts
are not replayed.

---

## Dispatch Packet Flow

```
producer writes an AQL packet into the ring, then rings the doorbell
  └── doorbell poll thread observes the change -> doorbell event
        └── cp->handle_doorbell():
              fetch_from_queue() reads the packet and builds a DispatchEntry
                (a fanned-out packet also hands each peer XCD its shard here)
              then, for each workgroup of this XCD's share:
                cu = select an eligible CU for this dispatch mode
                cu->dispatch_wf(wg_id, pc, sgprs, vgprs)
                  └── find idle slot, allocate SGPR/VGPR blocks
                      initialize wavefront state (pc, wg_id)
                      self-driven: schedule_work() -> CU tick event
                      batched: CP continuation -> CU quantum on caller or pool
```

The in-flight record the CP builds from that packet is a `DispatchEntry`, which
carries among other things:

- `kernel_entry_pc` - byte address of kernel code in GPU memory
- `total_wgs` - workgroups to launch, narrowed to this XCD's share once sharded
- `wfs_per_workgroup` - wavefronts per workgroup
- `sgprs_per_wf` / `vgprs_per_wf` - register requirements (from code object)

Wavefronts are distributed round-robin across CUs within the XCD. Each CU
allocates a contiguous range of indices in its physical SGPR and VGPR files
for the wavefront. Backing storage is allocated lazily in 4 KiB chunks on first
mutable access; const reads of absent chunks return zero without allocating.
The backing storage need not be contiguous across chunks. For a fanned-out
dispatch this walk covers only the XCD's own share of the grid; see *Queue
ownership and XCD fan-out* above.

---

## Memory Hierarchy and Coherence

Each CU has private L1 scalar (K$) and L1 vector (V$) caches backed by a
shared L2 per XCD. The memory type (Mtype), derived from instruction
encoding bits (sc0/sc1/nt), controls caching behavior:

| Mtype | sc1 | sc0 | L1 Behavior | L2 Behavior |
|-------|-----|-----|-------------|-------------|
| RW    |  0  |  0  | Cached, write-through | Write-back |
| CC    |  0  |  1  | Invalidate-on-read, write-through | Write-through to HBM |
| UC    |  1  |  0  | Bypass | Bypass |
| NT    |  0  |  0+nt| Bypass L1 | Cached |

**CC (coherently cacheable)** loads invalidate the L1 line before
refetching from L2, matching real SC0/GLC hardware behavior. This
ensures that stores from other CUs (which write through L1 to L2)
are visible to polling loops.

An in-place KFD SVM registration can refer to host memory with no GPU
allocation. Another process can refill a shared buffer through a different
address. For the registered GPU, accesses to those host bytes bypass the
simulated data caches, including non-temporal loads. This also applies to
host bytes reclaimed after freeing a USERPTR allocation. When `ACCESS`
restores caching, the affected bytes get a fresh admission generation on
that GPU. A load then refetches host data even if the GPU never touched the
buffer during `ACCESS_IN_PLACE`. Ordinary host bytes that remain cacheable
keep their generations. Existing GPU allocations keep their own cache
policy. The registration grants no access to a denied range on another GPU.

**Atomic operations** (`flat_atomic_*`) bypass L1 entirely and perform
read-modify-write at L2. The old value is returned to vdst when
SC0/GLC is set. The L1 line is invalidated after the atomic to prevent
stale reads. Supported integer atomics: swap, cmpswap, add, sub,
smin/umin, smax/umax, and, or, xor, inc, dec.

**Scalar atomics** (`s_atomic_*`, `s_buffer_atomic_*` and their `_x2` forms,
CDNA1–4) bypass the L1 scalar cache and perform read-modify-write at L2; the
atomic boundary's coherence epoch makes stale K$ lines refetch. The old value
is returned to SDATA when GLC is set. Supported: swap, cmpswap, add, sub,
smin/umin, smax/umax, and, or, xor, inc, dec. Compare-swap reads the source
and then the compare value from SDATA and returns only the old value, to the
low half. A buffer atomic's address is the V# base plus the offset; stride
only scales the bound. A buffer atomic whose element is not wholly in range
performs no access and returns zero when GLC is set. A misaligned `_x2` buffer
atomic faults even when out of range. The CDNA ISA manuals do not describe
these bounds and fault-order rules. They are observed on gfx90a with
`s_buffer_atomic_inc[_x2]`, and the fault order also with
`s_buffer_atomic_dec_x2`. The other operations and CDNA targets are modeled
the same way by extrapolation, including `s_buffer_atomic_cmpswap_x2`, whose
bound covers its 8-byte memory element although SDATA holds 16 bytes.

**Atomicity against the host.** Vector and scalar atomics on this L2 path, and
PM4 `ATOMIC_MEM`, apply each update to the backing word as one hardware
compare-exchange (`atomic_update()` in `vm/amdgpu/atomic_op.h`). On host-backed
memory (KMD USERPTR, GTT and VRAM allocations) an update is therefore atomic
against CPU atomics on the same word, not only against other simulated
atomics. The exception is a word whose bytes map to two separate host ranges
within one GPU page: it is updated in a local copy, atomically only with
respect to the simulator. Translated-VM and SDMA atomics already use a
compare-exchange loop on the backing. LDS atomics never touch host memory. An
atomic lane whose address is not aligned to its size faults without updating
memory; earlier lanes of a vector atomic apply.

**Cache management instructions:**

- `s_dcache_inv` / `s_dcache_inv_vol` — invalidate the L1 scalar cache
- `s_gl1_inv` — invalidate the L1 vector cache

### Cache tag storage and measured cost

`CacheTag` is 96 bytes with translated-local backing and publication metadata,
compared with 40 bytes before that policy was added. A 64-set, four-way L1
therefore stores 24 KiB of tags instead of 10 KiB, including when it does not
use the extra fields. The inline metadata avoids a side-table lookup and
allocation on fills, hits, and eviction.

On 2026-11-09, a Release `-O3` build with amdclang++ 23 ran the existing
`L2CacheBenchmark.ScalarL1Hit` and `L2CacheBenchmark.VectorL1Hit` tests on one
pinned CPU of a Ryzen Threadripper PRO 9985WX. Five alternating runs after a
warmup gave median times of 6.518 and 8.726 ns/access on the pre-PR base
`b4b55168e84`, versus 18.285 and 22.680 ns/access on the parent branch.
These end-to-end hit tests include the PR's new admission and coherence paths;
their difference cannot be attributed to tag size alone. They establish a
cache-heavy regression to profile before claiming that the shared layout has
no throughput cost. Reproduce the check with the two GTest filters above in
matching Release builds, running each binary serially on the same CPU.

### Transaction observation boundaries

Cache geometry does not establish transfer atomicity. `MemoryTransactionPolicy`
selects an observation boundary independently of the 128-byte L1 vector and L2
cache lines. A 256-byte wave access consists of multiple transactions and may
observe different publication epochs in different transactions.

| Target | Modeled boundary | Basis |
|--------|------------------|-------|
| gfx1250 | 128 bytes | RCCL communication protocol evidence |
| Other or unknown targets, including gfx1251 | 128 bytes | Preserve existing compatibility behavior pending hardware qualification |
| Internal `unqualified_64()` profile | 64 bytes | Boundary tests; no production target selects it |

[RCCL's target selection](https://github.com/ROCm/rocm-systems/blob/9c35798820670b1a2301730c9b4ee90200731160/projects/rccl/src/include/archinfo.h#L40-L56)
uses 128-byte LL records for gfx1250 and 64-byte records for other targets.
Its [gfx1250 FIFO accesses](https://github.com/ROCm/rocm-systems/blob/9c35798820670b1a2301730c9b4ee90200731160/projects/rccl/src/device/prims_ll128.h#L15-L69)
use system-scope `b128` operations (16 bytes per lane). That evidence supports
a protocol model under the required access and buffer-ownership conditions;
it does not establish an arbitrary concurrent snapshot guarantee, a fabric
packet size, or the same behavior on every gfx12 target. Changing older target
defaults to 64 bytes requires qualification of the relevant physical access
paths. A cache-line size or fabric transfer width alone is insufficient.

The backing memory owns the policy; each CU inherits it. No per-target override
is enabled until qualification justifies changing a default. The policy bounds
coalesced vector transfers and legacy mapped-memory copies. Permuted non-overlapping lanes gather/scatter
through contiguous transactions; overlapping operands retain lane order.
Lanes crossing a boundary contribute byte fragments to each neighboring
transaction. Legacy mapped accesses synchronize on shared host-storage lock stripes, so
aliases and independent XCD cache objects coordinate. Stripe hashing remains
identical across policies: a shared stripe can serialize two adjacent 64-byte
transfers without making their combined 128 bytes one observation. Failed host
accesses release the stripes, and translated retries preserve completed requests.

Translated backends retain one request per lane-ordered run at the default
policy, avoiding extra transport/DMA round trips. Reordered runs are transaction
bounded; the internal 64-byte profile also splits ordered requests for testing.

Cache hits and fills may observe more bytes together than the selected boundary;
the model does not force every permitted interleaving. External physical-memory
backends still own their snapshot/publication contract, including translation
span boundaries. Tests demonstrate 64/128-byte request boundaries with unchanged
cache geometry, separate 64-byte publications, split 256-byte records, lane
permutations, aliases, and retry progress. These are simulator regressions, not
physical-hardware qualification results.

---

## Execution Modes

### Interactive Stepping (`rj_vm_step`)

Synchronous, single-threaded. The caller drives execution one tick at a
time:

```
rj_vm_step(vm, &active)
  └── engine.step()         process all events at next timestamp
        └── CP doorbell event fires → cp->step() drains dispatch queue
            CU tick events fire → execute one instruction per wavefront
```

Returns `active=1` while any wavefront is still executing. The engine is
built during `rj_vm_create()`, not on first step.

### Continuous Execution (`rj_vm_run`)

The simulation thread runs `engine.run()`, which drains the event queue
continuously. The main thread injects work via `schedule_event_async()`:

```
Main thread                          Simulation thread
───────────                          ─────────────────
                                     engine.run()
                                       └── epoch loop processes events
                                             │
write ring + ring doorbell ────────►  doorbell event → CP fetches the packet
  │                                          │
  │                                     handle_doorbell() dispatches wavefronts
  │                                     CU tick events execute instructions
  │                                          │
rj_vm_request_exit()     ──────────►  done_ set, workers stop
  │                                        (ends the epoch loop; SimulatedKfd::
  │                                         close() only tears down KFD process
  │                                         state and does not stop the engine)
  │
sim_thread.join()  ◄─────────────────────    engine shuts down components
  │
engine.shutdown()
```

In single-threaded mode, the engine drains events in timestamp order
without LBTS synchronization. The CP schedules doorbell events during
`startup()` for pre-loaded packets and via `schedule_event_async()` for
external submissions.

---

### CDNA5 named-barrier wakeups

`S_WAKEUP_BARRIER` targets peers in the issuer's workgroup. Sleeping recipients
wake immediately, and awake recipients receive one credit for a later sleep.
A positive ID selects peers associated with that named barrier. ID zero
selects peers without a named association.

The CDNA5 ISA also allows an unjoined wave to receive a named wake. It
specifies that `S_BARRIER_SIGNAL` changes the barrier count without recording
the signaler's identity. When a positive-ID wake could change an unassociated
peer's sleep or credit, the VM reports an unsupported instruction before
changing any peer. A peer that is already awake with a credit can keep it
under either interpretation.

## Simulation Integration

The hardware hierarchy plugs into simdojo's `SimulationEngine` directly. The C
API layer (`rj_vm.cpp`) owns the engine and wires that hierarchy into the
topology, under a `VirtualMachine` root:

1. **Construction** - The config loader parses a declarative JSON topology
   config and creates a `SoC` with engine configuration. What becomes the
   topology root depends on the entry point: `create_from_loaded()` wraps the
   loaded SoC -- or SoCs, for a multi-GPU config -- in a `VirtualMachine` and
   installs that via `set_root()`, which is what owns `SimulatedKfd`. A caller
   driving the config loader itself, as the tests do, may instead install its
   `SoC` as the root directly.

2. **`create()`** - Partitions topology, initializes all components, and
   sets up the engine.

3. **`run()`** - Starts all components and drains events continuously.
   In single-threaded mode, events are processed
   in timestamp order until the queue empties and termination conditions are
   met. In multi-threaded mode, workers run LBTS-synchronized epoch loops.

4. **`step()`** - Processes all events at the next timestamp (one tick step).
   Returns whether the simulation can continue.

5. **`shutdown()`** - Calls `shutdown()` on all components, tears down engine.

After `run()` returns, `last_exit()` provides a `ExitStatus` with
the termination reason (`COMPLETED`, `EXIT_REQUEST`, `INTERRUPTED`), the
simulation tick, and a human-readable message. Components can call
`engine()->request_exit(reason, code)` to stop the simulation.

---

## KMD Emulation (`kmd/`)

The `kmd/linux/` layer makes a real ROCm stack (ROCR + libhsakmt) run against the
simulated GPU without any kernel driver. It is Linux-only and activated via
`LD_PRELOAD`.

### Architecture

```
ROCm application
  └── ROCR / HIP runtime
        └── libhsakmt
              ├── open("/dev/kfd")    ──►  interposer.cpp intercepts
              ├── ioctl(kfd_fd, …)   ──►  SimulatedKfd::ioctl()
              ├── mmap(kfd_fd, …)    ──►  SimulatedKfd::mmap()
              ├── fopen("/sys/…")    ──►  interposer.cpp redirects → Sysfs temp dir
              └── close(kfd_fd)      ──►  SimulatedKfd::close()
```

### Components

| File | Purpose |
|------|---------|
| `interposer.cpp` | LD_PRELOAD shim: intercepts `open`, `ioctl`, `mmap`, `munmap`, `fopen`, `close` via syscall |
| `simulated_kfd.h/cpp` | `SimulatedKfd`: handles all KFD ioctls, owns doorbell/event pages |
| `sysfs.h/cpp` | `Sysfs`: generates a per-process `/tmp/rocjitsu_topology_*` directory that ROCR reads instead of the real `/sys/devices/virtual/kfd/kfd/topology` |

### KFD ioctl surface

| ioctl | Handler | Notes |
|-------|---------|-------|
| `GET_VERSION` | `get_version_ioctl` | Returns the implemented KFD UAPI version 1.18; the shared header describes 1.19, whose metadata-ring queue creation is unsupported |
| `GET_PROCESS_APERTURES_NEW` | `get_process_apertures_ioctl` | Returns `gpu_apertures(ordinal)` with per-instance `gpu_id`. LDS/scratch shift by `kApertureStride` per GPU, except on gfx10, which reports the same SH_MEM_BASES tags on every GPU; CDNA5 reports the GC 12.1 windows (4 GiB LDS at 2^61, 2^57-byte private at 2^60) on every GPU. The GPUVM limit is 2^56-1 for a GPU whose published target version is GC 12.1 or later and 2^47-1 otherwise; with no published topology, the SOC architecture decides |
| `ACQUIRE_VM` | `acquire_vm_ioctl` | No-op (VM is always acquired) |
| `ALLOC_MEMORY_OF_GPU` | `alloc_memory_ioctl` | Allocates fixed-size backing and assigns a GPU VA, with owner and backing lifetime tracked separately |
| `FREE_MEMORY_OF_GPU` | `free_memory_ioctl` | Retires the allocation's grants and mappings, then releases its backing after outstanding users finish |
| `MAP_MEMORY_TO_GPU` / `UNMAP` | map/unmap ioctls | Publish or retire counted per-device grants consulted by the GPU VM and fabric; peer VRAM maps also require a reachable owner route, so a GPU VA alone does not admit peer access |
| `CREATE_QUEUE` | `create_queue_ioctl` | Registers an AQL ring with the CP; deferred until doorbell page is mapped |
| `DESTROY_QUEUE` | `destroy_queue_ioctl` | Unregisters the ring from the CP |
| `CREATE_EVENT` | `create_event_ioctl` | Allocates a slot in the shared signal page |
| `DESTROY_EVENT` | `destroy_event_ioctl` | Removes event slot; wakes any WAIT_EVENTS callers |
| `SET_EVENT` | `set_event_ioctl` | Marks slot non-zero with `memory_order_release`; notifies waiters |
| `WAIT_EVENTS` | `wait_events_ioctl` | Waits up to 100ms then returns; simulates `wake_up_interruptible` |

In functional daemon mode, an aligned 32- or 64-bit atomic may operate on
a writable, uncached peer VRAM mapping backed by one shared allocation. This
requires a live grant and a unique route whose every hop is Infinity Fabric. The
strict VM atomic updates the same storage as the owner synchronously. It
does not model fabric latency or count as a fabric transfer. Ordinary peer
reads and writes still use the fabric. Cacheable peers, clocked execution
and VFIO peer BAR atomics are outside this support.

SDMA polls use atomic ingress for these peer counters and read ingress for
local counters, including read-only waits. A peer decrement updates only the
counter. The HSA mailbox and event ID following a local signal do not belong
to the imported counter and SDMA skips those reads.

### Signal event page

libhsakmt expects a shared backing page at the KFD mmap offset
`KFD_MMAP_TYPE_EVENTS | gpu_id`. Each 64-bit slot corresponds to one
`event_id`. libhsakmt polls `signal_page[event_id]` directly; non-zero means
the event is pending. `close()` sets all slots to 1 to unblock any polling
threads during shutdown. The backing is a memfd when file sizing and xattrs
are available, or a keeper token otherwise.

---

## C API (`rj_vm.h`)

The C API wraps the VM behind an opaque `rj_vm_t` handle:

`rj_vm_t` is reference-counted (extends `RefCounted`). Use `rj_vm_retain`
and `rj_vm_release` to manage shared ownership; `rj_vm_destroy` is a
convenience wrapper that releases the last reference and tears down the VM.

| Function | Description |
|----------|-------------|
| `rj_vm_create()` | Load config from JSON file, build VM and engine |
| `rj_vm_create_from_string()` | Load config from JSON string |
| `rj_vm_retain()` | Increment reference count |
| `rj_vm_release()` | Decrement reference count; destroys when it reaches zero |
| `rj_vm_destroy()` | Tear down VM |
| `rj_vm_step()` | One interactive step |
| `rj_vm_run()` | Run to completion via driver open/close |
| `rj_vm_save_checkpoint()` | Serialize VM state to FlatBuffer |
| `rj_vm_restore_checkpoint()` | Restore VM from checkpoint file |

### Example

```c
#include <rocjitsu/rocjitsu.h>

rj_vm_t *vm = NULL;
rj_vm_create("configs/gfx950_mi350x.json", &vm);

uint64_t ticks = 0;
rj_vm_run(vm, &ticks);

rj_vm_destroy(vm);
```

Internal C++ code (tests, GUI) accesses the `SoC` directly via the
config loader (`config::load_config()` / `config::load_config_from_string()`).
The `rj_vm.h` header is a pure C API with opaque handles.
