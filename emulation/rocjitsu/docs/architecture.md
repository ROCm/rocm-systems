# Architecture

rocjitsu is a full-system GPU simulator organized into layered components.
From bottom up:

```
┌─────────────────────────────────────────────┐
│  HIP / ROCR / RCCL  (unmodified binaries)   │
├─────────────────────────────────────────────┤
│  KMD Layer (kmd/linux/)                     │  ┌──────────────────────────┐
│    Interposer ── RemoteDriver ── RPC ───────┼──┤  Daemon (tools/rocjitsu) │
│    SimulatedDriver ── EventState            │  │  Unix socket RPC         │
├─────────────────────────────────────────────┤  └──────────────────────────┘
│  VM Layer (vm/amdgpu/)                      │
│    GPU SOC and component blocks             │
│    GpuVm (address spaces and translation)   │
│    GpuMemory (physical sparse backing)      │
│    Cache and memory models                  │
├─────────────────────────────────────────────┤
│  ISA Layer (isa/)                           │
│    Decoder ── Instruction ── Execute        │
│    GFX architecture targets                 │
├─────────────────────────────────────────────┤
│  Code Layer (code/)                         │
│    Executable ── AmdGpuCodeObject           │
│    BasicBlock ── DBT (binary translator)    │
├─────────────────────────────────────────────┤
│  Simdojo Engine (simdojo/)                  │
│    PDES ── Components ── Topology           │
│    Events ── Ports ── Links                 │
├─────────────────────────────────────────────┤
│  Config (config/)                           │
│    JSON ── FlatBuffers ── load_config       │
└─────────────────────────────────────────────┘
```

## Components

### Simdojo (`lib/simdojo/`)

Parallel Discrete Event Simulation (PDES) framework. Provides the
component model, topology builder, event queue, and multi-threaded
execution engine with barrier-based LBTS synchronization.

See [simdojo.md](simdojo.md) for the full design.

### VM — GPU Hardware Model (`vm/amdgpu/`)

See [vm-design.md](vm-design.md) for the full hardware model design.
Models the GPU hardware pipeline:

- **CommandProcessor** — Monitors compute doorbells, fetches AQL packets, prepares native
  PM4 ring submissions for the PM4 processor, parses kernel descriptors, and dispatches
  workgroups to CUs. It does not own or execute SDMA queues.
- **ComputeUnit** — Executes wavefronts. Manages SGPR/VGPR register
  files, LDS, and scratch memory. Supports functional and clocked
  execution. The `rocjitsu_cu_execution` CMake target supplies the CU, memory
  services, and AMDGPU execution ISA to standalone drivers.
- **Image addressing and completion** — The AMDGPU VM owns the texture helpers under
  `vm/amdgpu/cu/graphics/` and builds them into `rocjitsu_cu_execution`. The ISA decoder
  prepares image requests against AMDGPU descriptors and the CU's address
  configuration. These helpers calculate texel footprints, access metadata
  through the VM, and publish sampled values and feedback through AMDGPU
  register and memory state.
- **CompletionTracker** — Tracks per-dispatch workgroup retirement.
  Fires completion signals in submission order. On HQD idle, it writes the queue
  event's mailbox when present and delivers the idle interrupts. Guest-visible
  publication is journaled across transient backing stalls. Only the affected
  queue pauses while independent queues keep fetching and dispatching.
- **ShaderEngine / XCD / IOD** — Hierarchical GPU topology matching
  real hardware (shader engines contain CU arrays, XCDs contain SEs).
- **GpuVm** — Frontend-neutral owner of address-space identity, lifetime,
  translation policy, permissions, invalidation epochs, and typed access
  outcomes. Legacy KFD/interposer and PCI/VFIO queues retain the same
  generation-checked address-space handles and feed the same CP, SDMA, and CU
  execution models. Queue execution owners also retain a `GpuVmBindingLease`,
  which prevents address-space teardown while they can still take new immutable
  access snapshots; this lifetime pin is separate from frontend queue-reference
  accounting.
- **LegacyGpuVmAdapter / LegacyAddressSpace** — KFD-owned compatibility layer
  for the interposer path. Each process registration gets an isolated
  `LegacyAddressSpace` that adapts legacy page tables, passthrough,
  client-process access, fault delivery, MTYPE resolution, copies, and atomics
  to the generic `GpuVm` translator and backing interfaces.
- **GpuMemory** — Physical sparse backing bytes only. It has no VMID routing,
  translation policy, process mappings, or transport endpoint. HBM controllers
  adapt simdojo memory requests into `GpuVm` accesses or direct physical
  backing operations. A SoC-owned `GpuMemoryPhysicalAccess` adapter and
  handle-only identity address space route standalone model queues through the
  same `GpuVmAccess` interface without claiming VMID 0 from PCI/VFIO. The SoC
  installs this backing as configuration state: repeated installation of the
  same object is idempotent, but replacing it with a different backing is not a
  supported runtime operation.
- **SdmaQueueScheduler** — SoC-owned SDMA scheduler with one dedicated worker. It owns
  every SDMA ring consumer, provides round-robin service with bounded root-packet
  turns, retries temporary backing failures, and synchronously quiesces a queue
  before detaching it. Individual long-running SDMA packets retain resumable
  continuation state but are not yet preempted by an intra-packet work quantum.
- **SdmaRingConsumer** — Transport-neutral owner of one SDMA root ring's device
  cursor, immutable VM snapshot, wrapped fetch progress, typed semantic
  continuation, retirement publication, and terminal state. Legacy KFD and PCI/MES
  create queues through `GpuQueueRegistry` and the same SDMA binding factory; the command
  processor is not part of the SDMA path.
- **Packet processors** — `AqlPacketProcessor` and `SdmaPacketProcessor` implement
  the same compile-time, one-head-packet
  processing contract while retaining protocol-specific request and diagnostic
  state. An SDMA request carries caller-owned opaque continuation state because
  an SDMA packet may block after a partial effect; AQL retries are
  restartable and require no continuation. Packet processors
  do not own queue registration, scheduling, ring lifetime, or completion
  tracking. Expected guest-packet and descriptor failures are returned as typed
  per-queue results; they do not escape as simulator exceptions or stop unrelated
  queues.
- **PM4 packet processing** — `pm4/pm4_packet_processor` processes production
  compute rings and DRM indirect-buffer streams. It owns packet fetching, opcode
  effects, register updates, nested IB traversal, and cursor publication over
  CP-owned queue state. CP supplies architecture, cache flushing, dispatch
  admission, retry scheduling, and synchronous fault cancellation callbacks.
  Temporary unavailability retains command and cursor-publication state for retry;
  cancellation stops resident waves before submission resources are released.
  CP retains queue scheduling and dispatch completion. For native rings, CP captures
  the VM snapshot, initializes the consumer cursor, builds root submissions from
  doorbells, and retries pending cursor publication even while execution is suspended.
  The processor traverses submitted packets and IBs and commits/publishes their
  retirement through the shared cursor journal. Its `retry` callback must set
  `command_retry_pending`; CP clears it when resuming. The `dispatch` callback adds
  admitted work to `dispatches.entries`, which CP retires before processing resumes.
  The processor sets `publication_faulted` before requesting cancellation on a
  terminal publication failure; the cancellation callback marks the queue faulted,
  cancels pending work, and notifies failed submissions.
- **PCI/VFIO adapters** — PCI configuration, BAR/MMIO, DMA, interrupts, and
  transport-session lifetime. These adapt accesses into `GpuVm` and the shared
  block models; they do not contain alternate CP, MES, SDMA, or shader models.
- **Cache hierarchy** — L1 vector cache, L1 scalar cache, L2 cache,
  memory-side cache. MTYPE-aware (UC, CC, RW).
- **Execution plugins** — Pluggable hooks for race detection, kernel
  logging, and more. See [plugins.md](plugins.md).

#### Reusing CU execution

Link `rocjitsu_cu_execution` for a standalone driver. It is an in-tree CMake
static library, with matching headers, generated ISA bindings and compile
options. `ComputeUnitCore` owns architectural execution, memory routing,
wave lifetimes, wait counters and barrier resolution. `IsaExecComputeUnit`
adds the selected ISA's register file and wave type. Construction selects
the synchronous or asynchronous functional CU. A quantum calls its step
implementation directly. The embedded scalar, global and local memory
pipelines bind initiation and writeback at compile time. Custom backends
and retries share the same ownership and completion protocol. A backend
can borrow `MemoryAccessCompletionFactory` during writeback. Only the
callback it returns can outlive the call.

ISA wrappers keep their own operand and immediate decoding. For example,
CDNA1 through CDNA4 and GFX11/GFX12 share
[`capture_vector_addresses`](../lib/rocjitsu/src/rocjitsu/isa/arch/amdgpu/shared/addr_calc_flat.h)
for GLOBAL addressing. It resolves each source register once per wave and
preserves inactive lanes. FLAT segment selection follows the target's rules.

A clocked model can derive a shell from
`ExecComputeUnit<simdojo::ExecMode::CLOCKED>` and construct it with
`create_compute_unit<Shell>()` from `cu/compute_unit_isa.h`. The factory
validates the configuration and selects the register implementation from the
same built-in AMDGPU provider list as the ISA registry. Keep this header in
the factory translation unit. Use a [topology provider](configuration.md) to
supply a WGP that constructs the shell. A built-in clocked CU without an
external driver issues one functional pass per event. That mode makes no
prediction of hardware latency.

An external driver follows these rules.

1. Bind one wakeup with `bind_issue_driver()` before engine attachment. On
   wakeup, schedule a future clock edge on the owning partition. The scheduler
   preserves that binding across worker-pool changes. Pass the driver's clock
   domain to count shader cycles on its edges, including idle intervals.
   The domain must outlive the CU. Restored time contributes a fixed cycle
   offset, so adjacent issue edges stay one cycle apart. Issue delays still
   use local CU steps. A checkpoint cannot preserve the clock binding and
   a save request fails before opening the file.
2. A workgroup is published after all waves are initialized. To delay launch,
   override `holds_placed_waves()` and record slot generations during
   `workgroup_placed()`. Delayed events call `launch_wave()` with the saved
   generation. Drop cancelled work and stale launches. Terminal callbacks
   run on the producer after releasing the wave lock. Queue teardown may
   run on another thread. Use a synchronized queue and an engine event to
   deliver withdrawals to the owner of partition-local state.
3. On each clock edge, call `run_issue_cycle()` with a mask of grants. An
   empty mask still advances retries, waits and sleep. Only the returned mask
   identifies instructions that issued. Drivers needing issue details allocate
   one `IssueRecord` per slot and pass the storage on each cycle. Records own
   their instruction words. `charges` counts architectural allocations and
   `response_tokens()` identifies domains receiving requests. Any routed
   address spans are borrowed only during the listener callback.
4. To skip cycles, first establish that the driver has no grants or other
   internal events and that `issue_cycle_idle()` holds. Stop before the first
   possible state change and account for the elapsed idle cycles exactly once.
   A wakeup must shorten a pending skip. Use the [Simdojo clock](simdojo.md)
   for fractional periods and its inverse to find the first eligible edge.

The ordinary functional specialization omits instruction recording. The
clocked specialization uses the same decoder, instruction handlers and
retirement path. Changes to either mode should compare architectural results,
including memory faults, waits and cancellation. Measure host execution cost
separately from simulated cycles.

### PCI/VFIO control-path boundary

`VfioDeviceHost` owns only the libvfio-user transport boundary. It translates
VFIO callbacks into PCI configuration, BAR/MMIO, DMA, and interrupt operations;
it does not implement GPU queues or execution engines. A `PciTransportSession`
adds a generation-checked lifetime around the active DMA/IRQ endpoints, and
operation leases keep an in-flight callback bound to the session generation it
captured even if the transport is detached or replaced concurrently.

`GpuPciDevice` owns the device-facing control plane. MMIO writes enqueue
deferred work into a FIFO, and reset advances the device epoch so stale work is
discarded rather than applied to a replacement session. Register-block
observers publish queue changes through `GpuQueueRegistry`; command-processor queue
registration is delivered through the CP inbox on the CP's execution context.
Observer callbacks, reset, and deferred-work draining must not run while the
libvfio-user `vfu_mutex_` is held, because those paths can re-enter transport or
simulation services.

The generation registry selects a named discovery profile for each PCI target.
The GC, ATHUB and SDMA records in that profile select the register frontends.

| ISA target | Compute queue setup | Process address space | User SDMA setup |
|---|---|---|---|
| gfx942 | GC 9.4.3 HQD registers | ATHUB 1.8.0 VMID/PASID mapping | SDMA 4.4.2 RLC registers |
| gfx950 | GC 9.5.0 HQD registers | ATHUB 2.1.0 VMID/PASID mapping | SDMA 4.4.5 RLC registers |
| gfx1250 | GC 12.1.0 MES | MES supplies the PASID and page-table root | MES supplies an SDMA 7.1 MQD |

The shared HQD and SDMA user-queue models live in `pci/`. Their GFX9
register layouts live in `pci/gfx9/`.
The gfx942 package register lives in `pci/gfx942/`. On gfx1250, GC 12.1.0
selects the kernel HQD and MES control register layout in `pci/gfx1250/`.
The common PCI MES adapter uses that layout to expose the kernel ring and
publish its cursors. ATHUB 4.1.0 participates in discovery on this target.
An unknown GC revision has no queue frontend.

The shared MES engine in `amdgpu/mes/` owns queue lifetime, process address
spaces and completion retries. Its v12 firmware decoder translates scheduler
frames into queue operations. The v12 MQD reader uses the HQD fields common
to the GC 12.0 and 12.1 descriptors and the SDMA ring fields shared with
the register frontends.

The PCI models are adapters over the shared `GpuVm`, `CommandProcessor`, MES,
`SdmaQueueScheduler`, and CU objects. They must not grow alternate CP/MES/SDMA
execution models; new PCI-visible behavior should terminate at the narrow MMIO,
DMA, interrupt, address-space, or queue-registry interface owned by the
corresponding core model.

The firmware-free non-AQL compute ring follows the same boundary. MES
maps the queue and selects its `GpuVm` address space, then registers it with the
selected command processor through `GpuQueueRegistry`. The registry binding is
only a lifetime and notification adapter. `CommandProcessor` owns AQL, native
PM4 and DRM compute queues in `ComputeQueueRecord`. Each record retains ring
configuration, shader registers, command streams, dispatches and cursor publication.
Native register writes require the MMIO model's supported register-write sink;
unsupported writes fault the queue. DRM submissions may ignore unused graphics state.

Queue service, removal and reconfiguration serialize under `hw_queue_mutex_`.
VM and register callbacks execute under that lock, so callbacks must not acquire
frontend locks whose holders can enter the CP. Each PM4 service turn is bounded.
Graceful removal waits for command streams, shader dispatches and durable
publications; forced removal cancels them. VM-polled native PM4 rings are rejected
until they have an execution poller; explicit and host-polled rings are supported.
Each service transaction pins both its `GpuVmAccess` and producer boundary; work
announced after a root replacement is deferred to a new snapshot rather than
being appended to an older blocked transaction.
Ordinary queue removal is prepared before `GpuQueueRegistry` revokes the handle.
If retirement has not yet been published, PM4 reports the removal as temporarily
unavailable, keeps the same queue generation live, and completes publication
before a later removal retry. Device reset and lost-session teardown use the
separate force-cancel path and never wait indefinitely on inaccessible backing.
The AQL binding follows the same graceful-close rule: it remains registered while
cursor, completion-signal, or queue-idle publication is retryable, while reset
and rollback retain an explicit force-cancel path.

SDMA follows the same composition rule. KFD and PCI/MES decode queue
configuration and producer notifications, then submit typed operations through
`GpuQueueRegistry` to the shared SDMA binding factory. The SoC-owned `SdmaQueueScheduler` schedules
those queues on its worker, while `SdmaRingConsumer` owns root-ring traversal and
delegates packet semantics to `SdmaPacketProcessor`. A service attempt retains one
`GpuVmAccess` for the head packet through incremental fetch, execution, and
read-pointer publication. It fetches one framing dword first and expands only to
the processor-requested packet extent, so an unavailable later ring page cannot
block an already available head packet. A completed conditional packet whose
skip extends beyond the current producer cursor is retained without re-evaluation
and retired only after that extent becomes producer-visible. Temporary backing or
transport unavailability resumes that exact state; malformed requests and permanent
faults terminate the queue without replaying already-retired packet effects.

Queue lifecycle is shared without forcing unrelated protocols into one execution
engine. AQL, PM4, and SDMA use `GpuQueueRegistry`, reusable `QueueBindingFactory` objects,
and unique per-registration `QueueBinding` objects. PM4 and SDMA share
`ConsumerCursorJournal` for retry-safe consumer publication; SDMA and the
production PM4 compute-ring path share `CircularRingReader` for wrap-safe
fetches. AQL and SDMA expose the same `PacketProcessResult` envelope
and core processor operation. The common layer validates only
protocol-independent status,
retirement, and input-growth invariants. `required_bytes` is the fetch extent
needed to process the head packet, while `retirement_bytes` is the cursor advance
requested after processing and may include protocol-defined skipped commands. The
ring owner validates that retirement extent against its capacity and the
producer-visible cursor. The protocols remain concrete protocol
implementations because their request, scheduling, retry, and completion
semantics differ; SDMA continuation lifetime remains with its ring consumer.

```text
KFD / MES / PCI MMIO
        |
        v
GpuQueueRegistry + shared SDMA binding factory
        |
        v
SoC-owned SdmaQueueScheduler worker
        |
        v
SdmaRingConsumer / SdmaPacketProcessor
        |
        v
immutable GpuVmAccess -> GpuVm translation -> physical backing
```

### ISA — Instruction Set Architecture (`isa/`)

Instruction decoding and execution for AMD GPU architectures plus
RISC-V. Most files are autogenerated from the MR ISA XML spec by the
`amdisa` codegen pipeline.

- **Decoder** — Decodes variable-length instructions from code objects.
- **Concrete target capabilities** — Variant-aware consumers combine generated
  instruction-and-encoding legality with provider-authored behavioral and
  execution capabilities. Architecture-only lookup uses an explicit concrete
  default, while capability fields default to the fail-closed behavior.
- **Instruction** — Per-encoding instruction structs with typed fields.
- **Execute** — Instruction semantics (shared templates across ISAs
  where possible).
- **Operand resolution** — SGPR, VGPR, literal, inline constant,
  FLAT_SCRATCH encoding.

Hand-written files handle address calculation (`addr_calc_flat.h`),
matrix math execution (`mma_exec.h`), and ISA-specific traits.

See [codegen.md](codegen.md) for the full codegen pipeline and
regeneration commands. See [isa-target-providers.md](isa-target-providers.md)
for target identity, static provider composition, and model-only linkage.

### KMD — Kernel Mode Driver Emulation (`kmd/linux/`)

Emulates the AMDKFD kernel driver via LD_PRELOAD interposition:

- **Interposer** — Intercepts `open`, `close`, `ioctl`, `mmap`,
  `munmap`, `fopen`, `dup2`, `fork` to route `/dev/kfd` operations.
- **SimulatedDriver** — Handles KFD ioctls (create_queue,
  alloc_memory, map_memory, wait_events, etc.). Manages per-process
  state (page tables, doorbells, events).
- **RemoteDriver** — Client-side RPC stub for daemon mode. Forwards
  ioctls over a Unix socket to the daemon's SimulatedDriver.
- **EventState** — KFD event lifecycle (create, set, reset, wait,
  destroy). Signal page uses the same shared backing as GPU allocations.

GPU allocations, doorbells, event pages, and GEM objects use the private
`rocjitsu-memory` helper to keep backing creation independent of application
file-size limits. It provides native memfds or shared-memory tokens consumed
through the `memory_backing` adapters. See [KFD and GEM memory backing](memory-backing.md)
for allocation policy, mapping semantics, resource limits, and helper lifecycle.

### Code — Executable Loading & Analysis (`code/`)

- **Executable** — Loads x86 HIP fat binaries, extracts Clang offload
  bundles, parses AMD GPU HSA device ELFs.
- **BasicBlock** — Control-flow basic block construction from decoded
  instruction streams.
- **DBT** — Dynamic Binary Translation between ISA pairs. Uses
  autogenerated legalization tables and encoding translators.
  See [dbt-design.md](dbt-design.md) for the full design.
- **DBI** — Dynamic Binary Instrumentation. Instruments existing
  binaries with probe functions for tracing, software counters,
  and more. See [dbi-design.md](dbi-design.md) for the current state.

Probe code and the destination code object must resolve to the same concrete
GPU target. Instrumentation rejects cross-variant insertion because no
concrete-target legalization contract proves that every copied instruction is
legal for the destination target.

#### Loading and inspecting a code object (C API)

```c
rj_code_executable_t *exec = NULL;
rj_code_executable_create("kernels/matmul_naive.o", &exec);

rj_code_object_t *obj = NULL;
rj_code_executable_get_code_object(exec, ROCJITSU_CODE_TARGET_GFX942, 0, &obj);

rj_code_basic_block_list_t *bbs = NULL;
rj_code_basic_block_list_create(obj, ROCJITSU_CODE_TARGET_GFX942, &bbs);

uint32_t num_blocks = rj_code_basic_block_list_size(bbs);
for (uint32_t i = 0; i < num_blocks; ++i) {
    rj_code_basic_block_t *bb = NULL;
    rj_code_basic_block_list_get(bbs, i, &bb);

    for (const rj_code_inst_t *inst = rj_code_basic_block_first_inst(bb);
         inst != NULL; inst = rj_code_inst_next(inst)) {
        char buf[256];
        rj_code_inst_disassemble(inst, buf, sizeof(buf));
        printf("%s\n", buf);
    }

    rj_code_basic_block_destroy(bb);
    rj_code_basic_block_release(bb);
}

rj_code_basic_block_list_destroy(bbs);
rj_code_object_destroy(obj);
rj_code_object_release(obj);
rj_code_executable_destroy(exec);
```

### Analysis (`code/analysis/`)

Register liveness and def-use chain analysis over GPU kernel CFGs.
Shared by DBT (for temporary register allocation during instruction
expansion) and DBI (for spill slot planning).

- **LivenessAnalysis** — Backward dataflow over `BasicBlock` CFG scoped
  to a single kernel. Provides `live_before(inst)`, `find_free_run()`,
  `find_free_sgpr_pair()` for safe register allocation in injected code.
- **DefUseChain** — Per-instruction def-use relationships including
  implicit operands (e.g., FLAT `saddr` SGPR pairs).

### Config (`config/`)

JSON configuration validated against FlatBuffers schemas. The
`load_config` functions build the full GPU topology (SoC, XCDs, SEs,
CUs, caches, memory) from a single JSON file.

See [configuration.md](configuration.md) for the config format.

### CLI (`tools/rocjitsu/`)

Three execution modes:

- **Local** — In-process simulation via LD_PRELOAD
- **Daemon** — Fork a daemon server, then exec the application
- **Attach** — Connect to a running daemon

See [rocjitsu-cli.md](rocjitsu-cli.md) for the daemon RPC protocol.
