# Simulation Framework Design

A simulation framework for modeling hardware systems as hierarchical compound
graphs [1]. Runs a conservative barrier-based Parallel Discrete Event
Simulation (PDES) [2][3] with Lower Bound on Time Stamp (LBTS)
synchronization. Untimed (functional) components participate in the same
event loop via the `Functional<Base>` mixin.

## File Overview

| File | Purpose |
|------|---------|
| `sim_types.h` | Tick, ComponentID, LinkID, PortID, PartitionID, ExitReason, ExitStatus |
| `event.h` | EventType, EventHandler, Event |
| `event_queue.h` | EventQueueEntry, EventQueue, CrossPartitionQueue |
| `message.h` | MessageHeader, Message (with uintptr_t payload), MessageQueue |
| `node.h` | Node identity, parent and hierarchical path |
| `component.h` | Component and CompositeComponent own ports and child components |
| `port.h` | Port direction, built-in protocols, typed ports and protocol compatibility |
| `link.h` | Link and QueuedLink carry messages between ports |
| `component.cpp` | Component ownership, port construction and link delivery |
| `clock_domain.h` | ClockDomain (frequency, period, phase offset) |
| `clocked.h` | `Clocked<Base>` mixin for clock-driven components |
| `topology.h` | Topology, Partition, AdjacencyGraph, Partitioner |
| `topology.cpp` | Topology wiring, graph construction, multilevel Fiduccia-Mattheyses (FM) partitioning |
| `functional.h` | `Functional<Base>` mixin for untimed components |
| `exec_mode.h` | ExecMode enum (FUNCTIONAL, CLOCKED) and `ExecBase<Mode, Base>` alias |
| `pacing_controller.h` | PacingController - PI-controlled wall-clock pacing with token bucket burst absorption |
| `simulation.h` | PartitionContext, SimulationEngine |
| `simulation.cpp` | Engine run loop, event dispatch, LBTS computation (multi-threaded) |
| `components/memory_interface.h` | MemoryInterface - abstract byte-addressed memory controller |
| `components/cache.h` | `Cache<NumSets, Assoc, LineSizeBits>` - set-associative cache template |
| `components/bounded_pipe.h` | `BoundedPipe<T>` admits queued requests to a fixed-latency pipeline |
| `components/sparse_memory.h` | SparseMemory - page-allocated flat address space |
| `components/retained_memory_range.h` | RetainedMemoryRange - a bounded view that keeps existing storage alive |
| `components/register_file.h` | RegisterFile - typed register storage with read/write interface |
| `components/vector_reg.h` | `VectorReg<N, T>` - Simulated vector register with one element per guest lane |
| *(uses `util/debug_print.h`)* | Conditional debug output (`util::debug` namespace) |

---

## Simulation Time

All timestamps, periods, latencies, and phase offsets are expressed in
`Tick` (`uint64_t`). The tick resolution is fixed globally at 1 picosecond
(`TICKS_PER_SECOND = 1'000'000'000'000`). A 1 GHz clock has a period of 1000
ticks (1 ns); a 2 GHz clock has 500 ticks.

Frequency is a separate dimension measured in Hz (`uint64_t`), not ticks.
The two are mixed in expressions like `TICKS_PER_SECOND / frequency_hz` to
produce a `Tick` period, which is dimensionally correct.

---

## Compound Graph

The simulation topology is a **compound graph** [4] - a graph that combines
two kinds of relationships:

- **Inclusion edges** (parent-child): form the component tree, modeling
  physical containment (e.g., a board contains processors, which contain
  functional units)
- **Adjacency edges** (links): model communication channels between
  components, each with a propagation latency

This mirrors how hardware is structured: a hierarchy of blocks connected by
buses, crossbars, and point-to-point links.

### Components

**Component** is a leaf simulation entity that processes events. It owns
ports and interacts with the simulation engine. Event handlers are
registered directly on ports via `Port::set_handler()`. Key virtual
methods:

- `initialize()` / `startup()` / `shutdown()` - lifecycle hooks called by
  the engine during `create()`, `run()`, and `shutdown()` respectively
- `step()` - execute one unit of component-specific work (domain-level
  API for concrete types, not called by the engine)
- `is_composite()` - returns false for leaves, true for composites

**CompositeComponent** extends Component with a child list. Critically, a
composite can also handle events itself - it is not just a passive
container. This lets you model a block that both contains sub-blocks
and directly handles some events (e.g., routing, arbitration) without
introducing artificial wrapper components.

`CompositeComponent` can serve as the topology root directly. All
execution is event-driven — components schedule events during `startup()`
and respond to them via event handlers.

`collect_components()` flattens the entire subtree including composites,
so the engine initializes and dispatches to all components uniformly.

### Ports and Links

**Ports** are named connection points on a component. Each port owns a
reusable `Event` for message arrivals. Sending is done via `Port::send()`;
receiving is handled by calling `Port::set_handler()` to register a
callback that the engine invokes when a message arrives. Each port has a
direction (`PortDirection::IN` or `PortDirection::OUT`) and an optional
protocol tag (`PortProtocol`). `send()` is only valid on `OUT` ports.

Include `simdojo/sim/port.h` to define a model endpoint. For a specialized
protocol, derive a packet from `Message`, give it a static `protocol_name`,
and use `TypedPort<Packet, PortDirection::OUT>` and
`TypedPort<Packet, PortDirection::IN>` at the two ends. A specialized
output feeds an input with the same protocol name and C++ packet type.
An `UNTYPED` port can connect to the built-in protocol families.

**Links** are **unidirectional** connections between two ports with a
propagation latency. Links have an execution mode: `CLOCKED` (default)
routes messages through the engine event queue with latency; `FUNCTIONAL`
invokes the destination handler synchronously with zero overhead.
Bidirectional communication requires two links, one per direction. This
matches hardware reality (request and response paths are separate) and
keeps timing, flow control, and routing simple.

```
Component0           Component1
  P0 ----link A----> P1       (request path, 10 tick latency)
  P3 <---link B----- P2       (response path, 5 tick latency)
```

`Topology::add_bidirectional_link(a_out, b_in, b_out, a_in, fwd, rev)`
is a convenience that creates two unidirectional links in one call. It
takes four ports (two per component: one OUT, one IN) and two latencies.

**QueuedLink** is a variant that buffers messages in a bounded priority
queue instead of routing them through the engine immediately. The
receiving component explicitly drains messages when ready - useful for
pull-based consumption patterns like a clocked component that processes
its input queue each cycle.

---

## Clock Domains

A `ClockDomain` defines a shared clock source with a frequency, period, and
phase offset. Derived domains can be created with a frequency divider,
modeling clock hierarchies (e.g., a 1 GHz core clock deriving a 500 MHz
memory clock).

`domain.edge(cycle)` rounds the elapsed time since the phase offset down to
whole ticks. For example, at 3 GHz the first three edges after phase zero
are at ticks 333, 666 and 1000. Adding the rounded `period()` repeatedly
would lose one tick every three cycles. `cycle_at_or_after(tick)` gives
the first cycle whose edge reaches that tick. `next_edge(tick)` returns
the corresponding tick. Cycle zero is the phase offset. A component
starts on cycle one. With one worker, an edge at `kMaxTick` runs once
and the clock stops. With multiple workers, the scheduler treats
`kMaxTick` as idle. The engine can report quiescence while that edge is
still pending and `running()` is true. Schedule required work before
`kMaxTick` in a partitioned simulation.

For an elapsed duration, `latency_cycles(duration)` rounds to the
nearest cycle independently of phase. A positive duration takes at
least one cycle.

The `Clocked<Base>` mixin adds clock-driven behavior to any component
type. Subclasses override the virtual `advance(Tick now)` callback, which
runs on each scheduled rising edge. Return true to schedule the next
edge. Return false to clock only when work is scheduled. `clock_cycle()`
is the absolute cycle of the executing or last completed callback.
A stopped clock resumes on that grid with `resume_clock(earliest_tick)`.

For sparse work, call `wake_on(cycle)` from a callback on the component's
partition. The first request queues one clock event. An earlier request
moves it forward. The callback must request the next outstanding deadline
before returning false. Use `landing_cycle(ready_tick, setup_ticks)` to
sample an input on a future edge, or `wake_next()` when new work interrupts
a wait.

Blocks sharing a clock may batch work in a `LocalEventQueue<T, Key>`.
Use a domain cycle as the key and include any required ordering fields
for ties. Keep request data in the value. Drain due entries during
`advance()` and schedule the earliest remaining key. Send work to other
partitions through ports.

```cpp
class Pipeline : public Clocked<Component> {
public:
  Pipeline(const ClockDomain &clk) : Clocked("pipeline", clk) {}
  bool advance(Tick now) override { /* process one cycle */ return true; }
};
```

`Clocked` is templated on the base class, so it works with both `Component`
and `CompositeComponent`:

```cpp
class CPU : public Clocked<CompositeComponent> { ... };
```

For a pipeline with fixed latency and bounded input, `BoundedPipe<T>`
counts reservations against the queue capacity. Each `tick(cycle)`
completes at most one request and then admits at most one. A producer
accepting a request after that tick waits for the next admission.
`next_event_cycle(cycle)` gives the earliest useful cycle for the owner
to tick again, assuming no further input. It returns `kMaxCycle` if the
pipe is empty or the next event lies beyond the cycle range. A request
due exactly at `kMaxCycle` can complete then. A later one stays in flight.

### Functional Components

The `Functional<Base>` mixin is the untimed counterpart to `Clocked`.
Subclasses override `advance(Tick now)`, which is called repeatedly with a
monotonic tick counter (synthetic timestamp, not wall time). Return true to
continue advancing, false to halt. Used for components that model behavior
without cycle accuracy.

```cpp
class Memory : public Functional<Component> {
public:
  Memory() : Functional("memory") {}
  bool advance(Tick now) override { /* process one request */ return true; }
};
```

Like `Clocked`, it is templated on the base class and self-schedules via the
engine's event queue.

### Execution Mode Selection

The `ExecMode` enum and `ExecBase<Mode, Base>` alias (in `exec_mode.h`)
allow generic components to be templated on their execution mode:

```cpp
template <ExecMode Mode>
class MyComponent : public ExecBase<Mode, Component> {
public:
  bool advance(Tick now) override { /* same logic for both modes */ }
};
```

`ExecBase<FUNCTIONAL, Component>` resolves to `Functional<Component>`;
`ExecBase<CLOCKED, Component>` resolves to `Clocked<Component>`. This
enables a single component implementation that works in either mode,
selected at compile time.

---

## Component Library

The `components/` directory provides reusable building blocks for hardware
models. These are architecture-agnostic data structures and interfaces.

**MemoryInterface** (`memory_interface.h`) is the abstract base for all
byte-addressed memory controllers. Controllers (cache controllers, memory
controllers, scratchpad memories) implement this interface. Backing stores
(`SparseMemory`, `Cache<>`) are data structures that do not implement it.

**Cache** (`cache.h`) is a set-associative cache template parameterized on
number of sets, associativity, and line size. Provides `lookup()`, `fill()`,
and `flush()`. Used as a backing store inside cache controllers.

**SparseMemory** (`sparse_memory.h`) owns the pages of a simulated address
space. An unwritten address reads as zero. Writes and explicit reservations
allocate 4 KiB pages. AMDGPU `GpuMemory` and RISC-V `Memory` use it for their
modeled physical memory.

**RetainedMemoryRange** (`retained_memory_range.h`) keeps a bounded range of
existing memory alive after address translation. KFD uses `from_mapping()`
to retain bytes in a buffer object's file mapping. VFIO uses it to retain
bytes in a peer GPU's VRAM mapping. Copies and subviews share ownership and
access the original bytes. `backing_offset()` measures from the start of the
underlying storage. `subview()` takes an offset from that same origin and
requires the child to fit inside its parent. An owner can also supply byte
operations through `BackingRangeAccess`, as the peer-fabric coherence tests
do for an existing `GpuMemory`.

Each KFD buffer backing and PCI VRAM store owns a `BackingStoreIdentity`.
Construction assigns it a nonzero ID. A mapping or subview copies that
number and its backing offset so cache maintenance can recognize aliases.

**RegisterFile** (`register_file.h`) provides typed register storage with
indexed read/write access. **VectorReg** (`vector_reg.h`) models a
guest vector register with one element per lane.

### Register-file storage

The functional GPU model provisions vector-register storage for every fixed
wavefront slot in each simulated compute unit. Slots are independent of
hardware occupancy: a wave that uses many registers still occupies one
simulator slot, and register pressure does not reduce the number of admitted
waves. For the shipped gfx942 configuration, the vector backing has the
following dimensions:

| Quantity                  | Value                                      |
|---------------------------|--------------------------------------------|
| Simulated compute units   | 320                                        |
| Wavefront slots per CU    | 32                                         |
| Registers per slot        | 512 combined VGPR and AGPR entries         |
| Register width            | 64 lanes × 4 bytes                         |
| Complete vector backing   | 1,280 MiB                                  |

`RegisterFile` divides the physical VGPR index space into fixed 4 KiB chunks.
An untouched chunk is represented by a null entry and reads as zero. Its
first mutable access takes a cleared spare or allocates a new, zeroed chunk.
Retiring a wave makes wholly covered chunks logically absent and clears any
shared boundary chunk. Each lazy register file clears and retains up to
128 KiB of retired chunks, enough to initialize work-item IDs for 32 waves
without allocating new storage. Excess chunks release their allocations.
`materialized_chunk_count()` excludes these retained spares.
The implementation uses only portable C++ allocation and does not require
virtual-memory APIs. Mutable handles and handles into materialized registers
remain stable until their allocation retires, but the complete register file is
deliberately not contiguous. Const access to an unmaterialized register observes
its logical zero value through shared immutable backing without allocating a
chunk. That read-only handle is an ephemeral value observation, not a persistent
storage identity, and need not observe a later write through another handle.

This is a functional storage model, not a model of a physical register file.
In particular, filling all 32 simulator slots with high-pressure waves can
represent an occupancy that hardware could not admit. That distinction is
important when interpreting memory measurements or using register pressure to
approximate hardware throughput.

#### Representative workloads

The fixed-topology and IREE measurements were collected on 2026-08-10 from
rocjitsu revision `49e6ddafeb9fd8cadda1c78b891466fd498ec676`. Fixed topology
reports the median of six processes; IREE reports the median of five processes,
all of which matched the checked-in output exactly. The CTS rows report the
median of three source-identical processes from rocjitsu revision
`4d5779c15beb0d9495b319dce5d906e966275e23` and test-corpus revision
`ce5da512188dd40de0bc7da298ec11b587d8fdd3`; all tests passed. Every build was
Release, pinned to CPU 8, and used an AMD EPYC 9554 host running Linux 6.8.

| Workload                             | Eager runtime | Software runtime | Eager peak RSS | Software peak RSS | Effect                              |
|--------------------------------------|--------------:|-----------------:|---------------:|------------------:|-------------------------------------|
| Fixed topology, no kernel            |        0.87 s |          0.125 s |  1,511,424 KiB |       201,728 KiB | 85.6% faster, 86.7% less RSS        |
| IREE softmax, exact output            |        2.50 s |           0.99 s |  1,630,208 KiB |       326,656 KiB | 60.4% faster, 80.0% less RSS        |
| CTS math                             |       28.37 s |          27.94 s |  2,235,924 KiB |       926,788 KiB | 1.5% faster, 58.5% less RSS         |
| CTS MFMA                             |      151.40 s |         150.78 s |  2,235,392 KiB |       926,720 KiB | 0.4% faster, 58.5% less RSS         |

Unlike fixed topology and the shorter IREE workload, the CTS suites are
dominated by simulated instruction execution and therefore amortize the fixed
initialization work that lazy storage eliminates. Across three runs, the
startup proxy (whole-process wall time minus test-body time) fell from about
1.29 seconds to 0.54 seconds. Test-body time increased by 1.2% for math and was
unchanged to measurement precision for MFMA (+0.1%). The result is a smaller
end-to-end runtime improvement even as peak RSS falls by 58.5%.

#### Worst-case saturation validation

The qualified gfx942 saturation workload was measured on 2026-08-10 from
rocjitsu revision `49e6ddafeb9fd8cadda1c78b891466fd498ec676`. The
representative case places eight waves on each of one XCD's 40 CUs and reports
three-launch medians. The all-slot case deliberately fills all 32 functional
simulator slots on all 320 CUs with 253-VGPR waves—an occupancy that hardware
could not admit—and reports one checksum-validated launch.

| Saturation runtime                          |       Eager | Software lazy | Change      |
|---------------------------------------------|------------:|--------------:|-------------|
| 253-VGPR initialization-only median launch  |  156.201 ms |    157.479 ms | 0.8% slower |
| 253-VGPR eight-update median launch         | 1,332.955 ms |  1,335.671 ms | 0.2% slower |
| All-slot 253-VGPR eight-update timed launch |    48.127 s |      48.780 s | 1.4% slower |

Peak RSS is a process-wide high-water measurement. The representative sweep
therefore has one result covering all 9--253-VGPR pressure points rather than
separate values for its individual launch timings.

| Saturation peak RSS                |          Eager | Software lazy | Change         |
|------------------------------------|---------------:|--------------:|----------------|
| Complete 9--253-VGPR sweep         | 1,609,728 KiB  |  318,280 KiB  | 80.2% less RSS |
| All slots, 253 VGPR, eight updates | 1,622,016 KiB  |  967,064 KiB  | 40.4% less RSS |

The qualified workload, complete methodology, and reproduction commands are
pinned at rocjitsu test corpus revision
[`b3f5fa8a263ee2cd83666a62bc18731b09b1166a`](https://github.com/ROCm/rocjitsu-test-corpus/tree/b3f5fa8a263ee2cd83666a62bc18731b09b1166a/corpus/kernels/benchmarks/vgpr_saturation).

---

## Messages and Events

### Messages

`Message` is the base class for data sent over links. Every message carries
a `MessageHeader` with timestamps, port IDs, sequence number, a `MessageOp`
(READ, WRITE, RESPONSE, or NONE), an `addr` field for memory addresses, and
an `mtype` field for memory type routing. It also has an optional
`uintptr_t` payload for small integer values or pointers to arbitrary
data. This eliminates the need for derived message classes in most
cases — components that need richer payloads can store data in a side
structure and pass a pointer via the payload field.

### Events

Events are the scheduling primitive. There are three types, ordered by
priority (highest priority first):

1. `TIMER_CALLBACK` - scheduled timer/tick callback (used by `Clocked`)
2. `MESSAGE_ARRIVAL` - a message arrived at a port
3. `SIM_EXIT` - lowest-priority exit sentinel scheduled at a positive
   `max_ticks` by single-threaded `run()` or the first `step()`. Queued timers
   and messages at that tick have priority over the exit. The
   [partitioned engine](#multi-threaded-path) enforces the limit at its epoch
   barrier, before processing the epoch at `max_ticks`.

Events with the same timestamp are ordered by type priority, then by
sequence number for deterministic tie-breaking.

### Zero-Allocation Event Model

`Event` is a long-lived, reusable descriptor holding a target component,
event type, and handler callback. Per-firing state (timestamp, message
payload) is stored in `EventQueueEntry`, not in the Event itself. The same
Event object can appear in the event queue multiple times at different
timestamps - no allocation is needed per scheduling.

- **Ports** own a reusable `Event` of type `MESSAGE_ARRIVAL`. Register a
  handler via `Port::set_handler()`.
- **Clocked** owns a reusable `Event` of type `TIMER_CALLBACK` that
  re-enqueues itself on each clock edge.
### Event Queues

Each partition has a thread-local `EventQueue` (a min-heap by timestamp).
Cross-partition events are staged in a `CrossPartitionQueue` - one per
(source, destination) partition pair. The queue is spinlock-protected (push
from the sender partition, drain from the receiver partition) with a
pre-allocated swap buffer for zero-allocation drain. Each worker drains
its own incoming queues at the start of each barrier epoch (Phase 1).

---

## Topology and Partitioning

The `Topology` owns the component tree reachable from the root composite,
all links, clock domains, and partition assignments. Link-endpoint owners
outside the root tree are borrowed. Those external components and their ports
must remain alive through every repartition and engine create, run, and
shutdown operation that retains them. It serves as the single entry point for
building and wiring a model.

### Building a Model

```cpp
SimulationEngine engine({.max_ticks = 10000, .num_threads = 4});

// Create clock domains.
util::StringDiagnostic diagnostic;
auto maybe_core_clk =
    engine.topology().add_clock_domain("core", 1'000'000'000, 0, diagnostic.emitter());
if (maybe_core_clk.failed())
  return; // report diagnostic.message()
auto *core_clk = maybe_core_clk.value();

// Build the component tree.
auto root = std::make_unique<CompositeComponent>("soc");
auto *proc = root->add_child(std::make_unique<CompositeComponent>("proc"));
auto *pipe = proc->add_child(std::make_unique<Pipeline>(*core_clk));
auto *mem = proc->add_child(std::make_unique<MemController>(*core_clk));

// Set root and wire links.
engine.topology().set_root(std::move(root));
engine.topology().add_link(pipe_req_port, mem_req_port, /*latency=*/10);
engine.topology().add_link(mem_resp_port, pipe_resp_port, /*latency=*/5);

if (engine.topology().partition_balanced(4, diagnostic.emitter()).failed())
  return; // report diagnostic.message()
if (engine.create(diagnostic.emitter()).failed())
  return; // report diagnostic.message()
auto exit = engine.run();
```

### Graph Partitioning

For parallel execution, the topology is partitioned into sub-graphs, one per
thread. The built-in partitioner uses a multilevel FM algorithm [6][7]:

1. **Coarsening** - heavy-edge matching contracts the graph level by level
2. **Initial bisection** - greedy assignment + FM refinement on the coarsest
   graph
3. **Uncoarsening** - project back, FM refine at each level
4. **k-way** - recursive bisection to reach the target partition count

The partitioner minimizes edge cut (cross-partition communication) while
balancing partition weights (configurable imbalance tolerance). No external
library dependencies.

---

## Simulation Engine

The `SimulationEngine` owns the simulation `Topology` and drives the full
lifecycle: build, run/step, and shutdown. Components participate by
scheduling events during `startup()`:

- A `Clocked` component schedules clock-edge events (timing simulation).
- A `Functional` component self-schedules a timer callback and re-enqueues
  after each `advance()` (untimed simulation within the event loop).
- If no events are scheduled and no primaries are registered, the simulation
  terminates via quiescence unless it is configured to await the first primary.

### Single-Threaded Path

When `num_threads == 1`, the engine drains events directly from the priority
queue in timestamp order - no LBTS computation, no barriers, no epoch
structure. When the queue empties:

1. Update `current_time_` for external observers
2. Throttle via `PacingController` (PI-controlled sleep if sim is ahead)
3. Run service callbacks
4. Drain async event buffers
5. If new events appeared, continue processing
6. Check the termination conditions in the [primary protocol](#primary-component-protocol)
7. If the protocol calls for waiting, pause the pacing clock and use
   `idle_wait_quiescent()` until an async event or shutdown arrives (with a timed
   wait when pacing is enabled)
8. After wake, resume the pacing clock and drain async events

### Multi-Threaded Path

When `num_threads > 1`, N worker threads (one per partition) run a
barrier-based Parallel Discrete Event Simulation (PDES) loop. Each epoch
has four phases, synchronized by a `std::barrier`:

#### Barrier-Based LBTS Epoch

```
Phase 1: Drain incoming cross-partition events + async events
Phase 2: Process all events with timestamp <= global_lbts
Phase 3: Publish local_next (earliest possible future activity)
Phase 4: Arrive at barrier (completion function computes new global_lbts)
```

The **barrier completion function** runs exactly once after all threads
arrive. It drains buffered async events before advancing simulation time.
The new `global_lbts` is the minimum of the published partition bounds
and the resulting event queue heads. The function then updates
`current_time_` and checks termination conditions.

The barrier provides a consistent global snapshot without per-channel null
messages or vector clocks.

**Quiescence detection**: if `global_lbts = kMaxTick` after a barrier, all
partitions are idle. The [primary protocol](#primary-component-protocol)
determines whether the engine waits or stops.

**Termination after primaries**: when all registered primaries have
signaled `primary_release()`, the barrier completion function checks
`is_fully_quiescent()` (all incoming queues empty, all event queues
drained) before terminating, ensuring in-flight cross-partition messages
are fully delivered.

In a finite run, once the next event reaches or exceeds `max_ticks`, the engine exits with
`ExitCause::MAX_TICKS` at `max_ticks` without processing that epoch. If new
async work arrived during the barrier's drain, it keeps the previous bound
until the next epoch can account for that work. In the
single-threaded loop, a callback at that tick can run before the limit sentinel.
If the partitions become idle before the limit, the primary protocol applies.

### Wall-Clock Pacing

`PacingController` maintains a closed-loop mapping between wall-clock
(real) time and simulation time, configured via `Config::wall_clock_ratio`:

- `0.0` (default) - disabled, simulation runs as fast as possible
- `1.0` - real-time (1 sim ns = 1 wall ns)
- `2.0` - sim runs at 2x real speed

The controller is a **PI (Proportional-Integral) servo** inspired by the
LinuxPTP clock discipline (ptp4l/phc2sys), with a **token bucket** burst
buffer for absorbing event clustering jitter.

#### Three-State Machine

- **INIT**: Collects initial samples to estimate drift. No PI correction.
- **TRACKING**: PI loop active with base gains. Transitions to STABLE after
  sustained low-offset operation.
- **STABLE**: Tighter gains (proportional=0.05, integral=0.0005) for
  reduced jitter in steady state.

Large offsets (> step_threshold, default 1ms) trigger a **phase step**:
the anchor is reset and the integral accumulator is cleared, matching
NTP/PTP step behavior for fast convergence from large initial offsets.

#### Capabilities

1. **PI-controlled throttling** - after processing events, the controller
   computes the offset between sim time and the wall-clock-projected target.
   The PI loop produces a sleep duration that converges to zero steady-state
   error (the I term eliminates systematic bias). The Nyquist-safe time
   constant (1/proportional_gain ≈ 10 epochs, 5x margin over the 1-epoch
   sampling interval)
   ensures stability per NTP best practice.
2. **Token bucket burst absorption** - the sim can run up to `burst_ns`
   (default 4ms) ahead of the target without throttling. This absorbs Linux
   sleep granularity (~1-4ms) and bursty event processing.
3. **Hybrid sleep+spin** - coarse `sleep_for` for the bulk of the wait,
   then a spin-wait for the final 500us for sub-millisecond precision.
4. **Timestamp translation** - `sim_tick_now()` converts wall time to a sim
   tick for `schedule_event_now()`, giving externally injected events
   realistic timestamps. Thread-safe via a seqlock (lock-free for readers).
5. **Idle handling** - `pause()` / `resume()` shift the wall anchor by the
   exact idle duration using chrono integer arithmetic (no floating-point
   rounding). The PI integral is preserved across idle periods to retain
   the frequency estimate. No drift accumulation across idle/wake cycles.
6. **Anti-windup** - the integral term is clamped to zero when the sim is
   behind, preventing runaway accumulation during sustained overload.

### Service Callbacks

The engine supports registering callbacks that run periodically. In
single-threaded mode they run after each queue drain; in multi-threaded
mode they run from partition 0 during GVT computation. Use these for
periodic tasks like watchdog timers, statistics snapshots, or progress
reporting.

### Exit Events

The simulation reports its termination reason through `ExitStatus`, a
first-class value type.

- `ExitReason::COMPLETED` - a successful engine stop; `ExitStatus::cause`
  distinguishes all primaries done, ordinary quiescence, `max_ticks`, and a
  finite-run active-primary stall
- `ExitReason::EXIT_REQUEST` - a component called `request_exit()`
- `ExitReason::INTERRUPTED` - external interrupt (ctrl-C, watchdog)

`SimulationEngine::run()` returns an `ExitStatus`. The exit event is
also stored internally and accessible via `last_exit()` for callers that
use `step()` mode.

`request_exit()` is thread-safe: it sets the exit event, flips the `done_`
flag, and wakes all partition workers.

### Primary Component Protocol

The engine supports a consensus-based end-of-simulation protocol.
Work-producing components register as "primaries" during `startup()`
and signal when they are done:

```cpp
// In startup():
engine()->register_as_primary();

// When done producing work:
engine()->primary_release();

// If new work arrives (re-arm):
engine()->primary_retain();
```

An unlimited simulation ends gracefully when **all** registered primaries
have called `primary_release()`. This is checked via a unified
`check_termination()` helper alongside `max_ticks` and quiescence detection.
Successful exits use `ExitReason::COMPLETED`; `ExitStatus::cause` distinguishes
primary completion, ordinary quiescence, tick exhaustion, and a finite-run
active-primary stall without depending on the diagnostic message.

When all partitions are idle, the engine handles primaries as follows:

- With an active primary, an unlimited run waits for an async event or shutdown.
  A finite run that becomes idle before `max_ticks` returns
  `ExitCause::ACTIVE_PRIMARY_STALL` at the last processed tick.
- With `await_primaries` set and no primary registered yet, both finite and
  unlimited runs wait for an async event or shutdown. A finite run keeps its
  tick budget while waiting.
- With all registered primaries released, the engine returns
  `ExitCause::ALL_PRIMARIES_COMPLETED` once pending work is drained. If no primary
  ever registered and `await_primaries` is clear, it returns
  `ExitCause::QUIESCENCE`.

Reaching the tick limit returns `ExitCause::MAX_TICKS`.

This complements `request_exit()`: primaries are the cooperative
termination path (consensus); `request_exit()` is the unilateral force
stop (emergency brake).

### Async Event Insertion

`schedule_event_async()` allows any thread to inject events into a
partition's queue safely. Events are buffered in a per-partition
`AsyncQueue` (a mutex-protected vector) and drained into the partition's
event queue at the next safe point:

- In `worker_loop` (single-threaded): after the queue empties
- In `worker_loop` (multi-threaded): at Phase 1 of each epoch and in the barrier completion function
- In `step()`: at the start of each call, before processing

In multi-threaded mode, async event timestamps are floored at the last
committed simulation tick or the receiving partition's current tick,
whichever is later. This floor still applies when all partitions are idle.

`schedule_event_now()` is the preferred API for external stimulus. It
translates the current wall time to a simulation tick (via
`PacingController::sim_tick_now()` when enabled, or uses `current_time_`
when disabled), then calls `schedule_event_async()`. This gives externally
injected events realistic timestamps instead of tick 0.

### Interactive Stepping (`step()`)

For GUI, debugger, or test harness use. Single-threaded only. On the first
call, starts all components (initialization happens in `create()`). Each
subsequent call drains async events and advances to the next event time,
processing all events at that timestamp. Ticks without scheduled events
are skipped. Returns true if the simulation can continue. When idle, `step()`
uses the same primary protocol and returns true in the waiting cases so the
caller can poll. It returns false when the engine stops. Inspect
`last_exit().cause` to distinguish the outcomes.

---

### Engine Lifecycle

```cpp
SimulationEngine engine({.max_ticks = 10000, .num_threads = 4});
util::StringDiagnostic diagnostic;
engine.topology().set_root(std::move(my_model));
engine.topology().add_link(src_port, dst_port, latency);
if (engine.topology().partition_balanced(4, diagnostic.emitter()).failed())
  return; // report diagnostic.message()
if (engine.create(diagnostic.emitter()).failed())
  return; // report diagnostic.message()
// (user enqueues work via CP)
auto exit = engine.run();   // starts up components, runs to completion
engine.shutdown();    // called automatically by destructor if needed
```

For multi-threaded engines, callers select a partition policy before
`create()`. `create()` validates the selected partitions and calls
`initialize()` on all components. `run()` calls `startup()` on all components
and enters the event loop. `shutdown()` is called automatically by the
destructor if the engine is still built.

## References

[1] R. M. Fujimoto, *Parallel and Distributed Simulation Systems*,
    Wiley-Interscience, 2000.

[2] K. M. Chandy and J. Misra, "Distributed Simulation: A Case Study in
    Design and Verification of Distributed Programs," *IEEE Transactions on
    Software Engineering*, vol. SE-5, no. 5, pp. 440-452, 1979.

[3] R. E. Bryant, "Simulation of Packet Communication Architecture Computer
    Systems," MIT-LCS-TR-188, Massachusetts Institute of Technology, 1977.

[4] G. Sugiyama and K. Misue, "Visualization of Structural Information:
    Automatic Drawing of Compound Digraphs," *IEEE Transactions on Systems,
    Man, and Cybernetics*, vol. 21, no. 4, pp. 876-892, 1991.

[5] F. Mattern, "Efficient Algorithms for Distributed Snapshots and Global
    Virtual Time Approximation," *Journal of Parallel and Distributed
    Computing*, vol. 18, no. 4, pp. 423-434, 1993.

[6] C. M. Fiduccia and R. M. Mattheyses, "A Linear-Time Heuristic for
    Improving Network Partitions," in *Proceedings of the 19th Design
    Automation Conference*, pp. 175-181, 1982.

[7] G. Karypis and V. Kumar, "A Fast and High Quality Multilevel Scheme for
    Partitioning Irregular Graphs," *SIAM Journal on Scientific Computing*,
    vol. 20, no. 1, pp. 359-392, 1998.

## Peer memory transfers

The rocjitsu `PeerMemoryFabric` component models a routed request and reply.
Each router uses Simdojo's typed ports for `PeerMemoryMessage`. The fabric
chooses the route, and each link determines when the message reaches the
next router.

KFD retains bytes in a buffer object's shared file mapping. VFIO resolves a
peer BAR grant and retains a mapping of the owning GPU's VRAM file. Both put
the resulting `RetainedMemoryRange` and the owner GPU ID on the request.

For example, two GPU virtual addresses can map the same four bytes of an
IPC-exported buffer. Both views carry the same numeric backing ID and file
offset. When a cacheable KFD read samples those bytes, the requester GPU's
`DeviceCacheCoherence` registers a `PendingCacheFill` for the reply. A write
through either alias invalidates pending fills for the same backing line.
The load still returns its sampled bytes. A write to a different line leaves
the fill eligible. The CU can install the bytes once, after it revalidates the
mapping and acquires the requester cache lock. Ordinary DMA and UC VFIO reads
return their bytes directly.

A queued write also retains its original mapping. If the requester unmaps
and reuses the address before the target admits the write, the grant and VM
checks reject the old request.
