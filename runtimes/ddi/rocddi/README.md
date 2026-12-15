<!-- Copyright (c) 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->

# rocddi

rocddi is the private Rust device layer used by
[libamdf](../libamdf/README.md) and [libhsa](../libhsa/README.md). It owns
hardware discovery, driver contexts, device activation, and native memory and
queue resources. The frontends own their C APIs, public handles, and runtime
policy. rocddi is an `rlib`; it exports no C API and promises no stable Rust
interface.

## Runtime model

A `Session` is a frontend's scope for discovery, activation, and driver
shutdown. Creating one constructs an instance of each compiled backend
without activating a device or acquiring a GPU context. Session clones share
those driver instances. Discovery returns passive `Endpoint` snapshots.
`Session::populate_endpoint` adds optional facts to the same endpoint record,
then `Session::activate` returns a `Device` that owns its driver state. Both
operations revalidate discovered facts. GPU
operations require the checked `Device::gpu` view. Each discovery reads
current backend topology; endpoint records can become stale. Separate sessions
have independent driver identities. Sessions using
`DriverContextLifetime::Process` reuse the native primary KFD context.

`driver::linux_kfd::KfdConfiguration` owns the XNACK request and debugger
registration options. Frontends assemble one complete value and pass it to
`Session::configure`, which accepts a `DriverConfiguration` value, selects the
installed driver by configuration type, and checks exclusive registry and
driver ownership. The private `ConfigurableDriver` trait uses an associated
configuration type to replace the driver's complete pending configuration
before GPU activation. Each backend owns its options and validation, so
KFD-specific data and native behavior remain in `linux_kfd`.
Debugger registration descriptors preserve the frontend's unsafe obligation
to keep the native record valid for the process lifetime.

Activation applies required or preferred settings under the native context
lock. `GpuDevice::xnack_enabled()` queries the effective mode through private
provider dispatch; GPUs sharing a native KFD context share this mode. An absent
option makes no native request, so it does not clear settings in an already
active shared context.

`DriverContextLifetime::Process` permits a process-owned driver context to
survive session shutdown; `DriverContextLifetime::Session` requires the context
and its bindings to be released with the session.

`Session::state` observes one shared `Open`, `Retiring`, or `Closed` lifecycle.
`begin_retirement` closes admission across every session clone and derived
device or resource handle. Already admitted transactions can finish, including
nested core calls and publication of their resource owners. Cleanup and
completion operations remain available. Native calls run outside lifecycle
locks; published raw queue producer pointers still require the frontend to
stop producers before destruction.

`try_close` returns `RetirementOutcome::Busy` while clones, driver-backed
resources, notification leases, or admitted operations remain. A busy open
session stays open. Once retiring, it admits no new transactions; native
cleanup failures return `Failed` and preserve the unfinished driver owners
for retry. `Closed` means this session's obligations are discharged, even if
another session or the backend's process owner retains the native context.
`SessionRetirement::try_close` preserves this same state after a frontend has
removed its public handle. `destroy` and `try_destroy` retain the older
`Result` interface. See the [safety guide](docs/safety.md) for ownership rules.

The private `HsaSession` and `AmdfSession` frontend owners each compose their
own native `Session`. They share its implementation and related native
services while retaining independent public ownership and lifecycle policy.
`memory::storage::RetainOnDrop` supplies explicit retention for both frontends
and `SessionRetirement`; it releases no owner until the caller authorizes it.

HSA begins core retirement after its tool preparation, callbacks, and unload
have finished. It then releases frontend resources and GPU owners before
attempting core closure. Its HSA initialization reference count and session generation identity
remain frontend policy; native retirement outcomes determine whether another
generation may start. Configuration and native activation constraints remain
per driver, so activating one backend does not freeze another backend's
configuration.

The current backend is Linux KFD/DRM on x86-64 and AArch64. It discovers GPU
endpoints; rocddi has no CPU or NPU device backend yet. Host-only memory works
without an activated GPU. Availability of GPU operations depends on the
discovered device and driver capabilities.

On Linux, sessions and native owners retain their creating-process identity.
An owner inherited by `fork` rejects new work before entering its copied
mutexes, issuing ioctls, or releasing its parent's mappings. The first session
or KFD connection attempt pins the runtime image to its process. A fork child
cannot open a GPU connection through that image, even if the parent created
only a passive session or the connection attempt failed. The child must `exec`
before GPU use. A new passive session may still be constructed in the child.
Linux uses private wipe-on-fork pages for process witnesses and falls back to
PID plus PID-namespace identity for native owners when that advice is
unavailable.
These checks do not make an arbitrary library call from a multithreaded fork
child a substitute for `exec`.

`topology::host::graph_snapshot` returns a `HostTopologyGraphSnapshot` with
CPU identity, online CPUs, NUMA domains, memory capacity, and cache records as
passive OS facts. `Session::topology_graph_snapshot` combines these observations
with driver contributions in a `TopologyGraphSnapshot`. The OS reads are
best-effort and are not one atomic topology generation. A host domain is not
an endpoint or activated `Device`; frontends decide how to expose it.
`host::clock` reads the live profiling timebase. `host::cache` qualifies a
recipe for one mapping policy, and the mapping owner keeps the entire line
cover live through maintenance. Cache geometry from topology does not qualify
that operation. `memory::host` owns host allocations and reservations.

## Code layout

- `session.rs` coordinates driver instances and their context lifetime;
  `topology/` holds passive endpoint and host topology, while `host/` groups
  the live profiling clock and cache recipes.
- `driver.rs` defines configuration routing and private backend contracts;
  `driver/linux_kfd/` implements the current GPU backend and owns its native
  configuration types.
- `device/` owns activated devices, events, GPU queues, copies, and profiling.
- The Linux GPU event service owns KFD's first signal-page transaction across
  AMDF and HSA. Direct native queue owners retain frontend-supplied signal and
  scratch backing through proven native retirement.
- `memory/storage/` owns runtime records; `memory/host.rs` provides host-only
  backing; `memory/device/` owns device-qualified allocations, registrations,
  and virtual mappings; `memory/interop/` holds platform sharing interfaces.
- `os/` provides host services used by the core and the Linux backend.

## Private queues and copy storage

An activated GPU reuses one private AQL queue for executable cache publication.
Publication waits for both completion and packet consumption before rearming
the signal. The queue and command page can stay allocated until device teardown.
This moves some queue destruction time to shutdown.

On Linux x86-64 with GFX1201 and qualified SDMA 7.0.1, default copies
prefer system-memory KFD rings. Each activated GPU can retain eight idle
default copy contexts. Four slots can acquire direct rings. Further concurrent
copies use independent DRM submissions so they can make progress without
creating and destroying a KFD queue for each transfer. Explicit engines keep
their separate DRM contexts. A direct slot can use DRM if ring creation
reports definite unavailability before publication.

A submitted copy is never replayed. The direct GFX12.0 path
polls for up to 1 ms, then sleeps between checks. If that submission has not
retired after five seconds, the caller receives a failure with potentially
live operands. DRM submissions keep their existing native wait policy. See the
hardware caveat below.

GFX12.0 groups up to 16 contiguous linear packets per row and submission.
The first and last GPU timestamps occupy separate storage from the command
bytes on the retained page. A copy context can keep one completed system
download buffer of at most 1 MiB. Reuse requires proven retirement.

## Build and verification

See the [workspace instructions](../../README.md) for CMake and Cargo commands.
The Rust unit and integration tests cover host contracts. The ignored GPU CTS
cases require a qualified host and do not run in the default suite. The runtime
is early-access and is not part of the repository's default build or installation.

### GFX1201 KFD queue tests

The SDMA copy and AQL barrier cases require both a GPU completion signal and
queue consumption. For a local ring, the producer completes posted PCIe writes
before making commands visible to the engine. Where supported, the tests check
for a cached GPU VM fault before publishing commands and report fault and
execution status on timeout. A fault alone establishes neither a device reset
nor queue retirement. The tests retain the queue and its dependencies when
retirement is uncertain.

On one GFX1201 host running Linux 6.17, repeated runs alternating SDMA and
AQL in fresh processes sometimes stalled, including with a system-memory SDMA
ring. In one diagnostic run with a local AQL ring and global work synchronization,
`AMDGPU_INFO_GPUVM_FAULT` reported status `0x800830` on GFX hub 0 before
the producer reserved a slot or rang the doorbell. The reported address
matched the base of the system-memory queue control page. The ring started
one 4 KiB page above it and the end-of-pipe buffer one page below it.
A later run in one process with a readback after local ring initialization
passed 20 rounds of all six cases. The cause of the fault and any connection
to the other stalls remain unresolved.
