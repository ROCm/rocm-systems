<!-- Copyright (c) 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->

# libamdf

libamdf implements the AMDF C API in Rust over [rocddi](../rocddi/README.md).
`amdf_query_api` negotiates **core ABI v20 only**. Earlier core layouts are
incompatible. GPU extension v1–v6 and observation extension v1 are available.
The XDNA extension is absent. The [AMDF headers](../../api-headers/include/amdf/)
define the public contract. They mirror [HRX System](../../api-headers/README.md#source-authority)
with only the copyright and license notice replaced.
The Rust modules are private implementation details.

## Runtime model

The private `AmdfSession` owner implements each public `amdf_instance_t`. It
extends a rocddi session through composition with the AMDF allocator policy,
public child borrows, scopes, IDs, and service attachments. Native admission,
resource dependencies, process identity, and retirement stay in rocddi.
Creating an instance, enumerating endpoints, and opening an endpoint do not
activate a GPU. Device creation activates an endpoint for execution. CPU
memory services work without a GPU. Endpoints cache PCI identity and host
NUMA locality when available. Locality is an OS hint and does not set CPU
affinity. The host profiling clock is a stateless observation service.
Each host mapping retains the cache-maintenance recipe for its read and write
properties until unmap.

The instance's `native_lifetime` selects a process-owned or instance-owned
driver context. On Linux KFD, PROCESS can reuse the primary connection;
INSTANCE GPU activation requires a secondary context supported by KFD UAPI
1.19 or newer.
Each instance owns its own rocddi session and teardown state. A busy or failed
destruction attempt on one instance does not close another instance. Native
teardown failures retain the affected public instance for a destruction retry;
there is no process-wide AMDF init or shutdown reference count. Both frontends
and native session retirement use rocddi's `RetainOnDrop` ownership guard when
cleanup cannot prove release. Public handle consumption and retry rules stay
with the AMDF adapter. See the
[frontend session model](../../docs/architecture.md#frontend-sessions).

On Linux, passive instance creation records the creating process and retains
one fork witness for the lifetime of the library image. This is shared process
bookkeeping. Creation still performs no process-wide device initialization.
An inherited AMDF instance and its children remain owned by their creating
process. On Linux, stateful calls in a fork child return
`AMDF_STATUS_CODE_FAILED_PRECONDITION` before entering copied frontend locks,
allocator callbacks, or native operations. Immutable cached metadata queries
remain available under their existing no-syscall contracts; any addresses in
those records cannot be used for GPU work in the child. `amdf_query_api` stays
inert. New passive instances may be created after `fork`, but an image that
created an instance before the fork refuses GPU activation until the child
executes a new image. Applications should `exec` or `_exit` promptly in
the child rather than treating a copied instance as a fresh one.
If an allocator or other application callback calls `fork`, its child must
`exec` or `_exit` before returning into the inherited provider call.

The CMake build stages `libamdf.a` and a `libamdf.so` alias of the shared image
that also exports HSA. Each ABI owns a separate rocddi session and public
handles; process-lifetime KFD contexts share rocddi's process-local backend
state. The shared image also coordinates the native signal-event page across
AMDF and HSA. AMDF samples event support at device creation. Event creation
still requires a usable mapping of the shared page on the selected device.
A separately linked static archive has its own copy of that state.

## Current support

- Host allocations and registration of caller-owned memory, with or without
  a GPU. GPU SYSTEM and LOCAL profiles are available when the selected device
  supports them. SYSTEM can target multiple devices at one shared GPU address.
  LOCAL peer access requires a supported route. Memory queries describe host
  mapping properties, device access flags and 32- and 64-bit atomic operations.
  Scopes can report capacity and sample available bytes. On Linux, CPU-only
  allocations can request placement on a NUMA node.
- Host address reservations with explicit backing replacement and detach.
  Device reservations and queue-ordered updates are unsupported.
- DMA-BUF export from supported GPU SYSTEM profiles and conditional same-device
  SYSTEM import. The selected profile must advertise each operation. Foreign
  API, distinct-GPU, and LOCAL imports are not supported.
- PM4, AQL, and SDMA user queues where the discovered family advertises them.
  Qualified devices support host-visible local rings. AQL options include
  caller-serviced scratch, execution resource selection, cooperative
  dispatch and dispatch timestamps where advertised.
  Selected GFX12 targets also support PM4 and SDMA kernel queues with one
  pending submission each. Callers build packets and manage publication and
  completion. The provider does not pool queues.

Query endpoint capabilities, memory profiles, queue families and device
placements before using a service. Live reset and unplug recovery are
unsupported. See the [API support map](docs/api-support.md)
for limits on each table entry.

## Ownership

Endpoints and host reservations borrow their instance. Devices borrow their
endpoint. Queues and events borrow their device. Memory borrows its scope and
requested devices. Mappings borrow the memory, reservation or queue they
expose. Destroy children before parents. Device destruction does not track
dependent memory, so callers must release that memory first.

Destruction does not wait for device work. Keep memory and submitted command
storage alive until the work has retired. Queue consumption alone does not
prove completion. Successful GPU v6 inactivation stops a user queue while
preserving live mappings. Kernel queue inactivation requires confirmed
retirement of every accepted submission. The [headers](../../api-headers/include/amdf/)
specify which errors preserve a handle and which operations consume it.

**Direct PM4 writeback limitation.** Format v1 reconstructs consumption from
the published write index and a ring-relative native read index. The result
is exact when publication is less than one ring ahead of native read-index
writeback. A producer can observe a completed `RELEASE_MEM` before writeback
catches up. If it reuses that prefix and laps the last writeback, the same
two indices can denote a drained ring or outstanding work. This provider
therefore imposes a stricter publication rule than the mirrored format
description. Start with a confirmed read frontier of zero. Before publishing
each batch, including wrap padding, keep its end strictly less than one ring
ahead of the last confirmed native writeback. Advance that frontier from
the native index within the current window. A completion marker alone cannot
advance it. The provider cannot detect a missed lap when sampling status,
waiting for consumption or destroying the queue. The [PM4 example](examples/pm4-local-round-trip.c)
waits for writeback after every publication. Kernel queues use a separate
retirement protocol.

**Direct local AQL ordering.** The x86-64 host mapping advertises
`HOST_DIRECT`. Format v1 orders body stores with `SFENCE`, publishes the
header/setup dword, then executes `SFENCE` before the doorbell. This relies
on device-visible ordering within the ring and offers no posting read after
the header. Qualify this sequence on the target interconnect and device
before enabling local rings in a deployment. Use host-local rings if that
ordering has not been established.

Check native status before the first publication and through retirement.
A [GFX1201 queue-control VM fault](../rocddi/README.md#gfx1201-kfd-queue-tests)
was observed before publication under repeated process creation. A separate
AMDF run on the same host reported an active, empty host-local AQL queue,
then `DEVICE_LOST` with one barrier outstanding and no reset epoch change.
A fresh process completed the same workload. The cause is unresolved.
An initial status check cannot guarantee later progress. A terminal fault
does not establish completion or permit reuse of live storage.

## Build and verification

See the [workspace build instructions](../../README.md) for CMake targets,
shared-library aliases, and Cargo commands. The implementation currently
builds for Linux x86-64 and AArch64 with a KFD/DRM GPU backend. GPU execution
was previously observed on one x86-64 GFX1201 host. CTest runs Rust tests and
native C ABI checks without a GPU. See [validation](tests/README.md) for
the HRX mirror check, opt-in GPU probes and execution examples.
