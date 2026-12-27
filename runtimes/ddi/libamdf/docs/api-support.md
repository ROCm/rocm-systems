<!-- Copyright (c) 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->

# AMDF API support and implementation map

The [AMDF headers](../../../api-headers/include/amdf/) define the public
contract. They mirror [HRX System](../../../api-headers/README.md#source-authority)
at `5fbb30ba847ffadf872e3f2fe527ad4f36f69180` with only the copyright and
license notice replaced. This map describes the Rust provider in this tree.

## Negotiation and table composition

`amdf_query_api` accepts inclusive version ranges containing **core ABI v20**.
Earlier core layouts are incompatible. Rebuild consumers against v20 or use
a provider for their original ABI. The core table has 52 function slots.
`query_extension` independently selects the highest supported version in
range. GPU v1–v6 and observation v1 are available. XDNA is absent.

A valid range that excludes every supported version returns
`AMDF_STATUS_CODE_VERSION_MISMATCH`. Unknown or absent extensions return
`AMDF_STATUS_CODE_UNSUPPORTED`. Failure leaves the output pointer unchanged.
Negotiation performs no allocation, discovery, activation or native call.
The immutable [tables](../src/lib.rs) remain valid until library unloading.
Use each table's `structure_size` and version to determine which slots are
present, then query device capabilities before relying on an operation.

## Core slots

| Slots | Current behavior and limits | Implementation |
|---|---|---|
| `query_extension` | GPU and observation tables are available without a device. | [lib.rs](../src/lib.rs) |
| `instance_create`, `instance_destroy` | Both PROCESS and INSTANCE lifetimes support CPU services. Inherited instances reject stateful calls before entering copied locks or native operations. Native teardown failure preserves the instance for a destruction retry. | [session.rs](../src/session.rs) |
| `endpoint_enumerate`, `endpoint_open`, `endpoint_query_info`, `endpoint_close`, `endpoint_query_queue_family_info` | Passive KFD discovery. Cached endpoint info includes DRM identity and accepts a host NUMA locality or PCI address output. Family records describe publication modes, packet features, queue roles and producer capabilities. | [session.rs](../src/session.rs) |
| `device_query_queue_family_placement_info` | User queues default to HOST_LOCAL. Qualified Linux x86-64 devices with fully host-visible local memory and a native aperture flush can offer DEVICE_LOCAL. The placement reports whether publication reads the device or enters the kernel. | [queue.rs](../src/queue.rs) |
| `device_destroy` | Live queues or events cause BUSY. The caller must release dependent memory first. | [session.rs](../src/session.rs) |
| `instance_enumerate_memory_scopes`, `device_enumerate_memory_scopes`, `memory_scope_query_info`, `memory_scope_sample_observation` | The instance owns SYSTEM storage scopes. Endpoints own LOCAL scopes exposed by live devices. Scope info reports cached capacity. If AVAILABLE_BYTES is set, sampling queries current availability without reserving storage. | [memory.rs](../src/memory.rs) |
| `memory_scope_query_device_profile` | CPU and GPU SYSTEM CREATE/REGISTER, conditional SYSTEM IMPORT/EXPORT and LOCAL CREATE. Multi-device requests must agree on access requirements and have overlapping address ranges. A LOCAL request includes the owner and needs a directional XGMI or kernel-validated PCIe route for each peer. | [memory.rs](../src/memory.rs) |
| `memory_create`, `memory_query_info`, `memory_query_access_info`, `memory_query_address`, `memory_destroy` | Construction establishes every requested access before publication. Multi-device allocations share a GPU address. GPU registration maps the page cover and preserves the logical host range. An eligible provider-owned SYSTEM view borrows its existing backing and VM access. See the memory and ownership rules below. | [memory.rs](../src/memory.rs) |
| `memory_map`, `host_mapping_query_info`, `host_mapping_cache_control`, `host_mapping_destroy` | Host views report read and write properties, mapping features and cache transitions. Registration requires cached reads and write-back stores. | [memory.rs](../src/memory.rs) |
| `memory_query_pair_info`, `memory_scope_query_pair_info` | Actual and prospective host, queue and program sites. Producer WRITE and consumer READ are required. Results describe release, acquire and atomic reach. Queue transitions require a known recipe for coherent SYSTEM or single-owner host-visible LOCAL memory. | [cache.rs](../src/memory/cache.rs), [atomics.rs](../src/memory/atomics.rs) |
| `memory_import`, `memory_export`, `external_memory_release` | Conditional same-device SYSTEM/GTT DMA-BUF import with a page-aligned source offset, coherent/uncached GPU access and write-back host mapping. Import takes its own descriptor and consumes the external value only on success. Supported SYSTEM profiles allow export and re-export. External release clears the value before invoking its callback. Foreign API, distinct-GPU and LOCAL imports are unsupported. | [memory.rs](../src/memory.rs) |
| `instance_query_host_memory_reservation_capabilities`, `memory_reservation_create`, `memory_reservation_map`, `memory_reservation_query_access_info`, `memory_reservation_update`, `memory_reservation_detach`, `memory_reservation_destroy` | One host projection with READ and optional WRITE. A stable address and host view can exist before backing is installed. See the reservation rules below. | [reservation.rs](../src/reservation.rs) |
| `device_query_memory_reservation_capabilities`, `kernel_queue_update_memory` | Device address reservations and queue-ordered mapping updates return UNSUPPORTED. | [reservation.rs](../src/reservation.rs) |
| `user_queue_query_info`, `user_queue_map`, `user_queue_mapping_query_info`, `user_queue_mapping_destroy` | PM4, AQL and SDMA host mappings propagate the family format features. AQL and SDMA can opt into device production. Peer mappings require one instance, a common address range and a KFD-accepted doorbell route. | [queue.rs](../src/queue.rs) |
| `user_queue_mapping_flush` | HOST_API completes command stores on local PM4 and SDMA rings before producer-index publication. Other executors and device mappings return UNSUPPORTED. On a local AQL host mapping, the producer executes SFENCE before making the packet header valid. Doorbell ordering still applies. | [queue.rs](../src/queue.rs) |
| `user_queue_query_status`, `user_queue_wait_consumed`, `user_queue_destroy` | Active status and wait sample queue controls and check the render file for VM faults. An unavailable or failed fault query returns the native error. A fault is terminal. Consumption alone does not prove execution completion. Live mappings or unconsumed work prevent destruction, including after device loss. For [direct PM4](../README.md), all three operations require publication to stay less than one ring ahead of native read-index writeback to recognize unconsumed work. | [queue.rs](../src/queue.rs) |
| `kernel_queue_query_info`, `kernel_queue_query_status`, `kernel_queue_refresh_status`, `kernel_queue_wait`, `kernel_queue_destroy` | Each queue reports and admits **one pending submission**. Status reads cached retirement and terminal state. Refresh checks native progress without blocking. Wait honors the caller's timeout. Outstanding work causes BUSY on destruction. | [kernel_queue.rs](../src/kernel_queue.rs) |
| `kernel_queue_request_notification` | No native notification types or CPU-mapped progress word are available. A valid notification request returns UNSUPPORTED. | [kernel_queue.rs](../src/kernel_queue.rs) |

### Memory properties and reservations

Check the profile's availability, roles, supported flags and access
capabilities. For registration, supply the profile's
`registered_host_properties`. Check mapping features separately for host
atomics, buffered file I/O and page-pinned file I/O. An access can require
`AMDF_MEMORY_FLAG_DEVICE_UNCACHED` or `AMDF_MEMORY_FLAG_HOST_ADDRESS_IDENTITY`
where supported. The provider checks host/device address equality before
publishing an attachment that requires it.

On Linux, CPU-only CREATE profiles can advertise HOST_NUMA placement.
Construction binds and populates the pages before publishing the handle.
KFD host mappings report the permissions of the underlying view. Movable
local backing can migrate between write-combined VRAM and cached GTT.
Its host properties make no permanent caching guarantee. Invalidate uses
CLFLUSH. A qualified HOST_API release flushes CPU lines and completes the
aperture write on the owning device. Without that qualification a host
release is unavailable.

Chain `amdf_memory_program_atomics_t` to a profile access capability or
concrete access record for the shader's 32- and 64-bit operation masks.
Chain `amdf_memory_pair_atomics_t` to a pair query for each site's operations
at the shared scopes. Host coherence alone does not guarantee system-scope
read-modify-write operations.

Host reservations require remappable `AMDF_MEMORY_FLAG_HOST_MAPPING_SOURCE`
backing. Never access a hole. Complete affected work before changing mappings.
The caller tracks installed sources and describes both previous and desired
backing in each update. All ranges are validated before native mutation.
The final mapping unit may be shorter if it ends at the reservation boundary.
Full detach removes backing while preserving addresses and views. After a
native mutation failure, retain both sources until checked removal succeeds.
Detach remains available but does not restore a failed reservation to use.

## GPU extension slots

Each version includes the preceding versions' slots. GPU v6 has 19 slots.

| First version | Slots | Current behavior and limits | Implementation |
|---|---|---|---|
| v1 | `endpoint_query_info`, `device_create`, `device_query_info` | Cached target geometry, GPU unique ID and execution resource geometry when available. PROCESS selects the primary KFD context. INSTANCE requires a secondary context on UAPI 1.19 or newer. Device info reports the current reset epoch. | [session.rs](../src/session.rs) |
| v1 | `user_queue_create` | Fresh PM4, AQL or SDMA queue and doorbell. AQL supports fixed or caller-serviced scratch, optional dispatch timestamps, and resource selection or cooperative dispatch where advertised. | [queue.rs](../src/queue.rs), [selection.rs](../src/queue/selection.rs) |
| v1 | `kernel_queue_create`, `kernel_queue_submit` | Eligible GFX12 families support PM4 and SDMA through a private DRM context and completion timeline. Submit one executable, dword-aligned range from the queue's device and reset epoch. SDMA requires a 32-byte-aligned address. At capacity, submit checks progress once before returning BUSY. | [kernel_queue.rs](../src/kernel_queue.rs) |
| v2 | `device_query_queue_clock_info`, `device_query_clock_sample` | Queue-family timestamp rate and a native GPU counter sample bracketed by host clock reads. | [gpu_clock.rs](../src/gpu_clock.rs) |
| v3 | `event_create`, `event_query_info`, `event_signal`, `event_wait`, `event_destroy` | KFD signal events require PROCESS lifetime and a usable device mapping of the shared event page. Notifications can coalesce. Recheck completion and retain events through destruction of all queues that can notify them. | [gpu_event.rs](../src/gpu_event.rs) |
| v4 | `user_queue_query_scratch`, `user_queue_resume_scratch`, `user_queue_trim_scratch` | For AQL families advertising SCRATCH_SERVICE, opt in at creation with an optional notification event. Serialize queries and resumes. A nonempty request surrenders the old backing and describes the replacement. Resume supplies it. Trim releases bound scratch on an idle queue. | [scratch.rs](../src/queue/scratch.rs) |
| v5 | `user_queue_set_dispatch_timestamps` | Toggle timestamps on a capable AQL queue after all dispatches complete and while publication is excluded. Each timed dispatch needs its own initialized completion signal. | [queue.rs](../src/queue.rs) |
| v6 | `user_queue_inactivate`, `kernel_queue_inactivate` | Permanent inactivation under exclusive access. User queues can stop with unconsumed work and live mappings. Kernel queues return UNSUPPORTED without mutation until every accepted submission has checked retirement. | [queue.rs](../src/queue.rs), [kernel_queue.rs](../src/kernel_queue.rs) |

Finish all event users, including queue notification tails, before calling
`event_destroy`. Once native removal starts, discard cached producer operands.
A failed removal keeps the event and its device borrow for destruction retry.
The native ID may already have been recycled. Queries, signals, waits and
new scratch-service bindings on that retiring event return
`AMDF_STATUS_CODE_FAILED_PRECONDITION`.

AQL can use one or multiple producers and low, normal or high priority.
A resource subset must use strictly increasing ordinals and cover every
reported group. It cannot be combined with cooperative dispatch. SDMA and
PM4 use one producer at normal priority. PM4 uses a 4 KiB ring. Families
advertising PM4 dispatch scratch require callers to supply aligned backing,
program the registers and retain the backing through completion. SDMA user
GCR and kernel submission GCR are separate features. Linux KFD does not
advertise submission GCR.

Before inactivation, stop all host users and join device producers on other
queues. Success establishes that the queue has stopped accessing memory.
It does not establish successful execution. Existing user mappings still
require destruction. Failed native removal grants no permission to reuse
backing and is never retried by another inactivation call.

After failed user queue inactivation, destruction checks consumption using
the retained queue control words. API-domain BUSY keeps the queue and its
device borrow live while a mapping remains or consumption cannot be confirmed.
This can last until process exit if read-index writeback stops advancing,
including after device loss. Once all mappings are gone
and consumption is confirmed, destruction returns the recorded removal error,
consumes the public handle and retains the native backing. It never submits
the possibly reused native queue ID again. A native busy error carries its
native domain and consumes the handle like other native errors.

The separate [observation v1 extension](../src/observation.rs) provides
`query_host_clock_info` and `query_host_clock` without a GPU.

## Ownership and cost boundaries

The caller retains all borrowed parents and excludes concurrent destruction.
Initial AQL scratch and registered provider-owned views hold a borrow on
their source memory. After scratch resume, the caller alone tracks the
replacement. Keep it live until a nonempty request, successful idle trim
or successful queue destruction. Keep command storage and indirect dependencies
alive until work retires. The instance allocator supplies frontend records and variable-length
metadata. Native backing remains under rocddi and platform ownership.

The optional memory release record reports native cleanup errors separately
from construction status. BUSY before mutation preserves the memory or queue
handle. Once destruction consumes the handle, a cleanup failure retains
unsafe native resources. Unreleased allocation-owned backing incurs a byte
charge. Imported and registered backing incur no allocation charge, but
their source lifetime obligations still apply.

Cached metadata queries avoid native calls, locking and lazy initialization.
Profile planning can allocate temporary storage. Explicit observations,
activation and resource creation can enter the OS. KFD runtime activation
is serialized. An unowned runtime is never disabled on close. Ambiguous
activation requires cleanup before replay. See the
[frontend session model](../../../docs/architecture.md#frontend-sessions)
and the private [rocddi driver](../../rocddi/src/driver.rs).

## Qualification boundaries

See [validation](../tests/README.md) for runnable checks and the
[GPU examples](../examples/README.md#qualification-boundary) for the recorded
GFX1201 host and driver. The implementation builds for Linux x86-64 and
AArch64. Peer-device publication, multi-GPU execution, live reset or unplug
recovery, AArch64 GPU execution and cross-runtime stress require separate
qualification. AMDF and [HSA](../../libhsa/README.md) share one library image
and rocddi process state. The separately linked AMDF static archive has
its own state.
