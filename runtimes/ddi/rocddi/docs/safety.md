<!-- Copyright (c) 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->

# rocddi safety boundaries

This document describes the ownership proof expected from the current Linux
KFD driver and its AMDF and HSA adapters. The public C ABIs, their caller
preconditions, and hardware behavior still require independent qualification.

## Native reachability

A resource may be released only after the last native user of its address or
handle is known to have stopped. The intended owner transitions are:

| State | Reachability and owner rule |
| --- | --- |
| Prepared | Allocate owner metadata and external backing before a native call can publish their addresses. No public handle exists. |
| Active | The core owns native ring, control, VM, and connection state. Direct queues also retain the adapter-supplied signal and scratch backing through their core queue owner. The adapter owns public handles and producer policy. |
| Stopping | Stop producers and callback workers, then inactivate or destroy native state. Keep all backing while any step can fail or report unfinished work. |
| Released | Drop backing only after native cleanup proves that no device or worker can reach it. |
| Quarantined | An ambiguous CREATE, failed rollback, uncertain DESTROY, or unwind retains the complete dependency graph. Where recovery cannot prove release, the process intentionally retains that graph. |

The core's queue creation transaction accepts external dependencies before it
calls KFD. HSA passes inactive and error signal storage plus scratch; AMDF
passes a scratch-memory borrow. A proved rejection releases them. An ambiguous
CREATE, failed rollback, or unwind retains them with the native dependencies.
After successful creation, the core queue owner keeps those dependencies
through native destruction. An unpublished queue with failed cleanup is retained
with its external owners. HSA stages public queue capacity and doorbell
storage, event state, and CU-mask copy before CREATE. Until publication, a
successful native queue remains paired with its signal and scratch owners even
if frontend setup unwinds.

Every KFD user queue maps a private page that the queue cannot address
through its transport. Removing the native queue and unmapping this page
forces a VM flush before the core releases reachable storage or calls a
retirement callback. Explicit execution retirement can stop an occupied
queue and keeps its transport available for teardown. Failed retirement
blocks further removal attempts and retains the backing. Diagnostic
inactivation disconnects the queue for state capture and leaves native
removal to teardown.

Reconfiguring AQL timestamps requires joined execution and exclusive access
to the descriptor. After first publication, KFD disconnects and reconnects
the same ring to reload the new setting. A failed update prevents further
configuration and leaves ownership intact for removal. Queue status samples
the transport, cached device loss, and queue-owned error words without
taking the event registry lock. An adapter supplying its own firmware
signals remains responsible for observing them.

HSA scratch fault recovery has a separate transaction. It retains the old
scratch and stages each candidate allocation in the core queue's dependency
bundle before rewriting its control block. A successful stopped-queue update
makes the candidate current before releasing the inactive signal. Failed or
unwound updates leave the candidate in the bundle because the command
processor may have observed its address. Candidates remain owned through
native queue teardown.

HSA batch queue creation reads descriptor input fields without referencing the
output-only queue field, which may be uninitialized. It copies a caller CU mask
before writing that output; CU-mask updates likewise copy the caller mask
before changing native queue control or the stored mask.

Host `MAP_FIXED` mappings reserve an interval under the address reservation's
lock before entering the driver. That lock also covers native map and unmap.
An overlapping request is rejected without replacing a live mapping; failed
unmap keeps the interval occupied. Both the address reservation and physical
backing remain owned while a mapping can refer to them.
Device mappings likewise reserve an interval before native submission and
release it only after unmap succeeds. Occupancy is scoped to the driver's
native device VM so distinct address spaces may map the same reservation
address. An ambiguous map marks the native reservation unusable before the
tentative interval is removed. A failed host map must restore the reservation
before the core releases its tentative interval. The same driver-generic
owners enforce these rules for the current KFD driver and a fake driver.

The process KFD connection records host-visible BO mappings for registration
reuse. An alias retains a counted source record and the requested VMs; source
release and access-set changes return BUSY while aliases remain. The source
removes its record before native cleanup, so a later registration cannot race
with unmapping. If a source owner is dropped while aliases survive, its native
handle, reservation, and VM dependencies remain for process teardown. An
AMDF source publishes its opaque backing identity before exposing its host
pointer; aliases carry the source offset and full native extent independently
of the requested page cover. An inherited post-fork owner never takes the
parent's host-alias registry lock during drop.

Async HSA signal registrations retain their signal storage. Callback-triggered
shutdown requests worker exit and defers cleanup until another thread can join
the workers. The async dispatcher stops before invoking another queued callback
after a callback requests shutdown. Queue event workers keep their join handle
when they cannot join themselves. Public signal and queue index fast paths
require the caller to keep each handle live for the entire operation.
Their temporary Rust references cannot escape the access helpers. A
single-signal wait holds its borrow until that call returns, as required by
the public handle contract. Multi-signal waits keep validated raw slot
pointers while the runtime registration retains the corresponding storage.
Runtime-owned async registrations retain their own references. Soft queues
retain the caller-supplied doorbell signal while its handle remains in the
queue header.
Memory-fault notification stops calling handlers when one requests shutdown;
the worker then exits without treating the interrupted notification as an
unhandled fault. Shutdown events still notify every registered handler.
The core signal-event service prepares and owns each KFD page passed to event
creation. It marks the page offered after native preflight, just before ioctl
dispatch. KFD may install an offered page before CREATE_EVENT returns an error,
so the page remains live through KFD process teardown after a failed first
event.
Explicit transfer detaches its allocation metadata; failed transfer or unwind
retains the complete owner. The service retries without the page handle only
after the first call offered the page. A pre-dispatch failure leaves a new page
reusable or releasable. If the offering service retires without a confirmed
event, the process page rejects creation by either frontend; another session
cannot assume KFD installed it. Confirmation by a peer frontend before that
retirement resolves the uncertainty for both. HSA also quarantines its runtime
registry after an unresolved offer.
SVM prefetch workers retain every dependency and their completion signal,
including repeated handles, until the worker exits. A failed submission rolls
back the references; final shutdown joins the workers before releasing signal
storage.

AMD multi-signal waits validate handles under the runtime lock and retain each
live signal slot, including duplicate handles, until the wait returns. Invalid
handles are never dereferenced, and destruction marks retained waits for exit.
The wait entry points copy all caller input arrays before writing an optional
satisfying-value result. The C ABI permits the output to overlap an input, so
the wait must use owned comparison values after it starts producing results.
An IPC reattach creates a new retirement marker, so an earlier wait still sees
the destruction even if the same numeric handle becomes public again.
Shutdown requests cancellation and waits for active multi-signal waits to
release their references before freeing signal storage. The same in-flight
tracker covers HSA SPM and clock queries after they release the registry lock.
Shutdown waits for those native calls before releasing the device VM.

HSA logging accepts a null stream and writes through Rust's stderr
implementation after releasing the runtime registry lock. A non-null C
`FILE*` stream returns not-supported, so no C stdio import or retained
caller-owned stream is involved. An in-flight token keeps shutdown from
releasing the runtime while a prepared log write completes. Shutdown disables
subsequent prepared log records before worker and queue cleanup.

## Explicit owner retention

`memory::storage::RetainOnDrop<T>` suppresses its owner's destructor on normal
scope exit and unwind. Resources released by that destructor remain retained;
`into_inner` explicitly returns the owner for normal destruction after cleanup
proves release is safe. The guard supplies no release proof itself and does
not pin inline storage or extend borrowed lifetimes. Externally reachable
backing must already have suitable storage and ownership independent of the
wrapper's address. `SessionRetirement` and the AMDF/HSA adapters use this
mechanism with their distinct public handle-consumption and retry rules.

## Raw address contracts

Safe Rust must not be able to authorize retained device access to temporary
caller memory. The core marks host registration, raw queue creation and scratch
replacement, SPM destination replacement, trap-handler installation, and
kernel command submission as `unsafe`. The matching private driver methods
also require explicit unsafe calls. Owned allocation requests use a separate
safe driver method whose request type cannot contain a borrowed host address.
Registration enters through an unsafe driver method. The KFD USERPTR variant
requires an unsafe borrowed-pages token, and DRM registration has the same
explicit raw-address contract. Their safety sections specify the backing,
synchronization, and release frontier required of the adapter.
Queue destruction is also `unsafe`: a progress sample cannot exclude a
producer publishing afterward. An adapter must retire producer mappings and
stop publication before native backing can be released.
Implicit drop of a live native queue retains its backing for KFD process
teardown. An adapter must also retain any external signal or scratch backing
if it cannot prove native destruction succeeded.
An address returned as a number is information; passing it to a native engine
is the operation that requires a retained owner or an unsafe contract.

SPM destination replacement is an explicit raw contract: KFD may write after
the call returns and may copy into the previous destination while replacing
it. On failure, the old and new buffers remain caller-owned until a later
successful unset or replacement, or conclusive device teardown. A short-lived
Rust slice cannot represent this obligation.
HSA validates the SPM agent under the runtime registry lock and clones its
activated device before calling KFD. Acquire, release, and destination-update
ioctls run after that lock is released. An in-flight token delays teardown,
while the device clone keeps its VM live through the call. No result is
published into the runtime registry afterward.

## Shared process connection

The session owns a registry of driver instances. A passive endpoint names its
driver instance; activation retains that exact instance with the resulting
device state. Resource owners retain their concrete driver's cleanup state.
The session owns one admission controller shared by its drivers, separately
from the registry to avoid an ownership cycle. One atomic transition
linearizes `Open` to `Retiring` against new operations and notification
leases. An operation retains its admission through native effects and owner
publication; nested calls on the admitting thread remain part of that
transaction. Resource leases cover native notification owners that do not
retain a driver. All process checks precede admission state access.

`begin_retirement` stops new acquisitions and submissions through retained
core handles. It does not revoke published raw producer addresses or prove
GPU completion. Freeing, unmapping, stopping, destroying, and required
completion queries remain available while retiring. Frontends still stop
their external producers and callback workers before releasing native backing.
`try_close` checks admitted work, notification leases, session clones, and
driver owners. An open session stays open on `Busy`; native cleanup starts
only after the ownership and admission preflight succeeds. If one driver
shutdown fails, the registry retains unfinished instances for retry and never
replays a successful shutdown. Only discharged session obligations allow
`Closed`. Linux KFD memory and GPU operations accept only activated KFD state.
An adapter that detaches its public runtime before native shutdown can move its
session into `SessionRetirement`. Failed destruction keeps that owner for a
later attempt; dropping an unfinished retirement retains its driver state
until process exit. HSA retries this owner through `hsa_shut_down` while its
public HSA session remains unavailable.

The workspace-root shared image loads both public ABIs from one shared
object. Sessions with `DriverContextLifetime::Process` share the primary KFD
context, one Linux KFD connection, and the exact DRM VM bindings acquired for
each GPU. A process owner allocated with the Rust system allocator retains
these driver handles through process exit. A session joins the process owner before any KFD call
that might enable runtime state. The last joined session disables KFD runtime
enablement as a serialized transaction. Failure leaves a pending disable that
must finish before another session joins. The shared image is marked `NODELETE`, including
after both public ABIs shut down, because a later activation must reuse the
same DRM file object.

The AMDF static archive has an independent process owner if linked into an
application; it does not share native state with the shared image.
An inherited post-fork session is rejected before touching its old locks; the
Linux KFD driver publishes a fresh process owner in the child before accessing
its mutex.

The Linux descriptor interop code validates and duplicates raw C descriptors
before a frontend creates a Rust borrowed descriptor. It also duplicates
borrowed descriptors before driver import. Positioned reads leave the caller's
shared file offset unchanged, and closing a duplicate cannot close the
original descriptor.

## Foreign call boundary

Most Linux descriptor and mapping calls and flags come from the `libc` crate.
`src/os/linux/memory.rs` declares `getpagesize` and `madvise`, and
`src/os/linux/memory/reservation.rs` defines `MAP_FIXED_NOREPLACE`; the crate
does not expose these for the supported GNU targets. KFD ioctl dispatch lives in
`src/driver/linux_kfd/connection/ioctl.rs`, and DRM calls live in
`src/driver/linux_kfd/drm.rs`. The KFD connection and runtime transaction remain
in `connection.rs`; sysfs directory traversal uses `sysfs/directory.rs`.
The AMDF and HSA frontends export C ABI entry points and invoke documented
caller-provided callbacks. These ABI calls do not import a native library.
HSA has no `libdrm_amdgpu` link and obtains
DRM facts from the Linux driver's raw ioctl implementation.
The Rust standard library still gives the shared image `libc` and
`libgcc_s` dependencies. This source organization describes where rocddi
authors call foreign functions; it does not establish GPU memory safety.

## Verification scope

The workspace tests exercise native failure injection, owner retention,
callback shutdown, overlapping host mappings, descriptor ownership, and
bounded progress sampling. A fake CPU driver test checks discovery,
activation, host and device allocation ownership, and failed cleanup retry.
Queue fault injection verifies the core transaction with an external owner.
Scripted DRM ioctls exercise ambiguous map, failed map wait, ambiguous unmap,
failed unmap wait, and failed GEM close. These tests assert that the native
reservation, backing, and GEM remain retained until cleanup is proved, and
that retries do not replay a submitted unmap. A scripted command submission
with an unexpected DRM sequence or failed sequence copyout keeps the caller's
command storage live until its attached timeline point signals. A wait error
alone cannot prove retirement. A signaled timeline following a fence failure
can authorize reuse, with the failure published before the new retirement
frontier. The native failure remains visible to later waits and status queries.
The Rust unit tests do not cover every native failure or allocation failure
path. Focused Miri unit tests exercise the custom host owners and buffer,
including panicking destructors and partial iteration, under tree borrows and
alignment checks. They cannot inspect GPU behavior. Linux AArch64 CI
cross-checks source compilation and executes the CPU-only suite on native
hardware. Those tests cannot establish command processor packet ordering,
cache coherence, or recovery on a device. Those require the hardware and
workload qualification described by each frontend's support documentation.
