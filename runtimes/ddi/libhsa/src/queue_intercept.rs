// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Tool-owned AQL interception over a separately retained hardware queue.
//!
//! The public queue exposes coherent host and device visible control and packet
//! storage. A worker observes device doorbells; host doorbell stores also drain
//! synchronously. Rewriters see one published packet at a time and may emit
//! zero or more packets through their writer. Forwarding serializes all output
//! into the underlying queue and retries when its ring is full.

use std::cell::Cell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use rocddi::device::Device;
use rocddi::device::gpu::queue::{AqlControlRegion, QueueRingMemory, complete_host_stores};
use rocddi::memory::device::{Allocation, DeviceAccess, MemoryKind};

use crate::admission::InFlightTracker;
use crate::callback_arg::CallbackArg;
use crate::events::CallbackScope;
use crate::ffi::*;
use crate::lifecycle::{initialized_mut, lock};
use crate::signal::AmdSignal;
use crate::status::map_error;

/// Packet size in bytes.
const PACKET_BYTES: usize = 64;
/// Control size in bytes.
const CONTROL_BYTES: u64 = 4096;
// amd_queue_v2_t: 256-byte queue prefix and 128 per-XCC 16-byte index pairs.
/// Control ABI size in bytes.
const CONTROL_ABI_BYTES: usize = 2304;
/// Byte offset of the intercept queue doorbell signal.
const SIGNAL_OFFSET: usize = 3072;
/// Bits containing the AQL packet type.
const PACKET_TYPE_MASK: u16 = 0xff;
/// AQL packet type indicating an unpublished slot.
const PACKET_TYPE_INVALID: u16 = 1;
/// AQL packet type used for vendor marker packets.
const PACKET_TYPE_VENDOR: u16 = 0;
/// Vendor packet format identifying an intercept marker.
const INTERCEPT_MARKER_FORMAT: u8 = 0xfe;

const _: () = assert!(CONTROL_ABI_BYTES <= SIGNAL_OFFSET);
const _: () = assert!(SIGNAL_OFFSET + std::mem::size_of::<AmdSignal>() <= CONTROL_BYTES as usize);

/// Preserve the requested public ring/control placement. Native queue creation
/// has already checked host visibility and coherent local-control eligibility.
fn proxy_memory(placement: QueueRingMemory) -> MemoryKind {
    match placement {
        QueueRingMemory::System => MemoryKind::System,
        QueueRingMemory::HostVisibleLocal => MemoryKind::DeviceLocal {
            host_visible: true,
            coherent: true,
            extended_coherent: true,
            uncached: false,
            contiguous: false,
        },
    }
}

/// Complete posted `PCIe` stores through the local ring before publishing to
/// another observer. A header can already have been invalidated by firmware.
/// Read it atomically and never write the observed value back.
fn flush_local_word(last: &AtomicU16) {
    rocddi::device::gpu::queue::order_host_readback();
    let _ = last.load(Ordering::Acquire);
}

/// C callback that writes intercepted AQL packets.
pub(crate) type PacketWriter = unsafe extern "C" fn(*const c_void, u64);
/// C callback signature for intercept handler.
pub(crate) type InterceptHandler =
    unsafe extern "C" fn(*const c_void, u64, u64, *mut c_void, PacketWriter);
/// C callback notified of intercept queue creation.
pub(crate) type QueueNotifier = unsafe extern "C" fn(*const HsaQueue, HsaAgent, *mut c_void);

/// Opaque payload following the packet publication header.
#[repr(C)]
#[derive(Clone, Copy)]
struct PacketPayload {
    /// Vendor format discriminator when the packet is a vendor marker.
    format: u8,
    /// Remaining packet bytes, copied without interpreting their format.
    rest: [u8; PACKET_BYTES - std::mem::size_of::<u16>() - 1],
}

/// One aligned AQL packet copied between the proxy and lower queue.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Packet {
    /// Packet type and fence scopes, published after the payload.
    header: u16,
    /// Opaque body, except for the private vendor marker format.
    payload: PacketPayload,
}

/// Vendor packet that invokes a tool callback on the forwarding worker.
#[repr(C)]
struct InterceptMarker {
    /// Vendor packet header published to the proxy ring.
    header: u16,
    /// Marker format discriminator within vendor packets.
    format: u8,
    /// Reserved bytes preserving the 64-byte packet layout.
    reserved: [u8; 5],
    /// Tool callback invoked by the forwarding worker.
    callback: Option<unsafe extern "C" fn(*const InterceptMarker, *mut HsaQueue, u64)>,
    /// Callback arguments stored in the packet.
    user_data: [u64; 6],
}

const _: () = assert!(std::mem::size_of::<InterceptMarker>() == PACKET_BYTES);
const _: () = assert!(std::mem::size_of::<Packet>() == PACKET_BYTES);

impl Packet {
    /// Checks the packet type and format for an intercept marker.
    fn is_marker(&self) -> bool {
        self.header & PACKET_TYPE_MASK == PACKET_TYPE_VENDOR
            && self.payload.format == INTERCEPT_MARKER_FORMAT
    }
}

/// One registered packet rewrite callback and its borrowed argument.
#[derive(Clone, Copy)]
struct Interceptor {
    /// Tool callback that can rewrite one published packet.
    callback: InterceptHandler,
    /// Caller-owned argument kept alive by tool registration.
    data: CallbackArg,
}

/// Stack state exposed to a synchronous tool packet-writer callback.
struct RewriteFrame {
    /// Snapshot of callbacks that may still run for this packet.
    interceptors: *const Interceptor,
    /// Number of entries in that callback snapshot.
    interceptor_count: usize,
    /// Next callback index, or none when output reaches the lower queue.
    next: Option<usize>,
    /// Public queue index of the packet being rewritten.
    packet_index: u64,
    /// Destination for emitted packets after all callbacks run.
    output: *mut VecDeque<Packet>,
    /// Failure flag shared by nested rewrite frames.
    failed: *mut bool,
}

thread_local! {
    /// Active nested rewrite frame for this callback thread.
    static REWRITE_FRAME: Cell<*mut RewriteFrame> = const { Cell::new(ptr::null_mut()) };
}

/// Copies intercepted AQL packets into the caller-provided write callback.
unsafe extern "C" fn packet_writer(packets: *const c_void, count: u64) {
    REWRITE_FRAME.with(|slot| {
        let frame = slot.get();
        if frame.is_null() {
            return;
        }
        // SAFETY: A frame is installed only for a synchronous tool callback
        // on this thread. Its stack storage and output remain live until the
        // callback returns.
        let frame = unsafe { &mut *frame };
        let Some(count) = usize::try_from(count).ok() else {
            // SAFETY: The frame retains this writable failure flag.
            unsafe { *frame.failed = true };
            return;
        };
        if packets.is_null() && count != 0 || count.checked_mul(PACKET_BYTES).is_none() {
            // SAFETY: The frame retains this writable failure flag.
            unsafe { *frame.failed = true };
            return;
        }
        if let Some(index) = frame.next {
            // SAFETY: The callback snapshot has interceptor_count entries and
            // its storage is retained for the whole rewrite chain.
            let interceptor = unsafe { *frame.interceptors.add(index) };
            let mut nested = RewriteFrame {
                interceptors: frame.interceptors,
                interceptor_count: frame.interceptor_count,
                next: index.checked_sub(1),
                packet_index: frame.packet_index,
                output: frame.output,
                failed: frame.failed,
            };
            let previous = slot.replace(&raw mut nested);
            // SAFETY: Tool registration supplies the callback and data. The
            // packet span is borrowed only through this synchronous call.
            CallbackScope::run(|| unsafe {
                (interceptor.callback)(
                    packets,
                    count as u64,
                    frame.packet_index,
                    interceptor.data.as_ptr(),
                    packet_writer,
                );
            });
            slot.set(previous);
        } else {
            // SAFETY: The frame owns the output queue exclusively while the
            // rewrite chain runs. The tool supplies count readable packets.
            let output = unsafe { &mut *frame.output };
            if output.try_reserve(count).is_err() {
                // SAFETY: The frame retains this writable failure flag.
                unsafe { *frame.failed = true };
                return;
            }
            for index in 0..count {
                // SAFETY: The tool supplies count consecutive 64-byte AQL
                // packets. An unaligned read accepts any valid C packet array.
                output.push_back(unsafe { packets.cast::<Packet>().add(index).read_unaligned() });
            }
        }
    });
}

/// Serialized forwarding cursor and packets waiting for lower-ring space.
struct InterceptState {
    /// Next public packet index to inspect.
    next_packet: u64,
    /// Rewritten packets not yet published to the lower queue.
    pending: VecDeque<Packet>,
}

/// Checks the next reserved slot without skipping a producer still filling it.
/// MULTI and COOPERATIVE producers can overwrite a higher doorbell with a
/// lower one before the worker sees either. After the first notification,
/// only SINGLE can use the latest doorbell as an upper bound. In all modes
/// the acquire of the valid header pairs with publication of the packet body.
fn packet_ready(queue_type: u32, next: u64, write: u64, doorbell: i64, header: &AtomicU16) -> bool {
    next < write
        && doorbell >= 0
        && (queue_type != QUEUE_TYPE_SINGLE || next <= doorbell as u64)
        && header.load(Ordering::Acquire) & PACKET_TYPE_MASK != PACKET_TYPE_INVALID
}

/// The proxy queue, its coherent public storage, and its forwarding worker.
pub(crate) struct InterceptQueue {
    /// Retains the public control page exposed to queue producers.
    _control: Allocation,
    /// Retains the public packet ring exposed to queue producers.
    _ring: Allocation,
    /// Hardware queue receiving rewritten packets.
    pub(crate) lower: usize,
    /// Public proxy queue pointer returned to callers.
    pub(crate) public: usize,
    /// Number of packets in the power-of-two proxy ring.
    size: u32,
    /// Producer mode of the wrapped HSA queue.
    queue_type: u32,
    /// Placement shared by the proxy and lower packet rings.
    ring_memory: QueueRingMemory,
    /// CPU address of the proxy packet ring.
    ring_address: usize,
    /// CPU address of the proxy doorbell signal.
    signal_address: usize,
    /// Stop flag observed by the forwarding worker.
    active: AtomicBool,
    /// Counts worker and caller-thread drains through tool callbacks.
    drains: Arc<InFlightTracker>,
    /// Worker joined before proxy backing is released.
    worker: Mutex<Option<JoinHandle<()>>>,
    /// Serialized read cursor and packets awaiting lower-ring space.
    state: Mutex<InterceptState>,
    /// Snapshot source for packet rewrite callbacks.
    interceptors: Mutex<Arc<Vec<Interceptor>>>,
    /// Error callback for failures reported by the proxy.
    callback: QueueErrorCallback,
    /// Caller-owned error callback argument.
    callback_data: CallbackArg,
}

impl InterceptQueue {
    /// Creates a proxy for an unpublished hardware queue.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        device: &Device,
        lower: usize,
        size: u32,
        ring_memory: QueueRingMemory,
        control_memory: QueueRingMemory,
        callback: QueueErrorCallback,
        callback_data: CallbackArg,
    ) -> Result<Arc<Self>, Status> {
        let ring_bytes = u64::from(size)
            .checked_mul(PACKET_BYTES as u64)
            .ok_or(INVALID_QUEUE_CREATION)?;
        let ring_bytes_usize = usize::try_from(ring_bytes).map_err(|_| INVALID_QUEUE_CREATION)?;
        let permissions = DeviceAccess::READ | DeviceAccess::WRITE;
        let control = device
            .allocate(
                proxy_memory(control_memory),
                CONTROL_BYTES,
                CONTROL_BYTES,
                permissions,
            )
            .map_err(map_error)?;
        let ring = device
            .allocate(
                proxy_memory(ring_memory),
                ring_bytes.max(CONTROL_BYTES),
                CONTROL_BYTES,
                permissions,
            )
            .map_err(map_error)?;
        let control_info = control.info();
        let ring_info = ring.info();
        let public = control_info.host_address.ok_or(OUT_OF_RESOURCES)?;
        let ring_address = ring_info.host_address.ok_or(OUT_OF_RESOURCES)?;
        if control_info.device_address != public as u64
            || ring_info.device_address != ring_address as u64
            || control_info.size < CONTROL_BYTES
            || ring_info.size < ring_bytes
            || public % CONTROL_BYTES as usize != 0
            || ring_address % PACKET_BYTES != 0
        {
            return Err(OUT_OF_RESOURCES);
        }
        // SAFETY: Both owned mappings are writable and have the requested
        // extents. The lower queue remains live during proxy construction.
        let queue_type = unsafe {
            ptr::write_bytes(public as *mut u8, 0, CONTROL_BYTES as usize);
            ptr::copy_nonoverlapping(lower as *const u8, public as *mut u8, CONTROL_ABI_BYTES);
            ptr::write_bytes(ring_address as *mut u8, 0, ring_bytes_usize);
            for index in 0..size as usize {
                ((ring_address + index * PACKET_BYTES) as *mut AtomicU16)
                    .as_ref()
                    .ok_or(ERROR)?
                    .store(PACKET_TYPE_INVALID, Ordering::Relaxed);
            }
            (*(public as *mut HsaQueue)).base_address = ring_address as *mut c_void;
            (*(public as *mut HsaQueue)).doorbell_signal = HsaSignal {
                handle: (public + SIGNAL_OFFSET) as u64,
            };
            (AqlControlRegion::read_index_address_at(public) as *mut AtomicU64)
                .as_ref()
                .ok_or(ERROR)?
                .store(0, Ordering::Relaxed);
            (AqlControlRegion::write_index_address_at(public) as *mut AtomicU64)
                .as_ref()
                .ok_or(ERROR)?
                .store(0, Ordering::Relaxed);
            (*(public as *const HsaQueue)).queue_type
        };
        let owner = Arc::new(Self {
            _control: control,
            _ring: ring,
            lower,
            public,
            size,
            queue_type,
            ring_memory,
            ring_address,
            signal_address: public + SIGNAL_OFFSET,
            active: AtomicBool::new(true),
            drains: Arc::new(InFlightTracker::new()),
            worker: Mutex::new(None),
            state: Mutex::new(InterceptState {
                next_packet: 0,
                pending: VecDeque::new(),
            }),
            interceptors: Mutex::new(Arc::new(Vec::new())),
            callback,
            callback_data,
        });
        // SAFETY: The control allocation contains an aligned, uninitialized
        // signal slot. No producer can observe it until the queue is returned.
        unsafe {
            (owner.signal_address as *mut AmdSignal).write(AmdSignal::intercept_doorbell(
                owner.public,
                Arc::as_ptr(&owner) as usize,
            ));
        }
        if ring_memory == QueueRingMemory::HostVisibleLocal {
            // SAFETY: Queue creation requires a nonempty ring. The last
            // initialized header is aligned and private to this constructor.
            let last = ring_address + (ring_bytes_usize - PACKET_BYTES);
            flush_local_word(unsafe { &*(last as *const AtomicU16) });
        }
        if control_memory == QueueRingMemory::HostVisibleLocal {
            // Local control pages require a coherent host link.
            complete_host_stores();
        }
        Ok(owner)
    }

    /// Starts this session.
    pub(crate) fn start(self: &Arc<Self>) -> Result<(), Status> {
        let mut worker_slot = self.worker.lock().map_err(|_| ERROR)?;
        let owner = self.clone();
        let worker = thread::Builder::new()
            .name("rocddi-intercept-queue".into())
            .spawn(move || owner.work())
            .map_err(|_| OUT_OF_RESOURCES)?;
        *worker_slot = Some(worker);
        Ok(())
    }

    /// Stops this session.
    pub(crate) fn stop(&self) -> Result<(), Status> {
        self.active.store(false, Ordering::Release);
        self.drains.close();
        if CallbackScope::active() {
            return Err(INVALID_RUNTIME_STATE);
        }
        let mut worker = self.worker.lock().map_err(|_| ERROR)?;
        if worker
            .as_ref()
            .is_some_and(|worker| worker.thread().id() == thread::current().id())
        {
            return Err(INVALID_RUNTIME_STATE);
        }
        // A public doorbell store can drain on its caller thread. The worker
        // join alone does not wait for that tool callback to return.
        self.drains.wait_idle();
        if let Some(worker) = worker.take() {
            let _ = worker.join();
        }
        Ok(())
    }

    /// Registers an intercept callback to run before packet forwarding.
    pub(crate) fn register(&self, callback: InterceptHandler, data: CallbackArg) -> Status {
        if !self.active.load(Ordering::Acquire) {
            return INVALID_QUEUE;
        }
        let Ok(mut interceptors) = self.interceptors.lock() else {
            return ERROR;
        };
        let mut next = Vec::new();
        if next.try_reserve(interceptors.len() + 1).is_err() {
            return OUT_OF_RESOURCES;
        }
        next.extend_from_slice(&interceptors);
        next.push(Interceptor { callback, data });
        *interceptors = Arc::new(next);
        SUCCESS
    }

    /// Consumes pending packets and doorbell updates on the intercept worker.
    fn work(&self) {
        while self.active.load(Ordering::Acquire) {
            self.drain();
            thread::sleep(Duration::from_micros(20));
        }
    }

    /// Drains pending work.
    fn drain(&self) {
        let Some(_drain) = self.drains.enter() else {
            return;
        };
        // Forwarding may ring the lower queue through an HSA signal store.
        // Keep that nested work in the admitted generation even if final
        // shutdown commits while this drain is running.
        let Some(token) = crate::admission::enter_runtime_service() else {
            return;
        };
        crate::admission::ApiLeaseScope::run(token, || {
            if !self.active.load(Ordering::Acquire) {
                return;
            }
            let result = self.drain_locked();
            if let Err(status) = result {
                if self.active.swap(false, Ordering::AcqRel) {
                    if let Some(callback) = self.callback {
                        // SAFETY: The queue and callback argument remain owned through
                        // worker join, including this final callback.
                        CallbackScope::run(|| unsafe {
                            callback(
                                status,
                                self.public as *mut HsaQueue,
                                self.callback_data.as_ptr(),
                            )
                        });
                    }
                }
            }
        });
    }

    /// Drains locked.
    fn drain_locked(&self) -> Result<(), Status> {
        let mut state = match self.state.try_lock() {
            Ok(state) => state,
            Err(std::sync::TryLockError::WouldBlock) => return Ok(()),
            Err(std::sync::TryLockError::Poisoned(_)) => return Err(ERROR),
        };
        while self.active.load(Ordering::Acquire) {
            self.forward_pending(&mut state)?;
            if !state.pending.is_empty() {
                return Ok(());
            }
            // SAFETY: The public control allocation retains both aligned
            // indices. The signal slot is retained by the same allocation.
            let write_address = unsafe { AqlControlRegion::write_index_address_at(self.public) };
            let write = unsafe { &*(write_address as *const AtomicU64) }.load(Ordering::Acquire);
            let doorbell = unsafe { &*(self.signal_address as *const AmdSignal) }
                .value
                .load(Ordering::Acquire);
            let slot = (state.next_packet & u64::from(self.size - 1)) as usize;
            let address = self.ring_address + slot * PACKET_BYTES;
            // SAFETY: The retained ring contains size aligned packet slots.
            let header = unsafe { &*(address as *const AtomicU16) };
            if !packet_ready(self.queue_type, state.next_packet, write, doorbell, header) {
                return Ok(());
            }
            // SAFETY: The acquired non-invalid header grants this consumer
            // exclusive observation until it advances the public read index.
            let packet = unsafe { (address as *const Packet).read() };
            let snapshot = self.interceptors.lock().map_err(|_| ERROR)?.clone();
            let mut failed = false;
            if snapshot.is_empty() {
                state.pending.try_reserve(1).map_err(|_| OUT_OF_RESOURCES)?;
                state.pending.push_back(packet);
            } else {
                let mut frame = RewriteFrame {
                    interceptors: snapshot.as_ptr(),
                    interceptor_count: snapshot.len(),
                    next: snapshot.len().checked_sub(2),
                    packet_index: state.next_packet,
                    output: &raw mut state.pending,
                    failed: &raw mut failed,
                };
                let previous = REWRITE_FRAME.with(|slot| slot.replace(&raw mut frame));
                let interceptor = snapshot[snapshot.len() - 1];
                // SAFETY: The packet and callback snapshot remain live for
                // this synchronous tool invocation and its writer chain.
                CallbackScope::run(|| unsafe {
                    (interceptor.callback)(
                        (&raw const packet).cast(),
                        1,
                        state.next_packet,
                        interceptor.data.as_ptr(),
                        packet_writer,
                    );
                });
                REWRITE_FRAME.with(|slot| slot.set(previous));
            }
            if failed {
                state.pending.clear();
                return Err(OUT_OF_RESOURCES);
            }
            // Invalidate before the read advance permits slot reuse.
            header.store(PACKET_TYPE_INVALID, Ordering::Release);
            if self.ring_memory == QueueRingMemory::HostVisibleLocal {
                // A producer may reuse the slot as soon as it sees the read
                // advance, so complete the local invalidation first.
                flush_local_word(header);
            }
            state.next_packet += 1;
            // SAFETY: The control allocation retains this aligned read index.
            let read_address = unsafe { AqlControlRegion::read_index_address_at(self.public) };
            unsafe { &*(read_address as *const AtomicU64) }
                .store(state.next_packet, Ordering::Release);
        }
        Ok(())
    }

    /// Forwards complete intercepted packets to the underlying queue.
    fn forward_pending(&self, state: &mut InterceptState) -> Result<(), Status> {
        while self.active.load(Ordering::Acquire) {
            let markers = state
                .pending
                .iter()
                .take_while(|packet| packet.is_marker())
                .count();
            // SAFETY: The lower hardware queue is retained until this worker
            // has stopped. Its public control and ring remain mapped.
            let lower = unsafe { &*(self.lower as *const HsaQueue) };
            let write_address = unsafe { AqlControlRegion::write_index_address_at(self.lower) };
            let read_address = unsafe { AqlControlRegion::read_index_address_at(self.lower) };
            let write_index = unsafe { &*(write_address as *const AtomicU64) };
            let read_index = unsafe { &*(read_address as *const AtomicU64) };
            let write = write_index.load(Ordering::Acquire);
            let Some(packet) = state.pending.get(markers).copied() else {
                for _ in 0..markers {
                    if let Some(marker) = state.pending.pop_front() {
                        self.invoke_marker(marker, write);
                    }
                }
                return Ok(());
            };
            let read = read_index.load(Ordering::Acquire);
            if write.wrapping_sub(read) >= u64::from(self.size) {
                return Ok(());
            }
            if write_index
                .compare_exchange_weak(
                    write,
                    write.wrapping_add(1),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                continue;
            }
            for _ in 0..markers {
                let Some(marker_packet) = state.pending.pop_front() else {
                    return Err(ERROR);
                };
                self.invoke_marker(marker_packet, write);
            }
            let slot = (write & u64::from(self.size - 1)) as usize;
            let address = lower.base_address as usize + slot * PACKET_BYTES;
            let destination = address as *mut Packet;
            // SAFETY: This worker reserved one native ring slot. Publish the
            // body before its header, then ring the retained MMIO doorbell.
            unsafe {
                ptr::copy_nonoverlapping(
                    ptr::addr_of!(packet.payload).cast::<u8>(),
                    ptr::addr_of_mut!((*destination).payload).cast::<u8>(),
                    std::mem::size_of::<PacketPayload>(),
                );
                if self.ring_memory == QueueRingMemory::HostVisibleLocal {
                    // The CP can poll the header before the doorbell. Read
                    // back the last aligned word of the still-private body.
                    let last = destination.cast::<u16>().add(PACKET_BYTES / 2 - 1);
                    flush_local_word(AtomicU16::from_ptr(last));
                }
                let header = AtomicU16::from_ptr(ptr::addr_of_mut!((*destination).header));
                header.store(packet.header, Ordering::Release);
                if self.ring_memory == QueueRingMemory::HostVisibleLocal {
                    flush_local_word(header);
                }
                crate::api::signal::atomic::hsa_signal_store_screlease(
                    lower.doorbell_signal,
                    i64::from_ne_bytes(write.to_ne_bytes()),
                );
            }
            state.pending.pop_front();
        }
        Ok(())
    }

    /// Invokes the matching intercept callback for a marker packet.
    fn invoke_marker(&self, packet: Packet, write: u64) {
        // SAFETY: The packet has the 64-byte public marker ABI and the lower
        // queue remains live until this worker stops.
        let marker = unsafe { &*((&raw const packet).cast::<InterceptMarker>()) };
        if let Some(callback) = marker.callback {
            // SAFETY: The marker callback is a synchronous tool function.
            CallbackScope::run(|| unsafe { callback(marker, self.lower as *mut HsaQueue, write) });
        }
    }
}

/// Called by the signal store path while the caller retains the queue handle.
///
/// # Safety
/// `owner` must be the stable owner address installed in a live intercept
/// doorbell. The caller serializes queue destruction with signal stores.
pub(crate) unsafe fn ring(owner: usize) {
    if owner != 0 {
        // SAFETY: The owning queue remains live for this public signal store.
        unsafe { &*(owner as *const InterceptQueue) }.drain();
    }
}

/// Stops marker callbacks before removing the wrapped queue from the runtime.
/// A failed native destroy restores both owners for a later retry.
pub(crate) fn destroy(owner: &InterceptQueue) -> Status {
    let cooperative_agent = {
        let mut guard = match lock() {
            Ok(guard) => guard,
            Err(status) => return status,
        };
        let runtime = match initialized_mut(&mut guard) {
            Ok(runtime) => runtime,
            Err(status) => return status,
        };
        let Some(lower) = runtime.queue_state.queues.get_mut(&owner.lower) else {
            return INVALID_QUEUE;
        };
        if lower.cooperative_refs > 1 {
            lower.cooperative_refs -= 1;
            return SUCCESS;
        }
        let agent = (lower.cooperative_refs == 1).then_some(lower.agent.handle);
        if let Some(agent) = agent {
            if runtime
                .queue_state
                .cooperative_teardown
                .try_reserve(1)
                .is_err()
            {
                return OUT_OF_RESOURCES;
            }
            runtime.queue_state.cooperative_teardown.insert(agent);
        }
        agent
    };
    if let Err(status) = owner.stop() {
        return status;
    }
    let mut guard = match lock() {
        Ok(guard) => guard,
        Err(status) => return status,
    };
    let runtime = match initialized_mut(&mut guard) {
        Ok(runtime) => runtime,
        Err(status) => return status,
    };
    let Some(registered) = runtime.queue_state.intercept_queues.remove(&owner.public) else {
        return INVALID_QUEUE;
    };
    let Some(mut lower) = runtime.queue_state.queues.remove(&owner.lower) else {
        runtime
            .queue_state
            .intercept_queues
            .insert(owner.public, registered);
        return ERROR;
    };
    drop(guard);
    let result = crate::queue::destroy_runtime_queue(&mut lower).map_err(map_error);
    if let Err(status) = result {
        let Ok(mut guard) = lock() else {
            std::mem::forget(lower);
            std::mem::forget(registered);
            return status;
        };
        let Some(runtime) = guard.as_mut() else {
            std::mem::forget(lower);
            std::mem::forget(registered);
            return status;
        };
        runtime.queue_state.queues.insert(owner.lower, lower);
        runtime
            .queue_state
            .intercept_queues
            .insert(owner.public, registered);
        return status;
    }
    if let Some(agent) = cooperative_agent {
        if let Ok(mut guard) = lock() {
            if let Some(runtime) = guard.as_mut() {
                runtime.queue_state.cooperative_teardown.remove(&agent);
            }
        }
    }
    SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    const BARRIER_AND: u16 = 3;

    #[test]
    fn reversed_doorbells_do_not_strand_a_published_packet() {
        for mode in [QUEUE_TYPE_MULTI, QUEUE_TYPE_COOPERATIVE] {
            let first = AtomicU16::new(PACKET_TYPE_INVALID);
            let second = AtomicU16::new(BARRIER_AND);
            // Both packets are reserved. Producer 1 publishes and rings first.
            assert!(!packet_ready(mode, 0, 2, 1, &first));
            first.store(BARRIER_AND, Ordering::Release);
            // Producer 0 replaces the doorbell. No later notification arrives.
            assert!(packet_ready(mode, 0, 2, 0, &first));
            assert!(packet_ready(mode, 1, 2, 0, &second));
        }
    }

    #[test]
    fn ordered_publication_respects_reservations_and_single_producer_doorbells() {
        for mode in [QUEUE_TYPE_SINGLE, QUEUE_TYPE_MULTI, QUEUE_TYPE_COOPERATIVE] {
            let first = AtomicU16::new(BARRIER_AND);
            let second = AtomicU16::new(PACKET_TYPE_INVALID);
            assert!(!packet_ready(mode, 0, 2, -1, &first));
            assert!(packet_ready(mode, 0, 2, 0, &first));
            assert!(!packet_ready(mode, 1, 2, 1, &second));
            second.store(BARRIER_AND, Ordering::Release);
            if mode == QUEUE_TYPE_SINGLE {
                assert!(!packet_ready(mode, 1, 2, 0, &second));
            }
            assert!(packet_ready(mode, 1, 2, 1, &second));
            assert!(!packet_ready(mode, 2, 2, 2, &first));
        }
    }
}

#[cfg(test)]
mod forwarding_tests;
