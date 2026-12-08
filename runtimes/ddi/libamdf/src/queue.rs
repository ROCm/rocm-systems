// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Direct native queues with cached mappings and explicit producer borrows.

mod scratch;
mod selection;
use scratch::scratch_descriptor;
pub(crate) use scratch::{query_scratch, resume_scratch, scratch_feature, trim_scratch};
pub(crate) use selection::{aql_capabilities, execution_resources};

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rocddi::device::gpu::queue::{
    self, QueueParameters, QueuePriority, QueueProducerMode, QueueRequest, QueueRingMemory,
    QueueScratch,
};
use rocddi::memory::storage::{Allocator, Owned};

use crate::generated::amdf::*;
use crate::memory;
use crate::session::{self, Device};
use crate::support::*;
use rocddi::memory::storage::RetainOnDrop;

// Native status domains fit below bit 31, so the high status bit is available
// internally to publish the first terminal status and its loss classification
// together. It is always removed before returning a public AMDF status.
const LOST_BIT: u64 = 1 << 63;
const DEFAULT_RING_BYTES: u64 = 64 * 1024;

/// Only caller-serialized scratch operations touch this cell. The native
/// owner retains its contents even after an uncertain teardown.
type ProviderQueue = queue::RetainedQueue<Cell<Option<memory::QueueScratchBorrow>>>;

/// Native queue implementation or deterministic unit-test fixture.
#[allow(
    clippy::large_enum_variant,
    reason = "the small variant exists only for the internal test fixture"
)]
enum NativeQueue {
    /// rocddi direct queue and its native transport.
    Provider(ProviderQueue),
    /// Scripted queue used by internal ownership tests.
    #[cfg(test)]
    Fixture(std::sync::Arc<tests::Fixture>),
}

impl NativeQueue {
    fn progress(&self) -> Result<(u64, u64), rocddi::Error> {
        match self {
            Self::Provider(queue) => queue.progress(),
            #[cfg(test)]
            Self::Fixture(queue) => queue.progress(),
        }
    }

    fn publication_consumed(&self) -> bool {
        match self {
            Self::Provider(queue) => queue.publication_consumed(),
            #[cfg(test)]
            Self::Fixture(queue) => queue.publication_consumed(),
        }
    }

    fn execution_status(&self) -> Result<(), rocddi::Error> {
        match self {
            Self::Provider(queue) => queue.execution_status(),
            #[cfg(test)]
            Self::Fixture(queue) => queue.execution_status(),
        }
    }

    fn query_vm_fault(&self) -> Result<bool, rocddi::Error> {
        match self {
            Self::Provider(queue) => queue.query_vm_fault(),
            #[cfg(test)]
            Self::Fixture(queue) => queue.query_vm_fault(),
        }
    }

    /// The caller has stopped all producers and joined every host operation.
    unsafe fn retire_execution(&mut self) -> Result<(), rocddi::Error> {
        match self {
            Self::Provider(queue) => unsafe { queue.retire_execution() },
            #[cfg(test)]
            Self::Fixture(queue) => queue.retire_execution(),
        }
    }

    /// The caller has joined work and excludes publication and reconfiguration.
    unsafe fn set_dispatch_timestamps(&self, enabled: bool) -> Result<(), rocddi::Error> {
        match self {
            Self::Provider(queue) => unsafe { queue.set_dispatch_timestamps(enabled) },
            #[cfg(test)]
            Self::Fixture(queue) => queue.set_dispatch_timestamps(enabled),
        }
    }

    /// # Safety
    /// The adapter must have retired public producer mappings and stopped all
    /// producers before native backing can be released.
    unsafe fn destroy(&mut self) -> Result<(), rocddi::Error> {
        match self {
            // SAFETY: The caller upholds this method's producer contract.
            Self::Provider(queue) => unsafe { queue.destroy() },
            #[cfg(test)]
            Self::Fixture(queue) => queue.destroy(),
        }
    }

    fn map_device(&self, device: &Device) -> Result<queue::QueueTransport, rocddi::Error> {
        match self {
            Self::Provider(queue) => queue.map_device(device.native.gpu()?),
            #[cfg(test)]
            Self::Fixture(_) => Err(rocddi::Error::Operation {
                kind: rocddi::ErrorKind::Unsupported,
                detail: "fixture has no peer queue transport",
            }),
        }
    }
}

/// Public AMDF user queue and every borrow required by its transport.
///
/// Terminal native errors are published once, mappings are counted for BUSY
/// destruction, and teardown remains separate from progress observation so a
/// partial native cleanup cannot restore a revoked public transport.
struct Queue {
    /// Native transport whose teardown follows public producer retirement.
    native: NativeQueue,
    /// Queue-owned coherent CP word and immutable service geometry, if enabled.
    scratch_service: Option<scratch::Service>,
    /// Policy retained for frontend mapping records.
    host_allocator: Allocator,
    /// Borrowed activated device kept alive by registration.
    device: *mut Device,
    /// Borrowed queue count of the public device, kept live by registration.
    device_queues: *const AtomicU64,
    /// Fixture reset generation kept live by its test environment.
    #[cfg(test)]
    device_reset_epoch: *const AtomicU64,
    /// Immutable public queue identity and creation facts.
    info: amdf_user_queue_info_t,
    /// Cached host producer view of the native transport.
    host_mapping: amdf_user_queue_mapping_info_t,
    /// Optional GPU producer view of that transport.
    device_mapping: Option<amdf_user_queue_mapping_info_t>,
    /// Public producer mappings still borrowing this queue.
    mappings: AtomicU64,
    /// Rejects new work after destruction begins.
    destroying: AtomicBool,
    /// Exclusive native removal is never replayed, even when it failed.
    inactivation: Option<Result<(), u64>>,
    /// First terminal status, including the internal loss bit.
    terminal: AtomicU64,
    /// Last native read position observed by this adapter.
    consumed: AtomicU64,
    /// Last native write position observed by this adapter.
    producer: AtomicU64,
}

/// Public producer mapping borrowing one queue and its cached transport view.
struct Mapping {
    /// Queue borrowed by this public producer mapping.
    queue: *mut Queue,
    /// A peer producer device borrowed until this mapping is unmapped.
    producer_queues: Option<*const AtomicU64>,
    /// Cached transport addresses returned through the ABI.
    info: amdf_user_queue_mapping_info_t,
}

impl Queue {
    fn require_current_process(&self) -> Result<(), u64> {
        #[cfg(test)]
        if matches!(self.native, NativeQueue::Fixture(_)) {
            return Ok(());
        }
        // SAFETY: A live queue borrows its registered device.
        unsafe { &*self.device }.require_current_process()
    }

    fn observe_loss(&self) {
        #[cfg(test)]
        if matches!(self.native, NativeQueue::Fixture(_)) {
            // The queue fixture has no activated native device.
            // SAFETY: Its environment keeps this epoch live through the test.
            session::advance_reset_epoch(
                unsafe { &*self.device_reset_epoch },
                self.info.reset_epoch,
            );
            return;
        }
        // SAFETY: The registered queue borrows this live device.
        unsafe { (*self.device).observe_loss(self.info.reset_epoch) };
    }

    fn require_usable(&self) -> Result<(), u64> {
        if self.destroying.load(Ordering::Acquire) {
            Err(PRECONDITION)
        } else {
            Ok(())
        }
    }

    fn observe_error(&self, error: &rocddi::Error) -> u64 {
        let status = native(error);
        let lost = error.kind() == rocddi::ErrorKind::DeviceLost;
        let terminal = lost
            || status >> 32 == u64::from(AMDF_STATUS_DOMAIN_FIRMWARE)
            || matches!(
                error.kind(),
                rocddi::ErrorKind::DriverContract
                    | rocddi::ErrorKind::InvalidData
                    | rocddi::ErrorKind::Internal
            );
        if terminal {
            self.fail(status | if lost { LOST_BIT } else { 0 });
            if lost {
                self.observe_loss();
            }
        }
        status
    }

    fn fail(&self, encoded: u64) {
        let _ = self
            .terminal
            .compare_exchange(0, encoded, Ordering::AcqRel, Ordering::Acquire);
    }

    fn check_epoch(&self) {
        // SAFETY: The queue registration keeps its device and epoch live.
        #[cfg(test)]
        let epoch = unsafe { &*self.device_reset_epoch }.load(Ordering::Acquire);
        #[cfg(not(test))]
        let epoch = unsafe { &*self.device }.current_reset_epoch();
        if epoch != self.info.reset_epoch {
            self.fail(LOST_BIT | LOST);
        }
    }

    fn require_active(&self) -> Result<(), u64> {
        self.require_current_process()?;
        self.require_usable()?;
        self.check_epoch();
        match self.terminal.load(Ordering::Acquire) & !LOST_BIT {
            0 => Ok(()),
            status => Err(status),
        }
    }

    fn sample_controls(&self, vm_fault: bool) -> Result<(), u64> {
        match self.native.progress() {
            Ok((consumed, producer)) if consumed <= producer => {
                // Publish producer first so even racing snapshots cannot
                // report consumption beyond the observed producer frontier.
                self.producer.fetch_max(producer, Ordering::Relaxed);
                self.consumed.fetch_max(consumed, Ordering::Release);
            }
            _ if vm_fault => (),
            Ok(_) => self.fail(INTERNAL),
            Err(error) => return Err(self.observe_error(&error)),
        }
        if vm_fault {
            // A VM fault takes precedence over queue errors in this sample.
            // It does not establish a physical reset or packet retirement.
            self.fail(LOST_BIT | LOST);
        } else if let Err(error) = self.native.execution_status() {
            let status = self.observe_error(&error);
            if self.terminal.load(Ordering::Acquire) == 0 {
                return Err(status);
            }
        }
        Ok(())
    }

    fn sample(&self) -> Result<amdf_user_queue_status_t, u64> {
        self.require_usable()?;
        self.check_epoch();
        if self.terminal.load(Ordering::Acquire) == 0 {
            // Memory faults need not appear in the queue's exception words.
            // Observation errors leave both progress and terminal state intact.
            let vm_fault = self.native.query_vm_fault().map_err(|error| {
                if error.kind() == rocddi::ErrorKind::DeviceLost {
                    self.observe_error(&error)
                } else {
                    native(&error)
                }
            })?;
            self.sample_controls(vm_fault)?;
        }
        let terminal = self.terminal.load(Ordering::Acquire);
        Ok(amdf_user_queue_status_t {
            state: if terminal == 0 {
                AMDF_QUEUE_STATE_ACTIVE
            } else if terminal & LOST_BIT != 0 {
                AMDF_QUEUE_STATE_DEVICE_LOST
            } else {
                AMDF_QUEUE_STATE_FAILED
            },
            reset_epoch: self.info.reset_epoch,
            consumed_index: self.consumed.load(Ordering::Acquire),
            producer_index: self.producer.load(Ordering::Relaxed),
            terminal_status: terminal & !LOST_BIT,
            ..Default::default()
        })
    }
}

fn placements(
    family: &amdf_queue_family_info_t,
    device: &Device,
) -> amdf_queue_family_placement_info_t {
    let mut result = amdf_queue_family_placement_info_t {
        ordinal: family.ordinal,
        ..Default::default()
    };
    if family.publication_modes & AMDF_QUEUE_PUBLICATION_MODE_USER == 0 {
        return result;
    }
    result.placement_capabilities = AMDF_QUEUE_PLACEMENT_CAPABILITY_HOST_LOCAL;
    let known = AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN;
    result.host_publication = [known, known, AMDF_QUEUE_HOST_PUBLICATION_FLAG_UNKNOWN];
    let endpoint = device.native.endpoint();
    let Some(publisher) = device.host_publisher.as_ref() else {
        return result;
    };
    if endpoint.local_memory_bytes != 0
        && endpoint.host_visible_local_memory_bytes >= endpoint.local_memory_bytes
        && endpoint.host_local_cacheability.is_some()
    {
        // AQL commits a header on the same aperture. PM4 and SDMA commit
        // through a separate system-memory index and need a posting read.
        let mut publication = known;
        if family.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL {
            publication |= AMDF_QUEUE_HOST_PUBLICATION_FLAG_DEVICE_READ;
            if publisher.requires_kernel_call() {
                publication |= AMDF_QUEUE_HOST_PUBLICATION_FLAG_KERNEL_CALL;
            }
        }
        result.placement_capabilities |= AMDF_QUEUE_PLACEMENT_CAPABILITY_DEVICE_LOCAL;
        result.host_publication[AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL as usize] = publication;
    }
    result
}

pub(crate) unsafe extern "C" fn placement_info(
    pointer: *mut amdf_device_t,
    ordinal: u32,
    out: *mut amdf_queue_family_placement_info_t,
) -> u64 {
    boundary(|| unsafe {
        let device = object(pointer.cast::<Device>())?;
        let out = output(out, AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_PLACEMENT_INFO)?;
        let endpoint = device.native.endpoint();
        out.publish(placements(&session::family(endpoint, ordinal)?, device));
        Ok(())
    })
}

fn descriptor(
    info: &amdf_gpu_user_queue_create_info_t,
    family: &amdf_queue_family_info_t,
    scratch: Option<QueueScratch>,
) -> Result<QueueRequest, u64> {
    if info.flags & !AMDF_GPU_USER_QUEUE_FLAG_DISPATCH_TIMESTAMPS != 0
        || info.placement >= AMDF_QUEUE_PLACEMENT_COUNT
    {
        return Err(INVALID);
    }
    if info.flags != 0
        && (family.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
            || family.format_features & AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS == 0)
    {
        return Err(UNSUPPORTED);
    }
    if info.required_capabilities & !family.user_queue_capabilities != 0 {
        return Err(UNSUPPORTED);
    }
    let priority = match info.priority {
        AMDF_QUEUE_PRIORITY_LOW => QueuePriority::Low,
        AMDF_QUEUE_PRIORITY_NORMAL => QueuePriority::Normal,
        AMDF_QUEUE_PRIORITY_HIGH => QueuePriority::High,
        _ => return Err(INVALID),
    };
    let producer = match info.producer_mode {
        AMDF_QUEUE_PRODUCER_MODE_SINGLE => QueueProducerMode::Single,
        AMDF_QUEUE_PRODUCER_MODE_MULTI => QueueProducerMode::Multiple,
        _ => return Err(INVALID),
    };
    if family.priority_capabilities & (1 << info.priority) == 0
        || family.producer_modes & (1 << info.producer_mode) == 0
        || family.publication_modes & AMDF_QUEUE_PUBLICATION_MODE_USER == 0
    {
        return Err(UNSUPPORTED);
    }
    let ring = if info.ring_byte_length == 0 {
        if family.minimum_ring_byte_length == family.maximum_ring_byte_length {
            family.minimum_ring_byte_length
        } else {
            DEFAULT_RING_BYTES.clamp(
                family.minimum_ring_byte_length,
                family.maximum_ring_byte_length,
            )
        }
    } else {
        info.ring_byte_length
    };
    if !ring.is_power_of_two() {
        return Err(INVALID);
    }
    if ring < family.minimum_ring_byte_length
        || ring > family.maximum_ring_byte_length
        || ring % family.ring_byte_length_alignment != 0
    {
        return Err(RANGE);
    }
    let parameters = match family.command_type {
        AMDF_QUEUE_COMMAND_TYPE_GPU_PM4 if info.placement == AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL => {
            QueueParameters::Pm4Local
        }
        AMDF_QUEUE_COMMAND_TYPE_GPU_PM4 => QueueParameters::Pm4,
        AMDF_QUEUE_COMMAND_TYPE_GPU_AQL => QueueParameters::Aql {
            producer_mode: producer,
            ring_memory: if info.placement == AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL {
                QueueRingMemory::HostVisibleLocal
            } else {
                QueueRingMemory::System
            },
            global_work_sync: info.required_capabilities
                & AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH
                != 0,
            inactive_signal: None,
            error_event: None,
            scratch,
        },
        AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA if info.placement == AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL => {
            QueueParameters::SdmaLocal
        }
        AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA => QueueParameters::Sdma,
        _ => return Err(UNSUPPORTED),
    };
    Ok(QueueRequest {
        control_memory: rocddi::device::gpu::queue::QueueRingMemory::System,
        ring_size_bytes: ring,
        parameters,
        priority,
        device_producer: info.required_capabilities & AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER
            != 0,
    })
}

fn transport(
    info: queue::QueueTransport,
    command_type: u32,
    format_version: u32,
    format_features: amdf_queue_format_features_t,
    device: bool,
) -> Result<amdf_user_queue_mapping_info_t, u64> {
    if info.host_publication != queue::HostQueuePublication::Ordered64BitMmio {
        return Err(UNSUPPORTED);
    }
    match command_type {
        AMDF_QUEUE_COMMAND_TYPE_GPU_PM4
        | AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
        | AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA => (),
        _ => return Err(UNSUPPORTED),
    }
    let (ring, read, write, doorbell) = if device {
        (
            info.ring_device_address,
            info.read_index_device_address,
            info.write_index_device_address,
            info.doorbell_device_address.ok_or(UNSUPPORTED)?,
        )
    } else {
        (
            info.ring_host_address as u64,
            info.read_index_host_address as u64,
            info.write_index_host_address as u64,
            info.doorbell_host_address as u64,
        )
    };
    Ok(amdf_user_queue_mapping_info_t {
        command_type,
        format_version,
        format_features,
        ring_address: ring,
        ring_byte_length: info.ring_size_bytes,
        read_index_address: read,
        write_index_address: write,
        doorbell_address: doorbell,
        index_bits: 64,
        doorbell_bits: 64,
        ..Default::default()
    })
}

fn creation_transports(
    info: queue::QueueTransport,
    family: &amdf_queue_family_info_t,
) -> Result<
    (
        amdf_user_queue_mapping_info_t,
        Option<amdf_user_queue_mapping_info_t>,
    ),
    u64,
> {
    let host = transport(
        info,
        family.command_type,
        family.format_version,
        family.format_features,
        false,
    )?;
    let device = info
        .doorbell_device_address
        .map(|_| {
            transport(
                info,
                family.command_type,
                family.format_version,
                family.format_features,
                true,
            )
        })
        .transpose()?;
    Ok((host, device))
}

fn rollback_creation(queue: ProviderQueue, device: &Device, status: u64) -> u64 {
    // SAFETY: No public queue was issued. The native owner retains its scratch
    // child borrow even if the driver cannot prove cleanup.
    let result = unsafe { queue.abandon_unpublished() };
    rollback_creation_result(&device.queues, status, result, |error| {
        device.native_error_status(error)
    })
}

fn rollback_creation_result(
    queues: &AtomicU64,
    status: u64,
    result: Result<(), rocddi::Error>,
    native_status: impl FnOnce(&rocddi::Error) -> u64,
) -> u64 {
    unregister(queues);
    result.err().map_or(status, |error| native_status(&error))
}

fn wait_consumed(
    queue: &Queue,
    target: u64,
    timeout: u64,
    poll: u64,
    start: Instant,
) -> Result<(), u64> {
    let timeout = (timeout != AMDF_TIMEOUT_INFINITE).then(|| Duration::from_nanos(timeout));
    let poll = timeout.map_or(Duration::from_nanos(poll), |limit| {
        Duration::from_nanos(poll).min(limit)
    });
    loop {
        let sample = queue.sample()?;
        if sample.terminal_status != 0 {
            return Err(sample.terminal_status);
        }
        if target > sample.producer_index {
            return Err(RANGE);
        }
        if sample.consumed_index >= target {
            return Ok(());
        }
        let elapsed = start.elapsed();
        if timeout.is_some_and(|limit| elapsed >= limit) {
            return Err(DEADLINE);
        }
        if elapsed < poll {
            std::hint::spin_loop();
        } else {
            let interval = Duration::from_micros(50);
            let interval = timeout.map_or(interval, |limit| {
                interval.min(limit.saturating_sub(elapsed))
            });
            std::thread::sleep(interval);
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "queue creation and rollback retain one scratch borrow across every native outcome"
)]
pub(crate) unsafe extern "C" fn create(
    pointer: *mut amdf_device_t,
    create_info: *const amdf_gpu_user_queue_create_info_t,
    out: *mut *mut amdf_user_queue_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        output_pointer(out)?;
        validate_prefix(
            create_info,
            AMDF_STRUCTURE_TYPE_GPU_USER_QUEUE_CREATE_INFO,
            size_of::<amdf_gpu_user_queue_create_info_t>(),
            true,
        )?;
        let create_info = create_info.read();
        let extensions = selection::extensions(create_info.next)?;
        let device = object(pointer.cast::<Device>())?;
        device.require_current_process()?;
        let epoch = device.current_reset_epoch();
        let endpoint = device.native.endpoint();
        let family = session::family(endpoint, create_info.queue_family_ordinal)?;
        let service = if let Some(input) = extensions.scratch_service {
            if family.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
                || family.format_features & AMDF_GPU_AQL_FORMAT_FEATURE_SCRATCH_SERVICE == 0
            {
                return Err(UNSUPPORTED);
            }
            let geometry = scratch::Geometry::for_gpu(endpoint.gpu().ok_or(UNSUPPORTED)?)?;
            let event = crate::gpu_event::queue_mailbox(input.event, pointer.cast(), epoch)?;
            Some((geometry, event))
        } else {
            None
        };
        let (scratch, scratch_memory) = scratch_descriptor(&create_info, &family, pointer.cast())?;
        let desc = descriptor(&create_info, &family, scratch)?;
        let placement = if create_info.placement == AMDF_QUEUE_PLACEMENT_DEFAULT {
            AMDF_QUEUE_PLACEMENT_HOST_LOCAL
        } else {
            create_info.placement
        };
        if placements(&family, device).placement_capabilities & (1 << placement) == 0 {
            return Err(UNSUPPORTED);
        }
        let mask = selection::cu_mask(
            extensions.selection.as_ref(),
            family.user_queue_capabilities,
            create_info.required_capabilities,
            endpoint.gpu().ok_or(UNSUPPORTED)?,
        )?;
        let instance = session::device_instance(device);
        let slot = instance.owner_slot::<Queue>()?;
        let id = next_id(&instance.ids)?;
        register(&device.queues)?;
        let scratch_borrow = if scratch_memory.is_null() {
            None
        } else {
            match memory::borrow_for_queue(scratch_memory) {
                Ok(borrow) => Some(borrow),
                Err(status) => {
                    unregister(&device.queues);
                    return Err(status);
                }
            }
        };
        let Ok(gpu) = device.native.gpu() else {
            unregister(&device.queues);
            return Err(UNSUPPORTED);
        };
        // SAFETY: The optional scratch address was resolved from an accessible
        // public memory owner, and scratch_borrow retains it through teardown.
        // The frontend enforces the selected producer protocol at its ABI.
        let mut native_queue =
            match gpu.create_queue_with_dependencies(desc, Cell::new(scratch_borrow)) {
                Ok(created) => created,
                Err(error) => {
                    unregister(&device.queues);
                    return Err(device.native_error_status(&error));
                }
            };
        let scratch_service = if let Some((geometry, event)) = service {
            match native_queue.enable_scratch_service(event) {
                Ok(notification) => Some(scratch::Service {
                    geometry,
                    notification,
                }),
                Err(error) => {
                    return Err(rollback_creation(
                        native_queue,
                        device,
                        device.native_error_status(&error),
                    ));
                }
            }
        } else {
            None
        };
        if let Some(mask) = mask {
            if let Err(error) = native_queue.set_cu_mask(mask.as_slice()) {
                return Err(rollback_creation(
                    native_queue,
                    device,
                    device.native_error_status(&error),
                ));
            }
        }
        if create_info.flags & AMDF_GPU_USER_QUEUE_FLAG_DISPATCH_TIMESTAMPS != 0 {
            // No producer has access to this queue yet.
            if let Err(error) = native_queue.set_dispatch_timestamps(true) {
                return Err(rollback_creation(
                    native_queue,
                    device,
                    device.native_error_status(&error),
                ));
            }
        }
        let native_info = native_queue.info();
        let capabilities = AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER
            | (family.user_queue_capabilities
                & AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION)
            | (create_info.required_capabilities & AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH)
            | if native_info.doorbell_device_address.is_some() {
                AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER
            } else {
                0
            };
        let (mut host_mapping, mut device_mapping) = match creation_transports(native_info, &family)
        {
            Ok(mappings) => mappings,
            Err(status) => {
                return Err(rollback_creation(native_queue, device, status));
            }
        };
        if create_info.required_capabilities & !capabilities != 0 {
            return Err(rollback_creation(native_queue, device, UNSUPPORTED));
        }
        if epoch != device.current_reset_epoch() {
            return Err(rollback_creation(native_queue, device, LOST));
        }
        let id = amdf_queue_id_t {
            words: [device.id.words[0], id],
        };
        host_mapping.queue_id = id;
        host_mapping.queue_reset_epoch = epoch;
        if placement == AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL {
            // The producer orders write-combined body stores before making
            // the AQL header valid. Device mappings use the device protocol.
            if family.command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL {
                host_mapping.host_publish_executor = AMDF_CACHE_TRANSITION_EXECUTOR_HOST_DIRECT;
                host_mapping.host_publish_fence = AMDF_HOST_CACHE_FENCE_X86_SFENCE;
            } else {
                host_mapping.host_publish_executor = AMDF_CACHE_TRANSITION_EXECUTOR_HOST_API;
            }
        }
        if let Some(mapping) = &mut device_mapping {
            mapping.producer_device_id = device.id;
            mapping.queue_id = id;
            mapping.queue_reset_epoch = epoch;
            mapping.producer_reset_epoch = epoch;
        }
        let queue_info = amdf_user_queue_info_t {
            device_id: device.id,
            queue_id: id,
            reset_epoch: epoch,
            queue_family_ordinal: create_info.queue_family_ordinal,
            command_type: family.command_type,
            format_version: family.format_version,
            format_features: family.format_features,
            producer_mode: create_info.producer_mode,
            priority: create_info.priority,
            placement,
            capabilities,
            roles: family.roles,
            ring_byte_length: host_mapping.ring_byte_length,
            ..Default::default()
        };
        let owner = slot.write(Queue {
            native: NativeQueue::Provider(native_queue),
            scratch_service,
            host_allocator: instance.host_allocator,
            device: pointer.cast(),
            device_queues: &raw const device.queues,
            #[cfg(test)]
            device_reset_epoch: &raw const *device.reset_epoch,
            info: queue_info,
            host_mapping,
            device_mapping,
            mappings: AtomicU64::new(0),
            destroying: AtomicBool::new(false),
            inactivation: None,
            terminal: AtomicU64::new(0),
            consumed: AtomicU64::new(0),
            producer: AtomicU64::new(0),
        });
        out.write(owner.into_raw().cast());
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn info(
    pointer: *mut amdf_user_queue_t,
    out: *mut amdf_user_queue_info_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        let out = output(out, AMDF_STRUCTURE_TYPE_USER_QUEUE_INFO)?;
        let queue = object(pointer.cast::<Queue>())?;
        queue.require_usable()?;
        out.publish(queue.info);
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn map(
    pointer: *mut amdf_user_queue_t,
    producer: *mut amdf_device_t,
    out: *mut *mut amdf_user_queue_mapping_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        output_pointer(out)?;
        let queue = object(pointer.cast::<Queue>())?;
        queue.require_active()?;
        let host = producer.is_null();
        let peer = if host || producer.cast::<Device>() == queue.device {
            None
        } else {
            let producer = object(producer.cast::<Device>())?;
            let owner = &*queue.device;
            if (*producer.endpoint).instance != (*owner.endpoint).instance {
                return Err(INVALID);
            }
            if queue.info.capabilities & AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER == 0 {
                return Err(UNSUPPORTED);
            }
            Some(producer)
        };
        let slot = queue
            .host_allocator
            .with_scope(|| Owned::<Mapping>::try_new_uninit().map_err(|_| EXHAUSTED))?;
        let producer_queues = peer.map(|producer| &raw const producer.queues);
        if let Some(counter) = producer_queues {
            register(&*counter)?;
        }
        let info = (|| {
            if host {
                return Ok(queue.host_mapping);
            }
            let Some(producer) = peer else {
                return queue.device_mapping.ok_or(UNSUPPORTED);
            };
            let mut info = transport(
                queue
                    .native
                    .map_device(producer)
                    .map_err(|error| producer.native_error_status(&error))?,
                queue.info.command_type,
                queue.info.format_version,
                queue.info.format_features,
                true,
            )?;
            info.producer_device_id = producer.id;
            info.queue_id = queue.info.queue_id;
            info.queue_reset_epoch = queue.info.reset_epoch;
            info.producer_reset_epoch = producer.current_reset_epoch();
            Ok(info)
        })();
        let info = match info {
            Ok(info) => info,
            Err(status) => {
                if let Some(counter) = producer_queues {
                    unregister(&*counter);
                }
                return Err(status);
            }
        };
        if let Err(status) = register(&queue.mappings) {
            if let Some(counter) = producer_queues {
                unregister(&*counter);
            }
            return Err(status);
        }
        let owner = slot.write(Mapping {
            queue: pointer.cast(),
            producer_queues,
            info,
        });
        out.write(owner.into_raw().cast());
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn mapping_info(
    pointer: *mut amdf_user_queue_mapping_t,
    out: *mut amdf_user_queue_mapping_info_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        let out = output(out, AMDF_STRUCTURE_TYPE_USER_QUEUE_MAPPING_INFO)?;
        let mapping = object(pointer.cast::<Mapping>())?;
        (*mapping.queue).require_usable()?;
        out.publish(mapping.info);
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn flush(pointer: *mut amdf_user_queue_mapping_t) -> u64 {
    boundary(|| unsafe {
        let mapping = object(pointer.cast::<Mapping>())?;
        let queue = &*mapping.queue;
        queue.require_current_process()?;
        if mapping.info.host_publish_executor != AMDF_CACHE_TRANSITION_EXECUTOR_HOST_API {
            return Err(UNSUPPORTED);
        }
        queue.require_active()?;
        let publisher = (*queue.device).host_publisher.as_ref().ok_or(INTERNAL)?;
        std::sync::atomic::fence(Ordering::SeqCst);
        publisher.publish().map_err(|error| {
            // Any failed native release forbids further publication. Retain
            // the first failure even if another producer failed concurrently.
            queue.fail(queue.observe_error(&error));
            queue.terminal.load(Ordering::Acquire) & !LOST_BIT
        })
    })
}

pub(crate) unsafe extern "C" fn unmap(pointer: *mut amdf_user_queue_mapping_t) -> u64 {
    crate::support::boundary(|| unsafe {
        let mapping = object(pointer.cast::<Mapping>())?;
        (*mapping.queue).require_current_process()?;
        if let Some(counter) = mapping.producer_queues {
            unregister(&*counter);
        }
        unregister(&(*mapping.queue).mappings);
        drop(Owned::from_raw(pointer.cast::<Mapping>()));
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn status(
    pointer: *mut amdf_user_queue_t,
    out: *mut amdf_user_queue_status_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        let out = output(out, AMDF_STRUCTURE_TYPE_USER_QUEUE_STATUS)?;
        let queue = object(pointer.cast::<Queue>())?;
        queue.require_current_process()?;
        out.publish(queue.sample()?);
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn wait(
    pointer: *mut amdf_user_queue_t,
    target: u64,
    timeout: u64,
    poll: u64,
) -> u64 {
    crate::support::boundary(|| unsafe {
        let start = Instant::now();
        let queue = object(pointer.cast::<Queue>())?;
        queue.require_current_process()?;
        wait_consumed(queue, target, timeout, poll, start)
    })
}

pub(crate) unsafe extern "C" fn set_dispatch_timestamps(
    pointer: *mut amdf_user_queue_t,
    enabled: u32,
) -> u64 {
    boundary(|| unsafe {
        if enabled > 1 {
            return Err(INVALID);
        }
        let queue = object(pointer.cast::<Queue>())?;
        queue.require_active()?;
        if queue.info.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
            || queue.info.format_features & AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS == 0
        {
            return Err(UNSUPPORTED);
        }
        // The caller joined every dispatch and excludes publication,
        // configuration and teardown. Cached metadata may still be read.
        queue
            .native
            .set_dispatch_timestamps(enabled != 0)
            .map_err(|error| {
                let status = queue.observe_error(&error);
                queue.fail(status);
                status
            })
    })
}

pub(crate) unsafe extern "C" fn inactivate(pointer: *mut amdf_user_queue_t) -> u64 {
    boundary(|| unsafe {
        object(pointer.cast::<Queue>())?.require_current_process()?;
        // Inactivation excludes all concurrent calls and producers. Live
        // mappings store raw addresses and continue to own their borrows.
        let queue = exclusive(pointer.cast::<Queue>())?;
        if let Some(result) = queue.inactivation {
            return result;
        }
        // Preserve independently observed progress without turning a failed
        // observation into a reason to skip native access retirement.
        if queue.require_active().is_ok() {
            let _ = queue.sample_controls(false);
        }
        let result = queue
            .native
            .retire_execution()
            .map_err(|error| queue.observe_error(&error));
        queue.fail(result.err().unwrap_or(PRECONDITION));
        queue.inactivation = Some(result);
        result
    })
}

pub(crate) unsafe extern "C" fn destroy(pointer: *mut amdf_user_queue_t) -> u64 {
    crate::support::boundary(|| {
        unsafe {
            let queue = object(pointer.cast::<Queue>())?;
            queue.require_current_process()?;
            if queue.mappings.load(Ordering::Acquire) != 0 {
                return Err(BUSY);
            }
            // Mapping children cannot borrow this queue after the preflight.
            // The caller serializes direct queue calls with destruction.
            let queue = exclusive(pointer.cast::<Queue>())?;
            let mut observation_error = queue.inactivation.and_then(Result::err);
            let mut lost = false;
            // Failed removal freezes public status and may invalidate the
            // native ID. Sample only the retained control allocation. A later
            // destroy can observe consumption without replaying removal.
            // API-domain BUSY always promises a live handle.
            if observation_error
                .is_some_and(|status| status == BUSY || !queue.native.publication_consumed())
            {
                return Err(BUSY);
            }
            if queue.inactivation.is_none() && !queue.destroying.load(Ordering::Acquire) {
                // A work-only BUSY rejection also leaves all public queue uses
                // available. No producer remains after mapping preflight, so the
                // published frontier cannot advance before native destruction.
                match queue.native.progress() {
                    Ok((consumed, published)) if consumed != published => return Err(BUSY),
                    Ok(_) => (),
                    Err(error) => {
                        if native(&error) == BUSY || !queue.native.publication_consumed() {
                            return Err(BUSY);
                        }
                        if error.kind() == rocddi::ErrorKind::DeviceLost {
                            // Only record loss after the native BUSY preflight.
                            lost = true;
                        } else {
                            observation_error = Some(queue.observe_error(&error));
                        }
                    }
                }
            }
            // After the BUSY preflight, every outcome consumes the public
            // handle. Failed or unproved cleanup retains native backing as a
            // leak without replaying a partially completed release.
            queue.destroying.store(true, Ordering::Release);
            let result = if let Some(status) = observation_error {
                Err(status)
            } else {
                // SAFETY: Mapping preflight established that no public producer
                // borrow remains; the caller has exclusive queue access.
                queue.native.destroy().map_err(|error| {
                    if error.kind() == rocddi::ErrorKind::Busy && error.native_status().is_none() {
                        // Native preflight left the queue and its public
                        // producer contract intact for a later retry.
                        queue.destroying.store(false, Ordering::Release);
                    }
                    queue.observe_error(&error)
                })
            };
            if result == Err(BUSY) && !queue.destroying.load(Ordering::Acquire) {
                return result;
            }
            if lost {
                queue.observe_loss();
            }
            unregister(&*queue.device_queues);
            // Free the caller-allocated handle even when native resources
            // and their scratch dependencies must remain live indefinitely.
            let owner = Owned::from_raw(pointer.cast::<Queue>());
            if result.is_ok() {
                drop(owner);
            } else {
                let _retained = RetainOnDrop::new(owner.into_inner().native);
            }
            result
        }
    })
}

#[cfg(test)]
#[path = "queue_tests.rs"]
mod tests;
