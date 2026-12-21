// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Queue lifecycle and publication contracts exercised without a native GPU.

#![allow(clippy::unwrap_used)]

#[path = "queue_model.rs"]
mod model;

use super::*;
use rocddi::device::gpu::queue::QueueAccessWidth;
use rocddi::memory::storage::Allocator;
use rocddi::{Error, ErrorKind};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;

pub(super) struct Fixture {
    consumed: AtomicU64,
    producer: AtomicU64,
    controls_readable: AtomicBool,
    error: AtomicU64,
    progress_calls: AtomicU64,
    destroy_calls: AtomicU64,
    fail_destroy_once: AtomicBool,
    busy_destroy_once: AtomicBool,
    destroy_errno: AtomicU64,
    backing_live: AtomicBool,
    retire_on_call: AtomicU64,
    removal_calls: AtomicU64,
    fail_removal: AtomicBool,
    timestamps: AtomicBool,
    fail_reconfiguration: AtomicBool,
    firmware_error: AtomicBool,
    vm_fault: AtomicBool,
    vm_query_errno: AtomicU32,
    vm_query_calls: AtomicU64,
}

// These scripts describe errno results even when the test runs on a
// host whose std::io::Error uses a different native status domain.
fn injected_errno(kind: ErrorKind, operation: &'static str, code: u32) -> Error {
    Error::DriverOperation {
        kind,
        operation,
        status: rocddi::NativeStatus {
            domain: rocddi::NativeStatusDomain::Errno,
            code,
        },
    }
}

impl Fixture {
    pub(super) fn publication_consumed(&self) -> bool {
        assert!(self.backing_live.load(Ordering::Acquire));
        self.controls_readable.load(Ordering::Acquire)
            && self.consumed.load(Ordering::Acquire) == self.producer.load(Ordering::Acquire)
    }

    pub(super) fn progress(&self) -> Result<(u64, u64), Error> {
        assert_eq!(self.removal_calls.load(Ordering::Relaxed), 0);
        assert!(
            self.backing_live.load(Ordering::Acquire),
            "native progress touched released backing"
        );
        let call = self.progress_calls.fetch_add(1, Ordering::Relaxed) + 1;
        let kind = match self.error.load(Ordering::Relaxed) {
            LOST => Some(ErrorKind::DeviceLost),
            INTERNAL => Some(ErrorKind::DriverContract),
            BUSY => Some(ErrorKind::Busy),
            _ => None,
        };
        if let Some(kind) = kind {
            return Err(Error::Operation {
                kind,
                detail: "injected queue observation",
            });
        }
        let producer = self.producer.load(Ordering::Acquire);
        if call >= self.retire_on_call.load(Ordering::Relaxed) {
            self.consumed.store(producer, Ordering::Release);
        }
        Ok((self.consumed.load(Ordering::Acquire), producer))
    }

    pub(super) fn retire_execution(&self) -> Result<(), Error> {
        assert_eq!(self.removal_calls.fetch_add(1, Ordering::Relaxed), 0);
        if self.fail_removal.load(Ordering::Relaxed) {
            return Err(injected_errno(
                ErrorKind::Busy,
                "injected native removal failure",
                16,
            ));
        }
        Ok(())
    }

    pub(super) fn set_dispatch_timestamps(&self, enabled: bool) -> Result<(), Error> {
        if self.fail_reconfiguration.load(Ordering::Relaxed) {
            return Err(injected_errno(
                ErrorKind::Driver,
                "injected native reconfiguration failure",
                5,
            ));
        }
        self.timestamps.store(enabled, Ordering::Relaxed);
        Ok(())
    }

    pub(super) fn execution_status(&self) -> Result<(), Error> {
        if self.firmware_error.load(Ordering::Relaxed) {
            return Err(Error::DriverOperation {
                kind: ErrorKind::Driver,
                operation: "firmware reported insufficient scratch",
                status: rocddi::NativeStatus {
                    domain: rocddi::NativeStatusDomain::Firmware,
                    code: 0x401,
                },
            });
        }
        Ok(())
    }

    pub(super) fn query_vm_fault(&self) -> Result<bool, Error> {
        self.vm_query_calls.fetch_add(1, Ordering::Relaxed);
        let code = self.vm_query_errno.load(Ordering::Relaxed);
        if code != 0 {
            return Err(injected_errno(
                ErrorKind::Driver,
                "injected VM query failure",
                code,
            ));
        }
        Ok(self.vm_fault.load(Ordering::Relaxed))
    }

    pub(super) fn destroy(&self) -> Result<(), Error> {
        self.destroy_calls.fetch_add(1, Ordering::Relaxed);
        if self.busy_destroy_once.swap(false, Ordering::AcqRel) {
            return Err(Error::Operation {
                kind: ErrorKind::Busy,
                detail: "native queue still has work",
            });
        }
        if self.removal_calls.load(Ordering::Relaxed) == 0
            && self.consumed.load(Ordering::Acquire) < self.producer.load(Ordering::Acquire)
        {
            return Err(Error::Operation {
                kind: ErrorKind::Busy,
                detail: "unconsumed queue publication",
            });
        }
        self.backing_live.store(false, Ordering::Release);
        if self.fail_destroy_once.swap(false, Ordering::AcqRel) {
            let errno = self.destroy_errno.load(Ordering::Relaxed);
            if errno != 0 {
                return Err(injected_errno(
                    ErrorKind::Busy,
                    "injected queue teardown",
                    u32::try_from(errno).unwrap(),
                ));
            }
            return Err(Error::Operation {
                kind: ErrorKind::Driver,
                detail: "injected failure after backing release",
            });
        }
        Ok(())
    }
}

struct Environment {
    queues: AtomicU64,
    epoch: AtomicU64,
}

impl Environment {
    fn new() -> Self {
        Self {
            queues: AtomicU64::new(1),
            epoch: AtomicU64::new(7),
        }
    }
}

fn fixture_queue(environment: &Environment) -> (Owned<Queue>, Arc<Fixture>) {
    let fixture = Arc::new(Fixture {
        consumed: AtomicU64::new(0),
        producer: AtomicU64::new(0),
        controls_readable: AtomicBool::new(true),
        error: AtomicU64::new(0),
        progress_calls: AtomicU64::new(0),
        destroy_calls: AtomicU64::new(0),
        fail_destroy_once: AtomicBool::new(false),
        busy_destroy_once: AtomicBool::new(false),
        destroy_errno: AtomicU64::new(0),
        backing_live: AtomicBool::new(true),
        retire_on_call: AtomicU64::new(u64::MAX),
        removal_calls: AtomicU64::new(0),
        fail_removal: AtomicBool::new(false),
        timestamps: AtomicBool::new(false),
        fail_reconfiguration: AtomicBool::new(false),
        firmware_error: AtomicBool::new(false),
        vm_fault: AtomicBool::new(false),
        vm_query_errno: AtomicU32::new(0),
        vm_query_calls: AtomicU64::new(0),
    });
    let id = amdf_queue_id_t { words: [11, 13] };
    let owner = Owned::new(Queue {
        native: NativeQueue::Fixture(fixture.clone()),
        scratch_service: None,
        host_allocator: Allocator::system(),
        device: ptr::NonNull::<Device>::dangling().as_ptr(),
        device_queues: &raw const environment.queues,
        device_reset_epoch: &raw const environment.epoch,
        info: amdf_user_queue_info_t {
            queue_id: id,
            reset_epoch: 7,
            command_type: AMDF_QUEUE_COMMAND_TYPE_GPU_AQL,
            format_version: 1,
            capabilities: AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER
                | AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER,
            ring_byte_length: 4096,
            ..Default::default()
        },
        host_mapping: amdf_user_queue_mapping_info_t {
            queue_id: id,
            queue_reset_epoch: 7,
            ring_address: 0x1000,
            ring_byte_length: 4096,
            read_index_address: 0x2000,
            write_index_address: 0x2008,
            doorbell_address: 0x3000,
            index_bits: 64,
            doorbell_bits: 64,
            ..Default::default()
        },
        device_mapping: Some(amdf_user_queue_mapping_info_t {
            producer_device_id: amdf_device_id_t { words: [7, 9] },
            queue_id: id,
            queue_reset_epoch: 7,
            producer_reset_epoch: 7,
            ring_address: 0x4000,
            ring_byte_length: 4096,
            read_index_address: 0x5000,
            write_index_address: 0x5008,
            doorbell_address: 0x6000,
            index_bits: 64,
            doorbell_bits: 64,
            ..Default::default()
        }),
        mappings: AtomicU64::new(0),
        destroying: AtomicBool::new(false),
        inactivation: None,
        terminal: AtomicU64::new(0),
        consumed: AtomicU64::new(0),
        producer: AtomicU64::new(0),
    })
    .unwrap();
    (owner, fixture)
}

fn structure_size<T>() -> u32 {
    u32::try_from(size_of::<T>()).unwrap()
}

fn status_output() -> amdf_user_queue_status_t {
    amdf_user_queue_status_t {
        r#type: AMDF_STRUCTURE_TYPE_USER_QUEUE_STATUS,
        structure_size: structure_size::<amdf_user_queue_status_t>(),
        state: 99,
        consumed_index: 0xface,
        producer_index: 0xbeef,
        ..Default::default()
    }
}

fn family(command: u32) -> amdf_queue_family_info_t {
    let pm4 = command == AMDF_QUEUE_COMMAND_TYPE_GPU_PM4;
    amdf_queue_family_info_t {
        command_type: command,
        publication_modes: AMDF_QUEUE_PUBLICATION_MODE_USER,
        format_version: 1,
        format_features: if pm4 {
            AMDF_GPU_PM4_FORMAT_FEATURE_ACQUIRE_MEM_GCR
        } else if command == AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA {
            AMDF_GPU_SDMA_FORMAT_FEATURE_USER_GCR | AMDF_GPU_SDMA_FORMAT_FEATURE_FENCE_SYSTEM
        } else {
            0
        },
        user_queue_capabilities: AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER
            | if pm4 {
                0
            } else {
                AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER
            },
        priority_capabilities: AMDF_QUEUE_PRIORITY_CAPABILITY_NORMAL,
        producer_modes: AMDF_QUEUE_PRODUCER_MODE_BIT_SINGLE,
        minimum_ring_byte_length: if pm4 { 4096 } else { 1024 },
        maximum_ring_byte_length: if pm4 { 4096 } else { 1 << 31 },
        ring_byte_length_alignment: if pm4 { 4096 } else { 1024 },
        ..Default::default()
    }
}

#[test]
fn descriptors_translate_priorities_and_reject_unsupported_options() {
    let sdma_family = family(AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
    let mut input = amdf_gpu_user_queue_create_info_t {
        priority: AMDF_QUEUE_PRIORITY_NORMAL,
        producer_mode: AMDF_QUEUE_PRODUCER_MODE_SINGLE,
        ..Default::default()
    };
    let desc = descriptor(&input, &sdma_family, None).unwrap();
    assert_eq!(desc.ring_size_bytes, DEFAULT_RING_BYTES);
    assert_eq!(desc.parameters, QueueParameters::Sdma);
    let pm4 = family(AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
    let pm4_desc = descriptor(&input, &pm4, None).unwrap();
    assert_eq!(pm4_desc.parameters, QueueParameters::Pm4);
    assert_eq!(pm4_desc.ring_size_bytes, 4096);
    input.required_capabilities = AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER;
    assert_eq!(descriptor(&input, &pm4, None), Err(UNSUPPORTED));
    assert!(
        descriptor(&input, &sdma_family, None)
            .unwrap()
            .device_producer
    );
    input.required_capabilities = 1 << 63;
    assert_eq!(descriptor(&input, &sdma_family, None), Err(UNSUPPORTED));
    input.required_capabilities = 0;
    input.producer_mode = AMDF_QUEUE_PRODUCER_MODE_MULTI;
    assert_eq!(descriptor(&input, &sdma_family, None), Err(UNSUPPORTED));
    input.producer_mode = AMDF_QUEUE_PRODUCER_MODE_SINGLE;
    input.priority = AMDF_QUEUE_PRIORITY_LOW;
    assert_eq!(descriptor(&input, &sdma_family, None), Err(UNSUPPORTED));
    input.priority = AMDF_QUEUE_PRIORITY_NORMAL;
    input.ring_byte_length = 1536;
    assert_eq!(descriptor(&input, &sdma_family, None), Err(INVALID));
    input.ring_byte_length = 512;
    assert_eq!(descriptor(&input, &sdma_family, None), Err(RANGE));

    let aql = amdf_queue_family_info_t {
        command_type: AMDF_QUEUE_COMMAND_TYPE_GPU_AQL,
        publication_modes: AMDF_QUEUE_PUBLICATION_MODE_USER,
        priority_capabilities: AMDF_QUEUE_PRIORITY_CAPABILITY_LOW
            | AMDF_QUEUE_PRIORITY_CAPABILITY_NORMAL
            | AMDF_QUEUE_PRIORITY_CAPABILITY_HIGH,
        producer_modes: AMDF_QUEUE_PRODUCER_MODE_BIT_SINGLE,
        minimum_ring_byte_length: 1024,
        maximum_ring_byte_length: 1 << 31,
        ring_byte_length_alignment: 1024,
        ..Default::default()
    };
    input.ring_byte_length = 0;
    input.priority = AMDF_QUEUE_PRIORITY_LOW;
    assert_eq!(
        descriptor(&input, &aql, None).unwrap().priority,
        QueuePriority::Low
    );
    input.priority = AMDF_QUEUE_PRIORITY_HIGH;
    assert_eq!(
        descriptor(&input, &aql, None).unwrap().priority,
        QueuePriority::High
    );
}

#[test]
fn scratch_descriptor_requires_an_all_zero_disable_or_complete_aql_request() {
    let device = ptr::NonNull::<Device>::dangling().as_ptr();
    let mut input = amdf_gpu_user_queue_create_info_t::default();
    let aql = amdf_queue_family_info_t {
        command_type: AMDF_QUEUE_COMMAND_TYPE_GPU_AQL,
        roles: AMDF_QUEUE_ROLE_COMPUTE,
        ..Default::default()
    };
    // SAFETY: Disabled and structurally incomplete descriptors return before
    // dereferencing the synthetic device pointer.
    unsafe {
        assert_eq!(
            scratch_descriptor(&input, &aql, device),
            Ok((None, ptr::null_mut()))
        );
        input.scratch.byte_length = 4096;
        assert!(matches!(
            scratch_descriptor(&input, &aql, device),
            Err(INVALID)
        ));
        input.scratch.memory = ptr::NonNull::<amdf_memory_t>::dangling().as_ptr();
        input.scratch.maximum_private_segment_byte_length = 16;
        input.scratch.maximum_wave_count = 4;
        let sdma = amdf_queue_family_info_t {
            command_type: AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA,
            roles: AMDF_QUEUE_ROLE_TRANSFER,
            ..Default::default()
        };
        assert!(matches!(
            scratch_descriptor(&input, &sdma, device),
            Err(UNSUPPORTED)
        ));
    }
}

fn native_transport() -> queue::QueueTransport {
    queue::QueueTransport {
        ring_host_address: 0x1000,
        ring_device_address: 0x1000,
        ring_size_bytes: 4096,
        aql_control: None,
        sdma_engine_id: None,
        read_index_host_address: 0x2000,
        read_index_device_address: 0x4000,
        write_index_host_address: 0x2008,
        write_index_device_address: 0x4008,
        read_index_width: QueueAccessWidth::Bits64,
        write_index_width: QueueAccessWidth::Bits64,
        index_unit_bytes: 64,
        read_index_wraps: false,
        doorbell_host_address: 0x3000,
        doorbell_device_address: Some(0x5000),
        doorbell_width: QueueAccessWidth::Bits64,
        host_publication: rocddi::device::gpu::queue::HostQueuePublication::Ordered64BitMmio,
    }
}

#[test]
fn transport_copies_advertised_family_fields_and_native_addresses() {
    let native = native_transport();
    let aql = family(AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
    let host = transport(
        native,
        aql.command_type,
        aql.format_version,
        aql.format_features,
        false,
    )
    .unwrap();
    assert_eq!(host.format_version, aql.format_version);
    assert_eq!(host.format_features, aql.format_features);
    assert_eq!(host.ring_address, native.ring_host_address as u64);
    assert_eq!(
        host.read_index_address,
        native.read_index_host_address as u64
    );
    assert_eq!(host.doorbell_address, native.doorbell_host_address as u64);
    let device = transport(
        native,
        aql.command_type,
        aql.format_version,
        aql.format_features,
        true,
    )
    .unwrap();
    assert_eq!(device.ring_address, native.ring_device_address);
    assert_eq!(device.read_index_address, native.read_index_device_address);
    assert_eq!(
        device.doorbell_address,
        native.doorbell_device_address.unwrap()
    );
}

#[test]
fn rollback_creation_reports_cleanup_failure() {
    let invalid = INTERNAL;

    let queues = AtomicU64::new(1);
    let mapped_error = std::cell::Cell::new(false);
    assert_eq!(
        rollback_creation_result(&queues, invalid, Ok(()), |_| {
            mapped_error.set(true);
            BUSY
        }),
        INTERNAL
    );
    assert!(!mapped_error.get());
    assert_eq!(queues.load(Ordering::Acquire), 0);

    let queues = AtomicU64::new(1);
    let failure = Error::Operation {
        kind: ErrorKind::Busy,
        detail: "injected rollback failure with live backing",
    };
    assert_eq!(
        rollback_creation_result(&queues, invalid, Err(failure), |error| {
            assert_eq!(error.kind(), ErrorKind::Busy);
            BUSY
        }),
        BUSY
    );
    assert_eq!(queues.load(Ordering::Acquire), 0);
}

#[test]
fn cached_queries_do_not_observe_native_loss_and_mapping_blocks_teardown() {
    #[repr(C)]
    struct Extended {
        info: amdf_user_queue_info_t,
        tail: [u8; 16],
    }
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    fixture.error.store(LOST, Ordering::Relaxed);
    let pointer = queue.into_raw().cast();
    let mut extended = Extended {
        info: amdf_user_queue_info_t {
            r#type: AMDF_STRUCTURE_TYPE_USER_QUEUE_INFO,
            structure_size: structure_size::<Extended>(),
            ..Default::default()
        },
        tail: [0xa5; 16],
    };
    let output = &mut extended.info;
    let mut mapping = ptr::null_mut();
    // SAFETY: These live handles and initialized output records have valid extents.
    unsafe {
        assert_eq!(info(pointer, ptr::from_mut(output)), 0);
        assert_eq!(output.structure_size, structure_size::<Extended>());
        assert_eq!(output.queue_id.words, [11, 13]);
        assert_eq!(output.format_features, 0);
        assert_eq!(
            output.capabilities,
            AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER | AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER
        );
        assert_eq!(extended.tail, [0xa5; 16]);
        assert_eq!(map(pointer, ptr::null_mut(), &raw mut mapping), 0);
        let mut mapped = amdf_user_queue_mapping_info_t {
            r#type: AMDF_STRUCTURE_TYPE_USER_QUEUE_MAPPING_INFO,
            structure_size: structure_size::<amdf_user_queue_mapping_info_t>(),
            ..Default::default()
        };
        assert_eq!(mapping_info(mapping, &raw mut mapped), 0);
        assert_eq!(mapped.queue_id.words, [11, 13]);
        assert_eq!(mapped.format_features, 0);
        assert_eq!(mapped.index_bits, 64);
        assert_eq!(mapped.doorbell_bits, 64);
        let mut device_mapping = ptr::null_mut();
        let producer = ptr::NonNull::<Device>::dangling().as_ptr().cast();
        assert_eq!(map(pointer, producer, &raw mut device_mapping), 0);
        assert_eq!(mapping_info(device_mapping, &raw mut mapped), 0);
        assert_eq!(mapped.producer_device_id.words, [7, 9]);
        assert_eq!(mapped.producer_reset_epoch, 7);
        assert_eq!(mapped.ring_address, 0x4000);
        assert_eq!(mapped.read_index_address, 0x5000);
        assert_eq!(mapped.write_index_address, 0x5008);
        assert_eq!(mapped.doorbell_address, 0x6000);
        assert_eq!(unmap(device_mapping), 0);
        assert_eq!(destroy(pointer), BUSY);
        assert_eq!(fixture.destroy_calls.load(Ordering::Relaxed), 0);
        assert_eq!(fixture.progress_calls.load(Ordering::Relaxed), 0);
        assert_eq!(fixture.vm_query_calls.load(Ordering::Relaxed), 0);
        // A mapping-only BUSY response must not begin teardown or revoke the
        // existing mapping. New mapping acquisition is still permitted.
        assert_eq!(mapping_info(mapping, &raw mut mapped), 0);
        let mut another_mapping = ptr::null_mut();
        assert_eq!(map(pointer, ptr::null_mut(), &raw mut another_mapping), 0);
        assert_eq!(unmap(another_mapping), 0);
        assert_eq!(unmap(mapping), 0);
        assert_eq!(destroy(pointer), 0);
    }
    assert_eq!(environment.queues.load(Ordering::Relaxed), 0);
}

unsafe extern "C" fn reject_allocation(
    _: *mut std::ffi::c_void,
    _: u64,
    _: u64,
) -> *mut std::ffi::c_void {
    ptr::null_mut()
}
unsafe extern "C" fn empty_free(_: *mut std::ffi::c_void, _: *mut std::ffi::c_void) {}

#[test]
fn failed_mapping_preserves_output_and_does_not_add_a_borrow() {
    let environment = Environment::new();
    // SAFETY: These stateless callbacks remain live and allocation always fails.
    let allocator = unsafe {
        Allocator::from_callbacks(ptr::null_mut(), Some(reject_allocation), Some(empty_free))
    }
    .unwrap();
    let (mut queue, _) = fixture_queue(&environment);
    queue.host_allocator = allocator;
    let pointer = queue.into_raw().cast();
    let sentinel = ptr::NonNull::<amdf_user_queue_mapping_t>::dangling().as_ptr();
    let mut mapping = sentinel;
    // SAFETY: The queue is live and mapping is valid writable pointer storage.
    unsafe {
        let producer = ptr::NonNull::<amdf_device_t>::dangling()
            .as_ptr()
            .cast::<u8>()
            .wrapping_add(1)
            .cast();
        assert_eq!(map(pointer, producer, &raw mut mapping), INVALID);
        assert_eq!(mapping, sentinel);
        assert_eq!(map(pointer, ptr::null_mut(), &raw mut mapping), EXHAUSTED);
        assert_eq!(mapping, sentinel);
        assert_eq!(destroy(pointer), 0);
    }
    assert_eq!(environment.queues.load(Ordering::Relaxed), 0);
}

#[test]
fn short_status_headers_and_native_errors_leave_outputs_unchanged() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    let pointer = queue.into_raw().cast();
    let mut output = status_output();
    output.structure_size = 8;
    // SAFETY: The declared short record is backed by a complete object; the
    // operation must reject its header before observing native state.
    unsafe { assert_eq!(status(pointer, &raw mut output), INVALID) };
    assert_eq!(output.consumed_index, 0xface);
    assert_eq!(fixture.progress_calls.load(Ordering::Relaxed), 0);
    output.structure_size = structure_size::<amdf_user_queue_status_t>();
    fixture.error.store(LOST, Ordering::Relaxed);
    // SAFETY: The live queue and fully admitted record remain valid.
    unsafe { assert_eq!(status(pointer, &raw mut output), LOST) };
    assert_eq!(output.state, 99);
    assert_eq!(output.consumed_index, 0xface);
    assert_eq!(output.producer_index, 0xbeef);
    assert_eq!(environment.epoch.load(Ordering::Relaxed), 8);
    fixture.error.store(INTERNAL, Ordering::Relaxed);
    // SAFETY: Terminal status is cached and must not re-observe the backend.
    unsafe { assert_eq!(status(pointer, &raw mut output), 0) };
    assert_eq!(output.state, AMDF_QUEUE_STATE_DEVICE_LOST);
    assert_eq!(output.terminal_status, LOST);
    assert_eq!(fixture.progress_calls.load(Ordering::Relaxed), 1);
    fixture.error.store(LOST, Ordering::Relaxed);
    // SAFETY: This fixture has no outstanding publication or mappings.
    unsafe { assert_eq!(destroy(pointer), 0) };
}

#[test]
fn first_terminal_failure_is_sticky_and_transient_errors_do_not_poison_the_queue() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    fixture.error.store(BUSY, Ordering::Relaxed);
    assert!(matches!(queue.sample(), Err(BUSY)));
    fixture.error.store(0, Ordering::Relaxed);
    assert_eq!(queue.sample().unwrap().state, AMDF_QUEUE_STATE_ACTIVE);
    fixture.error.store(INTERNAL, Ordering::Relaxed);
    assert!(matches!(queue.sample(), Err(INTERNAL)));
    fixture.error.store(LOST, Ordering::Relaxed);
    let status = queue.sample().unwrap();
    assert_eq!(status.state, AMDF_QUEUE_STATE_FAILED);
    assert_eq!(status.terminal_status, INTERNAL);
    assert_eq!(environment.epoch.load(Ordering::Relaxed), 7);
}

#[test]
fn vm_fault_takes_precedence_without_implying_reset_or_consumption() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    let pointer = queue.into_raw().cast();
    fixture.producer.store(8, Ordering::Relaxed);
    fixture.firmware_error.store(true, Ordering::Relaxed);
    fixture.vm_fault.store(true, Ordering::Relaxed);
    let mut sample = status_output();
    // SAFETY: The fixture is used exclusively and has no live producers.
    unsafe {
        assert_eq!(status(pointer, &raw mut sample), 0);
        assert_eq!(sample.state, AMDF_QUEUE_STATE_DEVICE_LOST);
        assert_eq!(sample.terminal_status, LOST);
        assert_eq!((sample.consumed_index, sample.producer_index), (0, 8));
        assert_eq!(environment.epoch.load(Ordering::Relaxed), 7);
        fixture.vm_query_errno.store(5, Ordering::Relaxed);
        assert_eq!(status(pointer, &raw mut sample), 0);
        assert_eq!(wait(pointer, 8, AMDF_TIMEOUT_INFINITE, 0), LOST);
        assert_eq!(destroy(pointer), BUSY);
        assert_eq!(inactivate(pointer), 0);
        assert_eq!(destroy(pointer), 0);
    }
    assert_eq!(fixture.vm_query_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn failed_vm_observation_leaves_output_and_queue_state_intact() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    let pointer = queue.into_raw().cast();
    let mut sample = status_output();
    let failure = (u64::from(AMDF_STATUS_DOMAIN_ERRNO) << 32) | 5;
    fixture.vm_query_errno.store(5, Ordering::Relaxed);
    // SAFETY: These exclusive calls use live handles and a valid output.
    unsafe {
        assert_eq!(status(pointer, &raw mut sample), failure);
        assert_eq!(sample.state, 99);
        assert_eq!(sample.consumed_index, 0xface);
        assert_eq!(sample.producer_index, 0xbeef);
        assert_eq!(wait(pointer, 0, 0, 0), failure);
        assert_eq!(fixture.progress_calls.load(Ordering::Relaxed), 0);
        fixture.vm_query_errno.store(0, Ordering::Relaxed);
        assert_eq!(status(pointer, &raw mut sample), 0);
        assert_eq!(sample.state, AMDF_QUEUE_STATE_ACTIVE);
        assert_eq!(sample.terminal_status, 0);
        assert_eq!(inactivate(pointer), 0);
        assert_eq!(destroy(pointer), 0);
    }
    assert_eq!(fixture.vm_query_calls.load(Ordering::Relaxed), 3);
}

#[test]
fn undrained_destroy_after_device_loss_is_a_mutation_free_busy_rejection() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    let pointer = queue.into_raw().cast();
    fixture.producer.store(8, Ordering::Relaxed);
    fixture.error.store(LOST, Ordering::Relaxed);
    // SAFETY: After BUSY the handle remains live for explicit retirement.
    unsafe {
        assert_eq!(destroy(pointer), BUSY);
        assert_eq!(environment.queues.load(Ordering::Relaxed), 1);
        assert_eq!(environment.epoch.load(Ordering::Relaxed), 7);
        assert_eq!(
            (*pointer.cast::<Queue>()).terminal.load(Ordering::Relaxed),
            0
        );
        assert!(fixture.backing_live.load(Ordering::Acquire));
        assert_eq!(inactivate(pointer), 0);
        assert_eq!(wait(pointer, 8, 0, 0), LOST);
        assert_eq!(destroy(pointer), 0);
    }
}

#[test]
fn unreadable_controls_after_loss_require_successful_inactivation() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    let pointer = queue.into_raw().cast();
    fixture.error.store(LOST, Ordering::Relaxed);
    fixture.controls_readable.store(false, Ordering::Release);
    // SAFETY: No producer remains. The unreadable control words cannot prove
    // consumption, so the rejected destruction leaves this queue live.
    unsafe {
        assert_eq!(destroy(pointer), BUSY);
        assert_eq!(fixture.destroy_calls.load(Ordering::Relaxed), 0);
        assert_eq!(environment.queues.load(Ordering::Relaxed), 1);
        assert_eq!(environment.epoch.load(Ordering::Relaxed), 7);
        assert_eq!(inactivate(pointer), 0);
        assert_eq!(destroy(pointer), 0);
    }
    assert_eq!(environment.queues.load(Ordering::Relaxed), 0);
}

#[test]
fn firmware_failure_survives_consumption_and_inactivation() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    let pointer = queue.into_raw().cast();
    fixture.consumed.store(2, Ordering::Relaxed);
    fixture.producer.store(2, Ordering::Relaxed);
    fixture.firmware_error.store(true, Ordering::Relaxed);
    let failure = (u64::from(AMDF_STATUS_DOMAIN_FIRMWARE) << 32) | 0x401;
    let mut sample = status_output();
    // SAFETY: The fixture is used exclusively and has no producers.
    unsafe {
        assert_eq!(status(pointer, &raw mut sample), 0);
        assert_eq!(sample.consumed_index, 2);
        assert_eq!(sample.terminal_status, failure);
        assert_eq!(inactivate(pointer), 0);
        assert_eq!(wait(pointer, 2, 0, 0), failure);
        assert_eq!(destroy(pointer), 0);
    }
}

#[test]
fn zero_timeout_observes_once_and_wait_uses_a_single_deadline() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    fixture.producer.store(4, Ordering::Release);
    assert_eq!(
        wait_consumed(&queue, 4, 0, u64::MAX, Instant::now()),
        Err(DEADLINE)
    );
    assert_eq!(fixture.progress_calls.load(Ordering::Relaxed), 1);
    assert_eq!(wait_consumed(&queue, 5, 0, 0, Instant::now()), Err(RANGE));
    let expired = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
    assert_eq!(
        wait_consumed(&queue, 4, 10, u64::MAX, expired),
        Err(DEADLINE)
    );
    fixture.retire_on_call.store(5, Ordering::Relaxed);
    assert_eq!(
        wait_consumed(&queue, 4, AMDF_TIMEOUT_INFINITE, 0, Instant::now()),
        Ok(())
    );
    assert_eq!(fixture.progress_calls.load(Ordering::Relaxed), 5);
}

#[test]
fn unconsumed_queue_teardown_is_retryable_and_keeps_the_parent_borrow() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    fixture.producer.store(1, Ordering::Release);
    let pointer = queue.into_raw().cast();
    // SAFETY: Destruction failure leaves this handle live for the retry.
    unsafe { assert_eq!(destroy(pointer), BUSY) };
    assert_eq!(environment.queues.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.destroy_calls.load(Ordering::Relaxed), 0);
    let mut mapping = ptr::null_mut();
    // SAFETY: Work preflight rejected teardown without revoking the transport.
    unsafe {
        assert_eq!(map(pointer, ptr::null_mut(), &raw mut mapping), 0);
        assert_eq!(wait(pointer, 1, 0, 0), DEADLINE);
        assert_eq!(unmap(mapping), 0);
    }
    fixture.consumed.store(1, Ordering::Release);
    // SAFETY: All publication is now consumed and no mappings remain.
    unsafe { assert_eq!(destroy(pointer), 0) };
    assert_eq!(environment.queues.load(Ordering::Relaxed), 0);
}

#[test]
fn native_work_busy_keeps_the_queue_and_parent_borrow_for_retry() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    fixture.busy_destroy_once.store(true, Ordering::Release);
    let pointer = queue.into_raw().cast();
    fixture.error.store(BUSY, Ordering::Relaxed);
    unsafe { assert_eq!(destroy(pointer), BUSY) };
    assert_eq!(environment.queues.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.destroy_calls.load(Ordering::Relaxed), 0);
    fixture.error.store(0, Ordering::Relaxed);
    // SAFETY: Native BUSY is a preflight rejection and leaves the handle live.
    unsafe { assert_eq!(destroy(pointer), BUSY) };
    assert_eq!(environment.queues.load(Ordering::Relaxed), 1);
    assert!(fixture.backing_live.load(Ordering::Acquire));
    let mut mapping = ptr::null_mut();
    // SAFETY: The rejected teardown keeps the public transport usable.
    unsafe {
        assert_eq!(map(pointer, ptr::null_mut(), &raw mut mapping), 0);
        assert_eq!(unmap(mapping), 0);
        assert_eq!(destroy(pointer), 0);
    }
    assert_eq!(environment.queues.load(Ordering::Relaxed), 0);
    assert_eq!(fixture.destroy_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn unmapping_a_peer_producer_releases_its_device_borrow() {
    let environment = Environment::new();
    let (queue, _) = fixture_queue(&environment);
    queue.mappings.store(1, Ordering::Release);
    let pointer = queue.into_raw().cast::<amdf_user_queue_t>();
    let producer_queues = AtomicU64::new(1);
    let mapping = Owned::new(Mapping {
        queue: pointer.cast(),
        producer_queues: Some(&raw const producer_queues),
        info: amdf_user_queue_mapping_info_t::default(),
    })
    .unwrap();
    // SAFETY: Both counted parents remain live until their mapping is removed.
    unsafe { assert_eq!(unmap(mapping.into_raw().cast()), 0) };
    assert_eq!(producer_queues.load(Ordering::Acquire), 0);
    // SAFETY: The queue has no remaining producer mapping or work.
    unsafe { assert_eq!(destroy(pointer), 0) };
    assert_eq!(environment.queues.load(Ordering::Acquire), 0);
}

#[test]
fn partial_native_teardown_consumes_handle_without_replaying_cleanup() {
    use std::ffi::c_void;

    unsafe extern "C" fn allocate(_: *mut c_void, size: u64, alignment: u64) -> *mut c_void {
        let Ok(size) = usize::try_from(size) else {
            return ptr::null_mut();
        };
        // malloc suffices for this fixture's metadata alignment.
        if alignment > 16 {
            return ptr::null_mut();
        }
        unsafe { libc::malloc(size) }
    }
    unsafe extern "C" fn free(count: *mut c_void, p: *mut c_void) {
        unsafe { (*count.cast::<AtomicU64>()).fetch_add(1, Ordering::Relaxed) };
        unsafe { libc::free(p) };
    }
    let mut freed = AtomicU64::new(0);
    // SAFETY: The callback pair is thread-safe and the counter outlives
    // the public handle. The native fixture uses its own allocator.
    let allocator =
        unsafe { Allocator::from_callbacks((&raw mut freed).cast(), Some(allocate), Some(free)) }
            .unwrap();
    let environment = Environment::new();
    let (queue, fixture) = allocator.with_scope(|| fixture_queue(&environment));
    fixture.fail_destroy_once.store(true, Ordering::Release);
    let pointer = queue.into_raw().cast();
    // SAFETY: No mappings or publications remain. The injected error occurs
    // after native backing was released but before cleanup completed.
    unsafe { assert_eq!(destroy(pointer), INTERNAL) };
    assert_eq!(freed.load(Ordering::Relaxed), 1);
    assert!(!fixture.backing_live.load(Ordering::Acquire));
    assert_eq!(fixture.destroy_calls.load(Ordering::Relaxed), 1);
    // The consumed pointer must never be queried or retried. Unreleased native
    // backing is retained, while the device no longer has a public child.
    assert_eq!(fixture.progress_calls.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.destroy_calls.load(Ordering::Relaxed), 1);
    assert_eq!(environment.queues.load(Ordering::Relaxed), 0);
}

#[test]
fn scheduling_capabilities_require_matching_native_geometry() {
    use rocddi::topology::{GpuInfo, GpuQueueCapabilities, GpuUserQueueCapabilities};
    let mut gpu = GpuInfo {
        gfx_major: 12,
        gfx_minor: 5,
        compute_unit_count: 32,
        xcc_count: 4,
        queues: GpuQueueCapabilities {
            aql: Some(GpuUserQueueCapabilities {
                cooperative: true,
                ..Default::default()
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(aql_capabilities(&gpu), 0);
    gpu.gc_ip = Some((12, 1, 0));
    assert_eq!(execution_resources(&gpu).compute_units_per_resource, 1);
    assert_eq!(
        aql_capabilities(&gpu),
        AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION
    );
    gpu.gfx_major = 9;
    assert_eq!(
        aql_capabilities(&gpu) & AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH,
        0
    );
    gpu.gc_ip = Some((9, 5, 0));
    assert_ne!(
        aql_capabilities(&gpu) & AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH,
        0
    );
}

#[test]
fn native_busy_after_teardown_begins_consumes_handle() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    fixture.fail_destroy_once.store(true, Ordering::Release);
    fixture.destroy_errno.store(16, Ordering::Release);
    let pointer = queue.into_raw().cast();
    let native_busy = (u64::from(AMDF_STATUS_DOMAIN_ERRNO) << 32) | 16;
    // SAFETY: The native failure occurs after the mutation-free preflight.
    unsafe {
        assert_eq!(destroy(pointer), native_busy);
    }
    assert_eq!(fixture.progress_calls.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.destroy_calls.load(Ordering::Relaxed), 1);
    assert_eq!(environment.queues.load(Ordering::Relaxed), 0);
}

#[test]
fn successful_inactivation_aborts_without_consuming_or_releasing_mappings() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    let pointer = queue.into_raw().cast();
    let mut mapped = ptr::null_mut();
    let mut info = amdf_user_queue_mapping_info_t {
        r#type: AMDF_STRUCTURE_TYPE_USER_QUEUE_MAPPING_INFO,
        structure_size: structure_size::<amdf_user_queue_mapping_info_t>(),
        ..Default::default()
    };
    let mut sample = status_output();
    // SAFETY: No producer or other host call uses this simulated queue.
    unsafe {
        assert_eq!(map(pointer, ptr::null_mut(), &raw mut mapped), 0);
        assert_eq!(flush(mapped), UNSUPPORTED);
        fixture.producer.store(2, Ordering::Release);
        assert_eq!(inactivate(pointer), 0);
        assert_eq!(inactivate(pointer), 0);
        assert_eq!(fixture.removal_calls.load(Ordering::Relaxed), 1);
        assert_eq!(mapping_info(mapped, &raw mut info), 0);
        assert_eq!(info.ring_address, 0x1000);
        assert_eq!(status(pointer, &raw mut sample), 0);
        assert_eq!(sample.state, AMDF_QUEUE_STATE_FAILED);
        assert_eq!(sample.terminal_status, PRECONDITION);
        assert_eq!((sample.consumed_index, sample.producer_index), (0, 2));
        assert_eq!(wait(pointer, 2, 0, 0), PRECONDITION);
        let previous = mapped;
        assert_eq!(map(pointer, ptr::null_mut(), &raw mut mapped), PRECONDITION);
        assert_eq!(mapped, previous);
        assert_eq!(destroy(pointer), BUSY);
        assert!(fixture.backing_live.load(Ordering::Acquire));
        assert_eq!(unmap(mapped), 0);
        assert_eq!(destroy(pointer), 0);
    }
    assert!(!fixture.backing_live.load(Ordering::Acquire));
    assert_eq!(environment.queues.load(Ordering::Acquire), 0);
}

#[test]
fn failed_inactivation_keeps_pending_queue_live_until_consumed() {
    let environment = Environment::new();
    let (owner, fixture) = fixture_queue(&environment);
    let queue = owner.into_raw().cast();
    let mut mapping = ptr::null_mut();
    let mut sample = status_output();
    let native_busy = (u64::from(AMDF_STATUS_DOMAIN_ERRNO) << 32) | 16;
    let inactivate = crate::GPU_TABLES[5].user_queue_inactivate.unwrap();
    let destroy = crate::API.user_queue_destroy.unwrap();
    // SAFETY: The fixture simulates one publication and later consumption.
    // All calls are exclusive. API BUSY preserves the handle until the final
    // native error consumes it.
    unsafe {
        assert_eq!(map(queue, ptr::null_mut(), &raw mut mapping), 0);
        fixture.producer.store(1, Ordering::Release);
        fixture.fail_removal.store(true, Ordering::Release);
        assert_eq!(inactivate(queue), native_busy);
        assert_eq!(destroy(queue), BUSY);
        assert_eq!(unmap(mapping), 0);
        assert_eq!(destroy(queue), BUSY);
        assert_eq!(environment.queues.load(Ordering::Acquire), 1);
        assert_eq!(inactivate(queue), native_busy);
        assert_eq!(status(queue, &raw mut sample), 0);
        assert_eq!(sample.terminal_status, native_busy);
        assert_eq!((sample.consumed_index, sample.producer_index), (0, 1));
        fixture.consumed.store(1, Ordering::Release);
        assert_eq!(destroy(queue), native_busy);
    }
    assert_eq!(environment.queues.load(Ordering::Acquire), 0);
    assert_eq!(fixture.removal_calls.load(Ordering::Acquire), 1);
    assert_eq!(fixture.destroy_calls.load(Ordering::Acquire), 0);
    assert!(fixture.backing_live.load(Ordering::Acquire));
    assert_eq!(Arc::strong_count(&fixture), 2);
}

#[test]
fn failed_inactivation_preserves_execution_failure_and_never_retries_removal() {
    let environment = Environment::new();
    let (queue, fixture) = fixture_queue(&environment);
    let pointer = queue.into_raw().cast();
    fixture.producer.store(1, Ordering::Release);
    fixture.fail_removal.store(true, Ordering::Relaxed);
    environment.epoch.fetch_add(1, Ordering::AcqRel);
    let native_busy = (u64::from(AMDF_STATUS_DOMAIN_ERRNO) << 32) | 16;
    let mut sample = status_output();
    // SAFETY: These are exclusive calls on the same fixture until destroy.
    unsafe {
        assert_eq!(inactivate(pointer), native_busy);
        assert_eq!(inactivate(pointer), native_busy);
        assert_eq!(status(pointer, &raw mut sample), 0);
        assert_eq!(sample.state, AMDF_QUEUE_STATE_DEVICE_LOST);
        assert_eq!(sample.terminal_status, LOST);
        // Loss froze public status before the publication was sampled. The
        // cached equal indices must not authorize handle consumption.
        assert_eq!((sample.consumed_index, sample.producer_index), (0, 0));
        assert_eq!(destroy(pointer), BUSY);
        fixture.consumed.store(1, Ordering::Release);
        assert_eq!(destroy(pointer), native_busy);
    }
    assert!(fixture.backing_live.load(Ordering::Acquire));
    assert_eq!(fixture.removal_calls.load(Ordering::Relaxed), 1);
    assert_eq!(fixture.destroy_calls.load(Ordering::Relaxed), 0);
    assert_eq!(environment.queues.load(Ordering::Acquire), 0);
}

#[test]
fn timestamp_reconfiguration_failure_is_sticky_and_preserves_its_native_domain() {
    let environment = Environment::new();
    let (mut queue, fixture) = fixture_queue(&environment);
    queue.info.format_features = AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS;
    let pointer = queue.into_raw().cast();
    let native_error = (u64::from(AMDF_STATUS_DOMAIN_ERRNO) << 32) | 5;
    // SAFETY: The fixture is idle with no producers or other host users.
    unsafe {
        assert_eq!(set_dispatch_timestamps(pointer, 2), INVALID);
        assert_eq!(set_dispatch_timestamps(pointer, 1), 0);
        assert!(fixture.timestamps.load(Ordering::Relaxed));
        fixture.fail_reconfiguration.store(true, Ordering::Relaxed);
        assert_eq!(set_dispatch_timestamps(pointer, 0), native_error);
        fixture.fail_reconfiguration.store(false, Ordering::Relaxed);
        assert_eq!(set_dispatch_timestamps(pointer, 0), native_error);
        assert_eq!(inactivate(pointer), 0);
        assert_eq!(wait(pointer, 0, 0, 0), native_error);
        assert_eq!(destroy(pointer), 0);
    }
}

#[test]
fn unsupported_scratch_service_validates_the_short_prefix_without_publication() {
    let environment = Environment::new();
    let (queue, _) = fixture_queue(&environment);
    let pointer = queue.into_raw().cast();
    let mut request = amdf_gpu_aql_scratch_request_t {
        r#type: AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_REQUEST,
        structure_size: structure_size::<amdf_gpu_aql_scratch_request_t>() - 8,
        byte_length: 42,
        ..Default::default()
    };
    // SAFETY: The backing record covers both declared extents.
    unsafe {
        assert_eq!(query_scratch(pointer, &raw mut request), UNSUPPORTED);
        request.structure_size -= 1;
        assert_eq!(query_scratch(pointer, &raw mut request), INVALID);
        assert_eq!(request.byte_length, 42);
        assert_eq!(resume_scratch(pointer, ptr::null()), INVALID);
        assert_eq!(trim_scratch(pointer), UNSUPPORTED);
        assert_eq!(destroy(pointer), 0);
    }
}

#[test]
fn queue_extensions_reject_cycles_and_short_inputs_before_native_creation() {
    let mut selection = amdf_gpu_queue_execution_resource_selection_t {
        r#type: AMDF_STRUCTURE_TYPE_GPU_QUEUE_EXECUTION_RESOURCE_SELECTION,
        structure_size: structure_size::<amdf_gpu_queue_execution_resource_selection_t>(),
        ..Default::default()
    };
    let mut service = amdf_gpu_aql_scratch_service_info_t {
        r#type: AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_SERVICE_INFO,
        structure_size: structure_size::<amdf_gpu_aql_scratch_service_info_t>(),
        ..Default::default()
    };
    // SAFETY: Both records are backed by complete storage. The cycle must
    // be rejected on the second occurrence of either structure tag.
    unsafe {
        assert!(matches!(
            selection::extensions((&raw const selection).cast()),
            Ok(selection::Extensions {
                selection: Some(_),
                scratch_service: None
            })
        ));
        // Construct the back edge through the same pointer that selection
        // retains, keeping its borrow valid while traversing the cycle.
        let service_ptr = &raw mut service;
        selection.next = service_ptr.cast_const().cast();
        assert!(matches!(
            selection::extensions((&raw const selection).cast()),
            Ok(selection::Extensions {
                selection: Some(_),
                scratch_service: Some(_)
            })
        ));
        (*service_ptr).next = (&raw const selection).cast();
        assert!(matches!(
            selection::extensions((&raw const service).cast()),
            Err(INVALID)
        ));
        assert!(matches!(
            selection::extensions((&raw const selection).cast()),
            Err(INVALID)
        ));
        service.next = ptr::null();
        service.structure_size -= 1;
        assert!(matches!(
            selection::extensions((&raw const service).cast()),
            Err(INVALID)
        ));
    }
}

#[test]
fn resource_masks_enforce_pairing_group_minima_and_complete_selections() {
    let mut gpu = rocddi::topology::GpuInfo {
        gfx_major: 12,
        compute_unit_count: 36,
        xcc_count: 1,
        ..Default::default()
    };
    let mask = |gpu: &rocddi::topology::GpuInfo, ordinals: &[u32], required| {
        let selection = amdf_gpu_queue_execution_resource_selection_t {
            resource_count: u32::try_from(ordinals.len()).unwrap(),
            resource_ordinals: ordinals.as_ptr(),
            ..Default::default()
        };
        // SAFETY: The declared extent equals the live slice length.
        unsafe {
            selection::cu_mask(
                Some(&selection),
                AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION,
                required,
                gpu,
            )
        }
    };
    assert_eq!(
        mask(&gpu, &[0, 17], 0).unwrap().unwrap().as_slice(),
        &[3, 12]
    );
    assert!(matches!(mask(&gpu, &[17, 17], 0), Err(INVALID)));
    assert!(matches!(mask(&gpu, &[18], 0), Err(RANGE)));
    assert!(matches!(
        mask(&gpu, &[1], AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH),
        Err(UNSUPPORTED)
    ));
    gpu.gfx_major = 9;
    gpu.gfx_minor = 4;
    gpu.gfx_stepping = 2;
    gpu.xcc_count = 2;
    gpu.compute_unit_count = 4;
    assert!(matches!(mask(&gpu, &[0, 2], 0), Err(INVALID)));
    assert_eq!(mask(&gpu, &[1, 2], 0).unwrap().unwrap().as_slice(), &[6]);
    assert!(
        mask(
            &gpu,
            &[0, 1, 2, 3],
            AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH
        )
        .unwrap()
        .is_none()
    );
}
