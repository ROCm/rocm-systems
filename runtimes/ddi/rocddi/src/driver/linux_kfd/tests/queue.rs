// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Scripted KFD ownership tests use sparse files for real shared CPU mappings.
//! Native replies and errno are independent, so an error can model destruction
//! that already released an ID. No packets are submitted by these tests.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::super::memory;
use super::*;
use crate::session::DriverContextLifetime;
use std::sync::Arc;
fn shared<T>(value: T) -> Shared<T> {
    Shared::new(value).unwrap()
}
use crate::device::gpu::queue::{
    QueueProducerMode, QueueRingMemory, QueueTransportExpectation, SdmaEngineSelection,
};
use std::collections::{BTreeMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};

static FILE_ID: AtomicUsize = AtomicUsize::new(0);

#[test]
fn wrapping_index_snapshot_returns_a_stable_window() {
    let mut writes = [7_u64, 8, 8, 8].into_iter();
    let progress = sample_wrapping_indices(7, || writes.next().unwrap(), || 0).unwrap();
    assert_eq!(progress, (8, 8));
}

#[test]
fn pm4_expands_every_read_writeback_in_the_last_producer_window() {
    let capacity = u64::from(PM4_RING_SIZE / 4);
    for published in [capacity, capacity + 8, 3 * capacity - 8, 3 * capacity] {
        for lag in 0..capacity {
            let consumed = published - lag;
            let sample =
                sample_wrapping_indices(capacity - 1, || published, || consumed % capacity)
                    .unwrap();
            assert_eq!(sample, (consumed, published));
        }
    }
}

#[test]
fn wrapping_index_snapshot_stops_when_producer_never_pauses() {
    let mut write = 0_u64;
    let result = sample_wrapping_indices(
        7,
        || {
            write += 1;
            write
        },
        || 0,
    );
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::WouldBlock);
    assert_eq!(write, (MAX_WRAPPING_INDEX_SAMPLES * 2) as u64);
}

fn backing_file() -> File {
    let path = std::env::temp_dir().join(format!(
        "rocddi-queue-test-{}-{}",
        std::process::id(),
        FILE_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    std::fs::remove_file(path).unwrap();
    file.set_len(8 * 1024 * 1024).unwrap();
    file
}

fn native_node() -> sysfs::KfdNode {
    sysfs::KfdNode {
        debug: sysfs::KfdDebugProperties::default(),
        host_atomics: false,
        node: 1,
        gpu_id: 42,
        render_minor: Some(128),
        unique_id: Some(123),
        identity: [0; 16],
        queues: sysfs::KfdQueueProperties {
            gfx_target: 120_001,
            target_profile: crate::topology::GpuTargetProfile::Gfx1201,
            compute_units: 4,
            maximum_wave_count_per_compute_unit: 32,
            maximum_scratch_wave_count_per_compute_unit: 32,
            wavefront_size: 32,
            xcc_count: 1,
            shader_engine_count_per_xcc: 2,
            simd_arrays_per_engine: 2,
            local_data_share_byte_length: 65536,
            context_size: 65536,
            control_stack_size: 4096,
            sdma_engines: 2,
            sdma_xgmi_engines: 1,
            gws_count: 64,
            compute_queues: 4,
            sdma_qualified: true,
        },
        local_memory_bytes: 1 << 30,
        public_memory_bytes: 1 << 30,
    }
}

fn legacy_gfx942_node() -> sysfs::KfdNode {
    let mut native = native_node();
    native.queues = sysfs::KfdQueueProperties {
        gfx_target: 90402,
        target_profile: GpuTargetProfile::Gfx9,
        compute_units: 304,
        maximum_wave_count_per_compute_unit: 32,
        maximum_scratch_wave_count_per_compute_unit: 32,
        wavefront_size: 64,
        xcc_count: 8,
        shader_engine_count_per_xcc: 4,
        simd_arrays_per_engine: 1,
        local_data_share_byte_length: 65536,
        compute_queues: 24,
        ..Default::default()
    };
    native
}

#[test]
fn gfx942_missing_sizes_use_per_xcc_trap_save_layout() {
    let page_size = os_memory::page_size().unwrap();
    // ROCr's gfx942 formula gives the same per-XCC layout for SPX, DPX,
    // QPX and CPX nodes with 38 enabled CUs per XCC, and six-XCC APUs.
    for (xcc_count, total_size) in [
        (1, 23_252_992),
        (2, 46_505_984),
        (4, 93_011_968),
        (6, 139_517_952),
        (8, 186_019_840),
    ] {
        let mut native = legacy_gfx942_node();
        native.queues.xcc_count = xcc_count;
        native.queues.compute_units = 38 * xcc_count;
        assert!(!supports_pm4(&native));
        if page_size != 4096 {
            assert!(!supports_aql(&native));
            assert_eq!(
                Request::validate(&native, descriptor(aql(QueueProducerMode::Single)))
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Unsupported
            );
            continue;
        }
        assert!(supports_aql(&native));
        let request =
            Request::validate(&native, descriptor(aql(QueueProducerMode::Single))).unwrap();
        let compute = request.compute.as_ref().unwrap();
        assert_eq!(compute.context_size, 0x0162_1000);
        assert_eq!(compute.control_stack_size, 12288);
        assert_eq!(compute.debug_size, 48640);
        assert_eq!(compute.xcc_count, xcc_count);
        assert_eq!(compute.total_size, total_size);
        let reservation = os_memory::Reservation::new_aligned_host(
            usize::try_from(total_size).unwrap(),
            CWSR_ALIGNMENT,
            (0, isize::MAX as u64),
        )
        .unwrap();
        let address = reservation.address() as u64;
        let mut storage = QueueContext::Svm(reservation);
        let pointer_device_address = 0x1234_0000;
        initialize_queue_context(&mut storage, &request, compute, pointer_device_address).unwrap();
        let memory = File::open("/proc/self/mem").unwrap();
        for xcc in 0..xcc_count {
            let mut header = [0_u8; 40];
            memory
                .read_exact_at(&mut header, address + u64::from(xcc * compute.context_size))
                .unwrap();
            let mut expected = [0_u8; 40];
            expected[16..20]
                .copy_from_slice(&((xcc_count - xcc) * compute.context_size).to_ne_bytes());
            expected[20..24].copy_from_slice(&(48640 * xcc_count).to_ne_bytes());
            expected[24..32].copy_from_slice(
                &(pointer_device_address + AQL_ERROR_PAYLOAD as u64).to_ne_bytes(),
            );
            assert_eq!(header, expected);
        }
        storage.release().unwrap();
    }
}

#[test]
fn gfx942_legacy_stack_and_debugger_share_rocr_wave_cap() {
    let mut native = legacy_gfx942_node();
    native.queues.compute_units = 40;
    native.queues.xcc_count = 1;
    native.queues.shader_engine_count_per_xcc = 2;
    native.queues.simd_arrays_per_engine = 2;
    let compute = compute_storage(native.queues);
    if os_memory::page_size().unwrap() != 4096 {
        assert_eq!(compute.err().unwrap().kind(), ErrorKind::Unsupported);
        return;
    }
    let compute = compute.unwrap();
    assert_eq!(compute.control_stack_size, 8192);
    assert_eq!(compute.context_size, 0x0174_a000);
    assert_eq!(compute.debug_size, 16384);
    assert_eq!(compute.total_size, 24_436_736);
}

#[test]
fn reported_context_sizes_remain_authoritative() {
    let fixture = Fixture::new(true);
    let mut native = legacy_gfx942_node();
    native.queues.context_size = 65536;
    native.queues.control_stack_size = 4096;
    // Explicit kernel sizes do not depend on legacy register-file qualification.
    native.queues.local_data_share_byte_length = 128 * 1024;
    let compute = compute_storage(native.queues).unwrap();
    assert_eq!(compute.context_size, 65536);
    assert_eq!(compute.control_stack_size, 4096);
    assert_eq!(compute.debug_size, 48640);
    let page_size = os_memory::page_size().unwrap() as u64;
    assert_eq!(
        compute.total_size,
        913_408_u64.div_ceil(page_size) * page_size
    );
    for (context_size, control_stack_size) in [
        (0, 4096),
        (65536, 0),
        (65537, 4096),
        (65536, 4097),
        (4096, 8192),
    ] {
        native.queues.context_size = context_size;
        native.queues.control_stack_size = control_stack_size;
        assert!(!supports_aql(&native));
        assert!(Request::validate(&native, descriptor(aql(QueueProducerMode::Single))).is_err());
        assert!(
            create(
                fixture.vm.clone(),
                &native,
                descriptor(aql(QueueProducerMode::Single)),
                DriverContextLifetime::Process,
            )
            .is_err()
        );
    }
    assert_eq!(fixture.state.lock().unwrap().next_handle, 0);
    fixture.assert_released();
}

#[test]
fn legacy_context_rejects_unqualified_geometry_and_overflow_before_acquisition() {
    let fixture = Fixture::new(true);
    let base = legacy_gfx942_node().queues;
    for queues in [
        sysfs::KfdQueueProperties {
            gfx_target: 90500,
            ..base
        },
        sysfs::KfdQueueProperties {
            gfx_target: 90010,
            ..base
        },
        sysfs::KfdQueueProperties {
            gfx_target: 90403,
            ..base
        },
        sysfs::KfdQueueProperties {
            xcc_count: 0,
            ..base
        },
        sysfs::KfdQueueProperties {
            compute_units: 0,
            ..base
        },
        sysfs::KfdQueueProperties {
            compute_units: 303,
            ..base
        },
        sysfs::KfdQueueProperties {
            wavefront_size: 32,
            ..base
        },
        sysfs::KfdQueueProperties {
            maximum_wave_count_per_compute_unit: 0,
            ..base
        },
        sysfs::KfdQueueProperties {
            shader_engine_count_per_xcc: 0,
            ..base
        },
        sysfs::KfdQueueProperties {
            simd_arrays_per_engine: 0,
            ..base
        },
        sysfs::KfdQueueProperties {
            local_data_share_byte_length: 0,
            ..base
        },
        sysfs::KfdQueueProperties {
            local_data_share_byte_length: 131_072,
            ..base
        },
        sysfs::KfdQueueProperties {
            shader_engine_count_per_xcc: u32::MAX,
            ..base
        },
        sysfs::KfdQueueProperties {
            compute_units: u32::MAX - 7,
            ..base
        },
        sysfs::KfdQueueProperties {
            compute_units: 8000,
            xcc_count: 8000,
            ..base
        },
    ] {
        let mut native = legacy_gfx942_node();
        native.queues = queues;
        assert!(!supports_aql(&native), "{queues:?}");
        assert!(
            Request::validate(&native, descriptor(aql(QueueProducerMode::Single))).is_err(),
            "{queues:?}"
        );
        assert!(
            create(
                fixture.vm.clone(),
                &native,
                descriptor(aql(QueueProducerMode::Single)),
                DriverContextLifetime::Process,
            )
            .is_err(),
            "{queues:?}"
        );
    }
    assert_eq!(fixture.state.lock().unwrap().next_handle, 0);
    fixture.assert_released();
    assert!(!supports_aql(&sysfs::KfdNode {
        queues: sysfs::KfdQueueProperties {
            context_size: 0,
            control_stack_size: 0,
            ..native_node().queues
        },
        ..native_node()
    }));
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn user_sdma_engine_masks_follow_qualified_topology() {
    use super::super::{DeviceState, LinuxKfdDriver};
    use crate::driver::GpuKernelQueueOperations;

    let driver = LinuxKfdDriver::new();
    let kfd = shared(connection::Kfd::with_hook(
        File::open("/dev/null").unwrap(),
        Arc::new(|call| match call {
            connection::Call::DestroyEvent(_) => Ok(()),
            _ => panic!("engine enumeration must not issue KFD ioctls"),
        }),
    ));
    for (gfx_target, profile) in [
        (90_010, GpuTargetProfile::Gfx9),
        (100_300, GpuTargetProfile::Gfx10),
        (110_000, GpuTargetProfile::Gfx11),
        (0, GpuTargetProfile::Other),
    ] {
        for qualified in [false, true] {
            let mut native = native_node();
            native.queues.gfx_target = gfx_target;
            native.queues.target_profile = profile;
            native.queues.sdma_qualified = qualified;
            let device = DeviceState {
                vm: memory::queue_fixture(kfd.clone(), File::open("/dev/null").unwrap(), native),
                native,
                asic_family_id: 0,
                gpu_counter_frequency_hz: 0,
            };
            let result = driver.available_sdma_engines(&device);
            if qualified && profile != GpuTargetProfile::Other {
                assert_eq!(result.unwrap(), 0b11, "{profile:?}");
            } else {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::Unsupported);
            }
        }
    }
}

fn descriptor(parameters: QueueParameters) -> QueueRequest {
    QueueRequest {
        control_memory: crate::device::gpu::queue::QueueRingMemory::System,
        ring_size_bytes: 4096,
        parameters,
        priority: QueuePriority::Normal,
        device_producer: false,
    }
}

fn aql(producer_mode: QueueProducerMode) -> QueueParameters {
    QueueParameters::Aql {
        producer_mode,
        ring_memory: QueueRingMemory::System,
        global_work_sync: false,
        inactive_signal: None,
        error_event: None,
        scratch: None,
    }
}

fn gws_aql() -> QueueParameters {
    QueueParameters::Aql {
        producer_mode: QueueProducerMode::Multiple,
        ring_memory: QueueRingMemory::System,
        global_work_sync: true,
        inactive_signal: None,
        error_event: None,
        scratch: None,
    }
}

#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum RingBacking {
    #[default]
    Userptr,
    Gtt,
    Local,
}

#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum DeviceLoss {
    #[default]
    None,
    AfterCreate,
    Pending,
}

#[derive(Default)]
struct State {
    next_handle: u64,
    next_offset: u64,
    buffers: BTreeMap<u64, uapi::AllocMemory>,
    creates: usize,
    destroys: usize,
    frees: usize,
    live: bool,
    fail_allocation: Option<u64>,
    reject_userptr: bool,
    expected_ring_backing: RingBacking,
    create_errno: Option<i32>,
    destroy_errno: VecDeque<i32>,
    free_errno: VecDeque<i32>,
    doorbell_map_errno: Option<i32>,
    omit_doorbell_handle: bool,
    completed_on_map_error: u32,
    doorbell_unmap_errno: VecDeque<Option<i32>>,
    doorbell_maps: usize,
    doorbell_unmaps: usize,
    maps: Vec<(u64, u32)>,
    unmaps: Vec<(u64, u32)>,
    peer_map_errno: VecDeque<i32>,
    peer_unmap_errno: VecDeque<i32>,
    loss: DeviceLoss,
    expected_scratch: Option<QueueScratch>,
    expected_inactive_signal: Option<u64>,
    expected_error_event: Option<QueueErrorEvent>,
    expected_aql_queue_type: Option<u32>,
    expected_sdma_engine_id: Option<u32>,
    expected_priority: u32,
    gws_allocations: usize,
    gws_errno: Option<i32>,
    scratch_bases: usize,
    scratch_base_errno: Option<i32>,
    svm_attempts: usize,
    svm_errno: Option<i32>,
    svm_context: Option<(u64, u64)>,
    updates: Vec<uapi::UpdateQueue>,
    update_errno: VecDeque<Option<i32>>,
    cu_masks: Vec<(uapi::SetCuMask, Vec<u32>)>,
    wave_errno: Option<i32>,
    wave_stack_size: Option<u32>,
    wave_reads: usize,
}

struct Fixture {
    state: Arc<Mutex<State>>,
    contents: File,
    kfd: Shared<connection::Kfd>,
    vm: Shared<DeviceVm>,
}

impl Fixture {
    #[allow(
        clippy::too_many_lines,
        reason = "the hook checks acquisition and destruction against one observed state"
    )]
    fn new(doorbells_mappable: bool) -> Self {
        let state = Arc::new(Mutex::new(State::default()));
        let observed = state.clone();
        let render = backing_file();
        let contents = render.try_clone().unwrap();
        let observed_contents = contents.try_clone().unwrap();
        let process_memory = OpenOptions::new()
            .read(true)
            .write(true)
            .open("/proc/self/mem")
            .unwrap();
        let endpoint = if doorbells_mappable {
            backing_file()
        } else {
            File::open("/dev/null").unwrap()
        };
        let kfd = shared(connection::Kfd::with_hook(
            endpoint,
            Arc::new(move |call| {
                let mut state = observed.lock().unwrap();
                match call {
                    connection::Call::Wait(args, event) if event.event_id == 19 => {
                        if state.loss == DeviceLoss::Pending {
                            event.payload[0] = 0;
                            event.payload[1] = 1 | (42_u64 << 32);
                            args.result = uapi::WAIT_COMPLETE;
                        } else {
                            args.result = uapi::WAIT_TIMEOUT;
                        }
                    }
                    connection::Call::Wait(args, event) if event.event_id == 20 => {
                        args.result = uapi::WAIT_TIMEOUT;
                    }
                    connection::Call::ResetEvent(args) if args.event_id == 19 => {
                        state.loss = DeviceLoss::None;
                    }
                    connection::Call::DestroyEvent(_) => {}
                    connection::Call::SetScratchBackingVa(args) => {
                        assert_eq!(args.gpu_id, 42);
                        assert_ne!(args.va_address, 0);
                        assert_eq!(args.pad, 0);
                        state.scratch_bases += 1;
                        if let Some(errno) = state.scratch_base_errno.take() {
                            return Err(io::Error::from_raw_os_error(errno));
                        }
                    }
                    connection::Call::Allocate(args) => {
                        let page = os_memory::page_size().unwrap() as u64;
                        if state.reject_userptr && args.flags & uapi::USERPTR != 0 {
                            return Err(io::Error::from_raw_os_error(errno::EOPNOTSUPP));
                        }
                        state.next_handle += 1;
                        if state.omit_doorbell_handle && args.flags & uapi::DOORBELL != 0 {
                            return Ok(());
                        }
                        if state.fail_allocation == Some(state.next_handle) {
                            return Err(io::Error::from_raw_os_error(errno::ENOMEM));
                        }
                        args.handle = state.next_handle;
                        args.mmap_offset = state.next_offset;
                        state.next_offset += args.size;
                        assert_eq!(args.va % page, 0);
                        assert_eq!(args.size % page, 0);
                        state.buffers.insert(args.handle, **args);
                    }
                    connection::Call::Map(args, devices) => {
                        let doorbell = state
                            .buffers
                            .get(&args.handle)
                            .is_some_and(|buffer| buffer.flags & uapi::DOORBELL != 0);
                        for device in *devices {
                            state.maps.push((args.handle, *device));
                        }
                        if doorbell {
                            state.doorbell_maps += 1;
                            if let Some(errno) = state.doorbell_map_errno {
                                args.success = state.completed_on_map_error;
                                return Err(io::Error::from_raw_os_error(errno));
                            }
                        } else if devices.contains(&43) {
                            if let Some(errno) = state.peer_map_errno.pop_front() {
                                args.success = state.completed_on_map_error;
                                return Err(io::Error::from_raw_os_error(errno));
                            }
                        }
                        args.success = args.count;
                    }
                    connection::Call::Unmap(args, devices) => {
                        let doorbell = state
                            .buffers
                            .get(&args.handle)
                            .is_some_and(|buffer| buffer.flags & uapi::DOORBELL != 0);
                        for device in *devices {
                            state.unmaps.push((args.handle, *device));
                        }
                        if doorbell {
                            state.doorbell_unmaps += 1;
                            if let Some(Some(errno)) = state.doorbell_unmap_errno.pop_front() {
                                return Err(io::Error::from_raw_os_error(errno));
                            }
                        } else if devices.contains(&43) {
                            if let Some(errno) = state.peer_unmap_errno.pop_front() {
                                return Err(io::Error::from_raw_os_error(errno));
                            }
                        }
                        args.success = args.count;
                    }
                    connection::Call::Free(args) => {
                        let doorbell = state
                            .buffers
                            .get(&args.handle)
                            .is_some_and(|buffer| buffer.flags & uapi::DOORBELL != 0);
                        if !doorbell {
                            assert!(
                                !state.live,
                                "released backing before native queue destruction"
                            );
                        }
                        state.frees += 1;
                        if let Some(errno) = state.free_errno.pop_front() {
                            return Err(io::Error::from_raw_os_error(errno));
                        }
                        assert!(state.buffers.remove(&args.handle).is_some());
                    }
                    connection::Call::Svm(args, attributes) => {
                        let page = os_memory::page_size().unwrap() as u64;
                        let flags = uapi::SVM_FLAG_HOST_ACCESS
                            | uapi::SVM_FLAG_GPU_EXECUTE
                            | uapi::SVM_FLAG_GPU_ALWAYS_MAPPED;
                        assert_eq!(args.start_address % CWSR_ALIGNMENT as u64, 0);
                        assert_eq!(args.size, 69_632_u64.div_ceil(page) * page);
                        assert_eq!(args.operation, uapi::SVM_OP_SET_ATTR);
                        assert_eq!(args.attribute_count, 6);
                        assert_eq!(
                            *attributes,
                            [
                                uapi::SvmAttribute {
                                    attribute_type: uapi::SVM_ATTR_PREFETCH_LOCATION,
                                    value: 42,
                                },
                                uapi::SvmAttribute {
                                    attribute_type: uapi::SVM_ATTR_PREFERRED_LOCATION,
                                    value: uapi::SVM_LOCATION_SYSTEM,
                                },
                                uapi::SvmAttribute {
                                    attribute_type: uapi::SVM_ATTR_CLEAR_FLAGS,
                                    value: !flags,
                                },
                                uapi::SvmAttribute {
                                    attribute_type: uapi::SVM_ATTR_SET_FLAGS,
                                    value: flags,
                                },
                                uapi::SvmAttribute {
                                    attribute_type: uapi::SVM_ATTR_ACCESS,
                                    value: 42,
                                },
                                uapi::SvmAttribute {
                                    attribute_type: uapi::SVM_ATTR_GRANULARITY,
                                    value: 0xff,
                                },
                            ]
                        );
                        state.svm_attempts += 1;
                        if let Some(errno) = state.svm_errno {
                            return Err(io::Error::from_raw_os_error(errno));
                        }
                        state.svm_context = Some((args.start_address, args.size));
                    }
                    connection::Call::CreateQueue(args) => {
                        let page = os_memory::page_size().unwrap() as u64;
                        state.creates += 1;
                        let expected_scratch = state.expected_scratch;
                        assert_eq!(args.gpu_id, 42);
                        assert!(matches!(args.queue_type, 0..=2 | 4));
                        if let Some(engine_id) = state.expected_sdma_engine_id {
                            assert_eq!(args.queue_type, 4);
                            assert_eq!(args.sdma_engine_id, engine_id);
                        } else {
                            assert_eq!(args.sdma_engine_id, 0);
                        }
                        assert_eq!(args.metadata_ring_size, 0);
                        assert_eq!(args.percentage, 100);
                        assert_eq!(args.priority, state.expected_priority);
                        if args.queue_type == 2 {
                            assert_eq!(state.scratch_bases, 1);
                        }
                        let at = |address| {
                            state
                                .buffers
                                .values()
                                .find(|buffer| {
                                    address >= buffer.va && address < buffer.va + buffer.size
                                })
                                .unwrap()
                        };
                        let ring = at(args.ring_address);
                        assert_eq!(ring.size, u64::from(args.ring_size).div_ceil(page) * page);
                        let expected_ring_flags =
                            match (args.queue_type, state.expected_ring_backing) {
                                (2, RingBacking::Userptr) => {
                                    uapi::USERPTR
                                        | uapi::WRITABLE
                                        | uapi::EXECUTABLE
                                        | uapi::COHERENT
                                        | uapi::UNCACHED
                                        | uapi::NO_SUBSTITUTE
                                }
                                (0..=2 | 4, RingBacking::Local) => {
                                    uapi::VRAM
                                        | uapi::PUBLIC
                                        | uapi::WRITABLE
                                        | uapi::EXECUTABLE
                                        | uapi::UNCACHED
                                        | uapi::NO_SUBSTITUTE
                                }
                                _ => {
                                    uapi::GTT
                                        | uapi::WRITABLE
                                        | uapi::EXECUTABLE
                                        | uapi::COHERENT
                                        | uapi::UNCACHED
                                        | uapi::NO_SUBSTITUTE
                                }
                            };
                        assert_eq!(ring.flags, expected_ring_flags);
                        let pointers = at(args.read_pointer);
                        assert_eq!(pointers.size, page);
                        let read_context = |address: u64, bytes: &mut [u8]| {
                            if state.svm_context.is_some_and(|(base, size)| {
                                address >= base
                                    && address
                                        .checked_add(bytes.len() as u64)
                                        .is_some_and(|end| end <= base + size)
                            }) {
                                process_memory.read_exact_at(bytes, address).unwrap();
                            } else {
                                let context = at(address);
                                assert_eq!(context.size, 69_632_u64.div_ceil(page) * page);
                                assert_eq!(
                                    context.flags,
                                    uapi::GTT
                                        | uapi::WRITABLE
                                        | uapi::EXECUTABLE
                                        | uapi::COHERENT
                                        | uapi::NO_SUBSTITUTE
                                        | uapi::UNCACHED
                                );
                                observed_contents
                                    .read_exact_at(bytes, context.mmap_offset)
                                    .unwrap();
                            }
                        };
                        if args.queue_type == 2 {
                            assert_eq!(args.read_pointer, pointers.va + AQL_READ_OFFSET as u64);
                            assert_eq!(args.write_pointer, pointers.va + AQL_WRITE_OFFSET as u64);
                            let mut read = [1; 8];
                            let mut write = [1; 8];
                            observed_contents
                                .read_exact_at(
                                    &mut read,
                                    pointers.mmap_offset + AQL_READ_OFFSET as u64,
                                )
                                .unwrap();
                            observed_contents
                                .read_exact_at(
                                    &mut write,
                                    pointers.mmap_offset + AQL_WRITE_OFFSET as u64,
                                )
                                .unwrap();
                            assert_eq!(read, [0; 8]);
                            assert_eq!(write, [0; 8]);
                            let mut offset = [0; 4];
                            observed_contents
                                .read_exact_at(
                                    &mut offset,
                                    pointers.mmap_offset
                                        + offset_of!(
                                            AqlControlLayout,
                                            read_dispatch_id_field_base_byte_offset
                                        ) as u64,
                                )
                                .unwrap();
                            assert_eq!(
                                u32::from_ne_bytes(offset),
                                u32::try_from(AQL_READ_OFFSET).unwrap()
                            );
                            let read_u32 = |offset| {
                                let mut value = [0; 4];
                                observed_contents
                                    .read_exact_at(&mut value, pointers.mmap_offset + offset as u64)
                                    .unwrap();
                                u32::from_ne_bytes(value)
                            };
                            let read_u64 = |offset| {
                                let mut value = [0; 8];
                                observed_contents
                                    .read_exact_at(&mut value, pointers.mmap_offset + offset as u64)
                                    .unwrap();
                                u64::from_ne_bytes(value)
                            };
                            assert_eq!(
                                read_u32(
                                    offset_of!(AqlControlLayout, queue_header)
                                        + offset_of!(AqlQueueHeader, queue_type)
                                ),
                                state.expected_aql_queue_type.unwrap()
                            );
                            assert_eq!(read_u32(offset_of!(AqlControlLayout, max_cu_id)), 3);
                            assert_eq!(read_u32(offset_of!(AqlControlLayout, max_wave_id)), 31);
                            assert_eq!(
                                read_u64(offset_of!(AqlControlLayout, queue_inactive_signal)),
                                state
                                    .expected_inactive_signal
                                    .unwrap_or(pointers.va + AQL_INACTIVE_SIGNAL as u64)
                            );
                            if state.expected_inactive_signal.is_none() {
                                assert_eq!(read_u64(AQL_INACTIVE_SIGNAL), 1);
                                assert_eq!(read_u64(AQL_INACTIVE_VALUE), 0);
                            }
                            assert_eq!(
                                read_u32(offset_of!(AqlControlLayout, queue_properties)),
                                1 << 1
                            );
                            assert_eq!(
                                read_u64(offset_of!(AqlControlLayout, scratch_max_use_index)),
                                u64::MAX
                            );
                            assert_eq!(
                                read_u64(offset_of!(AqlControlLayout, alt_scratch_max_use_index)),
                                u64::MAX
                            );
                            if let Some(scratch) = expected_scratch {
                                assert_eq!(
                                    read_u32(offset_of!(AqlControlLayout, compute_tmpring_size)),
                                    64 | ((scratch.maximum_private_segment_byte_length
                                        * scratch.lanes_per_wave
                                        / 256)
                                        << 12)
                                );
                                let resource =
                                    offset_of!(AqlControlLayout, scratch_resource_descriptor);
                                assert_eq!(
                                    read_u32(resource),
                                    u32::try_from(scratch.device_address).unwrap()
                                );
                                assert_eq!(
                                    read_u32(resource + 4),
                                    (u32::try_from(scratch.device_address >> 32).unwrap() & 0xffff)
                                        | (1 << 30)
                                );
                                assert_eq!(
                                    read_u32(resource + 8),
                                    u32::try_from(scratch.byte_length).unwrap()
                                );
                                assert_eq!(read_u32(resource + 12), 0x2081_4fac);
                                assert_eq!(
                                    read_u64(offset_of!(
                                        AqlControlLayout,
                                        scratch_backing_memory_location
                                    )),
                                    scratch.device_address
                                );
                                assert_eq!(
                                    read_u64(offset_of!(
                                        AqlControlLayout,
                                        scratch_backing_memory_byte_size
                                    )),
                                    0
                                );
                                assert_eq!(
                                    read_u32(offset_of!(
                                        AqlControlLayout,
                                        scratch_wave64_lane_byte_size
                                    )),
                                    scratch.maximum_private_segment_byte_length
                                        * scratch.lanes_per_wave
                                        / 64
                                );
                            } else {
                                assert_eq!(
                                    read_u32(offset_of!(AqlControlLayout, compute_tmpring_size)),
                                    0
                                );
                                let resource =
                                    offset_of!(AqlControlLayout, scratch_resource_descriptor);
                                assert_eq!(read_u32(resource), 0);
                                assert_eq!(read_u32(resource + 4), 1 << 30);
                                assert_eq!(read_u32(resource + 8), 0);
                                assert_eq!(read_u32(resource + 12), GFX12_SCRATCH_RESOURCE_WORD3);
                            }
                            for slot in 0..args.ring_size / 64 {
                                let mut header = [0; 2];
                                process_memory
                                    .read_exact_at(&mut header, ring.va + u64::from(slot) * 64)
                                    .unwrap();
                                assert_eq!(header, 1_u16.to_le_bytes());
                            }
                            assert_eq!(args.context_size, 65536);
                            assert_eq!(args.control_stack_size, 4096);
                            assert_eq!(args.eop_size, page);
                            assert_eq!(
                                at(args.eop_address).flags,
                                uapi::VRAM
                                    | uapi::WRITABLE
                                    | uapi::EXECUTABLE
                                    | uapi::NO_SUBSTITUTE
                            );
                            let mut header = [0; 40];
                            read_context(args.context_address, &mut header);
                            let mut expected = [0; 40];
                            expected[16..20].copy_from_slice(&65536_u32.to_ne_bytes());
                            expected[20..24].copy_from_slice(&4096_u32.to_ne_bytes());
                            if let Some(error_event) = state.expected_error_event {
                                expected[24..32]
                                    .copy_from_slice(&error_event.payload_address.to_ne_bytes());
                                expected[32..36].copy_from_slice(
                                    &u32::try_from(error_event.native_event_token)
                                        .unwrap()
                                        .to_ne_bytes(),
                                );
                            } else if state.expected_inactive_signal.is_none() {
                                expected[24..32].copy_from_slice(
                                    &(pointers.va + AQL_ERROR_PAYLOAD as u64).to_ne_bytes(),
                                );
                            }
                            assert_eq!(header, expected);
                        } else if args.queue_type == 0 {
                            let cache_line = u64::from(
                                crate::host::cache::CacheMaintenance::qualify(
                                    crate::host::cache::CachePolicy::WriteBack,
                                )
                                .unwrap()
                                .line_size_bytes()
                                .unwrap(),
                            );
                            assert_eq!(args.read_pointer, pointers.va + PM4_READ_OFFSET as u64);
                            assert_eq!(args.write_pointer, pointers.va + cache_line);
                            let mut read = [1; 8];
                            let mut write = [1; 8];
                            let mut error = [1; 8];
                            observed_contents
                                .read_exact_at(
                                    &mut read,
                                    pointers.mmap_offset + PM4_READ_OFFSET as u64,
                                )
                                .unwrap();
                            observed_contents
                                .read_exact_at(&mut write, pointers.mmap_offset + cache_line)
                                .unwrap();
                            observed_contents
                                .read_exact_at(&mut error, pointers.mmap_offset + 2 * cache_line)
                                .unwrap();
                            assert_eq!(read, [0; 8]);
                            assert_eq!(write, [0; 8]);
                            assert_eq!(error, [0; 8]);
                            assert_eq!(args.context_size, 65536);
                            assert_eq!(args.control_stack_size, 4096);
                            assert_eq!(args.eop_size, page);
                            let mut header = [0; 32];
                            read_context(args.context_address, &mut header);
                            let mut expected = [0; 32];
                            expected[16..20].copy_from_slice(&65536_u32.to_ne_bytes());
                            expected[20..24].copy_from_slice(&4096_u32.to_ne_bytes());
                            expected[24..32]
                                .copy_from_slice(&(pointers.va + 2 * cache_line).to_ne_bytes());
                            assert_eq!(header, expected);
                        } else {
                            assert_eq!(args.read_pointer, pointers.va + SDMA_READ_OFFSET as u64);
                            assert_eq!(args.write_pointer, pointers.va + SDMA_WRITE_OFFSET as u64);
                            let mut indices = [1; 16];
                            observed_contents
                                .read_exact_at(&mut indices, pointers.mmap_offset)
                                .unwrap();
                            assert_eq!(indices, [0; 16]);
                            assert_eq!(args.eop_address, 0);
                            assert_eq!(args.context_address, 0);
                        }
                        if let Some(errno) = state.create_errno {
                            state.live = errno == 14;
                            return Err(io::Error::from_raw_os_error(errno));
                        }
                        state.live = true;
                        if state.loss == DeviceLoss::AfterCreate {
                            state.loss = DeviceLoss::Pending;
                        }
                        args.queue_id = 0;
                        args.doorbell_offset = 24;
                    }
                    connection::Call::UpdateQueue(args) => {
                        assert!(state.live, "updated a queue after native destruction");
                        assert_eq!(args.queue_id, 0, "zero is a valid queue ID");
                        state.updates.push(**args);
                        if let Some(Some(errno)) = state.update_errno.pop_front() {
                            return Err(io::Error::from_raw_os_error(errno));
                        }
                    }
                    connection::Call::QueueWaveState(args) => {
                        assert!(state.live);
                        assert_eq!(args.queue_id, 0);
                        assert!(
                            state.updates.last().is_some_and(
                                |update| update.ring_size == 0 && update.percentage == 0
                            )
                        );
                        state.wave_reads += 1;
                        if let Some(errno) = state.wave_errno {
                            return Err(io::Error::from_raw_os_error(errno));
                        }
                        args.control_stack_used_size = state.wave_stack_size.unwrap_or(256);
                        args.save_area_used_size = 512;
                        process_memory
                            .write_all_at(&[0xA5; 16], args.control_stack_address)
                            .unwrap();
                    }
                    connection::Call::SetCuMask(args, mask) => {
                        assert!(state.live, "masked a queue after native destruction");
                        assert_eq!(args.queue_id, 0, "zero is a valid queue ID");
                        assert_eq!(args.count as usize, mask.len() * 32);
                        assert_eq!(args.mask, mask.as_ptr() as u64);
                        state.cu_masks.push((**args, mask.to_vec()));
                    }
                    connection::Call::AllocQueueGws(args) => {
                        assert!(state.live, "GWS requires a live native queue");
                        assert_eq!(args.queue_id, 0, "zero is a valid queue ID");
                        assert_eq!(args.num_gws, 1);
                        assert_eq!((args.first_gws, args.pad), (0, 0));
                        state.gws_allocations += 1;
                        if let Some(errno) = state.gws_errno {
                            return Err(io::Error::from_raw_os_error(errno));
                        }
                        args.first_gws = 0;
                    }
                    connection::Call::DestroyQueue(args) => {
                        assert_eq!(args.queue_id, 0, "zero is a valid queue ID");
                        assert!(
                            state.live,
                            "destroy replayed an ID that could have been reused"
                        );
                        assert_eq!(args.pad, 0);
                        state.destroys += 1;
                        if let Some(errno) = state.destroy_errno.pop_front() {
                            if matches!(errno, 5 | 62 | 14) {
                                state.live = false;
                            }
                            return Err(io::Error::from_raw_os_error(errno));
                        }
                        state.live = false;
                    }
                    _ => panic!("unexpected queue ioctl"),
                }
                Ok(())
            }),
        ));
        let vm = memory::queue_fixture(kfd.clone(), render, native_node());
        Self {
            state,
            contents,
            kfd,
            vm,
        }
    }

    fn create(&self, desc: QueueRequest) -> Result<Owned<KfdQueue>, Error> {
        self.create_with_lifetime(desc, DriverContextLifetime::Process)
    }

    fn create_with_lifetime(
        &self,
        desc: QueueRequest,
        lifetime: DriverContextLifetime,
    ) -> Result<Owned<KfdQueue>, Error> {
        let mut state = self.state.lock().unwrap();
        state.expected_ring_backing = match desc.parameters {
            QueueParameters::Aql {
                ring_memory: QueueRingMemory::HostVisibleLocal,
                ..
            }
            | QueueParameters::SdmaByEngine {
                ring_memory: QueueRingMemory::HostVisibleLocal,
                ..
            }
            | QueueParameters::Pm4Local
            | QueueParameters::SdmaLocal => RingBacking::Local,
            QueueParameters::Aql { .. } if lifetime == DriverContextLifetime::Process => {
                RingBacking::Userptr
            }
            _ => RingBacking::Gtt,
        };
        state.expected_aql_queue_type = match desc.parameters {
            QueueParameters::Aql {
                producer_mode: QueueProducerMode::Single,
                ..
            } => Some(1),
            QueueParameters::Aql {
                producer_mode: QueueProducerMode::Multiple,
                ..
            } => Some(0),
            QueueParameters::Pm4
            | QueueParameters::Pm4Local
            | QueueParameters::Sdma
            | QueueParameters::SdmaLocal
            | QueueParameters::SdmaByEngine { .. } => None,
        };
        state.expected_priority = match desc.priority {
            QueuePriority::Low => 0,
            QueuePriority::Normal => 7,
            QueuePriority::High => 15,
        };
        if let QueueParameters::Aql {
            inactive_signal,
            error_event,
            ..
        } = desc.parameters
        {
            state.expected_inactive_signal = inactive_signal;
            state.expected_error_event = error_event;
        }
        drop(state);
        let request = Request::validate(&native_node(), desc)?;
        KfdQueue::create(self.vm.clone(), &request, lifetime)
    }

    fn peer(&self) -> Shared<DeviceVm> {
        self.peer_with_range((0x10000, isize::MAX as u64))
    }

    fn peer_with_range(&self, bounds: (u64, u64)) -> Shared<DeviceVm> {
        let mut node = native_node();
        node.node = 2;
        node.gpu_id = 43;
        node.render_minor = Some(129);
        node.unique_id = Some(456);
        node.identity[0] = 1;
        memory::queue_fixture_with_range(self.kfd.clone(), backing_file(), node, bounds)
    }

    fn assert_released(&self) {
        let state = self.state.lock().unwrap();
        assert!(!state.live);
        assert!(state.buffers.is_empty());
    }

    fn read_aql_u32(&self, queue: &KfdQueue, offset: usize) -> u32 {
        let base = queue.info.read_index_device_address - AQL_READ_OFFSET as u64;
        let file_offset = {
            let state = self.state.lock().unwrap();
            state
                .buffers
                .values()
                .find(|buffer| buffer.va == base)
                .unwrap()
                .mmap_offset
                + offset as u64
        };
        let mut bytes = [0; 4];
        self.contents
            .read_exact_at(&mut bytes, file_offset)
            .unwrap();
        u32::from_ne_bytes(bytes)
    }

    fn read_aql_u64(&self, queue: &KfdQueue, offset: usize) -> u64 {
        let base = queue.info.read_index_device_address - AQL_READ_OFFSET as u64;
        let file_offset = {
            let state = self.state.lock().unwrap();
            state
                .buffers
                .values()
                .find(|buffer| buffer.va == base)
                .unwrap()
                .mmap_offset
                + offset as u64
        };
        let mut bytes = [0; 8];
        self.contents
            .read_exact_at(&mut bytes, file_offset)
            .unwrap();
        u64::from_ne_bytes(bytes)
    }
}

#[test]
fn concurrent_queue_creation_enables_runtime_once_before_acquisition() {
    let enables = Arc::new(AtomicUsize::new(0));
    let allocations = Arc::new(AtomicUsize::new(0));
    let observed_enables = enables.clone();
    let observed_allocations = allocations.clone();
    let mut kfd = shared(connection::Kfd::with_hook(
        File::open("/dev/null").unwrap(),
        Arc::new(move |call| match call {
            connection::Call::RuntimeEnable(args) => {
                assert_eq!(args.r_debug, 0);
                assert_eq!(args.capabilities_mask, 0);
                if args.mode_mask == 1 {
                    observed_enables.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            }
            connection::Call::Wait(args, _) => {
                args.result = uapi::WAIT_TIMEOUT;
                Ok(())
            }
            connection::Call::Allocate(_) => {
                observed_allocations.fetch_add(1, Ordering::Relaxed);
                Err(io::Error::from_raw_os_error(errno::ENOMEM))
            }
            connection::Call::DestroyEvent(_) => Ok(()),
            _ => panic!("unexpected queue admission call"),
        }),
    ));
    let vm = memory::queue_fixture(kfd.clone(), File::open("/dev/null").unwrap(), native_node());
    let native = native_node();
    std::thread::scope(|scope| {
        let threads = (0..8)
            .map(|_| {
                let vm = vm.clone();
                scope.spawn(move || {
                    assert_eq!(
                        create(
                            vm,
                            &native,
                            descriptor(QueueParameters::Sdma),
                            DriverContextLifetime::Process
                        )
                        .err()
                        .unwrap()
                        .kind(),
                        ErrorKind::ResourceExhausted
                    );
                })
            })
            .collect::<Vec<_>>();
        for thread in threads {
            thread.join().unwrap();
        }
    });
    assert_eq!(enables.load(Ordering::Relaxed), 1);
    assert_eq!(allocations.load(Ordering::Relaxed), 8);
    drop(vm);
    Shared::get_mut(&mut kfd).unwrap().close().unwrap();
}

#[test]
fn runtime_enable_failure_prevents_queue_backing_acquisition() {
    let allocations = Arc::new(AtomicUsize::new(0));
    let observed = allocations.clone();
    let mut kfd = shared(connection::Kfd::with_hook(
        File::open("/dev/null").unwrap(),
        Arc::new(move |call| match call {
            connection::Call::RuntimeEnable(args) if args.mode_mask == 1 => {
                Err(io::Error::from_raw_os_error(errno::EIO))
            }
            connection::Call::RuntimeEnable(args) if args.mode_mask == 0 => Ok(()),
            connection::Call::Allocate(_) => {
                observed.fetch_add(1, Ordering::Relaxed);
                panic!("queue backing was acquired after runtime-enable failure")
            }
            connection::Call::DestroyEvent(_) => Ok(()),
            _ => panic!("unexpected queue admission call"),
        }),
    ));
    let vm = memory::queue_fixture(kfd.clone(), File::open("/dev/null").unwrap(), native_node());
    assert_eq!(
        create(
            vm.clone(),
            &native_node(),
            descriptor(QueueParameters::Sdma),
            DriverContextLifetime::Process,
        )
        .err()
        .unwrap()
        .native_status()
        .and_then(crate::NativeStatus::errno_code),
        Some(errno::EIO)
    );
    assert_eq!(allocations.load(Ordering::Relaxed), 0);
    drop(vm);
    Shared::get_mut(&mut kfd).unwrap().close().unwrap();
}

#[test]
fn all_formats_and_priorities_reach_native_queue_creation() {
    for (parameters, priority, unit, read_width, wraps) in [
        (
            QueueParameters::Pm4,
            QueuePriority::Normal,
            4,
            QueueAccessWidth::Bits64,
            true,
        ),
        (
            QueueParameters::Pm4Local,
            QueuePriority::Normal,
            4,
            QueueAccessWidth::Bits64,
            true,
        ),
        (
            QueueParameters::SdmaLocal,
            QueuePriority::Normal,
            1,
            QueueAccessWidth::Bits64,
            false,
        ),
        (
            aql(QueueProducerMode::Single),
            QueuePriority::Low,
            64,
            QueueAccessWidth::Bits64,
            false,
        ),
        (
            aql(QueueProducerMode::Single),
            QueuePriority::Normal,
            64,
            QueueAccessWidth::Bits64,
            false,
        ),
        (
            aql(QueueProducerMode::Single),
            QueuePriority::High,
            64,
            QueueAccessWidth::Bits64,
            false,
        ),
        (
            aql(QueueProducerMode::Multiple),
            QueuePriority::Normal,
            64,
            QueueAccessWidth::Bits64,
            false,
        ),
        (
            QueueParameters::Sdma,
            QueuePriority::Normal,
            1,
            QueueAccessWidth::Bits64,
            false,
        ),
    ] {
        if matches!(parameters, QueueParameters::Pm4 | QueueParameters::Pm4Local)
            && !supports_pm4(&native_node())
        {
            continue;
        }
        let fixture = Fixture::new(true);
        let mut desc = descriptor(parameters);
        desc.priority = priority;
        let mut queue = fixture.create(desc).unwrap();
        let info = queue.info().unwrap();
        assert!(info.valid_for(QueueTransportExpectation::new(desc)));
        assert_eq!(info.sdma_engine_id, None);
        assert_eq!(info.index_unit_bytes, unit);
        assert_eq!(info.read_index_width, read_width);
        assert_eq!(info.read_index_wraps, wraps);
        assert_eq!(info.write_index_width, QueueAccessWidth::Bits64);
        assert_eq!(info.doorbell_width, QueueAccessWidth::Bits64);
        assert_eq!(info.doorbell_host_address % 8, 0);
        assert_eq!(
            crate::test_support::allocation_counter::allocations(|| {
                for _ in 0..100 {
                    assert_eq!(queue.info().unwrap(), info);
                }
            }),
            0
        );
        queue.destroy().unwrap();
        queue.destroy().unwrap();
        assert!(queue.info().is_err());
        drop(queue);
        fixture.assert_released();
        assert_eq!(fixture.state.lock().unwrap().destroys, 1);
    }
}

#[test]
fn targeted_sdma_queues_select_and_report_general_and_xgmi_engines() {
    let fixture = Fixture::new(true);
    let any = descriptor(QueueParameters::SdmaByEngine {
        selection: SdmaEngineSelection::Any,
        ring_memory: QueueRingMemory::System,
    });
    for expected in [0, 1, 2, 0] {
        fixture.state.lock().unwrap().expected_sdma_engine_id = Some(expected);
        let mut queue = fixture.create(any).unwrap();
        assert_eq!(queue.info().unwrap().sdma_engine_id, Some(expected));
        queue.destroy().unwrap();
        fixture.assert_released();
    }
    fixture.state.lock().unwrap().expected_sdma_engine_id = Some(2);
    let mut queue = fixture
        .create(descriptor(QueueParameters::SdmaByEngine {
            selection: SdmaEngineSelection::Id(2),
            ring_memory: QueueRingMemory::System,
        }))
        .unwrap();
    assert_eq!(queue.info().unwrap().sdma_engine_id, Some(2));
    queue.destroy().unwrap();
    fixture.assert_released();
    assert_eq!(fixture.state.lock().unwrap().creates, 5);

    assert!(
        Request::validate(
            &native_node(),
            descriptor(QueueParameters::SdmaByEngine {
                selection: SdmaEngineSelection::Id(3),
                ring_memory: QueueRingMemory::System,
            }),
        )
        .is_err()
    );
    let mut invalid = native_node();
    invalid.queues.sdma_xgmi_engines = u32::MAX;
    assert!(Request::validate(&invalid, any).is_err());
}

#[test]
fn targeted_sdma_local_ring_is_mapped_and_released() {
    let desc = descriptor(QueueParameters::SdmaByEngine {
        selection: SdmaEngineSelection::Id(1),
        ring_memory: QueueRingMemory::HostVisibleLocal,
    });
    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().expected_sdma_engine_id = Some(1);
    let mut queue = fixture.create(desc).unwrap();
    let info = queue.info().unwrap();
    assert_ne!(info.ring_host_address, 0);
    assert_eq!(info.ring_host_address as u64, info.ring_device_address);
    queue.destroy().unwrap();
    drop(queue);
    fixture.assert_released();

    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().fail_allocation = Some(2);
    assert!(fixture.create(desc).is_err());
    fixture.assert_released();
    assert_eq!(fixture.state.lock().unwrap().creates, 0);

    let mut native = native_node();
    native.public_memory_bytes = 0;
    assert_eq!(
        Request::validate(&native, desc).err().unwrap().kind(),
        ErrorKind::Unsupported
    );
    native.queues.gfx_target = 120_000;
    native.queues.target_profile = crate::topology::GpuTargetProfile::Gfx1200;
    native.public_memory_bytes = 1 << 30;
    assert!(Request::validate(&native, desc).is_ok());
}

#[test]
fn targeted_sdma_queues_retain_backing_after_ambiguous_native_calls() {
    let desc = descriptor(QueueParameters::SdmaByEngine {
        selection: SdmaEngineSelection::Id(1),
        ring_memory: QueueRingMemory::System,
    });
    let fixture = Fixture::new(true);
    {
        let mut state = fixture.state.lock().unwrap();
        state.expected_sdma_engine_id = Some(1);
        state.create_errno = Some(errno::EFAULT);
    }
    assert_eq!(
        fixture.create(desc).err().unwrap().kind(),
        ErrorKind::DriverContract
    );
    let state = fixture.state.lock().unwrap();
    assert_eq!(state.creates, 1);
    assert_eq!(state.destroys, 0);
    assert_eq!(state.frees, 0);
    assert_eq!(state.buffers.len(), 3);
    drop(state);

    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().expected_sdma_engine_id = Some(1);
    let mut queue = fixture.create(desc).unwrap();
    fixture
        .state
        .lock()
        .unwrap()
        .destroy_errno
        .push_back(errno::EIO);
    assert!(queue.destroy().is_err());
    assert_eq!(
        queue.destroy().unwrap_err().kind(),
        ErrorKind::DriverContract
    );
    drop(queue);
    let state = fixture.state.lock().unwrap();
    assert_eq!(state.destroys, 1);
    assert_eq!(state.frees, 0);
    assert_eq!(state.buffers.len(), 3);
}

#[test]
fn dropping_a_live_queue_keeps_native_backing_for_process_teardown() {
    let fixture = Fixture::new(true);
    let queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
    drop(queue);

    let state = fixture.state.lock().unwrap();
    assert!(state.live);
    assert_eq!(state.destroys, 0);
    assert_eq!(state.frees, 0);
    assert_eq!(state.buffers.len(), 3);
}

#[test]
fn instance_aql_ring_uses_coherent_gtt_when_kfd_rejects_userptr() {
    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().reject_userptr = true;
    let mut queue = fixture
        .create_with_lifetime(
            descriptor(aql(QueueProducerMode::Single)),
            DriverContextLifetime::Session,
        )
        .unwrap();
    let info = queue.info().unwrap();
    assert_eq!(info.index_unit_bytes, 64);
    let control = info.aql_control.expect("AQL queue has a control view");
    assert_eq!(control.host_base() % control.alignment(), 0);
    assert_eq!(control.writable_prefix_bytes(), size_of::<AqlQueueHeader>());
    assert_eq!(control.byte_length(), size_of::<AqlControlLayout>());
    assert_eq!(
        control.read_index_host_address(),
        info.read_index_host_address
    );
    assert_eq!(
        control.write_index_host_address(),
        info.write_index_host_address
    );
    assert_eq!(
        control.properties_host_address(),
        control.host_base() + offset_of!(AqlControlLayout, queue_properties)
    );
    queue.destroy().unwrap();
    drop(queue);
    fixture.assert_released();
}

#[test]
fn gfx1201_host_visible_local_aql_ring_is_mapped_and_released() {
    let fixture = Fixture::new(true);
    let mut desc = descriptor(aql(QueueProducerMode::Single));
    if let QueueParameters::Aql { ring_memory, .. } = &mut desc.parameters {
        *ring_memory = QueueRingMemory::HostVisibleLocal;
    }
    let mut queue = fixture.create(desc).unwrap();
    let info = queue.info().unwrap();
    assert_ne!(info.ring_host_address, 0);
    assert_eq!(info.ring_host_address as u64, info.ring_device_address);
    queue.destroy().unwrap();
    drop(queue);
    fixture.assert_released();

    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().fail_allocation = Some(2);
    assert!(fixture.create(desc).is_err());
    fixture.assert_released();
    assert_eq!(fixture.state.lock().unwrap().creates, 0);
}

#[test]
fn host_visible_local_aql_ring_requires_sufficient_public_vram() {
    let mut desc = descriptor(aql(QueueProducerMode::Single));
    desc.ring_size_bytes = 1024;
    if let QueueParameters::Aql { ring_memory, .. } = &mut desc.parameters {
        *ring_memory = QueueRingMemory::HostVisibleLocal;
    }
    let mut native = native_node();
    native.public_memory_bytes = 0;
    assert_eq!(
        Request::validate(&native, desc).err().unwrap().kind(),
        ErrorKind::Unsupported
    );
    native.public_memory_bytes = 1024;
    assert_eq!(
        Request::validate(&native, desc).err().unwrap().kind(),
        ErrorKind::Unsupported
    );
    native.public_memory_bytes = os_memory::page_size().unwrap() as u64;
    assert!(Request::validate(&native, desc).is_ok());
    native.queues.gfx_target = 120_000;
    native.queues.target_profile = crate::topology::GpuTargetProfile::Gfx1200;
    assert!(Request::validate(&native, desc).is_ok());
}

#[test]
fn sdma_priority_updates_reject_unsupported_scheduling_before_native_mutation() {
    let fixture = Fixture::new(true);
    let mut queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
    for priority in [QueuePriority::Low, QueuePriority::High] {
        assert_eq!(
            queue.set_priority(priority).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
    }
    assert!(fixture.state.lock().unwrap().updates.is_empty());
    queue.set_priority(QueuePriority::Normal).unwrap();
    assert_eq!(fixture.state.lock().unwrap().updates[0].priority, 7);
    assert_eq!(
        queue.set_cu_mask(&[1]).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    assert!(fixture.state.lock().unwrap().cu_masks.is_empty());
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn queue_control_updates_forward_the_native_records() {
    let fixture = Fixture::new(true);
    let mut queue = fixture
        .create(descriptor(aql(QueueProducerMode::Single)))
        .unwrap();
    let info = queue.info().unwrap();

    queue.set_priority(QueuePriority::High).unwrap();
    let mask = [0x0000_0005, 0x8000_0000];
    queue.set_cu_mask(&mask).unwrap();
    queue.inactivate().unwrap();
    queue.inactivate().unwrap();
    assert_eq!(
        queue
            .set_priority(QueuePriority::Normal)
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        queue.enable_scratch_service(None).unwrap_err().kind(),
        ErrorKind::Unsupported
    );

    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.updates.len(), 2);
        let priority = state.updates[0];
        assert_eq!(priority.ring_address, info.ring_device_address);
        assert_eq!(priority.queue_id, 0);
        assert_eq!(priority.ring_size, 4096);
        assert_eq!(priority.percentage, 100);
        assert_eq!(priority.priority, 15);
        let inactive = state.updates[1];
        assert_eq!(inactive.ring_address, 0);
        assert_eq!(inactive.queue_id, 0);
        assert_eq!(inactive.ring_size, 0);
        assert_eq!(inactive.percentage, 0);
        assert_eq!(inactive.priority, 15);

        assert_eq!(state.cu_masks.len(), 1);
        assert_eq!(state.cu_masks[0].0.queue_id, 0);
        assert_eq!(state.cu_masks[0].0.count, 64);
        assert_eq!(state.cu_masks[0].1, mask);
    }

    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn inactive_queue_destruction_ignores_unmatched_indices() {
    let fixture = Fixture::new(true);
    let mut queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
    queue.backing[1]
        .as_mut()
        .unwrap()
        .write_bytes(SDMA_WRITE_OFFSET, &4096_u64.to_ne_bytes())
        .unwrap();
    assert_eq!(queue.progress().unwrap(), (0, 4096));

    queue.inactivate().unwrap();
    queue.destroy().unwrap();

    assert_eq!(fixture.state.lock().unwrap().destroys, 1);
    fixture.assert_released();
}

#[test]
fn execution_retirement_removes_a_busy_queue_and_flushes_only_the_private_page() {
    let fixture = Fixture::new(true);
    let mut queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
    queue.backing[1]
        .as_mut()
        .unwrap()
        .write_bytes(SDMA_WRITE_OFFSET, &4096_u64.to_ne_bytes())
        .unwrap();
    assert_eq!(queue.destroy().unwrap_err().kind(), ErrorKind::Busy);
    let trigger = queue.retirement_flush.as_ref().unwrap();
    assert!(trigger.host_address().is_err());
    let address = trigger.device_address(&fixture.vm).unwrap();
    let handle = {
        let state = fixture.state.lock().unwrap();
        state
            .buffers
            .values()
            .find(|bo| bo.va == address)
            .unwrap()
            .handle
    };

    queue.retire_execution().unwrap();
    queue.retire_execution().unwrap();
    assert!(queue.check().is_err());
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.destroys, 1);
        assert!(state.updates.is_empty());
        assert_eq!(state.unmaps, [(handle, 42)]);
        assert_eq!(state.frees, 1);
        assert_eq!(state.buffers.len(), 2);
    }
    queue.destroy().unwrap();
    assert_eq!(fixture.state.lock().unwrap().destroys, 1);
    fixture.assert_released();
}

#[test]
fn failed_execution_retirement_never_retries_removal_or_releases_transport() {
    for flush_failure in [false, true] {
        let fixture = Fixture::new(true);
        let mut queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
        queue.backing[1]
            .as_ref()
            .unwrap()
            .queue_word(queue.write_offset)
            .unwrap()
            .store(if flush_failure { 0 } else { 8 }, Ordering::Release);
        {
            let mut state = fixture.state.lock().unwrap();
            if flush_failure {
                state.free_errno.push_back(errno::EBUSY);
            } else {
                state.destroy_errno.push_back(errno::EBUSY);
            }
        }
        assert_eq!(
            queue.retire_execution().unwrap_err().kind(),
            ErrorKind::Busy
        );
        // Both removal and retirement-flush failures leave the control BO
        // mapped, even though ordinary progress queries must reject the ID.
        assert!(queue.progress().is_err());
        if !flush_failure {
            assert!(!queue.publication_consumed());
            queue.backing[1]
                .as_ref()
                .unwrap()
                .queue_word(queue.read_offset)
                .unwrap()
                .store(8, Ordering::Release);
        }
        assert!(queue.publication_consumed());
        assert!(queue.retire_execution().is_err());
        assert!(
            queue
                .destroy_with_retained_transport(&mut || {
                    panic!("callback must not run without proven retirement")
                })
                .is_err()
        );
        assert!(!queue.publication_consumed());
        drop(queue);
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.destroys, 1);
        assert_eq!(state.frees, usize::from(flush_failure));
        assert_eq!(state.buffers.len(), 3);
    }
}

#[test]
#[allow(unsafe_code)]
fn timestamps_reload_only_after_publication_and_preserve_other_properties() {
    let fixture = Fixture::new(true);
    let mut desc = descriptor(aql(QueueProducerMode::Single));
    desc.priority = QueuePriority::High;
    let mut queue = fixture.create(desc).unwrap();
    let info = queue.info().unwrap();
    let properties = info.aql_control.unwrap().properties_host_address() as *const u32;
    // SAFETY: The fake queue has no producers or native execution.
    unsafe {
        let original = properties.read_volatile();
        assert_eq!(original & AQL_DISPATCH_TIMESTAMPS, 0);
        queue.set_dispatch_timestamps(true).unwrap();
        assert_eq!(
            properties.read_volatile(),
            original | AQL_DISPATCH_TIMESTAMPS
        );
        let backing = queue.backing[1].as_mut().unwrap();
        backing
            .write_bytes(AQL_READ_OFFSET, &1_u64.to_ne_bytes())
            .unwrap();
        backing
            .write_bytes(AQL_WRITE_OFFSET, &1_u64.to_ne_bytes())
            .unwrap();
        queue.set_dispatch_timestamps(true).unwrap();
        assert!(fixture.state.lock().unwrap().updates.is_empty());
        queue.set_dispatch_timestamps(false).unwrap();
        assert_eq!(properties.read_volatile(), original);
    }
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.updates.len(), 2);
        assert_eq!(state.updates[0].percentage, 0);
        assert_eq!(state.updates[1].percentage, 100);
        assert!(state.updates.iter().all(|update| update.priority == 15
            && update.ring_address == info.ring_device_address
            && u64::from(update.ring_size) == info.ring_size_bytes));
    }
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
#[allow(unsafe_code)]
fn timestamp_reconfiguration_failures_block_replay_but_allow_removal() {
    for reconnect in [false, true] {
        let fixture = Fixture::new(true);
        let mut queue = fixture
            .create(descriptor(aql(QueueProducerMode::Single)))
            .unwrap();
        let backing = queue.backing[1].as_mut().unwrap();
        backing
            .write_bytes(AQL_READ_OFFSET, &1_u64.to_ne_bytes())
            .unwrap();
        backing
            .write_bytes(AQL_WRITE_OFFSET, &1_u64.to_ne_bytes())
            .unwrap();
        {
            let mut state = fixture.state.lock().unwrap();
            if reconnect {
                state.update_errno.push_back(None);
            }
            state.update_errno.push_back(Some(errno::EIO));
        }
        // SAFETY: The fake queue has no producers or native execution.
        unsafe {
            let error = queue.set_dispatch_timestamps(true).unwrap_err();
            assert_eq!(
                error.native_status().unwrap().errno_code(),
                Some(errno::EIO)
            );
            assert!(queue.set_dispatch_timestamps(false).is_err());
        }
        assert_eq!(
            fixture.state.lock().unwrap().updates.len(),
            1 + usize::from(reconnect)
        );
        assert!(queue.check().is_err());
        queue.retire_execution().unwrap();
        queue.destroy().unwrap();
        fixture.assert_released();
    }
}

#[test]
fn gfx1201_scratch_populates_the_firmware_queue_control_fields() {
    for lanes_per_wave in [32, 64] {
        let fixture = Fixture::new(true);
        let scratch = QueueScratch {
            device_address: 0x1234_0000,
            byte_length: u64::from(lanes_per_wave) * 16 * 128,
            maximum_private_segment_byte_length: 16,
            lanes_per_wave,
            maximum_wave_count: 128,
        };
        fixture.state.lock().unwrap().expected_scratch = Some(scratch);
        let desc = descriptor(QueueParameters::Aql {
            producer_mode: QueueProducerMode::Single,
            ring_memory: QueueRingMemory::System,
            global_work_sync: false,
            inactive_signal: None,
            error_event: None,
            scratch: Some(scratch),
        });
        let mut queue = fixture.create(desc).unwrap();
        queue.destroy().unwrap();
        fixture.assert_released();
    }
}

#[test]
fn gfx1201_queue_publishes_its_event_signals() {
    let fixture = Fixture::new(true);
    let desc = descriptor(QueueParameters::Aql {
        producer_mode: QueueProducerMode::Single,
        ring_memory: QueueRingMemory::System,
        global_work_sync: false,
        inactive_signal: Some(0x1234_5000),
        error_event: Some(QueueErrorEvent {
            payload_address: 0x1234_6008,
            native_event_token: 7,
        }),
        scratch: None,
    });
    let mut queue = fixture.create(desc).unwrap();
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn polled_aql_faults_remain_visible_when_ring_indices_match() {
    let fixture = Fixture::new(true);
    let mut queue = fixture
        .create(descriptor(aql(QueueProducerMode::Single)))
        .unwrap();
    queue.execution_status().unwrap();
    let backing = queue.backing[1].as_ref().unwrap();
    let inactive = backing.queue_word(AQL_INACTIVE_VALUE).unwrap();
    let payload = backing.queue_word(AQL_ERROR_PAYLOAD).unwrap();
    for (word, reason) in [(inactive, 0x401_u32), (payload, 1 << 3)] {
        word.store(u64::from(reason), Ordering::Release);
        assert_eq!(queue.progress().unwrap(), (0, 0));
        let status = queue
            .execution_status()
            .unwrap_err()
            .native_status()
            .unwrap();
        assert_eq!(status.domain, crate::NativeStatusDomain::Firmware);
        assert_eq!(status.code, reason);
    }
    payload.store(1 << 32, Ordering::Release);
    assert_eq!(
        queue.execution_status().unwrap_err().kind(),
        ErrorKind::DeviceLost
    );
    payload.store(1 << 63, Ordering::Release);
    assert_eq!(
        queue.execution_status().unwrap_err().kind(),
        ErrorKind::Internal
    );
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
#[allow(unsafe_code)]
fn caller_service_resumes_only_pure_cp_scratch_pauses() {
    let fixture = Fixture::new(true);
    let mut queue = fixture
        .create(descriptor(aql(QueueProducerMode::Single)))
        .unwrap();
    for incomplete in [(0, 42), (0x1234_5000, 0)] {
        assert_eq!(
            queue
                .enable_scratch_service(Some(incomplete))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
    let address = queue
        .enable_scratch_service(Some((0x1234_5000, 42)))
        .unwrap();
    assert!(queue.enable_scratch_service(None).is_err());
    assert!(queue.enable_async_scratch().is_err());
    assert!(queue.set_scratch(None).is_err());
    let backing = queue.backing[1].as_ref().unwrap();
    let word = |offset| backing.queue_word(offset).unwrap();
    let inactive = word(AQL_INACTIVE_VALUE);
    assert_eq!(inactive.as_ptr() as usize, address);
    assert_eq!(
        word(AQL_INACTIVE_SIGNAL + 16).load(Ordering::Acquire),
        0x1234_5000
    );
    assert_eq!(word(AQL_INACTIVE_SIGNAL + 24).load(Ordering::Acquire), 42);
    for reason in [1, 0x400, 0x401] {
        inactive.store(reason, Ordering::Release);
        queue.execution_status().unwrap();
    }
    word(AQL_ERROR_PAYLOAD).store(1, Ordering::Release);
    assert!(queue.execution_status().is_err());
    word(AQL_ERROR_PAYLOAD).store(0, Ordering::Release);
    inactive.store(0x403, Ordering::Release);
    assert_eq!(
        queue
            .execution_status()
            .unwrap_err()
            .native_status()
            .unwrap()
            .code,
        0x403
    );
    inactive.store(0x401, Ordering::Release);
    let scratch = QueueScratch {
        device_address: 0x1234_0000,
        byte_length: 64 * 1024,
        maximum_private_segment_byte_length: 16,
        lanes_per_wave: 32,
        maximum_wave_count: 128,
    };
    let invalid = QueueScratch {
        byte_length: 256,
        ..scratch
    };
    let location = offset_of!(AqlControlLayout, scratch_backing_memory_location);
    // SAFETY: The scripted queue has no producers or device execution.
    unsafe {
        let wave64 = QueueScratch {
            lanes_per_wave: 64,
            maximum_wave_count: 64,
            ..scratch
        };
        assert_eq!(
            queue
                .update_serviced_scratch(Some(wave64))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            queue.update_serviced_scratch(None).unwrap_err().kind(),
            ErrorKind::Busy
        );
        assert!(queue.update_serviced_scratch(Some(invalid)).is_err());
        assert_eq!(inactive.load(Ordering::Acquire), 0x401);
        assert_eq!(fixture.read_aql_u64(&queue, location), 0);
        queue.update_serviced_scratch(Some(scratch)).unwrap();
        assert_eq!(inactive.load(Ordering::Acquire), 0);
        assert_eq!(
            fixture.read_aql_u64(&queue, location),
            scratch.device_address
        );
        assert!(fixture.state.lock().unwrap().updates.is_empty());
        queue.update_serviced_scratch(None).unwrap();
        assert_eq!(fixture.read_aql_u64(&queue, location), 0);
        queue.update_serviced_scratch(None).unwrap();
        assert_eq!(fixture.state.lock().unwrap().updates.len(), 2);
        assert_eq!(
            word(AQL_INACTIVE_SIGNAL + 16).load(Ordering::Acquire),
            0x1234_5000
        );
    }
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
#[allow(unsafe_code)]
fn failed_scratch_disconnect_or_reconnect_cannot_be_replayed() {
    for reconnect in [false, true] {
        let fixture = Fixture::new(true);
        let mut queue = fixture
            .create(descriptor(aql(QueueProducerMode::Single)))
            .unwrap();
        queue
            .set_scratch(Some(QueueScratch {
                device_address: 0x1234_0000,
                byte_length: 64 * 1024,
                maximum_private_segment_byte_length: 16,
                lanes_per_wave: 32,
                maximum_wave_count: 128,
            }))
            .unwrap();
        queue.enable_scratch_service(None).unwrap();
        {
            let mut state = fixture.state.lock().unwrap();
            if reconnect {
                state.update_errno.push_back(None);
            }
            state.update_errno.push_back(Some(errno::EIO));
        }
        // SAFETY: The scripted queue has no producers or device execution.
        unsafe {
            assert!(queue.update_serviced_scratch(None).is_err());
            assert!(queue.update_serviced_scratch(None).is_err());
        }
        assert_eq!(
            fixture.state.lock().unwrap().updates.len(),
            1 + usize::from(reconnect)
        );
        queue.destroy().unwrap();
        fixture.assert_released();
    }
}

#[test]
fn gws_queue_allocates_before_publication_and_releases_with_native_queue() {
    let fixture = Fixture::new(true);
    let desc = descriptor(gws_aql());
    let mut queue = fixture.create(desc).unwrap();
    assert_eq!(fixture.state.lock().unwrap().gws_allocations, 1);
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn failed_gws_allocation_destroys_the_unpublished_queue() {
    let fixture = Fixture::new(true);
    let desc = descriptor(gws_aql());
    let mut unsupported = native_node();
    unsupported.queues.gws_count = 0;
    assert!(matches!(
        Request::validate(&unsupported, desc),
        Err(error) if error.kind() == ErrorKind::Unsupported
    ));
    fixture.state.lock().unwrap().gws_errno = Some(errno::EBUSY);
    assert!(fixture.create(desc).is_err());
    assert_eq!(fixture.state.lock().unwrap().gws_allocations, 1);
    fixture.assert_released();
}

#[test]
fn failed_gws_rollback_retains_native_backing() {
    let fixture = Fixture::new(true);
    {
        let mut state = fixture.state.lock().unwrap();
        state.gws_errno = Some(errno::EBUSY);
        state.destroy_errno.push_back(errno::EBUSY);
    }
    let desc = descriptor(gws_aql());
    assert!(matches!(
        fixture.create(desc),
        Err(Error::QueueBackingMayBeLive { .. })
    ));
    let state = fixture.state.lock().unwrap();
    assert!(state.live);
    assert_eq!(
        (state.gws_allocations, state.destroys, state.frees),
        (1, 1, 0)
    );
    assert!(!state.buffers.is_empty());
}

#[test]
fn stopped_gfx1201_queue_accepts_replacement_scratch_without_recreation() {
    let fixture = Fixture::new(true);
    let mut queue = fixture
        .create(descriptor(aql(QueueProducerMode::Single)))
        .unwrap();
    let scratch = QueueScratch {
        device_address: 0x1234_0000,
        byte_length: 64 * 1024,
        maximum_private_segment_byte_length: 16,
        lanes_per_wave: 32,
        maximum_wave_count: 128,
    };
    queue.set_scratch(Some(scratch)).unwrap();
    assert_eq!(fixture.state.lock().unwrap().creates, 1);
    assert_eq!(
        fixture.read_aql_u32(&queue, offset_of!(AqlControlLayout, compute_tmpring_size)),
        64 | (2 << 12)
    );
    assert_eq!(
        fixture.read_aql_u64(
            &queue,
            offset_of!(AqlControlLayout, scratch_backing_memory_location)
        ),
        scratch.device_address
    );
    assert_eq!(
        fixture.read_aql_u64(&queue, offset_of!(AqlControlLayout, scratch_max_use_index)),
        u64::MAX
    );
    assert_eq!(
        fixture.read_aql_u64(
            &queue,
            offset_of!(AqlControlLayout, alt_scratch_max_use_index)
        ),
        u64::MAX
    );
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn invalid_scratch_geometry_fails_before_native_acquisition() {
    let fixture = Fixture::new(true);
    let base = descriptor(aql(QueueProducerMode::Single));
    let scratch = QueueScratch {
        device_address: 0x1234_0000,
        byte_length: 64 * 1024,
        maximum_private_segment_byte_length: 16,
        lanes_per_wave: 32,
        maximum_wave_count: 128,
    };
    for invalid in [
        QueueScratch {
            lanes_per_wave: 16,
            ..scratch
        },
        QueueScratch {
            maximum_private_segment_byte_length: 0,
            ..scratch
        },
        QueueScratch {
            device_address: scratch.device_address + 1,
            ..scratch
        },
        QueueScratch {
            byte_length: scratch.byte_length - 1,
            ..scratch
        },
        QueueScratch {
            maximum_private_segment_byte_length: 7,
            ..scratch
        },
        QueueScratch {
            maximum_wave_count: 129,
            ..scratch
        },
    ] {
        assert!(
            Request::validate(
                &native_node(),
                QueueRequest {
                    control_memory: crate::device::gpu::queue::QueueRingMemory::System,
                    parameters: QueueParameters::Aql {
                        producer_mode: QueueProducerMode::Single,
                        ring_memory: QueueRingMemory::System,
                        global_work_sync: false,
                        inactive_signal: None,
                        error_event: None,
                        scratch: Some(invalid),
                    },
                    ..base
                }
            )
            .is_err()
        );
    }
    assert_eq!(fixture.state.lock().unwrap().next_handle, 0);
}

#[test]
fn unsupported_options_and_missing_context_sizes_fail_before_acquisition() {
    let fixture = Fixture::new(true);
    let base = descriptor(aql(QueueProducerMode::Single));
    for desc in [
        QueueRequest {
            control_memory: crate::device::gpu::queue::QueueRingMemory::System,
            ring_size_bytes: 512,
            ..base
        },
        QueueRequest {
            control_memory: crate::device::gpu::queue::QueueRingMemory::System,
            ring_size_bytes: 1 << 32,
            ..base
        },
        QueueRequest {
            control_memory: crate::device::gpu::queue::QueueRingMemory::System,
            ring_size_bytes: 1536,
            ..base
        },
        QueueRequest {
            control_memory: crate::device::gpu::queue::QueueRingMemory::System,
            parameters: QueueParameters::Sdma,
            priority: QueuePriority::High,
            ..base
        },
        QueueRequest {
            control_memory: crate::device::gpu::queue::QueueRingMemory::System,
            parameters: QueueParameters::Aql {
                producer_mode: QueueProducerMode::Single,
                ring_memory: QueueRingMemory::System,
                global_work_sync: false,
                inactive_signal: None,
                error_event: Some(QueueErrorEvent {
                    payload_address: 0x1000,
                    native_event_token: u64::from(u32::MAX) + 1,
                }),
                scratch: None,
            },
            ..base
        },
    ] {
        assert!(fixture.create(desc).is_err());
    }
    let mut native = native_node();
    native.queues.context_size = 0;
    assert!(Request::validate(&native, base).is_err());
    let sdma = descriptor(QueueParameters::Sdma);
    let mut native = native_node();
    native.queues.sdma_engines = 0;
    assert!(Request::validate(&native, sdma).is_err());
    let mut native = native_node();
    native.queues.sdma_qualified = false;
    assert!(Request::validate(&native, sdma).is_err());
    let pm4 = descriptor(QueueParameters::Pm4);
    for invalid in [
        QueueRequest {
            control_memory: crate::device::gpu::queue::QueueRingMemory::System,
            ring_size_bytes: 8192,
            ..pm4
        },
        QueueRequest {
            control_memory: crate::device::gpu::queue::QueueRingMemory::System,
            priority: QueuePriority::High,
            ..pm4
        },
        QueueRequest {
            control_memory: crate::device::gpu::queue::QueueRingMemory::System,
            device_producer: true,
            ..pm4
        },
    ] {
        assert!(Request::validate(&native_node(), invalid).is_err());
    }
    let mut native = native_node();
    native.queues.gfx_target = 120_002;
    native.queues.target_profile = crate::topology::GpuTargetProfile::Other;
    assert!(Request::validate(&native, pm4).is_err());
    assert_eq!(fixture.state.lock().unwrap().next_handle, 0);
}

#[test]
fn backing_and_create_failures_release_only_resources_that_were_acquired() {
    let desc = descriptor(aql(QueueProducerMode::Single));
    for failed in 1..=4 {
        let fixture = Fixture::new(true);
        fixture.state.lock().unwrap().fail_allocation = Some(failed);
        assert!(fixture.create(desc).is_err());
        fixture.assert_released();
        assert_eq!(fixture.state.lock().unwrap().creates, 0);
    }
    let fixture = Fixture::new(true);
    {
        let mut state = fixture.state.lock().unwrap();
        state.svm_errno = Some(errno::EOPNOTSUPP);
        state.fail_allocation = Some(4);
    }
    assert!(fixture.create(desc).is_err());
    fixture.assert_released();
    assert_eq!(fixture.state.lock().unwrap().creates, 0);

    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().create_errno = Some(errno::ENOMEM);
    assert!(fixture.create(desc).is_err());
    fixture.assert_released();
    assert_eq!(fixture.state.lock().unwrap().destroys, 0);

    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().create_errno = Some(errno::EFAULT);
    assert_eq!(
        fixture.create(desc).err().unwrap().kind(),
        ErrorKind::DriverContract
    );
    let state = fixture.state.lock().unwrap();
    assert_eq!(state.creates, 1);
    assert_eq!(state.destroys, 0);
    assert_eq!(state.frees, 0);
    assert_eq!(state.buffers.len(), 4);
}

#[test]
fn native_create_result_controls_frontend_dependency_lifetime() {
    struct ExternalBacking(Arc<AtomicUsize>);
    impl Drop for ExternalBacking {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }

    let desc = descriptor(aql(QueueProducerMode::Single));
    for (errno, expected_kind, expected_drops) in [
        (12, ErrorKind::ResourceExhausted, 1),
        (14, ErrorKind::DriverContract, 0),
    ] {
        let fixture = Fixture::new(true);
        fixture.state.lock().unwrap().create_errno = Some(errno);
        let drops = Arc::new(AtomicUsize::new(0));
        let result = crate::device::gpu::queue::retain_create_dependencies(
            || fixture.create(desc),
            ExternalBacking(drops.clone()),
        );
        assert_eq!(result.err().unwrap().kind(), expected_kind);
        assert_eq!(drops.load(Ordering::Acquire), expected_drops);
        assert_eq!(fixture.state.lock().unwrap().live, errno == 14);
    }

    let fixture = Fixture::new(true);
    let drops = Arc::new(AtomicUsize::new(0));
    let (mut queue, dependency) = crate::device::gpu::queue::retain_create_dependencies(
        || fixture.create(desc),
        ExternalBacking(drops.clone()),
    )
    .unwrap();
    assert_eq!(drops.load(Ordering::Acquire), 0);
    queue.destroy().unwrap();
    drop(queue);
    assert_eq!(drops.load(Ordering::Acquire), 0);
    drop(dependency);
    assert_eq!(drops.load(Ordering::Acquire), 1);
    fixture.assert_released();
}

#[test]
fn pre_create_scratch_failure_releases_new_external_backing() {
    struct ExternalBacking(Arc<AtomicUsize>);
    impl Drop for ExternalBacking {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }
    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().scratch_base_errno = Some(errno::EFAULT);
    let drops = Arc::new(AtomicUsize::new(0));
    let desc = descriptor(aql(QueueProducerMode::Single));
    for _ in 0..2 {
        let error = crate::device::gpu::queue::retain_create_dependencies(
            || fixture.create(desc),
            ExternalBacking(drops.clone()),
        )
        .err()
        .unwrap();
        assert!(!matches!(error, Error::QueueBackingMayBeLive { .. }));
    }
    assert_eq!(drops.load(Ordering::Acquire), 2);
    assert_eq!(fixture.state.lock().unwrap().creates, 0);
}

#[test]
fn native_create_unwind_retains_external_backing() {
    struct ExternalBacking(Arc<AtomicUsize>);
    impl Drop for ExternalBacking {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let result = std::panic::catch_unwind({
        let dependency = ExternalBacking(drops.clone());
        move || {
            let _ = crate::device::gpu::queue::retain_create_dependencies(
                || -> Result<(), Error> { panic!("injected native creation unwind") },
                dependency,
            );
        }
    });
    assert!(result.is_err());
    assert_eq!(drops.load(Ordering::Acquire), 0);
}

#[test]
fn unpublished_native_rollback_retains_external_backing_on_failure() {
    struct ExternalBacking(Arc<AtomicUsize>);
    impl Drop for ExternalBacking {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }

    let desc = descriptor(aql(QueueProducerMode::Single));
    for destroy_fails in [false, true] {
        let fixture = Fixture::new(true);
        let queue = fixture.create(desc).unwrap();
        if destroy_fails {
            fixture
                .state
                .lock()
                .unwrap()
                .destroy_errno
                .push_back(errno::EIO);
        }
        let drops = Arc::new(AtomicUsize::new(0));
        let result = crate::device::gpu::queue::abandon_unpublished(
            queue,
            ExternalBacking(drops.clone()),
            |queue| queue.destroy(),
        );
        if destroy_fails {
            assert_eq!(result.unwrap_err().kind(), ErrorKind::Driver);
            assert_eq!(drops.load(Ordering::Acquire), 0);
            let state = fixture.state.lock().unwrap();
            assert_eq!(state.destroys, 1);
            assert_eq!(state.frees, 0);
        } else {
            result.unwrap();
            assert_eq!(drops.load(Ordering::Acquire), 1);
            fixture.assert_released();
        }
    }
}

#[test]
fn unpublished_rollback_retains_both_owners_if_cleanup_unwinds() {
    struct DropProbe(Arc<AtomicUsize>);
    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let result = std::panic::catch_unwind({
        let queue = DropProbe(drops.clone());
        let external = DropProbe(drops.clone());
        move || {
            let _ = crate::device::gpu::queue::abandon_unpublished(queue, external, |_queue| {
                panic!("injected native cleanup unwind");
            });
        }
    });
    assert!(result.is_err());
    assert_eq!(drops.load(Ordering::Acquire), 0);
}

#[test]
fn compute_queue_falls_back_to_gtt_when_svm_registration_fails() {
    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().svm_errno = Some(errno::EOPNOTSUPP);
    let mut queue = fixture
        .create(descriptor(aql(QueueProducerMode::Single)))
        .unwrap();
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.svm_attempts, 1);
        assert_eq!(state.buffers.len(), 5);
    }
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn doorbell_mapping_failure_destroys_known_queue_before_releasing_backing() {
    for destroy_errno in [None, Some(errno::EBUSY)] {
        let fixture = Fixture::new(false);
        fixture
            .state
            .lock()
            .unwrap()
            .destroy_errno
            .extend(destroy_errno);
        let error = fixture
            .create(descriptor(aql(QueueProducerMode::Single)))
            .err()
            .unwrap();
        if destroy_errno.is_some() {
            assert_eq!(error.kind(), ErrorKind::DriverContract);
        }
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.destroys, 1);
        assert_eq!(
            state.buffers.len(),
            if destroy_errno.is_some() { 4 } else { 0 }
        );
        assert_eq!(state.live, destroy_errno.is_some());
    }
}

#[test]
fn loss_after_native_creation_releases_backing_only_after_confirmed_removal() {
    for destroy_fails in [false, true] {
        let fixture = Fixture::new(true);
        {
            let mut state = fixture.state.lock().unwrap();
            state.loss = DeviceLoss::AfterCreate;
            if destroy_fails {
                state.destroy_errno.push_back(errno::EBUSY);
            }
        }
        let error = fixture
            .create(descriptor(QueueParameters::Sdma))
            .err()
            .unwrap();
        let state = fixture.state.lock().unwrap();
        assert_eq!((state.creates, state.destroys), (1, 1));
        assert_eq!(state.live, destroy_fails);
        if destroy_fails {
            assert!(matches!(error, Error::QueueBackingMayBeLive { .. }));
            assert_eq!(state.frees, 0);
            assert!(!state.buffers.is_empty());
        } else {
            assert_eq!(error.kind(), ErrorKind::DeviceLost);
            assert!(state.buffers.is_empty());
        }
    }
}

#[test]
fn cleanup_resumes_without_replaying_a_released_native_id() {
    let fixture = Fixture::new(true);
    let mut queue = fixture
        .create(descriptor(aql(QueueProducerMode::Single)))
        .unwrap();
    fixture
        .state
        .lock()
        .unwrap()
        .destroy_errno
        .push_back(errno::EBUSY);
    assert_eq!(queue.destroy().unwrap_err().kind(), ErrorKind::Busy);
    assert!(queue.info().is_err());
    assert_eq!(
        queue.inactivate().unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        queue.retire_execution().unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(fixture.state.lock().unwrap().frees, 0);
    fixture
        .state
        .lock()
        .unwrap()
        .free_errno
        .push_back(errno::EBUSY);
    assert_eq!(queue.destroy().unwrap_err().kind(), ErrorKind::Busy);
    assert_eq!(fixture.state.lock().unwrap().destroys, 2);
    queue.destroy().unwrap();
    assert_eq!(fixture.state.lock().unwrap().destroys, 2);
    drop(queue);
    fixture.assert_released();
}

#[test]
fn ambiguous_destroy_errors_never_replay_ids_or_release_dependencies() {
    for errno in [5, 62, 14, 22] {
        let fixture = Fixture::new(true);
        let mut queue = fixture
            .create(descriptor(aql(QueueProducerMode::Single)))
            .unwrap();
        fixture.state.lock().unwrap().destroy_errno.push_back(errno);
        assert!(queue.destroy().is_err());
        assert_eq!(
            queue.destroy().unwrap_err().kind(),
            ErrorKind::DriverContract
        );
        assert!(queue.info().is_err());
        drop(queue);
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.destroys, 1);
        assert_eq!(state.frees, 0);
        assert_eq!(state.buffers.len(), 4);
    }
}

#[test]
fn vm_fault_query_is_separate_from_mapped_queue_observation() {
    use drm::TestCall::QueryVmFault;

    let fixture = Fixture::new(true);
    let mut queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
    drm::with_script([], || {
        assert_eq!(queue.progress().unwrap(), (0, 0));
        queue.execution_status().unwrap();
    });
    drm::with_script(
        [
            QueryVmFault(Err(errno::ENOTTY)),
            QueryVmFault(Err(errno::EINTR)),
            QueryVmFault(Ok(0)),
            QueryVmFault(Ok(0x80_0830)),
        ],
        || {
            for code in [errno::ENOTTY, errno::EINTR] {
                let failure = queue.query_vm_fault().unwrap_err();
                assert_eq!(failure.native_status().unwrap().errno_code(), Some(code));
            }
            assert!(!queue.query_vm_fault().unwrap());
            assert!(queue.query_vm_fault().unwrap());
        },
    );
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn reported_loss_rejects_transport_queries_without_preventing_cleanup() {
    for published in [0, 8] {
        let fixture = Fixture::new(true);
        let mut queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
        queue.backing[1]
            .as_ref()
            .unwrap()
            .queue_word(queue.write_offset)
            .unwrap()
            .store(published, Ordering::Release);
        fixture.state.lock().unwrap().loss = DeviceLoss::Pending;
        assert_eq!(queue.info().unwrap_err().kind(), ErrorKind::DeviceLost);
        assert_eq!(queue.progress().unwrap_err().kind(), ErrorKind::DeviceLost);
        assert_eq!(queue.publication_consumed(), published == 0);
        assert_eq!(
            queue.query_vm_fault().unwrap_err().kind(),
            ErrorKind::DeviceLost
        );
        if published != 0 {
            assert_eq!(queue.destroy().unwrap_err().kind(), ErrorKind::Busy);
            assert!(!queue.destroying);
            assert_eq!(fixture.state.lock().unwrap().destroys, 0);
            assert_eq!(fixture.state.lock().unwrap().frees, 0);
            queue.retire_execution().unwrap();
        }
        queue.destroy().unwrap();
        fixture.assert_released();
    }
}

#[test]
fn cleanup_after_loss_does_not_read_device_local_indices() {
    let fixture = Fixture::new(true);
    let mut native = native_node();
    native.host_atomics = true;
    let mut desc = descriptor(QueueParameters::Sdma);
    desc.control_memory = QueueRingMemory::HostVisibleLocal;
    let request = Request::validate(&native, desc).unwrap();
    fixture.state.lock().unwrap().expected_priority = request.priority;
    let mut queue =
        KfdQueue::create(fixture.vm.clone(), &request, DriverContextLifetime::Process).unwrap();
    fixture.state.lock().unwrap().loss = DeviceLoss::Pending;
    assert_eq!(queue.info().unwrap_err().kind(), ErrorKind::DeviceLost);
    // Matching initial indices cannot establish consumption after loss.
    assert!(!queue.publication_consumed());
    // Any attempt to sample the lost device's aperture will fail validation.
    queue.read_offset = usize::MAX;
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn doorbell_mapping_is_shared_and_rejects_replaced_or_misaligned_slices() {
    let fixture = Fixture::new(true);
    let base = fixture
        .vm
        .doorbells
        .addresses(&fixture.vm, 0, false)
        .unwrap()
        .host;
    assert_eq!(
        fixture
            .vm
            .doorbells
            .addresses(&fixture.vm, 8, false)
            .unwrap()
            .host,
        base + 8
    );
    assert_eq!(
        fixture
            .vm
            .doorbells
            .addresses(&fixture.vm, 16, false)
            .unwrap()
            .host,
        base + 16
    );
    assert!(
        fixture
            .vm
            .doorbells
            .addresses(&fixture.vm, 1, false)
            .is_err()
    );
    assert!(
        fixture
            .vm
            .doorbells
            .addresses(&fixture.vm, 8192, false)
            .is_err()
    );
}

#[test]
fn device_producer_maps_ring_indices_and_doorbell_into_the_queue_vm() {
    let mut fixture = Fixture::new(true);
    let mut host_queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
    assert_eq!(host_queue.info().unwrap().doorbell_device_address, None);
    host_queue.destroy().unwrap();
    drop(host_queue);
    let mut desc = descriptor(aql(QueueProducerMode::Single));
    desc.device_producer = true;
    let mut queue = fixture.create(desc).unwrap();
    let info = queue.info().unwrap();
    assert_eq!(info.ring_device_address, info.ring_host_address as u64);
    assert_eq!(
        info.read_index_device_address,
        info.read_index_host_address as u64
    );
    assert_eq!(
        info.write_index_device_address,
        info.write_index_host_address as u64
    );
    let doorbell = info.doorbell_device_address.unwrap();
    assert_eq!(doorbell, info.doorbell_host_address as u64);
    {
        let state = fixture.state.lock().unwrap();
        let backing = state
            .buffers
            .values()
            .find(|buffer| buffer.flags & uapi::DOORBELL != 0)
            .unwrap();
        assert_eq!(backing.va + 24, doorbell);
        assert_eq!(backing.size, DOORBELL_SLICE as u64);
        assert_eq!(
            backing.flags,
            uapi::DOORBELL | uapi::WRITABLE | uapi::COHERENT | uapi::NO_SUBSTITUTE
        );
        assert_eq!(state.doorbell_maps, 1);
    }
    queue.destroy().unwrap();
    drop(queue);
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    assert_eq!(fixture.state.lock().unwrap().doorbell_unmaps, 1);
    fixture.assert_released();
}

#[test]
fn peer_device_producer_maps_each_queue_resource_once_and_retains_the_vm() {
    let mut fixture = Fixture::new(true);
    let mut desc = descriptor(QueueParameters::Sdma);
    desc.device_producer = true;
    let mut queue = fixture.create(desc).unwrap();
    let mut peer = fixture.peer();
    let info = queue.map_device(peer.clone()).unwrap();
    assert_eq!(info.ring_device_address, queue.info.ring_device_address);
    assert_eq!(
        info.read_index_device_address,
        queue.info.read_index_device_address
    );
    assert_eq!(
        info.write_index_device_address,
        queue.info.write_index_device_address
    );
    assert_eq!(
        info.doorbell_device_address,
        queue.info.doorbell_device_address
    );
    assert_eq!(queue.map_device(peer.clone()).unwrap(), info);
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(
            state
                .maps
                .iter()
                .filter(|(_, gpu_id)| *gpu_id == 43)
                .count(),
            3
        );
    }
    queue.destroy().unwrap();
    drop(queue);
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(
            state
                .unmaps
                .iter()
                .filter(|(_, gpu_id)| *gpu_id == 43)
                .count(),
            2
        );
    }
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(
            state
                .unmaps
                .iter()
                .filter(|(_, gpu_id)| *gpu_id == 43)
                .count(),
            3
        );
    }
    Shared::get_mut(&mut peer).unwrap().close().unwrap();
    fixture.assert_released();
}

#[test]
fn session_closes_peer_doorbells_in_either_activation_order() {
    for owner_first in [true, false] {
        let fixture = Fixture::new(true);
        let peer = fixture.peer();
        let mut desc = descriptor(QueueParameters::Sdma);
        desc.device_producer = true;
        let mut queue = fixture
            .create_with_lifetime(desc, DriverContextLifetime::Session)
            .unwrap();
        queue.map_device(peer.clone()).unwrap();
        queue.destroy().unwrap();
        drop(queue);

        let mut bindings = memory::VmBindings::with_devices_for_test(if owner_first {
            vec![fixture.vm, peer]
        } else {
            vec![peer, fixture.vm]
        });
        bindings.shutdown().unwrap();
        assert!(bindings.is_empty_for_test());
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.doorbell_unmaps, 2);
        assert!(state.buffers.is_empty());
    }
}

#[test]
fn reciprocal_doorbells_preserve_external_owners_and_retry_only_unfinished_unmaps() {
    let fixture = Fixture::new(true);
    let peer = fixture.peer();
    for (source, target) in [(&fixture.vm, &peer), (&peer, &fixture.vm)] {
        source.doorbells.addresses(source, 24, true).unwrap();
        source
            .doorbells
            .peer_address(source, target.clone(), 24)
            .unwrap();
    }
    let external = peer.clone();
    let mut bindings = memory::VmBindings::with_devices_for_test(vec![fixture.vm, peer]);
    assert_eq!(
        bindings.shutdown().unwrap_err().kind(),
        ErrorKind::DriverContract
    );
    assert!(fixture.state.lock().unwrap().unmaps.is_empty());
    drop(external);

    fixture
        .state
        .lock()
        .unwrap()
        .doorbell_unmap_errno
        .extend([None, Some(errno::EBUSY)]);
    assert_eq!(
        bindings
            .shutdown()
            .unwrap_err()
            .native_status()
            .and_then(crate::NativeStatus::errno_code),
        Some(errno::EBUSY)
    );
    assert_eq!(fixture.state.lock().unwrap().frees, 0);
    bindings.shutdown().unwrap();
    let state = fixture.state.lock().unwrap();
    assert_eq!(state.unmaps, [(1, 43), (2, 42), (2, 42), (2, 43), (1, 42)]);
    assert!(state.buffers.is_empty());
}

#[test]
fn shutdown_retry_after_render_descriptor_consumption_skips_completed_cleanup() {
    let mut fixture = Fixture::new(true);
    fixture
        .vm
        .doorbells
        .addresses(&fixture.vm, 24, true)
        .unwrap();
    // A Linux close error leaves the same consumed descriptor and retired
    // doorbells as a successful close, but the registry still owns the VM.
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    assert!(fixture.vm.render().is_err());
    let mut bindings = memory::VmBindings::with_devices_for_test(vec![fixture.vm]);
    bindings.shutdown().unwrap();
    assert!(bindings.is_empty_for_test());
    let state = fixture.state.lock().unwrap();
    assert_eq!(state.doorbell_unmaps, 1);
    assert_eq!(state.frees, 1);
}

#[test]
fn peer_device_mapping_requires_the_creation_capability_and_one_kfd_instance() {
    let mut fixture = Fixture::new(true);
    let mut queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
    let mut peer = fixture.peer();
    assert_eq!(
        queue.map_device(peer.clone()).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    queue.destroy().unwrap();
    drop(queue);
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    Shared::get_mut(&mut peer).unwrap().close().unwrap();
    fixture.assert_released();

    let mut fixture = Fixture::new(true);
    let mut other = Fixture::new(true);
    let mut desc = descriptor(QueueParameters::Sdma);
    desc.device_producer = true;
    let mut queue = fixture.create(desc).unwrap();
    assert_eq!(
        queue.map_device(other.vm.clone()).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    queue.destroy().unwrap();
    drop(queue);
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    Shared::get_mut(&mut other.vm).unwrap().close().unwrap();
    fixture.assert_released();
    other.assert_released();
}

#[test]
fn peer_device_mapping_rejects_an_incompatible_gpu_address_aperture() {
    let mut fixture = Fixture::new(true);
    let mut desc = descriptor(QueueParameters::Sdma);
    desc.device_producer = true;
    let mut queue = fixture.create(desc).unwrap();
    let mut peer = fixture.peer_with_range((1, 1));
    assert_eq!(
        queue.map_device(peer.clone()).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        fixture
            .state
            .lock()
            .unwrap()
            .maps
            .iter()
            .filter(|(_, gpu_id)| *gpu_id == 43)
            .count(),
        0
    );
    queue.destroy().unwrap();
    drop(queue);
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    Shared::get_mut(&mut peer).unwrap().close().unwrap();
    fixture.assert_released();
}

#[test]
fn unsupported_peer_doorbell_rolls_back_queue_backing_before_retry() {
    let mut fixture = Fixture::new(true);
    let mut desc = descriptor(QueueParameters::Sdma);
    desc.device_producer = true;
    let mut queue = fixture.create(desc).unwrap();
    let mut peer = fixture.peer();
    fixture.state.lock().unwrap().doorbell_map_errno = Some(errno::EOPNOTSUPP);
    assert_eq!(
        queue.map_device(peer.clone()).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(
            state
                .maps
                .iter()
                .filter(|(_, gpu_id)| *gpu_id == 43)
                .count(),
            3
        );
        assert_eq!(
            state
                .unmaps
                .iter()
                .filter(|(_, gpu_id)| *gpu_id == 43)
                .count(),
            2
        );
    }
    fixture.state.lock().unwrap().doorbell_map_errno = None;
    assert!(queue.map_device(peer.clone()).is_ok());
    queue.destroy().unwrap();
    drop(queue);
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    Shared::get_mut(&mut peer).unwrap().close().unwrap();
    fixture.assert_released();
}

#[test]
fn peer_queue_cleanup_retries_only_the_unfinished_unmap() {
    let mut fixture = Fixture::new(true);
    let mut desc = descriptor(QueueParameters::Sdma);
    desc.device_producer = true;
    let mut queue = fixture.create(desc).unwrap();
    let mut peer = fixture.peer();
    queue.map_device(peer.clone()).unwrap();
    fixture
        .state
        .lock()
        .unwrap()
        .peer_unmap_errno
        .push_back(errno::EBUSY);
    assert_eq!(queue.destroy().unwrap_err().kind(), ErrorKind::Busy);
    let first_unmaps = fixture
        .state
        .lock()
        .unwrap()
        .unmaps
        .iter()
        .filter(|(_, gpu_id)| *gpu_id == 43)
        .count();
    assert_eq!(first_unmaps, 1);
    queue.destroy().unwrap();
    drop(queue);
    let peer_unmaps = fixture
        .state
        .lock()
        .unwrap()
        .unmaps
        .iter()
        .filter(|(_, gpu_id)| *gpu_id == 43)
        .count();
    assert_eq!(peer_unmaps, 3);
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    Shared::get_mut(&mut peer).unwrap().close().unwrap();
    fixture.assert_released();
}

#[test]
fn ambiguous_peer_mapping_retains_queue_backing_and_the_peer_vm() {
    let fixture = Fixture::new(true);
    let mut desc = descriptor(QueueParameters::Sdma);
    desc.device_producer = true;
    let mut queue = fixture.create(desc).unwrap();
    let peer = fixture.peer();
    fixture
        .state
        .lock()
        .unwrap()
        .peer_map_errno
        .push_back(errno::EFAULT);
    assert_eq!(
        queue.map_device(peer.clone()).unwrap_err().kind(),
        ErrorKind::Driver
    );
    assert_eq!(
        queue.destroy().unwrap_err().kind(),
        ErrorKind::DriverContract
    );
    let state = fixture.state.lock().unwrap();
    assert!(!state.live);
    assert!(!state.buffers.is_empty());
    drop(state);
    drop(queue);
    drop(peer);
}

#[test]
fn failed_device_doorbell_mapping_rolls_back_before_queue_cleanup() {
    let fixture = Fixture::new(true);
    fixture.state.lock().unwrap().doorbell_map_errno = Some(errno::EOPNOTSUPP);
    let mut desc = descriptor(QueueParameters::Sdma);
    desc.device_producer = true;
    assert_eq!(
        fixture.create(desc).err().unwrap().kind(),
        ErrorKind::Unsupported
    );
    let state = fixture.state.lock().unwrap();
    assert_eq!(state.doorbell_maps, 1);
    assert_eq!(state.doorbell_unmaps, 0);
    assert!(!state.live);
    assert!(state.buffers.is_empty());
}

#[test]
fn peer_doorbell_requires_the_original_slice_and_a_shared_address_aperture() {
    let mut fixture = Fixture::new(true);
    let vm = &fixture.vm;
    let lookup = |peer, offset| vm.doorbells.peer_address(vm, peer, offset);
    assert_eq!(
        lookup(fixture.peer(), 0).unwrap_err().kind(),
        ErrorKind::DriverContract
    );
    let local = vm.doorbells.addresses(vm, 0, true).unwrap().device.unwrap();
    let last = DOORBELL_SLICE as u64 - 8;
    assert_eq!(lookup(vm.clone(), last).unwrap(), local + last);
    for offset in [1, last + 8] {
        assert_eq!(
            lookup(fixture.peer(), offset).unwrap_err().kind(),
            ErrorKind::DriverContract
        );
    }
    let foreign = Fixture::new(true);
    assert_eq!(
        lookup(foreign.vm.clone(), 0).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    let narrow = fixture.peer_with_range((local, local + last - 1));
    assert_eq!(
        lookup(narrow, 0).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(fixture.state.lock().unwrap().doorbell_maps, 1);
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    fixture.assert_released();
}

#[test]
fn failed_peer_ring_map_releases_only_a_reported_mapping_before_retry() {
    for completed in [0, 1] {
        let mut fixture = Fixture::new(true);
        let mut desc = descriptor(QueueParameters::Sdma);
        desc.device_producer = true;
        let mut queue = fixture.create(desc).unwrap();
        let peer = fixture.peer();
        {
            let mut state = fixture.state.lock().unwrap();
            state.completed_on_map_error = completed;
            state.peer_map_errno.push_back(errno::EOPNOTSUPP);
        }
        assert_eq!(
            queue.map_device(peer.clone()).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        {
            let state = fixture.state.lock().unwrap();
            assert_eq!(
                state.unmaps.iter().filter(|(_, gpu)| *gpu == 43).count(),
                completed as usize
            );
        }
        queue.map_device(peer).unwrap();
        queue.destroy().unwrap();
        drop(queue);
        Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
        fixture.assert_released();
    }
}

#[test]
fn interrupted_peer_doorbell_rollback_blocks_republication_until_cleanup() {
    let mut fixture = Fixture::new(true);
    let vm = &fixture.vm;
    vm.doorbells.addresses(vm, 0, true).unwrap();
    let peer = fixture.peer();
    let map = || vm.doorbells.peer_address(vm, peer.clone(), 0);
    {
        let mut state = fixture.state.lock().unwrap();
        state.doorbell_map_errno = Some(errno::EIO);
        state.completed_on_map_error = 1;
        state.doorbell_unmap_errno.push_back(Some(errno::EBUSY));
    }
    assert_eq!(map().unwrap_err().kind(), ErrorKind::Busy);
    assert_eq!(map().unwrap_err().kind(), ErrorKind::DriverContract);
    assert_eq!(fixture.state.lock().unwrap().doorbell_maps, 2);
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    assert_eq!(fixture.state.lock().unwrap().doorbell_unmaps, 3);
    fixture.assert_released();
}

#[test]
fn doorbell_success_without_a_handle_prevents_reallocation_and_release() {
    let mut fixture = Fixture::new(true);
    fixture.state.lock().unwrap().omit_doorbell_handle = true;
    let vm = &fixture.vm;
    for _ in 0..2 {
        assert_eq!(
            vm.doorbells.addresses(vm, 0, true).err().unwrap().kind(),
            ErrorKind::DriverContract
        );
    }
    assert_eq!(
        Shared::get_mut(&mut fixture.vm)
            .unwrap()
            .close()
            .unwrap_err()
            .kind(),
        ErrorKind::DriverContract
    );
    let state = fixture.state.lock().unwrap();
    assert_eq!(state.next_handle, 1);
    assert_eq!(
        (state.doorbell_maps, state.doorbell_unmaps, state.frees),
        (0, 0, 0)
    );
}

#[test]
fn ambiguous_doorbell_maps_are_neither_replayed_nor_released() {
    for peer_failure in [false, true] {
        let fixture = Fixture::new(true);
        let vm = &fixture.vm;
        let peer = fixture.peer();
        if peer_failure {
            vm.doorbells.addresses(vm, 0, true).unwrap();
        }
        fixture.state.lock().unwrap().doorbell_map_errno = Some(errno::EFAULT);
        let map = || {
            if peer_failure {
                vm.doorbells.peer_address(vm, peer.clone(), 0)
            } else {
                vm.doorbells
                    .addresses(vm, 0, true)
                    .map(|pair| pair.device.unwrap())
            }
        };
        assert_eq!(map().unwrap_err().kind(), ErrorKind::Driver);
        assert_eq!(map().unwrap_err().kind(), ErrorKind::DriverContract);
        let mut mapping = vm.doorbells.mapping.lock().unwrap();
        let record = mapping.as_mut().unwrap();
        assert_eq!(
            record.close(vm.kfd()).unwrap_err().kind(),
            ErrorKind::DriverContract
        );
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.doorbell_maps, 1 + usize::from(peer_failure));
        assert_eq!(state.doorbell_unmaps, 0);
        assert_eq!(state.buffers.len(), 1);
        // As with the other uncertain-outcome fixtures, Drop retains the VA.
    }
}

#[test]
fn owner_doorbell_cleanup_cannot_republish_a_partly_unmapped_slice() {
    let mut fixture = Fixture::new(true);
    let vm = &fixture.vm;
    fixture.state.lock().unwrap().fail_allocation = Some(1);
    assert!(vm.doorbells.addresses(vm, 0, true).is_err());
    {
        let mut state = fixture.state.lock().unwrap();
        state.doorbell_map_errno = Some(errno::EIO);
        state.completed_on_map_error = 1;
        state.doorbell_unmap_errno.push_back(Some(errno::EBUSY));
    }
    assert_eq!(
        vm.doorbells.addresses(vm, 0, true).err().unwrap().kind(),
        ErrorKind::Busy
    );
    assert_eq!(
        vm.doorbells.addresses(vm, 0, true).err().unwrap().kind(),
        ErrorKind::DriverContract
    );
    assert_eq!(fixture.state.lock().unwrap().doorbell_maps, 1);
    Shared::get_mut(&mut fixture.vm).unwrap().close().unwrap();
    assert_eq!(fixture.state.lock().unwrap().doorbell_unmaps, 2);
    fixture.assert_released();
}

#[test]
fn doorbell_cleanup_retries_only_the_unfinished_native_step() {
    let mut fixture = Fixture::new(true);
    let mut desc = descriptor(QueueParameters::Sdma);
    desc.device_producer = true;
    let mut queue = fixture.create(desc).unwrap();
    queue.destroy().unwrap();
    drop(queue);
    let frees = fixture.state.lock().unwrap().frees;
    fixture
        .state
        .lock()
        .unwrap()
        .free_errno
        .push_back(errno::EBUSY);
    let vm = Shared::get_mut(&mut fixture.vm).unwrap();
    assert_eq!(vm.close().unwrap_err().kind(), ErrorKind::Busy);
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.doorbell_unmaps, 1);
        assert_eq!(state.frees, frees + 1);
        assert_eq!(state.buffers.len(), 1);
    }
    vm.close().unwrap();
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(state.doorbell_unmaps, 1);
        assert_eq!(state.frees, frees + 2);
    }
    fixture.assert_released();
}

#[test]
fn busy_queue_keeps_transport_and_native_owner_until_progress_catches_up() {
    let fixture = Fixture::new(true);
    let mut queue = fixture.create(descriptor(QueueParameters::Sdma)).unwrap();
    queue.backing[1]
        .as_mut()
        .unwrap()
        .write_bytes(8, &4096u64.to_ne_bytes())
        .unwrap();
    assert_eq!(queue.progress().unwrap(), (0, 4096));
    assert_eq!(queue.destroy().unwrap_err().kind(), ErrorKind::Busy);
    assert!(!queue.destroying);
    assert!(queue.info().is_ok());
    assert_eq!(fixture.state.lock().unwrap().destroys, 0);
    queue.backing[1]
        .as_mut()
        .unwrap()
        .write_bytes(0, &4096u64.to_ne_bytes())
        .unwrap();
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn pm4_progress_expands_a_ring_relative_read_index_after_multiple_wraps() {
    if !supports_pm4(&native_node()) {
        return;
    }
    let fixture = Fixture::new(true);
    let mut queue = fixture.create(descriptor(QueueParameters::Pm4)).unwrap();
    let capacity = u64::from(PM4_RING_SIZE / 4);
    let producer = 3 * capacity + 37;
    let read_offset = queue.read_offset;
    let write_offset = queue.write_offset;
    queue.backing[1]
        .as_mut()
        .unwrap()
        .write_bytes(read_offset, &37_u64.to_ne_bytes())
        .unwrap();
    queue.backing[1]
        .as_mut()
        .unwrap()
        .write_bytes(write_offset, &producer.to_ne_bytes())
        .unwrap();
    assert_eq!(queue.progress().unwrap(), (producer, producer));
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn gfx9_scratch_requires_wave64_and_encodes_per_xcc_extents() {
    let mut properties = native_node().queues;
    properties.target_profile = GpuTargetProfile::Gfx9;
    properties.wavefront_size = 64;
    properties.xcc_count = 2;
    let scratch = QueueScratch {
        device_address: 0x1234_5678_0000,
        byte_length: 128 * 64 * 64,
        maximum_private_segment_byte_length: 64,
        lanes_per_wave: 64,
        maximum_wave_count: 128,
    };
    let control = validate_scratch(properties, Some(scratch))
        .unwrap()
        .unwrap();
    assert_eq!(
        control.resource,
        [0x5678_0000, 0x8000_1234, 262_144, 0x00ea_4fac]
    );
    assert_eq!(control.tmpring_size, 64 | (4 << 12));
    let mut bytes = [0; std::mem::size_of::<AqlControlLayout>()];
    put_aql_scratch(&mut bytes, properties.target_profile, None);
    let resource = offset_of!(AqlControlLayout, scratch_resource_descriptor);
    assert_eq!(
        &bytes[resource + 4..resource + 8],
        &(1_u32 << 31).to_ne_bytes()
    );
    assert_eq!(
        &bytes[resource + 12..resource + 16],
        &0x00ea_4fac_u32.to_ne_bytes()
    );

    let wave32 = QueueScratch {
        lanes_per_wave: 32,
        ..scratch
    };
    assert_eq!(
        validate_scratch(properties, Some(wave32))
            .err()
            .unwrap()
            .kind(),
        ErrorKind::InvalidArgument
    );
    properties.xcc_count = 0;
    assert_eq!(
        validate_scratch(properties, Some(scratch))
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Unsupported
    );
    properties.xcc_count = 2;
    properties.wavefront_size = 32;
    assert_eq!(
        validate_scratch(properties, Some(scratch))
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Unsupported
    );
}

#[test]
fn rdna_scratch_uses_the_correct_swizzle_resource_and_wave_limits() {
    for (profile, swizzle, word3, wave_count) in [
        (GpuTargetProfile::Gfx10, 1 << 31, 0x2181_4fac, 128),
        (GpuTargetProfile::Gfx11, 1 << 30, 0x2081_4fac, 64),
    ] {
        let mut properties = native_node().queues;
        properties.target_profile = profile;
        let scratch = QueueScratch {
            device_address: 0x1234_5678_0000,
            byte_length: 128 * 64 * 32,
            maximum_private_segment_byte_length: 64,
            lanes_per_wave: 32,
            maximum_wave_count: 128,
        };
        let control = validate_scratch(properties, Some(scratch))
            .unwrap()
            .unwrap();
        assert_eq!(
            control.resource,
            [0x5678_0000, 0x1234 | swizzle, 262_144, word3]
        );
        let units = if profile == GpuTargetProfile::Gfx10 {
            2
        } else {
            8
        };
        assert_eq!(control.tmpring_size, wave_count | (units << 12));
        let mut empty = [0; std::mem::size_of::<AqlControlLayout>()];
        put_aql_scratch(&mut empty, profile, None);
        let resource = std::mem::offset_of!(AqlControlLayout, scratch_resource_descriptor);
        assert_eq!(
            u32::from_ne_bytes(empty[resource + 4..resource + 8].try_into().unwrap()),
            swizzle
        );
        assert_eq!(
            u32::from_ne_bytes(empty[resource + 12..resource + 16].try_into().unwrap()),
            word3
        );
    }
}

#[test]
fn async_scratch_reclaim_preserves_the_last_use_bound_after_reconnect() {
    let fixture = Fixture::new(true);
    let scratch = QueueScratch {
        device_address: 0x1234_0000,
        byte_length: 65536,
        maximum_private_segment_byte_length: 16,
        lanes_per_wave: 32,
        maximum_wave_count: 128,
    };
    fixture.state.lock().unwrap().expected_scratch = Some(scratch);
    let mut queue = fixture
        .create(descriptor(QueueParameters::Aql {
            producer_mode: QueueProducerMode::Single,
            ring_memory: QueueRingMemory::System,
            global_work_sync: false,
            inactive_signal: None,
            error_event: None,
            scratch: Some(scratch),
        }))
        .unwrap();
    queue.enable_async_scratch().unwrap();
    // CP must acknowledge the capability before any update disconnects execution.
    assert_eq!(
        queue
            .reclaim_scratch(&AtomicBool::new(false))
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    let backing = queue.backing[1].as_mut().unwrap();
    backing
        .write_bytes(offset_of!(AqlControlLayout, caps), &3_u32.to_ne_bytes())
        .unwrap();
    backing
        .write_bytes(
            offset_of!(AqlControlLayout, scratch_last_used_index),
            &1_u64.to_ne_bytes(),
        )
        .unwrap();
    backing
        .write_bytes(AQL_READ_OFFSET, &2_u64.to_ne_bytes())
        .unwrap();
    backing
        .write_bytes(AQL_WRITE_OFFSET, &2_u64.to_ne_bytes())
        .unwrap();
    queue
        .reclaim_scratch(&std::sync::atomic::AtomicBool::new(false))
        .unwrap();
    // Repeated reclaim must leave the saved last-use bound intact.
    queue.reclaim_scratch(&AtomicBool::new(false)).unwrap();
    assert!(queue.aql.as_ref().unwrap().scratch.is_none());
    assert_eq!(
        fixture.read_aql_u32(&queue, offset_of!(AqlControlLayout, scratch_max_use_index)),
        1
    );
    assert_eq!(
        fixture.read_aql_u32(&queue, offset_of!(AqlControlLayout, compute_tmpring_size)),
        0
    );
    {
        let state = fixture.state.lock().unwrap();
        assert_eq!(
            state
                .updates
                .iter()
                .map(|update| update.percentage)
                .collect::<Vec<_>>(),
            [0, 100, 0, 100]
        );
        assert!(state.updates.iter().all(|update| update.ring_address
            == queue.info.ring_device_address
            && update.ring_size == 4096));
    }
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn failed_async_scratch_updates_retain_backing_and_stop_native_retries() {
    for reconnect in [false, true] {
        for failure in [errno::ENOMEM, errno::EBUSY, errno::EOPNOTSUPP] {
            let fixture = Fixture::new(true);
            let mut queue = fixture
                .create(descriptor(aql(QueueProducerMode::Single)))
                .unwrap();
            queue.enable_async_scratch().unwrap();
            queue
                .set_scratch(Some(QueueScratch {
                    device_address: 0x1234_0000,
                    byte_length: 65536,
                    maximum_private_segment_byte_length: 16,
                    lanes_per_wave: 32,
                    maximum_wave_count: 128,
                }))
                .unwrap();
            let backing = queue.backing[1].as_mut().unwrap();
            backing
                .write_bytes(offset_of!(AqlControlLayout, caps), &3_u32.to_ne_bytes())
                .unwrap();
            backing
                .write_bytes(AQL_READ_OFFSET, &1_u64.to_ne_bytes())
                .unwrap();
            backing
                .write_bytes(AQL_WRITE_OFFSET, &1_u64.to_ne_bytes())
                .unwrap();
            {
                let mut state = fixture.state.lock().unwrap();
                if reconnect {
                    state.update_errno.push_back(None);
                }
                state.update_errno.push_back(Some(failure));
            }
            let cancel = std::sync::atomic::AtomicBool::new(false);
            let error = queue.reclaim_scratch(&cancel).unwrap_err();
            assert_eq!(error.native_status().unwrap().errno_code(), Some(failure));
            assert!(queue.aql.as_ref().unwrap().scratch.is_some());
            assert!(queue.check().is_err());
            assert!(queue.progress().is_err());
            let updates = fixture.state.lock().unwrap().updates.len();
            assert_eq!(updates, if reconnect { 4 } else { 3 });
            assert!(queue.reclaim_scratch(&cancel).is_err());
            assert_eq!(fixture.state.lock().unwrap().updates.len(), updates);
            assert_eq!(
                queue.destroy().unwrap_err().kind(),
                ErrorKind::DriverContract
            );
            drop(queue);
            let state = fixture.state.lock().unwrap();
            assert!(state.live);
            assert_eq!(state.destroys, 0);
            assert_eq!(state.frees, 0);
            assert!(!state.buffers.is_empty());
        }
    }
}

#[test]
fn cancelled_async_reclaim_does_not_release_the_scratch_owner() {
    let fixture = Fixture::new(true);
    let mut queue = fixture
        .create(descriptor(aql(QueueProducerMode::Single)))
        .unwrap();
    queue.enable_async_scratch().unwrap();
    queue
        .set_scratch(Some(QueueScratch {
            device_address: 0x1234_0000,
            byte_length: 65536,
            maximum_private_segment_byte_length: 16,
            lanes_per_wave: 32,
            maximum_wave_count: 128,
        }))
        .unwrap();
    queue.backing[1]
        .as_mut()
        .unwrap()
        .write_bytes(offset_of!(AqlControlLayout, caps), &3_u32.to_ne_bytes())
        .unwrap();
    let error = queue
        .reclaim_scratch(&std::sync::atomic::AtomicBool::new(true))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Busy);
    assert!(queue.aql.as_ref().unwrap().scratch.is_some());
    assert_eq!(queue.set_scratch(None).unwrap_err().kind(), ErrorKind::Busy);
    assert!(queue.aql.as_ref().unwrap().scratch.is_some());
    let updates = fixture.state.lock().unwrap().updates.len();
    queue.backing[1]
        .as_mut()
        .unwrap()
        .write_bytes(AQL_READ_OFFSET, &1_u64.to_ne_bytes())
        .unwrap();
    queue.backing[1]
        .as_mut()
        .unwrap()
        .write_bytes(AQL_WRITE_OFFSET, &1_u64.to_ne_bytes())
        .unwrap();
    queue
        .reclaim_scratch(&std::sync::atomic::AtomicBool::new(false))
        .unwrap();
    assert_eq!(fixture.state.lock().unwrap().updates.len(), updates);
    assert!(queue.aql.as_ref().unwrap().scratch.is_none());
    queue.destroy().unwrap();
    fixture.assert_released();
}

#[test]
fn local_queue_controls_require_host_coherent_atomics_before_acquisition() {
    let mut native = native_node();
    let mut desc = descriptor(aql(QueueProducerMode::Single));
    desc.control_memory = QueueRingMemory::HostVisibleLocal;
    assert_eq!(
        Request::validate(&native, desc).err().unwrap().kind(),
        ErrorKind::Unsupported
    );
    native.host_atomics = true;
    let request = Request::validate(&native, desc).unwrap();
    assert_eq!(request.control_memory, QueueRingMemory::HostVisibleLocal);
    native.public_memory_bytes = 0;
    assert_eq!(
        Request::validate(&native, desc).err().unwrap().kind(),
        ErrorKind::Unsupported
    );
}

#[test]
fn local_ring_placement_is_independent_of_the_selected_queue_generation() {
    for (target, profile, waves) in [
        (90_008, GpuTargetProfile::Gfx9, 64),
        (100_100, GpuTargetProfile::Gfx10, 32),
        (100_300, GpuTargetProfile::Gfx10, 32),
        (110_000, GpuTargetProfile::Gfx11, 32),
        (120_000, GpuTargetProfile::Gfx1200, 32),
    ] {
        let mut native = native_node();
        native.queues.gfx_target = target;
        native.queues.target_profile = profile;
        native.queues.wavefront_size = waves;
        let mut desc = descriptor(aql(QueueProducerMode::Single));
        if let QueueParameters::Aql { ring_memory, .. } = &mut desc.parameters {
            *ring_memory = QueueRingMemory::HostVisibleLocal;
        }
        assert!(Request::validate(&native, desc).is_ok(), "target {target}");
    }
}

#[test]
fn core_snapshot_stops_before_wave_refresh_and_retains_real_extents_after_loss() {
    use crate::device::gpu::diagnostic::DiagnosticReader;
    for svm in [false, true] {
        let fixture = Fixture::new(true);
        if !svm {
            fixture.state.lock().unwrap().svm_errno = Some(errno::EOPNOTSUPP);
        }
        let mut desc = descriptor(aql(QueueProducerMode::Multiple));
        desc.ring_size_bytes = 1024;
        let mut queue = fixture.create(desc).unwrap();
        fixture.state.lock().unwrap().loss = DeviceLoss::Pending;
        assert!(queue.check().is_err());
        {
            let capture = queue.core_snapshot().unwrap();
            assert_eq!(
                (capture.queue_id, capture.gpu_id, capture.queue_type),
                (0, 42, 2)
            );
            assert_eq!(capture.ring_size_bytes, 1024);
            assert!(capture.memory[0].size() >= 4096);
            assert_eq!(capture.context_size, 65536);
            assert!(capture.memory[2].size() >= 65536);
            let mut bytes = [0; 16];
            DiagnosticReader::new()
                .unwrap()
                .read(capture.memory[2], 0, &mut bytes)
                .unwrap();
            assert_eq!(bytes, [0xA5; 16]);
        }
        assert_eq!(fixture.state.lock().unwrap().wave_reads, 1);
        queue.destroy().unwrap();
        fixture.assert_released();
    }
}

#[test]
fn core_snapshot_rejects_failed_stop_query_and_invalid_native_lengths() {
    for failure in 0..3 {
        let fixture = Fixture::new(true);
        let mut queue = fixture
            .create(descriptor(aql(QueueProducerMode::Multiple)))
            .unwrap();
        {
            let mut state = fixture.state.lock().unwrap();
            match failure {
                0 => state.update_errno.push_back(Some(errno::EBUSY)),
                1 => state.wave_errno = Some(errno::EIO),
                _ => state.wave_stack_size = Some(u32::MAX),
            }
        }
        assert!(queue.core_snapshot().is_err());
        assert_eq!(
            fixture.state.lock().unwrap().wave_reads,
            usize::from(failure != 0)
        );
        queue.destroy().unwrap();
        fixture.assert_released();
    }
}
