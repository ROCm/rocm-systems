// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Memory, SVM, interop, and virtual-memory regression tests.

use super::*;
#[cfg(target_os = "linux")]
use crate::platform::{AisOperation, ais_transfer};

#[test]
fn uncached_signal_batches_preserve_placement_and_flush_policy() {
    assert_eq!(
        SignalBatchPool::System.allocation(AMD_SIGNAL_UNCACHED),
        (0, MemoryKind::System, false)
    );
    for extended in [false, true] {
        let pool = SignalBatchPool::Device {
            index: 2,
            extended,
            flush: true,
        };
        let (index, kind, flush) = pool.allocation(AMD_SIGNAL_UNCACHED | AMD_SIGNAL_AMD_GPU_ONLY);
        assert_eq!(index, 2);
        assert!(flush);
        assert_eq!(
            kind,
            MemoryKind::DeviceLocal {
                host_visible: true,
                coherent: true,
                extended_coherent: false,
                uncached: true,
                contiguous: false,
            }
        );
        assert_eq!(
            pool.allocation(0).1,
            MemoryKind::DeviceLocal {
                host_visible: true,
                coherent: extended,
                extended_coherent: extended,
                uncached: false,
                contiguous: false,
            }
        );
    }
}

#[test]
/// Verifies that execute access permission matches the native bitmask.
fn execute_access_permission_matches_the_native_bitmask() {
    assert_eq!(ACCESS_PERMISSION_EX, DeviceAccess::EXECUTE.bits());
    assert_eq!(
        ACCESS_PERMISSION_RW,
        (DeviceAccess::READ | DeviceAccess::WRITE).bits()
    );
    for access in 0..=7 {
        assert!(valid_access_permissions(access));
    }
    for access in [8, 12, u32::MAX] {
        assert!(!valid_access_permissions(access));
    }
}

#[test]
/// Verifies that completed memory workers are reaped without joining active
/// work.
fn completed_memory_workers_are_reaped_without_joining_active_work() {
    let mut state = MemoryState::new(Arc::new(crate::session::SessionHealth::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = stop.clone();
    let active = thread::spawn(move || {
        while !worker_stop.load(Ordering::Acquire) {
            thread::yield_now();
        }
    });
    let active_id = active.thread().id();
    let complete = thread::spawn(|| {});
    while !complete.is_finished() {
        thread::yield_now();
    }
    state.workers.extend([active, complete]);

    state.reap_finished_workers();
    assert_eq!(state.workers.len(), 1);
    assert_eq!(state.workers[0].thread().id(), active_id);

    stop.store(true, Ordering::Release);
    state.join_workers();
    assert!(state.workers.is_empty());
}

#[test]
fn copy_workers_reuse_a_full_wave_and_allow_independent_overflow() {
    let mut state = MemoryState::new(Arc::new(crate::session::SessionHealth::new()));
    let stop_workers = AtomicBool::new(false);
    let timeout = Duration::from_secs(5);
    // Hold every job until the whole wave has started. Each must run on
    // a distinct worker, regardless of when the OS schedules the threads.
    let start_wave = |state: &mut MemoryState| {
        let mut ids = std::collections::HashSet::new();
        let mut releases = Vec::new();
        for _ in 0..MAX_RETAINED_COPY_WORKERS {
            let (started, worker) = mpsc::channel();
            let (release, wait) = mpsc::channel();
            state
                .submit_copy(
                    Box::new(move || {
                        started.send(thread::current().id()).unwrap();
                        wait.recv_timeout(timeout).unwrap();
                    }),
                    &stop_workers,
                )
                .unwrap();
            assert!(ids.insert(worker.recv_timeout(timeout).unwrap()));
            releases.push(release);
        }
        (ids, releases)
    };

    let (first, releases) = start_wave(&mut state);
    assert_eq!(state.copy_senders.len(), MAX_RETAINED_COPY_WORKERS);
    for release in releases {
        release.send(()).unwrap();
    }
    let start = std::time::Instant::now();
    while !state
        .copy_senders
        .iter()
        .all(|s| s.idle.load(Ordering::Acquire))
    {
        assert!(start.elapsed() < timeout);
        thread::yield_now();
    }

    let (second, releases) = start_wave(&mut state);
    assert_eq!(second, first);
    // Every retained worker now depends on this submission. An overflow
    // worker must be able to release all of them, including the displaced one.
    let (started, overflow) = mpsc::channel();
    state
        .submit_copy(
            Box::new(move || {
                started.send(thread::current().id()).unwrap();
                for release in releases {
                    release.send(()).unwrap();
                }
            }),
            &stop_workers,
        )
        .unwrap();
    assert!(!first.contains(&overflow.recv_timeout(timeout).unwrap()));
    assert_eq!(state.copy_senders.len(), MAX_RETAINED_COPY_WORKERS);

    let workers = state.take_workers();
    assert!(state.copy_senders.is_empty());
    assert_eq!(workers.len(), MAX_RETAINED_COPY_WORKERS + 1);
    for worker in workers {
        worker.join().unwrap();
    }
}

#[test]
fn disconnect_drains_the_accepted_copy_exactly_once() {
    let (sender, receiver) = mpsc::sync_channel(1);
    let sender = CopySender {
        idle: Arc::new(AtomicBool::new(true)),
        sender,
    };
    let (done, result) = mpsc::channel();
    assert!(
        sender
            .handoff(Box::new(move || done.send(()).unwrap()))
            .is_ok()
    );
    assert!(sender.handoff(Box::new(|| {})).is_err());
    drop(sender);
    let job = next_copy(&receiver).unwrap();
    job();
    result.try_recv().unwrap();
    assert!(next_copy(&receiver).is_none());
}

#[test]
fn late_cleanup_copy_exits_without_another_shutdown_notification() {
    let mut state = MemoryState::new(Arc::new(crate::session::SessionHealth::new()));
    let stopped = AtomicBool::new(true);
    let (tx, rx) = mpsc::channel();
    state
        .submit_copy(Box::new(move || tx.send(()).unwrap()), &stopped)
        .unwrap();
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(state.copy_senders.is_empty());
    state.workers.pop().unwrap().join().unwrap();
}

#[test]
/// Verifies that pointer info matches the public x86 64 ABI.
fn pointer_info_matches_the_public_x86_64_abi() {
    assert_eq!(size_of::<HsaAmdPointerInfo>(), 64);
    assert_eq!(std::mem::align_of::<HsaAmdPointerInfo>(), 8);
    assert_eq!(std::mem::offset_of!(HsaAmdPointerInfo, pointer_type), 4);
    assert_eq!(
        std::mem::offset_of!(HsaAmdPointerInfo, agent_base_address),
        8
    );
    assert_eq!(
        std::mem::offset_of!(HsaAmdPointerInfo, host_base_address),
        16
    );
    assert_eq!(std::mem::offset_of!(HsaAmdPointerInfo, size_in_bytes), 24);
    assert_eq!(std::mem::offset_of!(HsaAmdPointerInfo, agent_owner), 40);
    assert_eq!(std::mem::offset_of!(HsaAmdPointerInfo, global_flags), 48);
    assert_eq!(std::mem::offset_of!(HsaAmdPointerInfo, registered), 52);
    assert_eq!(std::mem::offset_of!(HsaAmdPointerInfo, alloc_flags), 56);
    let _: unsafe extern "C" fn(*const c_void, *mut c_void) -> Status =
        hsa_amd_pointer_info_set_userdata;
}

#[test]
/// Verifies that IPC attach does not clobber an aliased input on failure.
fn ipc_attach_does_not_clobber_an_aliased_input_on_failure() {
    #[repr(align(8))]
    /// Aligns a shared IPC handle for an aliasing test.
    struct AlignedHandle(
        /// IPC handle whose input and output pointers alias in this test.
        HsaAmdIpcMemory,
    );

    let original = [0xfeed_beef_u32; 8];
    let mut handle = AlignedHandle(HsaAmdIpcMemory { handle: original });
    // SAFETY: Both raw pointers refer to the same aligned writable storage.
    // The input is read before any successful output can be published.
    let status = unsafe {
        hsa_amd_ipc_memory_attach(
            &raw const handle.0,
            1,
            0,
            std::ptr::null(),
            (&raw mut handle.0).cast::<*mut c_void>(),
        )
    };
    assert_ne!(status, SUCCESS);
    assert_eq!(handle.0.handle, original);
}

#[test]
/// Verifies that allow access rejects reserved flags before runtime lookup.
fn allow_access_rejects_reserved_flags_before_runtime_lookup() {
    let agent = HsaAgent {
        handle: GPU_AGENT_BASE,
    };
    let flags = 0_u32;
    // SAFETY: The scalar inputs remain readable for the duration of the call.
    assert_eq!(
        unsafe {
            hsa_amd_agents_allow_access(
                1,
                &raw const agent,
                &raw const flags,
                std::ptr::dangling::<c_void>(),
            )
        },
        INVALID_ARGUMENT
    );
}

#[test]
/// Verifies that registered GPU alias translates to host backing.
fn registered_gpu_alias_translates_to_host_backing() {
    let description = PointerDescription {
        pointer_type: POINTER_TYPE_LOCKED,
        agent_base: 0x20_000,
        host_base: Some(0x10_000),
        size: 4096,
        owner: HsaAgent { handle: CPU_AGENT },
        global_flags: POOL_FLAG_COARSE,
        registered: true,
        alloc_flags: POINTER_ALLOC_NONPAGED | POINTER_ALLOC_HOST_ACCESS,
        user_data: 0x1234,
        accessible: Vec::new(),
    };

    assert_eq!(description.host_address(0x20_000), Some(0x10_000));
    assert_eq!(description.host_address(0x20_123), Some(0x10_123));
    assert_eq!(description.host_address(0x10_123), Some(0x10_123));
    assert_eq!(description.host_address(0x21_000), None);
    assert_eq!(description.host_range(0x20_123, 100), Some(0x10_123));
    assert_eq!(description.host_range(0x20_ff0, 16), Some(0x10_ff0));
    assert_eq!(description.host_range(0x20_ff0, 17), None);
    assert_eq!(description.offset_range(0x20_123, 100), Some(0x123));
    assert_eq!(description.offset_range(0x10_123, 100), Some(0x123));
    let mut info = std::mem::MaybeUninit::<HsaAmdPointerInfo>::uninit();
    // SAFETY: write_pointer_info initializes the complete public structure.
    unsafe {
        write_pointer_info(
            info.as_mut_ptr(),
            size_of::<HsaAmdPointerInfo>() as u32,
            Some(&description),
        );
        assert_eq!(info.assume_init().user_data as usize, 0x1234);
    }
}

#[test]
/// Verifies that private graphics addresses do not claim a CPU mapping.
fn private_graphics_addresses_do_not_claim_a_cpu_mapping() {
    let description = PointerDescription {
        pointer_type: POINTER_TYPE_GRAPHICS,
        agent_base: 0x20_000,
        host_base: None,
        size: 4096,
        owner: HsaAgent { handle: 0 },
        global_flags: POOL_FLAG_COARSE,
        registered: true,
        alloc_flags: POINTER_ALLOC_NONPAGED,
        user_data: 0,
        accessible: Vec::new(),
    };

    assert!(description.contains(0x20_123));
    assert_eq!(description.host_address(0x20_123), None);
    assert_eq!(description.host_range(0x20_123, 1), None);
    assert_eq!(description.offset_range(0x20_123, 100), Some(0x123));
}

#[test]
/// Verifies that external memory entry points match the linux public ABI.
fn external_memory_entry_points_match_the_linux_public_abi() {
    assert_eq!(size_of::<HsaAmdIpcMemory>(), 32);
    assert_eq!(align_of::<HsaAmdIpcMemory>(), 4);
    assert_eq!(size_of::<HsaAmdExternalSemaphore>(), 8);
    assert_eq!(align_of::<HsaAmdExternalSemaphore>(), 8);
    assert_eq!(size_of::<HsaAmdExternalSemaphoreHandleDescriptor>(), 16);
    assert_eq!(align_of::<HsaAmdExternalSemaphoreHandleDescriptor>(), 8);
    let _: unsafe extern "C" fn(*mut c_void, usize, *mut HsaAmdIpcMemory) -> Status =
        hsa_amd_ipc_memory_create;
    let _: unsafe extern "C" fn(
        *const HsaAmdIpcMemory,
        usize,
        u32,
        *const HsaAgent,
        *mut *mut c_void,
    ) -> Status = hsa_amd_ipc_memory_attach;
    let _: extern "C" fn(*mut c_void) -> Status = hsa_amd_ipc_memory_detach;
    let _: unsafe extern "C" fn(
        u32,
        *mut HsaAgent,
        HsaHandle,
        u32,
        *mut usize,
        *mut *mut c_void,
        *mut usize,
        *mut *const c_void,
    ) -> Status = hsa_amd_interop_map_buffer;
    let _: unsafe extern "C" fn(
        u32,
        *mut HsaAgent,
        HsaHandle,
        u32,
        usize,
        *mut usize,
        *mut *mut c_void,
        *mut usize,
        *mut *const c_void,
    ) -> Status = hsa_amd_interop_map_buffer_with_size;
    let _: extern "C" fn(*mut c_void) -> Status = hsa_amd_interop_unmap_buffer;
    let _: unsafe extern "C" fn(
        HsaAgent,
        *const HsaAmdExternalSemaphoreHandleDescriptor,
        *mut HsaAmdExternalSemaphore,
    ) -> Status = hsa_amd_external_semaphore_handle_open;
    let _: extern "C" fn(HsaAmdExternalSemaphore) -> Status =
        hsa_amd_external_semaphore_handle_close;
    let _: unsafe extern "C" fn(
        HsaAmdAisFileHandle,
        *mut c_void,
        u64,
        i64,
        *mut u64,
        *mut i32,
    ) -> Status = hsa_amd_ais_file_read;
    let _: unsafe extern "C" fn(
        HsaAmdAisFileHandle,
        *mut c_void,
        u64,
        i64,
        *mut u64,
        *mut i32,
    ) -> Status = hsa_amd_ais_file_write;
    let _: unsafe extern "C" fn(*const c_void, usize, *mut i32, *mut u64) -> Status =
        hsa_amd_portable_export_dmabuf;
    let _: unsafe extern "C" fn(*const c_void, usize, *mut i32, *mut u64, u64) -> Status =
        hsa_amd_portable_export_dmabuf_v2;
    let _: extern "C" fn(i32) -> Status = hsa_amd_portable_close_dmabuf;
}

#[test]
/// Verifies that virtual memory entry points match the public ABI.
fn virtual_memory_entry_points_match_the_public_abi() {
    assert_eq!(size_of::<HsaAmdVmemAllocHandle>(), 8);
    assert_eq!(align_of::<HsaAmdVmemAllocHandle>(), 8);
    assert_eq!(size_of::<HsaAmdMemoryAccessDesc>(), 16);
    assert_eq!(align_of::<HsaAmdMemoryAccessDesc>(), 8);
    assert_eq!(size_of::<HsaFabricHandle>(), 16);
    let _: unsafe extern "C" fn(*mut *mut c_void, usize, u64, u64) -> Status =
        hsa_amd_vmem_address_reserve;
    let _: unsafe extern "C" fn(*mut *mut c_void, usize, u64, u64, u64) -> Status =
        hsa_amd_vmem_address_reserve_align;
    let _: extern "C" fn(*mut c_void, usize) -> Status = hsa_amd_vmem_address_free;
    let _: unsafe extern "C" fn(
        HsaMemoryPool,
        usize,
        u32,
        u64,
        *mut HsaAmdVmemAllocHandle,
    ) -> Status = hsa_amd_vmem_handle_create;
    let _: extern "C" fn(HsaAmdVmemAllocHandle) -> Status = hsa_amd_vmem_handle_release;
    let _: extern "C" fn(*mut c_void, usize, usize, HsaAmdVmemAllocHandle, u64) -> Status =
        hsa_amd_vmem_map;
    let _: extern "C" fn(*mut c_void, usize) -> Status = hsa_amd_vmem_unmap;
    let _: unsafe extern "C" fn(
        *mut c_void,
        usize,
        *const HsaAmdMemoryAccessDesc,
        usize,
    ) -> Status = hsa_amd_vmem_set_access;
    let _: unsafe extern "C" fn(*mut c_void, *mut u32, HsaAgent) -> Status =
        hsa_amd_vmem_get_access;
    let _: unsafe extern "C" fn(*mut i32, HsaAmdVmemAllocHandle, u64) -> Status =
        hsa_amd_vmem_export_shareable_handle;
    let _: unsafe extern "C" fn(i32, *mut HsaAmdVmemAllocHandle) -> Status =
        hsa_amd_vmem_import_shareable_handle;
    let _: unsafe extern "C" fn(*mut HsaAmdVmemAllocHandle, *mut c_void) -> Status =
        hsa_amd_vmem_retain_alloc_handle;
    let _: unsafe extern "C" fn(HsaAmdVmemAllocHandle, *mut HsaMemoryPool, *mut u32) -> Status =
        hsa_amd_vmem_get_alloc_properties_from_handle;
    let _: unsafe extern "C" fn(*mut HsaFabricHandle, HsaAmdVmemAllocHandle, u64) -> Status =
        hsa_amd_vmem_export_fabric_handle;
    let _: unsafe extern "C" fn(HsaFabricHandle, *mut HsaAmdVmemAllocHandle) -> Status =
        hsa_amd_vmem_import_fabric_handle;
}

#[test]
/// Verifies that virtual mapping contains only its half open range.
fn virtual_mapping_contains_only_its_half_open_range() {
    let mapping = VmemMapping {
        handle: 1,
        reservation: 0x1_0000,
        address: 0x1_2000,
        offset: 0,
        size: 0x2000,
        access: HashMap::new(),
        host_mapping: None,
    };
    assert!(mapping.contains(0x1_2000));
    assert!(mapping.contains(0x1_3fff));
    assert!(!mapping.contains(0x1_4000));
}

#[test]
/// Verifies that CPU permissions share one process mapping without losing
/// agent-specific grants when either CPU changes access.
fn virtual_host_permissions_union_cpu_grants() {
    let mut mapping = VmemMapping {
        handle: 1,
        reservation: 0x1_0000,
        address: 0x1_2000,
        offset: 0,
        size: 0x1000,
        access: HashMap::new(),
        host_mapping: None,
    };
    mapping.access.insert(
        CPU_AGENT,
        VmemAccess {
            permissions: ACCESS_PERMISSION_RO,
            owner: VmemAccessOwner::Host,
        },
    );
    mapping.access.insert(
        CPU_AGENT + 1,
        VmemAccess {
            permissions: ACCESS_PERMISSION_WO,
            owner: VmemAccessOwner::Host,
        },
    );
    assert_eq!(mapping.host_permissions(), ACCESS_PERMISSION_RW);
    assert_eq!(
        mapping.host_permissions_after(CPU_AGENT, ACCESS_PERMISSION_NONE),
        ACCESS_PERMISSION_WO
    );
    assert_eq!(
        mapping.host_permissions_after(CPU_AGENT + 1, ACCESS_PERMISSION_RO),
        ACCESS_PERMISSION_RO
    );
}

#[test]
/// Verifies that virtual map rejects unaligned addresses before runtime lookup.
fn virtual_map_rejects_unaligned_addresses_before_runtime_lookup() {
    let page = current_host_page().unwrap();
    assert_eq!(
        hsa_amd_vmem_map(
            (page + 1) as *mut c_void,
            page,
            0,
            HsaAmdVmemAllocHandle { handle: 0 },
            0,
        ),
        INVALID_ARGUMENT
    );
}

#[cfg(target_os = "linux")]
#[test]
/// Verifies that AIS transfer preserves offsets partial reads and status.
fn ais_transfer_preserves_offsets_partial_reads_and_status()
-> Result<(), Box<dyn std::error::Error>> {
    use std::fs::OpenOptions;
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::os::fd::AsRawFd;

    let path = std::env::temp_dir().join(format!(
        "rocddi-ais-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)?;
    file.write_all(b"prefix........suffix")?;

    let source = *b"rocddi";
    let mut copied = u64::MAX;
    let mut status = i32::MIN;
    // SAFETY: source is readable and file remains live for the transfer.
    assert_eq!(
        unsafe {
            ais_transfer(
                file.as_raw_fd(),
                source.as_ptr() as usize,
                source.len(),
                6,
                &raw mut copied,
                &raw mut status,
                AisOperation::Write,
            )
        },
        SUCCESS
    );
    assert_eq!(copied, source.len() as u64);
    assert_eq!(status, 0);

    let mut destination = [0u8; 9];
    copied = u64::MAX;
    status = i32::MIN;
    // SAFETY: destination is writable and file remains live for the transfer.
    assert_eq!(
        unsafe {
            ais_transfer(
                file.as_raw_fd(),
                destination.as_mut_ptr() as usize,
                destination.len(),
                6,
                &raw mut copied,
                &raw mut status,
                AisOperation::Read,
            )
        },
        SUCCESS
    );
    assert_eq!(copied, destination.len() as u64);
    assert_eq!(status, 0);
    assert_eq!(&destination, b"rocddi..s");

    file.seek(SeekFrom::Start(0))?;
    let mut contents = Vec::new();
    file.read_to_end(&mut contents)?;
    assert_eq!(&contents, b"prefixrocddi..suffix");

    copied = u64::MAX;
    status = i32::MIN;
    // SAFETY: A zero-byte transfer borrows no host storage.
    assert_eq!(
        unsafe {
            ais_transfer(
                file.as_raw_fd(),
                0,
                0,
                0,
                &raw mut copied,
                &raw mut status,
                AisOperation::Read,
            )
        },
        SUCCESS
    );
    assert_eq!((copied, status), (0, 0));

    copied = u64::MAX;
    status = i32::MIN;
    // SAFETY: The source is readable; Linux reports the invalid descriptor.
    assert_eq!(
        unsafe {
            ais_transfer(
                -1,
                source.as_ptr() as usize,
                source.len(),
                0,
                &raw mut copied,
                &raw mut status,
                AisOperation::Write,
            )
        },
        INVALID_ARGUMENT
    );
    assert_eq!((copied, status), (0, -libc::EBADF));
    drop(file);
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
/// Verifies that deallocation callback entry points match the public ABI.
fn deallocation_callback_entry_points_match_the_public_abi() {
    let _: unsafe extern "C" fn(*mut c_void, DeallocationCallbackFn, *mut c_void) -> Status =
        hsa_amd_register_deallocation_callback;
    let _: unsafe extern "C" fn(*mut c_void, DeallocationCallbackFn) -> Status =
        hsa_amd_deregister_deallocation_callback;
}

#[test]
/// Verifies that migration entry points match the public ABI.
fn migration_entry_points_match_the_public_abi() {
    let _: unsafe extern "C" fn(HsaMemoryPool, HsaMemoryPool, *mut bool) -> Status =
        hsa_amd_memory_pool_can_migrate;
    let _: unsafe extern "C" fn(*const c_void, HsaMemoryPool, u32) -> Status =
        hsa_amd_memory_migrate;
}

#[test]
/// Verifies that base memory entry points match the public ABI.
fn base_memory_entry_points_match_the_public_abi() {
    let _: unsafe extern "C" fn(HsaRegion, usize, *mut *mut c_void) -> Status = hsa_memory_allocate;
    let _: unsafe extern "C" fn(*mut c_void) -> Status = hsa_memory_free;
    let _: extern "C" fn(*mut c_void, usize) -> Status = hsa_memory_register;
    let _: extern "C" fn(*mut c_void, usize) -> Status = hsa_memory_deregister;
    let _: extern "C" fn(*mut c_void, HsaAgent, u32) -> Status = hsa_memory_assign_agent;
    let _: unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> Status = hsa_memory_copy;
}

#[test]
/// Verifies that zero length memory operations skip address resolution.
fn zero_length_memory_operations_skip_address_resolution() {
    let aligned = align_of::<u32>() as *mut c_void;
    assert_eq!(memory_copy_has_work(aligned, aligned, 0), Ok(false));
    assert_eq!(
        memory_copy_has_work(aligned, aligned, isize::MAX as usize + 1),
        Err(INVALID_ARGUMENT)
    );
    assert_eq!(memory_fill_size(aligned, 0), Ok(None));

    assert_eq!(
        memory_copy_has_work(std::ptr::null_mut(), aligned, 0),
        Err(INVALID_ARGUMENT)
    );
    assert_eq!(
        memory_fill_size(std::ptr::null_mut(), 0),
        Err(INVALID_ARGUMENT)
    );
    assert_eq!(
        memory_fill_size((align_of::<u32>() + 1) as *mut c_void, 0),
        Err(INVALID_ARGUMENT)
    );
    assert_eq!(
        memory_fill_size(aligned, isize::MAX as usize / size_of::<u32>() + 1),
        Err(INVALID_ARGUMENT)
    );
}

#[test]
/// Verifies that rectangular copy entry point matches the public ABI.
fn rectangular_copy_entry_point_matches_the_public_abi() {
    let _: unsafe extern "C" fn(
        *const HsaPitchedPtr,
        *const HsaDim3,
        *const HsaPitchedPtr,
        *const HsaDim3,
        *const HsaDim3,
        HsaAgent,
        u32,
        u32,
        *const HsaSignal,
        HsaSignal,
    ) -> Status = hsa_amd_memory_async_copy_rect;
    assert_eq!(size_of::<HsaPitchedPtr>(), 24);
    assert_eq!(align_of::<HsaPitchedPtr>(), 8);
    assert_eq!(std::mem::offset_of!(HsaPitchedPtr, base), 0);
    assert_eq!(std::mem::offset_of!(HsaPitchedPtr, pitch), 8);
    assert_eq!(std::mem::offset_of!(HsaPitchedPtr, slice), 16);
}

#[test]
/// Verifies that batch copy entry point and descriptor match the public ABI.
fn batch_copy_entry_point_and_descriptor_match_the_public_abi() {
    let _: unsafe extern "C" fn(*const HsaAmdMemoryCopyOp, u32, u32, *const HsaSignal) -> Status =
        hsa_amd_memory_async_batch_copy;
    assert_eq!(size_of::<HsaAmdMemoryCopyWait>(), 32);
    assert_eq!(align_of::<HsaAmdMemoryCopyWait>(), 8);
    assert_eq!(size_of::<HsaAmdMemoryCopySignal>(), 24);
    assert_eq!(align_of::<HsaAmdMemoryCopySignal>(), 8);
    assert_eq!(size_of::<HsaAmdMemoryCopyOp>(), 128);
    assert_eq!(align_of::<HsaAmdMemoryCopyOp>(), 8);
    assert_eq!(std::mem::offset_of!(HsaAmdMemoryCopyOp, source), 16);
    assert_eq!(std::mem::offset_of!(HsaAmdMemoryCopyOp, size), 48);
    assert_eq!(std::mem::offset_of!(HsaAmdMemoryCopyOp, wait), 64);
    assert_eq!(std::mem::offset_of!(HsaAmdMemoryCopyOp, signal), 96);
    assert_eq!(std::mem::offset_of!(HsaAmdMemoryCopyOp, reserved), 120);
}

#[test]
/// Verifies that async copy entry points preserve no init validation.
fn async_copy_entry_points_preserve_no_init_validation() {
    let agent = HsaAgent { handle: 0 };
    let completion = HsaSignal { handle: 1 };
    let dependency = HsaSignal { handle: 2 };
    let mut destination = 0x5a_u8;
    let source = 0xa5_u8;
    assert_eq!(
        unsafe {
            hsa_amd_memory_async_copy(
                (&raw mut destination).cast(),
                agent,
                (&raw const source).cast(),
                agent,
                1,
                1,
                &raw const dependency,
                completion,
            )
        },
        NOT_INITIALIZED
    );
    assert_eq!(
        unsafe {
            hsa_amd_memory_async_copy_on_engine(
                (&raw mut destination).cast(),
                agent,
                (&raw const source).cast(),
                agent,
                1,
                1,
                &raw const dependency,
                completion,
                1,
                true,
            )
        },
        NOT_INITIALIZED
    );
    assert_eq!(
        unsafe { hsa_amd_memory_async_batch_copy(std::ptr::null(), 1, 1, &raw const dependency) },
        NOT_INITIALIZED
    );
    assert_eq!(
        unsafe {
            hsa_amd_memory_async_copy_rect(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                agent,
                1,
                1,
                &raw const dependency,
                completion,
            )
        },
        NOT_INITIALIZED
    );
    assert_eq!(destination, 0x5a);
}

#[test]
/// Verifies that SVM entry points match the public ABI.
fn svm_entry_points_match_the_public_abi() {
    assert_eq!(size_of::<HsaAmdSvmAttributePair>(), 16);
    assert_eq!(align_of::<HsaAmdSvmAttributePair>(), 8);
    let _: unsafe extern "C" fn(*mut c_void, usize, *mut HsaAmdSvmAttributePair, usize) -> Status =
        hsa_amd_svm_attributes_set;
    let _: unsafe extern "C" fn(*mut c_void, usize, *mut HsaAmdSvmAttributePair, usize) -> Status =
        hsa_amd_svm_attributes_get;
    let _: unsafe extern "C" fn(
        *mut c_void,
        usize,
        HsaAgent,
        u32,
        *const HsaSignal,
        HsaSignal,
    ) -> Status = hsa_amd_svm_prefetch_async;
    let _: unsafe extern "C" fn(
        *mut *mut c_void,
        *mut usize,
        u32,
        u32,
        *const HsaSignal,
        HsaSignal,
    ) -> Status = hsa_amd_svm_discard_batch_async;
    let _: unsafe extern "C" fn(
        *mut *mut c_void,
        *mut usize,
        u32,
        *const HsaAgent,
        u32,
        u32,
        *const HsaSignal,
        HsaSignal,
    ) -> Status = hsa_amd_svm_discard_and_prefetch_batch_async;
}

#[test]
/// Verifies that SVM ranges cover each touched page.
fn svm_ranges_cover_each_touched_page() {
    let page = current_host_page().unwrap();
    let page_address = page as u64;
    let interior = (page + 0x123) as *mut c_void;
    assert_eq!(svm_range(interior, 1), Ok((page_address, page_address)));
    assert_eq!(
        svm_range(interior, page),
        Ok((page_address, page_address * 2))
    );
    assert_eq!(svm_range(std::ptr::null_mut(), 1), Err(INVALID_ARGUMENT));
    assert_eq!(svm_range(page as *mut c_void, 0), Err(INVALID_ARGUMENT));
}

#[cfg(target_os = "linux")]
#[test]
/// Verifies that portable close works without an initialized runtime.
fn portable_close_works_without_an_initialized_runtime() {
    use std::os::fd::IntoRawFd;

    let descriptor = std::fs::File::open("/dev/null").map_or(-1, IntoRawFd::into_raw_fd);
    assert_eq!(hsa_amd_portable_close_dmabuf(descriptor), SUCCESS);
    assert_eq!(hsa_amd_portable_close_dmabuf(-1), RESOURCE_FREE);
}

#[test]
/// Verifies that portable export checks initialization before arguments.
fn portable_export_checks_initialization_before_arguments() {
    assert!(lock().is_ok_and(|runtime| runtime.as_ref().is_none()));

    let mut descriptor = -1;
    let mut offset = u64::MAX;
    // SAFETY: The runtime is uninitialized, so ROCr-compatible validation
    // returns before dereferencing any of the deliberately invalid inputs.
    assert_eq!(
        unsafe {
            hsa_amd_portable_export_dmabuf(
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        NOT_INITIALIZED
    );
    // ROCr only consumes the PCIe bit and ignores the remaining bits.
    assert_eq!(
        unsafe {
            hsa_amd_portable_export_dmabuf_v2(
                std::ptr::dangling::<c_void>(),
                1,
                &raw mut descriptor,
                &raw mut offset,
                u64::MAX,
            )
        },
        NOT_INITIALIZED
    );
    assert_eq!(descriptor, -1);
    assert_eq!(offset, u64::MAX);
}

#[test]
/// Verifies that memory lock checks initialization before arguments.
fn memory_lock_checks_initialization_before_arguments() {
    assert!(lock().is_ok_and(|runtime| runtime.as_ref().is_none()));

    let mut agent_ptr = usize::MAX as *mut c_void;
    // SAFETY: An uninitialized runtime returns before inspecting the
    // deliberately invalid input pointers.
    assert_eq!(
        unsafe {
            hsa_amd_memory_lock(
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                0,
                &raw mut agent_ptr,
            )
        },
        NOT_INITIALIZED
    );
    assert_eq!(agent_ptr, usize::MAX as *mut c_void);
    // The uncached pool-allocation flag is accepted by ROCr and reaches
    // its host-memory registration path.
    assert_eq!(
        unsafe {
            hsa_amd_memory_lock_to_pool(
                std::ptr::dangling_mut::<c_void>(),
                1,
                std::ptr::null(),
                0,
                HsaMemoryPool {
                    handle: CPU_POOL_COARSE,
                },
                ALLOC_UNCACHED,
                &raw mut agent_ptr,
            )
        },
        NOT_INITIALIZED
    );
    assert_eq!(agent_ptr, usize::MAX as *mut c_void);
}

#[test]
/// Verifies that CPU pool allocations preserve their cache policy.
fn cpu_pool_allocations_preserve_their_cache_policy() {
    for (pool, cache) in [
        (CPU_POOL_FINE, HostMappingPolicy::Fine),
        (CPU_POOL_EXTENDED, HostMappingPolicy::Extended),
        (CPU_POOL_COARSE, HostMappingPolicy::Coarse),
    ] {
        assert_eq!(
            cpu_pool_memory_kind(
                HsaMemoryPool { handle: pool },
                DriverContextLifetime::Process,
                0
            ),
            MemoryKind::OwnedHost { policy: cache }
        );
    }
    assert_eq!(
        cpu_pool_memory_kind(
            HsaMemoryPool {
                handle: CPU_POOL_KERNARG,
            },
            DriverContextLifetime::Process,
            0
        ),
        MemoryKind::System
    );
    for pool in [CPU_POOL_FINE, CPU_POOL_EXTENDED, CPU_POOL_COARSE] {
        assert_eq!(
            cpu_pool_memory_kind(
                HsaMemoryPool { handle: pool },
                DriverContextLifetime::Session,
                0
            ),
            MemoryKind::System
        );
    }
}

#[test]
/// Verifies the GPU pool handle classes used by enumeration.
fn gpu_pool_handle_classes_are_stable() {
    let index = 2;
    let handle = |kind| crate::agent::Agents::gpu_pool(index, kind).handle;
    let pools = gpu_agent_pools(index, false, false)
        .into_iter()
        .map(|pool| pool.handle)
        .collect::<Vec<_>>();
    assert_eq!(
        pools,
        [handle(GpuPoolKind::Coarse), handle(GpuPoolKind::Group)]
    );
    let fine_pools = gpu_agent_pools(index, true, false)
        .into_iter()
        .map(|pool| pool.handle)
        .collect::<Vec<_>>();
    assert_eq!(
        fine_pools,
        [
            handle(GpuPoolKind::Coarse),
            handle(GpuPoolKind::Fine),
            handle(GpuPoolKind::Group),
        ]
    );

    let extended_pools = gpu_agent_pools(index, true, true)
        .into_iter()
        .map(|pool| pool.handle)
        .collect::<Vec<_>>();
    assert_eq!(
        extended_pools,
        [
            handle(GpuPoolKind::Coarse),
            handle(GpuPoolKind::ExtendedFine),
            handle(GpuPoolKind::Fine),
            handle(GpuPoolKind::Group),
        ]
    );
}

#[test]
fn allocation_limits_distinguish_regions_from_aggregate_pools() {
    const PAGE: usize = 4096;
    // Two unequal CPU banks share the AMD limit. A legacy allocation must
    // fit entirely in its selected region after rounding to whole pages.
    let banks = [2 * PAGE + 1, 3 * PAGE];
    let aggregate = 5 * PAGE;
    for (bank, pages) in banks.into_iter().zip([2, 3]) {
        assert_eq!(
            AllocationApi::Region.system_maximum(bank, aggregate, PAGE),
            pages * PAGE
        );
        assert_eq!(
            AllocationApi::Pool.system_maximum(bank, aggregate, PAGE),
            aggregate
        );
    }
    let lds = 64 * 1024;
    assert_eq!(
        AllocationApi::Region.gpu_maximum(GpuPoolKind::Group, lds, PAGE),
        lds
    );
    assert_eq!(
        AllocationApi::Pool.gpu_maximum(GpuPoolKind::Group, lds, PAGE),
        0
    );
}

#[test]
/// Verifies that agent pool access matches `ROCr` relationships.
fn agent_pool_access_matches_rocr_relationships() {
    assert_eq!(
        pool_access(true, PoolStorage::System, false, false),
        POOL_ACCESS_DEFAULT
    );
    assert_eq!(
        pool_access(true, PoolStorage::LocalCoarse, false, false),
        POOL_ACCESS_DEFAULT
    );
    assert_eq!(
        pool_access(true, PoolStorage::Group, false, false),
        POOL_ACCESS_DEFAULT
    );
    assert_eq!(
        pool_access(false, PoolStorage::System, true, false),
        POOL_ACCESS_DISALLOWED
    );
    assert_eq!(
        pool_access(false, PoolStorage::LocalCoarse, true, false),
        POOL_ACCESS_DISALLOWED
    );
    assert_eq!(
        pool_access(false, PoolStorage::LocalCoarse, false, false),
        POOL_ACCESS_NEVER
    );
    assert_eq!(
        pool_access(false, PoolStorage::LocalFine, true, true),
        POOL_ACCESS_DISALLOWED
    );
    assert_eq!(
        pool_access(false, PoolStorage::LocalFine, true, false),
        POOL_ACCESS_NEVER
    );
    assert_eq!(
        pool_access(false, PoolStorage::Group, true, true),
        POOL_ACCESS_NEVER
    );
}

#[test]
/// Verifies that topology link types use the HSA AMD encoding.
fn topology_link_types_use_the_hsa_amd_encoding() {
    assert_eq!(hsa_link_type(MemoryLinkType::HyperTransport), 0);
    assert_eq!(hsa_link_type(MemoryLinkType::Qpi), 1);
    assert_eq!(hsa_link_type(MemoryLinkType::Pcie), 2);
    assert_eq!(hsa_link_type(MemoryLinkType::Infiniband), 3);
    assert_eq!(hsa_link_type(MemoryLinkType::Xgmi), 4);
    assert_eq!(hsa_link_type(MemoryLinkType::Unknown), 0);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
fn imported_vmem_pointer_info_preserves_automatic_copy_routing() {
    use crate::api::signal::{core::*, wait::*};
    use std::os::fd::{FromRawFd, OwnedFd};

    assert_eq!(crate::hsa_init(), SUCCESS);
    let gpu = HsaAgent {
        handle: GPU_AGENT_BASE,
    };
    let pool = crate::agent::Agents::gpu_pool(0, GpuPoolKind::Coarse);
    let size = 64 * 1024;
    let pattern = 0x5a37_c901;
    let mut original = HsaAmdVmemAllocHandle { handle: 0 };
    let mut source_handle = HsaAmdVmemAllocHandle { handle: 0 };
    let mut imported = HsaAmdVmemAllocHandle { handle: 0 };
    let mut source = std::ptr::null_mut();
    let mut destination = std::ptr::null_mut();
    let mut fd = -1;
    let mut completion = HsaSignal { handle: 0 };
    // SAFETY: Outputs are writable, returned mappings and signal are retained
    // until the copy completes. On a failure, the runtime retains all native
    // operands until this isolated test process exits.
    unsafe {
        assert_eq!(
            hsa_amd_vmem_handle_create(pool, size, MEMORY_TYPE_NONE, 0, &raw mut original),
            SUCCESS
        );
        assert_eq!(
            hsa_amd_vmem_handle_create(pool, size, MEMORY_TYPE_NONE, 0, &raw mut source_handle),
            SUCCESS
        );
        assert_eq!(
            hsa_amd_vmem_export_shareable_handle(&raw mut fd, original, 0),
            SUCCESS
        );
        let fd_owner = OwnedFd::from_raw_fd(fd);
        assert_eq!(
            hsa_amd_vmem_import_shareable_handle(fd, &raw mut imported),
            SUCCESS
        );
        drop(fd_owner);
        assert_eq!(
            hsa_amd_vmem_address_reserve_align(&raw mut source, size, 0, 0, 0),
            SUCCESS
        );
        assert_eq!(
            hsa_amd_vmem_address_reserve(&raw mut destination, size, 0, 0),
            SUCCESS
        );
        for (address, handle) in [(source, source_handle), (destination, imported)] {
            assert_eq!(hsa_amd_vmem_map(address, size, 0, handle, 0), SUCCESS);
            let access = HsaAmdMemoryAccessDesc {
                agent_handle: gpu,
                permissions: ACCESS_PERMISSION_RW,
            };
            assert_eq!(
                hsa_amd_vmem_set_access(address, size, &raw const access, 1),
                SUCCESS
            );
        }
        for (address, expected_owner) in [(source, gpu.handle), (destination, 0)] {
            // All-zero pointer-info storage is a valid initialized ABI record.
            let mut info: HsaAmdPointerInfo = std::mem::zeroed();
            info.size = size_of::<HsaAmdPointerInfo>() as u32;
            assert_eq!(
                hsa_amd_pointer_info(
                    address,
                    &raw mut info,
                    None,
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                SUCCESS
            );
            assert_eq!(info.agent_owner.handle, expected_owner);
            if expected_owner == 0 {
                assert_eq!(info.global_flags, 0);
                assert_eq!(info.alloc_flags, 0);
            }
        }
        {
            let guard = lock().unwrap();
            let runtime = guard.as_ref().unwrap();
            let route = resolve_sync_gpu_copy(
                runtime,
                destination as usize,
                source as usize,
                size,
                Err(INVALID_ALLOCATION),
                Err(INVALID_ALLOCATION),
            )
            .unwrap();
            assert!(matches!(route.route, SyncGpuCopyRoute::Direct { .. }));
        }
        assert_eq!(hsa_amd_memory_fill(source, pattern, size / 4), SUCCESS);
        assert_eq!(
            hsa_signal_create(1, 0, std::ptr::null(), &raw mut completion),
            SUCCESS
        );
        let automatic = HsaAgent { handle: 0 };
        for (dst, src) in [(automatic, automatic), (gpu, automatic), (automatic, gpu)] {
            assert_eq!(
                hsa_amd_memory_async_copy(
                    destination,
                    dst,
                    source,
                    src,
                    0,
                    0,
                    std::ptr::null(),
                    completion
                ),
                SUCCESS
            );
        }
        let mut engines = 0;
        if hsa_amd_memory_copy_engine_status(gpu, gpu, &raw mut engines) == SUCCESS {
            assert_ne!(engines, 0);
            assert_eq!(
                hsa_amd_memory_async_copy_on_engine(
                    destination,
                    automatic,
                    source,
                    automatic,
                    0,
                    0,
                    std::ptr::null(),
                    completion,
                    engines & engines.wrapping_neg(),
                    true
                ),
                SUCCESS
            );
        }
        assert_eq!(
            crate::api::signal::atomic::hsa_signal_load_scacquire(completion),
            1
        );
        assert_eq!(
            hsa_amd_memory_async_copy(
                destination,
                automatic,
                source,
                automatic,
                size,
                0,
                std::ptr::null(),
                completion
            ),
            SUCCESS
        );
        let frequency = rocddi::host::clock::info().frequency_hz;
        assert_eq!(
            hsa_signal_wait_scacquire(
                completion,
                SIGNAL_CONDITION_EQ,
                0,
                frequency * 5,
                WAIT_STATE_BLOCKED
            ),
            0
        );
        let host_access = HsaAmdMemoryAccessDesc {
            agent_handle: HsaAgent { handle: CPU_AGENT },
            permissions: ACCESS_PERMISSION_RO,
        };
        assert_eq!(
            hsa_amd_vmem_set_access(destination, size, &raw const host_access, 1),
            SUCCESS
        );
        let mut info: HsaAmdPointerInfo = std::mem::zeroed();
        info.size = size_of::<HsaAmdPointerInfo>() as u32;
        assert_eq!(
            hsa_amd_pointer_info(
                destination,
                &raw mut info,
                None,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
            SUCCESS
        );
        assert_eq!(info.host_base_address, destination);
        assert_eq!(info.alloc_flags, 0);
        assert!(
            std::slice::from_raw_parts(destination.cast::<u32>(), size / 4)
                .iter()
                .all(|&value| value == pattern)
        );
        assert_eq!(hsa_signal_destroy(completion), SUCCESS);
        for address in [source, destination] {
            assert_eq!(hsa_amd_vmem_unmap(address, size), SUCCESS);
            assert_eq!(hsa_amd_vmem_address_free(address, size), SUCCESS);
        }
        for handle in [source_handle, imported, original] {
            assert_eq!(hsa_amd_vmem_handle_release(handle), SUCCESS);
        }
    }
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
}

#[test]
fn vmem_flags_preserve_the_full_abi_width_and_local_cache_policy() {
    use super::virtual_memory::vmem_options;
    use rocddi::memory::device::VirtualMemoryOptions;

    for memory_type in 0..=1 {
        for bits in 0_u32..16 {
            let result = vmem_options(memory_type, u64::from(bits));
            if bits & 2 != 0 {
                assert_eq!(result, Err(INVALID_ALLOCATION));
                continue;
            }
            let pcie = bits & 1 != 0;
            let executable = bits & 4 != 0;
            let uncached = bits & 8 != 0;
            assert_eq!(
                result,
                Ok((
                    bits,
                    VirtualMemoryOptions {
                        pinned: memory_type == 1,
                        uncached,
                        executable,
                    }
                ))
            );
            for pool in [
                GpuPoolKind::Coarse,
                GpuPoolKind::Fine,
                GpuPoolKind::ExtendedFine,
            ] {
                assert_eq!(
                    gpu_pool_memory_kind(pool, false, bits),
                    MemoryKind::DeviceLocal {
                        host_visible: false,
                        coherent: pool != GpuPoolKind::Coarse || pcie || uncached,
                        extended_coherent: pool == GpuPoolKind::ExtendedFine && !uncached,
                        uncached,
                        contiguous: false,
                    }
                );
            }
        }
    }
    for bit in 4..64 {
        assert_eq!(vmem_options(0, (1_u64 << bit) | 2), Err(INVALID_ARGUMENT));
    }
    assert_eq!(vmem_options(2, 0), Err(INVALID_ARGUMENT));
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
fn idle_pool_bytes_follow_the_owner_and_public_registration() {
    use crate::api::memory::allocation::{hsa_amd_memory_pool_allocate, hsa_amd_memory_pool_free};
    let pool = crate::agent::Agents::gpu_pool(0, GpuPoolKind::Coarse);
    let snapshot = || {
        let guard = lock().unwrap();
        let state = &guard.as_ref().unwrap().memory_state;
        [GPU_AGENT_BASE, GPU_AGENT_BASE + 1]
            .map(|handle| state.reclaimable_vram(HsaAgent { handle }))
    };
    assert_eq!(crate::hsa_init(), SUCCESS);
    assert_eq!(snapshot(), [0, 0]);
    let mut first = std::ptr::null_mut();
    let mut second = std::ptr::null_mut();
    // SAFETY: Both outputs are live through publication. Free each registration
    // exactly once. No pointer is dereferenced after its registration ends.
    unsafe {
        assert_eq!(
            hsa_amd_memory_pool_allocate(pool, 17, 0, &raw mut first),
            SUCCESS
        );
        assert_eq!(hsa_amd_memory_pool_free(first), SUCCESS);
        let idle = snapshot();
        assert!(idle[0] >= 4096);
        assert_eq!(idle[1], 0);
        assert_eq!(
            hsa_amd_memory_pool_allocate(pool, 31, 0, &raw mut second),
            SUCCESS
        );
        assert_eq!(first, second);
        assert_eq!(snapshot(), [0, 0]);
        assert_eq!(hsa_amd_memory_pool_free(second), SUCCESS);
        assert_eq!(snapshot(), idle);
    }
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
fn vmem_creation_flags_and_explicit_access_have_independent_lifetimes() {
    let gpu = HsaAgent {
        handle: GPU_AGENT_BASE,
    };
    let cpu = HsaAgent { handle: CPU_AGENT };
    let size = 64 * 1024;
    assert_eq!(crate::hsa_init(), SUCCESS);
    // SAFETY: Each output lives through its synchronous call. The reservation
    // and backing remain live through unmap. No mapped bytes are dereferenced.
    unsafe {
        for pool in [
            crate::agent::Agents::gpu_pool(0, GpuPoolKind::Coarse),
            crate::agent::Agents::cpu_pool(0, CpuPoolKind::Fine),
        ] {
            let mut memory = HsaAmdVmemAllocHandle { handle: u64::MAX };
            let mut address = std::ptr::dangling_mut::<c_void>();
            assert_eq!(
                hsa_amd_memory_pool_allocate(pool, size, ALLOC_CONTIGUOUS, &raw mut address),
                INVALID_ALLOCATION
            );
            assert_eq!(address, std::ptr::dangling_mut());
            assert_eq!(
                hsa_amd_vmem_handle_create(
                    pool,
                    size,
                    MEMORY_TYPE_NONE,
                    u64::from(ALLOC_CONTIGUOUS),
                    &raw mut memory
                ),
                INVALID_ALLOCATION
            );
            assert_eq!(memory.handle, u64::MAX);

            let flags = u64::from(ALLOC_PCIE | ALLOC_EXECUTABLE);
            assert_eq!(
                hsa_amd_vmem_handle_create(pool, size, MEMORY_TYPE_NONE, flags, &raw mut memory),
                SUCCESS
            );
            assert_eq!(
                hsa_amd_vmem_address_reserve(&raw mut address, size, 0, 0),
                SUCCESS
            );
            assert_eq!(hsa_amd_vmem_map(address, size, 0, memory, 0), SUCCESS);
            assert_eq!(hsa_amd_vmem_handle_release(memory), SUCCESS);

            let mut observed = u32::MAX;
            assert_eq!(
                hsa_amd_vmem_get_access(address, &raw mut observed, gpu),
                INVALID_ALLOCATION
            );
            assert_eq!(observed, u32::MAX);
            for (agent, permissions) in [
                (gpu, ACCESS_PERMISSION_RW),
                (cpu, ACCESS_PERMISSION_RO),
                (cpu, ACCESS_PERMISSION_NONE),
                (gpu, ACCESS_PERMISSION_NONE),
                (gpu, ACCESS_PERMISSION_RW | ACCESS_PERMISSION_EX),
            ] {
                let grant = HsaAmdMemoryAccessDesc {
                    permissions,
                    agent_handle: agent,
                };
                assert_eq!(
                    hsa_amd_vmem_set_access(address, size, &raw const grant, 1),
                    SUCCESS
                );
                assert_eq!(
                    hsa_amd_vmem_get_access(address, &raw mut observed, agent),
                    SUCCESS
                );
                assert_eq!(observed, permissions);
                if agent == cpu && permissions == ACCESS_PERMISSION_RO {
                    let invalid = HsaAmdMemoryAccessDesc {
                        permissions: ACCESS_PERMISSION_EX,
                        agent_handle: cpu,
                    };
                    assert_eq!(
                        hsa_amd_vmem_set_access(address, size, &raw const invalid, 1),
                        INVALID_ARGUMENT
                    );
                    assert_eq!(
                        hsa_amd_vmem_get_access(address, &raw mut observed, cpu),
                        SUCCESS
                    );
                    assert_eq!(observed, ACCESS_PERMISSION_RO);
                }
            }
            let mut info: HsaAmdPointerInfo = std::mem::zeroed();
            info.size = size_of::<HsaAmdPointerInfo>() as u32;
            assert_eq!(
                hsa_amd_pointer_info(
                    address,
                    &raw mut info,
                    None,
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                SUCCESS
            );
            assert_eq!(info.global_flags, POOL_FLAG_FINE);
            assert!(info.host_base_address.is_null());
            let expected = if cpu_pool(pool) {
                POINTER_ALLOC_NONPAGED | POINTER_ALLOC_ATOMIC_FULL
            } else {
                POINTER_ALLOC_ATOMIC_PARTIAL
            };
            assert_eq!(info.alloc_flags, expected | POINTER_ALLOC_EXECUTABLE);
            assert_eq!(hsa_amd_vmem_unmap(address, size), SUCCESS);
            assert_eq!(hsa_amd_vmem_address_free(address, size), SUCCESS);
        }
    }
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
}

#[test]
fn incomplete_device_revoke_withdraws_the_grant_and_keeps_the_retry_owner() {
    // Model successful VA removal followed by a failed native handle release.
    let mut access = VmemAccess {
        permissions: ACCESS_PERMISSION_RW,
        owner: VmemAccessOwner::Device(0_u32),
    };
    assert_eq!(access.reported_permissions(), Ok(ACCESS_PERMISSION_RW));
    for expected in 0..2 {
        assert!(
            access
                .revoke_device_with(|attempts| {
                    assert_eq!(*attempts, expected);
                    *attempts += 1;
                    Err(rocddi::Error::Operation {
                        kind: rocddi::ErrorKind::Busy,
                        detail: "scripted handle release",
                    })
                })
                .is_err()
        );
        // Copy routing sees no usable grant. Neither a repeated RW grant
        // nor NONE can take the equality shortcut during pending cleanup.
        assert_eq!(access.permissions, ACCESS_PERMISSION_NONE);
        assert_eq!(access.reported_permissions(), Err(ERROR));
    }
    access
        .revoke_device_with(|attempts| {
            assert_eq!(*attempts, 2);
            Ok(())
        })
        .unwrap();
    assert_eq!(access.reported_permissions(), Ok(ACCESS_PERMISSION_NONE));
    assert!(matches!(access.owner, VmemAccessOwner::None));
}

#[test]
fn incomplete_host_revoke_withdraws_all_shared_grants_until_retry_succeeds() {
    let grant = |permissions| VmemAccess {
        permissions,
        owner: VmemAccessOwner::Host,
    };
    let mut access = HashMap::from([
        (1, grant(ACCESS_PERMISSION_RO)),
        (2, grant(ACCESS_PERMISSION_WO)),
        (3, VmemAccess::none()),
    ]);
    let mut host = Some(0_u32);
    for expected in 0..2 {
        assert!(
            revoke_host_with(&mut access, &mut host, |attempts| {
                assert_eq!(*attempts, expected);
                *attempts += 1;
                Err(rocddi::Error::Operation {
                    kind: rocddi::ErrorKind::Busy,
                    detail: "scripted host reservation restoration",
                })
            })
            .is_err()
        );
        assert_eq!(host, Some(expected + 1));
        for agent in [1, 2] {
            assert_eq!(access[&agent].permissions, ACCESS_PERMISSION_NONE);
            assert_eq!(access[&agent].reported_permissions(), Err(ERROR));
        }
        assert_eq!(
            access[&3].reported_permissions(),
            Ok(ACCESS_PERMISSION_NONE)
        );
    }
    revoke_host_with(&mut access, &mut host, |_| Ok(())).unwrap();
    assert!(host.is_none());
    for grant in access.values() {
        assert_eq!(grant.reported_permissions(), Ok(ACCESS_PERMISSION_NONE));
        assert!(matches!(grant.owner, VmemAccessOwner::None));
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
fn imported_system_placement_does_not_invent_allocation_properties() {
    use std::os::fd::{FromRawFd, OwnedFd};

    assert_eq!(crate::hsa_init(), SUCCESS);
    let pool = crate::agent::Agents::cpu_pool(0, CpuPoolKind::Fine);
    let size = 64 * 1024;
    let mut original = HsaAmdVmemAllocHandle { handle: 0 };
    let mut imported = HsaAmdVmemAllocHandle { handle: 0 };
    let mut address = std::ptr::null_mut();
    let mut fd = -1;
    // SAFETY: Outputs are writable and the exported descriptor transfers to
    // the test. Both handles and the reservation outlive the mapping.
    unsafe {
        assert_eq!(
            hsa_amd_vmem_handle_create(
                pool,
                size,
                MEMORY_TYPE_NONE,
                u64::from(ALLOC_UNCACHED),
                &raw mut original
            ),
            SUCCESS
        );
        assert_eq!(
            hsa_amd_vmem_export_shareable_handle(&raw mut fd, original, 0),
            SUCCESS
        );
        let descriptor = OwnedFd::from_raw_fd(fd);
        assert_eq!(
            hsa_amd_vmem_import_shareable_handle(fd, &raw mut imported),
            SUCCESS
        );
        drop(descriptor);
        assert_eq!(
            hsa_amd_vmem_address_reserve(&raw mut address, size, 0, 0),
            SUCCESS
        );
        assert_eq!(hsa_amd_vmem_map(address, size, 0, imported, 0), SUCCESS);
        {
            let guard = lock().unwrap();
            let runtime = guard.as_ref().unwrap();
            let placement = pointer_description(runtime, address as usize).unwrap();
            assert_eq!(placement.global_flags, 0);
            assert_eq!(placement.alloc_flags, 0);
            let public = pointer_info_description(runtime, address as usize).unwrap();
            assert_eq!(public.owner.handle, 0);
            assert_eq!(public.global_flags, 0);
            assert_eq!(public.alloc_flags, 0);
        }
        assert_eq!(hsa_amd_vmem_unmap(address, size), SUCCESS);
        assert_eq!(hsa_amd_vmem_address_free(address, size), SUCCESS);
        assert_eq!(hsa_amd_vmem_handle_release(imported), SUCCESS);
        assert_eq!(hsa_amd_vmem_handle_release(original), SUCCESS);
    }
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
}

#[test]
#[ignore = "requires a GPU provider and isolated HSA session"]
fn empty_cpu_bank_disables_only_the_region_while_another_bank_can_allocate() {
    assert_eq!(crate::hsa_init(), SUCCESS);
    {
        let mut guard = crate::lifecycle::lock().unwrap();
        let runtime = guard.as_mut().unwrap();
        assert!(!runtime.agents.gpus.is_empty());
        let pool = crate::agent::Agents::cpu_pool(0, CpuPoolKind::Fine);
        let page = runtime.agents.host_page_size;
        let aggregate = runtime.agents.system_alloc_max_bytes;
        assert!(aggregate >= page);

        // Model a CPU with no local bank and memory on another node. Keep
        // the topology change private to this locked interval.
        let original = runtime.agents.cpus[0].memory_bytes;
        for capacity in [0, page - 1, page] {
            runtime.agents.cpus[0].memory_bytes = capacity;
            for (api, maximum) in [
                (
                    AllocationApi::Region,
                    if capacity < page { 0 } else { page },
                ),
                (AllocationApi::Pool, aggregate),
            ] {
                let mut allowed = maximum == 0;
                // SAFETY: Each output matches its attribute and is writable.
                unsafe {
                    assert_eq!(
                        pool::memory_pool_get_info(
                            runtime,
                            pool,
                            POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                            (&raw mut allowed).cast(),
                            api
                        ),
                        SUCCESS
                    );
                    assert_eq!(allowed, maximum >= page);
                    for (attribute, expected) in [
                        (POOL_INFO_ALLOC_MAX_SIZE, maximum),
                        (
                            POOL_INFO_RUNTIME_ALLOC_GRANULE,
                            if allowed { page } else { 0 },
                        ),
                        (
                            POOL_INFO_RUNTIME_ALLOC_ALIGNMENT,
                            if allowed { page } else { 0 },
                        ),
                    ] {
                        let mut actual = usize::MAX;
                        assert_eq!(
                            pool::memory_pool_get_info(
                                runtime,
                                pool,
                                attribute,
                                (&raw mut actual).cast(),
                                api
                            ),
                            SUCCESS
                        );
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
        runtime.agents.cpus[0].memory_bytes = original;
    }
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
}
