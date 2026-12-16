// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Scripted DRM failures exercise the native VM owner transitions without a GPU.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::super::{LinuxKfdDriver, connection, memory, sysfs};
use super::*;
use crate::driver::VirtualMemoryOperations;
use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, IntoRawFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

static FILE_ID: AtomicUsize = AtomicUsize::new(0);

fn page() -> u64 {
    os_memory::page_size().unwrap() as u64
}

fn backing_file() -> File {
    let path = std::env::temp_dir().join(format!(
        "rocddi-drm-test-{}-{}",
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
    file.set_len(page()).unwrap();
    file
}

fn node() -> sysfs::KfdNode {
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
            xcc_count: 1,
            ..sysfs::KfdQueueProperties::default()
        },
        local_memory_bytes: 1 << 30,
        public_memory_bytes: 0,
    }
}

fn fixture() -> (
    Shared<DeviceVm>,
    Owned<KfdVirtualAddress>,
    Owned<KfdVirtualMemory>,
) {
    let kfd = Shared::new(connection::Kfd::with_hook(
        File::open("/dev/null").unwrap(),
        Arc::new(|call| {
            if let connection::Call::Wait(args, _) = call {
                args.result = uapi::WAIT_TIMEOUT;
            }
            Ok(())
        }),
    ))
    .unwrap();
    let vm = memory::queue_fixture(kfd, backing_file(), node());
    let reservation =
        KfdVirtualAddress::reserve((0x10000, isize::MAX as u64), page(), page(), 0).unwrap();
    let source = backing_file();
    let physical = KfdVirtualMemory::import(source.as_raw_fd()).unwrap();
    (vm, reservation, physical)
}

#[test]
fn imported_vmem_placement_comes_from_kfd_dma_buf_info() {
    let source = backing_file();
    for (flags, size, expected) in [
        (uapi::GTT, page(), Some(VirtualMemoryPlacement::System)),
        (
            uapi::VRAM,
            page(),
            Some(VirtualMemoryPlacement::Device([42; 16])),
        ),
        (uapi::GTT | uapi::VRAM, page(), None),
        (uapi::GTT, 2 * page(), None),
    ] {
        let kfd = connection::Kfd::with_hook(
            File::open("/dev/null").unwrap(),
            Arc::new(move |call| {
                if let connection::Call::DmaBufInfo(args, _) = call {
                    args.size = size;
                    args.gpu_id = 42;
                    args.flags = flags;
                }
                Ok(())
            }),
        );
        let imported = KfdVirtualMemory::import_with_kfd(source.as_raw_fd(), &kfd, |id| {
            (id == 42).then_some([42; 16])
        })
        .unwrap();
        assert_eq!(imported.info().placement, expected);
        assert_eq!(imported.info().size, page());
    }

    let old_kfd = connection::Kfd::with_hook(
        File::open("/dev/null").unwrap(),
        Arc::new(|call| {
            if matches!(call, connection::Call::DmaBufInfo(_, _)) {
                return Err(std::io::Error::from_raw_os_error(errno::EINVAL));
            }
            Ok(())
        }),
    );
    let imported =
        KfdVirtualMemory::import_with_kfd(source.as_raw_fd(), &old_kfd, |_| None).unwrap();
    assert_eq!(imported.info().placement, None);

    let foreign_kfd = connection::Kfd::with_hook(
        File::open("/dev/null").unwrap(),
        Arc::new(|call| {
            if let connection::Call::DmaBufInfo(args, _) = call {
                args.size = page();
                args.gpu_id = 99;
                args.flags = uapi::VRAM;
            }
            Ok(())
        }),
    );
    let imported = KfdVirtualMemory::import_with_kfd(source.as_raw_fd(), &foreign_kfd, |id| {
        (id == 42).then_some([42; 16])
    })
    .unwrap();
    assert_eq!(imported.info().placement, None);
}

#[test]
fn detached_allocation_retains_only_uncertain_native_owners() {
    use connection::Call;

    // A missing output handle and a failed copyout both leave ownership
    // uncertain. A mismatched export extent still leaves a known freeable BO.
    for (handle, errno, expected_frees) in
        [(0, None, 0), (17, Some(errno::EFAULT), 0), (17, None, 1)]
    {
        let frees = Arc::new(AtomicUsize::new(0));
        let observed = frees.clone();
        let kfd = Shared::new(connection::Kfd::with_hook(
            File::open("/dev/null").unwrap(),
            Arc::new(move |call| {
                match call {
                    Call::Wait(args, _) => args.result = uapi::WAIT_TIMEOUT,
                    Call::DestroyEvent(_) => (),
                    Call::Allocate(args) => {
                        args.handle = handle;
                        if let Some(code) = errno {
                            return Err(io::Error::from_raw_os_error(code));
                        }
                    }
                    Call::ExportDmaBuf(args) => {
                        assert_eq!(args.handle, 17);
                        assert!(errno.is_none());
                        let file = backing_file();
                        file.set_len(2 * page()).unwrap();
                        args.descriptor = u32::try_from(file.into_raw_fd()).unwrap();
                    }
                    Call::Free(args) => {
                        assert_eq!(args.handle, 17);
                        observed.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => return Err(io::Error::from_raw_os_error(errno::EINVAL)),
                }
                Ok(())
            }),
        ))
        .unwrap();
        let vm = memory::queue_fixture(kfd, backing_file(), node());
        let error = KfdVirtualMemory::create(
            vm.clone(),
            MemoryKind::System,
            page(),
            VirtualMemoryOptions::default(),
        )
        .err()
        .unwrap();
        if let Some(code) = errno {
            assert_eq!(error.native_status().unwrap().errno_code(), Some(code));
        } else {
            assert_eq!(error.kind(), ErrorKind::DriverContract);
        }
        assert_eq!(frees.load(Ordering::Relaxed), expected_frees);
        assert_eq!(
            Shared::strong_count(&vm),
            if expected_frees == 0 { 2 } else { 1 }
        );
    }
}

fn detached_vm() -> (Shared<DeviceVm>, Arc<AtomicU32>) {
    use connection::Call;

    let live_flags = Arc::new(AtomicU32::new(0));
    let observed = live_flags.clone();
    let kfd = Shared::new(connection::Kfd::with_hook(
        File::open("/dev/null").unwrap(),
        Arc::new(move |call| {
            match call {
                Call::Wait(args, _) | Call::WaitExceptions(args, _) => {
                    args.result = uapi::WAIT_TIMEOUT;
                }
                Call::Allocate(args) => {
                    assert_eq!(observed.swap(args.flags, Ordering::Relaxed), 0);
                    args.handle = 17;
                }
                Call::ExportDmaBuf(args) => {
                    assert_eq!(args.handle, 17);
                    args.descriptor = u32::try_from(backing_file().into_raw_fd()).unwrap();
                }
                Call::Free(args) => {
                    assert_eq!(args.handle, 17);
                    assert_ne!(observed.swap(0, Ordering::Relaxed), 0);
                }
                Call::DestroyEvent(_) => {}
                _ => return Err(io::Error::from_raw_os_error(errno::EINVAL)),
            }
            Ok(())
        }),
    ))
    .unwrap();
    (
        memory::queue_fixture(kfd, backing_file(), node()),
        live_flags,
    )
}

#[test]
fn detached_release_retries_only_the_reservation_after_kfd_free() {
    let (vm, live_flags) = detached_vm();
    let mut memory = KfdVirtualMemory::create(
        vm.clone(),
        MemoryKind::System,
        page(),
        VirtualMemoryOptions::default(),
    )
    .unwrap();
    memory
        .reservation
        .as_mut()
        .unwrap()
        .fail_release_once(errno::ENOMEM);
    assert_eq!(
        memory.free().unwrap_err().kind(),
        ErrorKind::ResourceExhausted
    );
    assert_eq!(live_flags.load(Ordering::Relaxed), 0);
    assert_eq!(Shared::strong_count(&vm), 2);
    assert_eq!(
        memory.export_dma_buf().err().unwrap().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        memory.dma_buf().unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    memory.free().unwrap();
    assert_eq!(Shared::strong_count(&vm), 1);
}

#[test]
fn detached_allocation_flags_reach_kfd_and_release_the_handle() {
    let (vm, live_flags) = detached_vm();
    let local = |contiguous| MemoryKind::DeviceLocal {
        host_visible: false,
        coherent: false,
        extended_coherent: false,
        uncached: false,
        contiguous,
    };
    let default = VirtualMemoryOptions::default();
    let execute = VirtualMemoryOptions {
        executable: true,
        ..default
    };
    let all = VirtualMemoryOptions {
        pinned: true,
        uncached: true,
        executable: true,
    };
    for (kind, options, expected) in [
        (MemoryKind::System, default, uapi::GTT | uapi::COHERENT),
        (
            MemoryKind::System,
            execute,
            uapi::GTT | uapi::COHERENT | uapi::EXECUTABLE,
        ),
        (
            MemoryKind::DeviceLocal {
                host_visible: false,
                coherent: true,
                extended_coherent: true,
                uncached: false,
                contiguous: false,
            },
            default,
            uapi::VRAM | uapi::COHERENT | uapi::EXT_COHERENT,
        ),
        (local(false), default, uapi::VRAM),
        (local(false), execute, uapi::VRAM | uapi::EXECUTABLE),
        (local(true), default, uapi::VRAM | uapi::CONTIGUOUS),
        (
            local(true),
            all,
            uapi::VRAM | uapi::NO_SUBSTITUTE | uapi::UNCACHED | uapi::EXECUTABLE | uapi::CONTIGUOUS,
        ),
    ] {
        let mut memory = KfdVirtualMemory::create(vm.clone(), kind, page(), options).unwrap();
        assert_eq!(
            live_flags.load(Ordering::Relaxed),
            expected | uapi::WRITABLE
        );
        memory.free().unwrap();
        assert_eq!(live_flags.load(Ordering::Relaxed), 0);
    }
}

#[test]
fn invalid_detached_requests_fail_before_native_acquisition() {
    let (vm, live_flags) = detached_vm();
    for (kind, size, expected) in [
        (MemoryKind::System, page() - 1, ErrorKind::InvalidArgument),
        (
            MemoryKind::OwnedHost {
                policy: crate::memory::HostMappingPolicy::Fine,
            },
            page(),
            ErrorKind::Unsupported,
        ),
    ] {
        let error =
            KfdVirtualMemory::create(vm.clone(), kind, size, VirtualMemoryOptions::default())
                .err()
                .unwrap();
        assert_eq!(error.kind(), expected);
        assert_eq!(live_flags.load(Ordering::Relaxed), 0);
        assert_eq!(Shared::strong_count(&vm), 1);
    }
}

#[test]
fn extended_coherence_rejects_uncached_request_from_either_source() {
    let (vm, _address, _physical) = fixture();
    let kind = MemoryKind::DeviceLocal {
        host_visible: false,
        coherent: true,
        extended_coherent: true,
        uncached: false,
        contiguous: false,
    };
    assert_eq!(
        KfdVirtualMemory::create(
            vm.clone(),
            kind,
            page(),
            VirtualMemoryOptions {
                uncached: true,
                ..VirtualMemoryOptions::default()
            },
        )
        .err()
        .unwrap()
        .kind(),
        ErrorKind::InvalidArgument
    );
    let kind_uncached = MemoryKind::DeviceLocal {
        host_visible: false,
        coherent: true,
        extended_coherent: true,
        uncached: true,
        contiguous: false,
    };
    assert_eq!(
        KfdVirtualMemory::create(vm, kind_uncached, page(), VirtualMemoryOptions::default(),)
            .err()
            .unwrap()
            .kind(),
        ErrorKind::InvalidArgument
    );
}

#[test]
fn ambiguous_map_retains_address_backing_gem_and_pending_point() {
    let (vm, mut address, mut physical) = fixture();
    drm::with_script(
        [
            drm::TestCall::ImportGem(11),
            drm::TestCall::CreateSyncobj(7),
            drm::TestCall::Map(Err(errno::EFAULT)),
        ],
        || {
            let result = KfdVirtualDeviceMapping::create(
                &physical,
                &address,
                vm.clone(),
                address.address(),
                0,
                page(),
                DeviceAccess::READ,
            );
            assert!(result.is_err());
            assert_eq!(
                address.free().err().map(|e| e.kind()),
                Some(ErrorKind::DriverContract)
            );
            assert_eq!(
                physical.free().err().map(|e| e.kind()),
                Some(ErrorKind::DriverContract)
            );
            let state = vm.vmem.lock().unwrap();
            assert_eq!(state.pending_maps.len(), 1);
            assert_eq!(state.gems.len(), 1);
            assert_eq!(state.gems[0].handle, 11);
        },
    );
    // Their destructors intentionally quarantine the reservation and VM.
}

#[test]
fn failed_unmap_wait_retries_only_the_wait_and_keeps_gem_until_completion() {
    let (vm, mut address, mut physical) = fixture();
    drm::with_script(
        [
            drm::TestCall::ImportGem(11),
            drm::TestCall::CreateSyncobj(7),
            drm::TestCall::Map(Ok(())),
            drm::TestCall::Wait(Ok(())),
            drm::TestCall::Unmap(Ok(())),
            drm::TestCall::Wait(Err(errno::ETIMEDOUT)),
            drm::TestCall::Wait(Ok(())),
            drm::TestCall::CloseGem(Ok(())),
            drm::TestCall::DestroySyncobj,
        ],
        || {
            let mut mapping = KfdVirtualDeviceMapping::create(
                &physical,
                &address,
                vm.clone(),
                address.address(),
                0,
                page(),
                DeviceAccess::READ,
            )
            .unwrap();
            assert!(mapping.free().is_err());
            assert!(mapping.mapped);
            assert!(mapping.owns_gem);
            assert!(mapping.pending_unmap.is_some());
            assert_eq!(vm.vmem.lock().unwrap().gems.len(), 1);
            mapping.free().unwrap();
            assert!(!mapping.mapped);
            assert!(!mapping.owns_gem);
            assert!(mapping.pending_unmap.is_none());
            drop(mapping);
            address.free().unwrap();
            physical.free().unwrap();
            vm.vmem.lock().unwrap().close(vm.render().unwrap()).unwrap();
        },
    );
}

#[test]
fn failed_map_wait_quarantines_the_possible_native_mapping() {
    let (vm, mut address, mut physical) = fixture();
    drm::with_script(
        [
            drm::TestCall::ImportGem(11),
            drm::TestCall::CreateSyncobj(7),
            drm::TestCall::Map(Ok(())),
            drm::TestCall::Wait(Err(errno::ETIMEDOUT)),
        ],
        || {
            let result = KfdVirtualDeviceMapping::create(
                &physical,
                &address,
                vm.clone(),
                address.address(),
                0,
                page(),
                DeviceAccess::READ,
            );
            assert!(result.is_err());
            assert_eq!(
                address.free().err().map(|e| e.kind()),
                Some(ErrorKind::DriverContract)
            );
            assert_eq!(
                physical.free().err().map(|e| e.kind()),
                Some(ErrorKind::DriverContract)
            );
            let state = vm.vmem.lock().unwrap();
            assert_eq!(state.pending_maps.len(), 1);
            assert_eq!(state.gems.len(), 1);
        },
    );
}

#[test]
fn ambiguous_unmap_is_not_replayed_or_treated_as_retired() {
    let (vm, address, physical) = fixture();
    drm::with_script(
        [
            drm::TestCall::ImportGem(11),
            drm::TestCall::CreateSyncobj(7),
            drm::TestCall::Map(Ok(())),
            drm::TestCall::Wait(Ok(())),
            drm::TestCall::Unmap(Err(errno::EFAULT)),
        ],
        || {
            let mut mapping = KfdVirtualDeviceMapping::create(
                &physical,
                &address,
                vm.clone(),
                address.address(),
                0,
                page(),
                DeviceAccess::READ,
            )
            .unwrap();
            assert!(mapping.free().is_err());
            assert!(mapping.uncertain);
            assert!(mapping.mapped);
            assert!(mapping.owns_gem);
            assert_eq!(
                mapping.free().err().map(|e| e.kind()),
                Some(ErrorKind::DriverContract)
            );
            assert_eq!(vm.vmem.lock().unwrap().gems.len(), 1);
        },
    );
    // The core mapping owner retains these dependencies after failed teardown.
    std::mem::forget(address);
    std::mem::forget(physical);
}

#[test]
fn failed_gem_close_retries_without_repeating_native_unmap() {
    let (vm, mut address, mut physical) = fixture();
    drm::with_script(
        [
            drm::TestCall::ImportGem(11),
            drm::TestCall::CreateSyncobj(7),
            drm::TestCall::Map(Ok(())),
            drm::TestCall::Wait(Ok(())),
            drm::TestCall::Unmap(Ok(())),
            drm::TestCall::Wait(Ok(())),
            drm::TestCall::CloseGem(Err(errno::EIO)),
            drm::TestCall::CloseGem(Ok(())),
            drm::TestCall::DestroySyncobj,
        ],
        || {
            let mut mapping = KfdVirtualDeviceMapping::create(
                &physical,
                &address,
                vm.clone(),
                address.address(),
                0,
                page(),
                DeviceAccess::READ,
            )
            .unwrap();
            assert!(mapping.free().is_err());
            assert!(!mapping.mapped);
            assert!(mapping.owns_gem);
            assert_eq!(vm.vmem.lock().unwrap().gems.len(), 1);
            mapping.free().unwrap();
            assert!(!mapping.owns_gem);
            drop(mapping);
            address.free().unwrap();
            physical.free().unwrap();
            vm.vmem.lock().unwrap().close(vm.render().unwrap()).unwrap();
        },
    );
}

#[test]
fn ambiguous_syncobj_destroy_quarantines_the_id_and_render_vm() {
    let (vm, _address, _physical) = fixture();
    let render = vm.render().unwrap();
    drm::with_script(
        [
            drm::TestCall::CreateSyncobj(7),
            drm::TestCall::FailDestroySyncobj(14),
            drm::TestCall::CreateSyncobj(7),
            drm::TestCall::DestroySyncobj,
        ],
        || {
            let mut state = vm.vmem.lock().unwrap();
            assert_eq!(state.ensure_syncobj(render).unwrap(), 7);
            assert_eq!(
                state
                    .close(render)
                    .unwrap_err()
                    .native_status()
                    .and_then(crate::NativeStatus::errno_code),
                Some(errno::EFAULT)
            );
            let replacement = drm::create_syncobj(render).unwrap();
            assert_eq!(replacement, 7);
            assert_eq!(
                state.close(render).unwrap_err().kind(),
                ErrorKind::DriverContract
            );
            assert!(state.ensure_syncobj(render).is_err());
            drm::destroy_syncobj(render, replacement).unwrap();
        },
    );
}

#[test]
fn two_reservations_share_a_gem_until_the_last_alias_retires() {
    use drm::TestCall::*;
    let (vm, first, memory) = fixture();
    let second = KfdVirtualAddress::reserve(vm.address_range(), page(), page(), 0).unwrap();
    let alias = KfdVirtualMemory::import(memory.dma_buf().unwrap().as_raw_fd()).unwrap();
    drm::with_script(
        [
            ImportGem(11),
            CreateSyncobj(7),
            Map(Ok(())),
            Wait(Ok(())),
            Map(Ok(())),
            Wait(Ok(())),
            Unmap(Ok(())),
            Wait(Ok(())),
            Unmap(Ok(())),
            Wait(Ok(())),
            CloseGem(Ok(())),
            DestroySyncobj,
        ],
        || {
            let map = |physical: &KfdVirtualMemory, address: &KfdVirtualAddress| {
                KfdVirtualDeviceMapping::create(
                    physical,
                    address,
                    vm.clone(),
                    address.address(),
                    0,
                    page(),
                    DeviceAccess::READ,
                )
                .unwrap()
            };
            let mut a = map(&memory, &first);
            let mut b = map(&alias, &second);
            assert_eq!(vm.vmem.lock().unwrap().gems[0].references, 2);
            a.free().unwrap();
            let render = vm.render().unwrap();
            {
                let mut state = vm.vmem.lock().unwrap();
                assert_eq!(state.gems[0].references, 1);
                assert!(state.close(render).is_err());
            }
            b.free().unwrap();
            vm.vmem.lock().unwrap().close(render).unwrap();
        },
    );
}

#[test]
fn rejected_vm_updates_before_submission_leave_both_owners_reusable() {
    use drm::TestCall::*;
    let (vm, address, memory) = fixture();
    drm::with_script(
        [
            ImportGem(1),
            CreateSyncobj(0),
            CloseGem(Ok(())),
            ImportGem(2),
            CreateSyncobj(7),
            CloseGem(Ok(())),
            ImportGem(3),
            Map(Ok(())),
            Wait(Ok(())),
            Unmap(Ok(())),
            Wait(Ok(())),
            CloseGem(Ok(())),
            DestroySyncobj,
        ],
        || {
            let map = || {
                KfdVirtualDeviceMapping::create(
                    &memory,
                    &address,
                    vm.clone(),
                    address.address(),
                    0,
                    page(),
                    DeviceAccess::READ,
                )
            };
            assert!(map().is_err());
            assert!(vm.vmem.lock().unwrap().gems.is_empty());
            // Model the last representable timeline point. Neither a failed map
            // nor a failed unmap can submit a wrapped point to DRM.
            vm.vmem.lock().unwrap().next_point = u64::MAX;
            assert!(map().is_err());
            {
                let mut state = vm.vmem.lock().unwrap();
                assert!(state.gems.is_empty());
                assert!(state.pending_maps.is_empty());
                assert_eq!(state.next_point, u64::MAX);
                state.next_point = 0;
            }
            let mut mapping = map().unwrap();
            vm.vmem.lock().unwrap().next_point = u64::MAX;
            assert!(mapping.free().is_err());
            assert!(mapping.mapped && !mapping.uncertain);
            assert!(mapping.pending_unmap.is_none());
            vm.vmem.lock().unwrap().next_point = 1;
            mapping.free().unwrap();
            vm.vmem.lock().unwrap().close(vm.render().unwrap()).unwrap();
        },
    );
}

#[test]
fn diagnostic_host_view_uses_only_the_live_mapped_subrange() {
    let (vm, _, memory) = fixture();
    let driver = LinuxKfdDriver::new();
    assert!(
        driver
            .reserve_virtual_address(vm.address_range(), page() - 1, page(), 0)
            .is_err()
    );
    let mut range = driver
        .reserve_virtual_address(vm.address_range(), 2 * page(), page(), 0)
        .unwrap();
    let address = range.address() + page();
    let map = |permissions| {
        LinuxKfdDriver::map_virtual_host(&memory, &range, address, 0, page(), permissions)
    };
    assert_eq!(
        map(DeviceAccess::EXECUTE).err().unwrap().kind(),
        ErrorKind::InvalidArgument
    );
    let mut host = map(DeviceAccess::READ).unwrap();
    let view = LinuxKfdDriver::diagnostic_virtual_host_mapping(&host).unwrap();
    assert_eq!(view.address(), address);
    assert_eq!(view.size(), page());
    assert_eq!(view.host_address(), Some(usize::try_from(address).unwrap()));
    LinuxKfdDriver::set_virtual_host_mapping_permissions(
        &mut host,
        DeviceAccess::READ | DeviceAccess::WRITE,
    )
    .unwrap();
    LinuxKfdDriver::free_virtual_host_mapping(&mut host).unwrap();
    assert!(LinuxKfdDriver::diagnostic_virtual_host_mapping(&host).is_err());
    assert!(
        LinuxKfdDriver::set_virtual_host_mapping_permissions(&mut host, DeviceAccess::READ)
            .is_err()
    );
    LinuxKfdDriver::free_virtual_address(&mut range).unwrap();
}
