// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Scripted DRM failures exercise the native VM owner transitions without a GPU.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::super::{connection, memory, sysfs};
use super::*;
use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, IntoRawFd};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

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
    for (flags, expected) in [
        (uapi::GTT, Some(VirtualMemoryPlacement::System)),
        (uapi::VRAM, Some(VirtualMemoryPlacement::Device([42; 16]))),
        (uapi::GTT | uapi::VRAM, None),
    ] {
        let kfd = connection::Kfd::with_hook(
            File::open("/dev/null").unwrap(),
            Arc::new(move |call| {
                if let connection::Call::DmaBufInfo(args, _) = call {
                    args.size = page();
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
fn detached_allocation_flags_reach_kfd_and_release_the_handle() {
    use connection::Call;
    use std::sync::atomic::AtomicU32;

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
    let vm = memory::queue_fixture(kfd, backing_file(), node());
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
