// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Independent render VM cleanup after a partial host registration release.

#![allow(clippy::unwrap_used)]

use super::super::{connection, memory, sysfs};
use super::*;
use drm::TestCall::*;
use std::fs::File;
use std::sync::Arc;

#[test]
fn release_visits_every_vm_and_retries_only_unfinished_steps() {
    let file = || File::open("/dev/null").unwrap();
    let kfd = Shared::new(connection::Kfd::with_hook(file(), Arc::new(|_| Ok(())))).unwrap();
    // The DRM script starts after USERPTR registration. Each VM has a live
    // handle, its own timeline and the same reserved virtual address.
    let mapping = |id| {
        let node = sysfs::KfdNode {
            debug: sysfs::KfdDebugProperties::default(),
            host_atomics: false,
            node: id,
            gpu_id: id,
            render_minor: Some(128 + id),
            unique_id: Some(u64::from(id)),
            identity: [u8::try_from(id).unwrap(); 16],
            queues: sysfs::KfdQueueProperties::default(),
            local_memory_bytes: 1 << 30,
            public_memory_bytes: 0,
        };
        VmMapping {
            vm: memory::queue_fixture(kfd.clone(), file(), node),
            handle: id + 10,
            timeline: id,
            phase: MappingPhase::Mapped,
            uncertain: false,
        }
    };
    let page = os_memory::page_size().unwrap();
    let reserve =
        |host| os_memory::Reservation::new(page, page, (0x10000, isize::MAX as u64), host).unwrap();
    let pages = reserve(true);
    let mappings = vec![mapping(1), mapping(2), mapping(3)];
    let mut registration = DrmRegisteredHost {
        owner: mappings[0].vm.clone(),
        mappings,
        reservation: Some(reserve(false)),
        host_address: pages.address(),
        backing: None,
        byte_offset: 0,
        size: page as u64,
        native_size: page as u64,
        freeing: false,
    };
    // Release runs in reverse order. Neither failure may prevent VM 1
    // from completing, and the first native status must reach the caller.
    let error = drm::with_script(
        [
            Unmap(Ok(())),
            Wait(Err(errno::EIO)),
            Unmap(Ok(())),
            Wait(Ok(())),
            FailDestroySyncobj(errno::EBUSY),
            Unmap(Ok(())),
            Wait(Ok(())),
            DestroySyncobj,
            CloseGem(Ok(())),
        ],
        || registration.free().unwrap_err(),
    );
    assert_eq!(
        error.native_status().unwrap().errno_code(),
        Some(errno::EIO)
    );
    assert!(registration.reservation.as_ref().unwrap().is_live());
    assert_eq!(registration.mappings[0].handle, 0);
    assert_eq!(registration.mappings[1].timeline, 2);
    assert!(registration.mappings[2].phase == MappingPhase::Unmapping);

    drm::with_script(
        [
            Wait(Ok(())),
            DestroySyncobj,
            CloseGem(Ok(())),
            DestroySyncobj,
            CloseGem(Ok(())),
        ],
        || registration.free().unwrap(),
    );
    assert!(registration.reservation.is_none());
    assert!(registration.mappings.iter().all(|m| m.handle == 0));
}
