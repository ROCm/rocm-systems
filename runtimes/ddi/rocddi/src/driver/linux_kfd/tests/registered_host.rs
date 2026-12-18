// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Borrowed page covers and independent render VM release under scripted DRM.

#![allow(clippy::unwrap_used, clippy::panic, unsafe_code)]

use super::super::{LinuxAllocation, connection, memory, sysfs, uapi};
use super::*;
use crate::memory::host::HostAllocation;
use drm::TestCall::{self, *};
use std::fs::File;
use std::sync::Arc;

fn devices() -> [Shared<DeviceVm>; 3] {
    let file = || File::open("/dev/null").unwrap();
    let kfd = Shared::new(connection::Kfd::with_hook(
        file(),
        Arc::new(|call| {
            if let connection::Call::Wait(args, _) = call {
                args.result = uapi::WAIT_TIMEOUT;
            }
            Ok(())
        }),
    ))
    .unwrap();
    [1, 2, 3].map(|id| {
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
        memory::queue_fixture(kfd.clone(), file(), node)
    })
}

fn pages() -> os_memory::Reservation {
    let page = os_memory::page_size().unwrap();
    os_memory::Reservation::new(2 * page, page, (0x10000, isize::MAX as u64), true).unwrap()
}

fn register(pages: &os_memory::Reservation, id: u32) -> TestCall {
    RegisterUserptr {
        address: pages.address() as u64,
        size: pages.usable_size() as u64,
        handle: id + 10,
        errno: None,
    }
}

fn map(pages: &os_memory::Reservation, id: u32) -> [TestCall; 4] {
    [
        register(pages, id),
        CreateSyncobj(id),
        Map(Ok(())),
        Wait(Ok(())),
    ]
}

fn release() -> [TestCall; 4] {
    [
        Unmap(Ok(())),
        Wait(Ok(())),
        DestroySyncobj,
        CloseGem(Ok(())),
    ]
}

/// Request one page starting inside the first page. Both pages must stay
/// live through teardown even though neither is exposed in full.
fn with_registration(
    devices: &[Shared<DeviceVm>],
    script: impl FnOnce(&os_memory::Reservation) -> Vec<TestCall>,
    check: impl FnOnce(&os_memory::Reservation, &mut LinuxAllocation),
) {
    let pages = pages();
    let page = os_memory::page_size().unwrap() as u64;
    let desc = AllocationDesc {
        size: page,
        alignment: page,
    };
    drm::with_script(script(&pages), || {
        // SAFETY: The page cover outlives the registration. Only the mock
        // render files see the host pointer, including on cleanup failure.
        let mut registration = unsafe {
            LinuxAllocation::create_registered_host(
                devices[0].clone(),
                devices[1..].iter().cloned(),
                desc,
                pages.address() + 17,
                DeviceAccess::READ,
                true,
                None,
            )
        }
        .unwrap();
        check(&pages, &mut registration);
    });
}

#[test]
fn duplicate_vms_share_one_exact_logical_range_and_only_one_detach() {
    let [owner, peer, other] = devices();
    with_registration(
        &[owner.clone(), peer.clone(), owner.clone(), peer.clone()],
        |pages| {
            [map(pages, 1), map(pages, 2), release(), release()]
                .into_iter()
                .flatten()
                .collect()
        },
        |pages, registration| {
            let page = os_memory::page_size().unwrap() as u64;
            registration.check().unwrap();
            let info = registration.cached_info();
            assert_eq!(info.host_address, Some(pages.address() + 17));
            assert_eq!(info.size, page);
            assert_eq!(info.native_size, 2 * page);
            assert_eq!(info.device_address % page, 17);
            for vm in [&owner, &peer] {
                assert_eq!(
                    registration.device_address(vm).unwrap(),
                    info.device_address
                );
            }
            assert!(registration.is_owned_by(&owner));
            assert!(!registration.is_owned_by(&peer));
            assert_eq!(
                registration.device_address(&other).unwrap_err().kind(),
                ErrorKind::Unsupported
            );
            let view = registration.diagnostic_memory().unwrap();
            assert_eq!(
                (view.address(), view.host_address(), view.size()),
                (info.device_address, info.host_address, page)
            );
            assert_eq!(
                registration.set_access(&[&other]).unwrap_err().kind(),
                ErrorKind::Unsupported
            );
            assert_eq!(
                registration.export_dma_buf().err().unwrap().kind(),
                ErrorKind::Unsupported
            );
            assert_eq!(
                registration.export_ipc_memory().err().unwrap().kind(),
                ErrorKind::Unsupported
            );
            assert_eq!(
                registration
                    .signal_event_page_handle(&owner)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
            assert_eq!(
                registration.retain_signal_event_page().unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
            registration.free().unwrap();
            assert_eq!(registration.cached_info().device_address, 0);
            assert!(registration.diagnostic_memory().is_err());
            assert!(registration.device_address(&peer).is_err());
        },
    );
}

#[test]
fn release_visits_every_vm_and_retries_only_unfinished_steps() {
    with_registration(
        &devices(),
        |pages| {
            let mut calls: Vec<_> = (1..=3).flat_map(|id| map(pages, id)).collect();
            // Release runs in reverse order. Neither failure may prevent VM 1
            // from completing, and the first native status must reach the caller.
            calls.extend([
                Unmap(Ok(())),
                Wait(Err(errno::EIO)),
                Unmap(Ok(())),
                Wait(Ok(())),
                FailDestroySyncobj(errno::EBUSY),
            ]);
            calls.extend(release());
            calls.extend([
                Wait(Ok(())),
                DestroySyncobj,
                CloseGem(Ok(())),
                DestroySyncobj,
                CloseGem(Ok(())),
            ]);
            calls
        },
        |_, allocation| {
            let LinuxAllocation::DrmRegisteredHost(registration) = allocation else {
                panic!("expected a DRM registration");
            };
            let error = registration.free().unwrap_err();
            assert_eq!(
                error.native_status().unwrap().errno_code(),
                Some(errno::EIO)
            );
            assert!(registration.reservation.as_ref().unwrap().is_live());
            assert_eq!(registration.mappings[0].handle, 0);
            assert_eq!(registration.mappings[1].timeline, 2);
            assert!(registration.mappings[2].phase == MappingPhase::Unmapping);
            registration.free().unwrap();
            assert!(registration.reservation.is_none());
            assert!(registration.mappings.iter().all(|m| m.handle == 0));
        },
    );
}

#[test]
fn uncertain_unmap_quarantines_only_that_vm_and_never_replays_the_request() {
    with_registration(
        &devices()[..2],
        |pages| {
            map(pages, 1)
                .into_iter()
                .chain(map(pages, 2))
                .chain([Unmap(Err(errno::EIO))])
                .chain(release())
                .collect()
        },
        |_, allocation| {
            let LinuxAllocation::DrmRegisteredHost(registration) = allocation else {
                panic!("expected a DRM registration");
            };
            let error = registration.free().unwrap_err();
            assert_eq!(
                error.native_status().unwrap().errno_code(),
                Some(errno::EIO)
            );
            assert_eq!(
                registration.free().unwrap_err().kind(),
                ErrorKind::DriverContract
            );
            assert!(registration.reservation.as_ref().unwrap().is_live());
            assert!(registration.diagnostic_memory().is_err());
            assert_eq!(registration.mappings[0].handle, 0);
            assert!(registration.mappings[1].uncertain);
            assert_eq!(registration.mappings[1].handle, 12);
            // No native object exists in the scripted file. Discard the mock
            // handle after observing quarantine so the fixture can release its VA.
            registration.mappings.clear();
        },
    );
}

#[test]
fn uncertain_peer_acquisition_retains_the_page_lease_but_detaches_the_first_vm() {
    let page = os_memory::page_size().unwrap() as u64;
    for registration_failed in [true, false] {
        let [owner, peer, _] = devices();
        let mut backing = HostAllocation::allocate(page, page).unwrap();
        let address = backing.info().host_address;
        let register_page = |handle, errno| RegisterUserptr {
            address: address as u64,
            size: page,
            handle,
            errno,
        };
        let mut calls = vec![
            register_page(11, None),
            CreateSyncobj(1),
            Map(Ok(())),
            Wait(Ok(())),
        ];
        if registration_failed {
            calls.push(register_page(0, Some(errno::EFAULT)));
        } else {
            calls.extend([
                register_page(12, None),
                CreateSyncobj(2),
                Map(Err(errno::EIO)),
            ]);
        }
        calls.extend(release());
        drm::with_script(calls, || {
            // SAFETY: The registration owns a lease on the entire page,
            // including when the simulated peer operation cannot be undone.
            let result = unsafe {
                DrmRegisteredHost::create(
                    owner.clone(),
                    std::iter::once(peer.clone()),
                    AllocationDesc {
                        size: page,
                        alignment: page,
                    },
                    address,
                    DeviceAccess::READ,
                    false,
                    Some(backing.registration_lease().unwrap()),
                )
            };
            let expected = if registration_failed {
                errno::EFAULT
            } else {
                errno::EIO
            };
            assert_eq!(
                result.err().unwrap().native_status().unwrap().errno_code(),
                Some(expected)
            );
        });
        assert_eq!(backing.free().unwrap_err().kind(), ErrorKind::Busy);
        assert!(Shared::strong_count(&peer) > 1);
    }
}

#[test]
fn interrupted_registration_wait_rolls_back_both_vms_in_reverse_order() {
    let pages = pages();
    let [owner, peer, _] = devices();
    let page = os_memory::page_size().unwrap() as u64;
    let calls = map(&pages, 1)
        .into_iter()
        .chain([
            register(&pages, 2),
            CreateSyncobj(2),
            Map(Ok(())),
            Wait(Err(errno::EIO)),
            // The submitted map is still pending. Resolve it before unmapping.
            Wait(Ok(())),
        ])
        .chain(release())
        .chain(release());
    drm::with_script(calls, || {
        // SAFETY: Both registrations are released before dropping the pages.
        let result = unsafe {
            DrmRegisteredHost::create(
                owner,
                [peer].into_iter(),
                AllocationDesc {
                    size: page,
                    alignment: page,
                },
                pages.address() + 17,
                DeviceAccess::READ,
                false,
                None,
            )
        };
        assert_eq!(
            result.err().unwrap().native_status().unwrap().errno_code(),
            Some(errno::EIO)
        );
    });
}
