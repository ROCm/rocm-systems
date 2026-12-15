// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Translate through the Linux driver with an active, scripted GPU binding.

#![allow(clippy::unwrap_used, clippy::panic)]

use super::*;
use crate::driver::MemoryAdviceOperations;
use crate::memory::advice::{
    AdviceAccess, AdviceChange, AdviceLocation, AdviceProperty, AdviceQuery, AdviceState,
    AdviceTarget, AdviceValue,
};
use crate::topology::GpuTargetProfile;
use connection::Call;
use std::fs::File;
use std::io;

fn fixture(hook: connection::IoctlHook) -> (LinuxKfdDriver, DeviceState) {
    let file = || File::open("/dev/null").unwrap();
    let kfd = Shared::new(connection::Kfd::with_hook(
        file(),
        Arc::new(move |call| {
            match call {
                Call::Wait(args, _) => args.result = uapi::WAIT_TIMEOUT,
                Call::DestroyEvent(_) | Call::VersionExtension(_) => (),
                _ => return hook(call),
            }
            Ok(())
        }),
    ))
    .unwrap();
    let native = sysfs::KfdNode {
        debug: sysfs::KfdDebugProperties {
            simd_arrays_per_engine: 2,
            device_id: 0x7550,
            ..Default::default()
        },
        host_atomics: false,
        node: 1,
        gpu_id: 42,
        render_minor: Some(128),
        unique_id: Some(123),
        identity: [9; 16],
        queues: sysfs::KfdQueueProperties {
            gfx_target: 120_001,
            target_profile: GpuTargetProfile::Gfx1201,
            xcc_count: 1,
            shader_engine_count_per_xcc: 4,
            sdma_qualified: true,
            sdma_engines: 2,
            ..Default::default()
        },
        local_memory_bytes: 1 << 30,
        public_memory_bytes: 0,
    };
    let vm = memory::queue_fixture(kfd.clone(), file(), native);
    let mut driver = LinuxKfdDriver::new();
    driver.local.bindings = memory::VmBindings::with_devices_for_test(vec![vm.clone()]);
    assert!(driver.local.kfd.set(kfd).is_ok());
    (
        driver,
        DeviceState {
            vm,
            native,
            asic_family_id: 150,
            gpu_counter_frequency_hz: 100_000_000,
        },
    )
}

fn check_advice_exchange(operation: u32, attrs: &mut [uapi::SvmAttribute]) {
    let pairs: Vec<_> = attrs.iter().map(|a| (a.attribute_type, a.value)).collect();
    match operation {
        uapi::SVM_OP_SET_ATTR => assert_eq!(
            pairs,
            [
                (uapi::SVM_ATTR_PREFERRED_LOCATION, 42),
                (uapi::SVM_ATTR_ACCESS_IN_PLACE, 42),
                (uapi::SVM_ATTR_GRANULARITY, 3),
                (uapi::SVM_ATTR_CLEAR_FLAGS, uapi::SVM_FLAG_COHERENT),
                (
                    uapi::SVM_ATTR_SET_FLAGS,
                    uapi::SVM_FLAG_HOST_ACCESS | uapi::SVM_FLAG_GPU_EXECUTE
                ),
            ]
        ),
        uapi::SVM_OP_GET_ATTR => {
            assert_eq!(
                pairs,
                [
                    (uapi::SVM_ATTR_SET_FLAGS, 0),
                    (uapi::SVM_ATTR_CLEAR_FLAGS, 0),
                    (uapi::SVM_ATTR_ACCESS, 42),
                    (
                        uapi::SVM_ATTR_PREFERRED_LOCATION,
                        uapi::SVM_LOCATION_UNDEFINED
                    ),
                    (uapi::SVM_ATTR_GRANULARITY, 0),
                    (
                        uapi::SVM_ATTR_PREFETCH_LOCATION,
                        uapi::SVM_LOCATION_UNDEFINED
                    ),
                ]
            );
            attrs[0].value = uapi::SVM_FLAG_HOST_ACCESS | uapi::SVM_FLAG_GPU_EXECUTE;
            attrs[1].value = uapi::SVM_FLAG_COHERENT;
            attrs[2].attribute_type = uapi::SVM_ATTR_ACCESS_IN_PLACE;
            attrs[3].value = 42;
            attrs[4].value = 3;
            attrs[5].value = uapi::SVM_LOCATION_SYSTEM;
        }
        _ => panic!("unexpected SVM operation"),
    }
}

#[test]
fn advice_preserves_query_order_and_last_property_change_per_bit() {
    use AdviceProperty::{Coherent, DeviceExecutable, DeviceReadOnly, HostAccess};
    let page = crate::memory::host_page_size().unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let observed = calls.clone();
    let (driver, device) = fixture(Arc::new(move |call| {
        let Call::Svm(args, attrs) = call else {
            panic!("unexpected native call")
        };
        assert_eq!((args.start_address, args.size), (page * 4, page * 2));
        observed.lock().unwrap().push(args.operation);
        check_advice_exchange(args.operation, attrs);
        Ok(())
    }));
    let target = AdviceTarget {
        provider: driver.driver_instance(),
        endpoint: device.native.identity,
    };
    let location = AdviceLocation::Device(target);
    let granularity = u128::from(page) * 8;
    driver
        .advice_set(
            page * 4,
            page * 2,
            &[
                AdviceChange::Property(HostAccess, false),
                AdviceChange::PreferredLocation(location),
                AdviceChange::Property(Coherent, true),
                AdviceChange::Access(target, AdviceAccess::AccessibleInPlace),
                AdviceChange::Property(DeviceExecutable, true),
                AdviceChange::MigrationGranularity(granularity),
                AdviceChange::Property(HostAccess, true),
                AdviceChange::Property(Coherent, false),
            ],
        )
        .unwrap();
    let values = driver
        .advice_query(
            page * 4,
            page * 2,
            &[
                AdviceQuery::Access(target),
                AdviceQuery::Property(Coherent),
                AdviceQuery::PreferredLocation,
                AdviceQuery::Property(DeviceReadOnly),
                AdviceQuery::MigrationGranularity,
                AdviceQuery::Property(HostAccess),
                AdviceQuery::PrefetchLocation,
                AdviceQuery::Property(DeviceExecutable),
            ],
        )
        .unwrap();
    assert_eq!(
        values,
        [
            AdviceValue::Access(AdviceAccess::AccessibleInPlace),
            AdviceValue::Property(AdviceState::Disabled),
            AdviceValue::Location(location),
            AdviceValue::Property(AdviceState::Mixed),
            AdviceValue::MigrationGranularity(granularity),
            AdviceValue::Property(AdviceState::Enabled),
            AdviceValue::Location(AdviceLocation::System),
            AdviceValue::Property(AdviceState::Enabled),
        ]
    );
    assert_eq!(
        *calls.lock().unwrap(),
        [uapi::SVM_OP_SET_ATTR, uapi::SVM_OP_GET_ATTR]
    );
}

#[test]
fn advice_rejects_foreign_or_unbound_targets_before_dispatch_and_bad_native_ids_after() {
    let (driver, device) = fixture(Arc::new(|call| {
        let Call::Svm(args, attrs) = call else {
            panic!("unexpected native call")
        };
        assert_eq!(args.operation, uapi::SVM_OP_GET_ATTR);
        match attrs[0].attribute_type {
            uapi::SVM_ATTR_ACCESS => {
                assert_eq!(attrs[0].value, 42);
                attrs[0].value = 55;
            }
            uapi::SVM_ATTR_PREFERRED_LOCATION => attrs[0].value = 55,
            uapi::SVM_ATTR_SET_FLAGS => {
                attrs[0].value = uapi::SVM_FLAG_COHERENT;
                attrs[1].value = uapi::SVM_FLAG_COHERENT;
            }
            _ => panic!("unexpected SVM attribute"),
        }
        Ok(())
    }));
    let target = AdviceTarget {
        provider: driver.driver_instance(),
        endpoint: device.native.identity,
    };
    let page = crate::memory::host_page_size().unwrap();
    for bad in [
        AdviceTarget {
            provider: LinuxKfdDriver::new().driver_instance(),
            ..target
        },
        AdviceTarget {
            endpoint: [1; 16],
            ..target
        },
    ] {
        let err = driver
            .advice_set(
                page,
                page,
                &[AdviceChange::Access(bad, AdviceAccess::NoAccess)],
            )
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    }
    for size in [1, u128::from(page) * 3, u128::from(page) << 64] {
        let err = driver
            .advice_set(page, page, &[AdviceChange::MigrationGranularity(size)])
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    }
    for query in [
        AdviceQuery::Access(target),
        AdviceQuery::PreferredLocation,
        AdviceQuery::Property(AdviceProperty::Coherent),
    ] {
        assert_eq!(
            driver
                .advice_query(page, page, &[query])
                .unwrap_err()
                .kind(),
            ErrorKind::DriverContract
        );
    }
}

#[test]
fn core_snapshot_uses_the_selected_gpu_and_the_bound_debug_properties() {
    let (_, mut device) = fixture(Arc::new(|call| {
        let Call::Apertures(args, entries) = call else {
            panic!("unexpected native call")
        };
        args.count = 2;
        if !entries.is_empty() {
            entries[0].gpu_id = 41;
            entries[1].gpu_id = 42;
            entries[1].lds_base = 0x1000;
            entries[1].scratch_base = 0x2000;
            entries[1].gpuvm_limit = 0x4000_ffff;
        }
        Ok(())
    }));
    let snapshot = device.core_snapshot().unwrap();
    assert_eq!(snapshot.version, [1, 23]);
    assert_eq!(snapshot.runtime.runtime_state, 0);
    assert_eq!(snapshot.device.gpu_id, 42);
    assert_eq!(snapshot.device.device_id, 0x7550);
    assert_eq!(snapshot.device.array_count, 8);
    assert_eq!(snapshot.device.gfx_target_version, 120_001);
    assert_eq!(snapshot.device.lds_base, 0x1000);
    assert_eq!(snapshot.device.scratch_base, 0x2000);
    assert_eq!(snapshot.device.gpuvm_limit, 0x4000_ffff);
    device.native.gpu_id = 43;
    assert_eq!(
        device.core_snapshot().unwrap_err().kind(),
        ErrorKind::DeviceLost
    );
}

#[test]
#[allow(unsafe_code)]
fn spm_destination_failure_still_reports_previous_progress() {
    let operations = Arc::new(Mutex::new(Vec::new()));
    let observed = operations.clone();
    let (driver, device) = fixture(Arc::new(move |call| {
        let Call::Spm(args) = call else {
            panic!("unexpected native call")
        };
        assert_eq!(args.gpu_id, 42);
        observed.lock().unwrap().push(args.operation);
        if args.operation == uapi::SPM_OP_SET_DESTINATION {
            if args.destination != 0 {
                assert_eq!(args.size, 4096);
                args.timeout = 0;
                return Ok(());
            }
            assert_eq!((args.size, args.timeout), (0, 100));
            args.timeout = 8;
            args.bytes_copied = 1024;
            args.has_data_loss = 2;
            return Err(io::Error::from_raw_os_error(errno::EIO));
        }
        Ok(())
    }));
    let mut bytes = [0_u8; 4096];
    driver.spm_acquire(&device).unwrap();
    // SAFETY: The sole destination stays live through release. The scripted
    // endpoint only examines its address and never writes to the buffer.
    let error = unsafe {
        let report = driver
            .spm_set_destination(&device, 4096, 100, Some(bytes.as_mut_ptr() as usize))
            .unwrap();
        assert_eq!(report, SpmDestinationReport::default());
        driver
            .spm_set_destination(&device, 0, 100, None)
            .unwrap_err()
    };
    assert_eq!(
        error.error.native_status().unwrap().errno_code(),
        Some(errno::EIO)
    );
    assert_eq!(
        error.report,
        SpmDestinationReport {
            remaining_timeout_milliseconds: 8,
            previous_destination_bytes_copied: 1024,
            data_loss: true,
        }
    );
    driver.spm_release(&device).unwrap();
    assert_eq!(
        *operations.lock().unwrap(),
        [
            uapi::SPM_OP_ACQUIRE,
            uapi::SPM_OP_SET_DESTINATION,
            uapi::SPM_OP_SET_DESTINATION,
            uapi::SPM_OP_RELEASE
        ]
    );
}

#[test]
fn persisting_cache_rejection_distinguishes_invalid_size_from_native_failure() {
    use drm::TestCall::SetPersistingL2CacheSize;
    let (driver, device) = fixture(Arc::new(|_| panic!("unexpected native call")));
    drm::with_script(
        [
            SetPersistingL2CacheSize(4096, Ok(())),
            SetPersistingL2CacheSize(8192, Err(errno::EINVAL)),
            SetPersistingL2CacheSize(0, Err(errno::EIO)),
        ],
        || {
            driver.set_persisting_l2_cache_size(&device, 4096).unwrap();
            let invalid = driver
                .set_persisting_l2_cache_size(&device, 8192)
                .unwrap_err();
            assert_eq!(invalid.kind(), ErrorKind::InvalidArgument);
            assert_eq!(
                invalid.native_status().unwrap().errno_code(),
                Some(errno::EINVAL)
            );
            let failed = driver.set_persisting_l2_cache_size(&device, 0).unwrap_err();
            assert_ne!(failed.kind(), ErrorKind::InvalidArgument);
            assert_eq!(
                failed.native_status().unwrap().errno_code(),
                Some(errno::EIO)
            );
        },
    );
}

#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn engine_availability_distinguishes_native_ring_masks_from_logical_counts() {
    let (driver, mut device) = fixture(Arc::new(|_| panic!("unexpected native call")));
    drm::with_script([drm::TestCall::QuerySdmaRings(Ok(0b101))], || {
        assert_eq!(driver.available_sdma_engines(&device).unwrap(), 0b101);
        device.native.queues.target_profile = GpuTargetProfile::Gfx11;
        assert_eq!(driver.available_sdma_engines(&device).unwrap(), 0b11);
        device.native.queues.sdma_qualified = false;
        assert_eq!(
            driver.available_sdma_engines(&device).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            driver
                .create_kernel_queue(&device, KernelQueueFormat::Sdma)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Unsupported
        );
    });
}

#[test]
fn invalid_scratch_sizes_never_reach_the_allocator() {
    let (driver, device) = fixture(Arc::new(|_| panic!("unexpected native call")));
    assert!(driver.supports_expert_scheduling(&device).unwrap());
    for size in [0, device.native.local_memory_bytes + 1, u64::MAX] {
        assert_eq!(
            driver
                .allocate_queue_scratch(&device, size)
                .err()
                .unwrap()
                .kind(),
            ErrorKind::ResourceExhausted
        );
    }
}
