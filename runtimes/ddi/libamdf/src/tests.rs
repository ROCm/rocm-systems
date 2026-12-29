// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Cross-module AMDF negotiation and release-callback tests.
//!
//! These fixtures exercise contracts that span more than one implementation
//! module: ABI-version selection, extensible-record preservation, and
//! exactly-once release.
#![allow(clippy::cast_possible_truncation, clippy::cast_ptr_alignment)]
#![allow(clippy::unwrap_used, clippy::panic)]

use super::*;
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};

#[test]
fn reset_epoch_advances_once_for_observed_native_loss() {
    let epoch = AtomicU64::new(7);
    session::advance_reset_epoch(&epoch, 7);
    session::advance_reset_epoch(&epoch, 7);
    assert_eq!(epoch.load(Ordering::Acquire), 8);
    session::advance_reset_epoch(&epoch, u64::MAX);
    assert_eq!(epoch.load(Ordering::Acquire), u64::MAX);
}

#[test]
fn reset_epoch_policy_uses_reset_evidence_and_device_identity() {
    use rocddi::device::event::{
        DeviceEvent, GpuHardwareException, GpuMemoryFault, GpuMemoryFaultCause, GpuResetCause,
        GpuResetScope,
    };

    let endpoint_id = [1; 16];
    let memory_fault = DeviceEvent::GpuMemoryFault(GpuMemoryFault {
        endpoint_id: Some(endpoint_id),
        virtual_address: 0x1000,
        page_not_present: true,
        read_only: false,
        no_execute: false,
        imprecise: false,
        cause: GpuMemoryFaultCause::None,
    });
    assert!(!session::event_resets_device(
        memory_fault,
        endpoint_id,
        None
    ));

    let exception = GpuHardwareException {
        endpoint_id: Some(endpoint_id),
        origin_id: None,
        scope: GpuResetScope::Other,
        memory_lost: false,
        cause: GpuResetCause::Hang,
    };
    assert!(session::event_resets_device(
        DeviceEvent::GpuHardwareException(exception),
        endpoint_id,
        None
    ));
    assert!(!session::event_resets_device(
        DeviceEvent::GpuHardwareException(exception),
        [2; 16],
        None
    ));
    assert!(session::event_resets_device(
        DeviceEvent::GpuHardwareException(GpuHardwareException {
            memory_lost: true,
            ..exception
        }),
        [2; 16],
        None
    ));
}

#[test]
fn sdma_format_features_follow_native_encoding_rules() {
    use rocddi::topology::GpuTargetProfile;
    assert_eq!(
        session::sdma_format_features(GpuTargetProfile::Gfx11, false),
        0
    );
    assert_eq!(
        session::sdma_format_features(GpuTargetProfile::Gfx11, true),
        AMDF_GPU_SDMA_FORMAT_FEATURE_USER_GCR
    );
    assert_eq!(
        session::sdma_format_features(GpuTargetProfile::Gfx1201, true),
        AMDF_GPU_SDMA_FORMAT_FEATURE_USER_GCR | AMDF_GPU_SDMA_FORMAT_FEATURE_FENCE_SYSTEM
    );
    assert_eq!(
        session::sdma_format_features(GpuTargetProfile::Gfx1250, false),
        AMDF_GPU_SDMA_FORMAT_FEATURE_FENCE_SYSTEM | AMDF_GPU_SDMA_FORMAT_FEATURE_MEMORY_SCOPE
    );
}

#[repr(C, align(8))]
struct Short {
    kind: u32,
    size: u32,
}

#[test]
fn negotiation_and_short_records_preserve_outputs() {
    // SAFETY: Deliberately invalid values are never dereferenced by admission.
    unsafe {
        let sentinel = std::ptr::dangling::<amdf_api_t>();
        let mut api = sentinel;
        assert_eq!(amdf_query_api(2, 1, &raw mut api), INVALID);
        assert_eq!(api, sentinel);
        assert_eq!(amdf_query_api(2, 2, &raw mut api), VERSION);
        assert_eq!(api, sentinel);
        assert_eq!(amdf_query_api(1, 4, &raw mut api), VERSION);
        assert_eq!(api, sentinel);
        assert_eq!(amdf_query_api(1, 5, &raw mut api), VERSION);
        assert_eq!(amdf_query_api(11, 11, &raw mut api), VERSION);
        assert_eq!(amdf_query_api(1, 12, &raw mut api), VERSION);
        assert_eq!(api, sentinel);
        assert_eq!(amdf_query_api(1, AMDF_ABI_VERSION_LATEST, &raw mut api), 0);
        assert_eq!(api, &raw const API);
        assert_eq!((*api).abi_version, AMDF_ABI_VERSION_LATEST);
        let mut extension = sentinel.cast::<c_void>();
        assert_eq!(
            query_extension(AMDF_EXTENSION_XDNA, 1, 1, &raw mut extension),
            UNSUPPORTED
        );
        assert_eq!(extension, sentinel.cast());
        let short = Short {
            kind: AMDF_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            size: 8,
        };
        let mut owner = std::ptr::dangling_mut::<amdf_instance_t>();
        assert_eq!(
            session::create((&raw const short).cast(), &raw mut owner),
            INVALID
        );
        assert_eq!(owner, std::ptr::dangling_mut());
    }
}

fn parameters() -> amdf_instance_create_info_t {
    amdf_instance_create_info_t {
        r#type: AMDF_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        structure_size: size_of::<amdf_instance_create_info_t>() as u32,
        ..Default::default()
    }
}

#[test]
fn busy_instance_does_not_affect_an_independent_instance() {
    let mut create = parameters();
    create.native_lifetime = AMDF_NATIVE_LIFETIME_PROCESS;
    let mut first = std::ptr::null_mut();
    let mut second = std::ptr::null_mut();
    // SAFETY: Each input and output remains live for its call; destruction is
    // serialized and the reservation is released before its parent instance.
    unsafe {
        assert_eq!(session::create(&raw const create, &raw mut first), 0);
        assert_eq!(session::create(&raw const create, &raw mut second), 0);
        assert_ne!(first, second);

        let mut caps = amdf_memory_reservation_capabilities_t {
            r#type: AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CAPABILITIES,
            structure_size: size_of::<amdf_memory_reservation_capabilities_t>() as u32,
            ..Default::default()
        };
        assert_eq!(reservation::host_capabilities(first, &raw mut caps), 0);
        let access = amdf_memory_reservation_access_t {
            address_domain_ordinal: AMDF_ADDRESS_DOMAIN_ORDINAL_NONE,
            access: AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
            ..Default::default()
        };
        let reservation_create = amdf_memory_reservation_create_info_t {
            r#type: AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CREATE_INFO,
            structure_size: size_of::<amdf_memory_reservation_create_info_t>() as u32,
            byte_length: caps.reservation_granularity,
            access_count: 1,
            accesses: &raw const access,
            ..Default::default()
        };
        let mut owner = std::ptr::null_mut();
        assert_eq!(
            reservation::create(first, &raw const reservation_create, &raw mut owner),
            0
        );
        assert_eq!(session::destroy(first), support::BUSY);

        let mut scope = std::ptr::null_mut();
        let mut count = 0;
        assert_eq!(
            memory::instance_scopes(second, 1, &raw mut scope, &raw mut count),
            0
        );
        assert!(!scope.is_null());
        assert_eq!(session::destroy(second), 0);
        assert_eq!(reservation::destroy(owner), 0);
        assert_eq!(session::destroy(first), 0);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[cfg(target_os = "linux")]
#[test]
fn fork_child_rejects_inherited_instance_before_its_mutex() {
    let mut pointer = std::ptr::null_mut();
    // SAFETY: The descriptor and output slot remain live for instance creation.
    assert_eq!(
        unsafe { session::create(&parameters(), &raw mut pointer) },
        0
    );
    // SAFETY: The public instance remains live until its serialized destroy.
    let owner = unsafe { &*pointer.cast::<session::AmdfSession>() };
    let held = owner.host_backing_head.lock().unwrap();
    // SAFETY: The child makes only guarded ABI calls and uses _exit instead
    // of running destructors that could enter inherited locks.
    let child = unsafe { libc::syscall(libc::SYS_fork) };
    assert!(child >= 0);
    if child == 0 {
        // SAFETY: Bound a regression if a call enters the inherited mutex.
        unsafe { libc::alarm(3) };
        let mut count = 0;
        // SAFETY: The inherited handle is still addressable but cannot be
        // used for stateful AMDF work in the child process.
        let rejected = unsafe {
            session::enumerate(pointer, 0, std::ptr::null_mut(), &raw mut count)
                == support::PRECONDITION
                && session::destroy(pointer) == support::PRECONDITION
        };
        // SAFETY: _exit leaves the copied parent ownership graph untouched.
        unsafe { libc::_exit(i32::from(!rejected)) }
    }
    let pid = i32::try_from(child).unwrap();
    let mut status = 0;
    // SAFETY: This waits only for the child created above.
    assert_eq!(unsafe { libc::waitpid(pid, &raw mut status, 0) }, pid);
    assert_eq!(status, 0);
    drop(held);
    // SAFETY: The parent still owns the instance and has no live children.
    assert_eq!(unsafe { session::destroy(pointer) }, 0);
}

#[test]
fn larger_records_keep_their_tail_and_unknown_extensions_are_rejected() {
    #[repr(C)]
    struct Extended {
        info: amdf_memory_scope_info_t,
        tail: [u64; 3],
    }
    unsafe {
        let mut instance = std::ptr::null_mut();
        assert_eq!(session::create(&parameters(), &raw mut instance), 0);
        let mut scope = std::ptr::null_mut();
        let mut count = 0;
        assert_eq!(
            memory::instance_scopes(instance, 1, &raw mut scope, &raw mut count),
            0
        );
        let mut extended = Extended {
            info: amdf_memory_scope_info_t {
                r#type: AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_INFO,
                structure_size: size_of::<Extended>() as u32,
                ..Default::default()
            },
            tail: [0xface; 3],
        };
        assert_eq!(memory::scope_info(scope, &raw mut extended.info), 0);
        assert_eq!(extended.info.structure_size, size_of::<Extended>() as u32);
        assert_eq!(extended.tail, [0xface; 3]);
        extended.info.next = std::ptr::dangling_mut::<c_void>();
        extended.info.memory_profile_count = 99;
        assert_eq!(
            memory::scope_info(scope, &raw mut extended.info),
            UNSUPPORTED
        );
        assert_eq!(extended.info.memory_profile_count, 99);
        assert_eq!(extended.tail, [0xface; 3]);
        assert_eq!(session::destroy(instance), 0);
    }
}

#[test]
fn callback_external_values_are_released_exactly_once() {
    struct ReleaseObservation {
        calls: AtomicUsize,
        value: AtomicPtr<amdf_external_memory_t>,
    }
    unsafe extern "C" fn release(
        state: *mut c_void,
        kind: u32,
        value: amdf_external_memory_payload_t,
    ) {
        assert_eq!(kind, AMDF_EXTERNAL_MEMORY_TYPE_OPAQUE_FD);
        assert_eq!(unsafe { value.file_descriptor }, 41);
        let state = unsafe { &*state.cast::<ReleaseObservation>() };
        let cleared = unsafe { &*state.value.load(Ordering::SeqCst) };
        assert_eq!(cleared.r#type, AMDF_EXTERNAL_MEMORY_TYPE_NONE);
        assert_eq!(cleared.byte_length, 0);
        assert!(cleared.release.is_none());
        state.calls.fetch_add(1, Ordering::SeqCst);
    }
    let state = ReleaseObservation {
        calls: AtomicUsize::new(0),
        value: AtomicPtr::new(std::ptr::null_mut()),
    };
    let mut value = amdf_external_memory_t {
        r#type: AMDF_EXTERNAL_MEMORY_TYPE_OPAQUE_FD,
        payload: amdf_external_memory_payload_t {
            file_descriptor: 41,
        },
        release: Some(release),
        release_user_data: (&raw const state).cast_mut().cast(),
        ..Default::default()
    };
    state.value.store(&raw mut value, Ordering::SeqCst);
    unsafe {
        memory::external_release(&raw mut value);
        memory::external_release(&raw mut value);
    }
    assert_eq!(state.calls.load(Ordering::SeqCst), 1);
    assert_eq!(value.r#type, 0);
    assert!(value.release.is_none());
}
