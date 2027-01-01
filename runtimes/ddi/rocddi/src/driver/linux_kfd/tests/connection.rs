// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Exercise kernel output and retry contracts through the typed call boundary.

#![allow(clippy::unwrap_used, clippy::panic)]

use super::*;
use std::os::fd::{AsRawFd, IntoRawFd};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn endpoint(hook: IoctlHook) -> Kfd {
    Kfd::with_hook(File::open("/dev/null").unwrap(), hook)
}

#[test]
fn debugger_registration_is_stable_until_confirmed_runtime_disable() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let observed = calls.clone();
    let kfd = endpoint(Arc::new(move |call| {
        let Call::RuntimeEnable(args) = call else {
            panic!("unexpected ioctl")
        };
        observed
            .lock()
            .unwrap()
            .push((args.mode_mask, args.r_debug));
        Ok(())
    }));
    let first = Some(DebuggerRegistration {
        address: 0x1000,
        setup_ttmp: true,
        mode: DebuggerRegistrationMode::Require,
    });
    let second = Some(DebuggerRegistration {
        address: 0x2000,
        setup_ttmp: false,
        mode: DebuggerRegistrationMode::Require,
    });
    {
        let mut runtime = kfd.runtime_guard().unwrap();
        kfd.configure_debugger_locked(&mut runtime, first).unwrap();
        kfd.enable_runtime_locked(&mut runtime).unwrap();
        kfd.configure_debugger_locked(&mut runtime, first).unwrap();
        kfd.configure_debugger_locked(&mut runtime, None).unwrap();
        assert_eq!(runtime.state.debugger, first);
        assert_eq!(
            kfd.configure_debugger_locked(&mut runtime, second)
                .unwrap_err()
                .raw_os_error(),
            Some(errno::EBUSY)
        );
    }
    kfd.disable_runtime().unwrap();
    {
        let mut runtime = kfd.runtime_guard().unwrap();
        assert_eq!(runtime.state.debugger, None);
        kfd.configure_debugger_locked(&mut runtime, second).unwrap();
        kfd.enable_runtime_locked(&mut runtime).unwrap();
    }
    kfd.disable_runtime().unwrap();
    assert_eq!(
        *calls.lock().unwrap(),
        [(3, 0x1000), (0, 0), (1, 0x2000), (0, 0)]
    );
}

#[test]
fn advisory_debugger_registration_preserves_an_active_unregistered_context() {
    let mut kfd = endpoint(Arc::new(|_| {
        panic!("advisory request changed an active native context")
    }));
    kfd.mark_runtime_enabled_for_test();
    let request = DebuggerRegistration {
        address: 0x1000,
        setup_ttmp: true,
        mode: DebuggerRegistrationMode::Prefer,
    };
    {
        let mut runtime = kfd.runtime_guard().unwrap();
        assert!(
            !kfd.configure_debugger_locked(&mut runtime, Some(request))
                .unwrap()
        );
        assert!(runtime.state.debugger.is_none());
        kfd.enable_runtime_locked(&mut runtime).unwrap();
        assert_eq!(
            kfd.configure_debugger_locked(
                &mut runtime,
                Some(DebuggerRegistration {
                    mode: DebuggerRegistrationMode::Require,
                    ..request
                })
            )
            .unwrap_err()
            .raw_os_error(),
            Some(errno::EBUSY)
        );
    }
    assert!(!kfd.debugger_registration_matches(0x1000, true).unwrap());
}

#[test]
fn debugger_registration_survives_uncertain_enable_and_disable() {
    let calls = AtomicUsize::new(0);
    let kfd = endpoint(Arc::new(move |call| {
        let Call::RuntimeEnable(args) = call else {
            panic!("unexpected ioctl")
        };
        match calls.fetch_add(1, Ordering::Relaxed) {
            0 => {
                assert_eq!((args.mode_mask, args.r_debug), (3, 0x1000));
                Err(io::Error::from_raw_os_error(errno::EINTR))
            }
            1 => {
                assert_eq!(args.mode_mask, 0);
                Err(io::Error::from_raw_os_error(errno::EIO))
            }
            2 => {
                assert_eq!(args.mode_mask, 0);
                Ok(())
            }
            _ => panic!("unexpected lifecycle replay"),
        }
    }));
    let registration = Some(DebuggerRegistration {
        address: 0x1000,
        setup_ttmp: true,
        mode: DebuggerRegistrationMode::Require,
    });
    {
        let mut runtime = kfd.runtime_guard().unwrap();
        kfd.configure_debugger_locked(&mut runtime, registration)
            .unwrap();
        assert!(kfd.enable_runtime_locked(&mut runtime).is_err());
        assert_eq!(runtime.state.debugger, registration);
    }
    assert!(kfd.disable_runtime().is_err());
    assert_eq!(kfd.runtime_guard().unwrap().state.debugger, registration);
    kfd.disable_runtime().unwrap();
    assert_eq!(kfd.runtime_guard().unwrap().state.debugger, None);
}

#[test]
fn xnack_request_is_verified_before_runtime_enable() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let observed = calls.clone();
    let mode = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let native_mode = mode.clone();
    let kfd = endpoint(Arc::new(move |call| {
        match call {
            Call::XnackMode(args) => {
                observed.lock().unwrap().push(args.xnack_enabled);
                if args.xnack_enabled >= 0 {
                    native_mode.store(args.xnack_enabled != 0, Ordering::Release);
                }
                args.xnack_enabled = i32::from(native_mode.load(Ordering::Acquire));
            }
            Call::RuntimeEnable(args) => {
                assert_eq!(args.mode_mask, 1);
                assert!(native_mode.load(Ordering::Acquire));
                observed.lock().unwrap().push(2);
            }
            _ => panic!("unexpected ioctl"),
        }
        Ok(())
    }));
    let mut runtime = kfd.runtime_guard().unwrap();
    kfd.configure_xnack_mode_locked(&mut runtime, XnackModeRequest::Require(true))
        .unwrap();
    kfd.enable_runtime_locked(&mut runtime).unwrap();
    assert_eq!(*calls.lock().unwrap(), [-1, 1, -1, 2]);
}

#[test]
fn active_primary_xnack_request_can_query_but_cannot_change_mode() {
    let queries = Arc::new(AtomicUsize::new(0));
    let observed = queries.clone();
    let mut kfd = endpoint(Arc::new(move |call| {
        let Call::XnackMode(args) = call else {
            panic!("unexpected ioctl")
        };
        assert_eq!(args.xnack_enabled, -1, "active context issued a set");
        observed.fetch_add(1, Ordering::Relaxed);
        args.xnack_enabled = 1;
        Ok(())
    }));
    kfd.mark_runtime_enabled_for_test();
    let mut runtime = kfd.runtime_guard().unwrap();
    kfd.configure_xnack_mode_locked(&mut runtime, XnackModeRequest::Require(true))
        .unwrap();
    kfd.configure_xnack_mode_locked(&mut runtime, XnackModeRequest::Prefer(false))
        .unwrap();
    assert_eq!(
        kfd.configure_xnack_mode_locked(&mut runtime, XnackModeRequest::Require(false))
            .unwrap_err()
            .raw_os_error(),
        Some(errno::EBUSY)
    );
    assert_eq!(queries.load(Ordering::Relaxed), 3);
}

#[test]
fn preferred_xnack_falls_back_only_to_a_confirmed_live_mode() {
    for mode_changed in [false, true] {
        let effective = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mode = effective.clone();
        let queries = Arc::new(AtomicUsize::new(0));
        let observed = queries.clone();
        let kfd = endpoint(Arc::new(move |call| {
            let Call::XnackMode(args) = call else {
                panic!("unexpected ioctl")
            };
            if args.xnack_enabled >= 0 {
                mode.store(mode_changed, Ordering::Release);
                return Err(io::Error::from_raw_os_error(errno::EINTR));
            }
            observed.fetch_add(1, Ordering::Relaxed);
            args.xnack_enabled = i32::from(mode.load(Ordering::Acquire));
            Ok(())
        }));
        let mut runtime = kfd.runtime_guard().unwrap();
        kfd.configure_xnack_mode_locked(&mut runtime, XnackModeRequest::Prefer(true))
            .unwrap();
        assert_eq!(effective.load(Ordering::Acquire), mode_changed);
        assert_eq!(queries.load(Ordering::Relaxed), 2);
    }

    let queries = AtomicUsize::new(0);
    let kfd = endpoint(Arc::new(move |call| {
        let Call::XnackMode(args) = call else {
            panic!("unexpected ioctl")
        };
        if args.xnack_enabled >= 0 {
            return Err(io::Error::from_raw_os_error(errno::EPERM));
        }
        if queries.fetch_add(1, Ordering::Relaxed) > 0 {
            return Err(io::Error::from_raw_os_error(errno::EIO));
        }
        args.xnack_enabled = 0;
        Ok(())
    }));
    let mut runtime = kfd.runtime_guard().unwrap();
    assert_eq!(
        kfd.configure_xnack_mode_locked(&mut runtime, XnackModeRequest::Prefer(true))
            .unwrap_err()
            .raw_os_error(),
        Some(errno::EIO)
    );
    assert_eq!(runtime.state.enable, RuntimeState::Disabled);
}

#[test]
fn xnack_set_failure_and_unconfirmed_mode_never_enable_runtime() {
    for fail_set in [false, true] {
        let kfd = endpoint(Arc::new(move |call| {
            let Call::XnackMode(args) = call else {
                panic!("XNACK failure reached a non-mode ioctl")
            };
            if args.xnack_enabled >= 0 && fail_set {
                return Err(io::Error::from_raw_os_error(errno::EINTR));
            }
            args.xnack_enabled = 0;
            Ok(())
        }));
        let mut runtime = kfd.runtime_guard().unwrap();
        let error = kfd
            .configure_xnack_mode_locked(&mut runtime, XnackModeRequest::Require(true))
            .unwrap_err();
        if fail_set {
            assert_eq!(error.raw_os_error(), Some(errno::EINTR));
        } else {
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        }
        assert_eq!(runtime.state.enable, RuntimeState::Disabled);
    }
}

#[test]
fn clock_query_preserves_the_correlated_kernel_sample() {
    let kfd = endpoint(Arc::new(|call| {
        let Call::ClockCounters(counters) = call else {
            panic!("unexpected ioctl")
        };
        assert_eq!(counters.gpu_id, 42);
        counters.gpu_clock_counter = 11;
        counters.cpu_clock_counter = 22;
        counters.system_clock_counter = 33;
        counters.system_clock_frequency = 44;
        Ok(())
    }));
    let counters = kfd.clock_counters(42).unwrap();
    assert_eq!(counters.gpu_clock_counter, 11);
    assert_eq!(counters.cpu_clock_counter, 22);
    assert_eq!(counters.system_clock_counter, 33);
    assert_eq!(counters.system_clock_frequency, 44);
}

#[test]
fn available_memory_query_preserves_the_kernel_result() {
    let kfd = endpoint(Arc::new(|call| {
        let Call::AvailableMemory(memory) = call else {
            panic!("unexpected ioctl")
        };
        assert_eq!(memory.gpu_id, 42);
        assert_eq!(memory.pad, 0);
        memory.available = 0x3f5c_00000;
        Ok(())
    }));
    assert_eq!(kfd.available_memory(42).unwrap(), 0x3f5c_00000);
}

#[test]
fn ais_rejects_kernel_progress_beyond_the_submitted_transfer() {
    let kfd = endpoint(Arc::new(|call| {
        let Call::Ais(args) = call else {
            panic!("unexpected ioctl")
        };
        assert_eq!(args.requested_input().handle, 17);
        args.set_completed_output(uapi::AisOutput {
            size_copied: 4097,
            status: 0,
            pad: 0,
        });
        Ok(())
    }));
    let error = kfd
        .ais(uapi::AisInput {
            handle: 17,
            handle_offset: 0,
            file_offset: 0,
            size: 4096,
            operation: uapi::AIS_READ,
            descriptor: 3,
        })
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn mmio_allocation_requires_the_exact_native_contract() {
    let kfd = endpoint(Arc::new(|call| {
        let Call::Allocate(args) = call else {
            panic!("unexpected ioctl")
        };
        assert_ne!(args.va, 0);
        assert_eq!(args.va % 4096, 0);
        assert_eq!(args.size, 4096);
        assert_eq!(args.gpu_id, 42);
        assert_eq!(args.mmap_offset, 0);
        assert_eq!(
            args.flags,
            uapi::MMIO_REMAP | uapi::WRITABLE | uapi::COHERENT
        );
        args.handle = 17;
        args.mmap_offset = 3_u64 << 62;
        Ok(())
    }));
    let mut args = uapi::AllocMemory {
        va: 0x1_0000,
        size: 4096,
        gpu_id: 42,
        flags: uapi::MMIO_REMAP | uapi::WRITABLE | uapi::COHERENT,
        ..uapi::AllocMemory::default()
    };
    kfd.allocate_mmio(&mut args).unwrap();
    assert_eq!(args.handle, 17);
    assert_eq!(args.mmap_offset, 3_u64 << 62);

    args.flags |= uapi::NO_SUBSTITUTE;
    assert_eq!(
        kfd.allocate_mmio(&mut args).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
}

#[test]
fn trap_handler_preserves_device_and_gpu_addresses() {
    let kfd = endpoint(Arc::new(|call| {
        let Call::SetTrapHandler(args) = call else {
            panic!("unexpected ioctl")
        };
        assert_eq!(args.tba_address, 0x1_0000);
        assert_eq!(args.tma_address, 0x2_0000);
        assert_eq!(args.gpu_id, 42);
        assert_eq!(args.pad, 0);
        Ok(())
    }));
    kfd.set_trap_handler(42, 0x1_0000, 0x2_0000).unwrap();
}

#[test]
fn trap_handler_rejects_missing_device_identity() {
    let kfd = endpoint(Arc::new(|_| {
        panic!("invalid trap handler call reached KFD")
    }));
    assert_eq!(
        kfd.set_trap_handler(0, 1, 2).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
}

#[test]
fn allocation_accepts_exactly_one_supported_backing_kind() {
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let kfd = endpoint(Arc::new(move |call| {
        let Call::Allocate(_) = call else {
            panic!("unexpected ioctl")
        };
        observed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }));
    for kind in [uapi::VRAM, uapi::GTT, uapi::USERPTR] {
        let mut args = uapi::AllocMemory {
            flags: kind,
            ..uapi::AllocMemory::default()
        };
        kfd.allocate(&mut args).unwrap();
    }
    for flags in [
        0,
        uapi::VRAM | uapi::GTT,
        uapi::GTT | uapi::USERPTR,
        uapi::VRAM | uapi::USERPTR,
        uapi::VRAM | uapi::GTT | uapi::USERPTR,
        uapi::USERPTR | uapi::DOORBELL,
    ] {
        let mut args = uapi::AllocMemory {
            flags,
            ..uapi::AllocMemory::default()
        };
        assert_eq!(
            kfd.allocate(&mut args).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
    assert_eq!(calls.load(Ordering::Relaxed), 3);
}

#[test]
fn doorbell_allocation_requires_the_exact_gpuvm_contract() {
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let kfd = endpoint(Arc::new(move |call| {
        let Call::Allocate(args) = call else {
            panic!("unexpected ioctl")
        };
        assert_eq!(args.va, 0x10000);
        assert_eq!(args.size, 8192);
        assert_eq!(args.gpu_id, 42);
        observed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }));
    let required = uapi::DOORBELL | uapi::WRITABLE | uapi::COHERENT | uapi::NO_SUBSTITUTE;
    let mut args = uapi::AllocMemory {
        va: 0x10000,
        size: 8192,
        gpu_id: 42,
        flags: required,
        ..uapi::AllocMemory::default()
    };
    kfd.allocate_doorbells(&mut args).unwrap();
    for mut invalid in [
        uapi::AllocMemory { va: 0, ..args },
        uapi::AllocMemory { size: 0, ..args },
        uapi::AllocMemory {
            flags: required & !uapi::COHERENT,
            ..args
        },
    ] {
        assert_eq!(
            kfd.allocate_doorbells(&mut invalid).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[test]
fn dma_buf_metadata_size_is_retried_with_owned_storage() {
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let kfd = endpoint(Arc::new(move |call| {
        let Call::DmaBufInfo(args, metadata) = call else {
            panic!("unexpected DMA-BUF query call")
        };
        assert_eq!(args.descriptor, 7);
        if observed.fetch_add(1, Ordering::Relaxed) == 0 {
            assert!(metadata.is_empty());
            args.metadata_size = 4;
            Err(io::Error::from_raw_os_error(errno::EINVAL))
        } else {
            assert_eq!(metadata.len(), 4);
            metadata.copy_from_slice(&[1, 2, 3, 4]);
            args.size = 8192;
            args.gpu_id = 42;
            args.flags = uapi::GTT;
            Ok(())
        }
    }));
    let details = kfd.dma_buf_info(7).unwrap();
    assert_eq!(details.info.size, 8192);
    assert_eq!(details.info.gpu_id, 42);
    assert_eq!(details.info.flags, uapi::GTT);
    assert_eq!(details.metadata.as_slice(), &[1, 2, 3, 4]);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn export_owns_the_returned_descriptor_on_success_and_failure() {
    use std::io::Read;
    use std::os::unix::net::UnixStream;
    use std::time::{Duration, Instant};

    for errno in [None, Some(errno::EIO)] {
        let (mut observer, returned_stream) = UnixStream::pair().unwrap();
        observer.set_nonblocking(true).unwrap();
        let returned = returned_stream.into_raw_fd();
        let kfd = endpoint(Arc::new(move |call| {
            let Call::ExportDmaBuf(args) = call else {
                panic!("unexpected DMA-BUF export call")
            };
            assert_eq!(args.handle, 17);
            assert_eq!(args.flags, libc::O_CLOEXEC as u32);
            args.descriptor = u32::try_from(returned).unwrap();
            errno.map_or(Ok(()), |code| Err(io::Error::from_raw_os_error(code)))
        }));
        let result = kfd.export_dma_buf(17);
        if errno.is_none() {
            let file = result.unwrap();
            assert_eq!(file.as_raw_fd(), returned);
            drop(file);
        } else {
            assert_eq!(result.unwrap_err().raw_os_error(), errno);
        }
        // EOF observes closure independently of descriptor-number reuse.
        // Concurrent forks can retain a peer copy until their child exits.
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut descriptor = libc::pollfd {
            fd: observer.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ready = loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "returned DMA-BUF descriptor stayed open"
            );
            let timeout_ms = i32::try_from(remaining.as_nanos().div_ceil(1_000_000)).unwrap();
            // SAFETY: The pointer refers to one initialized, writable pollfd,
            // and observer keeps its file descriptor open through the call.
            let ready = unsafe { libc::poll(&raw mut descriptor, 1, timeout_ms) };
            if ready >= 0 {
                break ready;
            }
            let error = io::Error::last_os_error();
            assert_eq!(
                error.kind(),
                io::ErrorKind::Interrupted,
                "poll failed: {error}"
            );
        };
        assert_eq!(ready, 1, "returned DMA-BUF descriptor stayed open");
        assert_ne!(descriptor.revents & (libc::POLLIN | libc::POLLHUP), 0);
        let mut byte = [0];
        assert_eq!(observer.read(&mut byte).unwrap(), 0);
    }
}

#[test]
fn ipc_export_preserves_the_allocation_identity_and_flags() {
    let kfd = endpoint(Arc::new(|call| {
        let Call::IpcExportHandle(args) = call else {
            panic!("unexpected IPC export call")
        };
        assert_eq!(args.handle, 17);
        assert_eq!(args.gpu_id, 42);
        assert_eq!(args.flags, uapi::GTT | uapi::WRITABLE);
        args.share_handle = [1, 2, 3, 4];
        Ok(())
    }));
    assert_eq!(
        kfd.export_ipc_handle(17, 42, uapi::GTT | uapi::WRITABLE)
            .unwrap(),
        [1, 2, 3, 4]
    );
}

#[test]
fn ipc_handles_reject_invalid_inputs_and_empty_kernel_outputs() {
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let kfd = endpoint(Arc::new(move |call| {
        let Call::IpcExportHandle(_) = call else {
            panic!("unexpected IPC call")
        };
        observed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }));
    assert_eq!(
        kfd.export_ipc_handle(0, 42, uapi::GTT).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        kfd.export_ipc_handle(17, 0, uapi::GTT).unwrap_err().kind(),
        io::ErrorKind::InvalidInput
    );
    assert_eq!(
        kfd.export_ipc_handle(17, 42, uapi::GTT).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let kfd = endpoint(Arc::new(|_| panic!("invalid IPC import reached KFD")));
    for mut args in [
        uapi::IpcImportHandle {
            share_handle: [1, 2, 3, 4],
            gpu_id: 42,
            ..uapi::IpcImportHandle::default()
        },
        uapi::IpcImportHandle {
            va_addr: 0x10000,
            gpu_id: 42,
            ..uapi::IpcImportHandle::default()
        },
        uapi::IpcImportHandle {
            va_addr: 0x10000,
            share_handle: [1, 2, 3, 4],
            ..uapi::IpcImportHandle::default()
        },
    ] {
        assert_eq!(
            kfd.import_ipc_handle(&mut args).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
}

#[test]
fn ipc_import_preserves_kernel_outputs_on_failure() {
    let kfd = endpoint(Arc::new(|call| {
        let Call::IpcImportHandle(args) = call else {
            panic!("unexpected IPC import call")
        };
        assert_eq!(args.va_addr, 0x10000);
        assert_eq!(args.share_handle, [1, 2, 3, 4]);
        assert_eq!(args.gpu_id, 42);
        args.handle = 17;
        args.mmap_offset = 0x20000;
        args.flags = uapi::GTT | uapi::WRITABLE;
        Err(io::Error::from_raw_os_error(errno::ENOMEM))
    }));
    let mut args = uapi::IpcImportHandle {
        va_addr: 0x10000,
        share_handle: [1, 2, 3, 4],
        gpu_id: 42,
        ..uapi::IpcImportHandle::default()
    };
    assert_eq!(
        kfd.import_ipc_handle(&mut args).unwrap_err().raw_os_error(),
        Some(errno::ENOMEM)
    );
    assert_eq!(args.handle, 17);
    assert_eq!(args.mmap_offset, 0x20000);
    assert_eq!(args.flags, uapi::GTT | uapi::WRITABLE);
}

#[test]
fn svm_attributes_preserve_the_flexible_array_contract() {
    assert_eq!(uapi::svm_request(0), Some(uapi::SVM));
    assert_eq!(uapi::svm_request(2), Some(uapi::SVM + (16_u64 << 16)));
    assert!(uapi::svm_request(2044).is_some());
    assert!(uapi::svm_request(2045).is_none());

    let kfd = endpoint(Arc::new(|call| {
        let Call::Svm(args, attributes) = call else {
            panic!("unexpected SVM call")
        };
        assert_eq!(args.start_address, 0x10000);
        assert_eq!(args.size, 8192);
        assert_eq!(args.operation, uapi::SVM_OP_GET_ATTR);
        assert_eq!(args.attribute_count, 2);
        assert_eq!(attributes[0].attribute_type, uapi::SVM_ATTR_SET_FLAGS);
        assert_eq!(attributes[1].attribute_type, uapi::SVM_ATTR_ACCESS);
        assert_eq!(attributes[1].value, 42);
        attributes[0].value = uapi::SVM_FLAG_COHERENT;
        attributes[1].attribute_type = uapi::SVM_ATTR_ACCESS_IN_PLACE;
        Ok(())
    }));
    let mut attributes = [
        uapi::SvmAttribute {
            attribute_type: uapi::SVM_ATTR_SET_FLAGS,
            value: 0,
        },
        uapi::SvmAttribute {
            attribute_type: uapi::SVM_ATTR_ACCESS,
            value: 42,
        },
    ];
    kfd.svm_attributes(0x10000, 8192, uapi::SVM_OP_GET_ATTR, &mut attributes)
        .unwrap();
    assert_eq!(attributes[0].value, uapi::SVM_FLAG_COHERENT);
    assert_eq!(attributes[1].attribute_type, uapi::SVM_ATTR_ACCESS_IN_PLACE);
}

#[test]
fn svm_attributes_retry_transient_eagain() {
    for operation in [uapi::SVM_OP_SET_ATTR, uapi::SVM_OP_GET_ATTR] {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let kfd = endpoint(Arc::new(move |call| {
            let Call::Svm(args, attributes) = call else {
                panic!("unexpected SVM retry call")
            };
            assert_eq!(args.start_address, 0x10000);
            assert_eq!(args.size, 4096);
            assert_eq!(args.operation, operation);
            assert_eq!(args.attribute_count, 1);
            assert_eq!(
                attributes[0].attribute_type,
                uapi::SVM_ATTR_PREFETCH_LOCATION
            );
            assert_eq!(attributes[0].value, 42);
            if observed.fetch_add(1, Ordering::Relaxed) < 2 {
                Err(io::Error::from_raw_os_error(errno::EAGAIN))
            } else {
                Ok(())
            }
        }));
        let mut attributes = [uapi::SvmAttribute {
            attribute_type: uapi::SVM_ATTR_PREFETCH_LOCATION,
            value: 42,
        }];
        kfd.svm_attributes(0x10000, 4096, operation, &mut attributes)
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }
}

#[test]
fn checked_prefetch_reports_incomplete_placement_without_retry() {
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let kfd = endpoint(Arc::new(move |call| {
        let Call::Svm(args, _) = call else {
            panic!("unexpected checked prefetch call")
        };
        assert_eq!(args.operation, uapi::SVM_OP_PREFETCH_CHECKED);
        assert_eq!(observed.fetch_add(1, Ordering::Relaxed), 0);
        Err(io::Error::from_raw_os_error(errno::EAGAIN))
    }));
    let mut attributes = [uapi::SvmAttribute {
        attribute_type: uapi::SVM_ATTR_PREFETCH_LOCATION,
        value: 42,
    }];
    assert_eq!(
        kfd.svm_attributes(
            0x10000,
            4096,
            uapi::SVM_OP_PREFETCH_CHECKED,
            &mut attributes
        )
        .unwrap_err()
        .raw_os_error(),
        Some(errno::EAGAIN)
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}

#[test]
fn svm_retries_preserve_outputs_and_return_interruptions_or_other_errors() {
    for failure in [errno::EINTR, errno::EIO, errno::EBUSY] {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let kfd = endpoint(Arc::new(move |call| {
            let Call::Svm(args, attributes) = call else {
                panic!("unexpected SVM retry call")
            };
            assert_eq!(args.operation, uapi::SVM_OP_GET_ATTR);
            let attempt = observed.fetch_add(1, Ordering::Relaxed);
            assert!(attempt < 2, "only EAGAIN may be retried");
            assert_eq!(attributes[0].value, u32::try_from(attempt).unwrap());
            attributes[0].value += 1;
            Err(io::Error::from_raw_os_error(if attempt == 0 {
                errno::EAGAIN
            } else {
                failure
            }))
        }));
        let mut attributes = [uapi::SvmAttribute {
            attribute_type: uapi::SVM_ATTR_SET_FLAGS,
            value: 0,
        }];
        assert_eq!(
            kfd.svm_attributes(0x10000, 4096, uapi::SVM_OP_GET_ATTR, &mut attributes)
                .unwrap_err()
                .raw_os_error(),
            Some(failure)
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(attributes[0].value, 2);
    }
}

#[test]
fn svm_attributes_reject_invalid_ranges_before_ioctl() {
    let kfd = endpoint(Arc::new(|_| panic!("invalid SVM request reached KFD")));
    let mut attribute = [uapi::SvmAttribute {
        attribute_type: uapi::SVM_ATTR_SET_FLAGS,
        value: uapi::SVM_FLAG_COHERENT,
    }];
    for (address, size, operation) in [
        (0, 4096, uapi::SVM_OP_SET_ATTR),
        (0x10001, 4096, uapi::SVM_OP_SET_ATTR),
        (0x10000, 0, uapi::SVM_OP_SET_ATTR),
        (0x10000, 4097, uapi::SVM_OP_SET_ATTR),
        (0x10000, 4096, 2),
    ] {
        assert_eq!(
            kfd.svm_attributes(address, size, operation, &mut attribute)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }
}

#[test]
fn spm_preserves_the_complete_kernel_record() {
    let kfd = endpoint(Arc::new(|call| {
        let Call::Spm(args) = call else {
            panic!("unexpected SPM call")
        };
        assert_eq!(args.destination, 0x10_000);
        assert_eq!(args.size, 8192);
        assert_eq!(args.operation, uapi::SPM_OP_SET_DESTINATION);
        assert_eq!(args.timeout, 50);
        assert_eq!(args.gpu_id, 42);
        assert_eq!(args.bytes_copied, 0);
        assert_eq!(args.has_data_loss, 0);
        args.timeout = 7;
        args.bytes_copied = 4096;
        args.has_data_loss = 2;
        Err(io::Error::from_raw_os_error(errno::EIO))
    }));
    let mut args = uapi::Spm {
        destination: 0x10_000,
        size: 8192,
        operation: uapi::SPM_OP_SET_DESTINATION,
        timeout: 50,
        gpu_id: 42,
        bytes_copied: 0,
        has_data_loss: 0,
    };
    assert_eq!(
        kfd.spm(&mut args).unwrap_err().raw_os_error(),
        Some(errno::EIO)
    );
    assert_eq!(args.timeout, 7);
    assert_eq!(args.bytes_copied, 4096);
    assert_eq!(args.has_data_loss, 2);
}

#[test]
fn spm_rejects_invalid_operations_before_ioctl() {
    let kfd = endpoint(Arc::new(|_| panic!("invalid SPM request reached KFD")));
    for (gpu_id, operation) in [(0, uapi::SPM_OP_ACQUIRE), (42, 3)] {
        let mut args = uapi::Spm {
            operation,
            gpu_id,
            ..uapi::Spm::default()
        };
        assert_eq!(
            kfd.spm(&mut args).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
}

#[test]
fn mapping_retries_preserve_zero_partial_and_full_prefixes() {
    for map in [false, true] {
        for progress in 0..=3 {
            let calls = Arc::new(AtomicUsize::new(0));
            let observed = calls.clone();
            let kfd = endpoint(Arc::new(move |call| {
                let (args, devices) = match call {
                    Call::Map(args, devices) if map => (args, devices),
                    Call::Unmap(args, devices) if !map => (args, devices),
                    _ => panic!("wrong ioctl during mapping retry"),
                };
                assert_eq!(*devices, &[42, 53, 64]);
                assert_eq!(args.handle, 17);
                assert_eq!(args.count, 3);
                if observed.fetch_add(1, Ordering::Relaxed) == 0 {
                    assert_eq!(args.success, 0);
                    args.success = progress;
                    Err(io::Error::from_raw_os_error(errno::EINTR))
                } else {
                    assert_eq!(args.success, progress);
                    args.success = 3;
                    Ok(())
                }
            }));
            let mut completed = 0;
            assert_eq!(
                kfd.transfer(17, &[42, 53, 64], &mut completed, map)
                    .unwrap_err()
                    .raw_os_error(),
                Some(errno::EINTR)
            );
            assert_eq!(completed, progress);
            assert_eq!(
                calls.load(Ordering::Relaxed),
                1,
                "EINTR must reach the owner"
            );
            kfd.transfer(17, &[42, 53, 64], &mut completed, map)
                .unwrap();
            assert_eq!(completed, 3);
        }
    }
}

#[test]
fn malformed_prefixes_and_aperture_counts_are_rejected() {
    for (initial, returned, succeeds) in [(1, 0, false), (0, 4, false), (0, 1, true)] {
        let kfd = endpoint(Arc::new(move |call| {
            let Call::Map(args, _) = call else {
                panic!("expected MAP")
            };
            args.success = returned;
            if succeeds {
                Ok(())
            } else {
                Err(io::Error::from_raw_os_error(errno::EIO))
            }
        }));
        let mut completed = initial;
        assert_eq!(
            kfd.transfer(17, &[42, 53, 64], &mut completed, true)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(completed, returned);
    }
    let kfd = endpoint(Arc::new(|call| {
        let Call::Apertures(args, entries) = call else {
            panic!("expected apertures")
        };
        assert_eq!(args.pad, 0);
        args.count = if entries.is_empty() { 1 } else { 2 };
        Ok(())
    }));
    assert_eq!(
        kfd.apertures().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn hardware_exception_poll_uses_persistent_events_and_decodes_payload() {
    for (wait_result, memory_lost) in [
        (uapi::WAIT_TIMEOUT, 1_u8),
        (uapi::WAIT_COMPLETE, 0),
        (uapi::WAIT_COMPLETE, 1),
        (uapi::WAIT_COMPLETE, 2),
    ] {
        let kfd = endpoint(Arc::new(move |call| {
            match call {
                Call::CreateEvent(args) => {
                    assert_eq!(args.event_type, uapi::HW_EXCEPTION);
                    assert_eq!(args.auto_reset, 0);
                    assert_eq!(args.page_offset, 0);
                    args.event_id = 19;
                }
                Call::Wait(args, event) => {
                    assert_eq!(args.count, 1);
                    assert_eq!(args.timeout, 0);
                    assert_eq!(event.event_id, 19);
                    // kfd_hsa_hw_exception_data: reset_type, reset_cause,
                    // memory_lost, gpu_id (four native-endian u32 fields).
                    event.payload[0] = u64::from_ne_bytes([0, 0, 0, 0, 1, 0, 0, 0]);
                    event.payload[1] =
                        u64::from_ne_bytes([memory_lost, 0, 0, 0, 0x78, 0x56, 0x34, 0x12]);
                    args.result = wait_result;
                }
                _ => panic!("unexpected event call"),
            }
            Ok(())
        }));
        kfd.create_exception_event(uapi::HW_EXCEPTION, &mut uapi::CreateEvent::default())
            .unwrap();
        assert_eq!(
            kfd.hardware_exception(19).unwrap(),
            (wait_result == uapi::WAIT_COMPLETE).then_some(HardwareException {
                gpu_id: 0x1234_5678,
                reset_type: 0,
                memory_lost: memory_lost != 0,
                reset_cause: 1,
            })
        );
    }
}

#[test]
fn exception_wait_uses_both_persistent_events_and_preserves_timeout() {
    for (result, expected) in [
        (uapi::WAIT_COMPLETE, Some(true)),
        (uapi::WAIT_TIMEOUT, Some(false)),
        (u32::MAX, None),
    ] {
        let kfd = endpoint(Arc::new(move |call| {
            let Call::WaitExceptions(args, events) = call else {
                panic!("unexpected exception wait call")
            };
            assert_eq!(args.count, 2);
            assert_eq!(args.wait_all, 0);
            assert_eq!(args.timeout, 3);
            assert_eq!([events[0].event_id, events[1].event_id], [19, 20]);
            args.result = result;
            Ok(())
        }));
        let observed = kfd.wait_exception_events(19, 20, 3);
        match expected {
            Some(expected) => assert_eq!(observed.unwrap(), expected),
            None => assert_eq!(observed.unwrap_err().kind(), io::ErrorKind::InvalidData),
        }
    }
}

#[test]
fn memory_exception_poll_decodes_the_complete_uapi_payload() {
    let kfd = endpoint(Arc::new(|call| {
        match call {
            Call::CreateEvent(args) => {
                assert_eq!(args.event_type, uapi::MEMORY_EXCEPTION);
                assert_eq!(args.auto_reset, 0);
                assert_eq!(args.page_offset, 0);
                args.event_id = 20;
            }
            Call::Wait(args, event) => {
                assert_eq!(args.count, 1);
                assert_eq!(args.timeout, 0);
                assert_eq!(event.event_id, 20);
                event.payload[0] = u64::from_ne_bytes([1, 0, 0, 0, 1, 0, 0, 0]);
                event.payload[1] = u64::from_ne_bytes([0, 0, 0, 0, 1, 0, 0, 0]);
                event.payload[2] = 0x1234_5678_9abc_def0;
                event.payload[3] = u64::from_ne_bytes([42, 0, 0, 0, 3, 0, 0, 0]);
                args.result = uapi::WAIT_COMPLETE;
            }
            _ => panic!("unexpected event call"),
        }
        Ok(())
    }));
    kfd.create_exception_event(uapi::MEMORY_EXCEPTION, &mut uapi::CreateEvent::default())
        .unwrap();
    assert_eq!(
        kfd.memory_exception(20).unwrap(),
        Some(MemoryException {
            not_present: 1,
            read_only: 1,
            no_execute: 0,
            imprecise: 1,
            address: 0x1234_5678_9abc_def0,
            gpu_id: 42,
            error_type: 3,
        })
    );
}

#[test]
fn exception_reset_targets_the_existing_native_event() {
    let kfd = endpoint(Arc::new(|call| {
        let Call::ResetEvent(args) = call else {
            panic!("unexpected event call");
        };
        assert_eq!((args.event_id, args.pad), (19, 0));
        Ok(())
    }));
    kfd.reset_event(19).unwrap();
}

#[test]
fn unsupported_exception_type_is_rejected_before_the_ioctl() {
    let kfd = endpoint(Arc::new(|_| panic!("invalid event reached ioctl")));
    assert_eq!(
        kfd.create_exception_event(7, &mut uapi::CreateEvent::default())
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidInput
    );
}

#[test]
fn forked_endpoint_rejects_native_work() {
    let mut kfd = endpoint(Arc::new(|_| panic!("child reached ioctl")));
    kfd.process = crate::os::ProcessIdentity::with_pid_for_test(std::process::id().wrapping_add(1));
    assert_eq!(
        kfd.version().unwrap_err().kind(),
        io::ErrorKind::Unsupported
    );
    assert_eq!(
        kfd.create_queue(&mut uapi::CreateQueue::default())
            .unwrap_err()
            .kind(),
        io::ErrorKind::Unsupported
    );
    assert_eq!(
        kfd.destroy_queue(0).unwrap_err().kind(),
        io::ErrorKind::Unsupported
    );
    assert_eq!(
        kfd.map_doorbells(0, 8192, (0, u64::MAX))
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::Unsupported
    );
}

#[test]
fn doorbell_mmap_preserves_kfds_high_type_bits() {
    let kfd = endpoint(Arc::new(|_| panic!("mapping does not issue an ioctl")));
    let error = kfd
        .map_doorbells(3_u64 << 62, 8192, (0, u64::MAX))
        .err()
        .unwrap();
    // /dev/null cannot map a doorbell, but the tagged token must reach mmap.
    // Rejecting it during signed integer conversion loses valid KFD offsets.
    assert!(error.raw_os_error().is_some());
    assert_ne!(error.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn explicit_endpoint_close_consumes_descriptor_once() {
    let mut kfd = endpoint(Arc::new(|_| panic!("closed endpoint reached ioctl")));
    kfd.close().unwrap();
    assert!(kfd.file.is_none());
    let replacement = File::open("/dev/null").unwrap();
    kfd.close().unwrap();
    assert!(replacement.metadata().is_ok());
    assert_eq!(
        kfd.version().unwrap_err().kind(),
        io::ErrorKind::NotConnected
    );
}

#[test]
fn process_lifetime_never_selects_a_secondary_context() {
    let mut kfd = endpoint(Arc::new(|_| panic!("process policy issued a KFD ioctl")));
    kfd.prepare_context(DriverContextLifetime::Process).unwrap();
    kfd.prepare_context(DriverContextLifetime::Process).unwrap();
    kfd.close().unwrap();
}

#[test]
fn concurrent_instance_activation_selects_one_secondary_context() {
    let selections = Arc::new(AtomicUsize::new(0));
    let observed = selections.clone();
    let mut kfd = endpoint(Arc::new(move |call| {
        match call {
            Call::Version(version) => {
                version.major = 1;
                version.minor = 19;
            }
            Call::CreateProcess(args) => {
                assert_eq!((args.flags, args.pad), (0, 0));
                observed.fetch_add(1, Ordering::Relaxed);
            }
            Call::RuntimeEnable(args) => assert!(matches!(args.mode_mask, 0 | 1)),
            _ => panic!("unexpected context lifecycle ioctl"),
        }
        Ok(())
    }));
    std::thread::scope(|scope| {
        let threads = (0..8)
            .map(|_| scope.spawn(|| kfd.prepare_context(DriverContextLifetime::Session).unwrap()))
            .collect::<Vec<_>>();
        for thread in threads {
            thread.join().unwrap();
        }
    });
    assert_eq!(selections.load(Ordering::Relaxed), 1);
    kfd.enable_runtime().unwrap();
    kfd.close().unwrap();
    assert_eq!(selections.load(Ordering::Relaxed), 1);
}

#[test]
fn unsupported_version_leaves_context_selection_retryable() {
    let versions = Arc::new(AtomicUsize::new(0));
    let observed = versions.clone();
    let selections = Arc::new(AtomicUsize::new(0));
    let selected = selections.clone();
    let mut kfd = endpoint(Arc::new(move |call| {
        match call {
            Call::Version(version) => {
                version.major = 1;
                version.minor = if observed.fetch_add(1, Ordering::Relaxed) == 0 {
                    18
                } else {
                    19
                };
            }
            Call::CreateProcess(_) => {
                selected.fetch_add(1, Ordering::Relaxed);
            }
            _ => panic!("unsupported UAPI reached a native mutation"),
        }
        Ok(())
    }));
    assert_eq!(
        kfd.prepare_context(DriverContextLifetime::Session)
            .unwrap_err()
            .kind(),
        io::ErrorKind::Unsupported
    );
    assert_eq!(selections.load(Ordering::Relaxed), 0);
    kfd.prepare_context(DriverContextLifetime::Session).unwrap();
    assert_eq!(selections.load(Ordering::Relaxed), 1);
    kfd.close().unwrap();
}

#[test]
fn ambiguous_secondary_selection_requires_descriptor_teardown() {
    let selections = Arc::new(AtomicUsize::new(0));
    let observed = selections.clone();
    let mut kfd = endpoint(Arc::new(move |call| match call {
        Call::Version(version) => {
            version.major = 1;
            version.minor = 19;
            Ok(())
        }
        Call::CreateProcess(_) => {
            observed.fetch_add(1, Ordering::Relaxed);
            Err(io::Error::from_raw_os_error(errno::EIO))
        }
        _ => panic!("ambiguous selection replayed or touched runtime"),
    }));
    assert_eq!(
        kfd.prepare_context(DriverContextLifetime::Session)
            .unwrap_err()
            .raw_os_error(),
        Some(errno::EIO)
    );
    assert_eq!(
        kfd.prepare_context(DriverContextLifetime::Session)
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData
    );
    assert_eq!(
        kfd.enable_runtime().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    kfd.close().unwrap();
    assert_eq!(selections.load(Ordering::Relaxed), 1);
}

#[test]
fn runtime_enable_is_serialized_once_and_close_disables_once() {
    let modes = Arc::new(Mutex::new(Vec::new()));
    let observed = modes.clone();
    let mut kfd = endpoint(Arc::new(move |call| {
        let Call::RuntimeEnable(args) = call else {
            panic!("unexpected runtime lifecycle call")
        };
        assert_eq!(args.r_debug, 0);
        assert_eq!(args.capabilities_mask, 0);
        observed.lock().unwrap().push(args.mode_mask);
        Ok(())
    }));
    std::thread::scope(|scope| {
        let threads = (0..8)
            .map(|_| scope.spawn(|| kfd.enable_runtime().unwrap()))
            .collect::<Vec<_>>();
        for thread in threads {
            thread.join().unwrap();
        }
    });
    assert_eq!(*modes.lock().unwrap(), [1]);
    kfd.close().unwrap();
    kfd.close().unwrap();
    assert_eq!(*modes.lock().unwrap(), [1, 0]);
}

#[test]
fn interrupted_runtime_enable_and_failed_disable_preserve_retry_state() {
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let mut kfd = endpoint(Arc::new(move |call| {
        let Call::RuntimeEnable(args) = call else {
            panic!("unexpected runtime lifecycle call")
        };
        let call = observed.fetch_add(1, Ordering::Relaxed);
        match (call, args.mode_mask) {
            (0, 1) => Err(io::Error::from_raw_os_error(errno::EINTR)),
            (1, 1) | (3, 0) => Ok(()),
            (2, 0) => Err(io::Error::from_raw_os_error(errno::EIO)),
            _ => panic!("unexpected runtime retry"),
        }
    }));
    assert_eq!(
        kfd.enable_runtime().unwrap_err().raw_os_error(),
        Some(errno::EINTR)
    );
    kfd.enable_runtime().unwrap();
    assert_eq!(kfd.close().unwrap_err().raw_os_error(), Some(errno::EIO));
    assert!(kfd.file.is_some());
    kfd.close().unwrap();
    assert!(kfd.file.is_none());
    assert_eq!(calls.load(Ordering::Relaxed), 4);
}

#[test]
fn foreign_runtime_rejection_never_disables_unowned_state() {
    for errno in [16, 17] {
        let modes = Arc::new(Mutex::new(Vec::new()));
        let observed = modes.clone();
        let mut kfd = endpoint(Arc::new(move |call| {
            let Call::RuntimeEnable(args) = call else {
                panic!("unexpected runtime lifecycle call")
            };
            observed.lock().unwrap().push(args.mode_mask);
            assert_eq!(args.mode_mask, 1, "core disabled a foreign runtime");
            Err(io::Error::from_raw_os_error(errno))
        }));
        assert_eq!(
            kfd.enable_runtime().unwrap_err().raw_os_error(),
            Some(errno)
        );
        kfd.close().unwrap();
        assert!(kfd.file.is_none());
        assert_eq!(*modes.lock().unwrap(), [1]);
    }
}

#[test]
fn ambiguous_runtime_enable_requires_cleanup_without_replaying_enable() {
    let modes = Arc::new(Mutex::new(Vec::new()));
    let observed = modes.clone();
    let mut kfd = endpoint(Arc::new(move |call| {
        let Call::RuntimeEnable(args) = call else {
            panic!("unexpected runtime lifecycle call")
        };
        observed.lock().unwrap().push(args.mode_mask);
        match args.mode_mask {
            1 => Err(io::Error::from_raw_os_error(errno::EIO)),
            0 => Ok(()),
            _ => panic!("invalid runtime mode"),
        }
    }));
    assert_eq!(
        kfd.enable_runtime().unwrap_err().raw_os_error(),
        Some(errno::EIO)
    );
    assert_eq!(
        kfd.enable_runtime().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    kfd.close().unwrap();
    assert!(kfd.file.is_none());
    assert_eq!(*modes.lock().unwrap(), [1, 0]);
}

#[test]
fn core_runtime_info_uses_effective_registration_and_rejects_uncertain_enablement() {
    for failure in [
        None,
        Some(errno::EINTR),
        Some(errno::EIO),
        Some(errno::EBUSY),
    ] {
        let kfd = endpoint(Arc::new(move |call| match call {
            Call::RuntimeEnable(args) if args.mode_mask != 0 => {
                failure.map_or(Ok(()), |code| Err(io::Error::from_raw_os_error(code)))
            }
            Call::RuntimeEnable(_) => Ok(()),
            _ => panic!("unexpected core runtime ioctl"),
        }));
        {
            let mut runtime = kfd.runtime_guard().unwrap();
            kfd.configure_debugger_locked(
                &mut runtime,
                Some(DebuggerRegistration {
                    address: 0x4000,
                    setup_ttmp: true,
                    mode: DebuggerRegistrationMode::Prefer,
                }),
            )
            .unwrap();
        }
        assert_eq!(kfd.core_runtime_info().unwrap().runtime_state, 0);
        assert_eq!(kfd.core_runtime_info().unwrap().r_debug, 0);
        let _ = kfd.enable_runtime();
        match failure {
            None => {
                let info = kfd.core_runtime_info().unwrap();
                assert_eq!(
                    (info.runtime_state, info.r_debug, info.ttmp_setup),
                    (1, 0x4000, 1)
                );
            }
            Some(errno::EBUSY) => assert_eq!(kfd.core_runtime_info().unwrap().runtime_state, 0),
            Some(_) => assert!(kfd.core_runtime_info().is_err()),
        }
        kfd.disable_runtime().unwrap();
        assert_eq!(kfd.core_runtime_info().unwrap().r_debug, 0);
    }
}
