// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Failed trace controls can leave a driver-owned ID live. Count even
//! implicit operations at drop and check whether the VM stays retained.

use super::*;

#[test]
fn uncertain_trace_controls_preserve_ownership_and_retry_only_known_ids() {
    use crate::device::gpu::profiling::{
        PcSamplingIntervalUnit, PcSamplingMethod, PcSamplingRequest,
    };
    use crate::driver::PcSamplingResource;
    use uapi::{PC_SAMPLE_CREATE, PC_SAMPLE_DESTROY, PC_SAMPLE_START, PC_SAMPLE_STOP};

    let check_errno = |result: Result<(), Error>, expected| {
        assert_eq!(
            result.unwrap_err().native_status().unwrap().errno_code(),
            Some(expected)
        );
    };
    for resolved in [None, Some(errno::EALREADY)] {
        for failure in [errno::EBUSY, errno::EINTR, errno::EFAULT] {
            let ambiguous = failure != errno::EBUSY;
            let mut script = vec![
                (PC_SAMPLE_CREATE, 0, None),
                (PC_SAMPLE_START, 7, Some(errno::EIO)),
                (PC_SAMPLE_STOP, 7, resolved),
                (PC_SAMPLE_START, 7, None),
                (PC_SAMPLE_STOP, 7, Some(errno::EIO)),
                (PC_SAMPLE_STOP, 7, None),
                (PC_SAMPLE_DESTROY, 7, Some(failure)),
            ];
            if !ambiguous {
                script.push((PC_SAMPLE_DESTROY, 7, None));
            }
            let expected: Vec<_> = script.iter().map(|&(op, id, _)| (42, op, id)).collect();
            let calls = Arc::new(Mutex::new(Vec::new()));
            let observed = calls.clone();
            let vm = sampling_vm(Arc::new(move |call| match call {
                connection::Call::PcSample(args, _) => {
                    let mut log = observed.lock().unwrap();
                    let error = script.get(log.len()).and_then(|&(_, _, error)| error);
                    log.push((args.gpu_id, args.operation, args.trace_id));
                    if args.operation == PC_SAMPLE_CREATE {
                        args.trace_id = 7;
                    }
                    error.map_or(Ok(()), |code| Err(io::Error::from_raw_os_error(code)))
                }
                _ => panic!("unexpected KFD operation"),
            }));
            let request = PcSamplingRequest {
                method: PcSamplingMethod::Stochastic,
                unit: PcSamplingIntervalUnit::ClockCycles,
                interval: 128,
            };
            let mut trace =
                super::super::super::KfdPcSampling::create(vm.clone(), 42, request).unwrap();
            assert_eq!(Shared::strong_count(&vm), 2);

            // Resolve an uncertain start through stop, then restart. Duplicate
            // stop and start calls with known state must not contact KFD.
            check_errno(trace.start(), errno::EIO);
            assert_eq!(trace.start().unwrap_err().kind(), ErrorKind::Busy);
            trace.stop().unwrap();
            trace.stop().unwrap();
            trace.start().unwrap();
            trace.start().unwrap();

            // A failed stop must block destroy and restart until stop succeeds.
            check_errno(trace.destroy(), errno::EIO);
            assert_eq!(trace.start().unwrap_err().kind(), ErrorKind::Busy);
            check_errno(trace.destroy(), failure);
            if ambiguous {
                // The ID may already have retired. Neither another explicit
                // attempt nor Drop may submit it again. Its VM stays retained
                // through test process exit, as it would in production.
                assert_eq!(trace.start().unwrap_err().kind(), ErrorKind::DriverContract);
                assert_eq!(
                    trace.destroy().unwrap_err().kind(),
                    ErrorKind::DriverContract
                );
            } else {
                trace.destroy().unwrap();
                trace.destroy().unwrap();
            }
            drop(trace);
            assert_eq!(*calls.lock().unwrap(), expected);
            assert_eq!(Shared::strong_count(&vm), 1 + usize::from(ambiguous));
        }
    }
}

fn sampling_vm(hook: connection::IoctlHook) -> Shared<DeviceVm> {
    let kfd = shared(connection::Kfd::with_hook(
        File::open("/dev/null").unwrap(),
        Arc::new(move |call| match call {
            connection::Call::Wait(args, _) => {
                args.result = uapi::WAIT_TIMEOUT;
                Ok(())
            }
            connection::Call::DestroyEvent(_) => Ok(()),
            other => hook(other),
        }),
    ));
    queue_fixture(kfd, File::open("/dev/null").unwrap(), node())
}

fn configurations(
    args: &mut uapi::PcSampleArgs,
    records: &mut [uapi::PcSampleInfo],
) -> io::Result<()> {
    // Grow once, then return fewer entries. Ignore future methods,
    // units and flags without discarding the known configuration.
    if records.len() < 5 {
        args.num_sample_info = 5;
        return Err(io::Error::from_raw_os_error(errno::ENOSPC));
    }
    let valid = uapi::PcSampleInfo {
        method: uapi::PC_SAMPLE_METHOD_HOST_TRAP,
        unit: uapi::PC_SAMPLE_UNIT_MICROSECONDS,
        flags: uapi::PC_SAMPLE_FLAG_POWER_OF_TWO,
        interval_min: 64,
        interval_max: 512,
        interval: 128,
    };
    args.num_sample_info = 4;
    records[0] = uapi::PcSampleInfo {
        method: 99,
        ..valid
    };
    records[1] = uapi::PcSampleInfo { unit: 99, ..valid };
    records[2] = uapi::PcSampleInfo {
        flags: u64::MAX,
        ..valid
    };
    records[3] = valid;
    Ok(())
}

#[test]
fn only_unstarted_adoptions_can_return_to_the_external_owner() {
    use crate::device::gpu::profiling::{
        PcSamplingConfigurationSet, PcSamplingIntervalRestriction, PcSamplingIntervalUnit,
        PcSamplingMethod, PcSamplingRequest,
    };
    use crate::driver::{GpuPcSamplingOperations, PcSamplingResource};
    use std::num::NonZeroU32;

    for start in [None, Some(true), Some(false)] {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed = calls.clone();
        let vm = sampling_vm(Arc::new(move |call| {
            let connection::Call::PcSample(args, records) = call else {
                panic!("unexpected operation");
            };
            assert_eq!(args.gpu_id, 42);
            if args.operation == uapi::PC_SAMPLE_QUERY_CAPABILITIES {
                return configurations(args, records);
            }
            assert_eq!(args.trace_id, 17);
            observed.lock().unwrap().push(args.operation);
            if args.operation == uapi::PC_SAMPLE_START && start == Some(false) {
                return Err(io::Error::from_raw_os_error(errno::EIO));
            }
            Ok(())
        }));
        let driver = LinuxKfdDriver::new();
        let device = device(&vm);
        for (set, limits) in [
            (PcSamplingConfigurationSet::Supported, (64, 512)),
            (PcSamplingConfigurationSet::Available, (128, 128)),
        ] {
            let configs = driver.pc_sampling_configurations(&device, set).unwrap();
            assert_eq!(configs.len(), 1);
            let config = configs[0];
            assert_eq!((config.minimum_interval, config.maximum_interval), limits);
            assert_eq!(
                config.restriction,
                PcSamplingIntervalRestriction::PowerOfTwo
            );
        }
        let id = NonZeroU32::new(17).unwrap();
        let request = PcSamplingRequest {
            method: PcSamplingMethod::HostTrap,
            unit: PcSamplingIntervalUnit::Microseconds,
            interval: 512,
        };
        for interval in [32, 96, 1024] {
            let invalid = PcSamplingRequest {
                interval,
                ..request
            };
            assert_eq!(
                driver
                    .adopt_pc_sampling(&device, invalid, id)
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Unsupported
            );
        }
        let mut trace = driver.adopt_pc_sampling(&device, request, id).unwrap();
        if let Some(success) = start {
            assert_eq!(trace.start().is_ok(), success);
            trace.stop().unwrap();
            assert_eq!(
                trace.relinquish_adopted().unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
        } else {
            trace.relinquish_adopted().unwrap();
            assert!(trace.relinquish_adopted().is_err());
            assert!(trace.start().is_err());
        }
        drop(trace);
        let expected = if start.is_some() {
            vec![
                uapi::PC_SAMPLE_START,
                uapi::PC_SAMPLE_STOP,
                uapi::PC_SAMPLE_DESTROY,
            ]
        } else {
            vec![]
        };
        assert_eq!(*calls.lock().unwrap(), expected);
    }
}

#[test]
fn inconsistent_capability_counts_terminate_without_publishing_a_prefix() {
    use crate::device::gpu::profiling::PcSamplingConfigurationSet;
    use crate::driver::GpuPcSamplingOperations;

    // Reject a count beyond the bound, a contradictory ENOSPC, and a
    // perpetually growing list. A complete empty list is a valid answer.
    for (counts, success) in [
        (vec![257], false),
        (vec![1, 1], false),
        (vec![1, 2, 3], false),
        (vec![0], true),
    ] {
        let remaining = Arc::new(Mutex::new(counts.into_iter()));
        let script = remaining.clone();
        let vm = sampling_vm(Arc::new(move |call| {
            let connection::Call::PcSample(args, _) = call else {
                panic!("unexpected call")
            };
            assert_eq!(args.operation, uapi::PC_SAMPLE_QUERY_CAPABILITIES);
            assert_eq!(args.flags, uapi::PC_SAMPLE_QUERY_TYPE_FULL);
            args.num_sample_info = script.lock().unwrap().next().unwrap();
            if success {
                Ok(())
            } else {
                Err(io::Error::from_raw_os_error(errno::ENOSPC))
            }
        }));
        let result = LinuxKfdDriver::new()
            .pc_sampling_configurations(&device(&vm), PcSamplingConfigurationSet::Supported);
        if success {
            assert!(result.unwrap().is_empty());
        } else {
            assert_eq!(result.unwrap_err().kind(), ErrorKind::DriverContract);
        }
        assert_eq!(remaining.lock().unwrap().len(), 0);
    }
}

#[test]
fn failed_registration_releases_only_a_known_trace_and_retains_uncertain_owners() {
    use super::super::super::KfdPcSampling;
    use crate::device::gpu::profiling::{
        PcSamplingIntervalUnit, PcSamplingMethod, PcSamplingRequest,
    };
    let request = PcSamplingRequest {
        method: PcSamplingMethod::HostTrap,
        unit: PcSamplingIntervalUnit::Microseconds,
        interval: 512,
    };
    for (id, failure, cleanup_fails, retained) in [
        (0, None, false, true),
        (0, Some(errno::EINTR), false, true),
        (0, Some(errno::EEXIST), false, false),
        (17, Some(errno::EIO), false, false),
        (17, Some(errno::EIO), true, true),
    ] {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed = calls.clone();
        let vm = sampling_vm(Arc::new(move |call| {
            let connection::Call::PcSample(args, _) = call else {
                panic!("unexpected call")
            };
            observed
                .lock()
                .unwrap()
                .push((args.operation, args.trace_id));
            if args.operation == uapi::PC_SAMPLE_CREATE {
                args.trace_id = id;
                failure.map_or(Ok(()), |e| Err(io::Error::from_raw_os_error(e)))
            } else if cleanup_fails {
                Err(io::Error::from_raw_os_error(errno::EIO))
            } else {
                Ok(())
            }
        }));
        let err = KfdPcSampling::create(vm.clone(), 42, request)
            .err()
            .unwrap();
        if failure.is_none() {
            assert_eq!(err.kind(), ErrorKind::DriverContract);
        } else if failure == Some(errno::EEXIST) {
            assert_eq!(err.kind(), ErrorKind::Busy);
        } else {
            assert_eq!(err.native_status().unwrap().errno_code(), failure);
        }
        let mut expected = vec![(uapi::PC_SAMPLE_CREATE, 0)];
        if id != 0 {
            expected.push((uapi::PC_SAMPLE_DESTROY, id));
        }
        assert_eq!(*calls.lock().unwrap(), expected);
        assert_eq!(Shared::strong_count(&vm), 1 + usize::from(retained));
    }
}
