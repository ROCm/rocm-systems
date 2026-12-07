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
            let kfd = shared(connection::Kfd::with_hook(
                File::open("/dev/null").unwrap(),
                Arc::new(move |call| match call {
                    connection::Call::Wait(args, _) => {
                        args.result = uapi::WAIT_TIMEOUT;
                        Ok(())
                    }
                    connection::Call::DestroyEvent(_) => Ok(()),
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
                }),
            ));
            let vm = queue_fixture(kfd, File::open("/dev/null").unwrap(), node());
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
