// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Replay the two independent notification streams without faulting hardware.

use super::*;
use crate::api::amd::hsa_amd_register_system_event_handler;
use crate::events::replay_system_event;
use rocddi::device::event::{
    DeviceEvent, GpuHardwareException, GpuMemoryFault, GpuMemoryFaultCause, GpuResetCause,
    GpuResetScope,
};
use std::ptr::null_mut;
use std::time::Instant;

static SYSTEM: Mutex<Vec<(u32, [u64; 3])>> = Mutex::new(Vec::new());
static QUEUE: Mutex<Vec<(Status, usize)>> = Mutex::new(Vec::new());

unsafe extern "C" fn system(event: *const HsaAmdEvent, _: *mut c_void) -> Status {
    // SAFETY: The callback borrows the notification for this invocation.
    let event = unsafe { &*event };
    SYSTEM
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push((event.event_type, event.payload));
    SUCCESS
}

unsafe extern "C" fn queue(status: Status, handle: *mut HsaQueue, _: *mut c_void) {
    QUEUE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push((status, handle as usize));
}

fn observe_queue_fault(key: usize) {
    let outcome = handle_queue_event(key, 16).unwrap();
    assert!(!outcome.rearm && outcome.callback.is_none());
}

#[test]
#[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
fn process_and_queue_faults_correlate_in_both_orders() {
    let agent = HsaAgent {
        handle: GPU_AGENT_BASE,
    };
    for queue_first in [true, false] {
        SYSTEM.lock().unwrap().clear();
        QUEUE.lock().unwrap().clear();
        assert_eq!(crate::hsa_init(), SUCCESS);
        let mut public = null_mut();
        // SAFETY: Callbacks use static synchronized state and ignore user data.
        unsafe {
            assert_eq!(
                hsa_amd_register_system_event_handler(Some(system), null_mut()),
                SUCCESS
            );
            assert_eq!(
                hsa_queue_create(
                    agent,
                    64,
                    QUEUE_TYPE_SINGLE,
                    Some(queue),
                    null_mut(),
                    0,
                    0,
                    &raw mut public
                ),
                SUCCESS
            );
        }
        let (endpoint, failed) = {
            let guard = lock().unwrap();
            let runtime = guard.as_ref().unwrap();
            assert!(runtime.events.observing());
            (
                runtime.agents.gpus[0].endpoint.id,
                runtime.events.failure_flag(),
            )
        };
        let key = public as usize;
        let mut fault = GpuMemoryFault {
            endpoint_id: None,
            virtual_address: 0x1234_5678_9000,
            page_not_present: true,
            read_only: true,
            no_execute: false,
            imprecise: false,
            cause: GpuMemoryFaultCause::None,
        };
        replay_system_event(&failed, Ok(Some(DeviceEvent::GpuMemoryFault(fault))));
        assert!(SYSTEM.lock().unwrap().is_empty());
        fault.endpoint_id = Some(endpoint);
        if queue_first {
            observe_queue_fault(key);
        }
        replay_system_event(&failed, Ok(Some(DeviceEvent::GpuMemoryFault(fault))));
        // Include a duplicate queue notification in either order.
        observe_queue_fault(key);
        observe_queue_fault(key);
        let reason = AMD_MEMORY_FAULT_PAGE_NOT_PRESENT | AMD_MEMORY_FAULT_READ_ONLY;
        let mut faulted = false;
        let mut address = 0_u64;
        let mut reported = 0_u32;
        // SAFETY: The ordinary queue stays live throughout all three queries.
        unsafe {
            for (attribute, output) in [
                (AMD_QUEUE_INFO_VM_FAULT_STATUS, (&raw mut faulted).cast()),
                (AMD_QUEUE_INFO_VM_FAULT_ADDRESS, (&raw mut address).cast()),
                (AMD_QUEUE_INFO_VM_FAULT_REASON, (&raw mut reported).cast()),
            ] {
                assert_eq!(hsa_amd_queue_get_info(public, attribute, output), SUCCESS);
            }
        }
        assert!(faulted);
        assert_eq!((address, reported), (fault.virtual_address, reason));
        let mut exception = GpuHardwareException {
            endpoint_id: None,
            origin_id: None,
            scope: GpuResetScope::WholeGpu,
            memory_lost: false,
            cause: GpuResetCause::Ecc,
        };
        replay_system_event(
            &failed,
            Ok(Some(DeviceEvent::GpuHardwareException(exception))),
        );
        exception.endpoint_id = Some(endpoint);
        replay_system_event(
            &failed,
            Ok(Some(DeviceEvent::GpuHardwareException(exception))),
        );
        assert!(QUEUE.lock().unwrap().is_empty());
        {
            let guard = lock().unwrap();
            let record = &guard.as_ref().unwrap().queue_state.queues[&key];
            assert_eq!(
                record.vm_fault_callback_state,
                if queue_first {
                    VmFaultCallbackState::Reported
                } else {
                    VmFaultCallbackState::Deferred
                }
            );
        }

        // Only a queue already identified when the system callback ran is
        // covered by that callback. A later observation needs exactly one
        // fallback if the observer fails before another process notification.
        replay_system_event(
            &failed,
            Err(rocddi::Error::Operation {
                kind: rocddi::ErrorKind::DeviceLost,
                detail: "scripted end of observation",
            }),
        );
        assert!(failed.load(Ordering::Acquire));
        if !queue_first {
            let deadline = Instant::now() + Duration::from_secs(5);
            while QUEUE.lock().unwrap().is_empty() {
                assert!(Instant::now() < deadline, "missing queue fallback");
                thread::yield_now();
            }
        }
        // SAFETY: The queue was idle and is still owned. The failed observer
        // rejects new registration without retaining another callback.
        unsafe {
            assert_eq!(
                hsa_amd_register_system_event_handler(Some(system), null_mut()),
                ERROR
            );
            assert_eq!(hsa_queue_destroy(public), SUCCESS);
        }
        assert_eq!(crate::hsa_shut_down(), SUCCESS);
        let expected = if queue_first {
            vec![]
        } else {
            vec![(MEMORY_FAULT, key)]
        };
        assert_eq!(*QUEUE.lock().unwrap(), expected);
        let reset = u64::from(AMD_HW_EXCEPTION_RESET_TYPE_OTHER)
            | (u64::from(AMD_HW_EXCEPTION_CAUSE_ECC) << 32);
        assert_eq!(
            *SYSTEM.lock().unwrap(),
            [
                (
                    AMD_GPU_MEMORY_FAULT_EVENT,
                    [agent.handle, address, u64::from(reason)]
                ),
                (AMD_GPU_HW_EXCEPTION_EVENT, [agent.handle, reset, 0]),
                (AMD_SYSTEM_SHUTDOWN_EVENT, [0; 3]),
            ]
        );
    }
}

#[test]
#[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
fn terminal_notification_retires_only_the_affected_counted_pool_entry() {
    static CALLS: Mutex<Vec<(usize, Status, Status)>> = Mutex::new(Vec::new());
    unsafe extern "C" fn report(status: Status, public: *mut HsaQueue, _: *mut c_void) {
        // SAFETY: Delivery retains the logical handle. Waiting for our own
        // callback to drain must fail without dropping the public reference.
        let release = unsafe { hsa_amd_counted_queue_release(public) };
        CALLS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((public as usize, status, release));
    }

    let agent = HsaAgent {
        handle: GPU_AGENT_BASE,
    };
    assert_eq!(crate::hsa_init(), SUCCESS);
    // Give each priority exactly one hardware slot, independent of the
    // caller's GPU_MAX_HW_QUEUES. No device capability is overridden.
    lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .queue_state
        .counted_queue_limit = 1;
    let acquire = |priority| {
        let mut public = null_mut();
        // SAFETY: The output lives through the call and callback state is static.
        let status = unsafe {
            hsa_amd_counted_queue_acquire(
                agent,
                QUEUE_TYPE_MULTI,
                priority,
                Some(report),
                null_mut(),
                0,
                &raw mut public,
            )
        };
        (status, public)
    };
    let normal = AMD_QUEUE_PRIORITY_NORMAL;
    let low = AMD_QUEUE_PRIORITY_LOW;
    let handles = [normal, normal, normal, low].map(|priority| {
        let (status, public) = acquire(priority);
        assert_eq!(status, SUCCESS);
        public
    });
    let key = {
        let guard = lock().unwrap();
        hardware_queue_key(&guard.as_ref().unwrap().queue_state, handles[0]).unwrap()
    };
    // SAFETY: Each live logical handle is released exactly once on this thread.
    unsafe {
        assert_eq!(hsa_amd_counted_queue_release(handles[1]), SUCCESS);
        // Deliver the invalid-packet status in software. No faulting packet
        // or queue error is submitted to the driver.
        let outcome = handle_queue_event(key, 32).unwrap();
        assert!(!outcome.rearm);
        outcome.callback.unwrap().invoke();
        let mut actual = CALLS.lock().unwrap().clone();
        actual.sort_unstable();
        let mut expected = [handles[0], handles[2]]
            .map(|q| (q as usize, INVALID_PACKET_FORMAT, INVALID_RUNTIME_STATE));
        expected.sort_unstable();
        assert_eq!(actual, expected);
        for i in [0, 2, 3] {
            assert_eq!(hsa_amd_counted_queue_release(handles[i]), SUCCESS);
        }
        assert_eq!(acquire(normal).0, OUT_OF_RESOURCES);
        let (status, unaffected) = acquire(low);
        assert_eq!(status, SUCCESS);
        assert_eq!(hsa_amd_counted_queue_release(unaffected), SUCCESS);
    }
    assert_eq!(crate::hsa_shut_down(), SUCCESS);
}
