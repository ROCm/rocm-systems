// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Native queue event delivery and scratch fault recovery.

use super::*;
use crate::admission::InFlightToken;
use rocddi::device::gpu::queue::{
    AqlQueueException, aql_scratch_lanes, decode_aql_queue_exception, decode_kfd_queue_exception,
    replace_scratch_owner,
};

/// Queue error callback detached from the registry lock before invocation.
struct PendingCallback {
    /// Application or default callback to invoke synchronously.
    callback: unsafe extern "C" fn(Status, *mut HsaQueue, *mut c_void),
    /// HSA status derived from native error details.
    status: Status,
    /// Public queue pointer passed to the callback.
    queue: usize,
    /// Caller-owned callback argument.
    data: CallbackArg,
}

impl PendingCallback {
    /// Selects application policy or the session's default error handler.
    fn new(
        callback: QueueErrorCallback,
        report_errors: bool,
        status: Status,
        queue: usize,
        data: CallbackArg,
    ) -> Option<Self> {
        Some(Self {
            callback: callback.or_else(|| {
                report_errors.then_some(default_queue_error as unsafe extern "C" fn(_, _, _))
            })?,
            status,
            queue,
            data,
        })
    }

    /// Invokes detached callback work while the worker retains queue lifetime.
    fn invoke(self) {
        // SAFETY: The worker join or counted handle's token retains the public
        // queue and its callback registration until this call returns.
        CallbackScope::run(|| unsafe {
            (self.callback)(self.status, self.queue as *mut HsaQueue, self.data.as_ptr())
        });
    }
}

/// Recipients admitted under the registry lock for one hardware queue error.
enum QueueCallbacks {
    /// An ordinary queue or the default unhandled-error policy.
    Single(PendingCallback),
    /// Explicit handlers on currently active borrowers of a pooled queue.
    Counted(Vec<(PendingCallback, InFlightToken)>),
}

impl QueueCallbacks {
    /// Retains each counted callback through delivery even if release starts
    /// immediately after the registry lock is dropped.
    fn counted(state: &QueueState, key: usize, status: Status) -> Option<Self> {
        let mut callbacks = Vec::new();
        for (&public, counted) in &state.counted_queues {
            if counted.hardware_queue != key {
                continue;
            }
            if let Some(handler) = &counted.callback {
                let token = handler.inflight.enter()?;
                callbacks.push((
                    PendingCallback {
                        callback: handler.function,
                        status,
                        queue: public,
                        data: handler.data,
                    },
                    token,
                ));
            }
        }
        (!callbacks.is_empty()).then_some(Self::Counted(callbacks))
    }

    /// Invokes the handlers after leaving the registry lock.
    fn invoke(self) {
        match self {
            Self::Single(callback) => callback.invoke(),
            Self::Counted(callbacks) => {
                for (callback, _token) in callbacks {
                    callback.invoke();
                }
            }
        }
    }
}

/// Captures an unhandled AQL error without waiting on application stderr.
unsafe extern "C" fn default_queue_error(
    _status: Status,
    _queue: *mut HsaQueue,
    _data: *mut c_void,
) {
    // Even an unlocked stderr write can block indefinitely on a full pipe.
    crate::core_dump::fatal_abort();
}

/// Result of processing one queue event before native rearming.
struct QueueEventOutcome {
    /// Callback to run after leaving the registry lock, if any.
    callback: Option<QueueCallbacks>,
    /// Whether the native event should be armed for another notification.
    rearm: bool,
}

/// Maps the legacy CP inactive-signal payload to an HSA status.
pub(super) fn queue_error_status(error: u64) -> Status {
    exception_status(decode_aql_queue_exception(error))
}

/// Maps the separate KFD error-event payload to an HSA status.
pub(super) fn queue_exception_status(error: u64) -> Status {
    exception_status(decode_kfd_queue_exception(error))
}

/// Maps the KFD wave exception codes in an error-event payload to the public
/// `hsa_amd_queue_exception_t` flags. The callback status is the same for abort,
/// trap and math errors, so clients read these flags to tell them apart.
pub(super) fn wave_exception_reason(error: u64) -> u32 {
    let waves = [
        (1, AMD_QUEUE_EXCEPTION_WAVE_ABORT),
        (2, AMD_QUEUE_EXCEPTION_WAVE_TRAP),
        (3, AMD_QUEUE_EXCEPTION_WAVE_MATH_ERROR),
        (4, AMD_QUEUE_EXCEPTION_WAVE_ILLEGAL_INSTRUCTION),
        (5, AMD_QUEUE_EXCEPTION_WAVE_MEMORY_VIOLATION),
        (6, AMD_QUEUE_EXCEPTION_WAVE_APERTURE_VIOLATION),
    ];
    waves
        .iter()
        .filter(|(code, _)| error & (1 << (code - 1)) != 0)
        .fold(0, |reason, (_, flag)| reason | flag)
}

/// Translates a decoded native queue exception into the public HSA ABI.
fn exception_status(exception: AqlQueueException) -> Status {
    match exception {
        AqlQueueException::Scratch { .. } | AqlQueueException::Unknown => ERROR,
        AqlQueueException::IncompatibleArguments => INCOMPATIBLE_ARGUMENTS,
        AqlQueueException::InvalidAllocation => INVALID_ALLOCATION,
        AqlQueueException::InvalidCodeObject => INVALID_CODE_OBJECT,
        AqlQueueException::MemoryFault => MEMORY_FAULT,
        AqlQueueException::InvalidPacketFormat => INVALID_PACKET_FORMAT,
        AqlQueueException::InvalidArgument => INVALID_ARGUMENT,
        AqlQueueException::OutOfRegisters => OUT_OF_REGISTERS,
        AqlQueueException::InvalidDispatchParameters => INVALID_DISPATCH_PARAMETERS,
        AqlQueueException::MemoryApertureViolation => MEMORY_APERTURE_VIOLATION,
        AqlQueueException::IllegalInstruction => ILLEGAL_INSTRUCTION,
        AqlQueueException::Exception => EXCEPTION,
    }
}

/// Prepares a callback for a queue event without holding the registry lock.
fn pending_callback(
    runtime: &crate::session::HsaSession,
    key: usize,
    status: Status,
) -> Option<QueueCallbacks> {
    let queue = runtime.queue_state.queues.get(&key)?;
    if queue.counted_pool_key.is_some() {
        if let Some(callbacks) = QueueCallbacks::counted(&runtime.queue_state, key, status) {
            return Some(callbacks);
        }
    }
    PendingCallback::new(
        queue.callback,
        runtime.config.queue_fault_message_enabled,
        status,
        queue.public_handle,
        queue.callback_data,
    )
    .map(QueueCallbacks::Single)
}

/// Excludes a failed queue from reuse before any callback is admitted or deferred.
fn pending_error_callback(
    runtime: &mut crate::session::HsaSession,
    key: usize,
    status: Status,
) -> Option<QueueCallbacks> {
    runtime
        .queue_state
        .queues
        .get_mut(&key)?
        .terminal_error
        .get_or_insert(status);
    if status == MEMORY_FAULT {
        // Publish the affected queue so a running system event worker can
        // attach the process fault's address and reason.
        let details = runtime.events.fault_details();
        let defer_to_system = runtime.events.observing();
        let queue = runtime.queue_state.queues.get_mut(&key)?;
        queue.vm_faulted = true;
        if let Some((_, address, reason)) = details.filter(|(agent, _, _)| *agent == queue.agent) {
            queue.vm_fault_address = address;
            queue.vm_fault_reason = reason;
        }
        match queue.vm_fault_callback_state.observe(defer_to_system) {
            VmFaultCallbackAction::Defer => {
                VM_FAULT_CONDVAR.notify_all();
                return None;
            }
            VmFaultCallbackAction::Ignore => return None,
            VmFaultCallbackAction::Callback => {}
        }
        // Without a system event handler, the queue callback is the only
        // fault notification available to the application.
    }
    pending_callback(runtime, key, status)
}

/// Translates a native event observation into queue callback work.
fn handle_queue_event(key: usize, observed: SignalValue) -> Option<QueueEventOutcome> {
    let mut guard = lock().ok()?;
    let runtime = guard.as_mut()?;
    if !runtime.queue_state.queues.contains_key(&key) {
        return None;
    }
    let error = observed as u64;
    if (error == 512 || aql_scratch_lanes(error).is_some())
        && runtime
            .queue_state
            .queues
            .get(&key)?
            .scratch_reclaim_pending
    {
        // CP can request another allocation while an older packet still uses
        // the bounded backing. Preserve the request until reclamation retires.
        return Some(QueueEventOutcome {
            callback: None,
            rearm: true,
        });
    }
    if error == 512 {
        let queue = runtime.queue_state.queues.get_mut(&key)?;
        let public = queue.public_handle;
        // SAFETY: CP's use-once event proves the last scratch use completed.
        let (native, backing) = unsafe { queue.native.parts_mut() };
        // SAFETY: Backing remains owned until clearing the stopped descriptor succeeds.
        if let Err(error) = unsafe { native.clear_scratch() } {
            return Some(QueueEventOutcome {
                callback: pending_error_callback(runtime, key, map_error(error)),
                rearm: false,
            });
        }
        let old = backing.scratch.take();
        backing.inactive_signal.release_queue();
        scratch::use_once(&queue.native, false);
        drop(guard);
        if let Some(old) = old {
            crate::tool_events::free_start(public as *const HsaQueue);
            drop(old);
            crate::tool_events::free_end(public as *const HsaQueue);
        }
        return Some(QueueEventOutcome {
            callback: None,
            rearm: true,
        });
    }
    let Some(lanes_per_wave) = aql_scratch_lanes(error) else {
        return Some(QueueEventOutcome {
            callback: pending_error_callback(runtime, key, queue_error_status(error)),
            rearm: false,
        });
    };
    let (
        device,
        gpu,
        public,
        private_segment_size,
        dispatch_id,
        lanes_per_group,
        policy,
        cooperative,
    ) = {
        let queue = runtime.queue_state.queues.get(&key)?;
        let index = runtime.agents.gpu_index(queue.agent)?;
        let Some((private_segment_size, dispatch_id, lanes_per_group)) =
            dispatch_private_segment(queue)
        else {
            return Some(QueueEventOutcome {
                callback: pending_error_callback(runtime, key, ERROR),
                rearm: false,
            });
        };
        (
            runtime.agents.gpus[index].device.clone(),
            runtime.agents.gpus[index].info(),
            queue.public_handle,
            private_segment_size,
            dispatch_id,
            lanes_per_group,
            queue.scratch_policy.clone(),
            queue.cooperative_refs != 0,
        )
    };
    drop(guard);
    crate::tool_events::alloc_start(public as *const HsaQueue, dispatch_id);
    let allocated = scratch::allocate_with_pressure(
        &device,
        &gpu,
        private_segment_size,
        lanes_per_wave,
        lanes_per_group.div_ceil(lanes_per_wave),
        policy.reduce_occupancy && !cooperative,
    );
    let mut guard = if let Ok(guard) = lock() {
        guard
    } else {
        crate::tool_events::alloc_end(public as *const HsaQueue, dispatch_id, 0, 0);
        return None;
    };
    let Some(runtime) = guard.as_mut() else {
        drop(guard);
        crate::tool_events::alloc_end(public as *const HsaQueue, dispatch_id, 0, 0);
        return None;
    };
    let Some(queue) = runtime.queue_state.queues.get_mut(&key) else {
        drop(guard);
        crate::tool_events::alloc_end(public as *const HsaQueue, dispatch_id, 0, 0);
        return None;
    };
    let result = allocated.and_then(|(allocation, scratch, reduced)| {
        // SAFETY: The backing stays paired with this queue, and the candidate
        // is staged before its address can be written to native control state.
        let (native, backing) = unsafe { queue.native.parts_mut() };
        let old = replace_scratch_owner(
            &mut backing.scratch,
            &mut backing.uncertain_scratch,
            allocation,
            OUT_OF_RESOURCES,
            || {
                // SAFETY: The inactive signal reports a stopped queue. Both
                // old and candidate allocations remain owned if the update
                // fails or unwinds.
                unsafe { native.set_scratch(scratch) }.map_err(map_error)
            },
        )?;
        let old_visible = queue.scratch_event_visibility == ScratchEventVisibility::Published;
        let use_once = reduced
            || policy.reclaim
                && !cooperative
                && scratch.byte_length
                    > if policy.asynchronous {
                        policy.async_limit.load(Ordering::Acquire)
                    } else {
                        policy.single_limit
                    };
        // Publish USE_SCRATCH_ONCE before releasing the CP's stopped queue.
        if let Some(control) = native.info().aql_control {
            // SAFETY: Native queue owns the aligned properties word.
            let properties = unsafe {
                &*(AqlControlRegion::properties_address_at(control.host_base())
                    as *const std::sync::atomic::AtomicU32)
            };
            if use_once {
                properties.fetch_or(1 << 4, Ordering::Release);
            } else {
                properties.fetch_and(!(1 << 4), Ordering::Release);
            }
        }
        backing.inactive_signal.release_queue();
        Ok((scratch, old, old_visible))
    });
    let (size, slots) = result.as_ref().map_or((0, 0), |(scratch, _, _)| {
        (
            scratch.byte_length as usize,
            scratch.maximum_wave_count as usize,
        )
    });
    let (outcome, old, old_visible) = match result {
        Ok((_, old, old_visible)) => (
            QueueEventOutcome {
                callback: None,
                rearm: true,
            },
            old,
            old_visible,
        ),
        Err(status) => (
            QueueEventOutcome {
                callback: pending_error_callback(runtime, key, status),
                rearm: false,
            },
            None,
            false,
        ),
    };
    drop(guard);
    if let Some(old) = old {
        if old_visible {
            crate::tool_events::free_start(public as *const HsaQueue);
            drop(old);
            crate::tool_events::free_end(public as *const HsaQueue);
        } else {
            drop(old);
        }
    }
    crate::tool_events::alloc_end(public as *const HsaQueue, dispatch_id, size, slots);
    Some(outcome)
}

/// Interprets retirement retries only while the native queue remains usable.
/// Success with `true` permits release of the scratch owner.
fn scratch_reclaim_result(
    result: Result<(), rocddi::Error>,
    available: impl FnOnce() -> bool,
    pending: &mut bool,
) -> Result<bool, Status> {
    match result {
        Ok(()) => {
            *pending = false;
            Ok(true)
        }
        Err(error)
            if matches!(
                error.kind(),
                rocddi::ErrorKind::Busy | rocddi::ErrorKind::Unsupported
            ) && available() =>
        {
            *pending |= error.kind() == rocddi::ErrorKind::Busy;
            Ok(false)
        }
        Err(error) => Err(map_error(error)),
    }
}

/// Reclaims over-limit or idle scratch, preserving backing on every failure.
fn reclaim_idle_scratch(key: usize, stop: &AtomicBool) -> Result<(), Status> {
    let mut guard = lock()?;
    let Some(runtime) = guard.as_mut() else {
        return Ok(());
    };
    let Some(queue) = runtime.queue_state.queues.get_mut(&key) else {
        return Ok(());
    };
    if !queue.scratch_policy.asynchronous
        || queue.cooperative_refs != 0
        || queue.inactivated
        || queue.teardown_started
    {
        return Ok(());
    }
    let (read, write) = queue
        .native
        .progress()
        .map_err(map_error)
        .inspect_err(|&status| {
            queue.terminal_error.get_or_insert(status);
        })?;
    if read == 0 {
        return Ok(());
    }
    if read != write {
        queue.scratch_idle_since = None;
    } else if queue.scratch_idle_since.is_none() {
        queue.scratch_idle_since = Some(std::time::Instant::now());
    }
    let idle = queue
        .scratch_idle_since
        .is_some_and(|since| since.elapsed() >= Duration::from_millis(100));
    if let Some(control) = queue
        .native
        .info()
        .aql_control
        .filter(|_| !queue.scratch_reclaim_pending)
    {
        // Use-once scratch has its own CP retirement event (512). Do not
        // overlap that protocol with asynchronous index-bound reclamation.
        let properties =
            unsafe { &*(control.properties_host_address() as *const std::sync::atomic::AtomicU32) };
        if properties.load(Ordering::Acquire) & (1 << 4) != 0 {
            return Ok(());
        }
    }
    // SAFETY: Native queue and its scratch stay paired throughout reclamation.
    let (native, backing) = unsafe { queue.native.parts_mut() };
    let Some(allocation) = &backing.scratch else {
        return Ok(());
    };
    let over_limit =
        allocation.info().size > queue.scratch_policy.async_limit.load(Ordering::Acquire);
    if !idle && !over_limit && !queue.scratch_reclaim_pending {
        return Ok(());
    }
    if !scratch_reclaim_result(
        native.reclaim_scratch(stop),
        || native.check().is_ok(),
        &mut queue.scratch_reclaim_pending,
    )
    .inspect_err(|&status| {
        queue.terminal_error.get_or_insert(status);
    })? {
        return Ok(());
    }
    let old = backing.scratch.take();
    let public = queue.public_handle;
    queue.scratch_idle_since = None;
    drop(guard);
    if let Some(old) = old {
        crate::tool_events::free_start(public as *const HsaQueue);
        drop(old);
        crate::tool_events::free_end(public as *const HsaQueue);
    }
    Ok(())
}

/// Runs one reclaim poll and ends the worker on a terminal failure, even when
/// no application callback is registered. Notification occurs after polling
/// releases the registry lock and only while callback delivery is still live.
fn reclaim_and_notify(
    reclaim: impl FnOnce() -> Result<(), Status>,
    notify: impl FnOnce(Status),
    stop: &AtomicBool,
    alive: &AtomicBool,
) -> bool {
    if stop.load(Ordering::Acquire) || !alive.load(Ordering::Acquire) {
        return false;
    }
    if let Err(status) = reclaim() {
        if !stop.load(Ordering::Acquire) && alive.load(Ordering::Acquire) {
            notify(status);
        }
        return false;
    }
    true
}

/// Polls queue events and invokes callbacks outside the runtime lock.
pub(super) fn queue_event_worker(
    stop: &AtomicBool,
    alive: &AtomicBool,
    signal: &QueueEventSignal,
    observer_failed: &AtomicBool,
    key: usize,
) {
    let mut inactive_armed = true;
    let mut error_armed = true;
    let mut observer_failure_checked = false;
    let mut reclaim_check = std::time::Instant::now();
    let mut reclaim_enabled = true;
    while !stop.load(Ordering::Acquire) && alive.load(Ordering::Acquire) {
        let Some(token) = crate::admission::enter_runtime_service() else {
            thread::sleep(Duration::from_millis(1));
            continue;
        };
        if crate::admission::ApiLeaseScope::run(token, || {
            let error = signal.load_error();
            let callback = if !observer_failure_checked && observer_failed.load(Ordering::Acquire) {
                observer_failure_checked = true;
                let mut guard = match lock() {
                    Ok(guard) => guard,
                    Err(_) => return std::ops::ControlFlow::Break(()),
                };
                let Some(runtime) = guard.as_mut() else {
                    return std::ops::ControlFlow::Break(());
                };
                let Some(queue) = runtime.queue_state.queues.get_mut(&key) else {
                    return std::ops::ControlFlow::Break(());
                };
                if queue.vm_fault_callback_state.take_after_system_failure() {
                    pending_callback(runtime, key, MEMORY_FAULT)
                } else {
                    None
                }
            } else if error != 0 && error_armed {
                reclaim_enabled = false;
                error_armed = false;
                let mut guard = match lock() {
                    Ok(guard) => guard,
                    Err(_) => return std::ops::ControlFlow::Break(()),
                };
                let Some(runtime) = guard.as_mut() else {
                    return std::ops::ControlFlow::Break(());
                };
                let Some(queue) = runtime.queue_state.queues.get_mut(&key) else {
                    return std::ops::ControlFlow::Break(());
                };
                // Record the reason before the callback so it can query it.
                queue.exception_reason = wave_exception_reason(error as u64);
                let callback =
                    pending_error_callback(runtime, key, queue_exception_status(error as u64));
                signal.release_error();
                callback
            } else {
                if error == 0 {
                    error_armed = true;
                }
                let observed = signal.load_inactive();
                if observed == 0 {
                    inactive_armed = true;
                    None
                } else if inactive_armed {
                    inactive_armed = false;
                    handle_queue_event(key, observed).and_then(|outcome| {
                        inactive_armed = outcome.rearm;
                        reclaim_enabled &= outcome.rearm;
                        outcome.callback
                    })
                } else {
                    None
                }
            };
            if let Some(callback) = callback {
                if stop.load(Ordering::Acquire) || !alive.load(Ordering::Acquire) {
                    return std::ops::ControlFlow::Break(());
                }
                callback.invoke();
            }
            if reclaim_enabled && reclaim_check.elapsed() >= Duration::from_millis(25) {
                reclaim_check = std::time::Instant::now();
                if !reclaim_and_notify(
                    || reclaim_idle_scratch(key, stop),
                    |status| {
                        let callback = lock()
                            .ok()
                            .and_then(|guard| pending_callback(guard.as_ref()?, key, status));
                        if let Some(callback) = callback {
                            callback.invoke();
                        }
                    },
                    stop,
                    alive,
                ) {
                    return std::ops::ControlFlow::Break(());
                }
            }
            std::ops::ControlFlow::Continue(())
        })
        .is_break()
        {
            return;
        }
        // Sleep outside admission. Checkout wakes a cached queue promptly.
        // Keep polling even when idle for late errors, observer failure,
        // shutdown and scratch reclamation independent of the shared mailbox.
        if signal.cached.load(Ordering::Acquire) {
            thread::park_timeout(Duration::from_millis(1));
        } else {
            thread::sleep(Duration::from_micros(20));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use rocddi::ErrorKind;

    /// Observations recorded without unwinding through the C callback boundary.
    struct CallbackProbe {
        status: Status,
        queue: usize,
        in_callback: bool,
    }

    unsafe extern "C" fn record_error(status: Status, queue: *mut HsaQueue, data: *mut c_void) {
        // SAFETY: The test retains exclusive probe storage until invoke returns.
        let probe = unsafe { &mut *data.cast::<CallbackProbe>() };
        probe.status = status;
        probe.queue = queue as usize;
        probe.in_callback = CallbackScope::active();
    }

    #[test]
    #[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
    fn cached_private_queue_services_late_errors_before_reuse() {
        assert_eq!(crate::hsa_init(), SUCCESS);
        let slot = rocddi::memory::storage::RetainOnDrop::new(DispatchQueue::error_slot().unwrap());
        // SAFETY: Retain the slot through checked retirement, even on panic.
        let queue = unsafe {
            DispatchQueue::create(
                HsaAgent {
                    handle: GPU_AGENT_BASE,
                },
                0,
                &slot,
            )
        }
        .unwrap();
        let key = queue.handle().as_ptr() as usize;
        {
            let guard = lock().unwrap();
            let state = &guard.as_ref().unwrap().queue_state;
            let signal = state.queues[&key].event_signal();
            assert!(!signal.cached.load(Ordering::Acquire));
            queue.cache(state).unwrap();
            assert!(signal.cached.load(Ordering::Acquire));
            assert!(queue.checkout(state));
            assert!(!signal.cached.load(Ordering::Acquire));
            queue.cache(state).unwrap();
            // SAFETY: The registry retains the idle queue and its mapped
            // signal. Inject a CP invalid-packet notification atomically.
            unsafe { &*(signal.inactive_address as *const AmdSignal) }
                .value
                .store(32, Ordering::Release);
            assert!(!queue.checkout(state));
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while slot.load(Ordering::Acquire) == SUCCESS {
            assert!(
                std::time::Instant::now() < deadline,
                "missing idle queue error"
            );
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(slot.load(Ordering::Acquire), INVALID_PACKET_FORMAT);
        {
            let guard = lock().unwrap();
            assert!(queue.checkout(&guard.as_ref().unwrap().queue_state));
        }
        queue.retire().unwrap();
        drop(slot.into_inner());
        assert_eq!(crate::hsa_shut_down(), SUCCESS);
    }

    #[test]
    fn explicit_queue_callback_preserves_arguments_and_overrides_default_policy() {
        for report_errors in [false, true] {
            let mut probe = CallbackProbe {
                status: SUCCESS,
                queue: 0,
                in_callback: false,
            };
            let mut queue_storage = [0u64; 16];
            let queue = queue_storage.as_mut_ptr() as usize;
            // SAFETY: The probe remains live until synchronous invocation ends.
            let data = unsafe { CallbackArg::new((&raw mut probe).cast()) };
            PendingCallback::new(Some(record_error), report_errors, MEMORY_FAULT, queue, data)
                .unwrap()
                .invoke();
            assert_eq!(probe.status, MEMORY_FAULT);
            assert_eq!(probe.queue, queue);
            assert!(probe.in_callback);
            assert!(!CallbackScope::active());
        }
        // SAFETY: The null argument has no storage to retain.
        let data = unsafe { CallbackArg::new(std::ptr::null_mut()) };
        assert!(PendingCallback::new(None, false, MEMORY_FAULT, 0, data).is_none());
    }

    #[test]
    fn counted_callbacks_follow_live_handles_and_drain_before_release() {
        use std::sync::mpsc::{RecvTimeoutError, channel};

        let hardware = HsaQueue {
            queue_type: QUEUE_TYPE_MULTI,
            features: QUEUE_FEATURE_KERNEL_DISPATCH,
            base_address: std::ptr::null_mut(),
            doorbell_signal: HsaSignal { handle: 0 },
            size: 64,
            reserved: 0,
            id: 7,
        };
        let key = (&raw const hardware) as usize;
        let mut state = QueueState::new(1);
        let mut probes = std::array::from_fn::<_, 2, _>(|_| CallbackProbe {
            status: SUCCESS,
            queue: 0,
            in_callback: false,
        });
        // The test inspects the probes between deliveries. Derive callback
        // pointers directly from storage without retaining mutable reborrows.
        let handles = [&raw mut probes[0], &raw mut probes[1]].map(|probe| {
            // SAFETY: Hardware and probes remain live through delivery and release.
            let counted = unsafe {
                CountedQueue::new(
                    key,
                    (1, 0),
                    Some(record_error),
                    CallbackArg::new(probe.cast()),
                )
            }
            .unwrap();
            let public = counted.public_pointer() as usize;
            state.counted_queues.insert(public, counted);
            public
        });
        let pending = QueueCallbacks::counted(&state, key, MEMORY_FAULT).unwrap();
        let first = state.counted_queues.remove(&handles[0]).unwrap();
        let (send, recv) = channel();
        let release = thread::spawn(move || {
            send.send(()).unwrap();
            first.release();
            send.send(()).unwrap();
        });
        recv.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(
            recv.recv_timeout(Duration::from_millis(20)),
            Err(RecvTimeoutError::Timeout)
        );
        pending.invoke();
        recv.recv_timeout(Duration::from_secs(1)).unwrap();
        release.join().unwrap();
        for (probe, handle) in probes.iter().zip(handles) {
            assert_eq!(probe.queue, handle);
            assert_eq!(probe.status, MEMORY_FAULT);
            assert!(probe.in_callback);
        }
        QueueCallbacks::counted(&state, key, INVALID_PACKET_FORMAT)
            .unwrap()
            .invoke();
        assert_eq!(probes[0].status, MEMORY_FAULT);
        assert_eq!(probes[1].status, INVALID_PACKET_FORMAT);
        state.counted_queues.remove(&handles[1]).unwrap().release();
        assert!(QueueCallbacks::counted(&state, key, ERROR).is_none());
    }

    #[test]
    #[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
    fn private_dispatch_observes_fault_before_callback_delivery() {
        assert_eq!(crate::hsa_init(), SUCCESS);
        let slot = rocddi::memory::storage::RetainOnDrop::new(DispatchQueue::error_slot().unwrap());
        // SAFETY: Retain the slot through checked retirement, even on panic.
        let queue = unsafe {
            DispatchQueue::create(
                HsaAgent {
                    handle: GPU_AGENT_BASE,
                },
                0,
                &slot,
            )
        }
        .unwrap();
        assert_eq!(queue.check(), Ok(()));
        // Keep delivery pending, as when a system handler owns notification.
        let key = queue.handle().as_ptr() as usize;
        let outcome = handle_queue_event(key, 16).unwrap();
        assert!(!outcome.rearm);
        assert_eq!(slot.load(Ordering::Acquire), SUCCESS);
        assert_eq!(queue.check(), Err(MEMORY_FAULT));
        drop(outcome);
        queue.retire().unwrap();
        drop(slot.into_inner());
        assert_eq!(crate::hsa_shut_down(), SUCCESS);
    }

    #[test]
    #[ignore = "requires a qualified GPU and KFD runtime; run in isolation"]
    fn terminal_event_excludes_a_counted_queue_even_after_its_last_release() {
        assert_eq!(crate::hsa_init(), SUCCESS);
        {
            let mut guard = lock().unwrap();
            let runtime = guard.as_mut().unwrap();
            runtime.queue_state.counted_queue_limit = 1;
            runtime.config.queue_fault_message_enabled = false;
        }
        // SAFETY: Each call supplies writable queue storage and no callback.
        let acquire = |output: &mut *mut HsaQueue| unsafe {
            hsa_amd_counted_queue_acquire(
                HsaAgent {
                    handle: GPU_AGENT_BASE,
                },
                QUEUE_TYPE_MULTI,
                AMD_QUEUE_PRIORITY_NORMAL,
                None,
                std::ptr::null_mut(),
                0,
                output,
            )
        };
        let mut public = std::ptr::null_mut();
        assert_eq!(acquire(&mut public), SUCCESS);
        let key =
            hardware_queue_key(&lock().unwrap().as_ref().unwrap().queue_state, public).unwrap();
        // Inject a firmware fault observation into the frontend of an idle
        // native queue. No failing GPU packet or native stop is required.
        let outcome = handle_queue_event(key, 16).unwrap();
        assert!(!outcome.rearm && outcome.callback.is_none());
        {
            let guard = lock().unwrap();
            let record = &guard.as_ref().unwrap().queue_state.queues[&key];
            assert!(record.vm_faulted && !record.shareable());
            assert!(!record.inactivated && !record.teardown_started);
        }
        let mut next = std::ptr::null_mut();
        assert_eq!(acquire(&mut next), OUT_OF_RESOURCES);
        // SAFETY: The logical handle is still live and no work was submitted.
        assert_eq!(unsafe { hsa_amd_counted_queue_release(public) }, SUCCESS);
        assert_eq!(acquire(&mut next), OUT_OF_RESOURCES);
        assert!(next.is_null());
        assert_eq!(crate::hsa_shut_down(), SUCCESS);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn default_queue_error_aborts_instead_of_dropping_notification() {
        use std::io::Write;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::process::ExitStatusExt;
        use std::process::Stdio;
        use std::time::Instant;

        const CHILD: &str = "ROCDDI_TEST_DEFAULT_QUEUE_ABORT";
        if std::env::var_os(CHILD).is_some() {
            let limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: These calls affect only this test subprocess. Suppress
            // host core files and core-pattern helpers for the expected abort.
            unsafe {
                assert_eq!(libc::setrlimit(libc::RLIMIT_CORE, &raw const limit), 0);
                assert_eq!(libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0), 0);
            }
            // SAFETY: The default handler does not dereference either pointer.
            let data = unsafe { CallbackArg::new(std::ptr::null_mut()) };
            PendingCallback::new(None, true, MEMORY_FAULT, 0, data)
                .unwrap()
                .invoke();
            return;
        }
        for blocked_stderr in [false, true] {
            let (_reader, stderr) = if blocked_stderr {
                let mut descriptors = [-1; 2];
                // SAFETY: The writable array has room for both new descriptors.
                assert_eq!(
                    unsafe {
                        libc::pipe2(descriptors.as_mut_ptr(), libc::O_CLOEXEC | libc::O_NONBLOCK)
                    },
                    0
                );
                // SAFETY: Each successful pipe descriptor is transferred once.
                let (reader, mut writer) = unsafe {
                    (
                        std::fs::File::from_raw_fd(descriptors[0]),
                        std::fs::File::from_raw_fd(descriptors[1]),
                    )
                };
                loop {
                    if let Err(error) = writer.write(&[0; 4096]) {
                        assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
                        break;
                    }
                }
                // SAFETY: This test owns the live descriptor. Restore blocking
                // writes before passing it to the child, retaining the unread
                // reader until the child exits so stderr cannot drain or EPIPE.
                let flags = unsafe { libc::fcntl(writer.as_raw_fd(), libc::F_GETFL) };
                assert!(flags >= 0);
                assert_eq!(
                    unsafe {
                        libc::fcntl(writer.as_raw_fd(), libc::F_SETFL, flags & !libc::O_NONBLOCK)
                    },
                    0
                );
                (Some(reader), Stdio::from(writer))
            } else {
                (None, Stdio::null())
            };
            let mut child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "queue::event::tests::default_queue_error_aborts_instead_of_dropping_notification",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .stdout(Stdio::null())
                .stderr(stderr)
                .spawn()
                .unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break Some(status);
                }
                if Instant::now() >= deadline {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            assert_eq!(
                status.and_then(|status| status.signal()),
                Some(libc::SIGABRT),
                "default handler failed to abort with blocked_stderr={blocked_stderr}"
            );
        }
    }

    fn error(kind: ErrorKind) -> rocddi::Error {
        rocddi::Error::Operation {
            kind,
            detail: "injected scratch reclaim failure",
        }
    }

    #[test]
    fn healthy_reclaim_retries_finish_without_error_notification() {
        let stop = AtomicBool::new(false);
        let alive = AtomicBool::new(true);
        let mut pending = false;
        let mut notifications = Vec::new();
        for (result, expected_pending, expected_released) in [
            (Err(error(ErrorKind::Unsupported)), false, false),
            (Err(error(ErrorKind::Busy)), true, false),
            (Ok(()), false, true),
        ] {
            assert!(reclaim_and_notify(
                || {
                    let released = scratch_reclaim_result(result, || true, &mut pending)?;
                    assert_eq!(released, expected_released);
                    Ok(())
                },
                |status| notifications.push(status),
                &stop,
                &alive,
            ));
            assert_eq!(pending, expected_pending);
        }
        assert!(notifications.is_empty());
    }

    #[test]
    fn terminal_reclaim_failure_ends_polling_with_or_without_a_callback() {
        for (kind, available, expected) in [
            (ErrorKind::ResourceExhausted, true, OUT_OF_RESOURCES),
            (ErrorKind::Busy, false, RESOURCE_BUSY),
            (ErrorKind::Unsupported, false, NOT_SUPPORTED),
        ] {
            for has_callback in [false, true] {
                let stop = AtomicBool::new(false);
                let alive = AtomicBool::new(true);
                let mut polls = 0;
                let mut notifications = Vec::new();
                let mut pending = false;
                while reclaim_and_notify(
                    || {
                        polls += 1;
                        scratch_reclaim_result(Err(error(kind)), || available, &mut pending)?;
                        Ok(())
                    },
                    |status| {
                        if has_callback {
                            notifications.push(status);
                        }
                    },
                    &stop,
                    &alive,
                ) {
                    assert!(polls < 2, "terminal failure must end the worker");
                }
                assert_eq!(polls, 1);
                assert_eq!(
                    notifications,
                    if has_callback { vec![expected] } else { vec![] }
                );
            }
        }
    }

    #[test]
    fn stopping_during_reclaim_suppresses_error_delivery_and_further_polls() {
        for stop_generation in [false, true] {
            let stop = AtomicBool::new(false);
            let alive = AtomicBool::new(true);
            let mut polls = 0;
            let mut notifications = Vec::new();
            for _ in 0..2 {
                assert!(!reclaim_and_notify(
                    || {
                        polls += 1;
                        if stop_generation {
                            stop.store(true, Ordering::Release);
                        } else {
                            alive.store(false, Ordering::Release);
                        }
                        Err(OUT_OF_RESOURCES)
                    },
                    |status| notifications.push(status),
                    &stop,
                    &alive,
                ));
            }
            assert_eq!(polls, 1);
            assert!(notifications.is_empty());
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod correlation_tests;
