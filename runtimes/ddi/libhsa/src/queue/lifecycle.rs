// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Queue lifecycle operations shared by C adapters and internal HSA dispatch.

use std::ptr::NonNull;
use std::sync::atomic::AtomicU32;

use super::*;

/// Producer policy of an ordinary HSA AQL queue.
#[derive(Clone, Copy)]
pub(crate) enum AqlQueueKind {
    /// Several host producers reserve packet slots atomically.
    Multi,
    /// One producer publishes packets.
    Single,
    /// Acquisitions share the agent's cooperative queue.
    Cooperative,
}

impl AqlQueueKind {
    /// Validates the public producer-policy value at the C boundary.
    pub(crate) fn from_abi(value: u32) -> Option<Self> {
        match value {
            QUEUE_TYPE_MULTI => Some(Self::Multi),
            QUEUE_TYPE_SINGLE => Some(Self::Single),
            QUEUE_TYPE_COOPERATIVE => Some(Self::Cooperative),
            _ => None,
        }
    }

    /// Supplies the queue header and native creation path's producer policy.
    fn abi(self) -> u32 {
        match self {
            Self::Multi => QUEUE_TYPE_MULTI,
            Self::Single => QUEUE_TYPE_SINGLE,
            Self::Cooperative => QUEUE_TYPE_COOPERATIVE,
        }
    }
}

/// Input to ordinary AQL creation without foreign output pointers.
#[derive(Clone, Copy)]
pub(crate) struct AqlQueueRequest {
    /// GPU whose registry owns the resulting queue.
    pub(crate) agent: HsaAgent,
    /// Requested power-of-two packet capacity.
    pub(crate) size: u32,
    /// Validated producer policy.
    pub(crate) kind: AqlQueueKind,
    /// Optional asynchronous error callback.
    pub(crate) callback: QueueErrorCallback,
    /// Caller-owned callback storage retained through native retirement.
    pub(crate) data: CallbackArg,
    /// Initial private segment requirement used to plan scratch.
    pub(crate) private_segment_size: u32,
}

/// Creates and publishes an ordinary queue in the admitted HSA generation.
///
/// # Safety
/// Callback code and data must remain live until conclusive queue retirement
/// and completion of the last callback, including after an uncertain failure.
pub(crate) unsafe fn create(request: AqlQueueRequest) -> Result<NonNull<HsaQueue>, Status> {
    if request.size == 0 || !request.size.is_power_of_two() {
        return Err(INVALID_ARGUMENT);
    }
    let mut queue = std::ptr::null_mut();
    let mut created_log = None;
    // SAFETY: The local output is writable and the caller retains callback
    // storage. The creation transaction retains all native queue dependencies.
    let status = unsafe {
        create_hardware_queue(
            None,
            false,
            request.agent,
            request.size,
            request.kind.abi(),
            QueuePriority::Normal,
            request.callback,
            request.data,
            request.private_segment_size,
            QueueRingMemory::System,
            QueueRingMemory::System,
            None,
            &raw mut queue,
            &mut created_log,
        )
    };
    let log = created_log.and_then(|(id, public)| {
        lock().ok().and_then(|guard| {
            guard.as_ref().and_then(|runtime| {
                runtime.prepare_log(
                    AMD_LOG_FLAG_INFO,
                    format_args!(
                        "created AQL queue id={id} agent=0x{:x} address=0x{public:x} packets={}",
                        request.agent.handle,
                        request.size.max(64)
                    ),
                )
            })
        })
    });
    if let Some(log) = log {
        log.write();
    }
    if status != SUCCESS {
        return Err(status);
    }
    NonNull::new(queue).ok_or(ERROR)
}

/// Single-producer queue owned exclusively by a synchronous internal dispatch.
pub(crate) struct DispatchQueue(NonNull<HsaQueue>);

// SAFETY: The session registry retains the stable queue address. Moving its
// exclusive producer to another thread transfers the only submission handle.
// Queue operations and retirement have no creating-thread affinity.
unsafe impl Send for DispatchQueue {}

impl DispatchQueue {
    /// Retains a callback address across moves of the dispatch and its assets.
    pub(crate) fn error_slot() -> Result<Owned<AtomicU32>, Status> {
        Ok(reserve_host_control()?.write(AtomicU32::new(SUCCESS)))
    }

    /// Creates a queue without interception or an application error handler.
    ///
    /// # Safety
    /// The dispatch must retain the error slot at its address through checked
    /// retirement, including uncertain queue-creation or teardown failures.
    pub(crate) unsafe fn create(
        agent: HsaAgent,
        private_segment_size: u32,
        error: &AtomicU32,
    ) -> Result<Self, Status> {
        /// Records faults without waiting for the dispatch or invoking user code.
        unsafe extern "C" fn record_error(status: Status, _: *mut HsaQueue, data: *mut c_void) {
            // SAFETY: The dispatch retains this atomic until the worker stops.
            unsafe { &*data.cast::<AtomicU32>() }.store(status, Ordering::Release);
        }

        // SAFETY: The dispatch retains the error slot through the last callback.
        unsafe {
            create(AqlQueueRequest {
                agent,
                size: 256,
                kind: AqlQueueKind::Single,
                callback: Some(record_error),
                data: CallbackArg::new(std::ptr::from_ref(error).cast_mut().cast()),
                private_segment_size,
            })
        }
        .map(Self)
    }

    /// Keep servicing late faults and scratch while the session owns the queue.
    pub(crate) fn cache(&self, state: &QueueState) -> Option<()> {
        let queue = state.queues.get(&(self.0.as_ptr() as usize))?;
        queue.event_signal().cached.store(true, Ordering::Release);
        Some(())
    }

    /// Resume fast polling before publication. Leave pending notifications to
    /// the worker. A terminal queue must come out of the cache for retirement.
    pub(crate) fn checkout(&self, state: &QueueState) -> bool {
        let Some(queue) = state.queues.get(&(self.0.as_ptr() as usize)) else {
            return false;
        };
        let signal = queue.event_signal();
        if (signal.load_error() != 0 || signal.load_inactive() != 0) && queue.shareable() {
            return false;
        }
        signal.cached.store(false, Ordering::Release);
        if let Some(worker) = &queue.event_worker {
            worker.thread().unpark();
        }
        true
    }

    /// Borrows the handle for packet submission.
    pub(crate) fn handle(&self) -> NonNull<HsaQueue> {
        self.0
    }

    /// A system VM fault handler can take over notification from the private
    /// callback. Observe the queue's terminal status independently of delivery.
    pub(crate) fn check(&self) -> Result<(), Status> {
        let guard = lock()?;
        let runtime = guard.as_ref().ok_or(NOT_INITIALIZED)?;
        let queue = runtime
            .queue_state
            .queues
            .get(&(self.0.as_ptr() as usize))
            .ok_or(INVALID_QUEUE)?;
        if let Some(status) = queue.terminal_error {
            return Err(status);
        }
        if queue.inactivated || queue.teardown_started || !queue.event_alive.load(Ordering::Acquire)
        {
            return Err(INVALID_RUNTIME_STATE);
        }
        queue.native.execution_status().map_err(map_error)
    }

    /// Retires the private queue even inside an unrelated HSA callback.
    /// Its error handler only records faults. Its worker still joins before release.
    pub(crate) fn retire(self) -> Result<(), Status> {
        destroy_unintercepted(self.0.as_ptr() as usize)
    }
}

/// Retires a public queue outside callbacks that its workers may need to join.
pub(crate) fn destroy(queue: NonNull<HsaQueue>) -> Result<(), Status> {
    if CallbackScope::active() {
        return Err(INVALID_RUNTIME_STATE);
    }
    let key = queue.as_ptr() as usize;
    let intercept = {
        let guard = lock()?;
        let runtime = guard.as_ref().ok_or(NOT_INITIALIZED)?;
        runtime
            .queue_state
            .intercept_queues
            .get(&key)
            .cloned()
            .map(|owner| runtime.control.inflight.enter().map(|token| (owner, token)))
    };
    if let Some(intercept) = intercept {
        let (intercept, _in_flight) = intercept.ok_or(INVALID_RUNTIME_STATE)?;
        return match crate::queue_intercept::destroy(&intercept) {
            SUCCESS => Ok(()),
            status => Err(status),
        };
    }
    destroy_unintercepted(key)
}

/// Removes the queue from lookup until native retirement completes. On
/// failure, restores the owner for retry or retains it and quarantines the
/// generation if the original registry can no longer accept the owner.
fn destroy_unintercepted(key: usize) -> Result<(), Status> {
    #[allow(
        clippy::large_enum_variant,
        reason = "queue teardown transfers owners on the stack without allocating"
    )]
    enum RemovedQueue {
        Aql(Queue),
        Sdma(SdmaQueue),
    }

    let (mut record, cooperative_agent, in_flight) = {
        let mut guard = lock()?;
        let runtime = initialized_mut(&mut guard)?;
        let cooperative_agent = if let Some(record) = runtime.queue_state.queues.get_mut(&key) {
            if record.public_handle != key || record.counted_pool_key.is_some() {
                return Err(INVALID_QUEUE);
            }
            if record.cooperative_refs > 1 {
                record.cooperative_refs -= 1;
                return Ok(());
            }
            (record.cooperative_refs == 1).then_some(record.agent.handle)
        } else {
            None
        };
        let in_flight = guard.retain_session()?;
        let runtime = initialized_mut(&mut guard)?;
        if let Some(agent) = cooperative_agent {
            runtime
                .queue_state
                .cooperative_teardown
                .try_reserve(1)
                .map_err(|_| OUT_OF_RESOURCES)?;
            runtime.queue_state.cooperative_teardown.insert(agent);
        }
        let record = if let Some(record) = runtime.queue_state.queues.remove(&key) {
            RemovedQueue::Aql(record)
        } else if let Some(record) = runtime.queue_state.sdma_queues.remove(&key) {
            RemovedQueue::Sdma(record)
        } else {
            let soft = runtime
                .queue_state
                .soft_queues
                .remove(&key)
                .ok_or(INVALID_QUEUE)?;
            runtime
                .signal_state
                .release_async_signal(soft.doorbell_signal);
            return Ok(());
        };
        (record, cooperative_agent, in_flight)
    };
    let result = match &mut record {
        RemovedQueue::Aql(queue) => destroy_runtime_queue(queue),
        RemovedQueue::Sdma(queue) => destroy_runtime_sdma_queue(queue),
    };
    match result {
        Ok(()) => {
            let engine = match record {
                RemovedQueue::Aql(_) => "AQL",
                RemovedQueue::Sdma(_) => "SDMA",
            };
            let log = lock().ok().and_then(|mut guard| {
                in_flight.is_current(&guard).then_some(())?;
                guard.as_mut().and_then(|runtime| {
                    if let Some(agent) = cooperative_agent {
                        runtime.queue_state.cooperative_teardown.remove(&agent);
                    }
                    runtime.prepare_log(
                        AMD_LOG_FLAG_INFO,
                        format_args!("destroyed {engine} queue address=0x{key:x}"),
                    )
                })
            });
            if let Some(log) = log {
                log.write();
            }
            Ok(())
        }
        Err(error) => {
            let status = map_error(error);
            let Ok(mut guard) = lock() else {
                in_flight.quarantine();
                std::mem::forget(record);
                return Err(status);
            };
            if !in_flight.is_current(&guard) {
                in_flight.quarantine();
                std::mem::forget(record);
                return Err(status);
            }
            let Some(runtime) = guard.as_mut() else {
                in_flight.quarantine();
                std::mem::forget(record);
                return Err(status);
            };
            // Native teardown may partially release an ID. Never overwrite a
            // queue created under the same key while native work was unlocked.
            if runtime.queue_state.queues.contains_key(&key)
                || runtime.queue_state.sdma_queues.contains_key(&key)
            {
                in_flight.quarantine();
                std::mem::forget(record);
                return Err(INVALID_RUNTIME_STATE);
            }
            if let Some(agent) = cooperative_agent {
                runtime.queue_state.cooperative_teardown.remove(&agent);
            }
            match record {
                RemovedQueue::Aql(record) => {
                    runtime.queue_state.queues.insert(key, record);
                }
                RemovedQueue::Sdma(record) => {
                    runtime.queue_state.sdma_queues.insert(key, record);
                }
            }
            Err(status)
        }
    }
}
