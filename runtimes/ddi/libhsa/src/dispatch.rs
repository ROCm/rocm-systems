// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Private synchronous AQL dispatches used by HSA image and memory operations.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, Ordering};

use rocddi::memory::device::{Allocation, DeviceAccess, MemoryKind};
use rocloader::{LoadedImage, Symbol, SymbolKind};

use crate::admission::InFlightToken;
use crate::ffi::*;
use crate::lifecycle::lock;
use crate::queue::DispatchQueue;
use crate::queue::index::{QueueIndex, with_queue_index};
use crate::session::SessionHealth;
use crate::signal;
use crate::status::map_error;
use rocddi::memory::storage::{Owned, RetainOnDrop};

/// Result after synchronous completion or checked private queue retirement.
pub(crate) struct DispatchResult {
    /// Operation error, or retirement error when native cleanup failed.
    pub(crate) status: Status,
    /// External operands must remain live when retirement was inconclusive.
    pub(crate) operands_may_be_live: bool,
}

/// Addresses reachable by the private queue, retained together on uncertainty.
struct Assets {
    /// Allocations and symbols for the complete executable image.
    _image: LoadedImage,
    /// Host-visible kernel argument storage.
    arguments: Allocation,
    /// Stable storage passed to the native queue error callback.
    error: Owned<AtomicU32>,
}

/// Queue resources that may stay idle between synchronous operations.
/// The session registries own the queue and signal. Keep the callback slot
/// and GPU backing alive until checked retirement of that queue.
pub(crate) struct DispatchState {
    /// Exclusive queue owner until the dispatch attempts retirement.
    queue: Option<DispatchQueue>,
    /// Completion signal owned until native queue retirement.
    completion: HsaSignal,
    /// Native dependencies use fail-closed ownership during unwinding.
    assets: RetainOnDrop<Assets>,
    /// Relocated symbols for each accepted kernel.
    symbols: Vec<Symbol>,
}

impl DispatchState {
    /// Releases the retained GPU and callback backing.
    ///
    /// # Safety
    /// The session must have retired every queue and joined its callbacks.
    pub(crate) unsafe fn release_after_queue_shutdown(self) {
        drop(self.assets.into_inner());
    }
}

/// Owns one private queue and launches one packet at a time with 64-lane groups.
pub(crate) struct Dispatch<D> {
    /// Taken on checked retirement or transfer to an idle session slot.
    state: Option<DispatchState>,
    /// Per-operation operands retained separately from reusable queue resources.
    dependencies: RetainOnDrop<Option<D>>,
    /// Set only for the private copy image and cleared on launch failure.
    copy_agent: Option<HsaAgent>,
    /// Cancellation requested by runtime shutdown.
    stop: Arc<AtomicBool>,
    /// Prevents generation teardown after uncertain cleanup.
    health: Arc<SessionHealth>,
    /// Always released, even if assets are retained, so shutdown can progress.
    _inflight: InFlightToken,
}

/// Retains code if publication fails or unwinds with uncertain native users.
struct PendingCode {
    /// The image is transferred only after complete publication.
    image: Option<LoadedImage>,
    /// Uncertain code publication blocks this HSA generation's teardown.
    health: Arc<SessionHealth>,
}

impl PendingCode {
    /// Publishes executable bytes and caches through the loader's single owner.
    fn publish(mut self, stop: &AtomicBool) -> Result<LoadedImage, Status> {
        let image = self.image.as_ref().ok_or(ERROR)?;
        if let Some(publication) = image.publication() {
            publication
                .publish(stop)
                .map_err(crate::loader::map_loader_error)?;
        }
        self.image.take().ok_or(ERROR)
    }
}

impl Drop for PendingCode {
    fn drop(&mut self) {
        if let Some(image) = self.image.take() {
            let can_release = image.can_release();
            release_after_publication(image, can_release, &self.health);
        }
    }
}

/// Applies the publication owner's release proof to its retained backing.
/// Keeping this disposition explicit also covers unwinding during publication.
fn release_after_publication<T>(owner: T, can_release: bool, health: &SessionHealth) {
    let owner = RetainOnDrop::new(owner);
    if can_release {
        drop(owner.into_inner());
    } else {
        health.quarantine();
    }
}

impl<D> Dispatch<D> {
    /// Loads a private executable and retains its dependencies before submission.
    pub(crate) fn new(agent: HsaAgent, object: Arc<[u8]>, dependencies: D) -> Result<Self, Status> {
        Self::prepare(agent, object, dependencies, false)
    }

    /// Uses the session GPU's single private copy object. Concurrent misses
    /// create independent queues, each with its own admission and operands.
    pub(crate) fn new_copy(
        agent: HsaAgent,
        object: &'static [u8],
        dependencies: D,
    ) -> Result<Self, Status> {
        Self::prepare(agent, object, dependencies, true)
    }

    /// Checks out an idle copy queue before copying any executable bytes.
    #[allow(unsafe_code)]
    fn prepare(
        agent: HsaAgent,
        object: impl Into<Arc<[u8]>>,
        dependencies: D,
        reuse_copy: bool,
    ) -> Result<Self, Status> {
        let copy_agent = reuse_copy.then_some(agent);
        let (device, page, stop, health, inflight) = {
            let mut guard = lock()?;
            let runtime = crate::lifecycle::initialized_mut(&mut guard)?;
            let index = runtime.agents.gpu_index(agent).ok_or(INVALID_AGENT)?;
            let stop = runtime.control.operation_stop();
            if stop.load(Ordering::Acquire) {
                return Err(INVALID_RUNTIME_STATE);
            }
            let health = runtime.control.health.clone();
            let inflight = runtime.control.inflight.enter().ok_or(OUT_OF_RESOURCES)?;
            let gpu = &mut runtime.agents.gpus[index];
            if reuse_copy {
                if let Some(state) = gpu.copy_dispatch.take_if(|state| {
                    state
                        .queue
                        .as_ref()
                        .is_some_and(|queue| queue.checkout(&runtime.queue_state))
                }) {
                    return Ok(Self {
                        state: Some(state),
                        dependencies: RetainOnDrop::new(Some(dependencies)),
                        copy_agent,
                        stop,
                        health,
                        _inflight: inflight,
                    });
                }
            }
            (
                gpu.device.clone(),
                runtime.agents.host_page_size as u64,
                stop,
                health,
                inflight,
            )
        };
        let error = DispatchQueue::error_slot()?;
        let (image, mut symbols) =
            rocloader::load_image(&device, object.into(), MemoryKind::System, page, |_| None)
                .map_err(crate::loader::map_loader_error)?;
        symbols.retain(|symbol| symbol.kind == SymbolKind::Kernel);
        let argument_bytes = symbols
            .iter()
            .map(|symbol| symbol.kernarg_size)
            .max()
            .ok_or(ERROR)?;
        let private_bytes = symbols
            .iter()
            .map(|symbol| symbol.private_size)
            .max()
            .ok_or(ERROR)?;
        if u64::from(argument_bytes) > page
            || symbols
                .iter()
                .any(|symbol| u64::from(symbol.kernarg_alignment) > page)
        {
            return Err(NOT_SUPPORTED);
        }
        let arguments = device
            .allocate(MemoryKind::System, page, page, DeviceAccess::READ)
            .map_err(map_error)?;
        if arguments.info().host_address.is_none() {
            return Err(NOT_SUPPORTED);
        }
        // Publication owns both ordinary images and target entry stubs. Its
        // guard preserves the image through errors and unwinding while native
        // code-cache work might still reference either allocation.
        let image = PendingCode {
            image: Some(image),
            health: health.clone(),
        }
        .publish(&stop)?;
        let mut dispatch = Self {
            state: Some(DispatchState {
                queue: None,
                completion: HsaSignal { handle: 0 },
                assets: RetainOnDrop::new(Assets {
                    _image: image,
                    arguments,
                    error,
                }),
                symbols,
            }),
            dependencies: RetainOnDrop::new(Some(dependencies)),
            copy_agent,
            stop,
            health,
            _inflight: inflight,
        };
        // The current admitted operation and the dispatch in-flight token keep
        // the generation alive while its signal and queue owners are published.
        let state = dispatch.state.as_mut().ok_or(ERROR)?;
        state.completion = {
            let mut guard = lock()?;
            let runtime = crate::lifecycle::initialized_mut(&mut guard)?;
            runtime.create_signal(1, true)?
        };
        // SAFETY: The retained assets cover callback code/data through the last
        // native use, including ambiguous queue-creation rollback.
        match unsafe { DispatchQueue::create(agent, private_bytes, &state.assets.error) } {
            Ok(queue) => state.queue = Some(queue),
            Err(status) => {
                if dispatch.health.is_quarantined() {
                    dispatch.state = None;
                }
                return Err(status);
            }
        }
        Ok(dispatch)
    }

    /// Borrows the operand owners while preparing a packet's arguments.
    pub(crate) fn dependencies(&self) -> Option<&D> {
        self.dependencies.as_ref()
    }

    /// Executes a kernel using explicit arguments followed by zero hidden args.
    ///
    /// # Safety
    /// Every address encoded in args must remain device-accessible through
    /// finish, and its owner must be retained in D or on a live-operand result.
    /// The caller must follow the kernel's argument and 64-lane group contract.
    /// A failed launch requires retirement before any further launch.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn launch(&mut self, name: &str, args: &[u8], work_items: u32) -> Status {
        // Only a completed packet may return its queue to the session. Any
        // early error or unwind requires retirement before operands can drop.
        let copy_agent = self.copy_agent.take();
        let Some(state) = self.state.as_ref() else {
            return INVALID_RUNTIME_STATE;
        };
        let assets = &state.assets;
        let Some(symbol) = state
            .symbols
            .iter()
            .find(|symbol| symbol.name.strip_suffix(".kd").unwrap_or(&symbol.name) == name)
        else {
            return INVALID_ARGUMENT;
        };
        if work_items == 0 || args.len() > symbol.kernarg_size as usize {
            return INVALID_ARGUMENT;
        }
        let Some(grid) = work_items.checked_add(63).map(|count| count & !63) else {
            return INVALID_ARGUMENT;
        };
        if self.stop.load(Ordering::Acquire) {
            return INVALID_RUNTIME_STATE;
        }
        let error = assets.error.load(Ordering::Acquire);
        if error != SUCCESS {
            return error;
        }
        let Some(dispatch_queue) = state.queue.as_ref() else {
            return INVALID_RUNTIME_STATE;
        };
        // A cached queue can outlive a device reset without receiving a
        // private callback. Refresh native loss before publishing and after
        // incomplete waits, outside the HSA registry and signal borrows.
        let check_queue = || {
            assets.arguments.check().map_err(map_error)?;
            dispatch_queue.check()
        };
        if let Err(status) = check_queue() {
            return status;
        }
        let Some(host) = assets.arguments.info().host_address else {
            return ERROR;
        };
        let address = assets.arguments.info().device_address;
        // SAFETY: One synchronous dispatch at a time uses this owned mapping.
        // The full kernarg segment includes zero initialized hidden arguments.
        unsafe {
            std::ptr::write_bytes(host as *mut u8, 0, symbol.kernarg_size as usize);
            std::ptr::copy_nonoverlapping(args.as_ptr(), host as *mut u8, args.len());
            if signal::store(state.completion, 1, Ordering::Relaxed).is_none() {
                return INVALID_RUNTIME_STATE;
            }
            let queue = dispatch_queue.handle();
            let Some(index) = with_queue_index(queue.as_ptr(), QueueIndex::Write, |index| {
                index.fetch_add(1, Ordering::Relaxed)
            }) else {
                return INVALID_RUNTIME_STATE;
            };
            let size = u64::from(queue.as_ref().size);
            // Completion makes the arguments reusable. Check the consumer
            // index as well before overwriting a slot on a long-lived queue.
            loop {
                let Some(read) = with_queue_index(queue.as_ptr(), QueueIndex::Read, |read| {
                    read.load(Ordering::Acquire)
                }) else {
                    return INVALID_RUNTIME_STATE;
                };
                if index.wrapping_sub(read) < size {
                    break;
                }
                let error = assets.error.load(Ordering::Acquire);
                if error != SUCCESS {
                    return error;
                }
                if self.stop.load(Ordering::Acquire) {
                    return INVALID_RUNTIME_STATE;
                }
                if let Err(status) = check_queue() {
                    return status;
                }
                std::thread::yield_now();
            }
            let queue = queue.as_ref();
            let packet = queue
                .base_address
                .cast::<HsaKernelDispatchPacket>()
                .add((index % size) as usize);
            packet.write(HsaKernelDispatchPacket {
                header: 1,
                setup: 1,
                workgroup_size_x: 64,
                workgroup_size_y: 1,
                workgroup_size_z: 1,
                reserved0: 0,
                grid_size_x: grid,
                grid_size_y: 1,
                grid_size_z: 1,
                private_segment_size: symbol.private_size,
                group_segment_size: symbol.group_size,
                kernel_object: symbol.address,
                kernarg_address: address as *mut c_void,
                reserved2: 0,
                completion_signal: state.completion,
            });
            // System fences order both the external operands and private args.
            (&*packet.cast::<AtomicU16>()).store(2 | (2 << 9) | (2 << 11), Ordering::Release);
            if signal::store(
                queue.doorbell_signal,
                i64::from_ne_bytes(index.to_ne_bytes()),
                Ordering::Release,
            )
            .is_none()
            {
                return INVALID_RUNTIME_STATE;
            }
        }
        loop {
            let error = assets.error.load(Ordering::Acquire);
            if error != SUCCESS {
                return error;
            }
            if self.stop.load(Ordering::Acquire) {
                return INVALID_RUNTIME_STATE;
            }
            // SAFETY: This dispatch exclusively owns the private interrupt
            // signal until retirement. Require an actual acquire load of zero
            // before reusing the queue. A missing slot cannot prove completion.
            let value = unsafe {
                signal::with_signal(state.completion, |slot| {
                    signal::wait::signal_wait_open(
                        slot,
                        None,
                        &self.stop,
                        signal::wait::SignalWaitConfig {
                            condition: SIGNAL_CONDITION_EQ,
                            compare_value: 0,
                            timeout_hint: 1_000_000,
                            wait_state_hint: WAIT_STATE_BLOCKED,
                            yielding_poll: false,
                            order: Ordering::Acquire,
                        },
                    )
                })
            };
            match value {
                Some(0) => {
                    self.copy_agent = copy_agent;
                    return SUCCESS;
                }
                Some(_) => {
                    if let Err(status) = check_queue() {
                        return status;
                    }
                }
                None => return INVALID_RUNTIME_STATE,
            }
        }
    }

    /// Stops the native queue before releasing any address it could still read.
    fn retire(&mut self, status: Status) -> DispatchResult {
        let Some(state) = self.state.take() else {
            return DispatchResult {
                status: ERROR,
                operands_may_be_live: true,
            };
        };
        let retired = state.queue.is_none_or(|queue| queue.retire().is_ok());
        if !retired {
            self.health.quarantine();
            return DispatchResult {
                status: ERROR,
                operands_may_be_live: true,
            };
        }
        let signal_status = if state.completion.handle == 0 {
            SUCCESS
        } else {
            match signal::destroy(state.completion) {
                Ok(()) => SUCCESS,
                Err(status) => status,
            }
        };
        drop(state.assets.into_inner());
        drop(self.dependencies.take());
        DispatchResult {
            status: if status == SUCCESS {
                signal_status
            } else {
                status
            },
            operands_may_be_live: false,
        }
    }

    /// Transfers completed resources without keeping admission open. A second
    /// concurrent producer may already have filled this GPU's idle slot.
    fn park_copy(&mut self) -> Option<()> {
        let agent = self.copy_agent?;
        let mut guard = lock().ok()?;
        let runtime = guard.as_mut()?;
        let index = runtime.agents.gpu_index(agent)?;
        let slot = &mut runtime.agents.gpus[index].copy_dispatch;
        if slot.is_some() {
            return None;
        }
        self.state
            .as_ref()?
            .queue
            .as_ref()?
            .cache(&runtime.queue_state)?;
        *slot = self.state.take();
        Some(())
    }

    /// Reports completion after returning an idle copy queue or retiring it.
    pub(crate) fn finish(mut self, status: Status) -> DispatchResult {
        if status == SUCCESS && self.park_copy().is_some() {
            // A completed queue no longer accesses this operation's backing.
            // In particular, idle queues never retain host staging allocations.
            drop(self.dependencies.take());
            return DispatchResult {
                status: SUCCESS,
                operands_may_be_live: false,
            };
        }
        // Failed launches and surplus queues retire outside the registry lock.
        self.retire(status)
    }
}

impl<D> Drop for Dispatch<D> {
    fn drop(&mut self) {
        if self.state.is_some() {
            let _ = self.retire(ERROR);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(unsafe_code)]
    fn private_queue_error_slot_survives_dispatch_moves() -> Result<(), Status> {
        let slot = DispatchQueue::error_slot()?;
        let callback = std::ptr::from_ref(&*slot);
        let retained = RetainOnDrop::new(slot);
        // SAFETY: The moved owner keeps the published atomic alive.
        unsafe { &*callback }.store(ERROR, Ordering::Release);
        assert_eq!(retained.into_inner().load(Ordering::Acquire), ERROR);
        Ok(())
    }

    /// Observable native backing used to inject a publication release proof.
    struct Backing(Arc<AtomicBool>);

    impl Drop for Backing {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    #[test]
    fn failed_publication_retains_backing_until_native_retirement_is_proved() {
        for can_release in [false, true] {
            let released = Arc::new(AtomicBool::new(false));
            let health = SessionHealth::new();
            release_after_publication(Backing(released.clone()), can_release, &health);
            assert_eq!(released.load(Ordering::Acquire), can_release);
            assert_eq!(health.is_quarantined(), !can_release);
        }
    }
}
