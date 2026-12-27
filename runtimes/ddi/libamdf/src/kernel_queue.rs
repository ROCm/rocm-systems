// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! AMDF kernel queue ownership and validation over the neutral rocddi queue.
//!
//! Public handles, family selection, command access checks, and ABI status
//! translation stay here. rocddi owns only bounded native submission state.

use crate::generated::amdf::*;
use crate::memory;
use crate::session::{self, Device};
use crate::support::*;
use rocddi::device::gpu::queue::{
    KernelQueue as NativeQueue, KernelQueueFormat, KernelQueueStatus as NativeStatus,
    KernelQueueWait,
};
use rocddi::memory::storage::Owned;
use rocddi::memory::storage::RetainOnDrop;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

/// Public kernel queue with its native submission and retirement state.
struct KernelQueue {
    /// Driver-mediated queue that owns accepted native submissions.
    native: NativeQueue,
    /// Borrowed public device kept live by the queue registration count.
    device: *mut Device,
    /// Immutable creation facts returned through the AMDF ABI.
    info: amdf_kernel_queue_info_t,
    /// Highest submission ID published to callers.
    accepted: AtomicU64,
    /// Final checked snapshot after exclusive inactivation of a drained queue.
    inactive: Option<amdf_kernel_queue_status_t>,
    /// Prevents new work once public destruction begins.
    destroying: AtomicBool,
}

impl KernelQueue {
    fn require_current_process(&self) -> Result<(), u64> {
        // SAFETY: A live kernel queue borrows its registered device.
        unsafe { &*self.device }.require_current_process()
    }

    fn require_usable(&self) -> Result<(), u64> {
        if self.destroying.load(Ordering::Acquire) {
            Err(PRECONDITION)
        } else {
            Ok(())
        }
    }

    fn observe_error(&self, error: &rocddi::Error) -> u64 {
        if error.kind() == rocddi::ErrorKind::DeviceLost {
            // SAFETY: A registered kernel queue borrows this live device.
            unsafe { (*self.device).observe_loss(self.info.reset_epoch) };
        }
        native(error)
    }

    fn public_status(&self, sample: NativeStatus) -> amdf_kernel_queue_status_t {
        // SAFETY: The registered queue borrows this device. Its reset epoch
        // and the native snapshot are cached atomics.
        let reset = unsafe { (*self.device).current_reset_epoch() } != self.info.reset_epoch;
        let terminal_status = sample
            .terminal_error()
            .as_ref()
            .map_or(if reset { LOST } else { 0 }, native);
        amdf_kernel_queue_status_t {
            retired_submission: sample.retired_submission,
            state: match sample.terminal {
                Some(rocddi::ErrorKind::DeviceLost) => AMDF_QUEUE_STATE_DEVICE_LOST,
                Some(_) => AMDF_QUEUE_STATE_FAILED,
                None if reset => AMDF_QUEUE_STATE_DEVICE_LOST,
                None => AMDF_QUEUE_STATE_ACTIVE,
            },
            terminal_status,
            ..Default::default()
        }
    }

    fn require_active(&self) -> Result<(), u64> {
        self.require_current_process()?;
        self.require_usable()?;
        if let Some(status) = self.inactive {
            return Err(status.terminal_status);
        }
        Ok(())
    }
}

pub(crate) unsafe extern "C" fn create(
    pointer: *mut amdf_device_t,
    create_info: *const amdf_gpu_kernel_queue_create_info_t,
    out: *mut *mut amdf_kernel_queue_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        output_pointer(out)?;
        let create_info = input(
            create_info,
            AMDF_STRUCTURE_TYPE_GPU_KERNEL_QUEUE_CREATE_INFO,
        )?;
        let device = object(pointer.cast::<Device>())?;
        device.require_current_process()?;
        let epoch = device.current_reset_epoch();
        let family = session::family(device.native.endpoint(), create_info.queue_family_ordinal)?;
        if family.publication_modes & AMDF_QUEUE_PUBLICATION_MODE_KERNEL == 0 {
            return Err(UNSUPPORTED);
        }
        let format = match family.command_type {
            AMDF_QUEUE_COMMAND_TYPE_GPU_PM4 => KernelQueueFormat::Pm4,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA => KernelQueueFormat::Sdma,
            _ => return Err(UNSUPPORTED),
        };
        let instance = session::device_instance(device);
        let slot = instance.owner_slot::<KernelQueue>()?;
        register(&device.queues)?;
        let gpu = match device.native.gpu() {
            Ok(gpu) => gpu,
            Err(error) => {
                unregister(&device.queues);
                return Err(device.native_error_status(&error));
            }
        };
        let native_queue = match gpu.create_kernel_queue(format) {
            Ok(queue) => queue,
            Err(error) => {
                unregister(&device.queues);
                return Err(device.native_error_status(&error));
            }
        };
        let info = amdf_kernel_queue_info_t {
            device_id: device.id,
            reset_epoch: epoch,
            queue_family_ordinal: create_info.queue_family_ordinal,
            command_type: family.command_type,
            // The DRM backend retains one indirect buffer until checked
            // retirement, regardless of the caller's upper bound.
            maximum_pending_submission_count: 1,
            maximum_command_count: 1,
            notification_types: 0,
            ..Default::default()
        };
        let owner = slot.write(KernelQueue {
            native: native_queue,
            device: pointer.cast(),
            info,
            accepted: AtomicU64::new(0),
            inactive: None,
            destroying: AtomicBool::new(false),
        });
        out.write(owner.into_raw().cast());
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn info(
    pointer: *mut amdf_kernel_queue_t,
    out: *mut amdf_kernel_queue_info_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        let out = output_with_next(out, AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_INFO)?;
        let observation = extension::<amdf_kernel_queue_progress_observation_t>(
            out.next(),
            AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_PROGRESS_OBSERVATION,
        )?;
        let queue = object(pointer.cast::<KernelQueue>())?;
        queue.require_usable()?;
        out.publish(queue.info);
        if let Some(observation) = observation {
            // DRM has no CPU-mapped native progress word. Cached retirement
            // advances only on checked calls and cannot serve as a wake hint.
            observation.publish(amdf_kernel_queue_progress_observation_t::default());
        }
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn status(
    pointer: *mut amdf_kernel_queue_t,
    out: *mut amdf_kernel_queue_status_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        let out = output(out, AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_STATUS)?;
        let queue = object(pointer.cast::<KernelQueue>())?;
        queue.require_usable()?;
        // This read-only snapshot must not issue even a process-ID query.
        out.publish(
            queue
                .inactive
                .unwrap_or_else(|| queue.public_status(queue.native.status())),
        );
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn refresh_status(
    pointer: *mut amdf_kernel_queue_t,
    out: *mut amdf_kernel_queue_status_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        let out = output(out, AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_STATUS)?;
        let queue = object(pointer.cast::<KernelQueue>())?;
        queue.require_current_process()?;
        queue.require_usable()?;
        if let Some(status) = queue.inactive {
            out.publish(status);
            return Ok(());
        }
        let sample = queue
            .native
            .refresh_status()
            .map_err(|error| queue.observe_error(&error))?;
        if sample.terminal == Some(rocddi::ErrorKind::DeviceLost) {
            (*queue.device).observe_loss(queue.info.reset_epoch);
        }
        out.publish(queue.public_status(sample));
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn request_notification(
    pointer: *mut amdf_kernel_queue_t,
    submission: u64,
    event: *const amdf_native_event_t,
) -> u64 {
    crate::support::boundary(|| unsafe {
        if submission == 0 {
            return Err(INVALID);
        }
        let event = object(event)?;
        if event.reserved != 0 {
            return Err(INVALID);
        }
        match event.r#type {
            AMDF_NATIVE_EVENT_TYPE_EVENTFD => {
                if event.payload.file_descriptor < 0
                    || event.payload.file_descriptor > i64::from(i32::MAX)
                {
                    return Err(INVALID);
                }
            }
            AMDF_NATIVE_EVENT_TYPE_WIN32_EVENT => {
                let handle = event.payload.native_handle as usize;
                if handle == 0 || handle == usize::MAX {
                    return Err(INVALID);
                }
            }
            _ => return Err(INVALID),
        }
        let queue = object(pointer.cast::<KernelQueue>())?;
        queue.require_active()?;
        if submission > queue.accepted.load(Ordering::Acquire) {
            return Err(RANGE);
        }
        Err(UNSUPPORTED)
    })
}

pub(crate) unsafe extern "C" fn wait(
    pointer: *mut amdf_kernel_queue_t,
    submission: u64,
    timeout_nanoseconds: u64,
    poll_duration_nanoseconds: u64,
) -> u64 {
    crate::support::boundary(|| unsafe {
        let start = Instant::now();
        let queue = object(pointer.cast::<KernelQueue>())?;
        queue.require_active()?;
        let remaining = if timeout_nanoseconds == AMDF_TIMEOUT_INFINITE {
            AMDF_TIMEOUT_INFINITE
        } else {
            timeout_nanoseconds
                .saturating_sub(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX))
        };
        match queue.native.wait(
            submission,
            remaining,
            poll_duration_nanoseconds.min(remaining),
        ) {
            Ok(KernelQueueWait::Retired) => {
                match queue.public_status(queue.native.status()).terminal_status {
                    0 => Ok(()),
                    status => Err(status),
                }
            }
            Ok(KernelQueueWait::TimedOut) => Err(DEADLINE),
            Err(error) => Err(queue.observe_error(&error)),
        }
    })
}

pub(crate) unsafe extern "C" fn submit(
    pointer: *mut amdf_kernel_queue_t,
    submit_info: *const amdf_gpu_kernel_queue_submission_info_t,
    out: *mut u64,
) -> u64 {
    crate::support::boundary(|| unsafe {
        output_pointer(out)?;
        let submit_info = input(
            submit_info,
            AMDF_STRUCTURE_TYPE_GPU_KERNEL_QUEUE_SUBMISSION_INFO,
        )?;
        if submit_info.reserved != 0 || submit_info.command_count != 1 {
            return Err(INVALID);
        }
        let descriptors = array(submit_info.commands, submit_info.command_count)?;
        let queue = object(pointer.cast::<KernelQueue>())?;
        queue.require_active()?;
        if (*queue.device).current_reset_epoch() != queue.info.reset_epoch {
            return Err(LOST);
        }
        let descriptor = &descriptors[0];
        if descriptor.reserved != 0 {
            return Err(INVALID);
        }
        let command = memory::kernel_command(
            descriptor.memory,
            descriptor.access_ordinal,
            queue.device,
            queue.info.reset_epoch,
            descriptor.byte_offset,
            descriptor.byte_length,
        )?;
        if queue.info.command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA
            && command.device_address % 32 != 0
        {
            return Err(INVALID);
        }
        // SAFETY: kernel_command validates current attachment and execute
        // permission. The AMDF submit contract requires the caller to keep
        // command storage and indirect dependencies live and unchanged until
        // the accepted submission retires, including an uncertain outcome.
        let submission = queue
            .native
            .submit(command)
            .map_err(|error| queue.observe_error(&error))?;
        // Native submissions can complete their slot in a different order
        // from the callers publishing their IDs here.
        queue.accepted.fetch_max(submission, Ordering::AcqRel);
        out.write(submission);
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn inactivate(pointer: *mut amdf_kernel_queue_t) -> u64 {
    boundary(|| unsafe {
        object(pointer.cast::<KernelQueue>())?.require_current_process()?;
        let queue = exclusive(pointer.cast::<KernelQueue>())?;
        if queue.inactive.is_some() {
            return Ok(());
        }
        let sample = queue.public_status(queue.native.status());
        // Only submit can start execution on this private context. Every
        // accepted point is checked retired, and admission stays closed.
        // Native resources are released once by kernel_queue_destroy.
        queue.inactive = Some(inactive_status(
            sample,
            queue.accepted.load(Ordering::Acquire),
        )?);
        Ok(())
    })
}

fn inactive_status(
    mut sample: amdf_kernel_queue_status_t,
    accepted: u64,
) -> Result<amdf_kernel_queue_status_t, u64> {
    if accepted > sample.retired_submission {
        // DRM context removal cannot cancel accepted commands and prove
        // cessation. Reject before mutation so callers can still drain.
        return Err(UNSUPPORTED);
    }
    if sample.terminal_status == 0 {
        sample.state = AMDF_QUEUE_STATE_FAILED;
        sample.terminal_status = PRECONDITION;
    }
    Ok(sample)
}

pub(crate) unsafe extern "C" fn destroy(pointer: *mut amdf_kernel_queue_t) -> u64 {
    crate::support::boundary(|| unsafe {
        object(pointer.cast::<KernelQueue>())?.require_current_process()?;
        let queue = exclusive(pointer.cast::<KernelQueue>())?;
        if !queue.destroying.load(Ordering::Acquire) {
            let accepted = queue.accepted.load(Ordering::Acquire);
            if accepted > queue.native.status().retired_submission {
                let _ = queue.native.wait(accepted, 0, 0);
                if accepted > queue.native.status().retired_submission {
                    return Err(BUSY);
                }
            }
            queue.destroying.store(true, Ordering::Release);
        }
        let result = queue.native.destroy().map_err(|error| {
            if error.kind() == rocddi::ErrorKind::Busy && error.native_status().is_none() {
                // Native preflight rejected destruction before releasing the
                // queue. BUSY promises that this public handle can be retried.
                queue.destroying.store(false, Ordering::Release);
            }
            queue.observe_error(&error)
        });
        if result == Err(BUSY) && !queue.destroying.load(Ordering::Acquire) {
            return result;
        }
        unregister(&(*queue.device).queues);
        // A failed native cleanup consumes the public handle. Retain the
        // native owner and its dependencies without a second release.
        let owner = Owned::from_raw(pointer.cast::<KernelQueue>());
        if result.is_ok() {
            drop(owner);
        } else {
            let _retained = RetainOnDrop::new(owner.into_inner().native);
        }
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inactivation_requires_checked_retirement_even_after_loss() {
        let mut sample = amdf_kernel_queue_status_t {
            state: AMDF_QUEUE_STATE_DEVICE_LOST,
            terminal_status: LOST,
            retired_submission: 7,
            ..Default::default()
        };
        assert!(matches!(inactive_status(sample, 8), Err(UNSUPPORTED)));
        assert!(matches!(inactive_status(sample, 7), Ok(status)
            if status.terminal_status == LOST && status.retired_submission == 7));
        sample.state = AMDF_QUEUE_STATE_ACTIVE;
        sample.terminal_status = 0;
        assert!(matches!(inactive_status(sample, 7), Ok(status)
            if status.state == AMDF_QUEUE_STATE_FAILED && status.terminal_status == PRECONDITION));
    }
}
