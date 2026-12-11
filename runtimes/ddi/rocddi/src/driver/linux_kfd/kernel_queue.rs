// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! One bounded DRM command stream in the KFD-bound device VM.
//!
//! A private context and timeline completion object are acquired at creation.
//! The atomic slot admits one submission at a time without a userspace lock.
//! Native fences, rather than elapsed time or a terminal error, prove when the
//! caller may reuse an indirect buffer.

use super::memory::DeviceVm;
use super::{drm, errno, error, native_error};
use crate::device::gpu::kernel_queue::{
    KernelCommand, KernelQueueFormat, KernelQueueStatus, KernelQueueWait,
};
use crate::memory::storage::{Owned, Shared};
use crate::{Error, ErrorKind};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::time::Instant;

const IDLE: u64 = 0;
const SUBMITTING: u64 = u64::MAX;
// Positive terminal codes preserve a native errno.
const TERMINAL_CONTRACT: i32 = -1;
const TERMINAL_LOST: i32 = -2;

fn retire_slot(slot: &AtomicU64, retired: &AtomicU64, submission: u64) {
    retired.fetch_max(submission, Ordering::AcqRel);
    let _ = slot.compare_exchange(submission, IDLE, Ordering::AcqRel, Ordering::Acquire);
}

// An unverified DRM sequence cannot prove retirement of this submission. The
// preattached timeline point is the only independent completion evidence.
fn resolve_unverified_sequence(
    slot: &AtomicU64,
    retired: &AtomicU64,
    submission: u64,
    result: io::Result<bool>,
) -> Result<KernelQueueWait, Error> {
    match result {
        Ok(true) => {
            retire_slot(slot, retired, submission);
            Ok(KernelQueueWait::Retired)
        }
        Ok(false) => Ok(KernelQueueWait::TimedOut),
        Err(source) => Err(native_error("DRM command timeline wait", source)),
    }
}

fn validate_command(command: KernelCommand) -> Result<u32, Error> {
    let byte_length = u32::try_from(command.byte_length)
        .map_err(|_| error(ErrorKind::InvalidArgument, "native command is too long"))?;
    if command.device_address == 0
        || command.device_address % 4 != 0
        || command.byte_length == 0
        || command.byte_length % 4 != 0
        || command
            .device_address
            .checked_add(command.byte_length)
            .is_none()
    {
        return Err(error(
            ErrorKind::InvalidArgument,
            "invalid native command range",
        ));
    }
    Ok(byte_length)
}

/// One private DRM submission context, completion fence, and atomic slot.
pub(crate) struct KfdKernelQueue {
    /// Exact render VM that owns the command context and completion fence.
    vm: Shared<DeviceVm>,
    /// Private DRM submission context until destruction succeeds.
    context_id: Option<u32>,
    /// Timeline object proving command retirement.
    completion_syncobj: Option<u32>,
    /// Hardware IP and ring selected for this queue.
    engine: drm::CommandEngine,
    /// Atomic submission slot guarding concurrent producers.
    slot: AtomicU64,
    /// Highest native submission accepted by the driver.
    accepted: AtomicU64,
    /// Highest submission whose retirement has been proved.
    retired: AtomicU64,
    /// Copyout did not establish the expected native sequence. Only the
    /// attached timeline point can prove this submission retired.
    unverified_sequence: AtomicBool,
    /// Sticky terminal status, including the native errno where available.
    terminal: AtomicI32,
    /// Context release may have completed despite an error.
    context_free_ambiguous: bool,
    /// Timeline destruction may have completed despite an error.
    syncobj_destroy_ambiguous: bool,
}

impl KfdKernelQueue {
    pub(super) fn create(
        vm: Shared<DeviceVm>,
        format: KernelQueueFormat,
    ) -> Result<Owned<Self>, Error> {
        vm.check()?;
        let slot = Owned::<Self>::try_new_uninit()?;
        let (ip_type, ring) = match format {
            KernelQueueFormat::Pm4 => (drm::HW_IP_COMPUTE, 0),
            KernelQueueFormat::Sdma => (drm::HW_IP_DMA, 0),
            KernelQueueFormat::SdmaOnEngine(ring) => {
                if ring >= u32::BITS
                    || drm::sdma_available_rings(vm.render()?)
                        .map_err(|source| native_error("DRM SDMA ring query", source))?
                        & (1_u32 << ring)
                        == 0
                {
                    return Err(error(
                        ErrorKind::InvalidArgument,
                        "requested SDMA ring is unavailable",
                    ));
                }
                (drm::HW_IP_DMA, ring)
            }
        };
        let engine = drm::CommandEngine { ip_type, ring };
        // Publish the owner before the first native acquisition. Rollback and
        // Drop then share exactly the same resumable cleanup state.
        let mut queue = slot.write(Self {
            vm,
            context_id: None,
            completion_syncobj: None,
            engine,
            slot: AtomicU64::new(IDLE),
            accepted: AtomicU64::new(0),
            retired: AtomicU64::new(0),
            unverified_sequence: AtomicBool::new(false),
            terminal: AtomicI32::new(0),
            context_free_ambiguous: false,
            syncobj_destroy_ambiguous: false,
        });
        let render_vm = queue.vm.clone();
        let render = render_vm.render()?;
        queue.completion_syncobj = Some(match drm::create_syncobj(render) {
            Ok(handle) => handle,
            Err(source) => {
                if source.raw_os_error() == Some(errno::EFAULT) {
                    // The handle may exist without a trustworthy returned ID.
                    std::mem::forget(queue.vm.clone());
                }
                return Err(native_error("DRM completion object creation", source));
            }
        });
        let context_id = match drm::create_context(render) {
            Ok(context_id) => context_id,
            Err(source) => {
                if source.raw_os_error() == Some(errno::EFAULT) {
                    std::mem::forget(queue.vm.clone());
                }
                let failure = native_error("DRM command context creation", source);
                return match queue.destroy() {
                    Ok(()) => Err(failure),
                    Err(rollback) => Err(rollback),
                };
            }
        };
        queue.context_id = Some(context_id);
        // WAIT_CS creates the per-IP context entity. Sequence zero cannot be a
        // submitted job; observing it now avoids that lazy setup on submit.
        if !matches!(
            drm::wait_submission(render, context_id, engine, 0, Some(0)),
            Ok(true)
        ) {
            let failure = error(
                ErrorKind::Unsupported,
                "DRM command context cannot initialize the requested GPU IP",
            );
            return match queue.destroy() {
                Ok(()) => Err(failure),
                Err(rollback) => Err(rollback),
            };
        }
        Ok(queue)
    }

    fn observe_terminal(&self, code: i32) {
        let code = if self.vm.has_latched_loss() {
            TERMINAL_LOST
        } else {
            code
        };
        let _ = self
            .terminal
            .compare_exchange(0, code, Ordering::AcqRel, Ordering::Acquire);
    }

    fn check_process(&self) -> Result<(), Error> {
        self.vm
            .kfd()
            .check_process()
            .map_err(|source| native_error("DRM command context process check", source))
    }

    fn retire(&self, submission: u64) {
        retire_slot(&self.slot, &self.retired, submission);
    }

    pub(super) fn submit(&self, command: KernelCommand) -> Result<u64, Error> {
        self.check_process()?;
        let byte_length = validate_command(command)?;
        if let Some(failure) = self.status().terminal_error() {
            return Err(failure);
        }
        if self
            .slot
            .compare_exchange(IDLE, SUBMITTING, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            // Reclaim a completed native slot once before rejecting work. A
            // concurrent submitter may still own the publication claim.
            let status = self.refresh_status()?;
            if let Some(failure) = status.terminal_error() {
                return Err(failure);
            }
            if self
                .slot
                .compare_exchange(IDLE, SUBMITTING, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                return Err(error(
                    ErrorKind::Busy,
                    "kernel queue submission slot is occupied",
                ));
            }
        }
        if let Some(failure) = self.status().terminal_error() {
            self.slot.store(IDLE, Ordering::Release);
            return Err(failure);
        }
        let Some(submission) = self
            .accepted
            .load(Ordering::Acquire)
            .checked_add(1)
            .filter(|submission| *submission != SUBMITTING)
        else {
            self.slot.store(IDLE, Ordering::Release);
            return Err(error(
                ErrorKind::ResourceExhausted,
                "kernel queue submission identity exhausted",
            ));
        };
        let Some(context_id) = self.context_id else {
            self.slot.store(IDLE, Ordering::Release);
            return Err(error(
                ErrorKind::Internal,
                "kernel queue context was released",
            ));
        };
        let Some(syncobj) = self.completion_syncobj else {
            self.slot.store(IDLE, Ordering::Release);
            return Err(error(
                ErrorKind::Internal,
                "kernel queue fence was released",
            ));
        };
        let render = match self.vm.render() {
            Ok(render) => render,
            Err(failure) => {
                self.slot.store(IDLE, Ordering::Release);
                return Err(failure);
            }
        };
        // Every caller-visible accepted identity also names a preattached
        // timeline point. A copyout EFAULT may follow native acceptance, so it
        // must be published as an accepted failed submission, not a rejection.
        match drm::submit_indirect_buffer(
            render,
            context_id,
            self.engine,
            command.device_address,
            byte_length,
            syncobj,
            submission,
        ) {
            Ok(native_sequence) => {
                if native_sequence != submission {
                    self.unverified_sequence.store(true, Ordering::Release);
                    self.observe_terminal(TERMINAL_CONTRACT);
                }
                self.slot.store(submission, Ordering::Release);
                self.accepted.store(submission, Ordering::Release);
                Ok(submission)
            }
            Err(source) if source.raw_os_error() == Some(errno::EFAULT) => {
                self.observe_terminal(errno::EFAULT);
                self.unverified_sequence.store(true, Ordering::Release);
                self.slot.store(submission, Ordering::Release);
                self.accepted.store(submission, Ordering::Release);
                Ok(submission)
            }
            Err(source) => {
                if source.raw_os_error() == Some(errno::ENODEV) {
                    self.observe_terminal(errno::ENODEV);
                }
                self.slot.store(IDLE, Ordering::Release);
                Err(native_error("DRM command submission", source))
            }
        }
    }

    pub(super) fn status(&self) -> KernelQueueStatus {
        // Retirement is published after any execution failure. Acquiring the
        // frontier first ensures a completed failure can never appear active.
        let retired_submission = self.retired.load(Ordering::Acquire);
        let code = self.terminal.load(Ordering::Acquire);
        let terminal = match code {
            0 => self.vm.has_latched_loss().then_some(ErrorKind::DeviceLost),
            TERMINAL_LOST | errno::ENODEV => Some(ErrorKind::DeviceLost),
            TERMINAL_CONTRACT | errno::EFAULT => Some(ErrorKind::DriverContract),
            _ => Some(ErrorKind::Driver),
        };
        KernelQueueStatus {
            retired_submission,
            terminal,
            native_status: (code > 0).then_some(crate::NativeStatus {
                domain: crate::NativeStatusDomain::Errno,
                code: code.unsigned_abs(),
            }),
        }
    }

    pub(super) fn refresh_status(&self) -> Result<KernelQueueStatus, Error> {
        self.check_process()?;
        let accepted = self.accepted.load(Ordering::Acquire);
        if accepted > self.retired.load(Ordering::Acquire) {
            self.observe_submission(accepted, Some(0))?;
        }
        Ok(self.status())
    }

    pub(super) fn wait(
        &self,
        submission: u64,
        timeout_nanoseconds: u64,
        _poll_duration_nanoseconds: u64,
    ) -> Result<KernelQueueWait, Error> {
        let start = Instant::now();
        self.check_process()?;
        let accepted = self.accepted.load(Ordering::Acquire);
        if submission == 0 || submission > accepted {
            return Err(error(
                ErrorKind::InvalidArgument,
                "unknown kernel submission",
            ));
        }
        let remaining = if self.status().terminal.is_some() {
            // A copy fault may have left no native submission to wait on.
            // Attempt retirement once without blocking on a failed queue.
            Some(0)
        } else if timeout_nanoseconds == u64::MAX {
            None
        } else {
            Some(
                timeout_nanoseconds
                    .saturating_sub(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)),
            )
        };
        let result = self.observe_submission(submission, remaining)?;
        self.status().terminal_error().map_or(Ok(result), Err)
    }

    fn observe_submission(
        &self,
        submission: u64,
        remaining: Option<u64>,
    ) -> Result<KernelQueueWait, Error> {
        if submission <= self.retired.load(Ordering::Acquire) {
            return Ok(KernelQueueWait::Retired);
        }
        let context_id = self
            .context_id
            .ok_or_else(|| error(ErrorKind::Internal, "kernel queue context was released"))?;
        if self.unverified_sequence.load(Ordering::Acquire) {
            let syncobj = self
                .completion_syncobj
                .ok_or_else(|| error(ErrorKind::Internal, "kernel queue fence was released"))?;
            return resolve_unverified_sequence(
                &self.slot,
                &self.retired,
                submission,
                drm::wait_timeline_point(self.vm.render()?, syncobj, submission, Some(0)),
            );
        }
        let result = drm::wait_submission(
            self.vm.render()?,
            context_id,
            self.engine,
            submission,
            remaining,
        );
        match result {
            Ok(true) => {
                self.retire(submission);
                Ok(KernelQueueWait::Retired)
            }
            Ok(false) => Ok(KernelQueueWait::TimedOut),
            Err(source) => {
                // An interrupted observation leaves the result unknown and
                // retryable. Fence errors can be returned even after a point
                // signals. Latch the failure before publishing independent
                // retirement evidence or making the slot reusable.
                if let Some(
                    code @ (errno::EIO | errno::EINVAL | errno::ENODEV | errno::ECANCELED),
                ) = source.raw_os_error()
                {
                    self.observe_terminal(code);
                    if let Some(syncobj) = self.completion_syncobj {
                        if matches!(
                            drm::wait_timeline_point(
                                self.vm.render()?,
                                syncobj,
                                submission,
                                Some(0)
                            ),
                            Ok(true)
                        ) {
                            self.retire(submission);
                        }
                    }
                }
                Err(native_error("DRM command completion wait", source))
            }
        }
    }

    pub(super) fn destroy(&mut self) -> Result<(), Error> {
        self.check_process()?;
        if self.slot.load(Ordering::Acquire) == SUBMITTING {
            return Err(error(ErrorKind::Busy, "kernel submission is in progress"));
        }
        let accepted = self.accepted.load(Ordering::Acquire);
        if accepted > self.retired.load(Ordering::Acquire) {
            let _ = self.wait(accepted, 0, 0);
        }
        if accepted > self.retired.load(Ordering::Acquire) {
            return Err(error(ErrorKind::Busy, "kernel submission has not retired"));
        }
        if self.context_free_ambiguous || self.syncobj_destroy_ambiguous {
            return Err(error(
                ErrorKind::DriverContract,
                "DRM handle destruction outcome is uncertain",
            ));
        }
        let render = self.vm.render()?;
        if let Some(context_id) = self.context_id {
            if let Err(source) = drm::destroy_context(render, context_id) {
                self.context_free_ambiguous = source.raw_os_error() == Some(errno::EFAULT);
                if self.context_free_ambiguous {
                    self.observe_terminal(errno::EFAULT);
                }
                return Err(native_error("DRM command context release", source));
            }
            self.context_id = None;
        }
        if let Some(syncobj) = self.completion_syncobj {
            if let Err(source) = drm::destroy_syncobj(render, syncobj) {
                self.syncobj_destroy_ambiguous = source.raw_os_error() == Some(errno::EFAULT);
                if self.syncobj_destroy_ambiguous {
                    self.observe_terminal(errno::EFAULT);
                }
                return Err(native_error("DRM completion object release", source));
            }
            self.completion_syncobj = None;
        }
        Ok(())
    }
}

impl Drop for KfdKernelQueue {
    fn drop(&mut self) {
        if self.destroy().is_err() {
            // A failed cleanup retains the exact render VM until process
            // teardown, even if a caller drops the owner after a failed call.
            std::mem::forget(self.vm.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{connection, memory, sysfs, uapi};
    use super::*;
    use std::fs::File;
    use std::sync::Arc;

    #[allow(clippy::unwrap_used)]
    fn scripted_vm() -> Shared<DeviceVm> {
        let kfd = Shared::new(connection::Kfd::with_hook(
            File::open("/dev/null").unwrap(),
            Arc::new(|call| {
                if let connection::Call::Wait(args, _) = call {
                    args.result = uapi::WAIT_TIMEOUT;
                }
                Ok(())
            }),
        ))
        .unwrap();
        let node = sysfs::KfdNode {
            debug: sysfs::KfdDebugProperties::default(),
            host_atomics: false,
            node: 1,
            gpu_id: 42,
            render_minor: Some(128),
            unique_id: Some(123),
            identity: [0; 16],
            queues: sysfs::KfdQueueProperties {
                gfx_target: 120_001,
                target_profile: crate::topology::GpuTargetProfile::Gfx1201,
                xcc_count: 1,
                ..sysfs::KfdQueueProperties::default()
            },
            local_memory_bytes: 1 << 30,
            public_memory_bytes: 0,
        };
        memory::queue_fixture(kfd, File::open("/dev/null").unwrap(), node)
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn setup_retains_the_render_vm_only_for_unconfirmed_native_ownership() {
        use drm::TestCall::*;

        for (calls, retained) in [
            (vec![FailCreateSyncobj(errno::ENOMEM)], false),
            (vec![FailCreateSyncobj(errno::EFAULT)], true),
            (
                vec![
                    CreateSyncobj(7),
                    FailCreateContext(errno::ENOMEM),
                    DestroySyncobj,
                ],
                false,
            ),
            (
                vec![
                    CreateSyncobj(7),
                    FailCreateContext(errno::EFAULT),
                    DestroySyncobj,
                ],
                true,
            ),
            (
                vec![
                    CreateSyncobj(7),
                    CreateContext(5),
                    WaitSubmission(Ok(false)),
                    DestroyContext,
                    DestroySyncobj,
                ],
                false,
            ),
        ] {
            let vm = scripted_vm();
            let before = Shared::strong_count(&vm);
            drm::with_script(calls, || {
                assert!(KfdKernelQueue::create(vm.clone(), KernelQueueFormat::Pm4).is_err());
            });
            assert_eq!(Shared::strong_count(&vm), before + usize::from(retained));
        }
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn rejected_commands_leave_the_slot_reusable_until_device_loss() {
        use drm::TestCall::*;

        drm::with_script(
            [
                CreateSyncobj(7),
                CreateContext(5),
                WaitSubmission(Ok(true)),
                Submit(Err(errno::ENOMEM)),
                Submit(Ok(1)),
                WaitSubmission(Ok(true)),
                Submit(Err(errno::ENODEV)),
                DestroyContext,
                DestroySyncobj,
            ],
            || {
                let mut queue =
                    KfdKernelQueue::create(scripted_vm(), KernelQueueFormat::Pm4).unwrap();
                for (device_address, byte_length) in [
                    (0, 4),
                    (1, 4),
                    (4, 0),
                    (4, 3),
                    (u64::MAX - 3, 4),
                    (4, 1_u64 << 32),
                ] {
                    assert_eq!(
                        queue
                            .submit(KernelCommand {
                                device_address,
                                byte_length
                            })
                            .unwrap_err()
                            .kind(),
                        ErrorKind::InvalidArgument
                    );
                }
                let command = KernelCommand {
                    device_address: 0x1000,
                    byte_length: 4,
                };
                assert_eq!(
                    queue
                        .submit(command)
                        .unwrap_err()
                        .native_status()
                        .unwrap()
                        .errno_code(),
                    Some(errno::ENOMEM)
                );
                assert_eq!(queue.status().terminal, None);
                assert_eq!(queue.submit(command).unwrap(), 1);
                for unknown in [0, 2] {
                    assert_eq!(
                        queue.wait(unknown, 0, 0).unwrap_err().kind(),
                        ErrorKind::InvalidArgument
                    );
                }
                assert_eq!(
                    queue.wait(1, u64::MAX, 0).unwrap(),
                    KernelQueueWait::Retired
                );
                assert_eq!(
                    queue
                        .submit(command)
                        .unwrap_err()
                        .native_status()
                        .unwrap()
                        .errno_code(),
                    Some(errno::ENODEV)
                );
                let status = queue.status();
                assert_eq!(status.terminal, Some(ErrorKind::DeviceLost));
                assert_eq!(status.retired_submission, 1);
                assert_eq!(
                    queue.submit(command).unwrap_err().kind(),
                    ErrorKind::DeviceLost
                );
                queue.destroy().unwrap();
            },
        );
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn targeted_sdma_submission_uses_the_selected_drm_ring() {
        let vm = scripted_vm();
        drm::with_script(
            [
                drm::TestCall::QuerySdmaRings(Ok(0b11)),
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmissionOnRing(1, Ok(true)),
                drm::TestCall::SubmitOnRing(1, Ok(1)),
                drm::TestCall::WaitSubmissionOnRing(1, Ok(true)),
                drm::TestCall::DestroyContext,
                drm::TestCall::DestroySyncobj,
            ],
            || {
                let mut queue =
                    KfdKernelQueue::create(vm.clone(), KernelQueueFormat::SdmaOnEngine(1)).unwrap();
                let submission = queue
                    .submit(KernelCommand {
                        device_address: 0x1000,
                        byte_length: 4,
                    })
                    .unwrap();
                assert_eq!(
                    queue.wait(submission, 0, 0).unwrap(),
                    KernelQueueWait::Retired
                );
                queue.destroy().unwrap();
            },
        );
        drm::with_script([drm::TestCall::QuerySdmaRings(Ok(0b01))], || {
            let error = KfdKernelQueue::create(vm.clone(), KernelQueueFormat::SdmaOnEngine(1))
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::InvalidArgument);
        });
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn refresh_checks_native_retirement_without_changing_cached_query() {
        let vm = scripted_vm();
        drm::with_script(
            [
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::Submit(Ok(1)),
                drm::TestCall::WaitSubmission(Ok(false)),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::DestroyContext,
                drm::TestCall::DestroySyncobj,
            ],
            || {
                let mut queue = KfdKernelQueue::create(vm.clone(), KernelQueueFormat::Pm4).unwrap();
                let submission = queue
                    .submit(KernelCommand {
                        device_address: 0x1000,
                        byte_length: 4,
                    })
                    .unwrap();
                assert_eq!(queue.status().retired_submission, 0);
                assert_eq!(queue.refresh_status().unwrap().retired_submission, 0);
                assert_eq!(queue.status().retired_submission, 0);
                assert_eq!(
                    queue.refresh_status().unwrap().retired_submission,
                    submission
                );
                assert_eq!(queue.status().retired_submission, submission);
                // No pending work means another refresh has no native wait.
                assert_eq!(
                    queue.refresh_status().unwrap().retired_submission,
                    submission
                );
                queue.destroy().unwrap();
            },
        );
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn refresh_error_preserves_checked_frontier_and_terminal_state() {
        let vm = scripted_vm();
        drm::with_script(
            [
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::Submit(Ok(1)),
                drm::TestCall::WaitSubmission(Err(errno::EIO)),
                drm::TestCall::WaitTimeline(Err(errno::ETIMEDOUT)),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::DestroyContext,
                drm::TestCall::DestroySyncobj,
            ],
            || {
                let mut queue = KfdKernelQueue::create(vm.clone(), KernelQueueFormat::Pm4).unwrap();
                let submission = queue
                    .submit(KernelCommand {
                        device_address: 0x1000,
                        byte_length: 4,
                    })
                    .unwrap();
                assert_eq!(
                    queue
                        .refresh_status()
                        .unwrap_err()
                        .native_status()
                        .and_then(crate::NativeStatus::errno_code),
                    Some(errno::EIO)
                );
                assert_eq!(queue.status().retired_submission, 0);
                assert_eq!(queue.status().terminal, Some(ErrorKind::Driver));
                // A later checked completion can retire storage even when the
                // terminal failure remains sticky.
                let status = queue.refresh_status().unwrap();
                assert_eq!(status.retired_submission, submission);
                assert_eq!(status.terminal, Some(ErrorKind::Driver));
                queue.destroy().unwrap();
            },
        );
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn signaled_timeline_does_not_hide_canceled_command_or_wait_error() {
        drm::with_script(
            [
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::Submit(Ok(1)),
                drm::TestCall::WaitSubmission(Err(errno::EINTR)),
                drm::TestCall::WaitSubmission(Err(errno::ECANCELED)),
                drm::TestCall::WaitTimeline(Ok(true)),
                drm::TestCall::DestroyContext,
                drm::TestCall::DestroySyncobj,
            ],
            || {
                let mut queue =
                    KfdKernelQueue::create(scripted_vm(), KernelQueueFormat::Pm4).unwrap();
                let command = KernelCommand {
                    device_address: 0x1000,
                    byte_length: 4,
                };
                let submission = queue.submit(command).unwrap();
                let error = queue.refresh_status().unwrap_err();
                assert_eq!(
                    error.native_status().unwrap().errno_code(),
                    Some(errno::EINTR)
                );
                assert_eq!(queue.status().terminal, None);
                assert_eq!(queue.status().retired_submission, 0);
                let error = queue.refresh_status().unwrap_err();
                let status = queue.status();
                assert_eq!(status.retired_submission, submission);
                assert_eq!(status.terminal, Some(ErrorKind::Driver));
                for failure in [
                    error,
                    status.terminal_error().unwrap(),
                    queue.wait(submission, 0, 0).unwrap_err(),
                    queue.submit(command).unwrap_err(),
                ] {
                    assert_eq!(
                        failure.native_status().unwrap().errno_code(),
                        Some(errno::ECANCELED)
                    );
                }
                queue.destroy().unwrap();
            },
        );
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn failed_submission_copyout_requires_independent_timeline_retirement() {
        drm::with_script(
            [
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::Submit(Err(errno::EFAULT)),
                drm::TestCall::WaitTimeline(Err(errno::EINVAL)),
                drm::TestCall::WaitTimeline(Err(errno::ETIMEDOUT)),
                drm::TestCall::WaitTimeline(Ok(true)),
                drm::TestCall::DestroyContext,
                drm::TestCall::DestroySyncobj,
            ],
            || {
                let mut queue =
                    KfdKernelQueue::create(scripted_vm(), KernelQueueFormat::Pm4).unwrap();
                let submission = queue
                    .submit(KernelCommand {
                        device_address: 0x1000,
                        byte_length: 4,
                    })
                    .unwrap();
                assert_eq!(submission, 1);
                assert_eq!(queue.status().terminal, Some(ErrorKind::DriverContract));
                assert!(queue.refresh_status().is_err());
                assert_eq!(queue.status().retired_submission, 0);
                assert_eq!(queue.destroy().unwrap_err().kind(), ErrorKind::Busy);
                let error = queue.wait(submission, 0, 0).unwrap_err();
                assert_eq!(
                    error.native_status().unwrap().errno_code(),
                    Some(errno::EFAULT)
                );
                assert_eq!(queue.status().retired_submission, submission);
                queue.destroy().unwrap();
            },
        );
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn occupied_submission_slot_checks_progress_before_busy() {
        let vm = scripted_vm();
        drm::with_script(
            [
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::Submit(Ok(1)),
                drm::TestCall::WaitSubmission(Ok(false)),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::Submit(Ok(2)),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::DestroyContext,
                drm::TestCall::DestroySyncobj,
            ],
            || {
                let mut queue = KfdKernelQueue::create(vm.clone(), KernelQueueFormat::Pm4).unwrap();
                let command = KernelCommand {
                    device_address: 0x1000,
                    byte_length: 4,
                };
                assert_eq!(queue.submit(command).unwrap(), 1);
                assert_eq!(queue.submit(command).unwrap_err().kind(), ErrorKind::Busy);
                assert_eq!(queue.status().retired_submission, 0);
                assert_eq!(queue.submit(command).unwrap(), 2);
                assert_eq!(queue.status().retired_submission, 1);
                assert_eq!(queue.wait(2, 0, 0).unwrap(), KernelQueueWait::Retired);
                queue.destroy().unwrap();
            },
        );
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn mismatched_native_sequence_cannot_release_command_storage_early() {
        let vm = scripted_vm();
        drm::with_script(
            [
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::Submit(Ok(42)),
                drm::TestCall::WaitTimeline(Err(errno::ETIMEDOUT)),
                drm::TestCall::WaitTimeline(Err(errno::ETIMEDOUT)),
                drm::TestCall::WaitTimeline(Ok(true)),
                drm::TestCall::DestroyContext,
                drm::TestCall::DestroySyncobj,
            ],
            || {
                let mut queue = KfdKernelQueue::create(vm.clone(), KernelQueueFormat::Pm4).unwrap();
                let submission = queue
                    .submit(KernelCommand {
                        device_address: 0x1000,
                        byte_length: 4,
                    })
                    .unwrap();
                assert_eq!(submission, 1);
                assert_eq!(queue.status().terminal, Some(ErrorKind::DriverContract));
                assert_eq!(
                    queue.wait(submission, 0, 0).unwrap_err().kind(),
                    ErrorKind::DriverContract
                );
                assert_eq!(queue.status().retired_submission, 0);
                assert_eq!(
                    queue.destroy().err().map(|e| e.kind()),
                    Some(ErrorKind::Busy)
                );
                assert_eq!(queue.status().retired_submission, 0);
                assert_eq!(
                    queue.wait(submission, 0, 0).err().map(|e| e.kind()),
                    Some(ErrorKind::DriverContract)
                );
                assert_eq!(queue.status().retired_submission, submission);
                queue.destroy().unwrap();
            },
        );
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn ambiguous_context_free_never_replays_a_recycled_id() {
        let vm = scripted_vm();
        drm::with_script(
            [
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::FailDestroyContext(14),
                drm::TestCall::CreateSyncobj(8),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmission(Ok(true)),
                drm::TestCall::DestroyContext,
                drm::TestCall::DestroySyncobj,
            ],
            || {
                let mut old = KfdKernelQueue::create(vm.clone(), KernelQueueFormat::Pm4).unwrap();
                assert!(old.destroy().is_err());
                let mut next = KfdKernelQueue::create(vm.clone(), KernelQueueFormat::Pm4).unwrap();
                assert_eq!(
                    old.submit(KernelCommand {
                        device_address: 0x1000,
                        byte_length: 4,
                    })
                    .unwrap_err()
                    .kind(),
                    ErrorKind::DriverContract
                );
                assert_eq!(old.destroy().unwrap_err().kind(), ErrorKind::DriverContract);
                next.destroy().unwrap();
            },
        );
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn failed_setup_uses_owned_rollback_and_reports_cleanup_failure() {
        let vm = scripted_vm();
        drm::with_script(
            [
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::FailCreateContext(22),
                drm::TestCall::FailDestroySyncobj(14),
            ],
            || {
                let error = KfdKernelQueue::create(vm.clone(), KernelQueueFormat::Pm4)
                    .err()
                    .unwrap();
                assert_eq!(
                    error
                        .native_status()
                        .and_then(crate::NativeStatus::errno_code),
                    Some(errno::EFAULT)
                );
            },
        );
        drm::with_script(
            [
                drm::TestCall::CreateSyncobj(7),
                drm::TestCall::CreateContext(5),
                drm::TestCall::WaitSubmission(Err(errno::EINVAL)),
                drm::TestCall::FailDestroyContext(errno::EBUSY),
                drm::TestCall::DestroyContext,
                drm::TestCall::DestroySyncobj,
            ],
            || {
                let error = KfdKernelQueue::create(vm.clone(), KernelQueueFormat::Pm4)
                    .err()
                    .unwrap();
                assert_eq!(
                    error
                        .native_status()
                        .and_then(crate::NativeStatus::errno_code),
                    Some(errno::EBUSY)
                );
                // Drop retries the ordinary EBUSY rollback through the owner.
            },
        );
    }

    #[test]
    fn mismatched_sequence_retains_command_until_timeline_completion() {
        let slot = AtomicU64::new(1);
        let retired = AtomicU64::new(0);
        assert!(matches!(
            resolve_unverified_sequence(&slot, &retired, 1, Ok(false)),
            Ok(KernelQueueWait::TimedOut)
        ));
        assert_eq!(slot.load(Ordering::Acquire), 1);
        assert_eq!(retired.load(Ordering::Acquire), 0);

        let failed_wait = resolve_unverified_sequence(
            &slot,
            &retired,
            1,
            Err(io::Error::from(io::ErrorKind::Other)),
        );
        assert!(failed_wait.is_err());
        assert_eq!(slot.load(Ordering::Acquire), 1);
        assert_eq!(retired.load(Ordering::Acquire), 0);

        let completed = resolve_unverified_sequence(&slot, &retired, 1, Ok(true));
        assert!(matches!(completed, Ok(KernelQueueWait::Retired)));
        assert_eq!(slot.load(Ordering::Acquire), IDLE);
        assert_eq!(retired.load(Ordering::Acquire), 1);
    }

    #[test]
    fn stale_waiter_cannot_release_a_new_submission_slot() {
        let slot = AtomicU64::new(1);
        let retired = AtomicU64::new(0);
        retire_slot(&slot, &retired, 1);
        assert_eq!(slot.load(Ordering::Acquire), IDLE);
        slot.store(2, Ordering::Release);
        retire_slot(&slot, &retired, 1);
        assert_eq!(slot.load(Ordering::Acquire), 2);
        assert_eq!(retired.load(Ordering::Acquire), 1);
        retire_slot(&slot, &retired, 2);
        assert_eq!(slot.load(Ordering::Acquire), IDLE);
        assert_eq!(retired.load(Ordering::Acquire), 2);
    }
}
