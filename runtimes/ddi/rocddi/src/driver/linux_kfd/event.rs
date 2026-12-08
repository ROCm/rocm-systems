// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Owned KFD signal events used by interrupt-capable HSA signals.
//!
//! Creation validates every identifier and mailbox field returned by KFD before
//! publication. Destruction is explicitly retryable for ordinary failures. An
//! interrupted destroy has an unknowable native outcome, so the owner records
//! that uncertainty and refuses to replay the event ID.

use super::{connection, errno, error, native_error, uapi};
use crate::driver::kfd_notifications::SignalEventInfo;
use crate::memory::storage::{Owned, Shared};
use crate::session::SessionLease;
use crate::{Error, ErrorKind};
use std::mem::ManuallyDrop;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// One KFD event and the shared native endpoint required to destroy it.
pub(crate) struct KfdSignalEvent {
    /// Native connection that created this event.
    kfd: Shared<connection::Kfd>,
    /// Counts every native event until all identifiers are conclusively retired.
    lease: Option<SessionLease>,
    /// Event ID until native destruction succeeds.
    event_id: Option<u32>,
    /// Cached mailbox and trigger data for HSA signal construction.
    info: SignalEventInfo,
    /// An interrupted destroy may already have released the event ID.
    uncertain: bool,
    /// Waits are caller-serialized; fault events exist before publication.
    wait_state: Mutex<SignalWaitState>,
}

struct SignalWaitState {
    last_age: u64,
    memory_id: Option<u32>,
    hardware_id: Option<u32>,
    memory_uncertain: bool,
    hardware_uncertain: bool,
}

impl SignalWaitState {
    fn prepare_event(
        kfd: &connection::Kfd,
        event_type: u32,
        id: &mut Option<u32>,
        uncertain: &mut bool,
    ) -> Result<(), Error> {
        if *uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "KFD fault event state is uncertain",
            ));
        }
        if id.is_some() {
            return Ok(());
        }
        let mut args = uapi::CreateEvent::default();
        // A panic can occur after native acquisition but before its ID is
        // copied into this owner. Retain the session obligation in that case.
        *uncertain = true;
        let result = kfd.create_exception_event(event_type, &mut args);
        *uncertain = false;
        if let Err(source) = result {
            if source.raw_os_error() == Some(errno::EFAULT) {
                // Copyout may have returned only part of the new ID.
                *uncertain = true;
            } else if args.event_id != 0 {
                *id = Some(args.event_id);
                *uncertain = true;
                if kfd.destroy_event(args.event_id).is_ok() {
                    *id = None;
                    *uncertain = false;
                }
            }
            return Err(signal_event_error("KFD fault event creation", source));
        }
        if args.event_id == 0 {
            *uncertain = true;
            return Err(error(
                ErrorKind::DriverContract,
                "KFD returned an invalid fault event",
            ));
        }
        *id = Some(args.event_id);
        Ok(())
    }

    fn prepare(&mut self, kfd: &connection::Kfd) -> Result<(u32, u32), Error> {
        Self::prepare_event(
            kfd,
            uapi::MEMORY_EXCEPTION,
            &mut self.memory_id,
            &mut self.memory_uncertain,
        )?;
        Self::prepare_event(
            kfd,
            uapi::HW_EXCEPTION,
            &mut self.hardware_id,
            &mut self.hardware_uncertain,
        )?;
        Ok((
            self.memory_id
                .ok_or_else(|| error(ErrorKind::Internal, "KFD memory fault event is missing"))?,
            self.hardware_id
                .ok_or_else(|| error(ErrorKind::Internal, "KFD hardware fault event is missing"))?,
        ))
    }
}

impl KfdSignalEvent {
    pub(super) fn create(
        kfd: Shared<connection::Kfd>,
        lease: SessionLease,
        event_page_handle: Option<u64>,
        page_offered: &mut bool,
    ) -> Result<Owned<Self>, Error> {
        *page_offered = false;
        let storage = Owned::try_new_uninit()?;
        // A failed rollback or unwind must retain both native reachability
        // and the session's retirement obligation before any owner is public.
        let pending = ManuallyDrop::new((kfd, lease));
        let mut args = uapi::CreateEvent::default();
        if let Err(source) =
            pending
                .0
                .create_signal_event(event_page_handle, &mut args, page_offered)
        {
            if source.raw_os_error() != Some(errno::EFAULT)
                && (args.event_id == 0 || pending.0.destroy_event(args.event_id).is_ok())
            {
                drop(ManuallyDrop::into_inner(pending));
            }
            return Err(signal_event_error("KFD signal event creation", source));
        }
        if args.event_id == 0
            || args.trigger_data != args.event_id
            || args.page_offset == 0
            || args.slot_index >= uapi::SIGNAL_EVENT_LIMIT
        {
            if args.event_id != 0 && pending.0.destroy_event(args.event_id).is_ok() {
                drop(ManuallyDrop::into_inner(pending));
            }
            return Err(error(
                ErrorKind::DriverContract,
                "KFD returned an invalid signal event",
            ));
        }
        let (kfd, lease) = ManuallyDrop::into_inner(pending);
        let event = storage.write(Self {
            kfd,
            lease: Some(lease),
            event_id: Some(args.event_id),
            info: SignalEventInfo {
                kfd_event_id: args.event_id,
                event_page_slot_index: args.slot_index,
            },
            uncertain: false,
            wait_state: Mutex::new(SignalWaitState {
                last_age: 1,
                memory_id: None,
                hardware_id: None,
                memory_uncertain: false,
                hardware_uncertain: false,
            }),
        });
        // Register fault events before publishing the signal owner. A fault
        // between publication and the first wait must wake that wait too.
        // Dropping a partially prepared owner releases every known event ID.
        event
            .wait_state
            .lock()
            .map_err(|_| error(ErrorKind::Internal, "KFD signal wait state lock poisoned"))?
            .prepare(&event.kfd)?;
        Ok(event)
    }

    pub(crate) fn info(&self) -> SignalEventInfo {
        self.info
    }

    fn live_id(&self) -> Result<u32, Error> {
        // A fork may have copied a wait mutex owned by a vanished thread.
        self.kfd
            .check_process()
            .map_err(|source| signal_event_error("KFD signal event process check", source))?;
        if self.uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "KFD signal event ownership is uncertain",
            ));
        }
        self.event_id.ok_or_else(|| {
            error(
                ErrorKind::InvalidArgument,
                "KFD signal event has been destroyed",
            )
        })
    }

    pub(crate) fn signal(&self) -> Result<(), Error> {
        let event_id = self.live_id()?;
        self.kfd
            .set_event(event_id)
            .map_err(|source| signal_event_error("KFD signal event set", source))
    }

    pub(crate) fn wait(&self, timeout_ns: u64) -> Result<bool, Error> {
        let event_id = self.live_id()?;
        let mut state = self
            .wait_state
            .lock()
            .map_err(|_| error(ErrorKind::Internal, "KFD signal wait state lock poisoned"))?;
        if state.memory_uncertain || state.hardware_uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "KFD fault event ownership is uncertain",
            ));
        }
        let memory_id = state
            .memory_id
            .ok_or_else(|| error(ErrorKind::Internal, "KFD memory fault event is missing"))?;
        let hardware_id = state
            .hardware_id
            .ok_or_else(|| error(ErrorKind::Internal, "KFD hardware fault event is missing"))?;
        let infinite = timeout_ns == u64::MAX;
        let duration = Duration::from_nanos(timeout_ns);
        let start = Instant::now();
        loop {
            let remaining = if infinite {
                duration
            } else {
                duration.saturating_sub(start.elapsed())
            };
            let milliseconds = if infinite {
                u32::MAX
            } else {
                let millis =
                    remaining.as_millis() + u128::from(remaining.subsec_nanos() % 1_000_000 != 0);
                u32::try_from(millis.min(i32::MAX as u128)).unwrap_or(i32::MAX as u32)
            };
            match self.kfd.wait_signal_event(
                event_id,
                state.last_age,
                memory_id,
                hardware_id,
                milliseconds,
            ) {
                Ok(Some((_, true))) => {
                    return Err(error(
                        ErrorKind::DeviceLost,
                        "KFD reported a device fault while waiting",
                    ));
                }
                Ok(Some((new_age, false))) => {
                    state.last_age = new_age;
                    return Ok(true);
                }
                Ok(None) if !infinite && start.elapsed() >= duration => return Ok(false),
                Ok(None) => {}
                Err(source) if source.raw_os_error() == Some(errno::EINTR) => return Ok(true),
                Err(source)
                    if matches!(source.raw_os_error(), Some(errno::EIO | errno::ENODEV)) =>
                {
                    return Err(error(
                        ErrorKind::DeviceLost,
                        "KFD context failed while waiting for a signal",
                    ));
                }
                Err(source) => return Err(signal_event_error("KFD signal event wait", source)),
            }
        }
    }

    pub(crate) fn destroy(&mut self) -> Result<(), Error> {
        let state = self
            .wait_state
            .get_mut()
            .map_err(|_| error(ErrorKind::Internal, "KFD signal wait state lock poisoned"))?;
        Self::destroy_id(&self.kfd, &mut state.memory_id, &mut state.memory_uncertain)?;
        Self::destroy_id(
            &self.kfd,
            &mut state.hardware_id,
            &mut state.hardware_uncertain,
        )?;
        Self::destroy_id(&self.kfd, &mut self.event_id, &mut self.uncertain)?;
        self.lease = None;
        Ok(())
    }

    fn destroy_id(
        kfd: &connection::Kfd,
        id: &mut Option<u32>,
        uncertain: &mut bool,
    ) -> Result<(), Error> {
        if *uncertain {
            return Err(error(
                ErrorKind::DriverContract,
                "KFD signal event destruction outcome is uncertain",
            ));
        }
        let Some(event_id) = *id else {
            return Ok(());
        };
        *uncertain = true;
        match kfd.destroy_event(event_id) {
            Ok(()) => {
                *id = None;
                *uncertain = false;
                Ok(())
            }
            Err(source) => {
                *uncertain = source.raw_os_error() == Some(errno::EINTR);
                Err(signal_event_error("KFD signal event destruction", source))
            }
        }
    }
}

impl Drop for KfdSignalEvent {
    fn drop(&mut self) {
        // This is the sole implicit destruction attempt. Ordinary failures
        // remain retryable; an uncertain result or unwind retains both owners.
        let retained = ManuallyDrop::new((self.kfd.clone(), self.lease.take()));
        if self.destroy().is_ok() {
            drop(ManuallyDrop::into_inner(retained));
        }
    }
}

fn signal_event_error(operation: &'static str, source: std::io::Error) -> Error {
    match source.raw_os_error() {
        Some(errno::EINVAL) => Error::NativeOperation {
            kind: ErrorKind::InvalidArgument,
            operation,
            source,
        },
        Some(errno::EAGAIN | errno::EBUSY) => Error::NativeOperation {
            kind: ErrorKind::Busy,
            operation,
            source,
        },
        Some(errno::ENOMEM | errno::ENOSPC) => Error::NativeOperation {
            kind: ErrorKind::ResourceExhausted,
            operation,
            source,
        },
        _ => native_error(operation, source),
    }
}

#[cfg(test)]
#[allow(unsafe_code, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::driver::linux_kfd::connection::{Call, IoctlHook, Kfd};
    use crate::session::{DriverContextLifetime, RetirementOutcome, Session};
    use std::ffi::c_void;
    use std::fs::File;
    use std::sync::{Arc, Mutex};

    fn session() -> Session {
        Session::from_drivers(Vec::new(), DriverContextLifetime::Session).unwrap()
    }

    fn endpoint(hook: IoctlHook) -> Shared<Kfd> {
        Shared::new(Kfd::with_hook(File::open("/dev/null").unwrap(), hook)).unwrap()
    }

    #[test]
    fn signal_event_propagates_id_and_slot_and_destroys_once() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed = calls.clone();
        let kfd = endpoint(Arc::new(move |call| {
            match call {
                Call::CreateEvent(args) => {
                    observed
                        .lock()
                        .unwrap()
                        .push((0, u64::from(args.event_type)));
                    match args.event_type {
                        uapi::SIGNAL_EVENT => {
                            assert_eq!(args.page_offset, 0x1234);
                            assert_eq!(args.auto_reset, 1);
                            args.page_offset = 0x8000_0000_0000_0000;
                            args.trigger_data = 19;
                            args.event_id = 19;
                            args.slot_index = 7;
                        }
                        uapi::MEMORY_EXCEPTION => args.event_id = 20,
                        uapi::HW_EXCEPTION => args.event_id = 21,
                        _ => panic!("unexpected event type"),
                    }
                }
                Call::DestroyEvent(args) => {
                    observed.lock().unwrap().push((args.event_id, 0));
                }
                Call::WaitSignal(args, events) => {
                    assert_eq!(
                        (events[0].event_id, events[1].event_id, events[2].event_id),
                        (19, 20, 21)
                    );
                    assert_eq!(args.timeout, u32::MAX);
                    observed.lock().unwrap().push((99, 0));
                    args.result = uapi::WAIT_COMPLETE;
                    events[1].payload[0] = 0;
                }
                _ => panic!("unexpected event call"),
            }
            Ok(())
        }));
        let mut session = session();
        let lease = session.admission().lease().unwrap();
        let mut page_offered = false;
        let mut event =
            KfdSignalEvent::create(kfd, lease, Some(0x1234), &mut page_offered).unwrap();
        assert!(page_offered);
        session.begin_retirement().unwrap();
        assert!(matches!(session.try_close(), RetirementOutcome::Busy));
        assert_eq!(
            event.info(),
            SignalEventInfo {
                kfd_event_id: 19,
                event_page_slot_index: 7,
            }
        );
        assert_eq!(
            event.wait(u64::MAX).unwrap_err().kind(),
            ErrorKind::DeviceLost
        );
        event.destroy().unwrap();
        assert!(matches!(session.try_close(), RetirementOutcome::Closed));
        drop(event);
        assert_eq!(
            *calls.lock().unwrap(),
            [
                (0, u64::from(uapi::SIGNAL_EVENT)),
                (0, u64::from(uapi::MEMORY_EXCEPTION)),
                (0, u64::from(uapi::HW_EXCEPTION)),
                (99, 0),
                (20, 0),
                (21, 0),
                (19, 0),
            ]
        );
    }

    #[test]
    fn first_event_failure_can_return_without_an_event_id() {
        let calls = Arc::new(Mutex::new(0));
        let observed = calls.clone();
        let kfd = endpoint(Arc::new(move |call| match call {
            Call::CreateEvent(args) => {
                assert_eq!(args.page_offset, 0x1234);
                *observed.lock().unwrap() += 1;
                Err(std::io::Error::from_raw_os_error(errno::ENOMEM))
            }
            _ => panic!("unexpected event call"),
        }));
        let mut session = session();
        let lease = session.admission().lease().unwrap();
        let mut page_offered = false;
        let error = KfdSignalEvent::create(kfd, lease, Some(0x1234), &mut page_offered)
            .err()
            .unwrap();
        assert!(page_offered);
        assert_eq!(error.kind(), ErrorKind::ResourceExhausted);
        assert_eq!(*calls.lock().unwrap(), 1);
        assert!(matches!(session.try_close(), RetirementOutcome::Closed));
    }

    #[test]
    fn fault_registration_failure_releases_prepared_and_signal_events() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let observed = calls.clone();
        let kfd = endpoint(Arc::new(move |call| {
            match call {
                Call::CreateEvent(args) => match args.event_type {
                    uapi::SIGNAL_EVENT => {
                        observed.lock().unwrap().push("signal");
                        args.page_offset = 1;
                        args.trigger_data = 31;
                        args.event_id = 31;
                        args.slot_index = 2;
                    }
                    uapi::MEMORY_EXCEPTION => {
                        observed.lock().unwrap().push("memory");
                        args.event_id = 32;
                    }
                    uapi::HW_EXCEPTION => {
                        observed.lock().unwrap().push("hardware");
                        return Err(std::io::Error::from_raw_os_error(errno::ENOMEM));
                    }
                    _ => panic!("unexpected event type"),
                },
                Call::DestroyEvent(args) => match args.event_id {
                    32 => observed.lock().unwrap().push("destroy memory"),
                    31 => observed.lock().unwrap().push("destroy signal"),
                    _ => panic!("unexpected event ID"),
                },
                _ => panic!("unexpected event call"),
            }
            Ok(())
        }));
        let mut session = session();
        let lease = session.admission().lease().unwrap();
        let mut page_offered = false;
        let error = KfdSignalEvent::create(kfd, lease, Some(0x1234), &mut page_offered)
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::ResourceExhausted);
        assert!(page_offered);
        assert_eq!(
            *calls.lock().unwrap(),
            [
                "signal",
                "memory",
                "hardware",
                "destroy memory",
                "destroy signal"
            ]
        );
        assert!(matches!(session.try_close(), RetirementOutcome::Closed));
    }

    #[test]
    fn invalid_page_handle_is_rejected_before_offer() {
        let kfd = endpoint(Arc::new(|_| panic!("invalid page reached KFD")));
        let mut session = session();
        let lease = session.admission().lease().unwrap();
        let mut page_offered = true;
        assert!(KfdSignalEvent::create(kfd, lease, Some(0), &mut page_offered).is_err());
        assert!(!page_offered);
        assert!(matches!(session.try_close(), RetirementOutcome::Closed));
    }

    #[test]
    fn closed_kfd_rejects_event_before_page_offer() {
        let mut kfd = endpoint(Arc::new(|_| panic!("closed KFD reached ioctl")));
        Shared::get_mut(&mut kfd).unwrap().close().unwrap();
        let mut session = session();
        let lease = session.admission().lease().unwrap();
        let mut page_offered = true;
        assert!(KfdSignalEvent::create(kfd, lease, Some(0x1234), &mut page_offered).is_err());
        assert!(!page_offered);
        assert!(matches!(session.try_close(), RetirementOutcome::Closed));
    }

    #[test]
    fn metadata_failure_does_not_offer_the_page() {
        unsafe extern "C" fn reject(_: *mut c_void, _: u64, _: u64) -> *mut c_void {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn unused_free(_: *mut c_void, _: *mut c_void) {}

        let kfd = endpoint(Arc::new(|_| panic!("allocation failure reached KFD")));
        // SAFETY: The rejection callback is valid for this call and never
        // publishes storage; free cannot be invoked.
        let allocator = unsafe {
            crate::memory::storage::Allocator::from_callbacks(
                std::ptr::null_mut(),
                Some(reject),
                Some(unused_free),
            )
            .unwrap()
        };
        let mut session = session();
        let lease = session.admission().lease().unwrap();
        let mut page_offered = true;
        allocator.with_scope(|| {
            let error = KfdSignalEvent::create(kfd, lease, Some(0x1234), &mut page_offered)
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::ResourceExhausted);
            assert!(!page_offered);
        });
        assert!(matches!(session.try_close(), RetirementOutcome::Closed));
    }

    #[test]
    fn interrupted_destroy_is_not_replayed() {
        let destroys = Arc::new(Mutex::new(0));
        let observed = destroys.clone();
        let kfd = endpoint(Arc::new(move |call| match call {
            Call::CreateEvent(args) => {
                match args.event_type {
                    uapi::SIGNAL_EVENT => {
                        assert_eq!(args.page_offset, 0);
                        args.page_offset = 1;
                        args.trigger_data = 23;
                        args.event_id = 23;
                        args.slot_index = 9;
                    }
                    uapi::MEMORY_EXCEPTION => args.event_id = 24,
                    uapi::HW_EXCEPTION => args.event_id = 25,
                    _ => panic!("unexpected event type"),
                }
                Ok(())
            }
            Call::DestroyEvent(_) => {
                *observed.lock().unwrap() += 1;
                Err(std::io::Error::from_raw_os_error(errno::EINTR))
            }
            _ => panic!("unexpected event call"),
        }));
        let mut session = session();
        let lease = session.admission().lease().unwrap();
        let mut page_offered = false;
        let mut event = KfdSignalEvent::create(kfd, lease, None, &mut page_offered).unwrap();
        assert!(!page_offered);
        assert_eq!(event.destroy().unwrap_err().kind(), ErrorKind::Driver);
        assert_eq!(event.wait(0).unwrap_err().kind(), ErrorKind::DriverContract);
        assert_eq!(
            event.destroy().unwrap_err().kind(),
            ErrorKind::DriverContract
        );
        drop(event);
        assert_eq!(*destroys.lock().unwrap(), 1);
        session.begin_retirement().unwrap();
        assert!(matches!(session.try_close(), RetirementOutcome::Busy));
    }

    #[test]
    fn failed_signal_create_releases_its_lease_only_after_confirmed_rollback() {
        for rollback_succeeds in [true, false] {
            let destroys = Arc::new(Mutex::new(0));
            let observed = destroys.clone();
            let kfd = endpoint(Arc::new(move |call| match call {
                Call::CreateEvent(args) => {
                    args.event_id = 19;
                    Err(std::io::Error::from_raw_os_error(errno::ENOMEM))
                }
                Call::DestroyEvent(args) => {
                    assert_eq!(args.event_id, 19);
                    *observed.lock().unwrap() += 1;
                    if rollback_succeeds {
                        Ok(())
                    } else {
                        Err(std::io::Error::from_raw_os_error(errno::EBUSY))
                    }
                }
                _ => panic!("unexpected event call"),
            }));
            let mut session = session();
            let lease = session.admission().lease().unwrap();
            let mut offered = false;
            assert!(KfdSignalEvent::create(kfd, lease, None, &mut offered).is_err());
            assert_eq!(*destroys.lock().unwrap(), 1);
            session.begin_retirement().unwrap();
            if rollback_succeeds {
                assert!(matches!(session.try_close(), RetirementOutcome::Closed));
            } else {
                assert!(matches!(session.try_close(), RetirementOutcome::Busy));
            }
        }
    }

    fn successful_create(args: &mut uapi::CreateEvent) {
        match args.event_type {
            uapi::SIGNAL_EVENT => {
                args.page_offset = 1;
                args.trigger_data = 19;
                args.event_id = 19;
                args.slot_index = 7;
            }
            uapi::MEMORY_EXCEPTION => args.event_id = 20,
            uapi::HW_EXCEPTION => args.event_id = 21,
            _ => panic!("unexpected event type"),
        }
    }

    #[test]
    fn notification_wait_tracks_age_only_on_completion_and_preserves_native_errors() {
        use crate::driver::kfd_notifications::SignalEvent;
        let mut session = session();
        let waits = Arc::new(Mutex::new(0));
        let observed = waits.clone();
        let kfd = endpoint(Arc::new(move |call| {
            match call {
                Call::CreateEvent(args) => successful_create(args),
                Call::SetEvent(args) => assert_eq!(args.event_id, 19),
                Call::WaitSignal(args, events) => {
                    let mut step = observed.lock().unwrap();
                    *step += 1;
                    assert_eq!(events[0].payload[0], if *step <= 3 { 1 } else { 47 });
                    // Timeouts and interrupted waits must not publish copyout.
                    events[0].payload[0] = 99;
                    match *step {
                        1 => {
                            assert_eq!(args.timeout, 0);
                            args.result = uapi::WAIT_TIMEOUT;
                        }
                        2 => {
                            assert_eq!(args.timeout, i32::MAX as u32);
                            args.result = uapi::WAIT_TIMEOUT;
                        }
                        3 => {
                            assert_eq!(args.timeout, i32::MAX as u32);
                            args.result = uapi::WAIT_COMPLETE;
                            events[0].payload[0] = 47;
                        }
                        4 => return Err(std::io::Error::from_raw_os_error(errno::EINTR)),
                        5 => return Err(std::io::Error::from_raw_os_error(errno::EINVAL)),
                        6 => return Err(std::io::Error::from_raw_os_error(errno::EIO)),
                        _ => panic!("unexpected wait retry"),
                    }
                }
                Call::DestroyEvent(_) => (),
                _ => panic!("unexpected event call"),
            }
            Ok(())
        }));
        let inner =
            KfdSignalEvent::create(kfd, session.admission().lease().unwrap(), None, &mut false)
                .unwrap();
        let mut event = SignalEvent {
            info: inner.info(),
            inner,
        };
        event.signal().unwrap();
        assert!(!event.wait(0).unwrap());
        assert!(event.wait(u64::MAX - 1).unwrap());
        assert!(event.wait(u64::MAX).unwrap());
        let invalid = event.wait(0).unwrap_err();
        assert_eq!(invalid.kind(), ErrorKind::InvalidArgument);
        assert_eq!(
            invalid.native_status().unwrap().errno_code(),
            Some(errno::EINVAL)
        );
        assert_eq!(event.wait(0).unwrap_err().kind(), ErrorKind::DeviceLost);
        assert_eq!(*waits.lock().unwrap(), 6);
        event.destroy().unwrap();
        assert_eq!(
            event.signal().unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            event.wait(0).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
        session.begin_retirement().unwrap();
        assert!(matches!(session.try_close(), RetirementOutcome::Closed));
    }

    #[test]
    fn malformed_signal_metadata_releases_the_known_id_and_session() {
        for bad_slot in [true, false] {
            let kfd = endpoint(Arc::new(move |call| match call {
                Call::CreateEvent(args) => {
                    assert_eq!(args.event_type, uapi::SIGNAL_EVENT);
                    successful_create(args);
                    if bad_slot {
                        args.slot_index = uapi::SIGNAL_EVENT_LIMIT;
                    } else {
                        args.trigger_data += 1;
                    }
                    Ok(())
                }
                Call::DestroyEvent(args) if args.event_id == 19 => Ok(()),
                _ => panic!("malformed metadata must stop fault registration"),
            }));
            let mut session = session();
            let error =
                KfdSignalEvent::create(kfd, session.admission().lease().unwrap(), None, &mut false)
                    .err()
                    .unwrap();
            assert_eq!(error.kind(), ErrorKind::DriverContract);
            session.begin_retirement().unwrap();
            assert!(matches!(session.try_close(), RetirementOutcome::Closed));
        }
    }

    #[test]
    fn interrupted_signal_destruction_blocks_signaling_a_recycled_id() {
        let kfd = endpoint(Arc::new(|call| match call {
            Call::CreateEvent(args) => {
                successful_create(args);
                Ok(())
            }
            Call::DestroyEvent(args) if args.event_id == 19 => {
                Err(std::io::Error::from_raw_os_error(errno::EINTR))
            }
            Call::DestroyEvent(_) => Ok(()),
            _ => panic!("uncertain signal ID must not be used"),
        }));
        let session = session();
        let lease = session.admission().lease().unwrap();
        let mut offered = false;
        let mut event = KfdSignalEvent::create(kfd, lease, None, &mut offered).unwrap();
        assert!(event.destroy().is_err());
        assert_eq!(
            event.signal().unwrap_err().kind(),
            ErrorKind::DriverContract
        );
    }

    #[test]
    fn event_copyout_failure_cannot_authorize_rollback_of_a_partial_id() {
        for event_type in [uapi::SIGNAL_EVENT, uapi::MEMORY_EXCEPTION] {
            let kfd = endpoint(Arc::new(move |call| match call {
                Call::CreateEvent(args) => {
                    successful_create(args);
                    if args.event_type == event_type {
                        Err(std::io::Error::from_raw_os_error(errno::EFAULT))
                    } else {
                        Ok(())
                    }
                }
                _ => panic!("partial event ID must not be destroyed"),
            }));
            let mut session = session();
            let lease = session.admission().lease().unwrap();
            let mut offered = false;
            assert!(KfdSignalEvent::create(kfd, lease, None, &mut offered).is_err());
            session.begin_retirement().unwrap();
            assert!(matches!(session.try_close(), RetirementOutcome::Busy));
        }
    }

    #[test]
    fn failed_fault_event_rollback_retains_the_whole_event_obligation() {
        let destroys = Arc::new(Mutex::new(Vec::new()));
        let observed = destroys.clone();
        let kfd = endpoint(Arc::new(move |call| match call {
            Call::CreateEvent(args) => {
                successful_create(args);
                if args.event_type == uapi::MEMORY_EXCEPTION {
                    Err(std::io::Error::from_raw_os_error(errno::ENOMEM))
                } else {
                    Ok(())
                }
            }
            Call::DestroyEvent(args) => {
                observed.lock().unwrap().push(args.event_id);
                Err(std::io::Error::from_raw_os_error(errno::EBUSY))
            }
            _ => panic!("unexpected event call"),
        }));
        let mut session = session();
        let lease = session.admission().lease().unwrap();
        let mut offered = false;
        assert!(KfdSignalEvent::create(kfd, lease, None, &mut offered).is_err());
        assert_eq!(*destroys.lock().unwrap(), [20]);
        session.begin_retirement().unwrap();
        assert!(matches!(session.try_close(), RetirementOutcome::Busy));
    }

    #[test]
    fn successful_create_without_an_identifier_retains_unknown_native_ownership() {
        for malformed_signal in [true, false] {
            let kfd = endpoint(Arc::new(move |call| match call {
                Call::CreateEvent(args) => {
                    let malformed = if malformed_signal {
                        args.event_type == uapi::SIGNAL_EVENT
                    } else {
                        args.event_type == uapi::MEMORY_EXCEPTION
                    };
                    successful_create(args);
                    if malformed {
                        args.event_id = 0;
                    }
                    Ok(())
                }
                _ => panic!("unknown event identifier must not be destroyed"),
            }));
            let mut session = session();
            let lease = session.admission().lease().unwrap();
            let mut offered = false;
            let error = KfdSignalEvent::create(kfd, lease, None, &mut offered)
                .err()
                .unwrap();
            assert_eq!(error.kind(), ErrorKind::DriverContract);
            session.begin_retirement().unwrap();
            assert!(matches!(session.try_close(), RetirementOutcome::Busy));
        }
    }

    #[test]
    fn native_drop_and_explicit_retry_release_the_same_session_obligation() {
        // Cover normal Drop, an explicit retry, and a Drop retry after a
        // recoverable failure. None may leave a stale counted obligation.
        for (fail_once, explicit_retry) in [(false, false), (true, true), (true, false)] {
            let destroys = Arc::new(Mutex::new(Vec::new()));
            let observed = destroys.clone();
            let kfd = endpoint(Arc::new(move |call| match call {
                Call::CreateEvent(args) => {
                    successful_create(args);
                    Ok(())
                }
                Call::DestroyEvent(args) => {
                    let mut calls = observed.lock().unwrap();
                    calls.push(args.event_id);
                    if fail_once && calls.len() == 1 {
                        Err(std::io::Error::from_raw_os_error(errno::EBUSY))
                    } else {
                        Ok(())
                    }
                }
                _ => panic!("unexpected event call"),
            }));
            let mut session = session();
            let lease = session.admission().lease().unwrap();
            let mut offered = false;
            let mut event = KfdSignalEvent::create(kfd, lease, None, &mut offered).unwrap();
            session.begin_retirement().unwrap();
            assert!(matches!(session.try_close(), RetirementOutcome::Busy));
            if fail_once {
                assert_eq!(event.destroy().unwrap_err().kind(), ErrorKind::Busy);
                assert!(matches!(session.try_close(), RetirementOutcome::Busy));
                if explicit_retry {
                    event.destroy().unwrap();
                    assert!(matches!(session.try_close(), RetirementOutcome::Closed));
                }
            }
            drop(event);
            assert!(matches!(session.try_close(), RetirementOutcome::Closed));
            let expected = if fail_once {
                vec![20, 20, 21, 19]
            } else {
                vec![20, 21, 19]
            };
            assert_eq!(*destroys.lock().unwrap(), expected);
        }
    }

    #[test]
    fn unwound_native_creation_and_destruction_retain_the_session_lease() {
        for create_panics in [true, false] {
            let kfd = endpoint(Arc::new(move |call| match call {
                Call::CreateEvent(args) => {
                    successful_create(args);
                    assert!(!create_panics, "injected create unwind");
                    Ok(())
                }
                Call::DestroyEvent(_) => panic!("injected destroy unwind"),
                _ => panic!("unexpected event call"),
            }));
            let mut session = session();
            let lease = session.admission().lease().unwrap();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut offered = false;
                let mut event = KfdSignalEvent::create(kfd, lease, None, &mut offered).unwrap();
                event.destroy().unwrap();
            }));
            assert!(result.is_err());
            session.begin_retirement().unwrap();
            assert!(matches!(session.try_close(), RetirementOutcome::Busy));
        }
    }
}
