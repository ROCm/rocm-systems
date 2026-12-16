// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Public GPU native events over the qualified provider notification services.

use crate::generated::amdf::*;
use crate::session::{self, Device};
use crate::support::*;
use rocddi::device::gpu::event::{SignalEvent, SignalEventAddressing, SignalEventProtocol};
use rocddi::memory::storage::Owned;

struct Event<N = SignalEvent> {
    native: N,
    device: *mut Device,
    /// Producer operands are available only until native retirement begins.
    info: Option<amdf_gpu_event_info_t>,
}

impl Event {
    fn require_current_process(&self) -> Result<(), u64> {
        // SAFETY: A live event borrows its registered device.
        unsafe { &*self.device }.require_current_process()
    }
}

impl<N> Event<N> {
    fn live_info(&self) -> Result<&amdf_gpu_event_info_t, u64> {
        self.info.as_ref().ok_or(PRECONDITION)
    }

    fn mailbox(&self, device: *mut Device, epoch: u64) -> Result<(u64, u32), u64> {
        if self.device != device {
            return Err(INVALID);
        }
        let info = self.live_info()?;
        if info.reset_epoch != epoch {
            return Err(LOST);
        }
        Ok((info.mailbox_address, info.interrupt_context))
    }

    fn destroy_native(
        &mut self,
        release: impl FnOnce(&mut N) -> Result<(), rocddi::Error>,
    ) -> Result<(), rocddi::Error> {
        // The caller has joined all producers and owns exclusive access.
        // Even a failed removal may have recycled the ID. Keep the native
        // owner for retry without offering its operands to another producer.
        self.info = None;
        release(&mut self.native)
    }
}

/// The caller keeps this event live through successful queue destruction.
pub(crate) unsafe fn queue_mailbox(
    pointer: *mut amdf_gpu_event_t,
    device: *mut Device,
    epoch: u64,
) -> Result<Option<(u64, u32)>, u64> {
    if pointer.is_null() {
        return Ok(None);
    }
    let event = unsafe { object(pointer.cast::<Event>())? };
    event.mailbox(device, epoch).map(Some)
}

pub(crate) unsafe extern "C" fn create(
    pointer: *mut amdf_device_t,
    info: *const amdf_gpu_event_create_info_t,
    out: *mut *mut amdf_gpu_event_t,
) -> u64 {
    boundary(|| unsafe {
        output_pointer(out)?;
        let create_info = input(info, AMDF_STRUCTURE_TYPE_GPU_EVENT_CREATE_INFO)?;
        if create_info.reserved != 0 {
            return Err(INVALID);
        }
        let device = object(pointer.cast::<Device>())?;
        device.require_current_process()?;
        let instance = session::device_instance(device);
        if !instance.process_lifetime() {
            return Err(UNSUPPORTED);
        }
        let reset_epoch = device.current_reset_epoch();
        let slot = instance.owner_slot::<Event>()?;
        register(&device.events)?;
        let result = (|| {
            instance
                .event_service
                .lock()
                .map_err(|_| INTERNAL)?
                .create(&device.native, SignalEventAddressing::Mapped)
                .map_err(|error| device.native_error_status(&error))
        })();
        let (mut event, mailbox) = match result {
            Ok(value) => value,
            Err(status) => {
                unregister(&device.events);
                return Err(status);
            }
        };
        if device.current_reset_epoch() != reset_epoch {
            let _ = event.destroy();
            unregister(&device.events);
            return Err(LOST);
        }
        let SignalEventProtocol::KfdSignal { event_id } = event.protocol();
        let owner = slot.write(Event {
            info: Some(amdf_gpu_event_info_t {
                device_id: device.id,
                reset_epoch,
                format: AMDF_GPU_EVENT_FORMAT_KFD_SIGNAL,
                format_version: 1,
                publication_modes: AMDF_QUEUE_PUBLICATION_MODE_USER,
                mailbox_address: mailbox.device,
                trigger_data: event_id,
                interrupt_context: event_id,
                ..Default::default()
            }),
            native: event,
            device: pointer.cast(),
        });
        out.write(owner.into_raw().cast());
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn info(
    pointer: *mut amdf_gpu_event_t,
    out: *mut amdf_gpu_event_info_t,
) -> u64 {
    boundary(|| unsafe {
        let event = object(pointer.cast::<Event>())?;
        output(out, AMDF_STRUCTURE_TYPE_GPU_EVENT_INFO)?.publish_from(event.live_info()?);
        Ok(())
    })
}

pub(crate) unsafe extern "C" fn signal(pointer: *mut amdf_gpu_event_t) -> u64 {
    boundary(|| unsafe {
        let event = object(pointer.cast::<Event>())?;
        event.require_current_process()?;
        if (*event.device).current_reset_epoch() != event.live_info()?.reset_epoch {
            return Err(LOST);
        }
        event
            .native
            .signal()
            .map_err(|error| (*event.device).native_error_status(&error))
    })
}

pub(crate) unsafe extern "C" fn wait(pointer: *mut amdf_gpu_event_t, timeout: u64) -> u64 {
    boundary(|| unsafe {
        let event = object(pointer.cast::<Event>())?;
        event.require_current_process()?;
        let device = &*event.device;
        let epoch = event.live_info()?.reset_epoch;
        if device.current_reset_epoch() != epoch {
            return Err(LOST);
        }
        if device.event_observation_failed() {
            return Err(INTERNAL);
        }
        let result = event.native.wait(timeout);
        if device.current_reset_epoch() != epoch {
            return Err(LOST);
        }
        if let Err(error) = &result {
            if error.kind() == rocddi::ErrorKind::DeviceLost {
                device.observe_loss(epoch);
                return Err(LOST);
            }
        }
        match result {
            Ok(true) => Ok(()),
            Ok(false) | Err(_) if device.event_observation_failed() => Err(INTERNAL),
            Ok(false) => Err(DEADLINE),
            Err(error) => Err(device.native_error_status(&error)),
        }
    })
}

pub(crate) unsafe extern "C" fn destroy(pointer: *mut amdf_gpu_event_t) -> u64 {
    boundary(|| unsafe {
        object(pointer.cast::<Event>())?.require_current_process()?;
        let event = exclusive(pointer.cast::<Event>())?;
        event
            .destroy_native(SignalEvent::destroy)
            .map_err(|error| (*event.device).native_error_status(&error))?;
        unregister(&(*event.device).events);
        drop(Owned::from_raw(pointer.cast::<Event>()));
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_destroy_withdraws_scratch_operands_but_keeps_the_owner() {
        // Only the pointer identity participates in mailbox selection.
        let device = std::ptr::dangling_mut();
        let mut event = Event {
            native: 0_u32,
            device,
            info: Some(amdf_gpu_event_info_t {
                reset_epoch: 7,
                mailbox_address: 0x4000,
                interrupt_context: 19,
                ..Default::default()
            }),
        };
        assert_eq!(event.mailbox(device, 7), Ok((0x4000, 19)));
        assert_eq!(event.mailbox(std::ptr::null_mut(), 7), Err(INVALID));
        assert_eq!(event.mailbox(device, 8), Err(LOST));

        let interrupted = event.destroy_native(|attempts| {
            *attempts += 1;
            Err(rocddi::Error::NativeOperation {
                kind: rocddi::ErrorKind::Driver,
                operation: "interrupted event removal",
                source: std::io::ErrorKind::Interrupted.into(),
            })
        });
        assert!(interrupted.is_err());
        assert_eq!(event.mailbox(device, 7), Err(PRECONDITION));
        assert!(matches!(event.live_info(), Err(PRECONDITION)));

        // The provider still owns the uncertain ID and can refuse a retry.
        let retry = event.destroy_native(|attempts| {
            assert_eq!(*attempts, 1);
            Err(rocddi::Error::Operation {
                kind: rocddi::ErrorKind::DriverContract,
                detail: "event removal outcome is uncertain",
            })
        });
        assert!(retry.is_err());
        assert_eq!(event.mailbox(device, 7), Err(PRECONDITION));
    }
}
