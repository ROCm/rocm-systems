// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Instruction-cache publication using the AMD AQL PM4 indirect-buffer packet.

use super::{CopyFailure, GpuDevice};
use std::sync::atomic::AtomicBool;
#[cfg(any(target_os = "linux", test))]
use {
    super::queue::{
        QueueParameters, QueuePriority, QueueProducerMode, QueueRequest, QueueRingMemory,
        RetainedQueue, store_ordered_mmio64,
    },
    crate::memory::{Allocation, DeviceAccess, MemoryKind, host_page_size},
    crate::{Error, ErrorKind},
    std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering},
    std::time::{Duration, Instant},
};

/// Native AMD completion signal layout; no public HSA handle is registered.
#[repr(C, align(64))]
#[cfg(any(target_os = "linux", test))]
struct Completion {
    /// `AMD_SIGNAL_KIND_USER`.
    kind: i64,
    /// CP decrements this after completing the PM4 indirect buffer.
    value: AtomicI64,
    /// Unused event, profiling and queue fields.
    reserved: [u64; 6],
}

/// Builds the full-range `ACQUIRE_MEM` cache operation used by `ROCr`'s loader.
#[cfg(any(target_os = "linux", test))]
fn invalidate_packet(major: u32, minor: u32) -> ([u32; 8], usize) {
    let mut words = [0; 8];
    let count: u32 = if major < 10 { 7 } else { 8 };
    words[0] = 0xc000_5800 | ((count - 2) << 16);
    words[2] = u32::MAX;
    words[3] = 0xff;
    if major < 10 {
        words[1] = (1 << 18) | (1 << 23) | (1 << 27) | (1 << 29);
    } else if major == 12 && minor == 5 {
        // GLI_INV_ALL, GL2_INV and reverse ordering. Bit 9 is reserved on 12.5.
        words[7] = 1 | (1 << 14) | (2 << 16);
    } else {
        words[7] = 1 | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 14);
    }
    (words, count as usize)
}

/// Wraps an error after all native users of caller resources have retired.
#[cfg(any(target_os = "linux", test))]
fn retired(error: Error) -> CopyFailure {
    CopyFailure {
        error,
        operands_may_be_live: false,
    }
}

/// Constructs a cache-publication validation or cancellation error.
#[cfg(any(target_os = "linux", test))]
fn invalid(kind: ErrorKind, detail: &'static str) -> CopyFailure {
    retired(Error::Operation { kind, detail })
}

impl GpuDevice<'_> {
    /// Publishes newly written code to instruction and scalar caches.
    ///
    /// # Errors
    /// No GPU driver can produce this view on the current platform.
    #[cfg(not(any(target_os = "linux", test)))]
    pub fn invalidate_code_cache(
        &self,
        _address: u64,
        _byte_length: u64,
        _cancel: &AtomicBool,
    ) -> Result<(), CopyFailure> {
        match self.driver {
            crate::driver::GpuDriverRef::Unavailable(never, _) => match never {},
        }
    }

    /// Publishes newly written code to instruction and scalar caches.
    ///
    /// The current mechanism invalidates the full cache range. The supplied
    /// range is validated and describes the caller's executable storage.
    /// Internal packet and completion storage survives any uncertain native
    /// failure; callers must retain their executable on a live-operand error.
    ///
    /// # Errors
    /// Returns validation, allocation, submission, cancellation or retirement
    /// failures. An incomplete invalidation is never reported as success.
    #[cfg(any(target_os = "linux", test))]
    pub fn invalidate_code_cache(
        &self,
        address: u64,
        byte_length: u64,
        cancel: &AtomicBool,
    ) -> Result<(), CopyFailure> {
        let _operation = self.driver.admit().map_err(retired)?;
        if address == 0 || byte_length == 0 || address.checked_add(byte_length).is_none() {
            return Err(invalid(
                ErrorKind::InvalidArgument,
                "invalid executable cache range",
            ));
        }
        let info = self.info();
        if info.queues.aql.is_none() || !(9..=12).contains(&info.gfx_major) {
            return Err(invalid(
                ErrorKind::Unsupported,
                "target has no AQL code-cache publication recipe",
            ));
        }
        if cancel.load(Ordering::Acquire) {
            return Err(invalid(
                ErrorKind::Busy,
                "code-cache publication cancelled before submission",
            ));
        }
        // Check out the idle publisher before calling any allocator, driver
        // or destructor. Allocator callbacks may reenter this device.
        let slot = || {
            self.resources
                .publication
                .lock()
                .map_err(|_| invalid(ErrorKind::Internal, "code-cache publication lock poisoned"))
        };
        let cached = slot()?.take();
        let mut publisher = match cached {
            Some(publisher) => publisher,
            None => self.create_publisher()?,
        };
        if cancel.load(Ordering::Acquire) {
            return Err(invalid(
                ErrorKind::Busy,
                "code-cache publication cancelled before submission",
            ));
        }
        publisher.publish(cancel)?;
        // Only return completed queues. Drop a surplus publisher after the
        // guard, including when a concurrent caller filled the slot first.
        let mut idle = slot()?;
        if idle.is_none() {
            *idle = Some(publisher);
        }
        Ok(())
    }

    #[cfg(any(target_os = "linux", test))]
    #[allow(unsafe_code)]
    fn create_publisher(&self) -> Result<Publisher, CopyFailure> {
        let info = self.info();
        let page = host_page_size().map_err(retired)?.max(4096);
        // CP fetches the indirect buffer from this page, which also contains
        // the completion signal it writes. The GPU mapping needs both rights.
        let storage = self
            .device()
            .allocate(
                MemoryKind::System,
                page,
                page,
                DeviceAccess::READ | DeviceAccess::WRITE | DeviceAccess::EXECUTE,
            )
            .map_err(retired)?;
        let host = storage.info().host_address.ok_or_else(|| {
            invalid(
                ErrorKind::Unsupported,
                "cache command needs host-visible backing",
            )
        })?;
        let gpu_address = storage.device_address(self.device()).map_err(retired)?;
        if gpu_address != host as u64 || gpu_address >> 48 != 0 {
            return Err(invalid(
                ErrorKind::Unsupported,
                "cache command requires a shared 48-bit address",
            ));
        }
        let (command, count) = invalidate_packet(info.gfx_major, info.gfx_minor);
        // SAFETY: The page contains disjoint, aligned completion and IB records.
        unsafe {
            (host as *mut Completion).write(Completion {
                kind: 1,
                value: AtomicI64::new(1),
                reserved: [0; 6],
            });
            std::ptr::copy_nonoverlapping(command.as_ptr(), (host + 256) as *mut u32, count);
        }
        let ib = gpu_address + 256;
        let mut packet = [0_u32; 16];
        // VENDOR_SPECIFIC packet, AMD_AQL_FORMAT_PM4_IB, system fences.
        packet[0] = (1 << 16) | (2 << 9) | (2 << 11);
        packet[1] = 0xc002_3f00; // INDIRECT_BUFFER, four dwords.
        packet[2] = u32::try_from(ib & u64::from(u32::MAX))
            .map_err(|_| invalid(ErrorKind::Internal, "IB low word overflow"))?;
        packet[3] = u32::try_from(ib >> 32)
            .map_err(|_| invalid(ErrorKind::Internal, "IB high word overflow"))?;
        packet[4] = (1 << 23)
            | u32::try_from(count)
                .map_err(|_| invalid(ErrorKind::Internal, "IB count overflow"))?;
        packet[5] = 0xa;
        packet[14] = u32::try_from(gpu_address & u64::from(u32::MAX))
            .map_err(|_| invalid(ErrorKind::Internal, "signal low word overflow"))?;
        packet[15] = u32::try_from(gpu_address >> 32)
            .map_err(|_| invalid(ErrorKind::Internal, "signal high word overflow"))?;
        // SAFETY: This method is the sole producer. The dependency bundle owns
        // every address the packet can read, even if queue creation is partial.
        let queue = unsafe {
            self.create_queue_with_dependencies(
                QueueRequest {
                    control_memory: QueueRingMemory::System,
                    ring_size_bytes: 4096,
                    parameters: QueueParameters::Aql {
                        producer_mode: QueueProducerMode::Single,
                        ring_memory: QueueRingMemory::System,
                        global_work_sync: false,
                        inactive_signal: None,
                        error_event: None,
                        scratch: None,
                    },
                    priority: QueuePriority::Normal,
                    device_producer: false,
                },
                storage,
            )
        }
        .map_err(|error| CopyFailure {
            operands_may_be_live: matches!(error, Error::QueueBackingMayBeLive { .. }),
            error,
        })?;

        Ok(Publisher {
            queue,
            host,
            packet,
        })
    }
}

/// The queue retains its command page and concrete native owners. Keeping a
/// Device here would form a cycle through its shared GPU resources.
#[cfg(any(target_os = "linux", test))]
pub(super) struct Publisher {
    queue: RetainedQueue<Allocation>,
    host: usize,
    packet: [u32; 16],
}

#[cfg(any(target_os = "linux", test))]
impl Publisher {
    #[allow(unsafe_code)]
    fn publish(&mut self, cancel: &AtomicBool) -> Result<(), CopyFailure> {
        let transport = self.queue.info();
        let (read, index) = self.queue.progress().map_err(retired)?;
        if read != index {
            return Err(invalid(ErrorKind::Internal, "cache queue is not idle"));
        }
        let slot = usize::try_from(index % (transport.ring_size_bytes / 64))
            .map_err(|_| invalid(ErrorKind::Internal, "cache queue slot overflow"))?;
        // SAFETY: Queue dependencies retain this initialized page. Exclusive
        // access and the previous completion and consumption checks allow
        // rearming the signal and overwriting the next slot even after wrap.
        let completion = unsafe { &*(self.host as *const Completion) };
        completion.value.store(1, Ordering::Relaxed);
        // SAFETY: Native transport supplies an aligned writable ring and index.
        // Publish the body before the release header and ordered doorbell.
        unsafe {
            let ring = (transport.ring_host_address as *mut u32).add(slot * 16);
            std::ptr::copy_nonoverlapping(self.packet.as_ptr().add(1), ring.add(1), 15);
            (&*ring.cast::<AtomicU32>()).store(self.packet[0], Ordering::Release);
            (&*(transport.write_index_host_address as *const AtomicU64))
                .store(index.wrapping_add(1), Ordering::Release);
            store_ordered_mmio64(transport.doorbell_host_address, index);
        }
        let start = Instant::now();
        loop {
            if completion.value.load(Ordering::Acquire) == 0 && self.queue.publication_consumed() {
                return Ok(());
            }
            let elapsed = start.elapsed();
            if cancel.load(Ordering::Acquire) || elapsed >= Duration::from_secs(5) {
                // Report uncertain operands unless execution has definitely
                // stopped. Drop still owns final transport destruction.
                // SAFETY: Failure removes the publisher from service permanently.
                unsafe { self.queue.retire_execution() }.map_err(|error| CopyFailure {
                    error,
                    operands_may_be_live: true,
                })?;
                return Err(invalid(
                    ErrorKind::Busy,
                    "code-cache publication did not complete",
                ));
            }
            if elapsed < Duration::from_micros(50) {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    }
}

#[cfg(any(target_os = "linux", test))]
impl Drop for Publisher {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: No producer can access this private transport any longer.
        // RetainedQueue keeps all native backing if destruction fails.
        let _ = unsafe { self.queue.destroy() };
    }
}

#[cfg(test)]
mod tests {
    use super::invalidate_packet;

    #[test]
    fn cache_packets_match_generation_register_layouts() {
        let (words, size) = invalidate_packet(9, 4);
        assert_eq!(size, 7);
        assert_eq!(
            words,
            [0xc005_5800, 0x2884_0000, 0xffff_ffff, 0xff, 0, 0, 0, 0]
        );
        for (major, minor) in [(10, 1), (10, 3), (11, 0), (11, 5), (12, 0)] {
            let (words, size) = invalidate_packet(major, minor);
            assert_eq!(size, 8);
            assert_eq!(words, [0xc006_5800, 0, 0xffff_ffff, 0xff, 0, 0, 0, 0x4381]);
        }
        assert_eq!(invalidate_packet(12, 5).0[7], 0x24001);
    }
}
