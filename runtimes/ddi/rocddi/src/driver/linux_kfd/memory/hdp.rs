// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Device-scoped publication through KFD's remapped HDP flush register.

use super::super::{DeviceState, LinuxAllocation, LinuxKfdDriver};
use super::{GpuMapping, drm, error, native_error, os_memory, uapi};
use crate::device::gpu::HostPublisher;
use crate::driver::{AllocationState, GpuUserQueueOperations};
use crate::memory::{Allocation, storage::Shared};
use crate::{Error, ErrorKind};
use std::sync::atomic::{AtomicU32, Ordering};

/// HRX's KFD HDP policy uses the KFD GFX target. GFX11 must complete the
/// posted write via a different register because reading the remap is unsafe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PostingRead {
    Remap,
    Timestamp,
}

fn posting_read(gfx: u32) -> Option<PostingRead> {
    match (gfx / 10000, gfx / 100 % 100, gfx % 100) {
        (9, 0, 10) | (9, 4.., 0..=2) | (12, 0 | 5, _) => Some(PostingRead::Remap),
        (11, 0 | 5, _) => Some(PostingRead::Timestamp),
        _ => None,
    }
}

impl DeviceState {
    pub(crate) fn open_host_publisher(
        &self,
        driver: &Shared<LinuxKfdDriver>,
    ) -> Result<Option<HostPublisher>, Error> {
        let Some(posting) = posting_read(self.native.queues.gfx_target) else {
            return Ok(None);
        };
        if !cfg!(target_arch = "x86_64")
            || self.native.local_memory_bytes == 0
            || self.native.public_memory_bytes < self.native.local_memory_bytes
            || self.native.debug.device_id == 0
            || os_memory::page_size().map_err(|e| native_error("native page size", e))? > 4096
        {
            return Ok(None);
        }
        self.vm.check()?;
        let render = self.vm.render()?;
        if !drm::has_hdp_remap(render, self.native.debug.device_id)
            .map_err(|e| native_error("HDP device mode", e))?
        {
            return Ok(None);
        }
        let kernel_call = posting == PostingRead::Timestamp;
        if kernel_call {
            drm::timestamp_posting_read(render)
                .map_err(|e| native_error("HDP timestamp qualification", e))?;
        }
        let aperture = driver.map_mmio_remap(self)?;
        Ok(Some(HostPublisher {
            aperture: Allocation::new(AllocationState::from_linux_kfd(driver, aperture)),
            kernel_call,
        }))
    }
}

impl LinuxAllocation {
    #[allow(unsafe_code)]
    pub(crate) fn publish_host_writes(&self, kernel_call: bool) -> Result<(), Error> {
        let Self::Kfd(aperture) = self else {
            return Err(error(ErrorKind::Internal, "missing KFD remap allocation"));
        };
        aperture
            .vm
            .kfd()
            .check_process()
            .map_err(|e| native_error("HDP process check", e))?;
        if aperture.vm.has_latched_loss() {
            return Err(error(ErrorKind::DeviceLost, "KFD reported device loss"));
        }
        if aperture.freeing || aperture.uncertain || !matches!(aperture.mapping, GpuMapping::Mapped)
        {
            return Err(error(ErrorKind::Unsupported, "HDP aperture unavailable"));
        }
        let mapping = aperture
            .reservation
            .as_ref()
            .ok_or_else(|| error(ErrorKind::Internal, "missing KFD remap reservation"))?;
        if aperture.native_flags & uapi::MMIO_REMAP == 0
            || !mapping.has_writable_mapping()
            || mapping.usable_size() < size_of::<AtomicU32>()
            || mapping.address() % align_of::<AtomicU32>() != 0
        {
            return Err(error(ErrorKind::Internal, "invalid KFD remap aperture"));
        }
        // SAFETY: The live uncached remap is owned through this borrow and
        // never exposed to callers. Offset zero is the aligned 32-bit HDP
        // memory flush command. On x86-64 these atomic accesses compile to
        // single loads/stores without a locked read-modify-write.
        let control = unsafe { AtomicU32::from_ptr(mapping.address() as *mut u32) };
        control.store(1, Ordering::Release);
        if kernel_call {
            drm::timestamp_posting_read(aperture.vm.render()?)
                .map_err(|e| native_error("HDP timestamp posting read", e))
        } else {
            let _ = control.load(Ordering::Acquire);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PostingRead, posting_read};

    #[test]
    fn posting_read_follows_the_kfd_target() {
        for target in [90_010, 90_400, 90_402, 90_500, 120_000, 120_001, 120_500] {
            assert_eq!(posting_read(target), Some(PostingRead::Remap));
        }
        for target in [110_000, 110_003, 110_500] {
            assert_eq!(posting_read(target), Some(PostingRead::Timestamp));
        }
        for target in [0, 90_008, 90_403, 100_300, 110_100, 120_100, 130_000] {
            assert_eq!(posting_read(target), None);
        }
    }
}
