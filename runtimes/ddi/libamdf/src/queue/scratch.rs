// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Fixed AQL scratch geometry and retained caller backing.

use super::{Device, Queue};
use crate::generated::amdf::*;
use crate::memory;
use crate::support::*;
use rocddi::device::gpu::queue::{MAX_PRIVATE_SEGMENT_BYTES, QueueScratch};
use rocddi::topology::{GpuInfo, GpuScratchEncoding};
use std::mem::offset_of;

const PAGE: u64 = 4096;

/// Physical slots include padding for asymmetrically harvested shader engines.
#[derive(Clone, Copy)]
struct Geometry {
    slots: u32,
    xcc: u32,
    encoding: GpuScratchEncoding,
}

impl Geometry {
    fn for_gpu(gpu: &GpuInfo) -> Result<Self, u64> {
        let encoding = gpu
            .target_profile
            .scratch_encoding(gpu.wavefront_size)
            .ok_or(UNSUPPORTED)?;
        let xcc = gpu.xcc_count;
        let engines = xcc
            .checked_mul(gpu.shader_engine_count_per_xcc)
            .filter(|&engines| engines != 0 && engines <= gpu.compute_unit_count)
            .ok_or(UNSUPPORTED)?;
        let slots = gpu
            .compute_unit_count
            .div_ceil(engines)
            .checked_mul(engines)
            .and_then(|units| units.checked_mul(gpu.maximum_scratch_wave_count_per_compute_unit))
            .filter(|&slots| slots != 0)
            .ok_or(UNSUPPORTED)?;
        if gpu.compute_unit_count % xcc != 0 {
            return Err(UNSUPPORTED);
        }
        let encoded_waves = match encoding {
            GpuScratchEncoding::Gfx9 | GpuScratchEncoding::Gfx10 => {
                // Pre-GFX11 encodes the enabled waves per XCC. Padding
                // supplies physical storage without increasing occupancy.
                let active =
                    gpu.compute_unit_count * gpu.maximum_scratch_wave_count_per_compute_unit;
                let waves = (slots / xcc).min(active);
                if waves % gpu.shader_engine_count_per_xcc != 0 {
                    return Err(UNSUPPORTED);
                }
                waves
            }
            GpuScratchEncoding::Gfx11 | GpuScratchEncoding::Gfx12 => slots / engines,
        };
        if encoded_waves > 0xfff {
            return Err(UNSUPPORTED);
        }
        Ok(Self {
            slots,
            xcc,
            encoding,
        })
    }

    /// Fixed initial scratch reserves wave64 in 1 KiB units.
    fn layout(self, private: u32) -> Result<QueueScratch, u64> {
        let lanes = 64;
        if private == 0 {
            return Err(RANGE);
        }
        let wave_bytes = (u64::from(private) * u64::from(lanes)).next_multiple_of(1024);
        // The KFD AQL target plans limit complete waves to 64 MiB minus
        // 2 KiB on GFX12 and 8 MiB minus 1 KiB on earlier targets.
        let limit = if self.encoding == GpuScratchEncoding::Gfx12 {
            (64 << 20) - 2048
        } else {
            (8 << 20) - 1024
        };
        let rounded_private = wave_bytes / u64::from(lanes);
        if wave_bytes > limit
            || rounded_private > u64::from(MAX_PRIVATE_SEGMENT_BYTES)
            || wave_bytes * u64::from(self.slots / self.xcc) > u64::from(u32::MAX)
        {
            return Err(RANGE);
        }
        Ok(QueueScratch {
            device_address: 0,
            byte_length: wave_bytes * u64::from(self.slots),
            maximum_private_segment_byte_length: u32::try_from(rounded_private)
                .map_err(|_| RANGE)?,
            lanes_per_wave: lanes,
            maximum_wave_count: self.slots,
        })
    }

    /// Validate the caller's entire range, but encode only the required bytes.
    unsafe fn resolve(
        self,
        scratch: &amdf_gpu_queue_scratch_t,
        device: *mut Device,
        epoch: u64,
    ) -> Result<(QueueScratch, *mut memory::Memory), u64> {
        let mut layout = self.layout(scratch.maximum_private_segment_byte_length)?;
        if scratch.maximum_wave_count != self.slots {
            return Err(UNSUPPORTED);
        }
        let resolved = unsafe {
            memory::queue_scratch(
                scratch.memory,
                scratch.access_ordinal,
                device,
                epoch,
                scratch.byte_offset,
                scratch.byte_length,
            )?
        };
        let address = resolved.device_address;
        if address % PAGE != 0
            || address >= 1 << 48
            || scratch.byte_length > (1 << 48) - address
            || scratch.byte_length < layout.byte_length
        {
            return Err(RANGE);
        }
        layout.device_address = address;
        Ok((layout, resolved.memory))
    }
}

fn enabled(scratch: &amdf_gpu_queue_scratch_t) -> Result<bool, u64> {
    if scratch.memory.is_null()
        && scratch.access_ordinal == 0
        && scratch.reserved == 0
        && scratch.byte_offset == 0
        && scratch.byte_length == 0
        && scratch.maximum_private_segment_byte_length == 0
        && scratch.maximum_wave_count == 0
    {
        return Ok(false);
    }
    if scratch.memory.is_null()
        || scratch.reserved != 0
        || scratch.byte_length == 0
        || scratch.maximum_private_segment_byte_length == 0
        || scratch.maximum_wave_count == 0
    {
        return Err(INVALID);
    }
    Ok(true)
}

pub(super) unsafe fn scratch_descriptor(
    info: &amdf_gpu_user_queue_create_info_t,
    family: &amdf_queue_family_info_t,
    device: *mut Device,
) -> Result<(Option<QueueScratch>, *mut memory::Memory), u64> {
    if !enabled(&info.scratch)? {
        return Ok((None, std::ptr::null_mut()));
    }
    if family.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
        || family.roles & AMDF_QUEUE_ROLE_COMPUTE == 0
    {
        return Err(UNSUPPORTED);
    }
    let owner = unsafe { &*device };
    let geometry = Geometry::for_gpu(owner.native.endpoint().gpu().ok_or(UNSUPPORTED)?)?;
    let (native, memory) =
        unsafe { geometry.resolve(&info.scratch, device, owner.current_reset_epoch())? };
    Ok((Some(native), memory))
}

pub(crate) unsafe extern "C" fn query_scratch(
    pointer: *mut amdf_user_queue_t,
    out: *mut amdf_gpu_aql_scratch_request_t,
) -> u64 {
    boundary(|| unsafe {
        type Request = amdf_gpu_aql_scratch_request_t;
        const PREFIX: usize = offset_of!(Request, host_notification_address);
        validate_prefix(
            out,
            AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_REQUEST,
            PREFIX,
            false,
        )?;
        let queue = object(pointer.cast::<Queue>())?;
        queue.require_active()?;
        Err(UNSUPPORTED)
    })
}

pub(crate) unsafe extern "C" fn resume_scratch(
    pointer: *mut amdf_user_queue_t,
    scratch: *const amdf_gpu_queue_scratch_t,
) -> u64 {
    boundary(|| unsafe {
        let scratch = object(scratch)?;
        enabled(scratch)?;
        let queue = object(pointer.cast::<Queue>())?;
        queue.require_active()?;
        Err(UNSUPPORTED)
    })
}

pub(crate) unsafe extern "C" fn trim_scratch(pointer: *mut amdf_user_queue_t) -> u64 {
    boundary(|| unsafe {
        let queue = object(pointer.cast::<Queue>())?;
        queue.require_active()?;
        Err(UNSUPPORTED)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocddi::topology::GpuTargetProfile;

    #[test]
    fn fixed_scratch_covers_harvest_padding_and_rejects_unencodable_extents() -> Result<(), u64> {
        let mut gpu = GpuInfo {
            target_profile: GpuTargetProfile::Gfx1201,
            wavefront_size: 32,
            xcc_count: 1,
            shader_engine_count_per_xcc: 4,
            compute_unit_count: 34,
            maximum_scratch_wave_count_per_compute_unit: 32,
            ..Default::default()
        };
        let geometry = Geometry::for_gpu(&gpu)?;
        let slots = 36 * 32;
        let fixed = geometry.layout(36)?;
        assert_eq!(fixed.maximum_wave_count, slots);
        assert_eq!(fixed.byte_length, 3072 * u64::from(slots));
        // Never reduce the slot count to fit a descriptor's per-XCC extent.
        assert_eq!(geometry.layout(100_000), Err(RANGE));
        assert_eq!(geometry.layout(u32::MAX), Err(RANGE));
        gpu.xcc_count = 0;
        assert!(Geometry::for_gpu(&gpu).is_err());
        Ok(())
    }
}
