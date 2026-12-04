// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Retained AQL scratch and caller service of CP growth requests.

use super::{Device, NativeQueue, ProviderQueue, Queue};
use crate::generated::amdf::*;
use crate::memory;
use crate::support::*;
use rocddi::device::gpu::queue::{MAX_PRIVATE_SEGMENT_BYTES, QueueScratch, serviced_scratch_lanes};
use rocddi::topology::{GpuInfo, GpuScratchEncoding};
use std::mem::offset_of;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

const PAGE: u64 = 4096;
const PACKET_BYTES: u64 = 64;

/// Physical slots include padding for asymmetrically harvested shader engines.
#[derive(Clone, Copy)]
pub(super) struct Geometry {
    slots: u32,
    xcc: u32,
    encoding: GpuScratchEncoding,
}

impl Geometry {
    pub(super) fn for_gpu(gpu: &GpuInfo) -> Result<Self, u64> {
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

    /// Fixed initial scratch reserves wave64 in 1 KiB units. On growth
    /// CP reports the actual execution width and the native unit applies.
    fn layout(self, private: u32, lanes: Option<u32>) -> Result<QueueScratch, u64> {
        let alignment: u64 = match (lanes, self.encoding) {
            (Some(_), GpuScratchEncoding::Gfx11 | GpuScratchEncoding::Gfx12) => 256,
            _ => 1024,
        };
        let lanes = lanes.unwrap_or(64);
        if private == 0
            || !matches!(lanes, 32 | 64)
            || (self.encoding == GpuScratchEncoding::Gfx9 && lanes != 64)
        {
            return Err(RANGE);
        }
        let wave_bytes = (u64::from(private) * u64::from(lanes)).next_multiple_of(alignment);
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
        lanes: Option<u32>,
    ) -> Result<(QueueScratch, *mut memory::Memory), u64> {
        let mut layout = self.layout(scratch.maximum_private_segment_byte_length, lanes)?;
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

pub(crate) fn scratch_feature(gpu: &GpuInfo) -> u64 {
    if gpu.queues.aql.is_some_and(|queue| queue.dispatch_scratch) && Geometry::for_gpu(gpu).is_ok()
    {
        AMDF_GPU_AQL_FORMAT_FEATURE_SCRATCH_SERVICE
    } else {
        0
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
        unsafe { geometry.resolve(&info.scratch, device, owner.current_reset_epoch(), None)? };
    Ok((Some(native), memory))
}

pub(super) struct Service {
    pub(super) geometry: Geometry,
    /// Aligned, coherent word in the retained, queue-owned inactive signal.
    pub(super) notification: usize,
}

impl Queue {
    fn service(&self) -> Result<(&Service, &ProviderQueue), u64> {
        self.require_active()?;
        let service = self.scratch_service.as_ref().ok_or(UNSUPPORTED)?;
        match &self.native {
            NativeQueue::Provider(native) => {
                native
                    .execution_status()
                    .map_err(|error| self.observe_error(&error))?;
                Ok((service, native))
            }
            #[cfg(test)]
            NativeQueue::Fixture(_) => Err(UNSUPPORTED),
        }
    }
}

impl Service {
    /// Service is serialized by the caller. CP keeps the request asserted
    /// and the requesting packet live until the replacement is published.
    unsafe fn request(&self, queue: &Queue) -> Result<amdf_gpu_aql_scratch_request_t, u64> {
        let reason = unsafe { &*(self.notification as *const AtomicU64) }.load(Ordering::Acquire);
        let mut request = amdf_gpu_aql_scratch_request_t {
            host_notification_address: self.notification as u64,
            ..Default::default()
        };
        if reason == 0 {
            return Ok(request);
        }
        let Some(lanes) = serviced_scratch_lanes(reason) else {
            let status = if u32::try_from(reason).is_ok() {
                (u64::from(AMDF_STATUS_DOMAIN_FIRMWARE) << 32) | reason
            } else {
                INTERNAL
            };
            queue.fail(status);
            return Err(status);
        };
        let (read, write) = queue
            .native
            .progress()
            .map_err(|error| queue.observe_error(&error))?;
        let (index, private) = unsafe { dispatch(&queue.host_mapping, read, write)? };
        let layout = self.geometry.layout(private, Some(lanes))?;
        request.dispatch_index = index;
        request.byte_length = layout.byte_length.next_multiple_of(PAGE);
        request.private_segment_byte_length = private;
        request.wavefront_size = lanes;
        request.wave_count = layout.maximum_wave_count;
        Ok(request)
    }
}

/// Locate the request in a paused queue's live packet window.
unsafe fn dispatch(
    mapping: &amdf_user_queue_mapping_info_t,
    read: u64,
    write: u64,
) -> Result<(u64, u32), u64> {
    let count = mapping.ring_byte_length / PACKET_BYTES;
    // CP may have consumed EOP packets without updating the read index.
    // Inspect at most one ring, and only read a published dispatch body.
    for offset in 0..write.checked_sub(read).ok_or(INTERNAL)?.min(count) {
        let index = read + offset;
        let address = mapping.ring_address + (index & (count - 1)) * PACKET_BYTES;
        let header = unsafe { &*(address as *const AtomicU32) }.load(Ordering::Acquire);
        if header & 0xff != 2 {
            continue;
        }
        // SAFETY: Type 2 is a published KERNEL_DISPATCH. The private
        // size dword is immutable until CP advances past the slot.
        let private = unsafe { ((address + 24) as *const u32).read_volatile() };
        if private == 0 {
            continue;
        }
        return Ok((index, private));
    }
    Err(INTERNAL)
}

pub(crate) unsafe extern "C" fn query_scratch(
    pointer: *mut amdf_user_queue_t,
    out: *mut amdf_gpu_aql_scratch_request_t,
) -> u64 {
    boundary(|| unsafe {
        type Request = amdf_gpu_aql_scratch_request_t;
        const PREFIX: usize = offset_of!(Request, host_notification_address);
        let header = validate_prefix(
            out,
            AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_REQUEST,
            PREFIX,
            false,
        )?;
        let queue = object(pointer.cast::<Queue>())?;
        let (service, native) = queue.service()?;
        let request = service.request(queue)?;
        if request.byte_length != 0 {
            // A checked, nonempty request surrenders the old backing. Repeated
            // queries observe the same pause without surrendering twice.
            native.dependencies().set(None);
        }
        let start = size_of::<amdf_output_structure_t>();
        let end = if header.structure_size as usize >= size_of::<Request>() {
            size_of::<Request>()
        } else {
            PREFIX
        };
        // Preserve the caller's header, any partial field and future tail.
        std::ptr::copy_nonoverlapping(
            (&raw const request).cast::<u8>().add(start),
            out.cast::<u8>().add(start),
            end - start,
        );
        Ok(())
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
        let (service, native) = queue.service()?;
        let request = service.request(queue)?;
        if request.byte_length == 0 {
            return Err(PRECONDITION);
        }
        if scratch.maximum_private_segment_byte_length < request.private_segment_byte_length {
            return Err(RANGE);
        }
        let (layout, _) = service.geometry.resolve(
            scratch,
            queue.device,
            queue.info.reset_epoch,
            Some(request.wavefront_size),
        )?;
        // The caller owns replacement lifetime. Resume performs no allocation
        // or ownership tracking and does not touch a rejected candidate.
        native
            .update_serviced_scratch(Some(layout))
            .map_err(|error| queue.observe_error(&error))
    })
}

pub(crate) unsafe extern "C" fn trim_scratch(pointer: *mut amdf_user_queue_t) -> u64 {
    boundary(|| unsafe {
        let queue = object(pointer.cast::<Queue>())?;
        let (service, native) = queue.service()?;
        if (&*(service.notification as *const AtomicU64)).load(Ordering::Acquire) != 0 {
            return Err(BUSY);
        }
        // Only the native descriptor knows whether replacement scratch is
        // bound. The initial backing guard may already have been surrendered.
        native.update_serviced_scratch(None).map_err(|error| {
            let status = queue.observe_error(&error);
            queue.fail(status);
            status
        })?;
        native.dependencies().set(None);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rocddi::topology::GpuTargetProfile;

    #[test]
    fn scratch_covers_harvest_padding_and_uses_the_requested_wave_width() -> Result<(), u64> {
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
        let fixed = geometry.layout(36, None)?;
        assert_eq!(fixed.maximum_wave_count, slots);
        assert_eq!(fixed.byte_length, 3072 * u64::from(slots));
        assert_eq!(
            geometry.layout(36, Some(32))?.byte_length,
            1280 * u64::from(slots)
        );
        assert_eq!(
            geometry.layout(36, Some(64))?.byte_length,
            2304 * u64::from(slots)
        );
        // Never reduce the slot count to fit a descriptor's per-XCC extent.
        assert_eq!(geometry.layout(100_000, Some(64)), Err(RANGE));
        assert_eq!(geometry.layout(u32::MAX, Some(32)), Err(RANGE));
        gpu.xcc_count = 0;
        assert!(Geometry::for_gpu(&gpu).is_err());
        Ok(())
    }

    #[test]
    fn paused_scan_skips_barriers_and_empty_dispatches_across_a_ring_wrap() {
        let mut ring = [[0_u32; 16]; 4];
        ring[3][0] = 3;
        ring[0][0] = 2;
        ring[1][0] = 2;
        ring[1][6] = 36;
        let mapping = amdf_user_queue_mapping_info_t {
            ring_address: ring.as_mut_ptr() as u64,
            ring_byte_length: size_of_val(&ring) as u64,
            ..Default::default()
        };
        // SAFETY: Four initialized, aligned packet slots. There are no writers.
        unsafe {
            assert_eq!(dispatch(&mapping, 7, 10), Ok((9, 36)));
            assert_eq!(dispatch(&mapping, 7, 9), Err(INTERNAL));
            assert_eq!(dispatch(&mapping, 10, 9), Err(INTERNAL));
            assert_eq!(dispatch(&mapping, 7, 99), Ok((9, 36)));
        }
    }
}
