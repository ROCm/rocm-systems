// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Translate endpoint resource ordinals into a native CU mask before publication.

use crate::generated::amdf::*;
use crate::support::*;
use rocddi::topology::GpuInfo;
use std::ffi::c_void;

const MAX_UNITS: u32 = 1024;

/// KFD interleaves command processors and maps the mask onto enabled units.
/// GFX11 and GFX12.0 select pairs. On GC 12.1.0, the KFD unit count
/// already counts pairs. Require that exact native mapper for GFX12.5.
pub(crate) fn execution_resources(gpu: &GpuInfo) -> amdf_gpu_execution_resource_geometry_t {
    let groups = gpu.xcc_count;
    let units = match (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping) {
        (9, 0, 10) | (9, 4, 0..=2) | (9, 5, 0) => 1,
        (11, _, _) | (12, 0, _) if groups == 1 => 2,
        (12, 5, _) if gpu.gc_ip == Some((12, 1, 0)) => 1,
        _ => return amdf_gpu_execution_resource_geometry_t::default(),
    };
    if !(1..=MAX_UNITS).contains(&gpu.compute_unit_count)
        || groups == 0
        || gpu.compute_unit_count % units != 0
        || (gpu.compute_unit_count / units) % groups != 0
    {
        return amdf_gpu_execution_resource_geometry_t::default();
    }
    amdf_gpu_execution_resource_geometry_t {
        compute_units_per_resource: units,
        group_count: groups,
        minimum_selected_resources_per_group: 1,
    }
}

pub(crate) fn aql_capabilities(gpu: &GpuInfo) -> u64 {
    let Some(aql) = gpu.queues.aql else {
        return 0;
    };
    let mut capabilities = 0;
    if execution_resources(gpu).group_count != 0 {
        capabilities |= AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION;
    }
    if aql.cooperative
        && matches!(gpu.gc_ip, Some((9..=11, _, _)))
        && matches!(
            (gpu.gfx_major, gpu.gfx_minor, gpu.gfx_stepping),
            (9, 4, 2) | (9, 5, 0) | (11, _, _)
        )
    {
        capabilities |= AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH;
    }
    capabilities
}

/// Copies of optional queue-construction inputs.
#[derive(Default)]
pub(super) struct Extensions {
    pub(super) selection: Option<amdf_gpu_queue_execution_resource_selection_t>,
    pub(super) scratch_service: Option<amdf_gpu_aql_scratch_service_info_t>,
}

/// Accept either ordering of the two known extensions. A duplicate also
/// detects cycles without following an unbounded list of caller addresses.
pub(super) unsafe fn extensions(mut next: *const c_void) -> Result<Extensions, u64> {
    let mut result = Extensions::default();
    while !next.is_null() {
        let kind = unsafe { *object(next.cast::<u32>())? };
        match kind {
            AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_SERVICE_INFO => {
                if result.scratch_service.is_some() {
                    return Err(INVALID);
                }
                let p = next.cast::<amdf_gpu_aql_scratch_service_info_t>();
                next = unsafe {
                    validate_prefix(
                        p,
                        kind,
                        size_of::<amdf_gpu_aql_scratch_service_info_t>(),
                        true,
                    )?
                    .next
                };
                result.scratch_service = Some(unsafe { p.read() });
            }
            AMDF_STRUCTURE_TYPE_GPU_QUEUE_EXECUTION_RESOURCE_SELECTION => {
                if result.selection.is_some() {
                    return Err(INVALID);
                }
                let p = next.cast::<amdf_gpu_queue_execution_resource_selection_t>();
                next = unsafe {
                    validate_prefix(
                        p,
                        kind,
                        size_of::<amdf_gpu_queue_execution_resource_selection_t>(),
                        true,
                    )?
                    .next
                };
                // SAFETY: The complete input extent was admitted above.
                result.selection = Some(unsafe { p.read() });
            }
            _ => return Err(UNSUPPORTED),
        }
    }
    Ok(result)
}

pub(super) struct CuMask {
    words: [u32; (MAX_UNITS / 32) as usize],
    len: usize,
}

impl CuMask {
    pub(super) fn as_slice(&self) -> &[u32] {
        &self.words[..self.len]
    }
}

/// An absent, empty, or explicitly complete selection needs no native update.
pub(super) unsafe fn cu_mask(
    selection: Option<&amdf_gpu_queue_execution_resource_selection_t>,
    available: u64,
    required: u64,
    gpu: &GpuInfo,
) -> Result<Option<CuMask>, u64> {
    let Some(selection) = selection.filter(|s| s.resource_count != 0) else {
        return Ok(None);
    };
    output_pointer(selection.resource_ordinals.cast_mut())?;
    let geometry = execution_resources(gpu);
    let units = geometry.compute_units_per_resource;
    if units == 0 {
        return Err(UNSUPPORTED);
    }
    let count = gpu.compute_unit_count / units;
    if selection.resource_count > count {
        return Err(RANGE);
    }
    let ordinals = unsafe { array(selection.resource_ordinals, selection.resource_count)? };
    if ordinals.iter().any(|&ordinal| ordinal >= count) {
        return Err(RANGE);
    }
    if ordinals.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(INVALID);
    }
    if selection.resource_count == count {
        return Ok(None);
    }
    if available & AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION == 0
        || required & AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH != 0
    {
        return Err(UNSUPPORTED);
    }
    for group in 0..geometry.group_count {
        if !ordinals
            .iter()
            .any(|ordinal| ordinal % geometry.group_count == group)
        {
            return Err(INVALID);
        }
    }
    let mut mask = CuMask {
        words: [0; (MAX_UNITS / 32) as usize],
        len: gpu.compute_unit_count.div_ceil(32) as usize,
    };
    for &ordinal in ordinals {
        for unit in ordinal * units..(ordinal + 1) * units {
            mask.words[(unit / 32) as usize] |= 1 << (unit % 32);
        }
    }
    Ok(Some(mask))
}
