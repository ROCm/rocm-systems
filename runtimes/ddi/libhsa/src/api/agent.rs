// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! Agent iteration and CPU/GPU attributes exposed through the HSA C ABI.

use super::host_alloc_dmabuf_supported;
use super::output::{write_bytes, write_value};
use super::system::{
    extension_mask, legacy_agent_extension_supported, major_agent_extension_supported,
    valid_extension,
};
use std::ffi::c_void;

use crate::ffi::*;
use crate::image::descriptor as image_descriptor;
use crate::isa::isa_handle;
use crate::lifecycle::lock;
use crate::platform;
use crate::status::{boundary, map_error};

/// Maximum dimensions of a kernel cluster.
pub(crate) const KERNEL_CLUSTER_MAX_DIM: HsaAmdDim3 = HsaAmdDim3 {
    x: i32::MAX as u64,
    y: 65_535,
    z: 65_535,
};
/// Maximum dimensions of a single cluster.
pub(crate) const CLUSTER_MAX_DIM: HsaAmdDim3 = HsaAmdDim3 { x: 1, y: 1, z: 1 };
/// Maximum number of workgroups in a kernel cluster.
pub(crate) const KERNEL_CLUSTER_MAX_SIZE: u64 =
    KERNEL_CLUSTER_MAX_DIM.x * KERNEL_CLUSTER_MAX_DIM.y * KERNEL_CLUSTER_MAX_DIM.z;

/// Cluster geometry of the native extended-dispatch packet. Firmware-emulated
/// extended dispatch on older GPUs supports only a single workgroup.
fn cluster_max_dim(gpu: Option<&rocddi::topology::GpuInfo>) -> HsaAmdDim3 {
    let Some(gpu) = gpu.filter(|gpu| gpu.gfx_major == 12 && gpu.gfx_minor == 5) else {
        return CLUSTER_MAX_DIM;
    };
    let units = gpu.maximum_compute_units_per_shader_engine.max(1);
    HsaAmdDim3 {
        x: u64::from(units),
        y: u64::from(units),
        z: u64::from(units),
    }
}

/// Formats the UUID advertised for a GPU or host agent.
pub(crate) fn agent_uuid(gpu: Option<&rocddi::topology::GpuInfo>) -> String {
    match gpu {
        None => "CPU-XX".to_owned(),
        Some(gpu) => gpu.unique_id.map_or_else(
            || "GPU-XX".to_owned(),
            |unique_id| format!("GPU-{unique_id:016x}"),
        ),
    }
}

/// Checks whether a CPU agent must reject an AMD-specific attribute.
pub(crate) fn cpu_rejects_amd_agent_info(attribute: u32) -> bool {
    matches!(
        attribute,
        AMD_AGENT_INFO_MEMORY_WIDTH
            | AMD_AGENT_INFO_MEMORY_MAX_FREQUENCY
            | AMD_AGENT_INFO_COOPERATIVE_QUEUES
            | AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT
            | AMD_AGENT_INFO_MEMORY_AVAIL
            | AMD_AGENT_INFO_PM4_EMULATION
            | AMD_AGENT_INFO_LUID
            | AMD_AGENT_INFO_HAS_EXPERT_SCHED_MODE
            | AMD_AGENT_INFO_CUID
            | AMD_AGENT_INFO_KERNEL_WG_MAX_SIZE
            | AMD_AGENT_INFO_KERNEL_CLUSTER_MAX_DIM
            | AMD_AGENT_INFO_KERNEL_CLUSTER_MAX_SIZE
            | AMD_AGENT_INFO_CLUSTER_MAX_DIM
            | AMD_AGENT_INFO_CLUSTER_MAX_SIZE
            | AMD_AGENT_INFO_KERNEL_WG_MAX_DIM
            | AMD_AGENT_INFO_REQUEST_PERSISTING_L2_CACHE_SIZE
            | AMD_AGENT_INFO_MAX_PERSISTING_L2_CACHE_SIZE
            | AMD_AGENT_INFO_PCIE_STORES_NEED_FLUSH
            | AMD_AGENT_INFO_HOST_ATOMICS_SUPPORTED
    )
}

/// # Safety
/// The callback must be callable with the C ABI; `data` must remain valid for
/// any access the callback performs during this call.
#[cfg_attr(
    all(hsa_tool_dispatch, not(test)),
    unsafe(export_name = "__hsa_impl_hsa_iterate_agents")
)]
#[cfg_attr(any(not(hsa_tool_dispatch), test), unsafe(no_mangle))]
pub unsafe extern "C" fn hsa_iterate_agents(callback: AgentCallback, data: *mut c_void) -> Status {
    boundary(|| {
        let Some(callback) = callback else {
            return INVALID_ARGUMENT;
        };
        let (cpu_count, gpu_count) = {
            let guard = match lock() {
                Ok(guard) => guard,
                Err(status) => return status,
            };
            let Some(runtime) = guard.as_ref() else {
                return NOT_INITIALIZED;
            };
            (runtime.agents.cpus.len(), runtime.agents.gpus.len())
        };
        for index in 0..cpu_count {
            // SAFETY: Traversal callbacks are synchronous and data remains live.
            let status = unsafe {
                callback(
                    HsaAgent {
                        handle: CPU_AGENT + index as u64,
                    },
                    data,
                )
            };
            if status != SUCCESS {
                return status;
            }
        }
        for index in 0..gpu_count {
            // SAFETY: Traversal callbacks are synchronous and data remains live.
            let status = unsafe {
                callback(
                    HsaAgent {
                        handle: GPU_AGENT_BASE + index as u64,
                    },
                    data,
                )
            };
            if status != SUCCESS {
                return status;
            }
        }
        SUCCESS
    })
}

/// # Safety
/// Any non-null `value` must address aligned, writable storage for the type
/// selected by `attribute`.
#[cfg_attr(
    all(hsa_tool_dispatch, not(test)),
    unsafe(export_name = "__hsa_impl_hsa_agent_get_info")
)]
#[cfg_attr(any(not(hsa_tool_dispatch), test), unsafe(no_mangle))]
pub unsafe extern "C" fn hsa_agent_get_info(
    agent: HsaAgent,
    attribute: u32,
    value: *mut c_void,
) -> Status {
    boundary(|| {
        if value.is_null() {
            return INVALID_ARGUMENT;
        }
        if attribute == AMD_AGENT_INFO_AQL_EXTENSIONS {
            return match crate::queue::aql_extensions(agent) {
                // SAFETY: The attribute requires writable eight-byte storage.
                Ok(bits) => unsafe { write_value(value, bits) },
                Err(status) => status,
            };
        }
        let guard = match lock() {
            Ok(guard) => guard,
            Err(status) => return status,
        };
        let Some(runtime) = guard.as_ref() else {
            return NOT_INITIALIZED;
        };
        let agents = &runtime.agents;
        let gpu_index = agents.gpu_index(agent);
        let device_agent = gpu_index.map(|index| &agents.gpus[index]);
        let cpu = agents.cpu_index(agent).map(|index| &agents.cpus[index]);
        let name = match (cpu, device_agent) {
            (Some(cpu), _) => cpu.name.as_ref(),
            (_, Some(device)) => device.name.as_ref(),
            _ => return INVALID_AGENT,
        };
        // Only native queries need to retain the device beyond the session lock.
        if let Some(device) = device_agent.filter(|_| {
            matches!(
                attribute,
                AMD_AGENT_INFO_CLOCK_COUNTERS
                    | AMD_AGENT_INFO_MEMORY_AVAIL
                    | AMD_AGENT_INFO_HAS_EXPERT_SCHED_MODE
            )
        }) {
            let Some(_token) = runtime.control.inflight.enter() else {
                return OUT_OF_RESOURCES;
            };
            let reclaimable = if attribute == AMD_AGENT_INFO_MEMORY_AVAIL {
                runtime.memory_state.reclaimable_vram(agent)
            } else {
                0
            };
            let device = device.device.clone();
            // An idle mapping must stay charged to the driver while its bytes
            // are added back. Otherwise a concurrent eviction can count it
            // twice. The native availability ioctl invokes no callbacks.
            if reclaimable == 0 {
                drop(guard);
            }
            // SAFETY: Each native query writes the public type for its attribute.
            return unsafe {
                match attribute {
                    AMD_AGENT_INFO_MEMORY_AVAIL => {
                        match device.gpu().and_then(|gpu| gpu.available_memory()) {
                            Ok(bytes) => write_value(value, bytes.saturating_add(reclaimable)),
                            Err(_) => INVALID_ARGUMENT,
                        }
                    }
                    AMD_AGENT_INFO_HAS_EXPERT_SCHED_MODE => match device
                        .gpu()
                        .and_then(|gpu| gpu.supports_expert_scheduling())
                    {
                        Ok(supported) => write_value(value, supported),
                        Err(error) => map_error(error),
                    },
                    _ => match crate::clock::clock_counters(&device) {
                        Ok(counters) => write_value(
                            value,
                            HsaAmdClockCounters {
                                gpu_clock_counter: counters.gpu,
                                cpu_clock_counter: counters.host,
                                system_clock_counter: counters
                                    .system
                                    .map_or(0, |sample| sample.ticks),
                                system_clock_frequency: counters
                                    .system
                                    .map_or(0, |sample| sample.info.frequency_hz),
                            },
                        ),
                        Err(error) => map_error(error),
                    },
                }
            };
        }
        // Borrow immutable facts and walk topology only for attributes that need it.
        let endpoint = device_agent.map(|device| &device.endpoint);
        let host_xgmi_atomics = || {
            gpu_index
                .and_then(|index| agents.route_from_nearest_cpu(index))
                .is_some_and(|link| {
                    link.kind == rocddi::topology::MemoryLinkType::Xgmi
                        && link.coherent_support
                        && link.atomic_support_64bit
                })
        };
        let gpu = endpoint.and_then(|endpoint| endpoint.gpu());
        let gpu_only = gpu.is_some();
        let image_gpu = gpu.is_some_and(image_descriptor::supported_gpu);
        // SAFETY: The caller supplies the storage selected by the attribute.
        if let Some(status) = unsafe { write_image_2d_limit(attribute, image_gpu, value) } {
            return status;
        }
        if !gpu_only && cpu_rejects_amd_agent_info(attribute) {
            return INVALID_ARGUMENT;
        }
        let node = || cpu.map_or_else(|| platform::node_id(endpoint), |cpu| cpu.native_node);
        let pci = endpoint.and_then(|endpoint| endpoint.pci);
        let bdf = pci.map_or(0, |pci| (pci.bus << 8) | (pci.device << 3) | pci.function);
        // SAFETY: Each arm writes the public value type for the attribute.
        unsafe {
            match attribute {
                AGENT_INFO_NAME => write_bytes(value, name.as_bytes(), 64),
                AGENT_INFO_VENDOR_NAME => {
                    write_bytes(value, if gpu_only { b"AMD" } else { b"CPU" }, 64)
                }
                AGENT_INFO_FEATURE => write_value(
                    value,
                    if gpu_only {
                        AGENT_FEATURE_KERNEL_DISPATCH
                    } else {
                        0_u32
                    },
                ),
                AGENT_INFO_MACHINE_MODEL => write_value(value, 1_u32),
                AGENT_INFO_PROFILE => {
                    write_value(value, if gpu_only { PROFILE_BASE } else { PROFILE_FULL })
                }
                AGENT_INFO_DEFAULT_FLOAT_ROUNDING_MODE => write_value(value, 2_u32),
                AGENT_INFO_BASE_PROFILE_DEFAULT_FLOAT_ROUNDING_MODES => {
                    write_value(value, (1_u32 << 1) | (1_u32 << 2))
                }
                AGENT_INFO_FAST_F16_OPERATION => write_value(value, gpu_only),
                AGENT_INFO_WAVEFRONT_SIZE => {
                    write_value(value, gpu.map_or(0, |info| info.wavefront_size))
                }
                AGENT_INFO_WORKGROUP_MAX_DIM => write_value(
                    value,
                    if gpu_only {
                        [1024_u16, 1024, 1024]
                    } else {
                        [0_u16; 3]
                    },
                ),
                AGENT_INFO_WORKGROUP_MAX_SIZE => {
                    write_value(value, if gpu_only { 1024 } else { 0 })
                }
                AGENT_INFO_GRID_MAX_DIM => write_value(
                    value,
                    if gpu_only {
                        HsaDim3 {
                            x: u32::MAX,
                            y: u16::MAX.into(),
                            z: u16::MAX.into(),
                        }
                    } else {
                        HsaDim3 { x: 0, y: 0, z: 0 }
                    },
                ),
                AGENT_INFO_GRID_MAX_SIZE => write_value(value, if gpu_only { u32::MAX } else { 0 }),
                AGENT_INFO_FBARRIER_MAX_SIZE => {
                    write_value(value, if gpu_only { 32_u32 } else { 0 })
                }
                AGENT_INFO_QUEUES_MAX => write_value(value, if gpu_only { 128_u32 } else { 0 }),
                AGENT_INFO_QUEUE_MIN_SIZE => write_value(
                    value,
                    gpu.and_then(crate::queue::aql_queue_limits)
                        .map_or(0, |limits| limits.0),
                ),
                AGENT_INFO_QUEUE_MAX_SIZE => write_value(
                    value,
                    gpu.and_then(crate::queue::aql_queue_limits)
                        .map_or(0, |limits| limits.1),
                ),
                AGENT_INFO_QUEUE_TYPE => write_value(
                    value,
                    if gpu.is_none_or(|info| {
                        info.queues
                            .aql
                            .is_some_and(|controls| controls.multiple_producers)
                    }) {
                        QUEUE_TYPE_MULTI
                    } else {
                        QUEUE_TYPE_SINGLE
                    },
                ),
                AGENT_INFO_NODE => write_value(value, node()),
                AGENT_INFO_DEVICE => {
                    write_value(value, if gpu_only { DEVICE_GPU } else { DEVICE_CPU })
                }
                AGENT_INFO_CACHE_SIZE => write_value(value, agents.agent_cache_sizes(agent)),
                AGENT_INFO_ISA => write_value(
                    value,
                    gpu_index.map_or(HsaIsa { handle: 0 }, |index| isa_handle(index, 0)),
                ),
                AGENT_INFO_EXTENSIONS => write_value(
                    value,
                    if gpu_only {
                        extension_mask(
                            image_gpu,
                            device_agent.is_some_and(|device| device.pc_sampling_supported),
                        )
                    } else {
                        [0; 128]
                    },
                ),
                AGENT_INFO_VERSION_MAJOR | AGENT_INFO_VERSION_MINOR => write_value(value, 1_u16),
                AMD_AGENT_INFO_CHIP_ID => write_value(value, pci.map_or(0, |info| info.device_id)),
                AMD_AGENT_INFO_CACHELINE_SIZE => write_value(
                    value,
                    endpoint.map_or(64, |endpoint| {
                        agents
                            .topology
                            .caches_for_endpoint(endpoint)
                            .filter(|cache| cache.level == 2)
                            .filter_map(|cache| cache.line_size_bytes)
                            .find(|line| *line != 0)
                            .unwrap_or(256)
                    }),
                ),
                AMD_AGENT_INFO_COMPUTE_UNIT_COUNT
                | AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT => write_value(
                    value,
                    gpu.map_or(cpu.map_or(0, |cpu| cpu.compute_units), |info| {
                        info.compute_unit_count
                    }),
                ),
                AMD_AGENT_INFO_MAX_CLOCK_FREQUENCY => write_value(
                    value,
                    gpu.map_or(cpu.map_or(0, |cpu| cpu.maximum_clock_mhz), |info| {
                        info.maximum_engine_clock_mhz
                    }),
                ),
                AMD_AGENT_INFO_DRIVER_NODE_ID => write_value(value, node()),
                AMD_AGENT_INFO_MAX_ADDRESS_WATCH_POINTS => write_value(
                    value,
                    gpu.map_or(1, |info| info.maximum_address_watch_point_count),
                ),
                AMD_AGENT_INFO_BDFID => write_value(value, bdf),
                AMD_AGENT_INFO_MEMORY_WIDTH => {
                    write_value(value, gpu.map_or(0, |info| info.memory_bus_width_bits))
                }
                AMD_AGENT_INFO_MEMORY_MAX_FREQUENCY => {
                    write_value(value, gpu.map_or(0, |info| info.maximum_memory_clock_mhz))
                }
                AMD_AGENT_INFO_PRODUCT_NAME => write_bytes(
                    value,
                    device_agent
                        .map_or(name, |device| device.product_name())
                        .as_bytes(),
                    64,
                ),
                AMD_AGENT_INFO_MAX_WAVES_PER_CU => write_value(
                    value,
                    gpu.map_or(0, |info| info.maximum_wave_count_per_compute_unit),
                ),
                AMD_AGENT_INFO_NUM_SIMDS_PER_CU => write_value(
                    value,
                    gpu.map_or(0, |info| info.simd_count_per_compute_unit),
                ),
                AMD_AGENT_INFO_NUM_SHADER_ENGINES => write_value(
                    value,
                    gpu.map_or(0, |info| {
                        info.shader_engine_count_per_xcc
                            .saturating_mul(info.xcc_count)
                    }),
                ),
                AMD_AGENT_INFO_NUM_SHADER_ARRAYS_PER_SE => write_value(
                    value,
                    gpu.map_or(0, |info| info.shader_array_count_per_engine),
                ),
                AMD_AGENT_INFO_HDP_FLUSH => write_value(
                    value,
                    device_agent.map_or([0; 2], |device| device.hdp_flush),
                ),
                AMD_AGENT_INFO_DOMAIN => write_value(value, pci.map_or(0, |info| info.domain)),
                AMD_AGENT_INFO_COOPERATIVE_QUEUES => write_value(
                    value,
                    gpu.and_then(crate::queue::cooperative_queue_size).is_some(),
                ),
                AMD_AGENT_INFO_UUID => {
                    let uuid = agent_uuid(gpu);
                    write_bytes(value, uuid.as_bytes(), 21)
                }
                AMD_AGENT_INFO_ASIC_REVISION => {
                    write_value(value, gpu.map_or(0, |info| info.asic_revision))
                }
                AMD_AGENT_INFO_SVM_DIRECT_HOST_ACCESS => {
                    write_value(value, gpu.is_none_or(|info| info.coherent_host_access))
                }
                AMD_AGENT_INFO_TIMESTAMP_FREQUENCY => write_value(
                    value,
                    device_agent.map_or(1_000_000_000, crate::agent::Gpu::timestamp_frequency_hz),
                ),
                AMD_AGENT_INFO_ASIC_FAMILY_ID => write_value(
                    value,
                    device_agent.map_or(0, crate::agent::Gpu::asic_family_id),
                ),
                AMD_AGENT_INFO_UCODE_VERSION => write_value(
                    value,
                    gpu.map_or(0, |info| info.packet_processor_firmware_version),
                ),
                AMD_AGENT_INFO_SDMA_UCODE_VERSION => {
                    write_value(value, gpu.map_or(0, |info| info.sdma_firmware_version))
                }
                AMD_AGENT_INFO_NUM_SDMA_ENG => {
                    write_value(value, gpu.map_or(0, |info| info.queues.sdma_engine_count))
                }
                AMD_AGENT_INFO_NUM_SDMA_XGMI_ENG => {
                    write_value(value, gpu.map_or(0, |info| info.sdma_xgmi_engine_count))
                }
                AMD_AGENT_INFO_IOMMU_SUPPORT => write_value(
                    value,
                    u32::from(gpu.is_some_and(|info| info.iommu_v2_supported)),
                ),
                AMD_AGENT_INFO_DRIVER_UID => write_value(value, platform::driver_uid(endpoint)),
                AMD_AGENT_INFO_MAX_DATA_PREFETCH_REGIONS => write_value(
                    value,
                    if gpu.is_some_and(|info| info.gfx_major == 12 && info.gfx_minor == 5) {
                        2_u32
                    } else {
                        0_u32
                    },
                ),
                AMD_AGENT_INFO_NUM_XCC => write_value(value, gpu.map_or(0, |info| info.xcc_count)),
                AMD_AGENT_INFO_NEAREST_CPU => write_value(
                    value,
                    endpoint.map_or(HsaAgent { handle: 0 }, |endpoint| {
                        agents.nearest_cpu_agent(endpoint)
                    }),
                ),
                AMD_AGENT_INFO_MEMORY_PROPERTIES => {
                    let mut bits = [0_u8; 8];
                    // The public property has value 1 and is a bit index.
                    if endpoint.is_some_and(|endpoint| endpoint.local_memory_bytes == 0) {
                        bits[0] |= 1 << 1;
                    }
                    write_value(value, bits)
                }
                AMD_AGENT_INFO_SCRATCH_LIMIT_MAX => write_value(
                    value,
                    gpu.map_or(0, rocddi::topology::GpuInfo::maximum_scratch_aperture_bytes),
                ),
                AMD_AGENT_INFO_CLOCK_COUNTERS => write_value(
                    value,
                    HsaAmdClockCounters {
                        gpu_clock_counter: 0,
                        cpu_clock_counter: 0,
                        system_clock_counter: 0,
                        system_clock_frequency: 0,
                    },
                ),
                AMD_AGENT_INFO_PM4_EMULATION => write_value(value, false),
                AMD_AGENT_INFO_LUID if gpu_only => write_value(value, HsaLuid::default()),
                AMD_AGENT_INFO_HOST_ALLOC_DMABUF_SUPPORTED => {
                    write_value(value, host_alloc_dmabuf_supported(agents.gpus.len()))
                }
                AMD_AGENT_INFO_REQUEST_PERSISTING_L2_CACHE_SIZE => {
                    let Some(state) =
                        device_agent.map(|device| device.persisting_l2_cache_size.clone())
                    else {
                        return INVALID_ARGUMENT;
                    };
                    drop(guard);
                    let requested = match state.lock() {
                        Ok(requested) => *requested,
                        Err(_) => return ERROR,
                    };
                    write_value(value, requested)
                }
                AMD_AGENT_INFO_MAX_PERSISTING_L2_CACHE_SIZE => write_value(
                    value,
                    gpu.map_or(0, |info| info.persisting_l2_cache_size_max as usize),
                ),
                AMD_AGENT_INFO_PCIE_STORES_NEED_FLUSH => {
                    write_value(value, gpu_only && !host_xgmi_atomics())
                }
                AMD_AGENT_INFO_HOST_ATOMICS_SUPPORTED => write_value(value, host_xgmi_atomics()),
                AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS => write_value(
                    value,
                    gpu_index.map_or(0, |index| {
                        crate::memory::copy_svm::async_copy::broadcast_limit(runtime, index)
                    }),
                ),
                AMD_AGENT_INFO_SCRATCH_LIMIT_CURRENT => {
                    let Some(device) = device_agent else {
                        return INVALID_AGENT;
                    };
                    let policy = &device.scratch;
                    write_value(
                        value,
                        if policy.asynchronous {
                            policy
                                .async_limit
                                .load(std::sync::atomic::Ordering::Acquire)
                        } else {
                            0
                        },
                    )
                }
                AMD_AGENT_INFO_CUID => write_value(value, [0_u8; 16]),
                AMD_AGENT_INFO_KERNEL_CLUSTER_MAX_DIM | AMD_AGENT_INFO_KERNEL_WG_MAX_DIM
                    if gpu_only =>
                {
                    write_value(value, KERNEL_CLUSTER_MAX_DIM)
                }
                AMD_AGENT_INFO_KERNEL_WG_MAX_SIZE | AMD_AGENT_INFO_KERNEL_CLUSTER_MAX_SIZE
                    if gpu_only =>
                {
                    write_value(value, KERNEL_CLUSTER_MAX_SIZE)
                }
                AMD_AGENT_INFO_CLUSTER_MAX_DIM if gpu_only => {
                    write_value(value, cluster_max_dim(gpu))
                }
                AMD_AGENT_INFO_CLUSTER_MAX_SIZE if gpu_only => {
                    write_value(value, cluster_max_dim(gpu).x)
                }
                EXT_AGENT_INFO_IMAGE_1D_MAX_ELEMENTS | EXT_AGENT_INFO_IMAGE_1DA_MAX_ELEMENTS => {
                    write_value(value, if image_gpu { 16_384_u32 } else { 0 })
                }
                EXT_AGENT_INFO_IMAGE_1DB_MAX_ELEMENTS => write_value(
                    value,
                    if image_gpu {
                        image_descriptor::BUFFER_MAX_ELEMENTS
                    } else {
                        0
                    },
                ),
                EXT_AGENT_INFO_IMAGE_3D_MAX_ELEMENTS => write_value(
                    value,
                    if image_gpu {
                        [16_384_u32, 16_384, 8_192]
                    } else {
                        [0; 3]
                    },
                ),
                EXT_AGENT_INFO_IMAGE_ARRAY_MAX_LAYERS => {
                    write_value(value, if image_gpu { 8_192_u32 } else { 0 })
                }
                EXT_AGENT_INFO_MAX_IMAGE_RD_HANDLES => {
                    write_value(value, if image_gpu { 128_u32 } else { 0 })
                }
                EXT_AGENT_INFO_MAX_IMAGE_RORW_HANDLES => {
                    write_value(value, if image_gpu { 64_u32 } else { 0 })
                }
                EXT_AGENT_INFO_MAX_SAMPLER_HANDLERS => {
                    write_value(value, if image_gpu { 16_u32 } else { 0 })
                }
                EXT_AGENT_INFO_IMAGE_LINEAR_ROW_PITCH_ALIGNMENT => write_value(
                    value,
                    gpu.filter(|_| image_gpu)
                        .and_then(image_descriptor::Generation::from_gpu)
                        .map_or(0, image_descriptor::row_pitch_alignment),
                ),
                EXT_AGENT_INFO_IMAGE_SUPPORT => write_value(value, image_gpu),
                _ => INVALID_ARGUMENT,
            }
        }
    })
}

/// Writes the common 2D geometry limits using `ROCr`'s `uint32_t[2]` ABI.
/// The header describes `size_t[2]`, but `ROCr` and existing consumers use two
/// 32-bit values. Writing wider elements corrupts those callers' output storage.
///
/// # Safety
/// For a recognized attribute, `value` must address two writable `uint32_t` values.
unsafe fn write_image_2d_limit(
    attribute: u32,
    image_gpu: bool,
    value: *mut c_void,
) -> Option<Status> {
    let limits = match attribute {
        EXT_AGENT_INFO_IMAGE_2D_MAX_ELEMENTS
        | EXT_AGENT_INFO_IMAGE_2DA_MAX_ELEMENTS
        | EXT_AGENT_INFO_IMAGE_2DDEPTH_MAX_ELEMENTS
        | EXT_AGENT_INFO_IMAGE_2DADEPTH_MAX_ELEMENTS => {
            if image_gpu {
                [16_384_u32; 2]
            } else {
                [0; 2]
            }
        }
        _ => return None,
    };
    // SAFETY: The selected attribute's caller supplies its writable output.
    Some(unsafe { write_value(value, limits) })
}

/// # Safety
/// A non-null `value` must point to readable, aligned `size_t` storage.
#[cfg_attr(
    all(hsa_tool_dispatch, not(test)),
    unsafe(export_name = "__hsa_impl_hsa_amd_agent_set_attribute")
)]
#[cfg_attr(any(not(hsa_tool_dispatch), test), unsafe(no_mangle))]
pub unsafe extern "C" fn hsa_amd_agent_set_attribute(
    agent: HsaAgent,
    attribute: u32,
    value: *mut c_void,
) -> Status {
    boundary(|| {
        let (device, maximum, state, _inflight) = {
            let guard = match lock() {
                Ok(guard) => guard,
                Err(status) => return status,
            };
            let Some(runtime) = guard.as_ref() else {
                return NOT_INITIALIZED;
            };
            if value.is_null() {
                return INVALID_ARGUMENT;
            }
            let Some(index) = runtime.agents.gpu_index(agent) else {
                return INVALID_AGENT;
            };
            if attribute != AMD_AGENT_ATTRIBUTE_REQUEST_PERSISTING_L2_CACHE_SIZE {
                return INVALID_ARGUMENT;
            }
            let Some(token) = runtime.control.inflight.enter() else {
                return OUT_OF_RESOURCES;
            };
            let gpu = &runtime.agents.gpus[index];
            (
                gpu.device.clone(),
                gpu.info().persisting_l2_cache_size_max,
                gpu.persisting_l2_cache_size.clone(),
                token,
            )
        };
        // SAFETY: The HSA caller supplies aligned, readable size_t storage.
        let requested = unsafe { value.cast::<usize>().read() };
        let Ok(native_size) = u32::try_from(requested) else {
            return INVALID_ARGUMENT;
        };
        if native_size > maximum {
            return INVALID_ARGUMENT;
        }
        let mut current = match state.lock() {
            Ok(current) => current,
            Err(_) => return ERROR,
        };
        let gpu = match device.gpu() {
            Ok(gpu) => gpu,
            Err(error) => return map_error(error),
        };
        if let Err(error) = gpu.set_persisting_l2_cache_size(native_size) {
            return if error.kind() == rocddi::ErrorKind::Unsupported {
                NOT_SUPPORTED
            } else {
                map_error(error)
            };
        }
        *current = requested;
        SUCCESS
    })
}

/// # Safety
/// Any non-null `mask` must address writable `u16` storage.
#[cfg_attr(
    all(hsa_tool_dispatch, not(test)),
    unsafe(export_name = "__hsa_impl_hsa_agent_get_exception_policies")
)]
#[cfg_attr(any(not(hsa_tool_dispatch), test), unsafe(no_mangle))]
pub unsafe extern "C" fn hsa_agent_get_exception_policies(
    agent: HsaAgent,
    profile: u32,
    mask: *mut u16,
) -> Status {
    boundary(|| {
        if mask.is_null() || !matches!(profile, PROFILE_BASE | PROFILE_FULL) {
            return INVALID_ARGUMENT;
        }
        let guard = match lock() {
            Ok(guard) => guard,
            Err(status) => return status,
        };
        let Some(runtime) = guard.as_ref() else {
            return NOT_INITIALIZED;
        };
        if !runtime.agents.is_agent(agent) {
            return INVALID_AGENT;
        }
        // SAFETY: The caller supplied writable output storage.
        unsafe { mask.write(0) };
        SUCCESS
    })
}

/// # Safety
/// Any non-null `result` must address writable `bool` storage.
#[cfg_attr(
    all(hsa_tool_dispatch, not(test)),
    unsafe(export_name = "__hsa_impl_hsa_agent_extension_supported")
)]
#[cfg_attr(any(not(hsa_tool_dispatch), test), unsafe(no_mangle))]
pub unsafe extern "C" fn hsa_agent_extension_supported(
    extension: u16,
    agent: HsaAgent,
    version_major: u16,
    version_minor: u16,
    result: *mut bool,
) -> Status {
    boundary(|| {
        let guard = match lock() {
            Ok(guard) => guard,
            Err(status) => return status,
        };
        let Some(runtime) = guard.as_ref() else {
            return NOT_INITIALIZED;
        };
        if !valid_extension(extension) || result.is_null() {
            return INVALID_ARGUMENT;
        }
        // ROCr clears the result before validating the agent handle.
        unsafe { result.write(false) };
        if !runtime.agents.is_agent(agent) {
            return INVALID_AGENT;
        }
        let gpu_index = runtime.agents.gpu_index(agent);
        let supported_gpu = gpu_index.is_some_and(|index| match extension {
            EXTENSION_IMAGES => image_descriptor::supported_gpu(&runtime.agents.gpus[index].info()),
            EXTENSION_AMD_PC_SAMPLING => runtime.agents.gpus[index].pc_sampling_supported,
            _ => true,
        });
        let supported = legacy_agent_extension_supported(
            extension,
            supported_gpu,
            version_major,
            version_minor,
        );
        // SAFETY: The caller supplied writable output storage.
        unsafe { result.write(supported) };
        SUCCESS
    })
}

/// # Safety
/// Any non-null `version_minor` and `result` must address writable `u16` and
/// `bool` storage.
#[cfg_attr(
    all(hsa_tool_dispatch, not(test)),
    unsafe(export_name = "__hsa_impl_hsa_agent_major_extension_supported")
)]
#[cfg_attr(any(not(hsa_tool_dispatch), test), unsafe(no_mangle))]
pub unsafe extern "C" fn hsa_agent_major_extension_supported(
    extension: u16,
    agent: HsaAgent,
    version_major: u16,
    version_minor: *mut u16,
    result: *mut bool,
) -> Status {
    boundary(|| {
        let guard = match lock() {
            Ok(guard) => guard,
            Err(status) => return status,
        };
        let Some(runtime) = guard.as_ref() else {
            return NOT_INITIALIZED;
        };
        if !valid_extension(extension) || version_minor.is_null() || result.is_null() {
            return INVALID_ARGUMENT;
        }
        // ROCr clears the result before validating the agent handle.
        unsafe { result.write(false) };
        if !runtime.agents.is_agent(agent) {
            return INVALID_AGENT;
        }
        let gpu_index = runtime.agents.gpu_index(agent);
        let supported_gpu = gpu_index.is_some_and(|index| match extension {
            EXTENSION_IMAGES => image_descriptor::supported_gpu(&runtime.agents.gpus[index].info()),
            EXTENSION_AMD_PC_SAMPLING => runtime.agents.gpus[index].pc_sampling_supported,
            _ => true,
        });
        let supported = major_agent_extension_supported(extension, supported_gpu, version_major);
        // ROCr leaves version_minor untouched when the extension is unsupported.
        unsafe {
            if supported {
                version_minor.write(0);
            }
            result.write(supported);
        }
        SUCCESS
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn image_2d_limits_match_the_abi_and_supported_depth_extents() {
        #[repr(C)]
        struct GuardedLimits {
            before: u64,
            values: [u32; 2],
            after: u64,
        }

        for (attribute, geometry) in [
            (EXT_AGENT_INFO_IMAGE_2D_MAX_ELEMENTS, 1),
            (EXT_AGENT_INFO_IMAGE_2DA_MAX_ELEMENTS, 4),
            (EXT_AGENT_INFO_IMAGE_2DDEPTH_MAX_ELEMENTS, 6),
            (EXT_AGENT_INFO_IMAGE_2DADEPTH_MAX_ELEMENTS, 7),
        ] {
            for supported in [false, true] {
                let mut storage = GuardedLimits {
                    before: u64::MAX,
                    values: [u32::MAX; 2],
                    after: u64::MAX,
                };
                let storage_ptr = &raw mut storage;
                // SAFETY: The two entries have ROCr's output type. The trailing
                // guard also contains an erroneous wider write within this object.
                assert_eq!(
                    unsafe {
                        write_image_2d_limit(
                            attribute,
                            supported,
                            storage_ptr
                                .byte_add(std::mem::offset_of!(GuardedLimits, values))
                                .cast(),
                        )
                    },
                    Some(SUCCESS)
                );
                let expected = if supported { 16_384 } else { 0 };
                assert_eq!(storage.before, u64::MAX);
                assert_eq!(storage.values, [expected; 2]);
                assert_eq!(storage.after, u64::MAX);
                if !supported || geometry < 6 {
                    continue;
                }
                for channel_type in [3, 15] {
                    let image_format = HsaExtImageFormat {
                        channel_order: 18,
                        channel_type,
                    };
                    assert_eq!(
                        image_descriptor::access_capabilities(geometry, image_format),
                        3
                    );
                    let format = image_descriptor::format(image_format).unwrap();
                    let descriptor = HsaExtImageDescriptor {
                        geometry,
                        width: storage.values[0] as usize,
                        height: storage.values[1] as usize,
                        depth: 0,
                        array_size: usize::from(geometry == 7),
                        format: image_format,
                    };
                    assert!(image_descriptor::layout(descriptor, format, 0, 0).is_ok());
                    for oversized in [
                        HsaExtImageDescriptor {
                            width: descriptor.width + 1,
                            ..descriptor
                        },
                        HsaExtImageDescriptor {
                            height: descriptor.height + 1,
                            ..descriptor
                        },
                    ] {
                        assert!(matches!(
                            image_descriptor::layout(oversized, format, 0, 0),
                            Err(IMAGE_SIZE_UNSUPPORTED)
                        ));
                    }
                }
            }
        }
    }
}
