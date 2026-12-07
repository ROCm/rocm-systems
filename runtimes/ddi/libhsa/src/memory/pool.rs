// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! HSA pool, region, and cache projections over rocddi topology.

use super::*;

/// KFD has no physical-contiguity guarantee for system memory. Its VRAM
/// request is best effort, with no confirmation of the resulting layout.
pub(super) fn checked_allocation_flags(flags: u64) -> Result<u32, Status> {
    let flags = u32::try_from(flags).map_err(|_| INVALID_ARGUMENT)?;
    if flags & !ALLOC_FLAGS != 0 {
        return Err(INVALID_ARGUMENT);
    }
    if flags & ALLOC_CONTIGUOUS != 0 {
        return Err(INVALID_ALLOCATION);
    }
    Ok(flags)
}

/// Checks whether a memory pool handle names a host CPU pool.
pub(super) fn cpu_pool(pool: HsaMemoryPool) -> bool {
    cpu_pool_kind(pool).is_some()
}

/// Decodes the pool class while leaving session ownership to `HsaSession`.
pub(super) fn cpu_pool_kind(pool: HsaMemoryPool) -> Option<CpuPoolKind> {
    let offset = pool.handle.checked_sub(CPU_POOL_BASE)?;
    if pool.handle >= GPU_POOL_BASE {
        return None;
    }
    CpuPoolKind::from_slot(offset % POOL_HANDLE_STRIDE)
}

/// Maps a CPU pool handle to its native memory kind.
pub(super) fn cpu_pool_memory_kind(
    pool: HsaMemoryPool,
    lifetime: DriverContextLifetime,
    flags: u32,
) -> MemoryKind {
    if cpu_pool_kind(pool) == Some(CpuPoolKind::Kernarg)
        || lifetime == DriverContextLifetime::Session
    {
        MemoryKind::System
    } else {
        MemoryKind::OwnedHost {
            policy: cpu_pool_mapping_policy(pool, flags),
        }
    }
}

/// Chooses the host mapping policy for a CPU pool and flags.
pub(super) fn cpu_pool_mapping_policy(pool: HsaMemoryPool, flags: u32) -> HostMappingPolicy {
    if cpu_pool_kind(pool) == Some(CpuPoolKind::Kernarg) || flags & ALLOC_UNCACHED != 0 {
        HostMappingPolicy::Uncached
    } else if cpu_pool_kind(pool) == Some(CpuPoolKind::ExtendedFine) {
        HostMappingPolicy::Extended
    } else if cpu_pool_kind(pool) == Some(CpuPoolKind::Fine) || flags & ALLOC_PCIE != 0 {
        HostMappingPolicy::Fine
    } else {
        HostMappingPolicy::Coarse
    }
}

/// Combines pool flags with uncached and `PCIe` allocation properties.
pub(super) fn effective_global_flags(pool_flags: u32, uncached: bool, pcie: bool) -> u32 {
    if uncached {
        (pool_flags & !(POOL_FLAG_COARSE | POOL_FLAG_EXTENDED_FINE))
            | POOL_FLAG_FINE
            | POOL_FLAG_KERNARG
    } else if pcie {
        (pool_flags & !POOL_FLAG_COARSE) | POOL_FLAG_FINE
    } else {
        pool_flags
    }
}

/// Returns the owner and backing used by both public access queries.
pub(crate) fn pool_identity(
    runtime: &HsaSession,
    pool: HsaMemoryPool,
) -> Option<(HsaAgent, PoolStorage)> {
    if let Some((index, _)) = runtime.agents.decode_cpu_pool(pool) {
        return Some((
            HsaAgent {
                handle: CPU_AGENT + index as u64,
            },
            PoolStorage::System,
        ));
    }
    let (index, kind) = runtime.agents.decode_gpu_pool(pool)?;
    let owner = HsaAgent {
        handle: GPU_AGENT_BASE + index as u64,
    };
    let storage = match kind {
        GpuPoolKind::Group => PoolStorage::Group,
        GpuPoolKind::Fine => PoolStorage::LocalFine,
        GpuPoolKind::Coarse | GpuPoolKind::ExtendedFine => PoolStorage::LocalCoarse,
    };
    Some((owner, storage))
}

/// Returns the agent that owns a memory pool handle.
pub(crate) fn pool_owner(runtime: &HsaSession, pool: HsaMemoryPool) -> Option<HsaAgent> {
    pool_identity(runtime, pool).map(|(owner, _)| owner)
}

/// A pool is accessible by all if no exposed agent reports `NEVER_ALLOWED`.
/// This includes agents that need an explicit grant before use.
fn accessible_by_all(runtime: &HsaSession, pool: HsaMemoryPool) -> bool {
    let Some((owner, storage)) = pool_identity(runtime, pool) else {
        return false;
    };
    let cpus = (0..runtime.agents.cpus.len()).map(|index| CPU_AGENT + index as u64);
    let gpus = (0..runtime.agents.gpus.len()).map(|index| GPU_AGENT_BASE + index as u64);
    cpus.chain(gpus).all(|handle| {
        agent_pool_relationship(runtime, HsaAgent { handle }, owner, storage).0 != POOL_ACCESS_NEVER
    })
}

/// Returns the global flags advertised by a memory pool.
pub(super) fn pool_global_flags(runtime: &HsaSession, pool: HsaMemoryPool) -> Option<u32> {
    let flags = match runtime.agents.decode_cpu_pool(pool).map(|(_, kind)| kind) {
        Some(CpuPoolKind::Fine) => POOL_FLAG_FINE,
        Some(CpuPoolKind::ExtendedFine) => POOL_FLAG_EXTENDED_FINE,
        Some(CpuPoolKind::Kernarg) => POOL_FLAG_KERNARG | POOL_FLAG_FINE,
        Some(CpuPoolKind::Coarse) => POOL_FLAG_COARSE,
        _ => match runtime.agents.decode_gpu_pool(pool) {
            Some((_, GpuPoolKind::Coarse)) => POOL_FLAG_COARSE,
            Some((_, GpuPoolKind::Fine)) => POOL_FLAG_FINE,
            Some((_, GpuPoolKind::ExtendedFine)) => POOL_FLAG_EXTENDED_FINE,
            Some((_, GpuPoolKind::Group)) => 0,
            _ => return None,
        },
    };
    Some(flags)
}

/// Enumerates the native memory pools exposed by a GPU agent.
pub(super) fn gpu_agent_pools(
    index: usize,
    fine_grain: bool,
    extended: bool,
) -> Vec<HsaMemoryPool> {
    let mut pools = Vec::with_capacity(usize::from(fine_grain) + usize::from(extended) + 2);
    pools.push(crate::agent::Agents::gpu_pool(index, GpuPoolKind::Coarse));
    if extended {
        pools.push(crate::agent::Agents::gpu_pool(
            index,
            GpuPoolKind::ExtendedFine,
        ));
    }
    if fine_grain {
        pools.push(crate::agent::Agents::gpu_pool(index, GpuPoolKind::Fine));
    }
    pools.push(crate::agent::Agents::gpu_pool(index, GpuPoolKind::Group));
    pools
}

/// Backing and coherence class represented by one HSA memory pool.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PoolStorage {
    /// Host system memory.
    System,
    /// GPU local memory with coarse-grain coherence.
    LocalCoarse,
    /// GPU local memory with fine-grain coherence.
    LocalFine,
    /// Per-workgroup memory.
    Group,
}

/// Determines an agent’s access mode to a memory pool.
pub(super) fn pool_access(
    same_owner: bool,
    storage: PoolStorage,
    linked: bool,
    same_hive: bool,
) -> u32 {
    if same_owner {
        POOL_ACCESS_DEFAULT
    } else if matches!(storage, PoolStorage::Group) || !linked {
        POOL_ACCESS_NEVER
    } else {
        match storage {
            PoolStorage::System | PoolStorage::LocalCoarse => POOL_ACCESS_DISALLOWED,
            PoolStorage::LocalFine if same_hive => POOL_ACCESS_DISALLOWED,
            PoolStorage::LocalFine | PoolStorage::Group => POOL_ACCESS_NEVER,
        }
    }
}

/// A partial visible VRAM aperture can back individual KFD PUBLIC allocations.
/// KFD decides whether each requested allocation fits that host-mappable pool.
fn gpu_pool_has_host_aperture(runtime: &HsaSession, index: usize) -> bool {
    runtime.agents.gpus[index]
        .endpoint
        .host_visible_local_memory_bytes
        != 0
}

/// Queue and signal mechanisms that can address arbitrary VRAM need full BAR
/// visibility rather than a host-mappable subset.
fn gpu_pool_fully_host_visible(runtime: &HsaSession, index: usize) -> bool {
    let endpoint = &runtime.agents.gpus[index].endpoint;
    endpoint.local_memory_bytes != 0
        && endpoint.host_visible_local_memory_bytes >= endpoint.local_memory_bytes
}

#[derive(Clone, Copy)]
/// Host or device memory placement selected for signal batches.
pub(crate) enum SignalBatchPool {
    /// Host-visible signal storage allocated from a CPU pool.
    System,
    /// GPU-visible signal storage with the selected mapping policy.
    Device {
        /// Index of the GPU that owns the selected device pool.
        index: usize,
        /// Whether the selected pool requests extended coherent memory.
        extended: bool,
        /// Whether signal writes require an HDP flush.
        flush: bool,
    },
}

impl SignalBatchPool {
    /// Selects the owner, native cache policy, and host flush requirement.
    pub(crate) fn allocation(self, attributes: u64) -> (usize, MemoryKind, bool) {
        match self {
            Self::System => (0, MemoryKind::System, false),
            Self::Device {
                index,
                extended,
                flush,
            } => {
                let uncached = attributes & AMD_SIGNAL_UNCACHED != 0;
                let kind = MemoryKind::DeviceLocal {
                    host_visible: true,
                    coherent: extended || uncached,
                    extended_coherent: extended && !uncached,
                    uncached,
                    contiguous: false,
                };
                (index, kind, flush)
            }
        }
    }
}

/// Selects a host or device pool for allocating signal batches.
pub(crate) fn signal_batch_pool(
    runtime: &HsaSession,
    pool: HsaMemoryPool,
) -> Option<SignalBatchPool> {
    if matches!(
        runtime.agents.decode_cpu_pool(pool),
        Some((_, CpuPoolKind::Fine | CpuPoolKind::Kernarg))
    ) {
        return Some(SignalBatchPool::System);
    }
    let (index, kind) = runtime.agents.decode_gpu_pool(pool)?;
    let gpu = &runtime.agents.gpus[index];
    let extended = kind == GpuPoolKind::ExtendedFine
        && gpu.info().gfx_major == 9
        && matches!(gpu.info().gfx_minor, 4 | 5);
    let coarse =
        kind == GpuPoolKind::Coarse && gpu.info().gfx_major == 12 && gpu.info().gfx_minor >= 5;
    (gpu_pool_fully_host_visible(runtime, index) && (extended || coarse)).then_some(
        SignalBatchPool::Device {
            index,
            extended,
            flush: local_stores_need_flush(runtime, index),
        },
    )
}

/// A coherent host xGMI link bypasses the posted `PCIe` store protocol.
pub(super) fn local_stores_need_flush(runtime: &HsaSession, index: usize) -> bool {
    !runtime
        .agents
        .route_from_nearest_cpu(index)
        .is_some_and(|link| {
            link.kind == MemoryLinkType::Xgmi && link.coherent_support && link.atomic_support_64bit
        })
}

/// Checks DMA-BUF support for `PCIe` memory on a GPU.
pub(crate) fn gpu_pcie_dmabuf_supported(runtime: &HsaSession, index: usize) -> bool {
    // Full VRAM visibility supplies a large BAR. A CPU-to-GPU XGMI link is
    // the other route that can satisfy a requested PCIe DMA-BUF mapping.
    gpu_pool_fully_host_visible(runtime, index)
        || runtime
            .agents
            .route_from_nearest_cpu(index)
            .is_some_and(|link| link.kind == MemoryLinkType::Xgmi)
}

/// Apply the same local placement and cache policy to pool and VMM allocations.
pub(crate) fn gpu_pool_memory_kind(
    pool_kind: GpuPoolKind,
    host_visible: bool,
    flags: u32,
) -> MemoryKind {
    let uncached = flags & ALLOC_UNCACHED != 0;
    MemoryKind::DeviceLocal {
        host_visible,
        coherent: matches!(pool_kind, GpuPoolKind::Fine | GpuPoolKind::ExtendedFine)
            || uncached
            || flags & ALLOC_PCIE != 0,
        extended_coherent: pool_kind == GpuPoolKind::ExtendedFine && !uncached,
        uncached,
        contiguous: false,
    }
}

/// Allocation properties independent of individual virtual mappings.
pub(super) fn allocation_properties(pool_flags: u32, flags: u32) -> u32 {
    let mut properties = 0;
    if flags & ALLOC_EXECUTABLE != 0 {
        properties |= POINTER_ALLOC_EXECUTABLE;
    }
    if pool_flags & POOL_FLAG_FINE != 0 && flags & ALLOC_UNCACHED == 0 {
        properties |= POINTER_ALLOC_ATOMIC_FULL;
    } else if flags & ALLOC_PCIE != 0 {
        properties |= POINTER_ALLOC_ATOMIC_PARTIAL;
    }
    properties
}

/// Builds an agent-to-pool access and link description.
pub(crate) fn agent_pool_relationship(
    runtime: &HsaSession,
    agent: HsaAgent,
    owner: HsaAgent,
    storage: PoolStorage,
) -> (u32, Option<MemoryLinkInfo>) {
    let same = owner == agent;
    let requester_gpu = runtime.agents.gpu_index(agent);
    let owner_gpu = runtime.agents.gpu_index(owner);
    let native_node = |agent: HsaAgent| {
        runtime
            .agents
            .cpu_index(agent)
            .and_then(|index| runtime.agents.cpus[index].node)
            .or_else(|| {
                runtime.agents.gpu_index(agent).and_then(|index| {
                    runtime
                        .agents
                        .topology
                        .native_nodes_for_endpoint(&runtime.agents.gpus[index].endpoint)
                        .next()
                        .map(|node| node.id)
                })
            })
    };
    let requester_node = native_node(agent);
    let owner_node = native_node(owner);
    let same_hive = match (requester_gpu, owner_gpu) {
        (Some(requester), Some(owner)) => {
            runtime.agents.gpus[requester].info().hive_id
                == runtime.agents.gpus[owner].info().hive_id
        }
        (None, Some(owner)) => runtime.agents.gpus[owner].info().hive_id == 0,
        _ => false,
    };
    let link = requester_node
        .zip(owner_node)
        .and_then(|(from, to)| runtime.agents.topology.route_between_nodes(from, to));
    let same_node = requester_node.is_some() && requester_node == owner_node;
    let linked = same
        || same_node
        || match (requester_gpu, owner_gpu) {
            (Some(requester), Some(owner))
                if matches!(storage, PoolStorage::LocalCoarse | PoolStorage::LocalFine) =>
            {
                runtime.native_session().is_some_and(|session| {
                    session.can_access_local_memory(
                        &runtime.agents.gpus[requester].endpoint,
                        &runtime.agents.gpus[owner].endpoint,
                    )
                })
            }
            _ => link.is_some_and(|link| link.hop_count() != 0),
        };
    let cpu_cannot_access_local = runtime.agents.is_cpu_agent(agent)
        && owner_gpu.is_some_and(|index| !gpu_pool_has_host_aperture(runtime, index))
        && matches!(storage, PoolStorage::LocalCoarse | PoolStorage::LocalFine);
    let access = if cpu_cannot_access_local {
        POOL_ACCESS_NEVER
    } else if runtime.agents.is_cpu_agent(agent) && storage == PoolStorage::System && linked {
        POOL_ACCESS_DEFAULT
    } else {
        pool_access(same, storage, linked, same_hive)
    };
    (access, link)
}

/// Converts native memory-link metadata to the HSA link record.
pub(crate) fn pool_link_info(link: MemoryLinkInfo) -> PoolLinkInfo {
    PoolLinkInfo {
        min_latency: link.minimum_latency,
        max_latency: link.maximum_latency,
        min_bandwidth: link.minimum_bandwidth,
        max_bandwidth: link.maximum_bandwidth,
        atomic_support_32bit: link.atomic_support_32bit,
        atomic_support_64bit: link.atomic_support_64bit,
        coherent_support: link.coherent_support,
        link_type: hsa_link_type(link.kind),
        numa_distance: link.numa_distance,
    }
}

/// Maps a native memory link kind to its HSA ABI value.
pub(super) const fn hsa_link_type(kind: MemoryLinkType) -> u32 {
    match kind {
        MemoryLinkType::HyperTransport | MemoryLinkType::Unknown => 0,
        MemoryLinkType::Qpi => 1,
        MemoryLinkType::Pcie => 2,
        MemoryLinkType::Infiniband => 3,
        MemoryLinkType::Xgmi => 4,
    }
}

/// Enumerates the memory pools visible to an HSA agent.
pub(crate) fn agent_pools(
    runtime: &HsaSession,
    agent: HsaAgent,
) -> Result<Vec<HsaMemoryPool>, Status> {
    if let Some(index) = runtime.agents.cpu_index(agent) {
        Ok(CpuPoolKind::ALL
            .into_iter()
            .filter(|kind| *kind != CpuPoolKind::Coarse || !runtime.agents.cpus[index].apu)
            .map(|kind| crate::agent::Agents::cpu_pool(index, kind))
            .collect())
    } else if let Some(index) = runtime.agents.gpu_index(agent) {
        let gpu = &runtime.agents.gpus[index];
        let mut pools = gpu_agent_pools(
            index,
            gpu.fine_grain_pool,
            !(gpu.info().gfx_major == 12 && gpu.info().gfx_minor == 0),
        );
        pools.retain(|pool| runtime.agents.decode_gpu_pool(*pool).is_some());
        Ok(pools)
    } else {
        Err(INVALID_AGENT)
    }
}

/// Enumerates the memory regions visible to an HSA agent.
pub(crate) fn agent_regions(
    runtime: &HsaSession,
    agent: HsaAgent,
) -> Result<Vec<HsaMemoryPool>, Status> {
    if !runtime.agents.is_cpu_agent(agent) && runtime.agents.gpu_index(agent).is_none() {
        return Err(INVALID_AGENT);
    }
    let mut regions = if runtime.agents.is_cpu_agent(agent) {
        Vec::new()
    } else {
        agent_pools(runtime, agent)?
    };
    for cpu_index in 0..runtime.agents.cpus.len() {
        regions.extend(agent_pools(
            runtime,
            HsaAgent {
                handle: CPU_AGENT + cpu_index as u64,
            },
        )?);
    }
    Ok(regions)
}

/// Regions and pools share handles but expose different allocation limits.
#[derive(Clone, Copy)]
pub(crate) enum AllocationApi {
    /// Core HSA limits apply to one region at a time.
    Region,
    /// AMD pools advertise aggregate allocation limits.
    Pool,
}

impl AllocationApi {
    /// Reports a bad handle in the caller’s namespace.
    pub(super) const fn invalid_handle(self) -> Status {
        match self {
            Self::Region => INVALID_REGION,
            Self::Pool => INVALID_MEMORY_POOL,
        }
    }

    /// Bounds a whole-page host request by its region or by the aggregate bank limit.
    pub(super) const fn system_maximum(
        self,
        region: usize,
        aggregate: usize,
        page: usize,
    ) -> usize {
        match self {
            Self::Region => region & !(page - 1),
            Self::Pool => aggregate,
        }
    }

    /// Returns the applicable local memory or per-workgroup dispatch limit.
    pub(super) const fn gpu_maximum(self, kind: GpuPoolKind, bytes: usize, page: usize) -> usize {
        match (self, kind) {
            // Core HSA describes the dispatch's per-workgroup LDS limit.
            // Neither allocation API accepts runtime requests for group storage.
            (Self::Region, GpuPoolKind::Group) => bytes,
            (Self::Pool, GpuPoolKind::Group) => 0,
            _ => bytes & !(page - 1),
        }
    }
}

/// Writes a requested pool attribute to the caller’s output.
pub(crate) unsafe fn memory_pool_get_info(
    runtime: &HsaSession,
    pool: HsaMemoryPool,
    attribute: u32,
    value: *mut c_void,
    api: AllocationApi,
) -> Status {
    let cpu_pool = runtime.agents.decode_cpu_pool(pool);
    let gpu_pool = runtime.agents.decode_gpu_pool(pool);
    if cpu_pool.is_none() && gpu_pool.is_none() {
        return api.invalid_handle();
    }
    let group = matches!(gpu_pool, Some((_, GpuPoolKind::Group)));
    // CPU agents describe host topology. Even system pool allocations need
    // a native GPU provider, independently of host-backed signal storage.
    let allocatable = !group && !runtime.agents.gpus.is_empty();
    let flags = pool_global_flags(runtime, pool).unwrap_or(0);
    let page = runtime.agents.host_page_size;
    let size = if let Some((index, kind)) = gpu_pool {
        runtime.agents.gpu_pool_size(index, kind)
    } else if let Some((index, _)) = cpu_pool {
        runtime.agents.cpus[index].memory_bytes
    } else {
        return api.invalid_handle();
    };
    // SAFETY: Each arm writes the public value type for the attribute.
    unsafe {
        match attribute {
            POOL_INFO_SEGMENT => {
                value
                    .cast::<u32>()
                    .write(if group { SEGMENT_GROUP } else { SEGMENT_GLOBAL })
            }
            POOL_INFO_GLOBAL_FLAGS => value.cast::<u32>().write(flags),
            POOL_INFO_SIZE => value.cast::<usize>().write(size),
            POOL_INFO_ALLOC_MAX_SIZE => {
                value
                    .cast::<usize>()
                    .write(if let Some((_, kind)) = gpu_pool {
                        api.gpu_maximum(kind, size, page)
                    } else if allocatable {
                        api.system_maximum(size, runtime.agents.system_alloc_max_bytes, page)
                    } else {
                        0
                    })
            }
            POOL_INFO_RUNTIME_ALLOC_ALLOWED => value.cast::<bool>().write(allocatable),
            POOL_INFO_RUNTIME_ALLOC_GRANULE | POOL_INFO_RUNTIME_ALLOC_ALIGNMENT => value
                .cast::<usize>()
                .write(if allocatable { page } else { 0 }),
            POOL_INFO_RUNTIME_ALLOC_REC_GRANULE => value.cast::<usize>().write(if !allocatable {
                0
            } else if gpu_pool.is_some() && !runtime.config.disable_fragment_allocator {
                2 * 1024 * 1024
            } else {
                page
            }),
            POOL_INFO_ACCESSIBLE_BY_ALL => {
                value.cast::<bool>().write(accessible_by_all(runtime, pool))
            }
            POOL_INFO_SIGNAL_CAPABLE => value
                .cast::<bool>()
                .write(signal_batch_pool(runtime, pool).is_some()),
            POOL_INFO_LOCATION => {
                if group {
                    return INVALID_ARGUMENT;
                }
                value.cast::<u32>().write(u32::from(cpu_pool.is_none()));
            }
            _ => return INVALID_ARGUMENT,
        }
    }
    SUCCESS
}
