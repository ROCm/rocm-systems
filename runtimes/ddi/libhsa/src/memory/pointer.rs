// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! HSA pointer metadata, access, and migration operations.

use super::*;
use std::borrow::Cow;

/// Finds the owned allocation containing a device address.
pub(crate) fn owned_memory(runtime: &HsaSession, address: usize) -> Option<&Memory> {
    let state = &runtime.memory_state;
    let end = state
        .allocation_bases
        .partition_point(|base| *base <= address);
    if let Some(memory) = state.allocation_bases[..end]
        .last()
        .and_then(|base| state.allocations.get(base))
        .filter(|memory| memory.contains(address))
    {
        return Some(memory);
    }
    // A failed native free may restore a registration without indexing it.
    // A mapping can also have a second, nonadjacent device address.
    state
        .allocations
        .values()
        .find(|memory| memory.contains(address))
        .or_else(|| {
            runtime
                .memory_state
                .ipc_allocations
                .values()
                .find(|memory| memory.contains(address))
        })
        .or_else(|| {
            runtime
                .memory_state
                .interop_allocations
                .values()
                .find(|memory| memory.contains(address))
        })
}

/// Builds internal pointer metadata, including placement for copy routing.
pub(crate) fn pointer_description(
    runtime: &HsaSession,
    address: usize,
) -> Option<PointerDescription> {
    pointer_description_for_range(runtime, address, 1)
}

/// Selects a complete locked range when several registrations share an alias.
pub(crate) fn pointer_description_for_range(
    runtime: &HsaSession,
    address: usize,
    size: usize,
) -> Option<PointerDescription> {
    describe_range(runtime, address, size).map(Cow::into_owned)
}

/// Pool and import records can be read in place while the registry is locked.
/// Virtual and locked ranges need a projection specific to the supplied view.
fn describe_range(
    runtime: &HsaSession,
    address: usize,
    size: usize,
) -> Option<Cow<'_, PointerDescription>> {
    vmem_pointer_description(runtime, address)
        .map(Cow::Owned)
        .or_else(|| owned_memory(runtime, address).map(|memory| Cow::Borrowed(&memory.description)))
        .or_else(|| {
            runtime
                .memory_state
                .locked_pointer_description(address, size)
                .map(Cow::Owned)
        })
}

impl MemoryState {
    /// Finds one complete live registration with access for the selected GPU.
    pub(super) fn locked_gpu_description(
        &self,
        address: usize,
        size: usize,
        gpu: HsaAgent,
    ) -> Option<PointerDescription> {
        self.locked_allocations
            .iter()
            .rev()
            .find(|memory| {
                memory.description.offset_range(address, size).is_some()
                    && memory.description.accessible.contains(&gpu)
                    && !memory.description.host_base.is_some_and(|host| {
                        matches!(self.host_locks.get(&host), Some(HostLockState::Retiring))
                    })
            })
            .map(|memory| memory.description.clone())
    }

    /// Keeps retiring aliases recognizable and rejects access through their metadata.
    pub(super) fn locked_pointer_description(
        &self,
        address: usize,
        size: usize,
    ) -> Option<PointerDescription> {
        let memory = self
            .locked_allocations
            .iter()
            .rev()
            .find(|memory| {
                memory.description.offset_range(address, size).is_some()
                    && !memory.description.host_base.is_some_and(|host| {
                        matches!(self.host_locks.get(&host), Some(HostLockState::Retiring))
                    })
            })
            .or_else(|| {
                self.locked_allocations
                    .iter()
                    .rev()
                    .find(|memory| memory.description.offset_range(address, size).is_some())
            })
            .or_else(|| {
                self.locked_allocations
                    .iter()
                    .rev()
                    .find(|memory| memory.contains(address))
            })?;
        let mut description = memory.description.clone();
        if description
            .host_base
            .is_some_and(|host| matches!(self.host_locks.get(&host), Some(HostLockState::Retiring)))
        {
            // An unknown address would be accepted as an ordinary CPU pointer.
            // Retain its bounds until every native owner finishes cleanup.
            description.pointer_type = POINTER_TYPE_RESERVED_ADDR;
            description.accessible.clear();
        }
        Some(description)
    }
}

/// Projects pointer metadata to the public allocation-ownership contract.
pub(crate) fn pointer_info_description(
    runtime: &HsaSession,
    address: usize,
) -> Option<Cow<'_, PointerDescription>> {
    let mut description = describe_range(runtime, address, 1)?;
    let imported = runtime
        .memory_state
        .vmem_mappings
        .range(..=address)
        .next_back()
        .filter(|(_, mapping)| mapping.contains(address))
        .and_then(|(_, mapping)| runtime.memory_state.vmem_handles.get(&mapping.handle))
        .is_some_and(VmemHandle::imported);
    if imported {
        // Import placement is useful for selecting copy agents, but does not
        // identify the exporter's owning agent.
        description.to_mut().owner = HsaAgent { handle: 0 };
    }
    Some(description)
}

/// Builds pointer metadata for a virtual memory mapping.
fn vmem_pointer_description(runtime: &HsaSession, address: usize) -> Option<PointerDescription> {
    if let Some((_, mapping)) = runtime
        .memory_state
        .vmem_mappings
        .range(..=address)
        .next_back()
        .filter(|(_, mapping)| mapping.contains(address))
    {
        let handle = runtime.memory_state.vmem_handles.get(&mapping.handle)?;
        let reservation = runtime
            .memory_state
            .vmem_reservations
            .get(&mapping.reservation)?;
        let accessible = mapping
            .access
            .iter()
            .filter(|(_, access)| access.permissions != ACCESS_PERMISSION_NONE)
            .map(|(&agent, _)| HsaAgent { handle: agent })
            .collect();
        let host_access = mapping.access.iter().any(|(handle, access)| {
            runtime.agents.is_cpu_agent(HsaAgent { handle: *handle })
                && access.permissions != ACCESS_PERMISSION_NONE
        });
        let owner = pool_owner(runtime, handle.pool).unwrap_or(HsaAgent { handle: 0 });
        // Placement of an imported object supplies a routing hint only.
        // Only a local allocation has known pool and creation properties.
        let (global_flags, alloc_flags) = if let VmemBacking::Owned { flags, .. } = &handle.backing
        {
            let pool_flags = pool_global_flags(runtime, handle.pool)?;
            let global = effective_global_flags(
                pool_flags,
                flags & ALLOC_UNCACHED != 0,
                flags & ALLOC_PCIE != 0,
            );
            let mut properties = allocation_properties(pool_flags, *flags);
            if cpu_pool(handle.pool) {
                properties |= POINTER_ALLOC_NONPAGED;
            }
            if host_access {
                properties |= POINTER_ALLOC_HOST_ACCESS;
            }
            (global, properties)
        } else {
            (0, 0)
        };
        return Some(PointerDescription {
            pointer_type: POINTER_TYPE_HSA_VMEM,
            agent_base: mapping.address,
            host_base: host_access.then_some(mapping.address),
            size: mapping.size,
            owner,
            global_flags,
            registered: true,
            alloc_flags,
            user_data: reservation.description.user_data,
            accessible,
        });
    }
    runtime
        .memory_state
        .vmem_reservations
        .range(..=address)
        .next_back()
        .filter(|(_, reservation)| reservation.contains_range(address, 1))
        .map(|(_, reservation)| {
            let mut description = reservation.description.clone();
            if let Some((start, size)) = svm::committed_range(&reservation.svm_ranges, address)
            {
                description.pointer_type = POINTER_TYPE_SVM;
                description.agent_base = start;
                description.host_base = Some(start);
                description.size = size;
                description.alloc_flags = POINTER_ALLOC_HOST_ACCESS;
                description.accessible = runtime.agents.cpus.iter().enumerate()
                    .map(|(index, _)| HsaAgent { handle: CPU_AGENT + index as u64 }).collect();
                if let Ok(service) = svm_service(runtime, None) {
                    use rocddi::memory::advice::{AdviceProperty, AdviceQuery, AdviceState, AdviceValue};
                    if let Ok(values) = service.query(start as u64, size as u64, &[
                        AdviceQuery::Property(AdviceProperty::HostAccess),
                        AdviceQuery::Property(AdviceProperty::Coherent),
                    ]) {
                        if let [AdviceValue::Property(host), AdviceValue::Property(coherent)] = values.as_slice() {
                            if *host != AdviceState::Enabled {
                                description.host_base = None;
                                description.alloc_flags = 0;
                                description.accessible.clear();
                            }
                            description.global_flags = match coherent {
                                AdviceState::Enabled => POOL_FLAG_FINE,
                                AdviceState::Disabled => POOL_FLAG_COARSE,
                                AdviceState::Mixed => 0,
                            };
                        }
                    }
                    for (index, gpu) in runtime.agents.gpus.iter().enumerate() {
                        let Ok(target) = service.target(&gpu.device) else { continue; };
                        let query = rocddi::memory::advice::AdviceQuery::Access(target);
                        if service.query(start as u64, size as u64, &[query]).is_ok_and(|values| {
                            matches!(values.as_slice(), [rocddi::memory::advice::AdviceValue::Access(
                                rocddi::memory::advice::AdviceAccess::Accessible
                                | rocddi::memory::advice::AdviceAccess::AccessibleInPlace
                            )])
                        }) {
                            description.accessible.push(HsaAgent { handle: GPU_AGENT_BASE + index as u64 });
                        }
                    }
                }
            }
            description
        })
}

/// Resolves a registered host alias with the requested CPU permissions.
/// Unknown ranges return `Ok(None)` without assuming host accessibility.
pub(crate) fn registered_host_address(
    runtime: &HsaSession,
    address: usize,
    size: usize,
    required_access: u32,
) -> Result<Option<usize>, Status> {
    address.checked_add(size).ok_or(INVALID_ARGUMENT)?;
    if let Some(description) = pointer_description_for_range(runtime, address, size) {
        if description.pointer_type == POINTER_TYPE_RESERVED_ADDR {
            return Err(INVALID_ALLOCATION);
        }
        if description.pointer_type == POINTER_TYPE_HSA_VMEM
            && !description
                .accessible
                .iter()
                .copied()
                .filter(|agent| runtime.agents.is_cpu_agent(*agent))
                .any(|agent| {
                    vmem_copy_access(runtime, &description, agent, required_access).is_ok()
                })
        {
            return Err(INVALID_ALLOCATION);
        }
        return description
            .host_range(address, size)
            .map(Some)
            .ok_or(INVALID_ALLOCATION);
    }
    Ok(None)
}

/// Returns a host-accessible address for a validated copy range.
pub(crate) fn host_copy_address(
    runtime: &HsaSession,
    address: usize,
    size: usize,
    required_access: u32,
) -> Result<usize, Status> {
    if let Some(host) = registered_host_address(runtime, address, size, required_access)? {
        return Ok(host);
    }
    crate::loader::loaded_host_range(&runtime.loader, address, size)
        .map(|host| host.unwrap_or(address))
}

/// Checks copy pointers and size, distinguishing an empty copy.
pub(crate) fn memory_copy_has_work(
    destination: *mut c_void,
    source: *const c_void,
    size: usize,
) -> Result<bool, Status> {
    if destination.is_null() || source.is_null() || size > isize::MAX as usize {
        return Err(INVALID_ARGUMENT);
    }
    Ok(size != 0)
}

/// Computes the byte extent of a 32-bit fill operation.
pub(crate) fn memory_fill_size(
    pointer: *mut c_void,
    count: usize,
) -> Result<Option<usize>, Status> {
    if pointer.is_null() || (pointer as usize) % align_of::<u32>() != 0 {
        return Err(INVALID_ARGUMENT);
    }
    if count == 0 {
        return Ok(None);
    }
    count
        .checked_mul(size_of::<u32>())
        .filter(|size| isize::try_from(*size).is_ok())
        .map(Some)
        .ok_or(INVALID_ARGUMENT)
}

/// Writes pointer info to the validated destination.
pub(crate) unsafe fn write_pointer_info(
    destination: *mut HsaAmdPointerInfo,
    input_size: u32,
    description: Option<&PointerDescription>,
) {
    let returned_size = usize::try_from(input_size)
        .unwrap_or(usize::MAX)
        .min(size_of::<HsaAmdPointerInfo>());
    let mut output = HsaAmdPointerInfo {
        size: returned_size as u32,
        pointer_type: POINTER_TYPE_UNKNOWN,
        agent_base_address: std::ptr::null_mut(),
        host_base_address: std::ptr::null_mut(),
        size_in_bytes: 0,
        user_data: std::ptr::null_mut(),
        agent_owner: HsaAgent { handle: 0 },
        global_flags: 0,
        registered: false,
        registered_padding: [0; 3],
        alloc_flags: 0,
        tail_padding: [0; 4],
    };
    if let Some(description) = description {
        output.pointer_type = description.pointer_type;
        output.agent_base_address = description.agent_base as *mut c_void;
        output.host_base_address = description
            .host_base
            .map_or(std::ptr::null_mut(), |address| address as *mut c_void);
        output.size_in_bytes = description.size;
        output.agent_owner = description.owner;
        output.global_flags = description.global_flags;
        output.registered = description.registered;
        output.alloc_flags = description.alloc_flags;
        output.user_data = description.user_data as *mut c_void;
    }
    // SAFETY: The caller supplies input_size writable bytes and returned_size is
    // bounded by both that value and the supported structure size.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&raw const output).cast::<u8>(),
            destination.cast::<u8>(),
            returned_size,
        );
    }
}

/// Attaches caller data to a tracked allocation or reserved address range.
pub(crate) fn set_pointer_userdata(
    runtime: &mut HsaSession,
    address: usize,
    user_data: usize,
) -> bool {
    if let Some((_, reservation)) = runtime
        .memory_state
        .vmem_reservations
        .range_mut(..=address)
        .next_back()
        .filter(|(_, reservation)| reservation.contains_range(address, 1))
    {
        reservation.description.user_data = user_data;
        return true;
    }
    for memory in runtime.memory_state.allocations.values_mut() {
        if memory.description.starts_at(address) {
            memory.description.user_data = user_data;
            return true;
        }
    }
    for memory in runtime.memory_state.ipc_allocations.values_mut() {
        if memory.description.starts_at(address) {
            memory.description.user_data = user_data;
            return true;
        }
    }
    for memory in runtime.memory_state.interop_allocations.values_mut() {
        if memory.description.starts_at(address) {
            memory.description.user_data = user_data;
            return true;
        }
    }
    for memory in runtime.memory_state.locked_allocations.iter_mut().rev() {
        if memory.description.starts_at(address) {
            memory.description.user_data = user_data;
            return true;
        }
    }
    false
}
