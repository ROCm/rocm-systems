// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

//! HSA allocation, release, and deallocation callback operations.

use super::*;

/// Match the small-allocation granularity reported by GPU pools. Retain
/// whole mappings so export offsets and pointer extents stay unchanged.
const MAX_REUSE_BYTES: usize = 2 * 1024 * 1024;
/// Bound the whole session to at most 16 MiB of idle GPU storage.
pub(crate) const MAX_IDLE_ALLOCATIONS: usize = 8;

impl MemoryState {
    /// Native availability excludes idle mappings that the pool can reclaim.
    pub(crate) fn reclaimable_vram(&self, agent: HsaAgent) -> u64 {
        self.idle_vram
            .iter()
            .filter(|memory| memory.description.owner.handle == agent.handle)
            .map(|memory| memory.allocation.info().native_size)
            .sum()
    }

    /// Keep public pool addresses ordered for predecessor lookup.
    fn index_base(&mut self, base: usize) {
        if let Err(index) = self.allocation_bases.binary_search(&base) {
            if self.allocation_bases.try_reserve(1).is_ok() {
                self.allocation_bases.insert(index, base);
            }
        }
    }

    /// Remove the optional address hint before recycling or retiring a mapping.
    pub(crate) fn remove_pool_allocation(&mut self, base: usize) -> Option<Memory> {
        let memory = self.allocations.remove(&base)?;
        if let Ok(index) = self.allocation_bases.binary_search(&base) {
            self.allocation_bases.remove(index);
        }
        Some(memory)
    }

    /// Only default GPU allocations enter this list. Pool policy and limits
    /// are fixed for the generation and identical for regions and pools.
    fn reuse_vram(
        &mut self,
        pool: HsaMemoryPool,
        rounded: usize,
        size: usize,
    ) -> Result<Option<usize>, Status> {
        let Some(index) = self
            .idle_vram
            .iter()
            .rposition(|memory| memory.reuse == Some((pool, rounded)))
        else {
            return Ok(None);
        };
        let memory = &self.idle_vram[index];
        memory.allocation.check().map_err(map_error)?;
        let key = memory
            .description
            .host_base
            .unwrap_or(memory.description.agent_base);
        self.allocations
            .try_reserve(1)
            .map_err(|_| OUT_OF_RESOURCES)?;
        let std::collections::hash_map::Entry::Vacant(entry) = self.allocations.entry(key) else {
            return Err(OUT_OF_RESOURCES);
        };
        let mut memory = self.idle_vram.swap_remove(index);
        memory.description.size = size;
        memory.description.user_data = 0;
        entry.insert(memory);
        self.index_base(key);
        Ok(Some(key))
    }
}

/// Allocates native pool memory and publishes its HSA pointer metadata.
pub(crate) unsafe fn memory_pool_allocate(
    pool: HsaMemoryPool,
    size: usize,
    flags: u32,
    pointer: *mut *mut c_void,
    api: AllocationApi,
) -> Status {
    boundary(|| {
        let (
            device,
            kind,
            rounded,
            page,
            permissions,
            owner,
            global_flags,
            uncached,
            device_index,
            reuse,
            evicted,
            in_flight,
        ) = {
            let mut guard = match lock() {
                Ok(guard) => guard,
                Err(status) => return status,
            };
            let runtime = match initialized_mut(&mut guard) {
                Ok(runtime) => runtime,
                Err(status) => return status,
            };
            if pointer.is_null() || size == 0 {
                return INVALID_ARGUMENT;
            }
            if let Err(status) = checked_allocation_flags(u64::from(flags)) {
                return status;
            }
            let page = runtime.agents.host_page_size;
            let rounded = match size.checked_add(page - 1).map(|value| value & !(page - 1)) {
                Some(size) => size,
                None => return INVALID_ALLOCATION,
            };
            if flags == 0 && !runtime.memory_state.idle_vram.is_empty() {
                match runtime.memory_state.reuse_vram(pool, rounded, size) {
                    Ok(Some(key)) => {
                        // SAFETY: The caller supplies writable output and the
                        // fresh public registration is already visible.
                        unsafe { pointer.write(key as *mut c_void) };
                        return SUCCESS;
                    }
                    Ok(None) => (),
                    Err(status) => return status,
                }
            }
            let cpu_pool_index = runtime.agents.decode_cpu_pool(pool).map(|(index, _)| index);
            let (device_index, kind, maximum) = if let Some(cpu_index) = cpu_pool_index {
                let Some(device_index) = runtime.agents.gpu_for_cpu(cpu_index) else {
                    return INVALID_ALLOCATION;
                };
                let Some(lifetime) = runtime
                    .native_session()
                    .map(Session::driver_context_lifetime)
                else {
                    return ERROR;
                };
                (
                    device_index,
                    cpu_pool_memory_kind(pool, lifetime, flags),
                    api.system_maximum(
                        runtime.agents.cpus[cpu_index].memory_bytes,
                        runtime.agents.system_alloc_max_bytes,
                        page,
                    ),
                )
            } else if let Some((index, pool_kind)) = runtime.agents.decode_gpu_pool(pool) {
                if pool_kind == GpuPoolKind::Group {
                    return INVALID_ALLOCATION;
                }
                // A partial BAR can map an individual public allocation, but
                // the rest of local VRAM must remain available for private
                // allocations from the same HSA pool.
                let host_visible = u64::try_from(rounded).is_ok_and(|size| {
                    size <= runtime.agents.gpus[index]
                        .endpoint
                        .host_visible_local_memory_bytes
                });
                (
                    index,
                    gpu_pool_memory_kind(pool_kind, host_visible, flags),
                    api.gpu_maximum(
                        pool_kind,
                        runtime.agents.gpu_pool_size(index, pool_kind),
                        page,
                    ),
                )
            } else {
                return api.invalid_handle();
            };
            if rounded > maximum {
                return INVALID_ALLOCATION;
            }
            let owner = match pool_owner(runtime, pool) {
                Some(owner) => owner,
                None => return api.invalid_handle(),
            };
            let global_flags = match pool_global_flags(runtime, pool) {
                Some(flags) => flags,
                None => return api.invalid_handle(),
            };
            let permissions = if flags & ALLOC_EXECUTABLE != 0 {
                DeviceAccess::READ | DeviceAccess::WRITE | DeviceAccess::EXECUTE
            } else {
                DeviceAccess::READ | DeviceAccess::WRITE
            };
            let uncached = flags & ALLOC_UNCACHED != 0 || matches!(kind, MemoryKind::System);
            let reuse = (cpu_pool_index.is_none()
                && flags == 0
                && rounded <= MAX_REUSE_BYTES
                && !runtime.config.disable_fragment_allocator)
                .then_some((pool, rounded));
            let device = runtime.agents.gpus[device_index].device.clone();
            let evicted = if runtime.memory_state.idle_vram.len() == MAX_IDLE_ALLOCATIONS {
                std::mem::take(&mut runtime.memory_state.idle_vram)
            } else {
                Vec::new()
            };
            let in_flight = match guard.retain_session() {
                Ok(in_flight) => in_flight,
                Err(status) => return status,
            };
            (
                device,
                kind,
                rounded,
                page,
                permissions,
                owner,
                global_flags,
                uncached,
                device_index,
                reuse,
                evicted,
                in_flight,
            )
        };
        drop(evicted);
        let allocate = || device.allocate(kind, rounded as u64, page as u64, permissions);
        let allocation = match allocate() {
            Ok(allocation) => allocation,
            Err(error) if error.kind() == rocddi::ErrorKind::ResourceExhausted => {
                // Release idle mappings outside the lifecycle lock before
                // retrying under memory pressure.
                let idle = {
                    let mut guard = match lock() {
                        Ok(guard) => guard,
                        Err(status) => return status,
                    };
                    if !in_flight.is_current(&guard) {
                        return map_error(error);
                    }
                    let Some(runtime) = guard.as_mut() else {
                        return map_error(error);
                    };
                    std::mem::take(&mut runtime.memory_state.idle_vram)
                };
                if idle.is_empty() {
                    return map_error(error);
                }
                drop(idle);
                match allocate() {
                    Ok(allocation) => allocation,
                    Err(error) => return map_error(error),
                }
            }
            Err(error) => return map_error(error),
        };
        let info = allocation.info();
        let pointer_value = info.host_address.unwrap_or(info.device_address as usize);
        let mut accessible = vec![HsaAgent {
            handle: GPU_AGENT_BASE + device_index as u64,
        }];
        if owner.handle != GPU_AGENT_BASE + device_index as u64 {
            accessible.push(owner);
        }
        let mut memory = Memory::new(
            allocation,
            size,
            owner,
            global_flags,
            uncached,
            flags,
            accessible,
        );
        memory.reuse = reuse;
        let mut guard = match lock() {
            Ok(guard) => guard,
            Err(status) => return retire_unpublished_memory(memory, &in_flight, status),
        };
        if !in_flight.is_current(&guard) {
            drop(guard);
            return retire_unpublished_memory(memory, &in_flight, INVALID_RUNTIME_STATE);
        }
        let Some(runtime) = guard.as_mut() else {
            drop(guard);
            return retire_unpublished_memory(memory, &in_flight, NOT_INITIALIZED);
        };
        if runtime.memory_state.allocations.try_reserve(1).is_err()
            || runtime
                .memory_state
                .allocations
                .contains_key(&pointer_value)
        {
            drop(guard);
            return retire_unpublished_memory(memory, &in_flight, OUT_OF_RESOURCES);
        }
        runtime
            .memory_state
            .allocations
            .insert(pointer_value, memory);
        runtime.memory_state.index_base(pointer_value);
        // SAFETY: The caller supplied writable output storage, and the
        // allocation is registered before its address is exposed.
        unsafe { pointer.write(pointer_value as *mut c_void) };
        SUCCESS
    })
}

/// Retires an allocation that failed before frontend publication.
fn retire_unpublished_memory(
    memory: Memory,
    in_flight: &InFlightSession,
    status: Status,
) -> Status {
    let mut memory = rocddi::memory::storage::RetainOnDrop::new(memory);
    match memory.free() {
        Ok(()) => {
            drop(memory.into_inner());
            status
        }
        Err(error) => {
            in_flight.quarantine();
            map_error(error)
        }
    }
}
