////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2025, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

// WSL/DXG host access for VMM handles. Reached only under IsWslDxg(); native KFD never enters
// this file.
//
// WDDM fixes CPU mappability at creation, so a device-local handle must be rebuilt before it can
// take a host grant. Placing the view itself is the thunk's job (hsaKmtMemoryCpuMapToVa); what
// stays here is the rebuild, which has to carry the contents and the agent grants across.

#include <vector>

#include "core/inc/runtime.h"

#include "core/inc/amd_memory_region.h"
#include "core/inc/driver.h"
#include "core/util/os.h"

namespace rocr {
namespace core {


/* CPU mappability is fixed at creation, so rebuild the handle and copy contents forward. */
hsa_status_t Runtime::MigrateHandleToHostAccess(MemoryHandle* memHandle) {
  if (memHandle->host_accessible) return HSA_STATUS_SUCCESS;

  /* Imports are owned elsewhere; system memory is already host reachable. */
  const AMD::MemoryRegion* region = static_cast<const AMD::MemoryRegion*>(memHandle->region);
  if (memHandle->imported || region == nullptr || !region->IsLocalMemory()) {
    memHandle->host_accessible = true;
    return HSA_STATUS_SUCCESS;
  }

  /* An exported handle outlives us in its importers; swapping would strand them. */
  if (memHandle->exported) return HSA_STATUS_ERROR_INVALID_ALLOCATION;

  Agent* owner = memHandle->drmAgent();
  if (owner == nullptr || owner->device_type() != Agent::DeviceType::kAmdGpuDevice)
    return HSA_STATUS_ERROR_INVALID_AGENT;

  /* Snapshot what must survive the swap. The VAs do not move, only the backing store. */
  struct Grant {
    Agent* agent;
    hsa_access_permission_t perm;
  };
  struct Mapping {
    void* va;
    MappedHandle* mappedHandle;
    std::vector<Grant> grants;
  };
  std::vector<Mapping> mappings;
  for (auto& entry : mapped_handle_map_) {
    if (entry.second.mem_handle != memHandle) continue;
    Mapping mapping = {const_cast<void*>(entry.first), &entry.second, {}};
    for (auto& allowed : entry.second.allowed_agents)
      mapping.grants.push_back({allowed.first, allowed.second.permissions});
    mappings.push_back(std::move(mapping));
  }

  const size_t size = memHandle->driver_handle.size;

  /* Build the replacement first, so everything up to the swap unwinds by returning. */
  const MemoryRegion::AllocateFlags oldFlags = memHandle->alloc_flag;
  const MemoryRegion::AllocateFlags newFlags = oldFlags | MemoryRegion::AllocateHostAccess;
  DriverMemoryHandle newHandle = {};
  bool newHandleOwned = false;
  bool newHandleShareable = false;
  MAKE_SCOPE_GUARD([&]() {
    if (!newHandleOwned) return;
    if (newHandleShareable)
      owner->driver().DestroyMemoryHandle(&newHandle);
    else
      region->Free(newHandle);
  });

  size_t newSize = size;
  hsa_status_t status = region->Allocate(newSize, newFlags, 0, &newHandle);
  if (status != HSA_STATUS_SUCCESS) return status;
  newHandleOwned = true;
  uint64_t offset;
  status = owner->driver().CreateShareableHandle(&newHandle, *owner, &offset);
  if (status != HSA_STATUS_SUCCESS) return status;
  newHandleShareable = true;

  /* A handle with no live grant may still hold data, so copy whenever a GPU ever reached it.
     The thunk owns the engine: it addresses both stores directly, so neither has to be
     exported, imported or mapped here just to be read. */
  if (memHandle->ever_gpu_mapped) {
    if (HSAKMT_CALL(hsaKmtMemoryCopyLinear) == nullptr) return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    if (HSAKMT_CALL(hsaKmtMemoryCopyLinear(
            reinterpret_cast<HsaMemoryObjectHandle>(newHandle.handle),
            reinterpret_cast<HsaMemoryObjectHandle>(memHandle->driver_handle.handle),
            static_cast<HSAuint64>(size))) != HSAKMT_STATUS_SUCCESS)
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  /* From here the handle changes; until the commit below, unwind onto the old store, still
     intact. Rollback re-imports it and so needs an fd -- export one while failure is still a
     plain return. */
  DriverMemoryHandle oldHandle = memHandle->driver_handle;
  bool created_old_fd = false;
  if (oldHandle.dmabuf_fd == -1) {
    hsa_status_t fd_status = owner->driver().ExportMemoryHandle(
        *owner, memHandle->driver_handle, ShareType::DMABUF_FD, &oldHandle.dmabuf_fd);
    if (fd_status != HSA_STATUS_SUCCESS) return fd_status;
    created_old_fd = true;
  }
  bool committed = false;
  auto dropGrants = [&]() {
    for (Mapping& mapping : mappings) {
      auto& agents = mapping.mappedHandle->allowed_agents;
      for (auto it = agents.begin(); it != agents.end();) {
        it->second.RemoveAccess();
        it = agents.erase(it);
      }
    }
  };
  /* Runs from a scope guard, so must not throw (the allowed-agent ctor can). Drop grants that
     cannot be rebuilt; the caller sees a failed migration. */
  auto restoreGrants = [&]() {
    for (Mapping& mapping : mappings) {
      for (const Grant& grant : mapping.grants) {
        try {
          auto it = mapping.mappedHandle->allowed_agents
                        .emplace(std::piecewise_construct, std::forward_as_tuple(grant.agent),
                                 std::forward_as_tuple(mapping.mappedHandle, grant.agent, mapping.va,
                                                       mapping.mappedHandle->size, grant.perm))
                        .first;
          if (it->second.EnableAccess(grant.perm) != HSA_STATUS_SUCCESS)
            mapping.mappedHandle->allowed_agents.erase(it);
        } catch (...) {
          debug_warning(false && "Lost a memory access grant while unwinding host migration.");
        }
      }
    }
  };
  MAKE_SCOPE_GUARD([&]() {
    if (committed) return;
    dropGrants();
    memHandle->driver_handle = oldHandle;
    memHandle->alloc_flag = oldFlags;
    memHandle->host_accessible = false;
    restoreGrants();
    if (created_old_fd) os::DmaBufClose(&memHandle->driver_handle.dmabuf_fd);
  });

  /* Each grant holds an import of the old store, so drop them all. */
  dropGrants();

  memHandle->driver_handle = newHandle;
  memHandle->alloc_flag = newFlags;
  memHandle->host_accessible = true;

  /* Re-granting imports the handle, so the replacement needs an fd meanwhile. */
  bool created_dmabuf_fd = false;
  MAKE_SCOPE_GUARD([&]() {
    if (created_dmabuf_fd) os::DmaBufClose(&memHandle->driver_handle.dmabuf_fd);
  });
  if (memHandle->driver_handle.dmabuf_fd == -1) {
    int dmabuf_fd = -1;
    status = owner->driver().ExportMemoryHandle(*owner, memHandle->driver_handle,
                                                ShareType::DMABUF_FD, &dmabuf_fd);
    if (status != HSA_STATUS_SUCCESS) return status;
    memHandle->driver_handle.dmabuf_fd = dmabuf_fd;
    created_dmabuf_fd = true;
  }

  for (Mapping& mapping : mappings) {
    for (const Grant& grant : mapping.grants) {
      auto it = mapping.mappedHandle->allowed_agents
                    .emplace(std::piecewise_construct, std::forward_as_tuple(grant.agent),
                             std::forward_as_tuple(mapping.mappedHandle, grant.agent, mapping.va,
                                                   mapping.mappedHandle->size, grant.perm))
                    .first;
      status = it->second.EnableAccess(grant.perm);
      if (status != HSA_STATUS_SUCCESS) {
        mapping.mappedHandle->allowed_agents.erase(it);
        return status;
      }
    }
  }

  /* Contents have moved; only now is the old store safe to release. */
  committed = true;
  newHandleOwned = false;
  DriverMemoryHandle retired = oldHandle;
  owner->driver().DestroyMemoryHandle(&retired);

  return HSA_STATUS_SUCCESS;
}

}  // namespace core
}  // namespace rocr
