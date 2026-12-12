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

// WSL/DXG host access for VMM handles. Reached only under IsDXG()/IsWslDxg(); native KFD keeps
// its mmap-the-device-file path inline in runtime.cpp and never enters this file.
//
// Two WDDM traits drive everything here:
//   - D3DKMTLock2 picks the CPU address, so a view must be relocated (HostView*).
//   - CPU mappability is fixed at creation, so a device-local handle must be rebuilt before a
//     host grant (MigrateHandleToHostAccess).

#include <vector>

#include "core/inc/runtime.h"

#include "core/inc/amd_memory_region.h"
#include "core/inc/driver.h"
#include "core/util/memory.h"
#include "core/util/os.h"

namespace rocr {
namespace core {

namespace {

/* Private full-size RW mapping of a backing store; never in mapped_handle_map_. */
class ScratchMapping {
 public:
  ScratchMapping(DriverMemoryHandle handle, Agent* agent, size_t size, size_t alignment)
      : agent_(agent), size_(size) {
    HsaMemFlags memFlags = {};
    memFlags.ui32.OnlyAddress = 1;
    if (HSAKMT_CALL(hsaKmtAllocMemoryAlign(0, size, alignment, memFlags, &va_)) !=
        HSAKMT_STATUS_SUCCESS) {
      va_ = nullptr;
      return;
    }

    if (agent_->driver().ImportMemoryHandle(*agent_, &driver_handle_, ShareType::DMABUF_FD,
                                            &handle) != HSA_STATUS_SUCCESS)
      return;
    imported_ = true;

    if (agent_->driver().Map(driver_handle_, va_, 0, size, HSA_ACCESS_PERMISSION_RW,
                             agent_->node_id()) != HSA_STATUS_SUCCESS)
      return;
    mapped_ = true;
  }

  ~ScratchMapping() {
    if (mapped_) agent_->driver().Unmap(driver_handle_, va_, 0, size_, agent_->node_id());
    if (imported_) agent_->driver().DestroyMemoryHandle(&driver_handle_);
    if (va_ != nullptr) HSAKMT_CALL(hsaKmtFreeMemory(va_, size_));
  }

  ScratchMapping(const ScratchMapping&) = delete;
  ScratchMapping& operator=(const ScratchMapping&) = delete;

  bool valid() const { return mapped_; }
  void* va() const { return va_; }

 private:
  Agent* agent_;
  size_t size_;
  void* va_ = nullptr;
  DriverMemoryHandle driver_handle_ = {};
  bool imported_ = false;
  bool mapped_ = false;
};

}  // namespace

/* The thunk picks the lock address and relocates onto va: no mmap offset, no device file. */
hsa_status_t Runtime::HostViewPlace(MemoryHandle* memHandle, void* va, size_t size,
                                    hsa_access_permission_t perms, bool* host_mapped,
                                    hsa_access_permission_t* permissions) {
  /* NONE grants nothing, so placing a view would pin the allocation and spend the thunk's one
     CPU view on an unreachable range. Revoke what we track and leave the VA a reservation. */
  if (perms == HSA_ACCESS_PERMISSION_NONE) {
    if (*host_mapped) return HostViewRevoke(memHandle, va, size, host_mapped, permissions);
    *permissions = HSA_ACCESS_PERMISSION_NONE;
    return HSA_STATUS_SUCCESS;
  }

  if (HSAKMT_CALL(hsaKmtMemoryCpuMapToVa) == nullptr) return HSA_STATUS_ERROR;

  HsaMemoryObjectHandle memhandle =
      reinterpret_cast<HsaMemoryObjectHandle>(memHandle->driver_handle.handle);
  switch (HSAKMT_CALL(hsaKmtMemoryCpuMapToVa(memhandle, va, 0, static_cast<HSAuint64>(size)))) {
    case HSAKMT_STATUS_SUCCESS:
      break;
    /* A grant the driver cannot back would SIGSEGV on first touch. */
    case HSAKMT_STATUS_NOT_SUPPORTED:
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    case HSAKMT_STATUS_INVALID_HANDLE:
    case HSAKMT_STATUS_INVALID_PARAMETER:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    default:
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  if (!rocr::os::ProtectMemory(va, size, PermissionsToMemProt(perms))) {
    /* Caller treats this as "never mapped", so drop the view and its pin now. */
    HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa(memhandle, va, 0, static_cast<HSAuint64>(size)));
    return HSA_STATUS_ERROR;
  }

  *host_mapped = true;
  *permissions = perms;
  return HSA_STATUS_SUCCESS;
}

/* A relocated view is replaced, not re-protected: revoking leaves nothing to drop later. */
hsa_status_t Runtime::HostViewRevoke(MemoryHandle* memHandle, void* va, size_t size,
                                     bool* host_mapped, hsa_access_permission_t* permissions) {
  if (HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa) == nullptr) return HSA_STATUS_ERROR;

  HsaMemoryObjectHandle memhandle =
      reinterpret_cast<HsaMemoryObjectHandle>(memHandle->driver_handle.handle);
  if (HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa(memhandle, va, 0, static_cast<HSAuint64>(size))) !=
      HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  *host_mapped = false;
  *permissions = HSA_ACCESS_PERMISSION_NONE;
  return HSA_STATUS_SUCCESS;
}

void Runtime::HostViewDrop(MemoryHandle* memHandle, void* va, size_t size, bool* host_mapped) {
  /* With no view, va is the client's bare reservation; unmapping would decommit it. */
  if (!*host_mapped || HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa) == nullptr) return;

  HsaMemoryObjectHandle memhandle =
      reinterpret_cast<HsaMemoryObjectHandle>(memHandle->driver_handle.handle);
  HSAKMT_STATUS kmt =
      HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa(memhandle, va, 0, static_cast<HSAuint64>(size)));
  assert(kmt == HSAKMT_STATUS_SUCCESS && "Failed to drop host mapping");
  (void)kmt;
  *host_mapped = false;
}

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
  const size_t alignment = region->GetPageSize();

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
     Live mappings are unusable as a source (partial, or on an agent that cannot copy), so map
     both stores privately on the owner and copy FB -> GART in one pass. */
  if (memHandle->ever_gpu_mapped) {
    /* Importing needs an fd; a locally created handle keeps none. */
    DriverMemoryHandle srcImportable = memHandle->driver_handle;
    bool created_src_fd = false;
    if (srcImportable.dmabuf_fd == -1) {
      status = owner->driver().ExportMemoryHandle(*owner, memHandle->driver_handle,
                                                  ShareType::DMABUF_FD, &srcImportable.dmabuf_fd);
      if (status != HSA_STATUS_SUCCESS) return status;
      created_src_fd = true;
    }
    MAKE_SCOPE_GUARD([&]() {
      if (created_src_fd) os::DmaBufClose(&srcImportable.dmabuf_fd);
    });

    DriverMemoryHandle dstImportable = newHandle;
    status = owner->driver().ExportMemoryHandle(*owner, newHandle, ShareType::DMABUF_FD,
                                                &dstImportable.dmabuf_fd);
    if (status != HSA_STATUS_SUCCESS) return status;
    MAKE_SCOPE_GUARD([&]() { os::DmaBufClose(&dstImportable.dmabuf_fd); });

    ScratchMapping source(srcImportable, owner, size, alignment);
    if (!source.valid()) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    ScratchMapping dest(dstImportable, owner, size, alignment);
    if (!dest.valid()) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

    status = owner->DmaCopy(dest.va(), source.va(), size);
    if (status != HSA_STATUS_SUCCESS) return status;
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

/* Building a blit allocates, retaking non-recursive memory_lock_. Owner unknown, so all. */
void Runtime::PrepareHostAccessCopy() {
  for (Agent* gpu : gpu_agents()) gpu->PrepareDeviceCopy();
}

}  // namespace core
}  // namespace rocr
