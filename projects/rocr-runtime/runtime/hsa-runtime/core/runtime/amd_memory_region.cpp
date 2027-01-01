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

#if defined(__linux__) || defined(__FreeBSD__)
#include <unistd.h>
#else
#include <cstdint>
#endif
#include "core/inc/amd_memory_region.h"

#include <algorithm>
#include <mutex>
#include <shared_mutex>

#include "core/inc/runtime.h"
#include "core/inc/amd_cpu_agent.h"
#include "core/inc/amd_gpu_agent.h"
#include "core/util/utils.h"
#include "core/util/os.h"
#include "core/inc/exceptions.h"

namespace rocr {
namespace AMD {

// Tracks aggregate size of system memory available on platform
size_t MemoryRegion::max_sysmem_alloc_size_ = 0;
const size_t MemoryRegion::kPageSize_ = os::PageSize();

MemoryRegion::MemoryRegion(bool fine_grain, bool kernarg, bool full_profile,
                           bool extended_scope_fine_grain, bool user_visible, core::Agent* owner,
                           const HsaMemoryProperties& mem_props)
    : core::MemoryRegion(fine_grain, kernarg, full_profile, extended_scope_fine_grain, user_visible,
                         owner),
      mem_props_(mem_props),
      max_single_alloc_size_(0),
      virtual_size_(0),
      fragment_allocator_(BlockAllocator(*this)),
      signal_fragment_allocator_(BlockAllocator(
          *this, core::MemoryRegion::AllocateNonPaged | core::MemoryRegion::AllocateUncached)) {
  virtual_size_ = GetPhysicalSize();

  // extended_scope_fine_grain and fine_grain memory regions are mutually exclusive
  assert(!(fine_grain && extended_scope_fine_grain));

  mem_flag_.Value = 0;
  static const HSAuint64 kGpuVmSize = (1ULL << 40);

  // Bind the memory region based on whether it is
  // coarse or fine grain or extended scope fine grain.
  mem_flag_.ui32.CoarseGrain = (fine_grain || extended_scope_fine_grain) ? 0 : 1;

  // Extended scope fine-grained memory: Device scope atomics are promoted
  // to system scope atomics. Non-compliant systems may require the
  // application to perform device-specific actions, like HDP flushes,
  // to achieve system-scope coherence
  mem_flag_.ui32.ExtendedCoherent = (extended_scope_fine_grain) ? 1 : 0;

  if (IsLocalMemory()) {
    mem_flag_.ui32.PageSize = HSA_PAGE_SIZE_4KB;
    mem_flag_.ui32.NoSubstitute = 1;
    mem_flag_.ui32.HostAccess =
        (mem_props_.HeapType == HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE) ? 0 : 1;
    // HSA_DEVICE_MEM_NO_HOST_ACCESS: map device memory PROT_NONE on the CPU so CPU access faults.
    if (core::Runtime::runtime_singleton_->flag().device_mem_no_host_access())
      mem_flag_.ui32.HostAccess = 0;
    mem_flag_.ui32.NonPaged = 1;

    // Kernel argument buffers are mapped executable because the CP enforces
    // execute permission on them on newer hardware (SWDEV-543723); CLR
    // requests it for both host and device kernargs. KfdDriver::AllocateMemory
    // suballocates only requests with no flag other than AllocateRestrict, so
    // asking for AllocateExecutable per request gives each buffer its own
    // 2 MiB buffer object. Carrying the permission on the region keeps kernarg
    // requests on the fragment allocator, where they share 2 MiB blocks.
    if (kernarg) mem_flag_.ui32.ExecuteAccess = 1;

    virtual_size_ = kGpuVmSize;

  } else if (IsSystem()) {
    mem_flag_.ui32.PageSize = GetPageSize();
    mem_flag_.ui32.NoSubstitute = 0;
    mem_flag_.ui32.HostAccess = 1;
    mem_flag_.ui32.CachePolicy = HSA_CACHING_CACHED;

    if (kernarg) mem_flag_.ui32.Uncached = 1;

    virtual_size_ =
        (full_profile) ? os::GetUserModeVirtualMemorySize() : kGpuVmSize;
  }


  // Adjust allocatable size per page align
  max_single_alloc_size_ = AlignDown(static_cast<size_t>(GetPhysicalSize()), GetPageSize());

  // Keep track of total system memory available
  // @note: System memory is surfaced as both coarse
  // and fine grain memory regions. To track total system
  // memory only fine grain is considered as it avoids
  // double counting
  if (IsSystem() && (fine_grain)) {
    max_sysmem_alloc_size_ += max_single_alloc_size_;
  }

  assert(GetVirtualSize() != 0);
  assert(IsMultipleOf(max_single_alloc_size_, GetPageSize()));
}

MemoryRegion::~MemoryRegion() {
  // Free the cached blocks while both heaps exist: a block freed in one heap's destructor goes
  // through FreeImpl, which also looks up the other heap
  Trim();
}

hsa_status_t MemoryRegion::Allocate(size_t& size, AllocateFlags alloc_flags, uint32_t agent_node_id,
                                    core::DriverMemoryHandle* handle) const {
  std::lock_guard<std::recursive_mutex> lock(owner()->agent_memory_lock_);
  return AllocateImpl(size, alloc_flags, agent_node_id, handle);
}

hsa_status_t MemoryRegion::AllocateImpl(size_t& size, AllocateFlags alloc_flags,
                                        uint32_t agent_node_id,
                                        core::DriverMemoryHandle* handle) const {
  if (handle == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if (!IsSystem() && !IsLocalMemory()) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  // Skip the per-region cap on Windows/DXG so over-commit requests can
  // reach WDDM; system memory still enforces the cap.
  const bool is_windxg = core::Runtime::runtime_singleton_->thunkLoader()->IsWinDxg();
  const size_t max_alloc_size =
      IsDeviceSVM() ? max_single_alloc_size_ : max_sysmem_alloc_size_;
  if (IsSystem() && (size > max_alloc_size)) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }
  if (!IsSystem() && !is_windxg && (size > max_single_alloc_size_)) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  size = AlignUp(size, GetPageSize());

  return owner()->driver().AllocateMemory(*this, alloc_flags, size, agent_node_id, handle);
}

hsa_status_t MemoryRegion::Free(const core::DriverMemoryHandle& handle) const {
  std::lock_guard<std::recursive_mutex> lock(owner()->agent_memory_lock_);
  return FreeImpl(handle);
}

hsa_status_t MemoryRegion::FreeImpl(const core::DriverMemoryHandle& handle) const {
  // The fragment allocator (KFD/virtio only) keys on the allocation's virtual
  // address, which is the driver handle word for those backends. Other drivers, e.g., XDNA, do not
  // use the fragment allocator.
  void* const address = reinterpret_cast<void*>(handle.handle);
  if (fragment_allocator_.free(address) || signal_fragment_allocator_.free(address)) {
    return HSA_STATUS_SUCCESS;
  }

  return owner()->driver().FreeMemory(handle);
}

// TODO:  Look into a better name and/or making this process transparent to exporting.
hsa_status_t MemoryRegion::IPCFragmentExport(void* address) const {
  std::lock_guard<std::recursive_mutex> lock(owner()->agent_memory_lock_);
  if (!fragment_allocator_.discardBlock(address)) return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t MemoryRegion::GetInfo(hsa_region_info_t attribute,
                                   void* value) const {
  switch (attribute) {
    case HSA_REGION_INFO_SEGMENT:
      switch (mem_props_.HeapType) {
        case HSA_HEAPTYPE_SYSTEM:
        case HSA_HEAPTYPE_DEVICE_SVM:
        case HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE:
        case HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC:
          *((hsa_region_segment_t*)value) = HSA_REGION_SEGMENT_GLOBAL;
          break;
        case HSA_HEAPTYPE_GPU_LDS:
          *((hsa_region_segment_t*)value) = HSA_REGION_SEGMENT_GROUP;
          break;
        default:
          assert(false && "Memory region should only be global, group");
          break;
      }
      break;
    case HSA_REGION_INFO_GLOBAL_FLAGS:
      switch (mem_props_.HeapType) {
        case HSA_HEAPTYPE_SYSTEM:
        case HSA_HEAPTYPE_DEVICE_SVM:
        case HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC:
        case HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE: {
          // The device kernarg region is coarse grained but reports no grain
          // flag. hsa.h requires a KERNARG region to be fine grained, and
          // callers that keep a coarse-grained pool as their device pool must
          // not pick it up. Its memory pool reports only
          // HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT.
          if (kernarg() && IsLocalMemory()) {
            *((uint32_t*)value) = 0;
            break;
          }

          uint32_t ret = 0;

          ret = fine_grain()                ? HSA_REGION_GLOBAL_FLAG_FINE_GRAINED
              : extended_scope_fine_grain() ? HSA_REGION_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED
                                            : HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED;

          if (kernarg()) ret |= HSA_REGION_GLOBAL_FLAG_KERNARG;
          *((uint32_t*)value) = ret;
          break;
        }
        default:
          *((uint32_t*)value) = 0;
          break;
      }
      break;
    case HSA_REGION_INFO_SIZE:
      *((size_t*)value) = static_cast<size_t>(GetPhysicalSize());
      break;
    case HSA_REGION_INFO_ALLOC_MAX_SIZE:
      switch (mem_props_.HeapType) {
        case HSA_HEAPTYPE_SYSTEM:
          *((size_t*)value) = max_sysmem_alloc_size_;
          break;
        case HSA_HEAPTYPE_DEVICE_SVM:
        case HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE:
        case HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC:
        case HSA_HEAPTYPE_GPU_SCRATCH:
          *((size_t*)value) = max_single_alloc_size_;
          break;
        default:
          *((size_t*)value) = 0;
      }
      break;
    case HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED:
      switch (mem_props_.HeapType) {
        case HSA_HEAPTYPE_SYSTEM:
        case HSA_HEAPTYPE_DEVICE_SVM:
        case HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE:
        case HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC:
          *((bool*)value) = true;
          break;
        default:
          *((bool*)value) = false;
          break;
      }
      break;
    case HSA_REGION_INFO_RUNTIME_ALLOC_GRANULE:
      switch (mem_props_.HeapType) {
        case HSA_HEAPTYPE_SYSTEM:
        case HSA_HEAPTYPE_DEVICE_SVM:
        case HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE:
        case HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC:
          *((size_t*)value) = GetPageSize();
          break;
        default:
          *((size_t*)value) = 0;
          break;
      }
      break;
    case HSA_REGION_INFO_RUNTIME_ALLOC_ALIGNMENT:
      switch (mem_props_.HeapType) {
        case HSA_HEAPTYPE_SYSTEM:
        case HSA_HEAPTYPE_DEVICE_SVM:
        case HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE:
        case HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC:
          *((size_t*)value) = GetPageSize();
          break;
        default:
          *((size_t*)value) = 0;
          break;
      }
      break;
    default:
      switch ((hsa_amd_region_info_t)attribute) {
        case HSA_AMD_REGION_INFO_HOST_ACCESSIBLE:
          *((bool*)value) =
              (mem_props_.HeapType == HSA_HEAPTYPE_SYSTEM) ? true : false;
          break;
        case HSA_AMD_REGION_INFO_BASE:
          *((void**)value) = reinterpret_cast<void*>(GetBaseAddress());
          break;
        case HSA_AMD_REGION_INFO_BUS_WIDTH:
          *((uint32_t*)value) = BusWidth();
          break;
        case HSA_AMD_REGION_INFO_MAX_CLOCK_FREQUENCY:
          *((uint32_t*)value) = MaxMemCloc();
          break;
        default:
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
          break;
      }
      break;
  }
  return HSA_STATUS_SUCCESS;
}

bool MemoryRegion::SignalCapable() const {
  switch (owner()->device_type()) {
    case core::Agent::DeviceType::kAmdCpuDevice:
      return fine_grain();
    case core::Agent::DeviceType::kAmdGpuDevice: {
      if (!IsPublic()) return false;
      // Device memory is not host accessible; keep signals in host memory.
      if (core::Runtime::runtime_singleton_->flag().device_mem_no_host_access()) return false;
      // The uncached (extended-scope fine-grained) pool on gfx94x/gfx95x, where the other pools
      // are MTYPE RW and a binary completion store is not seen by another queue's CP; the
      // coarse-grained pool on gfx12, whose CP writes completions at system scope.
      const core::Isa* isa = owner()->supported_isas()[0];
      const int32_t major = isa->GetMajorVersion();
      const int32_t minor = isa->GetMinorVersion();
      if ((major == 9) && ((minor == 4) || (minor == 5))) return extended_scope_fine_grain();
      // FIXME: Disable Device-Signals for gfx13 until we fix some regressions.
      if (major == 12) return IsGeneralCoarseLocal();
      return false;
    }
    default:
      return false;
  }
}

hsa_status_t MemoryRegion::GetPoolInfo(hsa_amd_memory_pool_info_t attribute,
                                       void* value) const {
  switch (attribute) {
    case HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS: {
      hsa_status_t status = GetInfo(HSA_REGION_INFO_GLOBAL_FLAGS, value);
      if (status == HSA_STATUS_SUCCESS && kernarg())
        *((uint32_t*)value) |= HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT;
      return status;
    }
    case HSA_AMD_MEMORY_POOL_INFO_SEGMENT:
    case HSA_AMD_MEMORY_POOL_INFO_SIZE:
    case HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED:
    case HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE:
    case HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALIGNMENT:
      return GetInfo(static_cast<hsa_region_info_t>(attribute), value);
    case HSA_AMD_MEMORY_POOL_INFO_ACCESSIBLE_BY_ALL:
      *((bool*)value) = IsSystem() ? true : false;
      break;
    case HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE:
      return GetInfo(HSA_REGION_INFO_ALLOC_MAX_SIZE, value);
    case HSA_AMD_MEMORY_POOL_INFO_LOCATION:
      if (IsLocalMemory())
        *((hsa_amd_memory_pool_location_t*)value) = HSA_AMD_MEMORY_POOL_LOCATION_GPU;
      else if (IsSystem())
        *((hsa_amd_memory_pool_location_t*)value) = HSA_AMD_MEMORY_POOL_LOCATION_CPU;
      else
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      break;
    case HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_REC_GRANULE:
      switch (mem_props_.HeapType) {
        case HSA_HEAPTYPE_SYSTEM:
          *((size_t*)value) = GetPageSize();
          break;
        case HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE:
        case HSA_HEAPTYPE_FRAME_BUFFER_PUBLIC:
          *((size_t*)value) = core::Runtime::runtime_singleton_->flag().disable_fragment_alloc()
              ? GetPageSize()
              : fragment_allocator_.default_block_size();
          break;
        default:
          *((size_t*)value) = 0;
          break;
      }
      break;
    case HSA_AMD_MEMORY_POOL_INFO_SIGNAL_CAPABLE:
      *((bool*)value) = SignalCapable();
      break;
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_amd_memory_pool_access_t MemoryRegion::GetAccessInfo(
    const core::Agent& agent, const core::Runtime::LinkInfo& link_info) const {

  // Return allowed by default if memory pool is owned by requesting device
  if (agent.public_handle().handle == owner()->public_handle().handle) {
    return HSA_AMD_MEMORY_POOL_ACCESS_ALLOWED_BY_DEFAULT;
  }

  // Requesting device does not have a link
  if (link_info.num_hop < 1) {
    return HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
  }

  // Determine access to fine and coarse grained system memory
  // Return allowed by default if requesting device is a CPU
  // Return disallowed by default if requesting device is not a CPU
  if (IsSystem()) {
    return (agent.device_type() == core::Agent::kAmdCpuDevice) ?
            (HSA_AMD_MEMORY_POOL_ACCESS_ALLOWED_BY_DEFAULT) :
            (HSA_AMD_MEMORY_POOL_ACCESS_DISALLOWED_BY_DEFAULT);
  }

  // Determine access type for device local memory

  if (IsLocalMemory()) {
    // Return never allowed if the CPU cannot map this heap at all. mem_flag_.HostAccess is 0
    // for HSA_HEAPTYPE_FRAME_BUFFER_PRIVATE (WSL/DXG, small-BAR dGPU) and for
    // HSA_DEVICE_MEM_NO_HOST_ACCESS.
    if (agent.device_type() == core::Agent::kAmdCpuDevice && !mem_flag_.ui32.HostAccess) {
      return HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
    }

    // Return disallowed by default if memory is coarse
    // grained or extended scope fine grained without regard to link type
    if (fine_grain() == false) {
      return HSA_AMD_MEMORY_POOL_ACCESS_DISALLOWED_BY_DEFAULT;
    }

    // Return disallowed by default if memory is fine
    // grained and requesting device is connected via xGMI link
    if (agent.HiveId() == owner()->HiveId()) {
      return HSA_AMD_MEMORY_POOL_ACCESS_DISALLOWED_BY_DEFAULT;
    }

    // Return never allowed if memory is fine grained
    // link type is not xGMI i.e. link is PCIe
    return HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
  }

  // Return never allowed if above conditions are not satisified
  // This can happen when memory pool references neither system
  // or device local memory
  return HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
}

hsa_status_t MemoryRegion::GetAgentPoolInfo(
    const core::Agent& agent, hsa_amd_agent_memory_pool_info_t attribute,
    void* value) const {
  const uint32_t node_id_from = agent.node_id();
  const uint32_t node_id_to = owner()->node_id();

  const core::Runtime::LinkInfo link_info =
      core::Runtime::runtime_singleton_->GetLinkInfo(node_id_from, node_id_to);

  const hsa_amd_memory_pool_access_t access_type = GetAccessInfo(agent, link_info);

  switch (attribute) {
    case HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS:
      *((hsa_amd_memory_pool_access_t*)value) = access_type;
      break;
    case HSA_AMD_AGENT_MEMORY_POOL_INFO_NUM_LINK_HOPS:
      *((uint32_t*)value) =
          (access_type != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED)
              ? link_info.num_hop
              : 0;
      break;
    case HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO:
      memset(value, 0, sizeof(hsa_amd_memory_pool_link_info_t));
      if ((access_type != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) &&
          (link_info.num_hop > 0)) {
        memcpy(value, &link_info.info, sizeof(hsa_amd_memory_pool_link_info_t));
      }
      break;
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t MemoryRegion::AllowAccess(uint32_t num_agents,
                                       const hsa_agent_t* agents,
                                       const void* ptr, size_t size) const {
  if (num_agents == 0 || agents == NULL || ptr == NULL || size == 0) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if (!IsSystem() && !IsLocalMemory()) {
    return HSA_STATUS_ERROR;
  }

  // Reject agents that cannot access this pool, as hsa_amd_agents_allow_access is documented
  // to do. Otherwise granting a CPU access to a heap it cannot map returns success and then
  // faults on the first dereference, because mem_flags below force HostAccess on regardless.
  // Use the caller's list, before the fragment union widens it with agents it did not name.
  if (IsLocalMemory()) {
    for (uint32_t i = 0; i < num_agents; ++i) {
      const core::Agent* agent = core::Agent::Convert(agents[i]);
      // Invalid agents are reported as HSA_STATUS_ERROR_INVALID_AGENT further below.
      if (agent == NULL || !agent->IsValid() ||
          agent->device_type() != core::Agent::kAmdCpuDevice)
        continue;

      const core::Runtime::LinkInfo link_info = core::Runtime::runtime_singleton_->GetLinkInfo(
          agent->node_id(), owner()->node_id());
      if (GetAccessInfo(*agent, link_info) == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }

  // Adjust for fragments.  Make accessibility sticky for fragments since this will satisfy the
  // union of accessible agents between the fragments in the block.
  hsa_amd_pointer_info_t info = {};
  uint32_t agent_count = 0;
  hsa_agent_t* accessible = nullptr;
  MAKE_SCOPE_GUARD([&]() { free(accessible); });
  core::Runtime::PtrInfoBlockData blockInfo = {};
  std::vector<uint64_t> union_agents;
  info.size = sizeof(info);

  std::lock_guard<std::mutex> lock(access_lock_);

  if (core::Runtime::runtime_singleton_->PtrInfo(const_cast<void*>(ptr), &info, malloc,
                                                 &agent_count, &accessible,
                                                 &blockInfo) == HSA_STATUS_SUCCESS) {
    /*  Thunk may return type = HSA_EXT_POINTER_TYPE_UNKNOWN for userptrs */
    if (info.type != HSA_EXT_POINTER_TYPE_UNKNOWN &&
        (blockInfo.length != size || info.sizeInBytes != size)) {
      for (int i = 0; i < num_agents; i++) union_agents.push_back(agents[i].handle);
      for (int i = 0; i < agent_count; i++) union_agents.push_back(accessible[i].handle);
      std::sort(union_agents.begin(), union_agents.end());
      const auto& last = std::unique(union_agents.begin(), union_agents.end());
      union_agents.erase(last, union_agents.end());

      agents = reinterpret_cast<hsa_agent_t*>(&union_agents[0]);
      num_agents = union_agents.size();
      size = blockInfo.length;
      ptr = blockInfo.base;
    }
  }

  bool cpu_in_list = false;

  std::vector<uint32_t> whitelist_nodes;
  for (uint32_t i = 0; i < num_agents; ++i) {
    core::Agent* agent = core::Agent::Convert(agents[i]);
    if (agent == NULL || !agent->IsValid()) {
      return HSA_STATUS_ERROR_INVALID_AGENT;
    }

    switch (agent->device_type()) {
    case core::Agent::kAmdGpuDevice:
      whitelist_nodes.push_back(agent->node_id());
      break;
    case core::Agent::kAmdCpuDevice:
      cpu_in_list = true;
      break;
    case core::Agent::kAmdAieDevice:
    default:
      return HSA_STATUS_ERROR_INVALID_AGENT;
    }
  }

  if (whitelist_nodes.size() == 0 && IsSystem()) {
    assert(cpu_in_list);
    // This is a system region and only CPU agents in the whitelist.
    // Remove old mappings.
    owner()->driver().MakeMemoryUnresident(ptr);
    return HSA_STATUS_SUCCESS;
  }

  // If this is a local memory region, the owning gpu always needs to be in
  // the whitelist.
  if (IsLocalMemory() &&
      std::find(whitelist_nodes.begin(), whitelist_nodes.end(), owner()->node_id()) ==
          whitelist_nodes.end()) {
    whitelist_nodes.push_back(owner()->node_id());
  }

  HsaMemFlags mem_flags = mem_flag_;
  mem_flags.ui32.HostAccess |= (cpu_in_list) ? 1 : 0;

  {  // Sequence with pointer info since queries to other fragments of the block may be adjusted by
     // this call.
    std::shared_lock<std::shared_mutex> lock(core::Runtime::runtime_singleton_->memory_lock_);
    uint64_t alternate_va = 0;
    if (owner()->driver().MakeMemoryResident(ptr, size, &alternate_va, &mem_flags,
                                             whitelist_nodes.size(),
                                             whitelist_nodes.data()) != HSA_STATUS_SUCCESS) {
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t MemoryRegion::CanMigrate(const MemoryRegion& dst,
                                      bool& result) const {
  // TODO: not implemented yet.
  result = false;
  return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
}

hsa_status_t MemoryRegion::Migrate(uint32_t flag, const void* ptr) const {
  // TODO: not implemented yet.
  return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
}

hsa_status_t MemoryRegion::Lock(uint32_t num_agents, const hsa_agent_t* agents,
                                void* host_ptr, size_t size, uint32_t flags,
                                void** agent_ptr) const {
  if (!IsSystem()) {
    return HSA_STATUS_ERROR;
  }

  if (full_profile()) {
    // For APU, any host pointer is always accessible by the gpu.
    *agent_ptr = host_ptr;
    return HSA_STATUS_SUCCESS;
  }

  std::vector<HSAuint32> whitelist_nodes;
  if (num_agents == 0 || agents == NULL) {
    // Map to all GPU agents.
    whitelist_nodes = core::Runtime::runtime_singleton_->gpu_ids();
  } else {
    for (uint32_t i = 0; i < num_agents; ++i) {
      core::Agent* agent = core::Agent::Convert(agents[i]);
      if (agent == NULL || !agent->IsValid()) {
        return HSA_STATUS_ERROR_INVALID_AGENT;
      }

      switch (agent->device_type()) {
      case core::Agent::kAmdGpuDevice:
        whitelist_nodes.push_back(agent->node_id());
        break;
      case core::Agent::kAmdCpuDevice:
        // Do nothing.
        break;
      case core::Agent::kAmdAieDevice:
      default:
        return HSA_STATUS_ERROR_INVALID_AGENT;
      }
    }
  }

  if (whitelist_nodes.size() == 0) {
    // No GPU agents in the whitelist. So no need to register and map since the
    // platform only has CPUs.
    *agent_ptr = host_ptr;
    return HSA_STATUS_SUCCESS;
  }
  HsaMemFlags local_mem_flag = mem_flag_;
  if (flags & HSA_AMD_MEMORY_POOL_UNCACHED_FLAG) {
    local_mem_flag.ui32.Uncached = 1;
    local_mem_flag.ui32.CoarseGrain = 0;
    local_mem_flag.ui32.ExtendedCoherent = 0;
  }

  // Call kernel driver to register and pin the memory.
  if (owner()->driver().RegisterMemory(host_ptr, size, local_mem_flag) ==
      HSA_STATUS_SUCCESS) {
    uint64_t alternate_va = 0;
    if (owner()->driver().MakeMemoryResident(host_ptr, size, &alternate_va, &local_mem_flag,
                                             whitelist_nodes.size(),
                                             whitelist_nodes.data()) == HSA_STATUS_SUCCESS) {
      if (alternate_va != 0) {
        *agent_ptr = reinterpret_cast<void*>(alternate_va);
      } else {
        *agent_ptr = host_ptr;
      }

      return HSA_STATUS_SUCCESS;
    }
    owner()->driver().DeregisterMemory(host_ptr);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  return HSA_STATUS_ERROR;
}

hsa_status_t MemoryRegion::Unlock(void* host_ptr) const {
  if (!IsSystem()) {
    return HSA_STATUS_ERROR;
  }

  if (full_profile()) {
    return HSA_STATUS_SUCCESS;
  }

  // Lock leaves a userptr registration or an SVM registration (no thunk
  // object). Any other object at host_ptr reserved this VA after the lock's
  // registration was retired as stale; unmapping would tear down its mapping.
  // The registration is already gone, so there is nothing left to unlock.
  HsaPointerInfo info = {};
  if (HSAKMT_CALL(hsaKmtQueryPointerInfo(host_ptr, &info)) == HSAKMT_STATUS_SUCCESS &&
      info.Type != HSA_POINTER_REGISTERED_USER && info.Type != HSA_POINTER_UNKNOWN) {
    return HSA_STATUS_SUCCESS;
  }

  if (owner()->driver().MakeMemoryUnresident(host_ptr) != HSA_STATUS_SUCCESS) {
    assert(false && "Failed to unmap host pointer");
  }
  if (owner()->driver().DeregisterMemory(host_ptr) != HSA_STATUS_SUCCESS) {
    assert(false && "Failed to deregister host pointer");
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t MemoryRegion::AssignAgent(void* ptr, size_t size,
                                       const core::Agent& agent,
                                       hsa_access_permission_t access) const {
  return HSA_STATUS_SUCCESS;
}

void MemoryRegion::Trim() const {
  fragment_allocator_.trim();
  signal_fragment_allocator_.trim();
}

void* MemoryRegion::BlockAllocator::alloc(size_t request_size, size_t& allocated_size) const {
  size_t bsize = AlignUp(request_size, block_size());

  // The block's driver identity is reconstructed from base address and length
  // on free (see BlockAllocator::free), so the handle is not retained here.
  core::DriverMemoryHandle handle{};
  core::MemoryRegion::AllocateFlags flags = core::MemoryRegion::AllocateDirect | flags_;
  if (region_.IsLocalMemory()) flags |= core::MemoryRegion::AllocateRestrict;

  hsa_status_t err = region_.AllocateImpl(bsize, flags, 0, &handle);
  if (err != HSA_STATUS_SUCCESS)
    throw AMD::hsa_exception(err, "MemoryRegion::BlockAllocator::alloc failed.");
  assert(handle.vaddr != nullptr && "Region returned nullptr on success.");

  allocated_size = bsize;
  return handle.vaddr;
}

}  // namespace amd
}  // namespace rocr
