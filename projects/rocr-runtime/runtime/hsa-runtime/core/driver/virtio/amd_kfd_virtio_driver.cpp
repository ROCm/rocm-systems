////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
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

#include "core/inc/amd_virtio_driver.h"
#include "hsakmt/hsakmt_virtio.h"

#include <link.h>
#include <vector>
#include <amdgpu_drm.h>

#include "core/inc/amd_gpu_agent.h"
#include "core/inc/amd_memory_region.h"
#include "core/inc/runtime.h"
#include "core/util/memory.h"
#include "core/util/os.h"

extern r_debug _amdgpu_r_debug;

namespace rocr {
namespace AMD {

// Deliberately not page-aligned: Runtime::MappedHandleAllowedAgent::EnableAccess's CPU-agent
// path maps GetDeviceFd() at driver_handle.mmap_offset, and neither CreateShareableHandle nor
// ImportMemoryHandle below can produce a real VIRTGPU_MAP offset yet (vamdgpu_bo_cpu_map() is
// an unimplemented stub, see hsakmt_virtio_amdgpu.c). Using this sentinel makes that mmap()
// fail outright (EINVAL) instead of silently aliasing whatever real resource sits at
// file-offset 0; GPU-only access (Map()/Unmap() below) is unaffected.
static constexpr uint64_t kInvalidMmapOffset = ~uint64_t(0);

__forceinline uint64_t drm_perm(hsa_access_permission_t perm) {
  uint64_t flags = 0;

  if (perm & HSA_ACCESS_PERMISSION_RO)
    flags |= AMDGPU_VM_PAGE_READABLE;
  if (perm & HSA_ACCESS_PERMISSION_WO)
    flags |= AMDGPU_VM_PAGE_WRITEABLE;
  if (perm & HSA_ACCESS_PERMISSION_EX)
    flags |= AMDGPU_VM_PAGE_EXECUTABLE;

  return flags;
}

__forceinline HSA_QUEUE_PRIORITY HsaInternalToKfdPriority(
    HSA::hsa_amd_queue_priority_internal_t priority) {
  switch (priority) {
  case HSA::HSA_AMD_QUEUE_PRIORITY_LOW:
    return HSA_QUEUE_PRIORITY_MINIMUM;
  case HSA::HSA_AMD_QUEUE_PRIORITY_NORMAL:
    return HSA_QUEUE_PRIORITY_NORMAL;
  case HSA::HSA_AMD_QUEUE_PRIORITY_HIGH:
    return HSA_QUEUE_PRIORITY_HIGH;
  case HSA::HSA_AMD_QUEUE_PRIORITY_MAXIMUM:
    return HSA_QUEUE_PRIORITY_MAXIMUM;
  default:
    return HSA_QUEUE_PRIORITY_NORMAL;
  }
}

KfdVirtioDriver::KfdVirtioDriver(std::string devnode_name)
    : core::Driver(core::DriverType::KFD_VIRTIO, std::move(devnode_name)) {}

hsa_status_t KfdVirtioDriver::DiscoverDriver(std::unique_ptr<core::Driver>& driver) {
  auto tmp_driver = std::unique_ptr<core::Driver>(new KfdVirtioDriver(""));

  if (tmp_driver->Open() == HSA_STATUS_SUCCESS) {
    driver = std::move(tmp_driver);
    return HSA_STATUS_SUCCESS;
  }

  return HSA_STATUS_ERROR;
}

hsa_status_t KfdVirtioDriver::Open() {
  return vhsaKmtOpenKFD() == HSAKMT_STATUS_SUCCESS ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR;
}

hsa_status_t KfdVirtioDriver::Close() {
  return vhsaKmtCloseKFD() == HSAKMT_STATUS_SUCCESS ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR;
}

hsa_status_t KfdVirtioDriver::Init() {
  HSAKMT_STATUS ret =
      vhsaKmtRuntimeEnable(&_amdgpu_r_debug, core::Runtime::runtime_singleton_->flag().debug());
  uint32_t caps_mask = 0;

  if (ret != HSAKMT_STATUS_SUCCESS && ret != HSAKMT_STATUS_NOT_SUPPORTED) return HSA_STATUS_ERROR;

  if (vhsaKmtGetRuntimeCapabilities(&caps_mask) != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  core::Runtime::runtime_singleton_->KfdVersion(
      ret != HSAKMT_STATUS_NOT_SUPPORTED,
      !!(caps_mask & HSA_RUNTIME_ENABLE_CAPS_SUPPORTS_CORE_DUMP_MASK));

  if (vhsaKmtGetVersion(&version_) != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  core::Runtime::runtime_singleton_->KfdVersion(version_);

  if (version_.KernelInterfaceMajorVersion == 1 && version_.KernelInterfaceMinorVersion == 0)
    core::g_use_interrupt_wait = false;

  /* Force disable interrupt wait in VIRTIO driver temporarily */
  core::g_use_interrupt_wait = false;

  /* Force disable XNACK in VIRTIO driver temporarily */
  core::Runtime::runtime_singleton_->XnackEnabled(false);

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::ShutDown() {
  HSAKMT_STATUS ret = vhsaKmtRuntimeDisable();
  if (ret != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  ret = vhsaKmtReleaseSystemProperties();

  if (ret != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  return Close();
}

hsa_status_t KfdVirtioDriver::QueryKernelModeDriver(core::DriverQuery query) {
  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::GetSystemProperties(HsaSystemProperties& sys_props) const {
  if (vhsaKmtAcquireSystemProperties(&sys_props) != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::GetNodeProperties(HsaNodeProperties& node_props,
                                                uint32_t node_id) const {
  if (vhsaKmtGetNodeProperties(node_id, &node_props) != HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::GetEdgeProperties(std::vector<HsaIoLinkProperties>& io_link_props,
                                                uint32_t node_id) const {
  if (vhsaKmtGetNodeIoLinkProperties(node_id, io_link_props.size(), io_link_props.data()) !=
      HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::GetMemoryProperties(
    uint32_t node_id, std::vector<HsaMemoryProperties>& mem_props) const {
  if (mem_props.empty()) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if (vhsaKmtGetNodeMemoryProperties(node_id, mem_props.size(), mem_props.data()) !=
      HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::GetCacheProperties(
    uint32_t node_id, uint32_t processor_id, std::vector<HsaCacheProperties>& cache_props) const {
  if (cache_props.empty()) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if (vhsaKmtGetNodeCacheProperties(node_id, 0, cache_props.size(), cache_props.data()) !=
      HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::GetDeviceHandle(uint32_t node_id, void** device_handle) const {
  assert(device_handle != nullptr);

  if (vhsaKmtGetAMDGPUDeviceHandle(node_id, device_handle) != HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::GetDeviceFd(uint32_t node_id, int *fd) const {
  assert(fd != nullptr);

  amdgpu_device_handle device_handle;
  if (GetDeviceHandle(node_id, reinterpret_cast<void**>(&device_handle)) != HSA_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  const int device_fd = vamdgpu_device_get_fd(device_handle);
  if (device_fd < 0) return HSA_STATUS_ERROR;

  *fd = device_fd;
  return HSA_STATUS_SUCCESS;
}


hsa_status_t KfdVirtioDriver::GetClockCounters(uint32_t node_id,
                                               HsaClockCounters* clock_counter) const {
  assert(clock_counter != nullptr);

  if (vhsaKmtGetClockCounters(node_id, clock_counter) != HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::SetTrapHandler(uint32_t node_id, const void* base, uint64_t base_size,
                                             const void* buffer_base,
                                             uint64_t buffer_base_size) const {
  if (vhsaKmtSetTrapHandler(node_id, const_cast<void*>(base), base_size,
                            const_cast<void*>(buffer_base),
                            buffer_base_size) != HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::AllocateMemory(const core::MemoryRegion& mem_region,
                                             core::MemoryRegion::AllocateFlags alloc_flags,
                                             size_t size, uint32_t agent_node_id,
                                             core::DriverMemoryHandle* handle) {
  const MemoryRegion& m_region(static_cast<const MemoryRegion&>(mem_region));
  HsaMemFlags kmt_alloc_flags(m_region.mem_flags());
  HSAKMT_STATUS ret;
  void* mem = nullptr;

  // Fills the caller's handle from whatever mem holds: a VA for fragment and
  // mapped allocations, or the opaque memory-only handle for NoAddress
  // allocations. Both are the allocation word reinterpreted as uint64_t.
  auto populate_handle = [&]() {
    handle->handle = reinterpret_cast<uint64_t>(mem);
    handle->vaddr = mem;
    handle->size = size;
    handle->owner = this;
    handle->owns_allocation = true;
  };

  // A region may already carry execute permission, e.g. a device kernarg
  // region. Requests only add it.
  if (alloc_flags & core::MemoryRegion::AllocateExecutable)
    kmt_alloc_flags.ui32.ExecuteAccess = 1;
  kmt_alloc_flags.ui32.AQLQueueMemory =
      (alloc_flags & core::MemoryRegion::AllocateDoubleMap ? 1 : 0);

  if (m_region.IsSystem() && (alloc_flags & core::MemoryRegion::AllocateNonPaged)) {
    kmt_alloc_flags.ui32.NonPaged = 1;
  }

  // Allocating a memory handle for virtual memory
  kmt_alloc_flags.ui32.NoAddress = !!(alloc_flags & core::MemoryRegion::AllocateMemoryOnly);

  // Allocate pseudo fine grain memory
  kmt_alloc_flags.ui32.CoarseGrain =
      (alloc_flags & core::MemoryRegion::AllocatePCIeRW ? 0 : kmt_alloc_flags.ui32.CoarseGrain);

  kmt_alloc_flags.ui32.NoSubstitute =
      (alloc_flags & core::MemoryRegion::AllocatePinned ? 1 : kmt_alloc_flags.ui32.NoSubstitute);

  kmt_alloc_flags.ui32.GTTAccess =
      (alloc_flags & core::MemoryRegion::AllocateGTTAccess ? 1 : kmt_alloc_flags.ui32.GTTAccess);

  kmt_alloc_flags.ui32.Uncached =
      (alloc_flags & core::MemoryRegion::AllocateUncached ? 1 : kmt_alloc_flags.ui32.Uncached);

  if (m_region.IsLocalMemory()) {
    // Allocate physically contiguous memory. AllocateKfdMemory function call
    // will fail if this flag is not supported in KFD.
    kmt_alloc_flags.ui32.Contiguous =
        (alloc_flags & core::MemoryRegion::AllocateContiguous ? 1
                                                              : kmt_alloc_flags.ui32.Contiguous);
  }

  //// Only allow using the suballocator for ordinary VRAM.
  if (m_region.IsLocalMemory() && !kmt_alloc_flags.ui32.NoAddress) {
    bool subAllocEnabled = !core::Runtime::runtime_singleton_->flag().disable_fragment_alloc();
    // Avoid modifying executable or queue allocations.
    bool useSubAlloc = subAllocEnabled;
    useSubAlloc &= ((alloc_flags & (~core::MemoryRegion::AllocateRestrict)) == 0);

    if (useSubAlloc) {
      mem = m_region.fragment_alloc(size);

      if ((alloc_flags & core::MemoryRegion::AllocateAsan)) {
        // TODO: Implement ASAN support for VIRTIO driver
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      }

      populate_handle();
      return HSA_STATUS_SUCCESS;
    }
  }

  const uint32_t node_id = (alloc_flags & core::MemoryRegion::AllocateGTTAccess)
      ? agent_node_id
      : m_region.owner()->node_id();

  //// Allocate memory.
  //// If it fails attempt to release memory from the block allocator and retry.
  ret = vhsaKmtAllocMemory(node_id, size, kmt_alloc_flags, &mem);
  if (ret != HSAKMT_STATUS_SUCCESS) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  if (mem == nullptr) {
    m_region.owner()->Trim();
    ret = vhsaKmtAllocMemory(node_id, size, kmt_alloc_flags, &mem);
    if (ret != HSAKMT_STATUS_SUCCESS) {
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
  }

  if (mem != nullptr) {
    if (kmt_alloc_flags.ui32.NoAddress) {
      populate_handle();
      return HSA_STATUS_SUCCESS;
    }

    // Commit the memory.
    // For system memory, on non-restricted allocation, map it to all GPUs. On
    // restricted allocation, only CPU is allowed to access by default, so
    // no need to map
    // For local memory, only map it to the owning GPU. Mapping to other GPU,
    // if the access is allowed, is performed on AllowAccess.
    HsaMemFlags mem_flags = m_region.mem_flags();
    size_t map_node_count = 1;
    const uint32_t owner_node_id = m_region.owner()->node_id();
    const uint32_t* map_node_id = &owner_node_id;

    if (m_region.IsSystem()) {
      if ((alloc_flags & core::MemoryRegion::AllocateRestrict) == 0) {
        // Map to all GPU agents.
        map_node_count = core::Runtime::runtime_singleton_->gpu_ids().size();

        if (map_node_count == 0) {
          // No need to pin since no GPU in the platform.
          populate_handle();
          return HSA_STATUS_SUCCESS;
        }

        map_node_id = &core::Runtime::runtime_singleton_->gpu_ids()[0];
      } else {
        // No need to pin it for CPU exclusive access.
        populate_handle();
        return HSA_STATUS_SUCCESS;
      }
    }

    uint64_t alternate_va = 0;
    const bool is_resident =
        (MakeMemoryResident(mem, size, &alternate_va, &mem_flags, map_node_count, map_node_id) ==
         HSA_STATUS_SUCCESS);

    const bool require_pinning =
        (!m_region.full_profile() || m_region.IsLocalMemory() || m_region.IsScratch());

    if (require_pinning && !is_resident) {
      vhsaKmtFreeMemory(mem, size);
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }

    if ((alloc_flags & core::MemoryRegion::AllocateAsan)) {
      // TODO: Implement ASAN support for VIRTIO driver
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
    populate_handle();
    return HSA_STATUS_SUCCESS;
  }

  return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
}

hsa_status_t KfdVirtioDriver::FreeMemory(const core::DriverMemoryHandle& handle) {
  void* mem = reinterpret_cast<void*>(handle.handle);
  MakeMemoryUnresident(mem);
  return vhsaKmtFreeMemory(mem, handle.size) == HSAKMT_STATUS_SUCCESS ? HSA_STATUS_SUCCESS
                                                                      : HSA_STATUS_ERROR;
}

hsa_status_t KfdVirtioDriver::AllocateScratchMemory(uint32_t node_id, uint64_t size,
                                                    void** mem) const {
  assert(mem != nullptr);
  assert(size != 0);

  HsaMemFlags flags = {};
  flags.ui32.Scratch = 1;
  flags.ui32.HostAccess = 1;
  void* ptr = nullptr;

  HSAKMT_STATUS ret = vhsaKmtAllocMemory(node_id, size, flags, &ptr);
  if (ret != HSAKMT_STATUS_SUCCESS || ptr == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  *mem = ptr;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::RegisterMemory(void* ptr, uint64_t size,
                                             HsaMemFlags mem_flags) const {
  assert(ptr != nullptr);
  assert(size != 0);

  if (vhsaKmtRegisterMemoryWithFlags(ptr, size, mem_flags) != HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::DeregisterMemory(void* ptr) const {
  if (vhsaKmtDeregisterMemory(ptr) != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::AvailableMemory(uint32_t node_id, uint64_t* available_size) const {
  assert(available_size != nullptr);

  if (vhsaKmtAvailableMemory(node_id, available_size) != HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::MakeMemoryResident(const void* mem, size_t size,
                                                 uint64_t* alternate_va,
                                                 const HsaMemFlags* mem_flags,
                                                 uint32_t num_nodes, const uint32_t* nodes) const {
  assert(mem != nullptr);
  assert(size != 0);

  if (mem_flags == nullptr && nodes == nullptr) {
    if (vhsaKmtMapMemoryToGPU(const_cast<void*>(mem), size, alternate_va) != HSAKMT_STATUS_SUCCESS)
      return HSA_STATUS_ERROR;
  } else if (mem_flags != nullptr && nodes != nullptr) {
    if (vhsaKmtMapMemoryToGPUNodes(const_cast<void*>(mem), size, alternate_va, *mem_flags,
                                   num_nodes,
                                   const_cast<uint32_t*>(nodes)) != HSAKMT_STATUS_SUCCESS)
      return HSA_STATUS_ERROR;
  } else {
    debug_print("Invalid memory flags ptr:%p nodes ptr:%p\n", mem_flags, nodes);
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::MakeMemoryUnresident(const void* mem) const {
  vhsaKmtUnmapMemoryToGPU(const_cast<void*>(mem));
  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::CreateQueue(uint32_t node_id, HSA_QUEUE_TYPE type, uint32_t queue_pct,
                                          HSA::hsa_amd_queue_priority_internal_t priority, uint32_t sdma_engine_id,
                                          void* queue_addr, uint64_t queue_size_bytes,
                                          uint64_t queue_metadata_size_bytes, HsaEvent* event,
                                          HsaQueueResource& queue_resource) const {
  HSA_QUEUE_PRIORITY kfd_priority = HsaInternalToKfdPriority(priority);

  if (vhsaKmtCreateQueueV2(node_id, type, queue_pct, kfd_priority, sdma_engine_id, queue_addr,
                           queue_size_bytes, queue_metadata_size_bytes, event,
                           &queue_resource) != HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::DestroyQueue(HSA_QUEUEID queue_id) const {
  if (vhsaKmtDestroyQueue(queue_id) != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::UpdateQueue(HSA_QUEUEID queue_id, uint32_t queue_percentage,
                                          HSA::hsa_amd_queue_priority_internal_t priority, void* queue_mem,
                                          uint64_t queue_size, HsaEvent* event) const {
  HSA_QUEUE_PRIORITY kfd_priority = HsaInternalToKfdPriority(priority);

  if (vhsaKmtUpdateQueue(queue_id, queue_percentage, kfd_priority, queue_mem, queue_size, event) !=
      HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::SetQueueCUMask(HSA_QUEUEID queue_id, uint32_t num_cu_mask,
                                             uint32_t* cu_mask) const {
  if (vhsaKmtSetQueueCUMask(queue_id, num_cu_mask, cu_mask) != HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::AllocQueueGWS(HSA_QUEUEID queue_id, uint32_t num_GWS,
                                            uint32_t* GWS) const {
  if (vhsaKmtAllocQueueGWS(queue_id, num_GWS, GWS) != HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::ExportMemoryHandle(const core::Agent& agent,
                                                 const core::DriverMemoryHandle& handle,
                                                 core::ShareType type, void* export_handle) {
  (void)agent;
  if (export_handle == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  switch (type) {
  case core::ShareType::DMABUF_FD: {
    int dmabuf_fd_res = -1;
    size_t offset_res = 0;
    // After CreateShareableHandle handle.handle is the libdrm bo and the VA is in handle.vaddr
    void* addr = handle.vaddr ? handle.vaddr : reinterpret_cast<void*>(handle.handle);
    HSAKMT_STATUS status =
        vhsaKmtExportDMABufHandle(addr, handle.size, &dmabuf_fd_res, &offset_res);
    if (status != HSAKMT_STATUS_SUCCESS) {
      if (status == HSAKMT_STATUS_INVALID_PARAMETER) {
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }

    *static_cast<int*>(export_handle) = dmabuf_fd_res;
    return HSA_STATUS_SUCCESS;
  }
  case core::ShareType::FABRIC_HANDLE:
    return HSA_STATUS_ERROR;
  default:
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
}

hsa_status_t KfdVirtioDriver::ImportMemoryHandle(const core::Agent& agent, core::DriverMemoryHandle* handle,
                                                 core::ShareType type, void* import_handle,
                                                 void* mem) {
  (void)mem;
  if (handle == nullptr || import_handle == nullptr)
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  switch (type) {
  case core::ShareType::DMABUF_FD: {
    const int dmabuf_fd = static_cast<const core::DriverMemoryHandle*>(import_handle)->dmabuf_fd;
    const auto& gpu_agent = static_cast<const GpuAgent&>(agent);
    amdgpu_bo_import_result res;
    auto ret = vamdgpu_bo_import(
        gpu_agent.libDrmDev(), amdgpu_bo_handle_type_dma_buf_fd, dmabuf_fd, &res);
    if (ret)
      return HSA_STATUS_ERROR;

    *handle = core::DriverMemoryHandle{reinterpret_cast<uint64_t>(res.buf_handle)};
    handle->size = res.alloc_size;
    handle->owner = this;
    // vamdgpu_bo_import creates a distinct bo per import, so this handle owns it.
    handle->owns_allocation = true;
    // See kInvalidMmapOffset: a cross-process import (e.g. Runtime::MappedHandleAllowedAgent::
    // EnableAccess's "no region/drm_owner" re-import) needs this to force CPU mmap to fail
    // rather than succeed at the wrong offset.
    handle->mmap_offset = kInvalidMmapOffset;
    return HSA_STATUS_SUCCESS;
  }
  case core::ShareType::FABRIC_HANDLE:
    return HSA_STATUS_ERROR;
  default:
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
}

hsa_status_t KfdVirtioDriver::Map(const core::DriverMemoryHandle& handle, void* mem, size_t offset,
                                  size_t size, hsa_access_permission_t perms, uint32_t node_id) {
  const auto ldrm_bo = reinterpret_cast<amdgpu_bo_handle>(handle.handle);
  if (!ldrm_bo)
    return HSA_STATUS_ERROR;

  if (vamdgpu_bo_va_op(ldrm_bo, offset, size, reinterpret_cast<uint64_t>(mem),
                       drm_perm(perms), AMDGPU_VA_OP_MAP) != 0)
    return HSA_STATUS_ERROR;

  // CPU side of the mapping: blob-map the allocation at the reserved VA, honoring the
  // caller's requested CPU access permission instead of always mapping it read-write.
  if (vhsaKmtVirtioMapHandleToVA(reinterpret_cast<void*>(handle.handle), mem, size,
                                PermissionsToMmapFlags(perms)) != HSAKMT_STATUS_SUCCESS) {
    vamdgpu_bo_va_op(ldrm_bo, offset, size, reinterpret_cast<uint64_t>(mem), 0,
                     AMDGPU_VA_OP_UNMAP);
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::Unmap(const core::DriverMemoryHandle& handle, void* mem, size_t offset,
                                    size_t size, uint32_t node_id) {
  const auto ldrm_bo = reinterpret_cast<amdgpu_bo_handle>(handle.handle);
  if (!ldrm_bo)
    return HSA_STATUS_ERROR;

  if (vhsaKmtVirtioUnmapHandleFromVA(mem, size) != HSAKMT_STATUS_SUCCESS)
    debug_print("KfdVirtioDriver::Unmap: blob unmap failed for va=%p size=%zx\n", mem, size);

  if (vamdgpu_bo_va_op(ldrm_bo, offset, size, reinterpret_cast<uint64_t>(mem), 0,
                      AMDGPU_VA_OP_UNMAP) != 0)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::CreateShareableHandle(core::DriverMemoryHandle* handle,
                                                    const core::Agent& agent, uint64_t* offset) {
  // KNOWN GAP: handle->mmap_offset is set to kInvalidMmapOffset below (see its definition) --
  // this driver can't yet produce a real CPU mmap offset for a shareable handle. GPU-only
  // access (the Map()/Unmap() path above) is unaffected. The dmabuf fd is exported lazily
  // when access is set.
  if (handle == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  if (offset != nullptr) *offset = 0;

  void* mem = reinterpret_cast<void*>(handle->handle);
  const size_t size = handle->size;

  core::DriverMemoryHandle src_alloc = {};
  src_alloc.handle = handle->handle;
  src_alloc.size = size;

  int source_fd = -1;
  hsa_status_t ret = ExportMemoryHandle(agent, src_alloc, core::ShareType::DMABUF_FD, &source_fd);
  if (ret != HSA_STATUS_SUCCESS) return ret;

  core::DriverMemoryHandle source_handle = {};
  source_handle.dmabuf_fd = source_fd;

  core::DriverMemoryHandle target_handle = {};
  ret = ImportMemoryHandle(agent, &target_handle, core::ShareType::DMABUF_FD, &source_handle, mem);
  // ImportMemoryHandle (DMABUF_FD) resolves source_fd via drmPrimeFDToHandle(), which
  // duplicates the GEM reference without taking ownership of the fd, so closing it here
  // is correct regardless of whether import above succeeded or failed.
  rocr::os::DmaBufClose(&source_fd);
  if (ret != HSA_STATUS_SUCCESS) return ret;

  // handle->handle becomes the imported bo; the allocation stays in vaddr until destroy
  handle->handle = target_handle.handle;
  handle->vaddr = mem;
  handle->size = size;
  handle->dmabuf_fd = -1;
  handle->mmap_offset = kInvalidMmapOffset;
  handle->owner = this;
  handle->owns_allocation = true;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::DestroyMemoryHandle(core::DriverMemoryHandle* handle) {
  hsa_status_t ret = rocr::os::DmaBufClose(&handle->dmabuf_fd);

  // release everything even if an earlier step fails
  const auto ldrm_bo = reinterpret_cast<amdgpu_bo_handle>(handle->handle);
  if (ldrm_bo != nullptr && vamdgpu_bo_free(ldrm_bo) != 0) ret = HSA_STATUS_ERROR;

  if (handle->vaddr != nullptr) {
    MakeMemoryUnresident(handle->vaddr);
    if (vhsaKmtFreeMemory(handle->vaddr, handle->size) != HSAKMT_STATUS_SUCCESS)
      ret = HSA_STATUS_ERROR;
  }

  // Sole teardown path for a CreateShareableHandle handle (per the Driver::DestroyMemoryHandle
  // contract, called exactly once); zeroing here also makes a stray second call a no-op
  // instead of a double-free.
  *handle = {};
  return ret;
}

hsa_status_t KfdVirtioDriver::GetTileConfig(uint32_t node_id, HsaGpuTileConfig* config) const {
  if (vhsaKmtGetTileConfig(node_id, config) != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::SPMAcquire(uint32_t node_id) const {
  if (vhsaKmtSPMAcquire(node_id) != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::SPMRelease(uint32_t node_id) const {
  if (vhsaKmtSPMRelease(node_id) != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::SPMSetDestBuffer(uint32_t node_id, uint32_t size, uint32_t* timeout,
                                               uint32_t* size_copied, void* dest,
                                               bool* is_data_loss) const {
  if (vhsaKmtSPMSetDestBuffer(node_id, size, timeout, size_copied, dest, is_data_loss) !=
      HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::OpenSMI(uint32_t node_id, int* fd) const {
  if (vhsaKmtOpenSMI(node_id, fd) != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::GetWallclockFrequency(uint32_t node_id, uint64_t* frequency) const {
  assert(frequency != nullptr);

  amdgpu_gpu_info info;
  amdgpu_device_handle handle;
  if (GetDeviceHandle(node_id, reinterpret_cast<void**>(&handle)) != HSA_STATUS_SUCCESS)
    return HSA_STATUS_ERROR;

  if (vamdgpu_query_gpu_info(handle, &info) < 0) return HSA_STATUS_ERROR;

  // Reported by libdrm in KHz.
  *frequency = uint64_t(info.gpu_counter_freq) * 1000ull;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::IsModelEnabled(bool* enable) const {
  *enable = false;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::GetQueueSaveAreaInfo(HSA_QUEUEID queue_id, void** address, size_t* size) const {
  assert(address);
  assert(size);

  HsaQueueInfo queue_info = {};

  HSAKMT_STATUS status = vhsaKmtGetQueueInfo(queue_id, &queue_info);
  if (status != HSAKMT_STATUS_SUCCESS) {
    return HSA_STATUS_ERROR;
  }

  *address = queue_info.SaveAreaHeader;
  *size = queue_info.SaveAreaSizeInBytes;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t KfdVirtioDriver::CheckAcceleratorReadiness(core::Agent& agent, bool* ready) const {
  (void)agent;
  (void)ready;
  return HSA_STATUS_ERROR;
}

}  // namespace AMD
}  // namespace rocr
