/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <sys/stat.h>
#include <cinttypes>
#include <cassert>
#include "impl/wddm/gpu_memory.h"
#include "impl/wddm/device.h"
#include "util/utils.h"

/* This file is also built for native Windows; the CPU-view relocation is Linux-only. */
#if defined(__linux__)
#include <sys/mman.h>
#include <cerrno>
#include <cstring>
#endif

using namespace std;

namespace wsl {
namespace thunk {

#if defined(__linux__)
namespace {

/* Relocating a D3DKMTLock2 view is WDDM-only, so these stay here rather than in the runtime's
   os abstraction. */

/* Move a same-length mapping onto target, leaving source unmapped. Equal lengths dodge
   mremap's VM_PFNMAP rejection, so /dev/dxg ranges move too. */
bool RemapView(void* source, void* target, size_t size) {
  if (source == nullptr || target == nullptr || size == 0) return false;
  if (source == target) return true;

  void* moved = ::mremap(source, size, size, MREMAP_MAYMOVE | MREMAP_FIXED, target);
  if (moved == MAP_FAILED) {
    pr_err("[cpu-map] mremap(%p -> %p, %zu) failed: %s\n", source, target, size, strerror(errno));
    return false;
  }
  return moved == target;
}

/* As RemapView, but leaves source mapped so it is never briefly free. Some kernels restrict
   MREMAP_DONTUNMAP to private anonymous mappings and refuse VM_PFNMAP: the caller falls back. */
bool RemapViewKeepSource(void* source, void* target, size_t size) {
  if (source == nullptr || target == nullptr || size == 0) return false;
  if (source == target) return true;

#if defined(MREMAP_DONTUNMAP)
  void* moved =
      ::mremap(source, size, size, MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP, target);
  if (moved != MAP_FAILED) return moved == target;

  pr_err("[cpu-map] mremap(%p -> %p, %zu, DONTUNMAP) failed: %s\n", source, target, size,
         strerror(errno));
#endif
  return false;
}

/* Map an inaccessible range at exactly addr, failing rather than replacing. Reclaims an
   address that was briefly free. */
bool ReserveExact(void* addr, size_t size) {
#if defined(MAP_FIXED_NOREPLACE)
  void* mapped = ::mmap(addr, size, PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
  if (mapped == MAP_FAILED) {
    pr_err("[cpu-map] mmap(%p, %zu, FIXED_NOREPLACE) failed: %s\n", addr, size, strerror(errno));
    return false;
  }
  /* Older kernels ignore MAP_FIXED_NOREPLACE and treat it as a hint, so verify the address. */
  if (mapped != addr) {
    ::munmap(mapped, size);
    return false;
  }
  return true;
#else
  (void)addr;
  (void)size;
  return false;
#endif
}

/* Apply a HsaCpuViewPermission mask to a placed view. Execute is a GPU VM permission and
   has no meaning for a host mapping, so only the read/write bits are honoured. */
ErrorCode ProtectView(void* addr, size_t size, uint32_t permissions) {
  int prot = PROT_NONE;
  if (permissions & HSA_CPU_VIEW_PERMISSION_READ) prot |= PROT_READ;
  if (permissions & HSA_CPU_VIEW_PERMISSION_WRITE) prot |= PROT_READ | PROT_WRITE;

  if (::mprotect(addr, size, prot) != 0) {
    pr_err("[cpu-map] mprotect(%p, %zu, 0x%x) failed: %s\n", addr, size, prot, strerror(errno));
    return ErrorCode::Unknown;
  }
  return ErrorCode::Success;
}

/* Replace a range with an inaccessible anonymous reservation, so the VA stays ours. */
bool UncommitRange(void* addr, size_t size) {
  if (addr == nullptr || size == 0) return false;

  void* mapped = ::mmap(addr, size, PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
  if (mapped == MAP_FAILED) {
    pr_err("[cpu-map] mmap(%p, %zu, FIXED) failed: %s\n", addr, size, strerror(errno));
    return false;
  }
  return true;
}

}  // namespace
#endif  // defined(__linux__)

// Base-address alignment a tiled surface requires, derived from its swizzle mode.
//
// An imported graphics surface keeps whatever tiling the exporting driver chose, and the hardware
// addresses a tiled surface in swizzle blocks measured from the base address. If the base is not
// block-aligned the block address computation walks past the end of the mapping, which faults as
// HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION even though every field of the SRD is correct.
//
// hsakmtRuntime::ReserveGpuVirtualAddress defaults to 64KB when no alignment is requested, and
// separately forces GPU_HUGE_PAGE_SIZE (2MB) for anything that size or larger -- 2MB is a multiple
// of every value below, so that override only ever over-aligns. The 64KB default was sufficient
// while 64KB was the largest block any ASIC used, but GFX12's ADDR3 encoding added
// 256KB_2D/256KB_3D, which the GL driver picks for larger render targets -- so a 256KB-swizzled
// renderbuffer could land 64KB-aligned but not 256KB-aligned and fault. ADDR2 also has 256KB modes,
// so the same hazard exists there; it is handled below rather than assumed away.
//
// The caller's 64KB floor, applied at the import site so a small swizzle cannot lower it.
static constexpr gpusize kDefaultVaAlign = 64 * 1024;

static gpusize SwizzleModeAlignment(uint32_t swizzle_mode, int gfx_major) {
  constexpr gpusize k256B = 256;
  constexpr gpusize k4KB = 4 * 1024;
  constexpr gpusize k64KB = 64 * 1024;
  constexpr gpusize k256KB = 256 * 1024;

  if (gfx_major >= 12) {
    // Addr3SwizzleMode (GFX12+).
    switch (swizzle_mode) {
      case 0:  return 0;      // ADDR3_LINEAR - no block, caller's default applies
      case 1:  return k256B;  // ADDR3_256B_2D
      case 2:            // ADDR3_4KB_2D
      case 5:  return k4KB;   // ADDR3_4KB_3D
      case 3:            // ADDR3_64KB_2D
      case 6:  return k64KB;  // ADDR3_64KB_3D
      case 4:            // ADDR3_256KB_2D
      case 7:  return k256KB; // ADDR3_256KB_3D
      default: return k256KB;
    }
  }

  // AddrSwizzleMode (ADDR2, GFX11).
  switch (swizzle_mode) {
    case 0:                 // ADDR_SW_LINEAR
    case 32: return 0;      // ADDR_SW_LINEAR_GENERAL
    case 1: case 2: case 3:
      return k256B;         // ADDR_SW_256B_{S,D,R}
    case 4:  case 5:  case 6:  case 7:   // ADDR_SW_4KB_{Z,S,D,R}
    case 20: case 21: case 22: case 23:  // ADDR_SW_4KB_{Z,S,D,R}_X
      return k4KB;
    case 8:  case 9:  case 10: case 11:  // ADDR_SW_64KB_{Z,S,D,R}
    case 16: case 17: case 18: case 19:  // ADDR_SW_64KB_{Z,S,D,R}_T
    case 24: case 25: case 26: case 27:  // ADDR_SW_64KB_{Z,S,D,R}_X
      return k64KB;
    case 28: case 29: case 30: case 31:  // ADDR_SW_256KB_*_X
      return k256KB;
    default: return k256KB;
  }
}

size_t GpuMemory::CalcChunkNumbers(gpusize size) {
  const auto chunk_size = WDDMDevice::GpuMemoryChunkSize;
  return (size + chunk_size - 1) / chunk_size;
}

gpusize GpuMemory::AdjustSize(gpusize size) const {
  const auto &device_info = device_->DeviceInfo();

  if (device_info.enable_big_page_alignment && desc_.domain == Wkmi::kLocal) {
    uint32_t alignment = device_info.big_page_alignment_size;
    // BigPage is only supported for allocations > bigPageMinAlignment.
    // Also, if bigPageMinAlignment == 0, BigPage optimization is not supported per KMD.
    // We do either LargePage or BigPage alignment, whichever has a higher value.
    if ((device_info.hw_big_page_min_alignment_size > 0) && (size > device_info.hw_big_page_min_alignment_size)) {
      alignment = std::max(alignment, device_info.hw_big_page_min_alignment_size);
      if (size > device_info.hw_big_page_alignment_size)
        alignment = std::max(alignment, device_info.hw_big_page_alignment_size);
    }
    if (alignment > 0)
      size = rocr::AlignUp(size, alignment);
  } else {
    const size_t min_size = 4096;
    size = rocr::AlignUp(size, min_size);
  }
  return size;
}

GpuMemory::GpuMemory(WDDMDevice *device) : device_(device) {
  num_allocations_ = 0;
  // alloc_handle_ is intentionally zero-initialized so that alloc_handles_ptr_
  // can safely point to it as a default, always-valid single allocation handle.
  alloc_handle_ = 0;
  alloc_handles_ptr_ = &alloc_handle_;
  resource_ = 0;
  mem_fd_ = -1;
}

GpuMemory::~GpuMemory() {
  ReleasePeers();
  // Release the Lock2 pin before tearing down the allocation handles, since
  // DestroyAllocation invalidates the handles Unlock2 needs.
  UnlockSystemMemory();
  // Unlock2 munmaps cpu_lock_addr_, not cpu_view_va_. Drop a live grant through the path
  // that uncommits the view, or it outlives the allocation as a writable mapping.
  if (cpu_view_va_ != nullptr) CpuUnmapFromVa(cpu_view_va_, desc_.size);
  CpuUnmap();
  // A peer view maps the owner's VA. The owner frees that reservation.
  if (owner_ == nullptr) {
    FreeGpuVirtualAddress(GpuAddress(), Size());
    if (desc_.handle_ape_addr > 0)
      dxg_runtime->HandleApertureFree(desc_.handle_ape_addr);
  }
  FreePhysicalMemory();
}

ErrorCode GpuMemory::Init(const GpuMemoryCreateInfo &create_info) {
  desc_.domain = create_info.domain;
  desc_.adapter_luid = device_->GetLuid();
  desc_.client_size = create_info.size;
  desc_.alignment = create_info.alignment;
  desc_.mem_flags = create_info.mem_flags;
  desc_.engine_flag = create_info.engine_flag;
  desc_.flags.is_virtual = create_info.flags.virtual_alloc;
  desc_.flags.is_physical_only = create_info.flags.physical_only;
  desc_.flags.is_physical_contiguous = create_info.flags.physical_contiguous;
  desc_.flags.is_imported_sys_memfd = create_info.flags.sysmem_ipc_sig_importer;
  desc_.flags.is_sysmem_exporter = create_info.flags.sysmem_ipc_sig_exporter;
  desc_.flags.is_va_required = create_info.flags.alloc_va;
  desc_.flags.is_blit_kernel_object = create_info.flags.blit_kernel_object;

  /* we can't tell the allocation is regular vmm or ipc mem at creation stage,
     they share same creation parameters, so forcing all vram allocations to
     sharable to support IPC mem */
  if (create_info.flags.interprocess ||
      desc_.domain == Wkmi::AllocDomain::kLocal)
    desc_.flags.is_shared = true;

  desc_.flags.is_locked = create_info.flags.locked;
  desc_.size = AdjustSize(desc_.client_size);

  if (IsUserMemory() || IsSystem())
    desc_.cpu_addr = create_info.user_ptr;

  num_allocations_ = CalcChunkNumbers(Size());
  if (num_allocations_ > 1)
    alloc_handles_ptr_ = new WinAllocationHandle[num_allocations_];

  memset(alloc_handles_ptr_, 0, num_allocations_ * sizeof(WinAllocationHandle));

  auto code = ErrorCode::Success;

  if (IsPhysicalOnly()) {
    code = dxg_runtime->HandleApertureAlloc(desc_.size, &desc_.handle_ape_addr);
    return code;
  }

  code = ReserveGpuVirtualAddress(create_info.va_hint, Size(), create_info.alignment);
  if (IsVirtual() || (code != ErrorCode::Success))
      return code;

  auto guard = rocr::MakeScopeGuard([this, &code]() {
    if (code != ErrorCode::Success) {

      if (is_phymem_created) {
        FreePhysicalMemory();
      }
      FreeGpuVirtualAddress(GpuAddress(), Size());
    }
  });
  (void)guard;

  code = CreatePhysicalMemory();
  if (code != ErrorCode::Success)
    return code;

  code = MapGpuVirtualAddress(GpuAddress(), Size());
  if (code != ErrorCode::Success)
    return code;

  code = MakeResident();
  if (code != ErrorCode::Success)
    return code;

  // Pin explicitly locked kSystem backing pages via D3DKMTLock2 so KMD cannot
  // evict/trim them. The locked bit is set from NoSubstitute/AllocatePinned;
  // ordinary fine-grain/kernarg allocations are pageable and D3DKMTLock2 can
  // reject them with STATUS_INVALID_PARAMETER.
  if (IsSystem() && desc_.flags.is_locked && !IsSysMemFd() && !IsSysMemExporter()) {
    auto lock_code = LockSystemMemory();
    if (lock_code != ErrorCode::Success) {
      code = lock_code;
      return code;
    }
  }

  if (!GetDevice()->WaitOnPagingFenceFromCpu()) {
    (void)UnlockSystemMemory();
    code = ErrorCode::Unknown;
  }

  return code;
}
// ================================================================================================
ErrorCode GpuMemory::MapMemoryToVirtualAddress(bool create_phys_mem) {
  auto code = ErrorCode::Success;
  auto guard = rocr::MakeScopeGuard([this, &code]() {
    if (code != ErrorCode::Success) {
      if (is_phymem_created) {
        FreePhysicalMemory();
      }
    }
  });
  (void)guard;
  // Physical mapping it's no longer a virtual address allocation
  desc_.flags.is_virtual = 0;
  if (create_phys_mem) {
    code = CreatePhysicalMemory();
    if (code != ErrorCode::Success) return code;
  }

  code = MapGpuVirtualAddress(GpuAddress(), Size());
  if (code != ErrorCode::Success) return code;

  code = MakeResident();
  if (code != ErrorCode::Success) return code;

  if (!GetDevice()->WaitOnPagingFenceFromCpu()) code = ErrorCode::Unknown;
  return code;
}

// ================================================================================================
ErrorCode GpuMemory::UnmapGpuVirtualAddress(const gpusize addr, const gpusize size, gpusize offset) {
  auto code = ErrorCode::Success;
  size_t i = 0;
  auto map_addr = addr;
  auto map_size = size;

  while (offset >= WDDMDevice::GpuMemoryChunkSize) {
    offset -= WDDMDevice::GpuMemoryChunkSize;
    i += 1;
  }

  while (map_size > 0) {
    auto block_size = std::min(map_size, WDDMDevice::GpuMemoryChunkSize);

    D3DDDI_MAPGPUVIRTUALADDRESS args{};

    args.hPagingQueue = device_->PagingQueue();
    args.BaseAddress = map_addr;
    args.hAllocation = GetAllocationHandle(i);
    args.SizeInPages = block_size / 0x1000;
    args.Protection.NoAccess = 1;

    code = d3dthunk::MapGpuVirtualAddress(&args);

    if (code == ErrorCode::NotReady)
      device_->UpdatePageFence(args.PagingFenceValue);
    else if (code != ErrorCode::Success)
      break;

    map_addr += block_size;
    map_size -= block_size;
    offset = 0;   // reset second unmapped allocation offset to zero
    i += 1;
  }

  if (dxg_runtime->hsakmt_debug_sysmem && code == ErrorCode::Success) {
    SetGpuAddress(0);
    SetCpuAddress(nullptr);
  }

  return code;
}

ErrorCode GpuMemory::MapGpuVirtualAddress(const gpusize addr, const gpusize size, gpusize offset) {

  auto code = ErrorCode::Success;
  size_t i = 0;
  auto map_addr = addr;
  auto map_size = size;
  const size_t _4K = 0x1000;

  while (offset >= WDDMDevice::GpuMemoryChunkSize) {
    offset -= WDDMDevice::GpuMemoryChunkSize;
    i += 1;
  }
  const size_t first_chunk = i;
  const auto first_chunk_offset = offset;
  /* Found two limitation for local vram:
   * 1. invisible vram va has to be 64K aligned, otherwise map gpu va fail
   * 2. visible vram can not be cpu mapped when command submission or after gpu mapped
   */
  while (map_size > 0) {
    auto block_size = std::min(map_size, WDDMDevice::GpuMemoryChunkSize);

    D3DDDI_MAPGPUVIRTUALADDRESS args{};

    args.hPagingQueue = device_->PagingQueue();
    args.BaseAddress = map_addr;
    args.hAllocation = GetAllocationHandle(i);
    args.OffsetInPages = offset / _4K;
    args.SizeInPages = block_size / _4K;
    args.Protection.Write = 1;

    code = d3dthunk::MapGpuVirtualAddress(&args);

    if (code != ErrorCode::Success) {
      if (code == ErrorCode::NotReady) {
        const uint64_t fence_value = args.PagingFenceValue;
        device_->UpdatePageFence(fence_value);
        code = ErrorCode::Success;
      } else
        break;
    }

    map_addr += block_size;
    map_size -= block_size;
    offset = 0;  // reset second mapped allocation offset to zero
    i++;
  }

  if (code != ErrorCode::Success) {
    // Map failed, unmap partial mapped block
    offset = first_chunk_offset;
    map_addr = addr;
    map_size = size;
    for (size_t j = first_chunk; j < i; j++) {
      auto block_size = std::min(map_size, WDDMDevice::GpuMemoryChunkSize);

      D3DDDI_MAPGPUVIRTUALADDRESS args{};

      args.hPagingQueue = device_->PagingQueue();
      args.BaseAddress = map_addr;
      args.hAllocation = 0;
      args.OffsetInPages = offset / _4K;
      args.SizeInPages = block_size / _4K;
      args.Protection.NoAccess = 1;

      auto unmap_code = d3dthunk::MapGpuVirtualAddress(&args);
      if (unmap_code == ErrorCode::NotReady)
        device_->UpdatePageFence(args.PagingFenceValue);

      map_addr += block_size;
      map_size -= block_size;
    }
  }

  return code;
}

ErrorCode GpuMemory::ReserveGpuVirtualAddress(gpusize base_virt_addr, gpusize size, gpusize alignment) {
  ErrorCode status;
  gpusize gpu_virt_addr = 0;
  if ((desc_.flags.is_sysmem_exporter || desc_.flags.is_imported_sys_memfd)
      && desc_.domain == Wkmi::AllocDomain::kSystem) {
    int mfd = (mem_fd_ > -1)? mem_fd_ : -1;
    status = dxg_runtime->ReserveIPCSysMem(Size(), &gpu_virt_addr, desc_.alignment, mfd, desc_.flags.is_locked);
    if (status == ErrorCode::Success)
      mem_fd_ = mfd;
  } else {
    status = dxg_runtime->ReserveGpuVirtualAddress(desc_.domain, base_virt_addr, size, &gpu_virt_addr, alignment,
        desc_.flags.is_locked);
  }

  if (status == ErrorCode::Success) {
    desc_.gpu_addr = gpu_virt_addr;

    if (IsSystem())
      desc_.cpu_addr = reinterpret_cast<void *>(desc_.gpu_addr);
  }
  return status;
}

ErrorCode GpuMemory::FreeGpuVirtualAddress(gpusize base_addr, gpusize size) {
  if (mem_fd_ > -1)
    return dxg_runtime->FreeIPCSysMem(GpuAddress(), Size(), mem_fd_);

  return base_addr != 0 ?
         dxg_runtime->FreeGpuVirtualAddress(desc_.domain, base_addr, size) :
         ErrorCode::Success;
}

ErrorCode GpuMemory::CreatePhysicalMemory() {

  assert(!IsVirtual() && NumChunks() > 0);

  const auto num_allocations = NumChunks();

  // FreePhysicalMemory repoints at the single-element alloc_handle_ but leaves
  // num_allocations_ alone, so reuse after a free would write N handles into one slot.
  if (num_allocations > 1 && alloc_handles_ptr_ == &alloc_handle_) {
    alloc_handles_ptr_ = new WinAllocationHandle[num_allocations];
    memset(alloc_handles_ptr_, 0, num_allocations * sizeof(WinAllocationHandle));
  }
  void *priv_drv_data;
  void *priv_alloc_data;
  int priv_drv_data_size;
  int priv_alloc_data_size;

  Wkmi::GetAllocPrivDataSize(&priv_drv_data_size, &priv_alloc_data_size);
  int total_size = priv_drv_data_size +
    num_allocations * priv_alloc_data_size +
    num_allocations * sizeof(D3DDDI_ALLOCATIONINFO2);
  priv_drv_data = malloc(total_size);
  if (!priv_drv_data)
    return ErrorCode::OutOfMemory;

  priv_alloc_data = static_cast<unsigned char*>(priv_drv_data) + priv_drv_data_size;
  auto alloc_info = reinterpret_cast<D3DDDI_ALLOCATIONINFO2*>(
       static_cast<unsigned char*>(priv_alloc_data) + priv_alloc_data_size * num_allocations);

  const auto &device_info = GetDevice()->DeviceInfo();

  // Placement follows directly from the domain: kLocal is FB, kGart is lockable GART. The
  // caller has already picked one, and neither can stand in for the other, so there is no
  // placement retry to drive from here.
  memset(priv_drv_data, 0, total_size);
  Wkmi::FillinAllocPrivDrvData(priv_drv_data, priv_alloc_data_size);

  size_t size = desc_.size;
  uint64_t addr = desc_.gpu_addr;
  char *cpu_addr = static_cast<char *>(desc_.cpu_addr);

  for (size_t i = 0; i < num_allocations; i++) {

    void* priv_data = (void*)((char*)priv_alloc_data + priv_alloc_data_size * i);
    size_t block_size = std::min(size, WDDMDevice::GpuMemoryChunkSize);

    if (IsUserMemory() || IsSystem()) {
      Wkmi::SetAllocationInfo(priv_data, block_size, desc_.domain, 0, desc_.mem_flags, desc_.engine_flag, device_info);
      alloc_info[i].pSystemMem = static_cast<void *>(cpu_addr);
      cpu_addr += block_size;
    } else {
      Wkmi::SetAllocationInfo(priv_data, block_size, desc_.domain, addr, desc_.mem_flags, desc_.engine_flag, device_info);
    }

    size -= block_size;
    addr += block_size;

    alloc_info[i].pPrivateDriverData = priv_data;
    alloc_info[i].PrivateDriverDataSize = priv_alloc_data_size;
    alloc_info[i].VidPnSourceId = D3DDDI_ID_UNINITIALIZED;
  }

  D3DKMT_CREATEALLOCATION args = {};
  args.hDevice = device_->DeviceHandle();
  args.pPrivateDriverData = priv_drv_data;
  args.PrivateDriverDataSize = priv_drv_data_size;
  args.NumAllocations = num_allocations;
  args.pAllocationInfo2 = alloc_info;

  /* The PhysicallyContiguous flag causes allocation failure
   * args.Flags.PhysicallyContiguous = IsPhysicalContiguous();
   */

  SharedHandleInfo shared_info;
  if (IsShared()) {
    shared_info.size = desc_.size;
    shared_info.client_size = desc_.client_size;
    shared_info.domain = desc_.domain;
    shared_info.adapter_luid = desc_.adapter_luid;
    shared_info.flags = static_cast<uint32_t>(desc_.flags.reserved);
    shared_info.mem_flags = desc_.mem_flags;
    shared_info.pid = dxg_runtime->parent_pid;
    shared_info.gpu_addr = desc_.gpu_addr;
    args.pPrivateRuntimeData = &shared_info;
    args.PrivateRuntimeDataSize = sizeof(shared_info);
    args.Flags.NtSecuritySharing = 1;
    args.Flags.CreateShared = 1;
    args.Flags.CreateResource = 1;
  }

  // Keep the raw NTSTATUS; TranslateNtStatus collapses it to ErrorCode::Unknown.
  const NTSTATUS raw = DXCORE_CALL(D3DKMTCreateAllocation2(&args));
  auto status = TranslateNtStatus(raw);

  if (status == ErrorCode::Success) {
    for (size_t i = 0; i < num_allocations; i++)
      alloc_handles_ptr_[i] = alloc_info[i].hAllocation;

    resource_ = args.hResource;
    is_phymem_created = 1;
  } else {
    pr_err("[alloc] CreateAllocation failed: NTSTATUS=0x%08x code=%d domain=%d mem_flags=0x%x "
           "size=%zu chunks=%zu priv_drv=%d priv_alloc=%d\n",
           static_cast<unsigned>(raw), static_cast<int>(status),
           static_cast<int>(desc_.domain), static_cast<unsigned>(desc_.mem_flags),
           desc_.size, num_allocations, priv_drv_data_size, priv_alloc_data_size);
  }

  free(priv_drv_data);
  return status;
}

ErrorCode GpuMemory::FreePhysicalMemory() {
  auto code = ErrorCode::Success;

  if (resource_ || (NumChunks() > 0 && alloc_handles_ptr_ != nullptr && *alloc_handles_ptr_ != 0))
    code = d3dthunk::DestroyAllocation(device_->DeviceHandle(), resource_, NumChunks(),
                                       alloc_handles_ptr_);

  if (alloc_handles_ptr_ != &alloc_handle_) delete[] alloc_handles_ptr_;

  alloc_handle_ = 0;
  alloc_handles_ptr_ = &alloc_handle_;

  // DestroyAllocation took the resource down too; keeping it dangles on the next free.
  resource_ = 0;

  is_phymem_created = 0;
  return code;
}

ErrorCode GpuMemory::MakeResident() {

  D3DDDI_MAKERESIDENT args = {};
  args.hPagingQueue = device_->PagingQueue();
  args.NumAllocations = NumChunks();
  args.AllocationList = alloc_handles_ptr_;
  args.Flags.CantTrimFurther = 1;

  auto code = d3dthunk::MakeResident(&args);
  if (code == ErrorCode::NotReady) {
    const auto fence_value = args.PagingFenceValue;
    device_->UpdatePageFence(fence_value);
    code = ErrorCode::Success;
  }
  return code;
}

ErrorCode GpuMemory::LockSystemMemory() {
  // Issue D3DKMTLock2 per allocation handle so KMD/VidMm pins the backing
  // system-memory pages for the lifetime of the allocation.
  if (is_sysmem_locked_)
    return ErrorCode::Success;

  const auto num_chunks = NumChunks();
  for (size_t i = 0; i < num_chunks; i++) {
    D3DKMT_LOCK2 args = {};
    args.hDevice = device_->DeviceHandle();
    args.hAllocation = GetAllocationHandle(i);

    auto code = d3dthunk::Lock2(&args);
    if (code != ErrorCode::Success) {
      pr_err("[sysmem-lock] D3DKMTLock2 failed on chunk %zu/%zu (code=%d) "
             "size=%llu mem_flags=0x%x\n",
             i, num_chunks, static_cast<int>(code),
             static_cast<unsigned long long>(desc_.size),
             static_cast<unsigned>(desc_.mem_flags));

      // Unwind the chunks we already locked so we don't leak pins.
      for (size_t j = 0; j < i; j++) {
        D3DKMT_UNLOCK2 unlock_args = {};
        unlock_args.hDevice = device_->DeviceHandle();
        unlock_args.hAllocation = GetAllocationHandle(j);
        (void)d3dthunk::Unlock2(&unlock_args);
      }
      return code;
    }
  }

  is_sysmem_locked_ = true;
  return ErrorCode::Success;
}

ErrorCode GpuMemory::UnlockSystemMemory() {
  if (!is_sysmem_locked_)
    return ErrorCode::Success;

  auto final_code = ErrorCode::Success;
  const auto num_chunks = NumChunks();
  for (size_t i = 0; i < num_chunks; i++) {
    D3DKMT_UNLOCK2 args = {};
    args.hDevice = device_->DeviceHandle();
    args.hAllocation = GetAllocationHandle(i);

    auto code = d3dthunk::Unlock2(&args);
    if (code != ErrorCode::Success) {
      pr_err("[sysmem-lock] D3DKMTUnlock2 failed on chunk %zu/%zu (code=%d)\n",
             i, num_chunks, static_cast<int>(code));
      final_code = code;
      // Continue unlocking remaining chunks regardless.
    }
  }

  is_sysmem_locked_ = false;
  return final_code;
}

ErrorCode GpuMemory::CpuMap(void** out_cpu_addr) {
  *out_cpu_addr = nullptr;

  // kSystem recorded its host pointer at Init().
  if (desc_.cpu_addr) {
    *out_cpu_addr = desc_.cpu_addr;
    return ErrorCode::Success;
  }

  // Drop any earlier mapping. A relocated one lives at cpu_view_va_, which CpuUnmap() clears
  // without unmapping -- that would strand it over memory the Lock2 below can reissue.
  if (cpu_view_va_ != nullptr)
    CpuUnmapFromVa(cpu_view_va_, desc_.size);
  else if (is_cpu_mapped_)
    CpuUnmap();

  // Lock2 maps one handle, so chunks cannot form a contiguous CPU range.
  if (NumChunks() != 1) {
    pr_err("[cpu-map] cannot map a %zu-chunk allocation as one CPU range\n", NumChunks());
    return ErrorCode::UnSupported;
  }

  D3DKMT_LOCK2 args = {};
  args.hDevice = device_->DeviceHandle();
  args.hAllocation = GetAllocationHandle(0);

  // Keep the raw NTSTATUS; TranslateNtStatus collapses it to ErrorCode::Unknown.
  const NTSTATUS raw = DXCORE_CALL(D3DKMTLock2(&args));
  auto code = TranslateNtStatus(raw);
  if (code != ErrorCode::Success) {
    // Expected when the allocation was not created lockable.
    pr_err("[cpu-map] D3DKMTLock2 failed (NTSTATUS=0x%08x, code=%d) size=%llu mem_flags=0x%x\n",
           static_cast<unsigned>(raw), static_cast<int>(code),
           static_cast<unsigned long long>(desc_.size),
           static_cast<unsigned>(desc_.mem_flags));
    return code;
  }

  // Not desc_.cpu_addr: that is the thunk's own kSystem mapping; this one moves.
  is_cpu_mapped_ = true;
  *out_cpu_addr = args.pData;
  return ErrorCode::Success;
}

ErrorCode GpuMemory::CpuUnmap() {
  if (!is_cpu_mapped_)
    return ErrorCode::Success;

  D3DKMT_UNLOCK2 args = {};
  args.hDevice = device_->DeviceHandle();
  args.hAllocation = GetAllocationHandle(0);

  auto code = d3dthunk::Unlock2(&args);
  if (code != ErrorCode::Success)
    pr_err("[cpu-map] D3DKMTUnlock2 failed (code=%d)\n", static_cast<int>(code));

  is_cpu_mapped_ = false;
  cpu_view_va_ = nullptr;
  cpu_lock_addr_ = nullptr;
  return code;
}

#if defined(__linux__)
ErrorCode GpuMemory::CpuMapToVa(void* target_va, size_t size, uint32_t permissions) {
  if (target_va == nullptr || size == 0)
    return ErrorCode::InvalidateParams;

  // kSystem's host pointer is the thunk's own mapping from Init(); not ours to relocate.
  if (desc_.cpu_addr)
    return ErrorCode::UnSupported;

  // Re-granting the same VA: already mapped and still pinned, so only the access changes.
  if (cpu_view_va_ == target_va)
    return ProtectView(target_va, size, permissions);

  // One view per allocation: mremap cannot map the PFN range twice, and tearing the first
  // one down here would leave it aliasing whatever the host maps next.
  if (cpu_view_va_ != nullptr) {
    pr_err("[cpu-map] handle already has a CPU view at %p; refusing a second at %p\n",
           cpu_view_va_, target_va);
    return ErrorCode::UnSupported;
  }

  // Lock2 maps a whole allocation, never a sub-range or a multi-chunk span.
  if (NumChunks() != 1) {
    pr_err("[cpu-map] cannot map a %zu-chunk allocation as one CPU range\n", NumChunks());
    return ErrorCode::UnSupported;
  }
  if (size != desc_.size) {
    pr_err("[cpu-map] partial CPU view (%zu of %llu bytes) is not supported\n", size,
           static_cast<unsigned long long>(desc_.size));
    return ErrorCode::UnSupported;
  }

  void* cpu_ptr = nullptr;
  auto code = CpuMap(&cpu_ptr);
  if (code != ErrorCode::Success)
    return code;
  if (cpu_ptr == nullptr)
    return ErrorCode::UnSupported;

  // KeepSource would avoid vacating the lock address, but the kernel refuses
  // MREMAP_DONTUNMAP for VM_PFNMAP, so in practice this falls through to move-then-reclaim.
  if (!RemapViewKeepSource(cpu_ptr, target_va, size)) {
    if (!RemapView(cpu_ptr, target_va, size)) {
      pr_err("[cpu-map] failed to relocate the lock view %p onto %p\n", cpu_ptr, target_va);
      CpuUnmap();
      return ErrorCode::Unknown;
    }

    // Unlock2 munmaps the lock address, so it must stay ours. mremap leaves it briefly free
    // and there is no atomic move-and-reclaim, so reclaim without replacing.
    if (!ReserveExact(cpu_ptr, size)) {
      // The winner of the race owns cpu_ptr now, so Unlock2 would munmap memory that is no
      // longer ours. Strand the pin instead; destroying the allocation releases it.
      pr_err("[cpu-map] lost the race to reclaim the vacated lock address %p; "
             "refusing the host grant and stranding the lock\n", cpu_ptr);
      UncommitRange(target_va, size);
      is_cpu_mapped_ = false;
      cpu_lock_addr_ = nullptr;
      cpu_view_va_ = nullptr;
      return ErrorCode::Unknown;
    }
  }

  cpu_lock_addr_ = cpu_ptr;
  cpu_view_va_ = target_va;

  /* Lock2 hands back a read-write mapping, so a narrower grant has to be applied. Failing
     here leaves a view the caller was never told about, so tear it back down. */
  auto prot_code = ProtectView(target_va, size, permissions);
  if (prot_code != ErrorCode::Success) {
    CpuUnmapFromVa(target_va, size);
    return prot_code;
  }
  return ErrorCode::Success;
}

ErrorCode GpuMemory::CpuUnmapFromVa(void* target_va, size_t size) {
  /* No view at target_va, so nothing to drop: the caller's reservation is untouched. */
  if (cpu_view_va_ == nullptr || cpu_view_va_ != target_va)
    return ErrorCode::Success;
  if (size != desc_.size)
    return ErrorCode::InvalidateParams;

  // Return the range to a bare reservation first: the PFN mapping lives at target_va, but
  // Unlock2 only knows the address it handed out.
  if (!UncommitRange(target_va, size)) {
    pr_err("[cpu-map] failed to return %p to a reservation\n", target_va);
    return ErrorCode::Unknown;
  }

  // Drops the pin and munmaps cpu_lock_addr_, ours since the relocation.
  return CpuUnmap();
}
#else
ErrorCode GpuMemory::CpuMapToVa(void*, size_t, uint32_t) { return ErrorCode::UnSupported; }
ErrorCode GpuMemory::CpuUnmapFromVa(void*, size_t) { return ErrorCode::UnSupported; }
#endif  // defined(__linux__)

ErrorCode GpuMemory::Evict() {

  D3DKMT_EVICT args = {};
  args.hDevice = device_->DeviceHandle();
  args.NumAllocations = NumChunks();
  args.AllocationList = alloc_handles_ptr_;

  return d3dthunk::Evict(&args);
}

ErrorCode GpuMemory::OpenResourceFromKMTHandle(D3DKMT_HANDLE buffer_handle,
                                               D3DKMT_HANDLE device_handle,
                                               D3DKMT_OPENRESOURCE** out_open_resource) {
  D3DKMT_QUERYRESOURCEINFO query_args{};
  query_args.hDevice = device_handle;
  query_args.hGlobalShare = buffer_handle;
  auto ret = d3dthunk::QueryResourceInfo(&query_args);

  if (ret != ErrorCode::Success) {
    pr_err("query resource info from KMT handle failed %d\n", static_cast<int>(ret));
    return ret;
  }

  const size_t data_size = sizeof(D3DKMT_OPENRESOURCE) + query_args.PrivateRuntimeDataSize +
      query_args.TotalPrivateDriverDataSize + query_args.ResourcePrivateDriverDataSize +
      sizeof(D3DDDI_OPENALLOCATIONINFO) * query_args.NumAllocations +
      Wkmi::GetProxyResourceInfoSize();  // for extra room for pTotalPrivateDriverDataBuffer
  D3DKMT_OPENRESOURCE* open_resource = reinterpret_cast<D3DKMT_OPENRESOURCE*>(calloc(1, data_size));

  if (open_resource == nullptr) {
    pr_err("alloc data failed, size=%zu\n", data_size);
    return ErrorCode::OutOfMemory;
  }

  *out_open_resource = reinterpret_cast<D3DKMT_OPENRESOURCE*>(open_resource);

  open_resource->hGlobalShare = query_args.hGlobalShare;
  open_resource->hDevice = query_args.hDevice;
  open_resource->PrivateRuntimeDataSize = query_args.PrivateRuntimeDataSize;
  open_resource->TotalPrivateDriverDataBufferSize = query_args.TotalPrivateDriverDataSize;
  open_resource->ResourcePrivateDriverDataSize = query_args.ResourcePrivateDriverDataSize;
  open_resource->NumAllocations = query_args.NumAllocations;

  size_t offset = sizeof(D3DKMT_OPENRESOURCE);

  if (query_args.PrivateRuntimeDataSize != 0) {
    open_resource->pPrivateRuntimeData = reinterpret_cast<char*>(open_resource) + offset;
    offset += open_resource->PrivateRuntimeDataSize;
  }

  if (query_args.TotalPrivateDriverDataSize != 0) {
    open_resource->pTotalPrivateDriverDataBuffer = reinterpret_cast<char*>(open_resource) + offset;
    offset += open_resource->TotalPrivateDriverDataBufferSize;

    // NOTE: We need to trick the function calls into allocating enough room for the
    // proxy resource info structure, which is tacked onto the end of pTotalPrivateDriverDataBuffer.
    offset += Wkmi::GetProxyResourceInfoSize();
  }

  if (query_args.ResourcePrivateDriverDataSize != 0) {
    open_resource->pResourcePrivateDriverData = reinterpret_cast<char*>(open_resource) + offset;
    offset += open_resource->ResourcePrivateDriverDataSize;
  }

  if (query_args.NumAllocations != 0) {
    open_resource->pOpenAllocationInfo = reinterpret_cast<D3DDDI_OPENALLOCATIONINFO*>(
        reinterpret_cast<char*>(open_resource) + offset);
  }

  ret = d3dthunk::OpenResource(open_resource);
  if (ret != ErrorCode::Success) {
    pr_err("open resource info from KMT handle failed %d\n", static_cast<int>(ret));
  }

  return ret;
}

ErrorCode GpuMemory::OpenResourceFromNTHandle(HANDLE buffer_handle, D3DKMT_HANDLE device_handle,
                                              D3DKMT_OPENRESOURCEFROMNTHANDLE** out_open_resource) {
  D3DKMT_QUERYRESOURCEINFOFROMNTHANDLE query_args{};
  query_args.hDevice = device_handle;
  query_args.hNtHandle = buffer_handle;
  auto ret = d3dthunk::QueryResourceInfoFromNtHandle(&query_args);

  if (ret != ErrorCode::Success) {
    pr_err("query resource info from NT handle failed %d\n", static_cast<int>(ret));
    return ret;
  }

  const size_t data_size = sizeof(D3DKMT_OPENRESOURCEFROMNTHANDLE) +
      query_args.PrivateRuntimeDataSize + query_args.TotalPrivateDriverDataSize +
      query_args.ResourcePrivateDriverDataSize +
      sizeof(D3DDDI_OPENALLOCATIONINFO2) * query_args.NumAllocations +
      Wkmi::GetProxyResourceInfoSize();  // extra room for pTotalPrivateDriverDataBuffer proxy info
  D3DKMT_OPENRESOURCEFROMNTHANDLE* open_resource =
      reinterpret_cast<D3DKMT_OPENRESOURCEFROMNTHANDLE*>(calloc(1, data_size));

  if (open_resource == nullptr) {
    pr_err("alloc data failed, size=%zu\n", data_size);
    return ErrorCode::OutOfMemory;
  }

  *out_open_resource = reinterpret_cast<D3DKMT_OPENRESOURCEFROMNTHANDLE*>(open_resource);

  open_resource->hNtHandle = query_args.hNtHandle;
  open_resource->hDevice = query_args.hDevice;
  open_resource->PrivateRuntimeDataSize = query_args.PrivateRuntimeDataSize;
  open_resource->TotalPrivateDriverDataBufferSize = query_args.TotalPrivateDriverDataSize;
  open_resource->ResourcePrivateDriverDataSize = query_args.ResourcePrivateDriverDataSize;
  open_resource->NumAllocations = query_args.NumAllocations;

  size_t offset = sizeof(D3DKMT_OPENRESOURCEFROMNTHANDLE);

  if (query_args.PrivateRuntimeDataSize != 0) {
    open_resource->pPrivateRuntimeData = reinterpret_cast<char*>(open_resource) + offset;
    offset += open_resource->PrivateRuntimeDataSize;
  }

  if (query_args.TotalPrivateDriverDataSize != 0) {
    open_resource->pTotalPrivateDriverDataBuffer = reinterpret_cast<char*>(open_resource) + offset;
    offset += open_resource->TotalPrivateDriverDataBufferSize;
  }

  if (query_args.ResourcePrivateDriverDataSize != 0) {
    open_resource->pResourcePrivateDriverData = reinterpret_cast<char*>(open_resource) + offset;
    offset += open_resource->ResourcePrivateDriverDataSize;
  }

  if (query_args.NumAllocations != 0) {
    open_resource->pOpenAllocationInfo2 = reinterpret_cast<D3DDDI_OPENALLOCATIONINFO2*>(
        reinterpret_cast<char*>(open_resource) + offset);
  }

  ret = d3dthunk::OpenResourceFromNtHandle(open_resource);
  if (ret != ErrorCode::Success) {
    pr_err("open resource info from NT handle failed %d\n", static_cast<int>(ret));
  }

  return ret;
}

ErrorCode GpuMemory::ExportPhysicalHandle(int* dmabuf_fd, uint32_t flags) {
  if (mem_fd_ > -1) {
    *dmabuf_fd = mem_fd_;
    return ErrorCode::Success;
  }

  if (IsShared())
    return d3dthunk::ShareObjects(1, resource_, flags, dmabuf_fd);
  else
    return ErrorCode::UnSupported;
}

ErrorCode GpuMemory::ImportPhysicalFD(const GpuMemoryCreateInfo& create_info, gpusize* gpu_addr) {
  // the ipc signal sys mem fd will be closed in Runtime::IPCClientImport, dup to hold a reference
#if defined(__linux__)
  mem_fd_ = dup(create_info.dmabuf_fd);
#else
  assert(!"Unimplemented!");
  mem_fd_ = 1;
#endif

  desc_.client_size = create_info.size;
  desc_.size = AdjustSize(desc_.client_size);
  desc_.domain = Wkmi::AllocDomain::kSystem;
  desc_.adapter_luid = device_->GetLuid();
  desc_.alignment = 0x1000;
  desc_.mem_flags = create_info.mem_flags;
  desc_.engine_flag = create_info.engine_flag;
  desc_.flags.is_imported_sys_memfd = create_info.flags.sysmem_ipc_sig_importer;
  desc_.flags.is_va_required = create_info.flags.alloc_va;
  desc_.flags.is_virtual = create_info.flags.virtual_alloc;
  desc_.flags.is_physical_only = create_info.flags.physical_only;
  desc_.flags.is_physical_contiguous = create_info.flags.physical_contiguous;
  desc_.flags.is_locked = create_info.flags.locked;

  auto code = ReserveGpuVirtualAddress(create_info.va_hint, Size(), create_info.alignment);
  if (code != ErrorCode::Success) return code;

  bool physical_created = false;
  auto guard = rocr::MakeScopeGuard([this, &physical_created, &code]() {
    if (code != ErrorCode::Success) {
      if (physical_created) FreePhysicalMemory();
      FreeGpuVirtualAddress(GpuAddress(), Size());
    }
  });
  (void)guard;

  num_allocations_ = CalcChunkNumbers(Size());
  if (num_allocations_ > 1) alloc_handles_ptr_ = new WinAllocationHandle[num_allocations_];

  memset(alloc_handles_ptr_, 0, num_allocations_ * sizeof(WinAllocationHandle));

  code = CreatePhysicalMemory();
  if (code != ErrorCode::Success) return code;

  physical_created = true;

  code = MapGpuVirtualAddress(GpuAddress(), Size());
  if (code != ErrorCode::Success) return code;

  code = MakeResident();
  if (code != ErrorCode::Success) return code;

  if (!GetDevice()->WaitOnPagingFenceFromCpu()) code = ErrorCode::Unknown;

  return code;
}

ErrorCode GpuMemory::ImportPhysicalAllocHandle(const GpuMemoryCreateInfo& create_info,
                                               gpusize* gpu_addr) {
  ErrorCode ret = ErrorCode::Success;
  SharedHandleInfo shared_info{};
  SharedHandleInfo* shared_info_ptr = &shared_info;
  auto finalize_import = [&](SharedHandleInfo* shared_info_ptr) {
    desc_.size = shared_info_ptr->size;
    desc_.client_size = shared_info_ptr->client_size;
    desc_.domain = shared_info_ptr->domain;
    // Copy only cross-process-meaningful fields from shared_info; do not restore
    // the exporter's process-local GpuMemoryDescFlags wholesale, as that would
    // corrupt importer-side flag state (e.g. is_shared, is_queue_referenced).
    desc_.mem_flags = shared_info_ptr->mem_flags;
    desc_.adapter_luid = shared_info_ptr->adapter_luid;
#ifdef __linux__
    GpuMemoryDescFlags exporter_flags{};
    exporter_flags.reserved = shared_info_ptr->flags;
    desc_.flags.is_shared = exporter_flags.is_shared;
#endif
    desc_.swizzle_mode = shared_info_ptr->swizzle_mode;
    desc_.tile_swizzle = shared_info_ptr->tile_swizzle;
    desc_.swizzle_valid = shared_info_ptr->swizzle_valid;
    desc_.compression_mode = shared_info_ptr->compression_mode;
    desc_.max_comp_blk = shared_info_ptr->max_comp_blk;
    desc_.max_uncomp_blk = shared_info_ptr->max_uncomp_blk;
    if (desc_.size == 0) {
      pr_err("import failed: could not determine allocation size from shared handle\n");
      return ErrorCode::InvalidateParams;
    }
    is_phymem_created = 1;
    // Always build the blob: a swizzled surface copies its real swizzle/compression fields, a LINEAR
    // surface copies the zero-initialized fields (swizzle_mode 0, compression 0). ROCr needs the blob
    // even for linear surfaces to reconstruct a native linear SRD.
    BuildSurfaceMetadata();
    desc_.flags.is_va_required = create_info.flags.alloc_va;
    if (desc_.flags.is_va_required) {
      desc_.flags.is_imported_vram_ipc = 1;
      // Honour the alignment the imported surface's tiling demands; see SwizzleModeAlignment.
      // When the swizzle could not be read (foreign private data) the caller's value stands:
      // such resources fall back to the linear system-memory path, for which 64KB is sufficient.
      //
      // Resolve a zero request to that same 64KB first. hsakmtRuntime::ReserveGpuVirtualAddress
      // substitutes 64KB only when it receives 0, so handing it the raw swizzle requirement for a
      // 256B or 4KB mode would lower the alignment an import used to get rather than raise it.
      gpusize va_alignment = (create_info.alignment != 0) ? create_info.alignment : kDefaultVaAlign;
      if (desc_.swizzle_valid) {
        const gpusize needed = SwizzleModeAlignment(desc_.swizzle_mode, device_->Major());
        if (needed > va_alignment) va_alignment = needed;
      }
      ret = ReserveGpuVirtualAddress(create_info.va_hint, desc_.size, va_alignment);
      if (ret != ErrorCode::Success)
        pr_err("failed to allocate svm range, error:%d\n", static_cast<int>(ret));

      return ret;
    }

    desc_.flags.is_imported_vram_vmem = 1;
    return dxg_runtime->HandleApertureAlloc(desc_.size, &desc_.handle_ape_addr);
  };

  if (create_info.flags.kmt_handle_importer) {
    D3DKMT_OPENRESOURCE* open_resource = nullptr;
    ret = OpenResourceFromKMTHandle(static_cast<D3DKMT_HANDLE>(create_info.dmabuf_fd),
                                    device_->DeviceHandle(), &open_resource);
    auto guard_data = rocr::MakeScopeGuard([open_resource]() { free(open_resource); });

    if (ret != ErrorCode::Success) {
      pr_err("open resource failed %d\n", static_cast<int>(ret));
      return ErrorCode::InvalidateParams;
    }

    if (open_resource->PrivateRuntimeDataSize == sizeof(SharedHandleInfo))
      shared_info = *static_cast<SharedHandleInfo*>(open_resource->pPrivateRuntimeData);

    if (open_resource->NumAllocations > 1)
      alloc_handles_ptr_ = new WinAllocationHandle[open_resource->NumAllocations];

    // Update shared_info if not populated by a ROCr-created SharedHandleInfo.
    if (open_resource->PrivateRuntimeDataSize != sizeof(SharedHandleInfo)) {
      for (auto alloc_index = 0U; alloc_index < open_resource->NumAllocations; alloc_index++) {
        const auto* const pPrivateDriverData =
            open_resource->pOpenAllocationInfo[alloc_index].pPrivateDriverData;
        auto alloc_size = Wkmi::GetMemoryAllocationSize(pPrivateDriverData);
        shared_info_ptr->size += alloc_size;
        shared_info_ptr->client_size += alloc_size;
        // Extract swizzle mode from the first allocation's surface descriptor.
        if (alloc_index == 0) {
          auto swizzle_info = Wkmi::GetSurfaceSwizzleInfo(pPrivateDriverData);
          shared_info_ptr->swizzle_mode = swizzle_info.swizzle_mode;
          shared_info_ptr->tile_swizzle = swizzle_info.tile_swizzle;
          shared_info_ptr->swizzle_valid = swizzle_info.valid;
          shared_info_ptr->compression_mode = swizzle_info.compression_mode;
          shared_info_ptr->max_comp_blk = swizzle_info.max_comp_blk;
          shared_info_ptr->max_uncomp_blk = swizzle_info.max_uncomp_blk;
        }
      }
      // If wkmi returned zero size the private data is not in UMDKMDIF format (e.g. a
      // D3D11_USAGE_DYNAMIC constant buffer). Fall back to the caller-supplied size and
      // treat as system memory — CPU-accessible D3D11 resources are always GTT-backed.
      if (shared_info_ptr->size == 0 && create_info.size != 0) {
        shared_info_ptr->size = create_info.size;
        shared_info_ptr->client_size = create_info.size;
        shared_info_ptr->domain = Wkmi::AllocDomain::kSystem;
      }
    }

    resource_ = open_resource->hResource;
    num_allocations_ = open_resource->NumAllocations;
    for (auto i = 0U; i < num_allocations_; i++)
      alloc_handles_ptr_[i] = open_resource->pOpenAllocationInfo[i].hAllocation;
  } else {
    D3DKMT_OPENRESOURCEFROMNTHANDLE* open_resource = nullptr;
    ret = OpenResourceFromNTHandle(reinterpret_cast<HANDLE>(create_info.dmabuf_fd),
                                   device_->DeviceHandle(), &open_resource);
    auto guard_data = rocr::MakeScopeGuard([open_resource]() { free(open_resource); });

    if (ret != ErrorCode::Success) {
      pr_err("open resource failed %d\n", static_cast<int>(ret));
      return ErrorCode::InvalidateParams;
    }

    if (open_resource->PrivateRuntimeDataSize == sizeof(SharedHandleInfo))
      shared_info = *static_cast<SharedHandleInfo*>(open_resource->pPrivateRuntimeData);

    if (open_resource->NumAllocations > 1)
      alloc_handles_ptr_ = new WinAllocationHandle[open_resource->NumAllocations];

    // Update shared_info if not populated by a ROCr-created SharedHandleInfo.
    if (open_resource->PrivateRuntimeDataSize != sizeof(SharedHandleInfo)) {
      for (auto alloc_index = 0U; alloc_index < open_resource->NumAllocations; alloc_index++) {
        const auto* const pPrivateDriverData =
            open_resource->pOpenAllocationInfo2[alloc_index].pPrivateDriverData;
        auto alloc_size = Wkmi::GetMemoryAllocationSize(pPrivateDriverData);
        shared_info_ptr->size += alloc_size;
        shared_info_ptr->client_size += alloc_size;
        // Extract swizzle mode from the first allocation's surface descriptor.
        if (alloc_index == 0) {
          auto swizzle_info = Wkmi::GetSurfaceSwizzleInfo(pPrivateDriverData);
          shared_info_ptr->swizzle_mode = swizzle_info.swizzle_mode;
          shared_info_ptr->tile_swizzle = swizzle_info.tile_swizzle;
          shared_info_ptr->swizzle_valid = swizzle_info.valid;
          shared_info_ptr->compression_mode = swizzle_info.compression_mode;
          shared_info_ptr->max_comp_blk = swizzle_info.max_comp_blk;
          shared_info_ptr->max_uncomp_blk = swizzle_info.max_uncomp_blk;
        }
      }
      // Same fallback as the KMT path: foreign D3D11 resource with non-UMDKMDIF private data.
      if (shared_info_ptr->size == 0 && create_info.size != 0) {
        shared_info_ptr->size = create_info.size;
        shared_info_ptr->client_size = create_info.size;
        shared_info_ptr->domain = Wkmi::AllocDomain::kSystem;
      }
    }

    resource_ = open_resource->hResource;
    num_allocations_ = open_resource->NumAllocations;
    for (auto i = 0U; i < num_allocations_; i++)
      alloc_handles_ptr_[i] = open_resource->pOpenAllocationInfo2[i].hAllocation;
  }
  return finalize_import(shared_info_ptr);
}

GpuMemory* GpuMemory::ViewOn(WDDMDevice* dev, bool create, bool* created) {
  if (owner_ != nullptr)
    return owner_->ViewOn(dev, create, created);
  if (created)
    *created = false;
  if (dev == device_)
    return this;

  for (auto* peer : peers_) {
    if (peer->GetDevice() == dev)
      return peer;
  }
  if (!create)
    return nullptr;

  auto* peer = new GpuMemory(dev);
  if (peer->MapFromPeer(this) != ErrorCode::Success) {
    delete peer;
    return nullptr;
  }
  peers_.push_back(peer);
  if (created)
    *created = true;
  return peer;
}

void GpuMemory::DropPeer(GpuMemory* peer) {
  for (auto it = peers_.begin(); it != peers_.end(); ++it) {
    if (*it == peer) {
      peers_.erase(it);
      break;
    }
  }

  if (peer->IsPhysicalCreated()) {
    if (peer->UnmapGpuVirtualAddress(peer->GpuAddress(), peer->Size()) != ErrorCode::Success)
      pr_err("peer unmap failed\n");
    else if (!peer->GetDevice()->WaitOnPagingFenceFromCpu())
      pr_err("peer unmap fence wait failed\n");
    peer->Evict();
  }
  delete peer;
}

void GpuMemory::ReleasePeers() {
  while (!peers_.empty())
    DropPeer(peers_.back());
}

ErrorCode GpuMemory::MapFromPeer(GpuMemory* owner) {
  if (owner->GetDevice() == device_ || (!owner->IsSystem() && !owner->IsUserMemory()))
    return ErrorCode::UnSupported;
  // An opened resource's pages are not behind the owner's cpu_addr.
  if (owner->desc_.flags.is_imported_vram_vmem || owner->desc_.flags.is_imported_vram_ipc)
    return ErrorCode::UnSupported;

  owner_ = owner;
  desc_ = owner->desc_;
  // The owner holds the share and the Lock2 pin; the peer only wraps the same pages.
  desc_.flags.is_shared = 0;
  desc_.flags.is_locked = 0;
  num_allocations_ = owner->NumChunks();
  if (num_allocations_ > 1)
    alloc_handles_ptr_ = new WinAllocationHandle[num_allocations_];
  memset(alloc_handles_ptr_, 0, num_allocations_ * sizeof(WinAllocationHandle));

  auto code = CreatePhysicalMemory();
  if (code != ErrorCode::Success)
    return code;

  code = MapGpuVirtualAddress(GpuAddress(), Size());
  if (code != ErrorCode::Success)
    return code;

  code = MakeResident();
  if (code != ErrorCode::Success) {
    UnmapGpuVirtualAddress(GpuAddress(), Size());
    return code;
  }

  if (!device_->WaitOnPagingFenceFromCpu()) {
    UnmapGpuVirtualAddress(GpuAddress(), Size());
    return ErrorCode::Unknown;
  }
  return ErrorCode::Success;
}

ErrorCode GpuMemory::ImportPhysicalHandle(const GpuMemoryCreateInfo& create_info,
                                          gpusize* gpu_addr) {
  const auto dmabuf_fd = create_info.dmabuf_fd;

  if (dmabuf_fd == 0 || dmabuf_fd == INVALID_DMABUF_FD) return ErrorCode::InvalidateParams;

  desc_.adapter_luid = device_->GetLuid();

  if (create_info.flags.sysmem_ipc_sig_importer) return ImportPhysicalFD(create_info, gpu_addr);
  return ImportPhysicalAllocHandle(create_info, gpu_addr);
}

} // namespace thunk
} // namespace wsl
