/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "platform/commandqueue.hpp"
#include "device/rocm/rocdevice.hpp"
#include "device/rocm/rocblit.hpp"
#include "device/rocm/rocmemory.hpp"
#include "device/rocm/rockernel.hpp"
#include "device/rocm/rocsched.hpp"
#include "utils/debug.hpp"
#include "utils/util.hpp"
#include "utils/nontemporal.hpp"
#include <algorithm>
#include <limits>
#include <map>

namespace amd::roc {
DmaBlitManager::DmaBlitManager(VirtualGPU& gpu, Setup setup)
    : HostBlitManager(gpu, setup),
      PinXferSize(dev().settings().pinnedXferSize_),
      MinSizeForPinnedXfer(dev().settings().pinnedMinXferSize_),
      StagingXferSize(dev().settings().stagedXferSize_),
      completeOperation_(false),
      context_(nullptr) {}

void DmaBlitManager::synchronize() const {
  if (syncOperation_) {
    gpu().releaseGpuMemoryFence();
  }
}

Memory& DmaBlitManager::gpuMem(device::Memory& mem) const {
  return static_cast<Memory&>(mem);
}

// ================================================================================================
bool DmaBlitManager::readBuffer(device::Memory& srcMemory, void* dstHost,
                                const amd::Coord3D& origin, const amd::Coord3D& size, bool entire,
                                amd::CopyMetadata copyMetadata) const {
  // Use host copy if memory has direct access
  if (dev().settings().blocking_blit_ &&
      (setup_.disableReadBuffer_ ||
       (srcMemory.isHostMemDirectAccess() && !srcMemory.isCpuUncached()))) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    return HostBlitManager::readBuffer(srcMemory, dstHost, origin, size, entire, copyMetadata);
  }

  size_t copySize = size[0];
  if (copySize > 0) {
    const_address addrSrc = gpuMem(srcMemory).getDeviceMemory() + origin[0];
    address addrDst = reinterpret_cast<address>(dstHost);
    constexpr bool kHostToDev = false;
    constexpr bool kEnablePin = true;
    if (!hsaCopyStagedOrPinned(addrSrc, addrDst, copySize, kHostToDev, copyMetadata, kEnablePin)) {
      LogError("DmaBlitManager:: readBuffer copy failure!");
      return false;
    }
  }
  return true;
}

// ================================================================================================
bool DmaBlitManager::readBufferRect(device::Memory& srcMemory, void* dstHost,
                                    const amd::BufferRect& bufRect, const amd::BufferRect& hostRect,
                                    const amd::Coord3D& size, bool entire,
                                    amd::CopyMetadata copyMetadata) const {
  // Use host copy if memory has direct access
  if (setup_.disableReadBufferRect_ ||
      (srcMemory.isHostMemDirectAccess() && !srcMemory.isCpuUncached())) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    return HostBlitManager::readBufferRect(srcMemory, dstHost, bufRect, hostRect, size, entire,
                                           copyMetadata);
  } else {
    const_address src = gpuMem(srcMemory).getDeviceMemory();

    size_t srcOffset;
    size_t dstOffset;

    for (size_t z = 0; z < size[2]; ++z) {
      for (size_t y = 0; y < size[1]; ++y) {
        srcOffset = bufRect.offset(0, y, z);
        dstOffset = hostRect.offset(0, y, z);

        // Copy data from device to host - line by line
        address dst = reinterpret_cast<address>(dstHost) + dstOffset;
        bool retval = hsaCopyStagedOrPinned(src + srcOffset, dst, size[0], false, copyMetadata);
        if (!retval) {
          return retval;
        }
      }
    }
  }

  return true;
}

// ================================================================================================
bool DmaBlitManager::readImage(device::Memory& srcMemory, void* dstHost, const amd::Coord3D& origin,
                               const amd::Coord3D& size, size_t rowPitch, size_t slicePitch,
                               bool entire, amd::CopyMetadata copyMetadata) const {
  // HSA copy functionality with a possible async operation
  gpu().releaseGpuMemoryFence();

  if (setup_.disableReadImage_) {
    return HostBlitManager::readImage(srcMemory, dstHost, origin, size, rowPitch, slicePitch,
                                      entire, copyMetadata);
  } else {
    //! @todo Add HW accelerated path
    return HostBlitManager::readImage(srcMemory, dstHost, origin, size, rowPitch, slicePitch,
                                      entire, copyMetadata);
  }

  return true;
}

// ================================================================================================
// This path handles kSrcAccessOrderDuringApiCall for ephemeral host sources:
// hsaCopyStagedOrPinned performs a synchronous memcpy into a staging buffer, consuming the
// source data before the async DMA is queued, so the source can safely go out of scope.
bool DmaBlitManager::writeBuffer(const void* srcHost, device::Memory& dstMemory,
                                 const amd::Coord3D& origin, const amd::Coord3D& size, bool entire,
                                 amd::CopyMetadata copyMetadata) const {
  // Use host copy if memory has direct access
  if (dev().settings().blocking_blit_ &&
      (setup_.disableWriteBuffer_ || dstMemory.isHostMemDirectAccess() ||
       gpuMem(dstMemory).IsPersistentDirectMap())) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    return HostBlitManager::writeBuffer(srcHost, dstMemory, origin, size, entire, copyMetadata);
  }
  size_t copySize = size[0];
  if (copySize > 0) {
    address dstAddr = gpuMem(dstMemory).getDeviceMemory() + origin[0];
    const_address srcAddr = reinterpret_cast<const_address>(srcHost);
    constexpr bool kHostToDev = true;
    constexpr bool enablePin = true;
    if (!hsaCopyStagedOrPinned(srcAddr, dstAddr, copySize, kHostToDev, copyMetadata, enablePin)) {
      LogError("DmaBlitManager:: writeBuffer copy failure!");
      return false;
    }
  }
  return true;
}

// ================================================================================================
bool DmaBlitManager::writeBufferRect(const void* srcHost, device::Memory& dstMemory,
                                     const amd::BufferRect& hostRect,
                                     const amd::BufferRect& bufRect, const amd::Coord3D& size,
                                     bool entire, amd::CopyMetadata copyMetadata) const {
  // Use host copy if memory has direct access
  if (setup_.disableWriteBufferRect_ || dstMemory.isHostMemDirectAccess() ||
      gpuMem(dstMemory).IsPersistentDirectMap()) {
    gpu().releaseGpuMemoryFence();
    return HostBlitManager::writeBufferRect(srcHost, dstMemory, hostRect, bufRect, size, entire,
                                            copyMetadata);
  } else {
    address dst = static_cast<roc::Memory&>(dstMemory).getDeviceMemory();

    size_t srcOffset;
    size_t dstOffset;

    for (size_t z = 0; z < size[2]; ++z) {
      for (size_t y = 0; y < size[1]; ++y) {
        srcOffset = hostRect.offset(0, y, z);
        dstOffset = bufRect.offset(0, y, z);

        // Copy data from host to device - line by line
        const_address src = reinterpret_cast<const_address>(srcHost) + srcOffset;
        constexpr bool kHostToDev = true;
        bool retval =
            hsaCopyStagedOrPinned(src, dst + dstOffset, size[0], kHostToDev, copyMetadata);
        if (!retval) {
          return retval;
        }
      }
    }
  }

  return true;
}

// ================================================================================================
bool DmaBlitManager::writeImage(const void* srcHost, device::Memory& dstMemory,
                                const amd::Coord3D& origin, const amd::Coord3D& size,
                                size_t rowPitch, size_t slicePitch, bool entire,
                                amd::CopyMetadata copyMetadata) const {
  // HSA copy functionality with a possible async operation
  gpu().releaseGpuMemoryFence();

  if (setup_.disableWriteImage_) {
    return HostBlitManager::writeImage(srcHost, dstMemory, origin, size, rowPitch, slicePitch,
                                       entire, copyMetadata);
  } else {
    //! @todo Add HW accelerated path
    return HostBlitManager::writeImage(srcHost, dstMemory, origin, size, rowPitch, slicePitch,
                                       entire, copyMetadata);
  }

  return true;
}

// ================================================================================================
bool DmaBlitManager::copyBuffer(device::Memory& srcMemory, device::Memory& dstMemory,
                                const amd::Coord3D& srcOrigin, const amd::Coord3D& dstOrigin,
                                const amd::Coord3D& size, bool entire,
                                amd::CopyMetadata copyMetadata) const {
  // When FFM/DTIF fast-copy is enabled, plain device allocations are marked
  // HostMemoryDirectAccess so HtoD/DtoH can short-circuit to a host memcpy. DtoD
  // must not take that path: the host memcpy CPU-stalls on prior queue work
  // (releaseGpuMemoryFence) and breaks CUDA-style host-async DtoD semantics.
  if (!HSA_ENABLE_DTIF_FAST_COPY &&
      (setup_.disableCopyBuffer_ ||
      (srcMemory.isHostMemDirectAccess() && !srcMemory.isCpuUncached() &&
       (dev().agent_profile() != HSA_PROFILE_FULL) && dstMemory.isHostMemDirectAccess()))) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    return HostBlitManager::copyBuffer(srcMemory, dstMemory, srcOrigin, dstOrigin, size, false,
                                       copyMetadata);
  } else {
    return hsaCopy(gpuMem(srcMemory), gpuMem(dstMemory), srcOrigin, dstOrigin, size, copyMetadata);
  }

  return true;
}

// ================================================================================================
bool DmaBlitManager::copyBufferRect(device::Memory& srcMemory, device::Memory& dstMemory,
                                    const amd::BufferRect& srcRect, const amd::BufferRect& dstRect,
                                    const amd::Coord3D& size, bool entire,
                                    amd::CopyMetadata copyMetadata) const {
  // See note in copyBuffer: skip the host short-circuit when FFM/DTIF fast-copy
  // is enabled so DtoD stays on the GPU blit path.
  if (!HSA_ENABLE_DTIF_FAST_COPY &&
      (setup_.disableCopyBufferRect_ ||
      (srcMemory.isHostMemDirectAccess() && !srcMemory.isCpuUncached() &&
       dstMemory.isHostMemDirectAccess()))) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    return HostBlitManager::copyBufferRect(srcMemory, dstMemory, srcRect, dstRect, size, entire,
                                           copyMetadata);
  } else {
    gpu().releaseGpuMemoryFence(kSkipCpuWait);

    void* src = gpuMem(srcMemory).getDeviceMemory();
    void* dst = gpuMem(dstMemory).getDeviceMemory();

    // Detect the agents for memory allocations
    const hsa_agent_t srcAgent =
        (srcMemory.isHostMemDirectAccess()) ? dev().getCpuAgent() : dev().getBackendDevice();
    const hsa_agent_t dstAgent =
        (dstMemory.isHostMemDirectAccess()) ? dev().getCpuAgent() : dev().getBackendDevice();

    bool isSubwindowRectCopy = true;
    hsa_amd_copy_direction_t direction = hsaHostToHost;

    hsa_agent_t agent = dev().getBackendDevice();
    // Determine copy direction
    if (srcMemory.isHostMemDirectAccess() && !dstMemory.isHostMemDirectAccess()) {
      direction = hsaHostToDevice;
    } else if (!srcMemory.isHostMemDirectAccess() && dstMemory.isHostMemDirectAccess()) {
      direction = hsaDeviceToHost;
    } else if (!srcMemory.isHostMemDirectAccess() && !dstMemory.isHostMemDirectAccess()) {
      direction = hsaDeviceToDevice;
    }

    hsa_pitched_ptr_t srcMem = {(reinterpret_cast<address>(src) + srcRect.offset(0, 0, 0)),
                                srcRect.rowPitch_, srcRect.slicePitch_};

    hsa_pitched_ptr_t dstMem = {(reinterpret_cast<address>(dst) + dstRect.offset(0, 0, 0)),
                                dstRect.rowPitch_, dstRect.slicePitch_};

    hsa_dim3_t dim = {static_cast<uint32_t>(size[0]), static_cast<uint32_t>(size[1]),
                      static_cast<uint32_t>(size[2])};
    hsa_dim3_t offset = {0, 0, 0};


    if ((srcRect.rowPitch_ % 4 != 0) || (srcRect.slicePitch_ % 4 != 0) ||
        (dstRect.rowPitch_ % 4 != 0) || (dstRect.slicePitch_ % 4 != 0)) {
      isSubwindowRectCopy = false;
    }

    HwQueueEngine engine = HwQueueEngine::Unknown;
    if (srcAgent.handle == dstAgent.handle) {
      // Same device transfer
      engine = HwQueueEngine::SdmaD2D;
    } else {
      // Different devices transfer
      if (srcAgent.handle == dev().getCpuAgent().handle) {
        // CPU to device
        engine = HwQueueEngine::SdmaH2D;
      } else if (dstAgent.handle == dev().getCpuAgent().handle) {
        // Device to CPU
        engine = HwQueueEngine::SdmaD2H;
      } else {
        // Device to different device
        engine = HwQueueEngine::SdmaP2P;
      }
    }

    auto wait_events = gpu().Barriers().WaitingSignal(engine);

    if (isSubwindowRectCopy) {
      hsa_signal_t active = gpu().Barriers().ActiveSignal(kInitSignalValueOne, gpu().timestamp());

      // Copy memory line by line
      ClPrint(amd::LOG_DEBUG, amd::LOG_COPY2,
              "HSA Async Copy Rect dst=0x%zx, src=0x%zx, wait_event=0x%zx, "
              "completion_signal=0x%zx",
              dstMem.base, srcMem.base, (wait_events.size() != 0) ? wait_events[0].handle : 0,
              active.handle);

      hsa_status_t status =
          Hsa::memory_async_copy_rect(&dstMem, &offset, &srcMem, &offset, &dim, agent, direction,
                                      wait_events.size(), wait_events.data(), active);
      if (status != HSA_STATUS_SUCCESS) {
        gpu().Barriers().ResetCurrentSignal();
        LogPrintfError("DMA buffer failed with code %d", status);
        return false;
      }
    } else {
      // Fall to line by line copies
      const hsa_signal_value_t kInitVal = size[2] * size[1];
      hsa_signal_t active = gpu().Barriers().ActiveSignal(kInitVal, gpu().timestamp());

      for (size_t z = 0; z < size[2]; ++z) {
        for (size_t y = 0; y < size[1]; ++y) {
          size_t srcOffset = srcRect.offset(0, y, z);
          size_t dstOffset = dstRect.offset(0, y, z);

          // Copy memory line by line
          ClPrint(amd::LOG_DEBUG, amd::LOG_COPY2,
                  "HSA Async Copy wait_event=0x%zx, completion_signal=0x%zx",
                  (wait_events.size() != 0) ? wait_events[0].handle : 0, active.handle);
          hsa_status_t status =
              Hsa::memory_async_copy((reinterpret_cast<address>(dst) + dstOffset), dstAgent,
                                     (reinterpret_cast<const_address>(src) + srcOffset), srcAgent,
                                     size[0], wait_events.size(), wait_events.data(), active);
          if (status != HSA_STATUS_SUCCESS) {
            // The rows already issued still decrement the signal; resetting the slot before they
            // finish would let them complete its next use early
            WaitForIssuedOps(active, kInitVal - (z * size[1] + y));
            gpu().Barriers().ResetCurrentSignal();
            LogPrintfError("DMA buffer failed with code %d", status);
            return false;
          }
        }
      }
    }
  }

  // The ROCR copy api guarantees coherency after the copy
  gpu().setFenceDirty(false);
  return true;
}

// ================================================================================================
bool DmaBlitManager::copyBufferBatch(const std::vector<amd::BatchCopyOp>& copyOps) const {
  if (copyOps.empty()) {
    return true;
  }

  // Memory objects are already validated in HIP API layer
  // All operations here are inter-device; use the unified batch copy path
  if (!submitCopyBatch(copyOps)) {
    LogPrintfError("DmaBlitManager::copyBufferBatch - Batch copy failed");
    return false;
  }

  return true;
}

// ================================================================================================
bool DmaBlitManager::CopyBufferRectBatch(const std::vector<amd::BatchCopyRectOp>& copy_ops) const {
  constexpr uint32_t kMaxEntries = 65535;
  struct RectGroup {
    hsa_agent_t src_agent;
    std::vector<hsa_amd_memory_copy_rect_ptr_t> srcs;
    std::vector<hsa_amd_memory_copy_rect_ptr_t> dsts;
    std::vector<hsa_dim3_t> ranges;
    std::vector<hsa_agent_t> dst_agents;
  };
  std::vector<RectGroup> rect_groups;

  const hsa_agent_t cpu_agent = dev().getCpuAgent();
  const hsa_agent_t backend_device = dev().getBackendDevice();

  gpu().releaseGpuMemoryFence(kSkipCpuWait);

  for (const amd::BatchCopyRectOp& op : copy_ops) {
    const Memory& src_memory =
        gpuMem(*op.src_memory->getDeviceMemory(*op.src_memory->getContext().devices()[0]));
    const Memory& dst_memory =
        gpuMem(*op.dst_memory->getDeviceMemory(*op.dst_memory->getContext().devices()[0]));
    hsa_agent_t src_agent = src_memory.getOwningAgent();
    hsa_agent_t dst_agent = dst_memory.getOwningAgent();
    // Peer copies run on this device's SDMA engines, matching the linear batch.
    if (src_agent.handle != dst_agent.handle && src_agent.handle != cpu_agent.handle &&
        dst_agent.handle != cpu_agent.handle) {
      dst_agent = (src_agent.handle == backend_device.handle) ? dst_agent : src_agent;
      src_agent = backend_device;
    }

    address src_base = reinterpret_cast<address>(src_memory.getDeviceMemory());
    address dst_base = reinterpret_cast<address>(dst_memory.getDeviceMemory());
    hsa_pitched_ptr_t src_pitched = {src_base + op.src_rect.offset(0, 0, 0), op.src_rect.rowPitch_,
                                     op.src_rect.slicePitch_};
    hsa_pitched_ptr_t dst_pitched = {dst_base + op.dst_rect.offset(0, 0, 0), op.dst_rect.rowPitch_,
                                     op.dst_rect.slicePitch_};
    hsa_dim3_t range = {static_cast<uint32_t>(op.size[0]), static_cast<uint32_t>(op.size[1]),
                        static_cast<uint32_t>(op.size[2])};

    auto group = std::find_if(rect_groups.rbegin(), rect_groups.rend(), [&](const RectGroup& g) {
      return g.src_agent.handle == src_agent.handle;
    });
    if (group == rect_groups.rend() || group->srcs.size() == kMaxEntries) {
      rect_groups.push_back(RectGroup{src_agent, {}, {}, {}, {}});
      group = rect_groups.rbegin();
    }
    hsa_dim3_t origin = {0, 0, 0};
    group->srcs.push_back(hsa_amd_memory_copy_rect_ptr_t{src_pitched, origin});
    group->dsts.push_back(hsa_amd_memory_copy_rect_ptr_t{dst_pitched, origin});
    group->ranges.push_back(range);
    group->dst_agents.push_back(dst_agent);
  }

  std::vector<hsa_signal_t> wait_events = gpu().Barriers().WaitingSignal(HwQueueEngine::Unknown);
  std::vector<ProfilingSignal*> group_signals;
  std::vector<hsa_amd_memory_copy_op_t> final_ops;
  final_ops.reserve(rect_groups.size());

  for (RectGroup& group : rect_groups) {
    hsa_amd_memory_copy_op_t rect_op = {};
    rect_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    rect_op.type = HSA_AMD_MEMORY_COPY_OP_RECT;
    rect_op.num_entries = static_cast<uint16_t>(group.srcs.size());
    rect_op.rect_src = group.srcs.data();
    rect_op.rect_dst = group.dsts.data();
    rect_op.range_list = group.ranges.data();
    rect_op.src_agent = group.src_agent;
    rect_op.dst_agent_list = group.dst_agents.data();
    final_ops.push_back(rect_op);
  }

  for (hsa_amd_memory_copy_op_t& copy_op : final_ops) {
    const bool from_host = copy_op.src_agent.handle == cpu_agent.handle;
    gpu().Barriers().SetActiveEngine(from_host ? HwQueueEngine::SdmaH2D : HwQueueEngine::SdmaD2H);
    copy_op.completion_signal = gpu().Barriers().ActiveSignal(1, gpu().timestamp());
    group_signals.push_back(gpu().Barriers().GetLastSignal());
  }

  const hsa_status_t status =
      Hsa::memory_async_batch_copy(final_ops.data(), static_cast<uint32_t>(final_ops.size()),
                                   static_cast<uint32_t>(wait_events.size()), wait_events.data());
  if (status != HSA_STATUS_SUCCESS) {
    for (size_t signal_index = 0; signal_index < final_ops.size(); ++signal_index) {
      gpu().Barriers().ResetCurrentSignal();
    }
    LogPrintfError("HSA batch rect copy failed with code %d", status);
    return false;
  }

  for (size_t signal_index = 0; signal_index + 1 < group_signals.size(); ++signal_index) {
    gpu().Barriers().AddExternalSignal(group_signals[signal_index]);
  }

  gpu().addSystemScope();
  gpu().setFenceDirty(false);
  return true;
}

// ================================================================================================
bool DmaBlitManager::copyImageToBuffer(device::Memory& srcMemory, device::Memory& dstMemory,
                                       const amd::Coord3D& srcOrigin, const amd::Coord3D& dstOrigin,
                                       const amd::Coord3D& size, bool entire, size_t rowPitch,
                                       size_t slicePitch, amd::CopyMetadata copyMetadata) const {
  // HSA copy functionality with a possible async operation, hence make sure GPU is done
  gpu().releaseGpuMemoryFence();

  bool result = false;

  if (setup_.disableCopyImageToBuffer_) {
    result = HostBlitManager::copyImageToBuffer(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                                entire, rowPitch, slicePitch, copyMetadata);
  } else {
    Image& srcImage = static_cast<roc::Image&>(srcMemory);
    Buffer& dstBuffer = static_cast<roc::Buffer&>(dstMemory);
    address dstHost = reinterpret_cast<address>(dstBuffer.getDeviceMemory()) + dstOrigin[0];

    // Use ROCm path for a transfer.
    // Note: it doesn't support SDMA
    hsa_ext_image_region_t image_region;
    image_region.offset.x = srcOrigin[0];
    image_region.offset.y = srcOrigin[1];
    image_region.offset.z = srcOrigin[2];
    image_region.range.x = size[0];
    image_region.range.y = size[1];
    image_region.range.z = size[2];

    hsa_status_t status = Hsa::image_export(gpu().gpu_device(), srcImage.getHsaImageObject(),
                                            dstHost, rowPitch, slicePitch, &image_region);
    result = (status == HSA_STATUS_SUCCESS) ? true : false;

    // hsa_ext_image_export need a system scope fence
    gpu().addSystemScope();

    // Check if a HostBlit transfer is required
    if (completeOperation_ && !result) {
      result = HostBlitManager::copyImageToBuffer(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                                  entire, rowPitch, slicePitch, copyMetadata);
    }
  }

  return result;
}

// ================================================================================================
bool DmaBlitManager::copyBufferToImage(device::Memory& srcMemory, device::Memory& dstMemory,
                                       const amd::Coord3D& srcOrigin, const amd::Coord3D& dstOrigin,
                                       const amd::Coord3D& size, bool entire, size_t rowPitch,
                                       size_t slicePitch, amd::CopyMetadata copyMetadata) const {
  // HSA copy functionality with a possible async operation, hence make sure GPU is done
  gpu().releaseGpuMemoryFence();

  bool result = false;

  if (setup_.disableCopyBufferToImage_) {
    result = HostBlitManager::copyBufferToImage(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                                entire, rowPitch, slicePitch, copyMetadata);
  } else {
    Buffer& srcBuffer = static_cast<roc::Buffer&>(srcMemory);
    Image& dstImage = static_cast<roc::Image&>(dstMemory);

    // Use ROC path for a transfer
    // Note: it doesn't support SDMA
    address srcHost = reinterpret_cast<address>(srcBuffer.getDeviceMemory()) + srcOrigin[0];

    hsa_ext_image_region_t image_region;
    image_region.offset.x = dstOrigin[0];
    image_region.offset.y = dstOrigin[1];
    image_region.offset.z = dstOrigin[2];
    image_region.range.x = size[0];
    image_region.range.y = size[1];
    image_region.range.z = size[2];

    hsa_status_t status = Hsa::image_import(gpu().gpu_device(), srcHost, rowPitch, slicePitch,
                                            dstImage.getHsaImageObject(), &image_region);
    result = (status == HSA_STATUS_SUCCESS) ? true : false;

    // hsa_ext_image_import need a system scope fence
    gpu().addSystemScope();

    // Check if a HostBlit tran sfer is required
    if (completeOperation_ && !result) {
      result = HostBlitManager::copyBufferToImage(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                                  entire, rowPitch, slicePitch, copyMetadata);
    }
  }

  return result;
}

// ================================================================================================
bool DmaBlitManager::copyImage(device::Memory& srcMemory, device::Memory& dstMemory,
                               const amd::Coord3D& srcOrigin, const amd::Coord3D& dstOrigin,
                               const amd::Coord3D& size, bool entire,
                               amd::CopyMetadata copyMetadata) const {
  // HSA copy functionality with a possible async operation, hence make sure GPU is done
  gpu().releaseGpuMemoryFence();

  bool result = false;

  if (setup_.disableCopyImage_) {
    return HostBlitManager::copyImage(srcMemory, dstMemory, srcOrigin, dstOrigin, size, entire,
                                      copyMetadata);
  } else {
    //! @todo Add HW accelerated path
    return HostBlitManager::copyImage(srcMemory, dstMemory, srcOrigin, dstOrigin, size, entire,
                                      copyMetadata);
  }

  return result;
}

// ================================================================================================
bool DmaBlitManager::rocrCopyBuffer(address dst, hsa_agent_t& dstAgent, const_address src,
                                    hsa_agent_t& srcAgent, size_t size,
                                    amd::CopyMetadata& copyMetadata) const {
  hsa_status_t status = HSA_STATUS_SUCCESS;
  uint32_t copyMask = 0;
  bool kUseRegularCopyApi = false;
  const bool requireSDMA =
      (copyMetadata.copyEnginePreference_ == amd::CopyMetadata::CopyEnginePreference::SDMA);
  bool forceSDMA = requireSDMA;
  HwQueueEngine engine = HwQueueEngine::Unknown;

  hsa_agent_t copyAgent, peerAgent;
  // Determine engine based on source and destination agents
  if (srcAgent.handle == dstAgent.handle) {
    // Device to same device
    engine = HwQueueEngine::SdmaD2D;
    copyAgent = srcAgent;
    peerAgent = dstAgent;
  } else {
    // Different devices
    if (srcAgent.handle == dev().getCpuAgent().handle) {
      // Host to device
      // Keep (dst=GPU, src=CPU) ordering for ROCr SDMA engine selection queries.
      engine = HwQueueEngine::SdmaH2D;
      copyAgent = srcAgent;
      peerAgent = dstAgent;
    } else if (dstAgent.handle == dev().getCpuAgent().handle) {
      // Device to host
      engine = HwQueueEngine::SdmaD2H;
      copyAgent = srcAgent;
      peerAgent = dstAgent;
    } else {
      // For P2P, always use the backendDevice as the copy agent. ROCr selects the
      // SDMA engine from the src_agent, so we place backendDevice there.
      // peerAgent must be the peer
      engine = HwQueueEngine::SdmaP2P;
      copyAgent = dev().getBackendDevice();
      peerAgent = (srcAgent.handle == copyAgent.handle) ? dstAgent : srcAgent;
      forceSDMA = true;
    }
  }

  gpu().Barriers().SetActiveEngine(engine);
  auto wait_events = gpu().Barriers().WaitingSignal(engine);
  hsa_signal_t active = gpu().Barriers().ActiveSignal(kInitSignalValueOne, gpu().timestamp());

  if (!kUseRegularCopyApi && engine != HwQueueEngine::Unknown) {
    // Check if this VirtualGPU already has an assigned engine with affinity
    uint32_t assignedEngineMask = gpu().AssignedSdmaEngine();

    // On GPUs with asymmetric engine restrictions copy_on_engine API will fail.
    // Guard against this by validating the cached engine
    uint32_t validMaskForEngine = dev().GetSdmaValidMask(engine);
    if (assignedEngineMask != 0 && engine != HwQueueEngine::SdmaP2P &&
        (assignedEngineMask & validMaskForEngine)) {
      // This VirtualGPU/stream already has an assigned engine that is valid for the
      // current copy direction - just use it. Stream ordering handles any busy conditions.
      copyMask = assignedEngineMask;

      ClPrint(amd::LOG_DEBUG, amd::LOG_COPY,
              "Using assigned SDMA engine for VirtualGPU %p: mask=0x%x, engine_type=%d",
              &gpu(), copyMask, engine);
    } else {
      // No assigned engine yet - allocate one using device-level allocator
      copyMask = dev().AllocateSdmaEngine(&gpu(), engine, peerAgent, copyAgent);

      if (copyMask != 0) {
        // Store the assigned engine in the VirtualGPU for future use
        gpu().SetAssignedSdmaEngine(copyMask);

        ClPrint(amd::LOG_INFO, amd::LOG_COPY,
                "Allocated new SDMA engine for VirtualGPU %p: mask=0x%x, engine_type=%d",
                &gpu(), copyMask, engine);
      } else {
        ClPrint(amd::LOG_WARNING, amd::LOG_COPY,
                "Failed to allocate SDMA engine for VirtualGPU %p", &gpu());
        if (requireSDMA) {
          status = HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        } else {
          kUseRegularCopyApi = true;
        }
      }
    }

    if (copyMask != 0 && status == HSA_STATUS_SUCCESS) {
      // Copy on the first available free engine if ROCr returns a valid mask
      hsa_amd_sdma_engine_id_t copyEngine = static_cast<hsa_amd_sdma_engine_id_t>(copyMask);

      ClPrint(amd::LOG_DEBUG, amd::LOG_COPY2,
              "HSA Copy copy_engine=0x%x, dst=0x%zx, src=0x%zx, "
              "size=%ld, forceSDMA=%d, engineOp=%s, wait_event=0x%zx, completion_signal=0x%zx",
              copyEngine, dst, src, size, forceSDMA, EngineOpName(engine),
              (wait_events.size() != 0) ? wait_events[0].handle : 0, active.handle);

      status =
          Hsa::memory_async_copy_on_engine(dst, peerAgent, src, copyAgent, size, wait_events.size(),
                                           wait_events.data(), active, copyEngine, forceSDMA);
    } else if (!requireSDMA) {
      kUseRegularCopyApi = true;
    }
  }

  if (engine == HwQueueEngine::Unknown || kUseRegularCopyApi) {
    ClPrint(amd::LOG_DEBUG, amd::LOG_COPY2,
            "HSA Copy dst=0x%zx, src=0x%zx, size=%ld, wait_event=0x%zx, "
            "completion_signal=0x%zx, engineOp=%s",
            dst, src, size, (wait_events.size() != 0) ? wait_events[0].handle : 0, active.handle,
            EngineOpName(engine));

    status = Hsa::memory_async_copy(dst, peerAgent, src, copyAgent, size, wait_events.size(),
                                    wait_events.data(), active);
  }

  if (status == HSA_STATUS_SUCCESS) {
    gpu().addSystemScope();
    // The ROCR copy api guarantees coherency after the copy
    gpu().setFenceDirty(false);
  } else {
    gpu().Barriers().ResetCurrentSignal();
    if (requireSDMA) {
      LogPrintfError("Required SDMA copy failed with code %d", status);
    } else {
      LogPrintfError("HSA copy failed with code %d, falling to Blit copy", status);
    }
  }

  return (status == HSA_STATUS_SUCCESS);
}


// ================================================================================================
bool DmaBlitManager::hsaCopy(const Memory& srcMemory, const Memory& dstMemory,
                             const amd::Coord3D& srcOrigin, const amd::Coord3D& dstOrigin,
                             const amd::Coord3D& size, amd::CopyMetadata& copyMetadata) const {
  address src = reinterpret_cast<address>(srcMemory.getDeviceMemory());
  address dst = reinterpret_cast<address>(dstMemory.getDeviceMemory());

  bool skipCpuWait = true;

  src += srcOrigin[0];
  dst += dstOrigin[0];

  // Owning agents are computed when the memory is created, including IPC/VMM-imported
  // memory, so no per-copy pointer_info query is needed.
  hsa_agent_t srcAgent = srcMemory.getOwningAgent();
  hsa_agent_t dstAgent = dstMemory.getOwningAgent();

  // Blocking D2H copies need a wait anyways so better wait here
  // than having to wait on the device for dependent signals for SDMA which is slow
  if (!copyMetadata.isAsync_ && !srcMemory.isHostMemDirectAccess() &&
      dstMemory.isHostMemDirectAccess()) {
    skipCpuWait = false;
  }

  gpu().releaseGpuMemoryFence(skipCpuWait);

  return rocrCopyBuffer(dst, dstAgent, src, srcAgent, size[0], copyMetadata);
}

// ================================================================================================
bool DmaBlitManager::submitCopyBatch(const std::vector<amd::BatchCopyOp>& copyOps,
                                     const std::vector<hsa_signal_t>* externalWaitEvents,
                                     std::vector<ProfilingSignal*>* outBatchSignals) const {
  if (copyOps.empty()) {
    return true;
  }

  // Build the array of HSA copy operation descriptors
  std::vector<hsa_amd_memory_copy_op_t> hsaCopyOps;
  hsaCopyOps.reserve(copyOps.size());

  hsa_agent_t cpuAgent = dev().getCpuAgent();
  hsa_agent_t backendDevice = dev().getBackendDevice();

  for (const auto& op : copyOps) {
    const Memory& srcMem = gpuMem(*op.srcMemory->getDeviceMemory(
        *op.srcMemory->getContext().devices()[0]));
    const Memory& dstMem = gpuMem(*op.dstMemory->getDeviceMemory(
        *op.dstMemory->getContext().devices()[0]));

    address src = reinterpret_cast<address>(srcMem.getDeviceMemory()) + op.srcOffset;
    address dst = reinterpret_cast<address>(dstMem.getDeviceMemory()) + op.dstOffset;

    // Owning agents are cached at memory creation time.
    hsa_agent_t srcAgent = srcMem.getOwningAgent();
    hsa_agent_t dstAgent = dstMem.getOwningAgent();

    // Normalize agents to ensure the calling device's SDMA engines are used,
    // matching the rocrCopyBuffer agent selection logic.
    if (srcAgent.handle != dstAgent.handle &&
        srcAgent.handle != cpuAgent.handle && dstAgent.handle != cpuAgent.handle) {
      // P2P: force calling device's backend as src_agent, peer as dst_agent.
      // ROCr selects copy_agent from src_agent, so this ensures the calling
      // device's SDMA engines are used.
      dstAgent = (srcAgent.handle == backendDevice.handle) ? dstAgent : srcAgent;
      srcAgent = backendDevice;
    }

    hsa_amd_memory_copy_op_t hsaOp = {};
    hsaOp.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    hsaOp.src = src;
    hsaOp.src_agent = srcAgent;
    hsaOp.dst = dst;
    hsaOp.dst_agent = dstAgent;
    hsaOp.size = op.size;

    switch (op.metadata.copyOpType_) {
    case amd::CopyMetadata::kCopyOpSwap:
      hsaOp.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
      hsaOp.src_size = op.size;
      hsaOp.dst_size = (op.sizeB > 0) ? op.sizeB : op.size;
      break;
    case amd::CopyMetadata::kCopyOpIndirectSrc:
      hsaOp.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC;
      break;
    case amd::CopyMetadata::kCopyOpIndirectDst:
      hsaOp.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST;
      break;
    case amd::CopyMetadata::kCopyOpIndirectSrcDst:
      hsaOp.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST;
      break;
    default:
      hsaOp.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      break;
    }

    if (op.wait.function != 0) {
      hsaOp.wait.function = static_cast<uint16_t>(op.wait.function);
      hsaOp.wait.scope = HSA_FENCE_SCOPE_SYSTEM;
      hsaOp.wait.addr = op.wait.addr;
      hsaOp.wait.value = op.wait.value;
      hsaOp.wait.mask = op.wait.mask;
    }
    if (op.signal.operation != 0) {
      hsaOp.signal.operation = static_cast<uint16_t>(op.signal.operation);
      hsaOp.signal.scope = HSA_FENCE_SCOPE_SYSTEM;
      hsaOp.signal.addr = op.signal.addr;
      hsaOp.signal.data = op.signal.data;
    }

    hsaCopyOps.push_back(hsaOp);
  }

  return rocrCopyBufferBatch(hsaCopyOps, externalWaitEvents, outBatchSignals);
}

// ================================================================================================
bool DmaBlitManager::rocrCopyBufferBatch(const std::vector<hsa_amd_memory_copy_op_t>& copyOps,
                                         const std::vector<hsa_signal_t>* externalWaitEvents,
                                         std::vector<ProfilingSignal*>* outBatchSignals) const {

  if (copyOps.empty()) {
    return true;
  }

  // Holds taken by this call; earlier ones belong to the caller
  const size_t heldMark = gpu().Barriers().HeldSignalCount();
  hsa_agent_t cpuAgent = dev().getCpuAgent();

  // Group ops by engine type so each engine group gets its own completion signal.
  // Only SdmaD2H(1), SdmaH2D(2), SdmaD2D(3) are used; size must cover max index + 1.
  constexpr size_t kNumCopyOpBins = HwQueueEngine::SdmaD2D + 1;
  std::vector<hsa_amd_memory_copy_op_t> engineOps[kNumCopyOpBins];
  // Ops with a wait or signal are submitted as-is; merging would change their scope.
  std::vector<std::pair<HwQueueEngine, hsa_amd_memory_copy_op_t>> waitSignalOps;

  for (const auto& op : copyOps) {
    HwQueueEngine engine;
    if (op.src_agent.handle == cpuAgent.handle) {
      engine = HwQueueEngine::SdmaH2D;
    } else if (op.dst_agent.handle == cpuAgent.handle) {
      engine = HwQueueEngine::SdmaD2H;
    } else {
      engine = HwQueueEngine::SdmaD2D;
    }
    if (op.wait.function != HSA_AMD_MEMORY_COPY_WAIT_ALWAYS ||
        op.signal.operation != HSA_AMD_MEMORY_COPY_SIGNAL_NONE) {
      waitSignalOps.emplace_back(engine, op);
      continue;
    }
    engineOps[engine].push_back(op);
  }

  // Capture wait events once before dispatching any groups.
  std::vector<hsa_signal_t> wait_events;
  if (externalWaitEvents) {
    wait_events = *externalWaitEvents;
  } else {
    wait_events = gpu().Barriers().WaitingSignal(HwQueueEngine::Unknown);
  }

  // Submit each non-empty engine group as a separate batch with its own signal.
  // Within each group, ops are grouped by type (SWAP and each INDIRECT mode
  // each become one multi-entry op; see the bucket declarations below).
  // LINEAR ops share one src_agent per engine group.
  // SdmaD2D only: same (src, size) with multiple dsts → BROADCAST.
  // Remaining LINEAR ops → one MULTI or LINEAR.
  hsa_status_t status = HSA_STATUS_SUCCESS;
  std::vector<ProfilingSignal*> groupSignals;

  // Assigns one completion signal per op and submits the ops in chunks
  auto submitOps = [&](std::vector<hsa_amd_memory_copy_op_t>& finalOps, HwQueueEngine engine) {
    // Submit in chunks so a capped signal ring never waits on a signal of an unsubmitted op.
    const size_t chunk = std::max<size_t>(gpu().Barriers().MaxUnsubmittedSignals(), 1);
    for (size_t first = 0; first < finalOps.size(); first += chunk) {
      const size_t last = std::min(finalOps.size(), first + chunk);
      for (size_t i = first; i < last; ++i) {
        finalOps[i].completion_signal = gpu().Barriers().ActiveSignal(1, gpu().timestamp());
        groupSignals.push_back(gpu().Barriers().GetLastSignal());
      }

      for (size_t i = first; i < last; ++i) {
        const auto& op = finalOps[i];
        if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST) {
          for (uint32_t d = 0; d < op.num_entries; ++d) {
            ClPrint(amd::LOG_DEBUG, amd::LOG_COPY2,
                    "HSA BatchCopy Broadcast [%u/%u] engineOp=%s, src=%p, dst=%p, "
                    "size=%zu, wait_event=0x%zx, completion_signal=0x%zx",
                    d + 1, op.num_entries, EngineOpName(engine), op.src, op.dst_list[d], op.size,
                    (wait_events.size() != 0) ? wait_events[0].handle : 0,
                    op.completion_signal.handle);
          }
        } else if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP) {
          for (uint32_t d = 0; d < op.num_entries; ++d) {
            ClPrint(amd::LOG_DEBUG, amd::LOG_COPY2,
                    "HSA BatchCopy Swap [%u/%u] engineOp=%s, addr_a=%p, addr_b=%p, "
                    "size=%zu, wait_event=0x%zx, completion_signal=0x%zx",
                    d + 1, op.num_entries, EngineOpName(engine), op.src_list[d], op.dst_list[d],
                    op.size_list[d], (wait_events.size() != 0) ? wait_events[0].handle : 0,
                    op.completion_signal.handle);
          }
        } else if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC ||
                   op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST ||
                   op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST) {
          const char* indirect_kind =
              (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC)   ? "Src"
              : (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST) ? "Dst"
                                                                        : "SrcDst";
          for (uint32_t d = 0; d < op.num_entries; ++d) {
            ClPrint(amd::LOG_DEBUG, amd::LOG_COPY2,
                    "HSA BatchCopy Indirect%s [%u/%u] engineOp=%s, dst=%p, src=%p, "
                    "size=%zu, wait_event=0x%zx, completion_signal=0x%zx",
                    indirect_kind, d + 1, op.num_entries, EngineOpName(engine), op.dst_list[d],
                    op.src_list[d], op.size_list[d],
                    (wait_events.size() != 0) ? wait_events[0].handle : 0,
                    op.completion_signal.handle);
          }
        } else if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR && op.num_entries > 0) {
          for (uint32_t d = 0; d < op.num_entries; ++d) {
            ClPrint(amd::LOG_DEBUG, amd::LOG_COPY2,
                    "HSA BatchCopy Multi [%u/%u] engineOp=%s, src=%p, dst=%p, "
                    "size=%zu, wait_event=0x%zx, completion_signal=0x%zx",
                    d + 1, op.num_entries, EngineOpName(engine), op.src_list[d], op.dst_list[d],
                    op.size_list[d], (wait_events.size() != 0) ? wait_events[0].handle : 0,
                    op.completion_signal.handle);
          }
        } else {
          ClPrint(amd::LOG_DEBUG, amd::LOG_COPY2,
                  "HSA BatchCopy Linear [%zu/%zu] engineOp=%s, dst=%p, src=%p, size=%zu, "
                  "src_agent=0x%zx, dst_agent=0x%zx, wait_event=0x%zx, completion_signal=0x%zx",
                  i, finalOps.size(), EngineOpName(engine), op.dst, op.src, op.size,
                  op.src_agent.handle, op.dst_agent.handle,
                  (wait_events.size() != 0) ? wait_events[0].handle : 0,
                  op.completion_signal.handle);
        }
      }

      status =
          Hsa::memory_async_batch_copy(finalOps.data() + first, static_cast<uint32_t>(last - first),
                                       wait_events.size(), wait_events.data());

      if (status != HSA_STATUS_SUCCESS) {
        for (size_t s = first; s < last; ++s) {
          gpu().Barriers().ResetCurrentSignal();
        }
        LogPrintfError("HSA batch copy failed with code %d for engine %d", status, engine);
        // The next dispatch waits on the submitted chunks on the GPU; holds stay until then
        groupSignals.resize(groupSignals.size() - (last - first));
        for (auto* sig : groupSignals) {
          gpu().Barriers().AddExternalSignal(sig);
        }
        return false;
      }
      // Later acquisitions must not rearm these before the final barrier waits on them.
      for (size_t s = groupSignals.size() - (last - first); s < groupSignals.size(); ++s) {
        gpu().Barriers().HoldSignal(groupSignals[s]);
      }
    }
    return true;
  };

  for (uint32_t e = 0; e < kNumCopyOpBins; ++e) {
    auto& ops = engineOps[e];
    if (ops.empty()) continue;

    HwQueueEngine engine = static_cast<HwQueueEngine>(e);

    struct BcastKey {
      const void* src;
      size_t size;
      bool operator<(const BcastKey& o) const {
        if (src != o.src) return src < o.src;
        return size < o.size;
      }
    };
    struct BcastEntry {
      hsa_amd_memory_copy_op_t tmpl;
      std::vector<void*> dsts;
      std::vector<hsa_agent_t> dst_agents;
    };
    std::map<BcastKey, BcastEntry> broadcast_groups;

    struct MultiArrays {
      std::vector<void*> srcs;
      std::vector<void*> dsts;
      std::vector<hsa_agent_t> dst_agents;
      std::vector<size_t> sizes;
      std::vector<size_t> dst_sizes;
    };

    MultiArrays swapPending;
    hsa_agent_t swapSrcAgent = {};
    MultiArrays linear_pending;
    hsa_agent_t linear_src_agent = {};

    // Indirect ops are bucketed by their indirect mode (SRC / DST / SRCDST)
    // into multi-entry HSA ops, one bucket per mode.  All entries in one
    // bucket share the same op.type because the indirect mode is encoded in
    // op.type; src_agent is captured from the first op in each bucket.
    struct IndirectBucket {
      MultiArrays pending;
      hsa_agent_t src_agent = {};
    };
    std::map<hsa_amd_memory_copy_op_type_t, IndirectBucket> indirectPending;

    auto isIndirectType = [](hsa_amd_memory_copy_op_type_t type) -> bool {
      switch (type) {
        case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC:
        case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST:
        case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST:
          return true;
        default:
          return false;
      }
    };

    for (const auto& op : ops) {
      if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP) {
        if (swapPending.srcs.empty()) swapSrcAgent = op.src_agent;
        swapPending.srcs.push_back(op.src);
        swapPending.dsts.push_back(op.dst);
        swapPending.dst_agents.push_back(op.dst_agent);
        swapPending.sizes.push_back(op.src_size);
        swapPending.dst_sizes.push_back(op.dst_size);
        continue;
      }
      const auto opType = static_cast<hsa_amd_memory_copy_op_type_t>(op.type);
      if (isIndirectType(opType)) {
        auto& bucket = indirectPending[opType];
        if (bucket.pending.srcs.empty()) bucket.src_agent = op.src_agent;
        bucket.pending.srcs.push_back(op.src);
        bucket.pending.dsts.push_back(op.dst);
        bucket.pending.dst_agents.push_back(op.dst_agent);
        bucket.pending.sizes.push_back(op.size);
        continue;
      }
      if (linear_pending.srcs.empty() && broadcast_groups.empty()) {
        linear_src_agent = op.src_agent;
      }
      if (engine == HwQueueEngine::SdmaD2D) {
        auto& broadcast_entry = broadcast_groups[BcastKey{op.src, op.size}];
        if (broadcast_entry.dsts.empty()) {
          broadcast_entry.tmpl = op;
        }
        broadcast_entry.dsts.push_back(op.dst);
        broadcast_entry.dst_agents.push_back(op.dst_agent);
      } else {
        linear_pending.srcs.push_back(const_cast<void*>(op.src));
        linear_pending.dsts.push_back(op.dst);
        linear_pending.dst_agents.push_back(op.dst_agent);
        linear_pending.sizes.push_back(op.size);
      }
    }

    gpu().Barriers().SetActiveEngine(engine);

    std::vector<MultiArrays> multiStore;
    // Upper-bound entries that land in multiStore: one swap bucket + one
    // multi bucket + one per populated indirect-mode bucket.
    multiStore.reserve(1 + 1 + indirectPending.size());

    std::vector<hsa_amd_memory_copy_op_t> finalOps;

    // ROCr's num_entries is a uint16_t (indirect ops: at most 1024), so split larger ops instead of
    // letting the count wrap.
    auto pushMultiOp = [&finalOps](const hsa_amd_memory_copy_op_t& op, size_t total,
                                   size_t maxEntries = std::numeric_limits<uint16_t>::max()) {
      for (size_t first = 0; first < total; first += maxEntries) {
        hsa_amd_memory_copy_op_t part = op;
        part.num_entries = static_cast<uint16_t>(std::min(total - first, maxEntries));
        part.dst_list += first;
        part.dst_agent_list += first;
        if (op.type != HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST) {  // src and size are scalars there
          part.src_list += first;
          part.size_list += first;
        }
        finalOps.push_back(part);
      }
    };

    // --- Emit SWAP batch ---
    if (!swapPending.srcs.empty()) {
      const bool has_asymmetric = swapPending.sizes != swapPending.dst_sizes;

      if (has_asymmetric) {
        // Asymmetric: one scalar op per entry.
        for (size_t i = 0; i < swapPending.srcs.size(); ++i) {
          hsa_amd_memory_copy_op_t swap = {};
          swap.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
          swap.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
          swap.src_agent = swapSrcAgent;
          swap.src = swapPending.srcs[i];
          swap.dst = swapPending.dsts[i];
          swap.dst_agent = swapPending.dst_agents[i];
          swap.src_size = swapPending.sizes[i];
          swap.dst_size = swapPending.dst_sizes[i];
          swap.num_entries = 0;
          finalOps.push_back(swap);
        }
      } else {
        // Symmetric: one multi-entry op.
        multiStore.push_back(std::move(swapPending));
        auto& stored = multiStore.back();

        hsa_amd_memory_copy_op_t swap = {};
        swap.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
        swap.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP;
        swap.src_agent = swapSrcAgent;
        swap.src_list = stored.srcs.data();
        swap.dst_list = stored.dsts.data();
        swap.dst_agent_list = stored.dst_agents.data();
        swap.size_list = stored.sizes.data();
        pushMultiOp(swap, stored.srcs.size());
      }
    }

    // --- Emit LINEAR / BROADCAST batches ---
    for (auto& [bcast_key, broadcast_entry] : broadcast_groups) {
      if (broadcast_entry.dsts.size() > 1) {
        hsa_amd_memory_copy_op_t bcast = {};
        bcast.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
        bcast.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
        bcast.src = broadcast_entry.tmpl.src;
        bcast.src_agent = linear_src_agent;
        bcast.dst_list = broadcast_entry.dsts.data();
        bcast.dst_agent_list = broadcast_entry.dst_agents.data();
        bcast.size = broadcast_entry.tmpl.size;
        pushMultiOp(bcast, broadcast_entry.dsts.size());
      } else {
        for (size_t i = 0; i < broadcast_entry.dsts.size(); ++i) {
          linear_pending.srcs.push_back(const_cast<void*>(broadcast_entry.tmpl.src));
          linear_pending.dsts.push_back(broadcast_entry.dsts[i]);
          linear_pending.dst_agents.push_back(broadcast_entry.dst_agents[i]);
          linear_pending.sizes.push_back(broadcast_entry.tmpl.size);
        }
      }
    }

    if (linear_pending.srcs.size() > 1) {
      multiStore.push_back(std::move(linear_pending));
      auto& stored = multiStore.back();

      hsa_amd_memory_copy_op_t multi = {};
      multi.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      multi.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      multi.src_list = stored.srcs.data();
      multi.src_agent = linear_src_agent;
      multi.dst_list = stored.dsts.data();
      multi.dst_agent_list = stored.dst_agents.data();
      multi.size_list = stored.sizes.data();
      pushMultiOp(multi, stored.srcs.size());
    } else if (linear_pending.srcs.size() == 1) {
      hsa_amd_memory_copy_op_t linear = {};
      linear.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      linear.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      linear.src = linear_pending.srcs[0];
      linear.src_agent = linear_src_agent;
      linear.dst = linear_pending.dsts[0];
      linear.dst_agent = linear_pending.dst_agents[0];
      linear.size = linear_pending.sizes[0];
      finalOps.push_back(linear);
    }

    // --- Emit INDIRECT batches ---
    // The runtime accepts both the multi-entry form (num_entries > 0, with
    // *_list arrays) and the scalar form (num_entries == 0, with the scalar
    // src/dst/size fields) for indirect dispatch. We always emit the
    // multi-entry form here for consistency with the rest of the batch path.
    for (auto& [type, bucket] : indirectPending) {
      multiStore.push_back(std::move(bucket.pending));
      auto& stored = multiStore.back();

      hsa_amd_memory_copy_op_t indirect = {};
      indirect.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      indirect.type = type;
      indirect.src_agent = bucket.src_agent;
      indirect.src_list = stored.srcs.data();
      indirect.dst_list = stored.dsts.data();
      indirect.dst_agent_list = stored.dst_agents.data();
      indirect.size_list = stored.sizes.data();
      constexpr size_t kMaxIndirectEntries = 1024;
      pushMultiOp(indirect, stored.srcs.size(), kMaxIndirectEntries);
    }

    if (!finalOps.empty() && !submitOps(finalOps, engine)) {
      return false;
    }
  }

  // Waits may depend on lower-index entries, so these keep the input order across engines
  for (size_t first = 0; first < waitSignalOps.size();) {
    const HwQueueEngine engine = waitSignalOps[first].first;
    std::vector<hsa_amd_memory_copy_op_t> run;
    for (; first < waitSignalOps.size() && waitSignalOps[first].first == engine; ++first) {
      run.push_back(waitSignalOps[first].second);
    }
    if (!submitOps(run, engine)) {
      return false;
    }
  }

  // All-but-last group signals go to outBatchSignals for external tracking.
  // The last group's signal remains at GetLastSignal() for the caller.
  if (outBatchSignals) {
    for (size_t i = 0; i + 1 < groupSignals.size(); ++i) {
      outBatchSignals->push_back(groupSignals[i]);
    }
  } else {
    // No caller joins the earlier signals, so the holds only had to cover the submission
    gpu().Barriers().ReleaseHeldSignals(heldMark);
  }

  gpu().addSystemScope();
  gpu().setFenceDirty(false);
  return true;
}

// ================================================================================================
// Get Staging or Pinned memory buffer
void DmaBlitManager::getBuffer(const_address hostMem, size_t size, bool enablePin, bool first_tx,
                               DmaBlitManager::BufferState& buffState) const {
  bool doHostPinning = enablePin && (size > MinSizeForPinnedXfer);
  size_t copyChunkSize = doHostPinning ? PinXferSize : StagingXferSize;
  size_t xferSize = std::min(size, copyChunkSize);

  if (doHostPinning) {  // Pin host Memory
    char* alignedHost = reinterpret_cast<char*>(const_cast<unsigned char*>(hostMem));
    size_t partial1 = 0;
    size_t partial2 = 0;
    if (xferSize > PinXferSize && first_tx) {
      // Align to 4K boundary
      alignedHost = const_cast<char*>(
          amd::alignDown(reinterpret_cast<const char*>(hostMem), PinnedMemoryAlignment));
      // Find partial size of unaligned copy
      partial2 = reinterpret_cast<const char*>(hostMem) - alignedHost;
      size_t tmpSize = amd::alignUp(PinXferSize + partial2, PinnedMemoryAlignment);
      xferSize = std::min(tmpSize - partial2, size);
    }
    amd::Memory* pinnedMem = pinHostMemory(alignedHost, xferSize, partial1);
    if (pinnedMem != nullptr) {
      Memory* pinnedMemory = dev().getRocMemory(pinnedMem);
      address pinBuffer = pinnedMemory->getDeviceMemory();
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_COPY, "HSA Copy Using Pinned resource size %d",
              xferSize);
      buffState.copySize_ = xferSize;
      buffState.buffer_ = pinBuffer + partial1 + partial2;
      buffState.pinnedMem_ = pinnedMem;
      return;
    }
    LogWarning("DmaBlitManager::getBuffer failed to pin a resource!");
  }
  // If Memory Pinning fails, failback to staging buffer
  xferSize = std::min(xferSize, StagingXferSize);
  ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_COPY, "HSA Copy Using Staging resource size %d",
          xferSize);
  buffState.copySize_ = xferSize;
  buffState.buffer_ = gpu().Staging().Acquire(std::min(xferSize, StagingXferSize));
}

// ================================================================================================
void DmaBlitManager::releaseBuffer(BufferState& buffer) const {
  if (buffer.pinnedMem_) {
    gpu().addPinnedMem(buffer.pinnedMem_);
  }
}

// ================================================================================================
bool DmaBlitManager::hsaCopyStagedOrPinned(const_address hostSrc, address hostDst, size_t size,
                                           bool hostToDev, amd::CopyMetadata& copyMetadata,
                                           bool enablePin) const {
  // Do not skip wait here for D2H. Resolving dependent signals for SDMA engine is slow
  gpu().releaseGpuMemoryFence(hostToDev || !dev().settings().blocking_blit_);
  // If Pinning is enabled, Pin host Memory for copy size > MinSizeForPinnedTransfer
  // For 16KB < size <= MinSizeForPinnedTransfer Use staging buffer without pinning
  bool status = true;
  size_t copyOffset = 0;
  size_t totalSize = size;

  // src and dst agent for rocr
  hsa_agent_t srcAgent = hostToDev ? dev().getCpuAgent() : dev().getBackendDevice();
  hsa_agent_t dstAgent = hostToDev ? dev().getBackendDevice() : dev().getCpuAgent();
  bool firstTx = true;
  while (totalSize > 0) {
    const_address hostmem = hostToDev ? hostSrc : hostDst;
    // Get Pinned Host Memory or Staging buffer based on copy size
    BufferState outBuffer = {0};
    getBuffer(static_cast<const_address>(hostmem + copyOffset), totalSize, enablePin, firstTx,
              outBuffer);
    size_t copysize = outBuffer.copySize_;
    address stagingBuffer = outBuffer.buffer_;
    if (stagingBuffer == 0) {
      LogWarning("DmaBlitManager::hsaCopyStagedOrPinned Buffer creation failed!");
      status = false;
      break;
    }
    if (hostToDev) {                          // H2D Path
      if (outBuffer.pinnedMem_ == nullptr) {  // Copy to Staging Buffer
        ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_COPY, "memcpy stg buf=%p, host src=%p, size=%zu",
                stagingBuffer, hostSrc + copyOffset, copysize);
        memcpy(stagingBuffer, hostSrc + copyOffset, copysize);
      }
      ClPrint(amd::LOG_DEBUG, amd::LOG_COPY, "HSA Async Copy staged H2D, Async=%d",
              copyMetadata.isAsync_);
      address dst = hostDst + copyOffset;
      status = rocrCopyBuffer(dst, dstAgent, stagingBuffer, srcAgent, copysize, copyMetadata);
      if (!status) {
        // Release Pinned Memory back to pool if any
        releaseBuffer(outBuffer);
        break;
      }
    } else {  // D2H Path
      ClPrint(amd::LOG_DEBUG, amd::LOG_COPY, "HSA Async Copy staged D2H, Async=%d",
              copyMetadata.isAsync_);
      const_address src = static_cast<const_address>(hostSrc) + copyOffset;
      status = rocrCopyBuffer(stagingBuffer, dstAgent, src, srcAgent, copysize, copyMetadata);
      if (status) {
        if (outBuffer.pinnedMem_ == nullptr) {
          // Wait for current signal of previous rocr copy if its not pinned mem
          gpu().Barriers().WaitCurrent();
          ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_COPY, "memcpy host dst=%p, stg buf=%p, size=%zu",
                  hostDst + copyOffset, stagingBuffer, copysize);
          memcpy(hostDst + copyOffset, stagingBuffer, copysize);
        }
      } else {
        // Release Pinned Memory back to pool if any
        releaseBuffer(outBuffer);
        break;
      }
    }

    // Release Pinned Memory back to pool if any
    releaseBuffer(outBuffer);
    // Update Offset and Transfer Size
    copyOffset += copysize;
    totalSize -= copysize;
    firstTx = false;
  }

  // @note: HIP requires to unpin all memory after operation, due to an optimization with
  // direct HSA signal check HIP avoids the command completion wait
  if (amd::IS_HIP && (gpu().command() != nullptr) && gpu().command()->IsMemoryPinned()) {
    gpu().Barriers().WaitCurrent();
    gpu().command()->ReleasePinnedMemory();
  }

  if (!status) {
    return false;
  }

  return true;
}

// ================================================================================================
KernelBlitManager::KernelBlitManager(VirtualGPU& gpu, Setup setup)
    : DmaBlitManager(gpu, setup), program_(nullptr), xferBufferSize_(0) {
  for (uint i = 0; i < BlitTotal; ++i) {
    kernels_[i] = nullptr;
  }

  completeOperation_ = false;
}

KernelBlitManager::~KernelBlitManager() {
  for (uint i = 0; i < NumBlitKernels(); ++i) {
    if (nullptr != kernels_[i]) {
      kernels_[i]->release();
    }
  }

  if (nullptr != program_) {
    program_->release();
  }

  if (nullptr != context_) {
    // Release a dummy context
    context_->release();
  }
}

bool KernelBlitManager::create(amd::Device& device) {
  if (!DmaBlitManager::create(device)) {
    return false;
  }

  if (!createProgram(static_cast<Device&>(device))) {
    return false;
  }
  return true;
}

// ================================================================================================
bool KernelBlitManager::createProgram(Device& device) {
  if (device.blitProgram() == nullptr) {
    if (!device.createBlitProgram()) {
      return false;
    }
  }

  std::vector<amd::Device*> devices{&device};

  // Save context and program for this device
  context_ = device.blitProgram()->context_;
  context_->retain();
  program_ = device.blitProgram()->program_;
  program_->retain();

  bool result = false;
  do {
    // Create kernel objects for all blits
    for (uint i = 0; i < NumBlitKernels(); ++i) {
      const amd::Symbol* symbol = program_->findSymbol(BlitName[i]);
      if (symbol == nullptr) {
        // Not all blit kernels are needed in some setup, so continue with the rest
        continue;
      }
      kernels_[i] = new amd::Kernel(*program_, *symbol, BlitName[i]);
      if (kernels_[i] == nullptr) {
        break;
      }
      // Validate blit kernels for the scratch memory usage (pre SI)
      if (!device.validateKernel(*kernels_[i], &gpu())) {
        break;
      }
    }

    result = true;
  } while (!result);

  return result;
}

// The following data structures will be used for the view creations.
// Some formats has to be converted before a kernel blit operation
struct FormatConvertion {
  uint32_t clOldType_;
  uint32_t clNewType_;
};

// The list of rejected data formats and corresponding conversion
static constexpr FormatConvertion RejectedData[] = {
    {CL_UNORM_INT8, CL_UNSIGNED_INT8},       {CL_UNORM_INT16, CL_UNSIGNED_INT16},
    {CL_SNORM_INT8, CL_UNSIGNED_INT8},       {CL_SNORM_INT16, CL_UNSIGNED_INT16},
    {CL_HALF_FLOAT, CL_UNSIGNED_INT16},      {CL_FLOAT, CL_UNSIGNED_INT32},
    {CL_SIGNED_INT8, CL_UNSIGNED_INT8},      {CL_SIGNED_INT16, CL_UNSIGNED_INT16},
    {CL_UNORM_INT_101010, CL_UNSIGNED_INT8}, {CL_SIGNED_INT32, CL_UNSIGNED_INT32}};

// The list of rejected channel's order and corresponding conversion
static constexpr FormatConvertion RejectedOrder[] = {
    {CL_A, CL_R},        {CL_RA, CL_RG},      {CL_LUMINANCE, CL_R}, {CL_INTENSITY, CL_R},
    {CL_RGB, CL_RGBA},   {CL_BGRA, CL_RGBA},  {CL_ARGB, CL_RGBA},   {CL_sRGB, CL_RGBA},
    {CL_sRGBx, CL_RGBA}, {CL_sRGBA, CL_RGBA}, {CL_sBGRA, CL_RGBA},  {CL_DEPTH, CL_R}};

const uint RejectedFormatDataTotal = sizeof(RejectedData) / sizeof(FormatConvertion);
const uint RejectedFormatChannelTotal = sizeof(RejectedOrder) / sizeof(FormatConvertion);

// ================================================================================================
bool KernelBlitManager::copyBufferToImage(device::Memory& srcMemory, device::Memory& dstMemory,
                                          const amd::Coord3D& srcOrigin,
                                          const amd::Coord3D& dstOrigin, const amd::Coord3D& size,
                                          bool entire, size_t rowPitch, size_t slicePitch,
                                          amd::CopyMetadata copyMetadata) const {
  guarantee((dev().info().imageSupport_ != false), "Image not supported on this device");

  std::scoped_lock k(lockXferOps_);
  bool result = false;
  amd::Image* dstImage = static_cast<amd::Image*>(dstMemory.owner());
  size_t imgRowPitch = size[0] * dstImage->getImageFormat().getElementSize();
  size_t imgSlicePitch = imgRowPitch * size[1];

  if (setup_.disableCopyBufferToImage_) {
    result = HostBlitManager::copyBufferToImage(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                                entire, rowPitch, slicePitch, copyMetadata);
    synchronize();
    return result;
  }
  // Check if buffer is in system memory with direct access
  else if (srcMemory.isHostMemDirectAccess() &&
           (((rowPitch == 0) && (slicePitch == 0)) ||
            ((rowPitch == imgRowPitch) && ((slicePitch == 0) || (slicePitch == imgSlicePitch))))) {
    // First attempt to do this all with DMA,
    // but there are restriciton with older hardware
    if (dev().settings().imageDMA_) {
      result = DmaBlitManager::copyBufferToImage(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                                 entire, rowPitch, slicePitch, copyMetadata);
      if (result) {
        synchronize();
        return result;
      }
    }
  }

  if (!result) {
    result = copyBufferToImageKernel(srcMemory, dstMemory, srcOrigin, dstOrigin, size, entire,
                                     rowPitch, slicePitch, copyMetadata);
  }

  synchronize();

  return result;
}

// ================================================================================================
void CalcRowSlicePitches(uint64_t* pitch, const int32_t* copySize, size_t rowPitch,
                         size_t slicePitch, const Memory& mem) {
  amd::Image* image = static_cast<amd::Image*>(mem.owner());
  uint32_t memFmtSize = image->getImageFormat().getElementSize();
  bool img1Darray = (mem.owner()->getType() == CL_MEM_OBJECT_IMAGE1D_ARRAY) ? true : false;

  if (rowPitch == 0) {
    pitch[0] = copySize[0];
  } else {
    pitch[0] = rowPitch / memFmtSize;
  }
  if (slicePitch == 0) {
    pitch[1] = pitch[0] * (img1Darray ? 1 : copySize[1]);
  } else {
    pitch[1] = slicePitch / memFmtSize;
  }
  assert((pitch[0] <= pitch[1]) && "rowPitch must be <= slicePitch");

  if (img1Darray) {
    // For 1D array rowRitch = slicePitch
    pitch[0] = pitch[1];
  }
}

// ================================================================================================
bool KernelBlitManager::copyBufferToImageKernel(
    device::Memory& srcMemory, device::Memory& dstMemory, const amd::Coord3D& srcOrigin,
    const amd::Coord3D& dstOrigin, const amd::Coord3D& size, bool entire, size_t rowPitch,
    size_t slicePitch, amd::CopyMetadata copyMetadata) const {
  guarantee((dev().info().imageSupport_ != false), "Image not supported on this device");

  bool rejected = false;
  Memory* dstView = &gpuMem(dstMemory);
  bool result = false;
  amd::Image* dstImage = static_cast<amd::Image*>(dstMemory.owner());
  amd::Image::Format newFormat(dstImage->getImageFormat());
  bool swapLayer =
      (dstImage->getType() == CL_MEM_OBJECT_IMAGE1D_ARRAY) && (dev().isa().versionMajor() >= 10);

  // Find unsupported formats
  for (uint i = 0; i < RejectedFormatDataTotal; ++i) {
    if (RejectedData[i].clOldType_ == newFormat.image_channel_data_type) {
      newFormat.image_channel_data_type = RejectedData[i].clNewType_;
      rejected = true;
      break;
    }
  }

  // Find unsupported channel's order
  for (uint i = 0; i < RejectedFormatChannelTotal; ++i) {
    if (RejectedOrder[i].clOldType_ == newFormat.image_channel_order) {
      newFormat.image_channel_order = RejectedOrder[i].clNewType_;
      rejected = true;
      break;
    }
  }

  // If the image format was rejected, then attempt to create a view
  if (rejected &&
      // todo ROC runtime has a problem with a view for this format
      (dstImage->getImageFormat().image_channel_data_type != CL_UNORM_INT_101010)) {
    dstView = createView(gpuMem(dstMemory), newFormat, CL_MEM_WRITE_ONLY);
    if (dstView != nullptr) {
      rejected = false;
    }
  }

  // Fall into the host path if the image format was rejected
  if (rejected) {
    return DmaBlitManager::copyBufferToImage(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                             entire, rowPitch, slicePitch, copyMetadata);
  }

  // Use a common blit type with three dimensions by default
  uint blitType = BlitCopyBufferToImage;
  size_t dim = 0;
  size_t globalWorkOffset[3] = {0, 0, 0};
  size_t globalWorkSize[3];
  size_t localWorkSize[3];

  // Program the kernels workload depending on the blit dimensions
  dim = 3;
  if (dstImage->getDims() == 1) {
    globalWorkSize[0] = amd::alignUp(size[0], 256);
    globalWorkSize[1] = amd::alignUp(size[1], 1);
    globalWorkSize[2] = amd::alignUp(size[2], 1);
    localWorkSize[0] = 256;
    localWorkSize[1] = localWorkSize[2] = 1;
  } else if (dstImage->getDims() == 2) {
    globalWorkSize[0] = amd::alignUp(size[0], 16);
    globalWorkSize[1] = amd::alignUp(size[1], 16);
    globalWorkSize[2] = amd::alignUp(size[2], 1);
    localWorkSize[0] = localWorkSize[1] = 16;
    localWorkSize[2] = 1;
    // Swap the Y and Z components, apparently gfx10 HW expects
    // layer in Z
    if (swapLayer) {
      globalWorkSize[2] = globalWorkSize[1];
      globalWorkSize[1] = 1;
      localWorkSize[2] = localWorkSize[1];
      localWorkSize[1] = 1;
    }
  } else {
    globalWorkSize[0] = amd::alignUp(size[0], 8);
    globalWorkSize[1] = amd::alignUp(size[1], 8);
    globalWorkSize[2] = amd::alignUp(size[2], 4);
    localWorkSize[0] = localWorkSize[1] = 8;
    localWorkSize[2] = 4;
  }

  // Program kernels arguments for the blit operation
  cl_mem mem = as_cl<amd::Memory>(srcMemory.owner());
  setArgument(kernels_[blitType], 0, sizeof(cl_mem), &mem);
  mem = as_cl<amd::Memory>(dstView->owner());
  setArgument(kernels_[blitType], 1, sizeof(cl_mem), &mem);
  uint32_t memFmtSize = dstImage->getImageFormat().getElementSize();
  uint32_t components = dstImage->getImageFormat().getNumChannels();

  // 1 element granularity for writes by default
  int32_t granularity = 1;
  if (memFmtSize == 2) {
    granularity = 2;
  } else if (memFmtSize >= 4) {
    granularity = 4;
  }
  CondLog(((srcOrigin[0] % granularity) != 0), "Unaligned offset in blit!");
  uint64_t srcOrg[4] = {srcOrigin[0] / granularity, srcOrigin[1], srcOrigin[2], 0};
  setArgument(kernels_[blitType], 2, sizeof(srcOrg), srcOrg);

  int32_t dstOrg[4] = {(int32_t)dstOrigin[0], (int32_t)dstOrigin[1], (int32_t)dstOrigin[2], 0};
  int32_t copySize[4] = {(int32_t)size[0], (int32_t)size[1], (int32_t)size[2], 0};
  if (swapLayer) {
    dstOrg[2] = dstOrg[1];
    dstOrg[1] = 0;
    copySize[2] = copySize[1];
    copySize[1] = 1;
  }

  setArgument(kernels_[blitType], 3, sizeof(dstOrg), dstOrg);
  setArgument(kernels_[blitType], 4, sizeof(copySize), copySize);

  // Program memory format
  uint multiplier = memFmtSize / sizeof(uint32_t);
  multiplier = (multiplier == 0) ? 1 : multiplier;
  uint32_t format[4] = {components, memFmtSize / components, multiplier, 0};
  setArgument(kernels_[blitType], 5, sizeof(format), format);

  // Program row and slice pitches
  uint64_t pitch[4] = {0};
  CalcRowSlicePitches(pitch, copySize, rowPitch, slicePitch, gpuMem(dstMemory));
  setArgument(kernels_[blitType], 6, sizeof(pitch), pitch);

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(dim, globalWorkOffset, globalWorkSize, localWorkSize);

  // Execute the blit
  address parameters = captureArguments(kernels_[blitType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[blitType], parameters, nullptr);
  releaseArguments(parameters);

  return result;
}

// ================================================================================================
bool KernelBlitManager::copyImageToBuffer(device::Memory& srcMemory, device::Memory& dstMemory,
                                          const amd::Coord3D& srcOrigin,
                                          const amd::Coord3D& dstOrigin, const amd::Coord3D& size,
                                          bool entire, size_t rowPitch, size_t slicePitch,
                                          amd::CopyMetadata copyMetadata) const {
  guarantee((dev().info().imageSupport_ != false), "Image not supported on this device");

  std::scoped_lock k(lockXferOps_);
  bool result = false;
  amd::Image* srcImage = static_cast<amd::Image*>(srcMemory.owner());
  size_t imgRowPitch = size[0] * srcImage->getImageFormat().getElementSize();
  size_t imgSlicePitch = imgRowPitch * size[1];

  if (setup_.disableCopyImageToBuffer_) {
    result = DmaBlitManager::copyImageToBuffer(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                               entire, rowPitch, slicePitch, copyMetadata);
    synchronize();
    return result;
  }
  // Check if buffer is in system memory with direct access
  else if (dstMemory.isHostMemDirectAccess() &&
           (((rowPitch == 0) && (slicePitch == 0)) ||
            ((rowPitch == imgRowPitch) && ((slicePitch == 0) || (slicePitch == imgSlicePitch))))) {
    // First attempt to do this all with DMA,
    // but there are restriciton with older hardware
    // If the dest buffer is external physical(SDI), copy two step as
    // single step SDMA is causing corruption and the cause is under investigation
    if (dev().settings().imageDMA_) {
      result = DmaBlitManager::copyImageToBuffer(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                                 entire, rowPitch, slicePitch, copyMetadata);
      if (result) {
        synchronize();
        return result;
      }
    }
  }

  if (!result) {
    result = copyImageToBufferKernel(srcMemory, dstMemory, srcOrigin, dstOrigin, size, entire,
                                     rowPitch, slicePitch, copyMetadata);
  }

  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::copyImageToBufferKernel(
    device::Memory& srcMemory, device::Memory& dstMemory, const amd::Coord3D& srcOrigin,
    const amd::Coord3D& dstOrigin, const amd::Coord3D& size, bool entire, size_t rowPitch,
    size_t slicePitch, amd::CopyMetadata copyMetadata) const {
  guarantee((dev().info().imageSupport_ != false), "Image not supported on this device");

  bool rejected = false;
  Memory* srcView = &gpuMem(srcMemory);
  bool result = false;
  amd::Image* srcImage = static_cast<amd::Image*>(srcMemory.owner());
  amd::Image::Format newFormat(srcImage->getImageFormat());
  bool swapLayer =
      (srcImage->getType() == CL_MEM_OBJECT_IMAGE1D_ARRAY) && (dev().isa().versionMajor() >= 10);

  // Find unsupported formats
  for (uint i = 0; i < RejectedFormatDataTotal; ++i) {
    if (RejectedData[i].clOldType_ == newFormat.image_channel_data_type) {
      newFormat.image_channel_data_type = RejectedData[i].clNewType_;
      rejected = true;
      break;
    }
  }

  // Find unsupported channel's order
  for (uint i = 0; i < RejectedFormatChannelTotal; ++i) {
    if (RejectedOrder[i].clOldType_ == newFormat.image_channel_order) {
      newFormat.image_channel_order = RejectedOrder[i].clNewType_;
      rejected = true;
      break;
    }
  }

  // If the image format was rejected, then attempt to create a view
  if (rejected &&
      // todo ROC runtime has a problem with a view for this format
      (srcImage->getImageFormat().image_channel_data_type != CL_UNORM_INT_101010)) {
    srcView = createView(gpuMem(srcMemory), newFormat, CL_MEM_READ_ONLY);
    if (srcView != nullptr) {
      rejected = false;
    }
  }

  // Fall into the host path if the image format was rejected
  if (rejected) {
    return DmaBlitManager::copyImageToBuffer(srcMemory, dstMemory, srcOrigin, dstOrigin, size,
                                             entire, rowPitch, slicePitch, copyMetadata);
  }

  uint blitType = BlitCopyImageToBuffer;
  size_t dim = 0;
  size_t globalWorkOffset[3] = {0, 0, 0};
  size_t globalWorkSize[3];
  size_t localWorkSize[3];

  // Program the kernels workload depending on the blit dimensions
  dim = 3;
  // Find the current blit type
  if (srcImage->getDims() == 1) {
    globalWorkSize[0] = amd::alignUp(size[0], 256);
    globalWorkSize[1] = amd::alignUp(size[1], 1);
    globalWorkSize[2] = amd::alignUp(size[2], 1);
    localWorkSize[0] = 256;
    localWorkSize[1] = localWorkSize[2] = 1;
  } else if (srcImage->getDims() == 2) {
    globalWorkSize[0] = amd::alignUp(size[0], 16);
    globalWorkSize[1] = amd::alignUp(size[1], 16);
    globalWorkSize[2] = amd::alignUp(size[2], 1);
    localWorkSize[0] = localWorkSize[1] = 16;
    localWorkSize[2] = 1;
    // Swap the Y and Z components, apparently gfx10 HW expects
    // layer in Z
    if (swapLayer) {
      globalWorkSize[2] = globalWorkSize[1];
      globalWorkSize[1] = 1;
      localWorkSize[2] = localWorkSize[1];
      localWorkSize[1] = 1;
    }
  } else {
    globalWorkSize[0] = amd::alignUp(size[0], 8);
    globalWorkSize[1] = amd::alignUp(size[1], 8);
    globalWorkSize[2] = amd::alignUp(size[2], 4);
    localWorkSize[0] = localWorkSize[1] = 8;
    localWorkSize[2] = 4;
  }

  // Program kernels arguments for the blit operation
  cl_mem mem = as_cl<amd::Memory>(srcView->owner());
  setArgument(kernels_[blitType], 0, sizeof(cl_mem), &mem);
  mem = as_cl<amd::Memory>(dstMemory.owner());
  setArgument(kernels_[blitType], 1, sizeof(cl_mem), &mem);

  // Update extra paramters for USHORT and UBYTE pointers.
  // Only then compiler can optimize the kernel to use
  // UAV Raw for other writes
  setArgument(kernels_[blitType], 2, sizeof(cl_mem), &mem);
  setArgument(kernels_[blitType], 3, sizeof(cl_mem), &mem);

  int32_t srcOrg[4] = {(int32_t)srcOrigin[0], (int32_t)srcOrigin[1], (int32_t)srcOrigin[2], 0};
  int32_t copySize[4] = {(int32_t)size[0], (int32_t)size[1], (int32_t)size[2], 0};
  if (swapLayer) {
    srcOrg[2] = srcOrg[1];
    srcOrg[1] = 0;
    copySize[2] = copySize[1];
    copySize[1] = 1;
  }

  setArgument(kernels_[blitType], 4, sizeof(srcOrg), srcOrg);
  uint32_t memFmtSize = srcImage->getImageFormat().getElementSize();
  uint32_t components = srcImage->getImageFormat().getNumChannels();

  // 1 element granularity for writes by default
  int32_t granularity = 1;
  if (memFmtSize == 2) {
    granularity = 2;
  } else if (memFmtSize >= 4) {
    granularity = 4;
  }
  CondLog(((dstOrigin[0] % granularity) != 0), "Unaligned offset in blit!");
  uint64_t dstOrg[4] = {dstOrigin[0] / granularity, dstOrigin[1], dstOrigin[2], 0};
  setArgument(kernels_[blitType], 5, sizeof(dstOrg), dstOrg);
  setArgument(kernels_[blitType], 6, sizeof(copySize), copySize);

  // Program memory format
  uint multiplier = memFmtSize / sizeof(uint32_t);
  multiplier = (multiplier == 0) ? 1 : multiplier;
  uint32_t format[4] = {components, memFmtSize / components, multiplier, 0};
  setArgument(kernels_[blitType], 7, sizeof(format), format);

  // Program row and slice pitches
  uint64_t pitch[4] = {0};
  CalcRowSlicePitches(pitch, copySize, rowPitch, slicePitch, gpuMem(srcMemory));
  setArgument(kernels_[blitType], 8, sizeof(pitch), pitch);

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(dim, globalWorkOffset, globalWorkSize, localWorkSize);

  // Execute the blit
  address parameters = captureArguments(kernels_[blitType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[blitType], parameters, nullptr);
  releaseArguments(parameters);

  return result;
}

// ================================================================================================
bool KernelBlitManager::copyImage(device::Memory& srcMemory, device::Memory& dstMemory,
                                  const amd::Coord3D& srcOrigin, const amd::Coord3D& dstOrigin,
                                  const amd::Coord3D& size, bool entire,
                                  amd::CopyMetadata copyMetadata) const {
  guarantee((dev().info().imageSupport_ != false), "Image not supported on this device");

  std::scoped_lock k(lockXferOps_);
  bool result = false;
  Memory* srcView = &gpuMem(srcMemory);
  Memory* dstView = &gpuMem(dstMemory);
  amd::Image* srcImage = static_cast<amd::Image*>(srcMemory.owner());
  amd::Image* dstImage = static_cast<amd::Image*>(dstMemory.owner());
  amd::Image::Format srcFormat(srcImage->getImageFormat());
  amd::Image::Format dstFormat(dstImage->getImageFormat());
  bool srcRejected = false, dstRejected = false;
  // Find unsupported source formats
  for (uint i = 0; i < RejectedFormatDataTotal; ++i) {
    if (RejectedData[i].clOldType_ == srcFormat.image_channel_data_type) {
      srcFormat.image_channel_data_type = RejectedData[i].clNewType_;
      srcRejected = true;
      break;
    }
  }

  // Search for the rejected source channel's order only if the format was rejected
  // Note: Image blit is independent from the channel order
  if (srcRejected) {
    for (uint i = 0; i < RejectedFormatChannelTotal; ++i) {
      if (RejectedOrder[i].clOldType_ == srcFormat.image_channel_order) {
        srcFormat.image_channel_order = RejectedOrder[i].clNewType_;
        srcRejected = true;
        break;
      }
    }
  }

  // Find unsupported destination formats
  for (uint i = 0; i < RejectedFormatDataTotal; ++i) {
    if (RejectedData[i].clOldType_ == dstFormat.image_channel_data_type) {
      dstFormat.image_channel_data_type = RejectedData[i].clNewType_;
      dstRejected = true;
      break;
    }
  }

  // Search for the rejected destionation channel's order only if the format was rejected
  // Note: Image blit is independent from the channel order
  if (dstRejected) {
    for (uint i = 0; i < RejectedFormatChannelTotal; ++i) {
      if (RejectedOrder[i].clOldType_ == dstFormat.image_channel_order) {
        dstFormat.image_channel_order = RejectedOrder[i].clNewType_;
        break;
      }
    }
  }

  if (srcFormat.image_channel_order != dstFormat.image_channel_order ||
      srcFormat.image_channel_data_type != dstFormat.image_channel_data_type) {
    // Give hint if any related test fails
    LogPrintfInfo("srcFormat(order=0x%xh, type=0x%xh) != dstFormat(order=0x%xh, type=0x%xh)",
                  srcFormat.image_channel_order, srcFormat.image_channel_data_type,
                  dstFormat.image_channel_order, dstFormat.image_channel_data_type);
  }
  // Attempt to create a view if the format was rejected
  if (srcRejected) {
    srcView = createView(gpuMem(srcMemory), srcFormat, CL_MEM_READ_ONLY);
    if (srcView != nullptr) {
      srcRejected = false;
    }
  }

  if (dstRejected) {
    dstView = createView(gpuMem(dstMemory), dstFormat, CL_MEM_WRITE_ONLY);
    if (dstView != nullptr) {
      dstRejected = false;
    }
  }

  // Fall into the host path for the copy if the image format was rejected
  if (srcRejected || dstRejected) {
    result = DmaBlitManager::copyImage(srcMemory, dstMemory, srcOrigin, dstOrigin, size, entire,
                                       copyMetadata);
    synchronize();
  }

  uint blitType = BlitCopyImage;
  size_t dim = 0;
  size_t globalWorkOffset[3] = {0, 0, 0};
  size_t globalWorkSize[3];
  size_t localWorkSize[3];

  // Program the kernels workload depending on the blit dimensions
  dim = 3;
  // Find the current blit type
  if ((srcImage->getDims() == 1) || (dstImage->getDims() == 1)) {
    globalWorkSize[0] = amd::alignUp(size[0], 256);
    globalWorkSize[1] = amd::alignUp(size[1], 1);
    globalWorkSize[2] = amd::alignUp(size[2], 1);
    localWorkSize[0] = 256;
    localWorkSize[1] = localWorkSize[2] = 1;
  } else if ((srcImage->getDims() == 2) || (dstImage->getDims() == 2)) {
    globalWorkSize[0] = amd::alignUp(size[0], 16);
    globalWorkSize[1] = amd::alignUp(size[1], 16);
    globalWorkSize[2] = amd::alignUp(size[2], 1);
    localWorkSize[0] = localWorkSize[1] = 16;
    localWorkSize[2] = 1;
  } else {
    globalWorkSize[0] = amd::alignUp(size[0], 8);
    globalWorkSize[1] = amd::alignUp(size[1], 8);
    globalWorkSize[2] = amd::alignUp(size[2], 4);
    localWorkSize[0] = localWorkSize[1] = 8;
    localWorkSize[2] = 4;
  }

  // The current OpenCL spec allows "copy images from a 1D image
  // array object to a 1D image array object" only.
  if ((gpuMem(srcMemory).owner()->getType() == CL_MEM_OBJECT_IMAGE1D_ARRAY) ||
      (gpuMem(dstMemory).owner()->getType() == CL_MEM_OBJECT_IMAGE1D_ARRAY)) {
    blitType = BlitCopyImage1DA;
  }

  // Program kernels arguments for the blit operation
  cl_mem mem = as_cl<amd::Memory>(srcView->owner());
  setArgument(kernels_[blitType], 0, sizeof(cl_mem), &mem);
  mem = as_cl<amd::Memory>(dstView->owner());
  setArgument(kernels_[blitType], 1, sizeof(cl_mem), &mem);

  // Program source origin
  int32_t srcOrg[4] = {(int32_t)srcOrigin[0], (int32_t)srcOrigin[1], (int32_t)srcOrigin[2], 0};
  if ((srcImage->getType() == CL_MEM_OBJECT_IMAGE1D_ARRAY) && (dev().isa().versionMajor() >= 10)) {
    srcOrg[3] = 1;
  }
  setArgument(kernels_[blitType], 2, sizeof(srcOrg), srcOrg);

  // Program destinaiton origin
  int32_t dstOrg[4] = {(int32_t)dstOrigin[0], (int32_t)dstOrigin[1], (int32_t)dstOrigin[2], 0};
  if ((dstImage->getType() == CL_MEM_OBJECT_IMAGE1D_ARRAY) && (dev().isa().versionMajor() >= 10)) {
    dstOrg[3] = 1;
  }
  setArgument(kernels_[blitType], 3, sizeof(dstOrg), dstOrg);

  int32_t copySize[4] = {(int32_t)size[0], (int32_t)size[1], (int32_t)size[2], 0};
  setArgument(kernels_[blitType], 4, sizeof(copySize), copySize);

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(dim, globalWorkOffset, globalWorkSize, localWorkSize);

  // Execute the blit
  address parameters = captureArguments(kernels_[blitType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[blitType], parameters, nullptr);
  releaseArguments(parameters);

  synchronize();

  return result;
}

// ================================================================================================
void FindPinSize(size_t& pinSize, const amd::Coord3D& size, size_t& rowPitch, size_t& slicePitch,
                 const Memory& mem) {
  amd::Image* image = static_cast<amd::Image*>(mem.owner());
  pinSize = size[0] * image->getImageFormat().getElementSize();
  if ((rowPitch == 0) || (rowPitch == pinSize)) {
    rowPitch = 0;
  } else {
    pinSize = rowPitch;
  }

  // Calculate the pin size, which should be equal to the copy size
  for (uint i = 1; i < image->getDims(); ++i) {
    pinSize *= size[i];
    if (i == 1) {
      if ((slicePitch == 0) || (slicePitch == pinSize)) {
        slicePitch = 0;
      } else {
        if (mem.owner()->getType() != CL_MEM_OBJECT_IMAGE1D_ARRAY) {
          pinSize = slicePitch;
        } else {
          pinSize = slicePitch * size[i];
        }
      }
    }
  }
}

// ================================================================================================
bool KernelBlitManager::readImage(device::Memory& srcMemory, void* dstHost,
                                  const amd::Coord3D& origin, const amd::Coord3D& size,
                                  size_t rowPitch, size_t slicePitch, bool entire,
                                  amd::CopyMetadata copyMetadata) const {
  guarantee((dev().info().imageSupport_ != false), "Image not supported on this device");

  std::scoped_lock k(lockXferOps_);
  bool result = false;

  // Use host copy if memory has direct access
  if (setup_.disableReadImage_ ||
      (srcMemory.isHostMemDirectAccess() && !srcMemory.isCpuUncached())) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    result = HostBlitManager::readImage(srcMemory, dstHost, origin, size, rowPitch, slicePitch,
                                        entire, copyMetadata);
    synchronize();
    return result;
  } else {
    size_t pinSize;
    FindPinSize(pinSize, size, rowPitch, slicePitch, gpuMem(srcMemory));

    size_t partial;
    amd::Memory* amdMemory = pinHostMemory(dstHost, pinSize, partial);

    if (amdMemory == nullptr) {
      // Force SW copy
      result = DmaBlitManager::readImage(srcMemory, dstHost, origin, size, rowPitch, slicePitch,
                                         entire, copyMetadata);
      synchronize();
      return result;
    }

    // Readjust destination offset
    const amd::Coord3D dstOrigin(partial);

    // Get device memory for this virtual device
    Memory* dstMemory = dev().getRocMemory(amdMemory);

    // Copy image to buffer
    result = copyImageToBuffer(srcMemory, *dstMemory, origin, dstOrigin, size, entire, rowPitch,
                               slicePitch, copyMetadata);

    // Add pinned memory for a later release
    gpu().addPinnedMem(amdMemory);
  }

  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::writeImage(const void* srcHost, device::Memory& dstMemory,
                                   const amd::Coord3D& origin, const amd::Coord3D& size,
                                   size_t rowPitch, size_t slicePitch, bool entire,
                                   amd::CopyMetadata copyMetadata) const {
  guarantee((dev().info().imageSupport_ != false), "Image not supported on this device");

  std::scoped_lock k(lockXferOps_);
  bool result = false;

  // Use host copy if memory has direct access
  if (setup_.disableWriteImage_ || dstMemory.isHostMemDirectAccess()) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    result = HostBlitManager::writeImage(srcHost, dstMemory, origin, size, rowPitch, slicePitch,
                                         entire, copyMetadata);
    synchronize();
    return result;
  } else {
    size_t pinSize;
    FindPinSize(pinSize, size, rowPitch, slicePitch, gpuMem(dstMemory));

    size_t partial;
    amd::Memory* amdMemory = pinHostMemory(srcHost, pinSize, partial);

    if (amdMemory == nullptr) {
      // Force SW copy
      result = DmaBlitManager::writeImage(srcHost, dstMemory, origin, size, rowPitch, slicePitch,
                                          entire, copyMetadata);
      synchronize();
      return result;
    }

    // Readjust destination offset
    const amd::Coord3D srcOrigin(partial);

    // Get device memory for this virtual device
    Memory* srcMemory = dev().getRocMemory(amdMemory);

    // Copy image to buffer
    result = copyBufferToImage(*srcMemory, dstMemory, srcOrigin, origin, size, entire, rowPitch,
                               slicePitch, copyMetadata);

    // Add pinned memory for a later release
    gpu().addPinnedMem(amdMemory);
  }

  synchronize();

  return result;
}

// ================================================================================================
// The rect kernels that give each work-item one 16-byte chunk of a row index the chunks of a
// slice in one grid dimension. Returns the chunks per row, or 0 if a slice's chunks don't fit.
static constexpr size_t kRectChunkGroupSize = 256;
static size_t RectChunksPerRow(const amd::Coord3D& size) {
  constexpr size_t kChunkSize = 16;
  constexpr size_t kMaxChunksPerSlice =
      std::numeric_limits<uint32_t>::max() - kRectChunkGroupSize;
  // A row that doesn't start on a chunk boundary spans one more chunk
  const size_t chunks_per_row = (size[0] + 2 * kChunkSize - 2) / kChunkSize;
  return (chunks_per_row <= kMaxChunksPerSlice / size[1]) ? chunks_per_row : 0;
}

// The first grid dimension runs over the chunks of every row of a slice, the second over slices
static void RectChunkWorkload(const amd::Coord3D& size, size_t chunks_per_row,
                              size_t globalWorkSize[3], size_t localWorkSize[3]) {
  globalWorkSize[0] = amd::alignUp(chunks_per_row * size[1], kRectChunkGroupSize);
  globalWorkSize[1] = size[2];
  globalWorkSize[2] = 1;
  localWorkSize[0] = kRectChunkGroupSize;
  localWorkSize[1] = 1;
  localWorkSize[2] = 1;
}

// ================================================================================================
bool KernelBlitManager::copyBufferRect(device::Memory& srcMemory, device::Memory& dstMemory,
                                       const amd::BufferRect& srcRectIn,
                                       const amd::BufferRect& dstRectIn, const amd::Coord3D& sizeIn,
                                       bool entire, amd::CopyMetadata copyMetadata) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;

  // hsa_amd_memory_async_copy_rect requires dword-aligned row/slice pitches.
  // When they are not aligned, DmaBlitManager::copyBufferRect falls back to one
  // hsa_amd_memory_async_copy per row. For tall, narrow host<->device rects
  // (e.g. hipMemcpy2D with width=1 and a very large height) this issues one
  // single-byte SDMA submission per row - up to millions of descriptors - which
  // is orders of magnitude slower than the shader rect kernel below
  // (BlitCopyBufferRect handles 1-byte alignment in a single dispatch). Skip the
  // SDMA rect path in that pathological case and let the shader kernel handle it.
  constexpr size_t kSdmaRectRowSerializeLimit = 256;
  const bool dwordAlignedRect =
      ((srcRectIn.rowPitch_ % 4) == 0) && ((srcRectIn.slicePitch_ % 4) == 0) &&
      ((dstRectIn.rowPitch_ % 4) == 0) && ((dstRectIn.slicePitch_ % 4) == 0);
  const bool hostDeviceRect =
      srcMemory.isHostMemDirectAccess() != dstMemory.isHostMemDirectAccess();
  const bool sdmaRectWouldSerialize =
      !dwordAlignedRect && hostDeviceRect && ((sizeIn[1] * sizeIn[2]) > kSdmaRectRowSerializeLimit);

  // Fall into the ROC path for rejected transfers
  if (dev().info().pcie_atomics_ && !sdmaRectWouldSerialize &&
      (setup_.disableCopyBufferRect_ || srcMemory.isHostMemDirectAccess() ||
       dstMemory.isHostMemDirectAccess())) {
    result = DmaBlitManager::copyBufferRect(srcMemory, dstMemory, srcRectIn, dstRectIn, sizeIn,
                                            entire, copyMetadata);

    if (result) {
      synchronize();
      return result;
    }
  }

  size_t dim = 3;
  size_t globalWorkOffset[3] = {0, 0, 0};
  size_t globalWorkSize[3];
  size_t localWorkSize[3];

  // Each work-item copies the widest element, 16, 4 or 1 bytes, that every row and slice start
  // is aligned to. A large rect that isn't 16-byte aligned, and any rect at least as large as
  // the MALL, instead gives each work-item a 16-byte chunk of a row with unaligned source loads.
  const auto rect_aligned = [&](size_t alignment) {
    return ((srcRectIn.rowPitch_ % alignment) == 0) &&
           ((srcRectIn.slicePitch_ % alignment) == 0) && ((srcRectIn.start_ % alignment) == 0) &&
           ((dstRectIn.rowPitch_ % alignment) == 0) &&
           ((dstRectIn.slicePitch_ % alignment) == 0) && ((dstRectIn.start_ % alignment) == 0) &&
           ((sizeIn[0] % alignment) == 0);
  };
  constexpr size_t kChunkSize = 16;
  size_t element_size = rect_aligned(kChunkSize) ? kChunkSize : (rect_aligned(4) ? 4 : 1);
  const size_t bytes = sizeIn[0] * sizeIn[1] * sizeIn[2];
  // A copy within this device's memory at least as large as the MALL keeps neither its source
  // nor its destination resident, and runs faster with nontemporal accesses. Only the chunk
  // kernels have them, so such a copy takes the chunks whatever its alignment.
  const size_t mallSize = dev().info().l3CacheSize_;
  const uint64_t localAgent = dev().getBackendDevice().handle;
  const bool streamed = (mallSize != 0) && (bytes >= mallSize) &&
                        !srcMemory.isHostMemDirectAccess() && !dstMemory.isHostMemDirectAccess() &&
                        (gpuMem(srcMemory).getOwningAgent().handle == localAgent) &&
                        (gpuMem(dstMemory).getOwningAgent().handle == localAgent);
  // Unaligned 16-byte accesses take longer than narrower aligned ones, so a rect too small to
  // keep the element kernels issue-bound on every compute unit finishes sooner in them
  constexpr size_t kChunkedBytesPerComputeUnit = 1 * Ki;
  const bool chunk_sized =
      (sizeIn[0] >= kChunkSize) &&
      (streamed || ((element_size != kChunkSize) &&
                    (bytes >= dev().info().maxComputeUnits_ * kChunkedBytesPerComputeUnit)));
  const size_t chunks_per_row = chunk_sized ? RectChunksPerRow(sizeIn) : 0;
  const bool chunked = chunks_per_row != 0;
  if (chunked) {
    element_size = 1;
  }
  const uint blitType = chunked               ? (streamed ? BlitCopyBufferRectStream
                                                          : BlitCopyBufferRectUnaligned)
                        : (element_size == 1) ? BlitCopyBufferRect
                                              : BlitCopyBufferRectAligned;

  const amd::Coord3D size(sizeIn[0] / element_size, sizeIn[1], sizeIn[2]);
  if (!chunked) {
    // Program the kernel's workload depending on the transfer dimensions
    if ((size[1] == 1) && (size[2] == 1)) {
      globalWorkSize[0] = amd::alignUp(size[0], 256);
      globalWorkSize[1] = 1;
      globalWorkSize[2] = 1;
      localWorkSize[0] = 256;
      localWorkSize[1] = 1;
      localWorkSize[2] = 1;
    } else if (size[2] == 1) {
      globalWorkSize[0] = amd::alignUp(size[0], 16);
      globalWorkSize[1] = amd::alignUp(size[1], 16);
      globalWorkSize[2] = 1;
      localWorkSize[0] = localWorkSize[1] = 16;
      localWorkSize[2] = 1;
    } else {
      globalWorkSize[0] = amd::alignUp(size[0], 8);
      globalWorkSize[1] = amd::alignUp(size[1], 8);
      globalWorkSize[2] = amd::alignUp(size[2], 4);
      localWorkSize[0] = localWorkSize[1] = 8;
      localWorkSize[2] = 4;
    }
  } else {
    RectChunkWorkload(size, chunks_per_row, globalWorkSize, localWorkSize);
  }

  // Program kernels arguments for the blit operation
  cl_mem mem = as_cl<amd::Memory>(srcMemory.owner());
  setArgument(kernels_[blitType], 0, sizeof(cl_mem), &mem);
  mem = as_cl<amd::Memory>(dstMemory.owner());
  setArgument(kernels_[blitType], 1, sizeof(cl_mem), &mem);
  uint64_t src[4] = {srcRectIn.rowPitch_ / element_size, srcRectIn.slicePitch_ / element_size,
                     srcRectIn.start_ / element_size, 0};
  setArgument(kernels_[blitType], 2, sizeof(src), src);
  uint64_t dst[4] = {dstRectIn.rowPitch_ / element_size, dstRectIn.slicePitch_ / element_size,
                     dstRectIn.start_ / element_size, 0};
  setArgument(kernels_[blitType], 3, sizeof(dst), dst);
  uint64_t copySize[4] = {size[0], size[1], size[2], chunked ? chunks_per_row : element_size};
  setArgument(kernels_[blitType], 4, sizeof(copySize), copySize);

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(dim, globalWorkOffset, globalWorkSize, localWorkSize);

  // Execute the blit
  address parameters = captureArguments(kernels_[blitType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[blitType], parameters, nullptr);
  releaseArguments(parameters);

  if (amd::IS_HIP) {
    // Update the command type for ROC profiler
    if (srcMemory.isHostMemDirectAccess()) {
      gpu().SetCopyCommandType(CL_COMMAND_WRITE_BUFFER_RECT);
    }
    if (dstMemory.isHostMemDirectAccess()) {
      gpu().SetCopyCommandType(CL_COMMAND_READ_BUFFER_RECT);
    }
  }

  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::CopyBufferRectBatch(
    const std::vector<amd::BatchCopyRectOp>& copy_ops) const {
  if (!dev().info().pcie_atomics_) {
    return HostBlitManager::CopyBufferRectBatch(copy_ops);
  }

  std::vector<amd::BatchCopyRectOp> dma_copy_ops;
  std::vector<amd::BatchCopyRectOp> sequential_copy_ops;
  dma_copy_ops.reserve(copy_ops.size());
  sequential_copy_ops.reserve(copy_ops.size());

  for (const amd::BatchCopyRectOp& op : copy_ops) {
    const Memory& src_memory =
        gpuMem(*op.src_memory->getDeviceMemory(*op.src_memory->getContext().devices()[0]));
    const Memory& dst_memory =
        gpuMem(*op.dst_memory->getDeviceMemory(*op.dst_memory->getContext().devices()[0]));
    const address src = src_memory.getDeviceMemory() + op.src_rect.offset(0, 0, 0);
    const address dst = dst_memory.getDeviceMemory() + op.dst_rect.offset(0, 0, 0);
    const bool dword_aligned =
        (reinterpret_cast<uintptr_t>(src) % 4) == 0 &&
        (reinterpret_cast<uintptr_t>(dst) % 4) == 0 && (op.src_rect.rowPitch_ % 4) == 0 &&
        (op.src_rect.slicePitch_ % 4) == 0 && (op.dst_rect.rowPitch_ % 4) == 0 &&
        (op.dst_rect.slicePitch_ % 4) == 0;
    if (dword_aligned) {
      dma_copy_ops.push_back(op);
    } else {
      sequential_copy_ops.push_back(op);
    }
  }

  if (!dma_copy_ops.empty() && !DmaBlitManager::CopyBufferRectBatch(dma_copy_ops)) {
    sequential_copy_ops.insert(sequential_copy_ops.begin(), dma_copy_ops.begin(),
                               dma_copy_ops.end());
  }

  return HostBlitManager::CopyBufferRectBatch(sequential_copy_ops);
}

// ================================================================================================
bool KernelBlitManager::readBuffer(device::Memory& srcMemory, void* dstHost,
                                   const amd::Coord3D& origin, const amd::Coord3D& size,
                                   bool entire, amd::CopyMetadata copyMetadata) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;

  // Use host copy if memory has direct access
  if (dev().settings().blocking_blit_ &&
      (setup_.disableReadBuffer_ ||
       (srcMemory.isHostMemDirectAccess() && !srcMemory.isCpuUncached()))) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    result = HostBlitManager::readBuffer(srcMemory, dstHost, origin, size, entire, copyMetadata);
    synchronize();
    return result;
  } else {
    size_t totalSize = size[0];
    // Do a staging copy
    bool useShaderCopyPath =
        setup_.disableHwlCopyBuffer_ || (totalSize <= dev().settings().sdmaCopyThreshold_) ||
        (copyMetadata.copyEnginePreference_ == amd::CopyMetadata::CopyEnginePreference::BLIT);

    if (!useShaderCopyPath) {
      // HSA copy using a staging resource
      result = DmaBlitManager::readBuffer(srcMemory, dstHost, origin, size, entire, copyMetadata);
    }
    if (!result) {
      // Blit copy using a staging resource
      address srcAddr = gpuMem(srcMemory).getDeviceMemory();
      address dstAddr = reinterpret_cast<address>(dstHost);
      amd::Coord3D dstOrigin(0, 0, 0);
      size_t copySize = 0;
      size_t stagedCopyOffset = 0;
      constexpr bool kAttachSignal = true;

      while (totalSize > 0) {
        BufferState outBuffer = {0};
        constexpr bool kEnablePin = true;
        constexpr bool kFirstTx = false;
        getBuffer(static_cast<const_address>(dstAddr + stagedCopyOffset), totalSize, kEnablePin,
                  kFirstTx, outBuffer);
        copySize = outBuffer.copySize_;
        address stagingBuffer = outBuffer.buffer_;
        address currentSrcAddr = srcAddr + stagedCopyOffset;
        ClPrint(amd::LOG_DEBUG, amd::LOG_COPY,
                "Blit staging D2H copy stg buf=%p, src=%p, "
                "dstOrigin=0x%x, size=%zu, Async=%d",
                stagingBuffer, currentSrcAddr, dstOrigin[0], copySize, copyMetadata.isAsync_);
        // Flush caches for coherency after the copy as we need to std::memcpy
        // from staging buffer to unpinned dst. Also attach a signal to the dispatch packet
        // itself that we can wait on without extra barrier packet.
        gpu().addSystemScope();
        result =
            shaderCopyBuffer(stagingBuffer, currentSrcAddr, dstOrigin, origin, copySize, entire,
                             dev().settings().limit_blit_wg_, copyMetadata, kAttachSignal);
        if (!result) {
          break;
        }
        // Wait for current signal of previous blit copy if its not pinned mem
        if (outBuffer.pinnedMem_ == nullptr) {
          gpu().Barriers().WaitCurrent();
          ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_COPY, "memcpy host dst=%p, stg buf=%p, size=%zu",
                  (void*)(dstAddr + stagedCopyOffset), stagingBuffer, copySize);
          memcpy(dstAddr + stagedCopyOffset, stagingBuffer, copySize);
        }
        totalSize -= copySize;
        stagedCopyOffset += copySize;
        // Release Pinned Memory back to pool
        releaseBuffer(outBuffer);
      }
    }
  }


  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::readBufferRect(device::Memory& srcMemory, void* dstHost,
                                       const amd::BufferRect& bufRect,
                                       const amd::BufferRect& hostRect, const amd::Coord3D& size,
                                       bool entire, amd::CopyMetadata copyMetadata) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;

  // Use host copy if memory has direct access
  if (setup_.disableReadBufferRect_ ||
      (srcMemory.isHostMemDirectAccess() && !srcMemory.isCpuUncached())) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    result = HostBlitManager::readBufferRect(srcMemory, dstHost, bufRect, hostRect, size, entire,
                                             copyMetadata);
    synchronize();
    return result;
  } else {
    ClPrint(amd::LOG_DEBUG, amd::LOG_COPY, "Unpinned read rect path, Async = %d",
            copyMetadata.isAsync_);
    size_t pinSize = hostRect.start_ + hostRect.end_;
    size_t partial;
    amd::Memory* amdMemory = pinHostMemory(dstHost, pinSize, partial);

    if (amdMemory == nullptr) {
      // Force SW copy
      result = DmaBlitManager::readBufferRect(srcMemory, dstHost, bufRect, hostRect, size, entire,
                                              copyMetadata);
      synchronize();
      return result;
    }

    // Readjust host mem offset
    amd::BufferRect rect;
    rect.rowPitch_ = hostRect.rowPitch_;
    rect.slicePitch_ = hostRect.slicePitch_;
    rect.start_ = hostRect.start_ + partial;
    rect.end_ = hostRect.end_;

    // Get device memory for this virtual device
    Memory* dstMemory = dev().getRocMemory(amdMemory);

    // Copy image to buffer
    result = copyBufferRect(srcMemory, *dstMemory, bufRect, rect, size, entire, copyMetadata);

    // Add pinned memory for a later release
    gpu().addPinnedMem(amdMemory);
  }

  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::writeBuffer(const void* srcHost, device::Memory& dstMemory,
                                    const amd::Coord3D& origin, const amd::Coord3D& size,
                                    bool entire, amd::CopyMetadata copyMetadata) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;

  // Use host copy if memory has direct access
  if (dev().settings().blocking_blit_ &&
      (setup_.disableWriteBuffer_ || dstMemory.isHostMemDirectAccess() ||
       gpuMem(dstMemory).IsPersistentDirectMap())) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    result = HostBlitManager::writeBuffer(srcHost, dstMemory, origin, size, entire, copyMetadata);
    synchronize();
    return result;
  } else {
    size_t totalSize = size[0];
    // Do a staging copy
    bool useShaderCopyPath =
        setup_.disableHwlCopyBuffer_ || (totalSize <= dev().settings().sdmaCopyThreshold_) ||
        (copyMetadata.copyEnginePreference_ == amd::CopyMetadata::CopyEnginePreference::BLIT);

    if (!useShaderCopyPath) {
      // HSA copy using a staging resource
      result = DmaBlitManager::writeBuffer(srcHost, dstMemory, origin, size, entire, copyMetadata);
    }

    if (!result) {
      // Blit copy using a staging resource
      address dstAddr = gpuMem(dstMemory).getDeviceMemory();
      const_address srcAddr = reinterpret_cast<const_address>(srcHost);
      amd::Coord3D srcOrigin(0, 0, 0);
      size_t copySize = 0;
      size_t stagedCopyOffset = 0;

      while (totalSize > 0) {
        BufferState outBuffer = {0};
        // Disable pinned writes
        constexpr bool kEnablePin = false;
        constexpr bool kFirstTx = false;
        // Do not enable pinning for uploads. Always use staging buffer
        getBuffer(static_cast<const_address>(srcAddr + stagedCopyOffset), totalSize, kEnablePin,
                  kFirstTx, outBuffer);
        // Get an address from managed staging buffer
        address stagingBuffer = outBuffer.buffer_;
        copySize = outBuffer.copySize_;
        address currentDstAddr = dstAddr + stagedCopyOffset;
        if (outBuffer.pinnedMem_ == nullptr) {
          ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_COPY, "memcpy stg buf=%p, host src=%p, size=%zu",
                  stagingBuffer, (void*)(srcAddr + stagedCopyOffset), copySize);
          memcpy(stagingBuffer, srcAddr + stagedCopyOffset, copySize);
        }
        ClPrint(amd::LOG_DEBUG, amd::LOG_COPY,
                "Blit staging H2D copy dst=%p, stg buf=%p, "
                "dstOrigin=0x%x, size=%zu, Async=%d",
                currentDstAddr, stagingBuffer, origin[0], copySize, copyMetadata.isAsync_);
        bool kAttachSignal = false;
        if (copyMetadata.isAsync_ == false) {
          // If its a blocking call, attach signal to the packet which we can track for
          // completion. Also flush caches as we may not need another packet to flush caches.
          kAttachSignal = true;
          gpu().addSystemScope();
        }
        result =
            shaderCopyBuffer(currentDstAddr, stagingBuffer, origin, srcOrigin, copySize, entire,
                             dev().settings().limit_blit_wg_, copyMetadata, kAttachSignal);
        if (!result) {
          break;
        }
        totalSize -= copySize;
        stagedCopyOffset += copySize;
        // Release pinned memory if any
        releaseBuffer(outBuffer);
      }
    }
  }

  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::writeBufferRect(const void* srcHost, device::Memory& dstMemory,
                                        const amd::BufferRect& hostRect,
                                        const amd::BufferRect& bufRect, const amd::Coord3D& size,
                                        bool entire, amd::CopyMetadata copyMetadata) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;

  // Use host copy if memory has direct access
  if (setup_.disableWriteBufferRect_ || dstMemory.isHostMemDirectAccess() ||
      gpuMem(dstMemory).IsPersistentDirectMap()) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    result = HostBlitManager::writeBufferRect(srcHost, dstMemory, hostRect, bufRect, size, entire,
                                              copyMetadata);
    synchronize();
    return result;
  } else {
    ClPrint(amd::LOG_DEBUG, amd::LOG_COPY, "Unpinned write rect path, Async = %d",
            copyMetadata.isAsync_);
    size_t pinSize = hostRect.start_ + hostRect.end_;
    size_t partial;
    amd::Memory* amdMemory = pinHostMemory(srcHost, pinSize, partial);

    if (amdMemory == nullptr) {
      // Force DMA copy with staging
      result = DmaBlitManager::writeBufferRect(srcHost, dstMemory, hostRect, bufRect, size, entire,
                                               copyMetadata);
      synchronize();
      return result;
    }

    // Readjust destination offset
    const amd::Coord3D srcOrigin(partial);

    // Get device memory for this virtual device
    Memory* srcMemory = dev().getRocMemory(amdMemory);

    // Readjust host mem offset
    amd::BufferRect rect;
    rect.rowPitch_ = hostRect.rowPitch_;
    rect.slicePitch_ = hostRect.slicePitch_;
    rect.start_ = hostRect.start_ + partial;
    rect.end_ = hostRect.end_;

    // Copy buffer rect
    result = copyBufferRect(*srcMemory, dstMemory, rect, bufRect, size, entire, copyMetadata);

    // Add pinned memory for a later release
    gpu().addPinnedMem(amdMemory);
  }

  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::fillBuffer(device::Memory& memory, const void* pattern, size_t patternSize,
                                   const amd::Coord3D& surface, const amd::Coord3D& origin,
                                   const amd::Coord3D& size, bool entire, bool forceBlit) const {
  guarantee(size[0] > 0 && size[1] > 0 && size[2] > 0, "Dimension cannot be 0");

  if (size[1] == 1 && size[2] == 1) {
    return fillBuffer1D(memory, pattern, patternSize, surface, origin, size, entire, forceBlit);
  }
  const bool kernelFill =
      !setup_.disableFillBuffer_ && (forceBlit || !memory.isHostMemDirectAccess());
  if (kernelFill && (patternSize <= 2 * sizeof(uint64_t)) && amd::isPowerOfTwo(patternSize) &&
      (RectChunksPerRow(size) != 0)) {
    return fillBufferRect(memory, pattern, patternSize, surface, origin, size);
  }
  if (size[2] == 1) {
    return fillBuffer2D(memory, pattern, patternSize, surface, origin, size, entire, forceBlit);
  }
  // surface is {row pitch, row bytes, rows per slice}
  const size_t slicePitch = surface[0] * surface[2];
  bool ret_val = true;
  for (size_t slice = 0; slice < size[2]; ++slice) {
    const amd::Coord3D slice_origin(origin[0] + slice * slicePitch, origin[1], origin[2]);
    ret_val &=
        fillBuffer2D(memory, pattern, patternSize, surface, slice_origin, size, entire, forceBlit);
  }
  return ret_val;
}

struct alignas(16) FillPatternPayload {
  uint64_t lo;
  uint64_t hi;
};

// startByte rotates the pattern so the payload is byte-correct for a region whose
// byte-offset-from-fill-start is startByte % patternSize.  This works for all supported
// patternSizes (1/2/4/8/16) since patternSize is always a power of two, making the
// bitwise AND a valid modulo.
static inline void tilePatternBytes(unsigned char* dst, size_t dstSize, const void* pattern,
                                    size_t patternSize, size_t startByte) {
  const auto* src = static_cast<const unsigned char*>(pattern);
  for (size_t i = 0; i < dstSize; ++i) {
    dst[i] = src[(startByte + i) & (patternSize - 1)];
  }
}

static inline FillPatternPayload buildTilePattern(const void* pattern, size_t patternSize,
                                                  size_t startByte) {
  FillPatternPayload payload = {};
  tilePatternBytes(reinterpret_cast<unsigned char*>(&payload), sizeof(payload), pattern,
                   patternSize, startByte);
  return payload;
}

// Copies a fill pattern into its kernarg block with non-temporal stores, so no line is left in the
// CPU cache of a host that maps device memory write-back. nontemporalMemcpy stores a sub-dword
// tail plainly, so the copy is padded to whole dwords, which the kCBSize block holds.
static inline void copyFillPattern(void* kernarg_block, const void* pattern, size_t patternSize) {
  alignas(16) unsigned char padded_pattern[amd::FillMemoryCommand::MaxFillPatterSize] = {};
  std::memcpy(padded_pattern, pattern, patternSize);
  amd::nontemporalMemcpy(kernarg_block, padded_pattern, alignUp(patternSize, sizeof(uint32_t)));
}

// ================================================================================================
bool KernelBlitManager::fillBuffer1D(device::Memory& memory, const void* pattern,
                                     size_t patternSize, const amd::Coord3D& surface,
                                     const amd::Coord3D& origin, const amd::Coord3D& size,
                                     bool entire, bool forceBlit) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;

  // Use host fill if memory has direct access
  if (setup_.disableFillBuffer_ || (!forceBlit && memory.isHostMemDirectAccess())) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    result = HostBlitManager::fillBuffer(memory, pattern, patternSize, size, origin, size, entire);
    synchronize();
    return result;
  }

  const uintptr_t fill_buf_addr = memory.virtualAddress() + origin[0];

  constexpr uint32_t kFillType = FillBufferUnAligned;

  cl_mem mem = as_cl<amd::Memory>(memory.owner());
  bool isGraphPktCapturing = gpu().command() != nullptr && gpu().command()->getPktCapturingState();
  unsigned char* kernArgBase =
      isGraphPktCapturing
          ? (unsigned char*)gpu().command()->getGraphKernArg(kCBSize, kCBAlignment, dev().index())
          : (unsigned char*)gpu().allocKernArg(kCBSize, kCBAlignment);
  if (kernArgBase == nullptr) {
    LogError("Couldn't allocate fill kernel arguments!");
    return false;
  }

  assert((patternSize == 1 || patternSize == 2 || patternSize == 4 || patternSize == 8 ||
          patternSize == 16) &&
         "fillBuffer1D supports pattern sizes of 1/2/4/8/16 bytes");

  // Body region uses uint64 stores unconditionally. Tile region uses ulong2 stores.
  // Payloads are built after region offsets are computed so they can be rotated
  // by regionByteOffset % patternSize, making every region byte-correct even when
  // the destination address is not aligned to patternSize.
  constexpr size_t bodyElemSize = sizeof(uint64_t);

  // Calculate head, body, body-tail, tail, and tiled body counts
  // Head/tail are byte counts. Body/body-tail are element counts.
  constexpr size_t tile_size = 2 * sizeof(uint64_t);
  uintptr_t end_addr = fill_buf_addr + size[0];

  uintptr_t body_aligned_start = alignUp(fill_buf_addr, bodyElemSize);
  uintptr_t body_aligned_end = alignDown(end_addr, bodyElemSize);

  size_t head_count = 0;
  size_t body_count = 0;
  size_t body_tile_count = 0;
  size_t body_tail_count = 0;
  size_t tail_count = 0;
  uintptr_t tile_start = fill_buf_addr;  // unused when body_tile_count == 0

  if (body_aligned_end <= body_aligned_start) {
    // Tiny or sufficiently misaligned buffer: no room for a body uint64 element.
    // Route every byte through the head cleanup region. Head count is
    // bounded by 2*bodyElemSize - 2 = 14 (e.g. patternSize=1, addr=1,
    // size=14); still fits within the 16-lane cleanup region.
    head_count = size[0];
  } else {
    tile_start = alignUp(body_aligned_start, tile_size);
    uintptr_t tile_end = alignDown(body_aligned_end, tile_size);
    head_count = body_aligned_start - fill_buf_addr;
    body_tile_count =
        (tile_end > tile_start) ? (tile_end - tile_start) / tile_size : 0;
    body_count =
        (tile_start > body_aligned_start)
            ? static_cast<size_t>((tile_start - body_aligned_start) / bodyElemSize)
            : static_cast<size_t>(0);
    body_tail_count =
        (body_aligned_end > tile_end)
            ? static_cast<size_t>((body_aligned_end - tile_end) / bodyElemSize)
            : static_cast<size_t>(0);
    tail_count = static_cast<size_t>(end_addr - body_aligned_end);
  }

  assert(head_count <= (2 * bodyElemSize - 2) &&
         "head_count must fit cleanup region (small-buffer case may be up to 2*bodyElemSize-2)");
  // body_aligned_start is 8-aligned, tile_start = alignUp(body_aligned_start, 16),
  // so (tile_start - body_aligned_start) / bodyElemSize is structurally 0 or 1.
  assert(body_count <= 1 && "body_count is structurally 0 or 1");
  assert(body_tail_count <= 1 && "body_tail_count is structurally 0 or 1");
  assert(tail_count < bodyElemSize && "tail_count should be less than body element size");
  const size_t cleanup_total = head_count + body_count + body_tail_count + tail_count;
  assert(cleanup_total <= 16 && "cleanup region must fit in the kernel's 16-lane cleanup gate");
  if (cleanup_total > 16) {
    LogPrintfError(
        "fillBuffer1D: cleanup region size %zu exceeds 16-lane kernel gate "
        "(head=%zu body=%zu body_tail=%zu tail=%zu, fill_buf_addr=0x%lx, size=%zu, patternSize=%zu)",
        cleanup_total, head_count, body_count, body_tail_count, tail_count,
        fill_buf_addr, size[0], patternSize);
    return false;
  }

  const size_t tail_offset =
      head_count + body_count * bodyElemSize + body_tile_count * tile_size + body_tail_count * bodyElemSize;
  const size_t body_offset = head_count;
  const size_t body_tail_offset = head_count + body_count * bodyElemSize + body_tile_count * tile_size;
  const size_t tile_offset = static_cast<size_t>(tile_start - fill_buf_addr);

  // Build rotated payloads: each region's payload is rotated by its byte-offset-from-fill-start
  // modulo patternSize so that the stored bytes are correct regardless of destination alignment.
  // When all offsets are 0 (aligned case), all three payloads agree with the unrotated pattern.
  const FillPatternPayload tiled_pattern =
      buildTilePattern(pattern, patternSize, tile_offset % patternSize);
  const uint64_t body_pattern =
      buildTilePattern(pattern, patternSize, body_offset % patternSize).lo;
  const uint64_t body_tail_pattern =
      buildTilePattern(pattern, patternSize, body_tail_offset % patternSize).lo;

  constexpr size_t localWorkSize = 256;
  const size_t work_items = std::max(alignUp(body_tile_count, localWorkSize), localWorkSize);
  size_t globalWorkSize = std::min(dev().settings().limit_blit_wg_ * localWorkSize, work_items);
  const size_t body_tile_passes = (body_tile_count + globalWorkSize - 1) / globalWorkSize;

  copyFillPattern(kernArgBase, pattern, patternSize);
  constexpr bool kDirectVa = true;
  struct Ushort4 {
    uint16_t s0, s1, s2, s3;
  } counts = {static_cast<uint16_t>(head_count), static_cast<uint16_t>(body_count),
              static_cast<uint16_t>(body_tail_count), static_cast<uint16_t>(tail_count)};
  static_assert(sizeof(size_t) == sizeof(uint64_t),
                "Kernel arg passing assumes 64-bit size_t");
  setArgument(kernels_[kFillType], 0, sizeof(cl_mem), &mem, origin[0]);
  setArgument(kernels_[kFillType], 1, sizeof(cl_mem), kernArgBase, 0, nullptr, kDirectVa);
  setArgument(kernels_[kFillType], 2, sizeof(tiled_pattern), &tiled_pattern);
  setArgument(kernels_[kFillType], 3, sizeof(body_pattern), &body_pattern);
  setArgument(kernels_[kFillType], 4, sizeof(body_tail_pattern), &body_tail_pattern);
  setArgument(kernels_[kFillType], 5, sizeof(body_tile_count), &body_tile_count);
  setArgument(kernels_[kFillType], 6, sizeof(body_tile_passes), &body_tile_passes);
  setArgument(kernels_[kFillType], 7, sizeof(globalWorkSize), &globalWorkSize /* stride */);
  setArgument(kernels_[kFillType], 8, sizeof(patternSize), &patternSize);
  setArgument(kernels_[kFillType], 9, sizeof(tail_offset), &tail_offset);
  setArgument(kernels_[kFillType], 10, sizeof(cl_mem), &mem, origin[0] + body_offset);
  setArgument(kernels_[kFillType], 11, sizeof(cl_mem), &mem, origin[0] + body_tail_offset);
  setArgument(kernels_[kFillType], 12, sizeof(cl_mem), &mem, origin[0] + tail_offset);
  setArgument(kernels_[kFillType], 13, sizeof(cl_mem), &mem, origin[0] + tile_offset);
  setArgument(kernels_[kFillType], 14, sizeof(counts), &counts);

  size_t globalWorkOffset[3] = {0, 0, 0};
  amd::NDRangeContainer ndrange(1, globalWorkOffset, &globalWorkSize, &localWorkSize);
  address parameters = captureArguments(kernels_[kFillType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[kFillType], parameters, nullptr);
  releaseArguments(parameters);
  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::fillBuffer2D(device::Memory& memory, const void* pattern,
                                     size_t patternSize, const amd::Coord3D& surface,
                                     const amd::Coord3D& origin, const amd::Coord3D& size,
                                     bool entire, bool forceBlit) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;

  // Use host fill if memory has direct access
  if (setup_.disableFillBuffer_ || (!forceBlit && memory.isHostMemDirectAccess())) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    result = HostBlitManager::fillBuffer(memory, pattern, patternSize, size, origin, size, entire);
    synchronize();
    return result;
  } else {
    uint fillType = FillBufferAligned2D;
    uint64_t fillSizeX = (size[0] / patternSize) == 0 ? 1 : (size[0] / patternSize);
    uint64_t fillSizeY = size[1];

    size_t globalWorkOffset[3] = {0, 0, 0};
    size_t globalWorkSize[3] = {amd::alignUp(fillSizeX, 16), amd::alignUp(fillSizeY, 16), 1};
    size_t localWorkSize[3] = {16, 16, 1};

    uint32_t alignment = (patternSize & 0x7) == 0   ? sizeof(uint64_t)
                         : (patternSize & 0x3) == 0 ? sizeof(uint32_t)
                         : (patternSize & 0x1) == 0 ? sizeof(uint16_t)
                                                    : sizeof(uint8_t);

    cl_mem mem = as_cl<amd::Memory>(memory.owner());
    if (alignment == sizeof(uint64_t)) {
      setArgument(kernels_[fillType], 0, sizeof(cl_mem), nullptr);
      setArgument(kernels_[fillType], 1, sizeof(cl_mem), nullptr);
      setArgument(kernels_[fillType], 2, sizeof(cl_mem), nullptr);
      setArgument(kernels_[fillType], 3, sizeof(cl_mem), &mem);
    } else if (alignment == sizeof(uint32_t)) {
      setArgument(kernels_[fillType], 0, sizeof(cl_mem), nullptr);
      setArgument(kernels_[fillType], 1, sizeof(cl_mem), nullptr);
      setArgument(kernels_[fillType], 2, sizeof(cl_mem), &mem);
      setArgument(kernels_[fillType], 3, sizeof(cl_mem), nullptr);
    } else if (alignment == sizeof(uint16_t)) {
      setArgument(kernels_[fillType], 0, sizeof(cl_mem), nullptr);
      setArgument(kernels_[fillType], 1, sizeof(cl_mem), &mem);
      setArgument(kernels_[fillType], 2, sizeof(cl_mem), nullptr);
      setArgument(kernels_[fillType], 3, sizeof(cl_mem), nullptr);
    } else {
      setArgument(kernels_[fillType], 0, sizeof(cl_mem), &mem);
      setArgument(kernels_[fillType], 1, sizeof(cl_mem), nullptr);
      setArgument(kernels_[fillType], 2, sizeof(cl_mem), nullptr);
      setArgument(kernels_[fillType], 3, sizeof(cl_mem), nullptr);
    }

    // Get constant buffer to allow multipel fills
    bool isGraphPktCapturing =
        gpu().command() != nullptr && gpu().command()->getPktCapturingState();
    auto constBuf = isGraphPktCapturing
                        ? gpu().command()->getGraphKernArg(kCBSize, kCBAlignment, dev().index())
                        : gpu().allocKernArg(kCBSize, kCBAlignment);
    if (constBuf == nullptr) {
      LogError("Couldn't allocate fill kernel arguments!");
      return false;
    }
    copyFillPattern(constBuf, pattern, patternSize);

    constexpr bool kDirectVa = true;
    setArgument(kernels_[fillType], 4, sizeof(cl_mem), constBuf, 0, nullptr, kDirectVa);

    uint64_t mem_origin = static_cast<uint64_t>(origin[0]);
    // The kernel bounds its work-items, one per pattern, by the row's pattern count
    uint64_t width = fillSizeX;
    uint64_t height = static_cast<uint64_t>(size[1]);
    uint64_t pitch = static_cast<uint64_t>(surface[0]);

    patternSize /= alignment;
    mem_origin /= alignment;
    pitch /= alignment;

    setArgument(kernels_[fillType], 5, sizeof(uint32_t), &patternSize);
    setArgument(kernels_[fillType], 6, sizeof(mem_origin), &mem_origin);
    setArgument(kernels_[fillType], 7, sizeof(width), &width);
    setArgument(kernels_[fillType], 8, sizeof(height), &height);
    setArgument(kernels_[fillType], 9, sizeof(pitch), &pitch);

    // Create ND range object for the kernel's execution
    amd::NDRangeContainer ndrange(2, globalWorkOffset, globalWorkSize, localWorkSize);

    // Execute the blit
    address parameters = captureArguments(kernels_[fillType]);
    result = gpu().submitKernelInternal(ndrange, *kernels_[fillType], parameters, nullptr);
    releaseArguments(parameters);
  }

  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::fillBufferRect(device::Memory& memory, const void* pattern,
                                       size_t patternSize, const amd::Coord3D& surface,
                                       const amd::Coord3D& origin,
                                       const amd::Coord3D& size) const {
  std::scoped_lock k(lockXferOps_);
  constexpr uint32_t kFillType = FillBufferRect;

  size_t globalWorkOffset[3] = {0, 0, 0};
  size_t globalWorkSize[3];
  size_t localWorkSize[3];
  const size_t chunks_per_row = RectChunksPerRow(size);
  RectChunkWorkload(size, chunks_per_row, globalWorkSize, localWorkSize);

  cl_mem mem = as_cl<amd::Memory>(memory.owner());
  setArgument(kernels_[kFillType], 0, sizeof(cl_mem), &mem);
  const FillPatternPayload tiled_pattern = buildTilePattern(pattern, patternSize, 0);
  setArgument(kernels_[kFillType], 1, sizeof(tiled_pattern), &tiled_pattern);
  uint64_t dst[4] = {surface[0], surface[0] * surface[2], origin[0], patternSize};
  setArgument(kernels_[kFillType], 2, sizeof(dst), dst);
  uint64_t fillSize[4] = {size[0], size[1], size[2], chunks_per_row};
  setArgument(kernels_[kFillType], 3, sizeof(fillSize), fillSize);

  amd::NDRangeContainer ndrange(3, globalWorkOffset, globalWorkSize, localWorkSize);
  address parameters = captureArguments(kernels_[kFillType]);
  const bool result =
      gpu().submitKernelInternal(ndrange, *kernels_[kFillType], parameters, nullptr);
  releaseArguments(parameters);
  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::fillBuffer3D(device::Memory& memory, const void* pattern,
                                     size_t patternSize, const amd::Coord3D& surface,
                                     const amd::Coord3D& origin, const amd::Coord3D& size,
                                     bool entire, bool forceBlit) const {
  ShouldNotReachHere();
  return false;
}

// ================================================================================================
bool KernelBlitManager::shaderCopyBuffer(address dst, address src, const amd::Coord3D& dstOrigin,
                                         const amd::Coord3D& srcOrigin, const amd::Coord3D& sizeIn,
                                         bool entire, const uint32_t blitWg,
                                         amd::CopyMetadata copyMetadata, bool attachSignal,
                                         bool localCopy) const {
  constexpr uint32_t kBlitType = BlitCopyBuffer;
  constexpr uint32_t kMaxAlignment = 2 * sizeof(uint64_t);
  amd::Coord3D size(sizeIn[0]);

  // Check alignments for source and destination
  bool aligned = ((srcOrigin[0] % kMaxAlignment) == 0) && ((dstOrigin[0] % kMaxAlignment) == 0);
  uint32_t aligned_size = (aligned) ? kMaxAlignment : sizeof(uint32_t);

  // Setup copy size accordingly to the alignment
  uint32_t remainder = size[0] % aligned_size;
  size.c[0] /= aligned_size;
  size.c[0] += (remainder != 0) ? 1 : 0;

  // Program the dispatch dimensions
  const size_t localWorkSize = (aligned) ? 512 : 1024;
  size_t globalWorkSize = std::min(blitWg * localWorkSize, size[0]);
  uint32_t copy_mode = aligned_size;
  const size_t mallSize = dev().info().l3CacheSize_;
  if (localCopy && aligned && mallSize != 0 && sizeIn[0] > mallSize / 2) {
    // Above half of the MALL, source and destination no longer both stay resident and the copy
    // is DRAM bound. One element per work-item dispatches workgroups in address order, which
    // keeps the in-flight window contiguous, and nontemporal stores keep the destination from
    // evicting the source. Once the source alone exceeds the MALL, it is streamed too.
    // Copies beyond the 32-bit grid fall back to the grid-stride loop. An explicit
    // DEBUG_CLR_LIMIT_BLIT_WG keeps its workgroup cap.
    if (flagIsDefault(DEBUG_CLR_LIMIT_BLIT_WG)) {
      const size_t maxGridSize =
          amd::alignDown(size_t{std::numeric_limits<uint32_t>::max()}, localWorkSize);
      globalWorkSize = std::min(size[0], maxGridSize);
    }
    copy_mode = (sizeIn[0] > mallSize) ? CopyStreamLoadStore : CopyStreamStore;
  }
  globalWorkSize = amd::alignUp(globalWorkSize, localWorkSize);

  // Program kernels arguments for the blit operation
  // Program source origin
  setArgument(kernels_[kBlitType], 0, sizeof(src), reinterpret_cast<void*>(src), srcOrigin[0],
              nullptr, true);

  // Program destinaiton origin
  setArgument(kernels_[kBlitType], 1, sizeof(dst), reinterpret_cast<void*>(dst), dstOrigin[0],
              nullptr, true);

  uint64_t copySize = sizeIn[0];
  setArgument(kernels_[kBlitType], 2, sizeof(copySize), &copySize);

  setArgument(kernels_[kBlitType], 3, sizeof(remainder), &remainder);
  setArgument(kernels_[kBlitType], 4, sizeof(copy_mode), &copy_mode);

  // End pointer is the aligned copy size and destination offset
  uint64_t end_ptr = reinterpret_cast<uint64_t>(dst) + dstOrigin[0] + sizeIn[0] - remainder;

  setArgument(kernels_[kBlitType], 5, sizeof(end_ptr), &end_ptr);

  uint32_t next_chunk = globalWorkSize;
  setArgument(kernels_[kBlitType], 6, sizeof(next_chunk), &next_chunk);
  uint32_t lws = localWorkSize;
  setArgument(kernels_[kBlitType], 7, sizeof(lws), &lws);

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(1, nullptr, &globalWorkSize, &localWorkSize);

  // Execute the blit
  address parameters = captureArguments(kernels_[kBlitType]);
  bool result = gpu().submitKernelInternal(ndrange, *kernels_[kBlitType], parameters, nullptr, 0,
                                           nullptr, nullptr, attachSignal);
  releaseArguments(parameters);

  return result;
}

// This layout must match the struct in blitcl.cpp
struct CopyBufferBatchDescriptor {
  uint64_t source_address;
  uint64_t destination_address;
  uint64_t aligned_element_count;
  uint32_t aligned_element_size;
  uint32_t trailing_byte_count;
};

// ================================================================================================
bool KernelBlitManager::useShaderCopyBufferPath(const Memory& srcMemory, const Memory& dstMemory,
                                                size_t size, amd::CopyMetadata copyMetadata,
                                                bool* useLimitedP2pBlitWg) const {
  // Imported (VMM/IPC) memory can be reached through another device's view, and a local view can
  // map a peer's pages, so compare the physical owners. Other memory keeps the view comparison:
  // host-backed allocations are owned by the CPU agent, which would make every host copy P2P.
  const bool imported = srcMemory.owner()->ipcShared() || dstMemory.owner()->ipcShared() ||
                        srcMemory.owner()->vmmImported() || dstMemory.owner()->vmmImported();
  bool isP2pOrIpc = imported
      ? srcMemory.getOwningAgent().handle != dstMemory.getOwningAgent().handle
      : &srcMemory.dev() != &dstMemory.dev();
  const bool smallP2pOrIpc = isP2pOrIpc && size <= dev().settings().sdma_p2p_threshold_;
  if (useLimitedP2pBlitWg != nullptr) {
    *useLimitedP2pBlitWg = smallP2pOrIpc;
  }

  // Use the shader path for small P2P/IPC transfers, otherwise keep large P2P/IPC on SDMA.
  if (smallP2pOrIpc) {
    isP2pOrIpc = false;
  }

  bool isSdmaPreference =
      copyMetadata.copyEnginePreference_ == amd::CopyMetadata::CopyEnginePreference::SDMA;
  bool isBlitPreference =
      copyMetadata.copyEnginePreference_ == amd::CopyMetadata::CopyEnginePreference::BLIT;
  bool neitherMemoryIsHostDirectAccess =
      !srcMemory.isHostMemDirectAccess() && !dstMemory.isHostMemDirectAccess();
  bool smallSizeWithNonSdmaPreference =
      size <= dev().settings().sdmaCopyThreshold_ && !isSdmaPreference;
  bool nonP2PIpcOrDirectAccess =
      !isP2pOrIpc && neitherMemoryIsHostDirectAccess && !isSdmaPreference;

  // When only 1 same-device SDMA engine is available and both source and
  // destination are on the same device, use the blit kernel to avoid serializing
  // concurrent copies from different streams onto that single engine.
  // Uses GetSdmaD2DMask() (self-to-self query) — not GetSdmaValidMask() which
  // drives engine allocation and must not be constrained by the D2D mask.
  bool singleSdmaD2D = false;
  if (imported && isP2pOrIpc && neitherMemoryIsHostDirectAccess && !isSdmaPreference) {
    uint32_t d2dMask = dev().GetSdmaD2DMask();
    if (d2dMask == 0) d2dMask = dev().GetSdmaValidMask(HwQueueEngine::SdmaD2D);
    if (&srcMemory.dev() == &dstMemory.dev() && countBitsSet32(d2dMask) <= 1) {
      singleSdmaD2D = true;
    }
  }

  return smallSizeWithNonSdmaPreference || nonP2PIpcOrDirectAccess || isBlitPreference || singleSdmaD2D;
}

// ================================================================================================
bool KernelBlitManager::ShaderCopyBufferBatch(
    const std::vector<amd::BatchCopyOp> &copy_operations) const {
  std::vector<BatchRawCopyOp> raw_copy_operations;
  raw_copy_operations.reserve(copy_operations.size());

  for (const auto& copy_operation : copy_operations) {
    device::Memory* source_device_memory = copy_operation.srcMemory->getDeviceMemory(
        *copy_operation.srcMemory->getContext().devices()[0]);
    device::Memory* destination_device_memory = copy_operation.dstMemory->getDeviceMemory(
        *copy_operation.dstMemory->getContext().devices()[0]);

    const address source_address = reinterpret_cast<address>(
        source_device_memory->virtualAddress() + copy_operation.srcOffset);
    const address destination_address = reinterpret_cast<address>(
        destination_device_memory->virtualAddress() + copy_operation.dstOffset);
    const bool source_svm_atomics =
        (source_device_memory->owner()->getMemFlags() & CL_MEM_SVM_ATOMICS) != 0;
    const bool needs_system_scope =
        !source_svm_atomics && source_device_memory->isHostMemDirectAccess();

    raw_copy_operations.push_back({source_address, destination_address, copy_operation.size,
                                   copy_operation.metadata, needs_system_scope, false});
  }

  return ShaderCopyBufferBatchRaw(raw_copy_operations);
}

// ================================================================================================
bool KernelBlitManager::ShaderCopyBufferBatchRaw(
    const std::vector<BatchRawCopyOp>& copy_operations) const {
  if (copy_operations.empty()) {
    return true;
  }

  std::scoped_lock transfer_operations_lock(lockXferOps_);

  constexpr uint32_t kMaxAlignment = 2 * sizeof(uint64_t);
  constexpr uint32_t kLocalWorkSize = 512;
  amd::Kernel* const kernel = kernels_[BlitCopyBufferBatch];
  const Kernel& gpu_kernel = static_cast<const Kernel&>(*kernel->getDeviceKernel(dev()));
  const size_t kernarg_reservation = (kCBAlignment - 1) +
                                     (gpu_kernel.KernargSegmentAlignment() - 1) +
                                     gpu_kernel.KernargSegmentByteSize();
  const size_t kernarg_pool_chunk_size = gpu().KernArgPoolChunkSize();
  if (kernarg_reservation > kernarg_pool_chunk_size ||
      kernarg_pool_chunk_size - kernarg_reservation < sizeof(CopyBufferBatchDescriptor)) {
    LogError("Kernarg pool chunk is too small for a batch copy dispatch");
    return false;
  }
  const size_t max_operations_per_dispatch =
      (kernarg_pool_chunk_size - kernarg_reservation) / sizeof(CopyBufferBatchDescriptor);
  bool attach_signal = false;

  for (size_t operation_offset = 0; operation_offset < copy_operations.size();
       operation_offset += max_operations_per_dispatch) {
    const size_t operation_count =
        std::min(max_operations_per_dispatch, copy_operations.size() - operation_offset);
    // Reserve only the size this dispatch requires.
    const size_t descriptor_buffer_bytes = operation_count * sizeof(CopyBufferBatchDescriptor);
    void* descriptor_buffer = gpu().allocKernArg(descriptor_buffer_bytes, kCBAlignment);
    CopyBufferBatchDescriptor* descriptors =
        static_cast<CopyBufferBatchDescriptor*>(descriptor_buffer);
    uint64_t max_aligned_element_count = 0;
    bool needs_system_scope = false;

    for (size_t descriptor_index = 0; descriptor_index < operation_count; ++descriptor_index) {
      const BatchRawCopyOp& copy_operation = copy_operations[operation_offset + descriptor_index];
      const uint64_t source_address = reinterpret_cast<uint64_t>(copy_operation.src);
      const uint64_t destination_address = reinterpret_cast<uint64_t>(copy_operation.dst);
      needs_system_scope |= copy_operation.needs_system_scope || !copy_operation.metadata.isAsync_;
      attach_signal |= copy_operation.attach_signal || !copy_operation.metadata.isAsync_;
      // Use the largest power-of-two element width (<= kMaxAlignment) that divides
      // both endpoints.
      const uint64_t combined_alignment = source_address | destination_address;
      const uint32_t aligned_element_size = static_cast<uint32_t>(
          std::min<uint64_t>(combined_alignment & (~combined_alignment + 1), kMaxAlignment));
      const uint64_t aligned_element_count = copy_operation.size / aligned_element_size;
      const uint32_t trailing_byte_count = copy_operation.size % aligned_element_size;
      max_aligned_element_count = std::max(max_aligned_element_count, aligned_element_count);

      descriptors[descriptor_index] = {source_address, destination_address, aligned_element_count,
                                       aligned_element_size, trailing_byte_count};
    }

    const uint32_t max_workgroups_per_copy = std::max<uint32_t>(
        dev().settings().limit_blit_wg_ / static_cast<uint32_t>(operation_count), 1);
    uint32_t workgroup_count = static_cast<uint32_t>(std::min<uint64_t>(
        max_workgroups_per_copy,
        amd::alignUp(max_aligned_element_count, static_cast<uint64_t>(kLocalWorkSize)) /
            kLocalWorkSize));
    workgroup_count = std::max<uint32_t>(workgroup_count, 1);
    const uint32_t copy_stride = workgroup_count * kLocalWorkSize;

    constexpr bool kDirectVa = true;
    setArgument(kernel, 0, sizeof(cl_mem), descriptor_buffer, 0, nullptr, kDirectVa);
    setArgument(kernel, 1, sizeof(kLocalWorkSize), &kLocalWorkSize);
    setArgument(kernel, 2, sizeof(copy_stride), &copy_stride);

    size_t global_work_size[2] = {copy_stride, operation_count};
    size_t local_work_size[2] = {kLocalWorkSize, 1};
    amd::NDRangeContainer nd_range(2, nullptr, global_work_size, local_work_size);

    address parameters = captureArguments(kernel);
    if (needs_system_scope) {
      gpu().addSystemScope();
    }
    const bool is_last_dispatch = (operation_offset + operation_count) == copy_operations.size();
    const bool submit_result =
        gpu().submitKernelInternal(nd_range, *kernel, parameters, nullptr, 0, nullptr, nullptr,
                                   is_last_dispatch && attach_signal);
    releaseArguments(parameters);
    if (!submit_result) {
      return false;
    }
  }

  return true;
}

// ================================================================================================
bool KernelBlitManager::WriteBufferBatch(
    const std::vector<amd::BatchWriteMemoryOp>& write_ops) const {
  std::vector<amd::BatchCopyOp> pinned_copy_ops;
  std::vector<BufferState> pinned_buffers;
  std::vector<BatchRawCopyOp> staging_copy_ops;
  size_t staging_batch_size = 0;
  auto release_pinned_buffers = [this, &pinned_buffers]() {
    for (BufferState& buffer : pinned_buffers) {
      releaseBuffer(buffer);
    }
    pinned_buffers.clear();
  };

  for (const amd::BatchWriteMemoryOp& op : write_ops) {
    Memory* dst_memory = dev().getRocMemory(op.dst_memory);
    if (dst_memory == nullptr) {
      LogError("KernelBlitManager::WriteBufferBatch: Invalid destination memory!");
      gpu().releaseGpuMemoryFence();
      gpu().command()->ReleasePinnedMemory();
      return false;
    }

    const_address src_addr = reinterpret_cast<const_address>(op.src_host);
    size_t copy_offset = 0;
    size_t remaining_size = op.size;
    bool first_transfer = true;
    // Staging captures source bytes before return; pinned host DMA may read later.
    const bool enable_pin =
        op.metadata.srcAccessOrder_ != amd::CopyMetadata::kSrcAccessOrderDuringApiCall;

    while (remaining_size > 0) {
      const size_t max_staging_size = std::min(remaining_size, StagingXferSize);
      // Flush before getBuffer can rotate the staging pool past queued copies that still use it.
      if ((staging_batch_size + max_staging_size) > StagingXferSize) {
        const bool result = ShaderCopyBufferBatchRaw(staging_copy_ops);
        staging_copy_ops.clear();
        staging_batch_size = 0;
        if (!result) {
          release_pinned_buffers();
          gpu().releaseGpuMemoryFence();
          gpu().command()->ReleasePinnedMemory();
          return false;
        }
      }

      BufferState buffer_state = {0};
      getBuffer(static_cast<const_address>(src_addr + copy_offset), remaining_size, enable_pin,
                first_transfer, buffer_state);
      const size_t copy_size = buffer_state.copySize_;
      if (buffer_state.buffer_ == 0 || copy_size == 0) {
        LogWarning("KernelBlitManager::WriteBufferBatch: Buffer creation failed!");
        release_pinned_buffers();
        gpu().releaseGpuMemoryFence();
        gpu().command()->ReleasePinnedMemory();
        return false;
      }

      if (buffer_state.pinnedMem_ != nullptr) {
        Memory* pinned_memory = dev().getRocMemory(buffer_state.pinnedMem_);
        const size_t pinned_offset = buffer_state.buffer_ - pinned_memory->getDeviceMemory();
        pinned_copy_ops.emplace_back(buffer_state.pinnedMem_, op.dst_memory, pinned_offset,
                                     op.dst_offset + copy_offset, copy_size, op.metadata);
        pinned_buffers.push_back(buffer_state);
      } else {
        memcpy(buffer_state.buffer_, src_addr + copy_offset, copy_size);
        staging_copy_ops.push_back({buffer_state.buffer_,
                                    dst_memory->getDeviceMemory() + op.dst_offset + copy_offset,
                                    copy_size, op.metadata, false, false});
        staging_batch_size += copy_size;
      }

      copy_offset += copy_size;
      remaining_size -= copy_size;
      first_transfer = false;
    }
  }

  const size_t held_mark = gpu().Barriers().HeldSignalCount();
  if (!pinned_copy_ops.empty()) {
    constexpr bool kSkipCpuWait = true;
    gpu().releaseGpuMemoryFence(kSkipCpuWait);
    if (!submitCopyBatch(pinned_copy_ops)) {
      LogWarning(
          "KernelBlitManager::WriteBufferBatch: SDMA batch copy failed, falling back to shader "
          "copy");
      // System scope so the dispatch observes the application's writes
      // to the pinned source.
      constexpr bool kNeedsSystemScope = true;
      constexpr bool kAttachSignal = false;
      for (const amd::BatchCopyOp& op : pinned_copy_ops) {
        Memory* src_memory = dev().getRocMemory(op.srcMemory);
        Memory* dst_memory = dev().getRocMemory(op.dstMemory);
        staging_copy_ops.push_back({src_memory->getDeviceMemory() + op.srcOffset,
                                    dst_memory->getDeviceMemory() + op.dstOffset, op.size,
                                    op.metadata, kNeedsSystemScope, kAttachSignal});
      }
    }
    pinned_copy_ops.clear();
  }

  if (!staging_copy_ops.empty()) {
    if (!ShaderCopyBufferBatchRaw(staging_copy_ops)) {
      release_pinned_buffers();
      gpu().releaseGpuMemoryFence();
      gpu().Barriers().ReleaseHeldSignals(held_mark);
      gpu().command()->ReleasePinnedMemory();
      return false;
    }
  }
  // The shader fallback has waited on any SDMA chunks submitted before the failure
  gpu().Barriers().ReleaseHeldSignals(held_mark);

  release_pinned_buffers();
  return true;
}

// ================================================================================================
bool KernelBlitManager::ReadBufferBatch(const std::vector<amd::BatchReadMemoryOp>& read_ops) const {
  struct StagingReadBack {
    address staging;
    address dst;
    size_t size;
  };

  std::vector<amd::BatchCopyOp> pinned_copy_ops;
  std::vector<BufferState> pinned_buffers;
  std::vector<BatchRawCopyOp> staging_copy_ops;
  std::vector<StagingReadBack> staging_read_backs;
  size_t staging_batch_size = 0;
  auto release_pinned_buffers = [this, &pinned_buffers]() {
    for (BufferState& buffer : pinned_buffers) {
      releaseBuffer(buffer);
    }
    pinned_buffers.clear();
  };

  for (const amd::BatchReadMemoryOp& op : read_ops) {
    Memory* src_memory = dev().getRocMemory(op.src_memory);
    if (src_memory == nullptr) {
      LogError("KernelBlitManager::ReadBufferBatch: Invalid source memory!");
      release_pinned_buffers();
      gpu().releaseGpuMemoryFence();
      gpu().command()->ReleasePinnedMemory();
      return false;
    }

    address dst_addr = reinterpret_cast<address>(op.dst_host);
    size_t copy_offset = 0;
    size_t remaining_size = op.size;
    bool first_transfer = true;

    while (remaining_size > 0) {
      const size_t max_staging_size = std::min(remaining_size, StagingXferSize);
      if ((staging_batch_size + max_staging_size) > StagingXferSize) {
        if (!ShaderCopyBufferBatchRaw(staging_copy_ops)) {
          release_pinned_buffers();
          gpu().releaseGpuMemoryFence();
          gpu().command()->ReleasePinnedMemory();
          return false;
        }
        gpu().Barriers().WaitCurrent();
        for (const StagingReadBack& read_back : staging_read_backs) {
          memcpy(read_back.dst, read_back.staging, read_back.size);
        }
        staging_copy_ops.clear();
        staging_read_backs.clear();
        staging_batch_size = 0;
      }

      BufferState buffer_state = {0};
      getBuffer(static_cast<const_address>(dst_addr + copy_offset), remaining_size, true,
                first_transfer, buffer_state);
      const size_t copy_size = buffer_state.copySize_;
      if (buffer_state.buffer_ == 0 || copy_size == 0) {
        LogWarning("KernelBlitManager::ReadBufferBatch: Buffer creation failed!");
        release_pinned_buffers();
        gpu().releaseGpuMemoryFence();
        gpu().command()->ReleasePinnedMemory();
        return false;
      }

      if (buffer_state.pinnedMem_ != nullptr) {
        Memory* pinned_memory = dev().getRocMemory(buffer_state.pinnedMem_);
        const size_t pinned_offset = buffer_state.buffer_ - pinned_memory->getDeviceMemory();
        pinned_copy_ops.emplace_back(op.src_memory, buffer_state.pinnedMem_,
                                     op.src_offset + copy_offset, pinned_offset, copy_size,
                                     op.metadata);
        pinned_buffers.push_back(buffer_state);
      } else {
        staging_copy_ops.push_back({src_memory->getDeviceMemory() + op.src_offset + copy_offset,
                                    buffer_state.buffer_, copy_size, op.metadata, true, true});
        staging_read_backs.push_back({buffer_state.buffer_, dst_addr + copy_offset, copy_size});
        staging_batch_size += copy_size;
      }

      copy_offset += copy_size;
      remaining_size -= copy_size;
      first_transfer = false;
    }
  }

  const size_t held_mark = gpu().Barriers().HeldSignalCount();
  if (!pinned_copy_ops.empty()) {
    constexpr bool kSkipCpuWait = true;
    gpu().releaseGpuMemoryFence(kSkipCpuWait);
    if (!submitCopyBatch(pinned_copy_ops)) {
      LogWarning(
          "KernelBlitManager::ReadBufferBatch: SDMA batch copy failed, falling back to shader "
          "copy");
      // The shader writes to pinned application memory that the host
      // reads once this command completes, so it needs a system scope release.
      constexpr bool kNeedsSystemScope = true;
      constexpr bool kAttachSignal = true;
      for (const amd::BatchCopyOp& op : pinned_copy_ops) {
        Memory* src_memory = dev().getRocMemory(op.srcMemory);
        Memory* dst_memory = dev().getRocMemory(op.dstMemory);
        staging_copy_ops.push_back({src_memory->getDeviceMemory() + op.srcOffset,
                                    dst_memory->getDeviceMemory() + op.dstOffset, op.size,
                                    op.metadata, kNeedsSystemScope, kAttachSignal});
      }
    }
    pinned_copy_ops.clear();
  }

  if (!staging_copy_ops.empty()) {
    if (!ShaderCopyBufferBatchRaw(staging_copy_ops)) {
      release_pinned_buffers();
      gpu().releaseGpuMemoryFence();
      gpu().Barriers().ReleaseHeldSignals(held_mark);
      gpu().command()->ReleasePinnedMemory();
      return false;
    }
    // Only staged ops need the host read-back; a pinned op writes straight into
    // the caller's buffer, so keep the copy asynchronous when the batch is all
    // pinned fallback ops.
    if (!staging_read_backs.empty()) {
      gpu().Barriers().WaitCurrent();
      for (const StagingReadBack& read_back : staging_read_backs) {
        memcpy(read_back.dst, read_back.staging, read_back.size);
      }
    }
  }
  // The shader fallback has waited on any SDMA chunks submitted before the failure
  gpu().Barriers().ReleaseHeldSignals(held_mark);

  release_pinned_buffers();
  return true;
}

// ================================================================================================
bool KernelBlitManager::useShaderSwapPath(const Memory& src, const Memory& dst, size_t srcOffset,
                                          size_t dstOffset, size_t size,
                                          const amd::CopyMetadata& metadata) const {
  const bool isSdmaPref =
      metadata.copyEnginePreference_ == amd::CopyMetadata::CopyEnginePreference::SDMA;
  const bool isBlitPref =
      metadata.copyEnginePreference_ == amd::CopyMetadata::CopyEnginePreference::BLIT;
  if (!dev().settings().sdma_swap_supported_) return true;  // no HW swap -> shader

  // SDMA COPY_LINEAR_SWAP requires 32 byte alignment, so use blit kernel in these cases
  constexpr uint64_t kSdmaSwapAlignment = 32;
  const uint64_t srcAddr = src.virtualAddress() + srcOffset;
  const uint64_t dstAddr = dst.virtualAddress() + dstOffset;
  if (((srcAddr | dstAddr) & (kSdmaSwapAlignment - 1)) != 0) return true;

  if (isSdmaPref) return false;                             // explicit CE  -> SDMA
  if (isBlitPref) return true;                              // explicit BLIT -> shader
  return size <= dev().settings().sdmaSwapThreshold_;        // else size-based
}

// ================================================================================================
bool KernelBlitManager::ShaderSwapBufferBatch(
    const std::vector<amd::BatchCopyOp>& copy_operations) const {
  std::scoped_lock transfer_operations_lock(lockXferOps_);

  constexpr uint32_t kMaxAlignment = 2 * sizeof(uint64_t);
  constexpr uint32_t kLocalWorkSize = 512;
  const uint32_t max_workgroups_per_copy = std::max<uint32_t>(
      dev().settings().limit_blit_wg_ / copy_operations.size(), 1);
  const size_t descriptor_bytes =
      copy_operations.size() * sizeof(CopyBufferBatchDescriptor);
  void* descriptor_buffer = gpu().allocKernArg(descriptor_bytes, kCBAlignment);
  CopyBufferBatchDescriptor* descriptors =
      static_cast<CopyBufferBatchDescriptor*>(descriptor_buffer);
  size_t descriptor_index = 0;
  uint64_t max_aligned_element_count = 0;
  bool needs_system_scope = false;
  bool attach_signal = false;

  for (const auto& copy_operation : copy_operations) {
    device::Memory* source_device_memory =
        copy_operation.srcMemory->getDeviceMemory(
            *copy_operation.srcMemory->getContext().devices()[0]);
    device::Memory* destination_device_memory =
        copy_operation.dstMemory->getDeviceMemory(
            *copy_operation.dstMemory->getContext().devices()[0]);

    const uint64_t source_address =
        source_device_memory->virtualAddress() + copy_operation.srcOffset;
    const uint64_t destination_address =
        destination_device_memory->virtualAddress() + copy_operation.dstOffset;

    // Overlapping src/dst within one swap op is UB (same contract as the SDMA swap).
    assert((source_address + copy_operation.size <= destination_address ||
            destination_address + copy_operation.size <= source_address) &&
           "ShaderSwapBufferBatch: src and dst ranges must not overlap");

    const bool source_svm_atomics =
        (source_device_memory->owner()->getMemFlags() & CL_MEM_SVM_ATOMICS) != 0;
    const bool destination_svm_atomics =
        (destination_device_memory->owner()->getMemFlags() & CL_MEM_SVM_ATOMICS) != 0;
    needs_system_scope |=
        (!source_svm_atomics && source_device_memory->isHostMemDirectAccess()) ||
        (!destination_svm_atomics && destination_device_memory->isHostMemDirectAccess()) ||
        !copy_operation.metadata.isAsync_;
    attach_signal |= !copy_operation.metadata.isAsync_;
    // Use the largest power-of-two element width (<= kMaxAlignment) that divides
    // both endpoints.
    const uint64_t combined_alignment = source_address | destination_address;
    const uint32_t aligned_element_size = static_cast<uint32_t>(std::min<uint64_t>(
        combined_alignment & (~combined_alignment + 1), kMaxAlignment));
    const uint64_t aligned_element_count =
        copy_operation.size / aligned_element_size;
    const uint32_t trailing_byte_count =
        copy_operation.size % aligned_element_size;
    max_aligned_element_count =
        std::max(max_aligned_element_count, aligned_element_count);

    descriptors[descriptor_index++] = {
        source_address, destination_address, aligned_element_count,
        aligned_element_size, trailing_byte_count};
  }

  uint32_t workgroup_count = static_cast<uint32_t>(
      std::min<uint64_t>(max_workgroups_per_copy,
                         amd::alignUp(max_aligned_element_count,
                                      static_cast<uint64_t>(kLocalWorkSize)) /
                             kLocalWorkSize));
  workgroup_count = std::max<uint32_t>(workgroup_count, 1);
  const uint32_t copy_stride = workgroup_count * kLocalWorkSize;

  amd::Kernel* const kernel = kernels_[BlitSwapBufferBatch];
  constexpr bool kDirectVa = true;
  setArgument(kernel, 0, sizeof(cl_mem), descriptor_buffer, 0, nullptr,
              kDirectVa);

  setArgument(kernel, 1, sizeof(kLocalWorkSize), &kLocalWorkSize);
  setArgument(kernel, 2, sizeof(copy_stride), &copy_stride);

  size_t global_work_size[2] = {copy_stride, copy_operations.size()};
  size_t local_work_size[2] = {kLocalWorkSize, 1};
  amd::NDRangeContainer nd_range(2, nullptr, global_work_size, local_work_size);

  address parameters = captureArguments(kernel);
  if (needs_system_scope) {
    gpu().addSystemScope();
  }
  bool submit_result =
      gpu().submitKernelInternal(nd_range, *kernel, parameters, nullptr, 0,
                                 nullptr, nullptr, attach_signal);
  releaseArguments(parameters);

  return submit_result;
}

// ================================================================================================
bool KernelBlitManager::copyBufferBatch(const std::vector<amd::BatchCopyOp>& copyOps) const {
  if (copyOps.empty()) {
    return true;
  }

  //If there is intra-device copies, SDMA copies can overlap
  const bool kSkipCpuWait = true;
  gpu().releaseGpuMemoryFence(kSkipCpuWait);

  // Partition into intra-device (kernel blit) and inter-device (DMA batch) groups.
  std::vector<amd::BatchCopyOp> d2dCopyOps;
  std::vector<amd::BatchCopyOp> p2pCopyOps;
  std::vector<amd::BatchCopyOp> swapShaderOps;
  bool hasWait = false;

  for (const auto& op : copyOps) {
    device::Memory* srcDevMem = op.srcMemory->getDeviceMemory(
        *op.srcMemory->getContext().devices()[0]);
    device::Memory* dstDevMem = op.dstMemory->getDeviceMemory(
        *op.dstMemory->getContext().devices()[0]);

    if (srcDevMem == nullptr || dstDevMem == nullptr) {
      LogError("KernelBlitManager::copyBufferBatch: Invalid memory objects!");
      return false;
    }

    const Memory& srcMem = gpuMem(*srcDevMem);
    const Memory& dstMem = gpuMem(*dstDevMem);
    bool isSwapOp = op.metadata.copyOpType_ == amd::CopyMetadata::kCopyOpSwap;
    bool isLinearOp = op.metadata.copyOpType_ == amd::CopyMetadata::kCopyOpLinear;

    // ShaderSwapBufferBatch takes the small swaps; ShaderCopyBufferBatch only describes
    // linear copies. Neither describes a wait/signal. Large HW-supported swaps, ops with a
    // wait/signal, and everything else route through DMA.
    const bool useShaderSwap = isSwapOp && !op.hasWaitSignal() &&
        useShaderSwapPath(srcMem, dstMem, op.srcOffset, op.dstOffset, op.size, op.metadata);
    const bool useShaderCopyPath = !useShaderSwap && isLinearOp && !op.hasWaitSignal() &&
        useShaderCopyBufferPath(srcMem, dstMem, op.size, op.metadata);

    // Size each vector once on first use, so the one a batch doesn't use is never allocated.
    auto& dst_ops =
        useShaderSwap ? swapShaderOps : (useShaderCopyPath ? d2dCopyOps : p2pCopyOps);
    if (dst_ops.capacity() == 0) {
      dst_ops.reserve(copyOps.size());
    }
    dst_ops.push_back(op);
    if (!useShaderCopyPath && !useShaderSwap) {
      hasWait |= op.wait.function != 0;
    }
  }

  // Dispatches the shader copies, one dispatch per copy size.
  const auto dispatchShaderCopies = [&]() {
    std::map<size_t, std::vector<amd::BatchCopyOp>, std::greater<size_t>> d2d_copy_ops_by_size;
    {
      // Count per size first so each group is allocated once instead of regrown.
      std::map<size_t, size_t, std::greater<size_t>> size_counts;
      for (const auto& op : d2dCopyOps) {
        ++size_counts[op.size];
      }
      for (const auto& [size, n] : size_counts) {
        d2d_copy_ops_by_size[size].reserve(n);
      }
    }
    for (const auto& op : d2dCopyOps) {
      d2d_copy_ops_by_size[op.size].push_back(op);
    }
    for (const auto& copy_ops_by_size_entry : d2d_copy_ops_by_size) {
      if (!ShaderCopyBufferBatch(copy_ops_by_size_entry.second)) {
        LogError(
            "KernelBlitManager::ShaderCopyBufferBatch: Intra-device batch "
            "copy failed!");
        return false;
      }
    }
    return true;
  };

  // Dispatches the shader swaps, one dispatch per swap size.
  const auto dispatchShaderSwaps = [&]() {
    std::map<size_t, std::vector<amd::BatchCopyOp>, std::greater<size_t>> swap_ops_by_size;
    for (const auto& op : swapShaderOps) {
      swap_ops_by_size[op.size].push_back(op);
    }
    for (const auto& swap_ops_by_size_entry : swap_ops_by_size) {
      if (!ShaderSwapBufferBatch(swap_ops_by_size_entry.second)) {
        LogError("KernelBlitManager::ShaderSwapBufferBatch: Intra-device batch swap failed!");
        return false;
      }
    }
    return true;
  };

  // A wait may depend on a lower-index shader dispatch, so the shader copies and swaps of a
  // batch with waits go first, as ordinary dispatches, and the SDMA ops follow them.
  const bool shaderFirst = hasWait && (!d2dCopyOps.empty() || !swapShaderOps.empty());
  if (shaderFirst) {
    if (!dispatchShaderCopies() || !dispatchShaderSwaps()) {
      return false;
    }
    d2dCopyOps.clear();
    swapShaderOps.clear();
    // Publish the shader writes and give the SDMA ops a signal to wait on.
    gpu().releaseGpuMemoryFence(kSkipCpuWait);
  }

  // Capture prior wait events and signal before the SDMA submission.
  std::vector<hsa_signal_t> priorWaitEvents =
      gpu().Barriers().WaitingSignal(HwQueueEngine::Unknown);
  ProfilingSignal* priorSignal = gpu().Barriers().GetLastSignal();
  // Held until the command's final barrier so the batch's own signals can't rearm it.
  if (priorSignal != nullptr) {
    gpu().Barriers().HoldSignal(priorSignal);
  }

  // Dispatch inter-device/pagelocked read/write batch first so SDMA engines start early.
  // The batch uses a single completion signal tracked at current_id_.
  std::vector<ProfilingSignal*> batchSignals;
  ProfilingSignal* lastBatchSignal = nullptr;
  if (!p2pCopyOps.empty()) {
    // Always pass prior wait events to maintain stream ordering for the batch.
    if (!submitCopyBatch(p2pCopyOps, &priorWaitEvents, &batchSignals)) {
      // Shader copy is linear only and can't wait/signal; fail the batch otherwise.
      bool hasNonLinear = false;
      for (const auto& op : p2pCopyOps) {
        if (op.metadata.copyOpType_ != amd::CopyMetadata::kCopyOpLinear || op.hasWaitSignal()) {
          hasNonLinear = true;
          break;
        }
      }
      if (hasNonLinear) {
        LogError(
            "KernelBlitManager::copyBufferBatch: SDMA batch with swap/indirect or "
            "wait/signal ops failed");
        return false;
      }
      LogWarning(
          "KernelBlitManager::copyBufferBatch: Batch copy failed, falling back to copyBuffer");
      d2dCopyOps.insert(d2dCopyOps.end(), p2pCopyOps.begin(), p2pCopyOps.end());
    } else {
      // Save the last batch signal (at current_id_) before intra copies might advance it.
      lastBatchSignal = gpu().Barriers().GetLastSignal();
    }
  }

  bool intraOk = true;
  // Dispatch intra-device copies and shader swaps for overlap with SDMA.
  // Set engine to Compute so WaitingSignal(Compute) inside copyBuffer does not
  // see an engine switch and does not add the batch's current_id_ as a dependency.
  if (!d2dCopyOps.empty() || !swapShaderOps.empty()) {
    gpu().Barriers().SetActiveEngine(HwQueueEngine::Compute);
    // Re-add priorSignal as external so intra copies depend on prior stream operations.
    if (priorSignal != nullptr) {
      gpu().Barriers().AddExternalSignal(priorSignal);
    }

    intraOk = dispatchShaderCopies() && dispatchShaderSwaps();

    // Track non-Compute intra signals as external so the final barrier
    // synchronizes the compute stream with them.
    // Compute signals are implicitly ordered on the same AQL queue.
    ProfilingSignal* sig = gpu().Barriers().GetLastSignal();
    if (intraOk && sig != nullptr && sig->engine_ != HwQueueEngine::Compute) {
      gpu().Barriers().AddExternalSignal(sig);
    }
  }

  // Re-add batch SDMA signals as external for the final barrier.
  // batchSignals has all-but-last (they're not at current_id_).
  for (auto* sig : batchSignals) {
    gpu().Barriers().AddExternalSignal(sig);
  }
  // The last batch signal was at current_id_ after the batch. If intra copies
  // advanced current_id_ past it, add it as external so the barrier picks it up.
  // Check against GetLastSignal to avoid adding a duplicate of current_id_.
  // After a failed intra copy the engine is Compute, which hides it at current_id_ too.
  if (lastBatchSignal != nullptr &&
      (!intraOk || lastBatchSignal != gpu().Barriers().GetLastSignal())) {
    gpu().Barriers().AddExternalSignal(lastBatchSignal);
  }

  return intraOk;
}

// ================================================================================================
bool KernelBlitManager::copyBuffer(device::Memory& srcMemory, device::Memory& dstMemory,
                                   const amd::Coord3D& srcOrigin, const amd::Coord3D& dstOrigin,
                                   const amd::Coord3D& sizeIn, bool entire,
                                   amd::CopyMetadata copyMetadata) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;
  uint32_t blitWg = dev().settings().limit_blit_wg_;

  const Memory& srcRocMemory = gpuMem(srcMemory);
  const Memory& dstRocMemory = gpuMem(dstMemory);
  const bool requireSDMA =
      copyMetadata.copyEnginePreference_ == amd::CopyMetadata::CopyEnginePreference::SDMA;
  bool useLimitedP2pBlitWg = false;
  const bool useShaderCopyBuffer =
      useShaderCopyBufferPath(srcRocMemory, dstRocMemory, sizeIn[0], copyMetadata,
                              &useLimitedP2pBlitWg);
  const bool useShaderCopyPath =
      !requireSDMA && (setup_.disableHwlCopyBuffer_ || useShaderCopyBuffer);
  if (useLimitedP2pBlitWg) {
    constexpr uint32_t kLimitWgForKernelP2p = 16;
    blitWg = kLimitWgForKernelP2p;
  }

  if (!useShaderCopyPath) {
    if (amd::IS_HIP) {
      // Update the command type for ROC profiler
      if (srcMemory.isHostMemDirectAccess()) {
        gpu().SetCopyCommandType(CL_COMMAND_WRITE_BUFFER);
      }
      if (dstMemory.isHostMemDirectAccess()) {
        gpu().SetCopyCommandType(CL_COMMAND_READ_BUFFER);
      }
    }
    result = DmaBlitManager::copyBuffer(srcMemory, dstMemory, srcOrigin, dstOrigin, sizeIn, entire,
                                        copyMetadata);
  }

  if (!result) {
    if (requireSDMA) {
      LogError("SDMA copy failed and shader fallback is not permitted");
    } else if (DEBUG_CLR_DISABLE_FALLBACK) {
      guarantee(false, "DMA copy failed and fallback path is disabled");
    } else {
      // Check CL_MEM_SVM_ATOMICS flag to see if we used system_coarse_segment_
      auto memFlags = srcMemory.owner()->getMemFlags();
      bool srcSvmAtomics = (memFlags & CL_MEM_SVM_ATOMICS) != 0;
      if ((!srcSvmAtomics && srcMemory.isHostMemDirectAccess()) || (!copyMetadata.isAsync_)) {
        // Flush caches for coherency as the MTYPE of the src buffer is
        // non-coherent(ie read it again from memory).
        // For device to device copy(intra device), we dont need a flush.
        // If the source is host memory and the copy is blocking(aka memory need
        // to be coherent), then add system scope. For non blocking rely on the release
        // scope issued by synchronization packet.
        gpu().addSystemScope();
      }
      const uint64_t localAgent = dev().getBackendDevice().handle;
      const bool localCopy = !srcMemory.isHostMemDirectAccess() &&
                             !dstMemory.isHostMemDirectAccess() &&
                             srcRocMemory.getOwningAgent().handle == localAgent &&
                             dstRocMemory.getOwningAgent().handle == localAgent;
      result = shaderCopyBuffer(reinterpret_cast<address>(dstMemory.virtualAddress()),
                                reinterpret_cast<address>(srcMemory.virtualAddress()), dstOrigin,
                                srcOrigin, sizeIn, entire, blitWg, copyMetadata,
                                !copyMetadata.isAsync_, localCopy);
    }
  }

  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::fillImage(device::Memory& memory, const void* pattern,
                                  const amd::Coord3D& origin, const amd::Coord3D& size,
                                  bool entire) const {
  guarantee((dev().info().imageSupport_ != false), "Image not supported on this device");

  std::scoped_lock k(lockXferOps_);
  bool result = false;
  constexpr size_t kFillImageThreshold = 256 * 256;

  // Use host fill if memory has direct access and image is small
  if (setup_.disableFillImage_ || (gpuMem(memory).isHostMemDirectAccess() &&
                                   (size.c[0] * size.c[1] * size.c[2]) <= kFillImageThreshold)) {
    // Stall GPU before CPU access
    gpu().releaseGpuMemoryFence();
    result = HostBlitManager::fillImage(memory, pattern, origin, size, entire);
    synchronize();
    return result;
  }

  uint fillType;
  size_t dim = 0;
  size_t globalWorkOffset[3] = {0, 0, 0};
  size_t globalWorkSize[3];
  size_t localWorkSize[3];
  Memory* memView = &gpuMem(memory);
  amd::Image* image = static_cast<amd::Image*>(memory.owner());
  amd::Image::Format newFormat(image->getImageFormat());
  bool swapLayer =
      (image->getType() == CL_MEM_OBJECT_IMAGE1D_ARRAY) && (dev().isa().versionMajor() >= 10);

  // Program the kernels workload depending on the fill dimensions
  fillType = FillImage;
  dim = 3;

  void* newpattern = const_cast<void*>(pattern);
  uint32_t iFillColor[4];

  bool rejected = false;

  // For depth, we need to create a view
  if (newFormat.image_channel_order == CL_sRGBA) {
    // Find unsupported data type
    for (uint i = 0; i < RejectedFormatDataTotal; ++i) {
      if (RejectedData[i].clOldType_ == newFormat.image_channel_data_type) {
        newFormat.image_channel_data_type = RejectedData[i].clNewType_;
        rejected = true;
        break;
      }
    }

    if (newFormat.image_channel_order == CL_sRGBA) {
      // Converting a linear RGB floating-point color value to a 8-bit unsigned integer sRGB value
      // because hw is not support write_imagef for sRGB.
      float* fColor = static_cast<float*>(newpattern);
      iFillColor[0] = sRGBmap(fColor[0]);
      iFillColor[1] = sRGBmap(fColor[1]);
      iFillColor[2] = sRGBmap(fColor[2]);
      iFillColor[3] = (uint32_t)(fColor[3] * 255.0f);
      newpattern = static_cast<void*>(&iFillColor[0]);
      for (uint i = 0; i < RejectedFormatChannelTotal; ++i) {
        if (RejectedOrder[i].clOldType_ == newFormat.image_channel_order) {
          newFormat.image_channel_order = RejectedOrder[i].clNewType_;
          rejected = true;
          break;
        }
      }
    }
  }
  // If the image format was rejected, then attempt to create a view
  if (rejected) {
    memView = createView(gpuMem(memory), newFormat, CL_MEM_WRITE_ONLY);
    if (memView != nullptr) {
      rejected = false;
    }
  }

  if (rejected) {
    return DmaBlitManager::fillImage(memory, pattern, origin, size, entire);
  }

  // Perform workload split to allow multiple operations in a single thread
  globalWorkSize[0] = (size[0] + TransferSplitSize - 1) / TransferSplitSize;
  // Find the current blit type
  if (image->getDims() == 1) {
    globalWorkSize[0] = amd::alignUp(globalWorkSize[0], 256);
    globalWorkSize[1] = amd::alignUp(size[1], 1);
    globalWorkSize[2] = amd::alignUp(size[2], 1);
    localWorkSize[0] = 256;
    localWorkSize[1] = localWorkSize[2] = 1;
  } else if (image->getDims() == 2) {
    globalWorkSize[0] = amd::alignUp(globalWorkSize[0], 16);
    globalWorkSize[1] = amd::alignUp(size[1], 16);
    globalWorkSize[2] = amd::alignUp(size[2], 1);
    localWorkSize[0] = localWorkSize[1] = 16;
    localWorkSize[2] = 1;
    // Swap the Y and Z components, apparently gfx10 HW expects
    // layer in Z
    if (swapLayer) {
      globalWorkSize[2] = globalWorkSize[1];
      globalWorkSize[1] = 1;
      localWorkSize[2] = localWorkSize[1];
      localWorkSize[1] = 1;
    }
  } else {
    globalWorkSize[0] = amd::alignUp(globalWorkSize[0], 8);
    globalWorkSize[1] = amd::alignUp(size[1], 8);
    globalWorkSize[2] = amd::alignUp(size[2], 4);
    localWorkSize[0] = localWorkSize[1] = 8;
    localWorkSize[2] = 4;
  }

  // Program kernels arguments for the blit operation
  cl_mem mem = as_cl<amd::Memory>(memView->owner());
  setArgument(kernels_[fillType], 0, sizeof(cl_mem), &mem);
  setArgument(kernels_[fillType], 1, sizeof(float[4]), newpattern);
  setArgument(kernels_[fillType], 2, sizeof(int32_t[4]), newpattern);
  setArgument(kernels_[fillType], 3, sizeof(uint32_t[4]), newpattern);

  int32_t fillOrigin[4] = {(int32_t)origin[0], (int32_t)origin[1], (int32_t)origin[2], 0};
  int32_t fillSize[4] = {(int32_t)size[0], (int32_t)size[1], (int32_t)size[2], 0};
  if (swapLayer) {
    fillOrigin[2] = fillOrigin[1];
    fillOrigin[1] = 0;
    fillSize[2] = fillSize[1];
    fillSize[1] = 1;
  }
  setArgument(kernels_[fillType], 4, sizeof(fillOrigin), fillOrigin);
  setArgument(kernels_[fillType], 5, sizeof(fillSize), fillSize);

  // Find the type of image
  uint32_t type = 0;
  switch (newFormat.image_channel_data_type) {
    case CL_SNORM_INT8:
    case CL_SNORM_INT16:
    case CL_UNORM_INT8:
    case CL_UNORM_INT16:
    case CL_UNORM_SHORT_565:
    case CL_UNORM_SHORT_555:
    case CL_UNORM_INT_101010:
    case CL_HALF_FLOAT:
    case CL_FLOAT:
      type = 0;
      break;
    case CL_SIGNED_INT8:
    case CL_SIGNED_INT16:
    case CL_SIGNED_INT32:
      type = 1;
      break;
    case CL_UNSIGNED_INT8:
    case CL_UNSIGNED_INT16:
    case CL_UNSIGNED_INT32:
      type = 2;
      break;
  }
  setArgument(kernels_[fillType], 6, sizeof(type), &type);

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(dim, globalWorkOffset, globalWorkSize, localWorkSize);

  // Execute the blit
  address parameters = captureArguments(kernels_[fillType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[fillType], parameters, nullptr);
  releaseArguments(parameters);

  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::streamOpsUpdate(uint blitType, device::Memory& memory, uint64_t value,
                                        size_t offset, size_t sizeBytes) const {
  assert(blitType == StreamOpsWrite || blitType == StreamOpsIncrement ||
         blitType == StreamOpsDecrement);
  std::scoped_lock k(lockXferOps_);
  bool result = false;
  size_t dim = 1;
  size_t globalWorkOffset[1] = {0};
  size_t globalWorkSize[1] = {1};
  size_t localWorkSize[1] = {1};
  // Program kernels arguments for the write operation
  cl_mem mem = as_cl<amd::Memory>(memory.owner());
  bool is32BitWrite = (sizeBytes == sizeof(uint32_t)) ? true : false;
  // Program kernels arguments for the write operation
  if (is32BitWrite) {
    setArgument(kernels_[blitType], 0, sizeof(cl_mem), &mem, offset);
    setArgument(kernels_[blitType], 1, sizeof(cl_mem), nullptr);
    setArgument(kernels_[blitType], 2, sizeof(uint32_t), &value);
  } else {
    setArgument(kernels_[blitType], 0, sizeof(cl_mem), nullptr);
    setArgument(kernels_[blitType], 1, sizeof(cl_mem), &mem, offset);
    setArgument(kernels_[blitType], 2, sizeof(uint64_t), &value);
  }
  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(dim, globalWorkOffset, globalWorkSize, localWorkSize);
  // Execute the blit
  address parameters = captureArguments(kernels_[blitType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[blitType], parameters, nullptr);
  releaseArguments(parameters);
  synchronize();
  return result;
}

// ================================================================================================
bool KernelBlitManager::streamOpsWrite(device::Memory& memory, uint64_t value, size_t offset,
                                       size_t sizeBytes) const {
  return streamOpsUpdate(StreamOpsWrite, memory, value, offset, sizeBytes);
}

// ================================================================================================
bool KernelBlitManager::streamOpsIncrement(device::Memory& memory, uint64_t value, size_t offset,
                                           size_t sizeBytes) const {
  return streamOpsUpdate(StreamOpsIncrement, memory, value, offset, sizeBytes);
}

// ================================================================================================
bool KernelBlitManager::streamOpsDecrement(device::Memory& memory, uint64_t value, size_t offset,
                                           size_t sizeBytes) const {
  return streamOpsUpdate(StreamOpsDecrement, memory, value, offset, sizeBytes);
}

// ================================================================================================
bool KernelBlitManager::streamOpsWait(device::Memory& memory, uint64_t value, size_t offset,
                                      size_t sizeBytes, uint64_t flags, uint64_t mask) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;
  uint blitType = StreamOpsWait;
  size_t dim = 1;

  size_t globalWorkOffset[1] = {0};
  size_t globalWorkSize[1] = {1};
  size_t localWorkSize[1] = {1};

  // Program kernels arguments for the wait operation
  cl_mem mem = as_cl<amd::Memory>(memory.owner());
  bool is32BitWait = (sizeBytes == sizeof(uint32_t)) ? true : false;
  // Program kernels arguments for the wait operation
  if (is32BitWait) {
    setArgument(kernels_[blitType], 0, sizeof(cl_mem), &mem, offset);
    setArgument(kernels_[blitType], 1, sizeof(cl_mem), nullptr);
    setArgument(kernels_[blitType], 2, sizeof(uint32_t), &value);
    setArgument(kernels_[blitType], 3, sizeof(uint32_t), &flags);
    setArgument(kernels_[blitType], 4, sizeof(uint32_t), &mask);
  } else {
    setArgument(kernels_[blitType], 0, sizeof(cl_mem), nullptr);
    setArgument(kernels_[blitType], 1, sizeof(cl_mem), &mem, offset);
    setArgument(kernels_[blitType], 2, sizeof(uint64_t), &value);
    setArgument(kernels_[blitType], 3, sizeof(uint64_t), &flags);
    setArgument(kernels_[blitType], 4, sizeof(uint64_t), &mask);
  }

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(dim, globalWorkOffset, globalWorkSize, localWorkSize);

  // Execute the blit
  address parameters = captureArguments(kernels_[blitType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[blitType], parameters, nullptr);
  releaseArguments(parameters);
  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::batchMemOps(const void* paramArray, size_t paramSize,
                                    uint32_t count) const {
  std::scoped_lock k(lockXferOps_);
  bool result = false;
  uint blitType = BatchMemOp;
  size_t dim = 1;

  size_t globalWorkOffset[1] = {0};
  // Launch a single work-item; the kernel loops over all ops sequentially.
  // CUDA spec: ops execute in array order — globalWorkSize=1 enforces this.
  size_t globalWorkSize[1] = {1};
  size_t localWorkSize[1] = {1};

  // During graph packet capture, allocate from the graph's stable kernarg pool so the
  // address baked into the captured AQL packet remains valid on re-launch.
  constexpr bool kDirectVa = true;
  bool isGraphPktCapturing =
      gpu().command() != nullptr && gpu().command()->getPktCapturingState();
  auto constBuf = isGraphPktCapturing
      ? gpu().command()->getGraphKernArg(count * paramSize, kCBAlignment, dev().index())
      : gpu().allocKernArg(count * paramSize, kCBAlignment);
  if (constBuf == nullptr) {
    LogError("Couldn't allocate batch memory operation arguments!");
    return false;
  }
  if (isGraphPktCapturing) {
    // Every launch of the graph reads these, so keep them out of the CPU cache of a host that
    // maps device memory write-back. An immediate submit keeps plain stores: the locked
    // operations that follow on its submit path would wait for non-temporal stores to drain.
    amd::nontemporalMemcpy(constBuf, paramArray, count * paramSize);
  } else {
    memcpy(constBuf, paramArray, (count * paramSize));
  }

  setArgument(kernels_[blitType], 0, sizeof(cl_mem), constBuf, 0, nullptr, kDirectVa);
  setArgument(kernels_[blitType], 1, sizeof(uint32_t), &count);

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(dim, globalWorkOffset, globalWorkSize, localWorkSize);

  // Execute the blit
  address parameters = captureArguments(kernels_[blitType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[blitType], parameters, nullptr);
  releaseArguments(parameters);
  synchronize();

  return result;
}

// ================================================================================================
bool KernelBlitManager::initHeap(device::Memory* heap_to_initialize, device::Memory* initial_blocks,
                                 uint heap_size, uint number_of_initial_blocks) const {
  bool result;
  // Clear memory to 0 for device library logic and set
  size_t globalWorkOffset[1] = {0};
  size_t globalWorkSize[1] = {256};
  size_t localWorkSize[1] = {256};

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(1, globalWorkOffset, globalWorkSize, localWorkSize);
  uint blitType = InitHeap;
  uint64_t management_heap_va = heap_to_initialize->virtualAddress();
  uint64_t initial_heap_va = 0;
  if (initial_blocks != nullptr) {
    initial_heap_va = initial_blocks->virtualAddress();
  }
  setArgument(kernels_[blitType], 0, sizeof(cl_ulong), &management_heap_va);
  setArgument(kernels_[blitType], 1, sizeof(cl_ulong), &initial_heap_va);
  setArgument(kernels_[blitType], 2, sizeof(uint), &heap_size);
  setArgument(kernels_[blitType], 3, sizeof(uint), &number_of_initial_blocks);
  address parameters = captureArguments(kernels_[blitType]);
  result = gpu().submitKernelInternal(ndrange, *kernels_[blitType], parameters, nullptr, 0, nullptr,
                                      nullptr, true);
  releaseArguments(parameters);
  gpu().Barriers().WaitCurrent();
  return result;
}

// ================================================================================================

amd::Memory* DmaBlitManager::pinHostMemory(const void* hostMem, size_t pinSize,
                                           size_t& partial) const {
  size_t pinAllocSize;
  const static bool SysMem = true;
  amd::Memory* amdMemory;

  // Align offset to 4K boundary
  char* tmpHost = const_cast<char*>(
      amd::alignDown(reinterpret_cast<const char*>(hostMem), PinnedMemoryAlignment));

  // Find the partial size for unaligned copy
  partial = reinterpret_cast<const char*>(hostMem) - tmpHost;

  // Recalculate pin memory size
  pinAllocSize = amd::alignUp(pinSize + partial, PinnedMemoryAlignment);

  amdMemory = new (*context_) amd::Buffer(*context_, CL_MEM_USE_HOST_PTR, pinAllocSize);
  amdMemory->setVirtualDevice(&gpu());
  if ((amdMemory != nullptr) && !amdMemory->create(tmpHost, SysMem)) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
             "Buffer create failed, Buffer: 0x%x \n", amdMemory);
    amdMemory->release();
    return nullptr;
  }

  // Get device memory for this virtual device
  // @note: This will force real memory pinning
  Memory* srcMemory = dev().getRocMemory(amdMemory);

  if (srcMemory == nullptr) {
    // Release all pinned memory and attempt pinning again
    srcMemory = dev().getRocMemory(amdMemory);
    if (srcMemory == nullptr) {
      // Release memory
      amdMemory->release();
      amdMemory = nullptr;
    }
  }

  return amdMemory;
}

Memory* KernelBlitManager::createView(const Memory& parent, cl_image_format format,
                                      cl_mem_flags flags) const {
  assert((parent.owner()->asBuffer() == nullptr) && "View supports images only");
  amd::Image* parentImage = static_cast<amd::Image*>(parent.owner());
  auto parent_dev_image = static_cast<Image*>(parentImage->getDeviceMemory(dev()));
  amd::Image* image = parent_dev_image->FindView(format);
  if (image == nullptr) {
    image = parentImage->createView(parent.owner()->getContext(), format, &gpu(), 0, flags, false,
                                    true);
    if (image == nullptr) {
      LogError("[OCL] Fail to allocate view of image object");
      return nullptr;
    }
    if (!parent_dev_image->AddView(image)) {
      // Another thread already added a view
      image->release();
      image = parent_dev_image->FindView(format);
    }
  }
  auto dev_image = static_cast<Image*>(image->getDeviceMemory(dev()));
  return dev_image;
}

address KernelBlitManager::captureArguments(const amd::Kernel* kernel) const {
  return kernel->parameters().values();
}

void KernelBlitManager::releaseArguments(address args) const {}

// ================================================================================================
bool KernelBlitManager::runScheduler(uint64_t vqVM, hsa_queue_t* schedulerQueue, uint threads,
                                     uint64_t aql_wrap) {
  size_t globalWorkOffset[1] = {0};
  size_t globalWorkSize[1] = {threads};
  size_t localWorkSize[1] = {1};

  amd::NDRangeContainer ndrange(1, globalWorkOffset, globalWorkSize, localWorkSize);

  auto* sp =
      reinterpret_cast<SchedulerParam*>(gpu().allocKernArg(sizeof(SchedulerParam), kCBAlignment));
  memset(sp, 0, sizeof(SchedulerParam));

  sp->kernarg_address = reinterpret_cast<uint64_t>(sp);
  sp->thread_counter = 0;
  sp->child_queue = reinterpret_cast<uint64_t>(schedulerQueue);
  sp->complete_signal = gpu().Barriers().ActiveSignal(kInitSignalValueOne, nullptr);
  sp->vqueue_header = vqVM;
  sp->parentAQL = aql_wrap;

  if (dev().info().maxEngineClockFrequency_ > 0) {
    sp->eng_clk = (1000 * 1024) / dev().info().maxEngineClockFrequency_;
  }

  if (!dev().info().pcie_atomics_) {
    // Use a device side global atomics to workaround the reliance of PCIe 3 atomics
    sp->write_index = Hsa::queue_load_write_index_relaxed(schedulerQueue);
  } else {
    sp->write_index = static_cast<uint64_t>(-1ULL);
  }

  constexpr bool kDirectVa = true;
  setArgument(kernels_[Scheduler], 0, sizeof(cl_mem), sp, 0, nullptr, kDirectVa);

  address parameters = captureArguments(kernels_[Scheduler]);

  if (!gpu().submitKernelInternal(ndrange, *kernels_[Scheduler], parameters, nullptr, 0, nullptr,
                                  &sp->scheduler_aql)) {
    return false;
  }
  releaseArguments(parameters);

#if defined(_WIN32)
  gpu().addSchedulerEvent(sp->complete_signal);
#endif  // _WIN32

  // Wait for the scheduler to finish all operations
  gpu().WaitCompleteSignal(sp->complete_signal);

  if (!dev().info().pcie_atomics_) {
    // @note: A wait shouldn't be really necessary, but the queue write_index may not get a proper
    // value without the wait for all previous commands (see the PCIE3 atomics workaround above).
    // The scheduler can enqueue extra commands, but the real queue write index didn't have any
    // progress. That leads to hangs and requires blocking. Then the wait causes problems
    // in DD mode with device enqueue and user events, because device enqueue is blocking below
    if (!WaitForSignal(sp->complete_signal)) {
      LogWarning("Failed schedulerSignal wait");
      return false;
    }
  }
  return true;
}

// ================================================================================================
bool KernelBlitManager::RunGwsInit(uint32_t value) const {
  std::scoped_lock k(lockXferOps_);

  if (dev().settings().gwsInitSupported_ == false) {
    LogError("GWS Init is not supported on this target");
    return false;
  }

  size_t globalWorkOffset[1] = {0};
  size_t globalWorkSize[1] = {1};
  size_t localWorkSize[1] = {1};

  // Program kernels arguments
  setArgument(kernels_[GwsInit], 0, sizeof(uint32_t), &value);

  // Create ND range object for the kernel's execution
  amd::NDRangeContainer ndrange(1, globalWorkOffset, globalWorkSize, localWorkSize);

  // Execute the blit
  address parameters = captureArguments(kernels_[GwsInit]);

  bool result = gpu().submitKernelInternal(ndrange, *kernels_[GwsInit], parameters, nullptr);

  releaseArguments(parameters);

  return result;
}

}  // namespace amd::roc
