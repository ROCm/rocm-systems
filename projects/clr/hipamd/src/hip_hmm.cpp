/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>
#include "hip_internal.hpp"
#include "hip_conversions.hpp"
#include "platform/context.hpp"
#include "platform/command.hpp"
#include "platform/memory.hpp"
#include "os/os.hpp"

namespace hip {

// Forward declaraiton of a function
hipError_t ihipMemPrefetchAsync(const void* dev_ptr, size_t count, hipMemLocation location,
                                hipStream_t stream);
hipError_t ihipMemPrefetchBatchAsync(void** dev_ptrs, size_t* sizes, size_t count,
                                     hipMemLocation* prefetch_locs, size_t* prefetch_loc_idxs,
                                     size_t num_prefetch_locs, unsigned long long flags,
                                     hipStream_t stream);
hipError_t ihipMemAdvise(const void* dev_ptr, size_t count, hipMemoryAdvise advice,
                         hipMemLocation location);

// Make sure HIP defines match ROCclr to avoid double conversion
static_assert(hipCpuDeviceId == amd::CpuDeviceId, "CPU device ID mismatch with ROCclr!");
static_assert(hipInvalidDeviceId == amd::InvalidDeviceId,
              "Invalid device ID mismatch with ROCclr!");

static_assert(static_cast<uint32_t>(hipMemAdviseSetReadMostly) == amd::MemoryAdvice::SetReadMostly,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemAdviseUnsetReadMostly) ==
                  amd::MemoryAdvice::UnsetReadMostly,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemAdviseSetPreferredLocation) ==
                  amd::MemoryAdvice::SetPreferredLocation,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemAdviseUnsetPreferredLocation) ==
                  amd::MemoryAdvice::UnsetPreferredLocation,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemAdviseSetAccessedBy) == amd::MemoryAdvice::SetAccessedBy,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemAdviseUnsetAccessedBy) ==
                  amd::MemoryAdvice::UnsetAccessedBy,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemAdviseSetCoarseGrain) ==
                  amd::MemoryAdvice::SetCoarseGrain,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemAdviseUnsetCoarseGrain) ==
                  amd::MemoryAdvice::UnsetCoarseGrain,
              "Enum mismatch with ROCclr!");

static_assert(static_cast<uint32_t>(hipMemRangeAttributeReadMostly) ==
                  amd::MemRangeAttribute::ReadMostly,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemRangeAttributePreferredLocation) ==
                  amd::MemRangeAttribute::PreferredLocation,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemRangeAttributeAccessedBy) ==
                  amd::MemRangeAttribute::AccessedBy,
              "Enum mismatch with ROCclr!");
static_assert(static_cast<uint32_t>(hipMemRangeAttributeLastPrefetchLocation) ==
                  amd::MemRangeAttribute::LastPrefetchLocation,
              "Enum mismatch with ROCclr!");

// ================================================================================================
static bool AllDevicesSupportPageableMemoryAccess() {
  for (const auto& hip_device : g_devices) {
    if (!hip_device->devices()[0]->info().hmmCpuMemoryAccessible_) {
      return false;
    }
  }
  return true;
}

// ================================================================================================
static bool AllDevicesSupportHmm() {
  for (const auto& hip_device : g_devices) {
    if (!hip_device->devices()[0]->info().hmmSupported_) {
      return false;
    }
  }
  return true;
}

// ================================================================================================
hipError_t hipMallocManaged(void** dev_ptr, size_t size, unsigned int flags) {
  HIP_INIT_API(hipMallocManaged, dev_ptr, size, flags);

  CHECK_STREAM_CAPTURE_SUPPORTED();

  if ((dev_ptr == nullptr) || (size == 0) ||
      ((flags != hipMemAttachGlobal) && (flags != hipMemAttachHost))) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  if (!hip::tls.capture_streams_.empty() || !g_captureStreams.empty()) {
    HIP_RETURN(hipErrorStreamCaptureUnsupported);
  }

  HIP_RETURN(ihipMallocManaged(dev_ptr, size, 0, 0), *dev_ptr);
}

// ================================================================================================
// Relaxed mode passes CHECK_STREAM_CAPTURE_SUPPORTED, but prefetch cannot be recorded into a graph.
static bool invalidateIfCapturing(hipStream_t stream) {
  getStreamPerThread(stream);
  if (stream == nullptr || stream == hipStreamLegacy || !hip::isValid(stream)) {
    return false;
  }
  auto* s = reinterpret_cast<hip::Stream*>(stream);
  if (s->GetCaptureStatus() == hipStreamCaptureStatusNone) {
    return false;
  }
  s->InvalidateCapture();
  return true;
}

// ================================================================================================
hipError_t hipMemPrefetchAsync(const void* dev_ptr, size_t count, int device, hipStream_t stream) {
  HIP_INIT_API(hipMemPrefetchAsync, dev_ptr, count, device, stream);
  CHECK_STREAM_DETACHED_API(stream);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  hipMemLocation location;
  if (device == hipCpuDeviceId) {
    location.type = hipMemLocationTypeHost;
    location.id = hipCpuDeviceId;
  } else {
    location.type = hipMemLocationTypeDevice;
    location.id = device;
  }
  HIP_RETURN(ihipMemPrefetchAsync(dev_ptr, count, location, stream));
}

// ================================================================================================
hipError_t hipMemPrefetchAsync_v2(const void* dev_ptr, size_t count, hipMemLocation location,
                                  unsigned int flags, hipStream_t stream) {
  HIP_INIT_API(hipMemPrefetchAsync_v2, dev_ptr, count, location, flags, stream);
  CHECK_STREAM_DETACHED_API(stream);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  if (flags != 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN(ihipMemPrefetchAsync(dev_ptr, count, location, stream));
}

// ================================================================================================
hipError_t hipMemPrefetchBatchAsync(void** dev_ptrs, size_t* sizes, size_t count,
                                    hipMemLocation* prefetch_locs, size_t* prefetch_loc_idxs,
                                    size_t num_prefetch_locs, unsigned long long flags,
                                    hipStream_t stream) {
  HIP_INIT_API(hipMemPrefetchBatchAsync, dev_ptrs, sizes, count, prefetch_locs, prefetch_loc_idxs,
               num_prefetch_locs, flags, stream);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  HIP_RETURN(ihipMemPrefetchBatchAsync(dev_ptrs, sizes, count, prefetch_locs, prefetch_loc_idxs,
                                       num_prefetch_locs, flags, stream));
}

// ================================================================================================
hipError_t ihipMemDiscardBatchAsync(void** dev_ptrs, size_t* sizes, size_t count,
                                   unsigned long long flags, hipStream_t stream) {
  // Validate input parameters
  if ((dev_ptrs == nullptr) || (sizes == nullptr)) {
    return hipErrorInvalidValue;
  }

  if (count == 0) {
    return hipErrorInvalidValue;
  }

  if ((flags != 0) || (stream == nullptr)) {
    return hipErrorInvalidValue;
  }

  // Validate each operation's arguments before checking device capability, so
  // that invalid arguments are reported as hipErrorInvalidValue regardless of
  // whether the device supports the discard feature. Otherwise a bad argument
  // would be masked by hipErrorNotSupported on platforms without HMM.
  for (size_t op_idx = 0; op_idx < count; op_idx++) {
    if (dev_ptrs[op_idx] == nullptr || sizes[op_idx] == 0) {
      return hipErrorInvalidValue;
    }
  }

  // Check that all devices support HMM (required for discard)
  if (!AllDevicesSupportHmm()) {
    return hipErrorNotSupported;
  }

  getStreamPerThread(stream);

  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    return hipErrorInvalidValue;
  }

  bool requires_pageable_support = false;
  amd::SvmDiscardBatchAsyncCommand* command = nullptr;
  {
    std::vector<void*> dev_ptrs_vec(count);
    std::vector<size_t> sizes_vec(count);

    // Batched memory object lookup with single lock acquisition
    std::vector<size_t> offsets;
    std::vector<amd::Memory*> mem_objs =
        getMemoryObjectBatch(hip::getCurrentDevice(), dev_ptrs, count, offsets);

    // Prepare each operation. Null pointers and zero sizes were already
    // rejected above, before the device-capability check.
    for (size_t op_idx = 0; op_idx < count; op_idx++) {
      void* dev_ptr = dev_ptrs[op_idx];
      size_t size = sizes[op_idx];

      amd::Memory* mem_obj = mem_objs[op_idx];
      size_t offset = offsets[op_idx];
      if (mem_obj != nullptr) {
        if (size > (mem_obj->getSize() - offset)) {
          return hipErrorInvalidValue;
        }
        const bool is_managed_memory =
            (mem_obj->getMemFlags() &
             (CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_ALLOC_HOST_PTR)) != 0;
        requires_pageable_support |= !is_managed_memory;
      } else {
        // System-allocated pointer — requires pageable memory access support
        requires_pageable_support = true;
      }

      dev_ptrs_vec[op_idx] = dev_ptr;
      sizes_vec[op_idx] = size;
    }

    if (requires_pageable_support && !AllDevicesSupportPageableMemoryAccess()) {
      return hipErrorInvalidValue;
    }

    command = new amd::SvmDiscardBatchAsyncCommand(*hip_stream, dev_ptrs_vec, sizes_vec);
  }

  if (command == nullptr) {
    return hipErrorOutOfMemory;
  }

  command->enqueue();
  command->release();

  return hipSuccess;
}

// ================================================================================================
hipError_t ihipMemDiscardAndPrefetchBatchAsync(void** dev_ptrs, size_t* sizes, size_t count,
                                               hipMemLocation* prefetch_locs,
                                               size_t* prefetch_loc_idxs,
                                               size_t num_prefetch_locs,
                                               unsigned long long flags, hipStream_t stream) {
  // Validate prefetch-specific parameters before enqueuing discard to ensure
  // all-or-nothing semantics (matching CUDA behavior).
  if ((prefetch_locs == nullptr) || (prefetch_loc_idxs == nullptr)) {
    return hipErrorInvalidValue;
  }

  if ((num_prefetch_locs == 0) || (num_prefetch_locs > count)) {
    return hipErrorInvalidValue;
  }

  if (prefetch_loc_idxs[0] != 0) {
    return hipErrorInvalidValue;
  }

  for (size_t idx = 0; idx < num_prefetch_locs; idx++) {
    if (prefetch_loc_idxs[idx] >= count) {
      return hipErrorInvalidValue;
    }
    if (idx > 0 && prefetch_loc_idxs[idx] <= prefetch_loc_idxs[idx - 1]) {
      return hipErrorInvalidValue;
    }
  }

  hipError_t err = ihipMemDiscardBatchAsync(dev_ptrs, sizes, count, flags, stream);
  if (err != hipSuccess) {
    return err;
  }
  return ihipMemPrefetchBatchAsync(dev_ptrs, sizes, count, prefetch_locs, prefetch_loc_idxs,
                                   num_prefetch_locs, flags, stream);
}

// ================================================================================================
hipError_t hipMemDiscardBatchAsync(void** dev_ptrs, size_t* sizes, size_t count,
                                   unsigned long long flags, hipStream_t stream) {
  HIP_INIT_API(hipMemDiscardBatchAsync, dev_ptrs, sizes, count, flags, stream);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  HIP_RETURN(ihipMemDiscardBatchAsync(dev_ptrs, sizes, count, flags, stream));
}

// ================================================================================================
hipError_t hipDrvMemDiscardBatchAsync(hipDeviceptr_t* dptrs, size_t* sizes, size_t count,
                                      unsigned long long flags, hipStream_t stream) {
  HIP_INIT_API(hipDrvMemDiscardBatchAsync, dptrs, sizes, count, flags, stream);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  HIP_RETURN(ihipMemDiscardBatchAsync(reinterpret_cast<void**>(dptrs), sizes, count, flags, stream));
}

// ================================================================================================
hipError_t hipMemDiscardAndPrefetchBatchAsync(void** dptrs, size_t* sizes, size_t count,
                                              hipMemLocation* prefetchLocs,
                                              size_t* prefetchLocIdxs,
                                              size_t numPrefetchLocs,
                                              unsigned long long flags, hipStream_t stream) {
  HIP_INIT_API(hipMemDiscardAndPrefetchBatchAsync, dptrs, sizes, count, prefetchLocs,
               prefetchLocIdxs, numPrefetchLocs, flags, stream);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  HIP_RETURN(ihipMemDiscardAndPrefetchBatchAsync(dptrs, sizes, count, prefetchLocs,
                                                 prefetchLocIdxs, numPrefetchLocs, flags,
                                                 stream));
}

// ================================================================================================
hipError_t hipDrvMemDiscardAndPrefetchBatchAsync(hipDeviceptr_t* dptrs, size_t* sizes, size_t count,
                                                 hipMemLocation* prefetchLocs,
                                                 size_t* prefetchLocIdxs,
                                                 size_t numPrefetchLocs,
                                                 unsigned long long flags, hipStream_t stream) {
  HIP_INIT_API(hipDrvMemDiscardAndPrefetchBatchAsync, dptrs, sizes, count, prefetchLocs,
               prefetchLocIdxs, numPrefetchLocs, flags, stream);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  HIP_RETURN(ihipMemDiscardAndPrefetchBatchAsync(reinterpret_cast<void**>(dptrs), sizes, count,
                                                 prefetchLocs, prefetchLocIdxs,
                                                 numPrefetchLocs, flags, stream));
}

// ================================================================================================
hipError_t hipMemAdvise(const void* dev_ptr, size_t count, hipMemoryAdvise advice, int device) {
  HIP_INIT_API(hipMemAdvise, dev_ptr, count, advice, device);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  hipMemLocation location;
  if (device == hipCpuDeviceId) {
    location.type = hipMemLocationTypeHost;
    location.id = hipCpuDeviceId;
  } else {
    location.type = hipMemLocationTypeDevice;
    location.id = device;
  }

  HIP_RETURN(ihipMemAdvise(dev_ptr, count, advice, location));
}

// ================================================================================================
hipError_t hipMemAdvise_v2(const void* dev_ptr, size_t count, hipMemoryAdvise advice,
                           hipMemLocation location) {
  HIP_INIT_API(hipMemAdvise_v2, dev_ptr, count, advice, location);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipMemAdvise(dev_ptr, count, advice, location));
}

// ================================================================================================
hipError_t hipMemRangeGetAttribute(void* data, size_t data_size, hipMemRangeAttribute attribute,
                                   const void* dev_ptr, size_t count) {
  HIP_INIT_API(hipMemRangeGetAttribute, data, data_size, attribute, dev_ptr, count);

  if ((data == nullptr) || (data_size == 0) || (dev_ptr == nullptr) || (count == 0)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  // Shouldn't matter for which device the interface is called
  amd::Device* dev = g_devices[0]->devices()[0];

  // Get the allocation attribute from AMD HMM
  if (!dev->GetSvmAttributes(&data, &data_size, reinterpret_cast<int*>(&attribute), 1, dev_ptr,
                             count)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipMemRangeGetAttributes(void** data, size_t* data_sizes,
                                    hipMemRangeAttribute* attributes, size_t num_attributes,
                                    const void* dev_ptr, size_t count) {
  HIP_INIT_API(hipMemRangeGetAttributes, data, data_sizes, attributes, num_attributes, dev_ptr,
               count);

  if ((data == nullptr) || (data_sizes == nullptr) || (attributes == nullptr) ||
      (num_attributes == 0) || (dev_ptr == nullptr) || (count == 0)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  for (size_t i = 0; i < num_attributes; i++) {
    if (!data[i]) {
      HIP_RETURN(hipErrorInvalidValue);
    }
  }

  size_t offset = 0;
  amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), dev_ptr, offset);
  if (memObj) {
    if (!(memObj->getMemFlags() & (CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_ALLOC_HOST_PTR))) {
      HIP_RETURN(hipErrorInvalidValue);
    }
  } else {
    HIP_RETURN(hipErrorInvalidValue);
  }

  // Shouldn't matter for which device the interface is called
  amd::Device* dev = g_devices[0]->devices()[0];
  // Get the allocation attributes from AMD HMM
  if (!dev->GetSvmAttributes(data, data_sizes, reinterpret_cast<int*>(attributes), num_attributes,
                             dev_ptr, count)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipStreamAttachMemAsync(hipStream_t stream, void* dev_ptr, size_t length,
                                   unsigned int flags) {
  HIP_INIT_API(hipStreamAttachMemAsync, stream, dev_ptr, length, flags);
  // stream can be null, length can be 0.
  if (dev_ptr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  getStreamPerThread(stream);
  CHECK_STREAM_DETACHED_API(stream);

  if (flags != hipMemAttachGlobal && flags != hipMemAttachHost && flags != hipMemAttachSingle) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  if (flags == hipMemAttachSingle && !stream) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  // host-accessible region of system-allocated pageable memory.
  // This type of memory may only be specified if the device associated with the
  // stream reports a non-zero value for the device attribute hipDevAttrPageableMemoryAccess.
  hip::Device* dev = hip::getCurrentDevice();
  hip::Stream* hip_stream = (stream == nullptr || stream == hipStreamLegacy)
                                ? dev->NullStream()
                                : hip::getStream(stream);
  size_t offset = 0;
  amd::Memory* memObj = getMemoryObject(dev, dev_ptr, offset);
  if (memObj == nullptr) {
    if (hip_stream->GetDevice()->devices()[0]->info().hmmCpuMemoryAccessible_ == 0) {
      HIP_RETURN(hipErrorInvalidValue);
    }
    if (length == 0) {
      HIP_RETURN(hipErrorInvalidValue);
    }
  } else {
    if (memObj->getMemFlags() & (CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_ALLOC_HOST_PTR)) {
      if (length != 0 && memObj->getSize() != length) {
        HIP_RETURN(hipErrorInvalidValue);
      }
    }
  }

  // Unclear what should be done for this interface in AMD HMM, since it's generic SVM alloc
  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t ihipMallocManaged(void** ptr, size_t size, size_t align, bool use_host_ptr,
                             ManagedMemOwner owner) {
  if (ptr == nullptr) {
    return hipErrorInvalidValue;
  } else if (size == 0) {
    *ptr = nullptr;
    return hipSuccess;
  }

  assert((hip::host_context != nullptr) && "Current host context must be valid");
  amd::Context& ctx = *hip::host_context;

  const amd::Device& dev = *ctx.devices()[0];

  // ROCCLR_MEM_INTERNAL_MEMORY ties this storage's lifetime to the module that declares the
  // variable rather than to the device, so hipDeviceReset() leaves it mapped.
  const cl_svm_mem_flags keep_across_reset =
      (owner == ManagedMemOwner::kModuleVariable) ? ROCCLR_MEM_INTERNAL_MEMORY : 0;

  // Allocate SVM fine grain buffer with the forced host pointer, avoiding explicit memory
  // allocation in the device driver
  if (use_host_ptr) {
    // If the host pointer is already allocated, map it to svm fine grain buffer. The range
    // belongs to the caller, not to this buffer, and releasing the buffer would unmap it.
    *ptr = amd::SvmBuffer::malloc(
        ctx, CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_USE_HOST_PTR | keep_across_reset, size,
        (align == 0) ? dev.info().memBaseAddrAlign_ : align, nullptr, *ptr);
  } else {
    *ptr = amd::SvmBuffer::malloc(
        ctx, CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_ALLOC_HOST_PTR | keep_across_reset, size,
        (align == 0) ? dev.info().memBaseAddrAlign_ : align);
  }
  if (*ptr == nullptr) {
    return hipErrorMemoryAllocation;
  }
  size_t offset = 0;  // this is ignored
  hip::Device* hipDev = hip::getCurrentDevice();
  amd::Memory* memObj = getMemoryObject(hipDev, *ptr, offset);
  if (memObj == nullptr) {
    return hipErrorMemoryAllocation;
  }

  // Mapping a __managed__ variable's storage reaches here before any HIP API has
  // established a current device. Device 0 is fine in that case since managed memory is
  // reachable from every device.
  memObj->getUserData().deviceId = (hipDev != nullptr) ? hipDev->deviceId() : 0;

  ClPrint(amd::LOG_INFO, amd::LOG_API, "ihipMallocManaged ptr=0x%zx", *ptr);
  return hipSuccess;
}
// ================================================================================================
hipError_t ihipMemPrefetchAsync(const void* dev_ptr, size_t count, hipMemLocation location,
                                hipStream_t stream) {
  if ((dev_ptr == nullptr) || (count == 0)) {
    return hipErrorInvalidValue;
  }

  getStreamPerThread(stream);

  size_t offset = 0;
  amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), dev_ptr, offset);
  if ((memObj != nullptr) && (count > (memObj->getSize() - offset))) {
    return hipErrorInvalidValue;
  }
  // Compute the type of prefetch
  const bool isHost = (location.type == hipMemLocationTypeHost);
  const bool isHostNuma = (location.type == hipMemLocationTypeHostNuma);
  const bool isHostCurrent = (location.type == hipMemLocationTypeHostNumaCurrent);
  const bool cpuAccess = isHost || isHostNuma || isHostCurrent;

  // Determine the target device index:
  //  - for host-prefetch, use default CPU agent
  //  - for host-current, query the current thread's NUMA node ID
  //  - for host-NUMA or device-prefetch, use the provided id
  int targetDevice;
  if (isHost) {
    targetDevice = hipCpuDeviceId;
  } else if (isHostCurrent) {
    uint32_t numa_node = amd::numa::getCurrentNumaNode();
    targetDevice =
        (numa_node == static_cast<uint32_t>(-1)) ? hipCpuDeviceId : static_cast<int>(numa_node);
  } else {
    targetDevice = location.id;
  }

  amd::Device* dev = nullptr;
  if (cpuAccess == false) {
    if (static_cast<size_t>(targetDevice) >= g_devices.size()) {
      return hipErrorInvalidDevice;
    }
    dev = g_devices[targetDevice]->devices()[0];
    if (memObj == nullptr && !dev->info().hmmSupported_) {
      return hipErrorNotSupported;
    }
  }

  // Invalidate a capturing stream only after the arguments are validated above, so that invalid
  // arguments are reported without touching the capture.
  if (invalidateIfCapturing(stream)) {
    return hipErrorStreamCaptureUnsupported;
  }

  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    return hipErrorInvalidValue;
  }

  amd::Command::EventWaitList waitList;
  amd::SvmPrefetchAsyncCommand* command = new amd::SvmPrefetchAsyncCommand(
      *hip_stream, waitList, dev_ptr, count, dev, cpuAccess, targetDevice);
  command->enqueue();
  command->release();
  return hipSuccess;
}
// ================================================================================================
hipError_t ihipMemPrefetchBatchAsync(void** dev_ptrs, size_t* sizes, size_t count,
                                     hipMemLocation* prefetch_locs, size_t* prefetch_loc_idxs,
                                     size_t num_prefetch_locs, unsigned long long flags,
                                     hipStream_t stream) {
  if ((dev_ptrs == nullptr) || (sizes == nullptr) || (prefetch_locs == nullptr) ||
      (prefetch_loc_idxs == nullptr)) {
    return hipErrorInvalidValue;
  }

  if ((count == 0) || (num_prefetch_locs == 0) || (num_prefetch_locs > count)) {
    return hipErrorInvalidValue;
  }

  if ((flags != 0) || (stream == nullptr)) {
    return hipErrorInvalidValue;
  }

  if (prefetch_loc_idxs[0] != 0) {
    return hipErrorInvalidValue;
  }

  for (size_t idx = 0; idx < num_prefetch_locs; idx++) {
    if (prefetch_loc_idxs[idx] >= count) {
      return hipErrorInvalidValue;
    }
    if (idx > 0 && prefetch_loc_idxs[idx] <= prefetch_loc_idxs[idx - 1]) {
      return hipErrorInvalidValue;
    }
  }

  if (!AllDevicesSupportHmm()) {
    return hipErrorInvalidValue;
  }

  getStreamPerThread(stream);

  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    return hipErrorInvalidValue;
  }

  bool requires_pageable_support = false;
  amd::SvmPrefetchBatchAsyncCommand* command = nullptr;
  {
    std::vector<void*> dev_ptrs_vec(count);
    std::vector<size_t> sizes_vec(count);
    std::vector<amd::Device*> devices_vec(count);

    // Validate input pointers
    for (size_t op_idx = 0; op_idx < count; op_idx++) {
      if (sizes[op_idx] == 0 || dev_ptrs[op_idx] == nullptr) {
        return hipErrorInvalidValue;
      }
    }

    // Batched memory object lookup with single lock acquisition
    std::vector<size_t> offsets;
    std::vector<amd::Memory*> mem_objs =
        getMemoryObjectBatch(hip::getCurrentDevice(), dev_ptrs, count, offsets);

    // Validate and prepare each operation
    size_t current_loc = 0;
    for (size_t op_idx = 0; op_idx < count; op_idx++) {
      void* dev_ptr = dev_ptrs[op_idx];
      size_t size = sizes[op_idx];
      amd::Memory* mem_obj = mem_objs[op_idx];
      size_t offset = offsets[op_idx];

      if (mem_obj != nullptr) {
        if (size > (mem_obj->getSize() - offset)) {
          return hipErrorInvalidValue;
        }
        if (!IsManagedMemory(mem_obj->getMemFlags())) {
          return hipErrorInvalidValue;
        }
      } else {
        requires_pageable_support = true;
      }

      if (current_loc + 1 < num_prefetch_locs && op_idx >= prefetch_loc_idxs[current_loc + 1]) {
        current_loc++;
      }
      hipMemLocation location = prefetch_locs[current_loc];

      amd::Device* dev = nullptr;
      if (location.type == hipMemLocationTypeDevice) {
        if (location.id < 0 || static_cast<size_t>(location.id) >= g_devices.size()) {
          return hipErrorInvalidValue;
        }
        dev = g_devices[location.id]->devices()[0];
      }

      dev_ptrs_vec[op_idx] = dev_ptr;
      sizes_vec[op_idx] = size;
      devices_vec[op_idx] = dev;
    }

    if (requires_pageable_support && !AllDevicesSupportHmm()) {
      return hipErrorInvalidValue;
    }

    command =
        new amd::SvmPrefetchBatchAsyncCommand(*hip_stream, dev_ptrs_vec, sizes_vec, devices_vec);
  }
  if (command == nullptr) {
    return hipErrorOutOfMemory;
  }
  command->enqueue();
  command->release();

  return hipSuccess;
}
// ================================================================================================
hipError_t ihipMemAdvise(const void* dev_ptr, size_t count, hipMemoryAdvise advice,
                         hipMemLocation location) {
  if ((dev_ptr == nullptr) || (count == 0)) {
    return hipErrorInvalidValue;
  }

  if (!hip::tls.capture_streams_.empty() || !g_captureStreams.empty()) {
    return hipErrorStreamCaptureUnsupported;
  }

  // Determine device and CPU access from location
  int targetDevice = hipCpuDeviceId;
  bool use_cpu = true;
  bool isAdviseReadMostly =
      (advice == hipMemAdviseSetReadMostly) || (advice == hipMemAdviseUnsetReadMostly);

  switch (location.type) {
    case hipMemLocationTypeDevice:
      targetDevice = location.id;
      use_cpu = false;
      break;
    case hipMemLocationTypeHostNuma:
      targetDevice = location.id;  // NUMA node ID
      use_cpu = true;
      break;
    case hipMemLocationTypeHost:
      targetDevice = hipCpuDeviceId;
      use_cpu = true;
      break;
    case hipMemLocationTypeHostNumaCurrent: {
      uint32_t numa_node = amd::numa::getCurrentNumaNode();
      targetDevice =
          (numa_node == static_cast<uint32_t>(-1)) ? hipCpuDeviceId : static_cast<int>(numa_node);
      use_cpu = true;
      break;
    }
    default:
      return hipErrorInvalidValue;
  }

  if (!isAdviseReadMostly && !use_cpu && (static_cast<size_t>(targetDevice) >= g_devices.size())) {
    return hipErrorInvalidDevice;
  }

  size_t offset = 0;
  amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), dev_ptr, offset);
  if (memObj && count > (memObj->getSize() - offset)) {
    return hipErrorInvalidValue;
  }

  amd::Device* dev = (use_cpu || isAdviseReadMostly) ? g_devices[0]->devices()[0]
                                                     : g_devices[targetDevice]->devices()[0];

  // Set the allocation attributes in AMD HMM
  if (!dev->SetSvmAttributes(dev_ptr, count, static_cast<amd::MemoryAdvice>(advice), use_cpu,
                             targetDevice)) {
    return hipErrorInvalidValue;
  }

  return hipSuccess;
}
}  // namespace hip
