/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <tuple>
#include <type_traits>

#include <hip/hip_runtime.h>
#include "device.hpp"
#include "hip/driver_types.h"
#include "hip_internal.hpp"
#include "hip_platform.hpp"
#include "hip_conversions.hpp"
#include "platform/context.hpp"
#include "platform/command.hpp"
#include "platform/memory.hpp"
#include "platform/external_memory.hpp"
namespace hip {

// Guards global hipArray set
amd::Monitor hipArraySetLock{};
std::unordered_set<hipArray*> hipArraySet;

namespace {
  // Helper function to apply arena memory fallback if memory object not found
  inline void applyArenaFallback(hip::Device* device, const void* ptr, amd::Memory*& memory,
                                  size_t& offset, size_t size) {
    if (memory == nullptr) {
      if (device != nullptr) {
        memory = (device->asContext()->svmDevices()[0])->GetArenaMemObj(ptr, offset, size);
      }
    }
  }

  // Helper function to apply Windows-specific offset adjustment
  inline void applyWindowsOffsetAdjustment(hip::Device* device, const void* ptr,
                                            amd::Memory*& memory, size_t& offset) {
    if (!IS_WINDOWS || memory == nullptr) return;
    if (!(memory->getMemFlags() & CL_MEM_USE_HOST_PTR)) return;

    amd::Device* currentDev = (device != nullptr) ? device->devices()[0] : nullptr;
    if (currentDev == nullptr) return;

    device::Memory* currentDevMem = memory->getDeviceMemory(*currentDev, false);
    if (currentDevMem != nullptr) {
      size_t currentDevOffset = reinterpret_cast<uint64_t>(ptr) - currentDevMem->virtualAddress();
      if (currentDevOffset < memory->getSize()) {
        offset = currentDevOffset;
      }
    }
  }
}

// ================================================================================================
amd::Memory* getMemoryObject(hip::Device* device, const void* ptr, size_t& offset, size_t size) {
  amd::Device* currentDev = (device != nullptr) ? device->devices()[0] : nullptr;
  auto memObj = amd::MemObjMap::FindMemObj(ptr, &offset, currentDev);

  applyArenaFallback(device, ptr, memObj, offset, size);
  applyWindowsOffsetAdjustment(device, ptr, memObj, offset);

  return memObj;
}

std::vector<amd::Memory*> getMemoryObjectBatch(hip::Device* device, void* const* ptrs, size_t count,
                                                std::vector<size_t>& offsets) {
  amd::Device* currentDev = (device != nullptr) ? device->devices()[0] : nullptr;

  std::vector<amd::Memory*> memories;
  amd::MemObjMap::FindMemObjBatch(reinterpret_cast<const void* const*>(ptrs), count, memories,
                                   offsets, currentDev);

  // Process each result for arena memory and Windows-specific offset adjustments
  for (size_t i = 0; i < count; ++i) {
    applyArenaFallback(device, ptrs[i], memories[i], offsets[i], 0);
    applyWindowsOffsetAdjustment(device, ptrs[i], memories[i], offsets[i]);
  }

  return memories;
}

void getMemoryObjectBatchPairs(hip::Device* device, void* const* srcs, void* const* dsts,
                                size_t count,
                                std::vector<amd::Memory*>& src_memories,
                                std::vector<amd::Memory*>& dst_memories,
                                std::vector<size_t>& src_offsets,
                                std::vector<size_t>& dst_offsets, size_t* object_count) {
  amd::Device* currentDev = (device != nullptr) ? device->devices()[0] : nullptr;

  amd::MemObjMap::FindMemObjBatchPairs(reinterpret_cast<const void* const*>(srcs),
                                        reinterpret_cast<const void* const*>(dsts), count,
                                        src_memories, dst_memories, src_offsets, dst_offsets,
                                        currentDev, object_count);

  // Process each result for arena memory and Windows-specific offset adjustments
  for (size_t i = 0; i < count; ++i) {
    applyArenaFallback(device, srcs[i], src_memories[i], src_offsets[i], 0);
    applyWindowsOffsetAdjustment(device, srcs[i], src_memories[i], src_offsets[i]);

    applyArenaFallback(device, dsts[i], dst_memories[i], dst_offsets[i], 0);
    applyWindowsOffsetAdjustment(device, dsts[i], dst_memories[i], dst_offsets[i]);
  }
}

void getMemoryObjectPairs(hip::Device* device, const void* src, const void* dst,
                          amd::Memory*& src_memory, amd::Memory*& dst_memory,
                          size_t& src_offset, size_t& dst_offset) {
  amd::Device* currentDev = (device != nullptr) ? device->devices()[0] : nullptr;

  amd::MemObjMap::FindMemObjPairs(src, dst, src_memory, dst_memory, src_offset, dst_offset,
                                   currentDev);

  applyArenaFallback(device, src, src_memory, src_offset, 0);
  applyWindowsOffsetAdjustment(device, src, src_memory, src_offset);

  applyArenaFallback(device, dst, dst_memory, dst_offset, 0);
  applyWindowsOffsetAdjustment(device, dst, dst_memory, dst_offset);
}

hipMemoryType getMemoryType(const amd::Memory* memory) {
  if (memory == nullptr) {
    return hipMemoryTypeHost;
  }

  return ((CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_USE_HOST_PTR) & memory->getMemFlags())
             ? hipMemoryTypeHost
             : hipMemoryTypeDevice;
}

// ================================================================================================
bool IsManagedMemory(cl_mem_flags flags) {
  constexpr cl_mem_flags kHipMallocManagedFlags =
      CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_ALLOC_HOST_PTR;
  constexpr cl_mem_flags kManagedVarFlags = CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_USE_HOST_PTR;
  return ((flags & kHipMallocManagedFlags) == kHipMallocManagedFlags) ||
         ((flags & kManagedVarFlags) == kManagedVarFlags);
}

// ================================================================================================
amd::Memory* getMemoryObjectWithOffset(hip::Device* device, const void* ptr, const size_t size) {
  size_t offset = 0;
  amd::Memory* memObj = getMemoryObject(device, ptr, offset);

  if (memObj != nullptr) {
    if (size > (memObj->getSize() - offset)) {
      return nullptr;
    }
    memObj = new (memObj->getContext()) amd::Buffer(*memObj, memObj->getMemFlags(), offset, size);
    if (!memObj->create(nullptr)) {
      memObj->release();
      return nullptr;
    }
  }

  return memObj;
}

// ================================================================================================
hipError_t ihipFree(void* ptr) {
  if (ptr == nullptr) {
    return hipSuccess;
  }

  size_t offset = 0;
  amd::Memory* memory_object = getMemoryObject(hip::getCurrentDevice(), ptr, offset);
  if (memory_object != nullptr) {
    auto device_id = memory_object->getUserData().deviceId;

    // Find out if memory belongs to any memory pool
    if (!g_devices[device_id]->FreeMemory(memory_object, nullptr)) {
      // Wait on the device, associated with the current memory object during allocation
      g_devices[device_id]->SyncAllStreams();

      // Non SVM memory free, such as external memory
      if (memory_object->getSvmPtr() == nullptr) {
        amd::MemObjMap::RemoveMemObj(ptr);
        memory_object->release();
      } else {
        if (!amd::SvmBuffer::free(memory_object->getContext(), ptr)) {
          return hipErrorInvalidValue;
        }
      }
    }
    return hipSuccess;
  }
  return hipErrorInvalidValue;
}

// ================================================================================================
hipError_t hipImportExternalMemory(hipExternalMemory_t* extMem_out,
                                   const hipExternalMemoryHandleDesc* memHandleDesc) {
  HIP_INIT_API(hipImportExternalMemory, extMem_out, memHandleDesc);
  if (extMem_out == nullptr || memHandleDesc == nullptr ||
      (memHandleDesc->flags != 0 && memHandleDesc->flags != hipExternalMemoryDedicated) ||
      memHandleDesc->size == 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  if ((memHandleDesc->type < hipExternalMemoryHandleTypeOpaqueFd) ||
      (memHandleDesc->type > hipExternalMemoryHandleTypeD3D11ResourceKmt)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  amd::Context& amdContext = *hip::getCurrentDevice()->asContext();
#ifdef _WIN32
  auto ext_buffer = new (amdContext)
      amd::ExternalBuffer(amdContext, memHandleDesc->size, memHandleDesc->handle.win32.handle,
                          static_cast<amd::ExternalMemory::HandleType>(memHandleDesc->type),
                          memHandleDesc->handle.win32.name);
#else
  auto ext_buffer = new (amdContext)
      amd::ExternalBuffer(amdContext, memHandleDesc->size, memHandleDesc->handle.fd,
                          static_cast<amd::ExternalMemory::HandleType>(memHandleDesc->type));
#endif
  if (!ext_buffer->create()) {
    ext_buffer->release();
    HIP_RETURN(hipErrorOutOfMemory);
  }
  *extMem_out = ext_buffer;

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipExternalMemoryGetMappedBuffer(void** devPtr, hipExternalMemory_t extMem,
                                            const hipExternalMemoryBufferDesc* bufferDesc) {
  HIP_INIT_API(hipExternalMemoryGetMappedBuffer, devPtr, extMem, bufferDesc);

  if (devPtr == nullptr || extMem == nullptr || bufferDesc == nullptr || bufferDesc->flags != 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  auto buf = reinterpret_cast<amd::ExternalBuffer*>(extMem);

  // Validate bounds
  if (bufferDesc->size > buf->getSize() || bufferDesc->offset > buf->getSize() - bufferDesc->size) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  // Create a buffer view
  auto view = new (buf->getContext())
      amd::Buffer(*buf, buf->getMemFlags(), bufferDesc->offset, bufferDesc->size);
  if (!view->create()) {
    view->release();
    HIP_RETURN(hipErrorOutOfMemory);
  }

  // Create device memory for the current device
  const device::Memory* devMem = view->getDeviceMemory(*hip::getCurrentDevice()->devices()[0]);
  if (devMem == nullptr) {
    view->release();
    HIP_RETURN(hipErrorInvalidValue);
  }

  // Map the device memory to the user pointer
  *devPtr = reinterpret_cast<void*>(devMem->virtualAddress());
  amd::MemObjMap::AddMemObj(*devPtr, view);

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipDestroyExternalMemory(hipExternalMemory_t extMem) {
  HIP_INIT_API(hipDestroyExternalMemory, extMem);

  if (extMem == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  reinterpret_cast<amd::ExternalBuffer*>(extMem)->release();

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipImportExternalSemaphore(hipExternalSemaphore_t* extSem_out,
                                      const hipExternalSemaphoreHandleDesc* semHandleDesc) {
  HIP_INIT_API(hipImportExternalSemaphore, extSem_out, semHandleDesc);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  if (extSem_out == nullptr || semHandleDesc == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  if ((semHandleDesc->type < hipExternalSemaphoreHandleTypeOpaqueFd) ||
      (semHandleDesc->type > hipExternalSemaphoreHandleTypeD3D12Fence)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  amd::Device* device = hip::getCurrentDevice()->devices()[0];

#ifdef _WIN32
  if (semHandleDesc->handle.win32.handle == 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (device->importExtSemaphore(
          extSem_out, semHandleDesc->handle.win32.handle,
          static_cast<amd::ExternalSemaphoreHandleType>(semHandleDesc->type))) {
#else
  if (semHandleDesc->handle.fd == 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (device->importExtSemaphore(
          extSem_out, semHandleDesc->handle.fd,
          static_cast<amd::ExternalSemaphoreHandleType>(semHandleDesc->type))) {
#endif
    HIP_RETURN(hipSuccess);
  }
  HIP_RETURN(hipErrorNotSupported);
}


hipError_t hipSignalExternalSemaphoresAsync(const hipExternalSemaphore_t* extSemArray,
                                            const hipExternalSemaphoreSignalParams* paramsArray,
                                            unsigned int numExtSems, hipStream_t stream) {
  HIP_INIT_API(hipSignalExternalSemaphoresAsync, extSemArray, paramsArray, numExtSems, stream);
  if (extSemArray == nullptr || paramsArray == nullptr || !hip::isValid(stream)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  CHECK_STREAM_DETACHED_API(stream);
  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  for (unsigned int i = 0; i < numExtSems; i++) {
    if (extSemArray[i] != nullptr) {
      if (paramsArray[i].flags != 0) {
        // flags should be 0 for any type other than hipExternalSemaphoreHandleTypeNvSciSync.
        // But hipExternalSemaphoreHandleTypeNvSciSync is not supported on AMD device.
        HIP_RETURN(hipErrorInvalidValue);
      }
      amd::ExternalSemaphoreCmd* command = new amd::ExternalSemaphoreCmd(
          *hip_stream, extSemArray[i], paramsArray[i].params.fence.value,
          amd::ExternalSemaphoreCmd::COMMAND_SIGNAL_EXTSEMAPHORE);
      command->enqueue();
      command->release();
    } else {
      HIP_RETURN(hipErrorInvalidValue);
    }
  }

  HIP_RETURN(hipSuccess);
}

hipError_t hipWaitExternalSemaphoresAsync(const hipExternalSemaphore_t* extSemArray,
                                          const hipExternalSemaphoreWaitParams* paramsArray,
                                          unsigned int numExtSems, hipStream_t stream) {
  HIP_INIT_API(hipWaitExternalSemaphoresAsync, extSemArray, paramsArray, numExtSems, stream);
  if (extSemArray == nullptr || paramsArray == nullptr || !hip::isValid(stream)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  CHECK_STREAM_DETACHED_API(stream);
  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  for (unsigned int i = 0; i < numExtSems; i++) {
    if (extSemArray[i] != nullptr) {
      if (paramsArray[i].flags != 0) {
        // flags should be 0 for any type other than hipExternalSemaphoreHandleTypeNvSciSync.
        // But hipExternalSemaphoreHandleTypeNvSciSync is not supported on AMD device.
        HIP_RETURN(hipErrorInvalidValue);
      }
      amd::ExternalSemaphoreCmd* command = new amd::ExternalSemaphoreCmd(
          *hip_stream, extSemArray[i], paramsArray[i].params.fence.value,
          amd::ExternalSemaphoreCmd::COMMAND_WAIT_EXTSEMAPHORE);
      command->enqueue();
      command->release();
    } else {
      HIP_RETURN(hipErrorInvalidValue);
    }
  }
  HIP_RETURN(hipSuccess);
}

hipError_t hipDestroyExternalSemaphore(hipExternalSemaphore_t extSem) {
  HIP_INIT_API(hipDestroyExternalSemaphore, extSem);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  if (extSem == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  amd::Device* device = hip::getCurrentDevice()->devices()[0];
  device->DestroyExtSemaphore(extSem);
  HIP_RETURN(hipSuccess);
}


// ================================================================================================
hipError_t ihipMalloc(void** ptr, size_t sizeBytes, unsigned int flags) {
  if (ptr == nullptr) {
    return hipErrorInvalidValue;
  }
  if (sizeBytes == 0) {
    *ptr = nullptr;
    return hipSuccess;
  }

  bool useHostDevice = (flags & CL_MEM_SVM_FINE_GRAIN_BUFFER) != 0;
  amd::Context* curDevContext = hip::getCurrentDevice()->asContext();
  amd::Context* amdContext = useHostDevice ? hip::host_context : curDevContext;

  if (amdContext == nullptr) {
    return hipErrorOutOfMemory;
  }

  const auto& dev_info = amdContext->devices()[0]->info();
  hip::getCurrentDevice()->SetActiveStatus();

  size_t max_device_size = IS_LINUX
                               ? dev_info.maxMemAllocSize_
                               : (dev_info.maxMemAllocSize_ + dev_info.maxPhysicalMemAllocSize_);

  if ((useHostDevice && dev_info.maxPhysicalMemAllocSize_ < sizeBytes) ||
      (!useHostDevice && max_device_size < sizeBytes)) {
    return hipErrorOutOfMemory;
  }

  *ptr = amd::SvmBuffer::malloc(*amdContext, flags, sizeBytes, dev_info.memBaseAddrAlign_,
                                useHostDevice ? curDevContext->svmDevices()[0] : nullptr);

  if (*ptr == nullptr) {
    if (!useHostDevice) {
      size_t free = 0, total = 0;
      hipError_t err = ihipMemGetInfo(&free, &total);
      if (err == hipSuccess) {
        LogPrintfError("Allocation failed : Device memory : required :%zu | free :%zu | total :%zu",
                       sizeBytes, free, total);
      }
    } else {
      LogPrintfError("Allocation failed : Pinned Memory, size :%zu", sizeBytes);
    }
    return hipErrorOutOfMemory;
  }
  size_t offset = 0;  // this is ignored
  hip::Device* dev = hip::getCurrentDevice();
  amd::Memory* memObj = getMemoryObject(dev, *ptr, offset);
  // saves the current device id so that it can be accessed later
  memObj->getUserData().deviceId = dev->deviceId();
  return hipSuccess;
}

// ================================================================================================
hipError_t ihipHostMalloc(void** ptr, size_t sizeBytes, unsigned int flags) {
  if (ptr == nullptr) {
    return hipErrorInvalidValue;
  }
  if (sizeBytes == 0) {
    *ptr = nullptr;
    return hipSuccess;
  }

  *ptr = nullptr;
  const unsigned int coherentFlags = hipHostMallocCoherent | hipHostMallocNonCoherent;

  // can't have both Coherent and NonCoherent flags set at the same time
  if ((flags & coherentFlags) == coherentFlags) {
    LogPrintfError(
        "Cannot have both coherent and non-coherent flags "
        "at the same time, flags: %u coherent flags: %u",
        flags, coherentFlags);
    return hipErrorInvalidValue;
  }

  unsigned int ihipFlags = CL_MEM_SVM_FINE_GRAIN_BUFFER;
  if (flags & hipHostMallocUncached) {
    if (IS_WINDOWS) {
      return hipErrorInvalidValue;
    }
    if (flags & (hipHostMallocNonCoherent | hipHostMallocCoherent)) {
      return hipErrorInvalidValue;
    }
    ihipFlags |= ROCCLR_MEM_HSA_UNCACHED;
  }

  if (flags == 0 ||
      flags & (hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocNumaUser |
               hipHostMallocUncached) ||
      (!(flags & hipHostMallocNonCoherent) && HIP_HOST_COHERENT)) {
    ihipFlags |= CL_MEM_SVM_ATOMICS;
  }

  if (flags & hipHostMallocNumaUser) {
    ihipFlags |= CL_MEM_FOLLOW_USER_NUMA_POLICY;
  }

  if (flags & hipHostMallocNonCoherent) {
    ihipFlags &= ~CL_MEM_SVM_ATOMICS;
  }

  hipError_t status = ihipMalloc(ptr, sizeBytes, ihipFlags);

  if ((status == hipSuccess) && ((*ptr) != nullptr)) {
    size_t offset = 0;  // This is ignored
    amd::Memory* svmMem = getMemoryObject(hip::getCurrentDevice(), *ptr, offset);
    // Save the HIP memory flags so that they can be accessed later
    svmMem->getUserData().flags = flags;
  }

  return status;
}

// ================================================================================================
bool IsHtoHMemcpyValid(void* dst, const void* src, hipMemcpyKind kind) {
  size_t sOffset = 0;
  size_t dOffset = 0;
  amd::Memory* srcMemory = nullptr;
  amd::Memory* dstMemory = nullptr;
  getMemoryObjectPairs(hip::getCurrentDevice(), src, dst, srcMemory, dstMemory, sOffset, dOffset);
  if (src && dst && srcMemory == nullptr && dstMemory == nullptr) {
    if (!g_devices[0]->devices()[0]->info().hmmCpuMemoryAccessible_ &&
        kind != hipMemcpyHostToHost && kind != hipMemcpyDefault) {
      return false;
    }
  }
  return true;
}

// ================================================================================================
hipError_t ihipMemcpy_validate_memory(amd::Device& device, amd::Memory* memObj, size_t sizeBytes,
                                      size_t offset, bool read_write) {
  // Validate Mem Access in case of VMM Memory
  if (!memObj->ValidateMemAccess(device, read_write)) {
    return hipErrorUnknown;
  }

  // If the mem object is a VMM sub buffer (subbuffer has parent set),
  // then use parent's size for validation.
  if (memObj->parent() && (memObj->getMemFlags() & CL_MEM_VA_RANGE_AMD)) {
    memObj = memObj->parent();
  }

  // Size validation
  if (offset > memObj->getSize() || sizeBytes > (memObj->getSize() - offset)) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

// ================================================================================================
hip::MemcpyType ihipGetMemcpyType(amd::Memory* src, amd::Memory* dst, hipMemcpyKind kind) {
  if ((src->GetDeviceById() != dst->GetDeviceById()) &&
      ((src->getContext().devices().size() == 1) && (dst->getContext().devices().size() == 1))) {
    return hipCopyBufferP2P;
  } else if (kind == hipMemcpyDeviceToDeviceNoCU) {
    return hipCopyBufferSDMA;
  }
  return hipCopyBuffer;
}

// ================================================================================================
// Helper class to manage common memcpy command state and cleanup
class MemcpyCommandHelper {
 public:
  MemcpyCommandHelper(hip::Stream& stream, bool isAsync)
      : waitList_(),
        copyMetadata_(isAsync, amd::CopyMetadata::CopyEnginePreference::NONE),
        pStream_(&stream),
        queueDevice_(&stream.device()) {}

  ~MemcpyCommandHelper() {
    // Cleanup: release waitList command if present
    if (waitList_.size() > 0) {
      waitList_[0]->release();
    }
  }

  // Non-copyable, non-movable
  MemcpyCommandHelper(const MemcpyCommandHelper&) = delete;
  MemcpyCommandHelper& operator=(const MemcpyCommandHelper&) = delete;

  amd::Command::EventWaitList& waitList() { return waitList_; }
  amd::CopyMetadata& copyMetadata() { return copyMetadata_; }
  hip::Stream*& pStream() { return pStream_; }
  amd::Device* queueDevice() const { return queueDevice_; }

  // Helper to add wait command from stream
  void addWaitCommand(hip::Stream& stream) {
    amd::Command* cmd = stream.getLastQueuedCommand(true);
    if (cmd != nullptr) {
      waitList_.push_back(cmd);
    }
  }

  // Helper to switch stream and add wait command
  void switchStreamAndWait(hip::Stream& originalStream, amd::Context& context) {
    pStream_ = hip::getNullStream(context);
    addWaitCommand(originalStream);
  }

  // Common error handling for command creation
  static hipError_t checkCommand(amd::Command* command) {
    if (command == nullptr) {
      return hipErrorOutOfMemory;
    }
    return hipSuccess;
  }

 private:
  amd::Command::EventWaitList waitList_;
  amd::CopyMetadata copyMetadata_;
  hip::Stream* pStream_;
  amd::Device* queueDevice_;
};

// ================================================================================================
hipError_t ihipMemcpyCommand(amd::Command*& command, amd::Memory* dstMemory, const void* srcMemory,
                             size_t sizeBytes, hipMemcpyKind kind, hip::Stream& stream,
                             size_t dstOffset, bool isAsync) {
  MemcpyCommandHelper helper(stream, isAsync);

  if (&stream.device() != dstMemory->GetDeviceById() &&
      !(dstMemory->getMemFlags() & CL_MEM_VA_RANGE_AMD)) {
    helper.switchStreamAndWait(stream, dstMemory->GetDeviceById()->context());
  }
  command = new amd::WriteMemoryCommand(
      *helper.pStream(), CL_COMMAND_WRITE_BUFFER, helper.waitList(), *dstMemory->asBuffer(),
      dstOffset, sizeBytes, srcMemory, 0, 0, helper.copyMetadata());
  return MemcpyCommandHelper::checkCommand(command);
}

// ================================================================================================
hipError_t ihipMemcpyCommand(amd::Command*& command, void* dstMemory, amd::Memory* srcMemory,
                             size_t sizeBytes, hipMemcpyKind kind, hip::Stream& stream,
                             size_t srcOffset, bool isAsync) {
  MemcpyCommandHelper helper(stream, isAsync);

  if (helper.queueDevice() != srcMemory->GetDeviceById() &&
      !(srcMemory->getMemFlags() & CL_MEM_VA_RANGE_AMD)) {
    helper.switchStreamAndWait(stream, srcMemory->GetDeviceById()->context());
  }
  command = new amd::ReadMemoryCommand(*helper.pStream(), CL_COMMAND_READ_BUFFER, helper.waitList(),
                                       *srcMemory->asBuffer(), srcOffset, sizeBytes,
                                       dstMemory, 0, 0, helper.copyMetadata());
  return MemcpyCommandHelper::checkCommand(command);
}

// ================================================================================================
hipError_t ihipMemcpyCommand(amd::Command*& command, amd::Memory* dstMemory, amd::Memory* srcMemory,
                             size_t sizeBytes, hipMemcpyKind kind, hip::Stream& stream,
                             size_t dstOffset, size_t srcOffset, bool isAsync) {
  MemcpyCommandHelper helper(stream, isAsync);

  hip::MemcpyType type = ihipGetMemcpyType(srcMemory, dstMemory, kind);
  switch (type) {
    case hipCopyBufferP2P:
      if (kind == hipMemcpyDeviceToDeviceNoCU) {
        helper.copyMetadata().copyEnginePreference_ =
            amd::CopyMetadata::CopyEnginePreference::SDMA;
      }
      command = new amd::CopyMemoryP2PCommand(
          stream, CL_COMMAND_COPY_BUFFER, helper.waitList(), *srcMemory->asBuffer(),
          *dstMemory->asBuffer(), srcOffset, dstOffset, sizeBytes, helper.copyMetadata());
      {
        hipError_t status = MemcpyCommandHelper::checkCommand(command);
        if (status != hipSuccess) {
          return status;
        }
        // Make sure runtime has valid memory for the command execution. P2P access
        // requires page table mapping on the current device to another GPU memory
        if (!static_cast<amd::CopyMemoryP2PCommand*>(command)->validateMemory()) {
          delete command;
          return hipErrorInvalidValue;
        }
      }
      break;
    case hipCopyBufferSDMA:
      helper.copyMetadata().copyEnginePreference_ = amd::CopyMetadata::CopyEnginePreference::SDMA;
    case hipCopyBuffer:
      if ((srcMemory->GetDeviceById() == dstMemory->GetDeviceById()) &&
          helper.queueDevice() != srcMemory->GetDeviceById()) {
        helper.switchStreamAndWait(stream, srcMemory->GetDeviceById()->context());
      } else if (srcMemory->GetDeviceById() != dstMemory->GetDeviceById()) {
        // Scenarios such as DtoH where dst is pinned memory
        if ((helper.queueDevice() != srcMemory->GetDeviceById()) &&
            (dstMemory->getContext().devices().size() != 1) &&
            !(srcMemory->getMemFlags() & CL_MEM_VA_RANGE_AMD)) {
          helper.switchStreamAndWait(stream, srcMemory->GetDeviceById()->context());
          // Scenarios such as HtoD where src is pinned memory
        } else if ((helper.queueDevice() != dstMemory->GetDeviceById()) &&
                   (srcMemory->getContext().devices().size() != 1) &&
                   !(dstMemory->getMemFlags() & CL_MEM_VA_RANGE_AMD)) {
          helper.switchStreamAndWait(stream, dstMemory->GetDeviceById()->context());
        }
      }
      command = new amd::CopyMemoryCommand(
          *helper.pStream(), CL_COMMAND_COPY_BUFFER, helper.waitList(), *srcMemory->asBuffer(),
          *dstMemory->asBuffer(), srcOffset, dstOffset, sizeBytes,
          helper.copyMetadata());
      break;
    case hipWriteBuffer:
    case hipReadBuffer:
    case hipHostToHost:
      assert(false && "Unreachable case");
      break;
  }
  return MemcpyCommandHelper::checkCommand(command);
}

// ================================================================================================
bool IsHtoHMemcpy(void* dst, const void* src) {
  size_t sOffset = 0;
  size_t dOffset = 0;
  amd::Memory* srcMemory = nullptr;
  amd::Memory* dstMemory = nullptr;
  getMemoryObjectPairs(hip::getCurrentDevice(), src, dst, srcMemory, dstMemory, sOffset, dOffset);
  if (srcMemory == nullptr && dstMemory == nullptr) {
    return true;
  }
  return false;
}

// ================================================================================================
void ihipHtoHMemcpy(void* dst, const void* src, size_t sizeBytes, hip::Stream& stream) {
  stream.finish();
  memcpy(dst, src, sizeBytes);
}

// ================================================================================================
hipError_t ihipMemcpy(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                      hip::Stream& stream, bool isHostAsync, bool isGPUAsync) {
  if (sizeBytes == 0) {
    // Skip if nothing needs writing.
    return hipSuccess;
  }
  if (dst == nullptr || src == nullptr) {
    return hipErrorInvalidValue;
  }
  if (static_cast<uint32_t>(kind) > hipMemcpyDefault && kind != hipMemcpyDeviceToDeviceNoCU) {
    return hipErrorInvalidMemcpyDirection;
  }
  if (src == dst && kind == hipMemcpyDefault) {
    return hipSuccess;
  }

  // Hoisted device fetch — feeds the lookup and per-branch validation below.
  hip::Device* dev = hip::getCurrentDevice();
  if (dev == nullptr) {
    return hipErrorInvalidDevice;
  }
  amd::Device& amdDev = *dev->devices()[0];

  size_t sOffset = 0;
  size_t dOffset = 0;
  amd::Memory* srcDeviceMemory = nullptr;
  amd::Memory* dstDeviceMemory = nullptr;
  getMemoryObjectPairs(dev, src, dst, srcDeviceMemory, dstDeviceMemory, sOffset, dOffset);

  // Handle kind vs memobject miss matches
  if (kind == hipMemcpyDeviceToHost && srcDeviceMemory == nullptr) {
    return hipErrorInvalidValue;
  }
  if (kind == hipMemcpyHostToDevice && dstDeviceMemory == nullptr) {
    return hipErrorInvalidValue;
  }

  amd::Command* command = nullptr;
  if (srcDeviceMemory == nullptr && dstDeviceMemory == nullptr) {
    if (kind != hipMemcpyHostToHost && kind != hipMemcpyDefault) {
      return hipErrorInvalidValue;
    }
    ihipHtoHMemcpy(dst, src, sizeBytes, stream);
    return hipSuccess;
  } else if (dstDeviceMemory == nullptr || srcDeviceMemory == nullptr) {
    // Unpinned copy wait behavior is enforced in the lower copy layers so skip
    // wait at top level except for MT path
    isHostAsync &= AMD_DIRECT_DISPATCH ? true : false;
    if (dstDeviceMemory != nullptr) {
      IHIP_RETURN_ONFAIL(ihipMemcpy_validate_memory(amdDev, dstDeviceMemory, sizeBytes, dOffset, /*read_write*/ true));
      IHIP_RETURN_ONFAIL(ihipMemcpyCommand(command, dstDeviceMemory, src, sizeBytes, kind, stream, dOffset, isHostAsync));
    } else {
      IHIP_RETURN_ONFAIL(ihipMemcpy_validate_memory(amdDev, srcDeviceMemory, sizeBytes, sOffset, /*read_write*/ false));
      IHIP_RETURN_ONFAIL(ihipMemcpyCommand(command, dst, srcDeviceMemory, sizeBytes, kind, stream, sOffset, isHostAsync));
    }
  } else {
    // Both are AMD memory
    hipMemoryType srcMemoryType = getMemoryType(srcDeviceMemory);
    hipMemoryType dstMemoryType = getMemoryType(dstDeviceMemory);

    IHIP_RETURN_ONFAIL(ihipMemcpy_validate(amdDev, dstDeviceMemory, srcDeviceMemory, sizeBytes, dOffset, sOffset));

    if (srcDeviceMemory->GetDeviceById() == dstDeviceMemory->GetDeviceById()) {
      // Device to Device copies do not need to host side synchronization.
      if ((srcMemoryType == hipMemoryTypeDevice) && (dstMemoryType == hipMemoryTypeDevice) &&
          (!srcDeviceMemory->getUserData().sync_mem_ops_ ||
           !dstDeviceMemory->getUserData().sync_mem_ops_)) {
        isHostAsync = true;
      }
      // Any Host to any Host need host side synchronization.
      if ((srcMemoryType == hipMemoryTypeHost) && (dstMemoryType == hipMemoryTypeHost)) {
        isHostAsync = false;
      }
    }
    IHIP_RETURN_ONFAIL(ihipMemcpyCommand(command, dstDeviceMemory, srcDeviceMemory, sizeBytes, kind, stream,
                               dOffset, sOffset, isHostAsync));
  }

  command->enqueue();
  if (!isHostAsync) {
    command->queue()->finishCommand(command);
  } else if (!isGPUAsync) {
    assert((dstDeviceMemory != nullptr || srcDeviceMemory != nullptr) &&
           "Must have device memory to have GPU async");
    amd::Memory* syncMemory = (dstDeviceMemory != nullptr) ? dstDeviceMemory : srcDeviceMemory;
    hip::Stream* pStream = hip::getNullStream(syncMemory->GetDeviceById()->context());
    amd::Command::EventWaitList waitList;
    waitList.push_back(command);
    amd::Command* dependentMarker = new amd::Marker(*pStream, false, waitList);
    dependentMarker->enqueue();
    dependentMarker->release();
  } else {
    amd::HostQueue* newQueue = command->queue();
    if (newQueue != &stream) {
      amd::Command::EventWaitList waitList;
      amd::Command* cmd = newQueue->getLastQueuedCommand(true);
      if (cmd != nullptr) {
        waitList.push_back(cmd);
        amd::Command* dependentMarker = new amd::Marker(stream, true, waitList);
        dependentMarker->enqueue();
        dependentMarker->release();
        cmd->release();
      }
    }
  }
  command->release();
  return hipSuccess;
}

// ================================================================================================
hipError_t hipExtMallocWithFlags(void** ptr, size_t sizeBytes, unsigned int flags) {
  HIP_INIT_API(hipExtMallocWithFlags, ptr, sizeBytes, flags);

  unsigned int ihipFlags = 0;
  if (flags == hipDeviceMallocDefault) {
    ihipFlags = 0;
  } else if (flags == hipDeviceMallocFinegrained) {
    ihipFlags = CL_MEM_SVM_ATOMICS;
  } else if (flags == hipDeviceMallocUncached) {
    ihipFlags = ROCCLR_MEM_HSA_UNCACHED;
  } else if (flags == hipDeviceMallocContiguous) {
    ihipFlags = ROCCLR_MEM_HSA_CONTIGUOUS | ROCCLR_MEM_HSA_UNCACHED;
  } else if (flags == hipMallocSignalMemory) {
    ihipFlags = CL_MEM_SVM_ATOMICS | CL_MEM_SVM_FINE_GRAIN_BUFFER | ROCCLR_MEM_HSA_SIGNAL_MEMORY;
    if (sizeBytes != 8) {
      HIP_RETURN(hipErrorInvalidValue);
    }
  } else {
    HIP_RETURN(hipErrorInvalidValue);
  }

  hipError_t status = ihipMalloc(ptr, sizeBytes, ihipFlags);

  if ((status == hipSuccess) && ((*ptr) != nullptr)) {
    size_t offset = 0;  // This is ignored
    amd::Memory* svmMem = getMemoryObject(hip::getCurrentDevice(), *ptr, offset);
    // Save the HIP memory flags so that they can be accessed later
    svmMem->getUserData().flags = flags;
  }
  HIP_RETURN(status, ReturnPtrValue(ptr));
}

hipError_t hipMalloc(void** ptr, size_t sizeBytes) {
  HIP_INIT_API(hipMalloc, ptr, sizeBytes);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN_DURATION(ihipMalloc(ptr, sizeBytes, 0), ReturnPtrValue(ptr));
}

hipError_t hipHostMalloc(void** ptr, size_t sizeBytes, unsigned int flags) {
  HIP_INIT_API(hipHostMalloc, ptr, sizeBytes, flags);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  if (ptr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  hipError_t status = ihipHostMalloc(ptr, sizeBytes, flags);
  HIP_RETURN_DURATION(status, ReturnPtrValue(ptr));
}

hipError_t hipFree(void* ptr) {
  HIP_INIT_API(hipFree, ptr);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipFree(ptr));
}

hipError_t hipMemcpy_common(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                            hipStream_t stream = nullptr) {
  CHECK_STREAM_CAPTURING();
  hip::Stream* hip_stream = nullptr;

  if (stream != nullptr && stream != hipStreamLegacy) {
    hip_stream = hip::getStream(stream);
  } else {
    hip_stream = hip::getNullStream();
  }

  if (hip_stream == nullptr) {
    return hipErrorInvalidValue;
  }
  return ihipMemcpy(dst, src, sizeBytes, kind, *hip_stream);
}

hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpy, dst, src, sizeBytes, kind);
  HIP_RETURN_DURATION(hipMemcpy_common(dst, src, sizeBytes, kind));
}

hipError_t hipMemcpy_spt(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpy, dst, src, sizeBytes, kind);
  HIP_RETURN_DURATION(hipMemcpy_common(dst, src, sizeBytes, kind, getPerThreadDefaultStream()));
}

hipError_t hipMemcpyWithStream(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                               hipStream_t stream) {
  HIP_INIT_API(hipMemcpyWithStream, dst, src, sizeBytes, kind, stream);
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorContextIsDestroyed);
  }

  // Since this API does a MemcpyAsync + sync, and sync during a graph capture
  // is not allowed, we raise an error here if user tries to use this during a
  // stream capture.
  if (hip::Stream::StreamCaptureOngoing(stream) == true) {
    HIP_RETURN(hipErrorStreamCaptureUnsupported);
  }

  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN_DURATION(ihipMemcpy(dst, src, sizeBytes, kind, *hip_stream, false));
}

hipError_t hipMemPtrGetInfo(void* ptr, size_t* size) {
  HIP_INIT_API(hipMemPtrGetInfo, ptr, size);

  if (ptr == nullptr) {
    *size = 0;
    HIP_RETURN(hipSuccess);
  }

  size_t offset = 0;
  amd::Memory* svmMem = getMemoryObject(hip::getCurrentDevice(), ptr, offset);

  if (svmMem == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  *size = svmMem->getSize();

  HIP_RETURN(hipSuccess);
}

hipError_t hipHostFree(void* ptr) {
  HIP_INIT_API(hipHostFree, ptr);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  size_t offset = 0;
  amd::Memory* memory_object = getMemoryObject(hip::getCurrentDevice(), ptr, offset);
  if (memory_object != nullptr) {
    if (memory_object->getSvmPtr() == nullptr) {
      HIP_RETURN(hipErrorInvalidValue);
    }
  }
  HIP_RETURN(ihipFree(ptr));
}

hipError_t ihipArrayDestroy(hipArray_t array) {
  if (array == nullptr) {
    return hipErrorInvalidValue;
  }
  {
    amd::ScopedLock lock(hipArraySetLock);
    if (hip::hipArraySet.find(array) == hip::hipArraySet.end()) {
      return hipErrorContextIsDestroyed;
    } else {
      hip::hipArraySet.erase(array);
    }
  }
  cl_mem memObj = reinterpret_cast<cl_mem>(array->data);
  if (is_valid(memObj) == false) {
    return hipErrorInvalidValue;
  }

  auto image = as_amd(memObj);
  // Wait on the device, associated with the current memory object during allocation
  g_devices[image->getUserData().deviceId]->SyncAllStreams();
  image->release();

  delete array;
  return hipSuccess;
}

hipError_t hipFreeArray(hipArray_t array) {
  HIP_INIT_API(hipFreeArray, array);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipArrayDestroy(array));
}

hipError_t hipMemGetAddressRange(hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
  HIP_INIT_API(hipMemGetAddressRange, pbase, psize, dptr);

  // Since we are using SVM buffer DevicePtr and HostPtr is the same
  void* ptr = dptr;
  size_t offset = 0;
  amd::Memory* svmMem = getMemoryObject(hip::getCurrentDevice(), ptr, offset);
  if (svmMem == nullptr) {
    HIP_RETURN(hipErrorNotFound);
  }

  if (pbase != nullptr) {
    *pbase = svmMem->getSvmPtr();
  }
  if (psize != nullptr) {
    *psize = svmMem->getSize();
  }

  HIP_RETURN(hipSuccess);
}

hipError_t ihipMemGetInfo(size_t* free, size_t* total) {
  if (free == nullptr && total == nullptr) {
    return hipSuccess;
  }

  size_t freeMemory[2];
  amd::Device* device = hip::getCurrentDevice()->devices()[0];
  if (device == nullptr) {
    return hipErrorInvalidDevice;
  }

  if (!device->globalFreeMemory(freeMemory)) {
    return hipErrorInvalidValue;
  }

  if (free != nullptr) {
    *free = freeMemory[0] * Ki;
  }

  if (total != nullptr) {
    *total = device->info().globalMemSize_;
  }

  return hipSuccess;
}

hipError_t hipMemGetInfo(size_t* free, size_t* total) {
  HIP_INIT_API(hipMemGetInfo, free, total);

  HIP_RETURN(ihipMemGetInfo(free, total));
}

hipError_t ihipMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height, size_t depth) {
  amd::Device* device = hip::getCurrentDevice()->devices()[0];

  if ((ptr == nullptr) || (pitch == nullptr)) {
    return hipErrorInvalidValue;
  }

  if ((width == 0) || (height == 0) || (depth == 0)) {
    *ptr = nullptr;
    return hipSuccess;
  }

  // avoid size_t overflow for pitch calculation
  if (width > (std::numeric_limits<size_t>::max() - device->info().imagePitchAlignment_)) {
    return hipErrorInvalidValue;
  }

  *pitch = amd::alignUp(width, device->info().imagePitchAlignment_);

  size_t sizeBytes = *pitch * height * depth;

  if (device->info().maxMemAllocSize_ < sizeBytes) {
    return hipErrorOutOfMemory;
  }

  *ptr = amd::SvmBuffer::malloc(*hip::getCurrentDevice()->asContext(), 0, sizeBytes,
                                device->info().memBaseAddrAlign_);

  if (*ptr == nullptr) {
    return hipErrorOutOfMemory;
  }
  size_t offset = 0;  // this is ignored
  amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), *ptr, offset);
  memObj->getUserData().pitch_ = *pitch;
  memObj->getUserData().width_ = width;
  memObj->getUserData().height_ = height;
  memObj->getUserData().depth_ = depth;
  // saves the current device id so that it can be accessed later
  memObj->getUserData().deviceId = hip::getCurrentDevice()->deviceId();

  return hipSuccess;
}


hipError_t hipMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height) {
  HIP_INIT_API(hipMallocPitch, ptr, pitch, width, height);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipMallocPitch(ptr, pitch, width, height, 1), ReturnPtrValue(ptr));
}

hipError_t hipMalloc3D(hipPitchedPtr* pitchedDevPtr, hipExtent extent) {
  HIP_INIT_API(hipMalloc3D, pitchedDevPtr, extent);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  size_t pitch = 0;

  if (pitchedDevPtr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  hipError_t status =
      ihipMallocPitch(&pitchedDevPtr->ptr, &pitch, extent.width, extent.height, extent.depth);

  if (status == hipSuccess) {
    pitchedDevPtr->pitch = pitch;
    pitchedDevPtr->xsize = extent.width;
    pitchedDevPtr->ysize = extent.height;
  }

  HIP_RETURN(status, *pitchedDevPtr);
}

amd::Image* ihipImageCreate(const cl_channel_order channelOrder, const cl_channel_type channelType,
                            const cl_mem_object_type imageType, const size_t imageWidth,
                            const size_t imageHeight, const size_t imageDepth,
                            const size_t imageArraySize, const size_t imageRowPitch,
                            const size_t imageSlicePitch, const uint32_t numMipLevels,
                            const size_t offset, amd::Memory* buffer, hipError_t& status) {
  status = hipSuccess;
  const amd::Image::Format imageFormat({channelOrder, channelType});
  if (!imageFormat.isValid()) {
    LogPrintfError("Invalid Image format for channel Order:%u Type:%u", channelOrder, channelType);
    status = hipErrorInvalidValue;
    return nullptr;
  }

  amd::Context& context = *hip::getCurrentDevice()->asContext();
  if (!imageFormat.isSupported(context, imageType)) {
    LogPrintfError("Image type: %u not supported", imageType);
    status = hipErrorInvalidValue;
    return nullptr;
  }

  const std::vector<amd::Device*>& devices = context.devices();
  if (!devices[0]->info().imageSupport_) {
    LogPrintfError("Device: 0x%x does not support image", devices[0]);
    status = hipErrorNotSupported;
    return nullptr;
  }

  if (!amd::Image::validateDimensions(devices, imageType, imageWidth, imageHeight, imageDepth,
                                      imageArraySize)) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_RESOURCE, "Image does not have valid dimensions");
    status = hipErrorInvalidValue;
    return nullptr;
  }

  if (numMipLevels > 0) {
    size_t max_dim = std::max(std::max(imageWidth, imageHeight), imageDepth);
    size_t mip_levels = 0;
    for (mip_levels = 0; max_dim > 0; max_dim >>= 1, mip_levels++);
    // empty for loop

    if (mip_levels < numMipLevels) {
      LogPrintfError("Invalid Mip Levels: %d", numMipLevels);
      status = hipErrorInvalidValue;
      return nullptr;
    }
  }

  // TODO validate the image descriptor.
  bool isExternalBuffer = buffer != nullptr ? buffer->isInterop() : false;
  amd::Image* image = nullptr;
  if (isExternalBuffer) {
    // We will create mipmap image view on top of external buffer which is from Vulkan or D3D
    // image. The buffer contains subchunks of tiled image, or it's just a linear image. Lower
    // level PAL will infer memory layout (offset, pitch, slice pitch, size) for each level
    // array in terms of tiling mode(linear or optimal), extent, format and mipmap levels.
    // Note that RocR will support mipmap in the future.
    switch (imageType) {
      case CL_MEM_OBJECT_IMAGE1D:
      case CL_MEM_OBJECT_IMAGE2D:
      case CL_MEM_OBJECT_IMAGE3D:
        image = new (buffer->getContext())
            amd::Image(*buffer->asBuffer(), imageType, CL_MEM_READ_WRITE, imageFormat, imageWidth,
                       (imageHeight == 0) ? 1 : imageHeight, (imageDepth == 0) ? 1 : imageDepth,
                       imageRowPitch, imageSlicePitch, numMipLevels, offset);
        break;
      default:
        LogPrintfError("Cannot create image of imageType: 0x%x for external buffer", imageType);
    }
  } else if (buffer != nullptr) {
    switch (imageType) {
      case CL_MEM_OBJECT_IMAGE1D_BUFFER:
      case CL_MEM_OBJECT_IMAGE2D:
        image = new (buffer->getContext())
            amd::Image(*buffer->asBuffer(), imageType, CL_MEM_READ_WRITE, imageFormat,
                       (imageWidth == 0) ? 1 : imageWidth, (imageHeight == 0) ? 1 : imageHeight,
                       (imageDepth == 0) ? 1 : imageDepth, imageRowPitch, imageSlicePitch,
                       numMipLevels, offset);
        break;
      default:
        LogPrintfError("Cannot create image of imageType: 0x%x", imageType);
    }
  } else {
    switch (imageType) {
      case CL_MEM_OBJECT_IMAGE1D:
      case CL_MEM_OBJECT_IMAGE2D:
      case CL_MEM_OBJECT_IMAGE3D:
        image = new (context)
            amd::Image(context, imageType, CL_MEM_READ_WRITE, imageFormat, imageWidth,
                       (imageHeight == 0) ? 1 : imageHeight, (imageDepth == 0) ? 1 : imageDepth,
                       imageWidth * imageFormat.getElementSize(),               /* row pitch */
                       imageWidth * imageHeight * imageFormat.getElementSize(), /* slice pitch */
                       numMipLevels);
        break;
      case CL_MEM_OBJECT_IMAGE1D_ARRAY:
        image = new (context)
            amd::Image(context, imageType, CL_MEM_READ_WRITE, imageFormat, imageWidth,
                       imageArraySize, 1, /* image depth */
                       imageWidth * imageFormat.getElementSize(),
                       imageWidth * imageHeight * imageFormat.getElementSize(), numMipLevels);
        break;
      case CL_MEM_OBJECT_IMAGE2D_ARRAY:
        image = new (context)
            amd::Image(context, imageType, CL_MEM_READ_WRITE, imageFormat, imageWidth, imageHeight,
                       imageArraySize, imageWidth * imageFormat.getElementSize(),
                       imageWidth * imageHeight * imageFormat.getElementSize(), numMipLevels);
        break;
      default:
        LogPrintfError("Cannot create image of imageType: 0x%x", imageType);
    }
  }

  amd::Memory::ErrorCode errorCode = amd::Memory::kErrorNone;
  if (!image->create(nullptr, false, false, false, &errorCode)) {
    LogPrintfError("Cannot create image: 0x%x", image);
    if (errorCode == amd::Memory::kErrorImagePitchUnsupported) {
      status = hipErrorNotSupported;
    } else {
      status = hipErrorOutOfMemory;
    }
    delete image;
    return nullptr;
  }
  // Save device ID image was creted on
  image->getUserData().deviceId = hip::getCurrentDevice()->deviceId();
  return image;
}

hipError_t ihipArrayCreate(hipArray_t* array, const HIP_ARRAY3D_DESCRIPTOR* pAllocateArray,
                           unsigned int numMipmapLevels) {
  if (!array || !pAllocateArray) {
    return hipErrorInvalidValue;
  }
  // NumChannels specifies the number of packed components per HIP array element; it may be 1, 2, or
  // 4;
  if ((pAllocateArray->NumChannels != 1) && (pAllocateArray->NumChannels != 2) &&
      (pAllocateArray->NumChannels != 4)) {
    return hipErrorInvalidValue;
  }
  unsigned int flags = hipArrayDefault | hipArrayLayered | hipArraySurfaceLoadStore |
                       hipArrayTextureGather;  // hipArrayCubemap isn't supported
  if (pAllocateArray->Flags & (~flags)) {
    return hipErrorInvalidValue;
  }
  if (pAllocateArray->Flags & hipArrayTextureGather) {
    // hipArrayTextureGather only works for 2D
    if (pAllocateArray->Width == 0 || pAllocateArray->Height == 0 || pAllocateArray->Depth > 0)
      return hipErrorInvalidValue;
  }

  const cl_channel_order channelOrder = hip::getCLChannelOrder(pAllocateArray->NumChannels, 0);
  const cl_channel_type channelType =
      hip::getCLChannelType(pAllocateArray->Format, hipReadModeElementType);
  const cl_mem_object_type imageType = hip::getCLMemObjectType(
      pAllocateArray->Width, pAllocateArray->Height, pAllocateArray->Depth, pAllocateArray->Flags);
  hipError_t status = hipSuccess;
  amd::Image* image = ihipImageCreate(channelOrder, channelType, imageType, pAllocateArray->Width,
                                      pAllocateArray->Height, pAllocateArray->Depth,
                                      // The number of layers is determined by the depth extent.
                                      pAllocateArray->Depth,       /* array size */
                                      0,                           /* row pitch */
                                      0,                           /* slice pitch */
                                      numMipmapLevels, 0, nullptr, /* buffer */
                                      status);

  if (image == nullptr) {
    return status;
  }

  cl_mem memObj = as_cl<amd::Memory>(image);
  *array = new hipArray{reinterpret_cast<void*>(memObj)};

  // It is UB to call hipGet*() on an array created via hipArrayCreate()/hipArray3DCreate().
  // This is due to hip not differentiating between runtime and driver types.
  // TODO change the hipArray struct in driver_types.h.
  (*array)->desc = hip::getChannelFormatDesc(pAllocateArray->NumChannels, pAllocateArray->Format);
  (*array)->width = pAllocateArray->Width;
  (*array)->height = pAllocateArray->Height;
  (*array)->depth = pAllocateArray->Depth;
  (*array)->Format = pAllocateArray->Format;
  (*array)->NumChannels = pAllocateArray->NumChannels;
  (*array)->flags = pAllocateArray->Flags;
  {
    amd::ScopedLock lock(hipArraySetLock);
    hip::hipArraySet.insert(*array);
  }
  return hipSuccess;
}

hipError_t hipArrayCreate(hipArray_t* array, const HIP_ARRAY_DESCRIPTOR* pAllocateArray) {
  HIP_INIT_API(hipArrayCreate, array, pAllocateArray);
  if (pAllocateArray == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_ARRAY3D_DESCRIPTOR desc = {
      pAllocateArray->Width,  pAllocateArray->Height,      0, /* Depth */
      pAllocateArray->Format, pAllocateArray->NumChannels, hipArrayDefault /* Flags */};

  HIP_RETURN(ihipArrayCreate(array, &desc, 0));
}


hipError_t hipMallocArray(hipArray_t* array, const hipChannelFormatDesc* desc, size_t width,
                          size_t height, unsigned int flags) {
  HIP_INIT_API(hipMallocArray, array, desc, width, height, flags);
  if (array == nullptr || desc == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_ARRAY3D_DESCRIPTOR allocateArray = {width,
                                          height,
                                          0, /* Depth */
                                          hip::getArrayFormat(*desc),
                                          hip::getNumChannels(*desc),
                                          flags};
  if (!hip::CheckArrayFormat(*desc)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN(ihipArrayCreate(array, &allocateArray, 0 /* numMipLevels */));
}

hipError_t hipArray3DCreate(hipArray_t* array, const HIP_ARRAY3D_DESCRIPTOR* pAllocateArray) {
  HIP_INIT_API(hipArray3DCreate, array, pAllocateArray);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  if (pAllocateArray == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN(ihipArrayCreate(array, pAllocateArray, 0 /* numMipLevels */));
}

hipError_t hipMalloc3DArray(hipArray_t* array, const hipChannelFormatDesc* desc, hipExtent extent,
                            unsigned int flags) {
  HIP_INIT_API(hipMalloc3DArray, array, desc, extent, flags);
  if (array == nullptr || desc == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_ARRAY3D_DESCRIPTOR allocateArray = {extent.width,
                                          extent.height,
                                          extent.depth,
                                          hip::getArrayFormat(*desc),
                                          hip::getNumChannels(*desc),
                                          flags};
  if (!hip::CheckArrayFormat(*desc)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(ihipArrayCreate(array, &allocateArray, 0));
}

hipError_t hipHostGetFlags(unsigned int* flagsPtr, void* hostPtr) {
  HIP_INIT_API(hipHostGetFlags, flagsPtr, hostPtr);

  if (flagsPtr == nullptr || hostPtr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  size_t offset = 0;
  amd::Memory* svmMem = getMemoryObject(hip::getCurrentDevice(), hostPtr, offset);

  if (svmMem == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  // To match with Nvidia behaviour validate that hostPtr passed
  // was allocated using hipHostAlloc(), and not hipMalloc()
  if (!(svmMem->getMemFlags() & CL_MEM_SVM_FINE_GRAIN_BUFFER)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  // Retrieve HIP memory flags
  *flagsPtr = svmMem->getUserData().flags;

  HIP_RETURN(hipSuccess);
}

hipError_t ihipHostRegister(void* hostPtr, size_t sizeBytes, unsigned int flags) {
  if (hostPtr == nullptr || sizeBytes == 0 ||
      flags & ~(hipHostRegisterPortable | hipHostRegisterMapped | hipExtHostRegisterCoarseGrained |
                hipExtHostRegisterUncached | hipHostRegisterIoMemory)) {
    return hipErrorInvalidValue;
  } else {
    // Reject duplicate/overlapping registration of the same host range.
    if (amd::MemObjMap::FindOverlap(hostPtr, sizeBytes) != nullptr) {
      return hipErrorHostMemoryAlreadyRegistered;
    }

    unsigned int memFlags = CL_MEM_USE_HOST_PTR | CL_MEM_SVM_ATOMICS;
    if (flags & hipExtHostRegisterUncached) {
      if (IS_WINDOWS) {
        return hipErrorInvalidValue;
      }
      memFlags |= ROCCLR_MEM_HSA_UNCACHED;
    } else if (flags & hipHostRegisterIoMemory) {
      if (IS_WINDOWS) {
        return hipErrorInvalidValue;
      }
      memFlags |= ROCCLR_MEM_IO_MEMORY;
    }

    if (flags & hipExtHostRegisterCoarseGrained) {
      memFlags &= ~CL_MEM_SVM_ATOMICS;
    }

    amd::Memory* mem =
        new (*hip::host_context) amd::Buffer(*hip::host_context, memFlags, sizeBytes);

    constexpr bool sysMemAlloc = false;
    constexpr bool skipAlloc = false;
    constexpr bool forceAlloc = true;
    if (!mem->create(hostPtr, sysMemAlloc, skipAlloc, forceAlloc)) {
      mem->release();
      LogPrintfError("Cannot create memory for size: %u with flags: %d", sizeBytes, flags);
      return hipErrorInvalidValue;
    }

    amd::MemObjMap::AddMemObj(hostPtr, mem);
    for (const auto& device : g_devices) {
      // Each device maintains its own VA->memory mapping to avoid conflicts
      amd::Device* amdDevice = device->devices()[0];
      const device::Memory* devMem = mem->getDeviceMemory(*amdDevice);
      if (devMem != nullptr) {
        void* vAddr = reinterpret_cast<void*>(devMem->virtualAddress());
        if (hostPtr != vAddr) {
          if (IS_WINDOWS) {
            amdDevice->AddDevMemObj(vAddr, mem);
          } else {
            if (amd::MemObjMap::FindMemObj(vAddr) == nullptr) {
              amd::MemObjMap::AddMemObj(vAddr, mem);
            }
          }
        }
      }
    }


    if (mem != nullptr) {
      mem->getUserData().deviceId = hip::getCurrentDevice()->deviceId();
      // Save the HIP memory flags so that they can be accessed later
      mem->getUserData().flags = flags;
    }
    return hipSuccess;
  }
}

hipError_t hipHostRegister(void* hostPtr, size_t sizeBytes, unsigned int flags) {
  HIP_INIT_API(hipHostRegister, hostPtr, sizeBytes, flags);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipHostRegister(hostPtr, sizeBytes, flags));
}

hipError_t ihipHostUnregister(void* hostPtr) {
  if (hostPtr == nullptr) {
    return hipErrorInvalidValue;
  }
  size_t offset = 0;
  amd::Memory* mem = getMemoryObject(hip::getCurrentDevice(), hostPtr, offset);

  if (mem != nullptr) {
    // Wait on the device, associated with the current memory object during allocation
    g_devices[mem->getUserData().deviceId]->SyncAllStreams();

    amd::MemObjMap::RemoveMemObj(hostPtr);
    for (const auto& device : g_devices) {
      // Remove device VA from per-device map
      amd::Device* amdDevice = device->devices()[0];
      const device::Memory* devMem = mem->getDeviceMemory(*amdDevice);
      if (devMem != nullptr) {
        void* vAddr = reinterpret_cast<void*>(devMem->virtualAddress());
        if (vAddr != hostPtr) {
          if (IS_WINDOWS) {
            amdDevice->RemoveDevMemObj(vAddr);
          } else {
            if (amd::MemObjMap::FindMemObj(vAddr)) {
              amd::MemObjMap::RemoveMemObj(vAddr);
            }
          }
        }
      }
    }
    mem->release();
    return hipSuccess;
  }

  LogPrintfError("Cannot unregister host_ptr: 0x%x", hostPtr);
  return hipErrorHostMemoryNotRegistered;
}


hipError_t hipHostUnregister(void* hostPtr) {
  HIP_INIT_API(hipHostUnregister, hostPtr);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipHostUnregister(hostPtr));
}

hipError_t hipHostAlloc(void** ptr, size_t sizeBytes, unsigned int flags) {
  HIP_INIT_API(hipHostAlloc, ptr, sizeBytes, flags);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  if (ptr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (flags & ~(hipHostAllocPortable | hipHostAllocMapped | hipHostAllocWriteCombined |
                hipHostAllocUncached)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  hipError_t status = ihipHostMalloc(ptr, sizeBytes, flags);
  HIP_RETURN_DURATION(status, ReturnPtrValue(ptr));
}

hipError_t hipMemcpyAsync_common(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                                 hipStream_t stream) {
  CHECK_STREAM_DETACHED(stream);
  STREAM_CAPTURE(hipMemcpyAsync, stream, dst, src, sizeBytes, kind);

  if (static_cast<uint32_t>(kind) > hipMemcpyDefault && kind != hipMemcpyDeviceToDeviceNoCU) {
    return hipErrorInvalidMemcpyDirection;
  }
  getStreamPerThread(stream);
  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    return hipErrorInvalidValue;
  }
  return ihipMemcpy(dst, src, sizeBytes, kind, *hip_stream, true);
}

inline hipError_t ihipMemcpySymbol_validate(const void* symbol, size_t sizeBytes, size_t offset,
                                            size_t& sym_size, hipDeviceptr_t& device_ptr) {
  HIP_RETURN_ONFAIL(PlatformState::Instance().StatCO().
                    GetGlobalVar(symbol, ihipGetDevice(), &device_ptr, &sym_size));

  /* Size Check to make sure offset is correct */
  if ((offset + sizeBytes) > sym_size) {
    LogPrintfError("Trying to access out of bounds, offset: %u sizeBytes: %u sym_size: %u", offset,
                   sizeBytes, sym_size);
    HIP_RETURN(hipErrorInvalidValue);
  }

  device_ptr = reinterpret_cast<address>(device_ptr) + offset;
  return hipSuccess;
}

hipError_t hipMemcpyToSymbol_common(const void* symbol, const void* src, size_t sizeBytes,
                                    size_t offset, hipMemcpyKind kind,
                                    hipStream_t stream = nullptr) {
  CHECK_STREAM_CAPTURING();

  if (kind != hipMemcpyHostToDevice && kind != hipMemcpyDeviceToDevice &&
      kind != hipMemcpyDeviceToDeviceNoCU) {
    HIP_RETURN(hipErrorInvalidMemcpyDirection);
  }

  size_t sym_size = 0;
  hipDeviceptr_t device_ptr = nullptr;

  hipError_t status = ihipMemcpySymbol_validate(symbol, sizeBytes, offset, sym_size, device_ptr);
  if (status != hipSuccess) {
    return status;
  }

  /* Copy memory from source to destination address */
  return hipMemcpy_common(device_ptr, src, sizeBytes, kind, stream);
}

hipError_t hipMemcpyToSymbol(const void* symbol, const void* src, size_t sizeBytes, size_t offset,
                             hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpyToSymbol, symbol, src, sizeBytes, offset, kind);
  HIP_RETURN_DURATION(hipMemcpyToSymbol_common(symbol, src, sizeBytes, offset, kind));
}

hipError_t hipMemcpyToSymbol_spt(const void* symbol, const void* src, size_t sizeBytes,
                                 size_t offset, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpyToSymbol, symbol, src, sizeBytes, offset, kind);
  HIP_RETURN_DURATION(
      hipMemcpyToSymbol_common(symbol, src, sizeBytes, offset, kind, getPerThreadDefaultStream()));
}

hipError_t hipMemcpyFromSymbol_common(void* dst, const void* symbol, size_t sizeBytes,
                                      size_t offset, hipMemcpyKind kind,
                                      hipStream_t stream = nullptr) {
  CHECK_STREAM_CAPTURING();

  if (kind != hipMemcpyDeviceToHost && kind != hipMemcpyDeviceToDevice &&
      kind != hipMemcpyDeviceToDeviceNoCU) {
    HIP_RETURN(hipErrorInvalidMemcpyDirection);
  }

  size_t sym_size = 0;
  hipDeviceptr_t device_ptr = nullptr;

  hipError_t status = ihipMemcpySymbol_validate(symbol, sizeBytes, offset, sym_size, device_ptr);
  if (status != hipSuccess) {
    return status;
  }

  /* Copy memory from source to destination address */
  return hipMemcpy_common(dst, device_ptr, sizeBytes, kind, stream);
}

hipError_t hipMemcpyFromSymbol(void* dst, const void* symbol, size_t sizeBytes, size_t offset,
                               hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpyFromSymbol, symbol, dst, sizeBytes, offset, kind);
  HIP_RETURN_DURATION(hipMemcpyFromSymbol_common(dst, symbol, sizeBytes, offset, kind));
}

hipError_t hipMemcpyFromSymbol_spt(void* dst, const void* symbol, size_t sizeBytes, size_t offset,
                                   hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpyFromSymbol, symbol, dst, sizeBytes, offset, kind);
  HIP_RETURN_DURATION(hipMemcpyFromSymbol_common(dst, symbol, sizeBytes, offset, kind,
                                                 getPerThreadDefaultStream()));
}

hipError_t hipMemcpyToSymbolAsync_common(const void* symbol, const void* src, size_t sizeBytes,
                                         size_t offset, hipMemcpyKind kind, hipStream_t stream) {
  CHECK_STREAM_DETACHED(stream);
  STREAM_CAPTURE(hipMemcpyToSymbolAsync, stream, symbol, src, sizeBytes, offset, kind);

  if (kind != hipMemcpyHostToDevice && kind != hipMemcpyDeviceToDevice &&
      kind != hipMemcpyDeviceToDeviceNoCU) {
    return hipErrorInvalidMemcpyDirection;
  }

  size_t sym_size = 0;
  hipDeviceptr_t device_ptr = nullptr;

  hipError_t status = ihipMemcpySymbol_validate(symbol, sizeBytes, offset, sym_size, device_ptr);
  if (status != hipSuccess) {
    return status;
  }

  return hipMemcpyAsync_common(device_ptr, src, sizeBytes, kind, stream);
}

hipError_t hipMemcpyToSymbolAsync(const void* symbol, const void* src, size_t sizeBytes,
                                  size_t offset, hipMemcpyKind kind, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyToSymbolAsync, symbol, src, sizeBytes, offset, kind, stream);
  HIP_RETURN_DURATION(hipMemcpyToSymbolAsync_common(symbol, src, sizeBytes, offset, kind, stream));
}

hipError_t hipMemcpyToSymbolAsync_spt(const void* symbol, const void* src, size_t sizeBytes,
                                      size_t offset, hipMemcpyKind kind, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyToSymbolAsync, symbol, src, sizeBytes, offset, kind, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  HIP_RETURN_DURATION(hipMemcpyToSymbolAsync_common(symbol, src, sizeBytes, offset, kind, stream));
}

hipError_t hipMemcpyFromSymbolAsync_common(void* dst, const void* symbol, size_t sizeBytes,
                                           size_t offset, hipMemcpyKind kind, hipStream_t stream) {
  CHECK_STREAM_DETACHED(stream);
  STREAM_CAPTURE(hipMemcpyFromSymbolAsync, stream, dst, symbol, sizeBytes, offset, kind);

  if (kind != hipMemcpyDeviceToHost && kind != hipMemcpyDeviceToDevice &&
      kind != hipMemcpyDeviceToDeviceNoCU) {
    return hipErrorInvalidMemcpyDirection;
  }

  size_t sym_size = 0;
  hipDeviceptr_t device_ptr = nullptr;

  hipError_t status = ihipMemcpySymbol_validate(symbol, sizeBytes, offset, sym_size, device_ptr);
  if (status != hipSuccess) {
    return status;
  }

  /* Copy memory from source to destination address */
  return hipMemcpyAsync(dst, device_ptr, sizeBytes, kind, stream);
}

hipError_t hipMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t sizeBytes, size_t offset,
                                    hipMemcpyKind kind, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyFromSymbolAsync, dst, symbol, sizeBytes, offset, kind, stream);
  HIP_RETURN_DURATION(
      hipMemcpyFromSymbolAsync_common(dst, symbol, sizeBytes, offset, kind, stream));
}

hipError_t hipMemcpyFromSymbolAsync_spt(void* dst, const void* symbol, size_t sizeBytes,
                                        size_t offset, hipMemcpyKind kind, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyFromSymbolAsync, dst, symbol, sizeBytes, offset, kind, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  HIP_RETURN_DURATION(
      hipMemcpyFromSymbolAsync_common(dst, symbol, sizeBytes, offset, kind, stream));
}

hipError_t hipMemcpyHtoD(hipDeviceptr_t dstDevice, const void* srcHost, size_t ByteCount) {
  HIP_INIT_API(hipMemcpyHtoD, dstDevice, srcHost, ByteCount);
  CHECK_STREAM_CAPTURING();
  hip::Stream* stream = hip::getStream(nullptr);
  if (stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN_DURATION(ihipMemcpy(dstDevice, srcHost, ByteCount, hipMemcpyHostToDevice, *stream));
}

hipError_t hipMemcpyDtoH(void* dstHost, hipDeviceptr_t srcDevice, size_t ByteCount) {
  HIP_INIT_API(hipMemcpyDtoH, dstHost, srcDevice, ByteCount);
  CHECK_STREAM_CAPTURING();
  hip::Stream* stream = hip::getStream(nullptr);
  if (stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN_DURATION(ihipMemcpy(dstHost, srcDevice, ByteCount, hipMemcpyDeviceToHost, *stream));
}

hipError_t hipMemcpyDtoD(hipDeviceptr_t dstDevice, hipDeviceptr_t srcDevice, size_t ByteCount) {
  HIP_INIT_API(hipMemcpyDtoD, dstDevice, srcDevice, ByteCount);
  CHECK_STREAM_CAPTURING();
  hip::Stream* stream = hip::getStream(nullptr);
  if (stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN_DURATION(
      ihipMemcpy(dstDevice, srcDevice, ByteCount, hipMemcpyDeviceToDevice, *stream));
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                          hipStream_t stream) {
  HIP_INIT_API(hipMemcpyAsync, dst, src, sizeBytes, kind, stream);
  HIP_RETURN_DURATION(hipMemcpyAsync_common(dst, src, sizeBytes, kind, stream));
}

hipError_t hipMemcpyAsync_spt(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                              hipStream_t stream) {
  HIP_INIT_API(hipMemcpyAsync, dst, src, sizeBytes, kind, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  HIP_RETURN_DURATION(hipMemcpyAsync_common(dst, src, sizeBytes, kind, stream));
}

hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t dstDevice, const void* srcHost, size_t ByteCount,
                              hipStream_t stream) {
  HIP_INIT_API(hipMemcpyHtoDAsync, dstDevice, srcHost, ByteCount, stream);
  CHECK_STREAM_DETACHED_API(stream);
  hipMemcpyKind kind = hipMemcpyHostToDevice;
  STREAM_CAPTURE(hipMemcpyHtoDAsync, stream, dstDevice, srcHost, ByteCount, kind);
  if (static_cast<uint32_t>(kind) > hipMemcpyDefault && kind != hipMemcpyDeviceToDeviceNoCU) {
    HIP_RETURN(hipErrorInvalidMemcpyDirection);
  }
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorContextIsDestroyed);
  }
  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN_DURATION(ihipMemcpy(dstDevice, srcHost, ByteCount, kind, *hip_stream, true));
}

hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t dstDevice, hipDeviceptr_t srcDevice, size_t ByteCount,
                              hipStream_t stream) {
  HIP_INIT_API(hipMemcpyDtoDAsync, dstDevice, srcDevice, ByteCount, stream);
  CHECK_STREAM_DETACHED_API(stream);
  hipMemcpyKind kind = hipMemcpyDeviceToDevice;
  STREAM_CAPTURE(hipMemcpyDtoDAsync, stream, dstDevice, srcDevice, ByteCount, kind);
  if (static_cast<uint32_t>(kind) > hipMemcpyDefault && kind != hipMemcpyDeviceToDeviceNoCU) {
    HIP_RETURN(hipErrorInvalidMemcpyDirection);
  }
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorContextIsDestroyed);
  }
  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN_DURATION(ihipMemcpy(dstDevice, srcDevice, ByteCount, kind, *hip_stream, true));
}

hipError_t hipMemcpyDtoHAsync(void* dstHost, hipDeviceptr_t srcDevice, size_t ByteCount,
                              hipStream_t stream) {
  HIP_INIT_API(hipMemcpyDtoHAsync, dstHost, srcDevice, ByteCount, stream);
  CHECK_STREAM_DETACHED_API(stream);
  hipMemcpyKind kind = hipMemcpyDeviceToHost;
  STREAM_CAPTURE(hipMemcpyDtoHAsync, stream, dstHost, srcDevice, ByteCount, kind);
  if (static_cast<uint32_t>(kind) > hipMemcpyDefault && kind != hipMemcpyDeviceToDeviceNoCU) {
    HIP_RETURN(hipErrorInvalidMemcpyDirection);
  }
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorContextIsDestroyed);
  }
  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN_DURATION(ihipMemcpy(dstHost, srcDevice, ByteCount, kind, *hip_stream, true));
}

hipError_t ihipMemcpyAtoDCommand(amd::Command*& command, void* dstDevice, amd::Coord3D dstOrigin,
                                 amd::Image* srcImage, amd::Coord3D srcOrigin,
                                 amd::Coord3D copyRegion, amd::BufferRect srcRect,
                                 amd::BufferRect dstRect, hip::Stream* stream) {
  size_t dOffset = 0;
  amd::Memory* dstMemory = getMemoryObject(hip::getCurrentDevice(), dstDevice, dOffset);

  amd::CopyMemoryCommand* cpyMemCmd = new amd::CopyMemoryCommand(
      *stream, CL_COMMAND_COPY_IMAGE_TO_BUFFER, amd::Command::EventWaitList{}, *srcImage,
      *dstMemory, srcOrigin, dstOrigin, copyRegion, srcRect, dstRect);

  if (!cpyMemCmd->validatePeerMemory()) {
    delete cpyMemCmd;
    return hipErrorInvalidValue;
  }
  command = cpyMemCmd;
  return hipSuccess;
}

hipError_t ihipMemcpyDtoACommand(amd::Command*& command, amd::Image* dstImage,
                                 amd::Coord3D dstOrigin, void* srcDevice, amd::Coord3D srcOrigin,
                                 amd::Coord3D copyRegion, amd::BufferRect srcRect,
                                 amd::BufferRect dstRect, hip::Stream* stream) {
  size_t sOffset = 0;
  amd::Memory* srcMemory = getMemoryObject(hip::getCurrentDevice(), srcDevice, sOffset);

  amd::CopyMemoryCommand* cpyMemCmd = new amd::CopyMemoryCommand(
      *stream, CL_COMMAND_COPY_BUFFER_TO_IMAGE, amd::Command::EventWaitList{}, *srcMemory,
      *dstImage, srcOrigin, dstOrigin, copyRegion, srcRect, dstRect);

  if (!cpyMemCmd->validatePeerMemory()) {
    delete cpyMemCmd;
    return hipErrorInvalidValue;
  }
  command = cpyMemCmd;
  return hipSuccess;
}

hipError_t ihipMemcpyDtoDCommand(amd::Command*& command, void* dstDevice, void* srcDevice,
                                 amd::Coord3D copyRegion, amd::BufferRect srcRect,
                                 amd::BufferRect dstRect, hip::Stream* stream) {
  size_t srcOffset = 0;
  size_t dstOffset = 0;
  amd::Memory* srcMemory = nullptr;
  amd::Memory* dstMemory = nullptr;
  getMemoryObjectPairs(hip::getCurrentDevice(), srcDevice, dstDevice, srcMemory, dstMemory, srcOffset, dstOffset);

  amd::Command::EventWaitList waitList;
  amd::CopyMemoryCommand* copyCommand;
  amd::Device* queueDevice = &stream->device();
  amd::Coord3D srcStart(srcRect.start_, 0, 0);
  amd::Coord3D dstStart(dstRect.start_, 0, 0);

  bool p2pcopy = false;
  // Check if the queue device doesn't match the device on any memory object.
  // And any of them are not host allocation.
  // Hence it's a P2P transfer, because the app has requested access to another GPU
  if ((srcMemory->GetDeviceById() != dstMemory->GetDeviceById()) &&
      ((srcMemory->getContext().devices().size() == 1) &&
       (dstMemory->getContext().devices().size() == 1))) {
    copyCommand =
        new amd::CopyMemoryP2PCommand(*stream, CL_COMMAND_COPY_BUFFER_RECT, waitList, *srcMemory,
                                      *dstMemory, srcStart, dstStart, copyRegion, srcRect, dstRect);
    p2pcopy = true;
  } else {
    hip::Stream* pStream = stream;
    if ((srcMemory->GetDeviceById() == dstMemory->GetDeviceById()) &&
        (queueDevice != srcMemory->GetDeviceById())) {
      pStream = hip::getNullStream(srcMemory->GetDeviceById()->context());
      amd::Command* cmd = stream->getLastQueuedCommand(true);
      if (cmd != nullptr) {
        waitList.push_back(cmd);
      }
    } else if (srcMemory->GetDeviceById() != dstMemory->GetDeviceById()) {
      // Scenarios such as DtoH where dst is pinned memory
      if ((queueDevice != srcMemory->GetDeviceById()) &&
          (dstMemory->getContext().devices().size() != 1)) {
        pStream = hip::getNullStream(srcMemory->GetDeviceById()->context());
        amd::Command* cmd = stream->getLastQueuedCommand(true);
        if (cmd != nullptr) {
          waitList.push_back(cmd);
        }
        // Scenarios such as HtoD where src is pinned memory
      } else if ((queueDevice != dstMemory->GetDeviceById()) &&
                 (srcMemory->getContext().devices().size() != 1)) {
        pStream = hip::getNullStream(dstMemory->GetDeviceById()->context());
        amd::Command* cmd = stream->getLastQueuedCommand(true);
        if (cmd != nullptr) {
          waitList.push_back(cmd);
        }
      }
    }
    copyCommand =
        new amd::CopyMemoryCommand(*pStream, CL_COMMAND_COPY_BUFFER_RECT, waitList, *srcMemory,
                                   *dstMemory, srcStart, dstStart, copyRegion, srcRect, dstRect);
  }

  if (copyCommand == nullptr) {
    return hipErrorOutOfMemory;
  }
  // Make sure runtime has valid memory for the command execution. P2P access
  // requires page table mapping on the current device to another GPU memory
  if ((p2pcopy && !static_cast<amd::CopyMemoryP2PCommand*>(copyCommand)->validateMemory()) ||
      (!p2pcopy && !copyCommand->validatePeerMemory())) {
    delete copyCommand;
    return hipErrorInvalidValue;
  }
  if (waitList.size() > 0) {
    waitList[0]->release();
  }
  command = copyCommand;
  return hipSuccess;
}

hipError_t ihipMemcpyDtoHCommand(amd::Command*& command, void* dstHost, amd::Coord3D dstOrigin,
                                 void* srcDevice, amd::Coord3D srcOrigin, amd::Coord3D copyRegion,
                                 amd::BufferRect srcRect, amd::BufferRect dstRect,
                                 hip::Stream* stream, bool isAsync = false) {
  size_t sOffset = 0;
  size_t dOffset = 0;
  amd::Memory* srcMemory = nullptr;
  amd::Memory* dstMemory = nullptr;
  getMemoryObjectPairs(hip::getCurrentDevice(), srcDevice, dstHost, srcMemory, dstMemory, sOffset, dOffset);

  amd::Coord3D srcStart(srcRect.start_, 0, 0);
  amd::CopyMetadata copyMetadata(isAsync, amd::CopyMetadata::CopyEnginePreference::NONE);
  if (dstMemory) {
    amd::CopyMemoryCommand* copyCommand = new amd::CopyMemoryCommand(
        *stream, CL_COMMAND_COPY_BUFFER_RECT, amd::Command::EventWaitList{}, *srcMemory, *dstMemory,
        srcOrigin, dstOrigin, copyRegion, srcRect, dstRect, copyMetadata);
    command = copyCommand;
  } else {
    amd::Command::EventWaitList waitList;
    auto* pStream = hip::getNullStream(srcMemory->GetDeviceById()->context());
    if (stream->DeviceId() != srcMemory->getUserData().deviceId) {
      amd::Command* cmd = pStream->getLastQueuedCommand(true);
      if (cmd != nullptr) {
        waitList.push_back(cmd);
      }
    }

    amd::ReadMemoryCommand* readCommand =
        new amd::ReadMemoryCommand(*stream, CL_COMMAND_READ_BUFFER_RECT, waitList, *srcMemory,
                                   srcStart, copyRegion, dstHost, srcRect, dstRect, copyMetadata);
    if (readCommand == nullptr) {
      return hipErrorOutOfMemory;
    }

    if (!readCommand->validatePeerMemory()) {
      delete readCommand;
      return hipErrorInvalidValue;
    }
    command = readCommand;

    if (!waitList.empty()) {
      waitList[0]->release();
    }
  }

  return hipSuccess;
}

hipError_t ihipMemcpyHtoDCommand(amd::Command*& command, void* dstDevice, amd::Coord3D dstOrigin,
                                 const void* srcHost, amd::Coord3D srcOrigin,
                                 amd::Coord3D copyRegion, amd::BufferRect srcRect,
                                 amd::BufferRect dstRect, hip::Stream* stream,
                                 bool isAsync = false) {
  size_t sOffset = 0;
  size_t dOffset = 0;
  amd::Memory* srcMemory = nullptr;
  amd::Memory* dstMemory = nullptr;
  getMemoryObjectPairs(hip::getCurrentDevice(), srcHost, dstDevice, srcMemory, dstMemory, sOffset, dOffset);

  amd::Coord3D dstStart(dstRect.start_, 0, 0);
  amd::CopyMetadata copyMetadata(isAsync, amd::CopyMetadata::CopyEnginePreference::NONE);
  if (srcMemory) {
    amd::CopyMemoryCommand* copyCommand = new amd::CopyMemoryCommand(
        *stream, CL_COMMAND_COPY_BUFFER_RECT, amd::Command::EventWaitList{}, *srcMemory, *dstMemory,
        srcOrigin, dstOrigin, copyRegion, srcRect, dstRect, copyMetadata);
    command = copyCommand;
  } else {
    amd::WriteMemoryCommand* writeCommand = new amd::WriteMemoryCommand(
        *stream, CL_COMMAND_WRITE_BUFFER_RECT, amd::Command::EventWaitList{}, *dstMemory, dstStart,
        copyRegion, srcHost, dstRect, srcRect, copyMetadata);
    if (!writeCommand->validatePeerMemory()) {
      delete writeCommand;
      return hipErrorInvalidValue;
    }
    command = writeCommand;
  }

  return hipSuccess;
}

hipError_t ihipMemcpyHtoH(void* dstHost, const void* srcHost, amd::Coord3D copyRegion,
                          amd::BufferRect srcRect, amd::BufferRect dstRect, hip::Stream* stream) {
  if (stream) {
    stream->finish();
  }

  for (size_t slice = 0; slice < copyRegion[2]; slice++) {
    for (size_t row = 0; row < copyRegion[1]; row++) {
      const void* srcRow = static_cast<const char*>(srcHost) + srcRect.start_ +
                           row * srcRect.rowPitch_ + slice * srcRect.slicePitch_;
      void* dstRow = static_cast<char*>(dstHost) + dstRect.start_ + row * dstRect.rowPitch_ +
                     slice * dstRect.slicePitch_;
      std::memcpy(dstRow, srcRow, copyRegion[0]);
    }
  }

  return hipSuccess;
}

hipError_t ihipMemcpyAtoACommand(amd::Command*& command, amd::Image* dstImage,
                                 amd::Coord3D dstOrigin, amd::Image* srcImage,
                                 amd::Coord3D srcOrigin, amd::Coord3D copyRegion,
                                 hip::Stream* stream) {
  amd::CopyMemoryCommand* cpyMemCmd =
      new amd::CopyMemoryCommand(*stream, CL_COMMAND_COPY_IMAGE, amd::Command::EventWaitList{},
                                 *srcImage, *dstImage, srcOrigin, dstOrigin, copyRegion);

  if (cpyMemCmd == nullptr) {
    return hipErrorOutOfMemory;
  }

  if (!cpyMemCmd->validatePeerMemory()) {
    delete cpyMemCmd;
    return hipErrorInvalidValue;
  }
  command = cpyMemCmd;
  return hipSuccess;
}

size_t ihipGetbufferStart(const size_t* bufferOrigin, const size_t* region, size_t bufferRowPitch,
                          size_t bufferSlicePitch) {
  size_t rowPitch_ = (bufferRowPitch != 0) ? bufferRowPitch : region[0];
  // Find the buffer's slice pitch
  size_t slicePitch_ = (bufferSlicePitch != 0) ? bufferSlicePitch : rowPitch_ * region[1];
  // Find the region start offset
  // For the layered 1D image, bufferOrigin[2] is always 0; for 1D image, bufferOrigin[1] is
  // always 0. So the logic still holds true for all cases.
  return bufferOrigin[2] * slicePitch_ + bufferOrigin[1] * rowPitch_ + bufferOrigin[0];
}

hipError_t ihipMemcpyHtoACommand(amd::Command*& command, amd::Image* dstImage,
                                 amd::Coord3D dstOrigin, const void* srcHost,
                                 amd::Coord3D srcOrigin, amd::Coord3D copyRegion,
                                 size_t srcRowPitch, size_t srcSlicePitch, hip::Stream* stream,
                                 bool isAsync = false) {
  size_t sOffset = 0;
  amd::Memory* srcMemory = getMemoryObject(hip::getCurrentDevice(), srcHost, sOffset);
  size_t start = ihipGetbufferStart(static_cast<size_t*>(srcOrigin),
                                    static_cast<size_t*>(copyRegion), srcRowPitch, srcSlicePitch);

  amd::CopyMetadata copyMetadata(isAsync, amd::CopyMetadata::CopyEnginePreference::NONE);
  if (srcMemory) {
    amd::CopyMemoryCommand* copyCommand = new amd::CopyMemoryCommand(
        *stream, CL_COMMAND_COPY_BUFFER_TO_IMAGE, amd::Command::EventWaitList{}, *srcMemory,
        *dstImage, srcOrigin, dstOrigin, copyRegion, copyMetadata);
    command = copyCommand;
  } else {
    hip::Stream* pStream = stream;
    amd::Device* queueDevice = &stream->device();
    amd::Command::EventWaitList waitList;
    if (queueDevice != dstImage->GetDeviceById()) {
      pStream = hip::getNullStream(dstImage->GetDeviceById()->context());
      amd::Command* cmd = stream->getLastQueuedCommand(true);
      if (cmd != nullptr) {
        waitList.push_back(cmd);
      }
    }

    amd::WriteMemoryCommand* writeMemCmd = new amd::WriteMemoryCommand(
        *pStream, CL_COMMAND_WRITE_IMAGE, waitList, *dstImage, dstOrigin, copyRegion,
        static_cast<const char*>(srcHost) + start, srcRowPitch, srcSlicePitch, copyMetadata);
    if (!writeMemCmd->validatePeerMemory()) {
      delete writeMemCmd;
      return hipErrorInvalidValue;
    }
    command = writeMemCmd;

    if (!waitList.empty()) {
      waitList[0]->release();
    }
  }

  return hipSuccess;
}

hipError_t ihipMemcpyAtoHCommand(amd::Command*& command, void* dstHost, amd::Coord3D dstOrigin,
                                 amd::Image* srcImage, amd::Coord3D srcOrigin,
                                 amd::Coord3D copyRegion, size_t dstRowPitch, size_t dstSlicePitch,
                                 hip::Stream* stream, bool isAsync = false) {
  size_t dOffset = 0;
  amd::Memory* dstMemory = getMemoryObject(hip::getCurrentDevice(), dstHost, dOffset);
  size_t start = ihipGetbufferStart(static_cast<size_t*>(dstOrigin),
                                    static_cast<size_t*>(copyRegion), dstRowPitch, dstSlicePitch);

  amd::CopyMetadata copyMetadata(isAsync, amd::CopyMetadata::CopyEnginePreference::NONE);
  if (dstMemory) {
    amd::CopyMemoryCommand* copyCommand = new amd::CopyMemoryCommand(
        *stream, CL_COMMAND_COPY_IMAGE_TO_BUFFER, amd::Command::EventWaitList{}, *srcImage,
        *dstMemory, srcOrigin, dstOrigin, copyRegion, copyMetadata);
    command = copyCommand;
  } else {
    hip::Stream* pStream = stream;
    amd::Device* queueDevice = &stream->device();
    amd::Command::EventWaitList waitList;
    if (queueDevice != srcImage->GetDeviceById()) {
      pStream = hip::getNullStream(srcImage->GetDeviceById()->context());
      amd::Command* cmd = stream->getLastQueuedCommand(true);
      if (cmd != nullptr) {
        waitList.push_back(cmd);
      }
    }

    amd::ReadMemoryCommand* readMemCmd = new amd::ReadMemoryCommand(
        *pStream, CL_COMMAND_READ_IMAGE, waitList, *srcImage, srcOrigin, copyRegion,
        static_cast<char*>(dstHost) + start, dstRowPitch, dstSlicePitch, copyMetadata);
    if (!readMemCmd->validatePeerMemory()) {
      delete readMemCmd;
      return hipErrorInvalidValue;
    }
    command = readMemCmd;

    if (!waitList.empty()) {
      waitList[0]->release();
    }
  }

  return hipSuccess;
}

void ihipCopyMemParamSet(const HIP_MEMCPY3D* pCopy, hipMemoryType& srcMemType,
                         hipMemoryType& dstMemType) {
  size_t offset = 0;
  // If {src/dst}MemoryType is hipMemoryTypeUnified, {src/dst}Device and {src/dst}Pitch
  // specify the (unified virtual address space)
  // base address of the source data and the bytes per row to apply. {src/dst}Array is ignored.
  hipMemoryType srcMemoryType = pCopy->srcMemoryType;
  if (srcMemoryType == hipMemoryTypeUnified) {
    amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), pCopy->srcDevice, offset);
    srcMemoryType = getMemoryType(memObj);
    if (memObj == nullptr) {
      const_cast<HIP_MEMCPY3D*>(pCopy)->srcXInBytes += offset;
    }

    if (srcMemoryType == hipMemoryTypeHost) {
      // {src/dst}Host may be unitialized. Copy over {src/dst}Device into it if we
      //  detect system memory.
      const_cast<HIP_MEMCPY3D*>(pCopy)->srcHost = pCopy->srcDevice;
    }
    // We don't need detect memory type again for hipMemoryTypeUnified
    const_cast<HIP_MEMCPY3D*>(pCopy)->srcMemoryType = srcMemoryType;
  }
  offset = 0;
  hipMemoryType dstMemoryType = pCopy->dstMemoryType;
  if (dstMemoryType == hipMemoryTypeUnified) {
    amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), pCopy->dstDevice, offset);
    dstMemoryType = getMemoryType(memObj);
    if (memObj == nullptr) {
      const_cast<HIP_MEMCPY3D*>(pCopy)->dstXInBytes += offset;
    }

    if (dstMemoryType == hipMemoryTypeHost) {
      const_cast<HIP_MEMCPY3D*>(pCopy)->dstHost = pCopy->dstDevice;
    }
    // We don't need detect memory type again for hipMemoryTypeUnified
    const_cast<HIP_MEMCPY3D*>(pCopy)->dstMemoryType = dstMemoryType;
  }
  offset = 0;
  // If {src/dst}MemoryType is hipMemoryTypeHost, check if the memory was prepinned.
  // In that case upgrade the copy type to hipMemoryTypeDevice to avoid extra pinning.
  if (srcMemoryType == hipMemoryTypeHost) {
    srcMemoryType =
        getMemoryObject(hip::getCurrentDevice(), pCopy->srcHost, offset) ? hipMemoryTypeDevice : hipMemoryTypeHost;

    if (srcMemoryType == hipMemoryTypeDevice) {
      const_cast<HIP_MEMCPY3D*>(pCopy)->srcDevice = const_cast<void*>(pCopy->srcHost);
    }
  }
  offset = 0;
  if (dstMemoryType == hipMemoryTypeHost) {
    dstMemoryType =
        getMemoryObject(hip::getCurrentDevice(), pCopy->dstHost, offset) ? hipMemoryTypeDevice : hipMemoryTypeHost;

    if (dstMemoryType == hipMemoryTypeDevice) {
      const_cast<HIP_MEMCPY3D*>(pCopy)->dstDevice = const_cast<void*>(pCopy->dstHost);
    }
  }
  srcMemType = srcMemoryType;
  dstMemType = dstMemoryType;
}

hipError_t validateImageObject(hipArray_t array, amd::Coord3D& origin, amd::Coord3D& copyRegion,
                               amd::BufferRect* rect, amd::Image*& image) {
  if (array == nullptr) {
    return hipErrorInvalidValue;
  }

  cl_mem memObj = reinterpret_cast<cl_mem>(array->data);
  if (!is_valid(memObj)) {
    return hipErrorInvalidValue;
  }

  image = as_amd(memObj)->asImage();
  if (!image->validateRegion(origin, copyRegion)) {
    return hipErrorInvalidValue;
  }

  if (!rect->create(static_cast<size_t*>(origin), static_cast<size_t*>(copyRegion),
                    image->getRowPitch(), image->getSlicePitch())) {
    return hipErrorInvalidValue;
  }

  return hipSuccess;
}

hipError_t validateMemoryObject(const void* ptr, bool isDeviceMemory, amd::Coord3D& origin,
                                amd::Coord3D& copyRegion, size_t rowPitch, size_t slicePitch,
                                amd::BufferRect& rect) {
  if (ptr == nullptr) {
    return hipErrorInvalidValue;
  }

  if (!rect.create(static_cast<size_t*>(origin), static_cast<size_t*>(copyRegion), rowPitch,
                   slicePitch)) {
    return hipErrorInvalidValue;
  }

  size_t offset = 0;
  amd::Memory* memory = nullptr;
  memory = getMemoryObject(hip::getCurrentDevice(), ptr, offset);
  if (memory == nullptr && isDeviceMemory) {
    return hipErrorInvalidValue;
  }

  // The rectangle is relative to ptr, which may be inside the allocation.
  // Check the remaining span before converting to an allocation-relative start.
  if (memory != nullptr) {
    const size_t capacity = memory->getSize();
    if (offset > capacity || rect.start_ > capacity - offset ||
        rect.end_ > capacity - offset - rect.start_) {
      return hipErrorInvalidValue;
    }
  }
  rect.start_ += offset;
  amd::Coord3D start(rect.start_, 0, 0);
  amd::Coord3D size(rect.end_, 1, 1);
  if (memory && !memory->validateRegion(start, size)) {
    return hipErrorInvalidValue;
  }

  origin.c[0] = rect.offset(0, 0, 0);  // Get the physical offset of the logic origin
  origin.c[1] = origin.c[2] = 0;

  return hipSuccess;
}

hipError_t ihipDrvMemcpy3D_validate(const HIP_MEMCPY3D* pCopy, amd::Coord3D& srcOrigin,
                                    amd::Coord3D& dstOrigin, amd::Coord3D& copyRegion,
                                    amd::BufferRect* outSrcRect, amd::BufferRect* outDstRect,
                                    amd::Image** outSrcImage, amd::Image** outDstImage) {
  hipError_t status = hipSuccess;

  if (copyRegion.c[0] * copyRegion.c[1] * copyRegion.c[2] <= 0) {
    return hipErrorInvalidValue;
  }

  amd::BufferRect srcRect;
  amd::BufferRect dstRect;
  amd::Image* srcImage = nullptr;
  amd::Image* dstImage = nullptr;
  amd::Coord3D tempCopyRegion = copyRegion;

  if (pCopy->srcMemoryType == hipMemoryTypeArray || pCopy->dstMemoryType == hipMemoryTypeArray) {
    void* arr = pCopy->srcMemoryType == hipMemoryTypeArray ? pCopy->srcArray : pCopy->dstArray;
    if (arr == nullptr) {
      return hipErrorInvalidValue;
    }
    auto element_size = hip::getElementSize((hipArray_const_t)arr);
    copyRegion.c[0] /= element_size;
    tempCopyRegion.c[0] /= element_size;

    if (pCopy->srcMemoryType == hipMemoryTypeArray) {
      static_cast<size_t*>(srcOrigin)[0] /= element_size;
      if (hip::isLayered1D(pCopy->srcArray)) {
        tempCopyRegion.c[1] = 1;
      }
    }

    if (pCopy->dstMemoryType == hipMemoryTypeArray) {
      static_cast<size_t*>(dstOrigin)[0] /= element_size;
      if (hip::isLayered1D(pCopy->dstArray)) {
        tempCopyRegion.c[1] = 1;
      }
    }
  }

  if (pCopy->srcMemoryType == hipMemoryTypeArray) {
    status = validateImageObject(pCopy->srcArray, srcOrigin, tempCopyRegion, &srcRect, srcImage);
  } else if (pCopy->srcMemoryType == hipMemoryTypeDevice) {
    status = validateMemoryObject(pCopy->srcDevice, true, srcOrigin, tempCopyRegion,
                                  pCopy->srcPitch, pCopy->srcPitch * pCopy->srcHeight, srcRect);
  } else if (pCopy->srcMemoryType == hipMemoryTypeHost) {
    status = validateMemoryObject(pCopy->srcHost, false, srcOrigin, tempCopyRegion, pCopy->srcPitch,
                                  pCopy->srcPitch * pCopy->srcHeight, srcRect);
  }

  if (status != hipSuccess) {
    return status;
  }

  if (pCopy->dstMemoryType == hipMemoryTypeArray) {
    status = validateImageObject(pCopy->dstArray, dstOrigin, tempCopyRegion, &dstRect, dstImage);
  } else if (pCopy->dstMemoryType == hipMemoryTypeDevice) {
    status = validateMemoryObject(pCopy->dstDevice, true, dstOrigin, tempCopyRegion,
                                  pCopy->dstPitch, pCopy->dstPitch * pCopy->dstHeight, dstRect);
  } else if (pCopy->dstMemoryType == hipMemoryTypeHost) {
    status = validateMemoryObject(pCopy->dstHost, false, dstOrigin, tempCopyRegion, pCopy->dstPitch,
                                  pCopy->dstPitch * pCopy->dstHeight, dstRect);
  }

  if (status != hipSuccess) {
    return status;
  }

  *outSrcRect = srcRect;
  *outDstRect = dstRect;
  *outSrcImage = srcImage;
  *outDstImage = dstImage;

  return hipSuccess;
}

hipError_t ihipDrvMemcpy3D_validate(const HIP_MEMCPY3D* pCopy) {
  amd::Coord3D srcOrigin = {pCopy->srcXInBytes, pCopy->srcY, pCopy->srcZ};
  amd::Coord3D dstOrigin = {pCopy->dstXInBytes, pCopy->dstY, pCopy->dstZ};
  amd::Coord3D copyRegion = {pCopy->WidthInBytes, pCopy->Height, pCopy->Depth};
  amd::BufferRect srcRect, dstRect;
  amd::Image *srcImage, *dstImage;
  return ihipDrvMemcpy3D_validate(pCopy, srcOrigin, dstOrigin, copyRegion, &srcRect, &dstRect,
                                  &srcImage, &dstImage);
}

hipError_t ihipGetMemcpyParam3DCommand(amd::Command*& command, const HIP_MEMCPY3D* pCopy,
                                       hip::Stream* stream) {
  if (pCopy->WidthInBytes == 0 || pCopy->Height == 0 || pCopy->Depth == 0) {
    return hipSuccess;
  }

  hipMemoryType srcMemoryType;
  hipMemoryType dstMemoryType;
  ihipCopyMemParamSet(pCopy, srcMemoryType, dstMemoryType);

  amd::Coord3D srcOrigin = {pCopy->srcXInBytes, pCopy->srcY, pCopy->srcZ};
  amd::Coord3D dstOrigin = {pCopy->dstXInBytes, pCopy->dstY, pCopy->dstZ};
  amd::Coord3D copyRegion = {pCopy->WidthInBytes, pCopy->Height, pCopy->Depth};
  amd::BufferRect srcRect;
  amd::BufferRect dstRect;
  amd::Image* srcImage = nullptr;
  amd::Image* dstImage = nullptr;

  auto status = ihipDrvMemcpy3D_validate(pCopy, srcOrigin, dstOrigin, copyRegion, &srcRect,
                                         &dstRect, &srcImage, &dstImage);

  if (status != hipSuccess) {
    return status;
  }

  if ((srcMemoryType == hipMemoryTypeHost) && (dstMemoryType == hipMemoryTypeDevice)) {
    // Host to Device.
    return ihipMemcpyHtoDCommand(command, pCopy->dstDevice, dstOrigin, pCopy->srcHost, srcOrigin,
                                 copyRegion, srcRect, dstRect, stream);
  } else if ((srcMemoryType == hipMemoryTypeDevice) && (dstMemoryType == hipMemoryTypeHost)) {
    // Device to Host.
    return ihipMemcpyDtoHCommand(command, pCopy->dstHost, dstOrigin, pCopy->srcDevice, srcOrigin,
                                 copyRegion, srcRect, dstRect, stream);
  } else if ((srcMemoryType == hipMemoryTypeDevice) && (dstMemoryType == hipMemoryTypeDevice)) {
    // Device to Device.
    return ihipMemcpyDtoDCommand(command, pCopy->dstDevice, pCopy->srcDevice, copyRegion, srcRect,
                                 dstRect, stream);
  } else if ((srcMemoryType == hipMemoryTypeHost) && (dstMemoryType == hipMemoryTypeArray)) {
    // Host to Image.
    return ihipMemcpyHtoACommand(command, dstImage, dstOrigin, pCopy->srcHost, srcOrigin,
                                 copyRegion, pCopy->srcPitch, pCopy->srcPitch * pCopy->srcHeight,
                                 stream);
  } else if ((srcMemoryType == hipMemoryTypeArray) && (dstMemoryType == hipMemoryTypeHost)) {
    // Image to Host.
    return ihipMemcpyAtoHCommand(command, pCopy->dstHost, dstOrigin, srcImage, srcOrigin,
                                 copyRegion, pCopy->dstPitch, pCopy->dstPitch * pCopy->dstHeight,
                                 stream);
  } else if ((srcMemoryType == hipMemoryTypeDevice) && (dstMemoryType == hipMemoryTypeArray)) {
    // Device to Image.
    return ihipMemcpyDtoACommand(command, dstImage, dstOrigin, pCopy->srcDevice,
                                 {srcRect.start_, 0, 0}, copyRegion, srcRect, dstRect, stream);
  } else if ((srcMemoryType == hipMemoryTypeArray) && (dstMemoryType == hipMemoryTypeDevice)) {
    // Image to Device.
    return ihipMemcpyAtoDCommand(command, pCopy->dstDevice, {dstRect.start_, 0, 0}, srcImage,
                                 srcOrigin, copyRegion, srcRect, dstRect, stream);
  } else if ((srcMemoryType == hipMemoryTypeArray) && (dstMemoryType == hipMemoryTypeArray)) {
    // Image to Image.
    return ihipMemcpyAtoACommand(command, dstImage, dstOrigin, srcImage, srcOrigin, copyRegion,
                                 stream);
  } else if ((srcMemoryType == hipMemoryTypeHost) && (dstMemoryType == hipMemoryTypeHost)) {
    // Host to Host
    return ihipMemcpyHtoH(pCopy->dstHost, pCopy->srcHost, copyRegion, srcRect, dstRect, stream);
  } else {
    ShouldNotReachHere();
  }

  return hipSuccess;
}

inline hipError_t ihipMemcpyCmdEnqueue(amd::Command* command, bool isAsync = false,
                                       hip::Stream* stream = nullptr) {
  hipError_t status = hipSuccess;
  if (command == nullptr) {
    return hipErrorOutOfMemory;
  }
  command->enqueue();
  if (!isAsync) {
    command->queue()->finishCommand(command);
  } else if (stream != nullptr) {
    auto* newQueue = command->queue();
    if (newQueue != stream) {
      amd::Command::EventWaitList waitList;
      amd::Command* cmd = newQueue->getLastQueuedCommand(true);
      if (cmd != nullptr) {
        waitList.push_back(cmd);
        amd::Command* dependentMarker = new amd::Marker(*stream, true, waitList);
        dependentMarker->enqueue();
        dependentMarker->release();
        cmd->release();
      }
    }
  }
  command->release();
  return status;
}

hipError_t ihipMemcpyParam3D(const HIP_MEMCPY3D* pCopy, hipStream_t stream, bool isAsync = false) {
  hipError_t status;
  if (pCopy == nullptr) {
    return hipErrorInvalidValue;
  }
  getStreamPerThread(stream);
  hipMemoryType srcMemoryType;
  hipMemoryType dstMemoryType;
  ihipCopyMemParamSet(pCopy, srcMemoryType, dstMemoryType);

  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    return hipErrorInvalidValue;
  }

  amd::Command* command = nullptr;
  status = ihipGetMemcpyParam3DCommand(command, pCopy, hip_stream);
  if (command != nullptr) {
    if (status != hipSuccess) {
      return status;
    }
    // Transfers from device memory to pageable host memory and transfers from any
    // host memory to any host memory are synchronous with respect to the host.
    // Device to Device copies do not need to host side synchronization.
    if (dstMemoryType == hipMemoryTypeHost || ((pCopy->srcMemoryType == hipMemoryTypeHost) &&
                                               (pCopy->dstMemoryType == hipMemoryTypeHost))) {
      isAsync = false;
    } else if ((pCopy->srcMemoryType == hipMemoryTypeDevice) &&
               (pCopy->dstMemoryType == hipMemoryTypeDevice)) {
      // Device to Device copies dont need to wait for host synchronization
      isAsync = true;
    }
    return ihipMemcpyCmdEnqueue(command, isAsync, hip_stream);
  }

  return status;
}

hipError_t ihipMemcpyParam2D(const hip_Memcpy2D* pCopy, hipStream_t stream, bool isAsync = false) {
  HIP_MEMCPY3D desc = hip::getDrvMemcpy3DDesc(*pCopy);

  return ihipMemcpyParam3D(&desc, stream, isAsync);
}

hipError_t ihipMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                        size_t height, hipMemcpyKind kind, hipStream_t stream,
                        bool isAsync = false) {
  hip_Memcpy2D desc = {};
  if ((width == 0) || (height == 0)) {
    return hipSuccess;
  }
  if ((width > dpitch) || (width > spitch)) {
    return hipErrorInvalidPitchValue;
  }

  desc.srcXInBytes = 0;
  desc.srcY = 0;
  desc.srcMemoryType = std::get<0>(hip::getMemoryType(kind));
  desc.srcHost = src;
  desc.srcDevice = const_cast<void*>(src);
  desc.srcArray = nullptr;  // Ignored.
  desc.srcPitch = spitch;

  desc.dstXInBytes = 0;
  desc.dstY = 0;
  desc.dstMemoryType = std::get<1>(hip::getMemoryType(kind));
  desc.dstHost = dst;
  desc.dstDevice = dst;
  desc.dstArray = nullptr;  // Ignored.
  desc.dstPitch = dpitch;

  desc.WidthInBytes = width;
  desc.Height = height;

  return ihipMemcpyParam2D(&desc, stream, isAsync);
}

hipError_t hipMemcpyParam2D(const hip_Memcpy2D* pCopy) {
  HIP_INIT_API(hipMemcpyParam2D, pCopy);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(ihipMemcpyParam2D(pCopy, nullptr));
}

hipError_t hipMemcpy2DValidateParams(hipMemcpyKind kind, hipStream_t stream = nullptr) {
  if (static_cast<uint32_t>(kind) > hipMemcpyDefault && kind != hipMemcpyDeviceToDeviceNoCU) {
    return hipErrorInvalidMemcpyDirection;
  }

  getStreamPerThread(stream);

  return hipSuccess;
}

hipError_t hipMemcpy2DValidateBuffer(const void* buf, size_t pitch, size_t width) {
  if (buf == nullptr) {
    return hipErrorInvalidValue;
  }

  if (pitch == 0 || pitch < width) {
    return hipErrorInvalidPitchValue;
  }

  return hipSuccess;
}

hipError_t hipMemcpy2DValidateArray(hipArray_const_t arr, size_t wOffset, size_t hOffset,
                                    size_t width, size_t height) {
  if (arr == nullptr) {
    return hipErrorInvalidHandle;
  }

  int FormatSize = hip::getElementSize(arr);
  if ((width + wOffset) > (arr->width * FormatSize)) {
    return hipErrorInvalidValue;
  }
  if (arr->height == 0) {  // 1D hipArray
    if (height + hOffset > 1) {
      return hipErrorInvalidValue;
    }
  } else if ((height + hOffset) > (arr->height)) {  // 2D hipArray
    return hipErrorInvalidValue;
  }

  return hipSuccess;
}

hipError_t hipMemcpy2D_common(void* dst, size_t dpitch, const void* src, size_t spitch,
                              size_t width, size_t height, hipMemcpyKind kind,
                              hipStream_t stream = nullptr, bool isAsync = false) {
  hipError_t validateParams = hipSuccess;
  if ((validateParams = hipMemcpy2DValidateParams(kind, stream)) != hipSuccess) {
    return validateParams;
  }
  return ihipMemcpy2D(dst, dpitch, src, spitch, width, height, kind, stream, isAsync);
}

hipError_t hipMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                       size_t height, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpy2D, dst, dpitch, src, spitch, width, height, kind);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(hipMemcpy2D_common(dst, dpitch, src, spitch, width, height, kind));
}

hipError_t hipMemcpy2D_spt(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                           size_t height, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpy2D, dst, dpitch, src, spitch, width, height, kind);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(hipMemcpy2D_common(dst, dpitch, src, spitch, width, height, kind,
                                         getPerThreadDefaultStream()));
}

hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                            size_t height, hipMemcpyKind kind, hipStream_t stream) {
  HIP_INIT_API(hipMemcpy2DAsync, dst, dpitch, src, spitch, width, height, kind, stream);
  CHECK_STREAM_DETACHED_API(stream);
  STREAM_CAPTURE(hipMemcpy2DAsync, stream, dst, dpitch, src, spitch, width, height, kind);
  HIP_RETURN_DURATION(
      hipMemcpy2D_common(dst, dpitch, src, spitch, width, height, kind, stream, true));
}

hipError_t hipMemcpy2DAsync_spt(void* dst, size_t dpitch, const void* src, size_t spitch,
                                size_t width, size_t height, hipMemcpyKind kind,
                                hipStream_t stream) {
  HIP_INIT_API(hipMemcpy2DAsync, dst, dpitch, src, spitch, width, height, kind, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  STREAM_CAPTURE(hipMemcpy2DAsync, stream, dst, dpitch, src, spitch, width, height, kind);
  HIP_RETURN_DURATION(
      hipMemcpy2D_common(dst, dpitch, src, spitch, width, height, kind, stream, true));
}

hipError_t ihipMemcpy2DToArray(hipArray_t dst, size_t wOffset, size_t hOffset, const void* src,
                               size_t spitch, size_t width, size_t height, hipMemcpyKind kind,
                               hipStream_t stream, bool isAsync = false) {
  hip_Memcpy2D desc = {};

  desc.srcXInBytes = 0;
  desc.srcY = 0;
  desc.srcMemoryType = std::get<0>(hip::getMemoryType(kind));
  desc.srcHost = const_cast<void*>(src);
  desc.srcDevice = const_cast<void*>(src);
  desc.srcArray = nullptr;
  desc.srcPitch = spitch;

  desc.dstXInBytes = wOffset;
  desc.dstY = hOffset;
  desc.dstMemoryType = hipMemoryTypeArray;
  desc.dstHost = nullptr;
  desc.dstDevice = nullptr;
  desc.dstArray = dst;
  desc.dstPitch = 0;  // Ignored.

  desc.WidthInBytes = width;
  desc.Height = height;

  return ihipMemcpyParam2D(&desc, stream, isAsync);
}

hipError_t hipMemcpy2DToArray_common(hipArray_t dst, size_t wOffset, size_t hOffset,
                                     const void* src, size_t spitch, size_t width, size_t height,
                                     hipMemcpyKind kind, hipStream_t stream = nullptr,
                                     bool isAsync = false) {
  hipError_t validateParams = hipSuccess, validateSrc = hipSuccess, validateDst = hipSuccess;
  if ((validateParams = hipMemcpy2DValidateParams(kind, stream)) != hipSuccess) {
    return validateParams;
  }
  if ((validateSrc = hipMemcpy2DValidateBuffer(src, spitch, width)) != hipSuccess) {
    return validateSrc;
  }
  if ((validateDst = hipMemcpy2DValidateArray(dst, wOffset, hOffset, width, height)) !=
      hipSuccess) {
    return validateDst;
  }
  return ihipMemcpy2DToArray(dst, wOffset, hOffset, src, spitch, width, height, kind, stream,
                             isAsync);
}

hipError_t hipMemcpy2DToArray(hipArray_t dst, size_t wOffset, size_t hOffset, const void* src,
                              size_t spitch, size_t width, size_t height, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpy2DToArray, dst, wOffset, hOffset, src, spitch, width, height, kind);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(
      hipMemcpy2DToArray_common(dst, wOffset, hOffset, src, spitch, width, height, kind));
}

hipError_t hipMemcpy2DToArray_spt(hipArray_t dst, size_t wOffset, size_t hOffset, const void* src,
                                  size_t spitch, size_t width, size_t height, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpy2DToArray, dst, wOffset, hOffset, src, spitch, width, height, kind);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(hipMemcpy2DToArray_common(dst, wOffset, hOffset, src, spitch, width, height,
                                                kind, getPerThreadDefaultStream()));
}

hipError_t hipMemcpyToArray(hipArray_t dst, size_t wOffset, size_t hOffset, const void* src,
                            size_t count, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpyToArray, dst, wOffset, hOffset, src, count, kind);
  CHECK_STREAM_CAPTURING();
  if (dst == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  const size_t arrayHeight = (dst->height != 0) ? dst->height : 1;
  const size_t witdthInBytes = count / arrayHeight;

  const size_t height = (count / dst->width) / hip::getElementSize(dst);

  HIP_RETURN_DURATION(ihipMemcpy2DToArray(dst, wOffset, hOffset, src, 0 /* spitch */, witdthInBytes,
                                          height, kind, nullptr));
}

hipError_t ihipMemcpy2DFromArray(void* dst, size_t dpitch, hipArray_const_t src, size_t wOffsetSrc,
                                 size_t hOffsetSrc, size_t width, size_t height, hipMemcpyKind kind,
                                 hipStream_t stream, bool isAsync = false) {
  hip_Memcpy2D desc = {};

  desc.srcXInBytes = wOffsetSrc;
  desc.srcY = hOffsetSrc;
  desc.srcMemoryType = hipMemoryTypeArray;
  desc.srcHost = nullptr;
  desc.srcDevice = nullptr;
  desc.srcArray = const_cast<hipArray_t>(src);
  desc.srcPitch = 0;  // Ignored.

  desc.dstXInBytes = 0;
  desc.dstY = 0;
  desc.dstMemoryType = std::get<1>(hip::getMemoryType(kind));
  desc.dstHost = dst;
  desc.dstDevice = dst;
  desc.dstArray = nullptr;
  desc.dstPitch = dpitch;

  desc.WidthInBytes = width;
  desc.Height = height;

  return ihipMemcpyParam2D(&desc, stream, isAsync);
}

hipError_t hipMemcpyFromArray_common(void* dst, hipArray_const_t src, size_t wOffsetSrc,
                                     size_t hOffset, size_t count, hipMemcpyKind kind,
                                     hipStream_t stream) {
  CHECK_STREAM_CAPTURING();
  if (src == nullptr) {
    return hipErrorInvalidValue;
  }

  const size_t arrayHeight = (src->height != 0) ? src->height : 1;
  const size_t witdthInBytes = count / arrayHeight;

  const size_t height = (count / src->width) / hip::getElementSize(src);

  return ihipMemcpy2DFromArray(dst, 0 /* dpitch */, src, wOffsetSrc, hOffset, witdthInBytes, height,
                               kind, stream);
}

hipError_t hipMemcpyFromArray(void* dst, hipArray_const_t src, size_t wOffsetSrc, size_t hOffset,
                              size_t count, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpyFromArray, dst, src, wOffsetSrc, hOffset, count, kind);
  HIP_RETURN_DURATION(
      hipMemcpyFromArray_common(dst, src, wOffsetSrc, hOffset, count, kind, nullptr));
}

hipError_t hipMemcpyFromArray_spt(void* dst, hipArray_const_t src, size_t wOffsetSrc,
                                  size_t hOffset, size_t count, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpyFromArray, dst, src, wOffsetSrc, hOffset, count, kind);
  HIP_RETURN_DURATION(hipMemcpyFromArray_common(dst, src, wOffsetSrc, hOffset, count, kind,
                                                getPerThreadDefaultStream()));
}

hipError_t ihipMemcpy3D_validate(const hipMemcpy3DParms* p) {
  // Passing more than one non-zero source or destination will cause hipMemcpy3D() to
  // return an error.
  if (p == nullptr || ((p->srcArray != nullptr) && (p->srcPtr.ptr != nullptr)) ||
      ((p->dstArray != nullptr) && (p->dstPtr.ptr != nullptr))) {
    return hipErrorInvalidValue;
  }
  // The struct passed to hipMemcpy3D() must specify one of srcArray or srcPtr and one of dstArray
  // or dstPtr.
  if (((p->srcArray == nullptr) && (p->srcPtr.ptr == nullptr)) ||
      ((p->dstArray == nullptr) && (p->dstPtr.ptr == nullptr))) {
    return hipErrorInvalidValue;
  }

  // If the source and destination are both arrays, hipMemcpy3D() will return an error if they do
  // not have the same element size.
  if ((p->srcArray != nullptr) && (p->dstArray != nullptr)) {
    if (hip::getElementSize(p->srcArray) != hip::getElementSize(p->dstArray)) {
      return hipErrorInvalidValue;
    }
  }

  // Pitch should not be less than width for both src and dst.
  if (p->srcPtr.pitch < p->srcPtr.xsize || p->dstPtr.pitch < p->dstPtr.xsize) {
    return hipErrorInvalidPitchValue;
  }
  // dst/src pitch must be less than max pitch
  auto* deviceHandle = g_devices[hip::getCurrentDevice()->deviceId()]->devices()[0];
  const auto& info = deviceHandle->info();
  constexpr auto int32_max = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  auto maxPitch = std::min(info.maxMemAllocSize_, int32_max);

  // negative pitch cases
  if (p->dstPtr.pitch >= maxPitch || p->srcPtr.pitch >= maxPitch) {
    return hipErrorInvalidValue;
  }

  if (p->dstArray == nullptr && p->srcArray == nullptr) {
    if ((p->dstPtr.pitch != 0 && (p->extent.width + p->dstPos.x > p->dstPtr.pitch)) ||
        (p->srcPtr.pitch != 0 && (p->extent.width + p->srcPos.x > p->srcPtr.pitch))) {
      return hipErrorInvalidValue;
    }
    auto totalExtentBytes = p->extent.width * p->extent.height * p->extent.depth;
    // get memory obj of the PitchPtr
    size_t offset = 0;
    amd::Memory* srcPtrMemObj = getMemoryObject(hip::getCurrentDevice(), p->srcPtr.ptr, offset);
    amd::Memory* dstPtrMemObj = getMemoryObject(hip::getCurrentDevice(), p->dstPtr.ptr, offset);

    if (dstPtrMemObj != nullptr && (p->dstPtr.xsize != 0 && p->dstPtr.ysize != 0)) {
      // Use the memoryObj to get 3d data
      const auto& dstUsrData = dstPtrMemObj->getUserData();
      //  dst ptr out of bound cases for linear memory
      if (dstUsrData.pitch_ == 0 || dstUsrData.height_ == 0 || dstUsrData.depth_ == 0) {
        auto dstDepth = dstPtrMemObj->getSize() / (p->dstPtr.xsize * p->dstPtr.ysize);
        if ((p->dstPtr.xsize * (p->dstPtr.ysize - p->dstPos.y) * (dstDepth - p->dstPos.z)) <
            totalExtentBytes) {
          return hipErrorInvalidValue;
        }
        // out of bound dst ptr for 3d memory
      } else if ((dstUsrData.pitch_ * (dstUsrData.height_ - p->dstPos.y) *
                  (dstUsrData.depth_ - p->dstPos.z)) < totalExtentBytes) {
        return hipErrorInvalidValue;
      }
    }

    if (srcPtrMemObj != nullptr && (p->srcPtr.xsize != 0 && p->srcPtr.ysize != 0)) {
      const auto& srcUsrData = srcPtrMemObj->getUserData();
      //  src ptr out of bound cases for linear memory
      if (srcUsrData.pitch_ == 0 || srcUsrData.height_ == 0 || srcUsrData.depth_ == 0) {
        auto srcDepth = srcPtrMemObj->getSize() / (p->srcPtr.xsize * p->srcPtr.ysize);
        if ((p->srcPtr.xsize * (p->srcPtr.ysize - p->srcPos.y) * (srcDepth - p->srcPos.z)) <
            totalExtentBytes) {
          return hipErrorInvalidValue;
        }
        // out of bound src ptr for 3d memory
      } else if ((srcUsrData.pitch_ * (srcUsrData.height_ - p->srcPos.y) *
                  (srcUsrData.depth_ - p->srcPos.z)) < totalExtentBytes) {
        return hipErrorInvalidValue;
      }
    }
  }

  if (static_cast<uint32_t>(p->kind) > hipMemcpyDefault && p->kind != hipMemcpyDeviceToDeviceNoCU) {
    return hipErrorInvalidMemcpyDirection;
  }
  // If src and dst ptr are null then kind must be either h2h or def.
  if (!IsHtoHMemcpyValid(p->dstPtr.ptr, p->srcPtr.ptr, p->kind)) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

hipError_t ihipMemcpy3DCommand(amd::Command*& command, const hipMemcpy3DParms* p,
                               hip::Stream* stream) {
  const HIP_MEMCPY3D desc = hip::getDrvMemcpy3DDesc(*p);
  return ihipGetMemcpyParam3DCommand(command, &desc, stream);
}

hipError_t ihipMemcpy3D(const hipMemcpy3DParms* p, hipStream_t stream, bool isAsync) {
  hipError_t status = ihipMemcpy3D_validate(p);
  if (status != hipSuccess) {
    return status;
  }
  const HIP_MEMCPY3D desc = hip::getDrvMemcpy3DDesc(*p);

  return ihipMemcpyParam3D(&desc, stream, isAsync);
}

hipError_t hipMemcpy3D_common(const hipMemcpy3DParms* p, hipStream_t stream = nullptr) {
  CHECK_STREAM_CAPTURING();
  return ihipMemcpy3D(p, stream);
}

hipError_t hipMemcpy3D(const hipMemcpy3DParms* p) {
  HIP_INIT_API(hipMemcpy3D, p);
  HIP_RETURN_DURATION(hipMemcpy3D_common(p));
}

hipError_t hipMemcpy3D_spt(const hipMemcpy3DParms* p) {
  HIP_INIT_API(hipMemcpy3D, p);
  HIP_RETURN_DURATION(hipMemcpy3D_common(p, getPerThreadDefaultStream()));
}

hipError_t hipMemcpy3DAsync_common(const hipMemcpy3DParms* p, hipStream_t stream) {
  CHECK_STREAM_DETACHED(stream);
  STREAM_CAPTURE(hipMemcpy3DAsync, stream, p);
  return ihipMemcpy3D(p, stream, true);
}

hipError_t hipMemcpy3DAsync(const hipMemcpy3DParms* p, hipStream_t stream) {
  HIP_INIT_API(hipMemcpy3DAsync, p, stream);
  HIP_RETURN_DURATION(hipMemcpy3DAsync_common(p, stream));
}

hipError_t hipMemcpy3DAsync_spt(const hipMemcpy3DParms* p, hipStream_t stream) {
  HIP_INIT_API(hipMemcpy3DAsync, p, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  HIP_RETURN_DURATION(hipMemcpy3DAsync_common(p, stream));
}

hipError_t hipDrvMemcpy3D(const HIP_MEMCPY3D* pCopy) {
  HIP_INIT_API(hipDrvMemcpy3D, pCopy);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(ihipMemcpyParam3D(pCopy, nullptr));
}

hipError_t hipDrvMemcpy3DAsync(const HIP_MEMCPY3D* pCopy, hipStream_t stream) {
  HIP_INIT_API(hipDrvMemcpy3DAsync, pCopy, stream);
  CHECK_STREAM_DETACHED_API(stream);
  HIP_RETURN_DURATION(ihipMemcpyParam3D(pCopy, stream, true));
}

// ================================================================================================
// Lock the public struct sizes (ABI).
static_assert(sizeof(hipExtMemcpyAttributes) == 56, "hipExtMemcpyAttributes must stay 56 bytes");
static_assert(sizeof(hipExtMemcpyWait) == 64, "hipExtMemcpyWait must stay 64 bytes");
static_assert(sizeof(hipExtMemcpySignal) == 64, "hipExtMemcpySignal must stay 64 bytes");

static amd::CopyMetadata buildCopyMetadataFromAttrs(hipExtMemcpyAttributes* attrs, size_t* attrsIdxs,
                                                     size_t numAttrs, size_t copyIdx, bool isAsync) {
  amd::CopyMetadata metadata(isAsync, amd::CopyMetadata::CopyEnginePreference::NONE);

  if (attrs == nullptr || numAttrs == 0) {
    return metadata;
  }

  // Find which attribute applies to this copy
  size_t attrIdx = 0;
  for (size_t i = 0; i < numAttrs; ++i) {
    if (copyIdx >= attrsIdxs[i]) {
      attrIdx = i;
    } else {
      break;
    }
  }

  // Map hipMemcpySrcAccessOrder to CopyMetadata::SrcAccessOrder
  switch (attrs[attrIdx].srcAccessOrder) {
    case hipMemcpySrcAccessOrderStream:
      metadata.srcAccessOrder_ = amd::CopyMetadata::kSrcAccessOrderStream;
      break;
    case hipMemcpySrcAccessOrderDuringApiCall:
      metadata.srcAccessOrder_ = amd::CopyMetadata::kSrcAccessOrderDuringApiCall;
      break;
    case hipMemcpySrcAccessOrderAny:
      metadata.srcAccessOrder_ = amd::CopyMetadata::kSrcAccessOrderAny;
      break;
    default:
      metadata.srcAccessOrder_ = amd::CopyMetadata::kSrcAccessOrderStream;
      break;
  }

  // Map flags
  unsigned int flags = attrs[attrIdx].flags;
  if (flags & hipMemcpyFlagExtPreferCE) {
    // CE means Copy Engine here, so keep these copies on SDMA instead of shader blits.
    metadata.copyEnginePreference_ = amd::CopyMetadata::CopyEnginePreference::SDMA;
  } else if (flags & hipMemcpyFlagExtPreferComputeEngine) {
    // Shader blit path instead of SDMA.
    metadata.copyEnginePreference_ = amd::CopyMetadata::CopyEnginePreference::BLIT;
  }
  if (flags & hipMemcpyFlagExtOpSwap) {
    metadata.copyOpType_ = amd::CopyMetadata::kCopyOpSwap;
  }
  // Indirect source/destination flags map to a single op-type value depending
  // on which side is indirect.  Swap and Indirect are mutually exclusive in
  // the public API, so the cascading assignment is safe.
  const bool indirect_src = flags & hipMemcpyFlagExtOpIndirectSrc;
  const bool indirect_dst = flags & hipMemcpyFlagExtOpIndirectDst;
  if (indirect_src && indirect_dst) {
    metadata.copyOpType_ = amd::CopyMetadata::kCopyOpIndirectSrcDst;
  } else if (indirect_src) {
    metadata.copyOpType_ = amd::CopyMetadata::kCopyOpIndirectSrc;
  } else if (indirect_dst) {
    metadata.copyOpType_ = amd::CopyMetadata::kCopyOpIndirectDst;
  }
  return metadata;
}

// Reuse one small allocation per stream. While a command holds another
// reference, allocate separately: waiting here can deadlock earlier stream work.
std::shared_ptr<amd::Buffer> Stream::AcquireBatchStorage(amd::Context& context, size_t bytes) {
  constexpr size_t kCacheBytes = 4096;
  bool cache = bytes <= kCacheBytes && &context == GetDevice()->asContext();
  if (cache) {
    std::scoped_lock lock(lock_);
    if (smallBatchStorage_) {
      if (smallBatchStorage_.use_count() == 1) return smallBatchStorage_;
      cache = false;
    }
  }
  auto storage = std::shared_ptr<amd::Buffer>(
      new (context) amd::Buffer(context, CL_MEM_ALLOC_HOST_PTR, cache ? kCacheBytes : bytes),
      [](amd::Buffer* buffer) {
        if (buffer != nullptr) buffer->release();
      });
  if (!storage || !storage->create(nullptr, /*sysMemAlloc=*/true) ||
      storage->getHostMem() == nullptr) {
    return {};
  }
  if (cache) {
    std::scoped_lock lock(lock_);
    if (!smallBatchStorage_) smallBatchStorage_ = storage;
  }
  return storage;
}

// DuringApiCall sources must survive both queued GPU execution and delayed submission.
// A pinned, command-owned snapshot avoids both caller-lifetime dependencies and
// the host waits of pageable staging, regardless of the original allocation type.
// Pack all entries into one allocation while keeping 16-byte-aligned origins.
class HostSourceSnapshots {
 public:
  // A registered allocation can have a distinct device alias. Read the CPU mapping.
  static const char* hostAddress(const void* ptr, const amd::Memory* memory, size_t offset) {
    if (memory != nullptr && memory->getHostMem() != nullptr) {
      return static_cast<const char*>(memory->getHostMem()) + offset;
    }
    return static_cast<const char*>(ptr);
  }

  bool add(const void* source, size_t width, size_t& offset, size_t height = 1, size_t depth = 1,
           size_t row_pitch = 0, size_t slice_pitch = 0) {
    if (height == 0 || depth == 0 || width > SIZE_MAX / height ||
        width * height > SIZE_MAX / depth) {
      return false;
    }
    row_pitch = row_pitch ? row_pitch : width;
    slice_pitch = slice_pitch ? slice_pitch : row_pitch * height;
    const RegionKey key{
        reinterpret_cast<uintptr_t>(source), width, height, depth, row_pitch, slice_pitch};
    const auto existing = offsets_.find(key);
    if (existing != offsets_.end()) {
      offset = existing->second;
      return true;
    }
    const size_t bytes = width * height * depth;
    const size_t padding = (kAlignment - size_ % kAlignment) % kAlignment;
    if (size_ > SIZE_MAX - padding || bytes > SIZE_MAX - size_ - padding) {
      return false;
    }
    offset = size_ + padding;
    size_ = offset + bytes;
    offsets_.emplace(key, offset);
    regions_.push_back({source, width, height, depth, row_pitch, slice_pitch, offset});
    return true;
  }

  bool empty() const { return regions_.empty(); }

  std::shared_ptr<amd::Buffer> capture(amd::Context& context, hip::Stream& stream) const {
    if (empty()) {
      return {};
    }
    auto snapshot = stream.AcquireBatchStorage(context, size_);
    if (!snapshot) return {};
    for (const auto& region : regions_) {
      for (size_t z = 0; z < region.depth; ++z) {
        for (size_t y = 0; y < region.height; ++y) {
          std::memcpy(static_cast<char*>(snapshot->getHostMem()) + region.offset +
                          (z * region.height + y) * region.width,
                      static_cast<const char*>(region.source) + z * region.slice_pitch +
                          y * region.row_pitch,
                      region.width);
        }
      }
    }
    return snapshot;
  }

 private:
  static constexpr size_t kAlignment = 16;
  using RegionKey = std::tuple<uintptr_t, size_t, size_t, size_t, size_t, size_t>;
  struct Region {
    const void* source;
    size_t width;
    size_t height;
    size_t depth;
    size_t row_pitch;
    size_t slice_pitch;
    size_t offset;
  };
  std::map<RegionKey, size_t> offsets_;
  std::vector<Region> regions_;
  size_t size_ = 0;
};

// Snapshot ownership stays on a non-user-visible completion marker. Its storage
// binding is fixed before enqueue and releases on completion or destruction.
class SnapshotReleaseMarker final : public amd::Marker {
 public:
  static SnapshotReleaseMarker* create(hip::Stream& stream, std::shared_ptr<amd::Buffer> storage) {
    auto* marker = new SnapshotReleaseMarker(stream, std::move(storage));
    constexpr bool kNonBlockingCallback = false;
    if (marker != nullptr &&
        marker->setCallback(CL_COMPLETE, ReleaseStorage, marker, kNonBlockingCallback)) {
      return marker;
    }
    if (marker != nullptr) {
      marker->release();
    }
    return nullptr;
  }

 private:
  SnapshotReleaseMarker(hip::Stream& stream, std::shared_ptr<amd::Buffer> storage)
      : amd::Marker(stream, false), storage_(std::move(storage)) {
    setCommandEntryScope(amd::Device::kCacheStateIgnore);
  }
  static void CL_CALLBACK ReleaseStorage(cl_event, int32_t, void* marker) {
    static_cast<SnapshotReleaseMarker*>(marker)->storage_.reset();
  }
  std::shared_ptr<amd::Buffer> storage_;
};

// Builds the batch command covering one device's operation list. `operations` is consumed.
template <typename Command, typename Operation>
static amd::Command* CreateBatchCommand(std::vector<Operation>& operations,
                                        cl_command_type command_type, hip::Stream& queue_stream,
                                        const amd::Command::EventWaitList& wait_list) {
  if constexpr (std::is_same_v<Operation, amd::BatchWriteMemoryOp>) {
    std::vector<std::vector<char>> host_snapshots;
    if (!AMD_DIRECT_DISPATCH) {
      for (Operation& op : operations) {
        if (op.metadata.srcAccessOrder_ == amd::CopyMetadata::kSrcAccessOrderDuringApiCall) {
          host_snapshots.emplace_back(op.size);
          std::memcpy(host_snapshots.back().data(), op.src_host, op.size);
          op.src_host = host_snapshots.back().data();
        }
      }
    }
    return new amd::BatchWriteMemoryCommand(queue_stream, command_type, wait_list,
                                            std::move(operations), std::move(host_snapshots));
  } else {
    return new Command(queue_stream, command_type, wait_list, std::move(operations));
  }
}

template <typename Command, typename Operation> static hipError_t EnqueueBatchCommands(
    std::vector<std::vector<Operation>>& operations_by_device, cl_command_type command_type,
    hip::Stream& stream, bool is_async, amd::Command* stream_wait_cmd,
    amd::Command::EventWaitList& marker_wait_list,
    const amd::Command::EventWaitList* earlier_cmds = nullptr,
    const std::vector<std::shared_ptr<amd::Buffer>>* snapshots_by_device = nullptr,
    std::vector<amd::Command*>* completion_commands = nullptr) {
  for (size_t device_id = 0; device_id < operations_by_device.size(); ++device_id) {
    std::vector<Operation>& operations = operations_by_device[device_id];
    if (operations.empty()) {
      continue;
    }

    hip::Stream* queue_stream = static_cast<int>(device_id) == stream.DeviceId()
                                    ? &stream
                                    : hip::getNullStream(*g_devices[device_id]->asContext());
    amd::Command::EventWaitList wait_list;
    if (queue_stream != &stream && stream_wait_cmd != nullptr) {
      wait_list.push_back(stream_wait_cmd);
    }
    if (earlier_cmds != nullptr) {
      wait_list.insert(wait_list.end(), earlier_cmds->begin(), earlier_cmds->end());
    }

    amd::Command* batch_cmd =
        CreateBatchCommand<Command>(operations, command_type, *queue_stream, wait_list);
    if (batch_cmd == nullptr) {
      return hipErrorOutOfMemory;
    }

    amd::Marker* release_marker = nullptr;
    const auto snapshot = snapshots_by_device && device_id < snapshots_by_device->size()
                              ? (*snapshots_by_device)[device_id]
                              : nullptr;
    if (snapshot) {
      release_marker = SnapshotReleaseMarker::create(*queue_stream, snapshot);
      if (release_marker == nullptr) {
        batch_cmd->release();
        return hipErrorOutOfMemory;
      }
    }
    if (completion_commands != nullptr) {
      // Keep an independent completion signal even if another thread appends
      // work to this queue before we wait for the original operands.
      batch_cmd->RequireSignal();
      batch_cmd->retain();
      completion_commands->push_back(batch_cmd);
    }
    batch_cmd->enqueue();
    if (release_marker != nullptr) {
      release_marker->enqueue();
      release_marker->release();
    }
    if (!is_async) {
      batch_cmd->queue()->finishCommand(batch_cmd);
    } else if (queue_stream != &stream) {
      batch_cmd->retain();
      marker_wait_list.push_back(batch_cmd);
    }
    batch_cmd->release();
  }
  return hipSuccess;
}

// ================================================================================================
// Releases the batch commands that EnqueueBatchCommands placed on other GPUs' null streams.
// When status is hipSuccess, the caller's stream first receives a marker that waits for them.
static hipError_t EnqueueBatchMarker(hipError_t status, hip::Stream& stream,
                                     amd::Command::EventWaitList& marker_wait_list) {
  if (status == hipSuccess && !marker_wait_list.empty()) {
    amd::Command* dependent_marker = new amd::Marker(stream, true, marker_wait_list);
    if (dependent_marker == nullptr) {
      status = hipErrorOutOfMemory;
    } else {
      dependent_marker->enqueue();
      dependent_marker->release();
    }
  }
  for (amd::Event* cmd : marker_wait_list) {
    cmd->release();
  }
  return status;
}

// ================================================================================================
// Returns the attribute flags that apply to copy `copyIdx`.
static inline unsigned int getBatchCopyFlags(hipExtMemcpyAttributes* attrs, size_t* attrsIdxs,
                                             size_t numAttrs, size_t copyIdx, size_t& attrIdx) {
  if (attrs == nullptr || numAttrs == 0) return 0;
  while (attrIdx + 1 < numAttrs && attrsIdxs[attrIdx + 1] <= copyIdx) ++attrIdx;
  return attrs[attrIdx].flags;
}

// ================================================================================================
// Returns true if the per-entry wait and signal are well formed.
static bool validateBatchWaitSignal(const hipExtMemcpyWait* wait,
                                    const hipExtMemcpySignal* signal) {
  auto aligned8 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 7) == 0; };
  if (wait != nullptr) {
    if (wait->compareOp > hipExtMemcpyWaitGt || wait->reserved0 != 0) return false;
    for (uint64_t r : wait->reserved) {
      if (r != 0) return false;
    }
    if (wait->compareOp == hipExtMemcpyWaitNone) {
      if (wait->addr != nullptr || wait->value != 0 || wait->mask != 0) return false;
    } else if (wait->addr == nullptr || !aligned8(wait->addr)) {
      return false;
    }
  }
  if (signal != nullptr) {
    if (signal->signalOp > hipExtMemcpySignalSub || signal->reserved0 != 0) return false;
    for (uint64_t r : signal->reserved) {
      if (r != 0) return false;
    }
    if (signal->signalOp == hipExtMemcpySignalNone) {
      if (signal->addr != nullptr || signal->data != 0) return false;
    } else if (signal->addr == nullptr || !aligned8(signal->addr)) {
      return false;
    }
  }
  return true;
}

// ================================================================================================
hipError_t ihipValidateMemcpyBatch(void** dsts, void** srcs, size_t* sizes, size_t* sizesDst,
                                   hipExtMemcpyWait* waits, hipExtMemcpySignal* signals,
                                   size_t count, hipExtMemcpyAttributes* attrs,
                                   size_t* attrsIdxs, size_t numAttrs, size_t* failIdx,
                                   bool allowDisabledCopies) {
  // Reports the entry a per-entry error refers to.
  const auto fail = [failIdx](size_t i, hipError_t error) {
    if (failIdx != nullptr) *failIdx = i;
    return error;
  };

  // SIZE_MAX unless a specific entry is at fault.
  if (failIdx != nullptr) *failIdx = SIZE_MAX;

  if (dsts == nullptr || srcs == nullptr || sizes == nullptr || count == 0) {
    return hipErrorInvalidValue;
  }

  if (numAttrs > 0) {
    if (attrs == nullptr || attrsIdxs == nullptr) {
      return hipErrorInvalidValue;
    }
    if (attrsIdxs[0] != 0 || numAttrs > count) {
      return hipErrorInvalidValue;
    }
    for (size_t i = 1; i < numAttrs; ++i) {
      if (attrsIdxs[i] <= attrsIdxs[i - 1] || attrsIdxs[i] >= count) {
        return hipErrorInvalidValue;
      }
    }
    constexpr unsigned int kValidFlagMask =
        hipMemcpyFlagPreferOverlapWithCompute | hipMemcpyFlagExtPreferCE |
        hipMemcpyFlagExtPreferComputeEngine | hipMemcpyFlagExtOpSwap |
        hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst |
        hipMemcpyFlagExtPreferLinear | hipMemcpyFlagExtPreferBroadcast;
    for (size_t i = 0; i < numAttrs; ++i) {
      if (attrs[i].srcAccessOrder < hipMemcpySrcAccessOrderStream ||
          attrs[i].srcAccessOrder > hipMemcpySrcAccessOrderAny) {
        return hipErrorInvalidValue;
      }
      const unsigned int f = attrs[i].flags;
      if (f & ~kValidFlagMask) {
        return hipErrorInvalidValue;
      }
      if ((f & hipMemcpyFlagExtOpSwap) &&
          (f & (hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst))) {
        return hipErrorInvalidValue;
      }
      if ((f & hipMemcpyFlagExtPreferCE) && (f & hipMemcpyFlagExtPreferComputeEngine)) {
        return hipErrorInvalidValue;
      }
      // The shader copy path is linear only.
      if ((f & hipMemcpyFlagExtPreferComputeEngine) &&
          (f & (hipMemcpyFlagExtOpSwap | hipMemcpyFlagExtOpIndirectSrc |
                hipMemcpyFlagExtOpIndirectDst))) {
        return hipErrorInvalidValue;
      }
      // Grouping hints: validated but not yet acted on.
      if ((f & hipMemcpyFlagExtPreferLinear) && (f & hipMemcpyFlagExtPreferBroadcast)) {
        return hipErrorInvalidValue;
      }
      if ((f & hipMemcpyFlagExtPreferBroadcast) &&
          (f & (hipMemcpyFlagExtOpSwap | hipMemcpyFlagExtOpIndirectSrc |
                hipMemcpyFlagExtOpIndirectDst))) {
        return hipErrorInvalidValue;
      }
      for (size_t r = 0; r < sizeof(attrs[i].reserved) / sizeof(attrs[i].reserved[0]); ++r) {
        if (attrs[i].reserved[r] != 0) {
          return hipErrorInvalidValue;
        }
      }
    }
  }

  size_t sizeAttrIdx = 0;
  for (size_t i = 0; i < count; ++i) {
    if (sizes[i] == 0) {
      if (allowDisabledCopies) {
        continue;
      }
      return fail(i, hipErrorInvalidValue);
    }
    // sizesDst applies to swap entries only (0 < sizesDst[i] <= sizes[i]); it must be 0 otherwise.
    if (sizesDst != nullptr) {
      const bool isSwap = getBatchCopyFlags(attrs, attrsIdxs, numAttrs, i, sizeAttrIdx) &
                          hipMemcpyFlagExtOpSwap;
      if (isSwap ? (sizesDst[i] == 0 || sizesDst[i] > sizes[i]) : sizesDst[i] != 0) {
        return fail(i, hipErrorInvalidValue);
      }
    }
  }

  if (waits != nullptr || signals != nullptr) {
    for (size_t i = 0; i < count; ++i) {
      if (!validateBatchWaitSignal(waits != nullptr ? &waits[i] : nullptr,
                                   signals != nullptr ? &signals[i] : nullptr)) {
        return fail(i, hipErrorInvalidValue);
      }
    }
  }

  for (size_t i = 0; i < count; ++i) {
    if (sizes[i] != 0 && (dsts[i] == nullptr || srcs[i] == nullptr)) {
      return fail(i, hipErrorInvalidValue);
    }
  }

  return hipSuccess;
}

// One run of a classified batch: per-device operation lists, indexed by device.
struct BatchCopyRun {
  std::vector<std::vector<amd::BatchCopyOp>> copy_ops;
  std::vector<std::vector<amd::BatchWriteMemoryOp>> write_ops;
  std::vector<std::vector<amd::BatchReadMemoryOp>> read_ops;
};

// A batch sorted into the operation lists of the devices whose queues will run it. An unordered
// batch is a single run; an ordered one (any entry waits) is a sequence of runs, each of one kind
// on one device, that must execute in order.
struct BatchCopyClassification {
  std::vector<BatchCopyRun> runs;
  bool ordered = false;
  size_t last_sync_run = SIZE_MAX;
  std::vector<std::shared_ptr<amd::Buffer>> snapshots;
  std::vector<size_t> host_to_host_indices;
};

// Merges adjacent copies of a batch into one op, since the host cost is per copy. Only copies
// whose path (shader or SDMA) is known here merge: peer-to-peer and device-to-device ones, not
// imported (IPC/VMM) or host-direct memory, swap or indirect entries, nor batches with waits,
// signals, or attributes that ask for individual copies or broadcasts. The path follows the
// device's copy cutoffs (Settings::useShaderCopy), and the part, the copy and the result must take
// the same path.
//
// The limits follow the batch: the number of distinct memory objects the batched lookup saw and
// the sizes of the entries.
// - The order is probed over 2 * objects entries. The first entry that continues the last op makes
//   the batch sequential; none makes it interleaved, where a table keeps the last op per
//   (source, destination) pair. Only SDMA copies merge through it, since shader copies gain little
//   in that order.
// - Shader copies need about kEntriesPerDispatch entries per size class, because copyBufferBatch
//   issues one dispatch per class and merged ops have many sizes.
// - ROCr's SDMA batch copy folds copies with the same source and size into one packet, which
//   merging loses. Sequential merging still wins at any size, and the pair table needs four
//   windows of entries to pay for itself, unless DEBUG_CLR_ENABLE_ABCE is set.
class BatchCopyMerger {
 public:
  struct SizeStats {
    size_t min;    //!< Smallest non-zero size, SIZE_MAX when there is none
    size_t max;
    size_t total;
  };

  // `objects` is the number of distinct memory objects of the batch, 0 when unknown.
  BatchCopyMerger(const device::Settings& settings, size_t count, const SizeStats& sizes,
                  size_t objects, const hipExtMemcpyAttributes* attrs, size_t numAttrs,
                  bool hasWaitSignal)
      : settings_(settings),
        objects_(objects != 0 ? objects : kMaxWindow / 2),
        window_(std::min(std::max(2 * objects_, kMinWindow), kMaxWindow)) {
    // A merged op is at most the bytes of its pair; a call has one source and objects - 1
    // destinations in the common case.
    const size_t pairs = std::max<size_t>(objects_, 2) - 1;
    const size_t largestMerged = std::max(sizes.total / pairs, sizes.min);
    const size_t classes = amd::mostBitSet64(largestMerged / sizes.min) + 1;
    shaderBatch_ = count >= kEntriesPerDispatch * classes;
    tableBatch_ = DEBUG_CLR_ENABLE_ABCE || count >= 4 * window_;
    // Without a preference only peer-to-peer copies above the P2P cutoff take SDMA.
    anySdma_ = !settings.useShaderCopy(sizes.max, true);
    // Copies that ask to be issued individually, or as a broadcast, are not merged.
    bool individual = false;
    for (size_t a = 0; a < numAttrs; ++a) {
      anySdma_ = anySdma_ || (attrs[a].flags & hipMemcpyFlagExtPreferCE) != 0;
      individual = individual ||
          (attrs[a].flags & (hipMemcpyFlagExtPreferLinear | hipMemcpyFlagExtPreferBroadcast)) != 0;
    }
    enabled_ = !hasWaitSignal && !individual && settings.rocr_backend_ &&
        (shaderBatch_ || anySdma_);
  }

  // False once no copy of the batch can merge; the caller then skips merge().
  bool enabled() const { return enabled_; }

  // Merges the copy into an op of `ops` (the executing device's) that it continues, and returns
  // true; otherwise the caller appends it, as entry `entry`.
  bool merge(std::vector<amd::BatchCopyOp>& ops, int device, size_t entry, bool isP2P,
             amd::Memory* src, amd::Memory* dst, size_t srcOffset, size_t dstOffset, size_t size,
             const amd::CopyMetadata& metadata) {
    const bool sdma = onSdma(isP2P, size, metadata);
    if (!sdma && (!shaderBatch_ || interleaved_)) return false;
    if (imported(*src) || imported(*dst) || hostDirect(*src) || hostDirect(*dst) ||
        !(isP2P || (getMemoryType(src) == hipMemoryTypeDevice &&
                    getMemoryType(dst) == hipMemoryTypeDevice))) {
      return false;
    }
    if (!ops.empty() &&
        extend(ops.back(), isP2P, sdma, src, dst, srcOffset, dstOffset, size, metadata)) {
      decided_ = true;  // sequential: entries continue the last op
      return true;
    }
    if (!decided_) {
      if (entry < window_) return false;
      // Nothing in the window continued the last op: only the pair table can merge from here on.
      decided_ = true;
      interleaved_ = true;
      enabled_ = anySdma_ && tableBatch_;
    }
    if (!interleaved_ || !enabled_) return false;
    if (!reviewed_ && entry >= 3 * window_) {
      reviewed_ = true;
      if (hits_ == 0) {
        enabled_ = false;  // no pair recurred either: nothing in this batch merges
        return false;
      }
    }
    return sdma &&
        mergeThroughTable(ops, device, isP2P, src, dst, srcOffset, dstOffset, size, metadata);
  }

 private:
  // Merging this many entries saves about as much as one extra shader dispatch costs.
  static constexpr size_t kEntriesPerDispatch = 64;
  static constexpr size_t kMinWindow = 4;
  static constexpr size_t kMaxWindow = 64;

  struct HostDirect {
    const amd::Memory* mem = nullptr;
    bool direct = false;
  };

  struct Slot {
    const amd::Memory* src = nullptr;
    const amd::Memory* dst = nullptr;
    int device = -1;
    size_t op = 0;  //!< Index of the pair's last op in the device's vector
  };

  // Imported memory can have another physical owner than its device view, which changes the copy
  // path.
  static bool imported(const amd::Memory& mem) { return mem.ipcShared() || mem.vmmImported(); }

  // Hash for the power-of-two tables. The memory objects sit at regular strides, which would leave
  // the low bits of the addresses constant, so the bits are mixed.
  static size_t hashPointers(const void* a, const void* b = nullptr) {
    return static_cast<size_t>((reinterpret_cast<uintptr_t>(a) * 0x9E3779B97F4A7C15ull ^
                                reinterpret_cast<uintptr_t>(b) * 0xC2B2AE3D27D4EB4Full) >> 32);
  }

  // Memory the backend accesses directly from the host (such as fine-grained system memory) has its
  // own path rules, so it is kept out instead of described to the shared rule. Cached per memory
  // object in a table of two slots per object; a memory without a device allocation yet is not
  // merged, and is not allocated here.
  bool hostDirect(amd::Memory& mem) {
    if (hostDirect_.empty()) hostDirect_.resize(amd::nextPowerOfTwo(2 * objects_));
    HostDirect& entry = hostDirect_[hashPointers(&mem) & (hostDirect_.size() - 1)];
    if (entry.mem != &mem) {
      const device::Memory* devMem = mem.getDeviceMemory(*mem.getContext().devices()[0], false);
      entry = {&mem, devMem == nullptr || devMem->isHostMemDirectAccess()};
    }
    return entry.direct;
  }

  // The path of a non-imported copy between device memory, as the blit manager decides it. Imported
  // and host-direct memory never get here, so the memory-specific exceptions do not apply.
  bool onSdma(bool isP2P, size_t size, const amd::CopyMetadata& metadata) const {
    switch (metadata.copyEnginePreference_) {
      case amd::CopyMetadata::BLIT:
        return false;
      case amd::CopyMetadata::SDMA:
        return true;
      default:
        return !settings_.useShaderCopy(size, isP2P);
    }
  }

  // Extends `last` if the copy continues it: same memory objects and linear copy attributes,
  // adjacent ranges, and the part, the copy and the result all take the copy's path.
  bool extend(amd::BatchCopyOp& last, bool isP2P, bool sdma, const amd::Memory* src,
              const amd::Memory* dst, size_t srcOffset, size_t dstOffset, size_t size,
              const amd::CopyMetadata& metadata) const {
    if (last.srcMemory != src || last.dstMemory != dst ||
        last.metadata.flags_ != metadata.flags_ ||
        metadata.copyOpType_ != amd::CopyMetadata::kCopyOpLinear ||
        last.srcOffset + last.size != srcOffset || last.dstOffset + last.size != dstOffset ||
        onSdma(isP2P, last.size, metadata) != sdma ||
        onSdma(isP2P, last.size + size, metadata) != sdma) {
      return false;
    }
    last.size += size;
    return true;
  }

  // The last op per (source, destination) pair of an interleaved batch, in a table of two slots per
  // possible pair; a pair that collides evicts the other.
  bool mergeThroughTable(std::vector<amd::BatchCopyOp>& ops, int device, bool isP2P,
                         amd::Memory* src, amd::Memory* dst, size_t srcOffset, size_t dstOffset,
                         size_t size, const amd::CopyMetadata& metadata) {
    if (slots_.empty()) slots_.resize(amd::nextPowerOfTwo(2 * objects_ * objects_));
    Slot& slot = slots_[hashPointers(src, dst) & (slots_.size() - 1)];
    if (slot.src == src && slot.dst == dst && slot.device == device &&
        extend(ops[slot.op], isP2P, true, src, dst, srcOffset, dstOffset, size, metadata)) {
      ++hits_;
      return true;
    }
    slot = {src, dst, device, ops.size()};  // the op the caller appends next
    return false;
  }

  const device::Settings& settings_;
  const size_t objects_;   //!< Distinct memory objects of the batch
  const size_t window_;    //!< Entries probed for the order
  bool shaderBatch_ = false;  //!< The batch is large enough to merge shader copies
  bool tableBatch_ = false;   //!< The batch is large enough for the pair table
  bool anySdma_ = false;      //!< Some copy of the batch can take SDMA
  bool enabled_ = false;
  bool decided_ = false;      //!< The order is known: at the first hit, or at the end of the window
  bool reviewed_ = false;     //!< The zero-hit shutoff was checked, from 3 windows on
  bool interleaved_ = false;  //!< Entries do not continue the last op
  size_t hits_ = 0;           //!< Entries merged through the table
  // The tables are allocated on first use: most batches never consult them.
  std::vector<Slot> slots_;
  std::vector<HostDirect> hostDirect_;
};

// Classifies every entry of a batch that passed ihipValidateMemcpyBatch. Shared by the immediate
// submission path and the graph node path.
static hipError_t ClassifyMemcpyBatch(void** dsts, void** srcs, size_t* sizes, size_t* sizesDst,
                                      hipExtMemcpyWait* waits, hipExtMemcpySignal* signals,
                                      size_t count, hipExtMemcpyAttributes* attrs,
                                      size_t* attrsIdxs, size_t numAttrs, hip::Stream& stream,
                                      bool isAsync, size_t* failIdx,
                                      BatchCopyClassification& classification, bool immediate) {
  // Reports the entry a per-entry error refers to.
  const auto fail = [failIdx](size_t i, hipError_t error) {
    if (failIdx != nullptr) *failIdx = i;
    return error;
  };

  // Pre-compute memory objects once per copy to avoid repeated expensive
  // getMemoryObject calls later in validation, classification, and submission.
  std::vector<amd::Memory*> srcMemories(count, nullptr);
  std::vector<amd::Memory*> dstMemories(count, nullptr);
  std::vector<size_t> srcOffsets(count, 0);
  std::vector<size_t> dstOffsets(count, 0);
  size_t objectCount = 0;

  // Hoisted device fetch: avoid repeated TLS lookups inside the batched lookup and per-iteration
  // validation below. Do NOT insert hip::setCurrentDevice() between this point and the loop end.
  hip::Device* dev = hip::getCurrentDevice();
  if (dev == nullptr) {
    return hipErrorInvalidDevice;
  }
  amd::Device& amdDev = *dev->devices()[0];

  // Batched memory object lookup for src/dst pairs with single lock acquisition
  getMemoryObjectBatchPairs(dev, srcs, dsts, count, srcMemories, dstMemories, srcOffsets,
                            dstOffsets, &objectCount);

  size_t validateAttrIdx = 0;
  BatchCopyMerger::SizeStats sizeStats{SIZE_MAX, 0, 0};
  for (size_t i = 0; i < count; ++i) {
    if (sizes[i] == 0) {
      continue;
    }
    sizeStats.min = std::min(sizeStats.min, sizes[i]);
    sizeStats.max = std::max(sizeStats.max, sizes[i]);
    sizeStats.total += sizes[i];
    // Indirect copies pass a sizeof(void*) pointer-holder on the indirect side and
    // dereference the real buffer on-device at execution time, so sizes[i] describes
    // the eventual data buffer.
    const unsigned int copyFlags =
        getBatchCopyFlags(attrs, attrsIdxs, numAttrs, i, validateAttrIdx);
    const size_t actualSrcSize =
        (copyFlags & hipMemcpyFlagExtOpIndirectSrc) ? sizeof(void*) : sizes[i];
    const size_t actualDstSize =
        (copyFlags & hipMemcpyFlagExtOpIndirectDst) ? sizeof(void*) : sizes[i];

    // Host-to-host (both pointers have no associated memory object) is always
    // valid for hipMemcpyDefault.
    if (srcMemories[i] == nullptr && dstMemories[i] == nullptr) {
      continue;
    }

    hipError_t status;
    if (srcMemories[i] != nullptr && dstMemories[i] != nullptr) {
      status = ihipMemcpy_validate(amdDev, dstMemories[i], srcMemories[i], actualSrcSize,
                                   actualDstSize, dstOffsets[i], srcOffsets[i]);
    } else if (srcMemories[i] != nullptr) {
      status = ihipMemcpy_validate_memory(amdDev, srcMemories[i], actualSrcSize, srcOffsets[i],
                                          /*read_write*/ false);
    } else {
      status = ihipMemcpy_validate_memory(amdDev, dstMemories[i], actualDstSize, dstOffsets[i],
                                          /*read_write*/ true);
    }
    if (status != hipSuccess) {
      return fail(i, status);
    }
  }

  if (attrs != nullptr && !stream.device().settings().sdma_swap_supported_) {
    for (size_t i = 0; i < numAttrs; ++i) {
      if (attrs[i].flags & hipMemcpyFlagExtOpSwap) {
        return hipErrorNotSupported;
      }
    }
  }

  if (attrs != nullptr && !stream.device().settings().sdma_indirect_supported_) {
    const unsigned int kIndirectMask =
        hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst;
    for (size_t i = 0; i < numAttrs; ++i) {
      if (attrs[i].flags & kIndirectMask) {
        return hipErrorNotSupported;
      }
    }
  }

  // An asymmetric swap without SDMA support is decomposed into two ops: one extra op per such entry.
  // sizesDst is non-zero only for swap entries (validated above).
  size_t extraOps = 0;
  if (sizesDst != nullptr && !stream.device().settings().sdma_asymmetric_swap_supported_) {
    for (size_t i = 0; i < count; ++i) {
      extraOps += (sizesDst[i] != 0 && sizesDst[i] != sizes[i]);
    }
  }

  // Classify copies by type and group them by the queue device that will execute each batch.
  std::vector<std::vector<amd::BatchCopyOp>> copy_ops_by_device(g_devices.size());
  std::vector<std::vector<amd::BatchWriteMemoryOp>> write_ops_by_device(g_devices.size());
  std::vector<std::vector<amd::BatchReadMemoryOp>> read_ops_by_device(g_devices.size());
  std::vector<size_t>& hostToHostIndices = classification.host_to_host_indices;

  // A wait may depend on any lower-index entry, so a batch with waits is submitted as contiguous
  // runs of one kind and executing device, in input order.
  enum class RunKind { kNone, kCopy, kWrite, kRead };
  std::vector<BatchCopyRun>& runs = classification.runs;
  RunKind run_kind = RunKind::kNone;
  int run_device = -1;
  bool& ordered = classification.ordered;
  for (size_t i = 0; waits != nullptr && !ordered && i < count; ++i) {
    ordered = waits[i].compareOp != hipExtMemcpyWaitNone;
  }
  auto closeRun = [&]() {
    runs.push_back({std::move(copy_ops_by_device), std::move(write_ops_by_device),
                    std::move(read_ops_by_device)});
    copy_ops_by_device.assign(g_devices.size(), {});
    write_ops_by_device.assign(g_devices.size(), {});
    read_ops_by_device.assign(g_devices.size(), {});
  };
  auto startRun = [&](RunKind kind, int device) {
    if (ordered && run_kind != RunKind::kNone && (run_kind != kind || run_device != device)) {
      closeRun();
    }
    run_kind = kind;
    run_device = device;
  };

  // Swap and indirect operations require the SDMA batch path. Allow device-to-device
  // and pinned host/device transfers; reject host-only and pageable-host copies.
  const unsigned int kExtOpFlagMask =
      hipMemcpyFlagExtOpSwap | hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst;
  size_t attrIdx = 0;
  BatchCopyMerger merger(stream.device().settings(), count, sizeStats, objectCount, attrs,
                         numAttrs, waits != nullptr || signals != nullptr);

  std::vector<HostSourceSnapshots> sources;
  std::vector<size_t> first_source;
  auto classifyEntries = [&](auto waitSignalTag) -> hipError_t {
    constexpr bool withWaitSignal = decltype(waitSignalTag)::value;
    for (size_t i = 0; i < count; ++i) {
      if (sizes[i] == 0) {
        continue;
      }
      hip::MemcpyType type;
      if (srcMemories[i] == nullptr && dstMemories[i] == nullptr) {
        type = hipHostToHost;
      } else if (srcMemories[i] == nullptr) {
        type =
            (getMemoryType(dstMemories[i]) == hipMemoryTypeHost) ? hipHostToHost : hipWriteBuffer;
      } else if (dstMemories[i] == nullptr) {
        type = (getMemoryType(srcMemories[i]) == hipMemoryTypeHost) ? hipHostToHost : hipReadBuffer;
      } else {
        type = ihipGetMemcpyType(srcMemories[i], dstMemories[i], hipMemcpyDefault);
      }

      const unsigned int copyFlags = getBatchCopyFlags(attrs, attrsIdxs, numAttrs, i, attrIdx);

      // Waits/signals run on SDMA and need memory objects on both sides.
      amd::BatchCopyWait wait;
      amd::BatchCopySignal signal;
      if (withWaitSignal && waits != nullptr && waits[i].compareOp != hipExtMemcpyWaitNone) {
        wait.addr = waits[i].addr;
        wait.value = waits[i].value;
        wait.mask = (waits[i].mask == 0) ? UINT64_MAX : waits[i].mask;
        wait.function = waits[i].compareOp;
      }
      if (withWaitSignal && signals != nullptr && signals[i].signalOp != hipExtMemcpySignalNone) {
        signal.addr = signals[i].addr;
        signal.data = signals[i].data;
        signal.operation = signals[i].signalOp;
      }
      const bool hasWaitSignal = wait.function != 0 || signal.operation != 0;
      if (hasWaitSignal &&
          ((type != hipCopyBuffer && type != hipCopyBufferSDMA && type != hipCopyBufferP2P) ||
           (copyFlags & hipMemcpyFlagExtPreferComputeEngine) ||
           (getMemoryType(srcMemories[i]) == hipMemoryTypeHost &&
            getMemoryType(dstMemories[i]) == hipMemoryTypeHost))) {
        return fail(i, hipErrorNotSupported);
      }

      if (copyFlags & kExtOpFlagMask) {
        switch (type) {
          case hipCopyBuffer:
          case hipCopyBufferSDMA: {
            amd::Memory* sMem = srcMemories[i];
            amd::Memory* dMem = dstMemories[i];
            if (sMem == nullptr || dMem == nullptr ||
                (getMemoryType(sMem) == hipMemoryTypeHost &&
                 getMemoryType(dMem) == hipMemoryTypeHost)) {
              return fail(i, hipErrorNotSupported);
            }
            break;
          }
          case hipCopyBufferP2P:
            break;
          case hipHostToHost:
          case hipWriteBuffer:
          case hipReadBuffer:
            return fail(i, hipErrorNotSupported);
        }

        // ROCr would reject it asynchronously, too late to report.
        if (copyFlags & hipMemcpyFlagExtOpSwap) {
          const uintptr_t alignMask = stream.device().settings().sdma_swap_alignment_ - 1;
          if (((reinterpret_cast<uintptr_t>(srcs[i]) | reinterpret_cast<uintptr_t>(dsts[i])) &
               alignMask) != 0) {
            return fail(i, hipErrorInvalidValue);
          }
        }

        // An indirect packet can't be split, so ROCr rejects larger entries.
        if ((copyFlags & (hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst)) &&
            sizes[i] > stream.device().settings().sdma_indirect_max_size_) {
          return fail(i, hipErrorInvalidValue);
        }
      }

      amd::CopyMetadata metadata =
          buildCopyMetadataFromAttrs(attrs, attrsIdxs, numAttrs, i, isAsync);

      // A graph rebuilds its commands at launch. Immediate submissions must
      // finish reading ephemeral host sources before returning to the caller.
      bool complete_during_call = false;
      if (immediate &&
          metadata.srcAccessOrder_ == amd::CopyMetadata::kSrcAccessOrderDuringApiCall) {
        if (copyFlags & kExtOpFlagMask) {
          // Swaps write the source and indirect entries dereference pointer holders.
          complete_during_call = true;
        } else if (type != hipHostToHost && dstMemories[i] != nullptr &&
                   (srcMemories[i] == nullptr ||
                    getMemoryType(srcMemories[i]) == hipMemoryTypeHost)) {
          if (sources.empty()) {
            sources.resize(g_devices.size());
            first_source.resize(g_devices.size());
          }
          const int device = dstMemories[i]->getUserData().deviceId;
          if (sources[device].empty()) first_source[device] = i;
          const char* source =
              HostSourceSnapshots::hostAddress(srcs[i], srcMemories[i], srcOffsets[i]);
          if (!sources[device].add(source, sizes[i], srcOffsets[i])) {
            return fail(i, hipErrorInvalidValue);
          }
          // Bind the packed buffer after validating every entry, before submission.
          metadata.hostSnapshot_ = true;
          if (!hasWaitSignal) {
            // Keep unbound snapshots out of device-to-device copy processing.
            if constexpr (withWaitSignal) startRun(RunKind::kCopy, device);
            copy_ops_by_device[device].emplace_back(nullptr, dstMemories[i], srcOffsets[i],
                                                    dstOffsets[i], sizes[i], metadata);
            continue;
          }
          type = hipCopyBuffer;
        }
      }

      // Validated up front; non-zero only for swap entries.
      const size_t sizeB = (sizesDst != nullptr) ? sizesDst[i] : 0;

      switch (type) {
        case hipCopyBuffer:
        case hipCopyBufferSDMA:
        case hipCopyBufferP2P: {
          int device_id;
          if (metadata.hostSnapshot_) {
            device_id = dstMemories[i]->getUserData().deviceId;
          } else if (type == hipCopyBufferP2P) {
            device_id = stream.DeviceId();
          } else {
            const hipMemoryType src_memory_type = getMemoryType(srcMemories[i]);
            const hipMemoryType dst_memory_type = getMemoryType(dstMemories[i]);
            device_id =
                (src_memory_type == hipMemoryTypeDevice && dst_memory_type == hipMemoryTypeHost)
                    ? srcMemories[i]->getUserData().deviceId
                    : dstMemories[i]->getUserData().deviceId;
          }
          if (hasWaitSignal) {
            // ROCr on the executing device would reject these asynchronously, too late to report.
            const amd::Device& sdmaDev = *g_devices[device_id]->devices()[0];
            if (!sdmaDev.settings().sdma_wait_signal_supported_ ||
                (signal.operation != 0 && !sdmaDev.info().pcie_atomics64_)) {
              return fail(i, hipErrorNotSupported);
            }
            if (wait.function != 0 && !sdmaDev.settings().sdma_poll64_supported_) {
              // The masked compare must fit in one dword.
              const bool lo = (wait.mask >> 32) == 0 && (wait.value >> 32) == 0;
              const bool hi =
                  static_cast<uint32_t>(wait.mask) == 0 && static_cast<uint32_t>(wait.value) == 0;
              if (!lo && !hi) return fail(i, hipErrorNotSupported);
            }
            // SDMA needs the executing device's mapping, which can differ for registered host
            // memory.
            auto resolve = [&](void*& addr, bool atomic) {
              if (addr == nullptr) return hipSuccess;
              size_t offset = 0;
              amd::Memory* mem = getMemoryObject(dev, addr, offset);
              if (mem == nullptr || offset + sizeof(uint64_t) > mem->getSize()) {
                return hipErrorInvalidValue;
              }
              // A signal in another device's memory needs 64-bit atomics on the link to that
              // device.
              if (atomic && !g_devices[device_id]->devices()[0]->HasAtomics64Link(*mem)) {
                return hipErrorNotSupported;
              }
              if (device::Memory* devMem = mem->getDeviceMemory(sdmaDev, false)) {
                addr = reinterpret_cast<void*>(devMem->virtualAddress() + offset);
              }
              return hipSuccess;
            };
            hipError_t status = resolve(wait.addr, false);
            if (status == hipSuccess) status = resolve(signal.addr, true);
            if (status != hipSuccess) return fail(i, status);
          }
          if constexpr (withWaitSignal) startRun(RunKind::kCopy, device_id);
          auto& ops = copy_ops_by_device[device_id];
          // Size the vector once on first use: this device receives at most the remaining entries
          // plus the extra op of each decomposed swap. Ordered runs grow as needed.
          if (!ordered && ops.capacity() == 0) {
            ops.reserve((count - i) + extraOps);
          }
          if (sizeB > 0 && sizeB != sizes[i] &&
              !stream.device().settings().sdma_asymmetric_swap_supported_) {
            // A wait/signal can't be applied once across the two decomposed ops.
            if (hasWaitSignal) {
              return fail(i, hipErrorNotSupported);
            }
            // Decompose: symmetric swap of [0, sizeB) plus a linear copy of the src tail
            // [sizeB, sizes[i]). The ranges are disjoint, so the two ops are order-independent.
            ops.emplace_back(srcMemories[i], dstMemories[i], srcOffsets[i], dstOffsets[i], sizeB,
                             metadata);
            amd::CopyMetadata tailMeta = metadata;
            tailMeta.copyOpType_ = amd::CopyMetadata::kCopyOpLinear;
            ops.emplace_back(srcMemories[i], dstMemories[i], srcOffsets[i] + sizeB,
                             dstOffsets[i] + sizeB, sizes[i] - sizeB, tailMeta);
          } else if (!merger.enabled() ||
                     !merger.merge(ops, device_id, i, type == hipCopyBufferP2P, srcMemories[i],
                                   dstMemories[i], srcOffsets[i], dstOffsets[i], sizes[i],
                                   metadata)) {
            ops.emplace_back(srcMemories[i], dstMemories[i], srcOffsets[i], dstOffsets[i], sizes[i],
                             metadata, sizeB);
            if constexpr (withWaitSignal) ops.back().wait = wait;
            if constexpr (withWaitSignal) ops.back().signal = signal;
          }
          break;
        }
        case hipHostToHost:
          hostToHostIndices.push_back(i);
          break;
        case hipWriteBuffer: {
          const int device_id = dstMemories[i]->getUserData().deviceId;
          if constexpr (withWaitSignal) startRun(RunKind::kWrite, device_id);
          write_ops_by_device[device_id].emplace_back(srcs[i], dstMemories[i], dstOffsets[i],
                                                      sizes[i], metadata);
          break;
        }
        case hipReadBuffer: {
          const int device_id = srcMemories[i]->getUserData().deviceId;
          if constexpr (withWaitSignal) startRun(RunKind::kRead, device_id);
          read_ops_by_device[device_id].emplace_back(srcMemories[i], dsts[i], srcOffsets[i],
                                                     sizes[i], metadata);
          break;
        }
      }
      if (complete_during_call) {
        classification.last_sync_run = runs.size();
        // A later entry may wait on the caller. Keep it out of the prefix
        // that must complete before returning the original operands.
        if (ordered && i + 1 < count) {
          closeRun();
          run_kind = RunKind::kNone;
        }
      }
    }

    return hipSuccess;
  };
  hipError_t status = (waits != nullptr || signals != nullptr) ? classifyEntries(std::true_type{})
                                                               : classifyEntries(std::false_type{});
  if (status != hipSuccess) return status;
  closeRun();
  classification.snapshots.resize(sources.size());
  for (size_t device = 0; device < sources.size(); ++device) {
    if (sources[device].empty()) continue;
    auto& snapshot = classification.snapshots[device];
    snapshot = sources[device].capture(*g_devices[device]->asContext(), stream);
    if (!snapshot) return fail(first_source[device], hipErrorOutOfMemory);
    const auto* executor = g_devices[device]->devices()[0];
    for (auto& run : runs) {
      for (auto& op : run.copy_ops[device]) {
        if (op.metadata.hostSnapshot_) op.srcMemory = snapshot.get();
        // A companion linear transfer on the same device must not force
        // the batch through ROCr's synchronous fallback when SDMA is off.
        if (!op.hasWaitSignal() && op.metadata.copyOpType_ == amd::CopyMetadata::kCopyOpLinear &&
            op.srcMemory->getContext().containsDevice(executor) &&
            op.dstMemory->getContext().containsDevice(executor)) {
          op.metadata.copyEnginePreference_ = amd::CopyMetadata::BLIT;
        }
      }
    }
  }
  return hipSuccess;
}

// ================================================================================================
hipError_t ihipMemcpyBatch(void** dsts, void** srcs, size_t* sizes, size_t* sizesDst,
                           hipExtMemcpyWait* waits, hipExtMemcpySignal* signals,
                           size_t count,
                           hipExtMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                           hip::Stream& stream, bool isAsync, size_t* failIdx) {
  hipError_t status = ihipValidateMemcpyBatch(dsts, srcs, sizes, sizesDst, waits, signals, count,
                                              attrs, attrsIdxs, numAttrs, failIdx,
                                              /*allowDisabledCopies=*/false);
  if (status != hipSuccess) {
    return status;
  }

  BatchCopyClassification classification;
  status = ClassifyMemcpyBatch(dsts, srcs, sizes, sizesDst, waits, signals, count, attrs, attrsIdxs,
                               numAttrs, stream, isAsync, failIdx, classification, true);
  if (status != hipSuccess) {
    return status;
  }
  const bool ordered = classification.ordered;

  // Handle Host-to-Host copies synchronously
  if (!classification.host_to_host_indices.empty()) {
    stream.finish();  // Wait for prior work before CPU copy
    for (size_t idx : classification.host_to_host_indices) {
      memcpy(dsts[idx], srcs[idx], sizes[idx]);
    }
  }

  amd::Command::EventWaitList marker_wait_list;
  amd::Command* stream_wait_cmd = stream.getLastQueuedCommand(true);

  std::vector<amd::Command*> completion_commands;
  size_t prev_run_begin = 0;
  for (size_t index = 0; index < classification.runs.size(); ++index) {
    BatchCopyRun& run = classification.runs[index];
    // A run also follows what the previous run queued on other devices' streams. That run
    // followed its own predecessor, so the earlier ones are covered.
    const amd::Command::EventWaitList earlier_cmds(marker_wait_list.begin() + prev_run_begin,
                                                   marker_wait_list.end());
    prev_run_begin = marker_wait_list.size();
    const amd::Command::EventWaitList* earlier = ordered ? &earlier_cmds : nullptr;
    amd::Command* run_wait_cmd = ordered ? stream.getLastQueuedCommand(true) : stream_wait_cmd;
    if (status == hipSuccess) {
      const bool wait_for_copies =
          classification.last_sync_run != SIZE_MAX && index <= classification.last_sync_run;
      status = EnqueueBatchCommands<amd::BatchCopyMemoryCommand>(
          run.copy_ops, ROCCLR_COMMAND_BATCH_COPY_BUFFER, stream, isAsync, run_wait_cmd,
          marker_wait_list, earlier, &classification.snapshots,
          wait_for_copies ? &completion_commands : nullptr);
    }
    if (status == hipSuccess) {
      status = EnqueueBatchCommands<amd::BatchWriteMemoryCommand>(
          run.write_ops, ROCCLR_COMMAND_BATCH_WRITE_BUFFER, stream, isAsync, run_wait_cmd,
          marker_wait_list, earlier);
    }
    if (status == hipSuccess) {
      status = EnqueueBatchCommands<amd::BatchReadMemoryCommand>(
          run.read_ops, ROCCLR_COMMAND_BATCH_READ_BUFFER, stream, isAsync, run_wait_cmd,
          marker_wait_list, earlier);
    }
    if (ordered && run_wait_cmd != nullptr) {
      run_wait_cmd->release();
    }
    if (index == classification.last_sync_run) {
      // Only copy commands can contain swap or indirect operands. Wait on
      // their own signals on both local and foreign queues before the suffix.
      for (amd::Command* cmd : completion_commands) {
        if (AMD_DIRECT_DISPATCH) {
          cmd->queue()->finishCommand(cmd);
        } else {
          cmd->awaitCompletion();
        }
        if (cmd->status() < CL_COMPLETE && status == hipSuccess) status = hipErrorIllegalState;
        cmd->release();
      }
    }
  }

  if (stream_wait_cmd != nullptr) {
    stream_wait_cmd->release();
  }

  return EnqueueBatchMarker(status, stream, marker_wait_list);
}

// ================================================================================================
hipError_t ihipMemcpyBatchCreateCommands(void** dsts, void** srcs, size_t* sizes,
                                         size_t* sizesDst, hipExtMemcpyWait* waits,
                                         hipExtMemcpySignal* signals, size_t count,
                                         hipExtMemcpyAttributes* attrs, size_t* attrsIdxs,
                                         size_t numAttrs, hip::Stream& stream,
                                         std::vector<amd::Command*>& commands) {
  BatchCopyClassification classification;
  hipError_t status = ClassifyMemcpyBatch(dsts, srcs, sizes, sizesDst, waits, signals, count, attrs,
                                          attrsIdxs, numAttrs, stream, /*isAsync=*/true,
                                          /*failIdx=*/nullptr, classification, false);
  if (status != hipSuccess) {
    return status;
  }

  // A graph node is a set of commands on one stream. The two shapes the immediate path handles
  // outside that model - a CPU memcpy after draining the stream, and submissions to another
  // device's null stream joined by a marker - have no equivalent here.
  if (!classification.host_to_host_indices.empty()) {
    return hipErrorNotSupported;
  }
  const size_t stream_device = static_cast<size_t>(stream.DeviceId());
  for (const BatchCopyRun& run : classification.runs) {
    for (size_t device_id = 0; device_id < run.copy_ops.size(); ++device_id) {
      if (device_id != stream_device &&
          (!run.copy_ops[device_id].empty() || !run.write_ops[device_id].empty() ||
           !run.read_ops[device_id].empty())) {
        return hipErrorNotSupported;
      }
    }
  }

  // The node's commands execute in order on one stream, so emitting the runs in order keeps an
  // ordered batch's waits behind the entries they may depend on.
  const amd::Command::EventWaitList wait_list;
  std::vector<amd::Command*> batch_commands;
  for (BatchCopyRun& run : classification.runs) {
    auto& copy_ops = run.copy_ops[stream_device];
    auto& write_ops = run.write_ops[stream_device];
    auto& read_ops = run.read_ops[stream_device];
    if (!copy_ops.empty()) {
      batch_commands.push_back(CreateBatchCommand<amd::BatchCopyMemoryCommand>(
          copy_ops, ROCCLR_COMMAND_BATCH_COPY_BUFFER, stream, wait_list));
    }
    if (!write_ops.empty()) {
      batch_commands.push_back(CreateBatchCommand<amd::BatchWriteMemoryCommand>(
          write_ops, ROCCLR_COMMAND_BATCH_WRITE_BUFFER, stream, wait_list));
    }
    if (!read_ops.empty()) {
      batch_commands.push_back(CreateBatchCommand<amd::BatchReadMemoryCommand>(
          read_ops, ROCCLR_COMMAND_BATCH_READ_BUFFER, stream, wait_list));
    }
  }

  for (amd::Command* command : batch_commands) {
    if (command == nullptr) {
      for (amd::Command* created : batch_commands) {
        if (created != nullptr) {
          created->release();
        }
      }
      return hipErrorOutOfMemory;
    }
  }

  commands.insert(commands.end(), batch_commands.begin(), batch_commands.end());
  return hipSuccess;
}

// ================================================================================================
std::vector<hipExtMemcpyAttributes> ihipToExtMemcpyAttributes(const hipMemcpyAttributes* attrs,
                                                              size_t numAttrs) {
  std::vector<hipExtMemcpyAttributes> extAttrs;
  if (attrs == nullptr) {
    return extAttrs;
  }
  // Legacy flag set; other bits are ignored, as before hipExtMemcpyBatchAsync.
  constexpr unsigned int kLegacyFlagMask =
      hipMemcpyFlagPreferOverlapWithCompute | hipMemcpyFlagExtPreferCE |
      hipMemcpyFlagExtOpSwap | hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst;

  // Convert by value; the struct strides differ.
  extAttrs.resize(numAttrs);
  for (size_t attr_idx = 0; attr_idx < numAttrs; ++attr_idx) {
    extAttrs[attr_idx].srcAccessOrder = attrs[attr_idx].srcAccessOrder;
    extAttrs[attr_idx].srcLocHint = attrs[attr_idx].srcLocHint;
    extAttrs[attr_idx].dstLocHint = attrs[attr_idx].dstLocHint;
    extAttrs[attr_idx].flags = attrs[attr_idx].flags & kLegacyFlagMask;
  }
  return extAttrs;
}

// ================================================================================================
hipError_t hipMemcpyBatchAsync(void** dsts, void** srcs, size_t* sizes, size_t count,
                               hipMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                               size_t* failIdx, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyBatchAsync, dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, failIdx,
               stream);
  if (failIdx != nullptr) *failIdx = SIZE_MAX;
  STREAM_CAPTURE(hipMemcpyBatchAsync, stream, dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs,
                 failIdx);
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }
  CHECK_STREAM_DETACHED_API(stream);

  if (numAttrs > 0 && (attrs == nullptr || attrsIdxs == nullptr || numAttrs > count)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  std::vector<hipExtMemcpyAttributes> extAttrs = ihipToExtMemcpyAttributes(attrs, numAttrs);
  hipExtMemcpyAttributes* extAttrsPtr = extAttrs.empty() ? nullptr : extAttrs.data();

  HIP_RETURN(ihipMemcpyBatch(dsts, srcs, sizes, /*sizesDst=*/nullptr,
                             /*waits=*/nullptr, /*signals=*/nullptr, count,
                             extAttrsPtr, attrsIdxs, numAttrs,
                             *hip::getStream(stream), true, failIdx));
}

hipError_t hipExtMemcpyBatchAsync(void** dsts, void** srcs,
                                  size_t* sizes, size_t* sizesDst,
                                  hipExtMemcpyWait* waits,
                                  hipExtMemcpySignal* signals,
                                  size_t count,
                                  hipExtMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                                  hipStream_t stream) {
  HIP_INIT_API(hipExtMemcpyBatchAsync, dsts, srcs, sizes, sizesDst, waits, signals,
               count, attrs, attrsIdxs, numAttrs, stream);
  STREAM_CAPTURE(hipExtMemcpyBatchAsync, stream, dsts, srcs, sizes, sizesDst, waits, signals,
                 count, attrs, attrsIdxs, numAttrs);
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }
  CHECK_STREAM_DETACHED_API(stream);

  HIP_RETURN(ihipMemcpyBatch(dsts, srcs, sizes, sizesDst,
                             waits, signals, count,
                             attrs, attrsIdxs, numAttrs,
                             *hip::getStream(stream), true, /*failIdx=*/nullptr));
}

hipError_t hipMemcpyWithAttributesAsync(void* dst, const void* src, size_t size,
                                        hipMemcpyAttributes* attr, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyWithAttributesAsync, dst, src, size, attr, stream);
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }
  CHECK_STREAM_DETACHED_API(stream);

  if (dst == nullptr || src == nullptr || size == 0 || attr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  // Legacy flag set; other bits are ignored, matching hipMemcpyBatchAsync.
  constexpr unsigned int kLegacyFlagMask =
      hipMemcpyFlagPreferOverlapWithCompute | hipMemcpyFlagExtPreferCE |
      hipMemcpyFlagExtOpSwap | hipMemcpyFlagExtOpIndirectSrc | hipMemcpyFlagExtOpIndirectDst;

  hipExtMemcpyAttributes extAttr{};
  extAttr.srcAccessOrder = attr->srcAccessOrder;
  extAttr.srcLocHint = attr->srcLocHint;
  extAttr.dstLocHint = attr->dstLocHint;
  extAttr.flags = attr->flags & kLegacyFlagMask;

  // A single entry batch is exactly this copy. ihipMemcpyBatch validates the attribute itself.
  void* dsts[1] = {dst};
  void* srcs[1] = {const_cast<void*>(src)};
  size_t sizes[1] = {size};
  size_t attrsIdxs[1] = {0};

  HIP_RETURN(ihipMemcpyBatch(dsts, srcs, sizes, /*sizesDst=*/nullptr,
                             /*waits=*/nullptr, /*signals=*/nullptr, 1,
                             &extAttr, attrsIdxs, 1,
                             *hip::getStream(stream), true, /*failIdx=*/nullptr));
}

// ================================================================================================
#if defined(WITH_PAL_DEVICE) && !defined(WITH_HSA_DEVICE) && defined(_WIN64)
static bool IsStreamPlane(const hipMemcpy3DBatchOp& op) {
  return op.srcAccessOrder == hipMemcpySrcAccessOrderStream && !op.flags &&
         op.extent.depth == 1 && op.src.type == hipMemcpyOperandTypePointer &&
         op.dst.type == hipMemcpyOperandTypePointer && op.src.op.ptr.ptr && op.dst.op.ptr.ptr &&
         op.src.op.ptr.locHint.type == hipMemLocationTypeInvalid &&
         op.dst.op.ptr.locHint.type == hipMemLocationTypeInvalid;
}

static bool IsLocalPlaneCopy(const amd::BatchCopyRectOp& op, int device) {
  auto* src = op.src_memory;
  auto* dst = op.dst_memory;
  if (!src || !dst || src == dst || op.metadata.hostSnapshot_ ||
      IsManagedMemory(src->getMemFlags()) || IsManagedMemory(dst->getMemFlags())) {
    return false;
  }
  const bool upload = getMemoryType(src) == hipMemoryTypeHost;
  return upload != (getMemoryType(dst) == hipMemoryTypeHost) &&
         (upload ? dst : src)->getUserData().deviceId == device &&
         ihipGetMemcpyType(src, dst, hipMemcpyDefault) != hipCopyBufferP2P;
}

static bool FitsPlane(const amd::BufferRect& rect, size_t offset, size_t capacity) {
  return offset <= capacity && rect.end_ <= capacity - offset;
}

// Reuse the validated layout only after resolving both pointers and checking
// the bounds at their new offsets in the same allocations.
static bool ReusePlane(const hipMemcpy3DBatchOp& current, const hipMemcpy3DBatchOp& prior,
                       int device, std::vector<amd::BatchCopyRectOp>& ops) {
  if (!IsStreamPlane(current) || !IsStreamPlane(prior) ||
      current.extent.width != prior.extent.width ||
      current.extent.height != prior.extent.height) {
    return false;
  }
  auto same = [&](const auto& a, const auto& b) {
    return a.rowLength == b.rowLength && a.rowLength >= current.extent.width &&
           a.layerHeight == b.layerHeight && a.layerHeight >= current.extent.height;
  };
  if (!same(current.src.op.ptr, prior.src.op.ptr) || !same(current.dst.op.ptr, prior.dst.op.ptr)) {
    return false;
  }
  const auto& last = ops.back();
  amd::Memory *src = nullptr, *dst = nullptr;
  size_t x = 0, y = 0;
  getMemoryObjectPairs(hip::getCurrentDevice(), current.src.op.ptr.ptr, current.dst.op.ptr.ptr,
                       src, dst, x, y);
  auto valid = [](amd::Memory* mem, const amd::BufferRect& rect, size_t offset) {
    return !mem->parent() && !(mem->getMemFlags() & CL_MEM_VA_RANGE_AMD) &&
           FitsPlane(rect, offset, mem->getSize());
  };
  if (src != last.src_memory || dst != last.dst_memory || !IsLocalPlaneCopy(last, device) ||
      !valid(src, last.src_rect, x) || !valid(dst, last.dst_rect, y)) {
    return false;
  }
  auto next = last;
  next.src_rect.start_ = x;
  next.dst_rect.start_ = y;
  ops.push_back(next);
  return true;
}

// PAL can submit consecutive, disjoint planes as one typed SDMA rectangle.
// Keep validation and failure indices at the original per-entry granularity.
static void CombineBatchPlanes(std::vector<amd::BatchCopyRectOp>& ops,
                               const hipMemcpy3DBatchOp* descriptors, int device) {
  if (ops.size() < 2) {
    return;
  }
  constexpr size_t maxRows = 0x3fff;
  constexpr size_t maxPlanes = 0x7ff;
  constexpr size_t texelBytes = 16;
  constexpr size_t maxRowPitchBytes = 0x3fff * texelBytes;
  constexpr size_t maxSlicePitchBytes = 0xffffff;
  auto eligible = [device](const amd::BatchCopyRectOp& op, const hipMemcpy3DBatchOp& desc) {
    if (!IsStreamPlane(desc) || op.size[2] != 1 || op.size[1] > maxRows ||
        !IsLocalPlaneCopy(op, device)) {
      return false;
    }
    auto fits = [&](const amd::BufferRect& rect, size_t capacity) {
      return ((op.size[0] | rect.start_ | rect.rowPitch_ | rect.slicePitch_) & (texelBytes - 1)) == 0 &&
             rect.rowPitch_ >= op.size[0] && rect.rowPitch_ <= maxRowPitchBytes &&
             rect.slicePitch_ >= rect.rowPitch_ * op.size[1] && rect.slicePitch_ <= maxSlicePitchBytes &&
             FitsPlane(rect, rect.start_, capacity);
    };
    return fits(op.src_rect, op.src_memory->getSize()) && fits(op.dst_rect, op.dst_memory->getSize());
  };
  size_t last = 0;
  bool previous = eligible(ops[0], descriptors[0]);
  for (size_t i = 1; i < ops.size(); ++i) {
    auto& run = ops[last];
    const auto& next = ops[i];
    const bool current = eligible(next, descriptors[i]);
    const size_t depth = run.size[2];
    auto adjacent = [depth](const amd::BufferRect& a, const amd::BufferRect& b) {
      return a.rowPitch_ == b.rowPitch_ && a.slicePitch_ == b.slicePitch_ &&
             b.start_ > a.start_ && b.start_ - a.start_ == depth * a.slicePitch_;
    };
    if (previous && current && depth < maxPlanes && run.src_memory == next.src_memory &&
        run.dst_memory == next.dst_memory && run.size[0] == next.size[0] &&
        run.size[1] == next.size[1] && adjacent(run.src_rect, next.src_rect) &&
        adjacent(run.dst_rect, next.dst_rect)) {
      ++run.size.c[2];
      run.src_rect.end_ += run.src_rect.slicePitch_;
      run.dst_rect.end_ += run.dst_rect.slicePitch_;
    } else {
      ++last;
      if (last != i) {
        ops[last] = next;
      }
    }
    previous = current;
  }
  ops.erase(ops.begin() + last + 1, ops.end());
}
#endif

// Shared implementation behind hipMemcpy3DBatchAsync and hipMemcpy3DWithAttributesAsync. Callers
// validate flags, opList and the stream before handing the operations over.
static hipError_t ihipMemcpy3DBatch(size_t numOps, struct hipMemcpy3DBatchOp* opList,
                                    size_t* failIdx, hipStream_t stream) {
  *failIdx = SIZE_MAX;
  hip::Stream* hip_stream = hip::getStream(stream);

  std::vector<std::vector<amd::BatchCopyRectOp>> copy_ops_by_device(g_devices.size());
  struct EntryCopy {
    size_t index;
    HIP_MEMCPY3D desc;
    std::shared_ptr<amd::Buffer> source_snapshot;
    amd::BufferRect source_rect{};
    amd::BufferRect destination_rect{};
    amd::Memory* destination = nullptr;
    amd::Coord3D destination_origin = {0, 0, 0};
    amd::Coord3D region = {0, 0, 0};
    bool destination_image = false;
  };
  std::vector<HostSourceSnapshots> host_sources(g_devices.size());
  std::vector<EntryCopy> per_entry_copies;
  std::vector<HIP_MEMCPY3D> host_copies;
  for (size_t i = 0; i < numOps; ++i) {
#if defined(WITH_PAL_DEVICE) && !defined(WITH_HSA_DEVICE) && defined(_WIN64)
    auto& prior_ops = copy_ops_by_device[hip_stream->DeviceId()];
    if (i && per_entry_copies.empty() && prior_ops.size() == i &&
        ReusePlane(opList[i], opList[i - 1], hip_stream->DeviceId(), prior_ops)) {
      continue;
    }
#endif
    const hipMemcpySrcAccessOrder access_order = opList[i].srcAccessOrder;
    if (access_order < hipMemcpySrcAccessOrderStream || access_order > hipMemcpySrcAccessOrderAny) {
      *failIdx = i;
      return hipErrorInvalidValue;
    }
    hipMemcpy3DParms parms = getMemcpy3DParms(opList[i]);
    hipError_t status = ihipMemcpy3D_validate(&parms);
    if (status != hipSuccess) {
      *failIdx = i;
      return status;
    }
    HIP_MEMCPY3D desc = getDrvMemcpy3DDesc(parms);
    if (desc.WidthInBytes == 0 || desc.Height == 0 || desc.Depth == 0) {
      *failIdx = i;
      return hipErrorInvalidValue;
    }

    hipMemoryType src_memory_type;
    hipMemoryType dst_memory_type;
    ihipCopyMemParamSet(&desc, src_memory_type, dst_memory_type);

    amd::Coord3D src_origin = {desc.srcXInBytes, desc.srcY, desc.srcZ};
    amd::Coord3D dst_origin = {desc.dstXInBytes, desc.dstY, desc.dstZ};
    amd::Coord3D copy_region = {desc.WidthInBytes, desc.Height, desc.Depth};
    amd::BufferRect src_rect;
    amd::BufferRect dst_rect;
    amd::Image* src_image = nullptr;
    amd::Image* dst_image = nullptr;
    status = ihipDrvMemcpy3D_validate(&desc, src_origin, dst_origin, copy_region, &src_rect,
                                      &dst_rect, &src_image, &dst_image);
    if (status != hipSuccess) {
      *failIdx = i;
      return status;
    }
    // Capture host bytes before return, independently of stream execution.
    // A completion marker retains this packed copy until device reads finish,
    // including deferred dispatch and pinned/registered original sources.
    if (access_order == hipMemcpySrcAccessOrderDuringApiCall &&
        desc.srcMemoryType == hipMemoryTypeHost && dst_memory_type != hipMemoryTypeHost &&
        (desc.dstMemoryType != hipMemoryTypeHost || src_memory_type != hipMemoryTypeHost)) {
      const bool layered_1d =
          dst_image != nullptr && dst_image->getType() == CL_MEM_OBJECT_IMAGE1D_ARRAY;
      amd::Memory* destination = dst_image;
      if (destination == nullptr) {
        size_t offset = 0;
        destination = getMemoryObject(hip::getCurrentDevice(), desc.dstDevice, offset);
      }
      if (destination == nullptr) {
        *failIdx = i;
        HIP_RETURN(hipErrorInvalidValue);
      }
      size_t src_offset = 0;
      const amd::Memory* src_memory =
          getMemoryObject(hip::getCurrentDevice(), desc.srcHost, src_offset);
      // Array extents count elements. Bound the CPU reads in bytes, including
      // the last row of the last slice and any interior registered pointer.
      const size_t row_pitch = layered_1d ? src_rect.slicePitch_ : src_rect.rowPitch_;
      size_t end = desc.srcXInBytes;
      const auto advance = [&](size_t count, size_t stride) {
        if (count != 0 && stride > (SIZE_MAX - end) / count) return false;
        end += count * stride;
        return true;
      };
      if ((desc.srcHeight && src_rect.rowPitch_ > SIZE_MAX / desc.srcHeight) ||
          !advance(desc.srcZ, src_rect.slicePitch_) || !advance(desc.srcY, src_rect.rowPitch_)) {
        *failIdx = i;
        return hipErrorInvalidValue;
      }
      const size_t start = end;
      if (!advance(desc.Depth - 1, src_rect.slicePitch_) || !advance(desc.Height - 1, row_pitch) ||
          !advance(1, desc.WidthInBytes) ||
          (src_memory &&
           (src_offset > src_memory->getSize() || end > src_memory->getSize() - src_offset))) {
        *failIdx = i;
        return hipErrorInvalidValue;
      }
      const char* source = HostSourceSnapshots::hostAddress(desc.srcHost, src_memory, src_offset);
      size_t snapshot_offset = 0;
      if (end > UINTPTR_MAX - reinterpret_cast<uintptr_t>(source) ||
          !host_sources[destination->getUserData().deviceId].add(
              source + start, desc.WidthInBytes, snapshot_offset, desc.Height, desc.Depth,
              row_pitch, src_rect.slicePitch_)) {
        *failIdx = i;
        HIP_RETURN(hipErrorInvalidValue);
      }
      const amd::Coord3D packed_origin = {snapshot_offset, 0, 0};
      const amd::Coord3D packed_region = {desc.WidthInBytes, layered_1d ? 1 : desc.Height,
                                          layered_1d ? desc.Height : desc.Depth};
      amd::BufferRect packed_source_rect;
      if (!packed_source_rect.create(packed_origin.c, packed_region.c, desc.WidthInBytes,
                                     desc.WidthInBytes * (layered_1d ? 1 : desc.Height))) {
        *failIdx = i;
        HIP_RETURN(hipErrorInvalidValue);
      }
      per_entry_copies.push_back({i,
                                  desc,
                                  {},
                                  packed_source_rect,
                                  dst_rect,
                                  destination,
                                  dst_origin,
                                  copy_region,
                                  dst_image != nullptr});
      continue;
    }
    if (src_memory_type == hipMemoryTypeArray || dst_memory_type == hipMemoryTypeArray) {
      per_entry_copies.push_back({i, desc, {}});
      continue;
    }

    amd::Memory* src_memory = nullptr;
    amd::Memory* dst_memory = nullptr;
    hip::MemcpyType type;
    if (src_memory_type == hipMemoryTypeHost) {
      type = (dst_memory_type == hipMemoryTypeHost) ? hipHostToHost : hipWriteBuffer;
    } else if (dst_memory_type == hipMemoryTypeHost) {
      type = hipReadBuffer;
    } else {
      size_t src_offset = 0;
      size_t dst_offset = 0;
      getMemoryObjectPairs(hip::getCurrentDevice(), desc.srcDevice, desc.dstDevice, src_memory,
                           dst_memory, src_offset, dst_offset);
      const bool src_on_host = getMemoryType(src_memory) == hipMemoryTypeHost &&
                               !IsManagedMemory(src_memory->getMemFlags());
      const bool dst_on_host = getMemoryType(dst_memory) == hipMemoryTypeHost &&
                               !IsManagedMemory(dst_memory->getMemFlags());
      type = (src_on_host && dst_on_host)
                 ? hipHostToHost
                 : ihipGetMemcpyType(src_memory, dst_memory, hipMemcpyDefault);
    }

    switch (type) {
      case hipCopyBuffer:
      case hipCopyBufferSDMA: {
        const int device_id = (getMemoryType(src_memory) == hipMemoryTypeDevice &&
                               getMemoryType(dst_memory) == hipMemoryTypeHost)
                                  ? src_memory->getUserData().deviceId
                                  : dst_memory->getUserData().deviceId;
        copy_ops_by_device[device_id].emplace_back(src_memory, dst_memory, src_rect, dst_rect,
                                                   copy_region);
        break;
      }
      case hipCopyBufferP2P: {
        const int device_id = hip_stream->DeviceId();
        copy_ops_by_device[device_id].emplace_back(src_memory, dst_memory, src_rect, dst_rect,
                                                   copy_region);
        break;
      }
      case hipHostToHost:
        host_copies.push_back(desc);
        break;
      case hipWriteBuffer:
      case hipReadBuffer:
        per_entry_copies.push_back({i, desc, {}});
        break;
    }
  }

#if defined(WITH_PAL_DEVICE) && !defined(WITH_HSA_DEVICE) && defined(_WIN64)
  // Compact only a complete local batch after validation. Snapshots and other
  // per-entry copies keep their original indices and exclude this path.
  // Submission never derives failIdx from a compacted vector position.
  auto& local_ops = copy_ops_by_device[hip_stream->DeviceId()];
  if (per_entry_copies.empty() && local_ops.size() == numOps) {
    CombineBatchPlanes(local_ops, opList, hip_stream->DeviceId());
  }
#endif

  std::vector<std::shared_ptr<amd::Buffer>> host_snapshots(g_devices.size());
  for (size_t device_id = 0; device_id < host_sources.size(); ++device_id) {
    host_snapshots[device_id] =
        host_sources[device_id].capture(*g_devices[device_id]->asContext(), *hip_stream);
    if (!host_sources[device_id].empty() && !host_snapshots[device_id]) {
      for (const auto& entry : per_entry_copies) {
        if (entry.destination != nullptr &&
            entry.destination->getUserData().deviceId == static_cast<int>(device_id)) {
          *failIdx = entry.index;
          break;
        }
      }
      HIP_RETURN(hipErrorOutOfMemory);
    }
  }

  if (!host_copies.empty()) {
    hip_stream->finish();
    for (const HIP_MEMCPY3D& desc : host_copies) {
      for (size_t z = 0; z < desc.Depth; ++z) {
        for (size_t y = 0; y < desc.Height; ++y) {
          const size_t src_offset =
              ((desc.srcZ + z) * desc.srcHeight + desc.srcY + y) * desc.srcPitch + desc.srcXInBytes;
          const size_t dst_offset =
              ((desc.dstZ + z) * desc.dstHeight + desc.dstY + y) * desc.dstPitch + desc.dstXInBytes;
          std::memcpy(static_cast<char*>(desc.dstHost) + dst_offset,
                      static_cast<const char*>(desc.srcHost) + src_offset, desc.WidthInBytes);
        }
      }
    }
  }

  for (auto& entry : per_entry_copies) {
    if (entry.destination == nullptr) {
      continue;
    }
    const int device_id = entry.destination->getUserData().deviceId;
    entry.source_snapshot = host_snapshots[device_id];
    if (!entry.destination_image) {
      // Use the ordinary destination queue and batched rectangle machinery.
      // This materializes both memory views on the executing device.
      amd::CopyMetadata metadata(true, amd::CopyMetadata::CopyEnginePreference::NONE);
      metadata.hostSnapshot_ = true;
      copy_ops_by_device[device_id].emplace_back(entry.source_snapshot.get(), entry.destination,
                                                 entry.source_rect, entry.destination_rect,
                                                 entry.region, metadata);
    }
  }

  amd::Command::EventWaitList marker_wait_list;
  amd::Command* stream_wait_cmd = hip_stream->getLastQueuedCommand(true);
  hipError_t status = EnqueueBatchCommands<amd::BatchCopyMemoryRectCommand>(
      copy_ops_by_device, ROCCLR_COMMAND_BATCH_COPY_BUFFER_RECT, *hip_stream, true, stream_wait_cmd,
      marker_wait_list, nullptr, &host_snapshots);
  if (stream_wait_cmd != nullptr) {
    stream_wait_cmd->release();
  }
  status = EnqueueBatchMarker(status, *hip_stream, marker_wait_list);
  if (status != hipSuccess) {
    return status;
  }

  for (auto& entry : per_entry_copies) {
    if (entry.destination != nullptr && !entry.destination_image) {
      continue;
    }
    if (!entry.source_snapshot) {
      status = ihipMemcpyParam3D(&entry.desc, stream, true);
    } else {
      const amd::Coord3D source_origin = {entry.source_rect.start_, 0, 0};
      hip::Stream* copy_stream = hip_stream;
      amd::Command::EventWaitList wait_list;
      amd::Command* previous = nullptr;
      amd::Device* owner = entry.destination->GetDeviceById();
      // Preserve the existing owner-queue routing for array uploads.
      if (owner != &hip_stream->device()) {
        copy_stream = hip::getNullStream(owner->context());
        previous = hip_stream->getLastQueuedCommand(true);
        if (previous != nullptr) {
          wait_list.push_back(previous);
        }
      }
      if (copy_stream == nullptr) {
        if (previous != nullptr) {
          previous->release();
        }
        status = hipErrorOutOfMemory;
        *failIdx = entry.index;
        break;
      }
      // Shader copies consume pinned image sources without a staging wait.
      amd::CopyMetadata metadata(true, amd::CopyMetadata::CopyEnginePreference::BLIT);
      metadata.hostSnapshot_ = true;
      amd::Command* command = new amd::CopyMemoryCommand(
          *copy_stream, CL_COMMAND_COPY_BUFFER_TO_IMAGE, wait_list, *entry.source_snapshot,
          *entry.destination, source_origin, entry.destination_origin, entry.region,
          entry.source_rect, entry.destination_rect, metadata);
      if (previous != nullptr) {
        previous->release();
      }
      if (command == nullptr) {
        status = hipErrorOutOfMemory;
      } else {
        amd::Marker* release_marker =
            SnapshotReleaseMarker::create(*copy_stream, entry.source_snapshot);
        if (release_marker == nullptr) {
          command->release();
          status = hipErrorOutOfMemory;
        } else {
          status = ihipMemcpyCmdEnqueue(command, true, hip_stream);
          release_marker->enqueue();
          release_marker->release();
        }
      }
    }
    if (status != hipSuccess) {
      *failIdx = entry.index;
      break;
    }
  }
  return status;
}

// ================================================================================================
hipError_t hipMemcpy3DBatchAsync(size_t numOps, struct hipMemcpy3DBatchOp* opList, size_t* failIdx,
                                 unsigned long long flags, hipStream_t stream) {
  HIP_INIT_API(hipMemcpy3DBatchAsync, numOps, opList, failIdx, flags, stream);
  size_t ignored_fail_idx = SIZE_MAX;
  if (failIdx == nullptr) {
    failIdx = &ignored_fail_idx;
  }
  if (flags != 0 || opList == nullptr || numOps == 0) {
    *failIdx = SIZE_MAX;
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }
  CHECK_STREAM_DETACHED_API(stream);

  HIP_RETURN(ihipMemcpy3DBatch(numOps, opList, failIdx, stream));
}

// ================================================================================================
hipError_t hipMemcpy3DWithAttributesAsync(struct hipMemcpy3DBatchOp* op, unsigned long long flags,
                                          hipStream_t stream) {
  HIP_INIT_API(hipMemcpy3DWithAttributesAsync, op, flags, stream);
  if (flags != 0 || op == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (!hip::isValid(stream)) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }
  CHECK_STREAM_DETACHED_API(stream);

  size_t ignored_fail_idx = SIZE_MAX;
  HIP_RETURN(ihipMemcpy3DBatch(1, op, &ignored_fail_idx, stream));
}

hipError_t ihipMemset_validate(amd::Memory* dstMemory, int64_t value, size_t valueSize,
                               size_t sizeBytes, size_t offset) {
  // Validate Mem Access in case of VMM Memory
  if (!dstMemory->ValidateMemAccess(*hip::getCurrentDevice()->devices()[0], true)) {
    return hipErrorUnknown;
  }

  // In case of vmm sub object, validate using parents vaddr mem object.
  if (dstMemory->parent() && (dstMemory->getMemFlags() & CL_MEM_VA_RANGE_AMD)) {
    dstMemory = dstMemory->parent();
  }

  // Return error if sizeBytes passed to memcpy is more than the actual size allocated
  if (offset > dstMemory->getSize() || sizeBytes > (dstMemory->getSize() - offset)) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

// Rows before the last occupy a full pitch. Only the written bytes of the
// final row have to fit, including when dst is an interior pointer.
static bool fitsMemset2D(void* dst, amd::Memory* memory, size_t offset, size_t pitch,
                         size_t widthBytes, size_t height) {
  if (height == 0 || offset > memory->getSize() || widthBytes > memory->getSize() - offset) {
    return false;
  }
  const size_t remaining = memory->getSize() - offset - widthBytes;
  if (height > 1 && (pitch < widthBytes || pitch > remaining / (height - 1))) return false;
  if (memory->isArena()) {
    const size_t span = widthBytes + (height - 1) * pitch;
    return getMemoryObject(hip::getCurrentDevice(), dst, offset, span) != nullptr;
  }
  return true;
}

hipError_t ihipGraphMemsetParams_validate(const hipMemsetParams* pNodeParams) {
  if (pNodeParams == nullptr) {
    return hipErrorInvalidValue;
  }

  if (pNodeParams->width == 0) {
    return hipErrorInvalidValue;
  }

  if (pNodeParams->elementSize != 1 && pNodeParams->elementSize != 2 &&
      pNodeParams->elementSize != 4) {
    return hipErrorInvalidValue;
  }

  if (pNodeParams->height == 0 || pNodeParams->width > SIZE_MAX / pNodeParams->elementSize) {
    return hipErrorInvalidValue;
  }

  size_t discardOffset = 0;
  amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), pNodeParams->dst, discardOffset);
  if (memObj != nullptr) {
    // Validate Mem Access in case of VMM Memory
    if (!memObj->ValidateMemAccess(*hip::getCurrentDevice()->devices()[0], true)) {
      return hipErrorUnknown;
    }

    if (!fitsMemset2D(pNodeParams->dst, memObj, discardOffset, pNodeParams->pitch,
                      pNodeParams->width * pNodeParams->elementSize, pNodeParams->height)) {
      return hipErrorInvalidValue;
    }
  }

  return hipSuccess;
}

hipError_t ihipMemsetCommand(amd::Command*& command, amd::Memory* dstMemory, int64_t value,
                             size_t valueSize, size_t sizeBytes, hip::Stream* stream,
                             size_t offset) {
  if ((dstMemory == nullptr) || (stream == nullptr)) {
    return hipErrorInvalidValue;
  }

  amd::Command::EventWaitList waitList;
  amd::Coord3D fillOffset(offset, 0, 0);
  amd::Coord3D fillSize(sizeBytes, 1, 1);
  // surface=[pitch, width, height]
  amd::Coord3D surface(sizeBytes, sizeBytes, 1);
  amd::FillMemoryCommand* fillMemCommand =
      new amd::FillMemoryCommand(*stream, CL_COMMAND_FILL_BUFFER, waitList, *dstMemory->asBuffer(),
                                 &value, valueSize, fillOffset, fillSize, surface);
  if (fillMemCommand == nullptr) {
    return hipErrorOutOfMemory;
  }

  if (!fillMemCommand->validatePeerMemory()) {
    delete fillMemCommand;
    return hipErrorInvalidValue;
  }
  command = fillMemCommand;
  return hipSuccess;
}

hipError_t ihipMemset(void* dst, int64_t value, size_t valueSize, size_t sizeBytes,
                      hipStream_t stream, bool isAsync = false) {
  hipError_t hip_error = hipSuccess;
  // Nothing to do, fill size is 0. Returns hipSuccess.
  if (sizeBytes == 0) {
    return hipSuccess;
  }

  if (dst == nullptr) {
    return hipErrorInvalidValue;
  }

  size_t offset = 0;
  amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), dst, offset);
  if (memObj == nullptr) {
    return hipErrorInvalidValue;
  }

  // In case of validation failure stop processing. Returns hip_error.
  hip_error = ihipMemset_validate(memObj, value, valueSize, sizeBytes, offset);
  if (hip_error != hipSuccess) {
    return hip_error;
  }
  // This is required to comply with the spec
  // spec says hipMemset will be asynchronous when destination memory is device memory
  // and pointer is non-offseted
  if (isAsync == false) {
    auto flags = memObj->getMemFlags();
    if ((memObj->getUserData().sync_mem_ops_) ||
        (offset == 0 &&
         !(flags & (CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_SVM_ATOMICS | CL_MEM_USE_HOST_PTR)))) {
      isAsync = true;
    }
  }
  hip::Stream* hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    return hipErrorOutOfMemory;
  }
  amd::Command* command = nullptr;
  hip_error = ihipMemsetCommand(command, memObj, value, valueSize, sizeBytes, hip_stream, offset);
  if (hip_error != hipSuccess) {
    return hip_error;
  }

  command->enqueue();
  if (!isAsync) {
    hip_stream->finish();
    if (command->status() == CL_INVALID_OPERATION) {
      command->release();
      return hipErrorIllegalState;
    }
  }
  command->release();
  return hip_error;
}

hipError_t hipMemset_common(void* dst, int value, size_t sizeBytes, hipStream_t stream = nullptr) {
  CHECK_STREAM_CAPTURING();
  return ihipMemset(dst, value, sizeof(int8_t), sizeBytes, stream);
}

hipError_t hipMemset_spt(void* dst, int value, size_t sizeBytes) {
  HIP_INIT_API(hipMemset, dst, value, sizeBytes);
  HIP_RETURN(hipMemset_common(dst, value, sizeBytes, getPerThreadDefaultStream()));
}

hipError_t hipMemset(void* dst, int value, size_t sizeBytes) {
  HIP_INIT_API(hipMemset, dst, value, sizeBytes);
  HIP_RETURN(hipMemset_common(dst, value, sizeBytes));
}

hipError_t hipMemsetAsync_common(void* dst, int value, size_t sizeBytes, hipStream_t stream) {
  CHECK_STREAM_DETACHED(stream);
  size_t valueSize = sizeof(int8_t);
  STREAM_CAPTURE(hipMemsetAsync, stream, dst, value, valueSize, sizeBytes);
  return ihipMemset(dst, value, sizeof(int8_t), sizeBytes, stream, true);
}

hipError_t hipMemsetAsync(void* dst, int value, size_t sizeBytes, hipStream_t stream) {
  HIP_INIT_API(hipMemsetAsync, dst, value, sizeBytes, stream);
  HIP_RETURN(hipMemsetAsync_common(dst, value, sizeBytes, stream));
}

hipError_t hipMemsetAsync_spt(void* dst, int value, size_t sizeBytes, hipStream_t stream) {
  HIP_INIT_API(hipMemsetAsync, dst, value, sizeBytes, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  HIP_RETURN(hipMemsetAsync_common(dst, value, sizeBytes, stream));
}

hipError_t hipMemsetD8(hipDeviceptr_t dst, unsigned char value, size_t count) {
  HIP_INIT_API(hipMemsetD8, dst, value, count);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN(ihipMemset(dst, value, sizeof(int8_t), count * sizeof(int8_t), nullptr));
}

hipError_t hipMemsetD8Async(hipDeviceptr_t dst, unsigned char value, size_t count,
                            hipStream_t stream) {
  HIP_INIT_API(hipMemsetD8Async, dst, value, count, stream);
  CHECK_STREAM_DETACHED_API(stream);
  int iValue = value;
  size_t valueSize = sizeof(int8_t);
  size_t sizeBytes = count * sizeof(int8_t);
  STREAM_CAPTURE(hipMemsetAsync, stream, dst, iValue, valueSize, sizeBytes);
  HIP_RETURN(ihipMemset(dst, value, valueSize, sizeBytes, stream, true));
}

hipError_t hipMemsetD16(hipDeviceptr_t dst, unsigned short value, size_t count) {
  HIP_INIT_API(hipMemsetD16, dst, value, count);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN(ihipMemset(dst, value, sizeof(int16_t), count * sizeof(int16_t), nullptr));
}

hipError_t hipMemsetD16Async(hipDeviceptr_t dst, unsigned short value, size_t count,
                             hipStream_t stream) {
  HIP_INIT_API(hipMemsetD16Async, dst, value, count, stream);
  CHECK_STREAM_DETACHED_API(stream);
  int iValue = value;
  size_t valueSize = sizeof(int16_t);
  size_t sizeBytes = count * sizeof(int16_t);
  STREAM_CAPTURE(hipMemsetAsync, stream, dst, iValue, valueSize, sizeBytes);
  HIP_RETURN(ihipMemset(dst, value, valueSize, sizeBytes, stream, true));
}

hipError_t hipMemsetD32(hipDeviceptr_t dst, int value, size_t count) {
  HIP_INIT_API(hipMemsetD32, dst, value, count);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN(ihipMemset(dst, value, sizeof(int32_t), count * sizeof(int32_t), nullptr));
}

hipError_t hipMemsetD32Async(hipDeviceptr_t dst, int value, size_t count, hipStream_t stream) {
  HIP_INIT_API(hipMemsetD32Async, dst, value, count, stream);
  CHECK_STREAM_DETACHED_API(stream);
  int iValue = value;
  size_t valueSize = sizeof(int32_t);
  size_t sizeBytes = count * sizeof(int32_t);
  STREAM_CAPTURE(hipMemsetAsync, stream, dst, iValue, valueSize, sizeBytes);
  HIP_RETURN(ihipMemset(dst, value, valueSize, sizeBytes, stream, true));
}

hipError_t ihipMemset3D_validate(hipPitchedPtr pitchedDevPtr, amd::Memory* memory, size_t offset,
                                 int value, hipExtent extent, size_t sizeBytes) {
  if (memory == nullptr) {
    return hipErrorInvalidValue;
  }
  if (extent.depth > 1) {
    // Multi-slice fills use pitch * ysize as the slice stride, so the packed
    // payload size does not bound the last byte touched.
    if (extent.height == 0 || pitchedDevPtr.ysize < extent.height ||
        pitchedDevPtr.pitch < extent.width) {
      return hipErrorInvalidValue;
    }
    size_t span = extent.width;
    const auto appendStride = [&](size_t count, size_t stride) {
      if (count != 0 && stride > (SIZE_MAX - span) / count) return false;
      span += count * stride;
      return true;
    };
    if (pitchedDevPtr.pitch > SIZE_MAX / pitchedDevPtr.ysize ||
        !appendStride(extent.height - 1, pitchedDevPtr.pitch) ||
        !appendStride(extent.depth - 1, pitchedDevPtr.pitch * pitchedDevPtr.ysize)) {
      return hipErrorInvalidValue;
    }
    // An arena represents the whole address space. Ask ROCr about this allocation.
    if (memory->isArena() &&
        getMemoryObject(hip::getCurrentDevice(), pitchedDevPtr.ptr, offset, span) == nullptr) {
      return hipErrorInvalidValue;
    }
    // The lookup offset is relative to the mapped subrange. A larger parent
    // reservation does not guarantee that adjacent addresses are mapped.
    if (offset > memory->getSize() || span > memory->getSize() - offset) {
      return hipErrorInvalidValue;
    }
    hipError_t status = ihipMemset_validate(memory, value, 1, span, offset);
    if (status != hipSuccess) {
      return status;
    }
  }
  // Return error if sizeBytes passed to memcpy is more than the actual size allocated
  if (sizeBytes > (memory->getSize() - offset)) {
    return hipErrorInvalidValue;
  }
  if (pitchedDevPtr.pitch == memory->getUserData().pitch_) {
    if (extent.height > memory->getUserData().height_) {
      return hipErrorInvalidValue;
    }
  }
  if (extent.depth == 1 && !fitsMemset2D(pitchedDevPtr.ptr, memory, offset, pitchedDevPtr.pitch,
                                         extent.width, extent.height)) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

// ================================================================================================
// A pitched fill may submit several kernels. With deferred submission the
// API thread can already have returned when a later dispatch fails.
class PitchedFillCommand final : public amd::FillMemoryCommand {
 public:
  PitchedFillCommand(hip::Stream& stream, amd::Memory& memory, int value, size_t elementSize,
                     const amd::Coord3D& origin, const amd::Coord3D& region,
                     const amd::Coord3D& surface, bool isAsync)
      : FillMemoryCommand(stream, CL_COMMAND_FILL_BUFFER, {}, memory, &value, elementSize, origin,
                          region, surface),
        isAsync_(isAsync) {}

  void submit(device::VirtualDevice& device) override {
    FillMemoryCommand::submit(device);
    // Packet capture checks the command status itself and discards partial packets.
    if (isAsync_ && !getPktCapturingState() && status() < CL_COMPLETE) {
      static_cast<hip::Stream*>(queue())->SetAsyncError(hipErrorIllegalState);
    }
  }

 private:
  const bool isAsync_;
};

hipError_t ihipMemset3DCommand(amd::Command*& command, hipPitchedPtr pitchedDevPtr,
                               amd::Memory* memory, size_t offset, int value, hipExtent extent,
                               hip::Stream* stream, size_t elementSize, bool isAsync) {
  const size_t sizeBytes = extent.width * extent.height * extent.depth;
  // Graph relaunches also rebuild commands here. Validate against the current allocation.
  hipError_t status =
      ihipMemset3D_validate(pitchedDevPtr, memory, offset, value, extent, sizeBytes);
  if (status != hipSuccess) {
    return status;
  }
  if (pitchedDevPtr.pitch == extent.width &&
      (extent.depth == 1 || pitchedDevPtr.ysize == extent.height)) {
    return ihipMemsetCommand(command, memory, value, elementSize, static_cast<size_t>(sizeBytes),
                             stream, offset);
  }
  // Preserve row padding and gaps between cropped slices with the pitched fill path.
  amd::Coord3D origin(offset);
  amd::Coord3D region(extent.width, extent.height, extent.depth);
  amd::Coord3D surface(pitchedDevPtr.pitch, pitchedDevPtr.xsize, pitchedDevPtr.ysize);
  amd::BufferRect rect;
  if (pitchedDevPtr.pitch == 0 ||
      !rect.create(static_cast<size_t*>(origin),
                   static_cast<size_t*>(
                       amd::Coord3D{pitchedDevPtr.xsize, pitchedDevPtr.ysize, extent.depth}),
                   pitchedDevPtr.pitch, 0)) {
    return hipErrorInvalidValue;
  }
  command = new PitchedFillCommand(*stream, *memory->asBuffer(), value, elementSize, origin, region,
                                   surface, isAsync);
  if (command == nullptr) {
    return hipErrorOutOfMemory;
  }
  return hipSuccess;
}


hipError_t ihipMemset3D(hipPitchedPtr pitchedDevPtr, int value, hipExtent extent,
                        hipStream_t stream, bool isAsync = false, size_t elementSize = 1) {
  if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
    return hipSuccess;
  }
  if (extent.width > SIZE_MAX / extent.height ||
      extent.width * extent.height > SIZE_MAX / extent.depth) {
    return hipErrorInvalidValue;
  }
  const size_t sizeBytes = extent.width * extent.height * extent.depth;
  size_t offset = 0;
  amd::Memory* memory = getMemoryObject(hip::getCurrentDevice(), pitchedDevPtr.ptr, offset, sizeBytes);
  if (memory == nullptr) {
    return hipErrorInvalidValue;
  }
  // This is required to comply with the spec
  // spec says hipMemset will be asynchronous when destination memory is device memory
  // and pointer is non-offseted
  if (isAsync == false) {
    auto flags = memory->getMemFlags();
    if (offset == 0 &&
        !(flags & (CL_MEM_USE_HOST_PTR | CL_MEM_SVM_ATOMICS | CL_MEM_SVM_FINE_GRAIN_BUFFER))) {
      isAsync = true;
    }
  }
  hip::Stream* hip_stream = hip::getStream(stream);
  amd::Command* command = nullptr;
  hipError_t status = ihipMemset3DCommand(command, pitchedDevPtr, memory, offset, value, extent,
                                          hip_stream, elementSize, isAsync);
  if (status != hipSuccess) {
    return status;
  }
  command->enqueue();
  if (!isAsync) {
    hip_stream->finish();
    if (command->status() < CL_COMPLETE) {
      status = hipErrorIllegalState;
    }
  }
  command->release();
  return status;
}

hipError_t ihipMemset2D_validate(void* dst, size_t pitch, size_t width, size_t height,
                                 size_t elementSize, size_t& widthBytes) {
  if (elementSize == 0 || width > SIZE_MAX / elementSize) {
    return hipErrorInvalidValue;
  }
  widthBytes = width * elementSize;
  if ((height != 0 && widthBytes > SIZE_MAX / height) || widthBytes > pitch ||
      (height > 1 &&
       (pitch % elementSize != 0 || reinterpret_cast<uintptr_t>(dst) % elementSize != 0))) {
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

hipError_t hipMemset2D_common(void* dst, size_t pitch, int value, size_t width, size_t height,
                              hipStream_t stream = nullptr, size_t elementSize = 1) {
  CHECK_STREAM_CAPTURING();
  if (width == 0 || height == 0) {
    return hipSuccess;
  }
  size_t widthBytes = 0;
  hipError_t status = ihipMemset2D_validate(dst, pitch, width, height, elementSize, widthBytes);
  if (status != hipSuccess) {
    return status;
  }
  return ihipMemset3D({dst, pitch, widthBytes, height}, value, {widthBytes, height, 1}, stream,
                      false, elementSize);
}

hipError_t hipMemset2D_spt(void* dst, size_t pitch, int value, size_t width, size_t height) {
  HIP_INIT_API(hipMemset2D, dst, pitch, value, width, height);
  hipStream_t stream = getPerThreadDefaultStream();
  HIP_RETURN(hipMemset2D_common(dst, height == 1 ? width : pitch, value, width, height, stream));
}

hipError_t hipMemset2D(void* dst, size_t pitch, int value, size_t width, size_t height) {
  HIP_INIT_API(hipMemset2D, dst, pitch, value, width, height);
  HIP_RETURN(hipMemset2D_common(dst, height == 1 ? width : pitch, value, width, height));
}

hipError_t hipMemset2DAsync_common(void* dst, size_t pitch, int value, size_t width, size_t height,
                                   hipStream_t stream, size_t elementSize = 1) {
  CHECK_STREAM_DETACHED(stream);
  STREAM_CAPTURE(hipMemset2DAsync, stream, dst, pitch, value, elementSize, width, height);
  if (width == 0 || height == 0) {
    return hipSuccess;
  }
  size_t widthBytes = 0;
  hipError_t status = ihipMemset2D_validate(dst, pitch, width, height, elementSize, widthBytes);
  if (status != hipSuccess) {
    return status;
  }
  return ihipMemset3D({dst, pitch, widthBytes, height}, value, {widthBytes, height, 1}, stream,
                      true, elementSize);
}

hipError_t hipMemset2DAsync(void* dst, size_t pitch, int value, size_t width, size_t height,
                            hipStream_t stream) {
  HIP_INIT_API(hipMemset2DAsync, dst, pitch, value, width, height, stream);
  HIP_RETURN(hipMemset2DAsync_common(dst, height == 1 ? width : pitch, value, width, height, stream));
}

hipError_t hipMemset2DAsync_spt(void* dst, size_t pitch, int value, size_t width, size_t height,
                                hipStream_t stream) {
  HIP_INIT_API(hipMemset2DAsync, dst, pitch, value, width, height, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  HIP_RETURN(hipMemset2DAsync_common(dst, height == 1 ? width : pitch, value, width, height, stream));
}

hipError_t hipMemsetD2D8(hipDeviceptr_t dst, size_t dstPitch, unsigned char value, size_t width,
                         size_t height) {
  HIP_INIT_API(hipMemsetD2D8, dst, dstPitch, value, width, height);
  HIP_RETURN(
      hipMemset2D_common(dst, dstPitch, value, width, height, nullptr, sizeof(unsigned char)));
}

hipError_t hipMemsetD2D8Async(hipDeviceptr_t dst, size_t dstPitch, unsigned char value,
                              size_t width, size_t height, hipStream_t stream) {
  HIP_INIT_API(hipMemsetD2D8Async, dst, dstPitch, value, width, height, stream);
  HIP_RETURN(
      hipMemset2DAsync_common(dst, dstPitch, value, width, height, stream, sizeof(unsigned char)));
}

hipError_t hipMemsetD2D16(hipDeviceptr_t dst, size_t dstPitch, unsigned short value, size_t width,
                          size_t height) {
  HIP_INIT_API(hipMemsetD2D16, dst, dstPitch, value, width, height);
  HIP_RETURN(
      hipMemset2D_common(dst, dstPitch, value, width, height, nullptr, sizeof(unsigned short)));
}

hipError_t hipMemsetD2D16Async(hipDeviceptr_t dst, size_t dstPitch, unsigned short value,
                               size_t width, size_t height, hipStream_t stream) {
  HIP_INIT_API(hipMemsetD2D16Async, dst, dstPitch, value, width, height, stream);
  HIP_RETURN(
      hipMemset2DAsync_common(dst, dstPitch, value, width, height, stream, sizeof(unsigned short)));
}

hipError_t hipMemsetD2D32(hipDeviceptr_t dst, size_t dstPitch, unsigned int value, size_t width,
                          size_t height) {
  HIP_INIT_API(hipMemsetD2D32, dst, dstPitch, value, width, height);
  HIP_RETURN(
      hipMemset2D_common(dst, dstPitch, value, width, height, nullptr, sizeof(unsigned int)));
}

hipError_t hipMemsetD2D32Async(hipDeviceptr_t dst, size_t dstPitch, unsigned int value,
                               size_t width, size_t height, hipStream_t stream) {
  HIP_INIT_API(hipMemsetD2D32Async, dst, dstPitch, value, width, height, stream);
  HIP_RETURN(
      hipMemset2DAsync_common(dst, dstPitch, value, width, height, stream, sizeof(unsigned int)));
}

// ================================================================================================
hipError_t hipMemset3D_common(hipPitchedPtr pitchedDevPtr, int value, hipExtent extent,
                              hipStream_t stream = nullptr) {
  CHECK_STREAM_CAPTURING();
  return ihipMemset3D(pitchedDevPtr, value, extent, stream);
}

// ================================================================================================
hipError_t hipMemset3D(hipPitchedPtr pitchedDevPtr, int value, hipExtent extent) {
  HIP_INIT_API(hipMemset3D, pitchedDevPtr, value, extent);
  HIP_RETURN(hipMemset3D_common(pitchedDevPtr, value, extent));
}

// ================================================================================================
hipError_t hipMemset3D_spt(hipPitchedPtr pitchedDevPtr, int value, hipExtent extent) {
  HIP_INIT_API(hipMemset3D, pitchedDevPtr, value, extent);
  hipStream_t stream = getPerThreadDefaultStream();
  HIP_RETURN(hipMemset3D_common(pitchedDevPtr, value, extent, stream));
}

// ================================================================================================
hipError_t hipMemset3DAsync_common(hipPitchedPtr pitchedDevPtr, int value, hipExtent extent,
                                   hipStream_t stream) {
  CHECK_STREAM_DETACHED(stream);
  STREAM_CAPTURE(hipMemset3DAsync, stream, pitchedDevPtr, value, extent);
  return ihipMemset3D(pitchedDevPtr, value, extent, stream, true);
}

// ================================================================================================
hipError_t hipMemset3DAsync(hipPitchedPtr pitchedDevPtr, int value, hipExtent extent,
                            hipStream_t stream) {
  HIP_INIT_API(hipMemset3DAsync, pitchedDevPtr, value, extent, stream);
  HIP_RETURN(hipMemset3DAsync_common(pitchedDevPtr, value, extent, stream));
}

// ================================================================================================
hipError_t hipMemset3DAsync_spt(hipPitchedPtr pitchedDevPtr, int value, hipExtent extent,
                                hipStream_t stream) {
  HIP_INIT_API(hipMemset3DAsync, pitchedDevPtr, value, extent, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  HIP_RETURN(hipMemset3DAsync_common(pitchedDevPtr, value, extent, stream));
}

hipError_t hipMemAllocPitch(hipDeviceptr_t* dptr, size_t* pitch, size_t widthInBytes, size_t height,
                            unsigned int elementSizeBytes) {
  HIP_INIT_API(hipMemAllocPitch, dptr, pitch, widthInBytes, height, elementSizeBytes);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  if (widthInBytes == 0 || height == 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (elementSizeBytes != 4 && elementSizeBytes != 8 && elementSizeBytes != 16) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN(hipMallocPitch(dptr, pitch, widthInBytes, height));
}

hipError_t hipMemAllocHost(void** ptr, size_t size) {
  HIP_INIT_API(hipMemAllocHost, ptr, size);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN_DURATION(hipHostMalloc(ptr, size, 0), ReturnPtrValue(ptr));
}

hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* dev_ptr) {
  HIP_INIT_API(hipIpcGetMemHandle, handle, dev_ptr);

  amd::Device* device = nullptr;
  amd::MemObjMap::IpcMemHandle* ihandle = nullptr;

  if ((handle == nullptr) || (dev_ptr == nullptr)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  device = hip::getCurrentDevice()->devices()[0];
  ihandle = reinterpret_cast<amd::MemObjMap::IpcMemHandle*>(handle);
  ihandle->owners_device_id = hip::getCurrentDevice()->deviceId();

  if (!device->IpcCreate(dev_ptr, &(ihandle->psize), ihandle->ipc_handle, &(ihandle->poffset))) {
    LogPrintfError("IPC memory creation failed for memory: 0x%x", dev_ptr);
    HIP_RETURN(hipErrorInvalidValue);
  }
  ihandle->owners_process_id = amd::Os::getProcessId();

  HIP_RETURN(hipSuccess);
}

hipError_t hipIpcOpenMemHandle(void** dev_ptr, hipIpcMemHandle_t handle, unsigned int flags) {
  HIP_INIT_API(hipIpcOpenMemHandle, dev_ptr, &handle, flags);
  amd::Memory* amd_mem_obj = nullptr;
  amd::Device* device = nullptr;
  amd::MemObjMap::IpcMemHandle* ihandle = nullptr;
  size_t offset = 0;

  if (dev_ptr == nullptr || flags != hipIpcMemLazyEnablePeerAccess) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  /* Call the IPC Attach from Device class */
  device = hip::getCurrentDevice()->devices()[0];
  ihandle = reinterpret_cast<amd::MemObjMap::IpcMemHandle*>(&handle);

  if (ihandle->psize == 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  if (ihandle->owners_process_id == amd::Os::getProcessId()) {
    HIP_RETURN(hipErrorInvalidContext);
  }

  if (static_cast<size_t>(ihandle->owners_device_id) >= g_devices.size()) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  amd::Device* peer_device = g_devices[ihandle->owners_device_id]->asContext()->devices()[0];
  device->enableP2P(peer_device);

  amd_mem_obj = amd::MemObjMap::FindIpcHandleMemObj(*ihandle);
  if (amd_mem_obj == nullptr) {
    if (!device->IpcAttach(ihandle->ipc_handle, ihandle->psize, ihandle->poffset, flags, dev_ptr)) {
      LogPrintfError(
          "Cannot attach ipc_handle: with ipc_size: %u"
          "ipc_offset: %u flags: %u",
          ihandle->psize, ihandle->poffset, flags);
      HIP_RETURN(hipErrorInvalidDevicePointer);
    }
    amd_mem_obj = getMemoryObject(hip::getCurrentDevice(), *dev_ptr, offset);
    amd::MemObjMap::AddIpcHandleMemObj(*ihandle, amd_mem_obj);
  } else {
    // Handle was already opened by the same process
    *dev_ptr = amd_mem_obj->getSvmPtr();
    amd_mem_obj->retain();
  }

  amd_mem_obj->getUserData().deviceId = hip::getCurrentDevice()->deviceId();

  HIP_RETURN(hipSuccess, ReturnPtrValue(dev_ptr));
}

hipError_t hipIpcCloseMemHandle(void* dev_ptr) {
  HIP_INIT_API(hipIpcCloseMemHandle, dev_ptr);

  amd::Device* device = nullptr;
  amd::Memory* amd_mem_obj = nullptr;

  hip::getNullStream()->finish();

  if (dev_ptr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  /* Call IPC Detach from Device class */
  device = hip::getCurrentDevice()->devices()[0];
  if (device == nullptr) {
    HIP_RETURN(hipErrorNoDevice);
  }

  amd_mem_obj = amd::MemObjMap::FindMemObj(dev_ptr);
  if (amd_mem_obj == nullptr) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
             "Memory object for the ptr: 0x%x cannot be null \n", dev_ptr);
    HIP_RETURN(hipErrorInvalidValue);
  }

  if (!amd_mem_obj->ipcShared()) {
    ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
             "Memory object for the ptr: 0x%x is not ipcShared \n", dev_ptr);
    HIP_RETURN(hipErrorInvalidValue);
  }

  auto device_id = amd_mem_obj->getUserData().deviceId;
  g_devices[device_id]->SyncAllStreams();

  amd_mem_obj->release();

  HIP_RETURN(hipSuccess);
}


hipError_t hipHostGetDevicePointer(void** devicePointer, void* hostPointer, unsigned flags) {
  HIP_INIT_API(hipHostGetDevicePointer, devicePointer, hostPointer, flags);

  if (devicePointer == nullptr || flags != 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  size_t offset = 0;

  amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), hostPointer, offset);
  if (!memObj) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  *devicePointer = reinterpret_cast<void*>(
      memObj->getDeviceMemory(*hip::getCurrentDevice()->devices()[0])->virtualAddress() + offset);

  HIP_RETURN(hipSuccess, ReturnPtrValue(devicePointer));
}

// ================================================================================================
hipError_t hipPointerGetAttributes(hipPointerAttribute_t* attributes, const void* ptr) {
  HIP_INIT_API(hipPointerGetAttributes, attributes, ptr);

  if (attributes == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  size_t offset = 0;
  amd::Memory* memObj =
      (ptr != nullptr) ? getMemoryObject(hip::getCurrentDevice(), ptr, offset) : nullptr;
  device::Memory* devMem = nullptr;
  memset(attributes, 0, sizeof(hipPointerAttribute_t));

  if (memObj != nullptr) {
    attributes->type = getMemoryType(memObj);
    if (attributes->type == hipMemoryTypeHost) {
      if (memObj->getHostMem() != nullptr) {
        attributes->hostPointer = static_cast<char*>(memObj->getHostMem()) + offset;
      } else {
        attributes->hostPointer = static_cast<char*>(memObj->getSvmPtr()) + offset;
      }
    }
    // the pointer that attribute is retrieved for might not be on the current device
    for (const auto& device : g_devices) {
      if (device->deviceId() == memObj->getUserData().deviceId) {
        devMem = memObj->getDeviceMemory(*device->devices()[0]);
        break;
      }
    }
    // getDeviceMemory can fail, hence validate the sanity of the mem obtained
    if (nullptr == devMem) {
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
               "getDeviceMemory for ptr failed : %p", ptr);
      HIP_RETURN(hipErrorMemoryAllocation);
    }

    attributes->devicePointer = reinterpret_cast<char*>(devMem->virtualAddress() + offset);
    attributes->isManaged = IsManagedMemory(memObj->getMemFlags());
    attributes->allocationFlags = memObj->getUserData().flags;
    attributes->device = memObj->getUserData().deviceId;
    if (attributes->isManaged) {
      attributes->type = hipMemoryTypeManaged;
    }
  } else {
    attributes->type = hipMemoryTypeUnregistered;
    attributes->devicePointer = nullptr;
    attributes->hostPointer = nullptr;
    attributes->isManaged = false;
    attributes->allocationFlags = 0;
    attributes->device = hipInvalidDeviceId;
    if (ptr != nullptr) {
      LogPrintfError("Cannot get amd_mem_obj for ptr: %p", ptr);
    }
  }
  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t ihipPointerSetAttribute(const void* value, hipPointer_attribute attribute,
                                   hipDeviceptr_t ptr) {
  if (attribute != HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS) {
    return hipErrorInvalidValue;
  }
  const unsigned int syncMemops = *reinterpret_cast<const unsigned int*>(value);
  if (syncMemops != 0 && syncMemops != 1) {
    return hipErrorInvalidValue;
  }

  size_t offset = 0;
  amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), ptr, offset);
  if (memObj == nullptr) {
    return hipErrorInvalidDevicePointer;
  }

  memObj->getUserData().sync_mem_ops_ = static_cast<const bool>(syncMemops);

  return hipSuccess;
}

// ================================================================================================
hipError_t ihipPointerGetAttributes(void* data, hipPointer_attribute attribute,
                                    hipDeviceptr_t ptr) {
  size_t offset = 0;
  amd::Memory* memObj = getMemoryObject(hip::getCurrentDevice(), ptr, offset);
  amd::Memory* vaddr_mem_obj = amd::MemObjMap::FindVirtualMemObj(ptr);

  hipError_t status = hipSuccess;

  switch (attribute) {
    case HIP_POINTER_ATTRIBUTE_CONTEXT: {
      if (memObj) {
        int devId = memObj->getUserData().deviceId;
        if (devId >= 0) {
          *reinterpret_cast<hipCtx_t*>(data) = reinterpret_cast<hipCtx_t>(g_devices[devId]);
        } else {
          return hipErrorInvalidValue;
        }
      } else {
        return hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_MEMORY_TYPE: {
      if (memObj) {
        *reinterpret_cast<uint32_t*>(data) =
            IsManagedMemory(memObj->getMemFlags()) ? hipMemoryTypeManaged : getMemoryType(memObj);
        break;
      }
      hipArray* arr = static_cast<hipArray*>(ptr);
      cl_mem arrayData = nullptr;
      bool isHipArray = false;
      {
        amd::ScopedLock lock(hipArraySetLock);
        if (hip::hipArraySet.find(arr) != hip::hipArraySet.end()) {
          isHipArray = true;
          arrayData = reinterpret_cast<cl_mem>(arr->data);
        }
      }
      if (isHipArray) {
        // checks for array type
        if (!is_valid(arrayData)) {
          *reinterpret_cast<uint32_t*>(data) = 0;
          return hipErrorInvalidValue;
        }
        amd::Image* dstImage = as_amd(arrayData)->asImage();
        if (dstImage) {
          *reinterpret_cast<uint32_t*>(data) = hipMemoryTypeArray;
        } else {
          *reinterpret_cast<uint32_t*>(data) = 0;
          return hipErrorInvalidValue;
        }
      } else {
        // Unregistered host memory (allocated on stack, heap etc.)
        *reinterpret_cast<uint32_t*>(data) = hipMemoryTypeUnregistered;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_DEVICE_POINTER: {
      if (memObj) {
        amd::Device* currentDevice = hip::getCurrentDevice()->devices()[0];
        device::Memory* devMem = memObj->getDeviceMemory(*currentDevice);

        // getDeviceMemory can fail, hence validate the sanity of the mem obtained
        if (nullptr == devMem) {
          ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
               "getDeviceMemory for ptr failed : %p", ptr);
          return hipErrorMemoryAllocation;
        }

        // Check if this is a cross-device access without peer access enabled
        const std::vector<amd::Device*>& memDevices = memObj->getContext().devices();
        if (memDevices.size() == 1 && memDevices[0] != currentDevice) {
          device::Memory* origDevMem = memObj->getDeviceMemory(*memDevices[0]);
          if (origDevMem != nullptr && !origDevMem->getAllowedPeerAccess()) {
            return hipErrorInvalidValue;
          }
        }

        *reinterpret_cast<hipDeviceptr_t*>(data) =
            reinterpret_cast<hipDeviceptr_t*>(devMem->virtualAddress() + offset);
      } else {
        *reinterpret_cast<hipDeviceptr_t*>(data) = nullptr;
        return hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_HOST_POINTER: {
      if (memObj) {
        if (getMemoryType(memObj) == hipMemoryTypeHost) {
          if (memObj->getHostMem() != nullptr) {
            // Registered memory
            *reinterpret_cast<char**>(data) = static_cast<char*>(memObj->getHostMem()) + offset;
          } else {
            // Prepinned memory
            *reinterpret_cast<char**>(data) = static_cast<char*>(memObj->getSvmPtr()) + offset;
          }
        } else {
          *reinterpret_cast<char**>(data) = nullptr;
          status = hipErrorInvalidValue;
        }
      } else {  // Host Memory
        *reinterpret_cast<char**>(data) = nullptr;
        status = hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_P2P_TOKENS: {
      // Currently not supported, deprecated in cuda as well
      status = hipErrorNotSupported;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS: {
      if (memObj) {
        *reinterpret_cast<bool*>(data) = memObj->getUserData().sync_mem_ops_;
      } else {
        *reinterpret_cast<bool*>(data) = false;
        return hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_BUFFER_ID: {
      if (memObj) {
        *reinterpret_cast<uint32_t*>(data) = memObj->getUniqueId();
      } else {  // ptr passed must be allocated using HIP memory allocation API
        *reinterpret_cast<uint32_t*>(data) = 0;
        return hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_IS_MANAGED: {
      if (memObj) {
        *reinterpret_cast<bool*>(data) = IsManagedMemory(memObj->getMemFlags());
      } else {
        *reinterpret_cast<bool*>(data) = false;
        return hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL: {
      if (memObj) {
        *reinterpret_cast<int*>(data) = memObj->getUserData().deviceId;
      } else {
        // for host memory, -2 is returned by default similar to cuda
        *reinterpret_cast<int*>(data) = -2;
        status = hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE: {
      if (memObj) {
        if (getMemoryType(memObj) == hipMemoryTypeHost) {
          // host pointer, pinned or registered memory
          *reinterpret_cast<int*>(data) = 0;
        } else if (IsManagedMemory(memObj->getMemFlags())) {
          // managed allocation
          *reinterpret_cast<int*>(data) = 0;
        } else if (vaddr_mem_obj) {
          // virtual memory allocation, mapped to a physical memory
          if (vaddr_mem_obj->getMemFlags() & CL_MEM_VA_RANGE_AMD) {
            *reinterpret_cast<int*>(data) = 0;
          }
        } else {
          // device pointer, allocated using cudaMalloc
          *reinterpret_cast<int*>(data) = 1;
        }
      } else {
        // must be a normal host pointer or virtual memory not backed to a physical memory
        *reinterpret_cast<int*>(data) = 0;
        status = hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR: {
      if (memObj) {
        if (memObj->getHostMem() != nullptr) {
          *reinterpret_cast<hipDeviceptr_t*>(data) = static_cast<char*>(memObj->getHostMem());
        } else {
          device::Memory* devMem = memObj->getDeviceMemory(*hip::getCurrentDevice()->devices()[0]);

          // getDeviceMemory can fail, hence validate the sanity of the mem obtained
          if (nullptr == devMem) {
            ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
               "getDeviceMemory for ptr failed : %p", ptr);
            return hipErrorMemoryAllocation;
          }
          *reinterpret_cast<hipDeviceptr_t*>(data) =
              reinterpret_cast<char*>(devMem->virtualAddress());
        }
      } else {
        // Input is host memory pointer, invalid for device.
        *reinterpret_cast<hipDeviceptr_t*>(data) = nullptr;
        status = hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_RANGE_SIZE: {
      if (memObj) {
        *reinterpret_cast<uint32_t*>(data) = memObj->getSize();
      } else {
        *reinterpret_cast<uint32_t*>(data) = 0;
        status = hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_MAPPED: {
      if (memObj) {
        *reinterpret_cast<bool*>(data) = true;
      } else {
        *reinterpret_cast<bool*>(data) = false;
        status = hipErrorInvalidValue;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES: {
      // hipMemAllocationHandleType is not yet supported
      LogPrintfWarning("attribute %d is not supported.", attribute);
      status = hipErrorNotSupported;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE: {
      // GPUDirect RDMA API is not yet supported
      LogPrintfWarning("attribute %d is not supported.", attribute);
      status = hipErrorNotSupported;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS: {
      if (memObj) {
        *reinterpret_cast<uint32_t*>(data) = memObj->getUserData().flags;
      } else {
        *reinterpret_cast<uint32_t*>(data) = 0;
      }
      break;
    }
    case HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE: {
      // allocations from mempool are not yet supported
      LogPrintfWarning("attribute %d is not supported.", attribute);
      status = hipErrorNotSupported;
      break;
    }
    default: {
      LogPrintfError("Invalid attribute: %d ", attribute);
      status = hipErrorInvalidValue;
      break;
    }
  }
  return status;
}

// ================================================================================================
hipError_t hipPointerSetAttribute(const void* value, hipPointer_attribute attribute,
                                  hipDeviceptr_t ptr) {
  HIP_INIT_API(hipPointerSetAttribute, value, attribute, ptr);

  if (ptr == nullptr || value == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(ihipPointerSetAttribute(value, attribute, ptr));
}

// ================================================================================================

hipError_t hipPointerGetAttribute(void* data, hipPointer_attribute attribute, hipDeviceptr_t ptr) {
  HIP_INIT_API(hipPointerGetAttribute, data, attribute, ptr);

  if (ptr == nullptr || data == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(ihipPointerGetAttributes(data, attribute, ptr));
}

// ================================================================================================
hipError_t hipDrvPointerGetAttributes(unsigned int numAttributes, hipPointer_attribute* attributes,
                                      void** data, hipDeviceptr_t ptr) {
  HIP_INIT_API(hipDrvPointerGetAttributes, numAttributes, attributes, data, ptr);

  if (numAttributes == 0 || attributes == nullptr || data == nullptr || ptr == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  // Ignore the status, hipDrvPointerGetAttributes always returns success
  // If the ptr is invalid, the queried attributes will be assigned default values
  for (size_t i = 0; i < numAttributes; ++i) {
    (void)ihipPointerGetAttributes(data[i], attributes[i], ptr);
  }
  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipArrayDestroy(hipArray_t array) {
  HIP_INIT_API(hipArrayDestroy, array);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipArrayDestroy(array));
}

hipError_t ihipArray3DGetDescriptor(HIP_ARRAY3D_DESCRIPTOR* desc, hipArray_t array) {
  {
    amd::ScopedLock lock(hipArraySetLock);
    if (hip::hipArraySet.find(array) == hip::hipArraySet.end()) {
      return hipErrorInvalidHandle;
    }
  }

  desc->Width = array->width;
  desc->Height = array->height;
  desc->Depth = array->depth;
  desc->Format = array->Format;
  desc->NumChannels = array->NumChannels;
  desc->Flags = array->flags;

  return hipSuccess;
}

hipError_t hipArrayGetInfo(hipChannelFormatDesc* desc, hipExtent* extent, unsigned int* flags,
                           hipArray_t array) {
  HIP_INIT_API(hipArrayGetInfo, desc, extent, flags, array);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  if (array == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  // If all output parameters are nullptr, then no need to proceed further
  if ((desc == nullptr) && (extent == nullptr) && (flags == nullptr)) {
    HIP_RETURN(hipSuccess);
  }

  HIP_ARRAY3D_DESCRIPTOR array3DDescriptor;
  hipError_t status = ihipArray3DGetDescriptor(&array3DDescriptor, array);

  // Fill each output parameter
  if (status == hipSuccess) {
    if (desc != nullptr) {
      *desc = hip::getChannelFormatDesc(array3DDescriptor.NumChannels, array3DDescriptor.Format);
    }

    if (extent != nullptr) {
      extent->width = array3DDescriptor.Width;
      extent->height = array3DDescriptor.Height;
      extent->depth = array3DDescriptor.Depth;
    }

    if (flags != nullptr) {
      *flags = array3DDescriptor.Flags;
    }
  }

  HIP_RETURN(status);
}

hipError_t hipArrayGetDescriptor(HIP_ARRAY_DESCRIPTOR* pArrayDescriptor, hipArray_t array) {
  HIP_INIT_API(hipArrayGetDescriptor, pArrayDescriptor, array);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  if (array == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  if (pArrayDescriptor == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_ARRAY3D_DESCRIPTOR array3DDescriptor;
  hipError_t status = ihipArray3DGetDescriptor(&array3DDescriptor, array);

  // Fill each output parameter
  if (status == hipSuccess) {
    pArrayDescriptor->Width = array3DDescriptor.Width;
    pArrayDescriptor->Height = array3DDescriptor.Height;
    pArrayDescriptor->Format = array3DDescriptor.Format;
    pArrayDescriptor->NumChannels = array3DDescriptor.NumChannels;
  }

  HIP_RETURN(status);
}

hipError_t hipArray3DGetDescriptor(HIP_ARRAY3D_DESCRIPTOR* pArrayDescriptor, hipArray_t array) {
  HIP_INIT_API(hipArray3DGetDescriptor, pArrayDescriptor, array);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  if (array == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  if (pArrayDescriptor == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(ihipArray3DGetDescriptor(pArrayDescriptor, array));
}

hipError_t hipArrayGetPlane(hipArray_t* pPlaneArray, hipArray_t hArray, unsigned int planeIdx) {
  HIP_INIT_API(hipArrayGetPlane, pPlaneArray, hArray, planeIdx);
  CHECK_STREAM_CAPTURE_SUPPORTED();

  if (pPlaneArray == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  {
    amd::ScopedLock lock(hipArraySetLock);
    if (hip::hipArraySet.find(hArray) == hip::hipArraySet.end()) {
      HIP_RETURN(hipErrorInvalidHandle);
    }
  }

  *pPlaneArray = nullptr;

  ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_MEM,
          "HIP does not implement multiplanar arrays, so no array has planes to return");
  HIP_RETURN(hipErrorNotSupported);
}

hipError_t hipMemcpyParam2DAsync(const hip_Memcpy2D* pCopy, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyParam2DAsync, pCopy);
  STREAM_CAPTURE(hipMemcpyParam2DAsync, stream, pCopy);
  HIP_RETURN(ihipMemcpyParam2D(pCopy, stream, true));
}

// ================================================================================================
hipError_t ihipMemcpy2DArrayToArray(hipArray_t dst, size_t wOffsetDst, size_t hOffsetDst,
                                    hipArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc,
                                    size_t width, size_t height, hipStream_t stream,
                                    bool isAsync = false) {
  hip_Memcpy2D desc = {};

  desc.srcXInBytes = wOffsetSrc;
  desc.srcY = hOffsetSrc;
  desc.srcMemoryType = hipMemoryTypeArray;
  desc.srcHost = nullptr;
  desc.srcDevice = nullptr;
  desc.srcArray = const_cast<hipArray_t>(src);
  desc.srcPitch = 0;  // Ignored.

  desc.dstXInBytes = wOffsetDst;
  desc.dstY = hOffsetDst;
  desc.dstMemoryType = hipMemoryTypeArray;
  desc.dstHost = nullptr;
  desc.dstDevice = nullptr;
  desc.dstArray = dst;
  desc.dstPitch = 0;  // Ignored.

  desc.WidthInBytes = width;
  desc.Height = height;

  return ihipMemcpyParam2D(&desc, stream, isAsync);
}

// ================================================================================================
hipError_t hipMemcpy2DArrayToArray(hipArray_t dst, size_t wOffsetDst, size_t hOffsetDst,
                                   hipArray_const_t src, size_t wOffsetSrc, size_t hOffsetSrc,
                                   size_t width, size_t height, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpy2DArrayToArray, dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc,
               width, height, kind);
  CHECK_STREAM_CAPTURING();
  hipError_t validateParam = hipSuccess, validateSrc = hipSuccess, validateDst = hipSuccess;
  if ((validateParam = hipMemcpy2DValidateParams(kind)) != hipSuccess) {
    HIP_RETURN(validateParam);
  }
  if ((validateSrc = hipMemcpy2DValidateArray(src, wOffsetSrc, hOffsetSrc, width, height)) !=
      hipSuccess) {
    HIP_RETURN(validateSrc);
  }
  if ((validateDst = hipMemcpy2DValidateArray(dst, wOffsetDst, hOffsetDst, width, height)) !=
      hipSuccess) {
    HIP_RETURN(validateDst);
  }
  HIP_RETURN_DURATION(ihipMemcpy2DArrayToArray(dst, wOffsetDst, hOffsetDst, src, wOffsetSrc,
                                               hOffsetSrc, width, height, nullptr));
}

// ================================================================================================

hipError_t hipMemcpy2DFromArray_common(void* dst, size_t dpitch, hipArray_const_t src,
                                       size_t wOffsetSrc, size_t hOffset, size_t width,
                                       size_t height, hipMemcpyKind kind,
                                       hipStream_t stream = nullptr, bool isAsync = false) {
  hipError_t validateParam = hipSuccess, validateSrc = hipSuccess, validateDst = hipSuccess;
  if ((validateParam = hipMemcpy2DValidateParams(kind, stream)) != hipSuccess) {
    return validateParam;
  }
  if ((validateSrc = hipMemcpy2DValidateArray(src, wOffsetSrc, hOffset, width, height)) !=
      hipSuccess) {
    return validateSrc;
  }
  if ((validateDst = hipMemcpy2DValidateBuffer(dst, dpitch, width)) != hipSuccess) {
    return validateDst;
  }
  return ihipMemcpy2DFromArray(dst, dpitch, src, wOffsetSrc, hOffset, width, height, kind, stream,
                               isAsync);
}

// ================================================================================================
hipError_t hipMemcpy2DFromArray(void* dst, size_t dpitch, hipArray_const_t src, size_t wOffsetSrc,
                                size_t hOffset, size_t width, size_t height, hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpy2DFromArray, dst, dpitch, src, wOffsetSrc, hOffset, width, height, kind);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(
      hipMemcpy2DFromArray_common(dst, dpitch, src, wOffsetSrc, hOffset, width, height, kind));
}

// ================================================================================================
hipError_t hipMemcpy2DFromArray_spt(void* dst, size_t dpitch, hipArray_const_t src,
                                    size_t wOffsetSrc, size_t hOffset, size_t width, size_t height,
                                    hipMemcpyKind kind) {
  HIP_INIT_API(hipMemcpy2DFromArray, dst, dpitch, src, wOffsetSrc, hOffset, width, height, kind);
  hipStream_t stream = getPerThreadDefaultStream();
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(hipMemcpy2DFromArray_common(dst, dpitch, src, wOffsetSrc, hOffset, width,
                                                  height, kind, stream));
}

// ================================================================================================
hipError_t hipMemcpy2DFromArrayAsync(void* dst, size_t dpitch, hipArray_const_t src,
                                     size_t wOffsetSrc, size_t hOffsetSrc, size_t width,
                                     size_t height, hipMemcpyKind kind, hipStream_t stream) {
  HIP_INIT_API(hipMemcpy2DFromArrayAsync, dst, dpitch, src, wOffsetSrc, hOffsetSrc, width, height,
               kind, stream);
  STREAM_CAPTURE(hipMemcpy2DFromArrayAsync, stream, dst, dpitch, src, wOffsetSrc, hOffsetSrc, width,
                 height, kind);
  HIP_RETURN_DURATION(hipMemcpy2DFromArray_common(dst, dpitch, src, wOffsetSrc, hOffsetSrc, width,
                                                  height, kind, stream, true));
}

// ================================================================================================
hipError_t hipMemcpy2DFromArrayAsync_spt(void* dst, size_t dpitch, hipArray_const_t src,
                                         size_t wOffsetSrc, size_t hOffsetSrc, size_t width,
                                         size_t height, hipMemcpyKind kind, hipStream_t stream) {
  HIP_INIT_API(hipMemcpy2DFromArrayAsync, dst, dpitch, src, wOffsetSrc, hOffsetSrc, width, height,
               kind, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  STREAM_CAPTURE(hipMemcpy2DFromArrayAsync, stream, dst, dpitch, src, wOffsetSrc, hOffsetSrc, width,
                 height, kind);
  HIP_RETURN_DURATION(hipMemcpy2DFromArray_common(dst, dpitch, src, wOffsetSrc, hOffsetSrc, width,
                                                  height, kind, stream, true));
}

// ================================================================================================
hipError_t hipMemcpy2DToArrayAsync(hipArray_t dst, size_t wOffset, size_t hOffset, const void* src,
                                   size_t spitch, size_t width, size_t height, hipMemcpyKind kind,
                                   hipStream_t stream) {
  HIP_INIT_API(hipMemcpy2DToArrayAsync, dst, wOffset, hOffset, src, spitch, width, height, kind,
               stream);
  STREAM_CAPTURE(hipMemcpy2DToArrayAsync, stream, dst, wOffset, hOffset, src, spitch, width, height,
                 kind);
  HIP_RETURN_DURATION(hipMemcpy2DToArray_common(dst, wOffset, hOffset, src, spitch, width, height,
                                                kind, stream, true));
}

// ================================================================================================
hipError_t hipMemcpy2DToArrayAsync_spt(hipArray_t dst, size_t wOffset, size_t hOffset,
                                       const void* src, size_t spitch, size_t width, size_t height,
                                       hipMemcpyKind kind, hipStream_t stream) {
  HIP_INIT_API(hipMemcpy2DToArrayAsync, dst, wOffset, hOffset, src, spitch, width, height, kind,
               stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  STREAM_CAPTURE(hipMemcpy2DToArrayAsync, stream, dst, wOffset, hOffset, src, spitch, width, height,
                 kind);
  HIP_RETURN_DURATION(hipMemcpy2DToArray_common(dst, wOffset, hOffset, src, spitch, width, height,
                                                kind, stream, true));
}

// ================================================================================================
hipError_t hipMemcpyAtoA(hipArray_t dstArray, size_t dstOffset, hipArray_t srcArray,
                         size_t srcOffset, size_t ByteCount) {
  HIP_INIT_API(hipMemcpyAtoA, dstArray, dstOffset, srcArray, srcOffset, ByteCount);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(ihipMemcpy2DArrayToArray(dstArray, dstOffset, 0, srcArray, srcOffset, 0,
                                               ByteCount, 1, nullptr));
}

// ================================================================================================
hipError_t hipMemcpyAtoD(hipDeviceptr_t dstDevice, hipArray_t srcArray, size_t srcOffset,
                         size_t ByteCount) {
  HIP_INIT_API(hipMemcpyAtoD, dstDevice, srcArray, srcOffset, ByteCount);
  HIP_RETURN_DURATION(ihipMemcpy2DFromArray(dstDevice, 0, srcArray, srcOffset, 0, ByteCount, 1,
                                            hipMemcpyDeviceToDevice, nullptr));
}

// ================================================================================================
hipError_t hipMemcpyAtoHAsync(void* dstHost, hipArray_t srcArray, size_t srcOffset,
                              size_t ByteCount, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyAtoHAsync, dstHost, srcArray, srcOffset, ByteCount, stream);
  STREAM_CAPTURE(hipMemcpyAtoHAsync, stream, dstHost, srcArray, srcOffset, ByteCount);
  HIP_RETURN_DURATION(ihipMemcpy2DFromArray(dstHost, 0, srcArray, srcOffset, 0, ByteCount, 1,
                                            hipMemcpyDeviceToHost, stream, true));
}

// ================================================================================================
hipError_t hipMemcpyDtoA(hipArray_t dstArray, size_t dstOffset, hipDeviceptr_t srcDevice,
                         size_t ByteCount) {
  HIP_INIT_API(hipMemcpyDtoA, dstArray, dstOffset, srcDevice, ByteCount);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(ihipMemcpy2DToArray(dstArray, dstOffset, 0, srcDevice, 0, ByteCount, 1,
                                          hipMemcpyDeviceToDevice, nullptr));
}

// ================================================================================================
hipError_t hipMemcpyHtoAAsync(hipArray_t dstArray, size_t dstOffset, const void* srcHost,
                              size_t ByteCount, hipStream_t stream) {
  HIP_INIT_API(hipMemcpyHtoAAsync, dstArray, dstOffset, srcHost, ByteCount, stream);
  STREAM_CAPTURE(hipMemcpyHtoAAsync, stream, dstArray, dstOffset, srcHost, ByteCount);
  HIP_RETURN_DURATION(ihipMemcpy2DToArray(dstArray, dstOffset, 0, srcHost, 0, ByteCount, 1,
                                          hipMemcpyHostToDevice, stream, true));
}

hipError_t hipMemcpyHtoA(hipArray_t dstArray, size_t dstOffset, const void* srcHost,
                         size_t ByteCount) {
  HIP_INIT_API(hipMemcpyHtoA, dstArray, dstOffset, srcHost, ByteCount);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(ihipMemcpy2DToArray(dstArray, dstOffset, 0, srcHost, 0, ByteCount, 1,
                                          hipMemcpyHostToDevice, nullptr));
}

hipError_t hipMemcpyAtoH(void* dstHost, hipArray_t srcArray, size_t srcOffset, size_t ByteCount) {
  HIP_INIT_API(hipMemcpyAtoH, dstHost, srcArray, srcOffset, ByteCount);
  CHECK_STREAM_CAPTURING();
  HIP_RETURN_DURATION(ihipMemcpy2DFromArray(dstHost, 0, srcArray, srcOffset, 0, ByteCount, 1,
                                            hipMemcpyDeviceToHost, nullptr));
}

// ================================================================================================
hipError_t hipMallocHost(void** ptr, size_t size) {
  HIP_INIT_API(hipMallocHost, ptr, size);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN_DURATION(ihipMalloc(ptr, size, CL_MEM_SVM_FINE_GRAIN_BUFFER), ReturnPtrValue(ptr));
}

hipError_t hipFreeHost(void* ptr) {
  HIP_INIT_API(hipFreeHost, ptr);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  size_t offset = 0;
  amd::Memory* memory_object = getMemoryObject(hip::getCurrentDevice(), ptr, offset);
  if (memory_object != nullptr) {
    if (memory_object->getSvmPtr() == nullptr) {
      HIP_RETURN(hipErrorInvalidValue);
    }
  }
  HIP_RETURN(ihipFree(ptr));
}

hipError_t hipDrvMemcpy2DUnaligned(const hip_Memcpy2D* pCopy) {
  HIP_INIT_API(hipDrvMemcpy2DUnaligned, pCopy);

  HIP_MEMCPY3D desc = hip::getDrvMemcpy3DDesc(*pCopy);

  HIP_RETURN(ihipMemcpyParam3D(&desc, nullptr));
}

hipError_t ihipMipmapArrayCreate(hipMipmappedArray_t* mipmapped_array_pptr,
                                 HIP_ARRAY3D_DESCRIPTOR* mipmapped_array_desc_ptr,
                                 unsigned int num_mipmap_levels, size_t offset = 0,
                                 amd::Memory* buffer = nullptr) {
  bool mipMapSupport = true;
  amd::Context& context = *hip::getCurrentDevice()->asContext();
  const std::vector<amd::Device*>& devices = context.devices();
  for (auto& dev : devices) {
    if (!dev->settings().checkExtension(ClKhrMipMapImage)) {
      mipMapSupport = false;
    }
  }
  if (mipMapSupport == false) {
    LogPrintfError("Mipmap not supported on one of the devices, Mip Level: %d", num_mipmap_levels);
    return hipErrorNotSupported;
  }
  if (!mipmapped_array_pptr || !mipmapped_array_desc_ptr) {
    return hipErrorInvalidValue;
  }
  unsigned int flags = hipArrayDefault | hipArrayLayered | hipArraySurfaceLoadStore |
                       hipArrayTextureGather;  // hipArrayCubemap isn't supported
  if (mipmapped_array_desc_ptr->Flags & (~flags)) {
    return hipErrorInvalidValue;
  }
  if (mipmapped_array_desc_ptr->Flags & hipArrayTextureGather) {
    // hipArrayTextureGather only works for 2D
    if (mipmapped_array_desc_ptr->Width == 0 || mipmapped_array_desc_ptr->Height == 0 ||
        mipmapped_array_desc_ptr->Depth > 0)
      return hipErrorInvalidValue;
  }

  const cl_channel_order channel_order =
      hip::getCLChannelOrder(mipmapped_array_desc_ptr->NumChannels, 0);
  const cl_channel_type channel_type =
      hip::getCLChannelType(mipmapped_array_desc_ptr->Format, hipReadModeElementType);
  const cl_mem_object_type image_type =
      hip::getCLMemObjectType(mipmapped_array_desc_ptr->Width, mipmapped_array_desc_ptr->Height,
                              mipmapped_array_desc_ptr->Depth, mipmapped_array_desc_ptr->Flags);
  hipError_t status = hipSuccess;
  // Create a new amd::Image with mipmap
  amd::Image* image =
      ihipImageCreate(channel_order, channel_type, image_type, mipmapped_array_desc_ptr->Width,
                      mipmapped_array_desc_ptr->Height, mipmapped_array_desc_ptr->Depth,
                      mipmapped_array_desc_ptr->Depth, 0 /* row pitch */, 0 /* slice pitch */,
                      num_mipmap_levels, offset, buffer, status);

  if (image == nullptr) {
    return status;
  }

  cl_mem cl_mem_obj = as_cl<amd::Memory>(image);
  *mipmapped_array_pptr = new hipMipmappedArray();
  (*mipmapped_array_pptr)->data = reinterpret_cast<void*>(cl_mem_obj);

  (*mipmapped_array_pptr)->desc = hip::getChannelFormatDesc(mipmapped_array_desc_ptr->NumChannels,
                                                            mipmapped_array_desc_ptr->Format);
  (*mipmapped_array_pptr)->type = image_type;
  (*mipmapped_array_pptr)->width = mipmapped_array_desc_ptr->Width;
  (*mipmapped_array_pptr)->height = mipmapped_array_desc_ptr->Height;
  (*mipmapped_array_pptr)->depth = mipmapped_array_desc_ptr->Depth;
  (*mipmapped_array_pptr)->min_mipmap_level = 0;
  (*mipmapped_array_pptr)->max_mipmap_level = num_mipmap_levels - 1;
  (*mipmapped_array_pptr)->flags = mipmapped_array_desc_ptr->Flags;
  (*mipmapped_array_pptr)->format = mipmapped_array_desc_ptr->Format;
  (*mipmapped_array_pptr)->num_channels = mipmapped_array_desc_ptr->NumChannels;

  return hipSuccess;
}

hipError_t ihipMipmappedArrayDestroy(hipMipmappedArray_t mipmapped_array_ptr) {
  if (mipmapped_array_ptr == nullptr) {
    return hipErrorInvalidValue;
  }

  cl_mem mem_obj = reinterpret_cast<cl_mem>(mipmapped_array_ptr->data);
  if (is_valid(mem_obj) == false) {
    return hipErrorInvalidValue;
  }

  auto image = as_amd(mem_obj);
  // Wait on the device, associated with the current memory object during allocation
  g_devices[image->getUserData().deviceId]->SyncAllStreams();

  // Release all level array views created by hipGetMipmappedArrayLevel.
  std::vector<hipArray*> level_arrays;
  {
    amd::ScopedLock lock(hipArraySetLock);
    for (auto* arr : hip::hipArraySet) {
      cl_mem level_mem = reinterpret_cast<cl_mem>(arr->data);
      if (is_valid(level_mem) && as_amd(level_mem)->parent() == image) {
        level_arrays.push_back(arr);
      }
    }
    for (auto* arr : level_arrays) {
      hip::hipArraySet.erase(arr);
    }
  }
  for (auto* arr : level_arrays) {
    as_amd(reinterpret_cast<cl_mem>(arr->data))->release();
    delete arr;
  }

  image->release();

  delete mipmapped_array_ptr;
  return hipSuccess;
}

hipError_t ihipMipmappedArrayGetLevel(hipArray_t* level_array_pptr,
                                      hipMipmappedArray_t mipmapped_array_ptr,
                                      unsigned int mip_level) {
  if (level_array_pptr == nullptr) {
    return hipErrorInvalidValue;
  }
  if (mipmapped_array_ptr == nullptr) {
    return hipErrorInvalidHandle;
  }
  if (mip_level < mipmapped_array_ptr->min_mipmap_level ||
      mipmapped_array_ptr->max_mipmap_level < mip_level) {
    return hipErrorInvalidValue;
  }
  // Convert the raw data to amd::Image
  cl_mem cl_mem_obj = reinterpret_cast<cl_mem>(mipmapped_array_ptr->data);
  if (is_valid(cl_mem_obj) == false) {
    return hipErrorInvalidValue;
  }

  amd::Image* image = as_amd(cl_mem_obj)->asImage();
  if (image == nullptr) {
    return hipErrorInvalidValue;
  }

  // Create new hip Array parameter and create an image view with new mip level.
  (*level_array_pptr) = new hipArray();
  (*level_array_pptr)->data = as_cl<amd::Memory>(
      image->createView(image->getContext(), image->getImageFormat(), NULL, mip_level, 0));

  // Copy the new width, height & depth details of the flag to hipArray.
  cl_mem cl_mip_mem_obj = reinterpret_cast<cl_mem>((*level_array_pptr)->data);
  if (is_valid(cl_mem_obj) == false) {
    return hipErrorInvalidValue;
  }

  // Fill the hip_array info from newly created amd::Image's view
  amd::Image* mipmap_image = as_amd(cl_mip_mem_obj)->asImage();
  (*level_array_pptr)->width = mipmap_image->getWidth();
  (*level_array_pptr)->height = mipmap_image->getHeight();
  (*level_array_pptr)->depth = mipmap_image->getDepth();

  const cl_mem_object_type image_type =
      hip::getCLMemObjectType((*level_array_pptr)->width, (*level_array_pptr)->height,
                              (*level_array_pptr)->depth, mipmapped_array_ptr->flags);
  (*level_array_pptr)->type = image_type;
  (*level_array_pptr)->Format = mipmapped_array_ptr->format;
  (*level_array_pptr)->desc = mipmapped_array_ptr->desc;
  (*level_array_pptr)->NumChannels = hip::getNumChannels((*level_array_pptr)->desc);
  (*level_array_pptr)->isDrv = 0;
  (*level_array_pptr)->textureType = 0;
  (*level_array_pptr)->flags = mipmapped_array_ptr->flags;

  amd::ScopedLock lock(hipArraySetLock);
  hip::hipArraySet.insert(*level_array_pptr);

  return hipSuccess;
}

hipError_t ihipMipmappedArrayGetMemoryRequirements(hipArrayMemoryRequirements* memoryRequirements,
                                                  hipMipmappedArray_t mipmap,
                                                  hipDevice_t device) {
  if (memoryRequirements == nullptr) {
    return hipErrorInvalidValue;
  }
  if (mipmap == nullptr) {
    return hipErrorInvalidHandle;
  }

  cl_mem cl_mem_obj = reinterpret_cast<cl_mem>(mipmap->data);
  if (is_valid(cl_mem_obj) == false) {
    return hipErrorInvalidValue;
  }

  amd::Image* image = as_amd(cl_mem_obj)->asImage();
  if (image == nullptr) {
    return hipErrorInvalidValue;
  }

  memoryRequirements->alignment = image->getAlignment();
  memoryRequirements->size = image->getSize();

  return hipSuccess;
}

hipError_t ihipArrayGetMemoryRequirements(hipArrayMemoryRequirements* memoryRequirements,
                                          hipArray_t array, hipDevice_t device) {
  if (memoryRequirements == nullptr) {
    return hipErrorInvalidValue;
  }
  if (array == nullptr) {
    return hipErrorInvalidHandle;
  }
  {
    amd::ScopedLock lock(hipArraySetLock);
    if (hip::hipArraySet.find(array) == hip::hipArraySet.end()) {
      return hipErrorInvalidHandle;
    }
  }
  if (device < 0 || static_cast<size_t>(device) >= g_devices.size()) {
    return hipErrorInvalidDevice;
  }

  cl_mem cl_mem_obj = reinterpret_cast<cl_mem>(array->data);
  if (is_valid(cl_mem_obj) == false) {
    return hipErrorInvalidValue;
  }

  amd::Image* image = as_amd(cl_mem_obj)->asImage();
  if (image == nullptr) {
    return hipErrorInvalidValue;
  }
  // A view, such as a mipmap level array, owns no memory of its own. As in CUDA, its requirements
  // must be queried on the mipmapped array it belongs to.
  if (image->parent() != nullptr) {
    return hipErrorInvalidValue;
  }

  // The values are per device; read them from the device the array was created on.
  amd::Device* amd_device = g_devices[image->getUserData().deviceId]->devices()[0];
  device::Memory* device_memory = image->getDeviceMemory(*amd_device, false);
  size_t size = 0;
  size_t alignment = 0;
  if (device_memory == nullptr || !device_memory->getImageMemoryRequirements(&size, &alignment)) {
    return hipErrorNotSupported;
  }

  memoryRequirements->size = size;
  memoryRequirements->alignment = alignment;
  return hipSuccess;
}

hipError_t hipMipmappedArrayCreate(hipMipmappedArray_t* mipmapped_array_pptr,
                                   HIP_ARRAY3D_DESCRIPTOR* mipmapped_array_desc_ptr,
                                   unsigned int num_mipmap_levels) {
  HIP_INIT_API(hipMipmappedArrayCreate, mipmapped_array_pptr, mipmapped_array_desc_ptr,
               num_mipmap_levels);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(
      ihipMipmapArrayCreate(mipmapped_array_pptr, mipmapped_array_desc_ptr, num_mipmap_levels));
}

hipError_t hipMipmappedArrayDestroy(hipMipmappedArray_t mipmapped_array_ptr) {
  HIP_INIT_API(hipMipmappedArrayDestroy, mipmapped_array_ptr);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipMipmappedArrayDestroy(mipmapped_array_ptr));
}

hipError_t hipMipmappedArrayGetLevel(hipArray_t* level_array_pptr,
                                     hipMipmappedArray_t mipmapped_array_ptr,
                                     unsigned int mip_level) {
  HIP_INIT_API(hipMipmappedArrayGetLevel, level_array_pptr, mipmapped_array_ptr, mip_level);

  HIP_RETURN(ihipMipmappedArrayGetLevel(level_array_pptr, mipmapped_array_ptr, mip_level));
}

hipError_t hipMipmappedArrayGetMemoryRequirements(hipArrayMemoryRequirements* memoryRequirements,
                                                  hipMipmappedArray_t mipmap,
                                                  hipDevice_t device) {
  HIP_INIT_API(hipMipmappedArrayGetMemoryRequirements, memoryRequirements, mipmap, device);
  HIP_RETURN(ihipMipmappedArrayGetMemoryRequirements(memoryRequirements, mipmap, device));
}

hipError_t hipArrayGetSparseProperties(hipArraySparseProperties* sparseProperties,
                                       hipArray_t array) {
  HIP_INIT_API(hipArrayGetSparseProperties, sparseProperties, array);

  if (sparseProperties == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  {
    amd::ScopedLock lock(hipArraySetLock);
    if (hip::hipArraySet.find(array) == hip::hipArraySet.end()) {
      HIP_RETURN(hipErrorInvalidHandle);
    }
  }

  *sparseProperties = {};

  amd::Device* device = hip::getCurrentDevice()->devices()[0];
  LogPrintfError("Sparse arrays not supported on the device %s", device->info().name_);
  HIP_RETURN(hipErrorNotSupported);
}

hipError_t hipArrayGetMemoryRequirements(hipArrayMemoryRequirements* memoryRequirements,
                                         hipArray_t array, hipDevice_t device) {
  HIP_INIT_API(hipArrayGetMemoryRequirements, memoryRequirements, array, device);
  HIP_RETURN(ihipArrayGetMemoryRequirements(memoryRequirements, array, device));
}

hipError_t hipMallocMipmappedArray(hipMipmappedArray_t* mipmappedArray,
                                   const hipChannelFormatDesc* desc, hipExtent extent,
                                   unsigned int numLevels, unsigned int flags) {
  HIP_INIT_API(hipMallocMipmappedArray, mipmappedArray, desc, extent, numLevels, flags);
  if (mipmappedArray == nullptr || desc == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_ARRAY3D_DESCRIPTOR allocateArray = {extent.width,
                                          extent.height,
                                          extent.depth,
                                          hip::getArrayFormat(*desc),
                                          hip::getNumChannels(*desc),
                                          flags};
  if (!hip::CheckArrayFormat(*desc)) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN(ihipMipmapArrayCreate(mipmappedArray, &allocateArray, numLevels));
}

hipError_t hipFreeMipmappedArray(hipMipmappedArray_t mipmappedArray) {
  HIP_INIT_API(hipFreeMipmappedArray, mipmappedArray);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipMipmappedArrayDestroy(mipmappedArray));
}

hipError_t hipGetMipmappedArrayLevel(hipArray_t* levelArray,
                                     hipMipmappedArray_const_t mipmappedArray, unsigned int level) {
  HIP_INIT_API(hipGetMipmappedArrayLevel, levelArray, mipmappedArray, level);
  CHECK_STREAM_CAPTURE_SUPPORTED();
  HIP_RETURN(ihipMipmappedArrayGetLevel(levelArray, const_cast<hipMipmappedArray_t>(mipmappedArray),
                                        level));
}
// ================================================================================================
hipError_t hipExternalMemoryGetMappedMipmappedArray(
    hipMipmappedArray_t* mipmap, hipExternalMemory_t extMem,
    const hipExternalMemoryMipmappedArrayDesc* mipmapDesc) {
  HIP_INIT_API(hipExternalMemoryGetMappedMipmappedArray, mipmap, extMem, mipmapDesc);
  if (mipmap == nullptr || extMem == nullptr || mipmapDesc == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  CHECK_STREAM_CAPTURE_SUPPORTED();

  auto buf = reinterpret_cast<amd::ExternalBuffer*>(extMem);
  (void)buf->getDeviceMemory(*hip::getCurrentDevice()->devices()[0]);

  HIP_ARRAY3D_DESCRIPTOR allocateArray = {mipmapDesc->extent.width,
                                          mipmapDesc->extent.height,
                                          mipmapDesc->extent.depth,
                                          hip::getArrayFormat(mipmapDesc->formatDesc),
                                          hip::getNumChannels(mipmapDesc->formatDesc),
                                          mipmapDesc->flags};
  if (!hip::CheckArrayFormat(mipmapDesc->formatDesc)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(ihipMipmapArrayCreate(mipmap, &allocateArray, mipmapDesc->numLevels,
                                   (size_t)mipmapDesc->offset, buf));
}

// ================================================================================================
hipError_t hipMemGetHandleForAddressRange(void* handle, hipDeviceptr_t dptr, size_t size,
                                          hipMemRangeHandleType handleType,
                                          unsigned long long flags) {
  HIP_INIT_API(hipMemGetHandleForAddressRange, handle, dptr, size, handleType, flags);

  if (dptr == nullptr || size == 0 || handleType != hipMemRangeHandleTypeDmaBufFd ||
      (flags != 0 && flags != hipMemRangeFlagDmaBufMappingTypePcie)) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  amd::Device* device = hip::getCurrentDevice()->devices()[0];

  // ensure exported handle is reachable by third party devices via pcie, hence the owning device
  // must be xgmi or pcie with large BAR enabled.
  if (flags == hipMemRangeFlagDmaBufMappingTypePcie && !device->isXgmi() &&
      !device->info().largeBar_) {
    HIP_RETURN(hipErrorNotSupported);
  }
  const amd::HandleExportResult result =
      device->GetHandleForAddressRange(dptr, size, handle, flags);
  if (result == amd::HandleExportResult::kNotSupported) {
    HIP_RETURN(hipErrorNotSupported);
  }
  if (result != amd::HandleExportResult::kSuccess) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(hipSuccess);
}

}  // namespace hip
