////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2026, Advanced Micro Devices, Inc. All rights reserved.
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

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <typeinfo>
#include <utility>
#include <vector>

#include "core/inc/agent.h"
#include "core/inc/amd_aie_agent.h"
#include "core/inc/amd_aql_queue.h"
#include "core/inc/amd_blit_kernel.h"
#include "core/inc/amd_blit_sdma.h"
#include "core/inc/amd_cpu_agent.h"
#include "core/inc/amd_gpu_agent.h"
#include "core/inc/amd_memory_region.h"
#include "core/inc/amd_sdma_queue.h"
#include "core/inc/default_signal.h"
#include "core/inc/exceptions.h"
#include "core/inc/intercept_queue.h"
#include "core/inc/interrupt_signal.h"
#include "core/inc/ipc_signal.h"
#include "core/inc/runtime.h"
#include "core/inc/signal.h"
#include "core/inc/counted_queue_manager.h"
#include "core/util/os.h"

namespace rocr {

template <class T>
struct ValidityError;
template <>
struct ValidityError<core::Signal*> {
  enum { value = HSA_STATUS_ERROR_INVALID_SIGNAL };
};

template <>
struct ValidityError<core::Agent*> {
  enum { value = HSA_STATUS_ERROR_INVALID_AGENT };
};

template <>
struct ValidityError<core::MemoryRegion*> {
  enum { value = HSA_STATUS_ERROR_INVALID_REGION };
};

template <>
struct ValidityError<AMD::MemoryRegion*> {
  enum { value = HSA_STATUS_ERROR_INVALID_REGION };
};

template <>
struct ValidityError<core::Queue*> {
  enum { value = HSA_STATUS_ERROR_INVALID_QUEUE };
};

template <class T>
struct ValidityError<const T*> {
  enum { value = ValidityError<T*>::value };
};

#define IS_TRUE(var)                                                                               \
  do {                                                                                             \
    if ((var) != true) return HSA_STATUS_ERROR_INVALID_ARGUMENT;                                   \
  } while (false)

#define IS_BAD_PTR(ptr)                                          \
  do {                                                           \
    if ((ptr) == NULL) return HSA_STATUS_ERROR_INVALID_ARGUMENT; \
  } while (false)

#define IS_ZERO(arg)                                                                               \
  do {                                                                                             \
    if ((arg) == 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;                                      \
  } while (false)

#define IS_VALID_FD(fd)                                                                            \
  do {                                                                                             \
    if ((fd) < 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;                                        \
  } while (false)

#define IS_VALID(ptr)                                           \
  do {                                                          \
    if ((ptr) == NULL || !(ptr)->IsValid())                     \
      return hsa_status_t(ValidityError<decltype(ptr)>::value); \
  } while (false)

#define IS_NULL_OR_VALID(ptr)                                                                      \
  do {                                                                                             \
    if ((ptr) != NULL && !(ptr)->IsValid())                                                        \
      return hsa_status_t(ValidityError<decltype(ptr)>::value);                                    \
  } while (false)

#define CHECK_ALLOC(ptr)                                         \
  do {                                                           \
    if ((ptr) == NULL) return HSA_STATUS_ERROR_OUT_OF_RESOURCES; \
  } while (false)

#define IS_OPEN()                                     \
  do {                                                \
    if (!core::Runtime::runtime_singleton_->IsOpen()) \
      return HSA_STATUS_ERROR_NOT_INITIALIZED;        \
  } while (false)

template <class T>
static __forceinline bool IsValid(T* ptr) {
  return (ptr == NULL) ? NULL : ptr->IsValid();
}

#define TRY try {
#define CATCH } catch(...) { return AMD::handleException(); }
#define CATCHRET(RETURN_TYPE) } catch(...) { return AMD::handleExceptionT<RETURN_TYPE>(); }

namespace AMD {

// Lock the descriptor ABI: size, alignment, and the offset of every field so
// that any reorder, type change, or implicit padding is caught at compile time.
static_assert(sizeof(hsa_amd_queue_create_desc_t) == 96,
              "hsa_amd_queue_create_desc_t ABI layout changed");
static_assert(alignof(hsa_amd_queue_create_desc_t) == 8,
              "hsa_amd_queue_create_desc_t alignment changed");
static_assert(offsetof(hsa_amd_queue_create_desc_t, version) == 0, "ABI: version");
static_assert(offsetof(hsa_amd_queue_create_desc_t, flags) == 2, "ABI: flags");
static_assert(offsetof(hsa_amd_queue_create_desc_t, engine_type) == 4, "ABI: engine_type");
static_assert(sizeof(((hsa_amd_queue_create_desc_t*)0)->engine_type) == 1,
              "ABI: engine_type width");
static_assert(offsetof(hsa_amd_queue_create_desc_t, reserved_header) == 5,
              "ABI: reserved_header");
static_assert(offsetof(hsa_amd_queue_create_desc_t, queue_size_bytes) == 8,
              "ABI: queue_size_bytes");
static_assert(offsetof(hsa_amd_queue_create_desc_t, priority) == 12, "ABI: priority");
static_assert(offsetof(hsa_amd_queue_create_desc_t, callback) == 16, "ABI: callback");
static_assert(offsetof(hsa_amd_queue_create_desc_t, callback_data) == 24, "ABI: callback_data");
static_assert(offsetof(hsa_amd_queue_create_desc_t, queue) == 32, "ABI: queue");
static_assert(offsetof(hsa_amd_queue_create_desc_t, engine) == 40, "ABI: engine union");
static_assert(sizeof(((hsa_amd_queue_create_desc_t*)0)->engine) == 32, "ABI: engine union size");
static_assert(offsetof(hsa_amd_queue_create_desc_t, traffic_class) == 72, "ABI: traffic_class");
static_assert(offsetof(hsa_amd_queue_create_desc_t, reserved) == 76, "ABI: reserved tail");
// Engine-specific parameter layouts.
static_assert(sizeof(hsa_amd_compute_queue_params_t) == 32, "ABI: compute params size");
static_assert(offsetof(hsa_amd_compute_queue_params_t, cu_mask) == 0, "ABI: compute.cu_mask");
static_assert(offsetof(hsa_amd_compute_queue_params_t, type) == 8, "ABI: compute.type");
static_assert(offsetof(hsa_amd_compute_queue_params_t, private_segment_size) == 12,
              "ABI: compute.private_segment_size");
static_assert(offsetof(hsa_amd_compute_queue_params_t, cu_mask_count) == 16,
              "ABI: compute.cu_mask_count");
static_assert(offsetof(hsa_amd_compute_queue_params_t, reserved) == 20,
              "ABI: compute.reserved");
static_assert(sizeof(hsa_amd_sdma_queue_params_t) == 32, "ABI: sdma params size");
static_assert(offsetof(hsa_amd_sdma_queue_params_t, sdma_engine_id) == 0,
              "ABI: sdma.sdma_engine_id");
static_assert(sizeof(hsa_amd_aie_queue_params_t) == 32, "ABI: aie params size");

// Lock hsa_amd_memory_copy_op_v2_t's ABI: size and the offset of every field,
// so a future field addition cannot reorder or silently re-pad the struct.
static_assert(sizeof(hsa_amd_memory_copy_op_v2_t) == 160,
              "hsa_amd_memory_copy_op_v2_t ABI layout changed");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, version) == 0, "ABI: v2 version");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, type) == 4, "ABI: v2 type");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, traffic_class) == 6, "ABI: v2 traffic_class");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, num_entries) == 8, "ABI: v2 num_entries");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, completion_signal) == 16,
              "ABI: v2 completion_signal");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, src) == 24, "ABI: v2 src union");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, src_agent) == 32, "ABI: v2 src_agent union");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, dst_agent) == 40, "ABI: v2 dst_agent union");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, dst) == 48, "ABI: v2 dst union");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, size) == 56, "ABI: v2 size union");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, unused_size) == 64,
              "ABI: v2 size union (unused_size)");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, wait) == 72, "ABI: v2 wait");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, signal) == 104, "ABI: v2 signal");
static_assert(offsetof(hsa_amd_memory_copy_op_v2_t, reserved1) == 128, "ABI: v2 reserved tail");

namespace {

bool IsValidQueuePriority(hsa_amd_queue_priority_t priority) {
  return priority == HSA_AMD_QUEUE_PRIORITY_LOW ||
         priority == HSA_AMD_QUEUE_PRIORITY_NORMAL ||
         priority == HSA_AMD_QUEUE_PRIORITY_HIGH;
}

core::MemoryRegion::AllocateFlags MemoryPoolFlagsToAllocateFlags(uint64_t flags) {
  core::MemoryRegion::AllocateFlags alloc_flag = core::MemoryRegion::AllocateNoFlags;
  if (flags & HSA_AMD_MEMORY_POOL_PCIE_FLAG)
    alloc_flag |= core::MemoryRegion::AllocatePCIeRW;
  if (flags & HSA_AMD_MEMORY_POOL_CONTIGUOUS_FLAG)
    alloc_flag |= core::MemoryRegion::AllocateContiguous;
  if (flags & HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG)
    alloc_flag |= core::MemoryRegion::AllocateExecutable;
  if (flags & HSA_AMD_MEMORY_POOL_UNCACHED_FLAG)
    alloc_flag |= core::MemoryRegion::AllocateUncached;
  return alloc_flag;
}

}  // namespace

hsa_status_t handleException() {
  try {
    throw;
  } catch (const std::bad_alloc& e) {
    debug_print("HSA exception: BadAlloc\n");
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  } catch (const hsa_exception& e) {
    ifdebug {
      if (!strIsEmpty(e.what())) debug_print("HSA exception: %s\n", e.what());
    }
    return e.error_code();
  } catch (const std::exception& e) {
    debug_print("Unhandled exception: %s\n", e.what());
    assert(false && "Unhandled exception.");
    return HSA_STATUS_ERROR;
  } catch (const std::nested_exception& e) {
    debug_print("Callback threw, forwarding.\n");
    e.rethrow_nested();
    return HSA_STATUS_ERROR;
  } catch (...) {
    assert(false && "Unhandled exception.");
    abort();
    return HSA_STATUS_ERROR;
  }
}

template <class T> static __forceinline T handleExceptionT() {
  handleException();
  abort();
  return T();
}

// Vmem Allocation Registry
// Internal registry to track vmem allocations and their deallocation callbacks
namespace {

struct VmemCallbackEntry {
  void* ptr;  // Registered pointer (may be offset from base)
  hsa_amd_deallocation_callback_t callback;
  void* user_data;
};

struct VmemAllocationMetadata {
  void* base_address;
  size_t reserved_size;
  std::vector<VmemCallbackEntry> callbacks;
};

class VmemAllocationRegistry {
public:
  VmemAllocationRegistry() = default;

  hsa_status_t register_allocation(void* addr, size_t size) {
    std::lock_guard<std::mutex> lock(mutex_);
    // (Re)create metadata for this base address to avoid stale size/callbacks
    auto& meta = allocations_[addr];
    meta.base_address = addr;
    meta.reserved_size = size;
    meta.callbacks.clear();  // Clear any stale callbacks from previous reservation
    return HSA_STATUS_SUCCESS;
  }

  hsa_status_t register_dealloc_callback(void* ptr, hsa_amd_deallocation_callback_t callback,
                                         void* user_data) {
    std::lock_guard<std::mutex> lock(mutex_);
    VmemAllocationMetadata* meta = find_unlocked(ptr);
    if (!meta) {
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    }
    VmemCallbackEntry entry;
    entry.ptr = ptr;  // Store the registered pointer (may be offset)
    entry.callback = callback;
    entry.user_data = user_data;
    meta->callbacks.push_back(entry);
    return HSA_STATUS_SUCCESS;
  }

  hsa_status_t deregister_dealloc_callback(void* ptr, hsa_amd_deallocation_callback_t callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    VmemAllocationMetadata* meta = find_unlocked(ptr);
    if (!meta) {
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    }
    // Remove matching callback (must match both pointer and callback function)
    auto& cbs = meta->callbacks;
    auto it = std::find_if(cbs.begin(), cbs.end(),
                           [ptr, callback](const VmemCallbackEntry& e) {
                             return e.ptr == ptr && e.callback == callback;
                           });
    if (it != cbs.end()) {
      cbs.erase(it);
      return HSA_STATUS_SUCCESS;
    }
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  void invoke_callbacks(void* addr) {
    std::vector<VmemCallbackEntry> callbacks_to_invoke;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      VmemAllocationMetadata* meta = find_unlocked(addr);
      if (meta) {
        callbacks_to_invoke = meta->callbacks;
      }
    }
    // Invoke callbacks outside of lock to prevent deadlocks
    for (const auto& entry : callbacks_to_invoke) {
      try {
        entry.callback(entry.ptr, entry.user_data);  // Pass registered pointer, not base address
      } catch (...) {
        std::throw_with_nested(std::runtime_error("Callback exception"));
      }
    }
  }

  hsa_status_t unregister_allocation(void* addr) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = allocations_.find(addr);
    if (it == allocations_.end()) {
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    }
    allocations_.erase(it);
    return HSA_STATUS_SUCCESS;
  }

private:
  VmemAllocationMetadata* find_unlocked(void* ptr) {
    // First try exact match
    auto it = allocations_.find(ptr);
    if (it != allocations_.end()) {
      return &it->second;
    }

    // Try to find allocation containing this pointer (offset pointer support)
    // Use upper_bound for O(log N) instead of O(N) linear search
    it = allocations_.upper_bound(ptr);
    if (it != allocations_.begin()) {
      --it;
      uintptr_t base = reinterpret_cast<uintptr_t>(it->first);
      uintptr_t ptr_val = reinterpret_cast<uintptr_t>(ptr);
      if (ptr_val >= base && ptr_val < base + it->second.reserved_size) {
        return &it->second;
      }
    }

    return nullptr;
  }

  std::map<void*, VmemAllocationMetadata> allocations_;
  std::mutex mutex_;
};

// Global vmem allocation registry
static VmemAllocationRegistry g_vmem_registry;

}  // anonymous namespace

hsa_status_t hsa_amd_coherency_get_type(hsa_agent_t agent_handle, hsa_amd_coherency_type_t* type) {
  TRY;
  IS_OPEN();

  const core::Agent* agent = core::Agent::Convert(agent_handle);

  IS_VALID(agent);

  IS_BAD_PTR(type);

  if (agent->device_type() != core::Agent::kAmdGpuDevice) {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  const AMD::GpuAgentInt* gpu_agent =
      static_cast<const AMD::GpuAgentInt*>(agent);

  *type = gpu_agent->current_coherency_type();

  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_coherency_set_type(hsa_agent_t agent_handle,
                                        hsa_amd_coherency_type_t type) {
  TRY;
  IS_OPEN();

  core::Agent* agent = core::Agent::Convert(agent_handle);

  IS_VALID(agent);

  if (type < HSA_AMD_COHERENCY_TYPE_COHERENT ||
      type > HSA_AMD_COHERENCY_TYPE_NONCOHERENT) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if (agent->device_type() != core::Agent::kAmdGpuDevice) {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  AMD::GpuAgent* gpu_agent = static_cast<AMD::GpuAgent*>(agent);

  if (!gpu_agent->current_coherency_type(type)) {
    return HSA_STATUS_ERROR;
  }

  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_memory_fill(void* ptr, uint32_t value, size_t count) {
  TRY;
  IS_OPEN();

  if ((ptr == nullptr) || (uintptr_t(ptr) % 4 != 0)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if (count == 0) {
    return HSA_STATUS_SUCCESS;
  }

  return core::Runtime::runtime_singleton_->FillMemory(ptr, value, count);
  CATCH;
}

hsa_status_t hsa_amd_memory_async_copy(void* dst, hsa_agent_t dst_agent_handle, const void* src,
                                       hsa_agent_t src_agent_handle, size_t size,
                                       uint32_t num_dep_signals, const hsa_signal_t* dep_signals,
                                       hsa_signal_t completion_signal) {
  TRY;
  IS_BAD_PTR(dst);
  IS_BAD_PTR(src);

  if ((num_dep_signals == 0 && dep_signals != nullptr) ||
      (num_dep_signals > 0 && dep_signals == nullptr)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  core::Agent* dst_agent = core::Agent::Convert(dst_agent_handle);
  IS_VALID(dst_agent);

  core::Agent* src_agent = core::Agent::Convert(src_agent_handle);
  IS_VALID(src_agent);

  std::vector<core::Signal*> dep_signal_list(num_dep_signals);
  if (num_dep_signals > 0) {
    for (size_t i = 0; i < num_dep_signals; ++i) {
      core::Signal* dep_signal_obj = core::Signal::Convert(dep_signals[i]);
      IS_VALID(dep_signal_obj);
      dep_signal_list[i] = dep_signal_obj;
    }
  }

  core::Signal* out_signal_obj = core::Signal::Convert(completion_signal);
  IS_VALID(out_signal_obj);

  bool rev_copy_dir = core::Runtime::runtime_singleton_->flag().rev_copy_dir();
  if (size > 0) {
    return core::Runtime::runtime_singleton_->CopyMemory(
        dst, (rev_copy_dir ? src_agent : dst_agent),
        src, (rev_copy_dir ? dst_agent : src_agent),
        size, dep_signal_list, *out_signal_obj);
  }

  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_memory_async_copy_on_engine(void* dst, hsa_agent_t dst_agent_handle,
                                       const void* src, hsa_agent_t src_agent_handle, size_t size,
                                       uint32_t num_dep_signals, const hsa_signal_t* dep_signals,
                                       hsa_signal_t completion_signal,
                                       hsa_amd_sdma_engine_id_t engine_id,
                                       bool force_copy_on_sdma) {
  TRY;
  IS_BAD_PTR(dst);
  IS_BAD_PTR(src);

  if ((num_dep_signals == 0 && dep_signals != nullptr) ||
      (num_dep_signals > 0 && dep_signals == nullptr)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  core::Agent* dst_agent = core::Agent::Convert(dst_agent_handle);
  IS_VALID(dst_agent);

  core::Agent* src_agent = core::Agent::Convert(src_agent_handle);
  IS_VALID(src_agent);

  std::vector<core::Signal*> dep_signal_list(num_dep_signals);
  if (num_dep_signals > 0) {
    for (size_t i = 0; i < num_dep_signals; ++i) {
      core::Signal* dep_signal_obj = core::Signal::Convert(dep_signals[i]);
      IS_VALID(dep_signal_obj);
      dep_signal_list[i] = dep_signal_obj;
    }
  }

  core::Signal* out_signal_obj = core::Signal::Convert(completion_signal);
  IS_VALID(out_signal_obj);

  bool rev_copy_dir = core::Runtime::runtime_singleton_->flag().rev_copy_dir();
  if (size > 0) {
    return core::Runtime::runtime_singleton_->CopyMemoryOnEngine(
        dst, (rev_copy_dir ? src_agent : dst_agent),
        src, (rev_copy_dir ? dst_agent : src_agent),
        size, dep_signal_list, *out_signal_obj, engine_id, force_copy_on_sdma);
  }

  return HSA_STATUS_SUCCESS;
  CATCH;
}

// Converts a validated public-ABI op (v1 or v2) into the internal shape shared
// by DmaCopyBatch. Each union member is copied via the alternative spanning
// the full union storage, so the copy is correct regardless of op.type.
template <typename CopyOpT>
static core::AmdMemoryCopyOpInternal ToInternalOp(const CopyOpT& op) {
  core::AmdMemoryCopyOpInternal out{};
  out.type = op.type;
  out.traffic_class = op.traffic_class;
  out.num_entries = op.num_entries;
  out.completion_signal = op.completion_signal;
  out.src = op.src;
  out.src_agent = op.src_agent;
  out.dst_agent = op.dst_agent;
  out.dst = op.dst;
  out.size = op.size;
  out.unused_size = op.unused_size;
  out.wait.function = op.wait.function;
  out.wait.scope = op.wait.scope;
  out.wait.reserved = op.wait.reserved;
  out.wait.addr = op.wait.addr;
  out.wait.value = op.wait.value;
  out.wait.mask = op.wait.mask;
  out.signal.operation = op.signal.operation;
  out.signal.scope = op.signal.scope;
  out.signal.reserved = op.signal.reserved;
  out.signal.addr = op.signal.addr;
  out.signal.data = op.signal.data;
  return out;
}

// Whether a LINEAR_SWAP op's operands meet the alignment @p copy_agent's swap
// route requires. Checked with the rest of an op's arguments, so a misaligned
// swap fails the call before any op of the batch is queued rather than at
// dispatch, after earlier ops already count against the shared completion
// signal. Only the native SDMA swap packet constrains alignment; a swap the
// shader blit serves takes any alignment, so it is not rejected for a
// restriction of an engine it does not use. Non-swap ops and non-GPU copy
// agents (refused with INVALID_AGENT elsewhere) pass.
template <typename CopyOpT>
static bool SwapOperandsAligned(core::Agent* copy_agent, const CopyOpT& op) {
  if (op.type != HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP ||
      copy_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice)
    return true;
  const size_t align = static_cast<AMD::GpuAgent*>(copy_agent)->NativeSwapAlignment();
  if (align == 0) return true;
  auto aligned = [align](const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1)) == 0;
  };
  if (op.num_entries == 0) return aligned(op.src) && aligned(op.dst);
  for (size_t d = 0; d < op.num_entries; ++d) {
    if (!aligned(op.src_list[d]) || !aligned(op.dst_list[d])) return false;
  }
  return true;
}

hsa_status_t hsa_amd_memory_async_batch_copy(const hsa_amd_memory_copy_op_t* copy_ops,
                                             uint32_t num_copy_ops,
                                             uint32_t num_dep_signals,
                                             const hsa_signal_t* dep_signals) {
  TRY;

  if (copy_ops == nullptr || num_copy_ops == 0) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if ((num_dep_signals == 0 && dep_signals != nullptr) ||
      (num_dep_signals > 0 && dep_signals == nullptr)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Convert dependency signals
  std::vector<core::Signal*> dep_signal_list(num_dep_signals);
  if (num_dep_signals > 0) {
    for (size_t i = 0; i < num_dep_signals; ++i) {
      core::Signal* dep_signal_obj = core::Signal::Convert(dep_signals[i]);
      IS_VALID(dep_signal_obj);
      dep_signal_list[i] = dep_signal_obj;
    }
  }

  bool rev_copy_dir = core::Runtime::runtime_singleton_->flag().rev_copy_dir();

  // Validate all ops and group by copy_agent.
  std::map<core::Agent*, std::vector<core::AmdMemoryCopyOpInternal>> agent_batches;

  for (uint32_t i = 0; i < num_copy_ops; ++i) {
    const hsa_amd_memory_copy_op_t& op = copy_ops[i];

    if (op.version != HSA_AMD_MEMORY_COPY_OP_VERSION)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    core::Signal* sig = core::Signal::Convert(op.completion_signal);
    IS_VALID(sig);

    IS_BAD_PTR(op.src);

    core::Agent* src_agent = core::Agent::Convert(op.src_agent);
    IS_VALID(src_agent);

    if (op.type > HSA_AMD_MEMORY_COPY_OP_RECT) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    for (const auto& r : op.reserved1) {
      if (r != 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    const bool is_indirect =
        (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC ||
         op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST ||
         op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST);

    // Validate wait parameters (orthogonal to type).
    if (op.wait.reserved != 0)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.wait.function > HSA_AMD_MEMORY_COPY_WAIT_GT)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.wait.scope > HSA_FENCE_SCOPE_SYSTEM)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.wait.function != HSA_AMD_MEMORY_COPY_WAIT_ALWAYS &&
        (op.wait.addr == nullptr || !IsMultipleOf(op.wait.addr, sizeof(uint64_t))))
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.wait.function == HSA_AMD_MEMORY_COPY_WAIT_ALWAYS) {
      if (op.wait.addr != nullptr || op.wait.value != 0 || op.wait.mask != 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      if (!is_indirect && op.wait.scope != 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    // Validate signal parameters (orthogonal to type).
    if (op.signal.reserved != 0)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.signal.operation > HSA_AMD_MEMORY_COPY_SIGNAL_SUB)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.signal.scope > HSA_FENCE_SCOPE_SYSTEM)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.signal.operation != HSA_AMD_MEMORY_COPY_SIGNAL_NONE &&
        (op.signal.addr == nullptr || !IsMultipleOf(op.signal.addr, sizeof(uint64_t))))
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.signal.operation == HSA_AMD_MEMORY_COPY_SIGNAL_NONE) {
      if (op.signal.addr != nullptr || op.signal.data != 0 || op.signal.scope != 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    // Per-type field validation.
    core::Agent* dst_agent = nullptr;
    switch (op.type) {
    case HSA_AMD_MEMORY_COPY_OP_LINEAR:
      if (op.num_entries > 0) {
        // Multi-linear: arrays of src/dst/size, one signal for all entries.
        if (op.src_list == nullptr || op.dst_list == nullptr ||
            op.dst_agent_list == nullptr || op.size_list == nullptr || op.reserved0 != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        for (uint32_t d = 0; d < op.num_entries; ++d) {
          IS_BAD_PTR(op.src_list[d]);
          IS_BAD_PTR(op.dst_list[d]);
          core::Agent* da = core::Agent::Convert(op.dst_agent_list[d]);
          IS_VALID(da);
          if (src_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice &&
              da->device_type() != core::Agent::DeviceType::kAmdGpuDevice)
            return HSA_STATUS_ERROR_INVALID_AGENT;
          if (op.size_list[d] == 0)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        }
      } else {
        // Single linear copy.
        IS_BAD_PTR(op.dst);
        dst_agent = core::Agent::Convert(op.dst_agent);
        IS_VALID(dst_agent);
        if (op.size == 0 || op.unused_size != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      break;
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC:
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST:
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST:
      if (op.num_entries > 0) {
        // Multi-entry: `op.num_entries` indirect transfers, each with its
        // own pointer-to-pointer slot in `op.src_list` / `op.dst_list`.
        if (op.src_list == nullptr || op.dst_list == nullptr ||
            op.dst_agent_list == nullptr || op.size_list == nullptr ||
            op.num_entries > 1024 || op.reserved0 != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        for (uint32_t d = 0; d < op.num_entries; ++d) {
          IS_BAD_PTR(op.src_list[d]);
          IS_BAD_PTR(op.dst_list[d]);
          core::Agent* da = core::Agent::Convert(op.dst_agent_list[d]);
          IS_VALID(da);
          if (op.size_list[d] == 0)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        }
      } else {
        // Scalar form: a single indirect transfer using the scalar fields.
        // `op.src` / `op.dst` are still the pointer-to-pointer slot(s) in
        // the direction(s) selected by op.type.
        IS_BAD_PTR(op.src);
        IS_BAD_PTR(op.dst);
        dst_agent = core::Agent::Convert(op.dst_agent);
        IS_VALID(dst_agent);
        if (op.size == 0 || op.unused_size != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      break;
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST:
      // Rejected here rather than left to the engine, whose routes do not
      // agree on a zero transfer size; matches the other op types' refusal.
      if (op.dst_list == nullptr || op.dst_agent_list == nullptr ||
          op.num_entries == 0 || op.unused_size != 0 || op.size == 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      for (uint32_t d = 0; d < op.num_entries; ++d) {
        IS_BAD_PTR(op.dst_list[d]);
        core::Agent* da = core::Agent::Convert(op.dst_agent_list[d]);
        IS_VALID(da);
      }
      break;
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP:
      if (op.num_entries > 0) {
        if (op.src_list == nullptr || op.dst_list == nullptr ||
            op.dst_agent_list == nullptr || op.size_list == nullptr || op.reserved0 != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        for (uint32_t d = 0; d < op.num_entries; ++d) {
          IS_BAD_PTR(op.src_list[d]);
          IS_BAD_PTR(op.dst_list[d]);
          core::Agent* da = core::Agent::Convert(op.dst_agent_list[d]);
          IS_VALID(da);
          if (op.size_list[d] == 0)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        }
      } else {
        IS_BAD_PTR(op.dst);
        dst_agent = core::Agent::Convert(op.dst_agent);
        IS_VALID(dst_agent);
        if (op.src_size == 0 || op.dst_size == 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      break;
    case HSA_AMD_MEMORY_COPY_OP_RECT:
      if (op.num_entries == 0 || op.rect_src == nullptr || op.rect_dst == nullptr ||
          op.range_list == nullptr || op.dst_agent_list == nullptr || op.reserved0 != 0) {
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      for (uint32_t index = 0; index < op.num_entries; ++index) {
        IS_BAD_PTR(op.rect_src[index].pitched_ptr.base);
        IS_BAD_PTR(op.rect_dst[index].pitched_ptr.base);
        core::Agent* entry_dst_agent = core::Agent::Convert(op.dst_agent_list[index]);
        IS_VALID(entry_dst_agent);
        if (src_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice &&
            entry_dst_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice) {
          return HSA_STATUS_ERROR_INVALID_AGENT;
        }
        const hsa_dim3_t& range = op.range_list[index];
        if (range.x == 0 || range.y == 0 || range.z == 0) {
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        }
      }
      break;
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    const bool is_multi =
        (op.num_entries > 0);

    // Every op is queued unconditionally; dropping one here would return
    // success while leaving its completion signal untouched, hanging any waiter.
    core::Agent* copy_agent = nullptr;
    // Multi-entry dst_agent_list ops have no scalar dst_agent to fall back
    // on, so copy_agent resolves from src_agent or dst_agent_list[0].
    const bool is_swap =
        (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP);

    if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST) {
      if (src_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice)
        return HSA_STATUS_ERROR_INVALID_AGENT;
      copy_agent = src_agent;
    } else if (is_multi && !is_swap && !is_indirect) {
      if (src_agent->device_type() == core::Agent::DeviceType::kAmdGpuDevice) {
        // D2D or D2H: use src GPU as the copy engine.
        copy_agent = src_agent;
      } else {
        // H2D: every destination was validated as a GPU; route through the first one.
        copy_agent = core::Agent::Convert(op.dst_agent_list[0]);
      }
    } else if (is_multi && (is_swap || is_indirect)) {
      const bool src_gpu =
          (src_agent->device_type() == core::Agent::DeviceType::kAmdGpuDevice);
      copy_agent = src_gpu ? src_agent
                           : core::Agent::Convert(op.dst_agent_list[0]);
    } else {
      core::Agent* eff_dst = rev_copy_dir ? src_agent : dst_agent;
      core::Agent* eff_src = rev_copy_dir ? dst_agent : src_agent;
      const bool src_gpu =
          (eff_src->device_type() == core::Agent::DeviceType::kAmdGpuDevice);
      copy_agent = src_gpu ? eff_src : eff_dst;
    }

    if (!SwapOperandsAligned(copy_agent, op))
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    agent_batches[copy_agent].push_back(ToInternalOp(op));
  }

  // Ops behind a dependency or a wait must not wait on ring space their own POLL or barrier holds.
  bool gated = num_dep_signals > 0;
  for (uint32_t i = 0; i < num_copy_ops; ++i)
    gated = gated || copy_ops[i].wait.function != HSA_AMD_MEMORY_COPY_WAIT_ALWAYS;
  for (auto& [copy_agent, ops] : agent_batches) {
    if (copy_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice) {
      return HSA_STATUS_ERROR_INVALID_AGENT;
    }
  }

  // All or nothing: every gated packet is reserved, or the call fails, before any op is submitted.
  AMD::SdmaRingBudget ring_budget(gated);
  AMD::BlitQueueBudget blit_budget(gated);
  if (gated) {
    for (auto& [copy_agent, ops] : agent_batches) {
      hsa_status_t status = copy_agent->PlanDmaCopyBatch(
          ops.data(), static_cast<uint32_t>(ops.size()), dep_signal_list);
      if (status != HSA_STATUS_SUCCESS) return status;
    }
    hsa_status_t status = blit_budget.Reserve();
    if (status != HSA_STATUS_SUCCESS) return status;
  }

  // Dispatch each agent's batch via DmaCopyBatch.
  for (auto& [copy_agent, ops] : agent_batches) {
    hsa_status_t status;
    try {
      status = copy_agent->DmaCopyBatch(ops.data(), static_cast<uint32_t>(ops.size()),
                                        dep_signal_list);
    } catch (const AMD::hsa_exception& e) {
      status = e.error_code();
    } catch (const std::bad_alloc&) {
      status = HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
    if (status == HSA_STATUS_SUCCESS) continue;
    // Ops of this call may already be queued; only Reserve() above refuses retryably.
    if (gated && status == HSA_STATUS_ERROR_OUT_OF_RESOURCES) return HSA_STATUS_ERROR;
    return status;
  }

  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_memory_async_batch_copy_v2(const hsa_amd_memory_copy_op_v2_t* copy_ops,
                                                uint32_t num_copy_ops, uint32_t num_dep_signals,
                                                const hsa_signal_t* dep_signals,
                                                size_t* fail_index) {
  TRY;

  if (copy_ops == nullptr || num_copy_ops == 0) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if ((num_dep_signals == 0 && dep_signals != nullptr) ||
      (num_dep_signals > 0 && dep_signals == nullptr)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Convert dependency signals
  std::vector<core::Signal*> dep_signal_list(num_dep_signals);
  if (num_dep_signals > 0) {
    for (size_t i = 0; i < num_dep_signals; ++i) {
      core::Signal* dep_signal_obj = core::Signal::Convert(dep_signals[i]);
      IS_VALID(dep_signal_obj);
      dep_signal_list[i] = dep_signal_obj;
    }
  }

  bool rev_copy_dir = core::Runtime::runtime_singleton_->flag().rev_copy_dir();

  // Validate all ops, keeping caller order so fail_index can name where submission stopped.
  struct PendingOp {
    core::Agent* copy_agent;
    core::AmdMemoryCopyOpInternal op;
    uint32_t index;
  };
  std::vector<PendingOp> pending;
  pending.reserve(num_copy_ops);

  for (uint32_t i = 0; i < num_copy_ops; ++i) {
    const hsa_amd_memory_copy_op_v2_t& op = copy_ops[i];

    if (op.version != HSA_AMD_MEMORY_COPY_OP_V2_VERSION)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    core::Signal* sig = core::Signal::Convert(op.completion_signal);
    IS_VALID(sig);

    IS_BAD_PTR(op.src);

    core::Agent* src_agent = core::Agent::Convert(op.src_agent);
    IS_VALID(src_agent);

    if (op.type > HSA_AMD_MEMORY_COPY_OP_RECT) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    for (const auto& r : op.reserved1) {
      if (r != 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    const bool is_indirect =
        (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC ||
         op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST ||
         op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST);

    // Validate wait parameters (orthogonal to type).
    if (op.wait.reserved != 0)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.wait.function > HSA_AMD_MEMORY_COPY_WAIT_GT)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.wait.scope > HSA_FENCE_SCOPE_SYSTEM)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.wait.function != HSA_AMD_MEMORY_COPY_WAIT_ALWAYS &&
        (op.wait.addr == nullptr || !IsMultipleOf(op.wait.addr, sizeof(uint64_t))))
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.wait.function == HSA_AMD_MEMORY_COPY_WAIT_ALWAYS) {
      if (op.wait.addr != nullptr || op.wait.value != 0 || op.wait.mask != 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      if (!is_indirect && op.wait.scope != 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    // Validate signal parameters (orthogonal to type).
    if (op.signal.reserved != 0)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.signal.operation > HSA_AMD_MEMORY_COPY_SIGNAL_SUB)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.signal.scope > HSA_FENCE_SCOPE_SYSTEM)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.signal.operation != HSA_AMD_MEMORY_COPY_SIGNAL_NONE &&
        (op.signal.addr == nullptr || !IsMultipleOf(op.signal.addr, sizeof(uint64_t))))
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (op.signal.operation == HSA_AMD_MEMORY_COPY_SIGNAL_NONE) {
      if (op.signal.addr != nullptr || op.signal.data != 0 || op.signal.scope != 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    // Per-type field validation. Bounds use the v2 ceilings (num_entries is
    // size_t here), not the v1 uint16_t-derived literals.
    core::Agent* dst_agent = nullptr;
    switch (op.type) {
    case HSA_AMD_MEMORY_COPY_OP_LINEAR:
      if (op.num_entries > 0) {
        // Multi-linear: arrays of src/dst/size, one signal for all entries.
        if (op.src_list == nullptr || op.dst_list == nullptr ||
            op.dst_agent_list == nullptr || op.size_list == nullptr ||
            op.num_entries > HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES || op.reserved0 != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        for (size_t d = 0; d < op.num_entries; ++d) {
          IS_BAD_PTR(op.src_list[d]);
          IS_BAD_PTR(op.dst_list[d]);
          core::Agent* da = core::Agent::Convert(op.dst_agent_list[d]);
          IS_VALID(da);
          if (src_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice &&
              da->device_type() != core::Agent::DeviceType::kAmdGpuDevice)
            return HSA_STATUS_ERROR_INVALID_AGENT;
          if (op.size_list[d] == 0)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        }
      } else {
        // Single linear copy.
        IS_BAD_PTR(op.dst);
        dst_agent = core::Agent::Convert(op.dst_agent);
        IS_VALID(dst_agent);
        if (op.size == 0 || op.unused_size != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      break;
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC:
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST:
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST:
      if (op.num_entries > 0) {
        // Multi-entry: `op.num_entries` indirect transfers, each with its
        // own pointer-to-pointer slot in `op.src_list` / `op.dst_list`.
        if (op.src_list == nullptr || op.dst_list == nullptr ||
            op.dst_agent_list == nullptr || op.size_list == nullptr ||
            op.num_entries > HSA_AMD_MEMORY_COPY_OP_V2_MAX_INDIRECT_ENTRIES ||
            op.reserved0 != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        for (size_t d = 0; d < op.num_entries; ++d) {
          IS_BAD_PTR(op.src_list[d]);
          IS_BAD_PTR(op.dst_list[d]);
          core::Agent* da = core::Agent::Convert(op.dst_agent_list[d]);
          IS_VALID(da);
          if (op.size_list[d] == 0)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        }
      } else {
        // Scalar form: a single indirect transfer using the scalar fields.
        // `op.src` / `op.dst` are still the pointer-to-pointer slot(s) in
        // the direction(s) selected by op.type.
        IS_BAD_PTR(op.src);
        IS_BAD_PTR(op.dst);
        dst_agent = core::Agent::Convert(op.dst_agent);
        IS_VALID(dst_agent);
        if (op.size == 0 || op.unused_size != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      break;
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST:
      // Destination count keeps the v1 bound: at most what a uint16_t
      // num_entries could express. Zero transfer size is rejected for the
      // same reason as v1: engine routes do not agree on it.
      if (op.dst_list == nullptr || op.dst_agent_list == nullptr ||
          op.num_entries == 0 || op.num_entries > std::numeric_limits<uint16_t>::max() ||
          op.unused_size != 0 || op.size == 0)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      for (size_t d = 0; d < op.num_entries; ++d) {
        IS_BAD_PTR(op.dst_list[d]);
        core::Agent* da = core::Agent::Convert(op.dst_agent_list[d]);
        IS_VALID(da);
      }
      break;
    case HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP:
      if (op.num_entries > 0) {
        if (op.src_list == nullptr || op.dst_list == nullptr ||
            op.dst_agent_list == nullptr || op.size_list == nullptr ||
            op.num_entries > HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES || op.reserved0 != 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        for (size_t d = 0; d < op.num_entries; ++d) {
          IS_BAD_PTR(op.src_list[d]);
          IS_BAD_PTR(op.dst_list[d]);
          core::Agent* da = core::Agent::Convert(op.dst_agent_list[d]);
          IS_VALID(da);
          if (op.size_list[d] == 0)
            return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        }
      } else {
        IS_BAD_PTR(op.dst);
        dst_agent = core::Agent::Convert(op.dst_agent);
        IS_VALID(dst_agent);
        if (op.src_size == 0 || op.dst_size == 0)
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      break;
    case HSA_AMD_MEMORY_COPY_OP_RECT:
      // The SDMA rect path counts rects in 16 bits, so RECT keeps the v1 bound.
      if (op.num_entries == 0 || op.num_entries > std::numeric_limits<uint16_t>::max() ||
          op.rect_src == nullptr || op.rect_dst == nullptr ||
          op.range_list == nullptr || op.dst_agent_list == nullptr || op.reserved0 != 0) {
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      for (size_t index = 0; index < op.num_entries; ++index) {
        IS_BAD_PTR(op.rect_src[index].pitched_ptr.base);
        IS_BAD_PTR(op.rect_dst[index].pitched_ptr.base);
        core::Agent* entry_dst_agent = core::Agent::Convert(op.dst_agent_list[index]);
        IS_VALID(entry_dst_agent);
        if (src_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice &&
            entry_dst_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice) {
          return HSA_STATUS_ERROR_INVALID_AGENT;
        }
        const hsa_dim3_t& range = op.range_list[index];
        if (range.x == 0 || range.y == 0 || range.z == 0) {
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
        }
        // The agent-independent geometry SubmitCopyRectCommand enforces, checked
        // here so a bad rect is rejected before any op of the batch is queued.
        const hsa_pitched_ptr_t& rs = op.rect_src[index].pitched_ptr;
        const hsa_pitched_ptr_t& rd = op.rect_dst[index].pitched_ptr;
        const hsa_dim3_t& so = op.rect_src[index].offset;
        const hsa_dim3_t& dof = op.rect_dst[index].offset;
        if (reinterpret_cast<uintptr_t>(rs.base) % 4 != 0 ||
            reinterpret_cast<uintptr_t>(rd.base) % 4 != 0 || rs.pitch % 4 != 0 ||
            rd.pitch % 4 != 0 || rs.slice % 4 != 0 || rd.slice % 4 != 0 ||
            uint64_t(so.x) + range.x > rs.pitch || uint64_t(dof.x) + range.x > rd.pitch ||
            (rs.slice != 0 && uint64_t(so.y) + range.y > rs.slice / rs.pitch) ||
            (rd.slice != 0 && uint64_t(dof.y) + range.y > rd.slice / rd.pitch) ||
            (range.z > 1 && (rs.slice == 0 || rd.slice == 0)))
          return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      }
      break;
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    const bool is_multi =
        (op.num_entries > 0);

    // Every op is queued unconditionally; dropping one would return success
    // with its completion signal still pending.
    core::Agent* copy_agent = nullptr;
    // Multi-entry dst_agent_list ops have no scalar dst_agent to fall back
    // on, so copy_agent resolves from src_agent or dst_agent_list[0].
    const bool is_swap =
        (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP);

    if (op.type == HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST) {
      if (src_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice)
        return HSA_STATUS_ERROR_INVALID_AGENT;
      copy_agent = src_agent;
    } else if (is_multi && !is_swap && !is_indirect) {
      if (src_agent->device_type() == core::Agent::DeviceType::kAmdGpuDevice) {
        // D2D or D2H: use src GPU as the copy engine.
        copy_agent = src_agent;
      } else {
        // H2D: every destination was validated as a GPU; route through the first one.
        copy_agent = core::Agent::Convert(op.dst_agent_list[0]);
      }
    } else if (is_multi && (is_swap || is_indirect)) {
      const bool src_gpu =
          (src_agent->device_type() == core::Agent::DeviceType::kAmdGpuDevice);
      copy_agent = src_gpu ? src_agent
                           : core::Agent::Convert(op.dst_agent_list[0]);
    } else {
      core::Agent* eff_dst = rev_copy_dir ? src_agent : dst_agent;
      core::Agent* eff_src = rev_copy_dir ? dst_agent : src_agent;
      const bool src_gpu =
          (eff_src->device_type() == core::Agent::DeviceType::kAmdGpuDevice);
      copy_agent = src_gpu ? eff_src : eff_dst;
    }

    if (copy_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice)
      return HSA_STATUS_ERROR_INVALID_AGENT;

    if (!SwapOperandsAligned(copy_agent, op))
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    pending.push_back({copy_agent, ToInternalOp(op), i});
  }

  // Submit in caller order and stop at the first non-success status from
  // DmaCopyBatch, reporting that index as fail_index.
  // Per-agent op position, so engine rotation matches one v1 DmaCopyBatch call.
  std::map<core::Agent*, uint32_t> agent_op_index;
  // Ops behind a dependency or a wait must not wait on ring space their own POLL or barrier holds.
  bool gated = num_dep_signals > 0;
  for (const PendingOp& p : pending)
    gated = gated || p.op.wait.function != HSA_AMD_MEMORY_COPY_WAIT_ALWAYS;
  AMD::SdmaRingBudget ring_budget(gated);
  AMD::BlitQueueBudget blit_budget(gated);
  if (gated) {
    // Mirror v1: plan every pending op per agent, in the same per-agent order
    // DmaCopyBatch below submits them in, then reserve once before any op is
    // queued. Nothing is queued yet, so a refusal here leaves fail_index
    // untouched, like a validation error.
    std::map<core::Agent*, std::vector<core::AmdMemoryCopyOpInternal>> agent_plan_batches;
    for (const PendingOp& p : pending) agent_plan_batches[p.copy_agent].push_back(p.op);
    for (auto& [copy_agent, ops] : agent_plan_batches) {
      hsa_status_t status = copy_agent->PlanDmaCopyBatch(
          ops.data(), static_cast<uint32_t>(ops.size()), dep_signal_list);
      if (status != HSA_STATUS_SUCCESS) return status;
    }
    hsa_status_t status = blit_budget.Reserve();
    if (status != HSA_STATUS_SUCCESS) return status;
  }
  for (const PendingOp& p : pending) {
    hsa_status_t status;
    try {
      status = p.copy_agent->DmaCopyBatch(&p.op, 1, dep_signal_list,
                                          agent_op_index[p.copy_agent]++);
    } catch (...) {
      // Earlier entries may already be queued: report where submission
      // stopped before the outer CATCH converts the exception to a status.
      if (fail_index != nullptr) *fail_index = p.index;
      throw;
    }
    if (status != HSA_STATUS_SUCCESS) {
      if (fail_index != nullptr) *fail_index = p.index;
      return status;
    }
  }

  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_memory_copy_engine_status(hsa_agent_t dst_agent_handle,
                                               hsa_agent_t src_agent_handle,
                                               uint32_t *engine_ids_mask) {
  core::Agent* dst_agent = core::Agent::Convert(dst_agent_handle);
  IS_VALID(dst_agent);

  core::Agent* src_agent = core::Agent::Convert(src_agent_handle);
  IS_VALID(src_agent);

  return core::Runtime::runtime_singleton_->CopyMemoryStatus(dst_agent, src_agent,
                                                             engine_ids_mask);
}

hsa_status_t hsa_amd_memory_get_preferred_copy_engine(hsa_agent_t dst_agent_handle,
                                                      hsa_agent_t src_agent_handle,
                                                      uint32_t* recommended_ids_mask) {
  core::Agent* dst_agent = core::Agent::Convert(dst_agent_handle);
  IS_VALID(dst_agent);

  core::Agent* src_agent = core::Agent::Convert(src_agent_handle);
  IS_VALID(src_agent);

  return core::Runtime::runtime_singleton_->GetPreferredEngine(dst_agent, src_agent,
                                                               recommended_ids_mask);
}

hsa_status_t hsa_amd_memory_async_copy_rect(
    const hsa_pitched_ptr_t* dst, const hsa_dim3_t* dst_offset, const hsa_pitched_ptr_t* src,
    const hsa_dim3_t* src_offset, const hsa_dim3_t* range, hsa_agent_t copy_agent,
    hsa_amd_copy_direction_t dir, uint32_t num_dep_signals, const hsa_signal_t* dep_signals,
    hsa_signal_t completion_signal) {
  TRY;
  if (dst == nullptr || src == nullptr || dst_offset == nullptr || src_offset == nullptr ||
      range == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if ((num_dep_signals == 0 && dep_signals != NULL) ||
      (num_dep_signals > 0 && dep_signals == NULL)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if (dir == hsaHostToHost) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  core::Agent* base_agent = core::Agent::Convert(copy_agent);
  IS_VALID(base_agent);
  if (base_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice)
    return HSA_STATUS_ERROR_INVALID_AGENT;
  AMD::GpuAgent* agent = static_cast<AMD::GpuAgent*>(base_agent);

  std::vector<core::Signal*> dep_signal_list(num_dep_signals);
  if (num_dep_signals > 0) {
    for (size_t i = 0; i < num_dep_signals; ++i) {
      core::Signal* dep_signal_obj = core::Signal::Convert(dep_signals[i]);
      IS_VALID(dep_signal_obj);
      dep_signal_list[i] = dep_signal_obj;
    }
  }

  core::Signal* out_signal_obj = core::Signal::Convert(completion_signal);
  IS_VALID(out_signal_obj);

  if ((range->x != 0) && (range->y != 0) && (range->z != 0)) {
    const hsa_amd_memory_copy_rect_ptr_t rect_src = {*src, *src_offset};
    const hsa_amd_memory_copy_rect_ptr_t rect_dst = {*dst, *dst_offset};
    return agent->DmaCopyRect(&rect_src, &rect_dst, range, 1, dir, dep_signal_list,
                              *out_signal_obj);
  }

  return HSA_STATUS_SUCCESS;
  CATCH;
}


hsa_status_t hsa_amd_profiling_set_profiler_enabled(hsa_queue_t* queue, int enable) {
  TRY;
  IS_OPEN();

  core::Queue* cmd_queue = core::Queue::Convert(queue);
  IS_VALID(cmd_queue);

  cmd_queue->SetProfiling(enable);

  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_profiling_async_copy_enable(bool enable) {
  TRY;
  IS_OPEN();

  hsa_status_t ret = HSA_STATUS_SUCCESS;
  for (core::Agent* agent : core::Runtime::runtime_singleton_->gpu_agents()) {
    hsa_status_t err = agent->profiling_enabled(enable);
    if (err != HSA_STATUS_SUCCESS) ret = err;
  }

  for (core::Agent* agent : core::Runtime::runtime_singleton_->cpu_agents()) {
    hsa_status_t err = agent->profiling_enabled(enable);
    if (err != HSA_STATUS_SUCCESS) ret = err;
  }
  return ret;

  CATCH;
}

hsa_status_t hsa_amd_agent_preload(hsa_agent_t agent, uint64_t flags) {
  TRY;
  IS_OPEN();

  core::Agent* agent_ptr = core::Agent::Convert(agent);
  IS_VALID(agent_ptr);

  if (agent_ptr->device_type() != core::Agent::kAmdGpuDevice) {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  AMD::GpuAgent* gpu_agent = static_cast<AMD::GpuAgent*>(agent_ptr);
  return gpu_agent->Preload(flags);

  CATCH;
}

hsa_status_t hsa_amd_profiling_get_dispatch_time(
    hsa_agent_t agent_handle, hsa_signal_t hsa_signal,
    hsa_amd_profiling_dispatch_time_t* time) {
  TRY;
  IS_OPEN();

  IS_BAD_PTR(time);

  core::Agent* agent = core::Agent::Convert(agent_handle);

  IS_VALID(agent);

  core::Signal* signal = core::Signal::Convert(hsa_signal);

  IS_VALID(signal);

  if (agent->device_type() != core::Agent::kAmdGpuDevice) {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  AMD::GpuAgentInt* gpu_agent = static_cast<AMD::GpuAgentInt*>(agent);

  // Translate timestamp from GPU to system domain.
  gpu_agent->TranslateTime(signal, *time);

  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_profiling_get_async_copy_time(
    hsa_signal_t hsa_signal, hsa_amd_profiling_async_copy_time_t* time) {
  TRY;
  IS_OPEN();

  IS_BAD_PTR(time);

  core::Signal* signal = core::Signal::Convert(hsa_signal);

  IS_VALID(signal);

  core::Agent* agent = signal->async_copy_agent();

  if (agent == nullptr) {
    return HSA_STATUS_ERROR;
  }

  if (agent->device_type() == core::Agent::DeviceType::kAmdGpuDevice) {
    // Translate timestamp from GPU to system domain.
    static_cast<AMD::GpuAgentInt*>(agent)->TranslateTime(signal, *time);
    return HSA_STATUS_SUCCESS;
  }

  // The timestamp is already in system domain.
  time->start = signal->signal_.start_ts;
  time->end = signal->signal_.end_ts;
  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_profiling_convert_tick_to_system_domain(hsa_agent_t agent_handle,
                                                             uint64_t agent_tick,
                                                             uint64_t* system_tick) {
  TRY;
  IS_OPEN();

  IS_BAD_PTR(system_tick);

  core::Agent* agent = core::Agent::Convert(agent_handle);

  IS_VALID(agent);

  if (agent->device_type() != core::Agent::kAmdGpuDevice) {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  AMD::GpuAgentInt* gpu_agent = static_cast<AMD::GpuAgentInt*>(agent);

  *system_tick = gpu_agent->TranslateTime(agent_tick);

  return HSA_STATUS_SUCCESS;
  CATCH;
}

// Interrupt signals are used only when interrupt waits are enabled and a CPU agent may wait.
static hsa_status_t SelectInterruptSignal(uint32_t num_consumers, const hsa_agent_t* consumers,
                                          uint64_t attributes, bool* use_interrupt) {
  struct AgentHandleCompare {
    bool operator()(const hsa_agent_t& lhs, const hsa_agent_t& rhs) const {
      return lhs.handle < rhs.handle;
    }
  };

  bool use_default = (attributes & HSA_AMD_SIGNAL_IPC) ||
      (attributes & HSA_AMD_SIGNAL_AMD_GPU_ONLY) || (!core::g_use_interrupt_wait);

  // A duplicated consumer list is invalid even when the signal will not be an
  // interrupt signal (WSL, HSA_ENABLE_INTERRUPT=0, IPC, or GPU-only).
  if (num_consumers != 0) {
    IS_BAD_PTR(consumers);

    std::set<hsa_agent_t, AgentHandleCompare> consumer_set(consumers, consumers + num_consumers);
    if (consumer_set.size() != num_consumers) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    // An interrupt signal is only useful if some consumer is a CPU.
    if (!use_default) {
      use_default = true;
      for (const core::Agent* cpu_agent : core::Runtime::runtime_singleton_->cpu_agents()) {
        use_default &= (consumer_set.find(cpu_agent->public_handle()) == consumer_set.end());
      }
    }
  }

  *use_interrupt = !use_default;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t hsa_amd_signal_create(hsa_signal_value_t initial_value, uint32_t num_consumers,
                                   const hsa_agent_t* consumers, uint64_t attributes,
                                   hsa_signal_t* hsa_signal) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(hsa_signal);

  const bool enable_ipc = attributes & HSA_AMD_SIGNAL_IPC;

  bool use_interrupt;
  hsa_status_t status =
      SelectInterruptSignal(num_consumers, consumers, attributes, &use_interrupt);
  if (status != HSA_STATUS_SUCCESS) return status;

  core::Signal* ret;
  if (use_interrupt) {
    ret = new core::InterruptSignal(initial_value);
  } else {
    ret = new core::DefaultSignal(initial_value, enable_ipc);
  }

  if (ret == nullptr)
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  *hsa_signal = core::Signal::Convert(ret);
  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_signal_batch_create(uint32_t count,
                                         const hsa_signal_value_t* initial_values,
                                         uint32_t num_consumers, const hsa_agent_t* consumers,
                                         uint64_t attributes, hsa_amd_memory_pool_t pool,
                                         hsa_amd_signal_batch_t* batch, hsa_signal_t* signals) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(initial_values);
  IS_BAD_PTR(batch);
  IS_BAD_PTR(signals);

  if ((count == 0) || (attributes & HSA_AMD_SIGNAL_IPC)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  const hsa_region_t region_handle = {pool.handle};
  const core::MemoryRegion* region = core::MemoryRegion::Convert(region_handle);
  if ((region == nullptr) || !region->IsValid()) {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_INVALID_MEMORY_POOL);
  }
  const uint32_t owner_type = region->owner()->device_type();
  const bool device_pool = (owner_type == core::Agent::DeviceType::kAmdGpuDevice);
  if ((!device_pool && (owner_type != core::Agent::DeviceType::kAmdCpuDevice)) ||
      !static_cast<const AMD::MemoryRegion*>(region)->SignalCapable()) {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_INVALID_MEMORY_POOL);
  }

  const auto* owner_gpu =
      device_pool ? static_cast<const AMD::GpuAgent*>(region->owner()) : nullptr;
  const bool host_access_via_hdp = device_pool && owner_gpu->PcieStoresNeedFlush();
  // The host reaches a discrete GPU's memory across PCIe or XGMI, uncached, whether or not its
  // stores need an HDP flush. An APU's device pool is in memory the host shares and caches.
  const bool host_access_across_link = device_pool && !owner_gpu->properties().Integrated;
  // Over coherent XGMI the host maps device memory write-back
  const bool host_caches_arena = host_access_across_link && owner_gpu->HostAtomicsSupported();

  bool use_interrupt;
  hsa_status_t status =
      SelectInterruptSignal(num_consumers, consumers, attributes, &use_interrupt);
  if (status != HSA_STATUS_SUCCESS) return status;

  // Device memory is only mapped for its owner; the host and every consumer need it too.
  std::vector<hsa_agent_t> access_agents;
  if (device_pool) {
    for (core::Agent* cpu_agent : core::Runtime::runtime_singleton_->cpu_agents())
      access_agents.push_back(cpu_agent->public_handle());
    if (num_consumers == 0) {
      for (core::Agent* gpu_agent : core::Runtime::runtime_singleton_->gpu_agents())
        access_agents.push_back(gpu_agent->public_handle());
    } else {
      access_agents.insert(access_agents.end(), consumers, consumers + num_consumers);
    }
  }

  const bool uncached = device_pool && (attributes & HSA_AMD_SIGNAL_UNCACHED);
  core::SignalBatch* signal_batch;
  status = core::SignalBatch::Create(count, initial_values, use_interrupt, region, access_agents,
                                     host_access_via_hdp, host_access_across_link,
                                     host_caches_arena, uncached, &signal_batch, signals);
  if (status != HSA_STATUS_SUCCESS) return status;

  *batch = core::SignalBatch::Convert(signal_batch);
  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_signal_batch_destroy(hsa_amd_signal_batch_t batch) {
  TRY;
  IS_OPEN();

  core::SignalBatch* signal_batch = core::SignalBatch::Convert(batch);
  if ((signal_batch == nullptr) || !signal_batch->IsValid()) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  signal_batch->ReleaseHandle();
  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_signal_value_pointer(hsa_signal_t hsa_signal,
                                          volatile hsa_signal_value_t** value_ptr) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(value_ptr);
  core::Signal* signal = core::Signal::Convert(hsa_signal);
  IS_VALID(signal);

  if(!core::BusyWaitSignal::IsType(signal))
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  *value_ptr = (volatile hsa_signal_value_t*)&signal->signal_.value;
  return HSA_STATUS_SUCCESS;

  CATCH;
}

uint32_t hsa_amd_signal_wait_all(uint32_t signal_count, hsa_signal_t* hsa_signals,
                                 hsa_signal_condition_t* conds, hsa_signal_value_t* values,
                                 uint64_t timeout_hint, hsa_wait_state_t wait_hint,
                                 hsa_signal_value_t* satisfying_values) {
  TRY;
  if (!core::Runtime::runtime_singleton_->IsOpen()) {
    throw AMD::hsa_exception(HSA_STATUS_ERROR_NOT_INITIALIZED, "hsa_amd_signal_wait_all called while not initialized");
  }

  // Treat NULL and invalid signals as already satisfied their condition and skip them
  std::vector<hsa_signal_t> valid_signals;
  std::vector<uint32_t> valid_signal_ids;
  std::vector<hsa_signal_condition_t> valid_conds;
  std::vector<hsa_signal_value_t> valid_values;
  for (uint32_t i = 0; i < signal_count; i++){
    if (core::Signal::IsValidHandle(hsa_signals[i])) {
      valid_signals.emplace_back(hsa_signals[i]);
      valid_signal_ids.emplace_back(i);
      valid_conds.emplace_back(conds[i]);
      valid_values.emplace_back(values[i]);
    }
  }

  // Return if there's no valid signal to wait on
  if (valid_signals.empty()){
    if (satisfying_values) {
      // Set 0 as satisfying value for NULL and invalid signals
      std::fill(satisfying_values, satisfying_values + signal_count, 0);
    }
    return uint32_t(0);
  }

  uint32_t valid_signal_count = valid_signals.size();

  std::vector<hsa_signal_value_t> satisfying_values_vec(valid_signal_count);
  uint32_t first_satisfying_signal_idx =
      core::Signal::WaitMultiple(valid_signal_count, valid_signals.data(), valid_conds.data(),
                                 valid_values.data(), timeout_hint, wait_hint, satisfying_values_vec, true);

  // Note: on timeout (or if a signal became invalid mid-wait), WaitMultiple() returns
  // uint32_t(-1) and satisfying_values_vec is only partially filled -- entries for
  // signals whose condition was never met remain at their zero-initialized value and do
  // not represent a real satisfying value. satisfying_values is still populated below in
  // that case; callers must check the return value before treating its contents as
  // meaningful.
  if (satisfying_values) {
    // Set 0 as satisfying value for NULL and invalid signals
    std::vector<hsa_signal_value_t> satisfying_values_vec_result(signal_count, 0);
    for (uint32_t i = 0; i < valid_signal_count; i++){
      satisfying_values_vec_result[valid_signal_ids[i]] = satisfying_values_vec[i];
    }
    std::copy(satisfying_values_vec_result.begin(), satisfying_values_vec_result.end(), satisfying_values);
  }

  return first_satisfying_signal_idx;
  CATCHRET(uint32_t);
}

uint32_t hsa_amd_signal_wait_any(uint32_t signal_count, hsa_signal_t* hsa_signals,
                                 hsa_signal_condition_t* conds, hsa_signal_value_t* values,
                                 uint64_t timeout_hint, hsa_wait_state_t wait_hint,
                                 hsa_signal_value_t* satisfying_value) {
  TRY;
  if (!core::Runtime::runtime_singleton_->IsOpen()) {
    throw AMD::hsa_exception(HSA_STATUS_ERROR_NOT_INITIALIZED, "hsa_amd_signal_wait_any called while not initialized");
  }

  // Ignore NULL and invalid signals
  std::vector<hsa_signal_t> valid_signals;
  std::vector<uint32_t> valid_signal_ids;
  std::vector<hsa_signal_condition_t> valid_conds;
  std::vector<hsa_signal_value_t> valid_values;
  for (uint32_t i = 0; i < signal_count; i++){
    if (core::Signal::IsValidHandle(hsa_signals[i])) {
      valid_signals.emplace_back(hsa_signals[i]);
      valid_signal_ids.emplace_back(i);
      valid_conds.emplace_back(conds[i]);
      valid_values.emplace_back(values[i]);
    }
  }

  // Return if there's no valid signal to wait on
  // satisfying_value is ignored
  if (valid_signals.empty()){
    return std::numeric_limits<uint32_t>::max();
  }

  // For wait-any, WaitMultiple() only ever writes the satisfying value to slot 0.
  std::vector<hsa_signal_value_t> satisfying_value_vec(1);
  uint32_t local_satisfying_signal_idx =
      core::Signal::WaitMultiple(valid_signals.size(), valid_signals.data(), valid_conds.data(),
                                 valid_values.data(), timeout_hint, wait_hint, satisfying_value_vec, false);

  // WaitMultiple() returns uint32_t(-1) on timeout (or if a signal became invalid mid-wait);
  // there is no local index to read a satisfying value from or map back to the caller's
  // original signal array position in that case.
  if (local_satisfying_signal_idx == uint32_t(-1)) {
    return local_satisfying_signal_idx;
  }

  if (satisfying_value) *satisfying_value = satisfying_value_vec.at(0);

  //  Map back the index: the INDEX returned to the caller is in the caller's ORIGINAL
  //  signal array position, via valid_signal_ids.
  uint32_t satisfying_signal_idx = valid_signal_ids[local_satisfying_signal_idx];

  return satisfying_signal_idx;
  CATCHRET(uint32_t);
}

hsa_status_t hsa_amd_signal_get_event_id(hsa_signal_t hsa_signal, uint32_t *event_id) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(event_id);
  core::Signal* signal = core::Signal::Convert(hsa_signal);
  IS_VALID(signal);

  return core::Runtime::runtime_singleton_->GetSignalEventId(hsa_signal, event_id);
  CATCH;
}


hsa_status_t hsa_amd_signal_async_handler(hsa_signal_t hsa_signal, hsa_signal_condition_t cond,
                                          hsa_signal_value_t value, hsa_amd_signal_handler handler,
                                          void* arg) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(handler);

  core::Signal* signal = core::Signal::Convert(hsa_signal);
  IS_VALID(signal);

  if ((core::g_use_interrupt_wait && (!core::InterruptSignal::IsType(signal)) &&
      !core::IPCSignal::IsType(signal)))
    return HSA_STATUS_ERROR_INVALID_SIGNAL;
  return core::Runtime::runtime_singleton_->SetAsyncSignalHandler(
      hsa_signal, cond, value, handler, arg);
  CATCH;
}

hsa_status_t hsa_amd_async_function(void (*callback)(void* arg), void* arg) {
  TRY;
  IS_OPEN();

  IS_BAD_PTR(callback);
  static const hsa_signal_t null_signal = {0};
  return core::Runtime::runtime_singleton_->SetAsyncSignalHandler(
      null_signal, HSA_SIGNAL_CONDITION_EQ, 0, (hsa_amd_signal_handler)callback,
      arg);
  CATCH;
}

hsa_status_t hsa_amd_queue_cu_set_mask(const hsa_queue_t* queue, uint32_t num_cu_mask_count,
                                       const uint32_t* cu_mask) {
  TRY;
  IS_OPEN();

  core::Queue* cmd_queue = core::Queue::Convert(queue);
  IS_VALID(cmd_queue);

  // Check if this a counted queue; NACK if it is
  if (cmd_queue->is_counted_queue) return HSA_STATUS_ERROR_INVALID_QUEUE;

  if (num_cu_mask_count != 0) IS_BAD_PTR(cu_mask);
  if (num_cu_mask_count % 32 != 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  return cmd_queue->SetCUMasking(num_cu_mask_count, cu_mask);
  CATCH;
}

hsa_status_t hsa_amd_queue_cu_get_mask(const hsa_queue_t* queue, uint32_t num_cu_mask_count,
                                       uint32_t* cu_mask) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(cu_mask);

  core::Queue* cmd_queue = core::Queue::Convert(queue);
  IS_VALID(cmd_queue);
  if ((num_cu_mask_count == 0) || (num_cu_mask_count % 32 != 0))
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  return cmd_queue->GetCUMasking(num_cu_mask_count, cu_mask);
  CATCH;
}

hsa_status_t hsa_amd_memory_lock(void* host_ptr, size_t size,
                                 hsa_agent_t* agents, int num_agent,
                                 void** agent_ptr) {
  TRY;
  IS_OPEN();

  if (size == 0 || host_ptr == nullptr || agent_ptr == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  *agent_ptr = nullptr;

  if ((agents != nullptr && num_agent == 0) || (agents == nullptr && num_agent != 0)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Check for APU
  if (core::Runtime::runtime_singleton_->system_regions_coarse().size() == 0) {
    assert(core::Runtime::runtime_singleton_->system_regions_fine()[0]->full_profile() &&
           "Missing coarse grain host memory on dGPU system.");
    *agent_ptr = host_ptr;
    return HSA_STATUS_SUCCESS;
  }

  const AMD::MemoryRegion* system_region = static_cast<const AMD::MemoryRegion*>(
      core::Runtime::runtime_singleton_->system_regions_coarse()[0].get());

  return system_region->Lock(num_agent, agents, host_ptr, size, 0, agent_ptr);
  CATCH;
}

hsa_status_t hsa_amd_memory_lock_to_pool(void* host_ptr, size_t size, hsa_agent_t* agents,
                                         int num_agent, hsa_amd_memory_pool_t pool, uint32_t flags,
                                         void** agent_ptr) {
  TRY;
  IS_OPEN();

  if (size == 0 || host_ptr == nullptr || agent_ptr == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  *agent_ptr = nullptr;

  if ((agents != nullptr && num_agent == 0) || (agents == nullptr && num_agent != 0)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  hsa_region_t region = {pool.handle};
  const AMD::MemoryRegion* mem_region = AMD::MemoryRegion::Convert(region);
  if (mem_region == nullptr) {
    return (hsa_status_t)HSA_STATUS_ERROR_INVALID_MEMORY_POOL;
  }
  if (mem_region->owner()->device_type() != core::Agent::kAmdCpuDevice)
    return (hsa_status_t)HSA_STATUS_ERROR_INVALID_MEMORY_POOL;

  return mem_region->Lock(num_agent, agents, host_ptr, size, flags, agent_ptr);
  CATCH;
}

hsa_status_t hsa_amd_memory_unlock(void* host_ptr) {
  TRY;
  IS_OPEN();

  const AMD::MemoryRegion* system_region =
      reinterpret_cast<const AMD::MemoryRegion*>(
          core::Runtime::runtime_singleton_->system_regions_fine()[0].get());

  return system_region->Unlock(host_ptr);
  CATCH;
}

hsa_status_t hsa_amd_memory_pool_get_info(hsa_amd_memory_pool_t memory_pool,
                                          hsa_amd_memory_pool_info_t attribute, void* value) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(value);

  hsa_region_t region = {memory_pool.handle};
  const AMD::MemoryRegion* mem_region = AMD::MemoryRegion::Convert(region);
  if (mem_region == NULL) {
    return (hsa_status_t)HSA_STATUS_ERROR_INVALID_MEMORY_POOL;
  }

  return mem_region->GetPoolInfo(attribute, value);
  CATCH;
}

hsa_status_t hsa_amd_agent_iterate_memory_pools(
    hsa_agent_t agent_handle,
    hsa_status_t (*callback)(hsa_amd_memory_pool_t memory_pool, void* data),
    void* data) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(callback);
  const core::Agent* agent = core::Agent::Convert(agent_handle);
  IS_VALID(agent);

  switch (agent->device_type()) {
  case core::Agent::kAmdCpuDevice:
    return reinterpret_cast<const AMD::CpuAgent *>(agent)->VisitRegion(
        false,
        reinterpret_cast<hsa_status_t (*)(hsa_region_t memory_pool,
                                          void *data)>(callback),
        data);
#if defined(__linux__)
  case core::Agent::kAmdAieDevice:
    return reinterpret_cast<const AMD::AieAgent *>(agent)->VisitRegion(
        false,
        reinterpret_cast<hsa_status_t (*)(hsa_region_t memory_pool,
                                          void *data)>(callback),
        data);
#endif
  case core::Agent::kAmdGpuDevice:
    return reinterpret_cast<const AMD::GpuAgentInt *>(agent)->VisitRegion(
        false,
        reinterpret_cast<hsa_status_t (*)(hsa_region_t memory_pool,
                                          void *data)>(callback),
        data);
  default:
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  CATCH;
}

hsa_status_t hsa_amd_memory_pool_allocate(hsa_amd_memory_pool_t memory_pool, size_t size,
                                          uint32_t flags, void** ptr) {
  TRY;
  IS_OPEN();

  if (size == 0 || ptr == NULL) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  hsa_region_t region = {memory_pool.handle};
  const core::MemoryRegion* mem_region = core::MemoryRegion::Convert(region);

  if (mem_region == NULL || !mem_region->IsValid()) {
    return (hsa_status_t)HSA_STATUS_ERROR_INVALID_MEMORY_POOL;
  }

  MemoryRegion::AllocateFlags alloc_flag =
      core::MemoryRegion::AllocateRestrict | MemoryPoolFlagsToAllocateFlags(flags);

#ifdef SANITIZER_AMDGPU
  if (mem_region->owner()->device_type() == core::Agent::kAmdGpuDevice)
    alloc_flag |= core::MemoryRegion::AllocateAsan;
#endif

  return core::Runtime::runtime_singleton_->AllocateMemory(mem_region, size, alloc_flag, ptr);
  CATCH;
}

hsa_status_t hsa_amd_memory_pool_free(void* ptr) {
  return HSA::hsa_memory_free(ptr);
}

hsa_status_t hsa_amd_agents_allow_access(uint32_t num_agents, const hsa_agent_t* agents,
                                         const uint32_t* flags, const void* ptr) {
  TRY;
  IS_OPEN();

  if (num_agents == 0 || agents == NULL || flags != NULL || ptr == NULL) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  return core::Runtime::runtime_singleton_->AllowAccess(num_agents, agents, ptr);
  CATCH;
}

hsa_status_t hsa_amd_memory_pool_can_migrate(hsa_amd_memory_pool_t src_memory_pool,
                                             hsa_amd_memory_pool_t dst_memory_pool, bool* result) {
  TRY;
  IS_OPEN();

  if (result == NULL) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  hsa_region_t src_region_handle = {src_memory_pool.handle};
  const AMD::MemoryRegion* src_mem_region =
      AMD::MemoryRegion::Convert(src_region_handle);

  if (src_mem_region == NULL || !src_mem_region->IsValid()) {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_INVALID_MEMORY_POOL);
  }

  hsa_region_t dst_region_handle = {dst_memory_pool.handle};
  const AMD::MemoryRegion* dst_mem_region =
      AMD::MemoryRegion::Convert(dst_region_handle);

  if (dst_mem_region == NULL || !dst_mem_region->IsValid()) {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_INVALID_MEMORY_POOL);
  }

  return src_mem_region->CanMigrate(*dst_mem_region, *result);
  CATCH;
}

hsa_status_t hsa_amd_memory_migrate(const void* ptr,
                                    hsa_amd_memory_pool_t memory_pool,
                                    uint32_t flags) {
  TRY;
  IS_OPEN();

  if (ptr == NULL || flags != 0) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  hsa_region_t dst_region_handle = {memory_pool.handle};
  const AMD::MemoryRegion* dst_mem_region =
      AMD::MemoryRegion::Convert(dst_region_handle);

  if (dst_mem_region == NULL || !dst_mem_region->IsValid()) {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_INVALID_MEMORY_POOL);
  }

  return dst_mem_region->Migrate(flags, ptr);
  CATCH;
}

hsa_status_t hsa_amd_agent_memory_pool_get_info(
    hsa_agent_t agent_handle, hsa_amd_memory_pool_t memory_pool,
    hsa_amd_agent_memory_pool_info_t attribute, void* value) {
  TRY;
  IS_OPEN();

  if (value == NULL) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  const core::Agent* agent = core::Agent::Convert(agent_handle);
  IS_VALID(agent);

  hsa_region_t region_handle = {memory_pool.handle};
  const AMD::MemoryRegion* mem_region =
      AMD::MemoryRegion::Convert(region_handle);

  if (mem_region == NULL || !mem_region->IsValid()) {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_INVALID_MEMORY_POOL);
  }

  return mem_region->GetAgentPoolInfo(*agent, attribute, value);
  CATCH;
}

hsa_status_t hsa_amd_interop_map_buffer(uint32_t num_agents, hsa_agent_t* agents,
                                       hsa_handle_t interop_handle, uint32_t flags, size_t* size,
                                       void** ptr, size_t* metadata_size, const void** metadata) {
  return AMD::hsa_amd_interop_map_buffer_with_size(num_agents, agents, interop_handle, flags,
                                               size_t{0},  // size_hint = 0 for legacy API
                                               size, ptr, metadata_size, metadata);
}

hsa_status_t hsa_amd_interop_map_buffer_with_size(uint32_t num_agents, hsa_agent_t* agents,
                                                   hsa_handle_t interop_handle, uint32_t flags,
                                                   size_t size_hint, size_t* size, void** ptr,
                                                   size_t* metadata_size, const void** metadata) {
  static const int tinyArraySize = 8;
  TRY;
  IS_OPEN();
  IS_BAD_PTR(agents);
  IS_BAD_PTR(size);
  IS_BAD_PTR(ptr);
  if (num_agents == 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  core::Agent* short_agents[tinyArraySize];
  core::Agent** core_agents = short_agents;
  if (num_agents > tinyArraySize) {
    core_agents = new core::Agent* [num_agents];
  }

  MAKE_SCOPE_GUARD([&]() {
    if (num_agents > tinyArraySize) delete[] core_agents;
  });

  for (uint32_t i = 0; i < num_agents; i++) {
    core::Agent* device = core::Agent::Convert(agents[i]);
    IS_VALID(device);
    core_agents[i] = device;
  }

  auto ret = core::Runtime::runtime_singleton_->InteropMap(
      num_agents, core_agents, interop_handle, static_cast<hsa_interop_map_flag_t>(flags),
      size_hint, size, ptr, metadata_size, metadata);

  return ret;
  CATCH;
}

hsa_status_t hsa_amd_interop_unmap_buffer(void* ptr) {
  TRY;
  IS_OPEN();
  if (ptr != NULL) core::Runtime::runtime_singleton_->InteropUnmap(ptr);
  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_pointer_info(const void* ptr, hsa_amd_pointer_info_t* info, void* (*alloc)(size_t),
                                  uint32_t* num_accessible, hsa_agent_t** accessible) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(ptr);
  IS_BAD_PTR(info);
  return core::Runtime::runtime_singleton_->PtrInfo(ptr, info, alloc, num_accessible, accessible);
  CATCH;
}

hsa_status_t hsa_amd_pointer_info_set_userdata(const void* ptr, void* userdata) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(ptr);
  return core::Runtime::runtime_singleton_->SetPtrInfoData(ptr, userdata);
  CATCH;
}

hsa_status_t hsa_amd_ipc_memory_create(void* ptr, size_t len, hsa_amd_ipc_memory_t* handle) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(ptr);
  IS_BAD_PTR(handle);
  return core::Runtime::runtime_singleton_->IPCCreate(ptr, len, handle);
  CATCH;
}

hsa_status_t hsa_amd_ipc_memory_attach(const hsa_amd_ipc_memory_t* ipc, size_t len,
                                       uint32_t num_agents, const hsa_agent_t* mapping_agents,
                                       void** mapped_ptr) {
  static const int tinyArraySize = 8;
  TRY;
  IS_OPEN();
  IS_BAD_PTR(mapped_ptr);
  if (num_agents != 0) IS_BAD_PTR(mapping_agents);

  core::Agent** core_agents = nullptr;
  if (num_agents > tinyArraySize)
    core_agents = new core::Agent*[num_agents];
  else
    core_agents = (core::Agent**)alloca(sizeof(core::Agent*) * num_agents);
  MAKE_SCOPE_GUARD([&]() {
    if (num_agents > tinyArraySize) delete[] core_agents;
  });

  for (uint32_t i = 0; i < num_agents; i++) {
    core::Agent* device = core::Agent::Convert(mapping_agents[i]);
    IS_VALID(device);
    core_agents[i] = device;
  }

  return core::Runtime::runtime_singleton_->IPCAttach(ipc, len, num_agents, core_agents,
                                                      mapped_ptr);
  CATCH;
}

hsa_status_t hsa_amd_ipc_memory_detach(void* mapped_ptr) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(mapped_ptr);
  return core::Runtime::runtime_singleton_->IPCDetach(mapped_ptr);
  CATCH;
}

hsa_status_t hsa_amd_ipc_signal_create(hsa_signal_t hsa_signal, hsa_amd_ipc_signal_t* handle) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(handle);
  core::Signal* signal = core::Signal::Convert(hsa_signal);
  IS_VALID(signal);
  core::IPCSignal::CreateHandle(signal, handle);
  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_ipc_signal_attach(const hsa_amd_ipc_signal_t* handle,
                                       hsa_signal_t* hsa_signal) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(handle);
  IS_BAD_PTR(hsa_signal);
  core::Signal* signal = core::IPCSignal::Attach(handle);
  *hsa_signal = core::Signal::Convert(signal);
  return HSA_STATUS_SUCCESS;
  CATCH;
}

// For use by tools only - not in library export table.
hsa_status_t hsa_amd_queue_intercept_create(
    hsa_agent_t agent_handle, uint32_t size, hsa_queue_type32_t type,
    void (*callback)(hsa_status_t status, hsa_queue_t* source, void* data), void* data,
    uint32_t private_segment_size, uint32_t group_segment_size, hsa_queue_t** queue) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(queue);

  // The intercept queue needs at least 3 wrapped-queue slots to guarantee forward
  // progress when draining overflow: one for a data packet, one for a new retry barrier
  // to drain the remainder, and one for a previously inserted retry barrier that has
  // completed but whose slot has not yet been reclaimed (invalidated by StoreRelaxed).
  // See PlanSubmit() in intercept_queue_logic.h for the slot accounting this enables.
  if (size < 3) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  hsa_queue_t* lower_queue;
  hsa_status_t err = HSA::hsa_queue_create(agent_handle, size, type, callback, data,
                                           private_segment_size, group_segment_size, &lower_queue);
  if (err != HSA_STATUS_SUCCESS) return err;
  std::unique_ptr<core::Queue> lowerQueue(core::Queue::Convert(lower_queue));

  std::unique_ptr<core::InterceptQueue> upperQueue(new core::InterceptQueue(std::move(lowerQueue)));

  *queue = core::Queue::Convert(upperQueue.release());
  return HSA_STATUS_SUCCESS;
  CATCH;
}

// For use by tools only - not in library export table.
hsa_status_t hsa_amd_queue_intercept_register(hsa_queue_t* queue,
                                              hsa_amd_queue_intercept_handler callback,
                                              void* user_data) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(callback);
  core::Queue* cmd_queue = core::Queue::Convert(queue);
  IS_VALID(cmd_queue);
  if (!core::InterceptQueue::IsType(cmd_queue)) return HSA_STATUS_ERROR_INVALID_QUEUE;
  core::InterceptQueue* iQueue = static_cast<core::InterceptQueue*>(cmd_queue);
  iQueue->AddInterceptor(callback, user_data);
  return HSA_STATUS_SUCCESS;
  CATCH;
}

// For use by tools only - not in library export table.
hsa_status_t hsa_amd_enable_high_precision_timestamps() {
  TRY;
  IS_OPEN();
  core::Runtime::runtime_singleton_->flag().set_enable_high_precision_timestamps(true);
  return HSA_STATUS_SUCCESS;
  CATCH;
}

hsa_status_t hsa_amd_register_system_event_handler(hsa_amd_system_event_callback_t callback,
                                                   void* data) {
  TRY;
  IS_OPEN();
  return core::Runtime::runtime_singleton_->SetCustomSystemEventHandler(callback, data);
  CATCH;
}

hsa_status_t hsa_amd_queue_set_priority(hsa_queue_t* queue,
                                                hsa_amd_queue_priority_t priority) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(queue);
  core::Queue* cmd_queue = core::Queue::Convert(queue);
  IS_VALID(cmd_queue);

  // Check if this a counted queue; NACK if it is
  if (cmd_queue->is_counted_queue) return HSA_STATUS_ERROR_INVALID_QUEUE;

  // Convert to ROCR internal priority type
  HSA::hsa_amd_queue_priority_internal_t priority_ = static_cast<HSA::hsa_amd_queue_priority_internal_t>(priority);

  return cmd_queue->SetPriority(priority_);
  CATCH;
}

hsa_status_t hsa_amd_register_deallocation_callback(void* ptr,
                                                    hsa_amd_deallocation_callback_t callback,
                                                    void* user_data) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(ptr);
  IS_BAD_PTR(callback);

  // Detect pointer type and route to appropriate mechanism
  hsa_amd_pointer_info_t info{};
  info.size = sizeof(hsa_amd_pointer_info_t);
  hsa_status_t status = ::hsa_amd_pointer_info(ptr, &info, nullptr, nullptr, nullptr);

  if (status == HSA_STATUS_SUCCESS) {
    if (info.type == HSA_EXT_POINTER_TYPE_HSA_VMEM ||
        info.type == HSA_EXT_POINTER_TYPE_RESERVED_ADDR ||
        info.type == HSA_EXT_POINTER_TYPE_SVM) {
      // Route to vmem registry (vmem or reserved addresses)
      hsa_status_t vmem_status = g_vmem_registry.register_dealloc_callback(ptr, callback, user_data);
      if (vmem_status != HSA_STATUS_ERROR_INVALID_ALLOCATION) {
        return vmem_status;
      }
      // Fall through if registry doesn't recognize it
    } else if (info.type == HSA_EXT_POINTER_TYPE_HSA) {
      // Route to traditional mechanism
      return core::Runtime::runtime_singleton_->RegisterReleaseNotifier(ptr, callback, user_data);
    }
  }

  // If pointer_info fails or type is unknown, try traditional mechanism as fallback
  return core::Runtime::runtime_singleton_->RegisterReleaseNotifier(ptr, callback, user_data);

  CATCH;
}

hsa_status_t hsa_amd_deregister_deallocation_callback(void* ptr,
                                                      hsa_amd_deallocation_callback_t callback) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(ptr);
  IS_BAD_PTR(callback);

  // Detect pointer type and route to appropriate mechanism
  hsa_amd_pointer_info_t info{};
  info.size = sizeof(hsa_amd_pointer_info_t);
  hsa_status_t status = ::hsa_amd_pointer_info(ptr, &info, nullptr, nullptr, nullptr);

  if (status == HSA_STATUS_SUCCESS &&
      (info.type == HSA_EXT_POINTER_TYPE_HSA_VMEM ||
       info.type == HSA_EXT_POINTER_TYPE_RESERVED_ADDR ||
       info.type == HSA_EXT_POINTER_TYPE_SVM)) {
    // Route to vmem registry (vmem or reserved addresses)
    hsa_status_t vmem_status = g_vmem_registry.deregister_dealloc_callback(ptr, callback);
    if (vmem_status != HSA_STATUS_ERROR_INVALID_ALLOCATION) {
      return vmem_status;
    }
    // Fall through if registry doesn't recognize it
  }

  // Traditional mechanism (HSA or unknown)
  return core::Runtime::runtime_singleton_->DeregisterReleaseNotifier(ptr, callback);

  CATCH;
}

// For use by tools only - not in library export table.
hsa_status_t hsa_amd_runtime_queue_create_register(hsa_amd_runtime_queue_notifier callback,
                                                   void* user_data) {
  TRY;
  IS_OPEN();
  return core::Runtime::runtime_singleton_->SetInternalQueueCreateNotifier(callback, user_data);
  CATCH;
}

hsa_status_t hsa_amd_svm_attributes_set(void* ptr, size_t size,
                                        hsa_amd_svm_attribute_pair_t* attribute_list,
                                        size_t attribute_count) {
  TRY;
  IS_OPEN();
  return core::Runtime::runtime_singleton_->SetSvmAttrib(ptr, size, attribute_list,
                                                         attribute_count);
  CATCH;
}

hsa_status_t hsa_amd_svm_attributes_get(void* ptr, size_t size,
                                        hsa_amd_svm_attribute_pair_t* attribute_list,
                                        size_t attribute_count) {
  TRY;
  IS_OPEN();
  return core::Runtime::runtime_singleton_->GetSvmAttrib(ptr, size, attribute_list,
                                                         attribute_count);
  CATCH;
}

hsa_status_t hsa_amd_svm_prefetch_async(void* ptr, size_t size, hsa_agent_t agent,
                                        uint32_t num_dep_signals, const hsa_signal_t* dep_signals,
                                        hsa_signal_t completion_signal) {
  TRY;
  IS_OPEN();
  // Validate inputs.
  // if (core::g_use_interrupt_wait && (!core::InterruptSignal::IsType(signal)))
  return core::Runtime::runtime_singleton_->SvmPrefetch(ptr, size, agent, num_dep_signals,
                                                        dep_signals, completion_signal);
  CATCH;
}

hsa_status_t hsa_amd_spm_acquire(hsa_agent_t preferred_agent) {
  TRY;
  IS_OPEN();
  const core::Agent* agent = core::Agent::Convert(preferred_agent);
  // Currently, the SPM API is only supported for GPU agents.
  if (agent == NULL || !agent->IsValid() || agent->device_type() != core::Agent::kAmdGpuDevice)
    return HSA_STATUS_ERROR_INVALID_AGENT;

  return agent->driver().SPMAcquire(agent->node_id());

  CATCH;
}

hsa_status_t hsa_amd_spm_release(hsa_agent_t preferred_agent) {
  TRY;
  IS_OPEN();

  const core::Agent* agent = core::Agent::Convert(preferred_agent);
  // Currently, the SPM API is only supported for GPU agents.
  if (agent == NULL || !agent->IsValid() || agent->device_type() != core::Agent::kAmdGpuDevice)
    return HSA_STATUS_ERROR_INVALID_AGENT;

  return agent->driver().SPMRelease(agent->node_id());

  CATCH;
}

hsa_status_t hsa_amd_spm_set_dest_buffer(hsa_agent_t preferred_agent, size_t size_in_bytes,
                                         uint32_t* timeout, uint32_t* size_copied, void* dest,
                                         bool* is_data_loss) {
  TRY;
  IS_OPEN();

  const core::Agent* agent = core::Agent::Convert(preferred_agent);
  // Currently, the SPM API is only supported for GPU agents.
  if (agent == NULL || !agent->IsValid() || agent->device_type() != core::Agent::kAmdGpuDevice)
    return HSA_STATUS_ERROR_INVALID_AGENT;

  return agent->driver().SPMSetDestBuffer(agent->node_id(), size_in_bytes, timeout, size_copied,
                                          dest, is_data_loss);
  CATCH;
}

hsa_status_t HSA_API hsa_amd_agent_set_attribute(hsa_agent_t agent,
                                                  hsa_amd_agent_attribute_t attribute,
                                                  void* value) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(value);
  const rocr::core::Agent* base_agent = rocr::core::Agent::Convert(agent);
  if (base_agent == NULL || !base_agent->IsValid() ||
      base_agent->device_type() != rocr::core::Agent::kAmdGpuDevice)
    return HSA_STATUS_ERROR_INVALID_AGENT;

  rocr::AMD::GpuAgent* agent =
      const_cast<rocr::AMD::GpuAgent*>(
          static_cast<const rocr::AMD::GpuAgent*>(base_agent));
  return agent->SetAgentAttribute(
      static_cast<hsa_agent_info_t>(attribute), value);
  CATCH;
}

hsa_status_t hsa_amd_portable_export_dmabuf(const void* ptr, size_t size, int* dmabuf,
  uint64_t* offset) {
TRY;
IS_OPEN();
IS_BAD_PTR(ptr);
IS_BAD_PTR(dmabuf);
IS_BAD_PTR(offset);
IS_ZERO(size);
return core::Runtime::runtime_singleton_->DmaBufExport(ptr, size, dmabuf,
                                    offset, HSA_AMD_DMABUF_MAPPING_TYPE_NONE);
CATCH;
}

hsa_status_t hsa_amd_portable_export_dmabuf_v2(const void* ptr, size_t size,
                              int* dmabuf, uint64_t* offset, uint64_t flags) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(ptr);
  IS_BAD_PTR(dmabuf);
  IS_BAD_PTR(offset);
  IS_ZERO(size);
  return core::Runtime::runtime_singleton_->DmaBufExport(ptr, size,
                                                      dmabuf, offset, flags);
  CATCH;
}

hsa_status_t hsa_amd_portable_close_dmabuf(int dmabuf) {
  /* dmabuf is passed by value; caller's copy is not zeroed — ABI constraint */
  TRY;
  return rocr::os::DmaBufClose(&dmabuf);
  CATCH;
}

hsa_status_t hsa_amd_vmem_address_reserve(void** va, size_t size, uint64_t address,
                                          uint64_t flags) {
  TRY;
  IS_OPEN();
  IS_ZERO(size);

  if (!(flags & HSA_AMD_VMEM_ADDRESS_NO_REGISTER))
    IS_TRUE(core::Runtime::runtime_singleton_->VirtualMemApiSupported());

  hsa_status_t status = core::Runtime::runtime_singleton_->VMemoryAddressReserve(va, size, address, 0, flags);

  // Option B: Register allocation in vmem registry
  if (status == HSA_STATUS_SUCCESS && va && *va) {
    g_vmem_registry.register_allocation(*va, size);
  }

  return status;
  CATCH;
}

hsa_status_t hsa_amd_vmem_address_reserve_align(void** va, size_t size, uint64_t address,
                                          uint64_t alignment, uint64_t flags) {
  TRY;
  IS_OPEN();
  IS_ZERO(size);
  if (!(flags & HSA_AMD_VMEM_ADDRESS_NO_REGISTER))
    IS_TRUE(core::Runtime::runtime_singleton_->VirtualMemApiSupported());

  hsa_status_t status = core::Runtime::runtime_singleton_->VMemoryAddressReserve(va, size, address, alignment, flags);

  // Register allocation in vmem registry
  if (status == HSA_STATUS_SUCCESS && va && *va) {
    g_vmem_registry.register_allocation(*va, size);
  }

  return status;
  CATCH;
}


hsa_status_t hsa_amd_vmem_address_free(void* va, size_t size) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(va);
  IS_ZERO(size);

  hsa_status_t status = core::Runtime::runtime_singleton_->VMemoryAddressFree(va, size);

  // Invoke callbacks and unregister only when free succeeded
  if (status == HSA_STATUS_SUCCESS) {
    g_vmem_registry.invoke_callbacks(va);
    (void)g_vmem_registry.unregister_allocation(va);
  }

  return status;
  CATCH;
}

hsa_status_t hsa_amd_vmem_handle_create(hsa_amd_memory_pool_t memory_pool, size_t size,
                                        hsa_amd_memory_type_t type, uint64_t flags,
                                        hsa_amd_vmem_alloc_handle_t* memory_handle) {
  TRY;
  IS_OPEN();
  IS_ZERO(size);
  IS_TRUE(core::Runtime::runtime_singleton_->VirtualMemApiSupported());

  if (type != MEMORY_TYPE_NONE && type != MEMORY_TYPE_PINNED)
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  hsa_region_t region = {memory_pool.handle};
  const core::MemoryRegion* mem_region = core::MemoryRegion::Convert(region);

  if (mem_region == NULL || !mem_region->IsValid()) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  MemoryRegion::AllocateFlags alloc_flag =
      core::MemoryRegion::AllocateMemoryOnly | MemoryPoolFlagsToAllocateFlags(flags);
  if (type == MEMORY_TYPE_PINNED) alloc_flag |= core::MemoryRegion::AllocatePinned;

  if (mem_region->owner()->device_type() == core::Agent::kAmdCpuDevice)
    alloc_flag |= core::MemoryRegion::AllocateNonPaged;

  return core::Runtime::runtime_singleton_->VMemoryHandleCreate(mem_region, size, alloc_flag, flags,
                                                                memory_handle);
  CATCH;
}

hsa_status_t hsa_amd_vmem_handle_release(hsa_amd_vmem_alloc_handle_t memory_handle) {
  TRY;
  IS_OPEN();
  return core::Runtime::runtime_singleton_->VMemoryHandleRelease(memory_handle);
  CATCH;
}

hsa_status_t hsa_amd_vmem_map(void* va, size_t size, size_t in_offset,
                              hsa_amd_vmem_alloc_handle_t memory_handle, uint64_t flags) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(va);
  IS_ZERO(size);

  return core::Runtime::runtime_singleton_->VMemoryHandleMap(va, size, in_offset, memory_handle,
                                                             flags);
  CATCH;
}

hsa_status_t hsa_amd_vmem_unmap(void* va, size_t size) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(va);
  IS_ZERO(size);

  return core::Runtime::runtime_singleton_->VMemoryHandleUnmap(va, size);
  CATCH;
}

hsa_status_t hsa_amd_vmem_set_access(void* va, size_t size,
                                     const hsa_amd_memory_access_desc_t* desc,
                                     size_t desc_cnt) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(va);
  IS_ZERO(size);
  IS_BAD_PTR(desc);
  IS_ZERO(desc_cnt);
  return core::Runtime::runtime_singleton_->VMemorySetAccess(va, size, desc, desc_cnt);
  CATCH;
}

hsa_status_t hsa_amd_vmem_get_access(void* va, hsa_access_permission_t* perms,
                                     hsa_agent_t agent_handle) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(va);
  IS_BAD_PTR(perms);

  return core::Runtime::runtime_singleton_->VMemoryGetAccess(va, perms, agent_handle);
  CATCH;
}

hsa_status_t hsa_amd_vmem_export_shareable_handle(int* dmabuf_fd,
                                                  hsa_amd_vmem_alloc_handle_t handle,
                                                  uint64_t flags) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(dmabuf_fd);

  return core::Runtime::runtime_singleton_->VMemoryExportShareableHandle(dmabuf_fd, handle, flags);
  CATCH;
}

hsa_status_t hsa_amd_vmem_import_shareable_handle(int dmabuf_fd,
                                                  hsa_amd_vmem_alloc_handle_t* handle) {
  TRY;
  IS_BAD_PTR(handle);
  IS_VALID_FD(dmabuf_fd);

  return core::Runtime::runtime_singleton_->VMemoryImportShareableHandle(dmabuf_fd, handle);
  CATCH;
}

hsa_status_t hsa_amd_vmem_retain_alloc_handle(hsa_amd_vmem_alloc_handle_t* allocHandle,
                                              void* addr) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(addr);

  return core::Runtime::runtime_singleton_->VMemoryRetainAllocHandle(allocHandle, addr);
  CATCH;
}

hsa_status_t hsa_amd_vmem_get_alloc_properties_from_handle(hsa_amd_vmem_alloc_handle_t allocHandle,
                                                           hsa_amd_memory_pool_t* pool,
                                                           hsa_amd_memory_type_t* type) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(pool);
  IS_BAD_PTR(type);

  const core::MemoryRegion* mem_region = NULL;
  hsa_status_t ret = core::Runtime::runtime_singleton_->VMemoryGetAllocPropertiesFromHandle(
      allocHandle, &mem_region, type);
  if (ret == HSA_STATUS_SUCCESS) {
    hsa_region_t region = core::MemoryRegion::Convert(mem_region);
    pool->handle = region.handle;
  }

  return ret;
  CATCH;
}

hsa_status_t hsa_amd_vmem_get_vmem_info(hsa_amd_vmem_alloc_handle_t allocHandle,
                                        hsa_amd_vmem_handle_info_t* info) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(info);

  /* The caller must provide a structure large enough to hold at least the size member. */
  if (info->size < sizeof(hsa_amd_vmem_handle_info_t))
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  return core::Runtime::runtime_singleton_->VMemoryGetHandleInfo(allocHandle, info);
  CATCH;
}

hsa_status_t HSA_API hsa_amd_agent_set_async_scratch_limit(hsa_agent_t _agent, size_t threshold) {
  TRY;
  IS_OPEN();

  core::Agent* agent = core::Agent::Convert(_agent);
  if (agent == NULL || !agent->IsValid() || agent->device_type() != core::Agent::kAmdGpuDevice)
    return HSA_STATUS_ERROR_INVALID_AGENT;

  AMD::GpuAgentInt* gpu_agent = static_cast<AMD::GpuAgentInt*>(agent);

  if (!core::Runtime::runtime_singleton_->flag().enable_scratch_async_reclaim() ||
      !gpu_agent->AsyncScratchReclaimEnabled())
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  return gpu_agent->SetAsyncScratchThresholds(threshold);
  CATCH;
}

hsa_status_t HSA_API hsa_amd_queue_get_info(hsa_queue_t* _queue,
                                            hsa_queue_info_attribute_t attribute, void* value) {
  TRY;
  IS_OPEN();

  core::Queue* queue = core::Queue::Convert(_queue);
  IS_VALID(queue);

  return queue->GetInfo(attribute, value);
  CATCH;
}

hsa_status_t hsa_amd_ais_file_write(hsa_amd_ais_file_handle_t handle, void *devicePtr,
                                    uint64_t size, int64_t file_offset,
                                    uint64_t *size_copied, int32_t *status) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(devicePtr);
  IS_VALID_FD(handle.fd);

  // Call the kernel module function through the thunk layer
  HSAKMT_STATUS ret = HSAKMT_CALL(hsaKmtAisReadWriteFile)(devicePtr, size, handle.fd,
                                                          file_offset, HSA_AIS_WRITE,
                                                          size_copied, status);

  return (ret == HSAKMT_STATUS_SUCCESS) ?
                            HSA_STATUS_SUCCESS : HSA_STATUS_ERROR;
  CATCH;
}

hsa_status_t hsa_amd_ais_file_read(hsa_amd_ais_file_handle_t handle, void *devicePtr,
                                   uint64_t size, int64_t file_offset,
                                   uint64_t *size_copied, int32_t *status) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(devicePtr);
  IS_VALID_FD(handle.fd);

  // Call the kernel module function through the thunk layer
  HSAKMT_STATUS ret = HSAKMT_CALL(hsaKmtAisReadWriteFile)(devicePtr, size, handle.fd,
                                                          file_offset, HSA_AIS_READ,
                                                          size_copied, status);

  return (ret == HSAKMT_STATUS_SUCCESS) ? HSA_STATUS_SUCCESS : HSA_STATUS_ERROR;
  CATCH;
}

hsa_status_t HSA_API
hsa_amd_counted_queue_acquire(hsa_agent_t agent,
                              hsa_queue_type_t type,
                              hsa_amd_queue_priority_t priority,
                              void (*callback)(hsa_status_t status,
                                               hsa_queue_t* source,
                                               void* data),
                              void* data,
                              uint64_t flags,
                              hsa_queue_t** queue) {
  TRY;
  IS_OPEN();
  // Basic validation
  if (queue == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Check priority
  if (priority < HSA_AMD_QUEUE_PRIORITY_LOW || priority > HSA_AMD_QUEUE_PRIORITY_HIGH) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Only support multi-producer queues
  if (type != HSA_QUEUE_TYPE_MULTI) {
    return HSA_STATUS_ERROR_INVALID_QUEUE_CREATION;
  }

  // Convert handle to internal agent
  core::Agent* core_agent = core::Agent::Convert(agent);
  IS_VALID(core_agent);
  if (core_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice) {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }
  AMD::GpuAgent* gpu_agent = static_cast<AMD::GpuAgent*>(core_agent);

  // Convert to ROCR internal priority type
  HSA::hsa_amd_queue_priority_internal_t priority_ = static_cast<HSA::hsa_amd_queue_priority_internal_t>(priority);

  // Call the queue pool manager
  return gpu_agent->AcquireCountedQueue(type, priority_, callback, data, flags, queue);
  CATCH;
}

hsa_status_t HSA_API
hsa_amd_counted_queue_release(hsa_queue_t* queue) {
  TRY;
  IS_OPEN();
  // Basic validation
  if (queue == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  core::Queue* core_queue = core::Queue::Convert(queue);
  IS_VALID(core_queue);

  core::Agent* core_agent = core_queue->GetAgent();
  IS_VALID(core_agent);
  if (core_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice) {
    return HSA_STATUS_ERROR_INVALID_AGENT;
  }
  AMD::GpuAgent* gpu_agent = static_cast<AMD::GpuAgent*>(core_agent);

  return gpu_agent->ReleaseCountedQueue(queue);
  CATCH;
}

hsa_status_t HSA_API hsa_amd_svm_discard_batch_async(void** ptrs, size_t* sizes, uint32_t count,
                                               uint32_t num_dep_signals,
                                               const hsa_signal_t* dep_signals,
                                               hsa_signal_t completion_signal) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(ptrs);
  IS_BAD_PTR(sizes);
  IS_ZERO(count);

  if (!core::Runtime::runtime_singleton_->XnackEnabled()) {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_XNACK_DISABLED);
  }

  // Check if dep_signals and num_dep_signals are consistent
  if ((num_dep_signals == 0 && dep_signals != nullptr) ||
      (num_dep_signals > 0 && dep_signals == nullptr)) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  return core::Runtime::runtime_singleton_->SvmBatchDiscard(ptrs, sizes, count,
                                                num_dep_signals, dep_signals,
                                                completion_signal);

  CATCH;
}

hsa_status_t HSA_API hsa_amd_svm_discard_and_prefetch_batch_async(
    void** ptrs, size_t* sizes, uint32_t count,
    const hsa_agent_t* dst_agents, uint32_t num_dst_agents,
    uint32_t num_dep_signals, const hsa_signal_t* dep_signals,
    hsa_signal_t completion_signal) {
  TRY;
  IS_OPEN();
  IS_BAD_PTR(ptrs);
  IS_BAD_PTR(sizes);
  IS_ZERO(count);
  IS_BAD_PTR(dst_agents);
  IS_ZERO(num_dst_agents);

  if (!core::Runtime::runtime_singleton_->XnackEnabled())
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_XNACK_DISABLED);

  // every memory range passed must have a prefetch dest agent
  if (count != num_dst_agents) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  if ((num_dep_signals == 0 && dep_signals != nullptr) ||
      (num_dep_signals > 0 && dep_signals == nullptr))
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  return core::Runtime::runtime_singleton_->SvmDiscardAndPrefetchBatch(
      ptrs, sizes, count, dst_agents, num_dst_agents,
      num_dep_signals, dep_signals, completion_signal);
  CATCH;
}

hsa_status_t hsa_amd_enable_logging(uint8_t* flags, void *file) {
  TRY;
  IS_OPEN();
  return core::Runtime::runtime_singleton_->EnableLogging(flags, file);
  CATCH;
}

hsa_status_t hsa_amd_external_semaphore_handle_open(
    hsa_agent_t agent,
    const hsa_amd_external_semaphore_handle_descriptor_t *desc,
    hsa_amd_external_semaphore_t *out_sem) {
  TRY;
  IS_OPEN();
  if (desc == nullptr || out_sem == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  const core::Agent *core_agent = core::Agent::Convert(agent);
  if (core_agent == NULL || !core_agent->IsValid() ||
      core_agent->device_type() != core::Agent::kAmdGpuDevice)
    return HSA_STATUS_ERROR_INVALID_AGENT;

  // Only the Win32 NT-handle path is wired today. Reject other types up
  // front: NOT_SUPPORTED (vs malformed-handle INVALID_ARGUMENT), and reading
  // the wrong union member would be UB anyway.
  if (desc->type != HSA_AMD_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32 &&
      desc->type != HSA_AMD_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT) {
    return static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED);
  }

  return core_agent->driver().ImportExternalSemaphore(
      core_agent->node_id(), desc->handle.win32_handle, desc->type, out_sem);
  CATCH;
}

hsa_status_t hsa_amd_external_semaphore_handle_close(
    hsa_amd_external_semaphore_t sem) {
  TRY;
  IS_OPEN();

  // No agent on the close API; iterate drivers. The base Destroy
  // returns INVALID_AGENT ("not my handle"); first owner wins.
  for (auto& driver : core::Runtime::runtime_singleton_->AgentDrivers()) {
    hsa_status_t s = driver->DestroyExternalSemaphore(sem);
    if (s != HSA_STATUS_ERROR_INVALID_AGENT) return s;
  }
  return HSA_STATUS_ERROR_INVALID_AGENT;
  CATCH;
}

hsa_status_t hsa_amd_vmem_export_fabric_handle(hsa_fabric_handle_t *fabric_handle,
                                               hsa_amd_vmem_alloc_handle_t handle,
                                               uint64_t flags) {
  TRY;
  IS_OPEN();
  return core::Runtime::runtime_singleton_->VMemoryExportFabricHandle(fabric_handle,
                                                handle, flags);
  CATCH;
}


hsa_status_t hsa_amd_vmem_import_fabric_handle(hsa_fabric_handle_t fabric_handle,
                                               hsa_amd_vmem_alloc_handle_t* handle) {
  TRY;
  IS_OPEN();
  return core::Runtime::runtime_singleton_->VMemoryImportFabricHandle(fabric_handle,
                                                handle);
  CATCH;
}


// Tool layers wrap the queue in a core::InterceptQueue, which is not an
// AqlQueue, so a direct static_cast is UB. Peel off any (nestable) wrapper
// layers and confirm the concrete type via IsType() (dynamic_cast is
// unavailable; RTTI is off). Returns nullptr if the queue is not, or does
// not wrap, an AqlQueue.
static AMD::AqlQueue *UnwrapAqlQueue(core::Queue *core_queue) {
  while (core_queue != nullptr && core::InterceptQueue::IsType(core_queue)) {
    core_queue = static_cast<core::InterceptQueue *>(core_queue)->wrapped.get();
  }
  if (core_queue == nullptr || !AMD::AqlQueue::IsType(core_queue))
    return nullptr;
  return static_cast<AMD::AqlQueue *>(core_queue);
}

hsa_status_t hsa_amd_queue_signal_external_semaphore(
    hsa_queue_t *queue,
    hsa_amd_external_semaphore_t sem,
    uint64_t value) {
  TRY;
  IS_OPEN();
  if (queue == nullptr) return HSA_STATUS_ERROR_INVALID_QUEUE;
  if (sem.handle == 0)  return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  core::Queue *core_queue = core::Queue::Convert(queue);
  IS_VALID(core_queue);

  // Only AMD AQL queues carry a KMD queue id; unwrap tool layers first.
  AMD::AqlQueue *aql = UnwrapAqlQueue(core_queue);
  if (aql == nullptr) return HSA_STATUS_ERROR_INVALID_QUEUE;

  core::Agent *core_agent = aql->GetAgent();
  IS_VALID(core_agent);

  return core_agent->driver().SignalExternalSemaphore(aql->aql_queue_id(), sem, value);
  CATCH;
}

hsa_status_t hsa_amd_queue_wait_external_semaphore(
    hsa_queue_t *queue,
    hsa_amd_external_semaphore_t sem,
    uint64_t value) {
  TRY;
  IS_OPEN();
  if (queue == nullptr) return HSA_STATUS_ERROR_INVALID_QUEUE;
  if (sem.handle == 0)  return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  core::Queue *core_queue = core::Queue::Convert(queue);
  IS_VALID(core_queue);

  // Same unwrap as the signal path.
  AMD::AqlQueue *aql = UnwrapAqlQueue(core_queue);
  if (aql == nullptr) return HSA_STATUS_ERROR_INVALID_QUEUE;

  core::Agent *core_agent = aql->GetAgent();
  IS_VALID(core_agent);

  return core_agent->driver().WaitExternalSemaphore(aql->aql_queue_id(), sem, value);
  CATCH;
}

hsa_status_t hsa_amd_queue_create(hsa_agent_t agent_handle,
                                  hsa_amd_queue_create_desc_t* descs,
                                  uint32_t num_descs) {
  TRY;
  IS_OPEN();

  if (descs == nullptr || num_descs == 0) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  core::Agent* agent = core::Agent::Convert(agent_handle);
  IS_VALID(agent);

  hsa_queue_type32_t agent_queue_type = HSA_QUEUE_TYPE_MULTI;
  hsa_status_t status =
      agent->GetInfo(HSA_AGENT_INFO_QUEUE_TYPE, &agent_queue_type);
  if (status != HSA_STATUS_SUCCESS) return status;

  hsa_status_t first_error = HSA_STATUS_SUCCESS;

  for (uint32_t i = 0; i < num_descs; ++i) {
    auto& d = descs[i];

    // Clear output field
    d.queue = nullptr;

    // ---- Validate common header fields (apply to every engine type) ----
    if (d.version != HSA_AMD_QUEUE_CREATE_DESC_VERSION) {
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
      continue;
    }

    if (d.queue_size_bytes == 0 || !IsPowerOfTwo(d.queue_size_bytes)) {
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
      continue;
    }

    if (!IsValidQueuePriority(d.priority)) {
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
      continue;
    }

    // Traffic class is reserved for future QoS steering and not yet
    // implemented. It must be left at 0 (runtime default) for all engine
    // types until the runtime learns to honour it.
    if (d.traffic_class != 0) {
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
      continue;
    }

    // Reserved header and trailing reserved bytes must be zero.
    {
      static const uint8_t header_zeroes[sizeof(d.reserved_header)] = {};
      static const uint8_t zeroes[sizeof(d.reserved)] = {};
      if (memcmp(d.reserved_header, header_zeroes, sizeof(d.reserved_header)) != 0 ||
          memcmp(d.reserved, zeroes, sizeof(d.reserved)) != 0) {
        if (first_error == HSA_STATUS_SUCCESS)
          first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
        continue;
      }
    }

    // ---- Engine-specific dispatch ----
    if (d.engine_type == HSA_AMD_QUEUE_ENGINE_AIE) {
      // Design captured by hsa_amd_aie_queue_params_t; queue creation not yet implemented.
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_QUEUE_CREATION;
      continue;
    }
    if (d.engine_type != HSA_AMD_QUEUE_ENGINE_COMPUTE &&
        d.engine_type != HSA_AMD_QUEUE_ENGINE_SDMA) {
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
      continue;
    }

    if (d.engine_type == HSA_AMD_QUEUE_ENGINE_SDMA) {
      const hsa_amd_sdma_queue_params_t& sp = d.engine.sdma;
      static const uint8_t zeroes[sizeof(sp.reserved)] = {};
      if (memcmp(sp.reserved, zeroes, sizeof(sp.reserved)) != 0) {
        if (first_error == HSA_STATUS_SUCCESS)
          first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
        continue;
      }

      if (agent->device_type() != core::Agent::kAmdGpuDevice) {
        if (first_error == HSA_STATUS_SUCCESS)
          first_error = HSA_STATUS_ERROR_INVALID_AGENT;
        continue;
      }

      const bool requests_device_mem_queue =
          (d.flags & (HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF |
                      HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR)) != 0;
      if (requests_device_mem_queue &&
          !static_cast<AMD::GpuAgent*>(agent)->LargeBarEnabled()) {
        if (first_error == HSA_STATUS_SUCCESS)
          first_error = HSA_STATUS_ERROR_INVALID_QUEUE_CREATION;
        continue;
      }

      // HSA_AMD_SDMA_ENGINE_ID_ANY requests automatic (round-robin) engine
      // selection; any other value selects a specific engine and must be within
      // the agent's SDMA engine-id space.
      int32_t sdma_engine_id = -1;
      if (sp.sdma_engine_id != HSA_AMD_SDMA_ENGINE_ID_ANY) {
        const uint32_t num_engines =
            static_cast<AMD::GpuAgent*>(agent)->NumSdmaEnginesTotal();
        if (sp.sdma_engine_id >= num_engines) {
          if (first_error == HSA_STATUS_SUCCESS)
            first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
          continue;
        }
        sdma_engine_id = static_cast<int32_t>(sp.sdma_engine_id);
      }

      auto* sdma_queue = new AMD::SdmaQueue(agent, d.queue_size_bytes, d.flags, sdma_engine_id);
      status = sdma_queue->Initialize();
      if (status != HSA_STATUS_SUCCESS) {
        sdma_queue->Destroy();
        if (first_error == HSA_STATUS_SUCCESS) first_error = status;
        continue;
      }

      hsa_queue_t* hsa_q = core::Queue::Convert(sdma_queue);
      core::Runtime::runtime_singleton_->InternalQueueCreateNotify(hsa_q, agent_handle);
      d.queue = hsa_q;
      continue;
    }

    // ---- Compute (AQL) queue parameters ----
    const hsa_amd_compute_queue_params_t& cp = d.engine.compute;
    constexpr uint32_t kAqlPacketSize = sizeof(core::AqlPacket);

    {
      static const uint8_t zeroes[sizeof(cp.reserved)] = {};
      if (memcmp(cp.reserved, zeroes, sizeof(cp.reserved)) != 0) {
        if (first_error == HSA_STATUS_SUCCESS)
          first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
        continue;
      }
    }

    if (d.queue_size_bytes % kAqlPacketSize != 0) {
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
      continue;
    }
    const uint32_t queue_size_packets = d.queue_size_bytes / kAqlPacketSize;

    if (cp.type > HSA_QUEUE_TYPE_COOPERATIVE) {
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
      continue;
    }

    if ((agent_queue_type == HSA_QUEUE_TYPE_SINGLE) &&
        (cp.type != HSA_QUEUE_TYPE_SINGLE)) {
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_QUEUE_CREATION;
      continue;
    }

    const bool requests_device_mem_queue =
        (d.flags & (HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF |
                    HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR)) != 0;
    if (requests_device_mem_queue) {
      if (agent->device_type() != core::Agent::kAmdGpuDevice ||
          !static_cast<AMD::GpuAgent*>(agent)->LargeBarEnabled()) {
        if (first_error == HSA_STATUS_SUCCESS)
          first_error = HSA_STATUS_ERROR_INVALID_QUEUE_CREATION;
        continue;
      }
    }

    if ((cp.cu_mask_count == 0 && cp.cu_mask != nullptr) ||
        (cp.cu_mask_count > 0 && cp.cu_mask == nullptr) ||
        (cp.cu_mask_count % 32 != 0)) {
      if (first_error == HSA_STATUS_SUCCESS)
        first_error = HSA_STATUS_ERROR_INVALID_ARGUMENT;
      continue;
    }

    {
      auto callback = d.callback ? d.callback : core::Queue::DefaultErrorHandler;
      uint64_t queue_create_flags = d.flags;

      core::Queue* cmd_queue = nullptr;
      status = agent->QueueCreate(queue_size_packets, cp.type, queue_create_flags, callback,
                                  d.callback_data, cp.private_segment_size, UINT32_MAX,
                                  true, &cmd_queue);
      if (status != HSA_STATUS_SUCCESS) {
        if (first_error == HSA_STATUS_SUCCESS) first_error = status;
        continue;
      }

      hsa_queue_t* hsa_q = core::Queue::Convert(cmd_queue);

      // Apply priority if non-default
      if (d.priority != HSA_AMD_QUEUE_PRIORITY_NORMAL) {
        auto prio = static_cast<HSA::hsa_amd_queue_priority_internal_t>(d.priority);
        status = cmd_queue->SetPriority(prio);
        if (status != HSA_STATUS_SUCCESS) {
          cmd_queue->Destroy();
          if (first_error == HSA_STATUS_SUCCESS) first_error = status;
          continue;
        }
      }

      // Apply CU mask if specified
      if (cp.cu_mask_count > 0 && cp.cu_mask != nullptr) {
        status = cmd_queue->SetCUMasking(cp.cu_mask_count, cp.cu_mask);
        if (status != HSA_STATUS_SUCCESS) {
          cmd_queue->Destroy();
          if (first_error == HSA_STATUS_SUCCESS) first_error = status;
          continue;
        }
      }

      core::Runtime::runtime_singleton_->InternalQueueCreateNotify(hsa_q, agent_handle);
      d.queue = hsa_q;
    }
  }

  return first_error;
  CATCH;
}

}   //  namespace amd
}   //  namespace rocr
