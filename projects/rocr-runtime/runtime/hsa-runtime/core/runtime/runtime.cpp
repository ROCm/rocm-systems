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

#include <algorithm>
#include <cassert>
#include <chrono>
#include <thread>
#include <cstring>
#include <optional>
#include <regex>
#include <string>
#if defined(__linux__) || defined(__FreeBSD__)
#include <link.h>
#include <dlfcn.h>
#include <amdgpu_drm.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/auxv.h>
#ifndef AT_SECURE
#define AT_SECURE 23
#endif
#endif

#include <cinttypes>

#include "core/inc/runtime.h"
#include "core/inc/hsa_table_interface.h"
#include "core/util/timer.h"

#if defined(HSA_ROCPROFILER_REGISTER) && HSA_ROCPROFILER_REGISTER > 0
#include <rocprofiler-register/rocprofiler-register.h>
#endif

#if defined(SANITIZER_AMDGPU)
// ASan runtime: drains the allocator quarantine. Forward-declared to avoid
// depending on the sanitizer interface headers.
extern "C" void __sanitizer_purge_allocator(void);
#endif

#include "core/common/shared.h"
#include "core/inc/amd_core_dump.hpp"
#include "core/inc/amd_cpu_agent.h"
#include "core/inc/amd_gpu_agent.h"
#include "core/inc/amd_aql_queue.h"
#include "core/inc/amd_memory_region.h"
#include "core/inc/amd_topology.h"
#include "core/inc/exceptions.h"
#include "core/inc/host_queue.h"
#include "core/inc/hsa_api_trace_int.h"
#include "core/inc/hsa_ext_amd_impl.h"
#include "core/inc/hsa_ext_interface.h"
#include "core/inc/interrupt_signal.h"
#include "core/inc/signal.h"
#include "core/util/memory.h"
#include "core/util/os.h"
#include "core/util/poll_backoff.h"
#include "core/util/logging.h"
#include "inc/hsa_ven_amd_aqlprofile.h"

#ifndef HSA_VERSION_MAJOR
#define HSA_VERSION_MAJOR 1
#endif
#ifndef HSA_VERSION_MINOR
#define HSA_VERSION_MINOR 1
#endif
#ifndef HSA_VERSION_PATCH
#define HSA_VERSION_PATCH 0
#endif

#if defined(HSA_ROCPROFILER_REGISTER) && HSA_ROCPROFILER_REGISTER > 0
#define ROCP_REG_VERSION                                                                           \
  ROCPROFILER_REGISTER_COMPUTE_VERSION_3(HSA_VERSION_MAJOR, HSA_VERSION_MINOR, HSA_VERSION_PATCH)

ROCPROFILER_REGISTER_DEFINE_IMPORT(hsa, ROCP_REG_VERSION)
#endif

#if defined(__linux__) || defined(__FreeBSD__)
const char rocrbuildid[] __attribute__((used)) = "ROCR BUILD ID: " STRING(ROCR_BUILD_ID);
#else
#include "loader/executable.hpp"
const char rocrbuildid[] = "ROCR BUILD ID: " STRING(ROCR_BUILD_ID);
#endif
extern r_debug _amdgpu_r_debug;

namespace rocr {
extern void _loader_debug_state();
namespace core {

// ============================================================================
// File-scope metrics for memory and IPC tracking (fixes thread-safety bug)
// ============================================================================
namespace {
// IPC attachment metrics for leak detection
struct IPCMetrics {
  std::atomic<uint64_t> attach_count{0};  // Total attachments ever
  std::atomic<uint64_t> active_count{0};  // Currently active attachments
};
static IPCMetrics g_ipc_metrics;

// Records one successful IPC attachment. Called from every success path of
// IPCAttach so that the live count matches the number of IPCDetach calls that
// can follow.
static void TrackIPCAttach(void* mapped_ptr, size_t len, uint32_t num_agents) {
  uint64_t attach_num = g_ipc_metrics.attach_count.fetch_add(1, std::memory_order_relaxed) + 1;
  uint64_t active = g_ipc_metrics.active_count.fetch_add(1, std::memory_order_relaxed) + 1;

  LogDebug(rocr::LOG_IPC,
           "IPCAttach: mapped=%p len=%zu num_agents=%u attach_id=%" PRIu64 " active=%" PRIu64,
           mapped_ptr, len, num_agents, attach_num, active);

  if (active > 100) {
    LogWarning(rocr::LOG_IPC | rocr::LOG_HEALTH,
               "High IPC attachment count: active=%" PRIu64 " total=%" PRIu64
               " POTENTIAL_LEAK ptr=%p",
               active, attach_num, mapped_ptr);
  }
}

// Records one IPC detachment. Saturates at zero so that an unmatched detach
// cannot wrap the live count and trip the leak warning.
static void TrackIPCDetach(void* ptr) {
  uint64_t active = g_ipc_metrics.active_count.load(std::memory_order_relaxed);
  while (active != 0 && !g_ipc_metrics.active_count.compare_exchange_weak(
                            active, active - 1, std::memory_order_relaxed)) {
  }
  uint64_t remaining = (active == 0) ? 0 : active - 1;

  LogDebug(rocr::LOG_IPC, "IPCDetach: ptr=%p remaining_active=%" PRIu64, ptr, remaining);
}
}  // anonymous namespace

bool g_use_interrupt_wait;
bool g_use_mwaitx;
bool g_use_yielding_poll;
bool g_use_clflushopt;
Runtime* Runtime::runtime_singleton_ = NULL;

hsa_status_t Runtime::Acquire() {
  std::lock_guard<std::mutex> boot(bootstrap_lock());

  if (runtime_singleton_ == NULL) {
    runtime_singleton_ = new Runtime();
  }

  if (runtime_singleton_->ref_count_ == INT32_MAX) {
    return HSA_STATUS_ERROR_REFCOUNT_OVERFLOW;
  }

  runtime_singleton_->ref_count_++;
  MAKE_NAMED_SCOPE_GUARD(refGuard, [&]() { runtime_singleton_->ref_count_--; });

  if (runtime_singleton_->ref_count_ == 1) {
    hsa_status_t status = runtime_singleton_->Load();

    if (status != HSA_STATUS_SUCCESS) {
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
  }

  refGuard.Dismiss();
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::Release() {
  std::lock_guard<std::mutex> boot(bootstrap_lock());

  if (runtime_singleton_ == nullptr) return HSA_STATUS_ERROR_NOT_INITIALIZED;

  if (runtime_singleton_->ref_count_-- == 1) {
    auto system_event_handlers = runtime_singleton_->GetSystemEventHandlers();

    if (!system_event_handlers.empty()) {
      hsa_amd_event_t system_shutdown_event = {};
      system_shutdown_event.event_type = HSA_AMD_SYSTEM_SHUTDOWN_EVENT;
      /* Remaining fields hsa_amd_event_t are empty */

      for (auto& callback : system_event_handlers) {
        callback.first(&system_shutdown_event, callback.second);
      }
    }

#if defined(SANITIZER_AMDGPU)
    // Drain the sanitizer quarantine before Unload() frees and unmaps device
    // memory. Otherwise device allocations still quarantined here become
    // dangling chunks in the sanitizer's process-global device allocator.
    __sanitizer_purge_allocator();
#endif

    // Release all registered memory, then unload backends
    runtime_singleton_->Unload();
  }

  if (runtime_singleton_->ref_count_ == 0) {
    delete runtime_singleton_;
    runtime_singleton_ = nullptr;
  }

  return HSA_STATUS_SUCCESS;
}

bool Runtime::IsOpen() {
  return (Runtime::runtime_singleton_ != NULL) && (Runtime::runtime_singleton_->ref_count_ != 0);
}

// Register agent information only.  Must not call anything that may use the registered information
// since those tables are incomplete.
void Runtime::RegisterAgent(Agent* agent, bool Enabled) {
  // Record the agent in the node-to-agent reverse lookup table.
  agents_by_node_[agent->node_id()].push_back(agent);

  // Process agent as a CPU, GPU, or AIE device.
  if (agent->device_type() == Agent::DeviceType::kAmdCpuDevice) {
    cpu_agents_.push_back(agent);

    agents_by_gpuid_[0] = agent;

    // Add cpu regions to the system region list.
    for (auto region : agent->regions()) {
      if (region->fine_grain()) {
        system_regions_fine_.push_back(region);
      } else {
        system_regions_coarse_.push_back(region);
      }
    }

    assert(system_regions_fine_.size() > 0);

    // Init default fine grain system region allocator using fine grain
    // system region of the first discovered CPU agent.
    if (cpu_agents_.size() == 1) {
      // Might need memory pooling to cover allocation that
      // requires less than 4096 bytes.

      // Default system pool must support kernarg
      for (auto pool : system_regions_fine_) {
        if (pool->kernarg()) {
          // Capture a raw pointer (not the shared_ptr) so the closure state is
          // trivially destructible and stored inline in std::function.  The
          // region outlives the closure via system_regions_fine_ and the owning
          // CPU agent, and this avoids a heap-buffer-overflow when the closure
          // copy held by BaseShared is torn down during Unload().
          const core::MemoryRegion* pool_ptr = pool.get();
          system_allocator_ = [pool_ptr](size_t size, size_t alignment,
                                         MemoryRegion::AllocateFlags alloc_flags,
                                         int agent_node_id) -> void* {
            assert(alignment <= 4096);
            void* ptr = NULL;
            return (HSA_STATUS_SUCCESS ==
                    core::Runtime::runtime_singleton_->AllocateMemory(pool_ptr, size, alloc_flags,
                                                                      &ptr, agent_node_id))
                ? ptr
                : NULL;
          };

          system_deallocator_ = [](void* ptr) {
            core::Runtime::runtime_singleton_->FreeMemory(ptr);
          };

          BaseShared::SetAllocateAndFree(system_allocator_, system_deallocator_);
          break;
        }
      }
    }
  } else if (agent->device_type() == Agent::DeviceType::kAmdGpuDevice) {
    if (Enabled) {
      gpu_agents_.push_back(agent);
      gpu_ids_.push_back(agent->node_id());
      agents_by_gpuid_[((AMD::GpuAgent*)agent)->KfdGpuID()] = agent;

      // Assign the first discovered gpu agent as region gpu.
      if (region_gpu_ == NULL) region_gpu_ = agent;
    } else {
      disabled_gpu_agents_.push_back(agent);
    }
  } else if (agent->device_type() == Agent::DeviceType::kAmdAieDevice) {
    aie_agents_.push_back(agent);
  }
}

// Register driver.
void Runtime::RegisterDriver(std::unique_ptr<Driver> driver) {
  agent_drivers_.push_back(std::move(driver));
}

void Runtime::DestroyAgents() {
  agents_by_node_.clear();
  std::for_each(gpu_agents_.begin(), gpu_agents_.end(), DeleteObject());
  gpu_agents_.clear();

  std::for_each(disabled_gpu_agents_.begin(), disabled_gpu_agents_.end(), DeleteObject());
  disabled_gpu_agents_.clear();

  gpu_ids_.clear();

  std::for_each(cpu_agents_.begin(), cpu_agents_.end(), DeleteObject());
  cpu_agents_.clear();

  std::for_each(aie_agents_.begin(), aie_agents_.end(), DeleteObject());
  aie_agents_.clear();

  region_gpu_ = NULL;
}

void Runtime::DestroyDrivers() { agent_drivers_.clear(); }

void Runtime::SetLinkCount(size_t num_nodes) {
  num_nodes_ = num_nodes;
  link_matrix_.resize(num_nodes * num_nodes);
}

void Runtime::RegisterLinkInfo(uint32_t node_id_from, uint32_t node_id_to, uint32_t num_hop,
                               uint32_t rec_sdma_eng_id_mask,
                               hsa_amd_memory_pool_link_info_t& link_info) {
  const uint32_t idx = GetIndexLinkInfo(node_id_from, node_id_to);
  link_matrix_[idx].num_hop = num_hop;
  link_matrix_[idx].rec_sdma_eng_id_mask = rec_sdma_eng_id_mask;
  link_matrix_[idx].info = link_info;

  // Limit the number of hop to 1 since the runtime does not have enough
  // information to share to the user about each hop.
  link_matrix_[idx].num_hop = std::min(link_matrix_[idx].num_hop, 1U);
}

const Runtime::LinkInfo Runtime::GetLinkInfo(uint32_t node_id_from, uint32_t node_id_to) {
  return (node_id_from != node_id_to) ? link_matrix_[GetIndexLinkInfo(node_id_from, node_id_to)]
                                      : LinkInfo();  // No link.
}

uint32_t Runtime::GetIndexLinkInfo(uint32_t node_id_from, uint32_t node_id_to) {
  return ((node_id_from * num_nodes_) + node_id_to);
}

hsa_status_t Runtime::IterateAgent(hsa_status_t (*callback)(hsa_agent_t agent, void* data),
                                   void* data) {
  AMD::callback_t<decltype(callback)> call(callback);

  std::vector<core::Agent*>* agent_lists[3] = {&cpu_agents_, &gpu_agents_, &aie_agents_};
  for (std::vector<core::Agent*>* agent_list : agent_lists) {
    for (size_t i = 0; i < agent_list->size(); ++i) {
      hsa_agent_t agent = Agent::Convert(agent_list->at(i));
      hsa_status_t status = call(agent, data);

      if (status != HSA_STATUS_SUCCESS) {
        return status;
      }
    }
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::AllocateMemory(const MemoryRegion* region, size_t size,
                                     MemoryRegion::AllocateFlags alloc_flags, void** address,
                                     int agent_node_id) {
  // agent_node_id is an optional override and is 0 ("unspecified") on every
  // public allocation path. The driver resolves the node it actually asks KFD
  // for from the owning region unless the override applies, so both values are
  // reported rather than guessing which one the driver chose. See
  // core/driver/kfd/amd_kfd_driver.cpp, AllocateMemory().
  const uint32_t owner_node = region->owner()->node_id();

  ROCR_TRACE_ENTER(rocr::LOG_MEM, "region=%p size=%zu flags=0x%x node=%u agent_node=%d",
                   (const void*)region, size, alloc_flags, owner_node, agent_node_id);

  size_t size_requested = size;  // region->Allocate(...) may align-up size to granularity
  DriverMemoryHandle driver_handle{};
  hsa_status_t status = region->Allocate(size, alloc_flags, agent_node_id, &driver_handle);
  // Track the allocation result so that it could be freed properly.
  if (status == HSA_STATUS_SUCCESS) {
    *address = driver_handle.vaddr;

    {
      std::lock_guard<std::shared_mutex> lock(memory_lock_);
      allocation_map_[*address] =
          AllocationRegion(region, size, size_requested, alloc_flags, driver_handle);
    }

    // Logging is deliberately outside memory_lock_. Emitting a line takes the
    // logging file lock and flushes, and memory_lock_ is the writer lock that
    // every allocate, free and pointer query in the process contends on.
    LogDebug(rocr::LOG_MEM,
             "AllocateMemory: ptr=%p size=%zu requested=%zu flags=0x%x node=%u agent_node=%d",
             *address, size, size_requested, alloc_flags, owner_node, agent_node_id);
  } else {
    LogWarning(rocr::LOG_MEM,
               "AllocateMemory failed: size=%zu flags=0x%x node=%u agent_node=%d status=%d",
               size_requested, alloc_flags, owner_node, agent_node_id, status);
  }

  ROCR_TRACE_EXIT_STATUS(rocr::LOG_MEM, status);
  return status;
}

hsa_status_t Runtime::FreeMemory(void* ptr) {
  ROCR_TRACE_ENTER(rocr::LOG_MEM, "ptr=%p", ptr);

  if (ptr == nullptr) {
    ROCR_TRACE_EXIT(rocr::LOG_MEM, " -> HSA_STATUS_SUCCESS (null ptr)");
    return HSA_STATUS_SUCCESS;
  }

  const MemoryRegion* region = nullptr;
  size_t size = 0;
  std::unique_ptr<std::vector<AllocationRegion::notifier_t>> notifiers;
  MemoryRegion::AllocateFlags alloc_flags = core::MemoryRegion::AllocateNoFlags;
  DriverMemoryHandle driver_handle{};

  {
    std::lock_guard<std::shared_mutex> lock(memory_lock_);

    std::map<const void*, AllocationRegion>::iterator it = allocation_map_.find(ptr);

    if (it == allocation_map_.end()) {
      debug_warning(false && "Can't find address in allocation map");
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    }
    region = it->second.region;
    size = it->second.size;
    alloc_flags = it->second.alloc_flags;
    driver_handle = it->second.driver_handle;

    // Imported fragments can't be released with FreeMemory.
    if (region == nullptr) {
      assert(false && "Can't release imported memory with free.");
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }

    notifiers = std::move(it->second.notifiers);

    // Legacy cleanup path for thunk_bo handles. In current design:
    // - Exporter path (IPCCreate): BO handle is freed immediately after metadata
    //   validation, so thunk_bo is not set on exporter allocations.
    // - Importer path (IPCAttach): Uses IPCDetach for cleanup, not FreeMemory.
    // This code remains for defensive cleanup of any unexpected thunk_bo handles.
    if (it->second.thunk_bo) {
      debug_warning(false && "Unexpected thunk_bo handle in FreeMemory");
      if (!thunkLoader()->IsDXG()) {
        HSAKMT_STATUS status = HSAKMT_CALL(hsaKmtMemHandleFree(it->second.thunk_bo));
        if (status != HSAKMT_STATUS_SUCCESS) {
          return HSA_STATUS_ERROR;
        }
      }
    }

    allocation_map_.erase(it);
  }

  // Remove IPC socket server bookkeeping for this allocation.
  // This prevents stale ipc_sock_server_conns_ entries if exported memory
  // is freed before a later import/ack cleanup path occurs.
  {
    std::lock_guard<std::mutex> lock(ipc_sock_server_lock_);
    auto it = ipc_sock_server_conns_.find(reinterpret_cast<uint64_t>(ptr));
    if (it != ipc_sock_server_conns_.end()) {
      // Warn if freeing memory that was exported for IPC. Importers that have
      // not yet attached will fail. This is not a bug - it's the expected IPC
      // contract that exporters must keep memory alive until importers are done.
      // However, this warning helps catch accidental early-free bugs.
      debug_warning(false &&
                    "Freeing memory with active IPC export. "
                    "Pending importers will fail to attach.");
      ipc_sock_server_conns_.erase(it);
    }
  }

  // Notifiers can't run while holding the lock or the callback won't be able to manage memory.
  // The memory triggering the notification has already been removed from the memory map so can't
  // be double released during the callback.
  if (notifiers) {
    for (auto& notifier : *notifiers) {
      notifier.callback(notifier.ptr, notifier.user_data);
    }
  }

  if (alloc_flags & core::MemoryRegion::AllocateAsan) {
    HSAKMT_STATUS asan_status = HSAKMT_CALL(hsaKmtReturnAsanHeaderPage(ptr));
    assert(asan_status == HSAKMT_STATUS_SUCCESS);
    UNUSED(asan_status);
  }

  const hsa_status_t err = region->Free(driver_handle);
  if (err != HSA_STATUS_SUCCESS) {
    // hsaKmtFreeMemory failed to free this pointer. Throw a memory error event

    // Note: This should be treated as a fatal exception by the System Event Handler because:
    //  - This leaves allocation_map_ in an inconsistent state as this pointer entry has already
    //  been removed.
    //  - We already called back the notifier, but did not actually free.
    //  - We removed the ASAN Header but did not actually free.
    //
    // But this is a very unlikely use case and calling region->Free(..) before updating
    // allocation_map_ would require us to hold the memory_lock_ for much longer and we would not be
    // able to call hsaKmtReturnAsanHeaderPage after calling region->Free(..)

    const core::Agent* agentOwner = region->owner();
    hsa_status_t custom_handler_status = HSA_STATUS_ERROR;
    auto system_event_handlers = runtime_singleton_->GetSystemEventHandlers();

    if (!system_event_handlers.empty()) {
      hsa_amd_event_t memory_error_event;
      memory_error_event.event_type = HSA_AMD_GPU_MEMORY_ERROR_EVENT;
      hsa_amd_gpu_memory_error_info_t& error_info = memory_error_event.memory_error;

      error_info.virtual_address = reinterpret_cast<const uint64_t>(ptr);
      error_info.error_reason_mask = HSA_AMD_MEMORY_ERROR_MEMORY_IN_USE;
      error_info.agent = Agent::Convert(agentOwner);

      for (auto& callback : system_event_handlers) {
        hsa_status_t err = callback.first(&memory_error_event, callback.second);
        if (err == HSA_STATUS_SUCCESS) custom_handler_status = HSA_STATUS_SUCCESS;
      }
    }
    // No custom VM fault handler registered or it failed.
    if (custom_handler_status != HSA_STATUS_SUCCESS) {
      fprintf(stderr,
              "Memory critical error by agent node-%u (Agent handle: %p) on address %p. Reason: "
              "Memory in use. \n",
              agentOwner->node_id(), reinterpret_cast<void*>(agentOwner->public_handle().handle),
              ptr);

      assert(false && "GPU memory error.");
      std::abort();
    }
    return HSA_STATUS_ERROR;
  }

  LogDebug(rocr::LOG_MEM, "FreeMemory: ptr=%p size=%zu", ptr, size);

  ROCR_TRACE_EXIT(rocr::LOG_MEM, " -> HSA_STATUS_SUCCESS");
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::FindDriverMemoryHandle(const void* ptr, const Agent* requesting_agent,
                                             void** base, DriverMemoryHandle* handle) {
  if (ptr == nullptr || requesting_agent == nullptr || base == nullptr || handle == nullptr) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  const DriverType requesting_driver = requesting_agent->driver().kernel_driver_type_;

  std::shared_lock<std::shared_mutex> lock(memory_lock_);

  // Check classic allocations (hsa_amd_memory_pool_allocate). These carry only the owner's driver
  // handle and have no per-agent imports, so they resolve only for the owning driver.
  auto it = allocation_map_.upper_bound(ptr);
  if (it != allocation_map_.begin()) {
    --it;
    // ptr must fall within [base, base + size) of the preceding allocation.
    const auto* alloc_base = reinterpret_cast<const uint8_t*>(it->first);
    if (ptr >= alloc_base && ptr < alloc_base + it->second.size) {
      const MemoryRegion* region = it->second.region;
      const Agent* owner = region ? region->owner() : nullptr;
      if (owner != nullptr && owner->driver().kernel_driver_type_ == requesting_driver) {
        *base = const_cast<void*>(it->first);
        *handle = it->second.driver_handle;
        return HSA_STATUS_SUCCESS;
      }
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    }
  }

  // Check VMM-mapped allocations (hsa_amd_vmem_map). These are mapped at a reserved VA and do not
  // appear in allocation_map_. The owner's handle lives on the backing MemoryHandle; for an agent
  // on a different driver, the handle imported for that agent by hsa_amd_vmem_set_access lives in
  // the MappedHandle's per-agent allowed_agents entry.
  auto mapped_it = mapped_handle_map_.upper_bound(ptr);
  if (mapped_it != mapped_handle_map_.begin()) {
    --mapped_it;
    const MappedHandle& mappedHandle = mapped_it->second;
    const auto* mapped_base = reinterpret_cast<const uint8_t*>(mapped_it->first);
    if (ptr >= mapped_base && ptr < mapped_base + mappedHandle.size) {
      // Imported handles have no owning region, so resolve the owner null-safely.
      const MemoryRegion* owner_region = mappedHandle.mem_handle->region;
      const Agent* owner = owner_region ? owner_region->owner() : nullptr;
      if (owner != nullptr && owner->driver().kernel_driver_type_ == requesting_driver) {
        *base = const_cast<void*>(mapped_it->first);
        *handle = mappedHandle.mem_handle->driver_handle;
        return HSA_STATUS_SUCCESS;
      }

      // Cross-driver: use the handle imported for the requesting agent, if access was granted.
      auto agentIt = mappedHandle.allowed_agents.find(const_cast<Agent*>(requesting_agent));
      if (agentIt != mappedHandle.allowed_agents.end()) {
        *base = const_cast<void*>(mapped_it->first);
        *handle = agentIt->second.driver_handle;
        return HSA_STATUS_SUCCESS;
      }
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    }
  }

  return HSA_STATUS_ERROR_INVALID_ALLOCATION;
}

hsa_status_t Runtime::RegisterReleaseNotifier(void* ptr, hsa_amd_deallocation_callback_t callback,
                                              void* user_data) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  auto mem = allocation_map_.upper_bound(ptr);
  if (mem != allocation_map_.begin()) {
    mem--;

    // No support for imported fragments yet.
    if (mem->second.region == nullptr) return HSA_STATUS_ERROR_INVALID_ALLOCATION;

    if ((mem->first <= ptr) &&
        (ptr < reinterpret_cast<const uint8_t*>(mem->first) + mem->second.size)) {
      auto& notifiers = mem->second.notifiers;
      if (!notifiers) notifiers.reset(new std::vector<AllocationRegion::notifier_t>);
      AllocationRegion::notifier_t notifier = {
          ptr, AMD::callback_t<hsa_amd_deallocation_callback_t>(callback), user_data};
      notifiers->push_back(notifier);
      return HSA_STATUS_SUCCESS;
    }
  }
  return HSA_STATUS_ERROR_INVALID_ALLOCATION;
}

hsa_status_t Runtime::DeregisterReleaseNotifier(void* ptr,
                                                hsa_amd_deallocation_callback_t callback) {
  hsa_status_t ret = HSA_STATUS_ERROR_INVALID_ARGUMENT;
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  auto mem = allocation_map_.upper_bound(ptr);
  if (mem != allocation_map_.begin()) {
    mem--;
    if ((mem->first <= ptr) &&
        (ptr < reinterpret_cast<const uint8_t*>(mem->first) + mem->second.size)) {
      auto& notifiers = mem->second.notifiers;
      if (!notifiers) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      for (size_t i = 0; i < notifiers->size(); i++) {
        if (((*notifiers)[i].ptr == ptr) && ((*notifiers)[i].callback) == callback) {
          (*notifiers)[i] = std::move((*notifiers)[notifiers->size() - 1]);
          notifiers->pop_back();
          i--;
          ret = HSA_STATUS_SUCCESS;
        }
      }
    }
  }
  return ret;
}

hsa_status_t Runtime::CopyMemory(void* dst, const void* src, size_t size) {
  void* source = const_cast<void*>(src);

  // Choose agents from pointer info
  bool is_src_system = false;
  bool is_dst_system = false;
  core::Agent* src_agent;
  core::Agent* dst_agent;

  // Fetch ownership
  const auto& is_system_mem = [&](void* ptr, core::Agent*& agent, bool& need_lock) {
    hsa_amd_pointer_info_t info = {};
    uint32_t count = 0;
    hsa_agent_t* accessible = nullptr;
    MAKE_SCOPE_GUARD([&]() { free(accessible); });
    info.size = sizeof(info);
    hsa_status_t err = PtrInfo(ptr, &info, malloc, &count, &accessible);
    if (err != HSA_STATUS_SUCCESS)
      throw AMD::hsa_exception(err, "PtrInfo failed in hsa_memory_copy.");
    ptrdiff_t endPtr = (ptrdiff_t)ptr + size;
    if (info.agentBaseAddress <= ptr &&
        endPtr <= (ptrdiff_t)info.agentBaseAddress + info.sizeInBytes) {
      if (info.agentOwner.handle == 0) info.agentOwner = accessible[0];
      agent = core::Agent::Convert(info.agentOwner);
      need_lock = false;
      return agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice;
    } else {
      need_lock = true;
      agent = cpu_agents_[0];
      return true;
    }
  };

  bool src_lock, dst_lock;
  is_src_system = is_system_mem(source, src_agent, src_lock);
  is_dst_system = is_system_mem(dst, dst_agent, dst_lock);

  // CPU-CPU
  if (is_src_system && is_dst_system) {
    memcpy(dst, source, size);
    return HSA_STATUS_SUCCESS;
  }

  // Same GPU
  if (src_agent->node_id() == dst_agent->node_id()) return dst_agent->DmaCopy(dst, source, size);

  // GPU-CPU
  // Must ensure that system memory is visible to the GPU during the copy.
  const AMD::MemoryRegion* system_region =
      static_cast<const AMD::MemoryRegion*>(system_regions_fine_[0].get());

  void* gpuPtr = nullptr;
  const auto& locked_copy = [&](void*& ptr, core::Agent* locking_agent) {
    void* tmp;
    hsa_agent_t agent = locking_agent->public_handle();
    hsa_status_t err = system_region->Lock(1, &agent, ptr, size, 0, &tmp);
    if (err != HSA_STATUS_SUCCESS) throw AMD::hsa_exception(err, "Lock failed in hsa_memory_copy.");
    gpuPtr = ptr;
    ptr = tmp;
  };

  MAKE_SCOPE_GUARD([&]() {
    if (gpuPtr != nullptr) system_region->Unlock(gpuPtr);
  });

  if (src_lock) locked_copy(source, dst_agent);
  if (dst_lock) locked_copy(dst, src_agent);
  if (is_src_system) return dst_agent->DmaCopy(dst, source, size);
  if (is_dst_system) return src_agent->DmaCopy(dst, source, size);

  /*
  GPU-GPU - functional support, not a performance path.

  This goes through system memory because we have to support copying between non-peer GPUs
  and we can't use P2P pointers even if the GPUs are peers.  Because hsa_amd_agents_allow_access
  requires the caller to specify all allowed agents we can't assume that a peer mapped pointer
  would remain mapped for the duration of the copy.
  */
  void* temp = system_allocator_(size, 0, core::MemoryRegion::AllocateNoFlags, 0);
  MAKE_SCOPE_GUARD([&]() { system_deallocator_(temp); });
  hsa_status_t err = src_agent->DmaCopy(temp, source, size);
  if (err == HSA_STATUS_SUCCESS) err = dst_agent->DmaCopy(dst, temp, size);
  return err;
}

hsa_status_t Runtime::CopyMemory(void* dst, core::Agent* dst_agent, const void* src,
                                 core::Agent* src_agent, size_t size,
                                 std::vector<core::Signal*>& dep_signals,
                                 core::Signal& completion_signal) {
  auto lookupAgent = [this](core::Agent* agent, const void* ptr) {
    hsa_amd_pointer_info_t info = {};
    PtrInfoBlockData block = {};
    info.size = sizeof(info);
    hsa_status_t err = PtrInfo(ptr, &info, nullptr, nullptr, nullptr, &block);
    if (err != HSA_STATUS_SUCCESS)
      throw AMD::hsa_exception(err, "PtrInfo failed in hsa_memory_copy.");
    // Limit to IPC and GFX types for now.  These are the only types for which the application may
    // not posess a proper agent handle.
    if ((info.type != HSA_EXT_POINTER_TYPE_IPC) && (info.type != HSA_EXT_POINTER_TYPE_GRAPHICS)) {
      return agent;
    }
    return block.agentOwner;
  };

  const bool src_gpu = (src_agent->device_type() == core::Agent::DeviceType::kAmdGpuDevice);
  core::Agent* copy_agent = (src_gpu) ? src_agent : dst_agent;

  // Lookup owning agent if blit kernel is selected or if flag override is set.
  if ((dst_agent == src_agent) || flag().discover_copy_agents()) {
    dst_agent = lookupAgent(dst_agent, dst);
    src_agent = lookupAgent(src_agent, src);
  }
  return copy_agent->DmaCopy(dst, *dst_agent, src, *src_agent, size, dep_signals,
                             completion_signal);
}

hsa_status_t Runtime::CopyMemoryOnEngine(void* dst, core::Agent* dst_agent, const void* src,
                                         core::Agent* src_agent, size_t size,
                                         std::vector<core::Signal*>& dep_signals,
                                         core::Signal& completion_signal,
                                         hsa_amd_sdma_engine_id_t engine_id,
                                         bool force_copy_on_sdma) {
  const bool src_gpu = (src_agent->device_type() == core::Agent::DeviceType::kAmdGpuDevice);
  core::Agent* copy_agent = (src_gpu) ? src_agent : dst_agent;

  // engine_id is single bitset unique.
  int engine_offset = rocr::os::Ffs(engine_id);
  if (!engine_id || !!((engine_id >> engine_offset))) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  return copy_agent->DmaCopyOnEngine(dst, *dst_agent, src, *src_agent, size, dep_signals,
                                     completion_signal, engine_offset, force_copy_on_sdma);
}

hsa_status_t Runtime::CopyMemoryStatus(core::Agent* dst_agent, core::Agent* src_agent,
                                       uint32_t* engine_ids_mask) {
  const bool src_gpu = (src_agent->device_type() == core::Agent::DeviceType::kAmdGpuDevice);
  core::Agent* copy_agent = (src_gpu) ? src_agent : dst_agent;

  return copy_agent->DmaCopyStatus(*dst_agent, *src_agent, engine_ids_mask);
}

hsa_status_t Runtime::GetPreferredEngine(core::Agent* dst_agent, core::Agent* src_agent,
                                         uint32_t* recommended_ids_mask) {
  const bool src_gpu = (src_agent->device_type() == core::Agent::DeviceType::kAmdGpuDevice);
  core::Agent* copy_agent = (src_gpu) ? src_agent : dst_agent;

  return copy_agent->QueryPreferredEngine(*dst_agent, *src_agent, recommended_ids_mask);
}

hsa_status_t Runtime::FillMemory(void* ptr, uint32_t value, size_t count) {
  // Choose blit agent from pointer info
  hsa_amd_pointer_info_t info = {};
  uint32_t agent_count = 0;
  hsa_agent_t* accessible = nullptr;
  info.size = sizeof(info);
  MAKE_SCOPE_GUARD([&]() { free(accessible); });
  hsa_status_t err = PtrInfo(ptr, &info, malloc, &agent_count, &accessible);
  if (err != HSA_STATUS_SUCCESS) return err;

  ptrdiff_t endPtr = (ptrdiff_t)ptr + count * sizeof(uint32_t);

  // Check for GPU fill
  // Selects GPU fill for SVM and Locked allocations if a GPU address is given and is mapped.
  if (info.agentBaseAddress <= ptr &&
      endPtr <= (ptrdiff_t)info.agentBaseAddress + info.sizeInBytes) {
    core::Agent* blit_agent = core::Agent::Convert(info.agentOwner);
    if (blit_agent->device_type() != core::Agent::DeviceType::kAmdGpuDevice) {
      blit_agent = nullptr;
      for (uint32_t i = 0; i < agent_count; i++) {
        if (core::Agent::Convert(accessible[i])->device_type() ==
            core::Agent::DeviceType::kAmdGpuDevice) {
          blit_agent = core::Agent::Convert(accessible[i]);
          break;
        }
      }
    }
    if (blit_agent) return blit_agent->DmaFill(ptr, value, count);
  }

  // Host and unmapped SVM addresses copy via host.
  if (info.hostBaseAddress <= ptr && endPtr <= (ptrdiff_t)info.hostBaseAddress + info.sizeInBytes) {
    // fast-path memset check
    uint8_t byte = static_cast<uint8_t>(value);
    if ((uint32_t(byte) * 0x01010101u) == value) {
      std::memset(ptr, value, count * sizeof(uint32_t));
    } else {
      std::fill_n(static_cast<uint32_t*>(ptr), count, value);
    }
    return HSA_STATUS_SUCCESS;
  }

  return HSA_STATUS_ERROR_INVALID_ALLOCATION;
}

hsa_status_t Runtime::AllowAccess(uint32_t num_agents, const hsa_agent_t* agents, const void* ptr) {
  const AMD::MemoryRegion* amd_region = NULL;
  size_t alloc_size = 0;

  {
    std::lock_guard<std::shared_mutex> lock(memory_lock_);

    std::map<const void*, AllocationRegion>::const_iterator it = allocation_map_.find(ptr);

    if (it == allocation_map_.end()) {
      /* See if this address was mapped via VMM */
      return VMemoryMapAllowAccess(ptr, HSA_ACCESS_PERMISSION_RW, agents, num_agents);
    }

    amd_region = reinterpret_cast<const AMD::MemoryRegion*>(it->second.region);

    // Imported IPC handle entries inside allocation_map_ do not have an amd_region because they
    // were allocated in the other process. Access is already granted during IPCAttach().
    if (!amd_region) return HSA_STATUS_SUCCESS;

    alloc_size = it->second.size;
  }

  return amd_region->AllowAccess(num_agents, agents, ptr, alloc_size);
}

hsa_status_t Runtime::GetSystemInfo(hsa_system_info_t attribute, void* value) {
  switch (attribute) {
    case HSA_SYSTEM_INFO_VERSION_MAJOR:
      *((uint16_t*)value) = HSA_VERSION_MAJOR;
      break;
    case HSA_SYSTEM_INFO_VERSION_MINOR:
      *((uint16_t*)value) = HSA_VERSION_MINOR;
      break;
    case HSA_SYSTEM_INFO_TIMESTAMP: {
      *((uint64_t*)value) = os::ReadSystemClock();
      break;
    }
    case HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY: {
      assert(sys_clock_freq_ != 0 &&
             "Use of HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY before HSA "
             "initialization completes.");
      *(uint64_t*)value = sys_clock_freq_;
      break;
    }
    case HSA_SYSTEM_INFO_SIGNAL_MAX_WAIT:
      *((uint64_t*)value) = 0xFFFFFFFFFFFFFFFF;
      break;
    case HSA_SYSTEM_INFO_ENDIANNESS:
#if defined(HSA_LITTLE_ENDIAN)
      *((hsa_endianness_t*)value) = HSA_ENDIANNESS_LITTLE;
#else
      *((hsa_endianness_t*)value) = HSA_ENDIANNESS_BIG;
#endif
      break;
    case HSA_SYSTEM_INFO_MACHINE_MODEL:
#if defined(HSA_LARGE_MODEL)
      *((hsa_machine_model_t*)value) = HSA_MACHINE_MODEL_LARGE;
#else
      *((hsa_machine_model_t*)value) = HSA_MACHINE_MODEL_SMALL;
#endif
      break;
    case HSA_SYSTEM_INFO_EXTENSIONS: {
      memset(value, 0, sizeof(uint8_t) * 128);

      auto setFlag = [&](uint32_t bit) {
        assert(bit < 128 * 8 && "Extension value exceeds extension bitmask");
        uint index = bit / 8;
        uint subBit = bit % 8;
        ((uint8_t*)value)[index] |= 1 << subBit;
      };

      if (hsa_internal_api_table().finalizer_api.hsa_ext_program_finalize_fn != NULL) {
        setFlag(HSA_EXTENSION_FINALIZER);
      }

      if (hsa_internal_api_table().image_api.hsa_ext_image_create_fn != NULL) {
        setFlag(HSA_EXTENSION_IMAGES);
      }

      if (aqlprofile_lib_ != nullptr) {
        setFlag(HSA_EXTENSION_AMD_AQLPROFILE);
      }

      setFlag(HSA_EXTENSION_AMD_PROFILER);

      break;
    }
    case HSA_AMD_SYSTEM_INFO_BUILD_VERSION: {
      *(const char**)value = STRING(ROCR_BUILD_ID);
      break;
    }
    case HSA_AMD_SYSTEM_INFO_SVM_SUPPORTED: {
      bool ret = true;
      for (auto agent : gpu_agents_) {
        AMD::GpuAgent* gpu = (AMD::GpuAgent*)agent;
        ret &= (gpu->properties().Capability.ui32.SVMAPISupported == 1);
      }
      *(bool*)value = ret;
      break;
    }
    case HSA_AMD_SYSTEM_INFO_SVM_ACCESSIBLE_BY_DEFAULT: {
      *(bool*)value = core::Runtime::runtime_singleton_->XnackEnabled();
      break;
    }
    case HSA_AMD_SYSTEM_INFO_MWAITX_ENABLED: {
      *((bool*)value) = g_use_mwaitx;
      break;
    }
    case HSA_AMD_SYSTEM_INFO_DMABUF_SUPPORTED: {
      auto kfd_version = core::Runtime::runtime_singleton_->KfdVersion().version;

      // Implemented in KFD in 1.12
      if (kfd_version.KernelInterfaceMajorVersion > 1 ||
          (kfd_version.KernelInterfaceMajorVersion == 1 &&
           kfd_version.KernelInterfaceMinorVersion >= 12))
        *(reinterpret_cast<bool*>(value)) = true;
      else
        *(reinterpret_cast<bool*>(value)) = false;
      break;
    }
    case HSA_AMD_SYSTEM_INFO_VIRTUAL_MEM_API_SUPPORTED: {
      *((bool*)value) = core::Runtime::runtime_singleton_->VirtualMemApiSupported();
      break;
    }
    case HSA_AMD_SYSTEM_INFO_XNACK_ENABLED: {
      *((bool*)value) = core::Runtime::runtime_singleton_->XnackEnabled();
      break;
    }
    case HSA_AMD_SYSTEM_INFO_EXT_VERSION_MAJOR: {
      *((uint16_t*)value) = HSA_AMD_INTERFACE_VERSION_MAJOR;
      break;
    }
    case HSA_AMD_SYSTEM_INFO_EXT_VERSION_MINOR: {
      *((uint16_t*)value) = HSA_AMD_INTERFACE_VERSION_MINOR;
      break;
    }
    case HSA_AMD_SYSTEM_INFO_FABRIC_HANDLES_SUPPORTED: {
      bool ret = false;
      if (!gpu_agents_.empty()) {
        ret = true;
        for (auto agent : gpu_agents_) {
          AMD::GpuAgent* gpu = (AMD::GpuAgent*)agent;
          ret &= (gpu->properties().FabricHandleSupported == 1);
        }
      }
      *(bool*)value = ret;
      break;
    }
    case HSA_AMD_SYSTEM_INFO_HOST_ALLOC_DMA_BUF_SUPPORTED: {
      // Host memory DMA-BUF allocation via vmem APIs requires:
      //  - Virtual Memory APIs supported by the driver
      //  - At least one GPU agent (needed for DRM operations)
      //  - A non-DXG backend. The DXG thunk has no hsaKmtQueryDmaBufInfo, so the import side
      //    cannot recover a host location even on WSL, where allocation itself does work --
      //    that weaker capability is HSA_AMD_SYSTEM_INFO_HOST_VMEM_ALLOC_SUPPORTED.
      auto* runtime = core::Runtime::runtime_singleton_;
      *((bool*)value) = runtime->VirtualMemApiSupported() && !runtime->gpu_agents().empty() &&
                        !runtime->thunkLoader()->IsDXG();
      break;
    }
    case HSA_AMD_SYSTEM_INFO_HOST_VMEM_ALLOC_SUPPORTED: {
      // Allocation only -- no DMA-BUF export/import implied. WSL/DXG serves host views
      // through D3DKMTLock2, so it qualifies here while the DMA-BUF query above stays false.
      // The CPU view entry points are optional, so an older librocdxg loads with them null;
      // without both, ROCr cannot place or revoke a host view and must report no support.
      auto* runtime = core::Runtime::runtime_singleton_;
      const bool wsl_host_view = runtime->thunkLoader()->IsWslDxg() &&
                                 HSAKMT_CALL(hsaKmtMemoryCpuMapToVa) != nullptr &&
                                 HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa) != nullptr;
      *((bool*)value) = runtime->VirtualMemApiSupported() && !runtime->gpu_agents().empty() &&
                        (!runtime->thunkLoader()->IsDXG() || wsl_host_view);
      break;
    }
    default:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::GetSignalEventId(hsa_signal_t signal, uint32_t* event_id) {
  core::Signal* coreSignal = core::Signal::Convert(signal);
  *event_id = coreSignal->EopEvent() ? coreSignal->EopEvent()->EventId : 0;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::SetAsyncSignalHandler(hsa_signal_t signal, hsa_signal_condition_t cond,
                                            hsa_signal_value_t value,
                                            hsa_amd_signal_handler handler, void* arg) {
  bool exception = false;

  if (signal.handle) {
    // Indicate that this signal is in use.
    hsa_signal_handle(signal)->Retain();

    core::Signal* coreSignal = core::Signal::Convert(signal);
    exception = !!(coreSignal->EopEvent() &&
                   coreSignal->EopEvent()->EventData.EventType != HSA_EVENTTYPE_SIGNAL);
  }

  // Lazy initializer asyncExceptions_ and asyncSignals_ will be constructed on first dereference
  struct AsyncEventsInfo* asyncInfo =
      exception ? (*asyncExceptions_).get() : (*asyncSignals_).get();

  asyncInfo->new_events.PushBack(signal, cond, value, handler, arg);

  hsa_signal_handle(asyncInfo->control.wake)->StoreReleaseAndNotify(1);

  return HSA_STATUS_SUCCESS;
}

void Runtime::WakeAsyncSignalMonitor() {
  // Notify unconditionally, as SetAsyncSignalHandler() does, so a monitor about to park can't
  // miss it. Like SetAsyncSignalHandler(), this assumes waiters are gone before teardown.
  if (!asyncSignals_.empty())
    hsa_signal_handle((*asyncSignals_)->control.wake)->StoreReleaseAndNotify(1);
}

hsa_status_t Runtime::InteropMap(uint32_t num_agents, Agent** agents, hsa_handle_t handle,
                                 hsa_interop_map_flag_t flags, size_t size_hint, size_t* size,
                                 void** ptr, size_t* metadata_size, const void** metadata) {
  constexpr int tinyArraySize = 8;
  HsaGraphicsResourceInfo info{};
  info.SizeHintInBytes = size_hint;

  HSAuint32 short_nodes[tinyArraySize];
  HSAuint32* nodes = short_nodes;

  static_assert(sizeof(HSAint64) >= sizeof(handle), "HSAint64 too small for interop_handle");
  HSAint64 resource_handle =
#ifdef _WIN32
      static_cast<HSAint64>(reinterpret_cast<uintptr_t>(handle));
#else
      static_cast<HSAint64>(handle);
#endif

  if (num_agents > tinyArraySize) {
    nodes = new HSAuint32[num_agents];
  }
  MAKE_SCOPE_GUARD([&]() {
    if (num_agents > tinyArraySize) delete[] nodes;
  });

  for (uint32_t i = 0; i < num_agents; i++) {
    if (agents[i]->driver().kernel_driver_type_ != DriverType::KFD) {
      return HSA_STATUS_ERROR_INVALID_AGENT;
    }
    agents[i]->GetInfo(static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DRIVER_NODE_ID), &nodes[i]);
  }

  const HSA_REGISTER_MEM_FLAGS reg_flags = {
      .ui32 = {.kmtHandle = ((flags & HSA_INTEROP_MAP_FLAG_KMT_HANDLE) != 0)}};

  auto status = HSAKMT_CALL(
      hsaKmtRegisterGraphicsHandleToNodesExt(resource_handle, &info, num_agents, nodes, reg_flags));
  if (status != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  assert(num_agents > 0);
  auto& driver = agents[0]->driver();

  uint64_t altAddress;
  HsaMemFlags mem_flags;
  mem_flags.Value = 0;
  mem_flags.ui32.CoarseGrain = 1;
  mem_flags.ui32.PageSize = HSA_PAGE_SIZE_64KB;
  if (driver.MakeMemoryResident(info.MemoryAddress, info.SizeInBytes, &altAddress, &mem_flags,
                                num_agents, nodes) != HSA_STATUS_SUCCESS) {
    mem_flags.ui32.PageSize = HSA_PAGE_SIZE_4KB;
    if (driver.MakeMemoryResident(info.MemoryAddress, info.SizeInBytes, &altAddress, &mem_flags,
                                  num_agents, nodes) != HSA_STATUS_SUCCESS) {
      driver.DeregisterMemory(info.MemoryAddress);
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    }
  }

  if (metadata_size != NULL) *metadata_size = info.MetadataSizeInBytes;
  if (metadata != NULL) *metadata = info.Metadata;

  *size = info.SizeInBytes;
  *ptr = info.MemoryAddress;

  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  allocation_map_[info.MemoryAddress] = AllocationRegion(
      nullptr, info.SizeInBytes, info.SizeInBytes, core::MemoryRegion::AllocateNoFlags);

  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::InteropUnmap(void* ptr) {
  auto& driver = core::Runtime::runtime_singleton_->AgentDriver(DriverType::KFD);

  // Hold the lock until the entry is erased: once DeregisterMemory returns, a concurrent
  // InteropMap may be handed the same address, and must not be able to insert its entry before
  // this one is gone.
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  auto it = allocation_map_.find(ptr);
  if (it == allocation_map_.end()) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  hsa_status_t err = driver.MakeMemoryUnresident(ptr);
  if (err != HSA_STATUS_SUCCESS) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  err = driver.DeregisterMemory(ptr);
  if (err != HSA_STATUS_SUCCESS) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  allocation_map_.erase(it);
  return HSA_STATUS_SUCCESS;
}

void Runtime::MarkReservedAddressSvm(const void* ptr, size_t size) {
  if (ptr == nullptr || size == 0) return;

  const uint8_t* start = reinterpret_cast<const uint8_t*>(ptr);
  const uint8_t* end = start + size;

  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  auto it = reserved_address_map_.upper_bound(ptr);
  if (it != reserved_address_map_.begin()) --it;

  for (; it != reserved_address_map_.end(); ++it) {
    const uint8_t* range_start = reinterpret_cast<const uint8_t*>(it->first);
    const uint8_t* range_end = range_start + it->second.size;
    if (range_end <= start) continue;
    if (range_start >= end) break;
    it->second.svm_attrib = true;
  }
}

/* This should be called memory_lock_ held */
Runtime::AddressHandle* Runtime::VMemoryFindReservedAddressHandle(const void* va) {
  auto reservedAddressIt = reserved_address_map_.upper_bound(va);
  if (reservedAddressIt != reserved_address_map_.begin()) {
    reservedAddressIt--;
    if ((reservedAddressIt->first <= va) &&
        ((reinterpret_cast<const uint8_t*>(va)) <=
         (reinterpret_cast<const uint8_t*>(reservedAddressIt->first) +
          reservedAddressIt->second.size))) {
      return &(reservedAddressIt->second);
    }
  }
  return nullptr;
}

/* This should be called memory_lock_ held */
hsa_status_t Runtime::VMemoryPtrInfo(const void* ptr, hsa_amd_pointer_info_t* info,
                                     void* (*alloc)(size_t), uint32_t* num_agents_accessible,
                                     hsa_agent_t** accessible) {
  /* Check if this memory was allocated via VMM */
  auto mappedHandleIt = mapped_handle_map_.upper_bound(ptr);
  if (mappedHandleIt != mapped_handle_map_.begin()) {
    mappedHandleIt--;

    if ((reinterpret_cast<const uint8_t*>(mappedHandleIt->first) + mappedHandleIt->second.size) >
        ptr) {
      /* Allocation found */
      info->type = HSA_EXT_POINTER_TYPE_HSA_VMEM;
      // Report the mapping the pointer lies in, as for other allocations: callers pair the base
      // with sizeInBytes, so an interior pointer must not be reported as the base.
      info->agentBaseAddress = const_cast<void*>(mappedHandleIt->first);
      info->hostBaseAddress = const_cast<void*>(mappedHandleIt->first);
      info->sizeInBytes = mappedHandleIt->second.size;
      info->registered = true;

      // Handles imported from another process (dmabuf or fabric) carry no local region: the
      // owning agent and the allocation's memory flags belong to the exporter. Report those as
      // unset instead of resolving them through MemoryHandle::region, which is NULL here.
      const AMD::MemoryRegion* memRegion =
          mappedHandleIt->second.mem_handle->imported
              ? nullptr
              : static_cast<const AMD::MemoryRegion*>(mappedHandleIt->second.mem_handle->region);
      info->agentOwner = {};
      info->global_flags = 0;
      info->alloc_flags = 0;

      if (memRegion != nullptr) {
        info->agentOwner = mappedHandleIt->second.mem_handle->agentOwner()->public_handle();

        // Populate global_flags from the backing region's mem_flags.
        const HsaMemFlags& regionFlags = memRegion->mem_flags();
        info->global_flags = regionFlags.ui32.CoarseGrain
            ? HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED
            : HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED;
        info->global_flags |= (regionFlags.ui32.Uncached || memRegion->kernarg())
            ? HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT
            : 0;
        info->global_flags |= regionFlags.ui32.ExtendedCoherent
            ? HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED
            : 0;

        if (regionFlags.ui32.ReadOnly)
          info->alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_READONLY;
        if (regionFlags.ui32.ExecuteAccess)
          info->alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_EXECUTABLE;
        if (regionFlags.ui32.HostAccess)
          info->alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_HOST_ACCESS;
        if (regionFlags.ui32.AtomicAccessFull)
          info->alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_ATOMIC_FULL;
        if (regionFlags.ui32.AtomicAccessPartial)
          info->alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_ATOMIC_PARTIAL;
      }

      // Populate alloc_flags from AllocateFlags stored in MemoryHandle.
      MemoryRegion::AllocateFlags af = mappedHandleIt->second.mem_handle->alloc_flag;
      if (af & core::MemoryRegion::AllocateExecutable)
        info->alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_EXECUTABLE;
      if (af & core::MemoryRegion::AllocateContiguous)
        info->alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_CONTIGUOUS;
      if (af & core::MemoryRegion::AllocateNonPaged)
        info->alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_NONPAGED;

      if (alloc && num_agents_accessible && accessible) {
        std::vector<hsa_agent_t> allowed_agents;

        for (auto agentPermsIt = mappedHandleIt->second.allowed_agents.begin();
             agentPermsIt != mappedHandleIt->second.allowed_agents.end(); agentPermsIt++) {
          if ((*agentPermsIt).second.permissions != HSA_ACCESS_PERMISSION_NONE)
            allowed_agents.push_back((*agentPermsIt).second.targetAgent->public_handle());
        }

        *num_agents_accessible = allowed_agents.size();

        if (allowed_agents.empty()) {
          *accessible = nullptr;
        } else {
          AMD::callback_t<decltype(alloc)> Alloc(alloc);

          *accessible = (hsa_agent_t*)Alloc(sizeof(hsa_agent_t) * allowed_agents.size());
          if ((*accessible) == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

          memcpy(*accessible, allowed_agents.data(), sizeof(hsa_agent_t) * allowed_agents.size());
        }
      }

      return HSA_STATUS_SUCCESS;
    }
  }

  /* This is not a mapped address. Check if it is a reserved address range */
  auto addressHandle = VMemoryFindReservedAddressHandle(ptr);
  if (addressHandle) {
    /*
     * Reservations that have had hsa_amd_svm_attributes_set applied are backed
     * by SVM system memory. Bare reservations have no backing.
     */
    info->type = addressHandle->svm_attrib ? HSA_EXT_POINTER_TYPE_SVM
                                           : HSA_EXT_POINTER_TYPE_RESERVED_ADDR;
    info->hostBaseAddress = addressHandle->os_addr;
    // The driver query supplies an agent address when it recognizes the
    // reservation. Until then the agent base stays null. Fill and copy treat a
    // non-null agent base as a mapped allocation and require an owner.
    info->agentBaseAddress = nullptr;
    info->sizeInBytes = addressHandle->size;
    info->registered = addressHandle->registered;
    info->agentOwner = {};
    info->global_flags = 0;
    info->alloc_flags = 0;

    if (num_agents_accessible) {
      *num_agents_accessible = 0;
    }
    return HSA_STATUS_SUCCESS;
  }
  /* Allocation not found */
  info->type = HSA_EXT_POINTER_TYPE_UNKNOWN;

  /* This is a helper function, return error to indicate ptr not found */
  return HSA_STATUS_ERROR;
}

hsa_status_t Runtime::PtrInfo(const void* ptr, hsa_amd_pointer_info_t* info, void* (*alloc)(size_t),
                              uint32_t* num_agents_accessible, hsa_agent_t** accessible,
                              PtrInfoBlockData* block_info) {
  static_assert(
      static_cast<int>(HSA_POINTER_UNKNOWN) == static_cast<int>(HSA_EXT_POINTER_TYPE_UNKNOWN),
      "Thunk pointer info mismatch");
  static_assert(
      static_cast<int>(HSA_POINTER_ALLOCATED) == static_cast<int>(HSA_EXT_POINTER_TYPE_HSA),
      "Thunk pointer info mismatch");
  static_assert(static_cast<int>(HSA_POINTER_REGISTERED_USER) ==
                    static_cast<int>(HSA_EXT_POINTER_TYPE_LOCKED),
                "Thunk pointer info mismatch");
  static_assert(static_cast<int>(HSA_POINTER_REGISTERED_GRAPHICS) ==
                    static_cast<int>(HSA_EXT_POINTER_TYPE_GRAPHICS),
                "Thunk pointer info mismatch");

  HsaPointerInfo thunkInfo;
  uint32_t* mappedNodes = nullptr;

  hsa_amd_pointer_info_t retInfo = {0};

  // check output struct has an initialized size.
  if (info->size == 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  retInfo.size = Min(size_t(info->size), sizeof(hsa_amd_pointer_info_t));

  bool returnListData =
      ((alloc != nullptr) && (num_agents_accessible != nullptr) && (accessible != nullptr));

  bool allocation_map_entry_found = false;

  // Driver that described ptr. Node ids are unique only within a driver, so a node id is matched
  // only against agents of that driver's type.
  const Driver* ptr_driver = nullptr;
  auto same_driver = [&](const Agent* agent) {
    return agent->driver().kernel_driver_type_ == ptr_driver->kernel_driver_type_;
  };
  auto first_agent = [&](uint32_t node, bool enabled_only) -> Agent* {
    auto it = agents_by_node_.find(node);
    if (it == agents_by_node_.end()) return nullptr;
    for (auto agent : it->second)
      if (same_driver(agent) && (!enabled_only || agent->Enabled())) return agent;
    return nullptr;
  };

  {  // memory_lock protects access to the NMappedNodes array and fragment user data since these may
     // change with calls to memory APIs.
    std::lock_guard<std::shared_mutex> lock(memory_lock_);

    if (VMemoryPtrInfo(ptr, &retInfo, alloc, num_agents_accessible, accessible) ==
        HSA_STATUS_SUCCESS) {
      /*
       * An unregistered reservation falls through to the driver query, including
       * after hsa_amd_svm_attributes_set has changed its type to SVM. That is the
       * query these NO_REGISTER addresses went through before. A registered
       * reservation, bare or SVM, is fully described here.
       */
      const bool query_driver = !retInfo.registered &&
          (retInfo.type == HSA_EXT_POINTER_TYPE_RESERVED_ADDR ||
           retInfo.type == HSA_EXT_POINTER_TYPE_SVM);
      if (!query_driver) {
        memcpy(info, &retInfo, retInfo.size);
        return HSA_STATUS_SUCCESS;
      }
    }

    // Ask the driver of the agent that owns the allocation. Memory the runtime has no record of
    // is KFD's.
    const AllocationRegion* record = nullptr;
    auto entry = allocation_map_.upper_bound(ptr);
    if (entry != allocation_map_.begin()) {
      --entry;
      if (ptr < reinterpret_cast<const uint8_t*>(entry->first) + entry->second.size)
        record = &entry->second;
    }
    const Driver* driver = nullptr;
    if (record != nullptr && record->region != nullptr) {
      driver = &record->region->owner()->driver();
    } else {
      for (const auto& d : agent_drivers_) {
        if (d->kernel_driver_type_ == DriverType::KFD) {
          driver = d.get();
          break;
        }
      }
    }
    if (driver != nullptr) {
      const bool described =
          driver->QueryPointerInfo(ptr, record ? record->region : nullptr,
                                   record ? record->alloc_flags : MemoryRegion::AllocateNoFlags,
                                   (record && record->region) ? &record->driver_handle : nullptr,
                                   &thunkInfo) == HSA_STATUS_SUCCESS;
      if (described) ptr_driver = driver;
    }
    if (ptr_driver == nullptr) {
      if (retInfo.type == HSA_EXT_POINTER_TYPE_RESERVED_ADDR ||
          retInfo.type == HSA_EXT_POINTER_TYPE_SVM) {
        /* NO_REGISTER reservation. The driver has no object for it, whether or
         * not hsa_amd_svm_attributes_set has run. Keep the reservation record:
         * RESERVED_ADDR until attributes are set, SVM afterwards.
         */
        memcpy(info, &retInfo, retInfo.size);
        return HSA_STATUS_SUCCESS;
      }
      retInfo.type = HSA_EXT_POINTER_TYPE_UNKNOWN;
      memcpy(info, &retInfo, retInfo.size);
      return HSA_STATUS_SUCCESS;
    }

    if (returnListData) {
      assert(thunkInfo.NMappedNodes <= agents_by_node_.size() &&
             "PointerInfo: Thunk returned more than all agents in NMappedNodes.");
      mappedNodes = (uint32_t*)alloca(thunkInfo.NMappedNodes * sizeof(uint32_t));

      assert(thunkInfo.MappedNodes || thunkInfo.NMappedNodes == 0);
      if (thunkInfo.MappedNodes) {
        memcpy(mappedNodes, thunkInfo.MappedNodes, thunkInfo.NMappedNodes * sizeof(uint32_t));
      }
    }
    retInfo.type = (hsa_amd_pointer_type_t)thunkInfo.Type;
    retInfo.agentBaseAddress = reinterpret_cast<void*>(thunkInfo.GPUAddress);
    retInfo.hostBaseAddress = thunkInfo.CPUAddress;
    retInfo.sizeInBytes = thunkInfo.SizeInBytes;
    retInfo.registered = true;
    retInfo.userData = thunkInfo.UserData;
    retInfo.global_flags = thunkInfo.MemFlags.ui32.CoarseGrain
        ? HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED
        : HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED;
    // The device kernarg region is marked by the region, not by an Uncached thunk flag. Report it
    // the same way the pool does, so a tool that skips KERNARG_INIT memory (e.g. rocprofiler's
    // kernel replay snapshot) also skips these allocations.
    const bool region_kernarg = record != nullptr && record->region != nullptr &&
        static_cast<const AMD::MemoryRegion*>(record->region)->kernarg();
    retInfo.global_flags |= (thunkInfo.MemFlags.ui32.Uncached || region_kernarg)
        ? HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT
        : 0;
    retInfo.global_flags |= thunkInfo.MemFlags.ui32.ExtendedCoherent
        ? HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED
        : 0;

    // Populate alloc_flags from KFD HsaMemFlags.
    retInfo.alloc_flags = 0;
    if (thunkInfo.MemFlags.ui32.ExecuteAccess)
      retInfo.alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_EXECUTABLE;
    if (thunkInfo.MemFlags.ui32.Contiguous)
      retInfo.alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_CONTIGUOUS;
    if (thunkInfo.MemFlags.ui32.NonPaged)
      retInfo.alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_NONPAGED;
    if (thunkInfo.MemFlags.ui32.ReadOnly)
      retInfo.alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_READONLY;
    if (thunkInfo.MemFlags.ui32.HostAccess)
      retInfo.alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_HOST_ACCESS;
    if (thunkInfo.MemFlags.ui32.AtomicAccessFull)
      retInfo.alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_ATOMIC_FULL;
    if (thunkInfo.MemFlags.ui32.AtomicAccessPartial)
      retInfo.alloc_flags |= HSA_AMD_POINTER_INFO_ALLOC_FLAG_ATOMIC_PARTIAL;

    if (block_info != nullptr) {
      // Block_info reports the thunk allocation from which we may have suballocated.
      // For locked memory we want to return the host address since hostBaseAddress is used to
      // manipulate locked memory and it is possible that hostBaseAddress is different from
      // agentBaseAddress.
      // For device memory, hostBaseAddress is either equal to agentBaseAddress or is NULL when the
      // CPU does not have access.
      assert((retInfo.hostBaseAddress || retInfo.agentBaseAddress) &&
             "Thunk pointer info returned no base address.");
      block_info->base =
          (retInfo.hostBaseAddress ? retInfo.hostBaseAddress : retInfo.agentBaseAddress);
      block_info->length = retInfo.sizeInBytes;

      // Report the owning agent, even if such an agent is not usable in the process.
      block_info->agentOwner = first_agent(thunkInfo.Node, false);
      assert(block_info->agentOwner != nullptr && "Node id not found!");
    }
    auto fragment = allocation_map_.upper_bound(ptr);
    if (fragment != allocation_map_.begin()) {
      fragment--;
      if ((fragment->first <= ptr) &&
          (ptr <
           reinterpret_cast<const uint8_t*>(fragment->first) + fragment->second.size_requested)) {
        // The agent address of a block can differ from its host address, so offset it by the
        // fragment's position in the block. It need not point to host memory, hence uintptr_t.
        const uintptr_t block_base = reinterpret_cast<uintptr_t>(
            retInfo.hostBaseAddress ? retInfo.hostBaseAddress : retInfo.agentBaseAddress);
        const uintptr_t offset = reinterpret_cast<uintptr_t>(fragment->first) - block_base;
        retInfo.agentBaseAddress =
            reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(retInfo.agentBaseAddress) + offset);
        retInfo.hostBaseAddress = const_cast<void*>(fragment->first);
        retInfo.sizeInBytes = fragment->second.size_requested;
        retInfo.userData = fragment->second.user_ptr;
        allocation_map_entry_found = true;
      }
    }
  }  // end lock scope

  // Return type UNKNOWN for released fragments.  Do not report the underlying block info to users!
  if ((!allocation_map_entry_found) &&
      ((retInfo.type == HSA_EXT_POINTER_TYPE_HSA) || (retInfo.type == HSA_EXT_POINTER_TYPE_IPC))) {
    retInfo.type = HSA_EXT_POINTER_TYPE_UNKNOWN;
  }

  // IPC and Graphics memory may come from a node that does not have an agent in this process.
  // Ex. ROCR_VISIBLE_DEVICES or peer GPU is not supported by ROCm.
  retInfo.agentOwner.handle = 0;
  Agent* node_agent = first_agent(thunkInfo.Node, false);
  assert(node_agent != nullptr && "Node id not found!");
  if (Agent* owner = first_agent(thunkInfo.Node, true)) retInfo.agentOwner = owner->public_handle();

  // Correct agentOwner for locked memory.  Thunk reports the GPU that owns the
  // alias but users are expecting to see a CPU when the memory is system.
  if (retInfo.type == HSA_EXT_POINTER_TYPE_LOCKED) {
    if ((node_agent == nullptr) || (node_agent->device_type() != core::Agent::kAmdCpuDevice)) {
      retInfo.agentOwner = cpu_agents_[0]->public_handle();
    }
  }

  memcpy(info, &retInfo, retInfo.size);

  if (returnListData) {
    uint32_t count = 0;
    for (HSAuint32 i = 0; i < thunkInfo.NMappedNodes; i++) {
      assert(mappedNodes[i] <= max_node_id() &&
             "PointerInfo: Invalid node ID returned from thunk.");
      for (auto agent : agents_by_node_[mappedNodes[i]])
        if (same_driver(agent)) count++;
    }

    *num_agents_accessible = count;

    if (count == 0) {
      *accessible = nullptr;
    } else {
      AMD::callback_t<decltype(alloc)> Alloc(alloc);
      *accessible = (hsa_agent_t*)Alloc(sizeof(hsa_agent_t) * count);
      if ((*accessible) == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

      uint32_t index = 0;
      for (HSAuint32 i = 0; i < thunkInfo.NMappedNodes; i++) {
        for (auto agent : agents_by_node_[mappedNodes[i]]) {
          if (!same_driver(agent)) continue;
          (*accessible)[index] = agent->public_handle();
          index++;
        }
      }
    }
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::SetPtrInfoData(const void* ptr, void* userptr) {
  {  // Use allocation map if possible to handle fragments.
    std::lock_guard<std::shared_mutex> lock(memory_lock_);
    const auto& it = allocation_map_.find(ptr);
    if (it != allocation_map_.end()) {
      it->second.user_ptr = userptr;
      return HSA_STATUS_SUCCESS;
    }
  }
  // Cover entries not in the allocation map (graphics, lock,...)
  if (HSAKMT_CALL(hsaKmtSetMemoryUserData(ptr, userptr)) == HSAKMT_STATUS_SUCCESS)
    return HSA_STATUS_SUCCESS;
  return HSA_STATUS_ERROR_INVALID_ARGUMENT;
}

#define IPC_SOCK_SERVER_DMABUF_FD_HANDLE_LENGTH 64
#define IPC_SOCK_SERVER_NAME_LENGTH 32
// hsa_amd_ipc_memory_t handle[5] is unused by the DMA-BUF export layout and
// always zeroed by older runtimes via the memset in IPCCreate. New exporters
// publish the IPC socket server connection token there, tagged with this
// marker bit (tokens are 20 bits on Linux - kernel autobind names - and
// below 2^31 for Windows pids, so the tag cannot collide with a token).
// handle[2] keeps its legacy meaning (exporter pid). Importers connect by
// token when the marker is present and fall back to the legacy pid-derived
// "xhsa<pid>" socket name otherwise, preserving old-exporter -> new-importer
// interoperability.
#define IPC_HANDLE_TOKEN_MARKER 0x80000000u
#define IPC_SOCK_SERVER_CONN_CLOSE_HANDLE UINT64_MAX
void Runtime::AsyncIPCSockServerConnLoop(void*) {
  auto& ipc_sock_server_fd_ = runtime_singleton_->ipc_sock_server_fd_;
  auto& ipc_sock_server_conns_ = runtime_singleton_->ipc_sock_server_conns_;
  auto& ipc_sock_server_lock_ = runtime_singleton_->ipc_sock_server_lock_;

  char buf[IPC_SOCK_SERVER_DMABUF_FD_HANDLE_LENGTH];
  while (1) {
    os::IPCSocket conn = os::AcceptIPCConnection(ipc_sock_server_fd_);
    if (conn == os::INVALID_SOCKET_VALUE) continue;
    MAKE_SCOPE_GUARD([&]() { os::CloseIPCSocket(conn); });
    if (os::IPCSocketRead(conn, buf, sizeof(buf)) == -1) continue;

    uint64_t conn_handle = strtoull(buf, NULL, 10);
    if (conn_handle == IPC_SOCK_SERVER_CONN_CLOSE_HANDLE) break;

    {
      int dmabuf_fd = -1;
      uint64_t fragOffset;
      void* ptr = NULL;
      size_t len = 0;
      MAKE_SCOPE_GUARD([&]() { os::DmaBufClose(&dmabuf_fd); })
      std::lock_guard<std::mutex> lock(ipc_sock_server_lock_);
      for (auto& conns : ipc_sock_server_conns_) {
        if (conn_handle == conns.first) {
          ptr = reinterpret_cast<void*>(conn_handle);
          len = conns.second;
          break;
        }
      }

      if (!ptr) continue;

      int err = HSAKMT_CALL(hsaKmtExportDMABufHandle(ptr, len, &dmabuf_fd, &fragOffset));
      if (err != HSAKMT_STATUS_SUCCESS) continue;
      err = os::IPCSendHandle(conn, dmabuf_fd);
      if (err == -1) break;
      err = os::IPCSocketRead(conn, buf, sizeof(buf));
      if (err == -1) break;
    }
  }

  ipc_sock_server_conns_.clear();
  os::CloseIPCSocket(ipc_sock_server_fd_);
}

hsa_status_t Runtime::IPCCreate(void* ptr, size_t len, hsa_amd_ipc_memory_t* handle) {
  ROCR_TRACE_ENTER(rocr::LOG_IPC, "ptr=%p len=%zu handle=%p", ptr, len, (const void*)handle);

  static_assert(sizeof(hsa_amd_ipc_memory_t) == sizeof(HsaSharedMemoryHandle),
                "Thunk IPC mismatch.");

  const size_t pageSize = os::PageSize();

  // Reject sharing allocations larger than ~8TB due to thunk limitations.
  if (len > 0x7FFFFFFF000ull) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  memset(handle->handle, 0, sizeof(handle->handle));

  // Check for fragment sharing.
  PtrInfoBlockData block = {};
  hsa_amd_pointer_info_t info = {};
  info.size = sizeof(info);
  if (PtrInfo(ptr, &info, nullptr, nullptr, nullptr, &block) != HSA_STATUS_SUCCESS)
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  if (info.agentBaseAddress != ptr || info.sizeInBytes != len)
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  bool useFrag = (block.base != ptr || block.length != len);
  // Assume all pointers and blocks are 4Kb aligned.
  uint32_t fragOffset =
      (reinterpret_cast<uint8_t*>(ptr) - reinterpret_cast<uint8_t*>(block.base)) / pageSize;
  if (useFrag) {
    if (!IsMultipleOf(block.base, 2 * 1024 * 1024)) {
      assert(false && "Fragment's block not aligned to 2MB!");
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }

  if (!ipc_dmabuf_supported_) {
    HsaSharedMemoryHandle* sHandle = reinterpret_cast<HsaSharedMemoryHandle*>(handle);
    if (HSAKMT_CALL(hsaKmtShareMemory(block.base, block.length, sHandle)) != HSAKMT_STATUS_SUCCESS)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    hsa_status_t err = HSA_STATUS_SUCCESS;
    if (useFrag) {
      handle->handle[6] |= 0x80000000 | fragOffset;
      // Prevent realloction of fragment for better performance.
      std::shared_lock<std::shared_mutex> lock(memory_lock_);
      err = allocation_map_[ptr].region->IPCFragmentExport(ptr);
      assert(err == HSA_STATUS_SUCCESS && "Region inconsistent with address map.");
    }
    return err;
  }

  // User ptr as dmabuf FD handle ID for client to request the actual dmabuf FD.
  uint32_t dmaBufFdHandleLo = (reinterpret_cast<uint64_t>(ptr) & 0xffffffff);
  uint32_t dmaBufFdHandleHi = (reinterpret_cast<uint64_t>(ptr) >> 32);
  handle->handle[0] = dmaBufFdHandleLo;
  handle->handle[1] = dmaBufFdHandleHi;
  handle->handle[2] = os::GetProcessId();  // legacy socket server name handle

  Agent* agent = Agent::Convert(info.agentOwner);
  handle->handle[3] = agent->device_type() == Agent::kAmdCpuDevice;
  // System sub allocations are not supported for now.
  if (handle->handle[3] && useFrag) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  handle->handle[4] = agent->node_id();
  // handle[5] (the marker-tagged connection token) is stamped under
  // ipc_sock_server_lock_ after the server is known to exist; see below.
  if (useFrag) handle->handle[6] |= 0x80000000 | fragOffset;

  // Work around to defer export on import call to minimize FD creation.
  // Without this, a deferred export may fail due to the kernel mode driver not
  // holding the GEM object reference.
  // Export the dmabuf then close the file to get the reference to ensure the
  // deferred export will not run into this problem.
  int dmabuf_fd;
  uint64_t dmabufOffset;

  auto err = HSAKMT_CALL(hsaKmtExportDMABufHandle(ptr, len, &dmabuf_fd, &dmabufOffset));
  assert(dmabufOffset / pageSize == fragOffset && "DMA Buf inconsistent with pointer offset.");
  if (err != HSAKMT_STATUS_SUCCESS) return HSA_STATUS_ERROR;

  if (agent->device_type() == Agent::kAmdGpuDevice) {
    AMD::GpuAgent* agent_ = reinterpret_cast<AMD::GpuAgent*>(agent);

    auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::mt19937 gen(seed);
    std::uniform_int_distribution<uint32_t> distr(1, 1 << 15);
    handle->handle[7] = distr(gen);

    HsaHandleImportDesc desc;
    desc.device_handle = agent_->libThunkDev();
    desc.dmabuf_fd = static_cast<HSAint64>(dmabuf_fd);
    desc.type = HSA_EXTERNAL_HANDLE_DMA_BUF;
    desc.metadata = handle->handle[7];
    desc.mem = ptr;
    HsaHandleImportFlags hflags;
    hflags.ui32.IPCHandle = 1;
    hflags.ui32.SysMem = handle->handle[3];
    hflags.ui32.UpdateMetadata = 1;
    HsaHandleImportResult res = {};
    HSAKMT_STATUS status = HSAKMT_CALL(hsaKmtHandleImport(&desc, &res, &hflags));
    if (status != HSAKMT_STATUS_SUCCESS) {
      os::DmaBufClose(&dmabuf_fd);
      return HSA_STATUS_ERROR;
    }
    // Reuse token already stored on the BO
    if (res.metadata != 0) handle->handle[7] = res.metadata;
    // Release the imported BO handle immediately after setting metadata.
    // Using hsaKmtMemHandleFreePreserveMetadata instead of hsaKmtMemHandleFree
    // to preserve metadata for later IPC attach operations.
    HSAKMT_CALL(hsaKmtMemHandleFreePreserveMetadata(res.buf_handle));
  }

  os::DmaBufClose(&dmabuf_fd);

  std::unique_lock<std::mutex> lock(ipc_sock_server_lock_);

  // If another thread is already shutting down the old IPC socket server,
  // wait for that transition to complete before proceeding.
  while (ipc_sock_server_shutdown_in_progress_) {
    lock.unlock();
    std::this_thread::yield();
    lock.lock();
  }

  if (ipc_sock_server_conns_.empty()) {
    os::Thread old_thread = nullptr;

    // If all prior IPC exports were freed, the map can be empty while the
    // old server thread is still blocked in accept(). Transition shutdown
    // state under the lock so only one creator tears it down.
    if (ipc_sock_server_thread_) {
      old_thread = ipc_sock_server_thread_;
      ipc_sock_server_shutdown_in_progress_ = true;
    }

    if (old_thread) {
      lock.unlock();
      // Wake up the server thread blocked in accept() by sending close signal
      IPCClientImport(os::GetProcessId(), IPC_SOCK_SERVER_CONN_CLOSE_HANDLE, 0, nullptr,
                      nullptr, nullptr, false, 0,
                      IPC_HANDLE_TOKEN_MARKER | ipc_sock_server_token_);
      os::WaitForThread(old_thread);
      os::CloseThread(old_thread);
      lock.lock();

      ipc_sock_server_thread_ = nullptr;
      ipc_sock_server_fd_ = os::INVALID_SOCKET_VALUE;
      ipc_sock_server_shutdown_in_progress_ = false;
    }

    // Re-check after unlock/relock because another thread could have created
    // the server while we were waiting for the old thread to exit.
    if (ipc_sock_server_conns_.empty() && !ipc_sock_server_thread_) {
      // The OS layer generates a collision-free server name and returns the
      // connection token for importers (Linux: kernel-autobound abstract
      // socket name, unique per network namespace; Windows: process id).
      // Pid-derived names collide across containers that share a network
      // namespace while having separate pid namespaces.
      ipc_sock_server_fd_ = os::CreateIPCServerUnique(&ipc_sock_server_token_, 1);
      assert(ipc_sock_server_fd_ != os::INVALID_SOCKET_VALUE &&
             "DMA buffer could not"
             "be exported for IPC!");
      if (ipc_sock_server_fd_ == os::INVALID_SOCKET_VALUE) return HSA_STATUS_ERROR;

      ipc_sock_server_thread_ = os::CreateThread(AsyncIPCSockServerConnLoop, NULL);
      if (!ipc_sock_server_thread_) {
        ipc_sock_server_conns_.clear();
        os::CloseIPCSocket(ipc_sock_server_fd_);
        ipc_sock_server_fd_ = os::INVALID_SOCKET_VALUE;
        return HSA_STATUS_ERROR;
      }
    }
  }
  // Publish the live server's connection token (tagged with the marker bit)
  // so new importers can connect by token; handle[2] already carries the
  // legacy pid-derived name for older importers. Read under
  // ipc_sock_server_lock_: the token changes whenever the server is torn
  // down and recreated. Tokens are 20 bits on Linux; a theoretical Windows
  // pid >= 2^31 falls back to the legacy name, which is identical there.
  if (ipc_sock_server_token_ < IPC_HANDLE_TOKEN_MARKER)
    handle->handle[5] = IPC_HANDLE_TOKEN_MARKER | ipc_sock_server_token_;
  ipc_sock_server_conns_[reinterpret_cast<uint64_t>(ptr)] = len;

  // TODO: fragment block discard for better memory performance causes memory violations
  // with DMABuf export even when synchronously called. Bypass for now.

  // The handle contents are a capability token and are deliberately not logged.
  LogDebug(rocr::LOG_IPC, "IPCCreate: ptr=%p len=%zu", ptr, len);

  ROCR_TRACE_EXIT(rocr::LOG_IPC, " -> HSA_STATUS_SUCCESS");
  return HSA_STATUS_SUCCESS;
}

void Runtime::ReleaseImportHandles(HsaMemoryObjectHandle owner,
                                   const std::vector<AllocationRegion::PeerImport>& peers) {
  // hsaKmtMemHandleFreePreserveMetadata is chosen over hsaKmtMemHandleFree because the latter
  // clears the exporter's IPC token, which an importer does not own.
  for (const auto& peer : peers) {
    if (HSAKMT_CALL(hsaKmtMemHandleFreePreserveMetadata(peer.thunk_bo)) != HSAKMT_STATUS_SUCCESS)
      debug_warning(false && "Peer dma-buf handle release failed");
  }
  if (HSAKMT_CALL(hsaKmtMemHandleFreePreserveMetadata(owner)) != HSAKMT_STATUS_SUCCESS)
    debug_warning(false && "Owner dma-buf handle release failed");
}

int Runtime::IPCClientImport(uint32_t conn_handle, uint64_t dmabuf_fd_handle, unsigned int numNodes,
                             HSAuint32* nodes, void** importAddress, HSAuint64* importSize,
                             bool isDmabufSysmem, uint32_t shared_handle, uint32_t token_word) {
  std::chrono::milliseconds timeout(10000);
  std::chrono::milliseconds retryInterval(1);
  os::IPCSocket socket_fd;
  if (token_word & IPC_HANDLE_TOKEN_MARKER) {
    // New exporter: handle[5] carries the marker-tagged server connection
    // token; the OS layer maps it to the name.
    socket_fd = os::ConnectToIPCServerByToken(token_word & ~IPC_HANDLE_TOKEN_MARKER, timeout,
                                              retryInterval);
  } else {
    // Legacy exporter (handle[5] zeroed): connect to the pid-derived
    // abstract socket name, exactly as pre-token runtimes do.
    char socketName[IPC_SOCK_SERVER_NAME_LENGTH];
    snprintf(socketName, IPC_SOCK_SERVER_NAME_LENGTH, "xhsa%i", conn_handle);
    socket_fd = os::ConnectToIPCServer(socketName, timeout, retryInterval);
  }
  assert(socket_fd != os::INVALID_SOCKET_VALUE && "Connection to export DMA buffer not made!");
  if (socket_fd == os::INVALID_SOCKET_VALUE) return -1;

  std::chrono::seconds rcvtimeout(10);
  os::SetIPCSocketRecvTimeout(socket_fd, rcvtimeout);

  MAKE_SCOPE_GUARD([&]() { os::CloseIPCSocket(socket_fd); });

  char buf[IPC_SOCK_SERVER_DMABUF_FD_HANDLE_LENGTH];
  memset(buf, 0, sizeof(buf));

  snprintf(buf, sizeof(buf), "%" PRIu64, dmabuf_fd_handle);
  if (os::IPCSocketWrite(socket_fd, buf, sizeof(buf)) == -1) return -1;

  if (dmabuf_fd_handle == IPC_SOCK_SERVER_CONN_CLOSE_HANDLE) return 0;

  int dmabuf_fd = static_cast<int>(os::IPCRecvHandle(socket_fd));
  if (dmabuf_fd == -1) return -1;
  MAKE_SCOPE_GUARD([&]() { os::DmaBufClose(&dmabuf_fd); });

  HsaGraphicsResourceInfo info{};
  HSA_REGISTER_MEM_FLAGS regFlags{0};
  regFlags.ui32.requiresVAddr = !isDmabufSysmem;
  int err = HSAKMT_CALL(hsaKmtRegisterGraphicsHandleToNodesExt(static_cast<HSAuint64>(dmabuf_fd),
                                                               &info, numNodes, nodes, regFlags));
  if (err == HSAKMT_STATUS_SUCCESS) {
    *importAddress = info.MemoryAddress;
    *importSize = info.SizeInBytes;

    if (isDmabufSysmem) HSAKMT_CALL(hsaKmtDeregisterMemory(*importAddress));

    AMD::GpuAgent* agent = reinterpret_cast<AMD::GpuAgent*>(agents_by_node_[info.NodeId][0]);

    HsaHandleImportDesc desc;
    desc.device_handle = agent->libThunkDev();
    desc.dmabuf_fd = static_cast<HSAint32>(dmabuf_fd);
    desc.type = HSA_EXTERNAL_HANDLE_DMA_BUF;
    desc.metadata = static_cast<HSAuint32>(shared_handle);
    desc.mem = *importAddress;
    HsaHandleImportFlags hflags;
    hflags.ui32.IPCHandle = 1;
    hflags.ui32.SysMem = isDmabufSysmem;
    hflags.ui32.UpdateMetadata = 0;
    HsaHandleImportResult res = {};
    HSAKMT_STATUS status = HSAKMT_CALL(hsaKmtHandleImport(&desc, &res, &hflags));
    if (status != HSAKMT_STATUS_SUCCESS) {
      fprintf(stderr, "IPC Client Import: Invalid IPC handle! expected %u, got %u\n", shared_handle,
              res.metadata);
      return -1;
    }

    // For system memory imports, store the BO handle for later CPU mapping.
    // For GPU memory imports, free the handle immediately - its only used
    // for metadata validation; the actual GPU registration is done by
    // hsaKmtRegisterGraphicsHandleToNodesExt and is cleaned up via
    // hsaKmtDeregisterMemory in IPCDetach.
    if (isDmabufSysmem) {
      // The importing process can touch this buffer from any GPU, and
      // hsaKmtMemoryVaMap only maps a buffer object into the device that owns
      // it, so every DRM device needs an import of its own. An import on
      // another device is a fresh buffer object with no IPC metadata to check.
      HsaHandleImportFlags peerFlags = hflags;
      peerFlags.ui32.IPCHandle = 0;

      std::vector<AllocationRegion::PeerImport> peerImports;
      std::vector<HsaAMDGPUDeviceHandle> importedDevices;

      HSAuint32 ownerNode = AllocationRegion::kNodeUnmapped;

      if (thunkLoader()->IsDXG()) {
        // Peer imports are unsupported by the current DXG thunk, which assigns the mapping
        // address itself in ReserveIPCSysMem. ownerNode is still set so IPCDetach runs the
        // unmap.
        ownerNode = agent->node_id();
      } else {
        for (core::Agent* peer : gpu_agents_) {
          HsaHandleImportDesc peerDesc = desc;
          peerDesc.device_handle = reinterpret_cast<AMD::GpuAgent*>(peer)->libThunkDev();
          if (peerDesc.device_handle == desc.device_handle) {
            // The import above covers every node of the exporting device.
            if (ownerNode == AllocationRegion::kNodeUnmapped) ownerNode = peer->node_id();
            continue;
          }
          // A GPU in a multi-partition mode such as CPX exposes several agents on one device,
          // and a second map of the same address in its VM would fail.
          if (std::find(importedDevices.begin(), importedDevices.end(), peerDesc.device_handle) !=
              importedDevices.end())
            continue;

          // An attach naming no agents grants every agent access, so a device
          // that cannot import the buffer fails the attach.
          HsaHandleImportResult peerRes = {};
          if (HSAKMT_CALL(hsaKmtHandleImport(&peerDesc, &peerRes, &peerFlags)) !=
              HSAKMT_STATUS_SUCCESS) {
            fprintf(stderr, "IPC Client Import: dma-buf import failed on node %u\n",
                    peer->node_id());
            ReleaseImportHandles(res.buf_handle, peerImports);
            return -1;
          }
          importedDevices.push_back(peerDesc.device_handle);
          peerImports.push_back({peer->node_id(), peerRes.buf_handle});
        }
      }

      std::lock_guard<std::shared_mutex> lock(memory_lock_);
      auto [it, inserted] = allocation_map_.try_emplace(
          *importAddress, nullptr, *importSize, *importSize, core::MemoryRegion::AllocateNoFlags);
      if (!inserted && it->second.thunk_bo)
        ReleaseImportHandles(it->second.thunk_bo, it->second.thunk_peer_imports);
      it->second.thunk_bo = res.buf_handle;
      it->second.thunk_node_id = ownerNode;
      it->second.thunk_peer_imports = std::move(peerImports);
    } else {
      HSAKMT_CALL(hsaKmtMemHandleFreePreserveMetadata(res.buf_handle));
    }
  }

  // Ping socket server to close exporter
  if (os::IPCSocketWrite(socket_fd, buf, sizeof(buf)) == -1) return -1;
  return err;
}

hsa_status_t Runtime::IPCAttach(const hsa_amd_ipc_memory_t* handle, size_t len, uint32_t num_agents,
                                Agent** agents, void** mapped_ptr) {
  ROCR_TRACE_ENTER(rocr::LOG_IPC, "handle=%p len=%zu num_agents=%u", (const void*)handle, len,
                   num_agents);

  static const int tinyArraySize = 8;
  void* importAddress;
  HSAuint64 importSize;
  uint64_t dmaBufFDHandle = 0;
  hsa_amd_ipc_memory_t importHandle = *handle;

  // Extract fragment info
  bool isFragment = false;
  uint32_t fragOffset = 0;

  // Records the imported allocation in allocation_map_. For a fragment export, the address and
  // length are narrowed to the shared sub-range first.
  auto registerImport = [&](HsaMemoryObjectHandle new_thunk_bo,
                            HSAuint32 node_id = AllocationRegion::kNodeUnmapped,
                            std::vector<AllocationRegion::PeerImport> peer_imports = {},
                            std::optional<void*> intermediateAddr = std::nullopt) {
    if (isFragment) {
      importAddress = reinterpret_cast<uint8_t*>(importAddress) + fragOffset;
      len = Min(len, importSize - fragOffset);
    }
    std::lock_guard<std::shared_mutex> lock(memory_lock_);
    // IPCClientImport recorded the handles under a temporary address, since the caller-visible
    // one was not known yet. Removing that entry here stops the registration below from finding
    // those handles and releasing what it will store.
    if (intermediateAddr) allocation_map_.erase(*intermediateAddr);
    auto [it, inserted] = allocation_map_.try_emplace(importAddress, nullptr, len, len,
                                                      core::MemoryRegion::AllocateNoFlags);
    // A prior attach of the same handle may already be registered here. Release it before overwriting.
    if (new_thunk_bo) {
      if (it->second.thunk_bo)
        ReleaseImportHandles(it->second.thunk_bo, it->second.thunk_peer_imports);
      it->second.thunk_bo = new_thunk_bo;
      it->second.thunk_node_id = node_id;
      it->second.thunk_peer_imports = std::move(peer_imports);
    }
  };

  auto importMemory = [&](unsigned int numNodes, HSAuint32* nodes, bool isSysMem) {
    int ret = ipc_dmabuf_supported_
        ? IPCClientImport(importHandle.handle[2], dmaBufFDHandle, numNodes, nodes, &importAddress,
                          &importSize, isSysMem, importHandle.handle[7], importHandle.handle[5])
        : HSAKMT_CALL(hsaKmtRegisterSharedHandle(
              reinterpret_cast<const HsaSharedMemoryHandle*>(&importHandle), &importAddress,
              &importSize));

    if (ret) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
    return HSA_STATUS_SUCCESS;
  };

  auto mapMemoryToNodes = [&](unsigned int numNodes, HSAuint32* nodes) {
    HSAuint64 altAddress;
    if (!numNodes) {
      if (HSAKMT_CALL(hsaKmtMapMemoryToGPU(importAddress, importSize, &altAddress)) !=
          HSAKMT_STATUS_SUCCESS) {
        HSAKMT_CALL(hsaKmtDeregisterMemory(importAddress));
        return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
      }
    } else {
      HsaMemFlags mem_flags;
      mem_flags.Value = 0;
      mem_flags.ui32.CoarseGrain = 1;
      mem_flags.ui32.PageSize = HSA_PAGE_SIZE_64KB;
      if (HSAKMT_CALL(hsaKmtMapMemoryToGPUNodes(importAddress, importSize, &altAddress, mem_flags,
                                                numNodes, nodes)) != HSAKMT_STATUS_SUCCESS) {
        mem_flags.ui32.PageSize = HSA_PAGE_SIZE_4KB;
        if (HSAKMT_CALL(hsaKmtMapMemoryToGPUNodes(importAddress, importSize, &altAddress, mem_flags,
                                                  numNodes, nodes)) != HSAKMT_STATUS_SUCCESS) {
          HSAKMT_CALL(hsaKmtDeregisterMemory(importAddress));
          return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
        }
      }
    }
    registerImport(NULL);
    *mapped_ptr = importAddress;
    return HSA_STATUS_SUCCESS;
  };

  if ((importHandle.handle[6] & 0x80000000) != 0) {
    isFragment = true;
    fragOffset = (importHandle.handle[6] & 0x1FF) * os::PageSize();
    importHandle.handle[6] &= ~(0x80000000 | 0x1FF);
  }

  if (ipc_dmabuf_supported_) {
    uint64_t dmaBufFDHandleLo = importHandle.handle[0];
    uint64_t dmaBufFDHandleHi = importHandle.handle[1];
    dmaBufFDHandle = (dmaBufFDHandleHi << 32) | dmaBufFDHandleLo;
  }

  if (num_agents == 0) {
    bool isDmabufSysMem = ipc_dmabuf_supported_ && importHandle.handle[3];

    hsa_status_t err = importMemory(0, NULL, isDmabufSysMem);
    if (err != HSA_STATUS_SUCCESS) return err;
    if (!isDmabufSysMem) {
      // A success here is a third attach path and must be counted, or the live
      // count permanently understates the attachments a detach can follow.
      hsa_status_t map_err = mapMemoryToNodes(0, NULL);
      if (map_err == HSA_STATUS_SUCCESS) TrackIPCAttach(*mapped_ptr, len, num_agents);
      return map_err;
    }

    // System memory DMA Buf import
    void* cpuPtr = nullptr;
    void* intermediateAddr = importAddress;
    HsaMemoryObjectHandle bo = nullptr;
    HSAuint32 gpu_node_id = AllocationRegion::kNodeUnmapped;
    std::vector<AllocationRegion::PeerImport> peerImports;
    {
      std::lock_guard<std::shared_mutex> lock(memory_lock_);
      auto allocation = allocation_map_.find(importAddress);
      if (allocation == allocation_map_.end() || !allocation->second.thunk_bo)
        return HSA_STATUS_ERROR;
      bo = allocation->second.thunk_bo;
      gpu_node_id = allocation->second.thunk_node_id;
      peerImports = std::move(allocation->second.thunk_peer_imports);
    }

    // Releasing a buffer object unmaps its CPU mapping and closes its GEM handle, which
    // drops the VA maps taken from it, so the maps that succeeded above need no explicit
    // unmap here.
    auto errCleanup = [&]() {
      ReleaseImportHandles(bo, peerImports);
      std::lock_guard<std::shared_mutex> lock(memory_lock_);
      allocation_map_.erase(intermediateAddr);
      return HSA_STATUS_ERROR;
    };

    // Create a shared cpu access pointer for user
    HSAKMT_STATUS status = HSAKMT_CALL(hsaKmtMemoryCpuMap(bo, &cpuPtr));
    if (status != HSAKMT_STATUS_SUCCESS) {
      return errCleanup();
    }
    if (gpu_node_id != AllocationRegion::kNodeUnmapped) {
      status = HSAKMT_CALL(hsaKmtMemoryVaMap(bo, 0, static_cast<HSAuint64>(importSize),
                                             reinterpret_cast<HSAuint64>(cpuPtr),
                                             HSA_MEMORY_ACCESS_RW, gpu_node_id));
      if (status != HSAKMT_STATUS_SUCCESS) {
        return errCleanup();
      }
    }

    // Every GPU needs the mapping at the same address: work submitted by the
    // importing process is not restricted to the exporting node, and for an IPC
    // signal the command processor writes the completion value to this page.
    for (const auto& peer : peerImports) {
      status = HSAKMT_CALL(hsaKmtMemoryVaMap(peer.thunk_bo, 0,
                                             static_cast<HSAuint64>(importSize),
                                             reinterpret_cast<HSAuint64>(cpuPtr),
                                             HSA_MEMORY_ACCESS_RW, peer.node_id));
      if (status != HSAKMT_STATUS_SUCCESS) {
        fprintf(stderr, "IPC Attach: dma-buf mapping failed on node %u\n", peer.node_id);
        return errCleanup();
      }
    }

    // Update importAddress to the caller-visible address.
    importAddress = cpuPtr;
    registerImport(bo, gpu_node_id, std::move(peerImports), intermediateAddr);

    *mapped_ptr = importAddress;
    TrackIPCAttach(*mapped_ptr, len, num_agents);
    ROCR_TRACE_EXIT_STATUS(rocr::LOG_IPC, HSA_STATUS_SUCCESS);
    return HSA_STATUS_SUCCESS;
  }

  HSAuint32* nodes = nullptr;
  if (num_agents > tinyArraySize)
    nodes = new HSAuint32[num_agents];
  else
    nodes = (HSAuint32*)alloca(sizeof(HSAuint32) * num_agents);

  MAKE_SCOPE_GUARD([&]() {
    if (num_agents > tinyArraySize) delete[] nodes;
  });

  for (uint32_t i = 0; i < num_agents; i++)
    agents[i]->GetInfo((hsa_agent_info_t)HSA_AMD_AGENT_INFO_DRIVER_NODE_ID, &nodes[i]);

  hsa_status_t err = importMemory(num_agents, nodes, false);
  if (err != HSA_STATUS_SUCCESS) {
    LogWarning(rocr::LOG_IPC, "IPCAttach failed: len=%zu num_agents=%u status=%d", len,
                   num_agents, err);
    return err;
  }

  err = mapMemoryToNodes(num_agents, nodes);
  if (err == HSA_STATUS_SUCCESS) {
    TrackIPCAttach(*mapped_ptr, len, num_agents);
  }
  ROCR_TRACE_EXIT_STATUS(rocr::LOG_IPC, err);
  return err;
}

hsa_status_t Runtime::IPCDetach(void* ptr) {
  ROCR_TRACE_ENTER(rocr::LOG_IPC, "ptr=%p", ptr);

  bool ldrmImportCleaned = false;
  {  // Handle imported fragments.
    std::unique_lock<std::shared_mutex> lock(memory_lock_);
    const auto& it = allocation_map_.find(ptr);
    if (it != allocation_map_.end()) {
      if (it->second.region != nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      if (it->second.thunk_bo) {
        HSAuint32 gpu_node_id = it->second.thunk_node_id;
        for (const auto& peer : it->second.thunk_peer_imports) {
          if (HSAKMT_CALL(hsaKmtMemoryVaUnmap(peer.thunk_bo, 0,
                                              static_cast<HSAuint64>(it->second.size),
                                              reinterpret_cast<HSAuint64>(ptr), peer.node_id)) !=
              HSAKMT_STATUS_SUCCESS)
            debug_warning(false && "Peer dma-buf unmap failed");
        }
        if (gpu_node_id != AllocationRegion::kNodeUnmapped &&
            HSAKMT_CALL(hsaKmtMemoryVaUnmap(
                it->second.thunk_bo, 0, static_cast<HSAuint64>(it->second.size),
                reinterpret_cast<HSAuint64>(ptr), gpu_node_id)) != HSAKMT_STATUS_SUCCESS)
          debug_warning(false && "Owner dma-buf unmap failed");

        ReleaseImportHandles(it->second.thunk_bo, it->second.thunk_peer_imports);
        ldrmImportCleaned = true;
      }
      allocation_map_.erase(it);
      lock.unlock();  // Can't hold memory lock when using pointer info.

      PtrInfoBlockData block = {};
      hsa_amd_pointer_info_t info = {};
      info.size = sizeof(info);
      if (PtrInfo(ptr, &info, nullptr, nullptr, nullptr, &block) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_ERROR_INVALID_ARGUMENT;
      ptr = block.base;
    }
  }

  if (!ldrmImportCleaned) {
    if (HSAKMT_CALL(hsaKmtUnmapMemoryToGPU(ptr)) != HSAKMT_STATUS_SUCCESS)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if (HSAKMT_CALL(hsaKmtDeregisterMemory(ptr)) != HSAKMT_STATUS_SUCCESS)
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  TrackIPCDetach(ptr);

  ROCR_TRACE_EXIT(rocr::LOG_IPC, " -> HSA_STATUS_SUCCESS");
  return HSA_STATUS_SUCCESS;
}

void Runtime::AsyncEventsLoop(void* _eventsInfo) {
  AsyncEventsInfo* eventsInfo = reinterpret_cast<AsyncEventsInfo*>(_eventsInfo);

  auto& async_events_control_ = eventsInfo->control;
  auto& async_events_ = eventsInfo->events;
  auto& new_async_events_ = eventsInfo->new_events;
  auto& hsa_events = eventsInfo->events.hsa_events_;
  auto& event_age = eventsInfo->events.age_;
  auto& event_age_map = eventsInfo->events.age_by_event_;
  uint32_t unique_evts = 0;
  auto hsa_signals = reinterpret_cast<hsa_signal_handle*>(&async_events_.signal_[0]);

  auto processEvent = [&](size_t index, hsa_signal_value_t value, bool wait_any) {
    // No error or timeout occured, process the handlers
    // Call handler for the known satisfied signal.
    assert(async_events_.handler_[index] != nullptr);
    bool keep = async_events_.handler_[index](value, async_events_.arg_[index]);
    if (!keep) {
      // Drop the removed event's cached age so a future event reusing the same
      // HsaEvent* address does not inherit a stale baseline.
      HsaEvent* removed_event = hsa_signal_handle(async_events_.signal_[index])->EopEvent();
      if (removed_event != nullptr) event_age_map.erase(removed_event);
      hsa_signal_handle(async_events_.signal_[index])->Release();
      async_events_.CopyIndex(index, async_events_.Size() - 1);
      async_events_.PopBack();
    }
    return keep;
  };

  // Prepares a list of events for a wait inside KFD
  auto PrepareInterrupt = [&](size_t idx) {
    HsaEvent* hsa_event = hsa_signals[idx]->EopEvent();
    // If any signal doesn't have an interrupt, then switch to polling
    if (hsa_event == nullptr) {
      unique_evts = 0;
      return false;
    } else {
      if (hsa_events.size() <= unique_evts) {
        hsa_events.resize(unique_evts + 10);
        event_age.resize(unique_evts + 10);
      }
      // Restore this event's last-known KFD age, keyed by the event itself
      // rather than by the compacted slot index. The async list is reordered in
      // place on handler removal (CopyIndex/PopBack) and grows on registration,
      // so the event occupying a given slot changes frequently. Re-priming a
      // live event's baseline to 1 on such a slot change makes KFD report it
      // satisfied immediately (event_age != 1) and busy-spins this loop.
      const uint64_t default_age = runtime_singleton_->KfdVersion().supports_event_age ? 1 : 0;
      auto age_it = event_age_map.find(hsa_event);
      event_age[unique_evts] = (age_it != event_age_map.end()) ? age_it->second : default_age;
      hsa_events[unique_evts] = hsa_event;
      unique_evts++;
      return true;
    }
  };

  // KFD will move this thread into sleep, until any event from the list is complete or
  // if ROCR can wake it up with hsaKmtSetEvent()
  auto WaitForInterrupt = [&]() {
    constexpr uint32_t wait_ms = 0xFFFFFFFEu;
    uint32_t out = 0;
    for (uint32_t in = 0; in < unique_evts; ++in) {
      if (in == 0 || hsa_events[in] != hsa_events[out - 1]) {
        hsa_events[out] = hsa_events[in];
        event_age[out] = event_age[in];
        ++out;
      }
    }
    unique_evts = out;
    HSAKMT_CALL(
        hsaKmtWaitOnMultipleEvents_Ext(&hsa_events[0], unique_evts, false, wait_ms, &event_age[0]));
    // Persist the round-tripped ages keyed by event so a later reordering of
    // the async list restores the correct baseline instead of re-priming to 1.
    for (uint32_t k = 0; k < unique_evts; k++) event_age_map[hsa_events[k]] = event_age[k];
  };

  while (!async_events_control_.exit.load(std::memory_order_acquire)) {
    // Update hsa_signals pointer at start of each iteration since PushBack
    // at the end of the previous iteration may have reallocated the vector.
    hsa_signals = reinterpret_cast<hsa_signal_handle*>(&async_events_.signal_[0]);

    // Wait for a signal
    std::vector<hsa_signal_value_t> value(1);
    value[0] = 0;
    uint32_t index = 0;
    uint32_t wait_any = true;
    if (eventsInfo->monitor_exceptions) {
      index =
          Signal::WaitAnyExceptions(uint32_t(async_events_.Size()), &async_events_.signal_[0],
                                    &async_events_.cond_[0], &async_events_.value_[0], &value[0]);
    } else {
      if (core::Runtime::runtime_singleton_->flag().wait_any()) {
        index = Signal::WaitMultiple(uint32_t(async_events_.Size()), &async_events_.signal_[0],
                                     &async_events_.cond_[0], &async_events_.value_[0],
                                     uint64_t(-1), HSA_WAIT_STATE_BLOCKED, value, false,
                                     /*wake_async_monitor=*/false);
      } else {
        // Skip wake-up signal logic
        index = 1;
        wait_any = false;
      }
    }

    // Reset the control signal
    if (index == 0) {
      hsa_signal_handle(async_events_control_.wake)->StoreRelaxed(0);
    } else if (index != -1) {
      if (wait_any) {
        processEvent(index, value[0], wait_any);
      } else {
        index = 0;
      }
      // Process all signals on the CPU first
      bool finish = false;
      bool polling = false;
      // Nap duration for the no-interrupt polling mode below (see
      // core/util/poll_backoff.h). poll_nap_us is re-initialized here, i.e.
      // once per outer-loop iteration (one per new wait batch), so the backoff
      // only compounds within a single idle wait and every new wait starts
      // again at the floor -- the escalated value cannot carry across waits.
      int poll_nap_us = kPollNapFloorUs;

      while (!finish) {
        // If exception or WaitAny(), then finish with just one iterration
        if (wait_any) {
          finish = true;
        }
        bool interrupt_wait = false;
        unique_evts = 0;

        // Check remaining signals before sleeping.
        for (size_t i = index; i < async_events_.Size(); i++) {
          hsa_signal_handle sig(async_events_.signal_[i]);
          value[0] = atomic::Load(&sig->signal_.value, std::memory_order_relaxed);
          if (CheckSignalCondition(value[0], async_events_.cond_[i], async_events_.value_[i])) {
            if (i == 0) {
              hsa_signal_handle(async_events_control_.wake)->StoreRelaxed(0);
            } else {
              if (!processEvent(i, value[0], wait_any)) {
                i--;
              }
            }
            if (!wait_any) {
              finish = true;
            }
          }

          // If the current signal isn't complete and polling is disabled, then prepare KFD wait for
          // an interrupt
          if (!finish && !polling) {
            interrupt_wait = PrepareInterrupt(i);
            // If the interrupt was disabled, then force polling
            if (!interrupt_wait) {
              polling = true;
              finish = false;
            }
          } else if (unique_evts > 0) {
            unique_evts = 0;
            interrupt_wait = false;
          }
        }
        // If nothing was complete and an interrupt wait was requested, then call KFD
        if (interrupt_wait) {
          // Active poll before the expensive kernel wait, matching WaitMultiple's
          // 200us polling window. During this window, new async handlers can wake
          // the thread via atomic stores on the wake signal without needing the
          // expensive(~1.5us) hsaKmtSetEvent ioctl call.
          timer::fast_clock::time_point start_time = timer::fast_clock::now();
          const timer::fast_clock::duration kMaxElapsed = std::chrono::microseconds(200);

          while (true) {
            for (size_t pi = 0; pi < async_events_.Size(); pi++) {
              auto pval = atomic::Load(&hsa_signals[pi]->signal_.value, std::memory_order_relaxed);
              if (CheckSignalCondition(pval, async_events_.cond_[pi], async_events_.value_[pi])) {
                finish = true;
                break;
              }
            }
            if (finish) break;

            if (timer::fast_clock::now() - start_time < kMaxElapsed) {
              continue;
            }

            // Polling window expired — mark signals as waiting before kernel sleep.
            // WaitingInc must be set before re-checking signal values to avoid
            // a race where a producer's StoreRelease skips hsaKmtSetEvent.
            for (size_t e = 0; e < async_events_.Size(); e++) {
              hsa_signals[e]->WaitingInc();
            }

            // Re-check all signals after WaitingInc to close the race window
            for (size_t ri = 0; ri < async_events_.Size(); ri++) {
              auto rval = atomic::Load(&hsa_signals[ri]->signal_.value, std::memory_order_relaxed);
              if (CheckSignalCondition(rval, async_events_.cond_[ri], async_events_.value_[ri])) {
                finish = true;
                break;
              }
            }

            if (!finish) {
              WaitForInterrupt();
            }

            for (size_t e = 0; e < async_events_.Size(); e++) {
              // Remove waiting tag from events
              hsa_signals[e]->WaitingDec();
            }
            break;
          }
        } else if (polling && !finish && !g_use_interrupt_wait) {
          // No interrupt-backed event is available for at least one pending
          // signal (PrepareInterrupt forced polling) -- on the WSL/dxg thunk
          // that is every signal, since it implements no KFD events at all.
          // Without a sleep this loop monopolizes a CPU core re-scanning the
          // signal values for the whole lifetime of the async-events thread,
          // idle or not; the two async-events threads cost ~2 cores in every
          // process that has merely touched the GPU
          // (https://github.com/ROCm/librocdxg/issues/60). Nap between scans,
          // doubling from 20us up to poll_nap_ceiling_us (2ms when the whole
          // runtime is polling-only, so a wait that completes quickly keeps low
          // observation latency while a long-lived idle wait costs almost no
          // CPU. The nap is re-initialized at the outer-loop boundary (see
          // poll_nap_us above), so the escalation only compounds within a
          // single idle wait batch.
          os::uSleep(poll_nap_us);
          poll_nap_us = NextPollNapUs(poll_nap_us, kPollNapCeilingUs);
        }
      }
    }

    // Insert new signals and find plain functions
    typedef std::pair<void (*)(void*), void*> func_arg_t;
    std::vector<func_arg_t> functions;
    std::vector<AsyncEventItem> new_events;
    new_async_events_.GetAllEvents(new_events);
    for (const auto& event : new_events) {
      if (event.signal.handle == 0) {
        functions.push_back(func_arg_t((void (*)(void*))event.handler, event.arg));
        continue;
      }
      async_events_.PushBack(event.signal, event.cond, event.value, event.handler, event.arg);
    }
    // Call plain functions
    for (size_t i = 0; i < functions.size(); i++) {
      functions[i].first(functions[i].second);
    }
    functions.clear();
  }

  // Release wait count of all pending signals
  for (size_t i = 1; i < async_events_.Size(); i++)
    hsa_signal_handle(async_events_.signal_[i])->Release();
  async_events_.Clear();

  std::vector<AsyncEventItem> remaining_events;
  new_async_events_.GetAllEvents(remaining_events);
  for (const auto& event : remaining_events) {
    if (event.signal.handle != 0) {
      hsa_signal_handle(event.signal)->Release();
    }
  }
  new_async_events_.Clear();
}

void Runtime::AsyncEventsPool::clear() {
  // The same lock alloc() and free() take. Without it this walks and releases
  // block_list_, and empties free_list_, while another thread is still handing
  // items out of them: ConcurrentAsyncEvents::Clear() runs on the async-event
  // monitor thread, and application threads can be inside
  // hsa_amd_signal_async_handler() -> PushBack() -> alloc() at the same moment.
  // Not recursive, so this cannot self-deadlock: neither caller (the destructor,
  // and ConcurrentAsyncEvents::Clear()) holds the lock.
  //
  // What this lock does not cover is an item alloc() already returned. That
  // caller releases the lock before it runs item->init() and enqueues, so a
  // clear() landing in between frees the block out from under that write. No
  // lock here can close that window: the item outlives the critical section it
  // came from. What closes it is the API contract. Both callers run only from
  // teardown, reached from Runtime::Unload() under bootstrap_lock(), and the
  // HSA specification leaves it undefined to call into the runtime concurrently
  // with the hsa_shut_down() releasing the last reference, so in a conforming
  // program no PushBack() is in flight by the time either runs. The runtime
  // does not enforce that, though: IS_OPEN() reads ref_count_ once and holds
  // nothing for the rest of the call, so a thread can pass it and then be
  // descheduled while another tears the runtime down. Holding the lock here is
  // what keeps that program from corrupting the pool's vectors outright, a far
  // likelier and less debuggable failure than the item-lifetime window it
  // leaves; it is not a substitute for callers quiescing before shutdown.
  std::lock_guard<HybridMutex> lock(lock_);

  ifdebug {
    size_t capacity = 0;
    for (auto& block : block_list_) capacity += block.second;
    if (capacity != free_list_.size())
      debug_print("Warning: Resource leak detected by AsyncEventsPool, %zd items leaked.\n",
                  capacity - free_list_.size());
  }

  for (auto& block : block_list_) free_()(block.first);
  block_list_.clear();
  free_list_.clear();
}

Runtime::AsyncEventItem* Runtime::AsyncEventsPool::alloc() {
  std::lock_guard<HybridMutex> lock(lock_);
  if (free_list_.empty()) {
    AsyncEventItem* block = reinterpret_cast<AsyncEventItem*>(
        allocate_()(block_size_ * sizeof(AsyncEventItem), __alignof(AsyncEventItem),
                    core::MemoryRegion::AllocateNonPaged, 0));
    if (block == nullptr) {
      block_size_ = minblock_;
      block = reinterpret_cast<AsyncEventItem*>(
          allocate_()(block_size_ * sizeof(AsyncEventItem), __alignof(AsyncEventItem),
                      core::MemoryRegion::AllocateNonPaged, 0));
      if (block == nullptr) throw std::bad_alloc();
    }

    MAKE_NAMED_SCOPE_GUARD(throwGuard, [&]() { free_()(block); });
    block_list_.push_back(std::make_pair(block, block_size_));
    throwGuard.Dismiss();

    for (int i = 0; i < block_size_; i++) {
      free_list_.push_back(&block[i]);
    }
    if (block_size_ > maxblocksize_) block_size_ *= 2;
  }
  AsyncEventItem* ret = free_list_.back();
  new (ret) AsyncEventItem();
  free_list_.pop_back();
  return ret;
}

void Runtime::AsyncEventsPool::free(AsyncEventItem* ptr) {
  if (ptr == nullptr) return;

  ptr->~AsyncEventItem();
  std::lock_guard<HybridMutex> lock(lock_);

  ifdebug {
    bool valid = false;
    for (auto& block : block_list_) {
      if ((block.first <= ptr) &&
          (uintptr_t(ptr) < uintptr_t(block.first) + block.second * sizeof(AsyncEventItem))) {
        valid = true;
        break;
      }
    }
    assert(valid && "Object does not belong to pool.");
    (void)valid;
  }
  free_list_.push_back(ptr);
}
void Runtime::ConcurrentAsyncEvents::PushBack(hsa_signal_t signal, hsa_signal_condition_t cond,
                                              hsa_signal_value_t value,
                                              hsa_amd_signal_handler handler, void* arg) {
  // Allocate memory for the new event item
  AsyncEventItem* item = asyncEventPool_.alloc();
  item->init(signal, cond, value, handler, arg);
  event_queue_.enqueue(item);
}

void Runtime::ConcurrentAsyncEvents::Clear() {
  // Dequeue all items to clear the queue
  while (!event_queue_.empty()) {
    AsyncEventItem* item = event_queue_.dequeue();
    asyncEventPool_.free(item);
  }
  asyncEventPool_.clear();
}

bool Runtime::ConcurrentAsyncEvents::GetAllEvents(std::vector<AsyncEventItem>& all_events) {
  AsyncEventItem* item = nullptr;
  while (!event_queue_.empty()) {
    item = event_queue_.dequeue();
    if (item == nullptr) {
      return false;
    }
    all_events.emplace_back(*item);
    asyncEventPool_.free(item);
  }
  return true;
}

size_t Runtime::ConcurrentAsyncEvents::Size() { return event_queue_.size(); }

void Runtime::BindErrorHandlers() {
  if (!core::g_use_interrupt_wait || gpu_agents_.empty()) return;

  // Create memory event with manual reset to avoid racing condition
  // with driver in case of multiple concurrent VM faults.
  vm_fault_event_.reset(core::InterruptSignal::CreateEvent(HSA_EVENTTYPE_MEMORY, true));

  // Create an interrupt signal object to contain the memory event.
  // This signal object will be registered with the async handler global
  // thread.
  vm_fault_signal_.reset(new core::InterruptSignal(0, vm_fault_event_.get()));

  if (!vm_fault_signal_->IsValid() || vm_fault_signal_->EopEvent() == NULL) {
    assert(false && "Failed on creating VM fault signal");
    return;
  }

  SetAsyncSignalHandler(core::Signal::Convert(vm_fault_signal_.get()), HSA_SIGNAL_CONDITION_NE, 0,
                        VMFaultHandler, reinterpret_cast<void*>(vm_fault_signal_.get()));

  // Create HW exception event which is for Non-RAS events
  hw_exception_event_.reset(core::InterruptSignal::CreateEvent(HSA_EVENTTYPE_HW_EXCEPTION, true));

  hw_exception_signal_.reset(new core::InterruptSignal(0, hw_exception_event_.get()));

  if (!hw_exception_signal_->IsValid() || hw_exception_signal_->EopEvent() == NULL) {
    assert(false && "Failed on creating HW Exception signal");
    return;
  }

  SetAsyncSignalHandler(core::Signal::Convert(hw_exception_signal_.get()), HSA_SIGNAL_CONDITION_NE,
                        0, HwExceptionHandler, reinterpret_cast<void*>(hw_exception_signal_.get()));
}

bool Runtime::HwExceptionHandler(hsa_signal_value_t val, void* arg) {
  core::InterruptSignal* hw_exception_signal = reinterpret_cast<core::InterruptSignal*>(arg);

  assert(hw_exception_signal != NULL);

  if (hw_exception_signal == NULL) return false;

  HsaEvent* exception_event = hw_exception_signal->EopEvent();

  HsaHwException& exception = exception_event->EventData.EventData.HwException;

  hsa_status_t custom_handler_status = HSA_STATUS_ERROR;
  auto system_event_handlers = runtime_singleton_->GetSystemEventHandlers();
  // If custom handler is registered, pack the fault info and call the handler

  if (!system_event_handlers.empty()) {
    hsa_amd_event_t hw_exception_event;
    hw_exception_event.event_type = HSA_AMD_GPU_HW_EXCEPTION_EVENT;
    hsa_amd_gpu_hw_exception_info_t& exception_info = hw_exception_event.hw_exception;

    // Find the faulty agent
    auto it = runtime_singleton_->agents_by_node_.find(exception.NodeId);
    assert(it != runtime_singleton_->agents_by_node_.end() && "Can't find faulty agent.");
    Agent* faulty_agent = it->second.front();
    exception_info.agent = Agent::Convert(faulty_agent);

    // This field is not set by KFD at the moment
    exception_info.reset_type = HSA_AMD_HW_EXCEPTION_RESET_TYPE_OTHER;

    exception_info.reset_cause = (exception.ResetCause == HSA_EVENTID_HW_EXCEPTION_ECC)
        ? HSA_AMD_HW_EXCEPTION_CAUSE_ECC
        : HSA_AMD_HW_EXCEPTION_CAUSE_GPU_HANG;

    for (auto& callback : system_event_handlers) {
      hsa_status_t err = callback.first(&hw_exception_event, callback.second);
      if (err == HSA_STATUS_SUCCESS) custom_handler_status = HSA_STATUS_SUCCESS;
    }
  }

  if (custom_handler_status != HSA_STATUS_SUCCESS) {
    core::Agent* faultingAgent = runtime_singleton_->agents_by_node_[exception.NodeId][0];
    fprintf(stderr, "HW Exception by GPU node-%u (Agent handle: %p) reason :%s\n", exception.NodeId,
            reinterpret_cast<void*>(faultingAgent->public_handle().handle),
            (exception.ResetCause == HSA_EVENTID_HW_EXCEPTION_ECC) ? "ECC" : "GPU Hang");

    assert(false && "GPU HW Exception");
    std::abort();
  }
  // No need to keep the signal because we are done.
  return false;
}

bool Runtime::VMFaultHandler(hsa_signal_value_t val, void* arg) {
  core::InterruptSignal* vm_fault_signal = reinterpret_cast<core::InterruptSignal*>(arg);

  assert(vm_fault_signal != NULL);

  if (vm_fault_signal == NULL) {
    return false;
  }

  HsaEvent* vm_fault_event = vm_fault_signal->EopEvent();

  HsaMemoryAccessFault& fault = vm_fault_event->EventData.EventData.MemoryAccessFault;

  // The per-queue ExceptionHandler runs on a separate thread and marks the
  // faulting queue.  Wait for it so we can stamp address/reason onto the
  // correct queue before the system-event callback fires.
  if (runtime_singleton_->KfdVersion().supports_exception_debugging) {
    runtime_singleton_->WaitForVMFault(50);
  }

  // Build the fault-reason mask once.
  auto buildReasonMask = [](const HsaAccessAttributeFailure& f) -> uint32_t {
    uint32_t mask = 0;
    if (f.NotPresent == 1) mask |= HSA_AMD_MEMORY_FAULT_PAGE_NOT_PRESENT;
    if (f.ReadOnly == 1) mask |= HSA_AMD_MEMORY_FAULT_READ_ONLY;
    if (f.NoExecute == 1) mask |= HSA_AMD_MEMORY_FAULT_NX;
    if (f.GpuAccess == 1) mask |= HSA_AMD_MEMORY_FAULT_HOST_ONLY;
    if (f.Imprecise == 1) mask |= HSA_AMD_MEMORY_FAULT_IMPRECISE;
    if (f.ECC == 1 && f.ErrorType == 0) mask |= HSA_AMD_MEMORY_FAULT_DRAMECC;
    if (f.ErrorType == 1) mask |= HSA_AMD_MEMORY_FAULT_SRAMECC;
    if (f.ErrorType == 2) mask |= HSA_AMD_MEMORY_FAULT_DRAMECC;
    if (f.ErrorType == 3) mask |= HSA_AMD_MEMORY_FAULT_HANG;
    return mask;
  };
  uint32_t reason_mask = buildReasonMask(fault.Failure);

  // Stamp fault address and reason onto any queues that ExceptionHandler
  // marked as faulted on this agent.
  auto node_it = runtime_singleton_->agents_by_node_.find(fault.NodeId);
  if (node_it != runtime_singleton_->agents_by_node_.end()) {
    Agent* agent = node_it->second.front();
    if (agent->device_type() == Agent::DeviceType::kAmdGpuDevice) {
      AMD::GpuAgent* gpu_agent = static_cast<AMD::GpuAgent*>(agent);
      for (auto* q : gpu_agent->GetAqlQueues()) {
        auto* aql_q = static_cast<AMD::AqlQueue*>(q);
        if (aql_q->IsVMFaulted()) {
          aql_q->SetVMFaultDetails(fault.VirtualAddress, reason_mask);
        }
      }
    }
  }

  hsa_status_t custom_handler_status = HSA_STATUS_ERROR;
  auto system_event_handlers = runtime_singleton_->GetSystemEventHandlers();
  Agent* faulty_agent = nullptr;
  // If custom handler is registered, pack the fault info and call the handler
  if (!system_event_handlers.empty()) {
    hsa_amd_event_t memory_fault_event;
    memory_fault_event.event_type = HSA_AMD_GPU_MEMORY_FAULT_EVENT;
    hsa_amd_gpu_memory_fault_info_t& fault_info = memory_fault_event.memory_fault;

    // Find the faulty agent
    auto it = runtime_singleton_->agents_by_node_.find(fault.NodeId);
    assert(it != runtime_singleton_->agents_by_node_.end() && "Can't find faulty agent.");
    faulty_agent = it->second.front();
    fault_info.agent = Agent::Convert(faulty_agent);

    fault_info.virtual_address = fault.VirtualAddress;
    fault_info.fault_reason_mask = reason_mask;

    for (auto& callback : system_event_handlers) {
      hsa_status_t err = callback.first(&memory_fault_event, callback.second);
      if (err == HSA_STATUS_SUCCESS) custom_handler_status = HSA_STATUS_SUCCESS;
    }
  }

  // No custom VM fault handler registered or it failed.
  if (custom_handler_status != HSA_STATUS_SUCCESS) {
    if (runtime_singleton_->flag().enable_vm_fault_message()) {
      std::string reason = "";
      if (fault.Failure.NotPresent == 1) {
        reason += "Page not present or supervisor privilege";
      } else if (fault.Failure.ReadOnly == 1) {
        reason += "Write access to a read-only page";
      } else if (fault.Failure.NoExecute == 1) {
        reason += "Execute access to a page marked NX";
      } else if (fault.Failure.GpuAccess == 1) {
        reason += "Host access only";
      } else if ((fault.Failure.ECC == 1 && fault.Failure.ErrorType == 0) ||
                 fault.Failure.ErrorType == 2) {
        reason += "DRAM ECC failure";
      } else if (fault.Failure.ErrorType == 1) {
        reason += "SRAM ECC failure";
      } else if (fault.Failure.ErrorType == 3) {
        reason += "Generic hang recovery";
      } else {
        reason += "Unknown";
      }

      faulty_agent = runtime_singleton_->agents_by_node_[fault.NodeId][0];

      fprintf(
          stderr,
          "Memory access fault by GPU node-%u (Agent handle: %p) on address %p%s. Reason: %s.\n",
          fault.NodeId, reinterpret_cast<void*>(faulty_agent->public_handle().handle),
          reinterpret_cast<const void*>(fault.VirtualAddress),
          (fault.Failure.Imprecise == 1) ? "(may not be exact address)" : "", reason.c_str());

#ifndef NDEBUG
      PrintMemoryMapNear(reinterpret_cast<void*>(fault.VirtualAddress));
#endif
    }
    // Fallback if KFD does not support GPU core dump. In this case, the core dump is
    // generated by hsa-runtime.
    if (faulty_agent &&
        !(faulty_agent->supported_isas()[0]->GetMajorVersion() == 11 &&
          faulty_agent->supported_isas()[0]->GetMinorVersion() < 5) &&
        !runtime_singleton_->KfdVersion().supports_core_dump) {
      if (pcs::PcsRuntime::instance()->SessionsActive())
        fprintf(stderr, "GPU core dump skipped because PC Sampling active\n");
      else if (amd::coredump::dump_gpu_core())
        fprintf(stderr, "GPU core dump failed\n");
      // Process will abort - no need to resume queues
    }
    assert(false && "GPU memory access fault.");
    std::abort();
  }
  // No need to keep the signal because we are done.
  return false;
}

void Runtime::PrintMemoryMapNear(void* ptr) {
  std::unique_lock<std::shared_mutex> lock(runtime_singleton_->memory_lock_);

  auto it = runtime_singleton_->allocation_map_.upper_bound(ptr);
  for (int i = 0; i < 2; i++) {
    if (it != runtime_singleton_->allocation_map_.begin()) it--;
  }
  fprintf(stderr, "Nearby memory map:\n");
  auto start = it;
  for (int i = 0; i < 3; i++) {
    if (it == runtime_singleton_->allocation_map_.end()) break;
    std::string kind = "Non-HSA";
    if (it->second.region != nullptr) {
      const AMD::MemoryRegion* region = static_cast<const AMD::MemoryRegion*>(it->second.region);
      if (region->IsSystem())
        kind = "System";
      else if (region->IsLocalMemory())
        kind = "VRAM";
      else if (region->IsScratch())
        kind = "Scratch";
      else if (region->IsLDS())
        kind = "LDS";
    }
    fprintf(stderr, "%p, 0x%zx, %s\n", it->first, it->second.size, kind.c_str());
    it++;
  }
  fprintf(stderr, "\n");
  it = start;
  lock.unlock();

  hsa_amd_pointer_info_t info = {};
  PtrInfoBlockData block = {};
  uint32_t count = 0;
  hsa_agent_t* canAccess = nullptr;
  info.size = sizeof(info);
  for (int i = 0; i < 3; i++) {
    if (it == runtime_singleton_->allocation_map_.end()) break;
    hsa_status_t err = runtime_singleton_->PtrInfo(const_cast<void*>(it->first), &info, malloc,
                                                   &count, &canAccess, &block);
    if (err == HSA_STATUS_SUCCESS) {
      fprintf(stderr, "PtrInfo:\n\tAddress: %p-%p/%p-%p\n\tSize: 0x%zx\n\tType: %u\n\tOwner: %p\n",
              info.agentBaseAddress, (char*)info.agentBaseAddress + info.sizeInBytes,
              info.hostBaseAddress, (char*)info.hostBaseAddress + info.sizeInBytes,
              info.sizeInBytes, info.type, reinterpret_cast<void*>(info.agentOwner.handle));
      fprintf(stderr, "\tCanAccess: %u\n", count);
      for (int t = 0; t < count; t++)
        fprintf(stderr, "\t\t%p\n", reinterpret_cast<void*>(canAccess[t].handle));
      fprintf(stderr, "\tIn block: %p, 0x%zx\n", block.base, block.length);
      free(canAccess);
    }
    it++;
  }
}

Runtime::AsyncEventsInfo::AsyncEventsInfo(bool exceptions_)
    : monitor_exceptions(exceptions_), events(), new_events(), control(this) {
  // Add wake signal to events BEFORE starting thread so the thread has
  // a valid signal to wait on when it begins execution
  events.PushBack(control.wake, HSA_SIGNAL_CONDITION_NE, 0, NULL, NULL);
  control.Start();
}

Runtime::AsyncEventsInfo::~AsyncEventsInfo() { control.Shutdown(); }

Runtime::AsyncEventsControl::AsyncEventsControl(AsyncEventsInfo* asyncInfo)
    : exit(false), info_(asyncInfo) {
  auto err = HSA::hsa_signal_create(0, 0, NULL, &wake);
  if (err != HSA_STATUS_SUCCESS)
    throw AMD::hsa_exception(err, "Failed to allocate async handler signal");
}

void Runtime::AsyncEventsControl::Start() {
  int priority = info_->monitor_exceptions
      ? os::OS_THREAD_PRIORITY_DEFAULT
      : runtime_singleton_->flag().async_events_thread_priority();

  thread_ = os::CreateThread(AsyncEventsLoop, info_, 0, priority);
  if (!thread_)
    throw AMD::hsa_exception(HSA_STATUS_ERROR, "Failed to initialize async handler thread");
}

Runtime::Runtime()
    : loader_(nullptr),
      region_gpu_(nullptr),
      sys_clock_freq_(0),
      num_nodes_(0),
      vm_fault_event_(nullptr),
      vm_fault_signal_(nullptr),
      hw_exception_event_(nullptr),
      hw_exception_signal_(nullptr),
      internal_queue_create_notifier_user_data_(nullptr),
      ref_count_(0),
      thunkLoader_(nullptr),
      kfd_version{},
      ipc_sock_server_fd_(os::INVALID_SOCKET_VALUE),
      ipc_sock_server_token_(0),
      ipc_sock_server_thread_(nullptr),
      ipc_sock_server_shutdown_in_progress_(false) {
  virtual_mem_api_supported_ = false;
  ipc_dmabuf_supported_ = false;
  aqlprofile_lib_ = nullptr;
  xnack_enabled_ = false;
  g_use_interrupt_wait = true;
  g_use_mwaitx = true;
  g_use_yielding_poll = false;
  g_use_clflushopt = false;
  // Assigned field by field rather than brace-initialised: glibc types r_brk
  // and r_ldbase as integers while FreeBSD types them as a function pointer and
  // a void*, so no single braced initialiser is valid on both.
  ::_amdgpu_r_debug.r_version = 11;
  ::_amdgpu_r_debug.r_map = nullptr;
  ::_amdgpu_r_debug.r_brk =
      reinterpret_cast<decltype(::_amdgpu_r_debug.r_brk)>(&_loader_debug_state);
  ::_amdgpu_r_debug.r_state = r_debug::RT_CONSISTENT;
  ::_amdgpu_r_debug.r_ldbase = 0;
}

hsa_status_t Runtime::Load() {
  os::cpuid_t cpuinfo;

  // Assume features are not supported if parse CPUID fails
  if (!os::ParseCpuID(&cpuinfo)) {
    /*
     * This is not a failure, in some environments such as SRIOV, not all CPUID info is
     * exposed inside the guest
     */
    debug_warning("Parsing CPUID failed.");
  }

  flag_.Refresh();

  // Initialize logging system after flags are parsed
  rocr::log_init(flag_.log_level(), flag_.log_mask(), flag_.log_file());

  LogInfo(rocr::LOG_INIT, "Runtime::Load() starting");

  if (flag_.device_mem_no_host_access()) {
    log_warning_n(1,
                  "HSA_DEVICE_MEM_NO_HOST_ACCESS is set: CPU access to GPU device memory will "
                  "fault\n");
    if (rocr::Flag::IsEnvVarTruthy("HSA_USE_UDMABUF"))
      log_warning_n(1,
                    "HSA_USE_UDMABUF is ignored for device-local memory when "
                    "HSA_DEVICE_MEM_NO_HOST_ACCESS is set\n");
  }

  thunkLoader_ = new ThunkLoader();
  thunkLoader_->LoadThunkApiTable();

  if (!thunkLoader_->CreateThunkInstance()) {
    return HSA_STATUS_ERROR_NOT_INITIALIZED;
  }

#if defined(__linux__) || defined(__FreeBSD__)
  if (!thunkLoader_->CheckThunkAbi()) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }
#endif

  g_use_interrupt_wait = flag_.enable_interrupt();
  g_use_mwaitx = flag_.check_mwaitx(cpuinfo.mwaitx);
  g_use_yielding_poll = flag_.enable_yielding_poll();
  g_use_clflushopt = cpuinfo.clflushopt;

  if (!AMD::Load()) {
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  asyncSignals_.reset(new AsyncEventsInfo(false));
  asyncExceptions_.reset(new AsyncEventsInfo(g_use_interrupt_wait));

  // Setup system clock frequency for the first time.
  if (sys_clock_freq_ == 0) {
    sys_clock_freq_ = os::SystemClockFrequency();
    if (sys_clock_freq_ < 100000) debug_warning("System clock resolution is low.");
  }

  BindErrorHandlers();

  loader_.reset(amd::hsa::loader::Loader::Create(&loader_context_));

  // Probe aqlprofile availability once and cache the result. Prefer the
  // version-suffixed file name (libhsa-amd-aqlprofile64.so.<major>) that matches
  // the aqlprofile ABI this runtime is built against; the unversioned dev
  // symlink may point at an incompatible major version. Fall back to the
  // unversioned name only if the expected versioned file is absent.
  aqlprofile_lib_ = os::LoadLib(std::string(kAqlProfileLib) + "." +
                                std::to_string(hsa_ven_amd_aqlprofile_VERSION_MAJOR));
  if (aqlprofile_lib_ == nullptr) {
    aqlprofile_lib_ = os::LoadLib(kAqlProfileLib);
  }

  // Load extensions
  LoadExtensions();

  // Initialize per GPU scratch, blits, and trap handler
  for (core::Agent* agent : gpu_agents_) {
    hsa_status_t status = reinterpret_cast<AMD::GpuAgentInt*>(agent)->PostToolsInit();

    if (status != HSA_STATUS_SUCCESS) {
      return status;
    }
  }

  const hsa_status_t hotswap_status = LoadHotswapTool();
  if (hotswap_status != HSA_STATUS_SUCCESS) return hotswap_status;

  // Load tools libraries
  LoadTools();

  // Initialize libdrm helper function
  CheckVirtualMemApiSupport();

  // Initialize IPC support mode
  InitIPCDmaBufSupport();

  // Load svm profiler (needs KFD SMI events via poll/eventfd, which both Linux
  // and FreeBSD provide)
#if defined(__linux__) || defined(__FreeBSD__)
  svm_profile_.reset(new AMD::SvmProfileControl);
#else
  if (!flag_.svm_profile().empty()) {
    debug_warning("HSA_SVM_PROFILE=%s is only supported on Linux; ignoring.",
                  flag_.svm_profile().c_str());
  }
#endif

  LogInfo(rocr::LOG_INIT, "Runtime::Load() completed: %zu GPU agents, %zu CPU agents",
              gpu_agents_.size(), cpu_agents_.size());

  return HSA_STATUS_SUCCESS;
}

void Runtime::Unload() {
  LogInfo(rocr::LOG_INIT, "Runtime::Unload() starting");

  // Close IPC socket server. Capture thread handle under lock to avoid race
  // with IPCCreate which may be restarting the server concurrently.
  os::Thread thread_to_close = nullptr;
  uint32_t token_to_signal = 0;
  {
    std::lock_guard<std::mutex> lock(ipc_sock_server_lock_);
    thread_to_close = ipc_sock_server_thread_;
    token_to_signal = ipc_sock_server_token_;
    ipc_sock_server_thread_ = nullptr;
  }

  if (thread_to_close) {
    IPCClientImport(os::GetProcessId(), IPC_SOCK_SERVER_CONN_CLOSE_HANDLE, 0, nullptr, nullptr,
                    nullptr, false, 0, IPC_HANDLE_TOKEN_MARKER | token_to_signal);
    os::WaitForThread(thread_to_close);
    os::CloseThread(thread_to_close);
  }

  svm_profile_.reset(nullptr);

  UnloadTools();
  UnloadExtensions();

  // Close the aqlprofile probe handle. Skip the dlclose when
  // running under Valgrind due to a Valgrind bug, see below:
  // http://valgrind.org/docs/manual/faq.html#faq.unhelpful
  if (aqlprofile_lib_ != nullptr) {
    if (!flag_.running_valgrind()) {
      os::CloseLib(aqlprofile_lib_);
    }
    aqlprofile_lib_ = nullptr;
  }

  amd::hsa::loader::Loader::Destroy(loader_.get());
  loader_.reset();

  for (auto nodeAgent : agents_by_node_) {
    for (auto agent : nodeAgent.second) agent->ReleaseResources();
  }

  asyncSignals_.reset();
  asyncExceptions_.reset();

  if (vm_fault_signal_ != nullptr) {
    vm_fault_signal_.reset();
  }

  vm_fault_event_.reset();

  if (hw_exception_signal_ != nullptr) {
    hw_exception_signal_.reset();
  }

  hw_exception_event_.reset();
  mapped_handle_map_.clear();
  memory_handles.clear();

  // Clear signal and event pools before destroying agents, since the pools
  // contain allocations from memory regions owned by agents.
  SharedSignalPool.clear();
  EventPool.clear();

  // Release static allocators while agents and the thunk are still valid so
  // system memory regions kept alive by the allocator closures can run
  // fragment heap teardown safely.
  system_allocator_ = {};
  system_deallocator_ = {};
  BaseShared::SetAllocateAndFree({}, {});

  // Clear system regions before destroying agents to prevent use-after-free
  // when agent destructors access region memory.
  system_regions_fine_.clear();
  system_regions_coarse_.clear();

  DestroyAgents();

  CloseTools();

  AMD::Unload();

  DestroyDrivers();

  if (thunkLoader_ != nullptr) {
    thunkLoader_->DestroyThunkInstance();
    delete thunkLoader_;
    thunkLoader_ = nullptr;
  }

  LogInfo(rocr::LOG_INIT, "Runtime::Unload() completed");

  // Shutdown logging system last
  rocr::log_shutdown();
}

void Runtime::LoadExtensions() {
// Load finalizer and extension library
#ifdef HSA_LARGE_MODEL
  static const std::string kFinalizerLib[] = {"hsa-ext-finalize64.dll",
                                              "libhsa-ext-finalize64.so.1"};
#else
  static const std::string kFinalizerLib[] = {"hsa-ext-finalize.dll", "libhsa-ext-finalize.so.1"};
#endif

  // Update Hsa Api Table with handle of Finalizer extension Apis
  // Skipping finalizer loading since finalizer is no longer distributed.
  // LinkExts will expose the finalizer-not-present implementation.
  // extensions_.LoadFinalizer(kFinalizerLib[os_index(os::current_os)]);
  hsa_api_table().LinkExts(&extensions_.finalizer_api,
                           core::HsaApiTable::HSA_EXT_FINALIZER_API_TABLE_ID);

  // Update Hsa Api Table with handle of Image extension Apis
  extensions_.LoadImage();
  hsa_api_table().LinkExts(&extensions_.image_api, core::HsaApiTable::HSA_EXT_IMAGE_API_TABLE_ID);

  // Update Hsa Api Table with handle of PCS extension Apis
  extensions_.LoadPcSampling();
  hsa_api_table().LinkExts(&extensions_.pcs_api,
                           core::HsaApiTable::HSA_EXT_PC_SAMPLING_API_TABLE_ID);
}

void Runtime::UnloadExtensions() { extensions_.Unload(); }

static std::vector<std::string> parse_tool_names(std::string tool_names) {
  std::vector<std::string> names;
  std::string name = "";
  bool quoted = false;
  while (tool_names.size() != 0) {
    auto index = tool_names.find_first_of(" \"\\");
    if (index == std::string::npos) {
      name += tool_names;
      break;
    }
    switch (tool_names[index]) {
      case ' ': {
        if (!quoted) {
          name += tool_names.substr(0, index);
          tool_names.erase(0, index + 1);
          names.push_back(name);
          name = "";
        } else {
          name += tool_names.substr(0, index + 1);
          tool_names.erase(0, index + 1);
        }
        break;
      }
      case '\"': {
        if (quoted) {
          quoted = false;
          name += tool_names.substr(0, index);
          tool_names.erase(0, index + 1);
          names.push_back(name);
          name = "";
        } else {
          quoted = true;
          tool_names.erase(0, index + 1);
        }
        break;
      }
      case '\\': {
        if (tool_names.size() > index + 1) {
          name += tool_names.substr(0, index) + tool_names[index + 1];
          tool_names.erase(0, index + 2);
        }
        break;
      }
    }  // end switch
  }  // end while

  if (name != "") names.push_back(name);
  return names;
}


static int (*fn_amdgpu_device_get_fd)(HsaAMDGPUDeviceHandle device_handle) = NULL;

int fn_amdgpu_device_get_fd_nosupport(HsaAMDGPUDeviceHandle device_handle) {
  fprintf(stderr, "amdgpu_device_get_fd not available. Please update version of libdrm");
  return -1;
}

void Runtime::CheckVirtualMemApiSupport() {
  auto kfd_version = core::Runtime::runtime_singleton_->KfdVersion().version;

  if (kfd_version.KernelInterfaceMajorVersion > 1 ||
      (kfd_version.KernelInterfaceMajorVersion == 1 &&
       kfd_version.KernelInterfaceMinorVersion >= 15)) {
#if defined(__linux__) || defined(__FreeBSD__)
    char* error;

    fn_amdgpu_device_get_fd = (int (*)(HsaAMDGPUDeviceHandle device_handle))dlsym(
        thunkLoader()->IsDXG() ? thunkLoader()->ThunkHandle() : RTLD_DEFAULT,
        "amdgpu_device_get_fd");
    if ((error = dlerror()) != NULL) {
      debug_warning("amdgpu_device_get_fd not available. Please update version of libdrm");
      fn_amdgpu_device_get_fd = &fn_amdgpu_device_get_fd_nosupport;
    } else {
      virtual_mem_api_supported_ = true;
    }
#else
    virtual_mem_api_supported_ = true;
#endif
  }
}

void Runtime::InitIPCDmaBufSupport() {
  bool dmabuf_supported = false;

  // dma-buf IPC passes the FD via SCM_RIGHTS, which Valgrind can't reproduce.
  // Force legacy IPC (no FD passing) under Valgrind, no effect otherwise.
  const bool force_legacy_ipc = flag().running_valgrind();

  // Early exit so we don't double load lib DRM
  if (virtual_mem_api_supported_) {
    ipc_dmabuf_supported_ = !flag().enable_ipc_mode_legacy() && !force_legacy_ipc;
    return;
  }

  GetSystemInfo(HSA_AMD_SYSTEM_INFO_DMABUF_SUPPORTED, &dmabuf_supported);
  if (!dmabuf_supported) return;
#if defined(__linux__) || defined(__FreeBSD__)
  char* error;
  fn_amdgpu_device_get_fd = (int (*)(HsaAMDGPUDeviceHandle device_handle))dlsym(
      thunkLoader()->IsDXG() ? thunkLoader()->ThunkHandle() : RTLD_DEFAULT, "amdgpu_device_get_fd");
  if ((error = dlerror()) != NULL) {
    debug_warning("amdgpu_device_get_fd not available. Please update version of libdrm");
    fn_amdgpu_device_get_fd = &fn_amdgpu_device_get_fd_nosupport;
  } else {
    ipc_dmabuf_supported_ = !flag().enable_ipc_mode_legacy() && !force_legacy_ipc;
  }
#else
  ipc_dmabuf_supported_ = false;
#endif
}

void Runtime::LoadTools() {
  typedef bool (*tool_init_t)(::HsaApiTable*, uint64_t, uint64_t, const char* const*);
  typedef Agent* (*tool_wrap_t)(Agent*);
  typedef void (*tool_add_t)(Runtime*);

  // Set when a v3 tool owns the API table. Tools named in HSA_TOOLS_LIB are an
  // explicit request and still load; tools that are merely loaded in the
  // process are not picked up, since they would wrap the table a second time.
  bool skip_loaded_tools = false;

#if defined(HSA_ROCPROFILER_REGISTER) && HSA_ROCPROFILER_REGISTER > 0
  if (!flag().disable_tool_register()) {
    auto* profiler_api_table_ = static_cast<void*>(&hsa_api_table());
    auto lib_id = rocprofiler_register_library_indentifier_t{};
    auto rocp_reg_status =
        rocprofiler_register_library_api_table("hsa", &ROCPROFILER_REGISTER_IMPORT_FUNC(hsa),
                                               ROCP_REG_VERSION, &profiler_api_table_, 1, &lib_id);

    if (rocp_reg_status != ROCP_REG_SUCCESS && flag().report_tool_register_failures()) {
      fprintf(stderr, "[hsa-runtime][%i] rocprofiler-register returned status code %i: %s\n",
              getpid(), rocp_reg_status, rocprofiler_register_error_string(rocp_reg_status));
    }

    bool allow_v1_registration = false;
    if (os::IsEnvVarSet("HSA_TOOLS_ROCPROFILER_V1_TOOLS")) {
      // assume true if env variable is set
      allow_v1_registration = true;
      auto allow_v1_value = os::GetEnvVar("HSA_TOOLS_ROCPROFILER_V1_TOOLS");
      // support using numbers, off, false, no, n, or f
      if (!allow_v1_value.empty()) {
        if (allow_v1_value.find_first_not_of("0123456789") == std::string::npos) {
          allow_v1_registration = (std::stoi(allow_v1_value) != 0);
        } else if (std::regex_match(
                       allow_v1_value,
                       std::regex{"^(off|false|no|n|f)$", std::regex_constants::icase})) {
          allow_v1_registration = false;
        }
      }
    }

    skip_loaded_tools = (rocp_reg_status == ROCP_REG_SUCCESS && !allow_v1_registration);
  }
#endif

  std::vector<const char*> failed;

  // Get loaded libs and filter to tool libraries.
  struct lib_t {
    lib_t(os::LibHandle lib, uint32_t order, std::string name)
        : lib_(lib), order_(order), name_(name) {}
    os::LibHandle lib_;
    uint32_t order_;
    std::string name_;
  };

  std::list<lib_t> sorted;
  uint32_t env_count = 0;

  // Load env var tool lib names and determine ordering offset.
  //
  // Security: HSA_TOOLS_LIB is user-controlled and fed to dlopen(), so honoring
  // it in a secure context (setuid/setgid/file-capability) is a privilege-
  // escalation primitive. glibc scrubs its own env vars (LD_PRELOAD, ...) in
  // secure-execution mode but not HSA_TOOLS_LIB, so ignore it ourselves here.
  std::string tool_names = flag_.tools_lib_names();
  std::vector<std::string> names;
  if (tool_names != "") {
    names = parse_tool_names(std::move(tool_names));

#if defined(__linux__) || defined(__FreeBSD__)
#if defined(__FreeBSD__)
    // issetugid() is FreeBSD's equivalent of glibc's AT_SECURE: it reports
    // whether the process started with elevated privileges, which already
    // subsumes the euid/egid comparisons below.
    const bool secure = issetugid() != 0;
#else
    const bool secure =
        (geteuid() != getuid()) || (getegid() != getgid()) || (getauxval(AT_SECURE) != 0);
#endif
    if (secure) {
      if (!names.empty() && flag().report_tool_load_failures())
        fprintf(stderr,
                "HSA_TOOLS_LIB ignored: running in a secure context "
                "(setuid/setgid or AT_SECURE).\n");
      names.clear();
    }
#endif

    env_count = names.size();
  }

  // Discover loaded tools.
  std::vector<os::LibHandle> loaded_hds;
  if (!skip_loaded_tools) loaded_hds = os::GetLoadedToolsLib();
  for (auto& handle : loaded_hds) {
    const uint32_t* order = (const uint32_t*)os::GetExportAddress(handle, "HSA_AMD_TOOL_PRIORITY");
    if (order) {
      sorted.push_back(lib_t(handle, *order + env_count, os::GetLibraryName(handle)));
    } else {
      os::CloseLib(handle);
    }
  }

  // Load env var tools.
  env_count = 0;
  for (auto& name : names) {
    os::LibHandle tool = os::LoadLib(name);

    if (tool != nullptr) {
      sorted.push_back(lib_t(tool, env_count, name));
      env_count++;
    } else {
      failed.push_back(name.c_str());
      if (flag().report_tool_load_failures())
        fprintf(stderr, "Tool lib \"%s\" failed to load.\n", name.c_str());
    }
  }

  if (!sorted.empty()) {
    // Close duplicate handles
    sorted.sort([](const lib_t& lhs, const lib_t& rhs) {
      if (lhs.lib_ == rhs.lib_) return lhs.order_ < rhs.order_;
      return lhs.lib_ < rhs.lib_;
    });

    os::LibHandle current = sorted.front().lib_;
    auto it = sorted.begin();
    it++;
    while (it != sorted.end()) {
      if (it->lib_ == current) {
        os::CloseLib(current);
        auto rem = it;
        it = sorted.erase(rem);
      } else {
        current = it->lib_;
        it++;
      }
    }

    // Sort to load order
    sorted.sort([](const lib_t& lhs, const lib_t& rhs) { return lhs.order_ < rhs.order_; });

    for (auto& lib : sorted) {
      auto& tool = lib.lib_;

      rocr::AMD::callback_t<tool_init_t> ld = (tool_init_t)os::GetExportAddress(tool, "OnLoad");
      if (!ld) {
        failed.push_back(lib.name_.c_str());
        os::CloseLib(tool);
        continue;
      }
      if (!ld(&hsa_api_table().hsa_api, hsa_api_table().hsa_api.version.major_id, failed.size(),
              failed.data())) {
        failed.push_back(lib.name_.c_str());
        os::CloseLib(tool);
        continue;
      }
      tool_libs_.push_back(tool);

      rocr::AMD::callback_t<tool_wrap_t> wrap =
          (tool_wrap_t)os::GetExportAddress(tool, "WrapAgent");
      if (wrap) {
        std::vector<core::Agent*>* agent_lists[2] = {&cpu_agents_, &gpu_agents_};
        for (std::vector<core::Agent*>* agent_list : agent_lists) {
          for (size_t agent_idx = 0; agent_idx < agent_list->size(); ++agent_idx) {
            Agent* agent = wrap(agent_list->at(agent_idx));
            if (agent != NULL) {
              assert(agent->IsValid() && "Agent returned from WrapAgent is not valid");
              agent_list->at(agent_idx) = agent;
            }
          }
        }
      }

      rocr::AMD::callback_t<tool_add_t> add = (tool_add_t)os::GetExportAddress(tool, "AddAgent");
      if (add) add(this);
    }
  }
}

// When enabled, load the rocjitsu hotswap hook through the existing HSA tool lifecycle.
// Keeping its handle in tool_libs_ gives it the normal reverse-order OnUnload
// and CloseTools handling without dedicated runtime state.
hsa_status_t Runtime::LoadHotswapTool() {
  if (!flag().hotswap_enable()) return HSA_STATUS_SUCCESS;

  bool has_gfx1250_a0_agent = false;
  for (const Agent* agent : gpu_agents_) {
    char name[64] = {};
    hsa_status_t status = agent->GetInfo(HSA_AGENT_INFO_NAME, name);
    if (status != HSA_STATUS_SUCCESS) return status;
    // A0 agents report the strict target name, so match both spellings; the ASIC
    // revision below is the actual A0 discriminator.
    if (std::strcmp(name, "gfx1250") != 0 && std::strcmp(name, "gfx1250-strict") != 0) continue;

    uint32_t asic_revision = 0;
    status = agent->GetInfo(static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_ASIC_REVISION),
                            &asic_revision);
    if (status != HSA_STATUS_SUCCESS) return status;
    if (asic_revision == 0) {
      has_gfx1250_a0_agent = true;
      break;
    }
  }
  if (!has_gfx1250_a0_agent) return HSA_STATUS_SUCCESS;

#if !defined(__linux__)
  if (flag().report_tool_load_failures())
    fprintf(stderr, "rocjitsu hotswap is not supported on this platform.\n");
  return static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED);
#else
  constexpr char kHookLibrary[] = "libhsa_hotswap_rocjitsu.so";
  const std::string adjacent =
      os::GetAdjacentLibraryPath(reinterpret_cast<const void*>(&Runtime::Acquire), kHookLibrary);
  // Track the name that actually loaded (adjacent path or the fallback) so a later
  // install-failure message attributes the failure to the right library, rather than
  // always naming the adjacent path even when the fallback was used.
  std::string loaded_name;
  os::LibHandle tool = nullptr;
  // Only attempt the adjacent path when it is non-empty. GetAdjacentLibraryPath can
  // return "" (e.g. dladdr failure), and LoadLib("") -> dlopen("") is platform-
  // dependent -- it can resolve to the main program handle rather than failing.
  if (!adjacent.empty()) {
    tool = os::LoadLib(adjacent);
    loaded_name = adjacent;
  }
  if (tool == nullptr) {
    tool = os::LoadLib(kHookLibrary);
    loaded_name = kHookLibrary;
  }
  if (tool == nullptr) {
    if (flag().report_tool_load_failures())
      fprintf(stderr, "rocjitsu hotswap failed to load \"%s\" or \"%s\".\n", adjacent.c_str(),
              kHookLibrary);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Reserve the ownership slot BEFORE invoking OnLoad, so committing the DSO handle
  // to tool_libs_ after a successful install cannot fail. Otherwise a throwing
  // push_back would leave the hook installed in the live API table but absent from
  // the only reverse-unload/close list -- and because the hook rejects a second
  // OnLoad while already active, that would permanently poison a later hsa_init.
  // The reservation itself can throw (bad_alloc); handle it here so the loaded
  // library is closed rather than leaked, since this runs before OnLoad and the
  // library owns no runtime state yet.
  try {
    tool_libs_.reserve(tool_libs_.size() + 1);
  } catch (...) {
    if (flag().report_tool_load_failures())
      fprintf(stderr, "rocjitsu hotswap tool \"%s\" could not be tracked for unload.\n",
              loaded_name.c_str());
    os::CloseLib(tool);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  // Invoke OnLoad through the same exception-containing wrapper LoadTools() uses, so
  // an exception thrown by the tool during install cannot cross the C tool boundary
  // and terminate the process; it is contained and reported as an install failure.
  typedef bool (*tool_init_t)(::HsaApiTable*, uint64_t, uint64_t, const char* const*);
  rocr::AMD::callback_t<tool_init_t> on_load =
      reinterpret_cast<tool_init_t>(os::GetExportAddress(tool, "OnLoad"));
  if (on_load == nullptr ||
      !on_load(&hsa_api_table().hsa_api, hsa_api_table().hsa_api.version.major_id, 0, nullptr)) {
    if (flag().report_tool_load_failures())
      fprintf(stderr, "rocjitsu hotswap tool \"%s\" failed to install.\n", loaded_name.c_str());
    os::CloseLib(tool);
    return HSA_STATUS_ERROR;
  }

  // No-fail: capacity was reserved above, so this insertion cannot throw.
  tool_libs_.push_back(tool);
  return HSA_STATUS_SUCCESS;
#endif
}

void Runtime::UnloadTools() {
  typedef void (*tool_unload_t)();
  for (size_t i = tool_libs_.size(); i != 0; i--) {
    tool_unload_t unld;
    unld = (tool_unload_t)os::GetExportAddress(tool_libs_[i - 1], "OnUnload");
    if (unld) unld();
  }

  // Reset API table in case some tool doesn't cleanup properly
  hsa_api_table().Reset();
}

void Runtime::CloseTools() {
  // Due to valgrind bug, runtime cannot dlclose extensions see:
  // http://valgrind.org/docs/manual/faq.html#faq.unhelpful
  if (!flag_.running_valgrind()) {
    for (auto& lib : tool_libs_) os::CloseLib(lib);
  }
  tool_libs_.clear();
}

void Runtime::AsyncEventsControl::Shutdown() {
  exit.store(true, std::memory_order_release);
  hsa_signal_handle(wake)->StoreReleaseAndNotify(1);
  os::WaitForThread(thread_);
  os::CloseThread(thread_);
  thread_ = NULL;
  core::Signal::Convert(wake)->DestroySignal();
}

void Runtime::AsyncEvents::PushBack(hsa_signal_t signal, hsa_signal_condition_t cond,
                                    hsa_signal_value_t value, hsa_amd_signal_handler handler,
                                    void* arg) {
  signal_.push_back(signal);
  cond_.push_back(cond);
  value_.push_back(value);
  handler_.push_back(handler);
  arg_.push_back(arg);
}

void Runtime::AsyncEvents::CopyIndex(size_t dst, size_t src) {
  signal_[dst] = signal_[src];
  cond_[dst] = cond_[src];
  value_[dst] = value_[src];
  handler_[dst] = handler_[src];
  arg_[dst] = arg_[src];
}

size_t Runtime::AsyncEvents::Size() { return signal_.size(); }

void Runtime::AsyncEvents::PopBack() {
  signal_.pop_back();
  cond_.pop_back();
  value_.pop_back();
  handler_.pop_back();
  arg_.pop_back();
}

void Runtime::AsyncEvents::Clear() {
  signal_.clear();
  cond_.clear();
  value_.clear();
  handler_.clear();
  arg_.clear();
  age_by_event_.clear();
}

hsa_status_t Runtime::SetCustomSystemEventHandler(hsa_amd_system_event_callback_t callback,
                                                  void* data) {
  std::lock_guard<std::mutex> lock(system_event_lock_);
  system_event_handlers_.push_back(
      std::make_pair(AMD::callback_t<hsa_amd_system_event_callback_t>(callback), data));
  return HSA_STATUS_SUCCESS;
}

std::vector<std::pair<AMD::callback_t<hsa_amd_system_event_callback_t>, void*>>
Runtime::GetSystemEventHandlers() {
  std::lock_guard<std::mutex> lock(system_event_lock_);
  return system_event_handlers_;
}

hsa_status_t Runtime::SetInternalQueueCreateNotifier(hsa_amd_runtime_queue_notifier callback,
                                                     void* user_data) {
  if (internal_queue_create_notifier_) {
    return HSA_STATUS_ERROR;
  } else {
    internal_queue_create_notifier_ = callback;
    internal_queue_create_notifier_user_data_ = user_data;
    return HSA_STATUS_SUCCESS;
  }
}

void Runtime::InternalQueueCreateNotify(const hsa_queue_t* queue, hsa_agent_t agent) {
  if (internal_queue_create_notifier_)
    internal_queue_create_notifier_(queue, agent, internal_queue_create_notifier_user_data_);
}

hsa_status_t Runtime::SetSvmAttrib(void* ptr, size_t size,
                                   hsa_amd_svm_attribute_pair_t* attribute_list,
                                   size_t attribute_count) {
  uint32_t set_attribs = 0;
  std::vector<bool> agent_seen(max_node_id() + 1, false);

  std::vector<HSA_SVM_ATTRIBUTE> attribs;
  attribs.reserve(attribute_count);
  uint32_t set_flags = 0;
  uint32_t clear_flags = 0;

  auto Convert = [&](uint64_t value) -> Agent* {
    hsa_agent_t handle = {value};
    Agent* agent = Agent::Convert(handle);
    if ((agent == nullptr) || !agent->IsValid())
      throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_AGENT,
                               "Invalid agent handle in Runtime::SetSvmAttrib.");
    return agent;
  };

  auto ConvertAllowNull = [&](uint64_t value) -> Agent* {
    hsa_agent_t handle = {value};
    Agent* agent = Agent::Convert(handle);
    if ((agent != nullptr) && (!agent->IsValid()))
      throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_AGENT,
                               "Invalid agent handle in Runtime::SetSvmAttrib.");
    return agent;
  };

  auto ConfirmNew = [&](Agent* agent) {
    if (agent_seen[agent->node_id()])
      throw AMD::hsa_exception(
          HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS,
          "Multiple attributes given for the same agent in Runtime::SetSvmAttrib.");
    agent_seen[agent->node_id()] = true;
  };

  auto Check = [&](uint64_t attrib) {
    if (set_attribs & (1 << attrib))
      throw AMD::hsa_exception(HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS,
                               "Attribute given multiple times in Runtime::SetSvmAttrib.");
    set_attribs |= (1 << attrib);
  };

  auto kmtPair = [](uint32_t attrib, uint32_t value) {
    HSA_SVM_ATTRIBUTE pair = {attrib, value};
    return pair;
  };

  for (uint32_t i = 0; i < attribute_count; i++) {
    auto attrib = attribute_list[i].attribute;
    auto value = attribute_list[i].value;

    switch (attrib) {
      case HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG: {
        Check(attrib);
        switch (value) {
          case HSA_AMD_SVM_GLOBAL_FLAG_FINE_GRAINED:
            set_flags |= HSA_SVM_FLAG_COHERENT;
            break;
          case HSA_AMD_SVM_GLOBAL_FLAG_COARSE_GRAINED:
            clear_flags |= HSA_SVM_FLAG_COHERENT;
            break;
          default:
            throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT,
                                     "Invalid HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG value.");
        }
        break;
      }
      case HSA_AMD_SVM_ATTRIB_READ_ONLY: {
        Check(attrib);
        if (value)
          set_flags |= HSA_SVM_FLAG_GPU_RO;
        else
          clear_flags |= HSA_SVM_FLAG_GPU_RO;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_HIVE_LOCAL: {
        Check(attrib);
        if (value)
          set_flags |= HSA_SVM_FLAG_HIVE_LOCAL;
        else
          clear_flags |= HSA_SVM_FLAG_HIVE_LOCAL;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_MIGRATION_GRANULARITY: {
        Check(attrib);
        // Max migration size is 1GB.
        if (value > 18) value = 18;
        attribs.push_back(kmtPair(HSA_SVM_ATTR_GRANULARITY, value));
        break;
      }
      case HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION: {
        Check(attrib);
        Agent* agent = ConvertAllowNull(value);
        if (agent == nullptr)
          attribs.push_back(kmtPair(HSA_SVM_ATTR_PREFERRED_LOC, INVALID_NODEID));
        else
          attribs.push_back(kmtPair(HSA_SVM_ATTR_PREFERRED_LOC, agent->node_id()));
        break;
      }
      case HSA_AMD_SVM_ATTRIB_READ_MOSTLY: {
        Check(attrib);
        if (value)
          set_flags |= HSA_SVM_FLAG_GPU_READ_MOSTLY;
        else
          clear_flags |= HSA_SVM_FLAG_GPU_READ_MOSTLY;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_GPU_EXEC: {
        Check(attrib);
        if (value)
          set_flags |= HSA_SVM_FLAG_GPU_EXEC;
        else
          clear_flags |= HSA_SVM_FLAG_GPU_EXEC;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE: {
        Agent* agent = Convert(value);
        ConfirmNew(agent);
        if (agent->device_type() == Agent::kAmdCpuDevice) {
          set_flags |= HSA_SVM_FLAG_HOST_ACCESS;
        } else {
          attribs.push_back(kmtPair(HSA_SVM_ATTR_ACCESS, agent->node_id()));
        }
        break;
      }
      case HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE_IN_PLACE: {
        Agent* agent = Convert(value);
        ConfirmNew(agent);
        if (agent->device_type() == Agent::kAmdCpuDevice) {
          set_flags |= HSA_SVM_FLAG_HOST_ACCESS;
        } else {
          attribs.push_back(kmtPair(HSA_SVM_ATTR_ACCESS_IN_PLACE, agent->node_id()));
        }
        break;
      }
      case HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS: {
        Agent* agent = Convert(value);
        ConfirmNew(agent);
        if (agent->device_type() == Agent::kAmdCpuDevice) {
          clear_flags |= HSA_SVM_FLAG_HOST_ACCESS;
        } else {
          attribs.push_back(kmtPair(HSA_SVM_ATTR_NO_ACCESS, agent->node_id()));
        }
        break;
      }
      default:
        throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT,
                                 "Illegal or invalid attribute in Runtime::SetSvmAttrib");
    }
  }

  // Merge CPU access properties - grant access if any CPU needs access.
  // Probably wrong.
  if (set_flags & HSA_SVM_FLAG_HOST_ACCESS) clear_flags &= ~HSA_SVM_FLAG_HOST_ACCESS;

  // Add flag updates
  if (clear_flags) attribs.push_back(kmtPair(HSA_SVM_ATTR_CLR_FLAGS, clear_flags));
  if (set_flags) attribs.push_back(kmtPair(HSA_SVM_ATTR_SET_FLAGS, set_flags));

  const size_t pageSize = os::PageSize();
  uint8_t* base = AlignDown((uint8_t*)ptr, pageSize);
  uint8_t* end = AlignUp((uint8_t*)ptr + size, pageSize);
  size_t len = end - base;
  HSAKMT_STATUS error = HSAKMT_CALL(hsaKmtSVMSetAttr(base, len, attribs.size(), &attribs[0]));
  if (error != HSAKMT_STATUS_SUCCESS)
    throw AMD::hsa_exception(HSA_STATUS_ERROR, "hsaKmtSVMSetAttr failed.");

  MarkReservedAddressSvm(base, len);

  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::GetSvmAttrib(void* ptr, size_t size,
                                   hsa_amd_svm_attribute_pair_t* attribute_list,
                                   size_t attribute_count) {
  std::vector<HSA_SVM_ATTRIBUTE> attribs;
  attribs.reserve(attribute_count);

  std::vector<int> kmtIndices(attribute_count);

  bool getFlags = false;

  auto Convert = [&](uint64_t value) -> Agent* {
    hsa_agent_t handle = {value};
    Agent* agent = Agent::Convert(handle);
    if ((agent == nullptr) || !agent->IsValid())
      throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_AGENT,
                               "Invalid agent handle in Runtime::GetSvmAttrib.");
    return agent;
  };

  auto kmtPair = [](uint32_t attrib, uint32_t value) {
    HSA_SVM_ATTRIBUTE pair = {attrib, value};
    return pair;
  };

  for (uint32_t i = 0; i < attribute_count; i++) {
    auto& attrib = attribute_list[i].attribute;
    auto& value = attribute_list[i].value;

    switch (attrib) {
      case HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG:
      case HSA_AMD_SVM_ATTRIB_READ_ONLY:
      case HSA_AMD_SVM_ATTRIB_HIVE_LOCAL:
      case HSA_AMD_SVM_ATTRIB_READ_MOSTLY: {
        getFlags = true;
        kmtIndices[i] = -1;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_MIGRATION_GRANULARITY: {
        kmtIndices[i] = attribs.size();
        attribs.push_back(kmtPair(HSA_SVM_ATTR_GRANULARITY, 0));
        break;
      }
      case HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION: {
        kmtIndices[i] = attribs.size();
        attribs.push_back(kmtPair(HSA_SVM_ATTR_PREFERRED_LOC, 0));
        break;
      }
      case HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION: {
        value = Agent::Convert(GetSVMPrefetchAgent(ptr, size)).handle;
        kmtIndices[i] = -1;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_ACCESS_QUERY: {
        Agent* agent = Convert(value);
        if (agent->device_type() == Agent::kAmdCpuDevice) {
          getFlags = true;
          kmtIndices[i] = -1;
        } else {
          kmtIndices[i] = attribs.size();
          attribs.push_back(kmtPair(HSA_SVM_ATTR_ACCESS, agent->node_id()));
        }
        break;
      }
      default:
        throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT,
                                 "Illegal or invalid attribute in Runtime::SetSvmAttrib");
    }
  }

  if (getFlags) {
    // Order is important to later code.
    attribs.push_back(kmtPair(HSA_SVM_ATTR_CLR_FLAGS, 0));
    attribs.push_back(kmtPair(HSA_SVM_ATTR_SET_FLAGS, 0));
  }

  const size_t pageSize = os::PageSize();
  uint8_t* base = AlignDown((uint8_t*)ptr, pageSize);
  uint8_t* end = AlignUp((uint8_t*)ptr + size, pageSize);
  size_t len = end - base;
  if (attribs.size() != 0) {
    HSAKMT_STATUS error = HSAKMT_CALL(hsaKmtSVMGetAttr(base, len, attribs.size(), &attribs[0]));
    if (error != HSAKMT_STATUS_SUCCESS)
      throw AMD::hsa_exception(HSA_STATUS_ERROR, "hsaKmtSVMGetAttr failed.");
  }

  for (uint32_t i = 0; i < attribute_count; i++) {
    auto& attrib = attribute_list[i].attribute;
    auto& value = attribute_list[i].value;

    switch (attrib) {
      case HSA_AMD_SVM_ATTRIB_GLOBAL_FLAG: {
        if (attribs[attribs.size() - 1].value & HSA_SVM_FLAG_COHERENT) {
          value = HSA_AMD_SVM_GLOBAL_FLAG_FINE_GRAINED;
          break;
        }
        if (attribs[attribs.size() - 2].value & HSA_SVM_FLAG_COHERENT)
          value = HSA_AMD_SVM_GLOBAL_FLAG_COARSE_GRAINED;
        else
          value = HSA_AMD_SVM_GLOBAL_FLAG_INDETERMINATE;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_READ_ONLY: {
        value = (attribs[attribs.size() - 1].value & HSA_SVM_FLAG_GPU_RO);
        break;
      }
      case HSA_AMD_SVM_ATTRIB_HIVE_LOCAL: {
        value = (attribs[attribs.size() - 1].value & HSA_SVM_FLAG_HIVE_LOCAL);
        break;
      }
      case HSA_AMD_SVM_ATTRIB_MIGRATION_GRANULARITY: {
        value = attribs[kmtIndices[i]].value;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_PREFERRED_LOCATION: {
        uint64_t node = attribs[kmtIndices[i]].value;
        Agent* agent = nullptr;
        if (node != INVALID_NODEID) agent = agents_by_node_[node][0];
        value = Agent::Convert(agent).handle;
        break;
      }
      case HSA_AMD_SVM_ATTRIB_PREFETCH_LOCATION: {
        break;
      }
      case HSA_AMD_SVM_ATTRIB_READ_MOSTLY: {
        value = (attribs[attribs.size() - 1].value & HSA_SVM_FLAG_GPU_READ_MOSTLY);
        break;
      }
      case HSA_AMD_SVM_ATTRIB_ACCESS_QUERY: {
        if (kmtIndices[i] == -1) {
          // CPU agent access is stored as a flag, not as an attribute
          if (attribs[attribs.size() - 1].value & HSA_SVM_FLAG_HOST_ACCESS)
            attrib = HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE;
          else
            attrib = HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS;
        } else {
          switch (attribs[kmtIndices[i]].type) {
            case HSA_SVM_ATTR_ACCESS:
              attrib = HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE;
              break;
            case HSA_SVM_ATTR_ACCESS_IN_PLACE:
              attrib = HSA_AMD_SVM_ATTRIB_AGENT_ACCESSIBLE_IN_PLACE;
              break;
            case HSA_SVM_ATTR_NO_ACCESS:
              attrib = HSA_AMD_SVM_ATTRIB_AGENT_NO_ACCESS;
              break;
            default:
              assert(false && "Bad agent accessibility from KFD.");
          }
        }
        break;
      }
      default:
        throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT,
                                 "Illegal or invalid attribute in Runtime::GetSvmAttrib");
    }
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::SvmPrefetch(void* ptr, size_t size, hsa_agent_t agent,
                                  uint32_t num_dep_signals, const hsa_signal_t* dep_signals,
                                  hsa_signal_t completion_signal) {
  const size_t pageSize = os::PageSize();
  uintptr_t base = reinterpret_cast<uintptr_t>(AlignDown(ptr, pageSize));
  uintptr_t end = AlignUp(reinterpret_cast<uintptr_t>(ptr) + size, pageSize);
  size_t len = end - base;

  PrefetchOp* op = new PrefetchOp();
  MAKE_NAMED_SCOPE_GUARD(OpGuard, [&]() { delete op; });

  Agent* dest = Agent::Convert(agent);
  op->node_id = dest->node_id();

  op->base = reinterpret_cast<void*>(base);
  op->size = len;
  op->completion = completion_signal;
  if (num_dep_signals > 1) {
    op->remaining_deps = num_dep_signals - 1;
    for (int i = 0; i < num_dep_signals - 1; i++) op->dep_signals.push_back(dep_signals[i]);
  } else {
    op->remaining_deps = 0;
  }

  {
    std::lock_guard<std::mutex> lock(prefetch_lock_);
    // Remove all fully overlapped and trim partially overlapped ranges.
    // Get iteration bounds
    auto start = prefetch_map_.upper_bound(base);
    if (start != prefetch_map_.begin()) start--;
    auto stop = prefetch_map_.lower_bound(end);

    auto isEndNode = [&](decltype(start) node) { return node->second.next == prefetch_map_.end(); };
    auto isFirstNode = [&](decltype(start) node) {
      return node->second.prev == prefetch_map_.end();
    };

    // Trim and remove old ranges.
    while (start != stop) {
      uintptr_t startBase = start->first;
      uintptr_t startEnd = startBase + start->second.bytes;

      auto ibase = Max(startBase, base);
      auto iend = Min(startEnd, end);
      // Check for overlap
      if (ibase < iend) {
        // Second range check
        if (iend < startEnd) {
          auto ret = prefetch_map_.insert(
              std::make_pair(iend, PrefetchRange(startEnd - iend, start->second.op)));
          assert(ret.second && "Prefetch map insert failed during range split.");

          auto it = ret.first;
          it->second.prev = start;
          it->second.next = start->second.next;
          start->second.next = it;
          if (!isEndNode(it)) it->second.next->second.prev = it;
        }

        // Is the first interval of the old range valid
        if (startBase < ibase) {
          start->second.bytes = ibase - startBase;
        } else {
          if (isFirstNode(start)) {
            start->second.op->prefetch_map_entry = start->second.next;
            if (!isEndNode(start)) start->second.next->second.prev = prefetch_map_.end();
          } else {
            start->second.prev->second.next = start->second.next;
            if (!isEndNode(start)) start->second.next->second.prev = start->second.prev;
          }
          start = prefetch_map_.erase(start);
          continue;
        }
      }
      start++;
    }

    // Insert new range.
    auto ret = prefetch_map_.insert(std::make_pair(base, PrefetchRange(len, op)));
    assert(ret.second && "Prefetch map insert failed.");

    auto it = ret.first;
    op->prefetch_map_entry = it;
    it->second.next = it->second.prev = prefetch_map_.end();
  }

  // Remove the prefetch's ranges from the map.
  static auto removePrefetchRanges = [](PrefetchOp* op) {
    std::lock_guard<std::mutex> lock(Runtime::runtime_singleton_->prefetch_lock_);
    auto it = op->prefetch_map_entry;
    while (it != Runtime::runtime_singleton_->prefetch_map_.end()) {
      auto next = it->second.next;
      Runtime::runtime_singleton_->prefetch_map_.erase(it);
      it = next;
    }
  };

  // Prefetch Signal handler for synchronization.
  static hsa_amd_signal_handler signal_handler = [](hsa_signal_value_t value, void* arg) {
    PrefetchOp* op = reinterpret_cast<PrefetchOp*>(arg);

    if (op->remaining_deps > 0) {
      op->remaining_deps--;
      Runtime::runtime_singleton_->SetAsyncSignalHandler(
          op->dep_signals[op->remaining_deps], HSA_SIGNAL_CONDITION_EQ, 0, signal_handler, arg);
      return false;
    }

    HSA_SVM_ATTRIBUTE attrib;
    attrib.type = HSA_SVM_ATTR_PREFETCH_LOC;
    attrib.value = op->node_id;
    HSAKMT_STATUS error = HSAKMT_CALL(hsaKmtSVMSetAttr(op->base, op->size, 1, &attrib));
    assert(error == HSAKMT_STATUS_SUCCESS && "KFD Prefetch failed.");
    (void)error;

    removePrefetchRanges(op);

    if (op->completion.handle != 0) Signal::Convert(op->completion)->SubRelaxed(1);
    delete op;

    return false;
  };

  auto no_dependencies = [](void* arg) { signal_handler(0, arg); };

  MAKE_NAMED_SCOPE_GUARD(RangeGuard, [&]() { removePrefetchRanges(op); });

  hsa_status_t err;
  if (num_dep_signals == 0)
    err = AMD::hsa_amd_async_function(no_dependencies, op);
  else
    err = SetAsyncSignalHandler(dep_signals[num_dep_signals - 1], HSA_SIGNAL_CONDITION_EQ, 0,
                                signal_handler, op);
  if (err != HSA_STATUS_SUCCESS) throw AMD::hsa_exception(err, "Signal handler unable to be set.");

  RangeGuard.Dismiss();
  OpGuard.Dismiss();
  return HSA_STATUS_SUCCESS;
}

Agent* Runtime::GetSVMPrefetchAgent(void* ptr, size_t size) {
  const size_t pageSize = os::PageSize();
  uintptr_t base = reinterpret_cast<uintptr_t>(AlignDown(ptr, pageSize));
  uintptr_t end = AlignUp(reinterpret_cast<uintptr_t>(ptr) + size, pageSize);

  std::vector<std::pair<uintptr_t, uintptr_t>> holes;

  std::lock_guard<std::mutex> lock(Runtime::runtime_singleton_->prefetch_lock_);
  auto start = prefetch_map_.upper_bound(base);
  if (start != prefetch_map_.begin()) start--;
  auto stop = prefetch_map_.lower_bound(end);

  // KFD returns -1 for no or mixed destinations.
  uint32_t prefetch_node = -2;
  if (start != stop) {
    prefetch_node = start->second.op->node_id;
  }

  while (start != stop) {
    uintptr_t startBase = start->first;
    uintptr_t startEnd = startBase + start->second.bytes;

    auto ibase = Max(base, startBase);
    auto iend = Min(end, startEnd);
    // Check for intersection with the query
    if (ibase < iend) {
      // If prefetch locations are different then we report null agent.
      if (prefetch_node != start->second.op->node_id) return nullptr;

      // Push leading gap to an array for checking KFD.
      if (base < ibase) holes.push_back(std::make_pair(base, ibase - base));

      // Trim query range.
      base = iend;
    }
    start++;
  }
  if (base < end) holes.push_back(std::make_pair(base, end - base));

  HSA_SVM_ATTRIBUTE attrib;
  attrib.type = HSA_SVM_ATTR_PREFETCH_LOC;
  for (auto& range : holes) {
    HSAKMT_STATUS error = HSAKMT_CALL(
        hsaKmtSVMGetAttr(reinterpret_cast<void*>(range.first), range.second, 1, &attrib));
    assert(error == HSAKMT_STATUS_SUCCESS && "KFD prefetch query failed.");
    (void)error;

    if (attrib.value == -1) return nullptr;
    if (prefetch_node == -2) prefetch_node = attrib.value;
    if (prefetch_node != attrib.value) return nullptr;
  }

  assert(prefetch_node != -2 && "prefetch_node was not updated.");
  assert(prefetch_node != -1 && "Should have already returned.");
  return agents_by_node_[prefetch_node][0];
}

hsa_status_t Runtime::SvmBatchDiscard(void** ptrs, size_t* sizes, uint32_t count,
                                      uint32_t num_dep_signals, const hsa_signal_t* dep_signals,
                                      hsa_signal_t completion_signal) {
#if !defined(__linux__) && !defined(__FreeBSD__)
  return HSA_STATUS_ERROR;
#else
  const size_t kPageSize = os::PageSize();

  // Get a CPU agent for migration target
  if (cpu_agents().empty()) return HSA_STATUS_ERROR;

  // Validate the pointers
  for (int i = 0; i < count; i++) {
    hsa_amd_pointer_info_t ptr_info = {};
    ptr_info.size = sizeof(ptr_info);
    hsa_status_t status = PtrInfo(ptrs[i], &ptr_info, nullptr, nullptr, nullptr);
    if (status != HSA_STATUS_SUCCESS) {
      debug_warning(false && "Retrieving SVM pointer information failed");
      return status;
    }

    // Managed SVM is reserved with HSA_AMD_VMEM_ADDRESS_NO_REGISTER (registered == false).
    // After hsa_amd_svm_attributes_set the same reservation is reported as
    // HSA_EXT_POINTER_TYPE_SVM. Registered VMM reservations stay ineligible.
    if (ptr_info.registered ||
        (ptr_info.type != HSA_EXT_POINTER_TYPE_RESERVED_ADDR &&
         ptr_info.type != HSA_EXT_POINTER_TYPE_SVM)) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }

  // Discard operation context
  struct DiscardOp {
    std::vector<uint32_t> target_cpus;
    std::vector<std::pair<void*, size_t>> regions;
    std::atomic<uint32_t> remaining_deps;
    hsa_signal_t completion;
  };

  DiscardOp* op = new DiscardOp();
  MAKE_NAMED_SCOPE_GUARD(OpGuard, [&]() { delete op; });

  // Prepare memory regions with page alignment and store target cpu agent for each region
  op->regions.reserve(count);
  op->target_cpus.reserve(count);
  op->completion = completion_signal;

  for (uint32_t i = 0; i < count; i++) {
    uint8_t* base = AlignDown((uint8_t*)ptrs[i], kPageSize);
    uint8_t* end = AlignUp((uint8_t*)ptrs[i] + sizes[i], kPageSize);
    size_t len = end - base;

    op->regions.emplace_back(std::make_pair(reinterpret_cast<void*>(base), len));

    // Query the nearest cpu agent for the region
    HSA_SVM_ATTRIBUTE attr;
    attr.type = HSA_SVM_ATTR_PREFERRED_LOC;
    attr.value = 0;

    Agent* cpu_agent = nullptr;
    HSAKMT_STATUS status = HSAKMT_CALL(hsaKmtSVMGetAttr(base, len, 1, &attr));

    if (status == HSAKMT_STATUS_SUCCESS &&
        (attr.value != 0xFFFFFFFF && attr.value != INVALID_NODEID)) {
      core::Agent* agent = agents_by_node_[attr.value][0];

      if (agent->device_type() == core::Agent::kAmdCpuDevice) {
        // Already on a CPU agent; skip prefetch for this region
        op->target_cpus.push_back(UINT32_MAX);
        continue;
      } else {
        cpu_agent = agent->GetNearestCpuAgent();
      }
    }

    if (!cpu_agent) {
      // Fallback to use first available CPU agent when nearest fails
      cpu_agent = cpu_agents_[0];
    }
    op->target_cpus.push_back(cpu_agent->node_id());
  }

  // Dependancy signals already at 0 need not be monitored.
  std::vector<hsa_signal_t> pending_deps;
  pending_deps.reserve(num_dep_signals);
  for (int i = 0; i < num_dep_signals; i++) {
    if (Signal::Convert(dep_signals[i])->LoadRelaxed() != 0) {
      pending_deps.push_back(dep_signals[i]);
    }
  }

  /* Function to discard all memory regions once dependencies are cleared.
  For every region, prefetch to target cpu (if not already on cpu), then discard pages */
  static auto discard_all = [](DiscardOp* op) {
    for (size_t i = 0; i < op->regions.size(); i++) {
      void* base = op->regions[i].first;
      size_t size = op->regions[i].second;
      uint32_t target_cpu = op->target_cpus[i];

      if (target_cpu != UINT32_MAX) {
        HSA_SVM_ATTRIBUTE attr;
        attr.type = HSA_SVM_ATTR_PREFETCH_LOC;
        attr.value = target_cpu;

        HSAKMT_STATUS err = HSAKMT_CALL(hsaKmtSVMSetAttr(base, size, 1, &attr));
        if (err != HSAKMT_STATUS_SUCCESS) {
          debug_warning(false && "hsaKmtSVMSetAttr prefetch failed in SvmBatchDiscard");
        }
      }

      int res = madvise(base, size, MADV_FREE);
      if (res != 0) {
        debug_warning(false && "madvise MADV_FREE failed in SvmBatchDiscard");
      }
    }

    // Signal completion and cleanup after all regions have been discarded
    if (op->completion.handle != 0) {
      Signal::Convert(op->completion)->SubRelaxed(1);
    }
    delete op;
  };

  /* Each pending dep signal calls this handler when it reaches 0.
  The last one to decrement remaining_deps to 0 will trigger the discard. */
  static hsa_amd_signal_handler signal_handler = [](hsa_signal_value_t value, void* arg) {
    DiscardOp* op = reinterpret_cast<DiscardOp*>(arg);

    if (op->remaining_deps.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      discard_all(op);
    }
    return false;
  };

  // Dispatch discard call directly if there are no pending deps
  if (pending_deps.empty()) {
    op->remaining_deps.store(1, std::memory_order_release);
    auto no_dependencies = [](void* arg) { signal_handler(0, arg); };
    hsa_status_t err = AMD::hsa_amd_async_function(no_dependencies, op);
    if (err != HSA_STATUS_SUCCESS) {
      throw AMD::hsa_exception(err, "Failed to schedule async discard operation");
    }
  } else {
    // Set signal handlers for all pending dependencies
    op->remaining_deps.store(static_cast<uint32_t>(pending_deps.size()), std::memory_order_release);
    for (size_t i = 0; i < pending_deps.size(); i++) {
      /* SetAsyncSignalHandler currently always returns HSA_STATUS_SUCCESS. If it is modified to
      return errors in the future, we need to handle the possibility of use-after-free and double
      deletion of op if this call fails midway and leaves some handlers set but not others. */
      SetAsyncSignalHandler(pending_deps[i], HSA_SIGNAL_CONDITION_EQ, 0, signal_handler, op);
    }
  }

  OpGuard.Dismiss();
  return HSA_STATUS_SUCCESS;
#endif
}

hsa_status_t Runtime::SvmDiscardAndPrefetchBatch(void** ptrs, size_t* sizes, uint32_t count,
                                                 const hsa_agent_t* dst_agents,
                                                 uint32_t num_dst_agents,
                                                 uint32_t num_dep_signals,
                                                 const hsa_signal_t* dep_signals,
                                                 hsa_signal_t completion_signal) {
#if !defined(__linux__) && !defined(__FreeBSD__)
  return HSA_STATUS_ERROR;
#else
  const size_t kPageSize = os::PageSize();

  // Resolve and validate all unique destination agents up front
  std::vector<uint32_t> gpu_nodes(num_dst_agents);
  for (uint32_t i = 0; i < num_dst_agents; i++) {
    core::Agent* agent = Agent::Convert(dst_agents[i]);
    if (agent == nullptr || agent->device_type() != core::Agent::kAmdGpuDevice)
      return HSA_STATUS_ERROR_INVALID_AGENT;
    gpu_nodes[i] = agent->node_id();
  }

  // Validate the pointers; only vmem-reserved addresses supported
  for (uint32_t i = 0; i < count; i++) {
    hsa_amd_pointer_info_t ptr_info = {};
    ptr_info.size = sizeof(ptr_info);
    hsa_status_t status = PtrInfo(ptrs[i], &ptr_info, nullptr, nullptr, nullptr);
    if (status != HSA_STATUS_SUCCESS) {
      debug_warning(false && "Retrieving SVM pointer information failed");
      return status;
    }
    // Same eligibility as SvmBatchDiscard: unregistered reservations, including those
    // reported as HSA_EXT_POINTER_TYPE_SVM after hsa_amd_svm_attributes_set.
    if (ptr_info.registered ||
        (ptr_info.type != HSA_EXT_POINTER_TYPE_RESERVED_ADDR &&
         ptr_info.type != HSA_EXT_POINTER_TYPE_SVM))
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // Operation context
  struct DiscardAndPrefetchOp {
    std::vector<uint32_t> target_gpus;    // per-region dest gpu node for prefetch
    std::vector<std::pair<void*, size_t>> regions;
    std::atomic<uint32_t> remaining_deps;
    hsa_signal_t completion;
  };

  DiscardAndPrefetchOp* op = new DiscardAndPrefetchOp();
  MAKE_NAMED_SCOPE_GUARD(OpGuard, [&]() { delete op; });

  op->completion = completion_signal;
  op->regions.reserve(count);
  op->target_gpus.reserve(count);

  // Build page-aligned region list, resolve gpus for every region
  for (uint32_t i = 0; i < count; i++) {
    uint8_t* base = AlignDown((uint8_t*)ptrs[i], kPageSize);
    uint8_t* end = AlignUp((uint8_t*)ptrs[i] + sizes[i], kPageSize);
    size_t len = end - base;

    op->regions.emplace_back(std::make_pair(reinterpret_cast<void*>(base), len));
    op->target_gpus.push_back(gpu_nodes[i]);
  }

  // Filter out dependency signals already at 0
  std::vector<hsa_signal_t> pending_deps;
  pending_deps.reserve(num_dep_signals);
  for (uint32_t i = 0; i < num_dep_signals; i++) {
    if (Signal::Convert(dep_signals[i])->LoadRelaxed() != 0)
      pending_deps.push_back(dep_signals[i]);
  }

  static auto discard_and_prefetch_all = [](DiscardAndPrefetchOp* op) {
    for (size_t i = 0; i < op->regions.size(); i++) {
      void* base = op->regions[i].first;
      size_t size = op->regions[i].second;
      uint32_t target_gpu = op->target_gpus[i];

      int res = madvise(base, size, MADV_DONTNEED);
      if (res != 0)
        debug_warning(false && "madvise MADV_DONTNEED failed in SvmDiscardAndPrefetchBatch");

      // prefetch to dest gpu
      HSA_SVM_ATTRIBUTE gpu_attr;
      gpu_attr.type = HSA_SVM_ATTR_PREFETCH_LOC;
      gpu_attr.value = target_gpu;
      HSAKMT_STATUS err = HSAKMT_CALL(hsaKmtSVMSetAttr(base, size, 1, &gpu_attr));
      if (err != HSAKMT_STATUS_SUCCESS)
        debug_warning(false && "hsaKmtSVMSetAttr gpu prefetch failed in SvmDiscardAndPrefetchBatch");
    }

    if (op->completion.handle != 0)
      Signal::Convert(op->completion)->SubRelaxed(1);
    delete op;
  };

  /* Every dep signal calls this handler when it reaches 0. The last one to decrement 
  remaining_deps to 0 triggers the discard-and-prefetch op on all memory ranges */
  static hsa_amd_signal_handler signal_handler = [](hsa_signal_value_t value, void* arg) {
    DiscardAndPrefetchOp* op = reinterpret_cast<DiscardAndPrefetchOp*>(arg);
    if (op->remaining_deps.fetch_sub(1, std::memory_order_acq_rel) == 1)
      discard_and_prefetch_all(op);
    return false;
  };

  // Dispatch directly if there are no pending deps, otherwise register signal handlers
  if (pending_deps.empty()) {
    op->remaining_deps.store(1, std::memory_order_release);
    auto no_dependencies = [](void* arg) { signal_handler(0, arg); };
    hsa_status_t err = AMD::hsa_amd_async_function(no_dependencies, op);
    if (err != HSA_STATUS_SUCCESS)
      throw AMD::hsa_exception(err, "Failed to schedule async discard-and-prefetch operation");
  } else {
    op->remaining_deps.store(static_cast<uint32_t>(pending_deps.size()), std::memory_order_release);
    for (size_t i = 0; i < pending_deps.size(); i++) {
      /* SetAsyncSignalHandler currently always returns HSA_STATUS_SUCCESS. If it is modified to
      return errors in the future, we need to handle the possibility of use-after-free and double
      deletion of op if this call fails midway and leaves some handlers set but not others. */
      SetAsyncSignalHandler(pending_deps[i], HSA_SIGNAL_CONDITION_EQ, 0, signal_handler, op);
    }
  }

  OpGuard.Dismiss();
  return HSA_STATUS_SUCCESS;
#endif
}

hsa_status_t Runtime::DmaBufExport(const void* ptr, size_t size, int* dmabuf, uint64_t* offset,
                                   uint64_t flags) {
  std::shared_lock<std::shared_mutex> lock(memory_lock_);
  // Lookup containing allocation.
  auto mem = allocation_map_.upper_bound(ptr);
  if (mem != allocation_map_.begin()) {
    mem--;
    if ((mem->first <= ptr) &&
        (ptr < reinterpret_cast<const uint8_t*>(mem->first) + mem->second.size)) {
      // Check size is in bounds.
      if (uintptr_t(ptr) - uintptr_t(mem->first) + size <= mem->second.size) {
        switch (mem->second.region->owner()->device_type()) {
          case Agent::kAmdGpuDevice: {
            auto* owner = static_cast<AMD::GpuAgent*>(mem->second.region->owner());

            if (flags & HSA_AMD_DMABUF_MAPPING_TYPE_PCIE && !owner->is_xgmi_cpu_gpu() &&
                !owner->LargeBarEnabled()) {
              return static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED);
            }
          } break;
          case Agent::kAmdCpuDevice:
            return HSA_STATUS_ERROR_INVALID_AGENT;
          case Agent::kAmdAieDevice:
            break;
          case Agent::kUnknownDevice:
            return HSA_STATUS_ERROR_INVALID_AGENT;
        }

        int fd;
        uint64_t off;
        hsa_status_t err = (HSAKMT_CALL(hsaKmtExportDMABufHandle(const_cast<void*>(ptr), size, &fd,
                                                                 &off)) == HSAKMT_STATUS_SUCCESS)
            ? HSA_STATUS_SUCCESS
            : HSA_STATUS_ERROR;
        if (err != HSA_STATUS_SUCCESS) {
          assert((err != HSA_STATUS_ERROR_INVALID_ARGUMENT) &&
                 "Thunk does not recognize an expected allocation.");
          return err;
        }

        *dmabuf = fd;
        *offset = off;
        return HSA_STATUS_SUCCESS;
      }
    }
  }
  return HSA_STATUS_ERROR_INVALID_ALLOCATION;
}

hsa_status_t Runtime::VMemoryAddressReserve(void** va, size_t size, uint64_t address,
                                            uint64_t alignment, uint64_t flags) {
  void* addr = (void*)address;
  HsaMemFlags memFlags = {};

  if (!alignment) alignment = rocr::os::PageSize();

  std::lock_guard<std::shared_mutex> lock(memory_lock_);

  if (flags & HSA_AMD_VMEM_ADDRESS_NO_REGISTER) {
    auto mem = rocr::os::ReserveMemory(addr, size, alignment, rocr::os::MEM_PROT_RW);
    if (mem == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

    auto aligned = AlignUp(mem, alignment);

    // Hint to enable THP for large host allocations which can help in performance gain
    constexpr size_t kLargePageSize = 2 * 1024 * 1024;
    if (size >= kLargePageSize) {
#if defined(__linux__) || defined(__FreeBSD__)
      if (madvise(aligned, size, MADV_HUGEPAGE))
        debug_warning(false && "madvise with MADV_HUGEPAGE failed");
#endif
    }

    reserved_address_map_[aligned] = AddressHandle(mem, size, false);
    *va = aligned;
    return HSA_STATUS_SUCCESS;
  }

  memFlags.ui32.OnlyAddress = 1;
  memFlags.ui32.FixedAddress = 1;

  /* Try to reserving the VA requested by user */
  if (HSAKMT_CALL(hsaKmtAllocMemoryAlign(0, size, alignment, memFlags, &addr)) !=
      HSAKMT_STATUS_SUCCESS) {
    memFlags.ui32.FixedAddress = 0;
    /* Could not reserved VA requested, allocate alternate VA */
    if (HSAKMT_CALL(hsaKmtAllocMemoryAlign(0, size, alignment, memFlags, &addr)) !=
        HSAKMT_STATUS_SUCCESS)
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  reserved_address_map_[addr] = AddressHandle(addr, size, true);
  *va = addr;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryAddressFree(void* va, size_t size) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  std::map<const void*, AddressHandle>::iterator it = reserved_address_map_.find(va);

  if (it == reserved_address_map_.end()) {
    debug_warning(false && "Can't find address in reserved address");
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  if (size != it->second.size) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  if (it->second.use_count > 0) {
    return HSA_STATUS_ERROR_RESOURCE_FREE;
  }

  if (it->second.registered) {
    if (HSAKMT_CALL(hsaKmtFreeMemory(it->second.os_addr, size)) != HSAKMT_STATUS_SUCCESS) {
      return HSA_STATUS_ERROR;
    }
  } else if (!rocr::os::ReleaseMemory(it->second.os_addr, size)) {
    return HSA_STATUS_ERROR;
  }

  reserved_address_map_.erase(it);
  return HSA_STATUS_SUCCESS;
}

Runtime::MemoryHandle* Runtime::FindMemoryHandle(Runtime::MemoryHandle* handle) {
  if (handle == nullptr) return nullptr;
  auto it = memory_handles.find(MemoryHandle::Convert(handle));
  return it == memory_handles.end() ? nullptr : it->second.get();
}

void Runtime::ReleaseMemoryHandle(Runtime::MemoryHandle* handle) {
  if (handle == nullptr) return;
  memory_handles.erase(MemoryHandle::Convert(handle));
}

// Note: VMemoryCreateBackingStore should be called with &memory_lock_ held
hsa_status_t Runtime::VMemoryCreateBackingStore(const MemoryRegion* region, size_t size,
                                                MemoryRegion::AllocateFlags& alloc_flags,
                                                DriverMemoryHandle* driver_handle,
                                                Agent** drm_owner) {
  auto agentOwner = region->owner();

  /* Host memory has no DRM device of its own, so the GTT allocation and the DRM import
  that follows must be done using the same GPU. Rocr chooses that GPU here and passes it
  down instead of letting thunk fall back to the default gpu node 0 */
  core::Agent* agent_for_drm = agentOwner;
  uint32_t alloc_node_id = 0;
  *drm_owner = nullptr;
  if (agentOwner->device_type() == core::Agent::DeviceType::kAmdCpuDevice) {
    if (gpu_agents().empty()) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    agent_for_drm = gpu_agents()[0];
    // The driver places GTT pages on the NUMA node of the GPU that allocates them, so
    // prefer a GPU attached to the owning CPU agent's node.
    for (auto gpu : gpu_agents()) {
      if (gpu->GetNearestCpuAgent() == agentOwner) {
        agent_for_drm = gpu;
        break;
      }
    }
    *drm_owner = agent_for_drm;
    alloc_node_id = agent_for_drm->node_id();
    alloc_flags |= MemoryRegion::AllocateGTTAccess;
  }

  hsa_status_t status = region->Allocate(size, alloc_flags, alloc_node_id, driver_handle);
  if (status != HSA_STATUS_SUCCESS) return status;

  // TODO: Combine the Allocate and CreateShareableHandle into a single function.
  uint64_t offset;

  // alloc_handle goes in as the allocation handle and is transformed in place into the shareable
  // memory handle. This lets the driver recover the allocation from its native id (no virtual
  // address, which may be null for memory-only allocations) without a pointer lookup.
  status = agent_for_drm->driver().CreateShareableHandle(driver_handle, *agent_for_drm, &offset);
  if (status != HSA_STATUS_SUCCESS) {
    region->Free(*driver_handle);
    return status;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryHandleCreate(const MemoryRegion* region, size_t size,
                                          MemoryRegion::AllocateFlags alloc_flags,
                                          uint64_t flags_unused,
                                          hsa_amd_vmem_alloc_handle_t* memoryOnlyHandle) {
  const AMD::MemoryRegion* memRegion = static_cast<const AMD::MemoryRegion*>(region);
  if (!IsMultipleOf(size, memRegion->GetPageSize())) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  core::DriverMemoryHandle driver_handle = {};
  core::Agent* drm_owner = nullptr;

  hsa_status_t status =
      VMemoryCreateBackingStore(region, size, alloc_flags, &driver_handle, &drm_owner);
  if (status != HSA_STATUS_SUCCESS) return status;

  auto memoryHandle =
      std::make_unique<MemoryHandle>(region, flags_unused, driver_handle, alloc_flags);
  if (drm_owner) memoryHandle->drm_owner = drm_owner;

  *memoryOnlyHandle = MemoryHandle::Convert(memoryHandle.get());
  memory_handles.emplace(*memoryOnlyHandle, std::move(memoryHandle));
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryHandleRelease(hsa_amd_vmem_alloc_handle_t memoryOnlyHandle) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  MemoryHandle* memoryHandle = FindMemoryHandle(MemoryHandle::Convert(memoryOnlyHandle));

  if (memoryHandle == nullptr) {
    debug_warning(false && "Can't find memory handle");
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  if (!memoryHandle->ref_count) return HSA_STATUS_ERROR_INVALID_ALLOCATION;

  if ((--memoryHandle->ref_count) == 0) {
    // From documentation, the handle can be released while there are still outstanding mappings. If
    // there are outstanding mappings, then we just decrement the ref count and exit. We will free
    // this handle when the last MappedHandle is deleted
    // and use_count == 0 and ref_count == 0.

    if (memoryHandle->use_count > 0) return HSA_STATUS_SUCCESS;

    ReleaseMemoryHandle(memoryHandle);
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryHandleMap(void* va, size_t size, size_t in_offset,
                                       hsa_amd_vmem_alloc_handle_t memoryOnlyHandle,
                                       uint64_t flags) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  auto addressHandle = VMemoryFindReservedAddressHandle(va);
  if (addressHandle == nullptr ||
      reinterpret_cast<uint8_t*>(va) + size >
          reinterpret_cast<uint8_t*>(addressHandle->os_addr) + addressHandle->size) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  /* Confirm that this VA range has not been mapped yet */
  auto upperMappedHandleIt = mapped_handle_map_.upper_bound(va);
  if (upperMappedHandleIt != mapped_handle_map_.begin()) {
    upperMappedHandleIt--;
    if ((reinterpret_cast<const uint8_t*>(upperMappedHandleIt->first) +
         upperMappedHandleIt->second.size) > va) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }
  auto lowerMappedHandleIt = mapped_handle_map_.lower_bound(va);
  if (lowerMappedHandleIt != mapped_handle_map_.end()) {
    if (reinterpret_cast<uint8_t*>(va) + size > lowerMappedHandleIt->first) {
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    }
  }

  MemoryHandle* memoryHandle = FindMemoryHandle(MemoryHandle::Convert(memoryOnlyHandle));
  if (memoryHandle == nullptr) {
    debug_warning(false && "Can't find memory handle");
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  uint64_t offset = 0;
  // Register the mapping
  mapped_handle_map_.emplace(std::piecewise_construct, std::forward_as_tuple(va),
                             std::forward_as_tuple(memoryHandle, addressHandle, va, offset, size,
                                                   HSA_ACCESS_PERMISSION_NONE));
  addressHandle->use_count++;
  memoryHandle->use_count++;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryHandleUnmap(void* va, size_t size) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  std::list<std::pair<void*, MappedHandle*>> mappedHandles;

  // va + size may consist of multiple MappedHandle's.
  // Build a list lf MappedHandles within this VA range.

  uint8_t* va_ptr = reinterpret_cast<uint8_t*>(va);
  uint8_t* va_chunk = va_ptr;
  while (va_chunk < va_ptr + size) {
    auto mappedHandleIt = mapped_handle_map_.find(va_chunk);
    // Cannot find a contiguous list of MappedHandles for the full VA range
    if (mappedHandleIt == mapped_handle_map_.end()) {
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    }

    mappedHandles.push_back(std::make_pair(va_chunk, &mappedHandleIt->second));
    va_chunk += mappedHandleIt->second.size;
  }
  if (va_chunk != va_ptr + size) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  for (auto mappedHandleIt : mappedHandles) {
    // Remove access from all agents that were allowed access
    for (auto agentPermsIt = mappedHandleIt.second->allowed_agents.begin();
         agentPermsIt != mappedHandleIt.second->allowed_agents.end();) {
      assert(mappedHandleIt.first == agentPermsIt->second.va);
      hsa_status_t status = agentPermsIt->second.RemoveAccess();
      if (status != HSA_STATUS_SUCCESS) {
        return status;
      }
      agentPermsIt = mappedHandleIt.second->allowed_agents.erase(agentPermsIt);
    }

    assert(mappedHandleIt.second->address_handle->use_count >= 1);
    mappedHandleIt.second->address_handle->use_count--;
    assert(mappedHandleIt.second->mem_handle->use_count >= 1);
    mappedHandleIt.second->mem_handle->use_count--;

    if (!mappedHandleIt.second->mem_handle->use_count &&
        !mappedHandleIt.second->mem_handle->ref_count) {
      // User called VMemoryHandleRelease while this mapping was still
      // outstanding. We need to delete the MemoryHandle as it is the last
      // MappedHandle that was using it.
      ReleaseMemoryHandle(mappedHandleIt.second->mem_handle);
    }
    mapped_handle_map_.erase(mappedHandleIt.first);
  }
  return HSA_STATUS_SUCCESS;
}

/* A grant the driver cannot back would SIGSEGV on first touch, so a refusal must surface as
   an error rather than a silent success. */
static hsa_status_t HsaKmtStatusToHostViewStatus(HSAKMT_STATUS status) {
  switch (status) {
    case HSAKMT_STATUS_SUCCESS:
      return HSA_STATUS_SUCCESS;
    case HSAKMT_STATUS_NOT_SUPPORTED:
      return HSA_STATUS_ERROR_INVALID_ALLOCATION;
    case HSAKMT_STATUS_INVALID_HANDLE:
    case HSAKMT_STATUS_INVALID_PARAMETER:
      return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    default:
      return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }
}

Runtime::MappedHandleAllowedAgent::MappedHandleAllowedAgent(MappedHandle* _mappedHandle,
                                                            Agent* targetAgent, void* va,
                                                            size_t size,
                                                            hsa_access_permission_t perms)
    : va(va),
      size(size),
      targetAgent(targetAgent),
      permissions(perms),
      mappedHandle(_mappedHandle) {
  // CPU agents have access as the memory is already mapped to the host.
  if (targetAgent->device_type() == core::Agent::DeviceType::kAmdCpuDevice) {
    return;
  }

  MemoryHandle* memHandle = mappedHandle->mem_handle;

  /* Avoid creating multiple amdgpu bos in the same gpu agent that was used
  for drm import of host memory during the creation of a shareable_handle */
  if (memHandle->drm_owner == targetAgent) {
    driver_handle = memHandle->driver_handle;
    owns_driver_handle = false;
    return;
  }

  hsa_status_t status;
  if (memHandle->imported && memHandle->is_fabric_handle) {
    status = targetAgent->driver().ImportMemoryHandle(
        *targetAgent, &driver_handle, ShareType::FABRIC_HANDLE, &memHandle->driver_handle);
  } else {
    status = targetAgent->driver().ImportMemoryHandle(
        *targetAgent, &driver_handle, ShareType::DMABUF_FD, &memHandle->driver_handle);
  }
  if (status != HSA_STATUS_SUCCESS) throw AMD::hsa_exception(status, "Failed to import memory");
}

Runtime::MappedHandleAllowedAgent::~MappedHandleAllowedAgent() {
  if (targetAgent->device_type() == core::Agent::DeviceType::kAmdCpuDevice) {
    /* The thunk owns the CPU view and no-ops when it never placed one, so va is left as the
       caller's reservation. */
    if (core::Runtime::runtime_singleton_->thunkLoader()->IsDXG()) {
      if (HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa) != nullptr) {
        HSAKMT_STATUS kmt = HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa(
            reinterpret_cast<HsaMemoryObjectHandle>(mappedHandle->mem_handle->driver_handle.handle),
            va, 0, static_cast<HSAuint64>(size)));
        assert(kmt == HSAKMT_STATUS_SUCCESS && "Failed to drop host mapping");
        (void)kmt;
      }
      return;
    }

    /* Remap the CPU mapping back to anonymous, freeing the DRM FD while retaining VA reservation */
    bool result = rocr::os::UncommitMemory(va, size);
    assert(result && "Failed to remap VA to anonymous");
    (void)result;
  } else {
    if (owns_driver_handle) {
      hsa_status_t status = targetAgent->driver().DestroyMemoryHandle(&driver_handle);
      assert(status == HSA_STATUS_SUCCESS);
      (void)status;
    }
  }
}

hsa_status_t Runtime::MappedHandleAllowedAgent::EnableAccess(hsa_access_permission_t perms) {
  if (targetAgent->device_type() == core::Agent::DeviceType::kAmdCpuDevice) {
    /* The thunk picks the lock address, relocates it onto va and applies the permissions:
       no mmap offset, no device file, nothing to protect here. */
    if (core::Runtime::runtime_singleton_->thunkLoader()->IsDXG()) {
      if (HSAKMT_CALL(hsaKmtMemoryCpuMapToVa) == nullptr) return HSA_STATUS_ERROR;
      hsa_status_t status = HsaKmtStatusToHostViewStatus(HSAKMT_CALL(hsaKmtMemoryCpuMapToVa(
          reinterpret_cast<HsaMemoryObjectHandle>(mappedHandle->mem_handle->driver_handle.handle),
          va, 0, static_cast<HSAuint64>(size), static_cast<HSAuint32>(perms))));
      if (status == HSA_STATUS_SUCCESS) permissions = perms;
      return status;
    }

    MemoryHandle* memHandle = mappedHandle->mem_handle;

    // Map imported dma-bufs through the fd so the exporting device services CPU faults.
    // A render-node offset from any other device SIGBUSes on first access.
    if (memHandle->imported && !memHandle->is_fabric_handle) {
      if (!rocr::os::MapMemory(va, size, PermissionsToMemProt(perms),
                               memHandle->driver_handle.dmabuf_fd, mappedHandle->offset)) {
        return HSA_STATUS_ERROR;
      }
      permissions = perms;
      return HSA_STATUS_SUCCESS;
    }

    // For imported handles, we don't have a region/drm_owner
    // we can import into first enabled gpu agent for getting an mmap_offset
    if (!memHandle->drm_owner && memHandle->imported) {
      const auto& gpus = core::Runtime::runtime_singleton_->gpu_agents();
      if (gpus.empty()) return HSA_STATUS_ERROR;
      core::Agent* defaultDrm = gpus[0];

      core::DriverMemoryHandle imported = {};
      hsa_status_t status = defaultDrm->driver().ImportMemoryHandle(
          *defaultDrm, &imported,
          memHandle->is_fabric_handle ? ShareType::FABRIC_HANDLE : ShareType::DMABUF_FD,
          &memHandle->driver_handle);
      if (status != HSA_STATUS_SUCCESS) return status;

      memHandle->driver_handle.handle = imported.handle;
      memHandle->driver_handle.size = imported.size;
      memHandle->driver_handle.mmap_offset = imported.mmap_offset;
      memHandle->drm_owner = defaultDrm;
    }

    core::Agent* agent = memHandle->drmAgent();
    int mmap_fd = -1;
    agent->driver().GetDeviceFd(agent->node_id(), &mmap_fd);

    if (!rocr::os::MapMemory(va, size, PermissionsToMemProt(perms), mmap_fd,
                             memHandle->driver_handle.mmap_offset)) {
      return HSA_STATUS_ERROR;
    }
  } else {
    hsa_status_t status = targetAgent->driver().Map(driver_handle, va, mappedHandle->offset, size,
                                                    perms, targetAgent->node_id());
    if (status != HSA_STATUS_SUCCESS) return status;
    /* The GPU can reach the backing store now, so a later rebuild must carry its contents over. */
    mappedHandle->mem_handle->ever_gpu_mapped = true;
  }
  permissions = perms;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::MappedHandleAllowedAgent::RemoveAccess() {
  if (targetAgent->device_type() == core::Agent::DeviceType::kAmdCpuDevice) {
    if (permissions != HSA_ACCESS_PERMISSION_NONE) {
      /* A relocated view is replaced, not re-protected, so revoking drops it entirely. */
      if (core::Runtime::runtime_singleton_->thunkLoader()->IsDXG()) {
        if (HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa) == nullptr) return HSA_STATUS_ERROR;
        if (HSAKMT_CALL(hsaKmtMemoryCpuUnmapFromVa(
                reinterpret_cast<HsaMemoryObjectHandle>(
                    mappedHandle->mem_handle->driver_handle.handle),
                va, 0, static_cast<HSAuint64>(size))) != HSAKMT_STATUS_SUCCESS)
          return HSA_STATUS_ERROR;
        permissions = HSA_ACCESS_PERMISSION_NONE;
        return HSA_STATUS_SUCCESS;
      }

      hsa_access_permission_t perms = HSA_ACCESS_PERMISSION_NONE;
      if (!rocr::os::ProtectMemory(va, size, PermissionsToMemProt(perms))) {
        return HSA_STATUS_ERROR;
      }
      permissions = perms;
    }
  } else {
    return targetAgent->driver().Unmap(driver_handle, va, mappedHandle->offset, mappedHandle->size,
                                       targetAgent->node_id());
  }
  return HSA_STATUS_SUCCESS;
}

Runtime::MappedHandle::MappedHandle(MemoryHandle* mem_handle, AddressHandle* address_handle,
                                    void* va, uint64_t offset, size_t size,
                                    hsa_access_permission_t perm)
    : mem_handle(mem_handle), address_handle(address_handle), offset(offset), size(size) {
  /* Create a CPU mapping with PROT_NONE */
  if (core::Runtime::runtime_singleton_->thunkLoader()->IsDXG()) return;

  if (!mem_handle->imported) {
    /*
     * Create default CPU mapping. This is needed for the kfd_peerdirect drivers
     * to look up the VA when sharing this BO to a third party driver. We only
     * need this in the process that owns this memory allocation.
     */
    auto cpu_agent = agentOwner()->GetNearestCpuAgent();
    auto agentPermsIt =
        allowed_agents
            .emplace(std::piecewise_construct, std::forward_as_tuple(cpu_agent),
                     std::forward_as_tuple(this, cpu_agent, va, size, HSA_ACCESS_PERMISSION_NONE))
            .first;

    auto ret = agentPermsIt->second.EnableAccess(HSA_ACCESS_PERMISSION_NONE);
    if (ret != HSA_STATUS_SUCCESS)
      throw AMD::hsa_exception(ret, "Failed to create default CPU mapping");
  }
}

Runtime::MemoryHandle::MemoryHandle(const MemoryRegion* region, uint64_t flags_unused,
                                    DriverMemoryHandle driver_handle,
                                    MemoryRegion::AllocateFlags alloc_flag)
    : region(region),
      ref_count(1),
      use_count(0),
      driver_handle(driver_handle),
      imported(false),
      is_fabric_handle(false),
      alloc_flag(alloc_flag),
      drm_owner(nullptr),
      host_accessible(!!(alloc_flag & MemoryRegion::AllocateHostAccess)) {
  assert(driver_handle.handle != 0);
}

Runtime::MemoryHandle::MemoryHandle(int dmabuf_fd)
    : region(nullptr),
      ref_count(1),
      use_count(0),
      driver_handle({.dmabuf_fd = dmabuf_fd}),
      imported(true),
      is_fabric_handle(false),
      alloc_flag(MemoryRegion::AllocateNoFlags),
      drm_owner(nullptr),
      host_accessible(false) {
  /* Caller holds memory_lock_. Ask each agent driver in turn and take the first
   * that recognizes the fd. AgentDriver(KFD) is not used because it throws when
   * no KFD driver is present. alloc_flag stays AllocateNoFlags: the dmabuf carries
   * no memory-type metadata. */
  if (driver_handle.dmabuf_fd < 0) return;

  core::Runtime* runtime = core::Runtime::runtime_singleton_;
  core::DmaBufInfo info = {};
  for (auto& driver : runtime->AgentDrivers()) {
    if (driver->QueryDmaBufInfo(driver_handle.dmabuf_fd, &info) == HSA_STATUS_SUCCESS) {
      region = runtime->ResolveImportedRegion(info);
      driver_handle.size = info.size;
      return;
    }
  }
}

Runtime::MemoryHandle::MemoryHandle(hsa_fabric_handle_t fabric_handle)
    : region(nullptr),
      ref_count(1),
      use_count(0),
      driver_handle({.dmabuf_fd = -1, .fabric_handle = fabric_handle}),
      imported(true),
      is_fabric_handle(true),
      alloc_flag(MemoryRegion::AllocateNoFlags),
      drm_owner(nullptr),
      host_accessible(false) {}

Runtime::MemoryHandle::~MemoryHandle() {
  if (driver_handle.handle != 0) {
    /* For host memory, CreateShareableHandle imports the BO into a GPU DRM context
    (drm_owner) to produce a driver_handle. The resulting driver_handle
    is owned by that GPU agent, not the CPU region, so destruction must be
    dispatched through drm_owner */
    drmAgent()->driver().DestroyMemoryHandle(&driver_handle);
  } else {
    /* FIXME: the Driver class should close the dmabuf_fd, but in case of imported handles,
     * we do not have a region so we do not have an agentOwner() to call the driver.*/
    os::DmaBufClose(&driver_handle.dmabuf_fd);
  }
}

// Note: VMemorySetAccessPerHandle should be called with &memory_lock_ held
hsa_status_t Runtime::VMemorySetAccessPerHandle(void* va, MappedHandle& mappedHandle,
                                                const hsa_amd_memory_access_desc_t* desc,
                                                const size_t desc_cnt) {
  MemoryHandle* memHandle = mappedHandle.mem_handle;

  /* WSL/DXG only; native KFD never takes this path. WDDM fixes CPU mappability when the backing
     store is created, so a device-local store has to be replaced before the first host grant can
     be placed on it. Decide that here, on the first host descriptor: placing the CPU view itself
     is the thunk's job (hsaKmtMemoryCpuMapToVa), but the replacement is ours and has to carry the
     contents and the agent grants across. */
  const AMD::MemoryRegion* rebuildRegion = nullptr;
  if (thunkLoader()->IsWslDxg() && !memHandle->host_accessible) {
    for (size_t i = 0; i < desc_cnt; i++) {
      Agent* targetAgent = Agent::Convert(desc[i].agent_handle);
      if (targetAgent == nullptr ||
          targetAgent->device_type() != Agent::DeviceType::kAmdCpuDevice ||
          desc[i].permissions == HSA_ACCESS_PERMISSION_NONE)
        continue;

      /* Imports are owned elsewhere and system memory is already host reachable, so neither
         needs a replacement; record the handle as host accessible and grant as usual. */
      auto region = static_cast<const AMD::MemoryRegion*>(memHandle->region);
      if (region == nullptr || memHandle->imported || !region->IsLocalMemory()) {
        memHandle->host_accessible = true;
        break;
      }

      /* An exported handle outlives us in its importers; swapping would strand them. */
      if (memHandle->exported) return HSA_STATUS_ERROR_INVALID_ALLOCATION;

      rebuildRegion = region;
      break;
    }
  }

  if (rebuildRegion != nullptr) {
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

    /* Build the replacement first, so everything up to the swap unwinds by returning. The
       allocation is VMemoryHandleCreate's, minus the MemoryHandle it would wrap it in -- we
       already have one and only its backing store is being replaced. */
    const MemoryRegion::AllocateFlags oldFlags = memHandle->alloc_flag;
    MemoryRegion::AllocateFlags newFlags = oldFlags | MemoryRegion::AllocateHostAccess;
    DriverMemoryHandle newHandle = {};
    bool newHandleOwned = false;
    MAKE_SCOPE_GUARD([&]() {
      if (newHandleOwned) owner->driver().DestroyMemoryHandle(&newHandle);
    });

    Agent* newDrmOwner = nullptr;
    hsa_status_t status =
        VMemoryCreateBackingStore(rebuildRegion, size, newFlags, &newHandle, &newDrmOwner);
    if (status != HSA_STATUS_SUCCESS) return status;
    newHandleOwned = true;
    /* Device-local by the check above, so there is no host-memory DRM import to re-own. */
    assert(newDrmOwner == nullptr);

    /* A store with no live grant may still hold data, so copy whenever a GPU ever reached it.
       The thunk owns the engine: it addresses both stores directly, so neither has to be
       exported, imported or mapped here just to be read. */
    if (memHandle->ever_gpu_mapped) {
      if (HSAKMT_CALL(hsaKmtMemoryCopyLinear) == nullptr)
        return HSA_STATUS_ERROR_INVALID_ALLOCATION;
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
    status = EnsureDmaBufFd(*owner, oldHandle, &created_old_fd);
    if (status != HSA_STATUS_SUCCESS) return status;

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
    /* Runs from a scope guard, so must not throw (the allowed-agent ctor can). One grant at a
       time, so that one that cannot be rebuilt does not cost the rest; the caller sees a failed
       set-access either way. */
    auto restoreGrants = [&]() {
      for (Mapping& mapping : mappings) {
        for (const Grant& grant : mapping.grants) {
          const hsa_amd_memory_access_desc_t grantDesc = {grant.perm, Agent::Convert(grant.agent)};
          try {
            if (VMemoryApplyAccessDescs(mapping.va, *mapping.mappedHandle, &grantDesc, 1) !=
                HSA_STATUS_SUCCESS)
              debug_warning(false && "Lost a memory access grant while unwinding host access.");
          } catch (...) {
            debug_warning(false && "Lost a memory access grant while unwinding host access.");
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

    /* Put the grants back against the new store. Nothing here is specific to the rebuild: they
       go back exactly as hsa_amd_vmem_set_access would place them, so apply them the same way.
       The fd each import needs is VMemoryApplyAccessDescs' to export and close. */
    for (Mapping& mapping : mappings) {
      if (mapping.grants.empty()) continue;

      std::vector<hsa_amd_memory_access_desc_t> grantDescs;
      grantDescs.reserve(mapping.grants.size());
      for (const Grant& grant : mapping.grants)
        grantDescs.push_back({grant.perm, Agent::Convert(grant.agent)});

      status = VMemoryApplyAccessDescs(mapping.va, *mapping.mappedHandle, grantDescs.data(),
                                       grantDescs.size());
      if (status != HSA_STATUS_SUCCESS) return status;
    }

    /* Contents have moved; only now is the old store safe to release. */
    committed = true;
    newHandleOwned = false;
    DriverMemoryHandle retired = oldHandle;
    owner->driver().DestroyMemoryHandle(&retired);
  }

  return VMemoryApplyAccessDescs(va, mappedHandle, desc, desc_cnt);
}

hsa_status_t Runtime::EnsureDmaBufFd(Agent& exportAgent, DriverMemoryHandle& handle,
                                     bool* created) {
  *created = false;
  if (handle.dmabuf_fd != -1) return HSA_STATUS_SUCCESS;

  int dmabuf_fd = -1;
  hsa_status_t status =
      exportAgent.driver().ExportMemoryHandle(exportAgent, handle, ShareType::DMABUF_FD, &dmabuf_fd);
  if (status != HSA_STATUS_SUCCESS) return status;

  handle.dmabuf_fd = dmabuf_fd;
  *created = true;
  return HSA_STATUS_SUCCESS;
}

// Note: VMemoryApplyAccessDescs should be called with &memory_lock_ held
hsa_status_t Runtime::VMemoryApplyAccessDescs(void* va, MappedHandle& mappedHandle,
                                              const hsa_amd_memory_access_desc_t* desc,
                                              const size_t desc_cnt) {
  MemoryHandle* memHandle = mappedHandle.mem_handle;

  /*
   * For locally-created shareable handles CreateShareableHandle leaves dmabuf_fd as -1 to avoid
   * holding an fd open for the lifetime of the handle. Export it lazily here so the target agents
   * can import the memory below, then close it again before returning.
   */
  bool created_dmabuf_fd = false;
  if (!memHandle->imported) {
    /* For host memory, agentOwner() is the CPU agent which cannot perform DRM exports.
     * Use drm_owner (the GPU agent used during CreateShareableHandle) instead. */
    hsa_status_t status =
        EnsureDmaBufFd(*memHandle->drmAgent(), memHandle->driver_handle, &created_dmabuf_fd);
    if (status != HSA_STATUS_SUCCESS) return status;
  }

  MAKE_SCOPE_GUARD([&]() {
    if (created_dmabuf_fd) {
      os::DmaBufClose(&memHandle->driver_handle.dmabuf_fd);
    }
  });

  for (int i = 0; i < desc_cnt; i++) {
    Agent* targetAgent = Agent::Convert(desc[i].agent_handle);

    const size_t& size = mappedHandle.size;
    const hsa_access_permission_t& perm = desc[i].permissions;

    auto agentPermsIt = mappedHandle.allowed_agents.find(targetAgent);
    if (agentPermsIt == mappedHandle.allowed_agents.end()) {
      /* Agent not previously allowed, we need a new entry */
      agentPermsIt = mappedHandle.allowed_agents
                         .emplace(std::piecewise_construct, std::forward_as_tuple(targetAgent),
                                  std::forward_as_tuple(&mappedHandle, targetAgent, va, size, perm))
                         .first;

      if (agentPermsIt->second.EnableAccess(perm) != HSA_STATUS_SUCCESS) {
        mappedHandle.allowed_agents.erase(agentPermsIt);
        return HSA_STATUS_ERROR;
      }
    } else {
      /* Previous permissions are same as current permission */
      if (agentPermsIt->second.permissions == perm) continue;

      /* Permissions are different - update access */
      if (agentPermsIt->second.RemoveAccess() != HSA_STATUS_SUCCESS) {
        throw AMD::hsa_exception(HSA_STATUS_ERROR, "Failed to remove access for memory handle.");
      }

      if (agentPermsIt->second.EnableAccess(perm) != HSA_STATUS_SUCCESS) {
        mappedHandle.allowed_agents.erase(agentPermsIt);
        return HSA_STATUS_ERROR;
      }
    }
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemorySetAccess(void* va, size_t size,
                                       const hsa_amd_memory_access_desc_t* desc,
                                       const size_t desc_cnt) {
  std::list<std::pair<void*, MappedHandle*>> mappedHandles;

  // Validate all agents
  for (int i = 0; i < desc_cnt; i++) {
    Agent* targetAgent = Agent::Convert(desc[i].agent_handle);

    if (targetAgent == NULL || !targetAgent->IsValid()) return HSA_STATUS_ERROR_INVALID_AGENT;
  }

  std::lock_guard<std::shared_mutex> lock(memory_lock_);

  auto addressHandle = VMemoryFindReservedAddressHandle(va);
  if (addressHandle == nullptr ||
      reinterpret_cast<uint8_t*>(va) + size >
          reinterpret_cast<uint8_t*>(addressHandle->os_addr) + addressHandle->size) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  // va + size may consist of multiple MappedHandle's. Build a list lf MappedHandles within this VA
  // range
  uint8_t* va_chunk = reinterpret_cast<uint8_t*>(va);
  while (va_chunk < reinterpret_cast<uint8_t*>(va) + size) {
    auto mappedHandleIt = mapped_handle_map_.find(va_chunk);
    // Cannot find a contiguous list of MappedHandles for the full VA range
    if (mappedHandleIt == mapped_handle_map_.end()) return HSA_STATUS_ERROR_INVALID_ALLOCATION;

    mappedHandles.push_back(std::make_pair(va_chunk, &mappedHandleIt->second));
    va_chunk += mappedHandleIt->second.size;
  }

  hsa_status_t status;
  for (auto mappedHandleIt : mappedHandles) {
    status =
        VMemorySetAccessPerHandle(mappedHandleIt.first, *mappedHandleIt.second, desc, desc_cnt);
    if (status != HSA_STATUS_SUCCESS) {
      return status;
    }
  }
  return HSA_STATUS_SUCCESS;
}

// Note: VMemoryMapAllowAccess should be called with &memory_lock_ held
hsa_status_t Runtime::VMemoryMapAllowAccess(const void* va, const hsa_access_permission_t perm,
                                            const hsa_agent_t* agents, size_t num_agents) {
  hsa_amd_memory_access_desc_t* desc = new (std::nothrow) hsa_amd_memory_access_desc_t[num_agents];
  if (desc == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  MAKE_SCOPE_GUARD([&]() { delete[] desc; });

  for (size_t i = 0; i < num_agents; i++) {
    Agent* targetAgent = Agent::Convert(agents[i]);
    if (targetAgent == nullptr || !targetAgent->IsValid()) return HSA_STATUS_ERROR_INVALID_AGENT;

    desc[i].permissions = perm;
    desc[i].agent_handle = agents[i];
  }

  std::list<std::pair<void*, MappedHandle*>> mappedHandles;

  auto mappedHandleIt = mapped_handle_map_.upper_bound(va);
  if (mappedHandleIt != mapped_handle_map_.begin()) {
    mappedHandleIt--;

    if ((reinterpret_cast<const uint8_t*>(mappedHandleIt->first) + mappedHandleIt->second.size) >
        va) {
      // We found a mapped handle. See if there are more contiguous mapped
      // handles and add them to the list

      uint8_t* va_chunk = (uint8_t*)mappedHandleIt->first;
      do {
        mappedHandles.push_back(std::make_pair(va_chunk, &mappedHandleIt->second));
        va_chunk += mappedHandleIt->second.size;

        mappedHandleIt++;
        if (mappedHandleIt == mapped_handle_map_.end()) break;
      } while (va_chunk == mappedHandleIt->first);
    }
  }

  if (mappedHandles.empty()) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  hsa_status_t status;
  for (auto mappedHandleIt : mappedHandles) {
    status =
        VMemorySetAccessPerHandle(mappedHandleIt.first, *mappedHandleIt.second, desc, num_agents);
    if (status != HSA_STATUS_SUCCESS) {
      return status;
    }
  }
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryGetAccess(const void* va, hsa_access_permission_t* perms,
                                       hsa_agent_t agent_handle) {
  *perms = HSA_ACCESS_PERMISSION_NONE;
  bool mappedHandleFound = false;

  std::lock_guard<std::shared_mutex> lock(memory_lock_);

  auto mappedHandleIt = mapped_handle_map_.upper_bound(va);
  if (mappedHandleIt != mapped_handle_map_.begin()) {
    mappedHandleIt--;
    if ((mappedHandleIt->first <= va) &&
        reinterpret_cast<const uint8_t*>(va) <=
            (reinterpret_cast<const uint8_t*>(mappedHandleIt->first) +
             mappedHandleIt->second.size)) {
      mappedHandleFound = true;
    }
  }
  if (!mappedHandleFound) return HSA_STATUS_ERROR_INVALID_ALLOCATION;

  Agent* agent = Agent::Convert(agent_handle);
  if (agent == NULL || !agent->IsValid()) return HSA_STATUS_ERROR_INVALID_AGENT;

  auto agentPermsIt = mappedHandleIt->second.allowed_agents.find(agent);
  if (agentPermsIt != mappedHandleIt->second.allowed_agents.end()) {
    *perms = agentPermsIt->second.permissions;
    return HSA_STATUS_SUCCESS;
  }

  /* Set access was not called on this memory handle */
  *perms = HSA_ACCESS_PERMISSION_NONE;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryExportShareableHandle(int* dmabuf_fd,
                                                   hsa_amd_vmem_alloc_handle_t handle,
                                                   uint64_t flags) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  *dmabuf_fd = -1;
  MemoryHandle* memoryHandle = FindMemoryHandle(MemoryHandle::Convert(handle));
  if (memoryHandle == nullptr) {
    debug_warning(false && "Can't find memory handle");
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  /* We cannot export a handle for an imported memory handle */
  if (memoryHandle->imported) return HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS;

  /* For host memory, agentOwner() is the CPU agent which cannot perform DRM exports.
   * Use drm_owner (the GPU agent used during CreateShareableHandle) instead. */
  auto agentOwner = memoryHandle->drmAgent();

  if (flags & HSA_AMD_DMABUF_MAPPING_TYPE_PCIE) {
    if (agentOwner->device_type() != core::Agent::DeviceType::kAmdGpuDevice) {
      return static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED);
    }
    auto* gpuAgentOwner = static_cast<AMD::GpuAgent*>(agentOwner);
    if (!gpuAgentOwner->is_xgmi_cpu_gpu() && !gpuAgentOwner->LargeBarEnabled()) {
      return static_cast<hsa_status_t>(HSA_STATUS_ERROR_NOT_SUPPORTED);
    }
  }

  hsa_status_t status = agentOwner->driver().ExportMemoryHandle(
      *agentOwner, memoryHandle->driver_handle, ShareType::DMABUF_FD, dmabuf_fd);
  /* The importer holds the backing store directly, so it can no longer be swapped. */
  if (status == HSA_STATUS_SUCCESS) memoryHandle->exported = true;
  return status;
}

/* Map a driver-reported placement onto a region ROCr can name. Returns nullptr
 * when no suitable region exists, leaving the handle's properties unresolved. */
const core::MemoryRegion* Runtime::ResolveImportedRegion(const core::DmaBufInfo& info) {
  if (info.is_device_memory) {
    core::Agent* owner = agent_by_gpuid(info.node_id);
    if (owner == nullptr) return nullptr;

    /* Device VMM allocations come from the coarse-grained local pool. */
    for (const auto& region : owner->regions()) {
      const auto* amd_region = static_cast<const AMD::MemoryRegion*>(region.get());
      if (amd_region->IsGeneralCoarseLocal()) return region.get();
    }
    return nullptr;
  }

  /* Host memory. The driver query reports no NUMA node, so the default
   * fine-grained system region is used. */
  if (system_regions_fine_.empty()) return nullptr;
  return system_regions_fine_[0].get();
}

hsa_status_t Runtime::VMemoryImportShareableHandle(int dmabuf_fd,
                                                   hsa_amd_vmem_alloc_handle_t* memoryOnlyHandle) {
  /* The per-GPU import of this dmabuf is deferred until hsa_amd_vmem_set_access is called, but the
   * caller is free to close their fd as soon as this function returns. Duplicate the fd so the
   * MemoryHandle owns a copy that stays valid until the deferred import. The MemoryHandle
   * destructor closes this owned fd. */
  int owned_fd = os::DmaBufDup(dmabuf_fd);
  if (owned_fd < 0) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  /* memory_lock_ is held across construction. The dmabuf constructor queries the
   * fd for its owning region, which requires that lock. */
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  auto memoryHandle = std::make_unique<MemoryHandle>(owned_fd);
  *memoryOnlyHandle = MemoryHandle::Convert(memoryHandle.get());
  memory_handles.emplace(*memoryOnlyHandle, std::move(memoryHandle));
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryExportFabricHandle(hsa_fabric_handle_t* fabric_handle,
                                                hsa_amd_vmem_alloc_handle_t handle,
                                                uint64_t flags) {
  (void)flags;
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  MemoryHandle* memoryHandle = FindMemoryHandle(MemoryHandle::Convert(handle));
  if (memoryHandle == nullptr) {
    debug_warning(false && "Can't find memory handle");
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  /* We cannot export a fabric handle for an imported memory handle */
  if (memoryHandle->imported) return HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS;

  auto agentOwner = memoryHandle->region->owner();

  if (agentOwner->device_type() != core::Agent::kAmdGpuDevice) {
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
  }

  hsa_status_t status = static_cast<AMD::GpuAgent*>(agentOwner)->CheckAcceleratorReadiness();
  if (status != HSA_STATUS_SUCCESS) {
    return status;
  }

  status = agentOwner->driver().ExportMemoryHandle(*agentOwner, memoryHandle->driver_handle,
                                                   ShareType::FABRIC_HANDLE, fabric_handle);
  /* The importer holds the backing store directly, so it can no longer be swapped. */
  if (status == HSA_STATUS_SUCCESS) memoryHandle->exported = true;
  return status;
}

hsa_status_t Runtime::VMemoryImportFabricHandle(hsa_fabric_handle_t fabric_handle,
                                                hsa_amd_vmem_alloc_handle_t* memoryOnlyHandle) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  auto memoryHandle = std::make_unique<MemoryHandle>(fabric_handle);
  *memoryOnlyHandle = MemoryHandle::Convert(memoryHandle.get());
  memory_handles.emplace(*memoryOnlyHandle, std::move(memoryHandle));
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryRetainAllocHandle(hsa_amd_vmem_alloc_handle_t* mapped_handle,
                                               void* va) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  // Look-up any mapped handle that contains this address.
  auto mappedHandleIt = mapped_handle_map_.upper_bound(va);
  if (mappedHandleIt == mapped_handle_map_.begin()) return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  mappedHandleIt--;
  if (reinterpret_cast<const uint8_t*>(va) >=
      reinterpret_cast<const uint8_t*>(mappedHandleIt->first) + mappedHandleIt->second.size) {
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  }

  MemoryHandle* memoryHandle = mappedHandleIt->second.mem_handle;
  memoryHandle->ref_count++;
  *mapped_handle = MemoryHandle::Convert(memoryHandle);
  return HSA_STATUS_SUCCESS;
}

hsa_status_t Runtime::VMemoryGetAllocPropertiesFromHandle(hsa_amd_vmem_alloc_handle_t allocHandle,
                                                          const core::MemoryRegion** mem_region,
                                                          hsa_amd_memory_type_t* type) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  MemoryHandle* memoryHandle = FindMemoryHandle(MemoryHandle::Convert(allocHandle));
  if (memoryHandle == nullptr) return HSA_STATUS_ERROR_INVALID_ALLOCATION;

  const MemoryRegion* region = memoryHandle->region;
  *mem_region = region;
  *type = (region != nullptr && (memoryHandle->alloc_flag & core::MemoryRegion::AllocatePinned))
              ? MEMORY_TYPE_PINNED
              : MEMORY_TYPE_NONE;
  return HSA_STATUS_SUCCESS;
}

/* fits() below compares the caller's byte count against member end offsets, which
 * only holds while every member starts where the previous one ended. */
static_assert(offsetof(hsa_amd_vmem_handle_info_t, alloc_size) ==
                  offsetof(hsa_amd_vmem_handle_info_t, size) +
                      sizeof(hsa_amd_vmem_handle_info_t::size),
              "padding before hsa_amd_vmem_handle_info_t::alloc_size");
static_assert(offsetof(hsa_amd_vmem_handle_info_t, agent) ==
                  offsetof(hsa_amd_vmem_handle_info_t, alloc_size) +
                      sizeof(hsa_amd_vmem_handle_info_t::alloc_size),
              "padding before hsa_amd_vmem_handle_info_t::agent");
static_assert(sizeof(hsa_amd_vmem_handle_info_t) ==
                  offsetof(hsa_amd_vmem_handle_info_t, agent) +
                      sizeof(hsa_amd_vmem_handle_info_t::agent),
              "trailing padding in hsa_amd_vmem_handle_info_t");

hsa_status_t Runtime::VMemoryGetHandleInfo(hsa_amd_vmem_alloc_handle_t allocHandle,
                                           hsa_amd_vmem_handle_info_t* info) {
  std::lock_guard<std::shared_mutex> lock(memory_lock_);
  MemoryHandle* memoryHandle = FindMemoryHandle(MemoryHandle::Convert(allocHandle));
  if (memoryHandle == nullptr) return HSA_STATUS_ERROR_INVALID_ALLOCATION;

  const MemoryRegion* region = memoryHandle->region;

  /* An unresolved import has no agent to report, and succeeding would hand back a
   * null one the caller cannot tell apart from a real agent. */
  if (memoryHandle->imported && region == nullptr)
    return HSA_STATUS_ERROR_INVALID_ALLOCATION;
  
  // Fill in the handle info structure with the allocation size and agent.
  const size_t caller_size = info->size;
  info->size = Min(caller_size, sizeof(hsa_amd_vmem_handle_info_t));
  info->alloc_size = memoryHandle->driver_handle.size;
  info->agent = (region != nullptr && region->owner() != nullptr)
      ? core::Agent::Convert(region->owner())
      : hsa_agent_t{0};
  return HSA_STATUS_SUCCESS;
}


hsa_status_t Runtime::EnableLogging(uint8_t* flags, void* file) {
  // Public API: hsa_amd_enable_logging(). This is the switch for every client
  // of ROCR, and it overrides HSA_LOG_* because it runs after the load.
  if (flags == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  // Check if any flag is set
  bool any_flag_set = false;
  for (size_t i = 0; i < 8; ++i) {
    if (flags[i] != 0) {
      any_flag_set = true;
      break;
    }
  }

  if (any_flag_set) {
    // Map the public flags to the MEM/INFO/ERROR categories
    uint64_t mask = 0;
    if (hsa_flag_isset64(flags, HSA_AMD_LOG_FLAG_AQL)) mask |= rocr::LOG_INFO_CAT;
    if (hsa_flag_isset64(flags, HSA_AMD_LOG_FLAG_SDMA)) mask |= rocr::LOG_INFO_CAT;
    if (hsa_flag_isset64(flags, HSA_AMD_LOG_FLAG_INFO)) mask |= rocr::LOG_INFO_CAT;
    if (hsa_flag_isset64(flags, HSA_AMD_LOG_FLAG_MEM)) mask |= rocr::LOG_MEM;
    if (hsa_flag_isset64(flags, HSA_AMD_LOG_FLAG_ERROR)) mask |= rocr::LOG_ERROR_CAT;

    // The caller selects WHAT to log through the flags, so the level must admit
    // every site in the selected categories. The least verbose level that does
    // that is LOG_VERBOSE: sites in these categories run from LOG_ERROR up to
    // LOG_VERBOSE (the entry/exit tracing macros and the signal pool traces),
    // and any lower value here would accept the category and still emit
    // nothing for them. Selectivity is the mask's job, not the level's.
    //
    // Stream, mask and level are set together under one lock (log_configure),
    // not as three separate stores: a concurrent EnableLogging() call racing
    // between them could otherwise leave logging on but writing to the wrong
    // stream, or any other combination neither caller asked for.
    rocr::log_configure(rocr::LOG_VERBOSE, mask, file ? reinterpret_cast<FILE*>(file) : stderr);
  } else {
    // Drop the caller's stream too, so a handle it closes after turning logging
    // off cannot be written through. Same log_configure() call as the "on"
    // branch, so this cannot interleave with a concurrent EnableLogging() call.
    rocr::log_configure(rocr::LOG_NONE, rocr::g_log_state.log_mask.load(std::memory_order_relaxed),
                        nullptr);
  }

  return HSA_STATUS_SUCCESS;
}

}  // namespace core
}  // namespace rocr
