/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_COMMON_COPY_TEST_CONTEXT_H_
#define ROCRTST_COMMON_COPY_TEST_CONTEXT_H_

// HsaTestContext: minimal HSA context manager for copy-operation tests,
// standing apart from BaseRocR since these tests exercise the async batch
// copy API directly.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <string>
#include <vector>

#include "common/common.h"

// A completion signal that releases itself on destruction.
class ScopedTestSignal {
 public:
  ScopedTestSignal() {
    if (hsa_signal_create(1, 0, nullptr, &signal_) != HSA_STATUS_SUCCESS) {
      signal_.handle = 0;
    }
  }

  ~ScopedTestSignal() {
    if (signal_.handle != 0) hsa_signal_destroy(signal_);
  }

  ScopedTestSignal(const ScopedTestSignal&) = delete;
  ScopedTestSignal& operator=(const ScopedTestSignal&) = delete;

  bool valid() const { return signal_.handle != 0; }
  hsa_signal_t get() const { return signal_; }

 private:
  hsa_signal_t signal_{0};
};

class HsaTestContext {
 public:
  hsa_agent_t gpu_agent;
  hsa_agent_t cpu_agent;
  hsa_amd_memory_pool_t gpu_pool;
  hsa_amd_memory_pool_t cpu_pool;
  std::vector<hsa_agent_t> all_gpu_agents;

  HsaTestContext() : gpu_agent{0}, cpu_agent{0}, gpu_pool{0}, cpu_pool{0} {
    hsa_status_t status = hsa_init();
    if (status != HSA_STATUS_SUCCESS && status != HSA_STATUS_INFO_BREAK) {
      std::cerr << "Warning: hsa_init failed" << std::endl;
      return;
    }
    initialized_ = true;

    // Agent discovery is the shared rocrtst callbacks, not a local copy of
    // them: a re-implementation here would drift from whatever the harness
    // considers a GPU the next time that definition changes.
    hsa_iterate_agents(rocrtst::IterateGPUAgents, &all_gpu_agents);

    if (!all_gpu_agents.empty()) gpu_agent = all_gpu_agents[0];

    hsa_iterate_agents(rocrtst::FindCPUDevice, &cpu_agent);

    if (gpu_agent.handle != 0) gpu_pool = FindCoarseGlobalPool(gpu_agent);
    if (cpu_agent.handle != 0) cpu_pool = FindCoarseGlobalPool(cpu_agent);
  }

  ~HsaTestContext() {
    // Balances the hsa_init() this context took; leaving it unbalanced breaks
    // CommonCleanUp()'s expectation of a matching hsa_shut_down().
    if (initialized_) hsa_shut_down();
  }

  // Each instance owns one hsa_init reference; copying would double-release it.
  HsaTestContext(const HsaTestContext&) = delete;
  HsaTestContext& operator=(const HsaTestContext&) = delete;

  bool HasGPUAgent() const { return gpu_agent.handle != 0 && gpu_pool.handle != 0; }

  /// Re-points gpu_agent at the first discovered GPU satisfying pred, since
  /// discovery order is not capability order.
  template <typename Pred>
  bool SelectGPUAgentIf(Pred pred) {
    for (hsa_agent_t candidate : all_gpu_agents) {
      if (!pred(candidate)) continue;
      gpu_agent = candidate;
      gpu_pool = FindCoarseGlobalPool(gpu_agent);
      return true;
    }
    return false;
  }

  static std::string AgentName(hsa_agent_t agent) {
    char name[64] = {0};
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS) {
      return "<unknown>";
    }
    return std::string(name);
  }

  bool HasCPUAgent() const { return cpu_agent.handle != 0 && cpu_pool.handle != 0; }

  // Allocates system memory a test can fill, copy, and verify without staging.
  // Returns nullptr on allocation failure.
  void* AllocateGPUBuffer(size_t size) {
    void* ptr = nullptr;
    if (hsa_amd_memory_pool_allocate(cpu_pool, size, 0, &ptr) != HSA_STATUS_SUCCESS) {
      return nullptr;
    }
    if (gpu_agent.handle != 0) hsa_amd_agents_allow_access(1, &gpu_agent, nullptr, ptr);
    return ptr;
  }

  // Allocates from the agent's device-local pool, unlike AllocateGPUBuffer;
  // not guaranteed CPU-addressable. Returns nullptr if none exists.
  void* AllocateDeviceLocalBuffer(size_t size) {
    if (gpu_pool.handle == 0) return nullptr;

    void* ptr = nullptr;
    if (hsa_amd_memory_pool_allocate(gpu_pool, size, 0, &ptr) != HSA_STATUS_SUCCESS) {
      return nullptr;
    }
    return ptr;
  }

  void Free(void* ptr) {
    if (ptr != nullptr) hsa_amd_memory_pool_free(ptr);
  }

 private:
  // First coarse-grained global pool owned by agent, or a zero handle.
  static hsa_amd_memory_pool_t FindCoarseGlobalPool(hsa_agent_t agent) {
    hsa_amd_memory_pool_t pool = {0};
    hsa_amd_agent_iterate_memory_pools(
        agent,
        [](hsa_amd_memory_pool_t candidate, void* data) -> hsa_status_t {
          hsa_amd_segment_t segment;
          hsa_amd_memory_pool_get_info(candidate, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
          if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

          uint32_t flags;
          hsa_amd_memory_pool_get_info(candidate, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
          if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) == 0) {
            return HSA_STATUS_SUCCESS;
          }

          *static_cast<hsa_amd_memory_pool_t*>(data) = candidate;
          return HSA_STATUS_INFO_BREAK;
        },
        &pool);
    return pool;
  }

  // True once hsa_init() succeeded and this context owes a hsa_shut_down().
  bool initialized_ = false;
};

// Parses the major.minor version out of a gfx target name, stopping at a
// '-' mode suffix or ':' feature qualifier rather than the string's end.
inline bool ParseGfxVersion(const char* name, int* major, int* minor) {
  if (name == nullptr || std::strncmp(name, "gfx", 3) != 0) return false;

  const char* digits = name + 3;

  // Length of the version token up to the first delimiter.
  size_t len = 0;
  while (digits[len] != '\0' && digits[len] != '-' && digits[len] != ':') ++len;
  if (len < 3) return false;

  *minor = digits[len - 2] - '0';
  if (*minor < 0 || *minor > 9) return false;

  *major = 0;
  for (size_t i = 0; i + 2 < len; ++i) {
    if (digits[i] < '0' || digits[i] > '9') return false;
    *major = *major * 10 + (digits[i] - '0');
  }
  return true;
}

// Whether the DMA engine on this agent can issue the swap packet itself,
// mirroring how the runtime routes the operation.
inline bool AgentHasNativeSwap(hsa_agent_t agent) {
  char name[64] = {0};
  if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS) {
    return false;
  }

  int major = 0;
  int minor = 0;
  if (!ParseGfxVersion(name, &major, &minor)) return false;

  return (major == 9 && minor >= 4) || (major == 12 && minor >= 5);
}

// Whether the compute-shader blit that serves a swap when the DMA engine
// cannot is built for this agent's ISA, per the runtime's own availability
// table rather than the build's target list.
inline bool SwapShaderBuiltForAgent(hsa_agent_t agent) {
  char name[64] = {0};
  if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS) {
    return false;
  }

  int major = 0;
  int minor = 0;
  if (!ParseGfxVersion(name, &major, &minor)) return false;

  return major >= 9 && major <= 12;
}

// True when either engine that can serve a swap exists for this agent,
// derived from capability rather than from a prior submission's outcome.
inline bool SwapCopyIndependentlySupported(hsa_agent_t agent) {
  return AgentHasNativeSwap(agent) || SwapShaderBuiltForAgent(agent);
}

// True unless accessing_agent is reported as never able to reach pool.
inline bool PoolAccessibleTo(hsa_agent_t accessing_agent, hsa_amd_memory_pool_t pool) {
  hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
  if (hsa_amd_agent_memory_pool_get_info(accessing_agent, pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS,
                                         &access) != HSA_STATUS_SUCCESS) {
    return false;
  }
  return access != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
}

// True when accessing_agent reaches a different agent's pool over XGMI hops;
// access is checked first since zero hops alone doesn't rule out same-agent.
inline bool PoolReachableOverXgmi(hsa_agent_t accessing_agent, hsa_amd_memory_pool_t pool) {
  if (!PoolAccessibleTo(accessing_agent, pool)) return false;

  uint32_t num_hops = 0;
  if (hsa_amd_agent_memory_pool_get_info(accessing_agent, pool,
                                         HSA_AMD_AGENT_MEMORY_POOL_INFO_NUM_LINK_HOPS,
                                         &num_hops) != HSA_STATUS_SUCCESS) {
    return false;
  }
  if (num_hops == 0) return true;

  std::vector<hsa_amd_memory_pool_link_info_t> hops(num_hops);
  if (hsa_amd_agent_memory_pool_get_info(accessing_agent, pool,
                                         HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO,
                                         hops.data()) != HSA_STATUS_SUCCESS) {
    return false;
  }
  for (const hsa_amd_memory_pool_link_info_t& hop : hops) {
    if (hop.link_type != HSA_AMD_LINK_INFO_TYPE_XGMI) return false;
  }
  return true;
}

// Whether the compute-shader blit that serves a broadcast is built for this
// agent's ISA, per the runtime's own availability table.
inline bool BroadcastShaderBuiltForAgent(hsa_agent_t agent) {
  char name[64] = {0};
  if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS) {
    return false;
  }

  int major = 0;
  int minor = 0;
  if (!ParseGfxVersion(name, &major, &minor)) return false;

  return major >= 9 && major <= 12;
}

// True when the broadcast shader exists for this agent, independent of the
// MAX_BROADCAST_DESTINATIONS query so a removed shader fails red, not SKIP.
inline bool BroadcastCopyIndependentlySupported(hsa_agent_t agent) {
  return BroadcastShaderBuiltForAgent(agent);
}

// Bound every device wait, so a path that never completes fails the test at
// a named call site instead of wedging a shared device for the run. Shared
// by every copy-operation test fixture rather than reimplemented per file.
inline uint64_t WaitTimeoutSeconds() {
  constexpr uint64_t kDefaultSeconds = 60;
  const char* env = std::getenv("ROCRTST_WAIT_TIMEOUT_SEC");
  if (env == nullptr) return kDefaultSeconds;
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env, &end, 10);
  // Ignore anything that is not a clean, non-zero number: a malformed
  // override must not silently disable the bound.
  if (errno != 0 || end == env || *end != '\0' || parsed == 0) return kDefaultSeconds;
  return static_cast<uint64_t>(parsed);
}

inline uint64_t WaitTimeoutTicks() {
  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) !=
          HSA_STATUS_SUCCESS ||
      ticks_per_second == 0)
    return UINT64_MAX;
  return ticks_per_second * WaitTimeoutSeconds();
}

// A wait that honours an absolute deadline rather than a single untimed call.
//
// hsa.h documents that hsa_signal_wait_* may return before the timeout with
// the condition still unmet, so a single call cannot tell an early return
// apart from a real deadline miss and would fail a copy that was still
// inside its budget. Retry until the condition holds or the system clock has
// actually passed the deadline, and only then report what is left
// outstanding.
//
// If the system timestamp is unavailable there is no way to bound the
// retry, so a single wait is all that can safely be issued - the caller then
// sees the same behaviour as an untimed wait, which is the conservative
// direction.
inline hsa_signal_value_t WaitForCompletion(hsa_signal_t signal, uint64_t timeout_ticks) {
  uint64_t start = 0;
  const bool have_clock =
      hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &start) == HSA_STATUS_SUCCESS;

  while (true) {
    const hsa_signal_value_t value = hsa_signal_wait_scacquire(
        signal, HSA_SIGNAL_CONDITION_EQ, 0, timeout_ticks, HSA_WAIT_STATE_BLOCKED);
    if (value == 0) return 0;
    if (!have_clock || timeout_ticks == UINT64_MAX) return value;

    uint64_t now = 0;
    if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &now) != HSA_STATUS_SUCCESS) return value;
    if (now - start >= timeout_ticks) return value;
  }
}

#endif  // ROCRTST_COMMON_COPY_TEST_CONTEXT_H_
