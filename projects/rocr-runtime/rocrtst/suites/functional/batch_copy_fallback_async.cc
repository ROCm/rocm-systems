/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Async-contract tests for the SDMA-disabled fallback of
 * hsa_amd_memory_async_batch_copy() (ROCM-34644).
 *
 * When SDMA is disabled the batch copy is serviced by a shader blit. Before the
 * fix, that fallback blocked the calling thread on the dependency signals
 * (sig->WaitRelaxed(..., HSA_WAIT_STATE_BLOCKED)) and then copied synchronously,
 * so hsa_amd_memory_async_batch_copy did not return until every dependency was
 * satisfied - breaking the asynchronous contract of the API. The fix submits the
 * copies to the blit behind the dependency signals and returns immediately. For
 * a multi-entry op the shared completion signal is pre-incremented by (n - 1) so
 * the n per-entry decrements net to the op's single completion.
 *
 * HSA_ENABLE_SDMA is read once per cold hsa_init - Runtime::Load() (ref_count_
 * 0 -> 1) calls Flag::Refresh(). So the test cannot flip it after the runtime is
 * already up in this process. Instead of gating on an externally-set env (which
 * only ran under a special CI job and otherwise SKIPped), each test forks a
 * child, sets HSA_ENABLE_SDMA=0 in the child's environment, and runs the HSA
 * work there. The child's first hsa_init is therefore guaranteed cold, so the
 * flag takes effect; the parent never calls hsa_init (so there is no
 * fork-after-init runtime-state hazard), and the altered-SDMA runtime is
 * isolated to the throwaway child. This mirrors gpu_coredump.cc, which forks for
 * the same "flag only read at init" reason. The env is set through the
 * RestoreEnvironmentVariable RAII guard so the parent's environment is restored
 * for later tests in the same binary.
 *
 * PRECONDITION: no HSA runtime may be live in the PARENT at fork time. The parent
 * never calls hsa_init here, and rocrtst's main() does not hsa_init before
 * RUN_ALL_TESTS(), so this holds as long as every other test balances its
 * hsa_init/hsa_shut_down. If an earlier test in the same binary leaked an
 * hsa_init, the child would inherit a warm runtime, its hsa_init would be a 1->N
 * (not cold) transition, Flag::Refresh() would not re-run, and HSA_ENABLE_SDMA=0
 * would be silently ignored (the fork would also duplicate live KFD state). This
 * is the same latent assumption gpu_coredump.cc relies on.
 *
 * The child reports its result through its exit code (see ChildResult); the
 * parent decodes it into a gtest pass/fail, and treats "no GPU / no pool" as a
 * visible skip rather than a failure so GPU-less nodes stay green.
 *
 * No main() is defined here - these register with the rocrtst64 binary's gtest
 * main, as in the other files in this directory.
 */

#include <sys/wait.h>
#include <unistd.h>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "common/common.h"
#include "common/os.h"
#include "suites/test_common/test_common.h"
#include "gtest/gtest.h"

namespace {

// Child exit codes. 0 == every checked GPU satisfied the contract. The parent
// maps each non-zero code to a descriptive gtest failure; kChildNoGpu /
// kChildNoPool become a visible skip. Keep these in [0, 125] (valid exit codes).
// The two skip codes use distinctive values (77/78) so a stray exit(small-int)
// from the runtime cannot be misread as a skip.
enum ChildResult : int {
  kChildOk = 0,
  kChildInitFail = 2,
  kChildAllocFail = 5,
  kChildFillFail = 6,
  kChildSubmitFail = 10,
  kChildNotAsync = 11,       // submit blocked on the dependency (not async)
  kChildDepNotObserved = 12,  // could not observe the held window (slow/blocked)
  kChildRanWhileHeld = 13,   // an entry ran before the held dependency cleared
  kChildTimeout = 14,        // copy never completed
  kChildSignalNotZero = 15,  // shared completion signal not exactly 0 after op
  kChildBytesMismatch = 16,  // copy completed but moved the wrong bytes
  // Skip (not failure) outcomes - distinctive values so a stray runtime
  // exit(3)/exit(4) cannot be mistaken for a skip.
  kChildNoGpu = 77,          // no GPU agent
  kChildNoPool = 78,         // no allocatable coarse-grained global pool
};

const char* DecodeChildResult(int code) {
  switch (code) {
    case kChildOk: return "ok";
    case kChildInitFail: return "hsa_init / agent enumeration failed in child";
    case kChildNoGpu: return "no GPU agent";
    case kChildNoPool: return "no coarse-grained global pool";
    case kChildAllocFail: return "pool allocation failed";
    case kChildFillFail: return "source/destination fill failed";
    case kChildSubmitFail: return "hsa_amd_memory_async_batch_copy returned an error";
    case kChildNotAsync:
      return "submit blocked on the dependency instead of returning asynchronously";
    case kChildDepNotObserved:
      return "submit did not return before the dependency was satisfied - "
             "could not confirm the held-dependency contract";
    case kChildRanWhileHeld:
      return "an entry ran before the held dependency was satisfied "
             "(a later entry was submitted without the dependency)";
    case kChildTimeout: return "the copy did not complete within the timeout";
    case kChildSignalNotZero:
      return "the shared completion signal is not 0 after the op completed - "
             "the op decremented it more or less than once";
    case kChildBytesMismatch: return "the copy completed but did not move the bytes";
    default: return "unknown child failure";
  }
}

std::string AgentName(hsa_agent_t agent) {
  char name[64] = {0};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  return std::string(name);
}

hsa_status_t CollectGpu(hsa_agent_t agent, void* data) {
  auto* gpus = static_cast<std::vector<hsa_agent_t>*>(data);
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (type == HSA_DEVICE_TYPE_GPU) gpus->push_back(agent);
  return HSA_STATUS_SUCCESS;
}

// Child-side diagnostics go to stderr with a CHILD: prefix (as in gpu_coredump),
// so the failing GPU/value is visible in the log even though the result is
// carried to the parent as a coarse exit code.
void ChildNote(const std::string& text) {
  fprintf(stderr, "CHILD: %s\n", text.c_str());
}

hsa_amd_memory_pool_t FindAllocatableCoarseGlobalPool(hsa_agent_t agent) {
  hsa_amd_memory_pool_t pool = {0};
  hsa_amd_agent_iterate_memory_pools(
      agent,
      [](hsa_amd_memory_pool_t p, void* data) {
        hsa_amd_segment_t segment;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
                HSA_STATUS_SUCCESS ||
            segment != HSA_AMD_SEGMENT_GLOBAL)
          return HSA_STATUS_SUCCESS;
        uint32_t flags = 0;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
                HSA_STATUS_SUCCESS ||
            (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) == 0)
          return HSA_STATUS_SUCCESS;
        bool alloc_allowed = false;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                         &alloc_allowed) != HSA_STATUS_SUCCESS ||
            !alloc_allowed)
          return HSA_STATUS_SUCCESS;
        *static_cast<hsa_amd_memory_pool_t*>(data) = p;
        return HSA_STATUS_INFO_BREAK;
      },
      &pool);
  return pool;
}

struct PoolAlloc {
  void* ptr = nullptr;
  PoolAlloc() = default;
  PoolAlloc(const PoolAlloc&) = delete;
  PoolAlloc& operator=(const PoolAlloc&) = delete;
  ~PoolAlloc() {
    if (ptr != nullptr) hsa_amd_memory_pool_free(ptr);
  }
  hsa_status_t Allocate(hsa_amd_memory_pool_t pool, size_t bytes) {
    return hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr);
  }
};

struct ScopedSignal {
  hsa_signal_t signal = {0};
  ScopedSignal() = default;
  ScopedSignal(const ScopedSignal&) = delete;
  ScopedSignal& operator=(const ScopedSignal&) = delete;
  ~ScopedSignal() {
    if (signal.handle != 0) hsa_signal_destroy(signal);
  }
  hsa_status_t Create(hsa_signal_value_t initial) {
    return hsa_signal_create(initial, 0, nullptr, &signal);
  }
};

hsa_status_t FindCpu(hsa_agent_t agent, void* data) {
  hsa_device_type_t type;
  hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (type != HSA_DEVICE_TYPE_CPU) return HSA_STATUS_SUCCESS;
  *static_cast<hsa_agent_t*>(data) = agent;
  return HSA_STATUS_INFO_BREAK;
}

// A fine-grained, runtime-allocatable global pool on the CPU agent: memory the host can read
// directly while a GPU copy into it is still gated, without queueing a readback on the blit
// queue that the held dependency parks. Zero handle if there is none.
hsa_amd_memory_pool_t FindHostFineGrainedPool(hsa_agent_t cpu) {
  hsa_amd_memory_pool_t pool = {0};
  hsa_amd_agent_iterate_memory_pools(
      cpu,
      [](hsa_amd_memory_pool_t p, void* data) {
        hsa_amd_segment_t segment;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
                HSA_STATUS_SUCCESS ||
            segment != HSA_AMD_SEGMENT_GLOBAL)
          return HSA_STATUS_SUCCESS;
        uint32_t flags = 0;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
                HSA_STATUS_SUCCESS ||
            (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) == 0)
          return HSA_STATUS_SUCCESS;
        bool alloc_allowed = false;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                         &alloc_allowed) != HSA_STATUS_SUCCESS ||
            !alloc_allowed)
          return HSA_STATUS_SUCCESS;
        *static_cast<hsa_amd_memory_pool_t*>(data) = p;
        return HSA_STATUS_INFO_BREAK;
      },
      &pool);
  return pool;
}

uint64_t SixtySecondTimeout() {
  uint64_t tps = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &tps);
  return (tps != 0) ? tps * 60 : UINT64_MAX;
}

hsa_amd_memory_copy_op_t MakeLinearOp(hsa_agent_t agent, const void* src, void* dst, size_t size,
                                      hsa_signal_t completion) {
  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = 0;
  op.completion_signal = completion;
  op.src = const_cast<void*>(src);
  op.src_agent = agent;
  op.dst = dst;
  op.dst_agent = agent;
  op.size = size;
  return op;
}

// One dependency-free batch copy to warm the lazily-created blits (the
// BlitDevToDev copy engine and the BlitHostToDev SDMA-availability probe), so
// the timing window in ReturnsBeforeHeldDependency measures only the submit, not
// one-time queue/shader setup. Returns false on failure.
bool WarmBlits(hsa_agent_t gpu, hsa_amd_memory_pool_t pool) {
  PoolAlloc s, d;
  if (s.Allocate(pool, 64) != HSA_STATUS_SUCCESS) return false;
  if (d.Allocate(pool, 64) != HSA_STATUS_SUCCESS) return false;
  ScopedSignal c;
  if (c.Create(1) != HSA_STATUS_SUCCESS) return false;
  hsa_amd_memory_copy_op_t op = MakeLinearOp(gpu, s.ptr, d.ptr, 64, c.signal);
  if (hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr) != HSA_STATUS_SUCCESS) return false;
  return hsa_signal_wait_scacquire(c.signal, HSA_SIGNAL_CONDITION_EQ, 0, SixtySecondTimeout(),
                                   HSA_WAIT_STATE_BLOCKED) == 0;
}

// Enumerate GPUs in the (freshly cold-initialized) child. Returns kChildOk and
// fills gpus, or an error code.
int CollectGpusInChild(std::vector<hsa_agent_t>* gpus) {
  if (hsa_iterate_agents(CollectGpu, gpus) != HSA_STATUS_SUCCESS) return kChildInitFail;
  if (gpus->empty()) return kChildNoGpu;
  return kChildOk;
}

// hsa_amd_memory_async_batch_copy() must return before a copy gated on an
// unsatisfied dependency runs. A background thread satisfies the dependency
// after kDelayMs; the submit call must return in well under that time. Pre-fix,
// the fallback blocked the caller on the dependency, so the submit would not
// return until ~kDelayMs. (The thread always releases the dependency, so a
// pre-fix build would fail the timing/held checks rather than hang.)
int ChildReturnsBeforeHeldDependency() {
  constexpr size_t kBytes = 4096;
  // Hold the dependency long enough that even a loaded box or FFM observes the
  // submit returning while it is still held; the satisfier fires only at the
  // delay, so a passing run pays this once.
  constexpr int kDelayMs = 1000;
  constexpr int kAsyncBudgetMs = 200;  // a true async return is sub-millisecond

  if (hsa_init() != HSA_STATUS_SUCCESS) return kChildInitFail;
  std::vector<hsa_agent_t> gpus;
  int rc = CollectGpusInChild(&gpus);
  if (rc != kChildOk) return rc;

  for (hsa_agent_t gpu : gpus) {
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    if (pool.handle == 0) return kChildNoPool;
    if (!WarmBlits(gpu, pool)) return kChildAllocFail;

    PoolAlloc src, dst;
    if (src.Allocate(pool, kBytes) != HSA_STATUS_SUCCESS) return kChildAllocFail;
    if (dst.Allocate(pool, kBytes) != HSA_STATUS_SUCCESS) return kChildAllocFail;

    std::vector<uint8_t> pattern(kBytes), zero(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) pattern[i] = static_cast<uint8_t>(i & 0xFF);
    if (hsa_memory_copy(src.ptr, pattern.data(), kBytes) != HSA_STATUS_SUCCESS) return kChildFillFail;
    if (hsa_memory_copy(dst.ptr, zero.data(), kBytes) != HSA_STATUS_SUCCESS) return kChildFillFail;

    ScopedSignal dep, completion;
    if (dep.Create(1) != HSA_STATUS_SUCCESS) return kChildAllocFail;  // held: copy must wait
    if (completion.Create(1) != HSA_STATUS_SUCCESS) return kChildAllocFail;

    hsa_amd_memory_copy_op_t op = MakeLinearOp(gpu, src.ptr, dst.ptr, kBytes, completion.signal);

    std::atomic<bool> released{false};
    std::thread satisfier([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(kDelayMs));
      released.store(true, std::memory_order_release);
      hsa_signal_store_screlease(dep.signal, 0);
    });

    const auto t0 = std::chrono::steady_clock::now();
    const hsa_status_t submit = hsa_amd_memory_async_batch_copy(&op, 1, 1, &dep.signal);
    const auto t1 = std::chrono::steady_clock::now();
    const auto submit_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    // Settle before sampling: a regression that returned quickly but dropped the
    // dependency would run the copy immediately, yet the blit takes a few us to
    // land - a sample taken the instant submit returns could miss it on the real
    // barrier path (DTIF already fails at submit time). The dependency is held for
    // kDelayMs (>> this settle), so a correctly gated copy still cannot run here.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // Load completion FIRST, then read released: if released is still false after
    // the load, the dependency was held during the load, so this reading of
    // completion is exact. While the dependency is held the completion signal must
    // not have moved; a dropped-dependency regression would complete the copy and
    // fail this - the opposite failure to the blocking one.
    const hsa_signal_value_t completion_while_held = hsa_signal_load_scacquire(completion.signal);
    const bool dep_still_held = !released.load(std::memory_order_acquire);

    satisfier.join();

    if (submit != HSA_STATUS_SUCCESS) {
      ChildNote(AgentName(gpu) + ": batch copy submit failed");
      return kChildSubmitFail;
    }
    if (submit_ms >= kAsyncBudgetMs) {
      ChildNote(AgentName(gpu) + ": submit took " + std::to_string(submit_ms) +
                " ms - it blocked on the dependency");
      return kChildNotAsync;
    }
    if (!dep_still_held) {
      ChildNote(AgentName(gpu) + ": dependency was already satisfied when the submit returned");
      return kChildDepNotObserved;
    }
    if (completion_while_held != 1) {
      ChildNote(AgentName(gpu) + ": completion moved while the dependency was held");
      return kChildRanWhileHeld;
    }

    if (hsa_signal_wait_scacquire(completion.signal, HSA_SIGNAL_CONDITION_EQ, 0,
                                  SixtySecondTimeout(), HSA_WAIT_STATE_BLOCKED) != 0) {
      ChildNote(AgentName(gpu) + ": copy did not complete within the timeout");
      return kChildTimeout;
    }

    std::vector<uint8_t> readback(kBytes, 0);
    if (hsa_memory_copy(readback.data(), dst.ptr, kBytes) != HSA_STATUS_SUCCESS) return kChildFillFail;
    if (std::memcmp(readback.data(), pattern.data(), kBytes) != 0) {
      ChildNote(AgentName(gpu) + ": async copy completed but did not move the bytes");
      return kChildBytesMismatch;
    }
    ChildNote(AgentName(gpu) + ": batch copy returned in " + std::to_string(submit_ms) +
              " ms with the dependency still held, then completed the copy");
  }
  return kChildOk;
}

// A multi-entry fallback copy must decrement its single shared completion signal
// exactly once overall. Too few decrements would hang (the signal never reaches
// 0); too many would drive it below 0 (e.g. each entry decrementing it directly
// with no accounting for the rest).
int ChildMultiEntryDecrementsOnce() {
  constexpr size_t kBytes = 4096;
  constexpr uint16_t kEntries = 3;

  if (hsa_init() != HSA_STATUS_SUCCESS) return kChildInitFail;
  std::vector<hsa_agent_t> gpus;
  int rc = CollectGpusInChild(&gpus);
  if (rc != kChildOk) return rc;

  for (hsa_agent_t gpu : gpus) {
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    if (pool.handle == 0) return kChildNoPool;

    std::vector<PoolAlloc> srcs(kEntries), dsts(kEntries);
    std::vector<void*> src_ptrs(kEntries), dst_ptrs(kEntries);
    std::vector<hsa_agent_t> dst_agents(kEntries, gpu);
    std::vector<size_t> sizes(kEntries, kBytes);
    std::vector<std::vector<uint8_t>> pats(kEntries);
    std::vector<uint8_t> zero(kBytes, 0);

    for (uint16_t e = 0; e < kEntries; ++e) {
      if (srcs[e].Allocate(pool, kBytes) != HSA_STATUS_SUCCESS) return kChildAllocFail;
      if (dsts[e].Allocate(pool, kBytes) != HSA_STATUS_SUCCESS) return kChildAllocFail;
      src_ptrs[e] = srcs[e].ptr;
      dst_ptrs[e] = dsts[e].ptr;
      pats[e].resize(kBytes);
      for (size_t i = 0; i < kBytes; ++i)
        pats[e][i] = static_cast<uint8_t>((i + e * 37 + 1) & 0xFF);
      if (hsa_memory_copy(srcs[e].ptr, pats[e].data(), kBytes) != HSA_STATUS_SUCCESS)
        return kChildFillFail;
      if (hsa_memory_copy(dsts[e].ptr, zero.data(), kBytes) != HSA_STATUS_SUCCESS)
        return kChildFillFail;
    }

    ScopedSignal completion;
    if (completion.Create(1) != HSA_STATUS_SUCCESS) return kChildAllocFail;

    hsa_amd_memory_copy_op_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    op.num_entries = kEntries;
    op.completion_signal = completion.signal;
    op.src_agent = gpu;
    op.src_list = src_ptrs.data();
    op.dst_list = dst_ptrs.data();
    op.dst_agent_list = dst_agents.data();
    op.size_list = sizes.data();

    if (hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr) != HSA_STATUS_SUCCESS) {
      ChildNote(AgentName(gpu) + ": multi-entry batch copy submit failed");
      return kChildSubmitFail;
    }

    if (hsa_signal_wait_scacquire(completion.signal, HSA_SIGNAL_CONDITION_EQ, 0,
                                  SixtySecondTimeout(), HSA_WAIT_STATE_BLOCKED) != 0) {
      ChildNote(AgentName(gpu) + ": multi-entry copy did not complete - too few decrements?");
      return kChildTimeout;
    }

    // Let any stray extra decrement land, then confirm the signal is exactly 0.
    // An extra decrement would have driven it negative.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (hsa_signal_load_scacquire(completion.signal) != 0) {
      ChildNote(AgentName(gpu) + ": shared completion signal not 0 after the op");
      return kChildSignalNotZero;
    }

    for (uint16_t e = 0; e < kEntries; ++e) {
      std::vector<uint8_t> readback(kBytes, 0);
      if (hsa_memory_copy(readback.data(), dsts[e].ptr, kBytes) != HSA_STATUS_SUCCESS)
        return kChildFillFail;
      if (std::memcmp(readback.data(), pats[e].data(), kBytes) != 0) {
        ChildNote(AgentName(gpu) + ": entry " + std::to_string(e) + " did not receive its bytes");
        return kChildBytesMismatch;
      }
    }
    ChildNote(AgentName(gpu) + ": 3-entry fallback copy completed, signal decremented exactly once");
  }
  return kChildOk;
}

// A multi-entry fallback copy must honour a held dependency on EVERY entry, not
// just the first. While the dependency is held no entry may run: every
// destination must still be untouched and the completion signal must still hold
// the caller's value (the op decrements it once, after its last entry). Under
// DTIF / FFM fast copy a later entry submitted with an empty dep list becomes an
// immediate host memcpy with no barrier - its destination would already be
// written. The destinations are host-visible system memory, so they are read
// directly while the dependency is held, without queueing a readback behind the
// parked barrier; the dependency is released with a signal store only, so the
// held window never deadlocks the blit queue.
int ChildMultiEntryHonorsHeldDependency() {
  constexpr size_t kBytes = 4096;
  constexpr uint16_t kEntries = 3;
  // Generous hold window so the submit is observed still-held well within it,
  // matching ReturnsBeforeHeldDependency; kChildDepNotObserved is a hard failure,
  // so keep ample margin for a loaded box or FFM. Paid once per passing run.
  constexpr int kDelayMs = 1000;

  if (hsa_init() != HSA_STATUS_SUCCESS) return kChildInitFail;
  std::vector<hsa_agent_t> gpus;
  int rc = CollectGpusInChild(&gpus);
  if (rc != kChildOk) return rc;

  hsa_agent_t cpu = {0};
  hsa_iterate_agents(FindCpu, &cpu);
  if (cpu.handle == 0) return kChildInitFail;
  const hsa_amd_memory_pool_t host_pool = FindHostFineGrainedPool(cpu);
  if (host_pool.handle == 0) return kChildNoPool;

  for (hsa_agent_t gpu : gpus) {
    hsa_amd_memory_pool_t pool = FindAllocatableCoarseGlobalPool(gpu);
    if (pool.handle == 0) return kChildNoPool;
    if (!WarmBlits(gpu, pool)) return kChildAllocFail;

    std::vector<PoolAlloc> srcs(kEntries), dsts(kEntries);
    std::vector<void*> src_ptrs(kEntries), dst_ptrs(kEntries);
    std::vector<hsa_agent_t> dst_agents(kEntries, gpu);
    std::vector<size_t> sizes(kEntries, kBytes);
    std::vector<std::vector<uint8_t>> pats(kEntries);
    std::vector<uint8_t> zero(kBytes, 0);
    for (uint16_t e = 0; e < kEntries; ++e) {
      if (srcs[e].Allocate(pool, kBytes) != HSA_STATUS_SUCCESS) return kChildAllocFail;
      // Host-visible destination, readable while the copy is still gated.
      if (dsts[e].Allocate(host_pool, kBytes) != HSA_STATUS_SUCCESS) return kChildAllocFail;
      if (hsa_amd_agents_allow_access(1, &gpu, nullptr, dsts[e].ptr) != HSA_STATUS_SUCCESS)
        return kChildAllocFail;
      src_ptrs[e] = srcs[e].ptr;
      dst_ptrs[e] = dsts[e].ptr;
      pats[e].resize(kBytes);
      for (size_t i = 0; i < kBytes; ++i)
        pats[e][i] = static_cast<uint8_t>((i + e * 37 + 1) & 0xFF);
      // src carries its pattern up front; dst starts zeroed.
      if (hsa_memory_copy(srcs[e].ptr, pats[e].data(), kBytes) != HSA_STATUS_SUCCESS)
        return kChildFillFail;
      std::memset(dsts[e].ptr, 0, kBytes);
    }

    ScopedSignal dep, completion;
    if (dep.Create(1) != HSA_STATUS_SUCCESS) return kChildAllocFail;  // held
    if (completion.Create(1) != HSA_STATUS_SUCCESS) return kChildAllocFail;

    // Release the dependency from another thread after a delay - a signal store
    // only, no queue work, so the held window cannot deadlock the blit queue.
    std::atomic<bool> released{false};
    std::thread satisfier([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(kDelayMs));
      released.store(true, std::memory_order_release);
      hsa_signal_store_screlease(dep.signal, 0);
    });

    hsa_amd_memory_copy_op_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    op.num_entries = kEntries;
    op.completion_signal = completion.signal;
    op.src_agent = gpu;
    op.src_list = src_ptrs.data();
    op.dst_list = dst_ptrs.data();
    op.dst_agent_list = dst_agents.data();
    op.size_list = sizes.data();

    hsa_signal_t dep_sig = dep.signal;
    const hsa_status_t submit = hsa_amd_memory_async_batch_copy(&op, 1, 1, &dep_sig);
    // Settle before sampling so a wrongly-ungated entry has time to land (the blit
    // takes a few us); the dependency is held for kDelayMs (>> this settle), so a
    // correctly gated entry still cannot run here.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // While the dependency is still held, no entry may have run: every destination
    // is still zero and completion still holds the caller's 1. This holds on BOTH
    // paths - a real barrier gates the entries on HW, and under DTIF fast copy a
    // later entry submitted without the dependency would instead have memcpy'd at
    // submit time. Sample completion and the destinations FIRST, then read
    // released: held==true afterwards proves the dependency was still held while
    // they were sampled (exact, no race).
    const hsa_signal_value_t completion_while_held = hsa_signal_load_scacquire(completion.signal);
    int first_written_while_held = -1;
    for (uint16_t e = 0; e < kEntries && first_written_while_held < 0; ++e) {
      if (std::memcmp(dsts[e].ptr, zero.data(), kBytes) != 0) first_written_while_held = e;
    }
    const bool held = !released.load(std::memory_order_acquire);

    satisfier.join();

    if (submit != HSA_STATUS_SUCCESS) {
      ChildNote(AgentName(gpu) + ": multi-entry dependent batch copy submit failed");
      return kChildSubmitFail;
    }
    if (hsa_signal_wait_scacquire(completion.signal, HSA_SIGNAL_CONDITION_EQ, 0,
                                  SixtySecondTimeout(), HSA_WAIT_STATE_BLOCKED) != 0) {
      ChildNote(AgentName(gpu) + ": multi-entry dependent copy did not complete within the timeout");
      return kChildTimeout;
    }
    // The dependency must still have been held when we read completion, or the
    // check is vacuous: a false here means the submit did not return before the
    // satisfier fired - either the box was too slow or, more seriously, the
    // submit BLOCKED on the dependency (the multi-entry form of the bug).
    if (!held) {
      ChildNote(AgentName(gpu) + ": submit did not return before the dependency was satisfied");
      return kChildDepNotObserved;
    }
    if (first_written_while_held >= 0) {
      ChildNote(AgentName(gpu) + ": entry " + std::to_string(first_written_while_held) +
                " was written before the held dependency was satisfied");
      return kChildRanWhileHeld;
    }
    if (completion_while_held != 1) {
      ChildNote(AgentName(gpu) + ": the completion signal moved while the dependency was held");
      return kChildRanWhileHeld;
    }

    for (uint16_t e = 0; e < kEntries; ++e) {
      if (std::memcmp(dsts[e].ptr, pats[e].data(), kBytes) != 0) {
        ChildNote(AgentName(gpu) + ": entry " + std::to_string(e) + " did not receive its bytes");
        return kChildBytesMismatch;
      }
    }
    ChildNote(AgentName(gpu) + ": 3-entry dependent fallback copy honoured the held dependency");
  }
  return kChildOk;
}

class BatchCopyFallbackContract : public ::testing::Test {
 protected:
  // Fork a child that runs child_fn with HSA_ENABLE_SDMA=0 in its environment,
  // and translate the child's exit code into a gtest pass / fail / skip.
  //
  // The parent sets the env (through the RAII guard, so it is restored for later
  // tests) and forks, but never calls hsa_init itself: the child's first
  // hsa_init is then a cold Runtime::Load() that re-reads HSA_ENABLE_SDMA, and no
  // HSA runtime state is copied across the fork.
  void RunSdmaDisabledInChild(int (*child_fn)()) {
    RestoreEnvironmentVariable restore_sdma("HSA_ENABLE_SDMA");
    rocrtst::SetEnv("HSA_ENABLE_SDMA", "0");

    pid_t pid = fork();
    ASSERT_NE(-1, pid) << "fork() failed: " << std::strerror(errno);
    if (pid == 0) {
      // Child: run the contract and report via exit code only. _exit avoids
      // running the parent's atexit/gtest teardown in the child.
      _exit(child_fn());
    }

    // Poll with a deadline instead of a blocking waitpid: the child's signal
    // waits are 60 s-bounded, but hsa_init / hsa_memory_copy / pool-alloc are not,
    // so a GPU or runtime hang there would otherwise park the parent (and, since
    // the whole category is one ctest entry, the whole tier) forever. SIGKILL the
    // child past the deadline. EINTR is retried rather than treated as an error.
    int status = 0;
    pid_t waited = -1;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    for (;;) {
      waited = waitpid(pid, &status, WNOHANG);
      if (waited == pid) break;
      if (waited < 0 && errno != EINTR) break;  // real waitpid error
      if (std::chrono::steady_clock::now() > deadline) {
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);  // reap the killed child
        FAIL() << "SDMA-disabled child timed out (>120s) and was killed";  // returns
      }
      usleep(10000);  // 10 ms
    }
    ASSERT_EQ(pid, waited) << "waitpid failed: " << std::strerror(errno);
    ASSERT_TRUE(WIFEXITED(status))
        << "SDMA-disabled child did not exit normally"
        << (WIFSIGNALED(status) ? std::string(" - killed by signal ") + std::to_string(WTERMSIG(status))
                                : std::string());
    const int code = WEXITSTATUS(status);

    if (code == kChildNoGpu || code == kChildNoPool) {
      const std::string reason =
          std::string("SDMA-disabled fallback not exercised: ") + DecodeChildResult(code);
      rocrtst::SkipCurrentTest(reason.c_str());
      return;
    }
    EXPECT_EQ(kChildOk, code) << "SDMA-disabled fallback contract violated: "
                              << DecodeChildResult(code) << " (see CHILD: lines above)";
  }
};

TEST_F(BatchCopyFallbackContract, ReturnsBeforeHeldDependency) {
  RunSdmaDisabledInChild(&ChildReturnsBeforeHeldDependency);
}

TEST_F(BatchCopyFallbackContract, MultiEntryDecrementsOnce) {
  RunSdmaDisabledInChild(&ChildMultiEntryDecrementsOnce);
}

TEST_F(BatchCopyFallbackContract, MultiEntryHonorsHeldDependency) {
  RunSdmaDisabledInChild(&ChildMultiEntryHonorsHeldDependency);
}

}  // namespace
