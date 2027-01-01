/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/concurrent_first_copy.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

// Well above the size at which the runtime picks an SDMA engine for a copy.
constexpr size_t kCopyBytes = 1024 * 1024;
constexpr size_t kCopyWords = kCopyBytes / sizeof(uint32_t);

// More threads than a typical core count so that the first copies overlap.
constexpr int kNumThreads = 64;

// Number of runtime lifetimes. Each one is a new chance to hit the race, because the peer
// maps are again empty of the CPU agent. This is not the harness iteration count: the
// harness sets that to 5 by default, which is too few chances for a race this narrow.
constexpr int kRuntimeLifetimes = 50;

// A bounded wait so that a lost completion fails the test instead of hanging it.
constexpr uint64_t kWaitSeconds = 30;

constexpr uint32_t kSeed = 0x5Au;

bool WaitForZero(hsa_signal_t signal) {
  uint64_t freq = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq) != HSA_STATUS_SUCCESS)
    return false;
  const hsa_signal_value_t value = hsa_signal_wait_scacquire(
      signal, HSA_SIGNAL_CONDITION_EQ, 0, freq * kWaitSeconds, HSA_WAIT_STATE_BLOCKED);
  return value == 0;
}

void FillPattern(uint32_t* buf, size_t words) {
  for (size_t i = 0; i < words; ++i) buf[i] = static_cast<uint32_t>(i) * 7u + kSeed;
}

bool CheckPattern(const uint32_t* buf, size_t words) {
  for (size_t i = 0; i < words; ++i) {
    if (buf[i] != static_cast<uint32_t>(i) * 7u + kSeed) return false;
  }
  return true;
}

// Agent list for a device-local buffer. Where the device heap is never host mapped - WSL/DXG,
// small-BAR dGPU, HSA_DEVICE_MEM_NO_HOST_ACCESS - the pool reports NEVER_ALLOWED to the CPU
// and hsa_amd_agents_allow_access rejects it. Only copy engines read these buffers, so drop
// the CPU rather than skip the test.
std::vector<hsa_agent_t> DeviceBufferAgents(hsa_agent_t gpu, hsa_agent_t cpu,
                                            hsa_amd_memory_pool_t pool) {
  hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
  if (hsa_amd_agent_memory_pool_get_info(cpu, pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS,
                                         &access) == HSA_STATUS_SUCCESS &&
      access != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED)
    return {gpu, cpu};
  return {gpu};
}

// A pool allocation that both agents can access, freed on scope exit.
class SharedBuffer {
 public:
  SharedBuffer() = default;
  SharedBuffer(const SharedBuffer&) = delete;
  SharedBuffer& operator=(const SharedBuffer&) = delete;
  ~SharedBuffer() {
    if (ptr_ != nullptr) hsa_amd_memory_pool_free(ptr_);
  }

  hsa_status_t Allocate(hsa_amd_memory_pool_t pool, size_t bytes,
                        const std::vector<hsa_agent_t>& agents) {
    hsa_status_t err = hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr_);
    if (err != HSA_STATUS_SUCCESS) {
      ptr_ = nullptr;
      return err;
    }
    return hsa_amd_agents_allow_access(static_cast<uint32_t>(agents.size()), agents.data(),
                                       nullptr, ptr_);
  }

  void* get() const { return ptr_; }
  uint32_t* words() const { return static_cast<uint32_t*>(ptr_); }

 private:
  void* ptr_ = nullptr;
};

class Signal {
 public:
  Signal() { created_ = hsa_signal_create(1, 0, nullptr, &signal_) == HSA_STATUS_SUCCESS; }
  Signal(const Signal&) = delete;
  Signal& operator=(const Signal&) = delete;
  ~Signal() {
    if (created_) hsa_signal_destroy(signal_);
  }
  bool ok() const { return created_; }
  hsa_signal_t get() const { return signal_; }

 private:
  hsa_signal_t signal_ = {0};
  bool created_ = false;
};

// What one copy thread needs and reports. Written by the worker, read after the join.
struct Worker {
  SharedBuffer host_dst;
  Signal done;
  hsa_status_t copy_status = HSA_STATUS_ERROR;
  bool completed = false;
};

// The runtime only looks up the per-peer maps for a device-to-host copy on the GPUs that
// do not take a fixed engine choice. This is only used to tell the user that a pass on
// such a GPU did not exercise the lookup.
bool GpuSkipsPeerMapLookup(const char* name) {
  return strncmp(name, "gfx94", 5) == 0 || strncmp(name, "gfx950", 6) == 0 ||
         strncmp(name, "gfx125", 6) == 0;
}

}  // namespace

ConcurrentFirstCopyTest::ConcurrentFirstCopyTest() : TestBase() {
  set_title("RocR Concurrent First Device To Host Copy Test");
  set_description(
      "Starts many threads that each make the first device to host copy of a fresh runtime "
      "at the same time. Before the fix, the unlocked peer map lookups inserted the CPU agent "
      "key from several threads at once and could corrupt the map.");
}

ConcurrentFirstCopyTest::~ConcurrentFirstCopyTest() {}

// The test initializes and shuts down the runtime itself, once per iteration, so
// TestBase::SetUp(), which does one hsa_init(), is not used.
void ConcurrentFirstCopyTest::SetUp() {
  if (!checkPlatformFiltering()) return;
}

void ConcurrentFirstCopyTest::Run() {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::Run();
}

// TestBase::SetUp() was not used, so there is no hsa_shut_down() left to do.
void ConcurrentFirstCopyTest::Close() {}

void ConcurrentFirstCopyTest::DisplayResults() const {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::DisplayResults();
}

void ConcurrentFirstCopyTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

bool ConcurrentFirstCopyTest::RunConcurrentCopies(int iteration) {
  hsa_status_t err = rocrtst::SetDefaultAgents(this);
  if (err != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << "iteration " << iteration << ": SetDefaultAgents returned " << err;
    return false;
  }
  err = rocrtst::SetPoolsTypical(this);
  if (err != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << "iteration " << iteration << ": SetPoolsTypical returned " << err;
    return false;
  }

  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  if (iteration == 0) {
    char name[64] = {0};
    if (hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name) == HSA_STATUS_SUCCESS &&
        GpuSkipsPeerMapLookup(name)) {
      printf("  Note: %s does not look up the per-peer maps for a device to host copy, so a\n"
             "  pass here does not exercise the code this test was written for.\n", name);
    }
  }

  // The source of every copy. Filling it takes one host to device copy. That copy only
  // looks up the GPU itself in the peer maps, which is already there, so it does not
  // insert anything: the copies below still make the first device to host lookup.
  SharedBuffer host_src, dev_src;
  if (host_src.Allocate(cpu_pool(), kCopyBytes, agents) != HSA_STATUS_SUCCESS ||
      dev_src.Allocate(device_pool(), kCopyBytes,
                       DeviceBufferAgents(gpu, cpu, device_pool())) != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << "iteration " << iteration << ": cannot allocate the source buffers";
    return false;
  }
  FillPattern(host_src.words(), kCopyWords);
  {
    Signal done;
    if (!done.ok()) {
      ADD_FAILURE() << "iteration " << iteration << ": cannot create a signal";
      return false;
    }
    err = hsa_amd_memory_async_copy(dev_src.get(), gpu, host_src.get(), cpu, kCopyBytes, 0,
                                    nullptr, done.get());
    if (err != HSA_STATUS_SUCCESS || !WaitForZero(done.get())) {
      ADD_FAILURE() << "iteration " << iteration << ": host to device setup copy failed, status "
                    << err;
      return false;
    }
  }

  // Everything a worker needs is created before any worker starts, so that nothing but the
  // copy itself is left to do after the start signal.
  std::vector<Worker> workers(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    if (workers[i].host_dst.Allocate(cpu_pool(), kCopyBytes, agents) != HSA_STATUS_SUCCESS ||
        !workers[i].done.ok()) {
      ADD_FAILURE() << "iteration " << iteration << ": cannot set up worker " << i;
      return false;
    }
    memset(workers[i].host_dst.get(), 0, kCopyBytes);
  }

  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i]() {
      Worker& w = workers[i];
      ready.fetch_add(1);
      // Spin instead of yielding, so that the threads leave the gate at the same moment.
      while (!go.load(std::memory_order_acquire)) {
      }
      // The first device to host copy of this runtime, from many threads at once.
      w.copy_status = hsa_amd_memory_async_copy(w.host_dst.get(), cpu, dev_src.get(), gpu,
                                                kCopyBytes, 0, nullptr, w.done.get());
      if (w.copy_status == HSA_STATUS_SUCCESS) w.completed = WaitForZero(w.done.get());
    });
  }
  while (ready.load() < kNumThreads) std::this_thread::yield();
  go.store(true, std::memory_order_release);
  for (auto& t : threads) t.join();

  bool ok = true;
  for (int i = 0; i < kNumThreads; ++i) {
    if (workers[i].copy_status != HSA_STATUS_SUCCESS) {
      ADD_FAILURE() << "iteration " << iteration << ": worker " << i
                    << " copy returned " << workers[i].copy_status;
      ok = false;
    } else if (!workers[i].completed) {
      ADD_FAILURE() << "iteration " << iteration << ": worker " << i << " copy timed out";
      ok = false;
    } else if (!CheckPattern(workers[i].host_dst.words(), kCopyWords)) {
      ADD_FAILURE() << "iteration " << iteration << ": worker " << i << " copied wrong data";
      ok = false;
    }
  }
  return ok;
}

bool ConcurrentFirstCopyTest::RunOneRuntimeLifetime(int iteration) {
  hsa_status_t err = rocrtst::InitAndSetupHSA(this);
  if (err != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << "iteration " << iteration << ": hsa_init returned " << err;
    return false;
  }

  // The buffers and signals of RunConcurrentCopies are released before it returns, which
  // has to happen before hsa_shut_down().
  const bool ok = RunConcurrentCopies(iteration);

  err = hsa_shut_down();
  EXPECT_EQ(err, HSA_STATUS_SUCCESS) << "iteration " << iteration << ": hsa_shut_down failed";
  return ok && err == HSA_STATUS_SUCCESS;
}

void ConcurrentFirstCopyTest::TestConcurrentFirstDeviceToHostCopy() {
  if (isTestSkipped()) return;

  const int iterations = kRuntimeLifetimes;
  int completed = 0;
  for (int i = 0; i < iterations; ++i) {
    if (!RunOneRuntimeLifetime(i)) break;
    ++completed;
  }
  printf("  %d of %d runtime lifetimes completed with %d concurrent first copies each\n",
         completed, iterations, kNumThreads);
  EXPECT_EQ(completed, iterations);
}
