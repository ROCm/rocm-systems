/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/memory_copy_batch_fallback.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "common/os.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

constexpr size_t kCopyBytes = 64 * 1024;
constexpr size_t kCopyWords = kCopyBytes / sizeof(uint32_t);
constexpr uint16_t kListEntries = 4;

// A bounded wait so a lost completion fails the test instead of hanging it.
constexpr uint64_t kWaitSeconds = 30;

bool WaitForZero(hsa_signal_t signal) {
  uint64_t freq = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq) != HSA_STATUS_SUCCESS)
    return false;
  const hsa_signal_value_t value = hsa_signal_wait_scacquire(
      signal, HSA_SIGNAL_CONDITION_EQ, 0, freq * kWaitSeconds, HSA_WAIT_STATE_BLOCKED);
  return value == 0;
}

void FillPattern(uint32_t* buf, size_t words, uint32_t seed) {
  for (size_t i = 0; i < words; ++i) buf[i] = static_cast<uint32_t>(i) * 7u + seed;
}

bool CheckPattern(const uint32_t* buf, size_t words, uint32_t seed) {
  for (size_t i = 0; i < words; ++i) {
    if (buf[i] != static_cast<uint32_t>(i) * 7u + seed) return false;
  }
  return true;
}

class SharedBuffer {
 public:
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
  explicit Signal(hsa_signal_value_t initial = 1) {
    created_ = hsa_signal_create(initial, 0, nullptr, &signal_) == HSA_STATUS_SUCCESS;
  }
  ~Signal() {
    if (created_) hsa_signal_destroy(signal_);
  }
  bool ok() const { return created_; }
  hsa_signal_t get() const { return signal_; }

 private:
  hsa_signal_t signal_ = {0};
  bool created_ = false;
};

}  // namespace

MemoryCopyBatchFallbackTest::MemoryCopyBatchFallbackTest() : TestBase() {
  set_title("RocR Memory Copy Batch Fallback Dependency Test");
  set_description(
      "Submits hsa_amd_memory_async_batch_copy LINEAR scalar and list "
      "operations gated on a dependent signal and checks the copied data. "
      "Exercises the blit-kernel fallback path used when SDMA is disabled.");
}

MemoryCopyBatchFallbackTest::~MemoryCopyBatchFallbackTest() {}

void MemoryCopyBatchFallbackTest::SetUp() {
  // Force the blit-kernel fallback this test is named for, the same way
  // InitAndSetupHSA() forces HSA_ENABLE_INTERRUPT before hsa_init()
  // (base_rocr_utils.cc): hsa_init() (called inside TestBase::SetUp(), via
  // InitAndSetupHSA()) reads HSA_ENABLE_SDMA when it builds each GpuAgent's
  // blits, so the override must land before that call, not before Run().
  const char* orig = getenv("HSA_ENABLE_SDMA");
  had_orig_hsa_enable_sdma_ = orig != nullptr;
  if (had_orig_hsa_enable_sdma_) orig_hsa_enable_sdma_ = orig;
  rocrtst::SetEnv("HSA_ENABLE_SDMA", "0");

  TestBase::SetUp();
  if (test_skipped_) {
    // Close() never runs on this path (RunCustomTestProlog returns early),
    // so restore the override here the same way Close() does.
    rocrtst::SetEnv("HSA_ENABLE_SDMA",
                    had_orig_hsa_enable_sdma_ ? orig_hsa_enable_sdma_.c_str() : "");
    return;
  }
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));
}

void MemoryCopyBatchFallbackTest::Run() { TestBase::Run(); }

void MemoryCopyBatchFallbackTest::Close() {
  TestBase::Close();
  rocrtst::SetEnv("HSA_ENABLE_SDMA", had_orig_hsa_enable_sdma_ ? orig_hsa_enable_sdma_.c_str() : "");
}

void MemoryCopyBatchFallbackTest::DisplayResults() const { TestBase::DisplayResults(); }

void MemoryCopyBatchFallbackTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

// A scalar (num_entries == 0) LINEAR device-to-device copy gated on a
// dependent signal that only clears after a prior host-to-device copy
// completes. Covers the Q24 scalar path through DmaCopyBatchFallback.
void MemoryCopyBatchFallbackTest::ScalarLinearDependencyTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  SharedBuffer host_src, host_dst, dev_a, dev_b;
  ASSERT_SUCCESS(host_src.Allocate(cpu_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(host_dst.Allocate(cpu_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dev_a.Allocate(device_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dev_b.Allocate(device_pool(), kCopyBytes, agents));

  FillPattern(host_src.words(), kCopyWords, 0x91u);
  memset(host_dst.get(), 0, kCopyBytes);

  // Dependency: host-to-device copy into dev_a, gating the batch copy below.
  Signal h2d_done;
  ASSERT_TRUE(h2d_done.ok());
  ASSERT_SUCCESS(hsa_amd_memory_async_copy(dev_a.get(), gpu, host_src.get(), cpu, kCopyBytes, 0,
                                           nullptr, h2d_done.get()));
  ASSERT_TRUE(WaitForZero(h2d_done.get()));

  // Scalar LINEAR batch op, device to device, gated on a fresh dependent
  // signal so the batch copy itself is the thing under test.
  Signal dep(1);
  ASSERT_TRUE(dep.ok());
  Signal done(1);
  ASSERT_TRUE(done.ok());

  hsa_amd_memory_copy_op_t op;
  memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = 0;
  op.completion_signal = done.get();
  op.src = dev_a.get();
  op.src_agent = gpu;
  op.dst = dev_b.get();
  op.dst_agent = gpu;
  op.size = kCopyBytes;

  hsa_signal_t dep_signal = dep.get();
  ASSERT_SUCCESS(hsa_amd_memory_async_batch_copy(&op, 1, 1, &dep_signal));

  // The copy must not have completed while still gated on the dependency.
  EXPECT_EQ(hsa_signal_load_scacquire(done.get()), 1)
      << "scalar LINEAR batch copy completed before its dependency";
  hsa_signal_subtract_screlease(dep.get(), 1);

  ASSERT_TRUE(WaitForZero(done.get())) << "scalar LINEAR batch copy timed out";

  // Read back with a fresh signal: h2d_done was already drained to 0 above.
  Signal readback_done;
  ASSERT_TRUE(readback_done.ok());
  ASSERT_SUCCESS(hsa_amd_memory_async_copy(host_dst.get(), cpu, dev_b.get(), gpu, kCopyBytes, 0,
                                          nullptr, readback_done.get()));
  ASSERT_TRUE(WaitForZero(readback_done.get()));
  ASSERT_TRUE(CheckPattern(host_dst.words(), kCopyWords, 0x91u)) << "scalar LINEAR batch copy";
}

// A multi-entry (num_entries > 1) LINEAR device-to-device batch gated on a
// dependent signal. Covers the Q5 list-form path through
// DmaCopyBatchFallback, where every entry must observe the dependency and
// complete without a host-side block between entries.
void MemoryCopyBatchFallbackTest::ListLinearDependencyTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  SharedBuffer host_src, host_dst;
  ASSERT_SUCCESS(host_src.Allocate(cpu_pool(), kCopyBytes * kListEntries, agents));
  ASSERT_SUCCESS(host_dst.Allocate(cpu_pool(), kCopyBytes * kListEntries, agents));

  std::vector<SharedBuffer> src_bufs(kListEntries), dst_bufs(kListEntries);
  std::vector<void*> src_list(kListEntries);
  std::vector<void*> dst_list(kListEntries);
  std::vector<hsa_agent_t> dst_agent_list(kListEntries, gpu);
  std::vector<size_t> size_list(kListEntries, kCopyBytes);

  for (uint16_t i = 0; i < kListEntries; ++i) {
    ASSERT_SUCCESS(src_bufs[i].Allocate(device_pool(), kCopyBytes, agents));
    ASSERT_SUCCESS(dst_bufs[i].Allocate(device_pool(), kCopyBytes, agents));
    FillPattern(host_src.words() + i * kCopyWords, kCopyWords, 0xA1u + i);
    Signal fill_done;
    ASSERT_TRUE(fill_done.ok());
    ASSERT_SUCCESS(hsa_amd_memory_async_copy(src_bufs[i].get(), gpu,
                                             host_src.words() + i * kCopyWords, cpu, kCopyBytes, 0,
                                             nullptr, fill_done.get()));
    ASSERT_TRUE(WaitForZero(fill_done.get()));
    src_list[i] = src_bufs[i].get();
    dst_list[i] = dst_bufs[i].get();
  }

  Signal dep(1);
  ASSERT_TRUE(dep.ok());
  // The list form's completion signal is released once for the whole batch,
  // not once per entry, so it starts at 1 like the scalar form's.
  Signal done(1);
  ASSERT_TRUE(done.ok());

  hsa_amd_memory_copy_op_t op;
  memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = kListEntries;
  op.completion_signal = done.get();
  op.src_list = src_list.data();
  op.src_agent = gpu;
  op.dst_list = dst_list.data();
  op.dst_agent_list = dst_agent_list.data();
  op.size_list = size_list.data();

  hsa_signal_t dep_signal = dep.get();
  ASSERT_SUCCESS(hsa_amd_memory_async_batch_copy(&op, 1, 1, &dep_signal));

  EXPECT_EQ(hsa_signal_load_scacquire(done.get()), static_cast<hsa_signal_value_t>(1))
      << "list LINEAR batch copy completed before its dependency";
  hsa_signal_subtract_screlease(dep.get(), 1);

  ASSERT_TRUE(WaitForZero(done.get())) << "list LINEAR batch copy timed out";

  for (uint16_t i = 0; i < kListEntries; ++i) {
    Signal check_done;
    ASSERT_TRUE(check_done.ok());
    ASSERT_SUCCESS(hsa_amd_memory_async_copy(host_dst.words() + i * kCopyWords, cpu,
                                             dst_bufs[i].get(), gpu, kCopyBytes, 0, nullptr,
                                             check_done.get()));
    ASSERT_TRUE(WaitForZero(check_done.get()));
    EXPECT_TRUE(CheckPattern(host_dst.words() + i * kCopyWords, kCopyWords, 0xA1u + i))
        << "list LINEAR batch copy entry " << i;
  }
}

// 3-entry LINEAR list copy gated on a held user dependency signal, copying
// directly into HOST-visible memory (not a second device buffer), so the
// mid-flight check below is a plain host memory read and never itself
// queues a competing op on the GPU's blit engine -- an earlier version of
// this test issued a second GPU-queued device-to-host copy as the readback
// step, which deadlocked: that copy landed on the same per-agent blit
// queue as the still-pending batch and serialized behind its unreleased
// GPU BARRIER_AND, which is correct AQL queue behavior but not a usable
// polling mechanism. Confirms entries after the first (indices 1, 2) are
// not written while the dependency is still held -- the dep_signals gate
// applies to every entry in the batch, not just the first -- then releases
// the dependency and confirms all three entries end up correct.
void MemoryCopyBatchFallbackTest::ListLinearDependencyOrderingTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};
  constexpr uint16_t kEntries = 3;
  constexpr uint32_t kSentinel = 0xDEADBEEFu;

  SharedBuffer host_src, host_dst;
  ASSERT_SUCCESS(host_src.Allocate(cpu_pool(), kCopyBytes * kEntries, agents));
  ASSERT_SUCCESS(host_dst.Allocate(cpu_pool(), kCopyBytes * kEntries, agents));

  std::vector<SharedBuffer> src_bufs(kEntries);
  std::vector<void*> src_list(kEntries);
  std::vector<void*> dst_list(kEntries);
  // The destination of every entry is host memory, owned by the CPU agent,
  // matching the dst_agent convention the existing tests' own readback
  // copies already use (hsa_amd_memory_async_copy(..., cpu, ..., gpu, ...)).
  std::vector<hsa_agent_t> dst_agent_list(kEntries, cpu);
  std::vector<size_t> size_list(kEntries, kCopyBytes);

  for (uint16_t i = 0; i < kEntries; ++i) {
    ASSERT_SUCCESS(src_bufs[i].Allocate(device_pool(), kCopyBytes, agents));
    FillPattern(host_src.words() + i * kCopyWords, kCopyWords, 0xB1u + i);
    for (size_t w = 0; w < kCopyWords; ++w) host_dst.words()[i * kCopyWords + w] = kSentinel;

    Signal fill_done;
    ASSERT_TRUE(fill_done.ok());
    ASSERT_SUCCESS(hsa_amd_memory_async_copy(src_bufs[i].get(), gpu,
                                             host_src.words() + i * kCopyWords, cpu, kCopyBytes, 0,
                                             nullptr, fill_done.get()));
    ASSERT_TRUE(WaitForZero(fill_done.get()));
    src_list[i] = src_bufs[i].get();
    dst_list[i] = host_dst.words() + i * kCopyWords;
  }

  Signal dep(1);
  ASSERT_TRUE(dep.ok());
  Signal done(1);
  ASSERT_TRUE(done.ok());

  hsa_amd_memory_copy_op_t op;
  memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = kEntries;
  op.completion_signal = done.get();
  op.src_list = src_list.data();
  op.src_agent = gpu;
  op.dst_list = dst_list.data();
  op.dst_agent_list = dst_agent_list.data();
  op.size_list = size_list.data();

  hsa_signal_t dep_signal = dep.get();
  ASSERT_SUCCESS(hsa_amd_memory_async_batch_copy(&op, 1, 1, &dep_signal));

  // Dependency still held: confirm the batch has not completed, then read
  // host_dst directly (no GPU queue involved) for entries 1 and 2 and
  // confirm they still hold the sentinel, not the copied pattern.
  EXPECT_EQ(hsa_signal_load_scacquire(done.get()), static_cast<hsa_signal_value_t>(1))
      << "list LINEAR batch copy completed before its dependency";
  for (uint16_t i = 1; i < kEntries; ++i) {
    bool still_sentinel = true;
    for (size_t w = 0; w < kCopyWords; ++w) {
      if (host_dst.words()[i * kCopyWords + w] != kSentinel) {
        still_sentinel = false;
        break;
      }
    }
    EXPECT_TRUE(still_sentinel)
        << "entry " << i << " was written before its dependency was released";
  }

  hsa_signal_subtract_screlease(dep.get(), 1);
  ASSERT_TRUE(WaitForZero(done.get())) << "list LINEAR batch copy timed out";

  for (uint16_t i = 0; i < kEntries; ++i) {
    EXPECT_TRUE(CheckPattern(host_dst.words() + i * kCopyWords, kCopyWords, 0xB1u + i))
        << "list LINEAR dependency-ordering entry " << i << " data mismatch after release";
  }
}

namespace {

// Bounded per-iteration wait, short enough that kThreads * kIterations
// iterations still finish in reasonable CI time, long enough that a slow
// but correct run is not mistaken for a hang.
constexpr uint64_t kConcurrentWaitSeconds = 5;
constexpr int kConcurrentThreads = 2;
constexpr int kConcurrentIterations = 50;
constexpr uint16_t kConcurrentListEntries = 4;

bool WaitForZeroBounded(hsa_signal_t signal, uint64_t seconds) {
  uint64_t freq = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq) != HSA_STATUS_SUCCESS)
    return false;
  const hsa_signal_value_t value = hsa_signal_wait_scacquire(
      signal, HSA_SIGNAL_CONDITION_EQ, 0, freq * seconds, HSA_WAIT_STATE_BLOCKED);
  return value == 0;
}

}  // namespace

// Exercises the blit's internal dispatch counters under real cross-thread
// contention: two threads repeatedly submit list-form LINEAR batches on the
// same agent back to back, so one thread's submission can reclaim (and the
// signal pool can recycle) a counter the other thread just retired. A hang (counter-reuse deadlock) fails the bounded
// wait below; wrong data fails CheckPattern. Neither assertion depends on
// whether the race is actually hit on a given run.
void MemoryCopyBatchFallbackTest::ConcurrentListFallbackTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  std::atomic<bool> failed{false};

  auto worker = [&](uint32_t seed_base) {
    for (int iter = 0; iter < kConcurrentIterations && !failed.load(); ++iter) {
      SharedBuffer host_src, host_dst;
      if (host_src.Allocate(cpu_pool(), kCopyBytes * kConcurrentListEntries, agents) !=
              HSA_STATUS_SUCCESS ||
          host_dst.Allocate(cpu_pool(), kCopyBytes * kConcurrentListEntries, agents) !=
              HSA_STATUS_SUCCESS) {
        failed.store(true);
        return;
      }

      std::vector<SharedBuffer> src_bufs(kConcurrentListEntries), dst_bufs(kConcurrentListEntries);
      std::vector<void*> src_list(kConcurrentListEntries), dst_list(kConcurrentListEntries);
      std::vector<hsa_agent_t> dst_agent_list(kConcurrentListEntries, gpu);
      std::vector<size_t> size_list(kConcurrentListEntries, kCopyBytes);
      const uint32_t seed = seed_base + static_cast<uint32_t>(iter);

      bool alloc_ok = true;
      for (uint16_t i = 0; i < kConcurrentListEntries; ++i) {
        if (src_bufs[i].Allocate(device_pool(), kCopyBytes, agents) != HSA_STATUS_SUCCESS ||
            dst_bufs[i].Allocate(device_pool(), kCopyBytes, agents) != HSA_STATUS_SUCCESS) {
          alloc_ok = false;
          break;
        }
        FillPattern(host_src.words() + i * kCopyWords, kCopyWords, seed + i);
        Signal fill_done;
        if (!fill_done.ok() ||
            hsa_amd_memory_async_copy(src_bufs[i].get(), gpu, host_src.words() + i * kCopyWords,
                                      cpu, kCopyBytes, 0, nullptr, fill_done.get()) !=
                HSA_STATUS_SUCCESS ||
            !WaitForZeroBounded(fill_done.get(), kConcurrentWaitSeconds)) {
          alloc_ok = false;
          break;
        }
        src_list[i] = src_bufs[i].get();
        dst_list[i] = dst_bufs[i].get();
      }
      if (!alloc_ok) {
        failed.store(true);
        return;
      }

      // No artificial dependency: the point is back-to-back cross-thread
      // submission, not a held-open gate.
      Signal done(1);
      if (!done.ok()) {
        failed.store(true);
        return;
      }

      hsa_amd_memory_copy_op_t op;
      memset(&op, 0, sizeof(op));
      op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      op.num_entries = kConcurrentListEntries;
      op.completion_signal = done.get();
      op.src_list = src_list.data();
      op.src_agent = gpu;
      op.dst_list = dst_list.data();
      op.dst_agent_list = dst_agent_list.data();
      op.size_list = size_list.data();

      if (hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr) != HSA_STATUS_SUCCESS) {
        failed.store(true);
        return;
      }
      if (!WaitForZeroBounded(done.get(), kConcurrentWaitSeconds)) {
        failed.store(true);
        return;
      }

      for (uint16_t i = 0; i < kConcurrentListEntries; ++i) {
        Signal check_done;
        if (!check_done.ok() ||
            hsa_amd_memory_async_copy(host_dst.words() + i * kCopyWords, cpu, dst_bufs[i].get(),
                                      gpu, kCopyBytes, 0, nullptr, check_done.get()) !=
                HSA_STATUS_SUCCESS ||
            !WaitForZeroBounded(check_done.get(), kConcurrentWaitSeconds) ||
            !CheckPattern(host_dst.words() + i * kCopyWords, kCopyWords, seed + i)) {
          failed.store(true);
          return;
        }
      }
    }
  };

  std::vector<std::thread> threads;
  for (int t = 0; t < kConcurrentThreads; ++t) threads.emplace_back(worker, 0x1000u * (t + 1));
  for (std::thread& th : threads) th.join();

  EXPECT_FALSE(failed.load())
      << "concurrent list LINEAR batch fallback hung, failed, or copied wrong data";
}

namespace {

constexpr int kContendedThreads = 8;
constexpr int kContendedIterations = 25;
constexpr uint16_t kContendedListEntries = 16;
constexpr uint64_t kContendedWaitSeconds = 30;

}  // namespace

// Many threads submit GATED list-form LINEAR batches on the same agent at
// once (a real dependency signal, already satisfied, so the call takes the
// same BlitQueueBudget::Reserve() path a held-open dependency would, without
// actually holding anything open). With kContendedThreads threads each
// claiming kContendedListEntries dispatches' worth of the one shared blit
// queue every iteration, Reserve()'s single TryAcquireWriteIndex attempt is
// expected to find that queue busy on at least some attempts, forcing the
// retry this test exists to exercise. HSA_STATUS_ERROR_OUT_OF_RESOURCES
// surfacing to the caller is the defect this test guards against, not an
// acceptable race outcome, so it fails the call immediately rather than
// retrying or skipping. A hang fails the bounded per-op wait instead.
void MemoryCopyBatchFallbackTest::ContendedGatedListFallbackTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  std::atomic<bool> failed{false};
  std::atomic<bool> saw_out_of_resources{false};

  auto worker = [&](uint32_t seed_base) {
    for (int iter = 0; iter < kContendedIterations && !failed.load(); ++iter) {
      SharedBuffer host_src, host_dst;
      if (host_src.Allocate(cpu_pool(), kCopyBytes * kContendedListEntries, agents) !=
              HSA_STATUS_SUCCESS ||
          host_dst.Allocate(cpu_pool(), kCopyBytes * kContendedListEntries, agents) !=
              HSA_STATUS_SUCCESS) {
        failed.store(true);
        return;
      }

      std::vector<SharedBuffer> src_bufs(kContendedListEntries), dst_bufs(kContendedListEntries);
      std::vector<void*> src_list(kContendedListEntries), dst_list(kContendedListEntries);
      std::vector<hsa_agent_t> dst_agent_list(kContendedListEntries, gpu);
      std::vector<size_t> size_list(kContendedListEntries, kCopyBytes);
      const uint32_t seed = seed_base + static_cast<uint32_t>(iter);

      bool alloc_ok = true;
      for (uint16_t i = 0; i < kContendedListEntries; ++i) {
        if (src_bufs[i].Allocate(device_pool(), kCopyBytes, agents) != HSA_STATUS_SUCCESS ||
            dst_bufs[i].Allocate(device_pool(), kCopyBytes, agents) != HSA_STATUS_SUCCESS) {
          alloc_ok = false;
          break;
        }
        FillPattern(host_src.words() + i * kCopyWords, kCopyWords, seed + i);
        Signal fill_done;
        if (!fill_done.ok() ||
            hsa_amd_memory_async_copy(src_bufs[i].get(), gpu, host_src.words() + i * kCopyWords,
                                      cpu, kCopyBytes, 0, nullptr, fill_done.get()) !=
                HSA_STATUS_SUCCESS ||
            !WaitForZeroBounded(fill_done.get(), kContendedWaitSeconds)) {
          alloc_ok = false;
          break;
        }
        src_list[i] = src_bufs[i].get();
        dst_list[i] = dst_bufs[i].get();
      }
      if (!alloc_ok) {
        failed.store(true);
        return;
      }

      // Already satisfied (0): this call is gated (num_dep_signals > 0 is
      // all BlitQueueBudget::Plan()/Reserve() ever look at to decide that),
      // without this test itself holding anything open.
      Signal dep(0);
      Signal done(1);
      if (!dep.ok() || !done.ok()) {
        failed.store(true);
        return;
      }

      hsa_amd_memory_copy_op_t op;
      memset(&op, 0, sizeof(op));
      op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
      op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
      op.num_entries = kContendedListEntries;
      op.completion_signal = done.get();
      op.src_list = src_list.data();
      op.src_agent = gpu;
      op.dst_list = dst_list.data();
      op.dst_agent_list = dst_agent_list.data();
      op.size_list = size_list.data();

      hsa_signal_t dep_signal = dep.get();
      const hsa_status_t status = hsa_amd_memory_async_batch_copy(&op, 1, 1, &dep_signal);
      if (status == HSA_STATUS_ERROR_OUT_OF_RESOURCES) {
        saw_out_of_resources.store(true);
        failed.store(true);
        return;
      }
      if (status != HSA_STATUS_SUCCESS) {
        failed.store(true);
        return;
      }
      if (!WaitForZeroBounded(done.get(), kContendedWaitSeconds)) {
        failed.store(true);
        return;
      }

      for (uint16_t i = 0; i < kContendedListEntries; ++i) {
        Signal check_done;
        if (!check_done.ok() ||
            hsa_amd_memory_async_copy(host_dst.words() + i * kCopyWords, cpu, dst_bufs[i].get(),
                                      gpu, kCopyBytes, 0, nullptr, check_done.get()) !=
                HSA_STATUS_SUCCESS ||
            !WaitForZeroBounded(check_done.get(), kContendedWaitSeconds) ||
            !CheckPattern(host_dst.words() + i * kCopyWords, kCopyWords, seed + i)) {
          failed.store(true);
          return;
        }
      }
    }
  };

  std::vector<std::thread> threads;
  for (int t = 0; t < kContendedThreads; ++t) threads.emplace_back(worker, 0x2000u * (t + 1));
  for (std::thread& th : threads) th.join();

  EXPECT_FALSE(saw_out_of_resources.load())
      << "a gated batch copy returned HSA_STATUS_ERROR_OUT_OF_RESOURCES on a contended blit "
         "queue instead of retrying";
  EXPECT_FALSE(failed.load())
      << "contended gated list LINEAR batch fallback hung, failed, or copied wrong data";
}
