/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/batch_copy_dep_signal_limit_test.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

constexpr size_t kCopyBytes = 4 * 1024;
constexpr size_t kCopyWords = kCopyBytes / sizeof(uint32_t);

// More than the SDMA submission path's internal per-packet dependency count
// (HSA_MAX_DEP_SIGNALS == 5). 32 is the count at which the unfixed submission
// path was measured to stack-smash (standalone repro, q6/repro/q6_repro.cc);
// use the same count here so this test goes RED on the same build.
constexpr uint32_t kNumDepSignals = 32;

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
  SharedBuffer() = default;
  ~SharedBuffer() {
    if (ptr_ != nullptr) hsa_amd_memory_pool_free(ptr_);
  }
  SharedBuffer(const SharedBuffer&) = delete;
  SharedBuffer& operator=(const SharedBuffer&) = delete;
  SharedBuffer(SharedBuffer&&) = delete;
  SharedBuffer& operator=(SharedBuffer&&) = delete;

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

  // Clears the handle without freeing the pool allocation. Call this before
  // a fatal assertion on a wait timeout, when a copy touching this buffer may
  // still be in flight: the destructor must not free memory the SDMA engine
  // could still be reading or writing. The allocation is intentionally
  // leaked rather than freed while potentially in use.
  void Leak() { ptr_ = nullptr; }

 private:
  void* ptr_ = nullptr;
};

class Signal {
 public:
  explicit Signal(hsa_signal_value_t initial) {
    created_ = hsa_signal_create(initial, 0, nullptr, &signal_) == HSA_STATUS_SUCCESS;
  }
  ~Signal() {
    if (created_) hsa_signal_destroy(signal_);
  }
  Signal(const Signal&) = delete;
  Signal& operator=(const Signal&) = delete;
  Signal(Signal&&) = delete;
  Signal& operator=(Signal&&) = delete;
  bool ok() const { return created_; }
  hsa_signal_t get() const { return signal_; }

  // Same leak-on-timeout discipline as SharedBuffer::Leak(): skips
  // hsa_signal_destroy() so a still-outstanding op does not decrement a
  // destroyed signal.
  void Leak() { created_ = false; }

 private:
  hsa_signal_t signal_ = {0};
  bool created_ = false;
};

}  // namespace

BatchCopyDepSignalLimitTest::BatchCopyDepSignalLimitTest() : TestBase() {
  set_title("RocR Batch Copy Dependency Signal Limit Test");
  set_description(
      "Issues hsa_amd_memory_async_batch_copy with more dependency signals "
      "than the SDMA submission path's internal per-packet dependency count "
      "and checks the copy completes with correct data. Covers the scalar "
      "submission path and the multi-entry fan-out prologue on classic "
      "targets. Does not cover the gfx12.5+ fused coordinator path or the "
      "HSA_ENABLE_SDMA=0 host-wait fallback.");
}

BatchCopyDepSignalLimitTest::~BatchCopyDepSignalLimitTest() {}

void BatchCopyDepSignalLimitTest::SetUp() {
  TestBase::SetUp();
  if (test_skipped_) return;
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));
}

void BatchCopyDepSignalLimitTest::Run() { TestBase::Run(); }

void BatchCopyDepSignalLimitTest::Close() { TestBase::Close(); }

void BatchCopyDepSignalLimitTest::DisplayResults() const { TestBase::DisplayResults(); }

void BatchCopyDepSignalLimitTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void BatchCopyDepSignalLimitTest::ManyDepSignalsTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  SharedBuffer host_src, host_dst, dev_buf;
  ASSERT_SUCCESS(host_src.Allocate(cpu_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(host_dst.Allocate(cpu_pool(), kCopyBytes, agents));
  ASSERT_SUCCESS(dev_buf.Allocate(device_pool(), kCopyBytes, agents));

  FillPattern(host_src.words(), kCopyWords, 0x99u);
  memset(host_dst.get(), 0, kCopyBytes);

  // Every dependency signal is already satisfied, so the copy is not expected
  // to block on them; this test is about the submission path accepting and
  // storing kNumDepSignals values safely, not about ordering. Held by
  // unique_ptr so an early ASSERT failure below still destroys every signal.
  std::vector<std::unique_ptr<Signal>> deps;
  std::vector<hsa_signal_t> dep_handles;
  for (uint32_t i = 0; i < kNumDepSignals; ++i) {
    auto dep = std::make_unique<Signal>(0);
    ASSERT_TRUE(dep->ok()) << "cannot create dependency signal " << i;
    dep_handles.push_back(dep->get());
    deps.push_back(std::move(dep));
  }

  // Host-to-device: dst_agent is the GPU, so this op's copy_agent resolves to
  // the GPU and the copy is dispatched through GpuAgent::DmaCopyBatch, which
  // is where the SDMA submission path with the fixed-size dependency array
  // lives (amd_blit_sdma.cpp). A dep count above HSA_MAX_DEP_SIGNALS here
  // exercises exactly the path this test is for.
  Signal h2d_done(1);
  ASSERT_TRUE(h2d_done.ok());

  hsa_amd_memory_copy_op_t h2d_op;
  memset(&h2d_op, 0, sizeof(h2d_op));
  h2d_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  h2d_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  h2d_op.num_entries = 0;  // Scalar form.
  h2d_op.completion_signal = h2d_done.get();
  h2d_op.src = host_src.get();
  h2d_op.src_agent = cpu;
  h2d_op.dst = dev_buf.get();
  h2d_op.dst_agent = gpu;
  h2d_op.size = kCopyBytes;

  hsa_status_t status = hsa_amd_memory_async_batch_copy(
      &h2d_op, 1, kNumDepSignals, dep_handles.data());
  ASSERT_SUCCESS(status);
  if (!WaitForZero(h2d_done.get())) {
    // The copy may still be in flight: do not free the buffers or destroy
    // the completion signal it references.
    host_src.Leak();
    dev_buf.Leak();
    h2d_done.Leak();
    FAIL() << "H2D batch copy with " << kNumDepSignals << " dependency signals timed out";
  }

  // Device-to-host, so the resulting data can be checked from the CPU side.
  Signal d2h_done(1);
  ASSERT_TRUE(d2h_done.ok());

  hsa_amd_memory_copy_op_t d2h_op;
  memset(&d2h_op, 0, sizeof(d2h_op));
  d2h_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  d2h_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  d2h_op.num_entries = 0;
  d2h_op.completion_signal = d2h_done.get();
  d2h_op.src = dev_buf.get();
  d2h_op.src_agent = gpu;
  d2h_op.dst = host_dst.get();
  d2h_op.dst_agent = cpu;
  d2h_op.size = kCopyBytes;

  status = hsa_amd_memory_async_batch_copy(&d2h_op, 1, kNumDepSignals, dep_handles.data());
  ASSERT_SUCCESS(status);
  if (!WaitForZero(d2h_done.get())) {
    dev_buf.Leak();
    host_dst.Leak();
    d2h_done.Leak();
    FAIL() << "D2H batch copy with " << kNumDepSignals << " dependency signals timed out";
  }

  ASSERT_TRUE(CheckPattern(host_dst.words(), kCopyWords, 0x99u))
      << "data mismatch after batch copy with " << kNumDepSignals << " dependency signals";
}

// Multi-entry (num_entries >= 2) form of the same overflow condition. This
// routes through GpuAgent::DmaCopyFanOutOp, which on a classic (non-gfx12.5+)
// target calls BlitSdma::SubmitPrologue -- a second fixed-size-array site
// distinct from the scalar path's SubmitCommand above. On a gfx12.5+ target
// the fan-out instead uses BlitSdma::SubmitFusedCoordinator, which this test
// does not reach; that remains a named, uncovered gap (see the class
// comment in batch_copy_dep_signal_limit_test.h).
void BatchCopyDepSignalLimitTest::ManyDepSignalsMultiEntryTest() {
  constexpr uint32_t kNumEntries = 2;

  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  SharedBuffer host_src[kNumEntries], host_dst[kNumEntries], dev_buf[kNumEntries];
  for (uint32_t e = 0; e < kNumEntries; ++e) {
    ASSERT_SUCCESS(host_src[e].Allocate(cpu_pool(), kCopyBytes, agents));
    ASSERT_SUCCESS(host_dst[e].Allocate(cpu_pool(), kCopyBytes, agents));
    ASSERT_SUCCESS(dev_buf[e].Allocate(device_pool(), kCopyBytes, agents));
    FillPattern(host_src[e].words(), kCopyWords, 0x55u + e);
    memset(host_dst[e].get(), 0, kCopyBytes);
  }

  std::vector<std::unique_ptr<Signal>> deps;
  std::vector<hsa_signal_t> dep_handles;
  for (uint32_t i = 0; i < kNumDepSignals; ++i) {
    auto dep = std::make_unique<Signal>(0);
    ASSERT_TRUE(dep->ok()) << "cannot create dependency signal " << i;
    dep_handles.push_back(dep->get());
    deps.push_back(std::move(dep));
  }

  // The fan-out epilogue issues exactly one decrement of the completion
  // signal for the whole multi-entry op, regardless of entry count (matches
  // the existing broadcast_capability_query.cc convention).
  Signal h2d_done(1);
  ASSERT_TRUE(h2d_done.ok());

  void* src_list[kNumEntries];
  void* dst_list[kNumEntries];
  hsa_agent_t dst_agent_list[kNumEntries];
  size_t size_list[kNumEntries];
  for (uint32_t e = 0; e < kNumEntries; ++e) {
    src_list[e] = host_src[e].get();
    dst_list[e] = dev_buf[e].get();
    dst_agent_list[e] = gpu;
    size_list[e] = kCopyBytes;
  }

  hsa_amd_memory_copy_op_t h2d_op;
  memset(&h2d_op, 0, sizeof(h2d_op));
  h2d_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  h2d_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  h2d_op.num_entries = kNumEntries;
  h2d_op.completion_signal = h2d_done.get();
  h2d_op.src_list = src_list;
  h2d_op.src_agent = cpu;  // Common source agent for all entries.
  h2d_op.dst_list = dst_list;
  h2d_op.dst_agent_list = dst_agent_list;
  h2d_op.size_list = size_list;

  hsa_status_t status = hsa_amd_memory_async_batch_copy(
      &h2d_op, 1, kNumDepSignals, dep_handles.data());
  ASSERT_SUCCESS(status);
  if (!WaitForZero(h2d_done.get())) {
    // The fan-out copy may still be writing dev_buf[*] from host_src[*]; do
    // not free either array or destroy the completion signal.
    for (uint32_t e = 0; e < kNumEntries; ++e) {
      host_src[e].Leak();
      dev_buf[e].Leak();
    }
    h2d_done.Leak();
    FAIL() << "multi-entry H2D batch copy with " << kNumDepSignals
           << " dependency signals timed out";
  }

  for (uint32_t e = 0; e < kNumEntries; ++e) {
    Signal d2h_done(1);
    ASSERT_TRUE(d2h_done.ok());

    hsa_amd_memory_copy_op_t d2h_op;
    memset(&d2h_op, 0, sizeof(d2h_op));
    d2h_op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    d2h_op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    d2h_op.num_entries = 0;
    d2h_op.completion_signal = d2h_done.get();
    d2h_op.src = dev_buf[e].get();
    d2h_op.src_agent = gpu;
    d2h_op.dst = host_dst[e].get();
    d2h_op.dst_agent = cpu;
    d2h_op.size = kCopyBytes;

    status = hsa_amd_memory_async_batch_copy(&d2h_op, 1, 0, nullptr);
    ASSERT_SUCCESS(status);
    if (!WaitForZero(d2h_done.get())) {
      dev_buf[e].Leak();
      host_dst[e].Leak();
      d2h_done.Leak();
      FAIL() << "readback D2H copy for entry " << e << " timed out";
    }

    ASSERT_TRUE(CheckPattern(host_dst[e].words(), kCopyWords, 0x55u + e))
        << "data mismatch for multi-entry entry " << e;
  }
}
