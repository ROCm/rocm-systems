/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Tests for hsa_amd_memory_async_batch_copy_v2's LINEAR multi-entry form,
// focused on HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES and the per-SDMA-engine
// ring reservation it bounds.
//
// GpuAgent::DmaCopyFanOutOp routes each entry to one SDMA engine. When that
// engine's whole share does not fit one ring reservation (BlitSdma::
// SubmitBodies, amd_blit_sdma.cpp), and the call carries no dep_signals, the
// share is split into several sequential reservations on the same engine
// instead of being refused; see hsa_ext_amd.h's comment on the macro for the
// per-engine bound this depends on and the dep_signals restriction.
//
// No shared test-context header is used here: this suite's aux_source_directory
// build picks up every .cc under functional/, so this file is self-contained
// (hsa_init/hsa_shut_down, agent and pool discovery) rather than depending on
// a helper that does not exist in this tree, following the same pattern as
// batch_copy_swap_validation.cc in this directory.

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "common/common.h"

namespace {

std::string AgentName(hsa_agent_t agent) {
  char name[64] = {0};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  return std::string(name);
}

// Allocatable device-local global memory on this agent. Returns a zero handle
// if the agent has none. Mirrors batch_copy_swap_validation.cc's helper of
// the same shape in this directory.
hsa_amd_memory_pool_t FindAllocatableGlobalPool(hsa_agent_t agent) {
  hsa_amd_memory_pool_t pool = {0};
  const hsa_status_t status = hsa_amd_agent_iterate_memory_pools(
      agent,
      [](hsa_amd_memory_pool_t p, void* data) {
        hsa_amd_segment_t segment;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
            HSA_STATUS_SUCCESS)
          return HSA_STATUS_SUCCESS;
        if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;

        bool alloc_allowed = false;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                         &alloc_allowed) != HSA_STATUS_SUCCESS ||
            !alloc_allowed)
          return HSA_STATUS_SUCCESS;

        *static_cast<hsa_amd_memory_pool_t*>(data) = p;
        return HSA_STATUS_INFO_BREAK;
      },
      &pool);
  EXPECT_TRUE(status == HSA_STATUS_SUCCESS || status == HSA_STATUS_INFO_BREAK)
      << "pool iteration failed on " << AgentName(agent) << " with status " << status;
  return pool;
}

// A sixty-second-per-GiB timeout in ticks, scaled by total_bytes so a large
// batch is not held to a small batch's budget.
uint64_t TimeoutTicksFor(size_t total_bytes) {
  uint64_t tps = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &tps);
  if (tps == 0) return UINT64_MAX;
  const size_t gib = (total_bytes >> 30) + 1;
  return tps * 60 * gib;
}

// The pattern is a function of the byte offset within an entry and the
// entry's seed only (seed wraps every 256 entries), so there are only 256
// distinct per-entry patterns regardless of num_entries. PatternTemplates
// builds all 256 up front, bounded at 256 * entry_bytes regardless of how
// many entries will reuse them, and every fill/verify pass works off this
// template plus a small reusable staging buffer instead of touching the
// device allocation one byte at a time.
class PatternTemplates {
 public:
  void Build(size_t entry_bytes) {
    entry_bytes_ = entry_bytes;
    templates_.assign(256, std::vector<uint8_t>(entry_bytes));
    for (int seed = 0; seed < 256; ++seed) {
      uint8_t* t = templates_[seed].data();
      for (size_t i = 0; i < entry_bytes; ++i)
        t[i] = static_cast<uint8_t>((i * 31 + seed) & 0xFF);
    }
  }
  const uint8_t* ForSeed(uint8_t seed) const { return templates_[seed].data(); }
  size_t entry_bytes() const { return entry_bytes_; }

 private:
  size_t entry_bytes_ = 0;
  std::vector<std::vector<uint8_t>> templates_;
};

bool VerifyAgainstTemplate(const uint8_t* actual, const uint8_t* expected, size_t size,
                           size_t* first_bad_offset) {
  if (std::memcmp(actual, expected, size) == 0) return true;
  for (size_t i = 0; i < size; ++i) {
    if (actual[i] != expected[i]) {
      if (first_bad_offset != nullptr) *first_bad_offset = i;
      return false;
    }
  }
  return true;
}

}  // namespace

class BatchCopyV2Test : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
    inited_ = true;

    struct Collector {
      std::vector<hsa_agent_t> gpus;
    } collector;
    const hsa_status_t iter = hsa_iterate_agents(
        [](hsa_agent_t agent, void* data) -> hsa_status_t {
          hsa_device_type_t type;
          const hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
          if (err != HSA_STATUS_SUCCESS) return err;
          if (type == HSA_DEVICE_TYPE_GPU)
            static_cast<Collector*>(data)->gpus.push_back(agent);
          return HSA_STATUS_SUCCESS;
        },
        &collector);
    ASSERT_EQ(HSA_STATUS_SUCCESS, iter);
    ASSERT_FALSE(collector.gpus.empty()) << "no GPU agent on this system";

    gpu_agent_ = collector.gpus[0];
    gpu_pool_ = FindAllocatableGlobalPool(gpu_agent_);
    ASSERT_NE(0u, gpu_pool_.handle) << "no allocatable device-local pool on "
                                     << AgentName(gpu_agent_);

    std::cout << "  [agent] " << AgentName(gpu_agent_) << " selected from "
              << collector.gpus.size() << " discovered GPU agent(s)" << std::endl;
  }

  void TearDown() override {
    if (inited_) EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down());
  }

  // Builds one contiguous src/dst allocation of num_entries * entry_bytes and
  // a per-entry offset view into it, instead of num_entries separate pool
  // allocations: at HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES that would be over
  // a million individual hsa_amd_memory_pool_allocate calls.
  struct Scatter {
    Scatter() = default;
    Scatter(const Scatter&) = delete;
    Scatter& operator=(const Scatter&) = delete;
    ~Scatter() {
      if (src_base != nullptr) hsa_amd_memory_pool_free(src_base);
      if (dst_base != nullptr) hsa_amd_memory_pool_free(dst_base);
    }
    void* src_base = nullptr;
    void* dst_base = nullptr;
    std::vector<void*> src_list;
    std::vector<void*> dst_list;
    std::vector<size_t> size_list;
    std::vector<hsa_agent_t> dst_agents;
    size_t entry_bytes = 0;
    size_t num_entries = 0;
  };

  // Returns false (test should SKIP, not fail) if the device-local pool the
  // scatter buffers are allocated from cannot hold two buffers of this size.
  // Gated on that pool's reported capacity, a hardware fact, never on an
  // allocation outcome, per the shared review rule on skip conditions.
  bool PoolHasRoom(size_t total_bytes_each_side) {
    size_t pool_size = 0;
    if (hsa_amd_memory_pool_get_info(gpu_pool_, HSA_AMD_MEMORY_POOL_INFO_SIZE, &pool_size) !=
        HSA_STATUS_SUCCESS) {
      return false;
    }
    // Leave headroom for the two buffers (src+dst) plus everything else this
    // pool backs on the agent.
    return pool_size / 4 >= total_bytes_each_side * 2;
  }

  bool BuildScatter(size_t num_entries, size_t entry_bytes, Scatter* out) {
    const size_t total = num_entries * entry_bytes;
    if (hsa_amd_memory_pool_allocate(gpu_pool_, total, 0, &out->src_base) != HSA_STATUS_SUCCESS)
      return false;
    if (hsa_amd_memory_pool_allocate(gpu_pool_, total, 0, &out->dst_base) != HSA_STATUS_SUCCESS)
      return false;

    out->entry_bytes = entry_bytes;
    out->num_entries = num_entries;
    out->src_list.resize(num_entries);
    out->dst_list.resize(num_entries);
    out->size_list.resize(num_entries, entry_bytes);
    out->dst_agents.assign(num_entries, gpu_agent_);

    uint8_t* src_bytes = static_cast<uint8_t*>(out->src_base);
    uint8_t* dst_bytes = static_cast<uint8_t*>(out->dst_base);
    for (size_t e = 0; e < num_entries; ++e) {
      out->src_list[e] = src_bytes + e * entry_bytes;
      out->dst_list[e] = dst_bytes + e * entry_bytes;
    }
    return true;
  }

  // Fills src with an offset+seed pattern and dst with a poison pattern, so a
  // mis-copied entry (not just a missed one) is caught. The allocations are
  // device-local pool memory: it is loaded through a bounded, reusable host
  // staging buffer and hsa_memory_copy, never by dereferencing the device
  // pointer from the CPU one byte at a time. The staging buffer is capped at
  // kStagingBytes regardless of num_entries or entry_bytes.
  bool FillScatterPattern(Scatter* s) {
    static constexpr size_t kStagingBytes = 4 * 1024 * 1024;
    PatternTemplates templates;
    templates.Build(s->entry_bytes);

    const size_t entries_per_batch =
        std::max<size_t>(1, kStagingBytes / s->entry_bytes);
    std::vector<uint8_t> staging(entries_per_batch * s->entry_bytes);

    for (size_t e0 = 0; e0 < s->num_entries; e0 += entries_per_batch) {
      const size_t batch_n = std::min(entries_per_batch, s->num_entries - e0);

      for (size_t i = 0; i < batch_n; ++i) {
        const uint8_t seed = static_cast<uint8_t>(e0 + i);
        std::memcpy(staging.data() + i * s->entry_bytes, templates.ForSeed(seed),
                    s->entry_bytes);
      }
      if (hsa_memory_copy(s->src_list[e0], staging.data(), batch_n * s->entry_bytes) !=
          HSA_STATUS_SUCCESS)
        return false;

      for (size_t i = 0; i < batch_n; ++i) {
        const uint8_t seed = static_cast<uint8_t>(~(e0 + i));  // poison, not src
        std::memcpy(staging.data() + i * s->entry_bytes, templates.ForSeed(seed),
                    s->entry_bytes);
      }
      if (hsa_memory_copy(s->dst_list[e0], staging.data(), batch_n * s->entry_bytes) !=
          HSA_STATUS_SUCCESS)
        return false;
    }
    return true;
  }

  // Reads dst back through the same bounded staging buffer and checks every
  // entry against its expected src pattern.
  void VerifyScatterCopied(const Scatter& s) {
    static constexpr size_t kStagingBytes = 4 * 1024 * 1024;
    PatternTemplates templates;
    templates.Build(s.entry_bytes);

    const size_t entries_per_batch = std::max<size_t>(1, kStagingBytes / s.entry_bytes);
    std::vector<uint8_t> staging(entries_per_batch * s.entry_bytes);
    size_t mismatches = 0;

    for (size_t e0 = 0; e0 < s.num_entries; e0 += entries_per_batch) {
      const size_t batch_n = std::min(entries_per_batch, s.num_entries - e0);
      ASSERT_EQ(HSA_STATUS_SUCCESS,
               hsa_memory_copy(staging.data(), s.dst_list[e0], batch_n * s.entry_bytes));

      for (size_t i = 0; i < batch_n; ++i) {
        const size_t e = e0 + i;
        const uint8_t seed = static_cast<uint8_t>(e);
        size_t bad_offset = 0;
        if (!VerifyAgainstTemplate(staging.data() + i * s.entry_bytes, templates.ForSeed(seed),
                                   s.entry_bytes, &bad_offset)) {
          if (mismatches == 0)
            ADD_FAILURE() << "entry " << e << " first mismatch at offset " << bad_offset;
          ++mismatches;
        }
      }
    }
    EXPECT_EQ(0u, mismatches) << mismatches << " of " << s.num_entries << " entries miscopied";
  }

  // Submits a LINEAR multi-entry v2 op over the scatter and returns the
  // submission status. On HSA_STATUS_SUCCESS, waits for completion.
  hsa_status_t RunLinearMulti(Scatter* s, size_t* fail_index) {
    hsa_signal_t signal;
    EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_create(1, 0, nullptr, &signal));

    hsa_amd_memory_copy_op_v2_t op;
    std::memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_V2_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
    op.num_entries = s->num_entries;
    op.completion_signal = signal;
    op.src_list = s->src_list.data();
    op.src_agent = gpu_agent_;
    op.dst_agent_list = s->dst_agents.data();
    op.dst_list = s->dst_list.data();
    op.size_list = s->size_list.data();
    op.reserved0 = 0;

    const hsa_status_t status =
        hsa_amd_memory_async_batch_copy_v2(&op, 1, 0, nullptr, fail_index);

    if (status == HSA_STATUS_SUCCESS) {
      const hsa_signal_value_t remaining = hsa_signal_wait_scacquire(
          signal, HSA_SIGNAL_CONDITION_EQ, 0, TimeoutTicksFor(s->num_entries * s->entry_bytes),
          HSA_WAIT_STATE_BLOCKED);
      EXPECT_EQ(0, remaining) << "batch did not complete within the timeout";
    }

    hsa_signal_destroy(signal);
    return status;
  }

  hsa_agent_t gpu_agent_{0};
  hsa_amd_memory_pool_t gpu_pool_{0};
  bool inited_ = false;
};

// Regression guard: a LINEAR multi-entry batch small enough to fit one SDMA
// ring reservation must still complete and verify, unchanged by raising
// HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES. This is the dominant regression risk
// named in AILIROCR-626's acceptance criteria.
TEST_F(BatchCopyV2Test, TC_BATCHCOPYV2_001_SmallBatchUnaffectedByRaisedCeiling) {
  constexpr size_t kNumEntries = 256;
  constexpr size_t kEntryBytes = 4 * 1024;

  Scatter s;
  ASSERT_TRUE(BuildScatter(kNumEntries, kEntryBytes, &s)) << "allocation failed";
  ASSERT_TRUE(FillScatterPattern(&s)) << "pattern fill failed";

  size_t fail_index = ~size_t{0};
  const hsa_status_t status = RunLinearMulti(&s, &fail_index);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status) << "a small batch must not regress";

  VerifyScatterCopied(s);
}

// 1,048,576 entries at 1 KiB: AILIROCR-626's acceptance-criteria shape.
// Skipped on a measured pool-capacity fact, never on the copy's outcome. The
// entries fan out across the agent's SDMA engines, so a per-engine share
// needs a ring split only where that engine set is small;
// TC_BATCHCOPYV2_003 is the case that forces one by default.
TEST_F(BatchCopyV2Test, TC_BATCHCOPYV2_002_MaxEntries1KiB) {
  constexpr size_t kNumEntries = HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES;
  constexpr size_t kEntryBytes = 1024;
  constexpr size_t kTotalEachSide = kNumEntries * kEntryBytes;  // 1 GiB

  if (!PoolHasRoom(kTotalEachSide)) {
    rocrtst::SkipCurrentTest(
        "device-local pool does not report enough capacity for two 1 GiB buffers; this is a "
        "measured pool-size fact, not an operational failure.");
    return;
  }

  Scatter s;
  ASSERT_TRUE(BuildScatter(kNumEntries, kEntryBytes, &s)) << "allocation failed";
  ASSERT_TRUE(FillScatterPattern(&s)) << "pattern fill failed";

  size_t fail_index = ~size_t{0};
  const hsa_status_t status = RunLinearMulti(&s, &fail_index);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status) << "fail_index=" << fail_index;
  VerifyScatterCopied(s);
}

// 1,048,576 entries at 16 KiB: AILIROCR-626's second acceptance-criteria
// shape, ~32 GiB across both buffers, so it skips unless the device-local
// pool reports at least eight times 16 GiB (128 GiB). 16 KiB entries take the default
// single-engine B2B route, so the whole batch is one engine's share and
// always needs a ring split.
TEST_F(BatchCopyV2Test, TC_BATCHCOPYV2_003_MaxEntries16KiB) {
  constexpr size_t kNumEntries = HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES;
  constexpr size_t kEntryBytes = 16 * 1024;
  constexpr size_t kTotalEachSide = kNumEntries * kEntryBytes;  // 16 GiB

  if (!PoolHasRoom(kTotalEachSide)) {
    rocrtst::SkipCurrentTest(
        "device-local pool does not report enough capacity for two 16 GiB buffers; this is a "
        "measured pool-size fact, not an operational failure.");
    return;
  }

  Scatter s;
  ASSERT_TRUE(BuildScatter(kNumEntries, kEntryBytes, &s)) << "allocation failed";
  ASSERT_TRUE(FillScatterPattern(&s)) << "pattern fill failed";

  size_t fail_index = ~size_t{0};
  const hsa_status_t status = RunLinearMulti(&s, &fail_index);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status) << "fail_index=" << fail_index;
  VerifyScatterCopied(s);
}

// Oversized per-engine share plus a user dep_signal: the runtime's ring-split
// is refused by design whenever dep_signals is non-empty (see hsa_ext_amd.h's
// comment on HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES), so this path must still
// return OUT_OF_RESOURCES. No test for this is added here: computing, from
// only the public API, an entry count guaranteed to overflow one ring
// reservation on whatever SDMA engine count the test happens to run on would
// require the SDMA copy packet's internal dword size (amd_blit_sdma.cpp),
// which this suite has no access to and should not hard-code. This path is
// untested by this change; it is a named gap, not a silent one.
