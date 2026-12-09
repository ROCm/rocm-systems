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

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"
#include "common/common.h"
#include "common/copy_test_context.h"

namespace {

// Fills a buffer with an offset-dependent pattern so a mis-copied entry (not
// just a missed one) is caught.
void FillPattern(void* buffer, size_t size, uint8_t seed) {
  uint8_t* ptr = static_cast<uint8_t*>(buffer);
  for (size_t i = 0; i < size; ++i) ptr[i] = static_cast<uint8_t>((i * 31 + seed) & 0xFF);
}

bool VerifyPattern(const void* buffer, size_t size, uint8_t seed, size_t* first_bad_offset) {
  const uint8_t* ptr = static_cast<const uint8_t*>(buffer);
  for (size_t i = 0; i < size; ++i) {
    if (ptr[i] != static_cast<uint8_t>((i * 31 + seed) & 0xFF)) {
      if (first_bad_offset != nullptr) *first_bad_offset = i;
      return false;
    }
  }
  return true;
}

// WaitTimeoutTicks() / WaitForCompletion() come from common/copy_test_context.h;
// its default timeout is used as-is rather than a locally doubled one, since a
// large batch's completion time is dominated by SDMA bandwidth, not by the
// per-entry dispatch overhead a tighter or looser timeout would compensate for.

}  // namespace

class BatchCopyV2Test : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(ctx_.HasGPUAgent()) << "No GPU agent with a usable pool found";
    std::cout << "  [agent] " << HsaTestContext::AgentName(ctx_.gpu_agent) << " selected from "
              << ctx_.all_gpu_agents.size() << " discovered GPU agent(s)" << std::endl;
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
      if (ctx != nullptr) {
        ctx->Free(src_base);
        ctx->Free(dst_base);
      }
    }
    HsaTestContext* ctx = nullptr;
    void* src_base = nullptr;
    void* dst_base = nullptr;
    std::vector<void*> src_list;
    std::vector<void*> dst_list;
    std::vector<size_t> size_list;
    std::vector<hsa_agent_t> dst_agents;
    size_t entry_bytes = 0;
    size_t num_entries = 0;
  };

  // Returns false (test should SKIP, not fail) if the pool cannot hold two
  // buffers of this size. Gated on the pool's reported capacity, a hardware
  // fact, never on an allocation outcome, per the shared review rule on skip
  // conditions.
  bool PoolHasRoom(size_t total_bytes_each_side) {
    size_t pool_size = 0;
    if (hsa_amd_memory_pool_get_info(ctx_.cpu_pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &pool_size) !=
        HSA_STATUS_SUCCESS) {
      return false;
    }
    // Leave headroom; this pool backs every other allocation in the process.
    return pool_size / 4 >= total_bytes_each_side;
  }

  bool BuildScatter(size_t num_entries, size_t entry_bytes, Scatter* out) {
    out->ctx = &ctx_;
    const size_t total = num_entries * entry_bytes;
    out->src_base = ctx_.AllocateGPUBuffer(total);
    out->dst_base = ctx_.AllocateGPUBuffer(total);
    if (out->src_base == nullptr || out->dst_base == nullptr) return false;

    out->entry_bytes = entry_bytes;
    out->num_entries = num_entries;
    out->src_list.resize(num_entries);
    out->dst_list.resize(num_entries);
    out->size_list.resize(num_entries, entry_bytes);
    out->dst_agents.assign(num_entries, ctx_.gpu_agent);

    uint8_t* src_bytes = static_cast<uint8_t*>(out->src_base);
    uint8_t* dst_bytes = static_cast<uint8_t*>(out->dst_base);
    for (size_t e = 0; e < num_entries; ++e) {
      out->src_list[e] = src_bytes + e * entry_bytes;
      out->dst_list[e] = dst_bytes + e * entry_bytes;
      FillPattern(out->src_list[e], entry_bytes, static_cast<uint8_t>(e));
      FillPattern(out->dst_list[e], entry_bytes, static_cast<uint8_t>(~e));  // poison, not src
    }
    return true;
  }

  // Submits a LINEAR multi-entry v2 op over the scatter and returns the
  // submission status. On HSA_STATUS_SUCCESS, waits for completion and
  // verifies every entry.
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
    op.src_agent = ctx_.gpu_agent;
    op.dst_agent_list = s->dst_agents.data();
    op.dst_list = s->dst_list.data();
    op.size_list = s->size_list.data();
    op.reserved0 = 0;

    const hsa_status_t status =
        hsa_amd_memory_async_batch_copy_v2(&op, 1, 0, nullptr, fail_index);

    if (status == HSA_STATUS_SUCCESS) {
      const hsa_signal_value_t remaining = WaitForCompletion(signal, WaitTimeoutTicks());
      EXPECT_EQ(0, remaining) << "batch did not complete within the timeout";
    }

    hsa_signal_destroy(signal);
    return status;
  }

  HsaTestContext ctx_;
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

  size_t fail_index = ~size_t{0};
  const hsa_status_t status = RunLinearMulti(&s, &fail_index);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status) << "a small batch must not regress";

  for (size_t e = 0; e < kNumEntries; ++e) {
    size_t bad_offset = 0;
    EXPECT_TRUE(VerifyPattern(s.dst_list[e], kEntryBytes, static_cast<uint8_t>(e), &bad_offset))
        << "entry " << e << " first mismatch at offset " << bad_offset;
  }
}

namespace {

// Asserts the whole scatter copied correctly. With the per-engine ring-split
// fix, a no-dep LINEAR multi-entry op always succeeds regardless of entry
// count, so there is no outcome to branch on here any more.
void VerifyScatterCopied(const std::vector<void*>& dst_list, size_t entry_bytes) {
  size_t mismatches = 0;
  for (size_t e = 0; e < dst_list.size(); ++e) {
    size_t bad_offset = 0;
    if (!VerifyPattern(dst_list[e], entry_bytes, static_cast<uint8_t>(e), &bad_offset)) {
      if (mismatches == 0) ADD_FAILURE() << "entry " << e << " first mismatch at offset " << bad_offset;
      ++mismatches;
    }
  }
  EXPECT_EQ(0u, mismatches) << mismatches << " of " << dst_list.size() << " entries miscopied";
}

}  // namespace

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
        "host pool does not report enough capacity for two 1 GiB buffers; this is a measured "
        "pool-size fact, not an operational failure.");
    return;
  }

  Scatter s;
  ASSERT_TRUE(BuildScatter(kNumEntries, kEntryBytes, &s)) << "allocation failed";

  size_t fail_index = ~size_t{0};
  const hsa_status_t status = RunLinearMulti(&s, &fail_index);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status) << "fail_index=" << fail_index;
  VerifyScatterCopied(s.dst_list, kEntryBytes);
}

// 1,048,576 entries at 16 KiB: AILIROCR-626's second acceptance-criteria
// shape, ~32 GiB across both buffers, so it skips unless the host pool
// reports at least four times 16 GiB. 16 KiB entries take the default
// single-engine B2B route, so the whole batch is one engine's share and
// always needs a ring split.
TEST_F(BatchCopyV2Test, TC_BATCHCOPYV2_003_MaxEntries16KiB) {
  constexpr size_t kNumEntries = HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES;
  constexpr size_t kEntryBytes = 16 * 1024;
  constexpr size_t kTotalEachSide = kNumEntries * kEntryBytes;  // 16 GiB

  if (!PoolHasRoom(kTotalEachSide)) {
    rocrtst::SkipCurrentTest(
        "host pool does not report enough capacity for two 16 GiB buffers; this is a measured "
        "pool-size fact, not an operational failure.");
    return;
  }

  Scatter s;
  ASSERT_TRUE(BuildScatter(kNumEntries, kEntryBytes, &s)) << "allocation failed";

  size_t fail_index = ~size_t{0};
  const hsa_status_t status = RunLinearMulti(&s, &fail_index);
  ASSERT_EQ(HSA_STATUS_SUCCESS, status) << "fail_index=" << fail_index;
  VerifyScatterCopied(s.dst_list, kEntryBytes);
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

