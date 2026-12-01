// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Host-only unit tests for the real CLR tracker bookkeeping (rocclr/device/rocm/roccopytrace.hpp),
// and a handshake pairing it with the real built-in copy tool (hip_copy_trace.cpp).

#include "test_harness.hpp"

#include "rocclr/device/rocm/roccopytrace.hpp"

#include <rocm/trace/trace.h>

#include <cstdint>
#include <limits>

ROCM_TRACE_DEFINE_PROVIDER(rocm_hip, HIP);

using namespace copytracing_test;
using amd::roc::ClearCopyUse;
using amd::roc::CopyTraceTag;
using amd::roc::SetCopyTimes;
using amd::roc::TagCopyUse;
using amd::roc::TakeCopyComplete;

namespace {
void ExpectTag(const CopyTraceTag& tag, uint64_t tool_data, uint32_t engine, uint32_t flags) {
  EXPECT_EQ(tag.tool_data, tool_data);
  EXPECT_EQ(tag.engine, engine);
  EXPECT_EQ(tag.flags, flags);
}

void ExpectTimes(const hipToolsCopyRecord& rec, uint64_t start, uint64_t end) {
  EXPECT_EQ(rec.start, start);
  EXPECT_EQ(rec.end, end);
}
}  // namespace

CT_TEST(TagCopyUseSetsFieldsAndIncrementsPending) {
  CopyTraceTag tag{};
  uint32_t pending = 0;
  EXPECT_TRUE(
      TagCopyUse(tag, pending, 17ULL, HIP_TOOLS_COPY_ENGINE_SDMA, HIP_TOOLS_COPY_FLAG_PARTIAL));
  ExpectTag(tag, 17, HIP_TOOLS_COPY_ENGINE_SDMA, HIP_TOOLS_COPY_FLAG_PARTIAL);
  EXPECT_EQ(pending, 1u);
}

CT_TEST(TagCopyUseRefusesZeroToolData) {
  CopyTraceTag tag{};
  uint32_t pending = 3;
  EXPECT_FALSE(
      TagCopyUse(tag, pending, 0ULL, HIP_TOOLS_COPY_ENGINE_SDMA, HIP_TOOLS_COPY_FLAG_SHARED));
  ExpectTag(tag, 0, 0, 0);
  EXPECT_EQ(pending, 3u);
}

CT_TEST(TagCopyUseRefusesDoubleTagAndPreservesOriginal) {
  CopyTraceTag tag{};
  uint32_t pending = 0;
  ASSERT_TRUE(TagCopyUse(tag, pending, 101ULL, HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED,
                         HIP_TOOLS_COPY_FLAG_SHARED));
  EXPECT_EQ(pending, 1u);

  // Second tag on the same use must fail, keep original fields, and not bump pending.
  EXPECT_FALSE(TagCopyUse(tag, pending, 202ULL, HIP_TOOLS_COPY_ENGINE_COPY_KERNEL,
                          HIP_TOOLS_COPY_FLAG_PARTIAL));
  ExpectTag(tag, 101, HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED, HIP_TOOLS_COPY_FLAG_SHARED);
  EXPECT_EQ(pending, 1u);
}

CT_TEST(ClearCopyUseRollbackAndIdempotentOnUntagged) {
  CopyTraceTag tag{};
  uint32_t pending = 0;
  // Clearing an untagged signal with pending == 0 must return false and never underflow.
  EXPECT_FALSE(ClearCopyUse(tag, pending));
  EXPECT_EQ(pending, 0u);

  ASSERT_TRUE(
      TagCopyUse(tag, pending, 55ULL, HIP_TOOLS_COPY_ENGINE_SDMA, HIP_TOOLS_COPY_FLAG_PARTIAL));
  EXPECT_EQ(pending, 1u);
  EXPECT_TRUE(ClearCopyUse(tag, pending));
  ExpectTag(tag, 0, 0, 0);
  EXPECT_EQ(pending, 0u);

  EXPECT_FALSE(ClearCopyUse(tag, pending));  // a second clear is a no-op
  EXPECT_EQ(pending, 0u);

  // After rollback, the signal can be tagged cleanly for a subsequent use.
  EXPECT_TRUE(TagCopyUse(tag, pending, 56ULL, HIP_TOOLS_COPY_ENGINE_COPY_KERNEL, 0u));
  EXPECT_EQ(tag.tool_data, 56ULL);
  EXPECT_EQ(pending, 1u);
}

CT_TEST(TakeCopyCompleteMovesTagAndClearsForReuse) {
  CopyTraceTag tag{};
  uint32_t pending = 0;
  ASSERT_TRUE(TagCopyUse(tag, pending, 888ULL, HIP_TOOLS_COPY_ENGINE_COPY_KERNEL,
                         HIP_TOOLS_COPY_FLAG_SHARED));
  EXPECT_EQ(pending, 1u);

  const uint64_t kSigHandle = 0x7F00ABCD1234ULL;
  const hipToolsCopyRecord rec = TakeCopyComplete(tag, pending, kSigHandle);
  EXPECT_EQ(rec.size, sizeof(hipToolsCopyRecord));
  EXPECT_EQ(rec.phase, static_cast<uint32_t>(HIP_TOOLS_COPY_COMPLETE));
  EXPECT_EQ(rec.engine, static_cast<uint32_t>(HIP_TOOLS_COPY_ENGINE_COPY_KERNEL));
  EXPECT_EQ(rec.flags, static_cast<uint32_t>(HIP_TOOLS_COPY_FLAG_SHARED));
  EXPECT_EQ(rec.signal, kSigHandle);
  EXPECT_EQ(rec.tool_data, 888ULL);
  ExpectTimes(rec, 0, 0);

  ExpectTag(tag, 0, 0, 0);  // cleared, and the counter decremented
  EXPECT_EQ(pending, 0u);

  EXPECT_TRUE(TagCopyUse(tag, pending, 889ULL, HIP_TOOLS_COPY_ENGINE_SDMA, 0u));  // reusable
  EXPECT_EQ(pending, 1u);
}

CT_TEST(SetCopyTimesAcceptsValidAndZeroesInvalidIntervals) {
  hipToolsCopyRecord rec = Record(HIP_TOOLS_COPY_COMPLETE, HIP_TOOLS_COPY_ENGINE_SDMA);
  SetCopyTimes(rec, true, 1000ULL, 2500ULL);
  ExpectTimes(rec, 1000, 2500);
  SetCopyTimes(rec, true, 5000ULL, 5000ULL);  // zero duration is valid
  ExpectTimes(rec, 5000, 5000);
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  SetCopyTimes(rec, true, kMax - 10ULL, kMax);
  ExpectTimes(rec, kMax - 10ULL, kMax);

  // valid == false (failed HSA query or GPU-error escape P6) must clear prior times to 0/0
  SetCopyTimes(rec, false, 1000ULL, 2000ULL);
  ExpectTimes(rec, 0, 0);

  // start == 0 with nonzero end, and a reversed interval -> 0/0
  rec.start = 123ULL;
  rec.end = 456ULL;
  SetCopyTimes(rec, true, 0ULL, 9999ULL);
  ExpectTimes(rec, 0, 0);
  rec.start = 123ULL;
  rec.end = 456ULL;
  SetCopyTimes(rec, true, 2000ULL, 1999ULL);
  ExpectTimes(rec, 0, 0);
}

CT_TEST(MultiSignalPendingCounterStaysBalanced) {
  CopyTraceTag slots[4] = {};
  uint32_t pending = 0;
  ASSERT_TRUE(TagCopyUse(slots[0], pending, 1ULL, HIP_TOOLS_COPY_ENGINE_SDMA, 0u));
  ASSERT_TRUE(TagCopyUse(slots[1], pending, 2ULL, HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED,
                         HIP_TOOLS_COPY_FLAG_SHARED));
  ASSERT_TRUE(TagCopyUse(slots[2], pending, 3ULL, HIP_TOOLS_COPY_ENGINE_COPY_KERNEL, 0u));
  EXPECT_EQ(pending, 3u);

  // Double-tag attempt on slot 1 does not perturb pending.
  EXPECT_FALSE(TagCopyUse(slots[1], pending, 99ULL, HIP_TOOLS_COPY_ENGINE_SDMA, 0u));
  EXPECT_EQ(pending, 3u);

  // Slot 2 rolls back (ClearCopyUse); slot 3 was never tagged.
  EXPECT_TRUE(ClearCopyUse(slots[2], pending));
  EXPECT_FALSE(ClearCopyUse(slots[3], pending));
  EXPECT_EQ(pending, 2u);

  // Complete slots 0 and 1 out of order (as in Reclaim / DrainTracedCopies).
  EXPECT_EQ(TakeCopyComplete(slots[1], pending, 0x111ULL).tool_data, 2ULL);
  EXPECT_EQ(pending, 1u);
  EXPECT_EQ(TakeCopyComplete(slots[0], pending, 0x222ULL).tool_data, 1ULL);
  EXPECT_EQ(pending, 0u);
}

CT_TEST(EndToEndTagAndCopyTraceToolHandshake) {
  auto& stub = ResetStub(true, false);
  CopyTraceTag sig_ok{};
  CopyTraceTag sig_rollback{};
  uint32_t pending = 0;
  const hipToolsCopyEntry e = Entry(1, 0, 0, 700, 0x1000, 0x2000, 4096);

  // Unit 1: SUBMIT -> TagCopyUse -> TakeCopyComplete -> SetCopyTimes(valid=false) -> COMPLETE(0/0)
  hipToolsCopyRecord sub1 = Submit(HIP_TOOLS_COPY_ENGINE_SDMA, &e, 1, 0xAA01ULL, 0, 700);
  hip::trace::CopyTraceTool(&sub1);
  ASSERT_NE(sub1.tool_data, 0ULL);
  ASSERT_TRUE(
      TagCopyUse(sig_ok, pending, sub1.tool_data, sub1.engine, HIP_TOOLS_COPY_FLAG_PARTIAL));

  // Unit 2: SUBMIT -> TagCopyUse -> rollback via ClearCopyUse (unpaired submit, pending drops)
  hipToolsCopyRecord sub2 = Submit(HIP_TOOLS_COPY_ENGINE_SDMA, &e, 1, 0xAA02ULL, 0, 700);
  hip::trace::CopyTraceTool(&sub2);
  ASSERT_NE(sub2.tool_data, 0ULL);
  ASSERT_TRUE(TagCopyUse(sig_rollback, pending, sub2.tool_data, sub2.engine, 0u));
  EXPECT_EQ(pending, 2u);
  ASSERT_TRUE(ClearCopyUse(sig_rollback, pending));
  EXPECT_EQ(pending, 1u);

  // Unit 1 completes after GPU-error escape (valid=false -> SetCopyTimes zeroes -> 0/0 emitted)
  hipToolsCopyRecord cmp1 = TakeCopyComplete(sig_ok, pending, sub1.signal);
  SetCopyTimes(cmp1, /*valid=*/false, 500000ULL, 600000ULL);
  hip::trace::CopyTraceTool(&cmp1);
  EXPECT_EQ(pending, 0u);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(Names(events), "sdma_copy_submit,sdma_copy_submit,sdma_copy_complete");
  EXPECT_FIELDS(events[2], {{"copy_id", sub1.tool_data},
                            {"signal", 0xAA01},
                            {"start_ns", 0},
                            {"end_ns", 0},
                            {"flags", HIP_TOOLS_COPY_FLAG_PARTIAL}});
}

CT_TEST_MAIN()
