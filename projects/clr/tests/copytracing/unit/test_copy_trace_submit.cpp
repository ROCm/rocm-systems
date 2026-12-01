// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// SUBMIT handling of the real built-in copy tool (hip_copy_trace.cpp): capture gating, copy ids,
// event fields, tool chaining, and concurrent callers.

#include "test_harness.hpp"

#include <hip/amd_detail/hip_api_trace.hpp>
#include <rocm/trace/trace.h>

#include <cstdint>
#include <set>
#include <thread>
#include <vector>

using namespace copytracing_test;

CT_TEST(SubmitDisabledEmitsNothingAndLeavesToolDataZero) {
  auto& stub = ResetStub(false, false);
  const hipToolsCopyEntry entry = Entry(1, 0, 0, 1001, 0x1000, 0x2000, 4096);
  for (uint32_t engine : {HIP_TOOLS_COPY_ENGINE_SDMA, HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED,
                          HIP_TOOLS_COPY_ENGINE_COPY_KERNEL}) {
    hipToolsCopyRecord rec = Submit(engine, &entry, 1, 0xCAFEBABEULL);
    hip::trace::CopyTraceTool(&rec);
    EXPECT_EQ(rec.tool_data, 0ULL);
  }
  EXPECT_EQ(stub.SnapshotEvents().size(), 0u);
}

CT_TEST(EngineEventGatingIsIndependent) {
  const hipToolsCopyEntry entry = Entry(3, 0, 1001, 1001, 0x3000, 0x4000, 8192);

  // Only sdma_copy_complete enabled -> copy kernel stays disabled.
  auto& stub = ResetStub(true, false);
  hipToolsCopyRecord rec = Submit(HIP_TOOLS_COPY_ENGINE_COPY_KERNEL, &entry, 1);
  hip::trace::CopyTraceTool(&rec);
  EXPECT_EQ(rec.tool_data, 0ULL);
  EXPECT_EQ(stub.SnapshotEvents().size(), 0u);

  // Only blit_copy_complete enabled -> SDMA and ROCR_SELECTED stay disabled.
  ResetStub(false, true);
  for (uint32_t engine : {HIP_TOOLS_COPY_ENGINE_SDMA, HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED}) {
    rec = Submit(engine, &entry, 1);
    hip::trace::CopyTraceTool(&rec);
    EXPECT_EQ(rec.tool_data, 0ULL);
  }
  EXPECT_EQ(stub.SnapshotEvents().size(), 0u);
}

CT_TEST(SdmaSubmitEnabledAssignsIncreasingIdsAndEmitsFields) {
  auto& stub = ResetStub(true, false);
  const hipToolsCopyEntry e1 = Entry(1, 1, 0, 2001, 0x11110000, 0x22220000, 16384);
  hipToolsCopyRecord r1 = Submit(HIP_TOOLS_COPY_ENGINE_SDMA, &e1, 1, 0xABCDEF0123456789ULL,
                                 HIP_TOOLS_COPY_FLAG_ASYNC, 2001);
  hip::trace::CopyTraceTool(&r1);
  ASSERT_NE(r1.tool_data, 0ULL);

  // Second submit with ROCR_SELECTED also maps to sdma_copy_submit and increments copy_id.
  const hipToolsCopyEntry e2 = Entry(2, 2, 2001, 0, 0x33330000, 0x44440000, 65536);
  hipToolsCopyRecord r2 =
      Submit(HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED, &e2, 1, 0x1020304050607080ULL, 0, 2002);
  hip::trace::CopyTraceTool(&r2);
  ASSERT_GT(r2.tool_data, r1.tool_data);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(Names(events), "sdma_copy_submit,sdma_copy_submit");
  EXPECT_EQ(events[0].provider, "rocm_hip");
  EXPECT_EQ(events[0].level, static_cast<uint8_t>(ROCM_TRACE_LEVEL_INFORMATION));
  EXPECT_EQ(events[0].keyword, ROCM_TRACE_KW_COPY_TIME);
  EXPECT_FIELDS(events[0], {{"copy_id", r1.tool_data},
                            {"op_index", 0},
                            {"op_count", 1},
                            {"signal", r1.signal},
                            {"engine", HIP_TOOLS_COPY_ENGINE_SDMA},
                            {"engine_gpu", 2001},
                            {"direction", 1},
                            {"bytes", 16384},
                            {"src", 0x11110000},
                            {"dst", 0x22220000},
                            {"src_gpu", 0},
                            {"dst_gpu", 2001},
                            {"kind", 1},
                            {"flags", HIP_TOOLS_COPY_FLAG_ASYNC}});
  EXPECT_FIELDS(events[1], {{"copy_id", r2.tool_data},
                            {"engine", HIP_TOOLS_COPY_ENGINE_ROCR_SELECTED},
                            {"engine_gpu", 2002},
                            {"direction", 2},
                            {"bytes", 65536},
                            {"kind", 2}});
}

CT_TEST(BlitSubmitEnabledEmitsBlitCopySubmitWithRingAndPosition) {
  auto& stub = ResetStub(false, true);
  const hipToolsCopyEntry e = Entry(3, 0, 3001, 3001, 0xA0000000, 0xB0000000, 1048576);
  hipToolsCopyRecord rec =
      Submit(HIP_TOOLS_COPY_ENGINE_COPY_KERNEL, &e, 1, 0, HIP_TOOLS_COPY_FLAG_ASYNC, 3001);
  rec.ring_va = 0x7F0012340000ULL;
  rec.position = 4211ULL;
  hip::trace::CopyTraceTool(&rec);
  ASSERT_NE(rec.tool_data, 0ULL);

  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(Names(events), "blit_copy_submit");
  EXPECT_EQ(events[0].provider, "rocm_hip");
  EXPECT_EQ(events[0].level, static_cast<uint8_t>(ROCM_TRACE_LEVEL_INFORMATION));
  EXPECT_EQ(events[0].keyword, ROCM_TRACE_KW_COPY_TIME);
  EXPECT_FIELDS(events[0], {{"copy_id", rec.tool_data},
                            {"op_index", 0},
                            {"op_count", 1},
                            {"engine_gpu", 3001},
                            {"direction", 3},
                            {"bytes", 1048576},
                            {"src", 0xA0000000},
                            {"dst", 0xB0000000},
                            {"src_gpu", 3001},
                            {"dst_gpu", 3001},
                            {"kind", 0},
                            {"flags", HIP_TOOLS_COPY_FLAG_ASYNC},
                            {"ring_va", 0x7F0012340000},
                            {"position", 4211}});
}

namespace {
// A second tool wrapping CopyTraceTool, as the tools table convention describes.
struct ChainState {
  t___hipToolsCopy prev = nullptr;
  uint64_t observed_submit_tool_data = 0;
  uint64_t observed_complete_tool_data = 0;
  uint64_t fallback_id = 0x8000000000000001ULL;
  bool want_capture_when_prev_disabled = false;
};
ChainState g_chain;

void WrappingTool(hipToolsCopyRecord* r) {
  if (g_chain.prev != nullptr) g_chain.prev(r);
  if (r->phase == HIP_TOOLS_COPY_SUBMIT) {
    if (r->tool_data == 0 && g_chain.want_capture_when_prev_disabled) {
      r->tool_data = g_chain.fallback_id++;
    }
    g_chain.observed_submit_tool_data = r->tool_data;
  } else if (r->phase == HIP_TOOLS_COPY_COMPLETE) {
    g_chain.observed_complete_tool_data = r->tool_data;
  }
}
}  // namespace

CT_TEST(ChainedToolPreservesToolDataAndEmitsLttngEvents) {
  HipToolsDispatchTable table{};
  table.size = sizeof(table);
  table.__hipToolsCopy_fn = &hip::trace::CopyTraceTool;
  g_chain = ChainState{};
  g_chain.prev = table.__hipToolsCopy_fn;
  table.__hipToolsCopy_fn = &WrappingTool;
  const hipToolsCopyEntry entry = Entry(1, 0, 0, 1, 0x10, 0x20, 256);

  // Case A: LTTng enabled -> CopyTraceTool sets nonzero tool_data; wrapper preserves it.
  auto& stub = ResetStub(true, false);
  hipToolsCopyRecord sub = Submit(HIP_TOOLS_COPY_ENGINE_SDMA, &entry, 1, 0xAAAAULL);
  table.__hipToolsCopy_fn(&sub);
  ASSERT_NE(sub.tool_data, 0ULL);
  EXPECT_EQ(g_chain.observed_submit_tool_data, sub.tool_data);

  hipToolsCopyRecord cmp = Complete(HIP_TOOLS_COPY_ENGINE_SDMA, sub.tool_data, sub.signal, 0, 0, 0);
  table.__hipToolsCopy_fn(&cmp);
  EXPECT_EQ(g_chain.observed_complete_tool_data, sub.tool_data);
  const auto events = stub.SnapshotEvents();
  ASSERT_EQ(Names(events), "sdma_copy_submit,sdma_copy_complete");
  EXPECT_FIELDS(events[0], {{"copy_id", sub.tool_data}});
  EXPECT_FIELDS(events[1], {{"copy_id", sub.tool_data}});

  // Case B: LTTng disabled -> CopyTraceTool leaves tool_data 0; wrapper may set its own id.
  stub.Reset();
  g_chain.want_capture_when_prev_disabled = true;
  hipToolsCopyRecord sub2 = Submit(HIP_TOOLS_COPY_ENGINE_SDMA, &entry, 1);
  table.__hipToolsCopy_fn(&sub2);
  EXPECT_EQ(sub2.tool_data, 0x8000000000000001ULL);
  EXPECT_EQ(stub.SnapshotEvents().size(), 0u);
}

CT_TEST(ConcurrentSubmitsProduceUniqueNonzeroIds) {
  auto& stub = ResetStub(true, false);
  constexpr int kThreads = 4;
  constexpr int kPerThread = 250;
  std::vector<std::vector<uint64_t>> thread_ids(kThreads);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([t, &thread_ids]() {
      const hipToolsCopyEntry entry = Entry(1, 0, 0, 1, 0x100, 0x200, 64);
      for (int i = 0; i < kPerThread; ++i) {
        hipToolsCopyRecord rec =
            Submit(HIP_TOOLS_COPY_ENGINE_SDMA, &entry, 1, static_cast<uint64_t>(t * 10000 + i));
        hip::trace::CopyTraceTool(&rec);
        thread_ids[t].push_back(rec.tool_data);
      }
    });
  }
  for (auto& th : threads) th.join();

  std::set<uint64_t> unique_ids;
  for (const auto& ids : thread_ids) {
    for (uint64_t id : ids) {
      EXPECT_NE(id, 0ULL);
      unique_ids.insert(id);
    }
  }
  EXPECT_EQ(unique_ids.size(), static_cast<size_t>(kThreads * kPerThread));
  EXPECT_EQ(stub.SnapshotEvents().size(), static_cast<size_t>(kThreads * kPerThread));
}

CT_TEST(BoundaryZeroEntriesAndUnknownPhase) {
  auto& stub = ResetStub(true, false);
  // entry_count == 0 with entries == nullptr must not dereference entries.
  hipToolsCopyRecord empty = Submit(HIP_TOOLS_COPY_ENGINE_SDMA, nullptr, 0);
  hip::trace::CopyTraceTool(&empty);
  EXPECT_NE(empty.tool_data, 0ULL);
  EXPECT_EQ(stub.SnapshotEvents().size(), 0u);

  // Unknown phase must be a no-op.
  hipToolsCopyRecord bogus = Record(99u, HIP_TOOLS_COPY_ENGINE_SDMA);
  hip::trace::CopyTraceTool(&bogus);
  EXPECT_EQ(bogus.tool_data, 0ULL);
  EXPECT_EQ(stub.SnapshotEvents().size(), 0u);
}
