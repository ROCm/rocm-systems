/*
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
*/

#include "loader/codeobj_debug_event.hpp"
#include "codeobj_debug_consumer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

namespace rocr::amd::hsa::loader {
namespace {

constexpr char kUri[] = "memory://test#offset=0&size=128";
constexpr std::array<uint8_t, 128> kElf = {0x7f, 'E', 'L', 'F'};

std::vector<amd_codeobj_debug_event_t> captured_events;
void CaptureEvent(const amd_codeobj_debug_event_t* event) { captured_events.push_back(*event); }

CodeObjectDebugInfo TestInfo() {
  return {0x11, 0x22, 0x33, kUri, kElf.size(), true, 0x1000, 0x700000, 0x4000};
}

amd_codeobj_debug_event_t ValidLoad() {
  amd_codeobj_debug_event_t event;
  InitCodeObjectDebugState(&event, TestInfo(), 42, 7);
  event.flags |= AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF;
  event.elf_address = reinterpret_cast<uintptr_t>(kElf.data());
  return event;
}

TEST(CodeObjectDebugLayout, FixedWidthAndOffsets) {
  static_assert(sizeof(amd_codeobj_debug_event_t) == 128);
  static_assert(offsetof(amd_codeobj_debug_event_t, magic) == 16);
  static_assert(offsetof(amd_codeobj_debug_event_t, sequence) == 32);
  static_assert(offsetof(amd_codeobj_debug_event_t, uri_address) == 72);
  static_assert(offsetof(amd_codeobj_debug_event_t, elf_address) == 88);
  static_assert(offsetof(amd_codeobj_debug_event_t, load_delta) == 104);
  EXPECT_EQ(amd_codeobj_debug_event_validate(nullptr, 0), -1);
}

TEST(CodeObjectDebugValidation, AcceptsLoadPublishAndUnload) {
  auto event = ValidLoad();
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), 0);
  event.kind = AMD_CODEOBJ_DEBUG_EVENT_PUBLISH;
  event.flags &= ~static_cast<uint32_t>(AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF);
  event.elf_address = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), 0);
  event.kind = AMD_CODEOBJ_DEBUG_EVENT_UNLOAD;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), 0);
}

TEST(CodeObjectDebugValidation, RejectsNullTruncatedAndBadIdentity) {
  auto event = ValidLoad();
  for (size_t size : {size_t{0}, size_t{1}, sizeof(event) - 1})
    EXPECT_EQ(amd_codeobj_debug_event_validate(&event, size), -1);
  for (uint32_t size :
       {0u, 1u, uint32_t(sizeof(event) - 1), uint32_t(sizeof(event) + 1), UINT32_MAX}) {
    event.size = size;
    EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  }
  event = ValidLoad();
  event.version++;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.magic = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.reserved = 1;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  for (uint32_t kind : {0u, 4u, UINT32_MAX}) {
    event = ValidLoad();
    event.kind = kind;
    EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  }
  event = ValidLoad();
  event.flags = 4;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.sequence = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.load_id = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.executable_handle = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.loaded_code_object_handle = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
}

TEST(CodeObjectDebugValidation, RejectsBadUriAndElfBounds) {
  auto event = ValidLoad();
  event.uri_address = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.uri_length = AMD_CODEOBJ_DEBUG_MAX_URI_LENGTH + 1;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.uri_address = UINT64_MAX;
  event.uri_length = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.uri_address = 0x1000;
  event.uri_length = AMD_CODEOBJ_DEBUG_MAX_URI_LENGTH;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), 0);
  event = ValidLoad();
  event.uri_address = UINT64_MAX - 1;
  event.uri_length = 4;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.elf_address = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  for (uint64_t size :
       {uint64_t{0}, uint64_t{1}, uint64_t{63}, uint64_t(AMD_CODEOBJ_DEBUG_MAX_ELF_SIZE + 1)}) {
    event = ValidLoad();
    event.elf_size = size;
    EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  }
  event = ValidLoad();
  event.elf_address = UINT64_MAX - 63;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.kind = AMD_CODEOBJ_DEBUG_EVENT_UNLOAD;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.flags &= ~static_cast<uint32_t>(AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF);
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
}

TEST(CodeObjectDebugValidation, RejectsBadLoadRange) {
  auto event = ValidLoad();
  event.load_base = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.load_size = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.load_base = UINT64_MAX - 1;
  event.load_size = 4;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event = ValidLoad();
  event.flags &= ~static_cast<uint32_t>(AMD_CODEOBJ_DEBUG_EVENT_FLAG_LOAD_RANGE);
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), -1);
  event.load_delta = 0;
  event.load_base = 0;
  event.load_size = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), 0);
  event.agent_handle = 0;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), 0);
}


TEST(CodeObjectDebugValidation, CopiedUriRequiresOneTerminator) {
  char uri[] = {'a', 'b', 'c', '\0'};
  EXPECT_TRUE(codeobj_debug_test::CopiedUriValid(uri, 3));
  uri[3] = 'x';
  EXPECT_FALSE(codeobj_debug_test::CopiedUriValid(uri, 3));
  uri[3] = '\0';
  uri[1] = '\0';
  EXPECT_FALSE(codeobj_debug_test::CopiedUriValid(uri, 3));
  uri[0] = '\0';
  EXPECT_TRUE(codeobj_debug_test::CopiedUriValid(uri, 0));
}

TEST(CodeObjectDebugEmission, LoadPublishUnloadPairAndElfLifetime) {
  amd_codeobj_debug_event_t state;
  InitCodeObjectDebugState(&state, TestInfo(), 42, 7);
  EXPECT_EQ(state.magic, AMD_CODEOBJ_DEBUG_EVENT_MAGIC);
  EXPECT_EQ(state.reserved, 0u);
  EXPECT_EQ(state.load_id, 42u);
  EXPECT_EQ(state.elf_address, 0u);
  EXPECT_EQ(state.elf_size, kElf.size());

  captured_events.clear();
  AnnounceCodeObjectLoad(state, kElf.data(), &CaptureEvent);
  AnnounceCodeObjectPublish(state, 43, &CaptureEvent);
  AnnounceCodeObjectUnload(state, 44, &CaptureEvent);
  ASSERT_EQ(captured_events.size(), 3u);
  EXPECT_EQ(captured_events[0].kind, AMD_CODEOBJ_DEBUG_EVENT_LOAD);
  EXPECT_EQ(captured_events[0].elf_address, reinterpret_cast<uintptr_t>(kElf.data()));
  EXPECT_NE(captured_events[0].flags & AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF, 0u);
  EXPECT_EQ(captured_events[1].kind, AMD_CODEOBJ_DEBUG_EVENT_PUBLISH);
  EXPECT_EQ(captured_events[2].kind, AMD_CODEOBJ_DEBUG_EVENT_UNLOAD);
  for (size_t i = 1; i < captured_events.size(); ++i) {
    EXPECT_EQ(captured_events[i].load_id, state.load_id);
    EXPECT_EQ(captured_events[i].elf_address, 0u);
    EXPECT_EQ(captured_events[i].flags & AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF, 0u);
  }
  for (const auto& event : captured_events)
    EXPECT_EQ(amd_codeobj_debug_event_validate(&event, sizeof(event)), 0);
  EXPECT_EQ(state.kind, AMD_CODEOBJ_DEBUG_EVENT_LOAD);
  EXPECT_EQ(state.sequence, 7u);
}


TEST(CodeObjectDebugConsumer, AttachRequiresArmedMarkerAndConsistentAllStop) {
  codeobj_debug_test::Consumer consumer;
  EXPECT_EQ(consumer.BeginAttach(true, false, true, false),
            codeobj_debug_test::AttachResult::kRetry);
  EXPECT_EQ(consumer.BeginAttach(true, true, false, false),
            codeobj_debug_test::AttachResult::kRetry);
  EXPECT_EQ(consumer.BeginAttach(true, true, true, true), codeobj_debug_test::AttachResult::kRetry);
  EXPECT_EQ(consumer.BeginAttach(true, true, true, false),
            codeobj_debug_test::AttachResult::kComplete);
}

TEST(CodeObjectDebugConsumer, LoadBeforeAttachPublishAfterUpserts) {
  auto event = ValidLoad();
  codeobj_debug_test::Consumer consumer;
  ASSERT_TRUE(consumer.OnEvent(event));
  ASSERT_EQ(consumer.BeginAttach(true, true, true, false),
            codeobj_debug_test::AttachResult::kComplete);
  event.kind = AMD_CODEOBJ_DEBUG_EVENT_PUBLISH;
  event.elf_address = 0;
  event.flags &= ~static_cast<uint32_t>(AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF);
  ASSERT_TRUE(consumer.OnEvent(event));
  EXPECT_TRUE(consumer.Published(event.load_id));
  EXPECT_TRUE(consumer.OnEvent(event));  // Duplicate PUBLISH reconciliation is idempotent.
  EXPECT_TRUE(consumer.AddBaseline(event));
}

TEST(CodeObjectDebugConsumer, UnknownUnloadAndProtocolGapInvalidate) {
  auto event = ValidLoad();
  event.kind = AMD_CODEOBJ_DEBUG_EVENT_UNLOAD;
  event.elf_address = 0;
  event.flags &= ~static_cast<uint32_t>(AMD_CODEOBJ_DEBUG_EVENT_FLAG_ELF);
  codeobj_debug_test::Consumer consumer;
  EXPECT_FALSE(consumer.OnEvent(event));
  EXPECT_TRUE(consumer.gap());

  codeobj_debug_test::Consumer gap_consumer;
  captured_events.clear();
  AnnounceCodeObjectGap(1, &CaptureEvent);
  ASSERT_EQ(captured_events.size(), 1u);
  const auto& gap = captured_events.front();
  EXPECT_EQ(amd_codeobj_debug_event_validate(&gap, sizeof(gap)), 0);
  auto malformed_gap = gap;
  malformed_gap.uri_address = 1;
  EXPECT_EQ(amd_codeobj_debug_event_validate(&malformed_gap, sizeof(malformed_gap)), -1);
  EXPECT_FALSE(gap_consumer.OnEvent(gap));
  EXPECT_TRUE(gap_consumer.gap());
}

TEST(CodeObjectDebugIds, AtomicUniqueExhaustionAndSequenceWrap) {
  std::atomic<uint64_t> counter{std::numeric_limits<uint64_t>::max() - 1};
  EXPECT_EQ(NextCodeObjectDebugId(counter), std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(NextCodeObjectDebugId(counter), 0u);
  EXPECT_EQ(NextCodeObjectDebugId(counter), 0u);
  std::atomic<uint64_t> sequence{std::numeric_limits<uint64_t>::max()};
  EXPECT_EQ(NextCodeObjectDebugSequence(sequence), 1u);

  counter = 0;
  std::array<std::vector<uint64_t>, 4> ids;
  std::array<std::thread, 4> threads;
  for (size_t i = 0; i < threads.size(); ++i) {
    threads[i] = std::thread([&counter, &ids, i] {
      for (int n = 0; n < 1000; ++n) ids[i].push_back(NextCodeObjectDebugId(counter));
    });
  }
  for (auto& thread : threads) thread.join();
  std::vector<uint64_t> all;
  for (const auto& thread_ids : ids) all.insert(all.end(), thread_ids.begin(), thread_ids.end());
  std::sort(all.begin(), all.end());
  EXPECT_EQ(all.size(), 4000u);
  EXPECT_EQ(std::adjacent_find(all.begin(), all.end()), all.end());
  EXPECT_EQ(all.front(), 1u);

  counter = std::numeric_limits<uint64_t>::max() - 2;
  for (size_t i = 0; i < threads.size(); ++i) {
    ids[i].clear();
    threads[i] =
        std::thread([&counter, &ids, i] { ids[i].push_back(NextCodeObjectDebugId(counter)); });
  }
  for (auto& thread : threads) thread.join();
  all.clear();
  for (const auto& thread_ids : ids) all.insert(all.end(), thread_ids.begin(), thread_ids.end());
  std::sort(all.begin(), all.end());
  ASSERT_EQ(all.size(), 4u);
  EXPECT_EQ(all[0], 0u);
  EXPECT_EQ(all[1], 0u);
  EXPECT_EQ(all[2], std::numeric_limits<uint64_t>::max() - 1);
  EXPECT_EQ(all[3], std::numeric_limits<uint64_t>::max());
}

}  // namespace
}  // namespace rocr::amd::hsa::loader
