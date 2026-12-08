/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// How many KernelCh events a collective is expected to deliver. RCCL's nChannels descriptor field
// is uint8_t while its MAXCHANNELS is at least 256, so the field's top value means "that many or
// more" and must not be used as an exact child count: inspector_plugin.cc completes a collective
// when its completed children equal the count it started and the count it expects, and a count
// below reality either never completes the record or completes it while a channel is still to come.

#include <gtest/gtest.h>

#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

#include "inspector.h"
#include "inspector_event_pool.h"

namespace {
struct LoggedMessage {
  ncclDebugLogLevel level;
  std::string text;
};
std::vector<LoggedMessage> g_logged;

bool LoggedAt(ncclDebugLogLevel level, const char* needle) {
  for (const auto& m : g_logged)
    if (m.level == level && m.text.find(needle) != std::string::npos) return true;
  return false;
}
bool LoggedContains(const char* needle) {
  for (const auto& m : g_logged)
    if (m.text.find(needle) != std::string::npos) return true;
  return false;
}
}  // namespace

// The pool logs through the plugin's logger; capture it so the teardown report can be asserted.
static void testLogFn(ncclDebugLogLevel level, unsigned long, const char*, int, const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  g_logged.push_back({level, buf});
}
ncclDebugLogger_t logFn = testLogFn;

namespace {

// inspector_plugin.cc:642: the condition that completes a collective and drops its kernel
// reference. Replays one collective's channel events and reports when it fires.
struct CollCompletion {
  uint32_t expected;
  uint32_t started = 0;
  uint32_t completed = 0;
  int completions = 0;
  uint32_t completedAtFire = 0;

  explicit CollCompletion(uint32_t reported) : expected(inspectorChannelsToExpect(reported)) {}

  void ChannelStart() { started++; }
  void ChannelStop() {
    completed++;
    if (completed == started && completed == expected) {
      completions++;
      completedAtFire = completed;
    }
  }
};

TEST(InspectorChannelsToExpect, PassesThroughEveryCountTheFieldHolds) {
  EXPECT_EQ(inspectorChannelsToExpect(1u), 1u);
  EXPECT_EQ(inspectorChannelsToExpect(64u), 64u);
  EXPECT_EQ(inspectorChannelsToExpect(DESCR_NCHANNELS_CAP - 1), DESCR_NCHANNELS_CAP - 1);
}

// The Addon sentinel: no KernelCh children at all, so the reported 0 is exact.
TEST(InspectorChannelsToExpect, KeepsTheAddonSentinelExact) {
  EXPECT_EQ(inspectorChannelsToExpect(0u), 0u);
}

TEST(InspectorChannelsToExpect, ReadsTheCapAsALowerBound) {
  EXPECT_EQ(inspectorChannelsToExpect(DESCR_NCHANNELS_CAP), uint32_t(MAX_CHANNELS));
}

TEST(InspectorCollCompletion, CollectiveOnEveryChannel_CompletesOnItsLastChannel) {
  CollCompletion coll(DESCR_NCHANNELS_CAP);  // what a 256-channel collective reports
  for (uint32_t ch = 0; ch < MAX_CHANNELS; ch++) coll.ChannelStart();
  for (uint32_t ch = 0; ch < MAX_CHANNELS; ch++) {
    coll.ChannelStop();
    EXPECT_EQ(coll.completions, ch + 1 == MAX_CHANNELS ? 1 : 0) << "channel " << ch;
  }
  EXPECT_EQ(coll.completedAtFire, uint32_t(MAX_CHANNELS));
}

// The profiler thread starts and stops one channel's event before moving to the next whenever the
// device has published both of its counters, so the children seen so far are no completion test.
TEST(InspectorCollCompletion, CollectiveOnEveryChannel_InterleavedChannels_CompletesOnTheLastOne) {
  CollCompletion coll(DESCR_NCHANNELS_CAP);
  for (uint32_t ch = 0; ch < MAX_CHANNELS; ch++) {
    coll.ChannelStart();
    coll.ChannelStop();
    EXPECT_EQ(coll.completions, ch + 1 == MAX_CHANNELS ? 1 : 0) << "channel " << ch;
  }
  EXPECT_EQ(coll.completedAtFire, uint32_t(MAX_CHANNELS));
}

TEST(InspectorCollCompletion, CollectiveBelowTheCap_CompletesOnItsLastChannel) {
  CollCompletion coll(8);
  for (uint32_t ch = 0; ch < 8; ch++) coll.ChannelStart();
  for (uint32_t ch = 0; ch < 8; ch++) coll.ChannelStop();
  EXPECT_EQ(coll.completions, 1);
  EXPECT_EQ(coll.completedAtFire, 8u);
}

// The cost of reading the cap as a lower bound: a collective on exactly that many channels cannot
// be told from a larger one, so it never completes and its record waits for teardown.
TEST(InspectorCollCompletion, CollectiveExactlyAtTheCap_DoesNotComplete) {
  CollCompletion coll(DESCR_NCHANNELS_CAP);
  for (uint32_t ch = 0; ch < DESCR_NCHANNELS_CAP; ch++) coll.ChannelStart();
  for (uint32_t ch = 0; ch < DESCR_NCHANNELS_CAP; ch++) coll.ChannelStop();
  EXPECT_EQ(coll.completions, 0);
}

// Those records are the ones the run never sees in the output, so teardown has to account for them.
class InspectorHeldRecords : public ::testing::Test {
 protected:
  void SetUp() override {
    g_logged.clear();
    ASSERT_EQ(inspectorEventPoolInit(8, 8, 8), inspectorSuccess);
  }
  void TearDown() override { g_logged.clear(); }

  // One collective that advertised `reported` channels, through the same call
  // inspectorPluginCollInfoInit() makes, so dropping it there fails these tests.
  struct inspectorCollInfo* StartColl(uint32_t reported) {
    struct inspectorCollInfo* coll = inspectorEventPoolAllocColl();
    if (coll == nullptr) return nullptr;
    inspectorCollInfoSetChannels(coll, reported);
    return coll;
  }
};

// ATTN, not WARN: nothing failed, and a WARN would also replace what ncclGetLastError() reports.
TEST_F(InspectorHeldRecords, TeardownReportsTheRecordsItStillHolds) {
  for (int i = 0; i < 3; i++) ASSERT_NE(StartColl(DESCR_NCHANNELS_CAP), nullptr);
  ASSERT_EQ(inspectorEventPoolFinalize(), inspectorSuccess);
  EXPECT_TRUE(LoggedAt(NCCL_LOG_ATTN, "3 collective(s) were not reported"))
      << "teardown must account for the records whose channel count was only a lower bound";
  EXPECT_FALSE(LoggedAt(NCCL_LOG_WARN, "were not reported"));
}

TEST_F(InspectorHeldRecords, TeardownStaysQuietWhenNothingIsHeld) {
  struct inspectorCollInfo* coll = StartColl(8);
  ASSERT_NE(coll, nullptr);
  inspectorEventPoolReleaseColl(coll);
  ASSERT_EQ(inspectorEventPoolFinalize(), inspectorSuccess);
  EXPECT_FALSE(LoggedContains("were not reported"));
}

// A held record that is released after all — on comm teardown, say — is no longer held.
TEST_F(InspectorHeldRecords, ReleasingAHeldRecordTakesItOutOfTheCount) {
  struct inspectorCollInfo* held = StartColl(DESCR_NCHANNELS_CAP);
  struct inspectorCollInfo* released = StartColl(DESCR_NCHANNELS_CAP);
  ASSERT_NE(held, nullptr);
  ASSERT_NE(released, nullptr);
  inspectorEventPoolReleaseColl(released);
  ASSERT_EQ(inspectorEventPoolFinalize(), inspectorSuccess);
  EXPECT_TRUE(LoggedContains("1 collective(s) were not reported"));
}

}  // namespace
