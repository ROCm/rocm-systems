/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// How many KernelCh events a collective is expected to deliver. RCCL's coll.nChannels descriptor
// field is uint8_t while its MAXCHANNELS is at least 256, so a count that does not fit is reported
// as 0, meaning "unknown, wait for your own maximum". An Addon collective also reports 0, with no
// warps, and really does deliver nothing. Only the pair separates the two, and reading either one
// wrongly breaks a record: taken literally, an unknown count releases the record while its
// channels are still arriving; promoted wrongly, an Addon collective is never completed at all.

#include <gtest/gtest.h>

#include <cstdarg>
#include <cstdio>

#include "inspector.h"

namespace {

// inspector_plugin.cc: a collective drops its kernel reference once the channels it expects have
// all reported. Replays one collective's events and reports when that happens.
struct CollCompletion {
  CollCompletion(uint32_t reported, uint32_t nWarps)
      : expected(inspectorCollChannelsToExpect(reported, nWarps)) {}

  uint32_t expected;
  uint32_t completed = 0;
  bool released = false;

  // The extra reference for kernel completion is only taken when channels are expected, so a
  // collective expecting none is complete as soon as it stops.
  void Stop() { if (expected == 0) released = true; }
  void ChannelStopped() {
    EXPECT_FALSE(released) << "a channel event arrived after the record was released";
    if (++completed >= expected) released = true;
  }
};

constexpr uint32_t kWarps = 8;  // any real collective launches at least one warp

}  // namespace

TEST(InspectorNChannelsPairRule, CountThatFitsIsExact) {
  EXPECT_EQ(inspectorCollChannelsToExpect(1, kWarps), 1u);
  EXPECT_EQ(inspectorCollChannelsToExpect(64, kWarps), 64u);
  EXPECT_EQ(inspectorCollChannelsToExpect(254, kWarps), 254u);
}

TEST(InspectorNChannelsPairRule, TopOfTheFieldIsExactNotAFloor) {
  // 255 fits, so it means 255 and nothing else. Treating it as a floor would hold the record of
  // every 255-channel collective until the process exits.
  EXPECT_EQ(inspectorCollChannelsToExpect(255, kWarps), 255u);
}

TEST(InspectorNChannelsPairRule, ZeroWithWarpsIsUnknownAndWaitsForTheMaximum) {
  EXPECT_EQ(inspectorCollChannelsToExpect(0, kWarps), uint32_t(MAX_CHANNELS));
  EXPECT_EQ(inspectorCollChannelsToExpect(0, 1), uint32_t(MAX_CHANNELS));
}

TEST(InspectorNChannelsPairRule, ZeroWithoutWarpsIsTheAddonSentinelAndIsExact) {
  // An Addon collective (DDA, GIN-SDMA) delivers no channel events. Promoting its 0 would leave
  // the record waiting for children that never come.
  EXPECT_EQ(inspectorCollChannelsToExpect(0, 0), 0u);
}

TEST(InspectorCollLifetime, UnknownCountHoldsTheRecordForEveryChannel) {
  CollCompletion coll(0, kWarps);  // a collective on 256 channels, reported as unknown
  coll.Stop();
  for (uint32_t ch = 0; ch < MAX_CHANNELS; ch++) {
    EXPECT_FALSE(coll.released) << "released before channel " << ch;
    coll.ChannelStopped();
  }
  EXPECT_TRUE(coll.released);
}

TEST(InspectorCollLifetime, UnknownCountSurvivesAStopBeforeTheLastChannel) {
  // RCCL stops a collective as soon as its work is enqueued, so the stop lands in the middle of
  // the channel events rather than after them.
  CollCompletion coll(0, kWarps);
  for (uint32_t ch = 0; ch < MAX_CHANNELS - 1; ch++) coll.ChannelStopped();
  coll.Stop();
  EXPECT_FALSE(coll.released);
  coll.ChannelStopped();
  EXPECT_TRUE(coll.released);
}

TEST(InspectorCollLifetime, ExactlyTopOfFieldCompletesAndIsNotHeld) {
  // The regression this pair rule avoids: a 255-channel collective that was read as a floor
  // waited for a 256th event that never arrives, and its record was never completed.
  CollCompletion coll(255, kWarps);
  for (uint32_t ch = 0; ch < 255; ch++) coll.ChannelStopped();
  EXPECT_TRUE(coll.released) << "a 255-channel collective must complete on its 255th channel";
  EXPECT_EQ(coll.completed, 255u);
}

TEST(InspectorCollLifetime, AddonCollectiveCompletesAtStopWithNoChannels) {
  CollCompletion coll(0, 0);
  coll.Stop();
  EXPECT_TRUE(coll.released);
  EXPECT_EQ(coll.expected, 0u);
}
