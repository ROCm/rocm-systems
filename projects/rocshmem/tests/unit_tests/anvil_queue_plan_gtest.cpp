/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#include <map>
#include <set>

#include "gtest/gtest.h"
#include "../src/sdma/anvil_queue_plan.hpp"

using namespace sdma_anvil;

namespace {

constexpr uint32_t kMi450Engines = 12;

std::vector<uint64_t> keys(int n) {
  std::vector<uint64_t> k;
  for (int i = 0; i < n; i++) k.push_back(1000 + 7 * static_cast<uint64_t>(i));
  return k;
}

std::map<uint64_t, int> gpusPerQueue(const std::unordered_map<uint64_t, uint64_t>& plan) {
  std::map<uint64_t, int> count;
  for (const auto& p : plan) ++count[p.second];
  return count;
}

}  // namespace

TEST(AnvilQueuePlan, UnknownEngineCountGivesEveryRemoteGpuItsOwnQueue) {
  const auto plan = planRemoteQueues(keys(12), 4, 1, 0);
  ASSERT_EQ(plan.size(), 12u);
  for (const auto& p : plan) EXPECT_EQ(p.first, p.second);
}

TEST(AnvilQueuePlan, LayoutsThatFitAreUnchanged) {
  // 3 hosts x 4 GPUs: 4 local + 8 remote queues on 12 engines.
  const auto plan3x4 = planRemoteQueues(keys(8), 4, 1, kMi450Engines);
  for (const auto& p : plan3x4) EXPECT_EQ(p.first, p.second);
  // 4 hosts x 3 GPUs: 3 local + 9 remote queues on 12 engines.
  const auto plan4x3 = planRemoteQueues(keys(9), 3, 1, kMi450Engines);
  for (const auto& p : plan4x3) EXPECT_EQ(p.first, p.second);
}

TEST(AnvilQueuePlan, FourHostsOfFourShareRemoteQueuesEvenly) {
  // 4 local + 12 remote would be 16 queues on 12 engines: 8 remote queues, 4 carry two GPUs.
  const auto plan = planRemoteQueues(keys(12), 4, 1, kMi450Engines);
  ASSERT_EQ(plan.size(), 12u);
  const auto count = gpusPerQueue(plan);
  EXPECT_EQ(count.size(), 8u);
  int shared = 0;
  for (const auto& c : count) {
    EXPECT_LE(c.second, 2);
    if (c.second == 2) shared++;
  }
  EXPECT_EQ(shared, 4);
  // A queue is always named by a GPU that owns it.
  for (const auto& p : plan) EXPECT_EQ(plan.at(p.second), p.second);
}

TEST(AnvilQueuePlan, PlanDoesNotDependOnInputOrder) {
  auto forward = keys(12);
  auto reversed = forward;
  std::reverse(reversed.begin(), reversed.end());
  EXPECT_EQ(planRemoteQueues(forward, 4, 1, kMi450Engines),
            planRemoteQueues(reversed, 4, 1, kMi450Engines));
}

TEST(AnvilQueuePlan, ChannelsCountAgainstTheEngines) {
  // 2 channels: 12 engines fit 6 queue sets, 4 of them local, so 2 remote sets.
  const auto plan = planRemoteQueues(keys(4), 4, 2, kMi450Engines);
  EXPECT_EQ(gpusPerQueue(plan).size(), 2u);
}

TEST(AnvilQueuePlan, AtLeastOneRemoteSetWhenLocalQueuesFillTheEngines) {
  EXPECT_EQ(remoteQueueSets(12, 4, 1, kMi450Engines), 1);
  EXPECT_EQ(remoteQueueSets(16, 4, 1, kMi450Engines), 1);
  const auto plan = planRemoteQueues(keys(4), 12, 1, kMi450Engines);
  EXPECT_EQ(gpusPerQueue(plan).size(), 1u);
}

TEST(AnvilQueuePlan, DuplicateKeysArePlacedOnce) {
  std::vector<uint64_t> k = {5, 5, 9};
  const auto plan = planRemoteQueues(k, 0, 1, kMi450Engines);
  EXPECT_EQ(plan.size(), 2u);
}
