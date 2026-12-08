/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef _GIN_ANVIL_QUEUE_PLAN_H_
#define _GIN_ANVIL_QUEUE_PLAN_H_

// Which SDMA queues the GIN Anvil factory gives the GPUs on other hosts, and how large puts are
// split once those queues are shared. Pure host code with no Anvil dependency, so
// rccl-UnitTestsGinSdmaPolicy can pin it without a GPU.

#include <algorithm>
#include <cstdint>
#include <map>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Remote-peer queue sets that fit beside the local ones with one queue per engine (ROCr's idle
// queue not counted). Past that, remote GPUs share queues rather than share engines. With the
// engine count unknown (0), every remote GPU gets a set.
inline int ginAnvilRemoteQueueSets(int localQueueSets, int remoteGpus, int numChannels, uint32_t engines) {
  if (engines == 0 || remoteGpus == 0) return remoteGpus;
  const int fit = static_cast<int>(engines) / numChannels - localQueueSets;
  return std::max(1, std::min(remoteGpus, fit));
}

// Places remote GPUs on queue sets for one local GPU. shareOf maps each remote GPU's key to the key
// of the GPU whose queues it uses; it holds the placements earlier creates made whose queues are
// still held, and the call adds this create's. A GPU already placed keeps its queues, so a later
// communicator, in any rank order or over a subset, reuses them. A new GPU, taken in key order,
// gets its own set while the sets stay within ginAnvilRemoteQueueSets, and otherwise joins the set
// carrying the fewest GPUs (smallest key on a tie). Returns the sets this create's GPUs use.
inline int ginAnvilPlanRemoteQueues(std::vector<uint64_t> remoteGpus, int localQueueSets, int numChannels,
                                    uint32_t engines, std::unordered_map<uint64_t, uint64_t>& shareOf) {
  std::sort(remoteGpus.begin(), remoteGpus.end());
  remoteGpus.erase(std::unique(remoteGpus.begin(), remoteGpus.end()), remoteGpus.end());

  std::map<uint64_t, int> gpusPerSet;
  for (const auto& placed : shareOf) ++gpusPerSet[placed.second];
  std::vector<uint64_t> fresh;
  for (uint64_t gpu : remoteGpus) {
    if (shareOf.find(gpu) == shareOf.end()) fresh.push_back(gpu);
  }
  const int sets = ginAnvilRemoteQueueSets(localQueueSets, static_cast<int>(shareOf.size() + fresh.size()),
                                           numChannels, engines);
  for (uint64_t gpu : fresh) {
    if (static_cast<int>(gpusPerSet.size()) < sets) {
      shareOf[gpu] = gpu;
      gpusPerSet[gpu] = 1;
      continue;
    }
    auto least = std::min_element(gpusPerSet.begin(), gpusPerSet.end(),
                                  [](const auto& a, const auto& b) { return a.second < b.second; });
    shareOf[gpu] = least->first;
    ++least->second;
  }

  std::unordered_set<uint64_t> used;
  for (uint64_t gpu : remoteGpus) used.insert(shareOf[gpu]);
  return static_cast<int>(used.size());
}

// Most queues one split put spans. On 4P16G (16 ranks, 12 queues) 3 balances every queue; cutting
// each put into 6 or 12 pieces over those same 3 queues measured slower.
constexpr int kGinAnvilMaxSplitSegments = 4;

// Queues one large put spans: Q / gcd(nRanks, Q) for the Q distinct queues in handles, capped at
// kGinAnvilMaxSplitSegments. slots gets each queue's first index in handles, which is also its dirty bit.
// When Q divides nRanks that is 1, which only balances the queues if each carries nRanks / Q ranks. A
// pod's queues don't: a local GPU's queue carries one rank, a remote set several (9P36G: 4 local queues
// of 1 and 8 sets of 4). Puts then take 2 pieces, which the pool spreads over every queue.
// Returns 1 with slots empty when the queues are already balanced, numChannels != 1, or a slot falls
// past dirtyBits.
inline int ginAnvilPlanSplitPut(const std::vector<const void*>& handles, int nRanks, int numChannels, int dirtyBits,
                                std::vector<int>& slots) {
  slots.clear();
  if (numChannels != 1 || nRanks < 2 || static_cast<int>(handles.size()) < nRanks) return 1;
  std::unordered_map<const void*, int> ranksOn;
  for (int slot = 0; slot < nRanks; ++slot) {
    const void* h = handles[static_cast<size_t>(slot)];
    if (h != nullptr && ranksOn[h]++ == 0) slots.push_back(slot);
  }
  const int queues = static_cast<int>(slots.size());
  int segments = queues > 0 ? std::min(queues / std::gcd(nRanks, queues), kGinAnvilMaxSplitSegments) : 1;
  if (segments < 2 && queues > 1) {
    const auto [fewest, most] = std::minmax_element(ranksOn.begin(), ranksOn.end(),
                                                    [](const auto& a, const auto& b) { return a.second < b.second; });
    if (fewest->second != most->second) segments = 2;
  }
  if (segments < 2 || slots.back() >= dirtyBits) {
    slots.clear();
    return 1;
  }
  return segments;
}

#endif  // _GIN_ANVIL_QUEUE_PLAN_H_
