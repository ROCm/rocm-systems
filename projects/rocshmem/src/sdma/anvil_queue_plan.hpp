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

#ifndef LIBRARY_SRC_SDMA_ANVIL_QUEUE_PLAN_HPP_
#define LIBRARY_SRC_SDMA_ANVIL_QUEUE_PLAN_HPP_

// Which SDMA queues a GPU gives its pod peers on other hosts, and how a large put is split once
// those queues are shared. Pure host code, so the unit tests can pin it without a GPU. Ported from
// RCCL's gin_anvil_queue_plan.h (#17148, #17213).

#include <algorithm>
#include <cstdint>
#include <map>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "anvil_split.hpp"

namespace sdma_anvil {

// Remote-peer queue sets that fit beside the local ones with one queue per SDMA engine. On MI450
// the MES scheduler places queues round-robin over every engine, whatever engine a queue asks for,
// so past this count two busy queues share an engine, which is far slower than one queue carrying
// two peers. Every remote GPU gets a set of its own when the engine count is unknown (0).
inline int remoteQueueSets(int localQueueSets, int remoteGpus, int numChannels, uint32_t engines) {
  if (engines == 0 || remoteGpus == 0 || numChannels <= 0) return remoteGpus;
  const int fit = static_cast<int>(engines) / numChannels - localQueueSets;
  return std::max(1, std::min(remoteGpus, fit));
}

// Maps each remote GPU key to the key of the GPU whose queues it uses. Keys are taken in sorted
// order, so the plan does not depend on rank order: each gets a set of its own while the sets stay
// within remoteQueueSets, and past that it joins the set carrying the fewest GPUs (smallest key on
// a tie).
inline std::unordered_map<uint64_t, uint64_t> planRemoteQueues(std::vector<uint64_t> remoteGpus,
                                                               int localQueueSets, int numChannels,
                                                               uint32_t engines) {
  std::sort(remoteGpus.begin(), remoteGpus.end());
  remoteGpus.erase(std::unique(remoteGpus.begin(), remoteGpus.end()), remoteGpus.end());
  const int sets = remoteQueueSets(localQueueSets, static_cast<int>(remoteGpus.size()),
                                   numChannels, engines);

  std::unordered_map<uint64_t, uint64_t> queueOf;
  std::map<uint64_t, int> gpusPerSet;
  for (uint64_t gpu : remoteGpus) {
    if (static_cast<int>(gpusPerSet.size()) < sets) {
      queueOf[gpu] = gpu;
      gpusPerSet[gpu] = 1;
      continue;
    }
    auto least = std::min_element(gpusPerSet.begin(), gpusPerSet.end(),
                                  [](const auto& a, const auto& b) { return a.second < b.second; });
    queueOf[gpu] = least->first;
    ++least->second;
  }
  return queueOf;
}

// Pieces one large put is split into: Q / gcd(nRanks, Q) for the Q distinct queues among the
// first nRanks handles, capped at kMaxSplitParts. slots gets each queue's first index in handles.
// When Q divides nRanks that is 1, which only balances the queues if each carries nRanks / Q peers.
// A pod's queues don't: a local GPU's queue carries one peer, a remote set several (6 hosts x 4
// GPUs: 4 local queues of 1, 8 remote sets of 2 or 3). Puts then take 2 pieces, which the pool
// spreads over every queue. Returns 1 with slots empty when the queues are already balanced or
// numChannels != 1.
inline int planSplitPut(const std::vector<const void*>& handles, int nRanks, int numChannels,
                        std::vector<int>& slots) {
  slots.clear();
  if (numChannels != 1 || nRanks < 2 || static_cast<int>(handles.size()) < nRanks) return 1;
  std::unordered_map<const void*, int> peersOn;
  for (int slot = 0; slot < nRanks; ++slot) {
    const void* h = handles[static_cast<size_t>(slot)];
    if (h != nullptr && peersOn[h]++ == 0) slots.push_back(slot);
  }
  const int queues = static_cast<int>(slots.size());
  int parts = queues > 0 ? std::min(queues / std::gcd(nRanks, queues), kMaxSplitParts) : 1;
  if (parts < 2 && queues > 1) {
    const auto [fewest, most] = std::minmax_element(
        peersOn.begin(), peersOn.end(),
        [](const auto& a, const auto& b) { return a.second < b.second; });
    if (fewest->second != most->second) parts = 2;
  }
  if (parts < 2) {
    slots.clear();
    return 1;
  }
  return parts;
}

}  // namespace sdma_anvil

#endif  // LIBRARY_SRC_SDMA_ANVIL_QUEUE_PLAN_HPP_
