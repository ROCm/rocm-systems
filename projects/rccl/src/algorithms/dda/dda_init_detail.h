/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/device/CollCommon_ll128.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "algorithms/dda/ipc/ipc_gpu_barrier.h"
#include "rccl_arch_thresholds.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>

#define DDA_IPC_MAXBLOCKS 24
#define DDA_IPC_BUFFER_SIZE 268435456

#define DDA_FABRIC_MAXBLOCKS 256

namespace nccl_dda_detail {

using dda::common::ddaLL128Slices;
using dda::common::kDdaLL128WireBytesPerSlice;
using dda::common::kDdaLLMaxBytes;
constexpr int kDdaNranks = dda::common::NRANKS;

// Compute the fabric scratch allocation from the runtime configuration.
// An explicit buffer-size override takes precedence over derived sizing.
//
// The derived size is: max(simpleCap, llFloor, ll128Floor) where:
// - simpleCap: rcclDdaScratchPayloadCap() (max DDA/CE-scratch table/env cap,
//   including graph VMM even when the comm never captures, or the pre-table
//   DDA defaults when the arch table is ignored)
// - llFloor:   2 banks * nRanks * kDdaLLMaxBytes (when LL enabled)
// - ll128Floor: whole slices per rank to carry DDA_LL128_THRESHOLD, 2 banks
//
// simpleCap is the 1:1 payload footprint (VMM Simple, AG CE-Scratch). LL/LL128
// slot arrays can still exceed that at high rank counts, which is why the
// floors remain. Kernel-internal slot caps (kDdaLLArMaxBytes, etc.) may still
// refuse a message even when scratch is large enough.
inline size_t ddaFabricScratchSizing(int nRanks, int64_t overrideBytes, int64_t ddaEnabled, size_t ddaThreshold,
                                     int64_t llEnabled, int64_t ll128Enabled, size_t ll128Threshold = 0) {
  if (overrideBytes >= 0) {
    return overrideBytes > 0 ? (size_t)overrideBytes : 0;
  }

  const size_t simpleCap = ddaEnabled && ddaThreshold > 0 ? ddaThreshold : 0;
  if (simpleCap == 0) {
    return 0;
  }

  if (nRanks < 1) nRanks = 1;

  // LL fixed slot arrays: 2 banks * nRanks * slotMaxBytes.
  const size_t llFloor = llEnabled ? (size_t)2 * nRanks * kDdaLLMaxBytes : 0;

  // LL128 slot arrays sized to carry the LL128 threshold: whole slices per rank,
  // nRanks slots, 2 banks.
  size_t ll128Floor = 0;
  if ((llEnabled || ll128Enabled) && ll128Threshold > 0) {
    const size_t perRank = (ll128Threshold + (size_t)nRanks - 1) / (size_t)nRanks;
    size_t slotSlices = ddaLL128Slices(perRank);
    slotSlices += slotSlices & 1; // even: the two-shot tier halves this slot
    ll128Floor = (size_t)2 * nRanks * slotSlices * (size_t)kDdaLL128WireBytesPerSlice;
  }

  size_t bytes = simpleCap;
  if (llFloor > bytes) bytes = llFloor;
  if (ll128Floor > bytes) bytes = ll128Floor;

  return bytes;
}

// What each rank publishes on the first bootstrap gather of fabric DDA init.
struct DdaFabricInitInfo {
  uint64_t scratchBytes; // 0: this rank cannot set up the fabric path
  int32_t blocksCap;     // this rank's block cap (CU-derived, lowered by RCCL_DDA_FABRIC_MAXBLOCKS)
  int32_t pad;
};

// The block count every rank launches, or 0 if all ranks must fall back.
// A rank forces the fallback if it cannot set up the fabric path, publishes a
// block cap below 1, or sizes its scratch differently from rank 0: peers write
// into each other's scratch at offsets derived from their own size.
// Every rank gets the same gathered infos, so every rank returns the same value.
// *firstBadRank is the first rank that forced the fallback, else -1.
inline int ddaFabricAgreedBlocks(const DdaFabricInitInfo* infos, int nRanks, int* firstBadRank) {
  *firstBadRank = -1;
  int nBlocks = 0;
  for (int r = 0; r < nRanks; ++r) {
    const DdaFabricInitInfo& info = infos[r];
    if (info.scratchBytes == 0 || info.blocksCap < 1 || info.scratchBytes != infos[0].scratchBytes) {
      *firstBadRank = r;
      return 0;
    }
    if (r == 0 || info.blocksCap < nBlocks) nBlocks = info.blocksCap;
  }
  return nBlocks;
}

// Per-comm IPC barrier state stored in ncclComm::ddaIpcBarrierState.
struct DdaIpcBarrierState {
  std::unique_ptr<dda::common::IpcGpuBarrierResources> resources;
  dda::common::IpcGpuBarrier barrierHost;
  // AllReduce grids, resolved at init; the barrier is sized for the widest of them.
  rcclDdaArIpcBlocks arBlocks{};
};

// Per-comm fabric barrier state stored in ncclComm::ddaFabricBarrierState.
struct DdaFabricBarrierState {
  std::unique_ptr<dda::common::FabricGpuBarrierResources> resources;
  dda::common::FabricGpuBarrier barrierHost;
};

inline int ddaMaxNBlocksForScratch() {
  unsigned maxBlocks = DDA_IPC_MAXBLOCKS;
  return static_cast<int>(maxBlocks);
}

/** DDA IPC AllReduce: flat kernel up to this size; tree above (see ddaAllReduceFlatIpc / ddaAllReduceTreeIpc). */
constexpr size_t kDdaFlatTreeThresholdBytes = 1ULL << 18;
// Ceiling for RCCL_DDA_AR_IPC_MAX_BLOCKS.
constexpr unsigned kDdaArIpcMaxBlocksOverrideLimit = 64;

// AllReduce grids for a comm. `overrideBlocks` is RCCL_DDA_AR_IPC_MAX_BLOCKS: -1 (unset) takes the arch table,
// 0 and other negatives leave the table unset, and N > 0 caps both kernels at N on the slice-sized grid.
inline rcclDdaArIpcBlocks ddaArIpcResolveBlocks(const rcclArchThresholds* table, int64_t overrideBlocks) {
  rcclDdaArIpcBlocks blocks{};
  if (overrideBlocks == -1) {
    if (table != nullptr) blocks = table->ddaArIpcBlocks;
  } else if (overrideBlocks > 0) {
    const unsigned cap = overrideBlocks < kDdaArIpcMaxBlocksOverrideLimit ? static_cast<unsigned>(overrideBlocks)
                                                                         : kDdaArIpcMaxBlocksOverrideLimit;
    blocks.flatMaxBlocks = cap;
    blocks.tree[0] = {SIZE_MAX, cap, false};
  }
  return blocks;
}

// Widest grid `blocks` can launch: the largest cap in it.
inline unsigned ddaArIpcMaxGrid(const rcclDdaArIpcBlocks& blocks) {
  unsigned widest = blocks.flatMaxBlocks;
  if (widest == 0) return 0;
  for (const rcclDdaArIpcBlockStep& step : blocks.tree) {
    if (step.maxSliceBytes == 0) break;
    if (step.maxBlocks > widest) widest = step.maxBlocks;
  }
  return widest;
}

// The IPC barrier is shared by every IPC collective, so it must cover the widest grid any of them launches.
inline int ddaIpcBarrierNBlocks(const rcclDdaArIpcBlocks& arBlocks) {
  const int ar = static_cast<int>(ddaArIpcMaxGrid(arBlocks));
  const int other = ddaMaxNBlocksForScratch();
  return ar > other ? ar : other;
}

struct DdaFabricMaxBlocksOverride {
  bool specified = false;
  bool valid = false;
  long requested = 0;
};

inline int ddaFabricMaxNBlocksForScratch(int cuCount, const char* overrideValue,
                                         DdaFabricMaxBlocksOverride* parsedOverride = nullptr) {
  int maxBlocks = cuCount;
  if (maxBlocks < 1) {
    maxBlocks = 1;
  }
  if (maxBlocks > DDA_FABRIC_MAXBLOCKS) {
    maxBlocks = DDA_FABRIC_MAXBLOCKS;
  }

  DdaFabricMaxBlocksOverride parsed;
  if (overrideValue != nullptr && overrideValue[0] != '\0') {
    parsed.specified = true;
    char* endptr = nullptr;
    parsed.requested = strtol(overrideValue, &endptr, 10);
    // Only apply if the entire string was a valid integer
    if (endptr != overrideValue && *endptr == '\0') {
      parsed.valid = true;
      // Clamp to [1, maxBlocks] while still a long to avoid int overflow
      if (parsed.requested < 1) {
        maxBlocks = 1;
      } else if (parsed.requested < maxBlocks) {
        maxBlocks = static_cast<int>(parsed.requested);
      }
      // requested >= maxBlocks: keep maxBlocks unchanged (override cannot raise)
    }
  }

  if (parsedOverride != nullptr) {
    *parsedOverride = parsed;
  }

  return maxBlocks;
}

constexpr int kDdaLLAgMaxBlocksPerPeer = 8;

// Number of device epoch cells for the LL collectives. it is sized for the larger of the two
// max(AG total blocks, AR total blocks).
inline size_t ddaLLEpochCount(int nRanks, int arMaxBlocks) {
  const size_t ag = (size_t)nRanks * (size_t)kDdaLLAgMaxBlocksPerPeer;
  const size_t ar = (size_t)arMaxBlocks;
  return ag > ar ? ag : ar;
}

} // namespace nccl_dda_detail
