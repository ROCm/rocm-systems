/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <utility>

#include "algorithms/dda/device/CollCommon.h"
#include "algorithms/dda/device/CollCommon_densell.h"
#include "algorithms/dda/device/CollCommon_ll128.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"
#include "algorithms/dda/ipc/ipc_gpu_barrier.h"

#define DDA_IPC_MAXBLOCKS 24
#define DDA_IPC_BUFFER_SIZE 268435456
static_assert(DDA_IPC_BUFFER_SIZE > dda::common::kDdaIpcLLRegionBytes, "the IPC LL region must leave Simple scratch");
static_assert(DDA_IPC_BUFFER_SIZE % 16 == 0 && dda::common::kDdaIpcLLRegionBytes % 16 == 0,
              "the IPC LL region offset must be a whole number of 16B LL lines");
static_assert(DDA_IPC_BUFFER_SIZE > dda::common::kDdaIpcLLRegionBytes + dda::common::kDdaIpcDenseLLRegionBytes,
              "the IPC LL and DenseLL regions must leave Simple scratch");

#define DDA_FABRIC_MAXBLOCKS 256

namespace nccl_dda_detail {

using dda::common::ddaLL128Slices;
using dda::common::kDdaLL128WireBytesPerSlice;
using dda::common::kDdaLLMaxBytes;
constexpr int kDdaNranks = dda::common::NRANKS;

// IPC scratch top down: the LL region or DenseLL anchor when needed, the active DenseLL region, then Simple / CE payload
// (ncclComm::ddaScratchBytes). Another region carved from this scratch, such as banked Simple staging, must take its
// own interval here too, disjoint from LL and DenseLL, in the payload size, the peer table, the zero fill and fini.
constexpr size_t ddaIpcDenseLLReserveBytes(bool denseLL) {
  return denseLL ? dda::common::kDdaIpcDenseLLRegionBytes : 0;
}

// DenseLL stays below the fixed LL base, so its anchor remains reserved even when regular LL is off.
constexpr size_t ddaIpcPayloadBytes(size_t allocBytes, bool denseLL, bool llReady = true) {
  return allocBytes - ((llReady || denseLL) ? dda::common::kDdaIpcLLRegionBytes : 0) -
         ddaIpcDenseLLReserveBytes(denseLL);
}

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

// Per-comm IPC barrier state stored in ncclComm::ddaIpcBarrierState.
struct DdaIpcBarrierState {
  std::unique_ptr<dda::common::IpcGpuBarrierResources> resources;
  dda::common::IpcGpuBarrier barrierHost;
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

// Grid and block of the IPC Simple kernels for `count` elements of `typeSize` bytes.
inline std::pair<dim3, dim3> ddaIpcSimpleGeom(size_t count, int typeSize) {
  return dda::common::getGridAndBlockDims(count, typeSize, ddaMaxNBlocksForScratch());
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
