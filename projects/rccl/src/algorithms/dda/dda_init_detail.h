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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <utility>

#define DDA_IPC_MAXBLOCKS 24
// Default size of the single-node DDA IPC scratch (RCCL_DDA_IPC_BUFFER_SIZE unset): 144 MiB, the largest DDA IPC limit
// in the gfx950 and gfx942 tables (128 MiB) plus the two staging banks at the top.
#define DDA_IPC_BUFFER_SIZE 150994944
static_assert(DDA_IPC_MAXBLOCKS <= dda::common::kIpcEpochMaxBlocks, "every IPC barrier block needs an epoch word");

#define DDA_FABRIC_MAXBLOCKS 256

namespace nccl_dda_detail {

using dda::common::ddaLL128Slices;
using dda::common::kDdaLL128WireBytesPerSlice;
constexpr int kDdaNranks = dda::common::NRANKS;

// The fabric DDA scratch is one allocation split into one region per protocol,
// at the same offsets on every rank. A flag word of one protocol must never hold
// another protocol's data: the LL/LL128 receivers accept a line as soon as its
// flag matches the epoch, so stale Simple, CE or LL128 bytes in an LL flag slot
// could otherwise pass for this epoch's data. Simple and CE-scratch share the
// Simple region. Each size comes from its own CVAR
// (RCCL_DDA_FABRIC_{SIMPLE,LL,LL128}_BUFFER_SIZE); a tier whose message does
// not fit its region fails eligibility and falls back to the next tier.
enum DdaFabricRegion { kDdaRegionSimple = 0, kDdaRegionLL, kDdaRegionLL128, kDdaRegionCount };

// Region granule: keeps every region base 128B-aligned for LL128 lines.
constexpr size_t kDdaFabricRegionAlign = 4096;

// Unused bytes in front of every non-empty region that does not start the allocation. Packed back to back, the default
// sizes start LL at 512 MiB and LL128 at 768 MiB, and on gfx1250 DPX at 8 ranks that costs AllReduce LL two-shot at
// 2 MiB 39.4 us instead of 35.7 and ReduceScatter LL128 at 2 MiB 11.8 us instead of 11.0. Moving either region 2-8 MiB
// off its 64 MiB boundary recovers it; changing only the slot stride does not, so the cost follows where the region
// starts in the allocation.
constexpr size_t kDdaFabricRegionGap = size_t{4} << 20;

struct DdaFabricRegionLayout {
  size_t offset[kDdaRegionCount];
  size_t bytes[kDdaRegionCount]; // rounded up to kDdaFabricRegionAlign; 0 = region (and its tiers) disabled
  size_t total;
};

// Lays the regions out in enum order, kDdaFabricRegionGap apart. A negative request is treated as 0. Sizes whose
// rounding or sum would overflow size_t give an empty layout, so the fabric path is skipped instead of allocating less
// than the regions advertise.
inline DdaFabricRegionLayout ddaFabricRegionLayout(const int64_t (&requested)[kDdaRegionCount]) {
  DdaFabricRegionLayout layout{};
  size_t offset = 0;
  for (int i = 0; i < kDdaRegionCount; ++i) {
    const size_t want = requested[i] > 0 ? (size_t)requested[i] : 0;
    if (want > SIZE_MAX - (kDdaFabricRegionAlign - 1)) {
      return DdaFabricRegionLayout{};
    }
    const size_t bytes = (want + kDdaFabricRegionAlign - 1) / kDdaFabricRegionAlign * kDdaFabricRegionAlign;
    if (bytes > 0 && offset > 0) {
      if (kDdaFabricRegionGap > SIZE_MAX - offset) {
        return DdaFabricRegionLayout{};
      }
      offset += kDdaFabricRegionGap;
    }
    if (bytes > SIZE_MAX - offset) {
      return DdaFabricRegionLayout{};
    }
    layout.offset[i] = offset;
    layout.bytes[i] = bytes;
    offset += bytes;
  }
  layout.total = offset;
  return layout;
}

// IPC scratch top down: staging banks 1 and 0 when banked, then the Simple / CE payload.
constexpr size_t kDdaIpcStagingBankBytes = size_t{8} << 20;  // larger in-kernel staging runs unbanked
static_assert(DDA_IPC_BUFFER_SIZE > 2 * kDdaIpcStagingBankBytes, "the staging banks must leave IPC payload scratch");

// RCCL_DDA_IPC_BUFFER_SIZE: the bytes this rank asks for. Negative (unset) is DDA_IPC_BUFFER_SIZE, 0 turns the DDA IPC
// path off, and any other value is rounded up to kDdaIpcBufferAlign.
constexpr size_t kDdaIpcBufferAlign = 4096;
inline size_t ddaIpcScratchRequestBytes(int64_t param) {
  if (param < 0) return DDA_IPC_BUFFER_SIZE;
  const size_t want = static_cast<size_t>(param);
  return (want + kDdaIpcBufferAlign - 1) / kDdaIpcBufferAlign * kDdaIpcBufferAlign;
}

// The size every rank allocates: the smallest request. Eligibility compares a message with ddaScratchBytes, and the
// staging banks sit at the top of the scratch, so the ranks must agree on it.
inline size_t ddaIpcAgreedScratchBytes(const uint64_t* requests, int nRanks) {
  uint64_t bytes = nRanks > 0 ? requests[0] : 0;
  for (int r = 1; r < nRanks; ++r) bytes = std::min(bytes, requests[r]);
  return static_cast<size_t>(bytes);
}

// Banked scratch needs both staging banks and some payload below them; a smaller scratch runs unbanked.
inline bool ddaIpcScratchFitsBanks(size_t allocBytes) {
  return allocBytes > 2 * kDdaIpcStagingBankBytes;
}

// Device peer table entries: scratch bases, then the bank 0 and bank 1 bases in the top 16 MiB of the scratch.
constexpr int kDdaIpcStagingBankPeerIndex = kDdaNranks;
constexpr int kDdaIpcPeerTableEntries = 3 * kDdaNranks;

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
  size_t scratchAllocBytes = 0;            // the whole IPC scratch, which fini frees
  size_t stagingBankBytes = 0;             // set with stagingBankPeerPtrsDev, which gates banking
  void* stagingBankPeerPtrsDev = nullptr;  // bank 0 then bank 1 peer bases inside ncclComm::ddaPeerPtrsDev; not owned
};

// RCCL_DDA_IPC_BANKED_SCRATCH: unset (-1) follows the arch table, 0 off, any other non-zero value on.
inline bool ddaIpcBankedScratchWanted(int64_t param, bool archDefault) {
  return param == -1 ? archDefault : param != 0;
}

// Simple / CE payload bytes: reserve the staging banks only when every rank agreed to bank.
inline size_t ddaIpcPayloadBytes(size_t allocBytes, bool banked) {
  return allocBytes - (banked ? 2 * kDdaIpcStagingBankBytes : 0);
}

// Base of staging bank 0 or 1, at the top of the scratch.
inline size_t ddaIpcStagingBankOffset(size_t allocBytes, int bank) {
  return ddaIpcPayloadBytes(allocBytes, /*banked=*/true) + static_cast<size_t>(bank) * kDdaIpcStagingBankBytes;
}

// For in-kernel staging only: a copy before the launch cannot read the device-side call count that picks the bank.
inline bool ddaIpcCallBanked(const DdaIpcBarrierState* state, size_t footprintBytes) {
  return state != nullptr && state->stagingBankPeerPtrsDev != nullptr && footprintBytes <= state->stagingBankBytes;
}

// The peer table an in-kernel staged call launches with: the staging bank table when it is banked, else ipcbuffs.
template <typename T>
inline T** ddaIpcStagingTable(const DdaIpcBarrierState* state, T** ipcbuffs, size_t footprintBytes, bool* banked) {
  *banked = ddaIpcCallBanked(state, footprintBytes);
  return *banked ? static_cast<T**>(state->stagingBankPeerPtrsDev) : ipcbuffs;
}

// The init ready gather also carries whether a rank wants banked scratch, so every rank banks or none does.
inline int ddaIpcReadyWord(int ready, bool banked) {
  return ready | (banked ? 1 << 8 : 0);
}

// The lowest ready level, and banked only when every rank wants it.
inline void ddaIpcAgreeReadyWords(const int* words, int nRanks, int* ready, bool* banked) {
  *ready = words[0] & 0xff;
  *banked = true;
  for (int r = 0; r < nRanks; ++r) {
    *ready = std::min(*ready, words[r] & 0xff);
    *banked = *banked && (words[r] >> 8) != 0;
  }
}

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

// IPC Simple grid and block of a func call of totalBytes: the table's ddaIpcGeom rule, else `def`. Every rank derives
// it from the same table and size, so block b pairs with block b of every peer in the barrier.
inline std::pair<dim3, dim3> ddaIpcTunedGeom(const rcclArchThresholds* table, ncclFunc_t func, size_t totalBytes,
                                             std::pair<dim3, dim3> def) {
  const rcclDdaIpcGeomRule* rule = rcclDdaIpcGeomRuleFor(table, func, totalBytes);
  if (rule == nullptr) {
    return def;
  }
  const unsigned blocks = std::min<unsigned>(rule->blocks, static_cast<unsigned>(ddaMaxNBlocksForScratch()));
  const unsigned threads = std::clamp<unsigned>(rule->threads / dda::common::kDdaThreadGranule *
                                                  dda::common::kDdaThreadGranule,
                                                dda::common::kDdaThreadGranule, dda::common::kDdaSimpleThreads);
  return std::make_pair(dim3(blocks), dim3(threads));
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
