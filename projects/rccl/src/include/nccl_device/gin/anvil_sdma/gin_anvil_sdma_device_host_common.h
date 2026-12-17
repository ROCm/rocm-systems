/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef _NCCL_DEVICE_GIN_ANVIL_SDMA_DEVICE_HOST_COMMON_H_
#define _NCCL_DEVICE_GIN_ANVIL_SDMA_DEVICE_HOST_COMMON_H_

#include <stddef.h>
#include <stdint.h>

#define NCCL_GIN_ANVIL_SDMA_NET_VERSION 115

/** Must match host plugin and device kernel build; checked on device. */
#define NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC 0xA6E17902u

/** Default SDMA threshold (bytes). Transfers of at most this size use inlined IPC flat stores;
 *  larger transfers use direct Anvil SDMA. */
#define NCCL_GIN_ANVIL_SDMA_THRESHOLD_DEFAULT 128u

/** Default off until SDMA signal VA bind is stable on MI355; opt-in via NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL=1. */
#define NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL_DEFAULT 0u

/** Smallest put split across shared SDMA queues; NCCL_GIN_ANVIL_SDMA_SPLIT_MIN_BYTES, 0 = never split. */
#define NCCL_GIN_ANVIL_SDMA_SPLIT_MIN_BYTES_DEFAULT (4u << 20)

/** sdmaDirty and splitPeers are bitmasks of this many uint64_t words: one bit per (peer, channel)
 *  slot in sdmaDirty, per peer in splitPeers. Device code touches a word only if the communicator's
 *  slots reach it. */
#define NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS 2
#define NCCL_GIN_ANVIL_SDMA_DIRTY_BITS (64 * NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS)

struct ncclGinAnvilSdmaGPUContext {
  uint32_t layoutMagic;  // NCCL_GIN_ANVIL_SDMA_LAYOUT_MAGIC
  void** queueHandles;   // [local_pe * numChannels + ch] SdmaQueueDeviceHandle*
  uint64_t* sdmaDirty;   // GIN-owned dirty bitmask, NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS words
  uint64_t* signals;
  uint64_t* counters;
  uint32_t nSignals;
  uint32_t nCounters;
  uint32_t sdmaThreshold;
  uint32_t fusedSdmaSignal;  // use COPY_LINEAR_WAIT_SIGNAL_MI4 for SignalInc SDMA puts
  int nRanks;
  int rank;
  int numChannels;
  int sdmaChannel;
  int sdmaChannelStride;
  const void* reserved0;  // unused; see NCCL_GIN_ANVIL_SDMA_GPU_CONTEXT_MIN_SIZE
  int reserved1;          // unused
  uintptr_t* signal_remote_addrs;  // [nRanks] peer signal region bases (GDA signal_raddrs pattern)
  uint32_t ipcSignalPeer;          // 1=shader IPC atomic signalPeer, 0=SDMA ATOMIC packet (default)
  const int* splitSlots;           // [splitQueueCount] queueHandles index of each distinct queue
  int splitQueueCount;
  int splitSegments;               // queues one split put spans; <2 = never split
  uint32_t splitMinBytes;          // smallest put that is split; 0 = never split
  uint64_t* splitPeers;            // bit per peer a split put has gone to, NCCL_GIN_ANVIL_SDMA_DIRTY_WORDS words;
                                   // never cleared, nullptr = never split
};

/** Device code built against an older header indexes the context array by that header's size, so the
 *  context must not shrink below the largest earlier layout, or the layoutMagic read of a high context
 *  index runs past the array before the check can reject the kernel. */
#define NCCL_GIN_ANVIL_SDMA_GPU_CONTEXT_MIN_SIZE 144
static_assert(sizeof(ncclGinAnvilSdmaGPUContext) >= NCCL_GIN_ANVIL_SDMA_GPU_CONTEXT_MIN_SIZE,
              "ncclGinAnvilSdmaGPUContext must not shrink; see NCCL_GIN_ANVIL_SDMA_GPU_CONTEXT_MIN_SIZE");

struct ncclGinAnvilSdmaMemHandle {
  uintptr_t baseAddr;     // Symmetric LSA flat VA for this rank
  uintptr_t* remote_vas;  // [nRanks] precomputed peer VAs (GDA remote_vas pattern)
  ptrdiff_t vmmStride;    // LSA VMM stride; O(1) peer VA when non-zero
};

#endif
