/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#ifndef RCCL_HIER_SCALE_IN_H_
#define RCCL_HIER_SCALE_IN_H_

#include "comm.h"

// The device layout behind the hierarchical AllGather kernels: the symmetric kernels (sym_kernels.cc) and the DDA
// fabric kernel (algorithms/dda/fabric/fabric_init.cu) both size their groups from it, so it has one owner here.

// Whether two ranks are partitions of one physical device (DPX): same host and the same bus id up to its low nibble.
static inline bool rcclPeersOnSameCard(const struct ncclPeerInfo& a, const struct ncclPeerInfo& b) {
  return a.hostHash == b.hostHash && (a.busId & ~0xfLL) == (b.busId & ~0xfLL);
}

// How many consecutive ranks share a physical device: the ranks must form two or more equal groups of consecutive
// ranks per device, else 0.
static inline int rcclHierScaleInSize(const struct ncclPeerInfo* peerInfo, int nRanks) {
  if (peerInfo == nullptr || nRanks < 2) return 0;

  int size = 1;
  while (size < nRanks && rcclPeersOnSameCard(peerInfo[size], peerInfo[0])) size++;
  if (size < 2 || size == nRanks || nRanks % size != 0) return 0;

  for (int r = 1; r < nRanks; r++) {
    if (rcclPeersOnSameCard(peerInfo[r], peerInfo[r - 1]) != (r % size != 0)) return 0;
  }
  return size;
}

#endif // RCCL_HIER_SCALE_IN_H_
