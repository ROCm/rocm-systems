/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_CHANNEL_H_
#define NCCL_CHANNEL_H_
#include "comm.h"
#include "utils.h"
#include "param.h"
#include "archinfo.h"

bool rcclUseAinic();
int rcclEffectiveP2pBatchEnable(struct ncclComm* comm);
int rcclP2pTaskParts(struct ncclComm* comm, ncclFunc_t collAPI, int peer);

RCCL_PARAM_DECLARE(
  PxnOptQpUsage); // RCCL_PXN_OPT_QP_USAGE: uses batch stride of comm->maxLocalRanks instead of 1 to reduce QP usage when p2p-batching is disabled

#include <algorithm>

ncclResult_t initChannel(struct ncclComm* comm, int channelid);
ncclResult_t initNvlsChannel(struct ncclComm* comm, int channelId, struct ncclComm* parent, const int* parentSlots);
ncclResult_t initCollnetChannel(struct ncclComm* comm, int channelId, struct ncclComm* parent, bool share);
ncclResult_t freeChannel(struct ncclChannel* channel, int nRanks, int collnetNRanks, int nvlsNRanks,
                         struct ncclComm* comm);

static constexpr size_t ncclMinTrafficPerChannel = 16 << 10; // RCCL: 16K minimum traffic per channel

struct ncclCollChannelLayout {
  size_t countLo;
  size_t countMid;
  size_t countHi;
  size_t cellsLo;
  size_t cellsHi;
  size_t elementsPerCell;
  int channelOffset;
  int nMidChannels;
  int nChannels;
};

int ncclClampChannels(int nChannels, int minChannels, int maxChannels);
int ncclFuncTrafficPerByte(ncclFunc_t func, int nRanks);
size_t ncclCollTrafficPerChannel(size_t trafficBytes, int nChannels);
struct ncclCollChannelLayout ncclComputeCollChannelLayout(size_t count, size_t elementSize, int trafficPerByte,
                                                          size_t trafficPerChannel, size_t currentTraffic,
                                                          int channelId, int maxChannels);

inline uint8_t ncclP2pChannelBaseForRound(struct ncclComm* comm, int p2pRound, int p2pBatchEnable = 0) {
  int base;
  if (comm->nNodes > 1) {
    int nodeDelta = p2pRound / comm->maxLocalRanks;
    int localDelta = p2pRound % comm->maxLocalRanks;
    int fallbackBatch = (!ncclPxnDisable(comm) && rcclParamPxnOptQpUsage() && rcclUseAinic()) ? comm->maxLocalRanks : 1;
    int batchSize = (comm->nNodes > 2 && p2pBatchEnable) ? NCCL_MAX_DEV_WORK_P2P_PER_BATCH : fallbackBatch;
    base = nodeDelta * divUp(comm->maxLocalRanks, batchSize);
    base += localDelta / batchSize;
  } else {
    base = p2pRound;
  }
  return base & 0xff;
}

// True when the single-node MLOPart halving loop in paths.cc shrank the per-peer count.
inline bool rcclP2pHalvedSingleNode(struct ncclComm* comm) {
  return comm->nNodes == 1 && comm->hasMloPart && comm->p2pnChannelsPerPeerBase > comm->p2pnChannelsPerPeer;
}

// Single-node MLOPart gather keeps the unhalved per-peer count. The halving loop in paths.cc sizes
// the many-peers-at-once collectives (alltoall, alltoallv, scatter); gather has one receiver at a
// time, and cutting it to the stride made 64-partition gather fall to 1 part per peer.
// Send/recv are not exempt: a grouped send/recv that does many peers at once (a framework
// all-to-all) takes the same halved count as alltoall, because the number of peers in a group is
// local to each rank and cannot be used to pick the count.
inline bool rcclP2pKeepsUnhalvedParts(struct ncclComm* comm, ncclFunc_t collAPI) {
  return rcclP2pHalvedSingleNode(comm) && collAPI == ncclFuncGather;
}

// Parts (channels per peer) one collective places. The device recovers a part with
// p2pnChannelsPerPeer as the stride, so this only changes how many parts are used.
inline int rcclP2pPartCount(struct ncclComm* comm, ncclFunc_t collAPI) {
  return rcclP2pKeepsUnhalvedParts(comm, collAPI) ? comm->p2pnChannelsPerPeerBase : comm->p2pnChannelsPerPeer;
}

// Multiplier on the round base. Channel = base * stride + part, so scaling the base by
// parts/stride gives each round its own block of parts (gather: round*8 + part).
inline int rcclP2pBaseScale(struct ncclComm* comm, ncclFunc_t collAPI) {
  int stride = comm->p2pnChannelsPerPeer > 0 ? comm->p2pnChannelsPerPeer : 1;
  return rcclP2pPartCount(comm, collAPI) / stride;
}

// Channel base of a round for a given scale (rcclP2pBaseScale). Every place that picks a base
// goes through here so the work, the pre-connect and init agree.
inline uint8_t rcclP2pScaledRoundBase(struct ncclComm* comm, int p2pRound, int p2pBatchEnable, int scale) {
  return (uint8_t)(ncclP2pChannelBaseForRound(comm, p2pRound, p2pBatchEnable) * scale);
}

inline bool rcclP2pBatchEligible(int enabled, ssize_t sendBytes, ssize_t recvBytes, ssize_t threshold) {
  return enabled && sendBytes == recvBytes && sendBytes <= threshold && recvBytes <= threshold;
}

// Fusion size cutoff. A negative threshold, including an explicit
// RCCL_P2P_BATCH_THRESHOLD=-1, means "arch default": the parameter default is
// -1, and the wrapper passes that value through with no separate "was set" bit.
// Arch default is 64 KiB on gfx950 at 16+ nodes, 1 MiB on gfx942, and no cutoff
// elsewhere, so an explicit enable stays fused. On gfx942, fusing multi-MiB
// per-peer rounds loses AllToAll busbw. A non-negative threshold is the cutoff on
// every architecture. The channel map still follows the batching flag, so rounds
// that miss the cutoff share a channel and run one after another.
inline ssize_t rcclP2pBatchCutoff(const char* gcn, int nNodes, ssize_t sendBytes, ssize_t recvBytes,
                                  ssize_t threshold) {
  if (threshold < 0) {
    if (IsArchMatch(gcn, "gfx950") && nNodes >= 16) return 1 << 16; // 64k per-rank message size
    if (IsArchMatch(gcn, "gfx942")) return 1 << 20;                 // 1M per-rank message size
    return std::max(sendBytes, recvBytes);
  } else {
    return threshold;
  }
}

#endif
