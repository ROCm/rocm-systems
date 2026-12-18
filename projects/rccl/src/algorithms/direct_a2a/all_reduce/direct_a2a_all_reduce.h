/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "nccl.h"

#include <cstddef>
#include <cstdint>

struct ncclComm;

constexpr size_t RCCL_DIRECT_A2A_DEFAULT_ONESHOT_THRESHOLD_BYTES = 1ULL << 16;
// Default maximum message size per rank count: the USB4 crossover with the
// standard path. Two ranks stop gaining above 64 KiB, three ranks lose to it
// from 512 KiB, four ranks gain through 16 MiB.
constexpr size_t RCCL_DIRECT_A2A_TWO_RANK_MAX_BYTES = 1ULL << 16;
constexpr size_t RCCL_DIRECT_A2A_THREE_RANK_MAX_BYTES = 1ULL << 17;
constexpr size_t RCCL_DIRECT_A2A_MAX_BYTES = 1ULL << 24;
constexpr int RCCL_DIRECT_A2A_MIN_RANKS = 2;
constexpr int RCCL_DIRECT_A2A_MAX_RANKS = 4;

// Bytes CommInit would allocate for this rank count. Host tests size the
// eligibility fixture from this so documented maxima match production scratch.
size_t rcclDirectA2aAllReduceScratchBytes(int nRanks);

// The settings that decide which path a call takes. Ranks that disagree on them post send/recv that do not match, so
// each rank proposes its own at CommInit and every rank then uses rcclDirectA2aAgree's result (comm->directA2a*).
struct rcclDirectA2aLimits {
  uint64_t maxBytes;     // largest message that takes the path
  uint64_t oneShotBytes; // largest message sent one-shot; equal to maxBytes with two ranks
  int32_t graph;         // also taken under graph capture
  int32_t ready;         // enabled on a gfx1151 rank that allocated its scratch
};

// This rank's proposal for this rank count, from RCCL_DIRECT_A2A_MAX_BYTES, RCCL_DIRECT_A2A_ONESHOT_THRESHOLD and
// RCCL_DIRECT_A2A_GRAPH; ready is 0.
rcclDirectA2aLimits rcclDirectA2aLocalLimits(int nRanks);

// The limits every rank uses: the smallest maximum and one-shot threshold, and graph and ready only if every rank
// has them. Returns false if the proposals differed in anything but ready.
bool rcclDirectA2aAgree(const rcclDirectA2aLimits* proposals, int nRanks, rcclDirectA2aLimits* agreed);

// Element count and offset of two-shot shard `chunk` of a `count`-element
// message. The first count % nRanks shards hold one extra element.
size_t rcclDirectA2aChunkCount(size_t count, int nRanks, int chunk);
size_t rcclDirectA2aChunkOffset(size_t count, int nRanks, int chunk);

// Initialize the per-communicator receive staging buffer when the strictly
// gated gfx1151 direct-A2A path is enabled.
ncclResult_t rcclDirectA2aAllReduceCommInit(struct ncclComm* comm);
ncclResult_t rcclDirectA2aAllReduceCommFini(struct ncclComm* comm);

// Checks hardware/topology, operation and resource requirements. Callers must
// separately reject grouped and graph-captured launches; the implicit launch
// order is rank-local and so already decided in CommInit.
bool rcclDirectA2aAllReduceEligible(struct ncclComm* comm, size_t count, ncclDataType_t datatype, ncclRedOp_t op);

// Two-rank AllReduce uses one-shot through its maximum (64 KiB by default).
// Three and four ranks use one-shot for small messages and two-shot
// ReduceScatter + AllGather up to 128 KiB and 16 MiB by default.
// RCCL_DIRECT_A2A_MAX_BYTES overrides the maximum for every rank count
// (0 disables, capped at 32 MiB). Every rank uses the agreed limits.
ncclResult_t rcclDirectA2aAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                    ncclRedOp_t op, struct ncclComm* comm, cudaStream_t stream);
