/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information.
 ************************************************************************/

#pragma once

#include "nccl.h"

#include <cstddef>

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

// Element count and offset of two-shot shard `chunk` of a `count`-element
// message. The first count % nRanks shards hold one extra element.
size_t rcclDirectA2aChunkCount(size_t count, int nRanks, int chunk);
size_t rcclDirectA2aChunkOffset(size_t count, int nRanks, int chunk);

// Initialize the per-communicator receive staging buffer when the strictly
// gated gfx1151 direct-A2A path is enabled.
ncclResult_t rcclDirectA2aAllReduceCommInit(struct ncclComm* comm);
ncclResult_t rcclDirectA2aAllReduceCommFini(struct ncclComm* comm);

// Checks hardware/topology, operation and resource requirements. Callers must
// separately reject grouped, implicit-order and graph-captured launches.
bool rcclDirectA2aAllReduceEligible(struct ncclComm* comm, size_t count, ncclDataType_t datatype, ncclRedOp_t op);

// Two-rank AllReduce uses one-shot through its maximum (64 KiB by default).
// Three and four ranks use one-shot for small messages and two-shot
// ReduceScatter + AllGather up to 128 KiB and 16 MiB by default.
// RCCL_DIRECT_A2A_MAX_BYTES overrides the maximum for every rank count
// (0 disables, capped at 32 MiB).
ncclResult_t rcclDirectA2aAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                    ncclRedOp_t op, struct ncclComm* comm, cudaStream_t stream);
