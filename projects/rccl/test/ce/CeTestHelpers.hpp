/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Shared CE test utilities – include in CeMPITests.cpp and CeInternalMPITests.cpp.

#ifndef CE_TEST_HELPERS_HPP
#define CE_TEST_HELPERS_HPP

#ifdef MPI_TESTS_ENABLED

#include "DeviceBufferHelpers.hpp"
#include "MPIHelpers.hpp"

#include <comm.h>
#include <dev_runtime.h>
#include <rma/rma_proxy.h>

#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstring>
#include <string>

// Returns true when compiled with CE batch API support (CE_BATCH_ASYNC_SUPPORTED).
// Gated at build time via check_symbol_exists(hipMemcpyBatchAsync); no runtime query needed.
inline constexpr bool isCeDriverSupported()
{
#ifdef CE_BATCH_ASYNC_SUPPORTED
    return true;
#else
    return false;
#endif
}

// Runtime driver-version gate mirroring ncclCeImplemented(): ROCm 7.12+ (>= 71200000) or the 7.0.2.x backport range [70051831, 70060000).
inline bool isCeRuntimeDriverSupported()
{
    int driverVer = 0;
    if(hipDriverGetVersion(&driverVer) != hipSuccess)
        return false;
    return (driverVer >= 71200000) ||
           (driverVer >= 70051831 && driverVer < 70060000);
}

// Full CE dispatch gate

// Returns true when all prerequisites for CE dispatch are satisfied:
//   1. Binary compiled with CE batch API support (CE_BATCH_ASYNC_SUPPORTED).
//   2. Running driver in the CE-supported range (matches ncclCeImplemented()).
//   3. NCCL_CTA_POLICY=2          (CE dispatch mode).
//   4. NCCL_LOCAL_REGISTER=0      (explicit buffer registration only).
//   5. NCCL_CUMEM_ENABLE=1        (VMM-backed symmetric memory; default is 0).
//      Without this, comm->symmetricSupport is false and CE is never dispatched.
//      RCCL can still leave it false (cuMem runtime check failed), so once a
//      communicator exists, gate on the overload that takes it.
//
// Use this single check wherever a test needs to decide between asserting the
// CE path or the SM fallback path.
inline bool isCeDispatchConfigured()
{
    // Required values
    constexpr int kCtaPolicyCE     = 2; // NCCL_CTA_POLICY=2      → CE dispatch
    constexpr int kLocalRegisterCE = 0; // NCCL_LOCAL_REGISTER=0  → explicit registration
    constexpr int kCuMemEnable     = 1; // NCCL_CUMEM_ENABLE=1    → symmetric VMM memory
    // NCCL/RCCL compiled-in defaults (returned when the env var is unset)
    constexpr int kCtaPolicyDefault         = 0;  // SM path
    constexpr int kLocalRegisterDefault     = 1;  // implicit registration enabled
    constexpr int kCuMemEnableDefault       = 0;  // VMM/symmetric memory disabled
    return isCeDriverSupported() &&
           isCeRuntimeDriverSupported() &&
           MPIHelpers::getEnvParam("NCCL_CTA_POLICY",           kCtaPolicyDefault)         == kCtaPolicyCE &&
           MPIHelpers::getEnvParam("NCCL_LOCAL_REGISTER",        kLocalRegisterDefault)     == kLocalRegisterCE &&
           MPIHelpers::getEnvParam("NCCL_CUMEM_ENABLE",          kCuMemEnableDefault)       == kCuMemEnable;
}

// Same gate for a live communicator: ncclCeAvailable also requires its symmetric memory support.
inline bool isCeDispatchConfigured(const ncclComm* comm)
{
    return isCeDispatchConfigured() && comm != nullptr && comm->symmetricSupport;
}

// Returns true when CE AlltoAll dispatch is expected (CE prerequisites + RCCL_DDA_ENABLE=0).
inline bool isCeAlltoAllDispatchConfigured()
{
    constexpr int kDdaEnableDefault = 1; // RCCL_DDA_ENABLE defaults on
    constexpr int kDdaDisabled      = 0;
    return isCeDispatchConfigured() &&
           MPIHelpers::getEnvParam("RCCL_DDA_ENABLE", kDdaEnableDefault) == kDdaDisabled;
}

// Returns true when CE AllReduce dispatch is expected (CE prerequisites + RCCL_CE_ALLREDUCE=1).
inline bool isCeAllReduceDispatchConfigured()
{
    constexpr int kCeAllReduceDefault = 0;
    constexpr int kCeAllReduceEnabled = 1;
    return isCeDispatchConfigured() &&
           MPIHelpers::getEnvParam("RCCL_CE_ALLREDUCE", kCeAllReduceDefault) == kCeAllReduceEnabled;
}

// CE AllReduce gate for a live communicator; see isCeDispatchConfigured(const ncclComm*).
inline bool isCeAllReduceDispatchConfigured(const ncclComm* comm)
{
    return isCeDispatchConfigured(comm) && isCeAllReduceDispatchConfigured();
}

// Returns true when CE ReduceScatter dispatch is expected (CE prerequisites +
// RCCL_CE_REDUCESCATTER=1). Requires NCCL_CTA_POLICY=2 via isCeDispatchConfigured.
inline bool isCeReduceScatterDispatchConfigured()
{
    constexpr int kDisabled = 0;
    constexpr int kEnabled  = 1;
    return isCeDispatchConfigured() &&
           MPIHelpers::getEnvParam("RCCL_CE_REDUCESCATTER", kDisabled) == kEnabled;
}

// Comm-level terms of ncclHierCeAvailable; putsToEveryRank is AlltoAll(v)'s world-connectivity term.
inline bool ceHierCommReady(ncclComm* comm, bool putsToEveryRank = false)
{
    return comm != nullptr && comm->nNodes > 1 && !ncclDevrIsOneLsaTeam(comm) &&
           ncclTeamLsa(comm).nRanks >= comm->maxLocalRanks && comm->symmetricSupport && comm->hostRmaSupport &&
           ncclRmaWantInternalCtx(comm) && (!putsToEveryRank || comm->rmaBaseStride == 1);
}

// Batch path prediction helpers

// Mirrors the thresholds from ce_coll.cc (CE_COLL_INTRA_BATCH_SYNC_FREQ /
// CE_COLL_INTRA_BATCH_SYNC_MSG_THRESHOLD).  Kept here so the source file does
// not need to expose internal constants via its header.
static constexpr uint32_t kCeIntraBatchSyncFreq          = 8;
static constexpr uint64_t kCeIntraBatchSyncMsgThreshold  = 512ULL * 1024 * 1024;

// Returns true when the CE batch path will use intraBatchSync, given the
// actual numOps and chunkBytes for a collective.  Mirrors the condition in
// ncclCeLaunchBatchOps() so tests can assert the correct path sub-variant.
inline bool ceExpectIntraBatchSync(size_t numOps, size_t chunkBytes)
{
    return numOps > kCeIntraBatchSyncFreq &&
           chunkBytes * numOps >= kCeIntraBatchSyncMsgThreshold;
}

// Shared buffer helpers

// Fill buf[0..nElem) with float(rank + 1) on the GPU.
// Returns hipSuccess on success; caller should ASSERT_EQ on the result.
inline hipError_t ceFillRankScalarFloat(void* buf, size_t nElem, int rank)
{
    return RCCLTestHelpers::initializeBufferWithPattern<float>(
        buf, nElem, [rank](size_t) { return static_cast<float>(rank + 1); });
}

// True when NCCL logs indicate the CE AllReduce pipeline ran.
// Match the execution INFO lines from ncclCeAllReduce(), not the
// "Skipping CE AllReduce: ..." WARN that rcclUseCeAr2Shot() emits
// when nNodes > 1 (that substring used to fail multi-node EightRanks).
inline bool ceLogShowsAllReducePath(const std::string& log)
{
    return log.find("CE AllReduce: rank") != std::string::npos ||
           log.find("CE AllReduce: Phase") != std::string::npos ||
           log.find("CE 2-shot AllReduce") != std::string::npos;
}

inline bool ceLogShowsReduceScatterPath(const std::string& log)
{
    return log.find("CE ReduceScatter: rank") != std::string::npos;
}

// True when the ReduceScatter INFO line names the expected reducer mode.
// Production emits "reducer=per-chunk" or "reducer=persistent".
inline bool ceLogShowsReduceScatterReducer(const std::string& log, const char* reducer)
{
    return log.find(std::string("reducer=") + reducer) != std::string::npos;
}

// Mirrors ncclCeReduceScatterPerChunkReduce: RCCL_CE_REDUCE_PER_CHUNK alone is
// not enough — production stays on the persistent reducer when totalSteps == 1
// (single-chunk shards). Pass the logged chunksPerShard (or 0 if absent).
inline const char* ceExpectedReduceScatterReducer(size_t chunksPerShard)
{
    // Match production: ncclCeReduceScatterPerChunkReduce requires perChunkParam > 0
    // (so "-1" stays on the persistent reducer).
    const int perChunkParam = MPIHelpers::getEnvParam<int>("RCCL_CE_REDUCE_PER_CHUNK", 0);
    if(perChunkParam > 0 && chunksPerShard > 1)
        return "per-chunk";
    return "persistent";
}

// Largest chunksPerShard reported by the "CE AllReduce: rank ..." INFO line that
// ncclCeAllReduce() emits once per call, or 0 when no such line was logged.
// 1 means the single-shot path ran; >= 2 means the multi-chunk pipeline ran.
inline size_t ceLogChunksPerShard(const std::string& log)
{
    const std::string key  = "chunksPerShard=";
    size_t            best = 0;
    for(size_t p = log.find(key); p != std::string::npos; p = log.find(key, p + key.size()))
    {
        const size_t value =
            static_cast<size_t>(std::strtoull(log.c_str() + p + key.size(), nullptr, 10));
        if(value > best)
            best = value;
    }
    return best;
}

// Round count up to the next multiple of nRanks (CE AR requires count % nRanks == 0).
inline size_t ceAllReduceAlignedCount(size_t count, int nRanks)
{
    if(nRanks <= 0)
        return count;
    const size_t nr = static_cast<size_t>(nRanks);
    if(count % nr == 0)
        return count;
    return count + (nr - (count % nr));
}

// Verify AllGather / AlltoAll output: element at index i must equal
// float(i / elemsPerRank + 1), i.e. each rank's block contains float(rank+1).
// Returns true when all elements match.
inline bool ceVerifyBlockPatternFloat(const void* buf, size_t totalElem, size_t elemsPerRank)
{
    return RCCLTestHelpers::verifyBufferData<float>(
        buf, totalElem,
        [elemsPerRank](size_t i) { return static_cast<float>(i / elemsPerRank + 1); });
}

#endif // MPI_TESTS_ENABLED

#endif // CE_TEST_HELPERS_HPP
