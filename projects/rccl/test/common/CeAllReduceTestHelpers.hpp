/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#pragma once

#include <algorithm>
#include <cstring>

#include <hip/hip_runtime.h>

#include "comm.h"
#include "ce_coll.h"
#include "nccl.h"

namespace RcclUnitTesting
{

// Runtime driver-version gate mirroring ncclCeImplemented().
inline bool isCeRuntimeDriverSupported()
{
    int driverVer = 0;
    if(hipDriverGetVersion(&driverVer) != hipSuccess)
        return false;
    return (driverVer >= 71200000) ||
           (driverVer >= 70051831 && driverVer < 70060000);
}

// The AllReduce 2-shot cap without an arch table (256 MiB). The chunk-layout tests also
// use it as the staging size, so it must equal the default staging size.
constexpr size_t kCeArMaxMsgBytesDefault = NCCL_CE_AR_TMPBUF_DEFAULT_BYTES;
static_assert(kCeArMaxMsgBytesDefault == NCCL_CE_AR_STAGING_BYTES,
              "the chunk-layout tests use kCeArMaxMsgBytesDefault as the staging size");

// Per-rank slot capacity for a staging size.
inline size_t ceAllReduceMaxChunkBytes(int nRanks,
                                       size_t stagingBytes = kCeArMaxMsgBytesDefault)
{
    return ncclCeAllReduceMaxChunkBytes(nRanks, stagingBytes);
}

// Minimal ncclComm stand-in for CE AllReduce eligibility unit tests.
struct CeAllReduceMockComm
{
    ncclComm comm{};
    char archNameBuf[64]{};

    CeAllReduceMockComm(const CeAllReduceMockComm&)            = delete;
    CeAllReduceMockComm& operator=(const CeAllReduceMockComm&) = delete;

    CeAllReduceMockComm() { reset(); }

    void reset(const char* archName = nullptr)
    {
        std::memset(&comm, 0, sizeof(comm));
        std::memset(archNameBuf, 0, sizeof(archNameBuf));
        if (archName && *archName) {
            std::strncpy(archNameBuf, archName, sizeof(archNameBuf) - 1);
        }
        comm.archName         = archNameBuf[0] ? archNameBuf : nullptr;
        comm.nNodes           = 1;
        comm.nRanks           = 4;
        comm.rank             = 0;
        comm.symmetricSupport = true;
        comm.config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        // Keep mock LSA state initialized so eligibility does not inspect absent topology.
        comm.devrState.bigSize = 1;
        comm.devrState.lsaTeamSize = comm.nRanks;
        comm.devrState.lsaTeamSelf = comm.rank;
        // The mock has no bootstrap or CFT state: keep ncclSymkInitOnce from building a real
        // dev comm when the selector probes symk (it divides by cftMcSize, then barriers).
        comm.symkState.initialized = true;
    }

    ncclComm* get() { return &comm; }
};

} // namespace RcclUnitTesting

