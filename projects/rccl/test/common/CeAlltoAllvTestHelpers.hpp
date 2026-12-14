/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_TEST_COMMON_CE_ALLTOALLV_TEST_HELPERS_HPP
#define RCCL_TEST_COMMON_CE_ALLTOALLV_TEST_HELPERS_HPP

#include <cstring>

#include <hip/hip_runtime.h>

#include "alltoallv_meta.h"
#include "comm.h"
#include "nccl.h"

namespace RcclUnitTesting
{

// Runtime driver-version gate mirroring ncclCeImplemented().
inline bool isCeRuntimeDriverSupported()
{
    int driverVer = 0;
    if (hipDriverGetVersion(&driverVer) != hipSuccess)
    {
        return false;
    }
    return (driverVer >= 71200000) ||
           (driverVer >= 70051831 && driverVer < 70060000);
}

// Minimal ncclComm stand-in for CE AlltoAllv eligibility unit tests.
struct CeAlltoAllvMockComm
{
    ncclComm comm{};
    // Non-symmetric windows carry their RMA handle directly; ncclHierCeAvailable requires one on both.
    ncclDevrWindow sendWinStorage{};
    ncclDevrWindow recvWinStorage{};

    CeAlltoAllvMockComm() { reset(); }

    void reset()
    {
        std::memset(&comm, 0, sizeof(comm));
        sendWinStorage.rmaHostWins[0] = &sendWinStorage;
        recvWinStorage.rmaHostWins[0] = &recvWinStorage;
        comm.nNodes            = 1;
        comm.nRanks            = 4;
        comm.rank              = 0;
        comm.symmetricSupport  = true;
        comm.config.CTAPolicy  = NCCL_CTA_POLICY_ZERO;
        // Keep mock LSA state initialized so eligibility does not inspect absent topology.
        comm.devrState.bigSize = 1;
        comm.devrState.lsaTeamSize = comm.nRanks;
        comm.devrState.lsaTeamSelf = comm.rank;
    }

    // Multi-node local-only LSA so ncclHierCeAvailable can pass (bigSize skips CUDA init).
    // Hierarchical CE does not use hierarchicalIntra/Inter sub-comms, so this
    // mock stays at nNodes=2 and does not set hierarchicalCommsInitialized.
    void configureHierEligible(int nNodes = 2, int localRanks = 4)
    {
        comm.nNodes           = nNodes;
        comm.nRanks           = nNodes * localRanks;
        comm.localRanks       = localRanks;
        comm.rank             = 0;
        comm.node             = 0;
        comm.symmetricSupport = true;
        comm.hostRmaSupport   = true;
        // On a multi-clique comm init.cc derives hostRmaSupport from
        // globalRmaProxySupport, and ncclRmaProxyEnabled reads it directly, so
        // setting only hostRmaSupport would describe a comm that cannot exist.
        comm.globalRmaProxySupport = true;
        // init.cc sets globalRmaProxySupport from a nonzero rmaBaseStride; 1 is the
        // cross-NIC (world-connected) case that hierarchical CE AlltoAll requires.
        comm.rmaBaseStride    = 1;
        comm.config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        comm.config.numRmaCtx = 1;
        comm.maxLocalRanks    = localRanks;
        comm.devrState.bigSize = 1;
        comm.devrState.lsaTeamSize = localRanks;
        comm.devrState.lsaTeamSelf = 0;
    }

    ncclComm* get() { return &comm; }
    ncclDevrWindow* sendWin() { return &sendWinStorage; }
    ncclDevrWindow* recvWin() { return &recvWinStorage; }
};

} // namespace RcclUnitTesting

#endif  // RCCL_TEST_COMMON_CE_ALLTOALLV_TEST_HELPERS_HPP
