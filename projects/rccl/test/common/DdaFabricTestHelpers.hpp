/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#pragma once

#include <cstdint>
#include <cstring>
#include <limits>

#include "comm.h"
#include "algorithms/dda/dda_init_detail.h"
#include "algorithms/dda/fabric/fabric_gpu_barrier.h"

namespace RcclUnitTesting
{

// Minimal ncclComm stand-in for DDA fabric (VMM) eligibility unit tests.
struct DdaFabricMockComm
{
    ncclComm comm{};
    char     bootstrapPlaceholder{0};

    DdaFabricMockComm() { reset(); }

    void reset()
    {
        std::memset(&comm, 0, sizeof(comm));
        comm.bootstrap          = &bootstrapPlaceholder;
        comm.nNodes             = 1;
        comm.nRanks             = 8; // any value in [2, kDdaMaxNranks]
        // Capacity is not under test by default. Individual tests override this
        // with an exact small value when exercising scratch-size rejection.
        comm.ddaScratchBytes    = std::numeric_limits<size_t>::max();
        comm.ddaFabricMaxBlocks = DDA_FABRIC_MAXBLOCKS;
        comm.archName            = const_cast<char*>("gfx1250");
        // Non-null so launcher tests can tell the abort flag was forwarded.
        comm.abortFlagDev       = reinterpret_cast<uint32_t*>(0x6);
        setFabricResourcesPresent(true);
    }

    void setFabricResourcesPresent(bool present)
    {
        if (present)
        {
            comm.ddaFabricMemHandler =
                reinterpret_cast<ncclFabricMemHandler*>(0x1);
            comm.ddaScratch     = reinterpret_cast<void*>(0x2);
            comm.ddaPeerPtrsDev = reinterpret_cast<void*>(0x3);
            comm.ddaFabricBarrierState =
                reinterpret_cast<nccl_dda_detail::DdaFabricBarrierState*>(0x4);
            comm.ddaLLEpochDev = reinterpret_cast<uint32_t*>(0x5);
            comm.ddaLLEpochLen = DDA_FABRIC_MAXBLOCKS;
        }
        else
        {
            comm.ddaFabricMemHandler   = nullptr;
            comm.ddaScratch            = nullptr;
            comm.ddaPeerPtrsDev        = nullptr;
            comm.ddaFabricBarrierState = nullptr;
            comm.ddaLLEpochDev         = nullptr;
            comm.ddaLLEpochLen         = 0;
        }
    }

    // The 8-rank single-node IPC comm (gfx942/gfx950): IPC handler, no fabric budget, 256 epoch cells, Simple scratch
    // below a reserved DenseLL region.
    void setIpcResourcesPresent()
    {
        setFabricResourcesPresent(true);
        comm.ddaFabricMemHandler   = nullptr;
        comm.ddaFabricBarrierState = nullptr;
        comm.ddaIpcMemHandler      = reinterpret_cast<ncclIpcMemHandler*>(0x7);
        comm.ddaFabricMaxBlocks    = 0;
        comm.ddaLLEpochLen         = 256;
        comm.ddaScratchBytes       = DDA_IPC_BUFFER_SIZE - dda::common::kDdaIpcLLRegionBytes -
                                     dda::common::kDdaIpcDenseLLRegionBytes;
        comm.ddaIpcDenseLLBytes    = dda::common::kDdaIpcDenseLLRegionBytes;
        comm.nRanks                = nccl_dda_detail::kDdaNranks;
        comm.nNodes                = 1;
        comm.archName              = const_cast<char*>("gfx950");
    }

    // Peer table entry r of the IPC LL region: ncclDdaIpcCommInit puts the region bases after the scratch bases.
    template <typename T>
    T** ipcLLPeers()
    {
        return reinterpret_cast<T**>(static_cast<void**>(comm.ddaPeerPtrsDev) + nccl_dda_detail::kDdaNranks);
    }

    ncclComm* get() { return &comm; }
};

} // namespace RcclUnitTesting
