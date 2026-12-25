/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#pragma once

#include "comm.h"
#include "transport.h"

#include <cstdlib>

namespace RcclUnitTesting
{

inline bool gdrFlushFlagRequested()
{
    const char* setting = std::getenv("RCCL_IB_GDR_FLUSH_FLAG");
    return setting && std::atoi(setting) != 0;
}

// Call after stream synchronization. A published descriptor proves that a NET
// receive used the flag, rather than merely enabling it on the communicator.
inline bool hasPublishedGdrFlushFlag(ncclComm_t comm)
{
    for(int channel = 0; channel < MAXCHANNELS; ++channel)
    {
        const ncclChannel& ch = comm->channels[channel];
        if(!ch.peers) continue;
        for(int peer = 0; peer < comm->nRanks; ++peer)
        {
            if(!ch.peers[peer]) continue;
            for(int connection = 0; connection < NCCL_MAX_CONNS; ++connection)
            {
                const ncclConnector& recv = ch.peers[peer]->recv[connection];
                if(!recv.connected || recv.transportComm != &netTransport.recv) continue;
                if(!recv.conn.gdrFlushFlag || !recv.conn.gdrFlushSeq) continue;
                for(int slot = 0; slot < NCCL_STEPS; ++slot)
                {
                    if(__atomic_load_n(recv.conn.gdrFlushSeq + slot, __ATOMIC_ACQUIRE) != 0)
                    {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

} // namespace RcclUnitTesting
