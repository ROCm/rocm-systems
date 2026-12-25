/*************************************************************************
 * Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef _NCCL_DEVICE_GIN_ROCSHMEM_DEVICE_HOST_COMMON_GDA_H_
#define _NCCL_DEVICE_GIN_ROCSHMEM_DEVICE_HOST_COMMON_GDA_H_

#include <stdint.h>

#include "gda/queue_pair_provider.hpp"

#define NCCL_GIN_ROCSHMEM_VERSION 101

// Signals normally take an RDMA FETCH_ADD into the peer's signal cell. On NICs that cannot complete one
// (RCCL_GIN_GDA_WRITE_ONLY), each signal is instead nRanks slots, one per sender: a sender keeps its own
// running total per (peer, signal) and RDMA-writes it into its slot, and a signal's value is the sum of its
// slots. The total is taken and its write posted under a per-peer lock, so a slot never goes backwards.
struct ncclGinRocshmemGdaGPUContext {
  rocshmem::QueuePair** qps;        // Array of nRanks QP pointers (GPU-accessible)
  uint64_t* signals;                // GPU-allocated signal array (nSignals, or nSignals * nRanks slots if writeOnly)
  uint64_t* counters;               // GPU-allocated counter array
  uint32_t* signal_rkeys;           // Per-peer rkeys for signal memory
  uintptr_t* signal_raddrs;         // Per-peer remote base addresses for signals
  uint32_t nSignals;
  uint32_t nCounters;
  int nRanks;
  int rank;
  // Write-only signals only (writeOnly != 0):
  uint32_t writeOnly;
  uint64_t* signalSent;             // This rank's running total per (peer, signal): [peer * nSignals + signal]
  uint32_t* signalLocks;            // Per-peer lock held while a total is taken and its write posted
  uint64_t* signalBase;             // Per-signal sum at the last reset, subtracted when the signal is read
};

struct ncclGinRocshmemGdaMemHandle {
  uintptr_t local_va;    // This rank's VA of the registered buffer (for src laddr)
  uintptr_t* remote_vas; // Per-peer VAs (GPU array, nRanks entries, allgathered)
  uint32_t lkey;          // Local key for this MR
  uint32_t* rkeys;        // Per-peer rkeys (GPU array, nRanks entries, allgathered)
};

#endif // _NCCL_DEVICE_GIN_ROCSHMEM_DEVICE_HOST_COMMON_GDA_H_
