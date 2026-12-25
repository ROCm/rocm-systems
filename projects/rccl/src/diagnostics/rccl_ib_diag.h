/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef RCCL_DIAG_IB_DIAG_H_
#define RCCL_DIAG_IB_DIAG_H_

struct ncclComm;

// [RCCL] Additions to the NCCL ib_write_bw diagnostic: the perftest memory selection, and a separate 64-byte RDMA
// write latency check with ib_write_lat. Defined in rccl_ib_write_lat.inc, which ib_write_bw.cc includes.

// RCCL_DIAGNOSTICS_IB_MEMORY: which memory the perftest tools register.
enum rcclDiagIbMemory : int {
  rcclDiagIbMemoryAuto = 0, // bandwidth uses GPU memory when perftest supports it, as in NCCL; latency uses host
  rcclDiagIbMemoryHost = 1,
  rcclDiagIbMemoryGpu = 2,
  rcclDiagIbMemoryBoth = 3, // host memory first, then GPU memory
};

// Reads RCCL_DIAGNOSTICS_IB_MEMORY and returns rank 0's value on every rank, so all ranks run the same passes.
// Collective. Returns rcclDiagIbMemoryAuto when the exchange fails, with `ok` false.
rcclDiagIbMemory rcclDiagIbAgreeMemory(ncclComm* comm, bool& ok);

// The memory passes to run for `memory`: two for rcclDiagIbMemoryBoth, else one. Returns the count.
int rcclDiagIbMemoryPasses(rcclDiagIbMemory memory, rcclDiagIbMemory passes[2]);

// "same-nic" or "cross-nic", followed by " host" or " gpu" when the pass memory was set explicitly.
const char* rcclDiagIbModeLabel(bool cross, rcclDiagIbMemory pass);

// Why a pair cannot run in pass memory `pass`, or nullptr. `gpuSupported` is true when both endpoints can
// register GPU memory.
const char* rcclDiagIbMemoryFailure(rcclDiagIbMemory pass, bool gpuSupported);

// Memory of the current ncclDiagRunIbWriteBw pass, set by rcclDiagRunNet.
extern thread_local rcclDiagIbMemory rcclDiagIbBwMemory;

// Runs ncclDiagRunIbWriteBw once per memory pass, then the 64-byte RDMA write latency check with ib_write_lat on the
// same pairs. Like ib_write_bw it is purely observational: findings are reported via DIAG_PRINT, and it never fails
// communicator initialization. Collective; every rank must call it.
void rcclDiagRunNet(ncclComm* comm);

#endif
