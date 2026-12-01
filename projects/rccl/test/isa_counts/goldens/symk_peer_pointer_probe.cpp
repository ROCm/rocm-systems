/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Same shape as allgather_LL_body (src/device/symmetric/all_gather.cuh): the communicator sits in the kernarg segment,
// like ncclSymkDevWorkArgs, and each iteration broadcasts one LL packet to every LSA peer. The real kernels' loops also
// load user data, so only a probe that isolates the peer-pointer lookup can hold a limit of 0 loads.
// Not covered: bcast() inlined into a callee taking the comm by reference (gfx1250 fp8), which reloads it per store.
#include "nccl_device.h"
#include "sym_kernels.h"
#include "symmetric/kernel.h"

struct ProbeArgs {
  ncclDevComm comm;
  ncclLLA2AHandle handle;
  uint64_t const* input;
  int n_iters;
};

extern "C" __global__ void SymkPeerPointerProbe(ProbeArgs const args) {
  ncclLLA2ASession<ncclCoopCta> lla2a(ncclCoopCta(), args.comm, ncclTeamLsa(args.comm), args.handle, blockIdx.x,
                                      /*maxElts=*/512, /*multimem=*/false, args.comm.lsaMultimem);
  uint64_t x = args.input[threadIdx.x];
  for (int i = 0; i < args.n_iters; i++) {
    lla2a.bcast(i * blockDim.x + threadIdx.x, x + i);
  }
}
