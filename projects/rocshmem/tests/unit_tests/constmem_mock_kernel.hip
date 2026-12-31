/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

// Minimal stand-in for a user's device-bitcode module: it defines only the
// symbols rocshmem_hipmodule_init() looks up, with the real constmem_t
// layout, and none of the rocSHMEM device code. Used by constmem_init_gtest.

#include "constmem.hpp"

namespace rocshmem {

__constant__ constmem_t constmem;

__device__ rocshmem_ctx_t ROCSHMEM_CTX_DEFAULT{};

namespace device {
extern "C" __constant__ rocshmem_team_t ROCSHMEM_TEAM_WORLD  = nullptr;
extern "C" __constant__ rocshmem_team_t ROCSHMEM_TEAM_SHARED = nullptr;
}  // namespace device

}  // namespace rocshmem

extern "C" __global__ void read_constmem(rocshmem::constmem_t* out) {
  *out = rocshmem::constmem;
}
