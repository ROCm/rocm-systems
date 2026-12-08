/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *****************************************************************************/

#ifndef LIBRARY_SRC_REVERSE_OFFLOAD_OFI_BACKEND_RO_OFI_DEVICE_FWD_HPP_
#define LIBRARY_SRC_REVERSE_OFFLOAD_OFI_BACKEND_RO_OFI_DEVICE_FWD_HPP_

/* Device-only minimal declaration of ROOFIBackend.
 *
 * backend_ro_ofi.hpp cannot be included during device compilation because it
 * pulls in host-only headers (<thread>, OFI transport, MPI, …).
 *
 * Device code only needs the two device methods create_ctx/destroy_ctx.
 * Their implementations live in backend_ro_ofi.cpp which IS compiled for
 * device; the declarations here let the compiler emit the correct call sites.
 *
 * ROOFIBackend uses single inheritance (: Backend), so there is no pointer
 * adjustment on static_cast<ROOFIBackend*>(Backend*) — the approach is safe
 * even without the full member layout visible to the device compiler.
 */

#include "backend_bc.hpp"
#include "rocshmem/rocshmem_common.hpp"

namespace rocshmem {

class ROOFIBackend : public Backend {
 public:
  __device__ bool create_ctx(int64_t options, rocshmem_ctx_t *ctx);
  __device__ void destroy_ctx(rocshmem_ctx_t *ctx);
};

}  // namespace rocshmem

#endif  // LIBRARY_SRC_REVERSE_OFFLOAD_OFI_BACKEND_RO_OFI_DEVICE_FWD_HPP_
