/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#ifndef LIBRARY_SRC_CONSTMEM_HPP_
#define LIBRARY_SRC_CONSTMEM_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include "gda/gda_enums.hpp"
#include "rocshmem/rocshmem_common.hpp"
#include "log.hpp"

namespace rocshmem {

class Backend;

struct constmem_t {
  BackendType backend_type;
  GDAProvider gda_provider;
  uint64_t alltoall_wg_algo;
  int my_pe;
  int num_pes;
  int ipc_first_pe;
  int ipc_stride;  // 0 = pattern invalid (use fallback linear scan)
  int ipc_shm_size;
  uint32_t lds_stage_tile_bytes;
  size_t lds_stage_put_threshold;  // put transfers smaller than this skip the LDS-staged path
  size_t lds_stage_get_threshold;  // get transfers smaller than this skip the LDS-staged path
  size_t ipc_sdma_threshold;       // SDMA_THRESHOLD_DISABLED = SDMA disabled
  size_t ipc_sdma_tile_threshold;  // tile bytes per participating thread;
                                   // SDMA_THRESHOLD_DISABLED = tiles never use SDMA
  uintptr_t heap_base;             // Local symmetric heap base
  size_t heap_size;                // Local symmetric heap size in bytes

  Backend* backend_proxy;
  logd_constants logd;
} __attribute__((aligned(16)));

extern __constant__ constmem_t constmem;

__device__ inline int logd_pe_number() {
  return constmem.logd.pe_number;
}
void init_constant_memory(void);

}  // namespace rocshmem

#endif  // LIBRARY_SRC_CONSTMEM_HPP_
