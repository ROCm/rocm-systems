// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/vgpr_writeback.h"

#include <cassert>
#include <cstring>

namespace rocjitsu {
namespace amdgpu {
namespace vgpr_writeback {

void write_back(uint64_t cpu_flags, const DstFormat &f, uint32_t *const *dst, bool sram_ecc,
                uint32_t wave, uint64_t exec, const uint8_t *lanes) {
  assert(format_of(f.elem_size, f.num_elems, f.sign_extend, f.d16_hi, f.d16_lo) == f);
  assert((wave == 32 || wave == 64) && (exec & ~prefix(wave)) == 0);
  if (exec == 0) {
    return;
  }
  // A full-wave one-dword writeback is a single contiguous copy; retain the
  // bulk memcpy instead of going through the runtime dispatch path.
  if (f.elem_size == 4 && f.num_elems == 1 && exec == prefix(wave)) {
    std::memcpy(dst[0], lanes, size_t{wave} * sizeof(uint32_t));
    return;
  }
  const uint32_t flags =
      sram_ecc ? RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF : RJ_INTERNAL_ARRAY_WB_FLAG_NONE;
  rj_internal_array_writeback_lanes(cpu_flags, array_format(f), dst, lanes, static_cast<int>(wave),
                                    exec, flags);
}

} // namespace vgpr_writeback
} // namespace amdgpu
} // namespace rocjitsu
