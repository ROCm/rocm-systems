// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/image_address.h"
#include "util/result.h"
#include <cstdint>

namespace rocjitsu::amdgpu {
class Wavefront;
class ComputeUnitCore;
class VectorMemState;

/// Capture one QBVH node and ray per lane. Registers are wave-relative.
util::Result prepare_bvh_intersection(Wavefront &wf, VectorMemState &state, uint32_t descriptor,
                                      uint32_t destination, const ImageAddressRegisters &registers,
                                      bool wide, bool a16, bool valid_encoding);

template <typename Image>
util::Result prepare_bvh_intersection(Wavefront &wf, VectorMemState &state, const Image &op,
                                      const uint32_t *words, bool wide) {
  const bool valid = op.dmask == 15 && !op.d16 && op.r128 && !op.dim && !op.tfe;
  if constexpr (requires { op.vaddr0; }) {
    const auto registers = bvh_grouped_registers(wide, op.a16, gfx12_image_address_registers(op));
    return prepare_bvh_intersection(wf, state, op.rsrc, op.vdata, registers, wide, op.a16, valid);
  } else {
    const auto registers =
        gfx11_bvh_registers(wide, op.a16, op.vaddr, op.nsa ? words + 2 : nullptr);
    return prepare_bvh_intersection(wf, state, op.srsrc * 4, op.vdata, registers, wide, op.a16,
                                    valid && op.unorm && !op.lwe && !op.ssamp);
  }
}

/// Write all four result words or none if their full VGPR tuple is unallocated.
void complete_bvh_intersection(Wavefront &wf, ComputeUnitCore &cu, const VectorMemState &state);

} // namespace rocjitsu::amdgpu
