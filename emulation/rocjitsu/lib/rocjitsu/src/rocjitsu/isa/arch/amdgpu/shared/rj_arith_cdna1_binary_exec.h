// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// gfx908 binary arithmetic shares the common SDWA writer, which passes SDWA floating modifiers to
// rj-arith and models trap causes before publishing the selected destination bytes.
#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/rj_arith_sdwa_binary_exec.h"

namespace rocjitsu::amdgpu::arith {
// Ordinary and DPP forms keep direct bulk stores; SDWA stages its selected output and publishes
// causes only after a successful writeback.
template <typename Inst>
inline void execute_cdna1_binary32(Inst &inst, Wavefront &wave, FloatBinary32Function wave32,
                                   FloatBinary64Function wave64, uint64_t flags, uint64_t modifiers,
                                   const Operand &destination, const Operand &lhs,
                                   const Operand &rhs, bool rdna3) {
  execute_sdwa_binary32(inst, wave, wave32, wave64, flags, modifiers, destination, lhs, rhs, rdna3);
}
} // namespace rocjitsu::amdgpu::arith
