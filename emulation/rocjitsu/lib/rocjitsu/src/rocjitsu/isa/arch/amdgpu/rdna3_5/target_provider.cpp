// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/amdgpu/rdna3_5/target_provider.h"

#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/execution_backend.h"
#include "rocjitsu/isa/target_provider.h"

namespace rocjitsu::rdna3_5 {

std::unique_ptr<rocjitsu::Decoder> create_target_decoder() {
  return make_isa_decoder<Isa, IsaFamily::Rdna3_5>(&execution_backend());
}

} // namespace rocjitsu::rdna3_5
