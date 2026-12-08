// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/amdgpu/rdna1/model_target_provider.h"

#include "rocjitsu/isa/arch/amdgpu/rdna1/isa.h"
#include "rocjitsu/isa/target_provider.h"

namespace rocjitsu::rdna1 {

std::unique_ptr<rocjitsu::Decoder> create_model_target_decoder() {
  return create_model_target_decoder(kModelTargets.front());
}

std::unique_ptr<rocjitsu::Decoder> create_model_target_decoder(const IsaTargetBinding &target) {
  return make_isa_decoder<Isa>(nullptr, target.capabilities.instruction_features);
}

} // namespace rocjitsu::rdna1
