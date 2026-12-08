// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/amdgpu/rdna1/target_provider.h"

#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/execution_backend.h"
#include "rocjitsu/isa/target_provider.h"

namespace rocjitsu::rdna1 {

std::unique_ptr<rocjitsu::Decoder> create_target_decoder() {
  return create_target_decoder(kExecutionTargets.front());
}

std::unique_ptr<rocjitsu::Decoder> create_target_decoder(const IsaTargetBinding &target) {
  const IsaExecutionBackend *backend =
      target.capabilities.execution_implemented ? &execution_backend() : nullptr;
  return make_isa_decoder<Isa>(backend, target.capabilities.instruction_features);
}

} // namespace rocjitsu::rdna1
