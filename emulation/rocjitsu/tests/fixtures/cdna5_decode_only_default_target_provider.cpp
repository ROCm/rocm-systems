// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cdna5_decode_only_default_target_provider.h"

#include "rocjitsu/isa/arch/amdgpu/cdna5/target_provider.h"
#include "rocjitsu/isa/decoder.h"

namespace rocjitsu::test {

std::unique_ptr<rocjitsu::Decoder> create_cdna5_decode_only_default_decoder() {
  return create_cdna5_decode_only_default_decoder(kCdna5DecodeOnlyDefaultTargets[1]);
}

std::unique_ptr<rocjitsu::Decoder>
create_cdna5_decode_only_default_decoder(const IsaTargetBinding &gpu_target) {
  return cdna5::create_target_decoder(gpu_target);
}

} // namespace rocjitsu::test
