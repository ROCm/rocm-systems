// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file target_registry_composition.cpp
/// @brief Checked-in implementation shared by static registry compositions.

#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/target_registry.h"

#ifndef RJ_ISA_TARGET_HEADERS
#error "RJ_ISA_TARGET_HEADERS must name a generated provider-header list"
#endif

#include RJ_ISA_TARGET_HEADERS

#ifdef RJ_ISA_TARGET_BINDINGS
#include RJ_ISA_TARGET_BINDINGS
#else
#define ROCJITSU_GET_ISA_TARGET_DESCRIPTOR(descriptor) descriptor,
#endif

namespace rocjitsu {

const IsaTargetRegistry &default_isa_target_registry() {
  static constexpr IsaTargetDescriptor targets[] = {
#include RJ_ISA_TARGET_HEADERS
#undef ROCJITSU_GET_ISA_TARGET_DESCRIPTOR
  };
  static const IsaTargetRegistry registry{targets};
  return registry;
}

std::unique_ptr<Decoder> Decoder::create(rocjitsu::IsaFamily arch) {
  return create(default_isa_target_registry(), arch);
}

} // namespace rocjitsu
