// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_TESTS_FIXTURES_CDNA5_DECODE_ONLY_DEFAULT_TARGET_PROVIDER_H_
#define ROCJITSU_TESTS_FIXTURES_CDNA5_DECODE_ONLY_DEFAULT_TARGET_PROVIDER_H_

#include "rocjitsu/isa/arch/amdgpu/cdna5/target_descriptor.h"
#include "rocjitsu/isa/target_registry.h"

#include <array>

namespace rocjitsu::test {

std::unique_ptr<rocjitsu::Decoder> create_cdna5_decode_only_default_decoder();
std::unique_ptr<rocjitsu::Decoder>
create_cdna5_decode_only_default_decoder(const IsaTargetBinding &gpu_target);

/// An executable CDNA5 whose default concrete target, gfx1250, is decode-only. The
/// executable gfx1251 is listed first, so it is not the default.
inline constexpr std::array<IsaTargetBinding, 2> kCdna5DecodeOnlyDefaultTargets{
    {cdna5::kGfx1251Target, cdna5::without_execution(cdna5::kGfx1250Target)}};

inline constexpr IsaTargetDescriptor kCdna5DecodeOnlyDefaultDescriptor =
    cdna5::make_target_descriptor(
        kCdna5DecodeOnlyDefaultTargets, true,
        static_cast<IsaTargetDescriptor::DecoderFactory>(&create_cdna5_decode_only_default_decoder),
        static_cast<IsaTargetDescriptor::VariantDecoderFactory>(
            &create_cdna5_decode_only_default_decoder));

} // namespace rocjitsu::test

#endif // ROCJITSU_TESTS_FIXTURES_CDNA5_DECODE_ONLY_DEFAULT_TARGET_PROVIDER_H_

#ifdef ROCJITSU_GET_ISA_TARGET_DESCRIPTOR
ROCJITSU_GET_ISA_TARGET_DESCRIPTOR(rocjitsu::test::kCdna5DecodeOnlyDefaultDescriptor)
#endif
