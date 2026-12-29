// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file instruction_builder.h
/// @brief Arch-parameterized encoders for the AMDGPU scalar instructions the DBT
///        and DBI patchers emit.
///
/// @details These helpers turn a target ISA (rocjitsu::IsaFamily) plus operands into
/// the raw instruction word(s) that code patching splices into a kernel. The scope
/// is the scalar (SOP*) instruction families used by the trampoline envelope and
/// inline patches, plus the scalar-operand and inline-constant codes they
/// reference. Vector, scratch, lane, and waitcnt encoders live in spill_builders.h.
///
/// There are two layers. The pack_* helpers are pure field packers for one fixed
/// encoding format (SOPP, SOP1, SOP2, SOPC, or SOPK) and do not depend on the
/// generation. The build_* helpers are arch-parameterized front ends: they pick
/// the per-generation opcode and prefix, then delegate to the packers or to the
/// generated per-arch builders.
///
/// The encoding format of a family is stable across generations, but the opcodes
/// are not. For example, s_branch is opcode 2 on GFX9 (CDNA1-4) and 32 on GFX12
/// (RDNA4). Every build_* therefore takes rocjitsu::IsaFamily. The scalar builders
/// and operand lookups
/// return failure for an unsupported architecture or an unrepresentable field;
/// an optional diagnostic emitter receives the reason. Scalar-operand codes
/// (VCC, EXEC, M0) and inline constants come from the generated operand tables
/// (operand_types.h); see scalar_operand_m0 / scalar_operand_vcc_lo /
/// scalar_operand_exec_lo.
///
/// The SOPP format, for reference:
///   bits[31:23] = SOPP encoding selector
///   bits[22:16] = op (7-bit opcode)
///   bits[15:0]  = simm16 (16-bit signed/unsigned immediate)

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna1/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna2/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/operand_types.h"
#include "util/diagnostic.h"

namespace rocjitsu {

class Instruction;

/// @brief SOPP encoding prefix, consistent across all AMDGPU ISA generations.
inline constexpr uint32_t kSoppEncodingPrefix = cdna4::encoding::kSopp;
inline constexpr uint32_t kSop1EncodingPrefix = cdna4::encoding::kSop1;
// SOP2 stores only a two-bit fixed prefix in MachineInst::encoding. Generated
// encoding::kSop2 is instead the wider primary-decode selector (word0 >> 23),
// so using it directly here would conflate two different representations.
inline constexpr uint32_t kSop2EncodingPrefix = 0x2;
inline constexpr uint32_t kSopcEncodingPrefix = 0x17E;
// SOPK has the same representation split: its machine field stores the low
// fixed selector, while generated encoding IDs describe primary decode.
inline constexpr uint32_t kSopkEncodingPrefix = 0xB;
inline constexpr uint16_t kScalarPositiveInlineBase = 128;
inline constexpr uint16_t kDelayAluSaluDep1 = 9;
/// @brief Pack a SOPP instruction word from its constituent fields.
///
/// @param op      7-bit SOPP opcode.
/// @param simm16  16-bit immediate field.
/// @returns The encoded 32-bit instruction word.
[[nodiscard]] inline constexpr uint32_t pack_sopp(uint32_t op, uint16_t simm16) {
  return (kSoppEncodingPrefix << 23) | (op << 16) | simm16;
}

/// @brief Pack a SOP1 instruction word from its constituent fields.
[[nodiscard]] inline constexpr uint32_t pack_sop1(uint32_t op, uint32_t sdst, uint32_t ssrc0) {
  return (kSop1EncodingPrefix << 23) | ((sdst & 0x7Fu) << 16) | ((op & 0xFFu) << 8) |
         (ssrc0 & 0xFFu);
}

/// @brief Pack a SOP2 instruction word from its constituent fields.
[[nodiscard]] inline constexpr uint32_t pack_sop2(uint32_t op, uint32_t sdst, uint32_t ssrc0,
                                                  uint32_t ssrc1) {
  return (kSop2EncodingPrefix << 30) | ((op & 0x7Fu) << 23) | ((sdst & 0x7Fu) << 16) |
         ((ssrc1 & 0xFFu) << 8) | (ssrc0 & 0xFFu);
}

/// @brief Build a SOPP word using the generated layout for @p arch.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_sopp_encoding(rocjitsu::IsaFamily arch, uint16_t op, uint16_t simm16,
                    const util::DiagnosticEmitter *error = nullptr) {
  if (op > 0x7Fu) {
    return error != nullptr ? error->emit() << "SOPP encoding field out of range"
                            : util::Result::failure();
  }
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::build_sopp(op, {.simm16 = simm16})[0];
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::build_sopp(op, {.simm16 = simm16})[0];
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::build_sopp(op, {.simm16 = simm16})[0];
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::build_sopp(op, {.simm16 = simm16})[0];
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::build_sopp(op, {.simm16 = simm16})[0];
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::build_sopp(op, {.simm16 = simm16})[0];
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::build_sopp(op, {.simm16 = simm16})[0];
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::build_sopp(op, {.simm16 = simm16})[0];
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::build_sopp(op, {.simm16 = simm16})[0];
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::build_sopp(op, {.simm16 = simm16})[0];
  default:
    return error != nullptr ? error->emit() << "unsupported target architecture for SOPP encoding"
                            : util::Result::failure();
  }
}

/// @brief Build a SOP1 word using the generated layout for @p arch.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_sop1_encoding(rocjitsu::IsaFamily arch, uint16_t op, uint16_t sdst, uint16_t ssrc0,
                    const util::DiagnosticEmitter *error = nullptr) {
  if (op > 0xFFu || sdst > 0x7Fu || ssrc0 > 0xFFu) {
    return error != nullptr ? error->emit() << "SOP1 encoding field out of range"
                            : util::Result::failure();
  }
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::build_sop1(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: SOP1 builder for target architecture"
               : util::Result::failure();
  }
}

/// @brief Build a SOP2 word using the generated layout for @p arch.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_sop2_encoding(rocjitsu::IsaFamily arch, uint16_t op, uint16_t sdst, uint16_t ssrc0,
                    uint16_t ssrc1, const util::DiagnosticEmitter *error = nullptr) {
  if (op > 0x5Fu || sdst > 0x7Fu || ssrc0 > 0xFFu || ssrc1 > 0xFFu) {
    return error != nullptr ? error->emit() << "SOP2 encoding field out of range"
                            : util::Result::failure();
  }
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                  .ssrc1 = static_cast<uint8_t>(ssrc1),
                                  .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                  .ssrc1 = static_cast<uint8_t>(ssrc1),
                                  .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                  .ssrc1 = static_cast<uint8_t>(ssrc1),
                                  .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                  .ssrc1 = static_cast<uint8_t>(ssrc1),
                                  .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                  .ssrc1 = static_cast<uint8_t>(ssrc1),
                                  .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                  .ssrc1 = static_cast<uint8_t>(ssrc1),
                                  .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                  .ssrc1 = static_cast<uint8_t>(ssrc1),
                                  .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                    .ssrc1 = static_cast<uint8_t>(ssrc1),
                                    .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                  .ssrc1 = static_cast<uint8_t>(ssrc1),
                                  .sdst = static_cast<uint8_t>(sdst)})[0];
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                  .ssrc1 = static_cast<uint8_t>(ssrc1),
                                  .sdst = static_cast<uint8_t>(sdst)})[0];
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: SOP2 builder for target architecture"
               : util::Result::failure();
  }
}

/// @brief Pack a SOPC instruction word from its constituent fields.
///
/// SOPC compares two scalar sources and writes only SCC; there is no sdst.
[[nodiscard]] inline constexpr uint32_t pack_sopc(uint32_t op, uint32_t ssrc0, uint32_t ssrc1) {
  return (kSopcEncodingPrefix << 23) | ((op & 0x7Fu) << 16) | ((ssrc1 & 0xFFu) << 8) |
         (ssrc0 & 0xFFu);
}

/// @brief Build a SOPC word using the generated layout for @p arch.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_sopc_encoding(rocjitsu::IsaFamily arch, uint16_t op, uint16_t ssrc0, uint16_t ssrc1,
                    const util::DiagnosticEmitter *error = nullptr) {
  if (op > 0x7Fu || ssrc0 > 0xFFu || ssrc1 > 0xFFu) {
    return error != nullptr ? error->emit() << "SOPC encoding field out of range"
                            : util::Result::failure();
  }
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::build_sopc(
        op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: SOPC builder for target architecture"
               : util::Result::failure();
  }
}

/// @brief Pack a SOPK instruction word from its constituent fields.
[[nodiscard]] inline constexpr uint32_t pack_sopk(uint32_t op, uint32_t sdst, uint16_t simm16) {
  return (kSopkEncodingPrefix << 28) | ((op & 0x1Fu) << 23) | ((sdst & 0x7Fu) << 16) | simm16;
}

/// @brief Build a SOPK word using the generated layout for @p arch.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_sopk_encoding(rocjitsu::IsaFamily arch, uint16_t op, uint16_t sdst, uint16_t simm16,
                    const util::DiagnosticEmitter *error = nullptr) {
  if (op > 0x1Cu || sdst > 0x7Fu) {
    return error != nullptr ? error->emit() << "SOPK encoding field out of range"
                            : util::Result::failure();
  }
#define ROCJITSU_BUILD_SOPK(isa)                                                                   \
  return isa::build_sopk(op, {.simm16 = simm16, .sdst = static_cast<uint8_t>(sdst)})[0]
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    ROCJITSU_BUILD_SOPK(cdna1);
  case rocjitsu::IsaFamily::Cdna2:
    ROCJITSU_BUILD_SOPK(cdna2);
  case rocjitsu::IsaFamily::Cdna3:
    ROCJITSU_BUILD_SOPK(cdna3);
  case rocjitsu::IsaFamily::Cdna4:
    ROCJITSU_BUILD_SOPK(cdna4);
  case rocjitsu::IsaFamily::Rdna1:
    ROCJITSU_BUILD_SOPK(rdna1);
  case rocjitsu::IsaFamily::Rdna2:
    ROCJITSU_BUILD_SOPK(rdna2);
  case rocjitsu::IsaFamily::Rdna3:
    ROCJITSU_BUILD_SOPK(rdna3);
  case rocjitsu::IsaFamily::Rdna3_5:
    ROCJITSU_BUILD_SOPK(rdna3_5);
  case rocjitsu::IsaFamily::Rdna4:
    ROCJITSU_BUILD_SOPK(rdna4);
  case rocjitsu::IsaFamily::Cdna5:
    ROCJITSU_BUILD_SOPK(cdna5);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: SOPK builder for target architecture"
               : util::Result::failure();
  }
#undef ROCJITSU_BUILD_SOPK
}

/// @brief Scalar source operand encoding for a non-negative inline integer.
[[nodiscard]] inline constexpr uint16_t scalar_positive_inline_u32(uint16_t value) {
  return static_cast<uint16_t>(kScalarPositiveInlineBase + value);
}

/// @brief Scalar-operand code for M0 on @p arch.
///
/// M0 is operand 124 on gfx9 / gfx10.x (CDNA1-4, RDNA1/2) but was moved to 125
/// on gfx11+ (RDNA3/3.5/4, gfx1250), where 124 became NULL. Each case returns
/// that arch's generated OPR_SDST_M0 code so the value tracks the operand table.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint16_t>
scalar_operand_m0(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::OPR_SDST_M0;
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::OPR_SDST_M0;
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::OPR_SDST_M0;
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::OPR_SDST_M0;
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::OPR_SDST_M0;
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::OPR_SDST_M0;
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::OPR_SDST_M0;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::OPR_SDST_M0;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::OPR_SDST_M0;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::OPR_SDST_M0;
  default:
    return error != nullptr
               ? error->emit()
                     << "Unimplemented instruction: M0 operand code for target architecture"
               : util::Result::failure();
  }
}

/// @brief Scalar-operand code for VCC_LO on @p arch.
///
/// VCC_LO is operand 106 on every modeled AMDGPU generation; each case still
/// returns that arch's generated OPR_SDST_VCC_LO so the value tracks the operand
/// table rather than a hard-coded constant.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint16_t>
scalar_operand_vcc_lo(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::OPR_SDST_VCC_LO;
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::OPR_SDST_VCC_LO;
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::OPR_SDST_VCC_LO;
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::OPR_SDST_VCC_LO;
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::OPR_SDST_VCC_LO;
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::OPR_SDST_VCC_LO;
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::OPR_SDST_VCC_LO;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::OPR_SDST_VCC_LO;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::OPR_SDST_VCC_LO;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::OPR_SDST_VCC_LO;
  default:
    return error != nullptr
               ? error->emit()
                     << "Unimplemented instruction: VCC_LO operand code for target architecture"
               : util::Result::failure();
  }
}

/// @brief Scalar-operand code for EXEC_LO on @p arch.
///
/// EXEC_LO is operand 126 on every modeled AMDGPU generation; each case still
/// returns that arch's generated OPR_SDST_EXEC_LO so the value tracks the operand
/// table rather than a hard-coded constant.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint16_t>
scalar_operand_exec_lo(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::OPR_SDST_EXEC_LO;
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::OPR_SDST_EXEC_LO;
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::OPR_SDST_EXEC_LO;
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::OPR_SDST_EXEC_LO;
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::OPR_SDST_EXEC_LO;
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::OPR_SDST_EXEC_LO;
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::OPR_SDST_EXEC_LO;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::OPR_SDST_EXEC_LO;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::OPR_SDST_EXEC_LO;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::OPR_SDST_EXEC_LO;
  default:
    return error != nullptr
               ? error->emit()
                     << "Unimplemented instruction: EXEC_LO operand code for target architecture"
               : util::Result::failure();
  }
}

/// @brief Inline-constant scalar source for -1 (all bits set) on @p arch.
///
/// A b64 source sign-extends to all ones, so `s_mov_b64 exec, -1` = all lanes
/// active. Code 193 on every modeled generation; each case returns that arch's
/// generated code so the value tracks the operand table.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint16_t>
scalar_inline_neg_one(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::OPR_SRC_NEG_INT_MIN;
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::OPR_SRC_NEG_INT_MIN;
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::OPR_SRC_NEG_INT_MIN;
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::OPR_SRC_NEG_INT_MIN;
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::OPR_SRC_NEG_INT_MIN;
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::OPR_SRC_NEG_INT_MIN;
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::OPR_SRC_NEG_INT_MIN;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::OPR_SRC_NEG_INT_MIN;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::OPR_SRC_NEG_INT_MIN;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::OPR_SRC_NEG_INT_MIN;
  default:
    return error != nullptr
               ? error->emit()
                     << "Unimplemented instruction: inline -1 source code for target architecture"
               : util::Result::failure();
  }
}

/// @brief Compute the SOPP simm16 dword field for a branch from @p branch_pc
///        to @p target under SOPP semantics: target = branch_pc + 4 + simm16*4.
///
/// Returns std::nullopt if @p branch_pc or @p target is not dword-aligned, if
/// the resulting delta does not fit in a signed 16-bit dword field, or if
/// @p branch_pc / @p target are large enough that the signed int64 intermediate
/// would overflow.
///
/// Shared by DBT cave-entry/return branches and the DBI relocation trampoline
/// so both paths fail closed on the same range.
[[nodiscard]] inline constexpr std::optional<int16_t> compute_sopp_branch_simm16(uint64_t branch_pc,
                                                                                 uint64_t target) {
  constexpr int64_t kBranchPcBiasBytes = static_cast<int64_t>(sizeof(uint32_t));
  constexpr uint64_t kMaxSignedTarget = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  constexpr uint64_t kMaxSignedBranchPc =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - kBranchPcBiasBytes);
  if (branch_pc > kMaxSignedBranchPc || target > kMaxSignedTarget) {
    return std::nullopt;
  }

  // The SOPP immediate is a signed *dword* offset, so both the branch base
  // (branch_pc + 4) and the target must be dword-aligned.
  if (branch_pc % sizeof(uint32_t) != 0 || target % sizeof(uint32_t) != 0) {
    return std::nullopt;
  }

  const int64_t delta_bytes =
      static_cast<int64_t>(target) - (static_cast<int64_t>(branch_pc) + kBranchPcBiasBytes);
  const int64_t delta_dwords = delta_bytes / static_cast<int64_t>(sizeof(uint32_t));
  if (delta_dwords < std::numeric_limits<int16_t>::min() ||
      delta_dwords > std::numeric_limits<int16_t>::max()) {
    return std::nullopt;
  }

  return static_cast<int16_t>(delta_dwords);
}

// Expand the common architecture switch once for instructions whose mnemonic
// exists on every generated target. Each helper still names the generated raw
// opcode, so opcode renumbering is picked up by ISA regeneration.
#define ROCJITSU_COMMON_OPCODE_CASES(opcode)                                                       \
  case rocjitsu::IsaFamily::Cdna1:                                                                 \
    return cdna1::opcode;                                                                          \
  case rocjitsu::IsaFamily::Cdna2:                                                                 \
    return cdna2::opcode;                                                                          \
  case rocjitsu::IsaFamily::Cdna3:                                                                 \
    return cdna3::opcode;                                                                          \
  case rocjitsu::IsaFamily::Cdna4:                                                                 \
    return cdna4::opcode;                                                                          \
  case rocjitsu::IsaFamily::Rdna1:                                                                 \
    return rdna1::opcode;                                                                          \
  case rocjitsu::IsaFamily::Rdna2:                                                                 \
    return rdna2::opcode;                                                                          \
  case rocjitsu::IsaFamily::Rdna3:                                                                 \
    return rdna3::opcode;                                                                          \
  case rocjitsu::IsaFamily::Rdna3_5:                                                               \
    return rdna3_5::opcode;                                                                        \
  case rocjitsu::IsaFamily::Rdna4:                                                                 \
    return rdna4::opcode;                                                                          \
  case rocjitsu::IsaFamily::Cdna5:                                                                 \
    return cdna5::opcode

/// @brief Get the s_branch opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sopp_op_branch(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSBranchSopp);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_branch for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_endpgm opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sopp_op_endpgm(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSEndpgmSopp);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_endpgm for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_trap opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sopp_op_trap(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSTrapSopp);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_trap for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_nop opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sopp_op_nop(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSNopSopp);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_nop for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_code_end opcode for a target ISA. GFX10 and later only.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sopp_op_code_end(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::kSCodeEndSopp;
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::kSCodeEndSopp;
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::kSCodeEndSopp;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::kSCodeEndSopp;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::kSCodeEndSopp;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::kSCodeEndSopp;
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_code_end for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_getpc_b64 SOP1 opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sop1_op_getpc_b64(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::kSGetPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::kSGetPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::kSGetPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::kSGetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::kSGetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::kSGetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::kSGetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::kSGetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::kSGetPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::kSGetPcI64Sop1;
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_getpc for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_setpc_b64 SOP1 opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sop1_op_setpc_b64(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::kSSetPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::kSSetPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::kSSetPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::kSSetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::kSSetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::kSSetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::kSSetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::kSSetPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::kSSetPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::kSSetPcI64Sop1;
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_setpc for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_swappc_b64 SOP1 opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sop1_op_swappc_b64(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::kSSwapPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::kSSwapPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::kSSwapPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::kSSwapPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::kSSwapPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::kSSwapPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::kSSwapPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::kSSwapPcB64Sop1;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::kSSwapPcB64Sop1;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::kSSwapPcI64Sop1;
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_swappc for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_call_b64 SOPK opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sopk_op_call_b64(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
    return cdna1::kSCallB64Sopk;
  case rocjitsu::IsaFamily::Cdna2:
    return cdna2::kSCallB64Sopk;
  case rocjitsu::IsaFamily::Cdna3:
    return cdna3::kSCallB64Sopk;
  case rocjitsu::IsaFamily::Cdna4:
    return cdna4::kSCallB64Sopk;
  case rocjitsu::IsaFamily::Rdna1:
    return rdna1::kSCallB64Sopk;
  case rocjitsu::IsaFamily::Rdna2:
    return rdna2::kSCallB64Sopk;
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::kSCallB64Sopk;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::kSCallB64Sopk;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::kSCallB64Sopk;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::kSCallI64Sopk;
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_call_b64 for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_lshl_b32 opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sop2_op_lshl_b32(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSLshlB32Sop2);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_lshl_b32 for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_lshr_b32 opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sop2_op_lshr_b32(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSLshrB32Sop2);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_lshr_b32 for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_delay_alu opcode for a target ISA.
[[nodiscard]] inline constexpr util::FailureOr<uint32_t>
sopp_op_delay_alu(rocjitsu::IsaFamily arch) {
  switch (arch) {
  case rocjitsu::IsaFamily::Rdna3:
    return rdna3::kSDelayAluSopp;
  case rocjitsu::IsaFamily::Rdna3_5:
    return rdna3_5::kSDelayAluSopp;
  case rocjitsu::IsaFamily::Rdna4:
    return rdna4::kSDelayAluSopp;
  case rocjitsu::IsaFamily::Cdna5:
    return cdna5::kSDelayAluSopp;
  default:
    return util::Result::failure();
  }
}

/// @brief Get the s_mov_b32 opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sop1_op_mov_b32(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSMovB32Sop1);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_mov_b32 for target architecture"
               : util::Result::failure();
  }
}

/// @brief Get the s_mov_b64 opcode for a target ISA.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sop1_op_mov_b64(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSMovB64Sop1);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_mov_b64 for target architecture"
               : util::Result::failure();
  }
}

/// @brief SOP2 opcode for s_cselect_b32 on @p arch.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sop2_op_cselect_b32(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSCselectB32Sop2);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_cselect_b32 for target architecture"
               : util::Result::failure();
  }
}

/// @brief SOPC opcode for s_cmp_lg_u32 on @p arch.
/// @returns Failure for an unsupported architecture; emits a reason when @p error is supplied.
inline constexpr util::FailureOr<uint32_t>
sopc_op_cmp_lg_u32(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  switch (arch) {
    ROCJITSU_COMMON_OPCODE_CASES(kSCmpLgU32Sopc);
  default:
    return error != nullptr
               ? error->emit() << "Unimplemented instruction: s_cmp_lg_u32 for target architecture"
               : util::Result::failure();
  }
}

#undef ROCJITSU_COMMON_OPCODE_CASES

/// @brief Encode an s_branch instruction for the given target ISA.
///
/// @param offset_dwords  Signed offset in dwords from (PC + 4).
/// @param arch           Target ISA architecture.
/// @returns The encoded word on success, or failure for an unsupported architecture.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_branch(int16_t offset_dwords, rocjitsu::IsaFamily arch,
               const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sopp_op_branch(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  return build_sopp_encoding(arch, op.value(), static_cast<uint16_t>(offset_dwords), error);
}

/// @brief Encode an s_getpc_b64 instruction for the given target ISA.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_getpc_b64(uint16_t sdst, rocjitsu::IsaFamily arch,
                  const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sop1_op_getpc_b64(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word = build_sop1_encoding(arch, op.value(), sdst, 0);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_getpc_b64 encoding field out of range";
  }
  return word;
}

/// @brief Encode an s_setpc_b64 instruction for the given target ISA.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_setpc_b64(uint16_t ssrc0, rocjitsu::IsaFamily arch,
                  const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sop1_op_setpc_b64(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word = build_sop1_encoding(arch, op.value(), 0, ssrc0);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_setpc_b64 encoding field out of range";
  }
  return word;
}

/// @brief Encode an s_swappc_b64 instruction for the given target ISA.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_swappc_b64(uint16_t sdst, uint16_t ssrc0, rocjitsu::IsaFamily arch,
                   const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sop1_op_swappc_b64(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word = build_sop1_encoding(arch, op.value(), sdst, ssrc0);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_swappc_b64 encoding field out of range";
  }
  return word;
}

/// @brief Encode an s_call_b64 instruction for the given target ISA.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_call_b64(uint16_t sdst, int16_t offset_dwords, rocjitsu::IsaFamily arch,
                 const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sopk_op_call_b64(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word =
      build_sopk_encoding(arch, op.value(), sdst, static_cast<uint16_t>(offset_dwords));
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_call_b64 encoding field out of range";
  }
  return word;
}

/// @brief Patch an emitted direct PC-relative branch instruction in-place.
///
/// @details @p words points into the translated output buffer. @p delta_bytes is
/// relative to the instruction's branch base. For AMDGPU SOPP direct branches
/// and SOPK `s_call_b64`, the base is the next instruction and the immediate is
/// a signed dword offset. The function replaces bits [15:0] of word 0. It
/// returns false when @p inst has no decoded PC-relative branch offset, the
/// buffer is empty, or the delta is not representable by a signed 16-bit dword
/// immediate.
[[nodiscard]] bool patch_pcrel_branch_offset(const Instruction &inst, std::span<uint32_t> words,
                                             int64_t delta_bytes, rocjitsu::IsaFamily arch);

/// @brief Append a canonical PC-relative target builder for a recovered branch.
///
/// @details The original getpc remains in the instruction stream and initializes
/// @p pc_sreg / @p pc_sreg+1. This helper appends the smallest positive or
/// negative scalar add/sub sequence needed to turn that pair into the final
/// relocated target. Static PC recovery only records address-builder ranges that
/// have enough instruction words for this replacement to be written in place.
/// @param prefer_literal64 On gfx1250, use the literal64 add form even when the delta would fit a
///        32-bit literal. The relocation lattice models only the literal64 encoding -- and cannot
///        be widened to the 32-bit one, because the patcher writes an eight-byte delta into the
///        literal slot -- so a builder that must stay visible to a later translation pass has to
///        be emitted in that form. Costs one extra word, so callers with a fixed-size window ask
///        for it only when the window can hold it.
/// @param error Optional borrowed diagnostic emitter, receiving at most one failure diagnostic.
/// @returns True after appending the sequence, or false without changing @p words.
[[nodiscard]] bool append_pc_delta_builder(std::vector<uint32_t> &words, rocjitsu::IsaFamily arch,
                                           uint16_t pc_sreg, int64_t delta,
                                           bool prefer_literal64 = false,
                                           const util::DiagnosticEmitter *error = nullptr);

/// @brief Encode an s_nop instruction for the given target ISA.
///
/// @param cycles  Number of additional stall cycles (0-based).
/// @param arch    Target ISA architecture.
/// @returns The encoded word on success, or failure for an unsupported architecture.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_nop(uint16_t cycles = 0, rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Rdna4,
            const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sopp_op_nop(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  return build_sopp_encoding(arch, op.value(), cycles, error);
}

/// @brief Encode an s_endpgm instruction for the given target ISA.
///
/// @param arch    Target ISA architecture.
/// @returns The encoded word on success, or failure for an unsupported architecture.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_endpgm(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sopp_op_endpgm(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  return build_sopp_encoding(arch, op.value(), 0, error);
}

/// @brief Encode an s_code_end instruction for the given target ISA (GFX10 and
///        later).
///
/// @param arch    Target ISA architecture.
/// @returns The encoded word on success, or failure for an unsupported architecture.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_code_end(rocjitsu::IsaFamily arch, const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sopp_op_code_end(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  return build_sopp_encoding(arch, op.value(), 0, error);
}

/// @brief Encode an s_trap instruction for the given target ISA.
///
/// @details The immediate is a caller-defined trap code, not a printable message.
/// @returns The encoded word on success, or failure for an unsupported architecture.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_trap(rocjitsu::IsaFamily arch, uint16_t simm16 = 0,
             const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sopp_op_trap(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  return build_sopp_encoding(arch, op.value(), simm16, error);
}

/// @brief Encode s_delay_alu for the given target ISA.
/// @returns Failure when the target ISA has no s_delay_alu encoding.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
[[nodiscard]] inline constexpr util::FailureOr<uint32_t>
build_s_delay_alu(uint16_t simm16, rocjitsu::IsaFamily arch,
                  const util::DiagnosticEmitter *error = nullptr) {
  const auto op = sopp_op_delay_alu(arch);
  if (op.failed()) {
    if (error != nullptr) {
      return error->emit() << "s_delay_alu for target architecture";
    }
    return util::Result::failure();
  }
  return pack_sopp(op.value(), simm16);
}

/// @brief Encode `s_wait_xcnt 0` for the given target ISA.
///
/// @returns std::nullopt on an ISA that has no XCNT counter, where nothing can
/// have required the drain in the first place.
[[nodiscard]] inline constexpr std::optional<uint32_t> build_s_wait_xcnt(rocjitsu::IsaFamily arch) {
  if (arch != rocjitsu::IsaFamily::Cdna5) {
    return std::nullopt;
  }
  return build_sopp_encoding(arch, cdna5::kSWaitXcntSopp, 0).value();
}

/// @brief Encode s_mov_b32 for the given target ISA.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_mov_b32(uint16_t sdst, uint16_t ssrc0, rocjitsu::IsaFamily arch,
                const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sop1_op_mov_b32(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word = build_sop1_encoding(arch, op.value(), sdst, ssrc0);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_mov_b32 encoding field out of range";
  }
  return word;
}

/// @brief Encode s_mov_b64 for the given target ISA (SGPR pair or EXEC/VCC).
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_mov_b64(uint16_t sdst, uint16_t ssrc0, rocjitsu::IsaFamily arch,
                const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sop1_op_mov_b64(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word = build_sop1_encoding(arch, op.value(), sdst, ssrc0);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_mov_b64 encoding field out of range";
  }
  return word;
}

/// @brief Encode s_lshl_b32 for the given target ISA.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_lshl_b32(uint16_t sdst, uint16_t ssrc0, uint16_t ssrc1, rocjitsu::IsaFamily arch,
                 const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sop2_op_lshl_b32(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word = build_sop2_encoding(arch, op.value(), sdst, ssrc0, ssrc1);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_lshl_b32 encoding field out of range";
  }
  return word;
}

/// @brief Encode s_lshr_b32 for the given target ISA.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_lshr_b32(uint16_t sdst, uint16_t ssrc0, uint16_t ssrc1, rocjitsu::IsaFamily arch,
                 const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sop2_op_lshr_b32(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word = build_sop2_encoding(arch, op.value(), sdst, ssrc0, ssrc1);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_lshr_b32 encoding field out of range";
  }
  return word;
}

/// @brief Encode s_add_u32 for the given target ISA (SOP2 opcode 0, all gens).
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_add_u32(uint16_t sdst, uint16_t ssrc0, uint16_t ssrc1, rocjitsu::IsaFamily arch,
                const util::DiagnosticEmitter *error = nullptr) {
  constexpr uint16_t kSop2AddU32 = 0;
  util::FailureOr<uint32_t> word = build_sop2_encoding(arch, kSop2AddU32, sdst, ssrc0, ssrc1);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_add_u32 encoding for target architecture or field out of range";
  }
  return word;
}

/// @brief Encode s_addc_u32 for the given target ISA (SOP2 opcode 4, all gens).
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_addc_u32(uint16_t sdst, uint16_t ssrc0, uint16_t ssrc1, rocjitsu::IsaFamily arch,
                 const util::DiagnosticEmitter *error = nullptr) {
  constexpr uint16_t kSop2AddcU32 = 4;
  util::FailureOr<uint32_t> word = build_sop2_encoding(arch, kSop2AddcU32, sdst, ssrc0, ssrc1);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_addc_u32 encoding for target architecture or field out of range";
  }
  return word;
}

/// @brief Encode s_cselect_b32 for the given target ISA.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_cselect_b32(uint16_t sdst, uint16_t ssrc0, uint16_t ssrc1, rocjitsu::IsaFamily arch,
                    const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sop2_op_cselect_b32(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word = build_sop2_encoding(arch, op.value(), sdst, ssrc0, ssrc1);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_cselect_b32 encoding field out of range";
  }
  return word;
}

/// @brief Encode s_cmp_lg_u32 for the given target ISA.
/// @returns The encoded word on success, or failure for an unsupported architecture or
/// an unrepresentable field.
/// @param error Optional borrowed diagnostic emitter, used only on failure.
inline constexpr util::FailureOr<uint32_t>
build_s_cmp_lg_u32(uint16_t ssrc0, uint16_t ssrc1, rocjitsu::IsaFamily arch,
                   const util::DiagnosticEmitter *error = nullptr) {
  util::FailureOr<uint32_t> op = sopc_op_cmp_lg_u32(arch, error);
  if (op.failed()) {
    return util::Result::failure();
  }
  util::FailureOr<uint32_t> word = build_sopc_encoding(arch, op.value(), ssrc0, ssrc1);
  if (word.failed() && error != nullptr) {
    return error->emit() << "s_cmp_lg_u32 encoding field out of range";
  }
  return word;
}

// VOP3 src-operand encoders used by the DBI register-spilling primitives, whose
// ISA-dispatch builders live in spill_builders.h.

/// @brief VOP3 src encoding for a VGPR (256 + index).
[[nodiscard]] inline constexpr uint16_t vop3_vgpr_src(uint16_t vgpr) {
  return static_cast<uint16_t>(256u + vgpr);
}

/// @brief VOP3 src encoding for a non-negative inline integer (lane selector).
[[nodiscard]] inline constexpr uint16_t vop3_inline_uint(uint16_t value) {
  return static_cast<uint16_t>(kScalarPositiveInlineBase + value);
}

} // namespace rocjitsu
