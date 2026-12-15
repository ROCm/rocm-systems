// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/waitcheck/instruction_hazards.h"
#include "rocjitsu/isa/arch/amdgpu/cdna3/sgpr_layout.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/partial_trans.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/shared/machine_insts_cdna.h"
#include "rocjitsu/isa/arch/amdgpu/shared/register_modifiers.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/isa_traits.h"
#include "rocjitsu/isa/operand.h"

#include <cstring>

namespace rocjitsu::waitcheck_detail {
std::optional<InstructionHazards::KernargRead>
InstructionHazards::cdna3_kernarg_read(const Instruction &inst, RegisterRef base,
                                       uint32_t num_sgprs) {
  if (!inst.mnemonic().starts_with("s_load_dword") || inst.num_dst_operands() != 1 ||
      inst.num_src_operands() != 3 || inst.src_operand(0)->to_register_ref() != base ||
      !inst.raw_encoding() || inst.size() != sizeof(amdgpu::SmemMachineInst)) {
    return std::nullopt;
  }
  amdgpu::SmemMachineInst smem{};
  std::memcpy(&smem, inst.raw_encoding(), sizeof(smem));
  const auto dst = inst.dst_operand(0)->to_register_ref();
  if (!dst || dst->cls != RegClass::SGPR || dst->index + dst->width > num_sgprs || !smem.imm ||
      smem.soffset_en || smem.offset >= (1u << 20) || smem.offset % 4) {
    return std::nullopt;
  }
  return KernargRead{smem.offset, *dst};
}

uint8_t InstructionHazards::trans_window(IsaFamily arch) {
  if (arch == IsaFamily::Rdna3)
    return kGfx11TransValuDistance;
  if (arch == IsaFamily::Cdna5)
    return cdna5::kPartialTransValuDistance;
  return 0;
}

bool InstructionHazards::trans_conflict(IsaFamily arch, uint8_t half, uint8_t read,
                                        uint8_t partial_write) {
  return arch == IsaFamily::Cdna5 ? partial_write == (half ^ 0xf) : (read & half) != 0;
}

void InstructionHazards::clear_salu_sgpr_hazards(SgprHazardState &state) {
  state.salu_hazards.reset();
  state.salu_producers.clear();
  state.vcc_hazard = static_cast<uint8_t>(state.vcc_hazard & ~kSgprHazardSalu);
  state.salu_vcc_producer.reset();
}

void InstructionHazards::clear_valu_sgpr_hazards(SgprHazardState &state) {
  state.valu_hazards.reset();
  state.valu_producers.clear();
}

void InstructionHazards::clear_valu_vcc_hazard(SgprHazardState &state) {
  state.vcc_hazard = static_cast<uint8_t>(state.vcc_hazard & ~kSgprHazardValu);
  state.valu_vcc_producer.reset();
}

void InstructionHazards::apply_sgpr_hazard_wait(SgprHazardState &state, uint32_t depctr) {
  constexpr uint32_t kDepctrVaVccShift = 1;
  constexpr uint32_t kDepctrVaSdstShift = 9;
  constexpr uint32_t kDepctrVaVccWidth = 1;
  constexpr uint32_t kDepctrVaSdstWidth = 3;

  if (drains_sa_sdst(depctr)) {
    clear_salu_sgpr_hazards(state);
  }
  if (depctr_field(depctr, kDepctrVaVccShift, kDepctrVaVccWidth) == 0) {
    clear_valu_vcc_hazard(state);
  }
  if (depctr_field(depctr, kDepctrVaSdstShift, kDepctrVaSdstWidth) == 0) {
    clear_valu_sgpr_hazards(state);
  }
}

void InstructionHazards::clear_all_sgpr_hazards(SgprHazardState &state) {
  clear_salu_sgpr_hazards(state);
  clear_valu_sgpr_hazards(state);
  clear_valu_vcc_hazard(state);
}

void InstructionHazards::apply_sgpr_hazard_memory_cull(SgprHazardState &state,
                                                       const Instruction &inst) {
  const auto mnemonic = inst.mnemonic();
  if (!is_scalar_memory_op(inst) && !is_nonflat_vmem_op(mnemonic)) {
    return;
  }
  clear_all_sgpr_hazards(state);
}

bool InstructionHazards::apply_sgpr_hazard_ds_nop_cull(SgprHazardState &state,
                                                       std::string_view mnemonic) {
  constexpr uint8_t kWave32DsNopCullCount = 4;
  if (mnemonic != "ds_nop") {
    state.consecutive_ds_nops = 0;
    return false;
  }

  if (state.consecutive_ds_nops < kWave32DsNopCullCount) {
    ++state.consecutive_ds_nops;
  }
  if (state.consecutive_ds_nops >= kWave32DsNopCullCount) {
    state.tracked_pairs.reset();
    state.tracked_vcc = false;
  }
  return true;
}

bool InstructionHazards::is_scalar_alu(const Instruction &inst) {
  const auto mnemonic = inst.mnemonic();
  return mnemonic.starts_with("s_") && !inst.is_waitcnt() && !inst.is_barrier() &&
         !inst.is_branch() && !is_scalar_memory_op(inst);
}

bool InstructionHazards::has_implicit_registers(const Instruction &inst) {
  RegisterSet registers;
  inst.implicit_uses(registers);
  inst.implicit_defs(registers);
  return !registers.none();
}

bool InstructionHazards::instruction_has_register_operand(const Instruction &inst) {
  if (has_implicit_registers(inst) || inst.mnemonic() == "s_setreg_imm32_b32") {
    return true;
  }
  for (int i = 0; i < inst.num_dst_operands(); ++i) {
    const Operand *operand = inst.dst_operand(i);
    if (operand != nullptr &&
        (operand->to_register_ref() || operand->to_special_reg_class() ||
         (operand->has_register_selector() && operand->encoding_value() >= 235 &&
          operand->encoding_value() <= 239))) {
      return true;
    }
  }
  for (int i = 0; i < inst.num_src_operands(); ++i) {
    const Operand *operand = inst.src_operand(i);
    if (operand != nullptr &&
        (operand->to_register_ref() || operand->to_special_reg_class() ||
         (operand->has_register_selector() && operand->encoding_value() >= 235 &&
          operand->encoding_value() <= 239))) {
      return true;
    }
  }
  return false;
}

bool InstructionHazards::instruction_waits_for_valu_sgpr_writes(const Instruction &inst) {
  // Scalar memory is handled by apply_sgpr_hazard_memory_cull(). For SALU,
  // model the issue stall used by LLVM's
  // AMDGPUInsertDelayAlu::instructionWaitsForSGPRWrites: any explicit or
  // implicit register operand waits for VA_SDST==0, even when unrelated to
  // the outstanding destination. This deliberately differs from the more
  // conservative data-dependency repair in AMDGPUWaitSGPRHazards; see
  // llvm-project#131111 and llvm-project#145728.
  return !is_scalar_memory_op(inst) && inst.mnemonic().starts_with("s_") &&
         instruction_has_register_operand(inst);
}

bool InstructionHazards::is_va_vdst_expiring_instruction(const Instruction &inst) {
  const auto mnemonic = inst.mnemonic();
  const bool vmem = mnemonic.starts_with("flat_") || mnemonic.starts_with("global_") ||
                    mnemonic.starts_with("scratch_") || mnemonic.starts_with("buffer_") ||
                    mnemonic.starts_with("tbuffer_") || mnemonic.starts_with("image_");
  const bool ds = mnemonic.starts_with("ds_") && !is_dsdir(inst);
  return vmem || ds || mnemonic == "export";
}

void InstructionHazards::track_sgpr_uses(SgprHazardState &state, const RegisterSet &uses) {
  uses.for_each([&](RegisterRef ref) {
    if (ref.cls == RegClass::SGPR) {
      state.tracked_pairs.set(sgpr_pair(ref));
    }
  });
}

bool InstructionHazards::operand_is_vcc(const Operand *op) {
  if (op == nullptr) {
    return false;
  }
  const auto ref = op->to_register_ref();
  return (ref && ref->cls == RegClass::VCC) || op->to_special_reg_class() == RegClass::VCC ||
         (op->has_register_selector() && (op->encoding_value() == amdgpu::kVccSelectorFirst ||
                                          op->encoding_value() == amdgpu::kVccSelectorLast));
}

bool InstructionHazards::instruction_uses_vcc_explicit(const Instruction &inst) {
  for (int i = 0; i < inst.num_src_operands(); ++i) {
    if (operand_is_vcc(inst.src_operand(i))) {
      return true;
    }
  }
  return false;
}

bool InstructionHazards::instruction_defines_vcc_explicit(const Instruction &inst) {
  for (int i = 0; i < inst.num_dst_operands(); ++i) {
    if (operand_is_vcc(inst.dst_operand(i))) {
      return true;
    }
  }
  return false;
}

bool InstructionHazards::has_sgpr_def(const RegisterSet &defs) {
  bool result = false;
  defs.for_each([&](RegisterRef ref) {
    if (ref.cls == RegClass::SGPR) {
      result = true;
    }
  });
  return result;
}

bool InstructionHazards::instruction_uses_vcc_implicit(const Instruction &inst) {
  const std::string_view mnemonic = inst.mnemonic();
  constexpr uint16_t kVopdXyEncodingId = 0x32;
  constexpr uint16_t kVopdCndmaskOp = 9;
  const bool vopd_xy_uses_vcc =
      inst.encoding_id() == kVopdXyEncodingId &&
      ((inst.opcode() >> 8u) == kVopdCndmaskOp || (inst.opcode() & 0xffu) == kVopdCndmaskOp);
  return mnemonic == "v_cndmask_b32_e32" || mnemonic == "v_add_co_ci_u32_e32" ||
         mnemonic == "v_sub_co_ci_u32_e32" || mnemonic == "v_subrev_co_ci_u32_e32" ||
         vopd_xy_uses_vcc;
}

bool InstructionHazards::instruction_defines_vcc_implicit(const Instruction &inst,
                                                          const RegisterSet &defs) {
  const std::string_view mnemonic = inst.mnemonic();
  if (mnemonic.starts_with("v_cmp_") && !has_sgpr_def(defs)) {
    return true;
  }
  return mnemonic == "v_add_co_ci_u32_e32" || mnemonic == "v_sub_co_ci_u32_e32" ||
         mnemonic == "v_subrev_co_ci_u32_e32";
}

bool InstructionHazards::instruction_uses_vcc(const Instruction &inst) {
  RegisterSet uses;
  inst.implicit_uses(uses);
  return uses.contains({RegClass::VCC, 0, 1}) || instruction_uses_vcc_explicit(inst) ||
         instruction_uses_vcc_implicit(inst);
}

void InstructionHazards::set_sgpr_hazard(SgprHazardState &state, RegisterRef ref, bool is_valu,
                                         const SgprHazardProducer &producer) {
  if (ref.cls != RegClass::SGPR || ref.index >= 128) {
    return;
  }
  if (!state.tracked_pairs.test(sgpr_pair(ref))) {
    return;
  }

  if (is_valu) {
    state.valu_hazards.set(ref.index);
    state.valu_producers.insert_or_assign(ref.index, producer);
  } else {
    state.salu_hazards.set(ref.index);
    state.salu_producers.insert_or_assign(ref.index, producer);
  }
}

void InstructionHazards::set_vcc_hazard(SgprHazardState &state, bool is_valu,
                                        const SgprHazardProducer &producer) {
  if (!state.tracked_vcc) {
    return;
  }

  state.vcc_hazard = is_valu ? kSgprHazardValu : kSgprHazardSalu;
  if (is_valu) {
    state.valu_vcc_producer = producer;
    state.salu_vcc_producer.reset();
  } else {
    state.salu_vcc_producer = producer;
    state.valu_vcc_producer.reset();
  }
}

std::optional<RegClass> InstructionHazards::mask_branch_class(std::string_view mnemonic) {
  if (mnemonic == "s_cbranch_execz" || mnemonic == "s_cbranch_execnz") {
    return RegClass::EXEC;
  }
  if (mnemonic == "s_cbranch_vccz" || mnemonic == "s_cbranch_vccnz") {
    return RegClass::VCC;
  }
  return std::nullopt;
}

void InstructionHazards::step_sgpr(SgprHazardState &state, const Instruction &inst,
                                   const RegisterSet &defs, const RegisterSet &uses,
                                   const SgprHazardProducer &producer, const SgprReport &report) {
  if (instruction_waits_for_valu_sgpr_writes(inst)) {
    clear_valu_sgpr_hazards(state);
  }

  // SOPP VCC branches wait for VALU VCC, but may still consume a
  // SALU-written VCC that requires SA_SDST(0).
  const bool vcc_branch = mask_branch_class(inst.mnemonic()) == RegClass::VCC;
  const bool is_salu = vcc_branch || is_scalar_alu(inst);
  const bool is_valu = is_vector_alu(inst);
  if (!is_salu && !is_valu) {
    return;
  }

  const bool uses_vcc = vcc_branch || instruction_uses_vcc(inst);
  const bool defines_vcc = instruction_defines_vcc(inst, defs);
  if (is_salu && uses_vcc) {
    clear_valu_vcc_hazard(state);
  }
  if (report) {
    uses.for_each([&](RegisterRef ref) {
      if (ref.cls != RegClass::SGPR || ref.index >= 128 ||
          !state.tracked_pairs.test(sgpr_pair(ref))) {
        return;
      }
      // RDNA4 ISA 5.7. A SALU write to a tracked pair must be
      // guarded before either a SALU or a VALU reads that word.
      if (state.salu_hazards.test(ref.index)) {
        const auto it = state.salu_producers.find(ref.index);
        report(it == state.salu_producers.end() ? nullptr : &it->second, ref, "depctr_sa_sdst");
      }
      if (is_valu && state.valu_hazards.test(ref.index)) {
        const auto it = state.valu_producers.find(ref.index);
        report(it == state.valu_producers.end() ? nullptr : &it->second, ref, "depctr_va_sdst");
      }
    });
    if (uses_vcc && state.tracked_vcc) {
      const RegisterRef vcc{RegClass::VCC, 0, 1};
      if (state.vcc_hazard & kSgprHazardSalu) {
        report(state.salu_vcc_producer ? &*state.salu_vcc_producer : nullptr, vcc,
               "depctr_sa_sdst");
      }
      if (is_valu && (state.vcc_hazard & kSgprHazardValu)) {
        report(state.valu_vcc_producer ? &*state.valu_vcc_producer : nullptr, vcc, "depctr_va_vcc");
      }
    }
  }

  if (is_valu) {
    track_sgpr_uses(state, uses);
    if (uses_vcc) {
      state.tracked_vcc = true;
    }
  }

  defs.for_each([&](RegisterRef ref) { set_sgpr_hazard(state, ref, is_valu, producer); });
  if (defines_vcc) {
    set_vcc_hazard(state, is_valu, producer);
  }
}

std::string InstructionHazards::reg_name(RegisterRef ref) {
  const char *prefix = "?";
  switch (ref.cls) {
  case RegClass::SGPR:
    prefix = "s";
    break;
  case RegClass::VGPR:
    prefix = "v";
    break;
  case RegClass::ACC_VGPR:
    prefix = "acc";
    break;
  case RegClass::FLAT_SCRATCH:
    return ref.index == 1 ? "flat_scratch_hi" : "flat_scratch";
  case RegClass::EXEC:
    return ref.index == 1 ? "exec_hi" : "exec";
  case RegClass::VCC:
    return ref.index == 1 ? "vcc_hi" : "vcc";
  case RegClass::SCC:
    return "scc";
  case RegClass::MODE:
    return "mode";
  case RegClass::PC:
    return "memory operation";
  case RegClass::M0:
    return "m0";
  case RegClass::TTMP:
    prefix = "ttmp";
    break;
  }
  if (ref.width <= 1) {
    return std::string(prefix) + std::to_string(ref.index);
  }
  return std::string(prefix) + "[" + std::to_string(ref.index) + ":" +
         std::to_string(ref.index + ref.width - 1) + "]";
}

namespace {
// Keep one entry per static producer and rule. Use stable order for CFG
// equality. A join takes possible aliases and the largest remaining deficit.
void add_window(SpacingWindows &dst, const SpacingWindow &window) {
  auto key = [](const SpacingWindow &w) { return std::pair(w.producer.section_offset, w.rule); };
  auto it = std::ranges::lower_bound(dst, key(window), {}, key);
  if (it == dst.end() || key(*it) != key(window)) {
    dst.insert(it, window);
    return;
  }
  it->defs |= window.defs;
  it->inputs |= window.inputs;
  it->vcc_words |= window.vcc_words;
  it->via_dgemm |= window.via_dgemm;
  it->remaining = std::max(it->remaining, window.remaining);
  it->active_remaining = std::max(it->active_remaining, window.active_remaining);
  it->implies_active_exec &= window.implies_active_exec;
}

// Dense VOP3P matrix instructions, CDNA1/2 ISA 7.2, CDNA3 7.5, CDNA4 7.6.
// CDNA1 uses a distinct accumulator pipeline. On CDNA2-4 an ordinary
// VALU and factors A/B use the same deadline. Memory and C can differ.
struct MfmaTiming {
  uint8_t valu = 0;
  uint8_t memory = 0;
  uint8_t same_c = 0;
  uint8_t overlap_c = 0;
  uint8_t passes = 0; // SGEMM and XDL
  bool xdl = false;

  bool dgemm() const { return valu && !passes; }

  uint8_t accumulator(MfmaTiming reader, bool same_opcode, bool exact, IsaFamily arch) const {
    if (arch == IsaFamily::Cdna1)
      return exact && passes == reader.passes ? 0 : 2;
    if (same_opcode && exact)
      return same_c;
    if (!xdl && reader.xdl) {
      // CDNA3 Table 37 distinguishes partial SGEMM -> XDL C
      // overlap from exact forwarding. DGEMM and CDNA4 need no wait.
      if (arch == IsaFamily::Cdna3 && passes && !(exact && passes == reader.passes))
        return overlap_c;
      return 0;
    }
    if (arch == IsaFamily::Cdna2 && xdl && !reader.xdl)
      return passes + 1;
    // A two-pass XDL on gfx950 needs one extra state only for XDL C.
    if (xdl && passes == 2 && arch == IsaFamily::Cdna4 && reader.xdl)
      return 4;
    return overlap_c;
  }
};

bool cdna3_or_4(IsaFamily arch) { return arch == IsaFamily::Cdna3 || arch == IsaFamily::Cdna4; }

MfmaTiming mfma_timing(amdgpu::Operation op, IsaFamily arch) {
  if (!arch_is_cdna_4_or_lower(arch))
    return {};
  const auto legacy = [arch](uint8_t passes) -> MfmaTiming {
    // On gfx908 the largest window is the transfer from AGPR to VGPR.
    // gfx90a unified the two banks and groups FP32 with the other XDLs.
    if (arch == IsaFamily::Cdna1)
      return {uint8_t(passes + 2), 0, 0, 2, passes, true};
    const uint8_t states = passes + 3;
    return {states, states, 0, passes, passes, true};
  };
  const auto sgemm = [](uint8_t passes) -> MfmaTiming {
    const uint8_t states = passes + 2;
    return {states, states, uint8_t(passes == 2 ? 2 : 0), passes, passes};
  };
  const auto xdl = [arch](uint8_t passes) -> MfmaTiming {
    const uint8_t states = passes + 3 + (arch == IsaFamily::Cdna4 && passes != 2);
    return {states, states, uint8_t(passes == 2 ? 2 : 0), uint8_t(states - 2), passes, true};
  };
  using enum amdgpu::Operation;
  switch (op) {
  case V_MFMA_F32_4X4X1F32:
  case V_MFMA_F32_4X4X2BF16:
  case V_MFMA_F32_4X4X4BF16_1K:
  case V_MFMA_F32_4X4X4F16:
  case V_MFMA_I32_4X4X4I8:
    return legacy(2);
  case V_MFMA_F32_16X16X16BF16_1K:
  case V_MFMA_F32_16X16X16F16:
  case V_MFMA_F32_16X16X1F32:
  case V_MFMA_F32_16X16X2BF16:
  case V_MFMA_F32_16X16X4BF16_1K:
  case V_MFMA_F32_16X16X4F16:
  case V_MFMA_F32_16X16X4F32:
  case V_MFMA_F32_16X16X8BF16:
  case V_MFMA_I32_16X16X16I8:
  case V_MFMA_I32_16X16X4I8:
    return legacy(8);
  case V_MFMA_F32_32X32X1F32:
  case V_MFMA_F32_32X32X2BF16:
  case V_MFMA_F32_32X32X2F32:
  case V_MFMA_F32_32X32X4BF16:
  case V_MFMA_F32_32X32X4BF16_1K:
  case V_MFMA_F32_32X32X4F16:
  case V_MFMA_F32_32X32X8BF16_1K:
  case V_MFMA_F32_32X32X8F16:
  case V_MFMA_I32_32X32X4I8:
  case V_MFMA_I32_32X32X8I8:
    return legacy(16);
  case V_MFMA_F64_4X4X4F64:
  case V_MFMA_F64_4X4X4_4B_F64:
    return {6, 9, 4, 4};
  case V_MFMA_F64_16X16X4F64:
  case V_MFMA_F64_16X16X4_F64:
    return arch == IsaFamily::Cdna4 ? MfmaTiming{19, 18, 0, 17} : MfmaTiming{11, 18, 0, 9};
  case V_MFMA_F32_4X4X1_16B_F32:
    return sgemm(2);
  case V_MFMA_F32_16X16X1_4B_F32:
  case V_MFMA_F32_16X16X4_F32:
    return sgemm(8);
  case V_MFMA_F32_32X32X1_2B_F32:
  case V_MFMA_F32_32X32X2_F32:
    return sgemm(16);
  case V_MFMA_F32_4X4X4_16B_F16:
  case V_MFMA_F32_4X4X4_16B_BF16:
  case V_MFMA_I32_4X4X4_16B_I8:
    return xdl(2);
  case V_MFMA_F32_16X16X8_XF32:
  case V_MFMA_F32_16X16X16_F16:
  case V_MFMA_F32_16X16X16_BF16:
  case V_MFMA_F32_16X16X32_F16:
  case V_MFMA_F32_16X16X32_BF16:
  case V_MFMA_F32_16X16X32_FP8_FP8:
  case V_MFMA_F32_16X16X32_FP8_BF8:
  case V_MFMA_F32_16X16X32_BF8_FP8:
  case V_MFMA_F32_16X16X32_BF8_BF8:
  case V_MFMA_I32_16X16X32_I8:
  case V_MFMA_I32_16X16X64_I8:
    return xdl(4);
  case V_MFMA_F32_16X16X4_4B_F16:
  case V_MFMA_F32_16X16X4_4B_BF16:
  case V_MFMA_I32_16X16X4_4B_I8:
  case V_MFMA_F32_32X32X4_XF32:
  case V_MFMA_F32_32X32X8_F16:
  case V_MFMA_F32_32X32X8_BF16:
  case V_MFMA_F32_32X32X16_F16:
  case V_MFMA_F32_32X32X16_BF16:
  case V_MFMA_F32_32X32X16_FP8_FP8:
  case V_MFMA_F32_32X32X16_FP8_BF8:
  case V_MFMA_F32_32X32X16_BF8_FP8:
  case V_MFMA_F32_32X32X16_BF8_BF8:
  case V_MFMA_I32_32X32X16_I8:
  case V_MFMA_I32_32X32X32_I8:
    return xdl(8);
  case V_MFMA_F32_32X32X4_2B_F16:
  case V_MFMA_F32_32X32X4_2B_BF16:
  case V_MFMA_I32_32X32X4_2B_I8:
    return xdl(16);
  default:
    return {};
  }
}

bool selects_vskip(const Operand &operand) {
  const auto slice = amdgpu::decode_hwreg_slice(operand.encoding_value());
  return slice.id == amdgpu::MODE_HWREG && slice.begin <= amdgpu::MODE_VSKIP_SHIFT &&
         slice.begin + slice.width > amdgpu::MODE_VSKIP_SHIFT;
}

bool selects_mode(const Operand &operand) {
  return amdgpu::decode_hwreg_slice(operand.encoding_value()).id == amdgpu::MODE_HWREG;
}

bool sets_mode(const Instruction &inst) {
  using enum amdgpu::Operation;
  return (inst.amdgpu_operation() == S_SETREG_B32 ||
          inst.amdgpu_operation() == S_SETREG_IMM32_B32) &&
         selects_mode(*inst.dst_operand(0));
}

bool wide_store(amdgpu::Operation op) {
  using enum amdgpu::Operation;
  switch (op) {
  case GLOBAL_STORE_DWORDX3:
  case GLOBAL_STORE_DWORDX4:
  case GLOBAL_ATOMIC_CMPSWAP_X2:
  case FLAT_STORE_DWORDX3:
  case FLAT_STORE_DWORDX4:
  case FLAT_ATOMIC_CMPSWAP_X2:
  case SCRATCH_STORE_DWORDX3:
  case SCRATCH_STORE_DWORDX4:
  case SCRATCH_ATOMIC_CMPSWAP_X2:
  case BUFFER_STORE_DWORDX3:
  case BUFFER_STORE_DWORDX4:
  case BUFFER_STORE_FORMAT_XYZ:
  case BUFFER_STORE_FORMAT_XYZW:
  case TBUFFER_STORE_FORMAT_XYZ:
  case TBUFFER_STORE_FORMAT_XYZW:
  case BUFFER_ATOMIC_CMPSWAP_X2:
    return true;
  default:
    return false;
  }
}

// Only the data tuple of these instructions is wider than two VGPRs.
// For SGPR SOFFSET follow LLVM's gfx940-family rule (measured on gfx950,
// llvm-project#197267). The ISA 4.5 table lists zero for this case.
struct StoreData {
  RegisterRef reg;
  uint8_t states;
};

std::optional<StoreData> wide_store_data(const Instruction &inst, IsaFamily arch) {
  amdgpu::RegisterModifiers mods;
  inst.amdgpu_register_modifiers(mods);
  uint8_t states = cdna3_or_4(arch) ? 2 : 1;
  if (mods.buffer_offset) {
    const auto offset = mods.buffer_offset->to_register_ref();
    if (offset && offset->cls == RegClass::SGPR)
      --states;
  }
  if (!states)
    return std::nullopt;
  for (int i = 0; i < inst.num_src_operands(); ++i) {
    const auto reg = inst.src_operand(i)->to_register_ref();
    if (reg && reg->width > 2 && (reg->cls == RegClass::VGPR || reg->cls == RegClass::ACC_VGPR))
      return StoreData{*reg, states};
  }
  return std::nullopt;
}

bool shifts_result(const Instruction &inst, const amdgpu::RegisterModifiers &mods) {
  if (mods.sdwa)
    return (mods.dst_selection >= 1 && mods.dst_selection <= 3) || mods.dst_selection == 5;
  // VOP3 OPSEL[3] selects the high destination half. In VOP3P
  // the same encoding bit selects source halves instead.
  if (!inst.num_dst_operands() || !inst.raw_encoding() ||
      inst.size() != sizeof(amdgpu::Vop3MachineInst) ||
      inst.encoding_id() < cdna3::encoding::kVop3 || inst.encoding_id() >= cdna3::encoding::kVop3p)
    return false;
  amdgpu::Vop3MachineInst enc;
  std::memcpy(&enc, inst.raw_encoding(), sizeof(enc));
  const auto bits = inst.dst_operand(0)->size_bits();
  return (bits == 16 && (enc.op_sel & 8)) || (bits == 8 && (enc.op_sel & 12));
}

// CDNA1-4 ISA 4.5. Inspect explicit scalar selectors so that predication,
// carry-in and condition masks do not look like reads of a scalar constant.
template <typename Report>
void check_scalar_sources(const Instruction &inst, const amdgpu::RegisterModifiers &mods,
                          const SpacingWindow &w, bool extended, Report report) {
  const auto &written = w.defs;
  using enum amdgpu::Operation;
  const auto op = inst.amdgpu_operation();
  const RegisterRef vcc{RegClass::VCC, 0, 1}, exec{RegClass::EXEC, 0, 1};
  if ((op == V_DIV_FMAS_F32 || op == V_DIV_FMAS_F64) && written.contains(vcc))
    report("VCC to DIV_FMAS", 4, vcc);
  for (int i = 0; i < inst.num_src_operands(); ++i) {
    const auto &src = *inst.src_operand(i);
    if (!src.has_register_selector() || (i == 2 && mods.src2_is_wave_mask))
      continue;
    const auto sel = src.encoding_value();
    if (sel == 251 || sel == 252) {
      const auto mask = sel == 251 ? vcc : exec;
      if (written.contains(mask))
        report("VALU to mask zero test", 5, mask);
      continue;
    }
    const bool lane =
        (op == V_READLANE_B32 || op == V_WRITELANE_B32) && i == inst.num_src_operands() - 1;
    if (sel == amdgpu::kExecSelectorFirst || sel == amdgpu::kExecSelectorLast) {
      if (extended && written.contains(exec))
        report("EXEC as scalar data", 2, exec);
    } else if (sel == amdgpu::kVccSelectorFirst || sel == amdgpu::kVccSelectorLast) {
      const auto half = static_cast<uint16_t>(sel - amdgpu::kVccSelectorFirst);
      const uint8_t read = src.size_bits() > 32 ? 3u : 1u << half;
      // On older GFX9 the single-state row is specifically *mixed*
      // VCC and numbered SGPR accesses. There is no general SGPR
      // data-read restriction as on gfx942/950. Lane selects are separate.
      if ((extended || lane || !w.named_vcc) && (read & w.vcc_words))
        report(lane ? "VALU to lane select" : "VCC as scalar data", lane ? 4 : 1,
               RegisterRef{RegClass::VCC, half, 1});
    } else if (auto reg = src.to_register_ref(); reg && reg->cls == RegClass::SGPR) {
      for (unsigned j = 0; j < reg->width; ++j) {
        const RegisterRef word{RegClass::SGPR, uint16_t(reg->index + j), 1};
        if (written.contains(word)) {
          if (extended || lane)
            report(lane ? "VALU to lane select" : "VALU to scalar data", lane ? 4 : 2, word);
          else if (w.named_vcc)
            report("VCC as scalar data", 1, word);
        }
      }
    }
  }
}

// VCC occupies a single RegisterSet bit. Keep its dword mask too so
// writing VCC_HI does not conflict with a use of VCC_LO.
uint8_t named_vcc_words(const Instruction &inst, bool write) {
  uint8_t words = 0;
  const int count = write ? inst.num_dst_operands() : inst.num_src_operands();
  for (int i = 0; i < count; ++i) {
    const Operand *op = write ? inst.dst_operand(i) : inst.src_operand(i);
    if (InstructionHazards::operand_is_vcc(op)) {
      if (op->size_bits() > 32 || !op->has_register_selector())
        return 3;
      words |= op->encoding_value() == amdgpu::kVccSelectorLast ? 2 : 1;
    }
  }
  return words;
}

// Numbered writes can also affect VCCZ and named reads. Expand named
// writes into the matching physical dwords for numbered reads. At a
// shared entry consider every SGPR allocation covered by its descriptors.
uint8_t vcc_aliases(RegisterSet &scalars, uint8_t named, const SpacingIssue &issue) {
  uint8_t words = named;
  if (issue.min_sgprs) {
    const auto first = cdna3::sgpr_alias_end(issue.min_sgprs);
    const auto last = std::max(first, cdna3::sgpr_alias_end(issue.max_sgprs));
    for (uint32_t end = first; end <= last && end <= amdgpu::kFlatScratchSelectorFirst; end += 16) {
      for (unsigned i = 0; i < 2; ++i) {
        const RegisterRef word{RegClass::SGPR, uint16_t(cdna3::vcc_base(end) + i), 1};
        if (named & (1u << i))
          scalars.expand(word);
        if (scalars.contains(word))
          words |= 1u << i;
      }
    }
  }
  if (words)
    scalars.expand({RegClass::VCC, 0, 1});
  return words;
}

RegisterSet select(const RegisterSet &regs, RegClass cls) {
  RegisterSet out;
  regs.for_each([&](RegisterRef reg) {
    if (reg.cls == cls)
      out.expand(reg);
  });
  return out;
}
} // namespace

bool InstructionHazards::starts_spacing(const Instruction &inst, IsaFamily arch) {
  using enum amdgpu::Operation;
  const bool gfx9 = arch_is_cdna_4_or_lower(arch);
  if (inst.flags() & VALU) {
    // RDNA1-4 require a VALU between a compare that writes EXEC and
    // a PERMLANE. Confirm the destination in step_spacing.
    return gfx9 || arch == IsaFamily::Cdna5 || inst.mnemonic().starts_with("v_cmp");
  }
  if (!gfx9) {
    // GFX10 VMEM floating-point atomics sample the denorm mode late.
    return (arch == IsaFamily::Rdna1 || arch == IsaFamily::Rdna2) && (inst.flags() & VMEM) &&
           inst.mnemonic().find("_atomic_f") != std::string_view::npos;
  }
  const auto op = inst.amdgpu_operation();
  if (op == S_SETVSKIP || sets_mode(inst) || wide_store(op))
    return true;
  if ((inst.flags() & SALU) && inst.num_dst_operands()) {
    const auto &dst = *inst.dst_operand(0);
    return (dst.has_register_selector() && dst.encoding_value() == amdgpu::kLegacyM0Selector) ||
           dst.to_special_reg_class() == RegClass::M0;
  }
  return false;
}

void InstructionHazards::drain_va_vdst(SpacingWindows &windows) {
  std::erase_if(windows, [](const SpacingWindow &w) { return w.drained_by_va_vdst(); });
}

void InstructionHazards::drain_idle(SpacingWindows &windows) {
  std::erase_if(windows,
                [](const SpacingWindow &w) { return w.rule != SpacingRule::ComparePermlane; });
}

bool InstructionHazards::needs_matrix_inputs(const Instruction &inst, IsaFamily arch,
                                             rj_code_target_id_t target) {
  if (arch_is_cdna_4_or_lower(arch))
    return mfma_timing(inst.amdgpu_operation(), arch).valu ||
           (arch != IsaFamily::Cdna1 && inst.mnemonic().starts_with("v_dot"));
  return wmma_valu_wait_states(inst, arch, target);
}

std::optional<SpacingViolation> InstructionHazards::check_vskip(const SpacingWindows &windows,
                                                                const Instruction &inst) {
  std::optional<SpacingViolation> violation;
  if (inst.is_vskip_affected()) {
    for (const auto &w : windows) {
      if (w.rule == SpacingRule::SetregVskip && (!violation || w.remaining > violation->remaining))
        violation = SpacingViolation{w.producer,
                                     "MODE.VSKIP to vector operation",
                                     {RegClass::MODE, 0, 1},
                                     false,
                                     w.remaining};
    }
  }
  return violation;
}

bool HalfReads::needed(const SpacingWindows &windows, const Instruction &inst) {
  return (inst.flags() & VALU) && !inst.is_transcendental() &&
         std::ranges::any_of(windows, [](const auto &w) { return w.result_bytes != 0xf; });
}

void InstructionHazards::merge_spacing(SpacingWindows &dst, const SpacingWindows &src) {
  for (const auto &w : src)
    add_window(dst, w);
}

std::string SpacingViolation::message() const {
  std::ostringstream os;
  os << rule << " requires " << unsigned(remaining);
  if (unit == Unit::NonNopValu) {
    os << " independent non-NOP VALU (v_mov_b32 of the PERMLANE source to itself)";
  } else if (unit == Unit::Valu || unit == Unit::ValuWithNonNop) {
    os << (remaining == 1 ? " independent VALU slot" : " independent VALU slots");
    if (unit == Unit::ValuWithNonNop)
      os << " (include a non-NOP VALU for VCMPX to PERMLANE)";
    else
      os << " (v_nop per slot)";
  } else {
    os << (remaining == 1 ? " wait state" : " wait states") << " (";
    if (remaining > 16)
      os << "s_nop 15, ";
    os << "s_nop " << unsigned((remaining - 1) % 16) << ")";
  }
  if (reg.cls == RegClass::PC) {
    os << " before issue";
    return os.str();
  }
  os << " before " << (overwrite ? "overwrite" : "read") << " of "
     << InstructionHazards::reg_name(reg);
  return os.str();
}

std::optional<SpacingViolation>
InstructionHazards::step_spacing(SpacingWindows &windows, const Instruction &inst,
                                 const RegisterSet &defs, const RegisterSet &uses, IsaFamily arch,
                                 rj_code_target_id_t target, SpacingIssue issue, uint64_t pc,
                                 const std::string *section, uint64_t file_offset) {
  using enum amdgpu::Operation;
  const bool valu = inst.flags() & VALU;
  const bool cdna5 = arch == IsaFamily::Cdna5;
  const bool extended = cdna3_or_4(arch);
  const bool matrix = inst.flags() & MATRIX_REGISTER_ACCESSES;
  const bool memory = inst.flags() & (VMEM | LDS);
  const bool trans = inst.is_transcendental();
  const auto op = inst.amdgpu_operation();
  const auto mfma = mfma_timing(op, arch);
  const bool permute = arch == IsaFamily::Cdna4 && inst.mnemonic().starts_with("v_permlane");
  amdgpu::RegisterModifiers modifiers;
  if (valu && arch_is_cdna_4_or_lower(arch))
    inst.amdgpu_register_modifiers(modifiers);

  // Test the consumer before counting its issue. Keep the largest
  // deficit and any restriction on the kind of VALU that can fill it.
  using Unit = SpacingViolation::Unit;
  bool needs_non_nop = false;
  auto violation = check_vskip(windows, inst);
  for (auto &w : windows) {
    const bool permlane = w.rule == SpacingRule::ComparePermlane;
    const bool counts_valu = cdna5 || permlane;
    if (counts_valu && issue.active_exec)
      w.remaining = w.active_remaining;
    const auto remaining = counts_valu && !issue.must_issue ? w.active_remaining : w.remaining;
    const unsigned elapsed = w.duration - remaining;
    const auto report = [&](std::string_view reason, unsigned states,
                            std::optional<RegisterRef> reg, bool overwrite = false) {
      if (!reg || states <= elapsed)
        return;
      needs_non_nop |= permlane;
      if (violation && states - elapsed <= violation->remaining &&
          !(violation->unit == Unit::NonNopValu && !permlane))
        return;
      const Unit unit = permlane ? Unit::NonNopValu : cdna5 ? Unit::Valu : Unit::WaitState;
      violation =
          SpacingViolation{w.producer, reason, *reg, overwrite, uint8_t(states - elapsed), unit};
    };
    if (issue.may_issue && remaining &&
        (permlane || !violation || remaining > violation->remaining ||
         violation->unit == Unit::NonNopValu)) {
      const auto read = [&](std::string_view reason, unsigned states, const RegisterSet &sources) {
        if (states > elapsed)
          report(reason, states, w.defs.first_intersection(sources));
      };
      const auto write = [&](std::string_view reason, unsigned states) {
        if (states > elapsed)
          report(reason, states, w.inputs.first_intersection(defs), true);
      };
      switch (w.rule) {
      case SpacingRule::ComparePermlane:
        if (inst.mnemonic().starts_with("v_permlane"))
          report("VCMPX to PERMLANE", 1, RegisterRef{RegClass::EXEC, 0, 1});
        break;
      case SpacingRule::FpAtomicDenorm:
        if (op == S_DENORM_MODE)
          report("FP atomic to DENORM_MODE", 3, RegisterRef{RegClass::MODE, 0, 1}, true);
        break;
      case SpacingRule::VectorResult:
        if (memory && w.via_dgemm)
          read("VALU to memory across DGEMM", 2, uses);
        if (modifiers.dpp)
          read("VALU to DPP", 2, uses);
        if (arch == IsaFamily::Cdna1 && w.operation == V_ACCVGPR_READ && memory)
          read("Accumulator read to memory", 2, uses);
        if (arch == IsaFamily::Cdna1 && op == V_ACCVGPR_WRITE)
          read("VALU to accumulator write", 2, uses);
        if (extended && op == V_READLANE_B32)
          read("VALU to readlane", 1, uses);
        if (permute)
          read("VALU to permlane", 2, uses);
        if (mfma.valu && issue.matrix) {
          read("VALU to MFMA", 2, issue.matrix->factors);
          // For C the ISA specifies architectural VGPRs. SuperAssembler
          // also treats an AGPR used only as C as a forwarding case.
          const auto c = w.defs.first_intersection(issue.matrix->accumulator);
          if (c && c->cls == RegClass::VGPR)
            report("VALU to MFMA", 2, c);
        }
        break;
      case SpacingRule::ExecResult: {
        const RegisterRef exec{RegClass::EXEC, 0, 1};
        if (modifiers.dpp)
          report("EXEC to DPP", 5, exec);
        if (valu) {
          if (extended &&
              (op == V_READFIRSTLANE_B32 || op == V_READLANE_B32 || op == V_WRITELANE_B32))
            report("EXEC to lane operation", 4, exec);
          if (arch == IsaFamily::Cdna1 && op == V_ACCVGPR_WRITE)
            report("EXEC to accumulator write", 4, exec);
          if (mfma.valu)
            report("EXEC to MFMA", 4, exec);
          if (permute)
            report("EXEC to permlane", 4, exec);
          check_scalar_sources(inst, modifiers, w, extended, report);
        }
        break;
      }
      case SpacingRule::ScalarResult:
        if (inst.flags() & VMEM) {
          const auto reg = w.defs.first_intersection(uses);
          if (reg && (reg->cls != RegClass::VCC || (named_vcc_words(inst, false) & w.vcc_words)))
            report("VALU to VMEM", 5, reg);
        }
        if (valu)
          check_scalar_sources(inst, modifiers, w, extended, report);
        break;
      case SpacingRule::M0Write:
        if (op == DS_READ_ADDTID_B32 || op == DS_WRITE_ADDTID_B32 || op == S_SENDMSG ||
            inst.mnemonic().starts_with("s_movrel") || is_cdna_lds_dma_load(inst, arch) ||
            (arch != IsaFamily::Cdna4 && inst.mnemonic().starts_with("ds_gws_")))
          report("SALU to M0 consumer", 1, RegisterRef{RegClass::M0, 0, 1});
        break;
      case SpacingRule::SetregMode:
      case SpacingRule::SetregVskip:
        if ((op == S_GETREG_B32 && selects_mode(*inst.src_operand(0))) || sets_mode(inst))
          report("SETREG to MODE access", 2, RegisterRef{RegClass::MODE, 0, 1}, op != S_GETREG_B32);
        break;
      case SpacingRule::SetVskip:
        if (op == S_GETREG_B32 && selects_vskip(*inst.src_operand(0)))
          report("VSKIP to MODE read", 2, RegisterRef{RegClass::MODE, 0, 1});
        break;
      case SpacingRule::WideStore:
        // An asynchronous load defines its VGPR on return. Its issue is
        // not an overwrite of store data.
        if (!inst.is_memory_wait_producer())
          write("Wide store data", valu ? w.duration : 1);
        break;
      case SpacingRule::TransResult:
        if (valu && !trans)
          read("TRANS to VALU", 1, uses);
        break;
      case SpacingRule::ShiftedResult:
        if (valu)
          read("Shifted result to VALU", 1, uses);
        break;
      case SpacingRule::DotResult:
        if (op == w.operation && issue.matrix) {
          read("Dot product to A/B", 3, issue.matrix->factors);
        } else if (valu || memory) {
          read("Dot product result", 3, uses);
          write("Dot product result", 3);
        }
        break;
      case SpacingRule::AccWrite:
        if (mfma.valu && issue.matrix) {
          read("Accumulator write to A/B", 3, issue.matrix->factors);
          read("Accumulator write to C", 1, issue.matrix->accumulator);
        } else if (op == V_ACCVGPR_READ) {
          read("Accumulator write to read", 3, uses);
        }
        break;
      case SpacingRule::MfmaResult: {
        const auto timing = mfma_timing(w.operation, arch);
        // FP64 matrix and vector FMA share an issue restriction even
        // when their register tuples are independent.
        if (timing.dgemm() && (op == V_FMA_F64 || op == V_FMAC_F64))
          report("DGEMM to FP64 FMA", 2, RegisterRef{RegClass::PC, 0, 1});
        if (mfma.valu && issue.matrix) {
          read("MFMA result to A/B", arch == IsaFamily::Cdna1 ? 4 : timing.valu,
               issue.matrix->factors);
          const auto &acc = issue.matrix->accumulator;
          // Equal unions of possible indexed tuples need not select the
          // same tuple. Forward only one complete physical result.
          const bool exact = w.matrix_width == inst.dst_operand(0)->size_bits() / 32 &&
                             w.defs == acc && acc.size() == w.matrix_width;
          read("MFMA result to C", timing.accumulator(mfma, w.operation == op, exact, arch), acc);
        } else if (arch == IsaFamily::Cdna1) {
          if (op == V_ACCVGPR_READ) {
            read("MFMA result", timing.passes + 2, uses);
          } else if (op == V_ACCVGPR_WRITE) {
            report("MFMA result", timing.passes - 1, w.defs.first_intersection(defs), true);
            if (timing.passes > 2)
              write("MFMA accumulator", timing.passes - 3);
          }
        } else if (valu && !matrix) {
          read("MFMA result", timing.valu, uses);
          report("MFMA result", timing.valu, w.defs.first_intersection(defs), true);
          if (timing.xdl)
            // MI200 lists 11/19 for the long WAR windows. LLVM uses
            // 7/15. Keep the ISA requirement, independently of RAW.
            write("MFMA accumulator",
                  arch == IsaFamily::Cdna2 && timing.passes > 2 ? timing.valu : timing.passes - 1);
        } else if (memory) {
          read("MFMA result", timing.memory, uses);
        }
        break;
      }
      case SpacingRule::TransCoexecution:
      case SpacingRule::WmmaCoexecution: {
        const bool is_trans = w.rule == SpacingRule::TransCoexecution;
        if (!valu || (is_trans ? trans : matrix))
          break;
        const auto reason = is_trans ? "TRANS co-execution" : "WMMA co-execution";
        const auto &sources = !issue.half_reads || w.result_bytes == 0xf ? uses
                              : w.result_bytes == 3                      ? issue.half_reads->low
                                                                         : issue.half_reads->high;
        read(reason, w.duration, sources);
        const auto partial = w.input_bytes != 0xf ? cdna5::true16_destination_bytes(inst) : 0;
        if (!partial || (partial & w.input_bytes))
          write(reason, w.duration);
        break;
      }
      }
    }
    // GFX9 counts instruction wait states. CDNA5 only counts issued
    // VALUs. An unchanged EXEC can prove issue relative to a live TRANS.
    unsigned slots = 0;
    if (w.rule == SpacingRule::SetregVskip && inst.is_vskip_affected())
      continue; // Only non-vector instructions separate MODE.VSKIP and vector issue.
    if (w.rule == SpacingRule::WideStore && op == S_WAITCNT) {
      // On gfx9, vmcnt covers both reads and writes. A generic flat
      // access can also go to LDS, which requires lgkmcnt.
      const auto wait = explicit_wait_fields(inst, arch);
      const bool flat = w.operation == FLAT_STORE_DWORDX3 || w.operation == FLAT_STORE_DWORDX4 ||
                        w.operation == FLAT_ATOMIC_CMPSWAP_X2;
      if (wait.succeeded() && wait.value() &&
          (*wait.value())[static_cast<size_t>(WaitCounterKind::Load)] == 0 &&
          (!flat || (*wait.value())[static_cast<size_t>(WaitCounterKind::Ds)] == 0)) {
        w.remaining = w.active_remaining = 0;
        continue;
      }
    }
    // An intervening VALU or a memory-counter wait also expires the
    // GFX10 denorm hazard. A dependency-counter wait does not.
    if (w.rule == SpacingRule::FpAtomicDenorm &&
        ((valu && (issue.must_issue || (issue.may_issue && w.implies_active_exec))) ||
         op == S_WAITCNT || op == S_WAITCNT_VMCNT || op == S_WAITCNT_VSCNT ||
         op == S_WAITCNT_EXPCNT || op == S_WAITCNT_LGKMCNT)) {
      w.remaining = w.active_remaining = 0;
      continue;
    }
    // On gfx90a the scheduler misses the VALU-to-memory interlock
    // when DGEMM intervenes.
    if (arch == IsaFamily::Cdna2 && mfma.dgemm() && issue.may_issue &&
        w.rule == SpacingRule::VectorResult)
      w.via_dgemm = true;
    // S_VERSION may issue together with the next instruction.
    if (op == S_VERSION)
      continue;
    // SQ can discard V_NOP on the VCMPX/PERMLANE path.
    const bool separator = valu && !(permlane && op == V_NOP);
    if (!counts_valu) {
      slots = op == amdgpu::Operation::S_NOP && inst.raw_encoding()
                  ? 1 + (inst.raw_encoding()[0] & 15)
                  : 1;
    } else if (separator && (issue.must_issue || (issue.may_issue && w.implies_active_exec))) {
      slots = 1;
    }
    w.remaining -= std::min<unsigned>(w.remaining, slots);
    const auto active_slots = counts_valu && separator && issue.may_issue ? 1u : slots;
    w.active_remaining -= std::min<unsigned>(w.active_remaining, active_slots);
    if (issue.writes_exec) {
      w.implies_active_exec = false;
      w.active_remaining = w.remaining;
    }
  }
  std::erase_if(windows, [](const SpacingWindow &w) { return !w.remaining; });
  if (needs_non_nop && violation->unit == Unit::Valu)
    violation->unit = Unit::ValuWithNonNop;
  if (!issue.may_issue || !starts_spacing(inst, arch))
    return violation;

  const uint8_t wmma = cdna5 ? wmma_valu_wait_states(inst, arch, target) : 0;
  const bool compare = !arch_is_cdna_4_or_lower(arch) && valu && issue.writes_exec &&
                       inst.mnemonic().starts_with("v_cmp");
  if (valu && !compare && (arch_is_rdna(arch) || (cdna5 && !wmma && !trans)))
    return violation;
  const SgprHazardProducer producer{section ? *section : "", pc, file_offset,
                                    section ? inst.disassemble() : ""};
  const auto add = [&](SpacingRule rule, uint8_t slots, const RegisterSet &out,
                       const RegisterSet &inputs = {}, uint8_t vcc_words = 0,
                       bool named_vcc = false) {
    if (out.none() && inputs.none())
      return;
    const bool active = (trans || rule == SpacingRule::FpAtomicDenorm) && !issue.writes_exec;
    SpacingWindow window{rule, slots, slots, active, producer, out, inputs};
    window.operation = op;
    window.vcc_words = vcc_words;
    window.named_vcc = named_vcc;
    if (rule == SpacingRule::MfmaResult)
      window.matrix_width = static_cast<uint8_t>(inst.dst_operand(0)->size_bits() / 32);
    if (rule == SpacingRule::TransCoexecution) {
      if (const auto partial = cdna5::true16_destination_bytes(inst))
        window.result_bytes = partial;
      if (inst.num_src_operands() == 1 && inst.src_operand(0)->size_bits() == 16)
        window.input_bytes = amdgpu::valu_operand_bytes(inst, *inst.src_operand(0), 0);
    }
    // Concrete visits to the same PC can select different physical registers.
    if (section)
      add_window(windows, window);
    else
      windows.push_back(std::move(window));
  };
  if (compare) {
    RegisterSet exec;
    exec.expand({RegClass::EXEC, 0, 1});
    add(SpacingRule::ComparePermlane, 1, exec);
    return violation;
  }
  if (arch_is_rdna(arch)) {
    RegisterSet mode;
    mode.expand({RegClass::MODE, 0, 1});
    if (!issue.empty_exec)
      add(SpacingRule::FpAtomicDenorm, 3, {}, mode);
    return violation;
  }

  auto out = select(defs, RegClass::VGPR);
  if (cdna5) {
    // CDNA5 ISA 5.7.2 and 7.12.1. TRANS protects its inputs and output.
    // Dense WMMA also protects its output against overwrite. SRC2 (C)
    // is consumed separately and is not a delayed A/B input.
    if (trans)
      add(SpacingRule::TransCoexecution, 1, out, select(uses, RegClass::VGPR));
    if (wmma && issue.matrix && !out.none())
      add(SpacingRule::WmmaCoexecution, wmma, out, issue.matrix->factors | out);
    return violation;
  }

  if (!valu) {
    if (op == S_SETVSKIP || sets_mode(inst)) {
      RegisterSet mode;
      mode.expand({RegClass::MODE, 0, 1});
      const auto rule = op == S_SETVSKIP                      ? SpacingRule::SetVskip
                        : selects_vskip(*inst.dst_operand(0)) ? SpacingRule::SetregVskip
                                                              : SpacingRule::SetregMode;
      add(rule, 2, mode);
    } else if (wide_store(op)) {
      if (const auto store = wide_store_data(inst, arch)) {
        RegisterSet data;
        data.expand(store->reg);
        add(SpacingRule::WideStore, store->states, {}, data & uses);
      }
    } else if (defs.contains({RegClass::M0, 0, 1})) {
      add(SpacingRule::M0Write, 1, select(defs, RegClass::M0));
    }
    return violation;
  }

  // CDNA1-4 ISA 4.5. CDNA3/4 also distinguish scalar data, zero
  // tests and lane selectors from predicate and carry operands.
  if (issue.writes_exec) {
    RegisterSet exec;
    exec.expand({RegClass::EXEC, 0, 1});
    add(SpacingRule::ExecResult, 5, exec);
  }
  auto scalars = select(defs, RegClass::SGPR);
  uint8_t named = named_vcc_words(inst, true);
  if (!named && defs.contains({RegClass::VCC, 0, 1}))
    named = 3;
  const uint8_t vcc_words = named || !scalars.none() ? vcc_aliases(scalars, named, issue) : 0;
  out |= select(defs, RegClass::ACC_VGPR);
  add(SpacingRule::ScalarResult, 5, scalars, {}, vcc_words, named != 0);
  if (mfma.valu) {
    add(SpacingRule::MfmaResult, std::max(mfma.valu, mfma.memory), out,
        mfma.xdl && issue.matrix ? issue.matrix->accumulator : RegisterSet{});
  } else if (arch == IsaFamily::Cdna1 && op == V_ACCVGPR_WRITE) {
    add(SpacingRule::AccWrite, 3, out);
  } else if (arch != IsaFamily::Cdna1 && inst.mnemonic().starts_with("v_dot")) {
    add(SpacingRule::DotResult, 3, out, out);
  } else {
    add(SpacingRule::VectorResult, 2, out);
    if (extended && trans)
      add(SpacingRule::TransResult, 1, out);
    if (extended && shifts_result(inst, modifiers))
      add(SpacingRule::ShiftedResult, 1, out);
  }
  return violation;
}

} // namespace rocjitsu::waitcheck_detail
