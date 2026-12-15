// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/waitcheck/instruction_hazards.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/partial_trans.h"
#include "rocjitsu/isa/arch/amdgpu/shared/machine_insts_cdna.h"
#include "rocjitsu/isa/arch/amdgpu/shared/register_modifiers.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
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
bool coexecution(SpacingRule rule) {
  return rule == SpacingRule::TransCoexecution || rule == SpacingRule::WmmaCoexecution;
}
std::string_view rule_name(SpacingRule rule) {
  switch (rule) {
  case SpacingRule::DppSource:
    return "VALU to DPP";
  case SpacingRule::DppExec:
    return "EXEC to DPP";
  case SpacingRule::VmemScalar:
    return "VALU to VMEM";
  case SpacingRule::ReadLane:
    return "VALU to readlane";
  case SpacingRule::TransResult:
    return "TRANS to VALU";
  case SpacingRule::MfmaResult:
    return "MFMA result";
  case SpacingRule::TransCoexecution:
    return "TRANS co-execution";
  case SpacingRule::WmmaCoexecution:
    return "WMMA co-execution";
  }
  return {};
}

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
  it->remaining = std::max(it->remaining, window.remaining);
  it->active_remaining = std::max(it->active_remaining, window.active_remaining);
  it->implies_active_exec &= window.implies_active_exec;
}

// CDNA3 ISA 7.5 and CDNA4 ISA 7.6, result dependencies for dense
// SGEMM and XDL. For an N-pass SGEMM the window is N+2. For XDL
// it is N+3, plus one on gfx950 except for the two-pass forms.
uint8_t mfma_result_wait_states(amdgpu::Operation op, IsaFamily arch) {
  if (arch != IsaFamily::Cdna3 && arch != IsaFamily::Cdna4)
    return 0;
  using enum amdgpu::Operation;
  switch (op) {
  case V_MFMA_F32_4X4X1_16B_F32:
    return 4;
  case V_MFMA_F32_16X16X1_4B_F32:
  case V_MFMA_F32_16X16X4_F32:
    return 10;
  case V_MFMA_F32_32X32X1_2B_F32:
  case V_MFMA_F32_32X32X2_F32:
    return 18;
  case V_MFMA_F32_4X4X4_16B_F16:
  case V_MFMA_F32_4X4X4_16B_BF16:
  case V_MFMA_I32_4X4X4_16B_I8:
    return 5;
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
    return arch == IsaFamily::Cdna3 ? 7 : 8;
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
    return arch == IsaFamily::Cdna3 ? 11 : 12;
  case V_MFMA_F32_32X32X4_2B_F16:
  case V_MFMA_F32_32X32X4_2B_BF16:
  case V_MFMA_I32_32X32X4_2B_I8:
    return arch == IsaFamily::Cdna3 ? 19 : 20;
  default:
    return 0;
  }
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
  os << rule_name(rule) << " requires " << unsigned(remaining);
  if (coexecution(rule)) {
    os << (remaining == 1 ? " independent VALU slot" : " independent VALU slots")
       << " (v_nop per slot)";
  } else {
    os << (remaining == 1 ? " wait state" : " wait states") << " (";
    if (remaining > 16)
      os << "s_nop 15, ";
    os << "s_nop " << unsigned((remaining - 1) % 16) << ")";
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
  const bool valu = inst.flags() & VALU;
  const bool cdna5 = arch == IsaFamily::Cdna5;
  const bool matrix = inst.flags() & MATRIX_REGISTER_ACCESSES;
  const bool trans = inst.is_transcendental();
  const auto op = inst.amdgpu_operation();
  amdgpu::RegisterModifiers modifiers;
  if (valu && !cdna5 && !windows.empty())
    inst.amdgpu_register_modifiers(modifiers);

  // Test the consumer BEFORE counting its own issue. Report the largest
  // deficit so one repair covers all overlapping words at this instruction.
  std::optional<SpacingViolation> violation;
  for (auto &w : windows) {
    bool reads = false, writes = false;
    switch (w.rule) {
    case SpacingRule::DppSource:
    case SpacingRule::DppExec:
      reads = bool(modifiers.dpp);
      break;
    case SpacingRule::VmemScalar:
      reads = inst.flags() & VMEM;
      break;
    case SpacingRule::ReadLane:
      reads = op == amdgpu::Operation::V_READLANE_B32;
      break;
    case SpacingRule::TransResult:
      reads = valu && !trans;
      break;
    case SpacingRule::MfmaResult:
      writes = valu && !matrix;
      reads = writes || (inst.flags() & (VMEM | LDS));
      break;
    case SpacingRule::TransCoexecution:
      reads = writes = valu && !trans;
      break;
    case SpacingRule::WmmaCoexecution:
      reads = writes = valu && !matrix;
      break;
    }
    // A conditional consumer can only race on paths where earlier
    // masked VALUs with the same EXEC issued. Unmasked consumers,
    // including lane reads, still need the worst-case deficit.
    if (cdna5 && issue.active_exec)
      w.remaining = w.active_remaining;
    const auto deficit = cdna5 && !issue.must_issue ? w.active_remaining : w.remaining;
    if (issue.may_issue && deficit && (!violation || deficit > violation->remaining)) {
      const auto &sources = !issue.half_reads || w.result_bytes == 0xf ? uses
                            : w.result_bytes == 3                      ? issue.half_reads->low
                                                                       : issue.half_reads->high;
      auto reg = reads ? w.defs.first_intersection(sources) : std::nullopt;
      if (reads && w.rule == SpacingRule::DppExec)
        reg = RegisterRef{RegClass::EXEC, 0, 1};
      const bool overwrite = !reg && writes;
      if (overwrite) {
        const auto partial = w.input_bytes != 0xf ? cdna5::true16_destination_bytes(inst) : 0;
        if (!partial || (partial & w.input_bytes))
          reg = w.inputs.first_intersection(defs);
      }
      if (reg)
        violation = SpacingViolation{w.producer, w.rule, *reg, overwrite, deficit};
    }
    // GFX9 counts instruction wait states. CDNA5 only counts issued
    // VALUs. An unchanged EXEC can prove issue relative to a live TRANS.
    unsigned slots = 0;
    if (!cdna5) {
      slots = op == amdgpu::Operation::S_NOP && inst.raw_encoding()
                  ? 1 + (inst.raw_encoding()[0] & 15)
                  : 1;
    } else if (valu && (issue.must_issue || (issue.may_issue && w.implies_active_exec))) {
      slots = 1;
    }
    w.remaining -= std::min<unsigned>(w.remaining, slots);
    const auto active_slots = cdna5 && valu && issue.may_issue ? 1u : slots;
    w.active_remaining -= std::min<unsigned>(w.active_remaining, active_slots);
    if (issue.writes_exec) {
      w.implies_active_exec = false;
      w.active_remaining = w.remaining;
    }
  }
  std::erase_if(windows, [](const SpacingWindow &w) { return !w.remaining; });
  if (!valu || !issue.may_issue)
    return violation;

  const uint8_t wmma = cdna5 ? wmma_valu_wait_states(inst, arch, target) : 0;
  if (cdna5 && !wmma && !trans)
    return violation;
  const SgprHazardProducer producer{section ? *section : "", pc, file_offset,
                                    section ? inst.disassemble() : ""};
  const auto add = [&](SpacingRule rule, uint8_t slots, const RegisterSet &out,
                       const RegisterSet &inputs = {}) {
    if (out.none() && inputs.none())
      return;
    SpacingWindow window{rule, slots, slots, trans && !issue.writes_exec, producer, out, inputs};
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
  auto out = select(defs, RegClass::VGPR);
  if (cdna5) {
    // CDNA5 ISA 5.7.2 and 7.12.1. TRANS protects its inputs and output.
    // Dense WMMA also protects its output against overwrite. SRC2 (C)
    // is consumed separately and is not a delayed A/B input.
    if (trans)
      add(SpacingRule::TransCoexecution, 1, out, select(uses, RegClass::VGPR));
    if (wmma && issue.wmma_factors && !out.none())
      add(SpacingRule::WmmaCoexecution, wmma, out, *issue.wmma_factors | out);
    return violation;
  }

  // CDNA1-4 ISA 4.5. The lane and TRANS rules first appear on CDNA3.
  add(SpacingRule::DppSource, 2, out);
  if (issue.writes_exec) {
    RegisterSet exec;
    exec.expand({RegClass::EXEC, 0, 1});
    add(SpacingRule::DppExec, 5, exec);
  }
  add(SpacingRule::VmemScalar, 5, select(defs, RegClass::SGPR));
  if (arch == IsaFamily::Cdna3 || arch == IsaFamily::Cdna4) {
    add(SpacingRule::ReadLane, 1, out);
    if (trans)
      add(SpacingRule::TransResult, 1, out);
  }
  if (const uint8_t states = mfma_result_wait_states(op, arch)) {
    // D can reside in either the ordinary or the accumulator bank.
    const auto result = out | select(defs, RegClass::ACC_VGPR);
    add(SpacingRule::MfmaResult, states, result, result);
  }
  return violation;
}

} // namespace rocjitsu::waitcheck_detail
