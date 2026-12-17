// Copyright (c) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/risc_v/zb.h"

#include "rocjitsu/vm/risc_v/hart_state.h"

#include <bit>

namespace rocjitsu {
namespace risc_v {
namespace detail {

// RISC-V bit-manipulation extensions: https://docs.riscv.org/reference/isa/unpriv/b-st-ext.html

// Zbs

BclrInst::BclrInst(uint32_t raw)
    : RType("bclr", raw, make_exec_fn<BclrInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void BclrInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t index = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_)) & 0x3f;
  hart.write_xreg(rd_.encoding_value_, rs1_val & ~(uint64_t{1} << index));
}

BclriInst::BclriInst(uint32_t raw)
    : IType("bclri", raw, make_exec_fn<BclriInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1),
      shamt_(6, OperandType::OPR_IMM, inst_.imm11_0 & 0x3f) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  src_operands_[1] = &shamt_;
  num_src_ = 2;
  num_dst_ = 1;
}

void BclriInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val & ~(uint64_t{1} << shamt_.encoding_value_));
}

BextInst::BextInst(uint32_t raw)
    : RType("bext", raw, make_exec_fn<BextInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void BextInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t index = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_)) & 0x3f;
  hart.write_xreg(rd_.encoding_value_, (rs1_val >> index) & uint64_t{1});
}

BextiInst::BextiInst(uint32_t raw)
    : IType("bexti", raw, make_exec_fn<BextiInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1),
      shamt_(6, OperandType::OPR_IMM, inst_.imm11_0 & 0x3f) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  src_operands_[1] = &shamt_;
  num_src_ = 2;
  num_dst_ = 1;
}

void BextiInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, (rs1_val >> shamt_.encoding_value_) & uint64_t{1});
}

BinvInst::BinvInst(uint32_t raw)
    : RType("binv", raw, make_exec_fn<BinvInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void BinvInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t index = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_)) & 0x3f;
  hart.write_xreg(rd_.encoding_value_, rs1_val ^ (uint64_t{1} << index));
}

BinviInst::BinviInst(uint32_t raw)
    : IType("binvi", raw, make_exec_fn<BinviInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1),
      shamt_(6, OperandType::OPR_IMM, inst_.imm11_0 & 0x3f) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  src_operands_[1] = &shamt_;
  num_src_ = 2;
  num_dst_ = 1;
}

void BinviInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val ^ (uint64_t{1} << shamt_.encoding_value_));
}

BsetInst::BsetInst(uint32_t raw)
    : RType("bset", raw, make_exec_fn<BsetInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void BsetInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t index = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_)) & 0x3f;
  hart.write_xreg(rd_.encoding_value_, rs1_val | (uint64_t{1} << index));
}

BsetiInst::BsetiInst(uint32_t raw)
    : IType("bseti", raw, make_exec_fn<BsetiInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1),
      shamt_(6, OperandType::OPR_IMM, inst_.imm11_0 & 0x3f) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  src_operands_[1] = &shamt_;
  num_src_ = 2;
  num_dst_ = 1;
}

void BsetiInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val | (uint64_t{1} << shamt_.encoding_value_));
}

// Zba

Sh1addInst::Sh1addInst(uint32_t raw)
    : RType("sh1add", raw, make_exec_fn<Sh1addInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void Sh1addInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, (rs1_val << 1) + rs2_val);
}

Sh2addInst::Sh2addInst(uint32_t raw)
    : RType("sh2add", raw, make_exec_fn<Sh2addInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void Sh2addInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, (rs1_val << 2) + rs2_val);
}

Sh3addInst::Sh3addInst(uint32_t raw)
    : RType("sh3add", raw, make_exec_fn<Sh3addInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void Sh3addInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, (rs1_val << 3) + rs2_val);
}

AdduwInst::AdduwInst(uint32_t raw)
    : RType("add.uw", raw, make_exec_fn<AdduwInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void AdduwInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_)) & 0xFFFFFFFFULL;
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val + rs2_val);
}

Sh1adduwInst::Sh1adduwInst(uint32_t raw)
    : RType("sh1add.uw", raw, make_exec_fn<Sh1adduwInst>()),
      rd_(64, OperandType::OPR_GPR, inst_.rd), rs1_(64, OperandType::OPR_GPR, inst_.rs1),
      rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void Sh1adduwInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_)) & 0xFFFFFFFFULL;
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, (rs1_val << 1) + rs2_val);
}

Sh2adduwInst::Sh2adduwInst(uint32_t raw)
    : RType("sh2add.uw", raw, make_exec_fn<Sh2adduwInst>()),
      rd_(64, OperandType::OPR_GPR, inst_.rd), rs1_(64, OperandType::OPR_GPR, inst_.rs1),
      rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void Sh2adduwInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_)) & 0xFFFFFFFFULL;
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, (rs1_val << 2) + rs2_val);
}

Sh3adduwInst::Sh3adduwInst(uint32_t raw)
    : RType("sh3add.uw", raw, make_exec_fn<Sh3adduwInst>()),
      rd_(64, OperandType::OPR_GPR, inst_.rd), rs1_(64, OperandType::OPR_GPR, inst_.rs1),
      rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void Sh3adduwInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_)) & 0xFFFFFFFFULL;
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, (rs1_val << 3) + rs2_val);
}

SlliuwInst::SlliuwInst(uint32_t raw)
    : IType("slli.uw", raw, make_exec_fn<SlliuwInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1),
      shamt_(6, OperandType::OPR_IMM, inst_.imm11_0 & 0x3f) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  src_operands_[1] = &shamt_;
  num_src_ = 2;
  num_dst_ = 1;
}

void SlliuwInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_)) & 0xFFFFFFFFULL;
  hart.write_xreg(rd_.encoding_value_, rs1_val << shamt_.encoding_value_);
}

// Zbb

ClzInst::ClzInst(uint32_t raw)
    : IType("clz", raw, make_exec_fn<ClzInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void ClzInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, std::countl_zero(rs1_val));
}

CtzInst::CtzInst(uint32_t raw)
    : IType("ctz", raw, make_exec_fn<CtzInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void CtzInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, std::countr_zero(rs1_val));
}

CpopInst::CpopInst(uint32_t raw)
    : IType("cpop", raw, make_exec_fn<CpopInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void CpopInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, std::popcount(rs1_val));
}

ClzwInst::ClzwInst(uint32_t raw)
    : IType("clzw", raw, make_exec_fn<ClzwInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void ClzwInst::execute_impl(HartState &hart) {
  uint32_t rs1_val = static_cast<uint32_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, std::countl_zero(rs1_val));
}

CtzwInst::CtzwInst(uint32_t raw)
    : IType("ctzw", raw, make_exec_fn<CtzwInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void CtzwInst::execute_impl(HartState &hart) {
  uint32_t rs1_val = static_cast<uint32_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, std::countr_zero(rs1_val));
}

CpopwInst::CpopwInst(uint32_t raw)
    : IType("cpopw", raw, make_exec_fn<CpopwInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void CpopwInst::execute_impl(HartState &hart) {
  uint32_t rs1_val = static_cast<uint32_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, std::popcount(rs1_val));
}

SextbInst::SextbInst(uint32_t raw)
    : IType("sext.b", raw, make_exec_fn<SextbInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void SextbInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, static_cast<int64_t>(static_cast<int8_t>(rs1_val)));
}

SexthInst::SexthInst(uint32_t raw)
    : IType("sext.h", raw, make_exec_fn<SexthInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void SexthInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, static_cast<int64_t>(static_cast<int16_t>(rs1_val)));
}

MinInst::MinInst(uint32_t raw)
    : RType("min", raw, make_exec_fn<MinInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void MinInst::execute_impl(HartState &hart) {
  int64_t rs1_val = static_cast<int64_t>(hart.read_xreg(rs1_.encoding_value_));
  int64_t rs2_val = static_cast<int64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val < rs2_val ? rs1_val : rs2_val);
}

MinuInst::MinuInst(uint32_t raw)
    : RType("minu", raw, make_exec_fn<MinuInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void MinuInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val < rs2_val ? rs1_val : rs2_val);
}

MaxInst::MaxInst(uint32_t raw)
    : RType("max", raw, make_exec_fn<MaxInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void MaxInst::execute_impl(HartState &hart) {
  int64_t rs1_val = static_cast<int64_t>(hart.read_xreg(rs1_.encoding_value_));
  int64_t rs2_val = static_cast<int64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val > rs2_val ? rs1_val : rs2_val);
}

MaxuInst::MaxuInst(uint32_t raw)
    : RType("maxu", raw, make_exec_fn<MaxuInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void MaxuInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val > rs2_val ? rs1_val : rs2_val);
}

OrcbInst::OrcbInst(uint32_t raw)
    : IType("orc.b", raw, make_exec_fn<OrcbInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void OrcbInst::execute_impl(HartState &hart) {
  uint64_t value = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  uint64_t result = 0;
  for (int shift = 0; shift < 64; shift += 8) {
    if ((value >> shift) & 0xFF) {
      result |= uint64_t{0xFF} << shift;
    }
  }
  hart.write_xreg(rd_.encoding_value_, result);
}

// Instructions shared by Zbb and Zbkb, and Zbkb packing and bit reversal

AndnInst::AndnInst(uint32_t raw)
    : RType("andn", raw, make_exec_fn<AndnInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void AndnInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val & ~rs2_val);
}

OrnInst::OrnInst(uint32_t raw)
    : RType("orn", raw, make_exec_fn<OrnInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void OrnInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, rs1_val | ~rs2_val);
}

XnorInst::XnorInst(uint32_t raw)
    : RType("xnor", raw, make_exec_fn<XnorInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void XnorInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, ~(rs1_val ^ rs2_val));
}

RolInst::RolInst(uint32_t raw)
    : RType("rol", raw, make_exec_fn<RolInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void RolInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  int shift = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_)) & 0x3f;
  uint64_t result = std::rotl(rs1_val, shift);
  hart.write_xreg(rd_.encoding_value_, result);
}

RorInst::RorInst(uint32_t raw)
    : RType("ror", raw, make_exec_fn<RorInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void RorInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  int shift = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_)) & 0x3f;
  uint64_t result = std::rotr(rs1_val, shift);
  hart.write_xreg(rd_.encoding_value_, result);
}

RoriInst::RoriInst(uint32_t raw)
    : IType("rori", raw, make_exec_fn<RoriInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1),
      shamt_(6, OperandType::OPR_IMM, inst_.imm11_0 & 0x3f) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  src_operands_[1] = &shamt_;
  num_src_ = 2;
  num_dst_ = 1;
}

void RoriInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  uint64_t result = std::rotr(rs1_val, shamt_.encoding_value_);
  hart.write_xreg(rd_.encoding_value_, result);
}

PackInst::PackInst(uint32_t raw)
    : RType("pack", raw, make_exec_fn<PackInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void PackInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_,
                  (rs1_val & 0xFFFFFFFFULL) | ((rs2_val & 0xFFFFFFFFULL) << 32));
}

PackhInst::PackhInst(uint32_t raw)
    : RType("packh", raw, make_exec_fn<PackhInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void PackhInst::execute_impl(HartState &hart) {
  uint64_t rs1_val = static_cast<uint64_t>(hart.read_xreg(rs1_.encoding_value_));
  uint64_t rs2_val = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_));
  hart.write_xreg(rd_.encoding_value_, (rs1_val & 0xFF) | ((rs2_val & 0xFF) << 8));
}

Brev8Inst::Brev8Inst(uint32_t raw)
    : IType("brev8", raw, make_exec_fn<Brev8Inst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void Brev8Inst::execute_impl(HartState &hart) {
  uint64_t value = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  value = ((value & 0xAAAAAAAAAAAAAAAAULL) >> 1) | ((value & 0x5555555555555555ULL) << 1);
  value = ((value & 0xCCCCCCCCCCCCCCCCULL) >> 2) | ((value & 0x3333333333333333ULL) << 2);
  value = ((value & 0xF0F0F0F0F0F0F0F0ULL) >> 4) | ((value & 0x0F0F0F0F0F0F0F0FULL) << 4);
  hart.write_xreg(rd_.encoding_value_, value);
}

Rev8Inst::Rev8Inst(uint32_t raw)
    : IType("rev8", raw, make_exec_fn<Rev8Inst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  num_src_ = 1;
  num_dst_ = 1;
}

void Rev8Inst::execute_impl(HartState &hart) {
  uint64_t value = static_cast<uint64_t>(hart.read_xreg(rs1_op_.encoding_value_));
  value = ((value & 0x00FF00FF00FF00FFULL) << 8) | ((value & 0xFF00FF00FF00FF00ULL) >> 8);
  value = ((value & 0x0000FFFF0000FFFFULL) << 16) | ((value & 0xFFFF0000FFFF0000ULL) >> 16);
  value = (value << 32) | (value >> 32);
  hart.write_xreg(rd_.encoding_value_, value);
}

RolwInst::RolwInst(uint32_t raw)
    : RType("rolw", raw, make_exec_fn<RolwInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void RolwInst::execute_impl(HartState &hart) {
  uint32_t rs1_val = static_cast<uint32_t>(hart.read_xreg(rs1_.encoding_value_));
  int shift = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_)) & 0x1f;
  uint32_t result = std::rotl(rs1_val, shift);
  hart.write_xreg(rd_.encoding_value_, sext32(static_cast<int32_t>(result)));
}

RorwInst::RorwInst(uint32_t raw)
    : RType("rorw", raw, make_exec_fn<RorwInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void RorwInst::execute_impl(HartState &hart) {
  uint32_t rs1_val = static_cast<uint32_t>(hart.read_xreg(rs1_.encoding_value_));
  int shift = static_cast<uint64_t>(hart.read_xreg(rs2_.encoding_value_)) & 0x1f;
  uint32_t result = std::rotr(rs1_val, shift);
  hart.write_xreg(rd_.encoding_value_, sext32(static_cast<int32_t>(result)));
}

RoriwInst::RoriwInst(uint32_t raw)
    : IType("roriw", raw, make_exec_fn<RoriwInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_op_(64, OperandType::OPR_GPR, inst_.rs1),
      shamt_(5, OperandType::OPR_IMM, inst_.imm11_0 & 0x1f) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_op_;
  src_operands_[1] = &shamt_;
  num_src_ = 2;
  num_dst_ = 1;
}

void RoriwInst::execute_impl(HartState &hart) {
  uint32_t rs1_val = static_cast<uint32_t>(hart.read_xreg(rs1_op_.encoding_value_));
  uint32_t result = std::rotr(rs1_val, shamt_.encoding_value_);
  hart.write_xreg(rd_.encoding_value_, sext32(static_cast<int32_t>(result)));
}

PackwInst::PackwInst(uint32_t raw)
    : RType("packw", raw, make_exec_fn<PackwInst>()), rd_(64, OperandType::OPR_GPR, inst_.rd),
      rs1_(64, OperandType::OPR_GPR, inst_.rs1), rs2_(64, OperandType::OPR_GPR, inst_.rs2) {
  dst_operands_[0] = &rd_;
  src_operands_[0] = &rs1_;
  src_operands_[1] = &rs2_;
  num_src_ = 2;
  num_dst_ = 1;
}

void PackwInst::execute_impl(HartState &hart) {
  uint32_t rs1_val = static_cast<uint32_t>(hart.read_xreg(rs1_.encoding_value_));
  uint32_t rs2_val = static_cast<uint32_t>(hart.read_xreg(rs2_.encoding_value_));
  uint32_t result = (rs1_val & 0xFFFF) | ((rs2_val & 0xFFFF) << 16);
  hart.write_xreg(rd_.encoding_value_, sext32(static_cast<int32_t>(result)));
}

} // namespace detail
} // namespace risc_v
} // namespace rocjitsu
