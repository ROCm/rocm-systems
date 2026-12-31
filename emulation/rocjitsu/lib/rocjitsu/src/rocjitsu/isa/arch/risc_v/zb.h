// Copyright (c) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/risc_v/encodings.h"
#include "rocjitsu/isa/arch/risc_v/operand.h"

#include <cstdint>

namespace rocjitsu {
namespace risc_v {
namespace detail {

// Zbs Extension

class BclrInst : public RType {
public:
  explicit BclrInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class BclriInst : public IType {
public:
  explicit BclriInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
  Operand shamt_;
};

class BextInst : public RType {
public:
  explicit BextInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class BextiInst : public IType {
public:
  explicit BextiInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
  Operand shamt_;
};

class BinvInst : public RType {
public:
  explicit BinvInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class BinviInst : public IType {
public:
  explicit BinviInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
  Operand shamt_;
};

class BsetInst : public RType {
public:
  explicit BsetInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class BsetiInst : public IType {
public:
  explicit BsetiInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
  Operand shamt_;
};

// Zba Extension

class Sh1addInst : public RType {
public:
  explicit Sh1addInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class Sh2addInst : public RType {
public:
  explicit Sh2addInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class Sh3addInst : public RType {
public:
  explicit Sh3addInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class AdduwInst : public RType {
public:
  explicit AdduwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class Sh1adduwInst : public RType {
public:
  explicit Sh1adduwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class Sh2adduwInst : public RType {
public:
  explicit Sh2adduwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class Sh3adduwInst : public RType {
public:
  explicit Sh3adduwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class SlliuwInst : public IType {
public:
  explicit SlliuwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
  Operand shamt_;
};

// Zbb Extension

class ClzInst : public IType {
public:
  explicit ClzInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class CtzInst : public IType {
public:
  explicit CtzInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class CpopInst : public IType {
public:
  explicit CpopInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class ClzwInst : public IType {
public:
  explicit ClzwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class CtzwInst : public IType {
public:
  explicit CtzwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class CpopwInst : public IType {
public:
  explicit CpopwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class SextbInst : public IType {
public:
  explicit SextbInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class SexthInst : public IType {
public:
  explicit SexthInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class MinInst : public RType {
public:
  explicit MinInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class MinuInst : public RType {
public:
  explicit MinuInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class MaxInst : public RType {
public:
  explicit MaxInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class MaxuInst : public RType {
public:
  explicit MaxuInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class OrcbInst : public IType {
public:
  explicit OrcbInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

// Zbkb Extension

class AndnInst : public RType {
public:
  explicit AndnInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class OrnInst : public RType {
public:
  explicit OrnInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class XnorInst : public RType {
public:
  explicit XnorInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class RolInst : public RType {
public:
  explicit RolInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class RorInst : public RType {
public:
  explicit RorInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class RoriInst : public IType {
public:
  explicit RoriInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
  Operand shamt_;
};

class PackInst : public RType {
public:
  explicit PackInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class PackhInst : public RType {
public:
  explicit PackhInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class Brev8Inst : public IType {
public:
  explicit Brev8Inst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class Rev8Inst : public IType {
public:
  explicit Rev8Inst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
};

class RolwInst : public RType {
public:
  explicit RolwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class RorwInst : public RType {
public:
  explicit RorwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

class RoriwInst : public IType {
public:
  explicit RoriwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_op_;
  Operand shamt_;
};

class PackwInst : public RType {
public:
  explicit PackwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd_;
  Operand rs1_;
  Operand rs2_;
};

} // namespace detail
} // namespace risc_v
} // namespace rocjitsu
