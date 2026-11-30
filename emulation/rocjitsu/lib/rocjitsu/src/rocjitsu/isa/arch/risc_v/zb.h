// Copyright (c) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_ISA_ARCH_RISC_V_ZB_H_
#define ROCJITSU_ISA_ARCH_RISC_V_ZB_H_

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
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class BclriInst : public IType {
public:
  explicit BclriInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
  Operand shamt;
};

class BextInst : public RType {
public:
  explicit BextInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class BextiInst : public IType {
public:
  explicit BextiInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
  Operand shamt;
};

class BinvInst : public RType {
public:
  explicit BinvInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class BinviInst : public IType {
public:
  explicit BinviInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
  Operand shamt;
};

class BsetInst : public RType {
public:
  explicit BsetInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class BsetiInst : public IType {
public:
  explicit BsetiInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
  Operand shamt;
};

// Zba Extension

class Sh1addInst : public RType {
public:
  explicit Sh1addInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class Sh2addInst : public RType {
public:
  explicit Sh2addInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class Sh3addInst : public RType {
public:
  explicit Sh3addInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class AdduwInst : public RType {
public:
  explicit AdduwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class Sh1adduwInst : public RType {
public:
  explicit Sh1adduwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class Sh2adduwInst : public RType {
public:
  explicit Sh2adduwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class Sh3adduwInst : public RType {
public:
  explicit Sh3adduwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class SlliuwInst : public IType {
public:
  explicit SlliuwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
  Operand shamt;
};

// Zbb Extension

class ClzInst : public IType {
public:
  explicit ClzInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class CtzInst : public IType {
public:
  explicit CtzInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class CpopInst : public IType {
public:
  explicit CpopInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class ClzwInst : public IType {
public:
  explicit ClzwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class CtzwInst : public IType {
public:
  explicit CtzwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class CpopwInst : public IType {
public:
  explicit CpopwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class SextbInst : public IType {
public:
  explicit SextbInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class SexthInst : public IType {
public:
  explicit SexthInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class MinInst : public RType {
public:
  explicit MinInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class MinuInst : public RType {
public:
  explicit MinuInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class MaxInst : public RType {
public:
  explicit MaxInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class MaxuInst : public RType {
public:
  explicit MaxuInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class OrcbInst : public IType {
public:
  explicit OrcbInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

// Zbkb Extension

class AndnInst : public RType {
public:
  explicit AndnInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class OrnInst : public RType {
public:
  explicit OrnInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class XnorInst : public RType {
public:
  explicit XnorInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class RolInst : public RType {
public:
  explicit RolInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class RorInst : public RType {
public:
  explicit RorInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class RoriInst : public IType {
public:
  explicit RoriInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
  Operand shamt;
};

class PackInst : public RType {
public:
  explicit PackInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class PackhInst : public RType {
public:
  explicit PackhInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class Brev8Inst : public IType {
public:
  explicit Brev8Inst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class Rev8Inst : public IType {
public:
  explicit Rev8Inst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
};

class RolwInst : public RType {
public:
  explicit RolwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class RorwInst : public RType {
public:
  explicit RorwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

class RoriwInst : public IType {
public:
  explicit RoriwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1_op;
  Operand shamt;
};

class PackwInst : public RType {
public:
  explicit PackwInst(uint32_t raw);
  void execute_impl(HartState &hart);

private:
  Operand rd;
  Operand rs1;
  Operand rs2;
};

} // namespace detail
} // namespace risc_v
} // namespace rocjitsu

#endif // ROCJITSU_ISA_ARCH_RISC_V_ZB_H_
