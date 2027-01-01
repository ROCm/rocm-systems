// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file wmma_hazard_test.cpp
/// @brief gfx1250 WMMA co-execution spacing diagnostics (CDNA5 ISA section 7.12.1).

#include "compute_unit_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rocjitsu::test {
namespace {
using namespace amdgpu;

constexpr uint16_t kVgpr = 256;
constexpr uint16_t kZero = 128;
constexpr uint16_t kMinusOne = 193;
// A in v0, B in v16, D (and C) in v64, SWMMAC index in v40.
constexpr uint8_t kA = 0, kB = 16, kD = 64, kIndex = 40;

std::vector<uint32_t> words_of(std::span<const uint32_t> words) {
  return {words.begin(), words.end()};
}

struct WmmaOperands {
  uint8_t d = kD;
  uint16_t a = kVgpr + kA;
  uint16_t b = kVgpr + kB;
  /// C for a dense WMMA, or the SWMMAC index. Defaults to D.
  std::optional<uint16_t> src2 = std::nullopt;
  /// F8F6F4 matrix_a_fmt and matrix_b_fmt; 4 selects FP4.
  uint8_t a_format = 0;
  uint8_t b_format = 0;
};

std::vector<uint32_t> wmma(uint16_t op, const WmmaOperands &operands = {}) {
  const bool f8f6f4 = op == cdna5::kVWmmaF3216x16x128F8f6f4Vop3p;
  return words_of(cdna5::build_vop3p(
      op, {.vdst = operands.d,
           .opsel = operands.a_format,
           .opsel_hi_2 = static_cast<uint8_t>(operands.b_format >> 2),
           .src0 = operands.a,
           .src1 = operands.b,
           .src2 = operands.src2.value_or(kVgpr + operands.d),
           .opsel_hi = static_cast<uint8_t>(f8f6f4 ? operands.b_format & 3 : 3)}));
}
std::vector<uint32_t> v_nop() { return words_of(cdna5::build_vop1(cdna5::kVNopVop1)); }
std::vector<uint32_t> v_mov(uint8_t vdst, uint16_t src0) {
  return words_of(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = src0, .vdst = vdst}));
}
// v_xor_b32 vN, -1, vN, as in a FlipNegate operand negation.
std::vector<uint32_t> v_not(uint8_t reg) {
  return words_of(
      cdna5::build_vop2(cdna5::kVXorB32Vop2, {.src0 = kMinusOne, .vsrc1 = reg, .vdst = reg}));
}
std::vector<uint32_t> s_wait_alu(uint16_t simm16) {
  return words_of(cdna5::build_sopp(cdna5::kSWaitAluSopp, {.simm16 = simm16}));
}
// depctr_va_vdst(N) with every other dependency field left at "no wait".
constexpr uint16_t va_vdst(uint16_t n) { return static_cast<uint16_t>(n << 12 | 0x0fff); }

class WmmaHazardTest : public ::testing::Test {
protected:
  GpuMemory memory{"wmma_hazard_memory"};
  L2Cache l2{"wmma_hazard_l2"};
  std::unique_ptr<ComputeUnitCore> cu;
  Wavefront *wf = nullptr;
  std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);

  void setup(MemoryWaitDiagnostics setting = MemoryWaitDiagnostics::Warn,
             rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID, uint64_t entry = 0x1000) {
    ComputeUnitCore::Config config{};
    config.arch = rocjitsu::IsaFamily::Cdna5;
    config.target = target;
    config.wmma_hazard_diagnostics = setting;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 106;
    config.vgprs_per_wf = 512;
    ASSERT_NO_FATAL_FAILURE(initialize_compute_unit(cu, "wmma_hazard_cu", config, &memory, &l2));
    wf = cu->dispatch_wf(0, entry, 106, 512);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(0xffffffffu);
  }

  void issue(const std::vector<uint32_t> &words) {
    util::StringDiagnostic error;
    auto decoded = decoder->decode_window(words, 0, error.emitter());
    ASSERT_TRUE(decoded.succeeded()) << error.message();
    std::unique_ptr<Instruction> inst(std::move(decoded).value());
    ASSERT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
    wf->pc += inst->size();
  }
  void nops(unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
      ASSERT_NO_FATAL_FAILURE(issue(v_nop()));
    }
  }
  uint64_t hazards() const { return cu->wmma_hazard_diagnostic_count(); }
};

struct RuleCase {
  const char *name;
  uint16_t op;
  WmmaOperands operands;
  unsigned valu_slots;
  unsigned matrix_slots;
  bool swmmac = false;
};

// One opcode from each row of the table, plus both F8F6F4 format cases.
const std::array kRuleCases = {
    RuleCase{"f16", cdna5::kVWmmaF3216x16x32F16Vop3p, {}, 4, 5},
    RuleCase{"fp8_k64", cdna5::kVWmmaF3216x16x64Fp8Fp8Vop3p, {}, 1, 2},
    RuleCase{"fp8_k128", cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p, {}, 3, 4},
    RuleCase{"f8f6f4_fp8", cdna5::kVWmmaF3216x16x128F8f6f4Vop3p, {}, 3, 4},
    RuleCase{
        "f8f6f4_fp4", cdna5::kVWmmaF3216x16x128F8f6f4Vop3p, {.a_format = 4, .b_format = 4}, 1, 2},
    // Only both operands in FP4 select the shorter row.
    RuleCase{"f8f6f4_fp8_fp4", cdna5::kVWmmaF3216x16x128F8f6f4Vop3p, {.b_format = 4}, 3, 4},
    RuleCase{"f4_32x16", cdna5::kVWmmaF3232x16x128F4Vop3p, {}, 3, 4},
    RuleCase{"iu8", cdna5::kVWmmaI3216x16x64Iu8Vop3p, {}, 8, 9},
    RuleCase{
        "swmmac_f16", cdna5::kVSwmmacF3216x16x64F16Vop3p, {.src2 = kVgpr + kIndex}, 2, 3, true},
    RuleCase{
        "swmmac_iu8", cdna5::kVSwmmacI3216x16x128Iu8Vop3p, {.src2 = kVgpr + kIndex}, 4, 5, true},
};

TEST_F(WmmaHazardTest, EachTableRowRequiresItsSlotsBeforeTheDependentInstruction) {
  enum class Consumer { ReadD, WriteD, WriteB, WriteIndex, MatrixReadD };
  for (const auto &rule : kRuleCases) {
    for (auto consumer : {Consumer::ReadD, Consumer::WriteD, Consumer::WriteB, Consumer::WriteIndex,
                          Consumer::MatrixReadD}) {
      if (consumer == Consumer::WriteIndex && !rule.swmmac) {
        continue;
      }
      const bool matrix = consumer == Consumer::MatrixReadD;
      const unsigned required = matrix ? rule.matrix_slots : rule.valu_slots;
      for (unsigned slots : {required - 1, required}) {
        SCOPED_TRACE(
            std::format("{} consumer={} slots={}", rule.name, static_cast<int>(consumer), slots));
        ASSERT_NO_FATAL_FAILURE(setup());
        ASSERT_NO_FATAL_FAILURE(issue(wmma(rule.op, rule.operands)));
        ASSERT_NO_FATAL_FAILURE(nops(slots));
        switch (consumer) {
        case Consumer::ReadD:
          ASSERT_NO_FATAL_FAILURE(issue(v_mov(200, kVgpr + kD + 1)));
          break;
        case Consumer::WriteD:
          ASSERT_NO_FATAL_FAILURE(issue(v_mov(kD + 7, kZero)));
          break;
        case Consumer::WriteB:
          ASSERT_NO_FATAL_FAILURE(issue(v_mov(kB + 7, kZero)));
          break;
        case Consumer::WriteIndex:
          ASSERT_NO_FATAL_FAILURE(issue(v_mov(kIndex, kZero)));
          break;
        case Consumer::MatrixReadD: {
          auto operands = rule.operands;
          operands.a = kVgpr + kD;
          operands.d = 96;
          if (!rule.swmmac) {
            operands.src2.reset();
          }
          ASSERT_NO_FATAL_FAILURE(issue(wmma(rule.op, operands)));
          break;
        }
        }
        EXPECT_EQ(hazards(), slots < required ? 1u : 0u);
      }
    }
  }
}

TEST_F(WmmaHazardTest, ReportNamesTheRegistersCountsRuleAndSchedulingMode) {
  ASSERT_NO_FATAL_FAILURE(setup());
  // ESM2 with DISABLE_XDL_ARB_STALL, as set by the hipBLASLt gfx1250 kernels.
  wf->set_wave_sched_mode_raw(6);
  testing::internal::CaptureStderr();
  ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p)));
  ASSERT_NO_FATAL_FAILURE(issue(v_nop()));
  ASSERT_NO_FATAL_FAILURE(issue(v_not(kB + 15)));
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_EQ(hazards(), 1u);
  EXPECT_NE(log.find("wmma-hazard: "), std::string::npos) << log;
  EXPECT_NE(log.find("pc=0x100c: VALU overwrite of v31, matrix B of the WMMA at pc=0x1000, "
                     "after 1 VALU issue; 3 are required (CDNA5 ISA section 7.12.1, 16x16x128 "
                     "FP8/BF8 WMMA; DEP_MODE=2, DISABLE_XDL_ARB_STALL=1)."),
            std::string::npos)
      << log;
}

TEST_F(WmmaHazardTest, PartialOverlapReportsOnlyTheSharedRegister) {
  ASSERT_NO_FATAL_FAILURE(setup());
  testing::internal::CaptureStderr();
  ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p)));
  // v_mov_b64 v[71:72], 0 overwrites only the last register of D.
  ASSERT_NO_FATAL_FAILURE(
      issue(words_of(cdna5::build_vop1(cdna5::kVMovB64Vop1, {.src0 = kZero, .vdst = 71}))));
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_EQ(hazards(), 1u);
  EXPECT_NE(log.find("VALU overwrite of v71, matrix D"), std::string::npos) << log;
  // An adjacent but disjoint access is independent.
  ASSERT_NO_FATAL_FAILURE(setup());
  ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p)));
  ASSERT_NO_FATAL_FAILURE(
      issue(words_of(cdna5::build_vop1(cdna5::kVMovB64Vop1, {.src0 = kZero, .vdst = 72}))));
  EXPECT_EQ(hazards(), 0u);
}

TEST_F(WmmaHazardTest, IntermediateWmmasFillSlotsOfOlderWmmas) {
  // Two independent WMMAs separate the first WMMA's B from its overwrite,
  // as in a measured hipBLASLt DoubleStep schedule. Hardware stayed correct
  // with one, but the table still requires three slots.
  for (unsigned extra_nops : {0u, 1u}) {
    SCOPED_TRACE(extra_nops);
    ASSERT_NO_FATAL_FAILURE(setup());
    ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p)));
    for (uint8_t d : {96, 112}) {
      ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p,
                                         {.d = d, .a = kVgpr + 128, .b = kVgpr + 144})));
    }
    ASSERT_NO_FATAL_FAILURE(nops(extra_nops));
    ASSERT_NO_FATAL_FAILURE(issue(v_not(kB + 15)));
    EXPECT_EQ(hazards(), extra_nops ? 0u : 1u);
  }
}

TEST_F(WmmaHazardTest, OnlyAZeroVaVdstWaitRetiresTheWindow) {
  struct Case {
    const char *name;
    std::vector<uint32_t> between;
    uint64_t expected;
  };
  const std::array cases = {
      Case{"va_vdst(0)", s_wait_alu(va_vdst(0)), 0},
      Case{"va_vdst(1)", s_wait_alu(va_vdst(1)), 1},
      Case{"s_wait_idle", words_of(cdna5::build_sopp(cdna5::kSWaitIdleSopp)), 0},
      // Scalar instructions occupy no VALU slot.
      Case{"s_nop 15", words_of(cdna5::build_sopp(cdna5::kSNopSopp, {.simm16 = 15})), 1},
  };
  for (const auto &c : cases) {
    SCOPED_TRACE(c.name);
    ASSERT_NO_FATAL_FAILURE(setup());
    ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p)));
    ASSERT_NO_FATAL_FAILURE(issue(c.between));
    ASSERT_NO_FATAL_FAILURE(issue(v_not(kB + 15)));
    EXPECT_EQ(hazards(), c.expected);
  }
}

TEST_F(WmmaHazardTest, EmptyExecVaLuNeitherConflictsNorFillsASlot) {
  ASSERT_NO_FATAL_FAILURE(setup());
  ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x64Fp8Fp8Vop3p)));
  wf->set_exec(0);
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(kD, kZero)));
  EXPECT_EQ(hazards(), 0u);
  wf->set_exec(0xffffffffu);
  // The skipped move did not fill the single required slot.
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(200, kVgpr + kD)));
  EXPECT_EQ(hazards(), 1u);
}

TEST_F(WmmaHazardTest, HighBankRegistersUsePhysicalNumbers) {
  for (uint8_t consumer_bank : {0u, 1u}) {
    SCOPED_TRACE(consumer_bank);
    ASSERT_NO_FATAL_FAILURE(setup());
    testing::internal::CaptureStderr();
    // The WMMA writes D to v[266:273] and reads A, B and C from the low bank.
    wf->set_vgpr_msb_mode(0x40);
    ASSERT_NO_FATAL_FAILURE(
        issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p,
                   {.d = 10, .a = kVgpr + 128, .b = kVgpr + 144, .src2 = kVgpr + kD})));
    wf->set_vgpr_msb_mode(static_cast<uint8_t>(consumer_bank << 6));
    ASSERT_NO_FATAL_FAILURE(issue(v_mov(10, kZero)));
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_EQ(hazards(), consumer_bank);
    if (consumer_bank) {
      EXPECT_NE(log.find("VALU overwrite of v266, matrix D"), std::string::npos) << log;
    }
  }
}

TEST_F(WmmaHazardTest, RelativeMovesUseTheirM0Offsets) {
  struct Case {
    uint32_t m0;
    uint64_t expected;
  };
  // v_movrelsd_2_b32 v0, v0 reads v[M0[9:0]] and writes v[M0[25:16]].
  for (const auto c : {Case{200u << 16 | (kD + 2u), 1}, Case{(kD + 2u) << 16 | 201, 1},
                       Case{200u << 16 | 201, 0}}) {
    SCOPED_TRACE(c.m0);
    ASSERT_NO_FATAL_FAILURE(setup());
    ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p)));
    wf->set_m0(c.m0);
    ASSERT_NO_FATAL_FAILURE(
        issue(words_of(cdna5::build_vop1(cdna5::kVMovrelsd2B32Vop1, {.src0 = kVgpr, .vdst = 0}))));
    EXPECT_EQ(hazards(), c.expected);
  }
}

TEST_F(WmmaHazardTest, AccumulatorAndWmmaDestinationsAreOutsideTheTable) {
  ASSERT_NO_FATAL_FAILURE(setup());
  // C in v[96:103] differs from D.
  ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p, {.src2 = kVgpr + 96})));
  // A later XDL WMMA may read the older D as its C.
  ASSERT_NO_FATAL_FAILURE(
      issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p,
                 {.d = 160, .a = kVgpr + 128, .b = kVgpr + 144, .src2 = kVgpr + kD})));
  // The table does not constrain an overwrite of C.
  ASSERT_NO_FATAL_FAILURE(issue(v_mov(96, kZero)));
  EXPECT_EQ(hazards(), 0u);
}

TEST_F(WmmaHazardTest, ReportsEachProducerOnce) {
  ASSERT_NO_FATAL_FAILURE(setup());
  ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p)));
  for (uint8_t reg = kB + 15; reg >= kB; --reg) {
    ASSERT_NO_FATAL_FAILURE(issue(v_not(reg)));
  }
  EXPECT_EQ(hazards(), 1u);
}

TEST_F(WmmaHazardTest, RepeatedSitesAreCountedButPrintedOnce) {
  ASSERT_NO_FATAL_FAILURE(setup());
  testing::internal::CaptureStderr();
  // Three loop iterations repeat one site; the fourth overwrites from another PC.
  for (int iteration = 0; iteration < 4; ++iteration) {
    wf->pc = 0x1000;
    ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p)));
    if (iteration == 3) {
      ASSERT_NO_FATAL_FAILURE(issue(v_nop()));
    }
    ASSERT_NO_FATAL_FAILURE(issue(v_not(kB + 15)));
    ASSERT_NO_FATAL_FAILURE(nops(3));
  }
  const std::string log = testing::internal::GetCapturedStderr();
  EXPECT_EQ(hazards(), 4u);
  size_t lines = 0;
  for (size_t at = log.find("wmma-hazard: "); at != std::string::npos;
       at = log.find("wmma-hazard: ", at + 1)) {
    ++lines;
  }
  EXPECT_EQ(lines, 2u) << log;
  EXPECT_NE(log.find("pc=0x1008: VALU overwrite of v31"), std::string::npos) << log;
  EXPECT_NE(log.find("pc=0x100c: VALU overwrite of v31"), std::string::npos) << log;
}

TEST_F(WmmaHazardTest, OffByDefaultAndOnTargetsWithoutTheGfx1250Table) {
  for (const auto &[setting, target] :
       {std::pair{MemoryWaitDiagnostics::Off, ROCJITSU_CODE_TARGET_INVALID},
        std::pair{MemoryWaitDiagnostics::Warn, ROCJITSU_CODE_TARGET_GFX1251}}) {
    ASSERT_NO_FATAL_FAILURE(setup(setting, target));
    ASSERT_NO_FATAL_FAILURE(issue(wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p)));
    ASSERT_NO_FATAL_FAILURE(issue(v_not(kB + 15)));
    EXPECT_EQ(hazards(), 0u);
  }
  ComputeUnitCore::Config defaults{};
  EXPECT_EQ(defaults.wmma_hazard_diagnostics, MemoryWaitDiagnostics::Off);
}

TEST_F(WmmaHazardTest, IssuedProgramCountsEachInstructionOnce) {
  constexpr uint64_t pc = 0x200000;
  l2.set_backing_memory(&memory);
  struct Case {
    const char *name;
    std::vector<uint32_t> between;
    uint64_t expected;
  };
  const auto repeat = [](const std::vector<uint32_t> &words, unsigned count) {
    std::vector<uint32_t> result;
    for (unsigned i = 0; i < count; ++i) {
      result.insert(result.end(), words.begin(), words.end());
    }
    return result;
  };
  // The issue loop must deliver each VALU and dependency wait exactly once.
  const std::array cases = {
      Case{"2 v_nop", repeat(v_nop(), 2), 1}, Case{"3 v_nop", repeat(v_nop(), 3), 0},
      Case{"va_vdst(0)", s_wait_alu(va_vdst(0)), 0}, Case{"va_vdst(1)", s_wait_alu(va_vdst(1)), 1}};
  for (const auto &c : cases) {
    SCOPED_TRACE(c.name);
    ASSERT_NO_FATAL_FAILURE(setup(MemoryWaitDiagnostics::Warn, ROCJITSU_CODE_TARGET_INVALID, pc));
    std::vector<uint32_t> program = wmma(cdna5::kVWmmaF3216x16x128Fp8Fp8Vop3p);
    program.insert(program.end(), c.between.begin(), c.between.end());
    const auto overwrite = v_not(kB + 15);
    program.insert(program.end(), overwrite.begin(), overwrite.end());
    for (size_t i = 0; i < program.size(); ++i) {
      memory.write32(pc + 4 * i, program[i]);
    }
    const uint64_t end = pc + 4 * program.size();
    memory.write32(end, cdna5::build_sopp(cdna5::kSBranchSopp, {.simm16 = 0xffff})[0]);
    for (int steps = 0; wf->pc < end && steps != 64; ++steps) {
      cu->step();
    }
    ASSERT_EQ(wf->pc, end);
    EXPECT_EQ(hazards(), c.expected);
  }
}

} // namespace
} // namespace rocjitsu::test
