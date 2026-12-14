// Copyright (c) 2025 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/isa/arch/risc_v/decoder.h"
#include "rocjitsu/vm/risc_v/hart.h"
#include "simdojo/sim/clock_domain.h"
#include "simdojo/sim/component.h"
#include "simdojo/sim/simulation.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <thread>

namespace {

constexpr uint32_t encode_r(uint32_t funct7, uint32_t rs2, uint32_t rs1, uint32_t funct3,
                            uint32_t rd, uint32_t opcode = 0x33) {
  return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode;
}

constexpr uint32_t encode_i(uint32_t imm, uint32_t rs1, uint32_t funct3, uint32_t rd,
                            uint32_t opcode = 0x13) {
  return (imm << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode;
}

constexpr uint32_t encode_csr(uint32_t csr, uint32_t rs1, uint32_t funct3, uint32_t rd) {
  return (csr << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0x73;
}

/// Helper: build a single-hart topology, load a program, and run it.
class RvSimTest : public ::testing::Test {
protected:
  void SetUp() override {
    util::StringDiagnostic admission_diagnostic;
    simdojo::SimulationEngine::Config config{};
    config.max_ticks = 1000;
    config.num_threads = 1;
    engine_ = std::make_unique<simdojo::SimulationEngine>(config);

    auto maybe_clk = engine_->topology().add_clock_domain(
        "core_clk",
        /*frequency_hz=*/simdojo::TICKS_PER_SECOND / 2, 0, admission_diagnostic.emitter());
    ASSERT_TRUE(maybe_clk.succeeded()) << admission_diagnostic.message();
    auto *clk = maybe_clk.value();

    auto root_ptr = std::make_unique<simdojo::CompositeComponent>("soc");
    auto hart_ptr = std::make_unique<rocjitsu::risc_v::Hart>("hart0", *clk);
    hart_ = static_cast<rocjitsu::risc_v::Hart *>(root_ptr->add_child(std::move(hart_ptr)));

    engine_->topology().set_root(std::move(root_ptr));
    ASSERT_TRUE(engine_->create(admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
  }

  void load_and_run(const uint32_t *program, size_t num_words, uint64_t base_addr = 0) {
    hart_->memory().load_image(reinterpret_cast<const uint8_t *>(program),
                               num_words * sizeof(uint32_t), base_addr);
    hart_->state().pc = base_addr;

    engine_->run();
  }

  rocjitsu::risc_v::Hart *hart_ = nullptr;
  std::unique_ptr<simdojo::SimulationEngine> engine_;
};

TEST_F(RvSimTest, ArithmeticAndMemory) {
  //   addi x1, x0, 42      # x1 = 42
  //   addi x2, x0, 8       # x2 = 8
  //   add  x3, x1, x2      # x3 = 50
  //   addi x4, x0, 100     # x4 = 100
  //   sub  x5, x4, x3      # x5 = 50
  //   lui  x6, 0x10        # x6 = 0x10000
  //   sw   x3, 0(x6)       # mem[0x10000] = 50
  //   lw   x7, 0(x6)       # x7 = 50
  //   ebreak                # halt
  const uint32_t program[] = {
      0x02a00093, // addi x1, x0, 42
      0x00800113, // addi x2, x0, 8
      0x002081b3, // add  x3, x1, x2
      0x06400213, // addi x4, x0, 100
      0x403202b3, // sub  x5, x4, x3
      0x00010337, // lui  x6, 0x10
      0x00332023, // sw   x3, 0(x6)
      0x00032383, // lw   x7, 0(x6)
      0x00100073, // ebreak
  };
  load_and_run(program, std::size(program));

  const auto &s = hart_->state();
  EXPECT_TRUE(s.halted);
  EXPECT_EQ(s.pc, 0x24u); // ebreak at 0x20, PC advances to 0x24
  EXPECT_EQ(s.read_xreg(1), 42);
  EXPECT_EQ(s.read_xreg(2), 8);
  EXPECT_EQ(s.read_xreg(3), 50);
  EXPECT_EQ(s.read_xreg(4), 100);
  EXPECT_EQ(s.read_xreg(5), 50);
  EXPECT_EQ(s.read_xreg(6), 0x10000);
  EXPECT_EQ(s.read_xreg(7), 50);
  EXPECT_EQ(hart_->memory().read32(0x10000), 50u);
}

TEST_F(RvSimTest, FloatToIntegerUsesStaticAndDynamicRounding) {
  auto &state = hart_->state();
  // f1 and f2 hold the same tie in the two source formats.
  state.write_freg(1, rocjitsu::risc_v::nan_box(std::bit_cast<uint32_t>(2.5f)));
  state.write_freg(2, std::bit_cast<uint64_t>(2.5));
  struct Case {
    unsigned rm;
    unsigned frm;
    int expected;
  };
  constexpr Case cases[] = {
      {0, 3, 2}, // RNE
      {1, 3, 2}, // RTZ
      {2, 3, 2}, // RDN
      {3, 3, 3}, // RUP
      {4, 3, 3}, // RMM
      {7, 0, 2}, // Dynamic RNE rounds the tie to even.
      {7, 3, 3}, // Dynamic RUP
      {7, 4, 3}, // Dynamic RMM uses all three frm bits and rounds the tie away from zero.
  };
  for (unsigned format : {0u, 1u}) {
    for (unsigned dest = 0; dest < 4; ++dest) {
      for (const Case &c : cases) {
        SCOPED_TRACE(::testing::Message() << "format=" << format << " dest=" << dest
                                          << " rm=" << c.rm << " frm=" << c.frm);
        const uint32_t word =
            0xc00002d3 | (format << 25) | (dest << 20) | ((format + 1) << 15) | (c.rm << 12);
        hart_->memory().load_image(reinterpret_cast<const uint8_t *>(&word), sizeof(word), 0);
        state.pc = 0;
        state.write_csr(0x003, (c.frm << 5) | 8u); // DZ already accrued.
        ASSERT_TRUE(hart_->advance(0));
        EXPECT_EQ(state.read_xreg(5), c.expected);
        EXPECT_EQ(state.read_csr(0x003), (c.frm << 5) | 9u);
      }
    }
  }
}

TEST_F(RvSimTest, FloatToIntegerNearestModes) {
  auto &state = hart_->state();
  struct Case {
    double input;
    int64_t rne;
    int64_t rmm;
    unsigned flags;
  };
  constexpr Case cases[] = {
      {0x1.fffffffffffffp-2, 0, 0, 1}, // Just below the first tie.
      {0.5, 0, 1, 1},
      {0x1.0000000000001p-1, 1, 1, 1}, // Just above the first tie.
      {1.5, 2, 2, 1},
      {-2.5, -2, -3, 1},
      {0x1.0000000000001p52, 4503599627370497LL, 4503599627370497LL, 0},
  };
  for (unsigned rm : {0u, 4u}) {
    const uint32_t word = 0xc22082d3 | (rm << 12); // fcvt.l.d x5, f1
    hart_->memory().load_image(reinterpret_cast<const uint8_t *>(&word), sizeof(word), 0);
    for (const Case &c : cases) {
      SCOPED_TRACE(::testing::Message() << c.input << " rm=" << rm);
      state.pc = 0;
      state.write_freg(1, std::bit_cast<uint64_t>(c.input));
      state.write_csr(0x001, 0);
      ASSERT_TRUE(hart_->advance(0));
      EXPECT_EQ(state.read_xreg(5), rm == 0 ? c.rne : c.rmm);
      EXPECT_EQ(state.read_csr(0x001), c.flags);
    }
  }
}

TEST_F(RvSimTest, FloatToIntegerClipsAfterRoundingAndAccruesExceptions) {
  auto &state = hart_->state();
  struct Case {
    double input;
    unsigned dest; // W, WU, L, LU
    unsigned mode;
    int64_t expected;
    unsigned flags;
  };
  constexpr unsigned nx = 1, nv = 16;
  constexpr Case cases[] = {
      {-2.5, 0, 0, -2, nx},
      {-2.5, 0, 4, -3, nx},
      {-2.1, 2, 2, -3, nx},
      {-0.5, 1, 1, 0, nx},
      {-0.5, 3, 2, 0, nv},
      {-0.0, 3, 0, 0, 0},
      {2147483647.25, 0, 0, INT32_MAX, nx},
      {2147483647.5, 0, 0, INT32_MAX, nv},
      {-2147483648.5, 0, 0, INT32_MIN, nx},
      {-2147483648.5, 0, 4, INT32_MIN, nv},
      {4294967295.0, 1, 0, -1, 0}, // WU sign-extends to XLEN.
      {-0x1p63, 2, 0, INT64_MIN, 0},
      {0x1p63, 2, 0, INT64_MAX, nv},
      {0x1.fffffffffffffp63, 3, 0, -2048, 0},
      {0x1p64, 3, 0, -1, nv},
      {std::numeric_limits<double>::quiet_NaN(), 0, 0, INT32_MAX, nv},
      {-std::numeric_limits<double>::infinity(), 2, 0, INT64_MIN, nv},
      {std::numeric_limits<double>::infinity(), 3, 0, -1, nv},
  };
  for (const Case &c : cases) {
    SCOPED_TRACE(::testing::Message() << c.input << " dest=" << c.dest << " rm=" << c.mode);
    const uint32_t word = 0xc20082d3 | (c.dest << 20) | (c.mode << 12); // fcvt.*.d x5, f1
    hart_->memory().load_image(reinterpret_cast<const uint8_t *>(&word), sizeof(word), 0);
    state.pc = 0;
    state.write_freg(1, std::bit_cast<uint64_t>(c.input));
    state.write_csr(0x001, 8); // An earlier DZ survives either exception.
    ASSERT_TRUE(hart_->advance(0));
    EXPECT_EQ(state.read_xreg(5), c.expected);
    EXPECT_EQ(state.read_csr(0x001), 8u | c.flags);
  }
}

TEST_F(RvSimTest, FloatingPointCsrViewsPreserveSiblingFields) {
  auto &state = hart_->state();
  state.write_xreg(5, 0x161);
  const uint32_t program[] = {
      0x00329073, // csrw fcsr, x5
      0x00202373, // csrr x6, frm
      0x001023f3, // csrr x7, fflags
      0x00215073, // csrwi frm, 2
      0x00126073, // csrsi fflags, 4
      0x00302473, // csrr x8, fcsr
      0x00100073, // ebreak
  };
  load_and_run(program, std::size(program));
  EXPECT_EQ(state.read_xreg(6), 3);
  EXPECT_EQ(state.read_xreg(7), 1);
  EXPECT_EQ(state.read_xreg(8), 0x45);
}

TEST_F(RvSimTest, BranchAndJump) {
  //   addi x1, x0, 5       # x1 = 5
  //   addi x2, x0, 5       # x2 = 5
  //   beq  x1, x2, 8       # branch forward 8 bytes (skip next instr)
  //   addi x3, x0, 99      # x3 = 99 (should be skipped)
  //   addi x4, x0, 1       # x4 = 1 (branch target)
  //   ebreak                # halt
  const uint32_t program[] = {
      0x00500093, // addi x1, x0, 5
      0x00500113, // addi x2, x0, 5
      0x00208463, // beq  x1, x2, +8
      0x06300193, // addi x3, x0, 99
      0x00100213, // addi x4, x0, 1
      0x00100073, // ebreak
  };
  load_and_run(program, std::size(program));

  const auto &s = hart_->state();
  EXPECT_TRUE(s.halted);
  EXPECT_EQ(s.read_xreg(1), 5);
  EXPECT_EQ(s.read_xreg(3), 0); // skipped
  EXPECT_EQ(s.read_xreg(4), 1); // branch target reached
}

TEST_F(RvSimTest, JalAndJalr) {
  //   jal  x1, 8           # x1 = PC+4 = 4, jump to 0x8
  //   ebreak                # should be skipped
  //   addi x2, x0, 42      # x2 = 42  (jal target at 0x8)
  //   jalr x3, x1, 0       # x3 = PC+4 = 0xC+4 = 0x10, jump to x1 = 4
  //   ebreak                # halt (at 0x4, reached via jalr)
  const uint32_t program[] = {
      0x008000ef, // jal  x1, 8
      0x00100073, // ebreak  (addr 0x4 - jalr target)
      0x02a00113, // addi x2, x0, 42  (addr 0x8 - jal target)
      0x000081e7, // jalr x3, x1, 0  (addr 0xC)
  };
  load_and_run(program, std::size(program));

  const auto &s = hart_->state();
  EXPECT_TRUE(s.halted);
  EXPECT_EQ(s.read_xreg(1), 4); // return address from jal
  EXPECT_EQ(s.read_xreg(2), 42);
  EXPECT_EQ(s.read_xreg(3), 0x10); // return address from jalr
}

TEST_F(RvSimTest, ShiftsAndLogic) {
  //   addi  x1, x0, 1      # x1 = 1
  //   slli  x2, x1, 10     # x2 = 1024
  //   ori   x3, x0, 0xFF   # x3 = 255
  //   andi  x4, x3, 0x0F   # x4 = 15
  //   xori  x5, x3, 0xFF   # x5 = 0
  //   srli  x6, x2, 5      # x6 = 32
  //   ebreak
  const uint32_t program[] = {
      0x00100093, // addi  x1, x0, 1
      0x00a09113, // slli  x2, x1, 10
      0x0ff06193, // ori   x3, x0, 0xFF
      0x00f1f213, // andi  x4, x3, 0x0F
      0x0ff1c293, // xori  x5, x3, 0xFF
      0x00515313, // srli  x6, x2, 5
      0x00100073, // ebreak
  };
  load_and_run(program, std::size(program));

  const auto &s = hart_->state();
  EXPECT_EQ(s.read_xreg(1), 1);
  EXPECT_EQ(s.read_xreg(2), 1024);
  EXPECT_EQ(s.read_xreg(3), 255);
  EXPECT_EQ(s.read_xreg(4), 15);
  EXPECT_EQ(s.read_xreg(5), 0);
  EXPECT_EQ(s.read_xreg(6), 32);
}

TEST(RvDecoderTest, PreservesEncodedImmediatesForDisassembly) {
  auto lui = rocjitsu::risc_v::Decoder::decode(0x00010337);   // lui x6, 0x10
  auto auipc = rocjitsu::risc_v::Decoder::decode(0x12345297); // auipc x5, 0x12345
  auto srai = rocjitsu::risc_v::Decoder::decode(0x40515093);  // srai x1, x2, 5

  ASSERT_NE(lui, nullptr);
  ASSERT_NE(auipc, nullptr);
  ASSERT_NE(srai, nullptr);
  ASSERT_NE(lui->src_operand(0), nullptr);
  ASSERT_NE(auipc->src_operand(0), nullptr);
  ASSERT_NE(srai->src_operand(1), nullptr);
  EXPECT_EQ(lui->src_operand(0)->encoding_value(), 0x10);
  EXPECT_EQ(auipc->src_operand(0)->encoding_value(), 0x12345);
  EXPECT_EQ(srai->src_operand(1)->encoding_value(), 5);
}

TEST(RvDecoderTest, RejectsReservedRv64ImmediateEncodings) {
  constexpr struct {
    uint32_t valid_word;
    uint32_t reserved_word;
    const char *mnemonic;
  } cases[] = {
      {0x28715093, 0x28615093, "orc.b"},
      {0x60011093, 0x62011093, "clz"},
      {0x6001109b, 0x6201109b, "clzw"},
      {0x01f1109b, 0x03f1109b, "slliw"},
  };
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.mnemonic);
    auto instruction = rocjitsu::risc_v::Decoder::decode(test_case.valid_word);
    ASSERT_NE(instruction, nullptr);
    EXPECT_EQ(instruction->mnemonic(), test_case.mnemonic);
    EXPECT_EQ(rocjitsu::risc_v::Decoder::decode(test_case.reserved_word), nullptr);
    EXPECT_EQ(rocjitsu::risc_v::Decoder::decode(test_case.valid_word & ~0x3u), nullptr);
  }

  auto instruction = rocjitsu::risc_v::Decoder::decode(0x0bf1109b); // slli.uw x1, x2, 63
  ASSERT_NE(instruction, nullptr);
  EXPECT_EQ(instruction->mnemonic(), "slli.uw");
  ASSERT_NE(instruction->src_operand(1), nullptr);
  EXPECT_EQ(instruction->src_operand(1)->encoding_value(), 63);
}

TEST_F(RvSimTest, ExecutesZbaShiftAndAdd) {
  const uint32_t program[] = {
      0x00300093,                 // addi x1, x0, 3
      0x00500113,                 // addi x2, x0, 5
      encode_r(0x10, 2, 1, 2, 3), // sh1add x3, x1, x2
      encode_r(0x10, 2, 1, 4, 4), // sh2add x4, x1, x2
      encode_r(0x10, 2, 1, 6, 5), // sh3add x5, x1, x2
      0x00100073,                 // ebreak
  };
  load_and_run(program, std::size(program));

  EXPECT_EQ(hart_->state().read_xreg(3), 11);
  EXPECT_EQ(hart_->state().read_xreg(4), 17);
  EXPECT_EQ(hart_->state().read_xreg(5), 29);
}

TEST_F(RvSimTest, ExecutesZbsSingleBitOperations) {
  const uint32_t program[] = {
      0x00100093,                 // addi x1, x0, 1
      0x00500113,                 // addi x2, x0, 5
      encode_r(0x14, 2, 1, 1, 3), // bset x3, x1, x2
      encode_r(0x24, 2, 3, 5, 4), // bext x4, x3, x2
      encode_r(0x24, 2, 3, 1, 5), // bclr x5, x3, x2
      encode_r(0x34, 2, 1, 1, 6), // binv x6, x1, x2
      0x00100073,                 // ebreak
  };
  load_and_run(program, std::size(program));

  EXPECT_EQ(hart_->state().read_xreg(3), 33);
  EXPECT_EQ(hart_->state().read_xreg(4), 1);
  EXPECT_EQ(hart_->state().read_xreg(5), 1);
  EXPECT_EQ(hart_->state().read_xreg(6), 33);
}

TEST_F(RvSimTest, ExecutesZbkbLogicalAndPackOperations) {
  const uint32_t program[] = {
      0x0f000093,                 // addi x1, x0, 0xf0
      0x00f00113,                 // addi x2, x0, 0x0f
      encode_r(0x20, 2, 1, 7, 3), // andn x3, x1, x2
      encode_r(0x20, 2, 1, 6, 4), // orn x4, x1, x2
      encode_r(0x20, 2, 1, 4, 5), // xnor x5, x1, x2
      encode_r(0x04, 2, 1, 4, 6), // pack x6, x1, x2
      0x00100073,                 // ebreak
  };
  load_and_run(program, std::size(program));

  const auto &state = hart_->state();
  EXPECT_EQ(static_cast<uint64_t>(state.read_xreg(3)), 0xf0u);
  EXPECT_EQ(static_cast<uint64_t>(state.read_xreg(4)), 0xfffffffffffffff0ULL);
  EXPECT_EQ(static_cast<uint64_t>(state.read_xreg(5)), 0xffffffffffffff00ULL);
  EXPECT_EQ(static_cast<uint64_t>(state.read_xreg(6)), 0x0000000f000000f0ULL);
}

TEST_F(RvSimTest, ExecutesZbbMinMaxOperations) {
  const uint32_t program[] = {
      0xffb00093,                 // addi x1, x0, -5
      0x00300113,                 // addi x2, x0, 3
      encode_r(0x05, 2, 1, 4, 3), // min x3, x1, x2
      encode_r(0x05, 2, 1, 6, 4), // max x4, x1, x2
      encode_r(0x05, 2, 1, 5, 5), // minu x5, x1, x2
      encode_r(0x05, 2, 1, 7, 6), // maxu x6, x1, x2
      0x00100073,                 // ebreak
  };
  load_and_run(program, std::size(program));

  EXPECT_EQ(hart_->state().read_xreg(3), -5);
  EXPECT_EQ(hart_->state().read_xreg(4), 3);
  EXPECT_EQ(hart_->state().read_xreg(5), 3);
  EXPECT_EQ(hart_->state().read_xreg(6), -5);
}

struct BitManipulationCase {
  const char *mnemonic;
  uint32_t instruction;
  uint64_t rs1;
  uint64_t rs2;
  uint64_t expected;
};

class RvBitManipulationTest : public RvSimTest,
                              public ::testing::WithParamInterface<BitManipulationCase> {};

TEST_P(RvBitManipulationTest, ExecutesInstruction) {
  const auto &test_case = GetParam();
  SCOPED_TRACE(test_case.mnemonic);
  auto instruction = rocjitsu::risc_v::Decoder::decode(test_case.instruction);
  ASSERT_NE(instruction, nullptr);
  ASSERT_EQ(instruction->mnemonic(), test_case.mnemonic);

  auto &state = hart_->state();
  state.write_xreg(1, std::bit_cast<int64_t>(test_case.rs1));
  state.write_xreg(2, std::bit_cast<int64_t>(test_case.rs2));
  state.write_xreg(3, std::bit_cast<int64_t>(~test_case.expected));
  const uint32_t program[] = {test_case.instruction, 0x00100073}; // ebreak
  load_and_run(program, std::size(program));

  EXPECT_EQ(static_cast<uint64_t>(state.read_xreg(3)), test_case.expected);
}

constexpr uint64_t kUnsignedWordSource = 0xfedcba9880000001ULL;
constexpr uint64_t kFullWidthAddend = 0x100000005ULL;
constexpr uint64_t kFullWidthRotateSource = 0x8000000000000001ULL;
constexpr uint64_t kWordRotateSource = 0x89abcdef80000001ULL;
constexpr uint64_t kFullWidthCountSource = 0x0100000000000100ULL;
constexpr uint64_t kWordCountSource = 0xffff000000000100ULL;
constexpr uint64_t kUpperBitsOnly = 0xffffffff00000000ULL;

// All instructions write x3 and read x1. Register forms also read x2.
constexpr BitManipulationCase kBitManipulationCases[] = {
    {"add.uw", encode_r(0x04, 2, 1, 0, 3, 0x3b), kUnsignedWordSource, kFullWidthAddend,
     0x180000006ULL},
    {"sh1add.uw", encode_r(0x10, 2, 1, 2, 3, 0x3b), kUnsignedWordSource, kFullWidthAddend,
     0x200000007ULL},
    {"sh2add.uw", encode_r(0x10, 2, 1, 4, 3, 0x3b), kUnsignedWordSource, kFullWidthAddend,
     0x300000009ULL},
    {"sh3add.uw", encode_r(0x10, 2, 1, 6, 3, 0x3b), kUnsignedWordSource, kFullWidthAddend,
     0x50000000dULL},
    {"slli.uw", encode_i(0x080, 1, 1, 3, 0x1b), kUnsignedWordSource, 0, 0x80000001ULL},
    {"slli.uw", encode_i(0x081, 1, 1, 3, 0x1b), kUnsignedWordSource, 0, 0x100000002ULL},
    {"slli.uw", encode_i(0x0bf, 1, 1, 3, 0x1b), kUnsignedWordSource, 0, 0x8000000000000000ULL},

    {"rol", encode_r(0x30, 2, 1, 1, 3), kFullWidthRotateSource, 63, 0xc000000000000000ULL},
    {"ror", encode_r(0x30, 2, 1, 5, 3), kFullWidthRotateSource, 64, kFullWidthRotateSource},
    {"ror", encode_r(0x30, 2, 1, 5, 3), kFullWidthRotateSource, 63, 3},
    {"rori", encode_i(0x63f, 1, 5, 3), kFullWidthRotateSource, 0, 3},
    {"rolw", encode_r(0x30, 2, 1, 1, 3, 0x3b), kWordRotateSource, 0, 0xffffffff80000001ULL},
    {"rolw", encode_r(0x30, 2, 1, 1, 3, 0x3b), kWordRotateSource, 31, 0xffffffffc0000000ULL},
    {"rolw", encode_r(0x30, 2, 1, 1, 3, 0x3b), kWordRotateSource, 32, 0xffffffff80000001ULL},
    {"rorw", encode_r(0x30, 2, 1, 5, 3, 0x3b), kWordRotateSource, 0, 0xffffffff80000001ULL},
    {"rorw", encode_r(0x30, 2, 1, 5, 3, 0x3b), kWordRotateSource, 31, 3},
    {"rorw", encode_r(0x30, 2, 1, 5, 3, 0x3b), kWordRotateSource, 32, 0xffffffff80000001ULL},
    {"roriw", encode_i(0x601, 1, 5, 3, 0x1b), kWordRotateSource, 0, 0xffffffffc0000000ULL},
    {"roriw", encode_i(0x61f, 1, 5, 3, 0x1b), kWordRotateSource, 0, 3},

    {"clz", encode_i(0x600, 1, 1, 3), 0, 0, 64},
    {"clz", encode_i(0x600, 1, 1, 3), kFullWidthCountSource, 0, 7},
    {"ctz", encode_i(0x601, 1, 1, 3), 0, 0, 64},
    {"ctz", encode_i(0x601, 1, 1, 3), kFullWidthCountSource, 0, 8},
    {"cpop", encode_i(0x602, 1, 1, 3), 0, 0, 0},
    {"cpop", encode_i(0x602, 1, 1, 3), kFullWidthCountSource, 0, 2},
    {"clzw", encode_i(0x600, 1, 1, 3, 0x1b), kUpperBitsOnly, 0, 32},
    {"clzw", encode_i(0x600, 1, 1, 3, 0x1b), kWordCountSource, 0, 23},
    {"ctzw", encode_i(0x601, 1, 1, 3, 0x1b), kUpperBitsOnly, 0, 32},
    {"ctzw", encode_i(0x601, 1, 1, 3, 0x1b), kWordCountSource, 0, 8},
    {"cpopw", encode_i(0x602, 1, 1, 3, 0x1b), kUpperBitsOnly, 0, 0},
    {"cpopw", encode_i(0x602, 1, 1, 3, 0x1b), kWordCountSource, 0, 1},

    {"sext.b", encode_i(0x604, 1, 1, 3), 0x123456789abcde80ULL, 0, 0xffffffffffffff80ULL},
    {"sext.h", encode_i(0x605, 1, 1, 3), 0x123456789abc8001ULL, 0, 0xffffffffffff8001ULL},
    {"orc.b", encode_i(0x287, 1, 5, 3), 0x0100800000004200ULL, 0, 0xff00ff000000ff00ULL},
    {"brev8", encode_i(0x687, 1, 5, 3), 0x0123456789abcdefULL, 0, 0x80c4a2e691d5b3f7ULL},
    {"rev8", encode_i(0x6b8, 1, 5, 3), 0x0123456789abcdefULL, 0, 0xefcdab8967452301ULL},
    {"packh", encode_r(0x04, 2, 1, 7, 3), 0x123456789abcdef0ULL, 0xfedcba9876543281ULL, 0x81f0},
    {"packw", encode_r(0x04, 2, 1, 4, 3, 0x3b), 0x123456789abcdef0ULL, 0x76543210fedc8001ULL,
     0xffffffff8001def0ULL},

    {"bclri", encode_i(0x4bf, 1, 1, 3), 0x8000000000000003ULL, 0, 3},
    {"bexti", encode_i(0x4bf, 1, 5, 3), 0x8000000000000000ULL, 0, 1},
    {"bexti", encode_i(0x480, 1, 5, 3), 0x8000000000000000ULL, 0, 0},
    {"binvi", encode_i(0x6bf, 1, 1, 3), 3, 0, 0x8000000000000003ULL},
    {"bseti", encode_i(0x2bf, 1, 1, 3), 0, 0, 0x8000000000000000ULL},
};

INSTANTIATE_TEST_SUITE_P(Rv64, RvBitManipulationTest, ::testing::ValuesIn(kBitManipulationCases));

TEST_F(RvSimTest, McycleCountsHartClockEdgesAndAcceptsWrites) {
  using rocjitsu::risc_v::kCsrMcycle;
  const uint32_t program[] = {
      0x00700193,                      // addi x3, x0, 7
      encode_csr(kCsrMcycle, 0, 2, 2), // csrrs x2, mcycle, x0
      encode_csr(kCsrMcycle, 3, 1, 0), // csrrw x0, mcycle, x3
      encode_csr(kCsrMcycle, 0, 2, 4), // csrrs x4, mcycle, x0
      0x00100073,                      // ebreak
  };
  load_and_run(program, std::size(program));

  EXPECT_EQ(hart_->state().read_xreg(2), 2);
  EXPECT_EQ(hart_->state().read_xreg(4), 8);
  EXPECT_EQ(hart_->state().read_csr(kCsrMcycle), 9u);
}

TEST_F(RvSimTest, McountinhibitCycleBitReadsZeroWhileMcycleAdvances) {
  using rocjitsu::risc_v::kCsrMcountinhibit;
  using rocjitsu::risc_v::kCsrMcycle;
  constexpr uint32_t kCycleInhibit = 1;
  constexpr uint32_t kInstretInhibit = 4;
  const uint32_t program[] = {
      encode_csr(kCsrMcountinhibit, kCycleInhibit | kInstretInhibit, 6, 0), // csrsi
      encode_csr(kCsrMcountinhibit, 0, 2, 1), // csrr x1, mcountinhibit
      encode_csr(kCsrMcycle, 0, 2, 2),        // csrr x2, mcycle
      0x00000013,                             // nop
      encode_csr(kCsrMcycle, 0, 2, 3),        // csrr x3, mcycle
      0x00100073,                             // ebreak
  };
  load_and_run(program, std::size(program));

  const auto &state = hart_->state();
  EXPECT_EQ(state.read_xreg(1), kInstretInhibit);
  EXPECT_EQ(state.read_xreg(2), 3);
  EXPECT_EQ(state.read_xreg(3), 5);
}

TEST(RiscVAtomicTest, UsesOperandWidthAndReturnsTheOldValue) {
  struct Case {
    uint32_t funct5;
    uint64_t expected;
  };
  constexpr uint64_t address = 0x1000;
  constexpr uint64_t adjacent_word = 0x1122334400000000;
  simdojo::SparseMemory memory("memory");
  for (bool word : {true, false}) {
    const uint64_t previous = word ? 0x80000002 : 0x8000000000000002;
    const uint64_t source = word ? 0xffffffff00000005 : 5;
    const uint64_t preserved = word ? adjacent_word : 0;
    const Case cases[] = {
        {0x01, 5},            // swap
        {0x00, previous + 5}, // add
        {0x04, previous ^ 5}, // xor
        {0x0c, previous & 5}, // and
        {0x08, previous | 5}, // or
        {0x10, previous},     // min
        {0x14, 5},            // max
        {0x18, 5},            // minu
        {0x1c, previous},     // maxu
    };
    for (const auto &test_case : cases) {
      SCOPED_TRACE(::testing::Message() << "word=" << word << " funct5=" << test_case.funct5);
      memory.write64(address, preserved | previous);
      rocjitsu::risc_v::HartState hart;
      hart.memory = &memory;
      hart.write_xreg(1, address);
      hart.write_xreg(2, std::bit_cast<int64_t>(source));
      // rd aliases rs1, so the update must capture the address before changing rd.
      auto instruction = rocjitsu::risc_v::Decoder::decode(
          encode_r((test_case.funct5 << 2) | 3, 2, 1, word ? 2 : 3, 1, 0x2f));
      ASSERT_NE(instruction, nullptr);
      instruction->execute(*instruction, &hart);

      EXPECT_FALSE(hart.halted);
      EXPECT_EQ(static_cast<uint64_t>(hart.read_xreg(1)), word ? 0xffffffff80000002 : previous);
      EXPECT_EQ(memory.read64(address), preserved | test_case.expected);
    }
  }
}

TEST(RiscVAtomicTest, AddWrapsAtTheOperandWidth) {
  constexpr uint64_t address = 0x1000;
  constexpr uint64_t kAllBitsSet = std::numeric_limits<uint64_t>::max();
  constexpr int64_t kSignedMax = std::numeric_limits<int64_t>::max();
  constexpr struct {
    uint32_t funct3;
    uint64_t initial;
    int64_t expected_rd;
    uint64_t expected_memory;
  } cases[] = {
      {2, kAllBitsSet, -1, 0xffffffff00000000ULL}, // amoadd.w
      {3, kAllBitsSet, -1, 0},                     // amoadd.d
      {3, kSignedMax, kSignedMax, 0x8000000000000000ULL},
  };
  simdojo::SparseMemory memory("memory");
  for (const auto &test_case : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "funct3=" << test_case.funct3 << " initial=" << test_case.initial);
    memory.write64(address, test_case.initial);
    rocjitsu::risc_v::HartState hart;
    hart.memory = &memory;
    hart.write_xreg(1, address);
    hart.write_xreg(2, 1);
    auto instruction =
        rocjitsu::risc_v::Decoder::decode(encode_r(0, 2, 1, test_case.funct3, 3, 0x2f));
    ASSERT_NE(instruction, nullptr);
    instruction->execute(*instruction, &hart);

    EXPECT_FALSE(hart.halted);
    EXPECT_EQ(hart.read_xreg(3), test_case.expected_rd);
    EXPECT_EQ(memory.read64(address), test_case.expected_memory);
  }
}

TEST(RiscVAtomicTest, WordUnsignedMinMaxIgnoreTheUpperSourceBits) {
  constexpr uint64_t address = 0x1000;
  simdojo::SparseMemory memory("memory");
  for (bool minimum : {true, false}) {
    SCOPED_TRACE(minimum);
    memory.write32(address, 7);
    rocjitsu::risc_v::HartState hart;
    hart.memory = &memory;
    hart.write_xreg(1, address);
    hart.write_xreg(2, std::bit_cast<int64_t>(uint64_t{0xffffffff00000005}));
    const uint32_t funct5 = minimum ? 0x18 : 0x1c;
    auto instruction = rocjitsu::risc_v::Decoder::decode(encode_r(funct5 << 2, 2, 1, 2, 3, 0x2f));
    ASSERT_NE(instruction, nullptr);
    instruction->execute(*instruction, &hart);

    EXPECT_FALSE(hart.halted);
    EXPECT_EQ(hart.read_xreg(3), 7);
    EXPECT_EQ(memory.read32(address), minimum ? 5u : 7u);
  }
}

TEST(RiscVAtomicTest, SharedMemoryRetainsConcurrentUpdatesWithZeroDestination) {
  constexpr uint64_t address = 0x1000;
  constexpr unsigned iterations = 4096;
  constexpr size_t worker_count = 4;
  simdojo::SparseMemory memory("shared");
  for (bool word : {true, false}) {
    SCOPED_TRACE(word);
    memory.write64(address, 0);
    std::array<bool, worker_count> halted{};
    std::array<std::jthread, worker_count> workers;
    for (size_t index = 0; index < workers.size(); ++index) {
      auto instruction =
          rocjitsu::risc_v::Decoder::decode(encode_r(0, 2, 1, word ? 2 : 3, 0, 0x2f));
      ASSERT_NE(instruction, nullptr);
      workers[index] = std::jthread([&, index, instruction = std::move(instruction)] {
        rocjitsu::risc_v::HartState hart;
        hart.memory = &memory;
        hart.write_xreg(1, address);
        hart.write_xreg(2, 1);
        for (unsigned iteration = 0; iteration < iterations; ++iteration) {
          instruction->execute(*instruction, &hart);
        }
        halted[index] = hart.halted;
      });
    }
    for (auto &worker : workers) {
      worker.join();
    }

    EXPECT_EQ(memory.read64(address), iterations * workers.size());
    for (bool stopped : halted) {
      EXPECT_FALSE(stopped);
    }
  }
}

TEST(RiscVAtomicTest, MisalignedAccessLeavesMemoryAndDestinationUntouched) {
  constexpr uint64_t address = 0x1000;
  constexpr uint64_t initial = 0x1122334455667788;
  simdojo::SparseMemory memory("memory");
  for (bool word : {true, false}) {
    SCOPED_TRACE(word);
    memory.write64(address, initial);
    rocjitsu::risc_v::HartState hart;
    hart.memory = &memory;
    hart.write_xreg(1, address + 1);
    hart.write_xreg(2, 1);
    hart.write_xreg(3, 42);
    auto instruction = rocjitsu::risc_v::Decoder::decode(encode_r(0, 2, 1, word ? 2 : 3, 3, 0x2f));
    ASSERT_NE(instruction, nullptr);
    instruction->execute(*instruction, &hart);

    EXPECT_TRUE(hart.halted);
    EXPECT_EQ(hart.read_xreg(3), 42);
    EXPECT_EQ(memory.read64(address), initial);
    EXPECT_EQ(memory.read64(address + 8), 0u);
  }
}

} // namespace
