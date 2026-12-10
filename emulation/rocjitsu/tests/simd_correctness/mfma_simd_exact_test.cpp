// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// MFMA must read its sources and accumulator before writing an overlapping destination.

#include "mma_exact_test_support.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/isa_family.h"

namespace {
using namespace rocjitsu;
using namespace mma_exact;
struct MfmaFixture : ExactFixture {
  MfmaFixture() : ExactFixture(rocjitsu::IsaFamily::Cdna4, 64) {}
};

template <typename Seed>
void expect_overlap(Seed seed, uint16_t opcode, cdna4::Vop3pMfmaBuilderFields operands,
                    uint8_t overlapping_dst) {
  constexpr uint32_t separate_dst = 192;
  MfmaFixture reference, aliased;
  ASSERT_NE(reference.wf, nullptr);
  ASSERT_NE(aliased.wf, nullptr);
  seed(reference);
  seed(aliased);
  // A skipped write must be visible even when the overlapping storage reads as zero.
  reference.seed_words(separate_dst, 32, 472);
  auto decoder = Decoder::create(IsaFamily::Cdna4);
  ASSERT_NE(decoder, nullptr);
  auto execute = [&](MfmaFixture &fx, uint8_t dst) {
    operands.vdst = dst;
    const auto words = cdna4::build_vop3p_mfma(opcode, operands);
    auto inst = decoder->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    ASSERT_TRUE(fx.cu->execute_instruction(inst.value().get(), *fx.wf).succeeded());
  };
  ASSERT_NO_FATAL_FAILURE(execute(reference, separate_dst));
  ASSERT_NO_FATAL_FAILURE(execute(aliased, overlapping_dst));
  EXPECT_EQ(aliased.snapshot(overlapping_dst, 32), reference.snapshot(separate_dst, 32));
}
} // namespace

TEST(MfmaSimdExact, F32SpecDestructiveSourceOverlap) {
  constexpr uint32_t source_b = 0;
  constexpr uint32_t destination_and_source_a = 64;
  constexpr uint32_t accumulator = 128;

  for (bool materialize_overlap : {false, true}) {
    SCOPED_TRACE(materialize_overlap ? "materialized" : "logical zero");
    auto seed = [=](MfmaFixture &fx) {
      fx.seed(source_b, 1, Fmt::F32, Mode::RandomInt, 11);
      fx.seed(accumulator, 32, Fmt::F32, Mode::RandomInt, 22);
      if (materialize_overlap) {
        fx.seed(destination_and_source_a, 1, Fmt::F32, Mode::RandomInt, 33);
      }
    };
    expect_overlap(
        seed, cdna4::kVMfmaF3232x32x12bF32Vop3pMfma,
        {.src0 = 256 + destination_and_source_a, .src1 = 256 + source_b, .src2 = 256 + accumulator},
        destination_and_source_a);
  }
}

TEST(MfmaSimdExact, F16SpecDestructiveAccumulatorOverlap) {
  constexpr uint32_t source_a = 0;
  constexpr uint32_t source_b = 16;
  constexpr uint32_t accumulator = 48;
  constexpr uint32_t destination = 64;

  for (bool materialize_overlap : {false, true}) {
    SCOPED_TRACE(materialize_overlap ? "materialized" : "logical zero");
    auto seed = [=](MfmaFixture &fx) {
      fx.seed(source_a, 2, Fmt::F16, Mode::RandomInt, 44);
      fx.seed(source_b, 2, Fmt::F16, Mode::RandomInt, 55);
      fx.seed(accumulator, 16, Fmt::F32, Mode::RandomInt, 66);
      if (materialize_overlap) {
        fx.seed(destination, 16, Fmt::F32, Mode::RandomInt, 77);
      }
    };
    expect_overlap(seed, cdna4::kVMfmaF3232x32x42bF16Vop3pMfma,
                   {.src0 = 256 + source_a, .src1 = 256 + source_b, .src2 = 256 + accumulator},
                   destination);
  }
}

TEST(MfmaSimdExact, Bf16SpecDestructiveAccumulatorOverlap) {
  constexpr uint32_t source_a = 0;
  constexpr uint32_t source_b = 16;
  constexpr uint32_t accumulator = 48;
  constexpr uint32_t destination = 64;

  for (bool materialize_overlap : {false, true}) {
    SCOPED_TRACE(materialize_overlap ? "materialized" : "logical zero");
    auto seed = [=](MfmaFixture &fx) {
      fx.seed(source_a, 2, Fmt::BF16, Mode::RandomInt, 122);
      fx.seed(source_b, 2, Fmt::BF16, Mode::RandomInt, 133);
      fx.seed(accumulator, 16, Fmt::F32, Mode::RandomInt, 144);
      if (materialize_overlap) {
        fx.seed(destination, 16, Fmt::F32, Mode::RandomInt, 155);
      }
    };
    expect_overlap(seed, cdna4::kVMfmaF3232x32x42bBf16Vop3pMfma,
                   {.src0 = 256 + source_a, .src1 = 256 + source_b, .src2 = 256 + accumulator},
                   destination);
  }
}
