// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// MFMA must read its sources and accumulator before writing an overlapping destination.

#include "mfma_f32_test_dispatch.h"
#include "mfma_half_test_dispatch.h"
#include "mma_exact_test_support.h"
#include "rocjitsu/isa/isa_family.h"

namespace {
using namespace rocjitsu;
using namespace mma_exact;
struct MfmaFixture : ExactFixture {
  MfmaFixture() : ExactFixture(rocjitsu::IsaFamily::Cdna4, 64) {}
};

template <typename Seed, typename Kernel>
void expect_overlap(Seed seed, Kernel execute, uint32_t overlapping_dst) {
  constexpr uint32_t separate_dst = 192;
  MfmaFixture reference, aliased;
  ASSERT_NE(reference.wf, nullptr);
  ASSERT_NE(aliased.wf, nullptr);
  seed(reference);
  seed(aliased);
  execute(reference, separate_dst);
  execute(aliased, overlapping_dst);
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
    auto kernel = [](MfmaFixture &fx, uint32_t dst) {
      rocjitsu::test::execute_mfma_f32_shape<32, 32, 1, 2>(
          *fx.cu, fx.vbase + dst, fx.vbase + destination_and_source_a, fx.vbase + source_b,
          fx.vbase + accumulator, amdgpu::ACC_FROM_VGPR, 0, 0, 0);
    };
    expect_overlap(seed, kernel, destination_and_source_a);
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
    auto kernel = [](MfmaFixture &fx, uint32_t dst) {
      rocjitsu::test::execute_mfma_half_shape<false, 32, 32, 4, 2>(
          *fx.cu, fx.vbase + dst, fx.vbase + source_a, fx.vbase + source_b, fx.vbase + accumulator,
          amdgpu::ACC_FROM_VGPR, 0, 0, 0);
    };
    expect_overlap(seed, kernel, destination);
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
    auto kernel = [](MfmaFixture &fx, uint32_t dst) {
      rocjitsu::test::execute_mfma_half_shape<true, 32, 32, 4, 2>(
          *fx.cu, fx.vbase + dst, fx.vbase + source_a, fx.vbase + source_b, fx.vbase + accumulator,
          amdgpu::ACC_FROM_VGPR, 0, 0, 0);
    };
    expect_overlap(seed, kernel, destination);
  }
}

// --- integer i8 MFMA: exact MAC, every dispatched shape ---
