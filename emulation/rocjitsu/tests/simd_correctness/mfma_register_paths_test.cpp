// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file mfma_register_paths_test.cpp
/// @brief Wave64 MFMA layouts, aliases, chunk boundaries and register allocation bounds.

#include "mfma_f32_test_dispatch.h"
#include "mfma_f64_test_dispatch.h"
#include "mfma_f8_test_dispatch.h"
#include "mfma_half_test_dispatch.h"
#include "mfma_integer_test_dispatch.h"
#include "mma_exact_test_support.h"
#include "rocjitsu/isa/isa_family.h"
#include "simdojo/components/register_file.h"
#include "simdojo/components/vector_reg.h"
#include "util/data_types.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace mma_exact;

constexpr uint32_t WF_SIZE = 64;
constexpr uint32_t kSourceA = 0;
constexpr uint32_t kSourceB = 16;
constexpr uint32_t kAccumulator = 32;
constexpr uint32_t kDestination = 64;

enum class Overlap { None, Accumulator, SourceA, SourceB };

using MfmaVgpr = simdojo::VectorReg<WF_SIZE, uint32_t>;
using MfmaLazyStorage = simdojo::detail::SoftwareLazyRegisterStorage<MfmaVgpr, 1024>;

struct Shape {
  Fmt input_format;
  Fmt accumulator_format;
  uint32_t a_regs;
  uint32_t b_regs;
  uint32_t d_regs;
  std::optional<Fmt> b_format = std::nullopt; ///< When B's format differs from A's.
};

// Compare a guest register layout with aligned, disjoint inputs and destination.
void expect_equivalent_layout(
    const char *label, const Shape &shape, Overlap overlap, bool cross_chunks, uint32_t seed,
    const std::function<void(ExactFixture &, uint32_t, uint32_t, uint32_t, uint32_t)> &kernel) {
  ExactFixture fixture(rocjitsu::IsaFamily::Cdna4, WF_SIZE);
  ASSERT_NE(fixture.wf, nullptr);
  const uint32_t offset = cross_chunks ? MfmaLazyStorage::registers_per_chunk() - 1 : 0;
  const uint32_t source_a = kSourceA + offset;
  const uint32_t source_b = kSourceB + offset;
  const uint32_t accumulator = kAccumulator + offset;
  const uint32_t destination = overlap == Overlap::Accumulator ? accumulator
                               : overlap == Overlap::SourceA   ? source_a
                               : overlap == Overlap::SourceB   ? source_b
                                                               : kDestination + offset;
  SCOPED_TRACE(static_cast<int>(overlap));
  SCOPED_TRACE(cross_chunks);
  if (cross_chunks) {
    const auto chunk = [&](uint32_t reg) {
      return (fixture.vbase + reg) / MfmaLazyStorage::registers_per_chunk();
    };
    ASSERT_NE(chunk(source_a), chunk(source_a + shape.a_regs - 1));
    ASSERT_NE(chunk(source_b), chunk(source_b + shape.b_regs - 1));
    ASSERT_NE(chunk(destination), chunk(destination + shape.d_regs - 1));
  }
  SCOPED_TRACE(label);
  auto run = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t dst) {
    fixture.seed_words(dst, shape.d_regs, seed + 1000);
    if (shape.accumulator_format == Fmt::I8) {
      fixture.seed_words(c, shape.d_regs, seed + 3);
    } else {
      fixture.seed(c, shape.d_regs, shape.accumulator_format, Mode::RandomInt, seed + 3);
    }
    fixture.seed(b, shape.b_regs, shape.b_format.value_or(shape.input_format), Mode::RandomInt,
                 seed + 2);
    fixture.seed(a, shape.a_regs, shape.input_format, Mode::RandomInt, seed + 1);
    kernel(fixture, fixture.vbase + dst, fixture.vbase + a, fixture.vbase + b, fixture.vbase + c);
    return fixture.snapshot(dst, shape.d_regs);
  };
  const auto reference = run(kSourceA, kSourceB, kAccumulator, kDestination);
  EXPECT_EQ(run(source_a, source_b, accumulator, destination), reference);
}

// Dense-layout predicates accept only shapes whose elements fill every reported
// register; register-observation and alias fixtures depend on that bound.
TEST(MfmaRegisterPathsTest, LayoutPredicatesAcceptOnlyDenseLayouts) {
  constexpr uint32_t kDims[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
  constexpr uint32_t kBatches[] = {1, 2, 3, 4, 8, 16, 32, 64};
  uint32_t accepted = 0;
  for (uint32_t dim : kDims) {
    for (uint32_t k : {1u, 2u, 3u, 4u, 8u, 12u, 16u, 32u, 48u, 64u, 128u, 256u}) {
      for (uint32_t batch : kBatches) {
        for (uint32_t bits : {4u, 6u, 8u, 16u, 32u, 64u}) {
          if (!amdgpu::mfma_input_layout_is_dense(dim, k, batch, bits)) {
            continue;
          }
          ++accepted;
          SCOPED_TRACE(std::format("input {}x{}x{} bits={}", dim, k, batch, bits));
          const uint32_t regs = amdgpu::mfma_dense_reg_count(uint64_t{dim} * k * batch, bits, 64);
          std::vector<bool> used(size_t{regs} * 64);
          for (uint32_t b = 0; b < batch; ++b) {
            for (uint32_t i = 0; i < dim; ++i) {
              for (uint32_t kk = 0; kk < k; ++kk) {
                const auto loc = amdgpu::input_loc(dim, k, batch, i, kk, b, bits);
                const uint32_t last_reg = loc.vgpr_offset + (loc.bit_offset + bits + 31) / 32 - 1;
                ASSERT_LT(loc.lane, 64u);
                ASSERT_LT(last_reg, regs);
                for (uint32_t reg = loc.vgpr_offset; reg <= last_reg; ++reg) {
                  used[size_t{reg} * 64 + loc.lane] = true;
                }
              }
            }
          }
          EXPECT_EQ(std::ranges::count(used, false), 0);
        }
      }
    }
  }
  EXPECT_GT(accepted, 0u);
  accepted = 0;
  for (uint32_t m : kDims) {
    for (uint32_t n : kDims) {
      for (uint32_t batch : kBatches) {
        for (uint32_t words_per_element : {1u, 2u}) {
          if (!amdgpu::mfma_output_layout_is_dense(m, n, batch, words_per_element)) {
            continue;
          }
          ++accepted;
          SCOPED_TRACE(std::format("output {}x{}x{} words={}", m, n, batch, words_per_element));
          const uint64_t words = uint64_t{m} * n * batch * words_per_element;
          ASSERT_EQ(words % 64, 0u);
          std::vector<bool> written(words);
          for (uint32_t b = 0; b < batch; ++b) {
            for (uint32_t i = 0; i < m; ++i) {
              for (uint32_t j = 0; j < n; ++j) {
                const auto out = words_per_element == 1 ? amdgpu::output_loc_32(m, n, i, j, b)
                                                        : amdgpu::output_loc_64(m, n, i, j, b);
                ASSERT_LT(out.lane, 64u);
                for (uint32_t w = 0; w < words_per_element; ++w) {
                  const uint64_t word = uint64_t{out.reg + w} * 64 + out.lane;
                  ASSERT_LT(word, words);
                  ASSERT_FALSE(written[word]) << "reg " << out.reg + w << " lane " << out.lane;
                  written[word] = true;
                }
              }
            }
          }
        }
      }
    }
  }
  EXPECT_GT(accepted, 0u);
}

// A source tuple crossing the allocation reads as zero. A crossing destination discards the write.
TEST(MfmaRegisterPathsTest, OperandsCrossingTheAllocationEnd) {
  ExactFixture fx(rocjitsu::IsaFamily::Cdna4, WF_SIZE);
  ASSERT_NE(fx.wf, nullptr);
  const uint32_t end = fx.cu->vgpr_allocation_block_size();
  ASSERT_GE(end, 48u);
  struct Case {
    const char *name;
    uint32_t a, b, c, d;
  };
  // i8 16x16x64 has four registers in each operand and in the result.
  for (const Case c :
       {Case{"A", end - 2, 4, 8, 16}, Case{"B", 0, end - 2, 8, 16},
        Case{"accumulator", 0, 4, end - 2, 16}, Case{"destination", 0, 4, 8, end - 2}}) {
    for (uint32_t const_acc : {amdgpu::ACC_FROM_VGPR, 5u}) {
      SCOPED_TRACE(std::format("{} const_acc={}", c.name, const_acc));
      fx.seed_words(0, 24, 81);
      fx.seed_words(end - 24, 24, 82);
      // Compare with disjoint tuples, zeroing any source region without an owner.
      constexpr uint32_t reference_a = 0, reference_b = 4, reference_c = 8, reference_d = 16;
      ExactFixture reference(rocjitsu::IsaFamily::Cdna4, WF_SIZE);
      ASSERT_NE(reference.wf, nullptr);
      for (auto [src, dst] :
           {std::pair{c.a, reference_a}, {c.b, reference_b}, {c.c, reference_c}}) {
        for (uint32_t reg = 0; reg < 4; ++reg) {
          for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
            const auto word = src + 4 <= end ? fx.cu->read_vgpr(fx.vbase + src + reg, lane) : 0u;
            reference.cu->write_vgpr(reference.vbase + dst + reg, lane, word);
          }
        }
      }
      auto execute = [&](ExactFixture &input, uint32_t a, uint32_t b, uint32_t acc, uint32_t dst) {
        rocjitsu::test::execute_mfma_i8(*input.cu, 16, 16, 64, 1, input.vbase + dst,
                                        input.vbase + a, input.vbase + b, input.vbase + acc,
                                        const_acc);
      };
      execute(reference, reference_a, reference_b, reference_c, reference_d);
      const uint32_t count = std::min(4u, end - c.d);
      const auto expected =
          count == 4 ? reference.snapshot(reference_d, count) : fx.snapshot(c.d, count);
      execute(fx, c.a, c.b, c.c, c.d);
      EXPECT_EQ(fx.snapshot(c.d, count), expected);
    }
  }
}

// Integer accumulation wraps. On a host with eight int32 lanes the four-column shape also runs
// the matmul's scalar tail.
TEST(MfmaRegisterPathsTest, I8AccumulationWraps) {
  ExactFixture fx(rocjitsu::IsaFamily::Cdna4, WF_SIZE);
  ASSERT_NE(fx.wf, nullptr);
  for (uint32_t lane = 0; lane < WF_SIZE; ++lane) {
    fx.cu->write_vgpr(fx.vbase + kSourceA, lane, 0x01010101u);
    fx.cu->write_vgpr(fx.vbase + kSourceB, lane, 0x01010101u);
    for (uint32_t reg = 0; reg < 4; ++reg) {
      fx.cu->write_vgpr(fx.vbase + kAccumulator + reg, lane, 0x7ffffffeu);
    }
  }
  rocjitsu::test::execute_mfma_i8(*fx.cu, 4, 4, 4, 16, fx.vbase + kDestination, fx.vbase + kSourceA,
                                  fx.vbase + kSourceB, fx.vbase + kAccumulator);
  for (uint32_t word : fx.snapshot(kDestination, 4)) {
    ASSERT_EQ(word, 0x80000002u);
  }
}

TEST(MfmaRegisterPathsTest, F64SeparateAndOverlappingDestinations) {
  struct Mfma {
    uint32_t m, n, k, batch, d_regs;
  };
  for (const Mfma mfma : {Mfma{16, 16, 4, 1, 8}, Mfma{4, 4, 4, 4, 2}}) {
    for (bool cross_chunks : {false, true}) {
      for (Overlap overlap :
           {Overlap::None, Overlap::Accumulator, Overlap::SourceA, Overlap::SourceB}) {
        for (uint32_t neg : {0u, 1u, 2u, 4u, 7u}) {
          for (uint32_t const_acc : {amdgpu::ACC_FROM_VGPR, 0x40000000u}) {
            const Shape shape{Fmt::F64, Fmt::F64, 2, 2, mfma.d_regs};
            expect_equivalent_layout(
                "f64 mfma", shape, overlap, cross_chunks, 11 + neg,
                [&](ExactFixture &fx, uint32_t dst, uint32_t a, uint32_t b, uint32_t c) {
                  rocjitsu::test::execute_mfma_f64_shape(*fx.cu, mfma.m, mfma.n, mfma.k, mfma.batch,
                                                         dst, a, b, c, const_acc, neg);
                });
            if (::testing::Test::HasFatalFailure()) {
              return;
            }
          }
        }
      }
    }
  }
}

TEST(MfmaRegisterPathsTest, I8ShapesAndLanePermutations) {
  struct Mfma {
    uint32_t m, n, k, d_regs;
  };
  struct Permutation {
    uint32_t cbsz, abid, blgp;
  };
  for (const Mfma mfma : {Mfma{16, 16, 64, 4}, Mfma{32, 32, 32, 16}}) {
    for (bool cross_chunks : {false, true}) {
      for (Overlap overlap :
           {Overlap::None, Overlap::Accumulator, Overlap::SourceA, Overlap::SourceB}) {
        for (const Permutation p : {Permutation{0, 0, 0}, Permutation{0, 0, 3}}) {
          for (uint32_t const_acc : {amdgpu::ACC_FROM_VGPR, 7u}) {
            const Shape shape{Fmt::I8, Fmt::I8, 4, 4, mfma.d_regs};
            expect_equivalent_layout(
                "i8 mfma", shape, overlap, cross_chunks, 31 + p.blgp,
                [&](ExactFixture &fx, uint32_t dst, uint32_t a, uint32_t b, uint32_t c) {
                  rocjitsu::test::execute_mfma_i8(*fx.cu, mfma.m, mfma.n, mfma.k, 1, dst, a, b, c,
                                                  const_acc, p.cbsz, p.abid, p.blgp);
                });
            if (::testing::Test::HasFatalFailure()) {
              return;
            }
          }
        }
      }
    }
  }
}

TEST(MfmaRegisterPathsTest, F8F6F4SelectedFormatsAndAliases) {
  // cbsz and blgp select the A and B formats: FP8, BF8, FP6, BF6, FP4.
  constexpr Fmt kFormats[] = {Fmt::FP8, Fmt::BF8, Fmt::RAW6, Fmt::RAW6, Fmt::RAW4};
  constexpr uint32_t kBits[] = {8, 8, 6, 6, 4};
  struct Mfma {
    uint32_t m, n, k, d_regs;
  };
  for (const Mfma mfma : {Mfma{16, 16, 128, 4}, Mfma{32, 32, 64, 16}}) {
    // Both operands exercise 8-, 6- and 4-bit packing without a full pair grid.
    for (const auto &[a_fmt, b_fmt] :
         {std::pair{0U, 0U}, std::pair{0U, 4U}, std::pair{2U, 3U}, std::pair{4U, 1U}}) {
      for (bool cross_chunks : {false, true}) {
        for (Overlap overlap :
             {Overlap::None, Overlap::Accumulator, Overlap::SourceA, Overlap::SourceB}) {
          for (uint32_t const_acc : {amdgpu::ACC_FROM_VGPR, 0x3f800000u}) {
            const std::string label =
                std::format("f8f6f4 {}x{}x{} a={} b={}", mfma.m, mfma.n, mfma.k, a_fmt, b_fmt);
            const Shape shape{kFormats[a_fmt], Fmt::F32,    kBits[a_fmt],
                              kBits[b_fmt],    mfma.d_regs, kFormats[b_fmt]};
            expect_equivalent_layout(
                label.c_str(), shape, overlap, cross_chunks, 41 + a_fmt * 5 + b_fmt,
                [&](ExactFixture &fx, uint32_t dst, uint32_t a, uint32_t b, uint32_t c) {
                  if (mfma.m == 16) {
                    rocjitsu::test::execute_mfma_mixed_shape<16>(*fx.cu, dst, a, b, c, const_acc,
                                                                 a_fmt, b_fmt);
                  } else {
                    rocjitsu::test::execute_mfma_mixed_shape<32>(*fx.cu, dst, a, b, c, const_acc,
                                                                 a_fmt, b_fmt);
                  }
                });
            if (::testing::Test::HasFatalFailure()) {
              return;
            }
          }
        }
      }
    }
  }
}

TEST(MfmaRegisterPathsTest, Bf16FourByFourWithLanePermutations) {
  struct Permutation {
    uint32_t cbsz, abid, blgp;
  };
  // The CDNA4 4x4x4 BF16 instruction has two A and two B registers.
  const Shape shape{Fmt::BF16, Fmt::F32, 2, 2, 4};
  for (Overlap overlap :
       {Overlap::None, Overlap::Accumulator, Overlap::SourceA, Overlap::SourceB}) {
    for (const Permutation p : {Permutation{0, 0, 0}, Permutation{2, 3, 0}, Permutation{4, 9, 5}}) {
      for (uint32_t const_acc : {amdgpu::ACC_FROM_VGPR, 0x3f800000u}) {
        expect_equivalent_layout(
            "bf16 4x4x4x16", shape, overlap, /*cross_chunks=*/false, 51 + p.cbsz,
            [&](ExactFixture &fx, uint32_t dst, uint32_t a, uint32_t b, uint32_t c) {
              rocjitsu::test::execute_mfma_half_shape<true, 4, 4, 4, 16>(
                  *fx.cu, dst, a, b, c, const_acc, p.cbsz, p.abid, p.blgp);
            });
        if (::testing::Test::HasFatalFailure()) {
          return;
        }
      }
    }
  }
}

TEST(MfmaRegisterPathsTest, I8SingleRegisterShapesWithLanePermutations) {
  struct Case {
    uint32_t m, n, k, batch, d_regs, cbsz, abid, blgp;
  };
  // Each shape reads one A and one B register; batched shapes also broadcast A blocks.
  for (const Case c : {Case{32, 32, 8, 1, 16, 0, 0, 3}, Case{16, 16, 16, 1, 4, 0, 0, 5},
                       Case{16, 16, 4, 4, 16, 0, 0, 0}, Case{16, 16, 4, 4, 16, 2, 3, 7},
                       Case{4, 4, 4, 16, 4, 0, 0, 0}, Case{4, 4, 4, 16, 4, 4, 9, 2},
                       Case{4, 4, 4, 16, 4, 1, 1, 6}}) {
    for (Overlap overlap :
         {Overlap::None, Overlap::Accumulator, Overlap::SourceA, Overlap::SourceB}) {
      for (uint32_t const_acc : {amdgpu::ACC_FROM_VGPR, 7u}) {
        const std::string label = std::format("i8 {}x{}x{}x{} cbsz={} abid={} blgp={}", c.m, c.n,
                                              c.k, c.batch, c.cbsz, c.abid, c.blgp);
        const Shape shape{Fmt::I8, Fmt::I8, 1, 1, c.d_regs};
        expect_equivalent_layout(
            label.c_str(), shape, overlap, /*cross_chunks=*/false, 61 + c.cbsz,
            [&](ExactFixture &fx, uint32_t dst, uint32_t a, uint32_t b, uint32_t acc) {
              rocjitsu::test::execute_mfma_i8(*fx.cu, c.m, c.n, c.k, c.batch, dst, a, b, acc,
                                              const_acc, c.cbsz, c.abid, c.blgp);
            });
        if (::testing::Test::HasFatalFailure()) {
          return;
        }
      }
    }
  }
}

template <uint32_t M> void expect_batched_broadcast_paths() {
  constexpr uint32_t cbsz = M == 4 ? 2 : 1;
  for (auto arch : {IsaFamily::Cdna2, IsaFamily::Cdna3, IsaFamily::Cdna4}) {
    ExactFixture fixture(arch, WF_SIZE);
    ASSERT_NE(fixture.wf, nullptr);
    for (Fmt format : {Fmt::F32, Fmt::F16, Fmt::BF16, Fmt::I8}) {
      SCOPED_TRACE(std::format("M={} arch={} format={}", M, int(arch), int(format)));
      const uint32_t k = format == Fmt::F32 ? 1 : 4;
      const auto encode = [=](uint32_t value) {
        if (format == Fmt::F32)
          return std::bit_cast<uint32_t>(float(value));
        if (format == Fmt::F16)
#if defined(__FLT16_MANT_DIG__)
          return uint32_t(std::bit_cast<uint16_t>(_Float16(value))) * 0x10001u;
#else
          return uint32_t(util::f32_to_f16(float(value))) * 0x10001u;
#endif
        if (format == Fmt::BF16)
          return (std::bit_cast<uint32_t>(float(value)) >> 16) * 0x10001u;
        return value * 0x01010101u;
      };
      for (uint32_t lane = 0; lane < 64; ++lane) {
        for (uint32_t reg = 0; reg < k * fmt_bits(format) / 32; ++reg) {
          fixture.cu->write_vgpr(fixture.vbase + kSourceA + reg, lane, encode(lane + 1));
          fixture.cu->write_vgpr(fixture.vbase + kSourceB + reg, lane, encode(1));
        }
        for (uint32_t reg = 0; reg < M; ++reg)
          fixture.cu->write_vgpr(fixture.vbase + kDestination + reg, lane, 0xdeadbeef);
      }
      auto &cu = *fixture.cu;
      const uint32_t dst = fixture.vbase + kDestination;
      const uint32_t a = fixture.vbase + kSourceA, b = fixture.vbase + kSourceB;
      if (format == Fmt::F32)
        rocjitsu::test::execute_mfma_f32_shape<M, M, 1, 64 / M>(cu, dst, a, b, 0, 0, cbsz, 1, 0);
      else if (format == Fmt::F16)
        rocjitsu::test::execute_mfma_half_shape<false, M, M, 4, 64 / M>(cu, dst, a, b, 0, 0, cbsz,
                                                                        1, 0);
      else if (format == Fmt::BF16)
        rocjitsu::test::execute_mfma_half_shape<true, M, M, 4, 64 / M>(cu, dst, a, b, 0, 0, cbsz, 1,
                                                                       0);
      else
        rocjitsu::test::execute_mfma_i8(cu, M, M, 4, 64 / M, dst, a, b, 0, 0, cbsz, 1, 0);
      const auto result = fixture.snapshot(kDestination, M);
      for (uint32_t lane = 0; lane < 64; ++lane) {
        for (uint32_t reg = 0; reg < M; ++reg) {
          const uint32_t batch = M == 4 ? lane / 4 : reg / (M * M / 64);
          const uint32_t row =
              M == 4 ? reg : (reg % (M * M / 64) / 4) * (256 / M) + 4 * (lane / M) + reg % 4;
          const uint32_t source = ((batch >> cbsz << cbsz) + 1) * M + row;
          const uint32_t value = k * (source + 1);
          ASSERT_EQ(result[reg * 64 + lane],
                    format == Fmt::I8 ? value : std::bit_cast<uint32_t>(float(value)))
              << "reg=" << reg << " lane=" << lane;
        }
      }
    }
  }
}

TEST(MfmaRegisterPathsTest, BatchedBroadcastPathsMatchHardware) {
  expect_batched_broadcast_paths<4>();
  expect_batched_broadcast_paths<16>();
  expect_batched_broadcast_paths<32>();
}
} // namespace
