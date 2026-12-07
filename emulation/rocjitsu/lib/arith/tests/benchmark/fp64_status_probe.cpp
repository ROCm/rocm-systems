// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Prices the FP64 exception-status slow path and the vector alternatives.
//
// Measurement only: no production code is changed and nothing here is linked
// into rj_arith. Every candidate is timed against the SAME operand arrays and
// against a verbatim use of the library's own exact rounder as the reference.
//
// Deliberately not a CMake target: it uses AVX-512 intrinsics directly, so it
// needs its own -march and would fail to build on a toolchain targeting a
// lower ISA. Build and run it by hand, from emulation/rocjitsu:
//
//   amdclang++ -O3 -DNDEBUG -std=gnu++20 -march=znver5 \
//     -DRJ_ARITH_IMPL_NAMESPACE=fp64_status_probe \
//     -I lib/arith/src -I lib/arith/include -I lib/cpu/include \
//     lib/arith/tests/benchmark/fp64_status_probe.cpp -o /tmp/fp64_status_probe
//   taskset -c <isolated core> /tmp/fp64_status_probe
//
// Four questions this answers:
//   1. Reproduce or refute "dense FP64 FMA with a scalar status pass costs
//      634.29 ns per Wave32 versus 18.90 ns for values alone".
//   2. Does _MM_FROUND_NO_EXC with an embedded rounding override cost an MXCSR
//      round trip on Zen 5? If it does, the directed-rounding design dies.
//   3. What does one lane of the exact 128-bit path actually cost?
//   4. Where is the sparse-EXEC crossover between a vector classifier and a
//      per-lane scalar loop?

#include "common/uint128.h"
#include "fp/fp64_round.h"
#include "rj_arith/detail/rj_arith_common.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace {

using namespace rocjitsu::arith::fp64_status_probe;

constexpr int kLanes = 32;

uint64_t next_random(uint64_t &state) {
  state += 0x9e3779b97f4a7c15ULL;
  uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

struct Operands {
  alignas(64) double a[kLanes], b[kLanes], c[kLanes];
  alignas(64) uint64_t ba[kLanes], bb[kLanes], bc[kLanes];
  alignas(64) double out[kLanes];

  Operands() {
    uint64_t state = 0x1234abcd5678ef01ULL;
    for (int lane = 0; lane < kLanes; ++lane) {
      // Ordinary normals in a mid binade: products stay normal, so every lane
      // is an "easy" lane and the slow path is being priced at its best case.
      const uint64_t fraction = next_random(state) & 0xfffffffffffffULL;
      const uint64_t exponent = 1014ULL + (next_random(state) % 20ULL);
      const uint64_t sign = (next_random(state) & 1) << 63;
      ba[lane] = sign | (exponent << 52) | fraction;
      bb[lane] = (next_random(state) & 1ULL) << 63 |
                 ((1014ULL + (next_random(state) % 20ULL)) << 52) |
                 (next_random(state) & 0xfffffffffffffULL);
      bc[lane] = (next_random(state) & 1ULL) << 63 |
                 ((1014ULL + (next_random(state) % 20ULL)) << 52) |
                 (next_random(state) & 0xfffffffffffffULL);
      memcpy(&a[lane], &ba[lane], 8);
      memcpy(&b[lane], &bb[lane], 8);
      memcpy(&c[lane], &bc[lane], 8);
    }
  }
};

// ---------------------------------------------------------------------------
// Reference: one lane of exact FP64 status, built only from the library's own
// headers. This is the shape decision Q14 prescribes ("extend the accumulator
// that already exists"), so it is the right thing to price.
// ---------------------------------------------------------------------------

uint32_t reference_lane_causes(uint64_t a, uint64_t b, uint64_t c, unsigned rounding) {
  constexpr uint64_t kSign = 0x8000000000000000ULL;
  constexpr uint64_t kInfinity = 0x7ff0000000000000ULL;
  constexpr uint64_t kNormal = 0x0010000000000000ULL;
  uint32_t causes = 0;
  bool nonfinite = false;
  for (uint64_t bits : {a, b, c}) {
    const uint64_t magnitude = bits & ~kSign;
    if (magnitude > kInfinity) {
      if (!(magnitude & 0x0008000000000000ULL)) {
        causes |= RJ_ARITH_EXCEPTION_INVALID;
      }
      nonfinite = true;
    } else if (magnitude == kInfinity) {
      nonfinite = true;
    } else if (magnitude && magnitude < kNormal) {
      causes |= RJ_ARITH_EXCEPTION_INPUT_DENORM;
    }
  }
  if (nonfinite) {
    return causes;
  }
  // The delivered result, and the exact sum it came from.
  const FmaSumF64 sum = fma_sum_f64(a, b, c, rounding);
  const uint64_t result = fma_round_ieee(sum.significand, sum.exponent, sum.negative, rounding);

  // INEXACT: round-toward-zero and round-away differ iff bits were discarded.
  const uint64_t toward_zero = fma_round_ieee(sum.significand, sum.exponent, sum.negative, 3);
  const uint64_t away =
      fma_round_ieee(sum.significand, sum.exponent, sum.negative, sum.negative ? 2U : 1U);
  if (toward_zero != away) {
    causes |= RJ_ARITH_EXCEPTION_INEXACT;
    // Tininess after rounding with an unbounded exponent, per rounding_status.h.
    if (fma_tiny_f64(a, b, c, rounding)) {
      causes |= RJ_ARITH_EXCEPTION_UNDERFLOW;
    }
    if ((result & ~kSign) >= kInfinity) {
      causes |= RJ_ARITH_EXCEPTION_OVERFLOW;
    }
  }
  return causes;
}

// ---------------------------------------------------------------------------
// Candidates
// ---------------------------------------------------------------------------

// Values only, AVX-512, 32 FP64 lanes. The floor.
[[gnu::noinline]] uint32_t values_only(const Operands &ops, double *out) {
  for (int lane = 0; lane < kLanes; lane += 8) {
    __m512d x = _mm512_load_pd(ops.a + lane);
    __m512d y = _mm512_load_pd(ops.b + lane);
    __m512d z = _mm512_load_pd(ops.c + lane);
    _mm512_store_pd(out + lane, _mm512_fmadd_pd(x, y, z));
  }
  return 0;
}

// Values plus the exact 128-bit scalar classifier on every lane. This is the
// shape the 634 ns figure describes.
[[gnu::noinline]] uint32_t scalar_status_all_lanes(const Operands &ops, double *out,
                                                   uint32_t active) {
  values_only(ops, out);
  uint32_t causes = 0;
  for (int lane = 0; lane < kLanes; ++lane) {
    if ((active >> lane) & 1) {
      causes |= reference_lane_causes(ops.ba[lane], ops.bb[lane], ops.bc[lane], 0);
    }
  }
  return causes;
}

// Values plus vector directed-rounding INEXACT detection, with the scalar path
// taken only for lanes the value kernel already marks as needing repair.
[[gnu::noinline]] uint32_t vector_status(const Operands &ops, double *out, uint32_t active) {
  uint32_t causes = 0;
  uint32_t repair = 0;
  for (int lane = 0; lane < kLanes; lane += 8) {
    __m512d x = _mm512_load_pd(ops.a + lane);
    __m512d y = _mm512_load_pd(ops.b + lane);
    __m512d z = _mm512_load_pd(ops.c + lane);
    __m512d value = _mm512_fmadd_pd(x, y, z);
    __m512d dn = _mm512_fmadd_round_pd(x, y, z, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m512d up = _mm512_fmadd_round_pd(x, y, z, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
    _mm512_store_pd(out + lane, value);

    const __mmask8 lane_mask = __mmask8(active >> lane);
    const __mmask8 inexact = _mm512_cmp_pd_mask(dn, up, _CMP_NEQ_OQ) & lane_mask;
    if (inexact) {
      causes |= RJ_ARITH_EXCEPTION_INEXACT;
    }
    // The repair set: subnormal/zero magnitudes that are not exact cancellation,
    // and nonfinite results. Mirrors fma_exact_x86_64_v4.h:111-112 in FP64.
    __m512i bits = _mm512_castpd_si512(value);
    __m512i magnitude = _mm512_and_si512(bits, _mm512_set1_epi64(0x7fffffffffffffffLL));
    __mmask8 tiny = _mm512_cmple_epu64_mask(magnitude, _mm512_set1_epi64(0x0010000000000000LL));
    __mmask8 big = _mm512_cmpge_epu64_mask(magnitude, _mm512_set1_epi64(0x7ff0000000000000LL));
    repair |= uint32_t(__mmask8((tiny | big) & lane_mask)) << lane;
  }
  for (uint32_t bits = repair; bits; bits &= bits - 1) {
    const int lane = __builtin_ctz(bits);
    causes |= reference_lane_causes(ops.ba[lane], ops.bb[lane], ops.bc[lane], 0);
  }
  return causes;
}

// Raw throughput probe: plain FMA against embedded-rounding FMA, same count.
[[gnu::noinline]] double plain_fma_chain(const Operands &ops, int repeats, double seed) {
  __m512d acc = _mm512_set1_pd(seed);
  __m512d x = _mm512_load_pd(ops.a), y = _mm512_load_pd(ops.b);
  for (int i = 0; i < repeats; ++i) {
    acc = _mm512_fmadd_pd(x, y, acc);
  }
  return _mm512_reduce_add_pd(acc);
}

[[gnu::noinline]] double round_fma_chain(const Operands &ops, int repeats, double seed) {
  __m512d acc = _mm512_set1_pd(seed);
  __m512d x = _mm512_load_pd(ops.a), y = _mm512_load_pd(ops.b);
  for (int i = 0; i < repeats; ++i) {
    acc = _mm512_fmadd_round_pd(x, y, acc, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
  }
  return _mm512_reduce_add_pd(acc);
}

// ---------------------------------------------------------------------------

template <typename Call> double median_ns(Call call, int repetitions, uint64_t iterations) {
  std::vector<double> samples;
  for (int rep = 0; rep < repetitions; ++rep) {
    auto start = std::chrono::steady_clock::now();
    uint32_t sink = 0;
    for (uint64_t i = 0; i < iterations; ++i) {
      sink += call();
      __asm__ __volatile__("" : "+r"(sink) : : "memory");
    }
    auto elapsed = std::chrono::steady_clock::now() - start;
    samples.push_back(std::chrono::duration<double, std::nano>(elapsed).count() /
                      double(iterations));
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

int popcount32(uint32_t value) { return __builtin_popcount(value); }

} // namespace

int main() {
  Operands ops;
  alignas(64) double out[kLanes];
  const int repetitions = 15;
  const uint64_t iterations = 20000;

  std::printf("FP64 FMA Wave32, ordinary normal lanes, AVX-512, median of %d reps\n\n",
              repetitions);

  const double values = median_ns([&] { return values_only(ops, out); }, repetitions, iterations);
  const double scalar_dense = median_ns(
      [&] { return scalar_status_all_lanes(ops, out, 0xffffffffU); }, repetitions, iterations / 20);
  const double vector_dense =
      median_ns([&] { return vector_status(ops, out, 0xffffffffU); }, repetitions, iterations);

  std::printf("%-46s %9.2f ns\n", "values only (32 lanes)", values);
  std::printf("%-46s %9.2f ns   %6.1fx values\n", "values + exact 128-bit scalar, all 32 lanes",
              scalar_dense, scalar_dense / values);
  std::printf("%-46s %9.2f ns   %6.1fx values\n", "values + vector directed-rounding status",
              vector_dense, vector_dense / values);
  std::printf("%-46s %9.2f ns\n", "  -> per-lane exact 128-bit cost",
              (scalar_dense - values) / 32.0);
  std::printf("\n");

  // MXCSR question: embedded rounding against plain FMA, identical op count.
  // Return the real result bits, and vary the seed per call, so neither chain
  // can be hoisted out of the timing loop or common-subexpression eliminated.
  const int chain = 1000;
  uint64_t tick = 0;
  const double plain = median_ns(
      [&] {
        const double value = plain_fma_chain(ops, chain, double(++tick));
        uint64_t bits;
        memcpy(&bits, &value, 8);
        return uint32_t(bits);
      },
      repetitions, 2000);
  const double rounded = median_ns(
      [&] {
        const double value = round_fma_chain(ops, chain, double(++tick));
        uint64_t bits;
        memcpy(&bits, &value, 8);
        return uint32_t(bits);
      },
      repetitions, 2000);
  std::printf("Embedded-rounding cost probe (%d dependent FMAs per call)\n", chain);
  std::printf("%-46s %9.2f ns  (%.3f ns/FMA)\n", "_mm512_fmadd_pd", plain, plain / chain);
  std::printf("%-46s %9.2f ns  (%.3f ns/FMA)\n", "_mm512_fmadd_round_pd + NO_EXC", rounded,
              rounded / chain);
  std::printf("%-46s %9.3fx\n\n", "ratio", rounded / plain);

  // Sparse-EXEC crossover.
  std::printf("Sparse EXEC: cost against active lane count\n");
  std::printf("%-8s %12s %12s %12s\n", "lanes", "scalar-all", "vector", "winner");
  for (int lanes : {1, 2, 4, 8, 16, 24, 32}) {
    const uint32_t mask = lanes == 32 ? 0xffffffffU : ((1U << lanes) - 1U);
    const double s = median_ns([&] { return scalar_status_all_lanes(ops, out, mask); }, repetitions,
                               iterations / 20);
    const double v =
        median_ns([&] { return vector_status(ops, out, mask); }, repetitions, iterations);
    std::printf("%-8d %12.2f %12.2f %12s\n", popcount32(mask), s, v, v < s ? "vector" : "scalar");
  }
  return 0;
}
