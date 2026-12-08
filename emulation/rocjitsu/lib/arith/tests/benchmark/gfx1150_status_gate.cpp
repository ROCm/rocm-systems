// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Whole-state differential gate for the gfx1150 FP32 reporting path.
//
// Prints one FNV-1a hash over every observable output of every case:
// the full destination VGPR array (all 32/64 lanes, including lanes the call
// must leave untouched), the accumulated status word, and the returned error
// code. Build it against two libraries and compare the hashes; they must be
// identical for a cost-only change.
//
// Covers: five operations, both wave widths, reporting on and off, every
// output modifier, CLAMP, ABS/NEG on each source, all four guest rounding
// modes, input/output denormal flushing, DX10_CLAMP_OFF, several EXEC shapes
// including empty and holes, destination-aliases-source, and a pre-seeded
// status word so the required OR-accumulate behaviour is observable.

#include "benchmark/fp_status_populations.h"
#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <vector>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace {

uint64_t hash_state = 0xcbf29ce484222325ULL;

void feed(const void *data, size_t bytes) {
  const uint8_t *p = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < bytes; ++i) {
    hash_state ^= p[i];
    hash_state *= 0x100000001b3ULL;
  }
}

uint64_t next_random(uint64_t &state) {
  state += 0x9e3779b97f4a7c15ULL;
  uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// A spread of encodings that reaches every branch of the classifier: ordinary
// normals, both zeros, the subnormal extremes, the normal boundary, the largest
// finite, both infinities, a quiet NaN and a signalling NaN.
uint32_t operand(uint64_t &state, int lane) {
  static const uint32_t special[] = {
      0x00000000U, 0x80000000U, 0x00000001U, 0x80000001U, 0x007fffffU, 0x00800000U,
      0x7f7fffffU, 0xff7fffffU, 0x7f800000U, 0xff800000U, 0x7fc00000U, 0x7f800001U,
      0x3f800000U, 0xbf800000U, 0x00400000U, 0x40000000U,
  };
  const uint64_t draw = next_random(state);
  // Mix specials into every wave so a wave is never uniformly ordinary.
  if ((lane & 3) == 0) {
    return special[draw % (sizeof(special) / sizeof(special[0]))];
  }
  if (draw & 1) {
    // Mid-binade normals, so ordinary lanes dominate as they do in real code.
    return uint32_t(((draw >> 1) & 0x807fffffU) | ((110U + (draw >> 40) % 40U) << 23));
  }
  return uint32_t(draw);
}

// Operand source for one round. The first rounds are the directed populations
// the cost benchmark uses, because the random generator alone never produces an
// inexact subnormal result (no UNDERFLOW) nor a wave whose only subnormal is in
// B -- two mutants escaped the gate until these were added.
void fill_round(int round, uint64_t &state, uint32_t (&a)[64], uint32_t (&b)[64],
                uint32_t (&c)[64]) {
  using rocjitsu::arith::test::Population;
  static const Population populations[] = {
      Population::DenseNormals, Population::Cancellation, Population::BoundarySubnormal,
      Population::Nonfinite,    Population::Mixed,
  };
  const int count = int(sizeof(populations) / sizeof(populations[0]));
  if (round < count) {
    uint32_t pa[32], pb[32], pc[32];
    rocjitsu::arith::test::fill_f32(populations[round], pa, pb, pc);
    for (int lane = 0; lane < 64; ++lane) {
      a[lane] = pa[lane & 31];
      b[lane] = pb[lane & 31];
      c[lane] = pc[lane & 31];
    }
    return;
  }
  if (round == count) {
    // Exactly one operand position subnormal per lane group, so a classifier
    // that reads only one source cannot reproduce the wave-wide OR.
    for (int lane = 0; lane < 64; ++lane) {
      a[lane] = (lane % 3) == 0 ? 0x00000001U : 0x3f800000U;
      b[lane] = (lane % 3) == 1 ? 0x00000001U : 0x40000000U;
      c[lane] = (lane % 3) == 2 ? 0x80000001U : 0x3f000000U;
    }
    return;
  }
  if (round == count + 1) {
    // Inexact subnormal results: a normal just above the boundary times a
    // factor just under one half. This is what raises UNDERFLOW.
    for (int lane = 0; lane < 64; ++lane) {
      a[lane] = 0x00800000U + uint32_t(lane * 7919U % 0x7fffffU);
      b[lane] = (lane & 1) ? 0x3f000001U : 0x3e800003U;
      c[lane] = (lane & 3) == 0 ? 0x80000001U : 0x00000000U;
    }
    return;
  }
  for (int lane = 0; lane < 64; ++lane) {
    a[lane] = operand(state, lane);
    b[lane] = operand(state, lane + 1);
    c[lane] = operand(state, lane + 2);
  }
}

enum class Op { Add, Sub, Subrev, Mul, Fma };

int call32(Op op, uint64_t flags, uint32_t exec, uint64_t modifiers, uint32_t *const *d,
           const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
           uint32_t *status) {
  switch (op) {
  case Op::Add:
    return rj_arith_v_add_f32_w32_gfx1150(flags, exec, modifiers, d, a, b, status);
  case Op::Sub:
    return rj_arith_v_sub_f32_w32_gfx1150(flags, exec, modifiers, d, a, b, status);
  case Op::Subrev:
    return rj_arith_v_subrev_f32_w32_gfx1150(flags, exec, modifiers, d, a, b, status);
  case Op::Mul:
    return rj_arith_v_mul_f32_w32_gfx1150(flags, exec, modifiers, d, a, b, status);
  case Op::Fma:
    return rj_arith_v_fma_f32_w32_gfx1150(flags, exec, modifiers, d, a, b, c, status);
  }
  return -1;
}

int call64(Op op, uint64_t flags, uint64_t exec, uint64_t modifiers, uint32_t *const *d,
           const uint32_t *const *a, const uint32_t *const *b, const uint32_t *const *c,
           uint32_t *status) {
  switch (op) {
  case Op::Add:
    return rj_arith_v_add_f32_w64_gfx1150(flags, exec, modifiers, d, a, b, status);
  case Op::Sub:
    return rj_arith_v_sub_f32_w64_gfx1150(flags, exec, modifiers, d, a, b, status);
  case Op::Subrev:
    return rj_arith_v_subrev_f32_w64_gfx1150(flags, exec, modifiers, d, a, b, status);
  case Op::Mul:
    return rj_arith_v_mul_f32_w64_gfx1150(flags, exec, modifiers, d, a, b, status);
  case Op::Fma:
    return rj_arith_v_fma_f32_w64_gfx1150(flags, exec, modifiers, d, a, b, c, status);
  }
  return -1;
}

} // namespace

int main() {
  const uint64_t semantics[] = {
      RJ_ARITH_SEMANTICS_LOOSE,
      RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT,
      RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS,
      RJ_ARITH_SEMANTICS_COMPATIBILITY,
  };
  const uint64_t guest[] = {
      0,
      RJ_ARITH_FP_DX10_CLAMP_OFF,
      RJ_ARITH_FP_DX10_CLAMP_OFF | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS,
      RJ_ARITH_FP_DX10_CLAMP_OFF | RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
      RJ_ARITH_FP_DX10_CLAMP_OFF | RJ_ARITH_FP_FLUSH_INPUT_DENORMALS |
          RJ_ARITH_FP_FLUSH_OUTPUT_DENORMALS,
      RJ_ARITH_FP_DX10_CLAMP_OFF | RJ_ARITH_FP_ROUND_UP,
      RJ_ARITH_FP_DX10_CLAMP_OFF | RJ_ARITH_FP_ROUND_DOWN,
      RJ_ARITH_FP_DX10_CLAMP_OFF | RJ_ARITH_FP_ROUND_ZERO,
      RJ_ARITH_FP_DX10_CLAMP_OFF | RJ_ARITH_FP_IEEE_MODE,
  };
  const uint64_t modifier_set[] = {
      0,
      1ULL << 6, // OMOD x2
      2ULL << 6, // OMOD x4
      3ULL << 6, // OMOD /2
      RJ_ARITH_ALU_CLAMP,
      RJ_ARITH_ALU_CLAMP | (1ULL << 6),
      RJ_ARITH_ALU_ABS_A,
      RJ_ARITH_ALU_NEG_A,
      RJ_ARITH_ALU_ABS_B | RJ_ARITH_ALU_NEG_B,
      RJ_ARITH_ALU_NEG_C,
      RJ_ARITH_ALU_ABS_A | RJ_ARITH_ALU_NEG_B | (2ULL << 6),
  };
  const uint32_t exec_set[] = {
      0x00000000U, 0xffffffffU, 0x00000001U, 0x80000000U,
      0x0000ffffU, 0xaaaaaaaaU, 0x12345678U, 0x7fffffffU,
  };

  // The backend is selected by the CPU level carried in flags. Without this
  // axis the gate silently tests only the baseline path, and no SIMD mutant
  // would ever be caught.
  std::vector<uint64_t> levels;
  {
    const uint64_t supported = rj_cpu_init_flags() & RJ_CPU_LEVEL_MASK;
    for (uint64_t level :
         {RJ_CPU_BASELINE, RJ_CPU_X86_64_V3, RJ_CPU_X86_64_V4, RJ_CPU_X86_64_ZEN4}) {
      if (level <= supported) {
        levels.push_back(level);
      }
    }
  }

  uint64_t state = 0xfeedfacecafebeefULL;
  long cases = 0;
  // Successful calls per guest configuration: gfx1150, the plain/gfx12/gfx1250 MUL exports,
  // and the gfx12/gfx10 ordinary exports. An entry that never succeeds hashes only an error.
  constexpr int kGuests = int(sizeof(guest) / sizeof(guest[0]));
  long successes[6][kGuests] = {};

  for (int round = 0; round < 14; ++round) {
    alignas(64) uint32_t a[64], b[64], c[64], d[64], initial_d[64];
    fill_round(round, state, a, b, c);
    for (int lane = 0; lane < 64; ++lane) {
      initial_d[lane] = uint32_t(next_random(state));
    }
    for (Op op : {Op::Add, Op::Sub, Op::Subrev, Op::Mul, Op::Fma}) {
      for (uint64_t mode : semantics) {
        for (int g = 0; g < kGuests; ++g) {
          const uint64_t extra = guest[g];
          for (uint64_t modifiers : modifier_set) {
            for (uint32_t exec : exec_set) {
              for (uint64_t cpu : levels) {
                const uint64_t flags = mode | extra | cpu;
                const uint32_t *pa = a, *pb = b, *pc = c;
                uint32_t *pd = d;

                // Wave32, distinct destination. Seed the status so the contract's
                // OR-accumulate (never overwrite) is part of the hash.
                memcpy(d, initial_d, sizeof(d));
                uint32_t status = 0x00000080U;
                int error = call32(op, flags, exec, modifiers, &pd, &pa, &pb, &pc, &status);
                successes[0][g] += error == RJ_ARITH_SUCCESS;
                feed(&error, sizeof(error));
                feed(&status, sizeof(status));
                feed(d, 32 * sizeof(uint32_t));
                ++cases;

                // Wave64 over the same operands.
                memcpy(d, initial_d, sizeof(d));
                status = 0x00000080U;
                const uint64_t exec64 = (uint64_t(exec) << 32) | exec;
                error = call64(op, flags, exec64, modifiers, &pd, &pa, &pb, &pc, &status);
                feed(&error, sizeof(error));
                feed(&status, sizeof(status));
                feed(d, 64 * sizeof(uint32_t));
                ++cases;

                // Destination aliases source A, which is why the kernel stages.
                alignas(64) uint32_t aliased[64];
                memcpy(aliased, a, sizeof(aliased));
                const uint32_t *alias_a = aliased;
                uint32_t *alias_d = aliased;
                status = 0x00000080U;
                error = call32(op, flags, exec, modifiers, &alias_d, &alias_a, &pb, &pc, &status);
                feed(&error, sizeof(error));
                feed(&status, sizeof(status));
                feed(aliased, 32 * sizeof(uint32_t));
                ++cases;
              }
            }
          }
        }
      }
    }
  }
  // ---------------------------------------------------------------------
  // The plain FP32 binary exports, whose Compatibility path owns the MUL
  // exception classifier (fp/compatibility_binary_status.h). gfx1150 above
  // reaches those exports only in mode 2, so this section is what covers the
  // classifier itself, on all three architecture variants.
  // ---------------------------------------------------------------------
  for (int round = 0; round < 14; ++round) {
    alignas(64) uint32_t a[64], b[64], c[64], d[64], initial_d[64];
    fill_round(round, state, a, b, c);
    for (int lane = 0; lane < 64; ++lane) {
      initial_d[lane] = uint32_t(next_random(state));
    }
    for (int variant = 0; variant < 3; ++variant) {
      for (uint64_t mode : semantics) {
        for (int g = 0; g < kGuests; ++g) {
          // gfx12 and gfx1250 MODE have no DX10_CLAMP bit, so their exports reject the flag.
          const uint64_t extra = variant ? guest[g] & ~RJ_ARITH_FP_DX10_CLAMP_OFF : guest[g];
          for (uint64_t modifiers : modifier_set) {
            for (uint32_t exec : exec_set) {
              for (uint64_t cpu : levels) {
                const uint64_t flags = mode | extra | cpu;
                const uint32_t *pa = a, *pb = b;
                uint32_t *pd = d;
                memcpy(d, initial_d, sizeof(d));
                uint32_t status = 0x00000080U;
                int error = 0;
                switch (variant) {
                case 0:
                  error = rj_arith_v_mul_f32_w32(flags, exec, modifiers, &pd, &pa, &pb, &status);
                  break;
                case 1:
                  error =
                      rj_arith_v_mul_f32_w32_gfx12(flags, exec, modifiers, &pd, &pa, &pb, &status);
                  break;
                default:
                  error = rj_arith_v_mul_f32_w32_gfx1250(flags, exec, modifiers, &pd, &pa, &pb,
                                                         &status);
                  break;
                }
                successes[1 + variant][g] += error == RJ_ARITH_SUCCESS;
                feed(&error, sizeof(error));
                feed(&status, sizeof(status));
                feed(d, 32 * sizeof(uint32_t));
                ++cases;

                // Wave64, which splits into two independently classified halves.
                memcpy(d, initial_d, sizeof(d));
                status = 0x00000080U;
                const uint64_t exec64 = (uint64_t(exec) << 32) | (exec ^ 0x0f0f0f0fU);
                switch (variant) {
                case 0:
                  error = rj_arith_v_mul_f32_w64(flags, exec64, modifiers, &pd, &pa, &pb, &status);
                  break;
                case 1:
                  error = rj_arith_v_mul_f32_w64_gfx12(flags, exec64, modifiers, &pd, &pa, &pb,
                                                       &status);
                  break;
                default:
                  error = rj_arith_v_mul_f32_w64_gfx1250(flags, exec64, modifiers, &pd, &pa, &pb,
                                                         &status);
                  break;
                }
                feed(&error, sizeof(error));
                feed(&status, sizeof(status));
                feed(d, 64 * sizeof(uint32_t));
                ++cases;
              }
            }
          }
        }
      }
    }
  }

  // ---------------------------------------------------------------------
  // The gfx12 (RDNA4) and gfx10 (pre-GFX12) ordinary arithmetic exports.
  // These are the exports Wave 3 reports from, and they are the only ones
  // that reach the FP32 binary and FMA status kernels: the gfx1150 section
  // above routes through its own Compatibility classifier, and the plain
  // exports above cover MUL only. Without this section the SIMD work in the
  // stacked child is not executed by the gate at all.
  //
  // FMAC takes D as its addend, and FMAAK/FMAMK take a literal in place of
  // one register source, so each is called in its own shape rather than
  // through a common three-source helper.
  // ---------------------------------------------------------------------
  for (int round = 0; round < 14; ++round) {
    alignas(64) uint32_t a[64], b[64], c[64], d[64], initial_d[64];
    fill_round(round, state, a, b, c);
    for (int lane = 0; lane < 64; ++lane) {
      initial_d[lane] = uint32_t(next_random(state));
    }
    // Literals drawn from the same spread as the operands, so a literal lane
    // can be subnormal, infinite or NaN as a register lane can.
    const uint32_t literals[] = {0x3f800000U, 0x00000001U, 0x7f7fffffU, 0x7fc00000U};
    for (int variant = 0; variant < 2; ++variant) { // 0 = gfx12, 1 = gfx10
      for (uint64_t mode : semantics) {
        for (int g = 0; g < kGuests; ++g) {
          // gfx12 MODE has no DX10_CLAMP bit, so its exports reject the flag.
          const uint64_t extra = variant == 0 ? guest[g] & ~RJ_ARITH_FP_DX10_CLAMP_OFF : guest[g];
          for (uint64_t modifiers : modifier_set) {
            for (uint32_t exec : exec_set) {
              for (uint64_t cpu : levels) {
                const uint64_t flags = mode | extra | cpu;
                const uint32_t *pa = a, *pb = b, *pc = c;
                uint32_t *pd = d;
                const uint64_t exec64 = (uint64_t(exec) << 32) | (exec ^ 0x0f0f0f0fU);
                const uint32_t literal = literals[round & 3];

                // One record per call: error, accumulated status, and the full
                // destination array including the lanes the call must preserve.
                const auto record = [&](int error, uint32_t status, const uint32_t *dest,
                                        int lanes) {
                  successes[4 + variant][g] += error == RJ_ARITH_SUCCESS;
                  feed(&error, sizeof(error));
                  feed(&status, sizeof(status));
                  feed(dest, size_t(lanes) * sizeof(uint32_t));
                  ++cases;
                };

                for (Op op : {Op::Add, Op::Sub, Op::Subrev, Op::Mul}) {
                  memcpy(d, initial_d, sizeof(d));
                  uint32_t status = 0x00000080U;
                  int error = 0;
                  if (variant == 0) {
                    switch (op) {
                    case Op::Add:
                      error = rj_arith_v_add_f32_w32_gfx12(flags, exec, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    case Op::Sub:
                      error = rj_arith_v_sub_f32_w32_gfx12(flags, exec, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    case Op::Subrev:
                      error = rj_arith_v_subrev_f32_w32_gfx12(flags, exec, modifiers, &pd, &pa, &pb,
                                                              &status);
                      break;
                    default:
                      error = rj_arith_v_mul_f32_w32_gfx12(flags, exec, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    }
                  } else {
                    switch (op) {
                    case Op::Add:
                      error = rj_arith_v_add_f32_w32_gfx10(flags, exec, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    case Op::Sub:
                      error = rj_arith_v_sub_f32_w32_gfx10(flags, exec, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    case Op::Subrev:
                      error = rj_arith_v_subrev_f32_w32_gfx10(flags, exec, modifiers, &pd, &pa, &pb,
                                                              &status);
                      break;
                    default:
                      error = rj_arith_v_mul_f32_w32_gfx10(flags, exec, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    }
                  }
                  record(error, status, d, 32);

                  memcpy(d, initial_d, sizeof(d));
                  status = 0x00000080U;
                  if (variant == 0) {
                    switch (op) {
                    case Op::Add:
                      error = rj_arith_v_add_f32_w64_gfx12(flags, exec64, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    case Op::Sub:
                      error = rj_arith_v_sub_f32_w64_gfx12(flags, exec64, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    case Op::Subrev:
                      error = rj_arith_v_subrev_f32_w64_gfx12(flags, exec64, modifiers, &pd, &pa,
                                                              &pb, &status);
                      break;
                    default:
                      error = rj_arith_v_mul_f32_w64_gfx12(flags, exec64, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    }
                  } else {
                    switch (op) {
                    case Op::Add:
                      error = rj_arith_v_add_f32_w64_gfx10(flags, exec64, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    case Op::Sub:
                      error = rj_arith_v_sub_f32_w64_gfx10(flags, exec64, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    case Op::Subrev:
                      error = rj_arith_v_subrev_f32_w64_gfx10(flags, exec64, modifiers, &pd, &pa,
                                                              &pb, &status);
                      break;
                    default:
                      error = rj_arith_v_mul_f32_w64_gfx10(flags, exec64, modifiers, &pd, &pa, &pb,
                                                           &status);
                      break;
                    }
                  }
                  record(error, status, d, 64);
                }

                // Three-source FMA.
                memcpy(d, initial_d, sizeof(d));
                uint32_t status = 0x00000080U;
                int error = variant == 0 ? rj_arith_v_fma_f32_w32_gfx12(flags, exec, modifiers, &pd,
                                                                        &pa, &pb, &pc, &status)
                                         : rj_arith_v_fma_f32_w32_gfx10(flags, exec, modifiers, &pd,
                                                                        &pa, &pb, &pc, &status);
                record(error, status, d, 32);

                memcpy(d, initial_d, sizeof(d));
                status = 0x00000080U;
                error = variant == 0 ? rj_arith_v_fma_f32_w64_gfx12(flags, exec64, modifiers, &pd,
                                                                    &pa, &pb, &pc, &status)
                                     : rj_arith_v_fma_f32_w64_gfx10(flags, exec64, modifiers, &pd,
                                                                    &pa, &pb, &pc, &status);
                record(error, status, d, 64);

                // FMAC accumulates into D, so the destination is also a source.
                memcpy(d, initial_d, sizeof(d));
                status = 0x00000080U;
                error = variant == 0 ? rj_arith_v_fmac_f32_w32_gfx12(flags, exec, modifiers, &pd,
                                                                     &pa, &pb, &status)
                                     : rj_arith_v_fmac_f32_w32_gfx10(flags, exec, modifiers, &pd,
                                                                     &pa, &pb, &status);
                record(error, status, d, 32);

                memcpy(d, initial_d, sizeof(d));
                status = 0x00000080U;
                error = variant == 0 ? rj_arith_v_fmac_f32_w64_gfx12(flags, exec64, modifiers, &pd,
                                                                     &pa, &pb, &status)
                                     : rj_arith_v_fmac_f32_w64_gfx10(flags, exec64, modifiers, &pd,
                                                                     &pa, &pb, &status);
                record(error, status, d, 64);

                // FMAAK: A * B + literal. FMAMK: A * literal + B.
                memcpy(d, initial_d, sizeof(d));
                status = 0x00000080U;
                error = variant == 0 ? rj_arith_v_fmaak_f32_w32_gfx12(flags, exec, modifiers, &pd,
                                                                      &pa, &pb, literal, &status)
                                     : rj_arith_v_fmaak_f32_w32_gfx10(flags, exec, modifiers, &pd,
                                                                      &pa, &pb, literal, &status);
                record(error, status, d, 32);

                memcpy(d, initial_d, sizeof(d));
                status = 0x00000080U;
                error = variant == 0 ? rj_arith_v_fmaak_f32_w64_gfx12(flags, exec64, modifiers, &pd,
                                                                      &pa, &pb, literal, &status)
                                     : rj_arith_v_fmaak_f32_w64_gfx10(flags, exec64, modifiers, &pd,
                                                                      &pa, &pb, literal, &status);
                record(error, status, d, 64);

                memcpy(d, initial_d, sizeof(d));
                status = 0x00000080U;
                error = variant == 0 ? rj_arith_v_fmamk_f32_w32_gfx12(flags, exec, modifiers, &pd,
                                                                      &pa, literal, &pb, &status)
                                     : rj_arith_v_fmamk_f32_w32_gfx10(flags, exec, modifiers, &pd,
                                                                      &pa, literal, &pb, &status);
                record(error, status, d, 32);

                memcpy(d, initial_d, sizeof(d));
                status = 0x00000080U;
                error = variant == 0 ? rj_arith_v_fmamk_f32_w64_gfx12(flags, exec64, modifiers, &pd,
                                                                      &pa, literal, &pb, &status)
                                     : rj_arith_v_fmamk_f32_w64_gfx10(flags, exec64, modifiers, &pd,
                                                                      &pa, literal, &pb, &status);
                record(error, status, d, 64);

                // Destination aliases source A on the three-source form, which
                // is the case the staged SIMD writeback exists for.
                alignas(64) uint32_t aliased[64];
                memcpy(aliased, a, sizeof(aliased));
                const uint32_t *alias_a = aliased;
                uint32_t *alias_d = aliased;
                status = 0x00000080U;
                error = variant == 0
                            ? rj_arith_v_fma_f32_w32_gfx12(flags, exec, modifiers, &alias_d,
                                                           &alias_a, &pb, &pc, &status)
                            : rj_arith_v_fma_f32_w32_gfx10(flags, exec, modifiers, &alias_d,
                                                           &alias_a, &pb, &pc, &status);
                record(error, status, aliased, 32);
              }
            }
          }
        }
      }
    }
  }

  std::printf("cases=%ld hash=%016llx\n", cases, (unsigned long long)hash_state);
  // Guest input flushing must reach the gfx12 exports: 0x1p-149 * FLT_MAX + 1.0.
  int failed = 0;
  for (uint64_t cpu : levels) {
    for (bool flush : {false, true}) {
      uint32_t a[32] = {0x00000001U}, b[32] = {0x7f7fffffU}, c[32] = {0x3f800000U}, d[32] = {};
      const uint32_t *pa = a, *pb = b, *pc = c;
      uint32_t *pd = d, status = 0;
      const uint64_t flags = RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT | cpu |
                             (flush ? RJ_ARITH_FP_FLUSH_INPUT_DENORMALS : 0);
      const int error = rj_arith_v_fma_f32_w32_gfx12(flags, 1, 0, &pd, &pa, &pb, &pc, &status);
      const uint32_t expected = flush ? 0x3f800000U : 0x3f800004U;
      if (error != RJ_ARITH_SUCCESS || d[0] != expected) {
        std::printf("gfx12 FMA flush=%d cpu=%llx: error %d result %08x, expected %08x\n", flush,
                    (unsigned long long)cpu, error, d[0], expected);
        failed = 1;
      }
    }
  }
  static const char *const sections[] = {"gfx1150",     "mul",   "mul_gfx12",
                                         "mul_gfx1250", "gfx12", "gfx10"};
  for (int section = 0; section < 6; ++section) {
    for (int g = 0; g < kGuests; ++g) {
      std::printf("%-12s guest %d successes=%ld\n", sections[section], g, successes[section][g]);
      failed |= successes[section][g] == 0;
    }
  }
  return failed;
}
