// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Cost of FP exception status on the default emulator path.
//
// This is a measurement-only target. It adds no production code and changes no
// kernel; it only calls public rj_arith entry points and times them. It exists
// because the shipping rj_arith_benchmark registers exactly three semantics
// modes (loose, bit_exact_strict, bit_exact_strict_with_fp_status), always a
// dense EXEC of all ones, and only "finite" / "one NaN lane" operands. The three
// axes that decide status cost -- Compatibility reporting, sparse EXEC, and
// operand population -- are not expressible there.
//
// Rows are emitted in the same CSV shape as rj_arith_benchmark so the existing
// reader works, with the fields reused as:
//   Semantics          -> arm (loose / values / status / ...)
//   Non-finite inputs  -> operand population
//   Variant            -> EXEC shape
//
// Why Compatibility matters: under decision Q4 of the line contract, mode 7
// resolves to mode 3 per family as each family is qualified, so status cost
// lands on the DEFAULT emulator path, not on an opt-in one.

#include "benchmark/csv.h"
#include "benchmark/fp_status_populations.h"
#include "benchmark/sampling.h"
#include "common/cpu.h"

#include "rj_arith/detail/rj_arith_common.h"
#include "rj_arith/detail/rj_arith_compare.h"
#include "rj_arith/detail/rj_arith_fp.h"
#include "rj_cpu/rj_cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace rocjitsu::arith::test;

// ---------------------------------------------------------------------------
// Operand storage
// ---------------------------------------------------------------------------

// One population's operands in both the FP32 and FP64 VGPR layouts. FP64 lane
// values occupy two 32-bit VGPRs, low word first, matching the public contract.
struct Wave {
  uint32_t f32[3][32] = {};
  uint32_t f64[3][2][32] = {};
  uint32_t d32[32] = {};
  uint32_t d64[2][32] = {};
  uint32_t predicate = 0;
  uint32_t status = 0;

  const uint32_t *a32 = f32[0];
  const uint32_t *b32 = f32[1];
  const uint32_t *c32 = f32[2];
  uint32_t *dst32 = d32;

  const uint32_t *a64[2], *b64[2], *c64[2];
  uint32_t *dst64[2];

  explicit Wave(Population population) {
    fill_f32(population, f32[0], f32[1], f32[2]);
    uint64_t a[32], b[32], c[32];
    fill_f64(population, a, b, c);
    for (int lane = 0; lane < 32; ++lane) {
      f64[0][0][lane] = uint32_t(a[lane]);
      f64[0][1][lane] = uint32_t(a[lane] >> 32);
      f64[1][0][lane] = uint32_t(b[lane]);
      f64[1][1][lane] = uint32_t(b[lane] >> 32);
      f64[2][0][lane] = uint32_t(c[lane]);
      f64[2][1][lane] = uint32_t(c[lane] >> 32);
    }
    for (int word = 0; word < 2; ++word) {
      a64[word] = f64[0][word];
      b64[word] = f64[1][word];
      c64[word] = f64[2][word];
      dst64[word] = d64[word];
    }
  }

  void reset() {
    status = 0;
    predicate = 0;
  }
};

// ---------------------------------------------------------------------------
// Arms
// ---------------------------------------------------------------------------

// An arm is a semantics selection plus whatever extra guest controls that
// selection needs. Compatibility reporting on the gfx1150 FP32 exports is
// gated on DX10_CLAMP_OFF (fp/gfx1150_fp32.cpp:65 reporting()), so the only way
// to time the real in-tree status path is to set that bit.
struct Arm {
  const char *name;
  uint64_t flags;
};

const Arm kArms[] = {
    {"loose", RJ_ARITH_SEMANTICS_LOOSE},
    {"values_mode2", RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT},
    {"mode3", RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS},
    {"compat", RJ_ARITH_SEMANTICS_COMPATIBILITY},
    {"compat_reporting", RJ_ARITH_SEMANTICS_COMPATIBILITY | RJ_ARITH_FP_DX10_CLAMP_OFF},
    {"values_mode2_round_up", RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT | RJ_ARITH_FP_ROUND_UP},
};

struct ExecShape {
  const char *name;
  uint32_t mask;
};

// Dense is the shape the SIMD kernels are written for; one lane is the shape
// that decides whether a vector classifier is affordable at all.
const ExecShape kExecShapes[] = {
    {"exec dense", 0xffffffffU},
    {"exec 1 lane", 0x1U},
    {"exec half", 0x0000ffffU},
};

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

template <typename Call>
util::FailureOr<double> measure(Call call, Wave &wave, uint64_t flags, uint32_t exec_mask,
                                double min_ms, uint64_t &iterations) {
  const bool calibrate = iterations == 0;
  if (calibrate) {
    iterations = 256;
  }
  for (;;) {
    int status = RJ_ARITH_SUCCESS;
    wave.reset();
    auto start = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < iterations; ++i) {
      // The emulator starts each instruction with no causes. A carried INEXACT would let the
      // status kernels skip their residual and widened-product checks.
      wave.status = 0;
      status |= call(wave, flags, exec_mask);
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    auto elapsed = std::chrono::steady_clock::now() - start;
    if (status != RJ_ARITH_SUCCESS) {
      return util::Result::failure();
    }
    double ms = std::chrono::duration<double, std::milli>(elapsed).count();
    if (!calibrate || (ms >= min_ms && ms > 0)) {
      return (ms / double(iterations)) * 1e6;
    }
    if (iterations > std::numeric_limits<uint64_t>::max() / 2) {
      return util::Result::failure();
    }
    iterations *= 2;
  }
}

// Register one entry point across every arm, CPU level, EXEC shape and
// population. Rows whose API rejects the combination are recorded with their
// error and omitted from the CSV, which is itself the "mode 3 is refused here"
// evidence.
template <typename Call>
void add_rows(std::vector<Benchmark> &cases, const char *instruction, Call call,
              std::vector<std::pair<std::string, int>> &refusals) {
  for (Population population :
       {Population::DenseNormals, Population::Cancellation, Population::BoundarySubnormal,
        Population::Nonfinite, Population::Mixed}) {
    auto wave = std::make_shared<Wave>(population);
    for (const Arm &arm : kArms) {
      for (const ExecShape &shape : kExecShapes) {
        for (uint64_t cpu : supported_cpu_levels()) {
          Benchmark row;
          row.category = "fp";
          row.instruction = instruction;
          row.wave = 32;
          row.semantics = arm.name;
          row.cpu = rj_cpu_name(cpu);
          row.non_finite_inputs = population_name(population);
          row.variants.push_back(shape.name);
          const uint64_t flags = arm.flags | cpu;
          wave->reset();
          const int status = call(*wave, flags, shape.mask);
          if (status == RJ_ARITH_SUCCESS) {
            row.api_status = RJ_ARITH_SUCCESS;
            row.sample = [wave, flags, call, mask = shape.mask,
                          iterations = uint64_t(0)](double min_ms) mutable {
              return measure(call, *wave, flags, mask, min_ms, iterations);
            };
          } else {
            // The shared runner treats INVALID_FLAGS as a harness bug and aborts.
            // Here it only means the arm's guest controls do not apply to this
            // entry point (for example a rounding mode on a compare), so record
            // the real code for the report and present a benign one to the runner.
            row.api_status = RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS;
            if (shape.mask == 0xffffffffU && population == Population::DenseNormals &&
                cpu == supported_cpu_levels().back()) {
              refusals.emplace_back(std::string(instruction) + " / " + arm.name, status);
            }
          }
          cases.push_back(std::move(row));
        }
      }
    }
  }
}

const char *error_name(int status) {
  switch (status) {
  case RJ_ARITH_ERROR_UNSUPPORTED_SEMANTICS:
    return "UNSUPPORTED_SEMANTICS";
  case RJ_ARITH_ERROR_INVALID_FLAGS:
    return "INVALID_FLAGS";
  case RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS:
    return "UNSUPPORTED_FP_STATUS";
  default:
    return "?";
  }
}

} // namespace

int main(int argc, char **argv) {
  Options options;
  options.min_ms = 2;
  options.repetitions = 9;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--min-ms") && i + 1 < argc) {
      options.min_ms = std::atof(argv[++i]);
    } else if (!std::strcmp(argv[i], "--repetitions") && i + 1 < argc) {
      options.repetitions = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "usage: %s [--min-ms N] [--repetitions N]\n", argv[0]);
      return 2;
    }
  }
  if (!(options.min_ms >= 0) || options.repetitions <= 0) {
    std::fprintf(stderr, "Expected nonnegative --min-ms and positive --repetitions\n");
    return 2;
  }

  std::vector<Benchmark> cases;
  std::vector<std::pair<std::string, int>> refusals;

  // FP32 arithmetic: the gfx11/gfx12 exports (which refuse mode 3 today) and
  // the gfx1150 exports (which do report status under Compatibility).
  add_rows(
      cases, "v_add_f32_w32",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_add_f32_w32(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_mul_f32_w32",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_mul_f32_w32(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_fma_f32_w32",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_fma_f32_w32(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.c32, &w.status);
      },
      refusals);

  // The gfx12 (RDNA4) and gfx10 (pre-GFX12) ordinary exports. These are the
  // Wave 3 reporting routes, and the only ones that reach the FP32 binary and
  // FMA status kernels: the rows above are the RDNA3 exports, which take the
  // Compatibility classifier instead. Without these rows the benchmark prices
  // nothing that Wave 3 changed.
  add_rows(
      cases, "v_add_f32_w32_gfx12",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_add_f32_w32_gfx12(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_mul_f32_w32_gfx12",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_mul_f32_w32_gfx12(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_fma_f32_w32_gfx12",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_fma_f32_w32_gfx12(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.c32, &w.status);
      },
      refusals);

  add_rows(
      cases, "v_add_f32_w32_gfx10",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_add_f32_w32_gfx10(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_mul_f32_w32_gfx10",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_mul_f32_w32_gfx10(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_fma_f32_w32_gfx10",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_fma_f32_w32_gfx10(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.c32, &w.status);
      },
      refusals);

  add_rows(
      cases, "v_add_f32_w32_gfx1150",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_add_f32_w32_gfx1150(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_mul_f32_w32_gfx1150",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_mul_f32_w32_gfx1150(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_fma_f32_w32_gfx1150",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_fma_f32_w32_gfx1150(f, e, 0, &w.dst32, &w.a32, &w.b32, &w.c32, &w.status);
      },
      refusals);

  // FP64 arithmetic: no reporting export exists at any architecture, so every
  // status arm here is expected to refuse. The values rows price the floor.
  add_rows(
      cases, "v_add_f64_w32",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_add_f64_w32(f, e, 0, w.dst64, w.a64, w.b64, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_mul_f64_w32",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_mul_f64_w32(f, e, 0, w.dst64, w.a64, w.b64, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_fma_f64_w32",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_fma_f64_w32(f, e, 0, w.dst64, w.a64, w.b64, w.c64, &w.status);
      },
      refusals);

  // Compare: float_compare.cpp:113 disables both vector backends when report is
  // set, so the status arms here measure the unvectorized fallback directly.
  add_rows(
      cases, "v_cmp_lt_f32_w32",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_cmp_lt_f32_w32(f, e, 0, &w.predicate, &w.a32, &w.b32, &w.status);
      },
      refusals);
  add_rows(
      cases, "v_cmp_lt_f32_w32_gfx12",
      [](Wave &w, uint64_t f, uint32_t e) {
        return rj_arith_v_cmp_lt_f32_w32_gfx12(f, e, 0, &w.predicate, &w.a32, &w.b32, &w.status);
      },
      refusals);

  if (run(cases, options, stderr).failed()) {
    return 1;
  }
  print_csv(stdout, cases);

  std::fprintf(stderr, "\nRefused combinations (dense EXEC, dense normals, highest CPU level):\n");
  std::sort(refusals.begin(), refusals.end());
  refusals.erase(std::unique(refusals.begin(), refusals.end()), refusals.end());
  for (const auto &refusal : refusals) {
    std::fprintf(stderr, "  %-44s %s\n", refusal.first.c_str(), error_name(refusal.second));
  }
  if (std::fflush(stdout) != 0 || std::ferror(stdout)) {
    return 1;
  }
  return 0;
}
