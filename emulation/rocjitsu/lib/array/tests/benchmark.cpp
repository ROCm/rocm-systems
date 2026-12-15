// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Small CSV benchmark of complete public calls; backend selection stays in the measured path.
#include "rj_array/rj_array.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
volatile uint64_t checksum;

// Calibrate once, then retain the median of five equally sized measurements.
template <typename Function> double latency(Function function, double min_ms) {
  auto run = [&](int iterations) {
    uint64_t sum = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
      sum += function();
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    checksum = sum;
    return std::chrono::duration<double, std::milli>(elapsed).count();
  };
  int iterations = 1;
  while (iterations < (1 << 28) && run(iterations) < min_ms) {
    iterations *= 2;
  }
  double samples[5];
  for (double &sample : samples) {
    sample = run(iterations) * 1e6 / iterations;
  }
  std::sort(samples, samples + 5);
  return samples[2];
}
// Include dispatch and argument setup in timings of whole-array transport.
void transport(uint64_t cpu, int count, double min_ms) {
  alignas(64) uint32_t source_storage[66]{}, output_storage[66]{};
  for (int i = 0; i < 66; ++i) {
    source_storage[i] = i * 0x1020305U;
  }
  for (int offset : {0, 1}) {
    auto *source = source_storage + offset;
    auto *output = output_storage + offset;
    for (uint32_t bits : {UINT32_MAX, 0x00ff00ffU}) {
      const double copy = latency(
          [&] {
            rj_internal_array_copy_u32(cpu, output, source, count, bits);
            return output[0];
          },
          min_ms);
      std::printf("copy-u32,%s,%d,%s/%s,%.1f\n", rj_internal_cpu_name(cpu), count,
                  offset ? "natural" : "aligned", bits == UINT32_MAX ? "all-bits" : "selected-bits",
                  copy);
      if (count > 64) {
        continue;
      }
      const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
      const uint64_t masks[]{full, full & 0x5555555555555555ULL, uint64_t{1} << (count - 1), 0};
      const char *names[]{"full", "alternating", "last", "none"};
      for (int m = 0; m < 4; ++m) {
        const double masked = latency(
            [&] {
              rj_internal_array_copy_masked_u32(cpu, output, source, count, masks[m], bits);
              return output[0];
            },
            min_ms);
        std::printf("masked-copy-u32,%s,%d,%s/%s/%s,%.1f\n", rj_internal_cpu_name(cpu), count,
                    offset ? "natural" : "aligned",
                    bits == UINT32_MAX ? "all-bits" : "selected-bits", names[m], masked);
      }
    }
  }
}
// Measure population count including runtime selection and a non-vector-aligned tail.
void count_bits(uint64_t cpu, int count, double min_ms) {
  uint64_t words[129];
  for (auto &word : words) {
    word = 0xf0f00f0f5555aaaaULL;
  }
  std::printf(
      "count,%s,%d,,%.1f\n", rj_internal_cpu_name(cpu), count,
      latency([&] { return rj_internal_array_count_bits_u64(cpu, words + 1, count); }, min_ms));
}
// Include dispatch, unions, comparisons and conditional publication in one call.
void liveness(uint64_t cpu, int source_count, bool changing, double min_ms) {
  alignas(32) uint64_t in[35]{}, out[35]{}, kill[35]{}, gen[2][35]{}, source[35]{};
  int phase = 0;
  for (int i = 0; i < 35; ++i) {
    source[i] = 1ULL << (i % 64);
    kill[i] = 1ULL << ((i + 1) % 64);
    gen[0][i] = gen[1][i] = 1ULL << ((i + 2) % 64);
  }
  gen[1][0] ^= 2; // Bit 1 is killed, so changing GEN changes live-in even with successors.
  const uint64_t *sources[4] = {source, source, source, source};
  std::printf("liveness,%s,35,%s-%d-successors,%.1f\n", rj_internal_cpu_name(cpu),
              changing ? "changing" : "steady", source_count,
              latency(
                  [&] {
                    if (changing) {
                      phase ^= 1;
                    }
                    return rj_internal_array_update_liveness_u64(cpu, in, out, kill, gen[phase],
                                                                 sources, source_count, 35);
                  },
                  min_ms));
}
// Exercise fused scans and pressured searches, including dispatch.
void bitsets(uint64_t cpu, double min_ms) {
  uint64_t a[35]{}, b[35]{}, excluded[35]{};
  for (int hit : {-1, 0, 2175}) {
    std::fill_n(a, 35, 0);
    std::fill_n(b, 35, 0);
    if (hit >= 0) {
      a[hit / 64] = b[hit / 64] = 1ULL << (hit % 64);
    }
    std::printf("first-intersection,%s,35,%d,%.1f\n", rj_internal_cpu_name(cpu), hit,
                latency(
                    [&] {
                      return uint64_t(
                          rj_internal_array_first_intersection_u64(cpu, a, b, excluded, 35));
                    },
                    min_ms));
    std::printf(
        "first-difference,%s,35,%d,%.1f\n", rj_internal_cpu_name(cpu), hit,
        latency(
            [&] { return uint64_t(rj_internal_array_first_difference_u64(cpu, a, excluded, 35)); },
            min_ms));
  }
  for (int busy_words : {0, 8, 16}) {
    std::fill_n(a, 16, 0);
    std::fill_n(a, busy_words, UINT64_MAX);
    std::printf(
        "free-run,%s,1024,%d-busy-words,%.1f\n", rj_internal_cpu_name(cpu), busy_words,
        latency(
            [&] { return uint64_t(rj_internal_array_find_zero_run_u64(cpu, a, 1024, 0, 2, 2)); },
            min_ms));
  }
}

// Measure representative lane-major writeback formats across full and partial masks.
void writeback(uint64_t cpu, int count, double min_ms) {
  alignas(64) uint8_t source[64 * 16];
  for (size_t i = 0; i < sizeof(source); ++i) {
    source[i] = static_cast<uint8_t>(i * 37 + 13);
  }
  alignas(64) uint32_t r0[64]{}, r1[64]{}, r2[64]{}, r3[64]{};
  uint32_t *dst[4] = {r0, r1, r2, r3};
  const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
  const uint64_t masks[]{full, full & 0x5555555555555555ULL,
                         (count == 64 ? 0x0000FFFFFFFFFFFFULL : 0x00FFFFFFULL),
                         uint64_t{1} | (uint64_t{1} << (count - 1))};
  const char *mask_names[]{"full", "alternating", "prefix75", "sparse2"};
  struct Case {
    uint32_t format;
    uint32_t flags;
    const char *name;
  };
  const Case cases[] = {
      {RJ_INTERNAL_ARRAY_WB_B32, RJ_INTERNAL_ARRAY_WB_FLAG_NONE, "b32"},
      {RJ_INTERNAL_ARRAY_WB_B64, RJ_INTERNAL_ARRAY_WB_FLAG_NONE, "b64"},
      {RJ_INTERNAL_ARRAY_WB_B96, RJ_INTERNAL_ARRAY_WB_FLAG_NONE, "b96"},
      {RJ_INTERNAL_ARRAY_WB_B128, RJ_INTERNAL_ARRAY_WB_FLAG_NONE, "b128"},
      {RJ_INTERNAL_ARRAY_WB_U8, RJ_INTERNAL_ARRAY_WB_FLAG_NONE, "u8"},
      {RJ_INTERNAL_ARRAY_WB_D16_LO_B16, RJ_INTERNAL_ARRAY_WB_FLAG_NONE, "d16-u16"},
      {RJ_INTERNAL_ARRAY_WB_D16_HI_B16, RJ_INTERNAL_ARRAY_WB_FLAG_ZERO_OTHER_HALF,
       "d16-hi-u16-ecc"},
  };
  for (const auto &c : cases) {
    for (int m = 0; m < 4; ++m) {
      const double ns = latency(
          [&] {
            rj_internal_array_writeback_lanes(cpu, c.format, dst, source, count, masks[m], c.flags);
            return r0[0];
          },
          min_ms);
      std::printf("writeback,%s,%d,%s/%s,%.1f\n", rj_internal_cpu_name(cpu), count, c.name,
                  mask_names[m], ns);
    }
  }
}

// Measure per-lane address generation and aperture window filtering across wave shapes.
void lane_addresses(uint64_t cpu, int count, double min_ms) {
  alignas(64) uint32_t lo[64]{}, hi[64]{};
  alignas(64) uint64_t out[64]{};
  for (int i = 0; i < 64; ++i) {
    lo[i] = static_cast<uint32_t>(i * 16 - 128);
    hi[i] = 0x1000U + static_cast<uint32_t>(i & 1);
    out[i] = (uint64_t{hi[i]} << 32) | lo[i];
  }
  const uint64_t full = count == 64 ? UINT64_MAX : (uint64_t{1} << count) - 1;
  const uint64_t masks[]{full, full & 0x5555555555555555ULL, uint64_t{1} << (count - 1)};
  const char *names[]{"full", "alternating", "last"};
  const uint64_t bias = 0x7FFF00001000ULL;
  for (int m = 0; m < 3; ++m) {
    std::printf("lane-addresses-u32,%s,%d,%s,%.1f\n", rj_internal_cpu_name(cpu), count, names[m],
                latency(
                    [&] {
                      rj_internal_array_lane_addresses_u32(cpu, out, lo, count, masks[m], bias);
                      return out[0];
                    },
                    min_ms));
    std::printf("lane-addresses-s32,%s,%d,%s/scale4,%.1f\n", rj_internal_cpu_name(cpu), count,
                names[m],
                latency(
                    [&] {
                      rj_internal_array_lane_addresses_s32(cpu, out, lo, count, masks[m], bias, 4);
                      return out[0];
                    },
                    min_ms));
    std::printf("lane-addresses-u64,%s,%d,%s,%.1f\n", rj_internal_cpu_name(cpu), count, names[m],
                latency(
                    [&] {
                      rj_internal_array_lane_addresses_u64(cpu, out, lo, hi, count, masks[m], bias);
                      return out[0];
                    },
                    min_ms));
    std::printf("lanes-in-window-u64,%s,%d,%s,%.1f\n", rj_internal_cpu_name(cpu), count, names[m],
                latency(
                    [&] {
                      return rj_internal_array_lanes_in_window_u64(cpu, out, count, masks[m],
                                                                   UINT64_MAX, 0x100000000000ULL);
                    },
                    min_ms));
  }
}

} // namespace

// Benchmark every supported request level, keeping stdout machine-readable.
int main(int argc, char **argv) {
  double min_ms = 1;
  if (argc != 1) {
    if (argc != 3 || std::strcmp(argv[1], "--min-ms") != 0) {
      std::fprintf(stderr, "usage: rj_array_benchmark [--min-ms N]\n");
      return 1;
    }
    char *end = nullptr;
    min_ms = std::strtod(argv[2], &end);
    if (end == argv[2] || *end != '\0' || !(min_ms >= 0 && min_ms <= 60000)) {
      return 1;
    }
  }
  const uint64_t host = rj_internal_cpu_init_flags(nullptr) & RJ_INTERNAL_CPU_LEVEL_MASK;
  std::puts("Operation,CPU,Count,Variant,ns/call");
  for (uint64_t cpu : {RJ_INTERNAL_CPU_BASELINE, RJ_INTERNAL_CPU_X86_64_V3,
                       RJ_INTERNAL_CPU_X86_64_V4, RJ_INTERNAL_CPU_X86_64_ZEN4}) {
    if (cpu > host) {
      break;
    }
    bitsets(cpu, min_ms);
    for (int sources : {0, 1, 2, 4}) {
      for (bool changing : {false, true}) {
        liveness(cpu, sources, changing, min_ms);
      }
    }
    for (int count : {2, 16, 32, 34, 35, 64, 127}) {
      count_bits(cpu, count, min_ms);
    }
    for (int count : {32, 64}) {
      writeback(cpu, count, min_ms);
      lane_addresses(cpu, count, min_ms);
    }
    for (int count : {4, 8, 16, 32, 63, 64}) {
      transport(cpu, count, min_ms);
      for (int mismatch : {-1, 0, count / 2, count - 1}) {
        uint64_t values[65];
        for (int i = 0; i < 65; ++i) {
          values[i] = 0x12340000ULL + i * 4;
        }
        if (mismatch >= 0) {
          ++values[mismatch];
        }
        std::printf(
            "stride,%s,%d,%d,%.1f\n", rj_internal_cpu_name(cpu), count, mismatch,
            latency([&] { return rj_internal_array_strided_prefix_u64(cpu, values, count, 4); },
                    min_ms));
      }
    }
  }
  return 0;
}
