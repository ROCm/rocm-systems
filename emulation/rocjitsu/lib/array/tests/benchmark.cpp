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
            rj_array_copy_u32(cpu, output, source, count, bits);
            return output[0];
          },
          min_ms);
      std::printf("copy-u32,%s,%d,%s/%s,%.1f\n", rj_cpu_name(cpu), count,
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
              rj_array_copy_masked_u32(cpu, output, source, count, masks[m], bits);
              return output[0];
            },
            min_ms);
        std::printf("masked-copy-u32,%s,%d,%s/%s/%s,%.1f\n", rj_cpu_name(cpu), count,
                    offset ? "natural" : "aligned",
                    bits == UINT32_MAX ? "all-bits" : "selected-bits", names[m], masked);
      }
    }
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
  const uint64_t host = rj_cpu_init_flags() & RJ_CPU_LEVEL_MASK;
  std::puts("Operation,CPU,Count,Variant,ns/call");
  for (uint64_t cpu : {RJ_CPU_BASELINE, RJ_CPU_X86_64_V3, RJ_CPU_X86_64_V4, RJ_CPU_X86_64_ZEN4}) {
    if (cpu > host) {
      break;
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
            "stride,%s,%d,%d,%.1f\n", rj_cpu_name(cpu), count, mismatch,
            latency([&] { return rj_array_strided_prefix_u64(cpu, values, count, 4); }, min_ms));
      }
    }
  }
  return 0;
}
