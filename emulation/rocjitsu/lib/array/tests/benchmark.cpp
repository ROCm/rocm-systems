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
double latency(uint64_t cpu, const uint64_t *values, int count, double min_ms) {
  auto run = [&](int iterations) {
    uint64_t sum = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
      sum += rj_array_strided_prefix_u64(cpu, values, count, 4);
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
  std::puts("Operation,CPU,Count,Mismatch,ns/call");
  for (uint64_t cpu : {RJ_CPU_BASELINE, RJ_CPU_X86_64_V3, RJ_CPU_X86_64_V4, RJ_CPU_X86_64_ZEN4}) {
    if (cpu > host) {
      break;
    }
    for (int count : {4, 8, 16, 32, 63, 64}) {
      for (int mismatch : {-1, 0, count / 2, count - 1}) {
        uint64_t values[65];
        for (int i = 0; i < 65; ++i) {
          values[i] = 0x12340000ULL + i * 4;
        }
        if (mismatch >= 0) {
          ++values[mismatch];
        }
        std::printf("stride,%s,%d,%d,%.1f\n", rj_cpu_name(cpu), count, mismatch,
                    latency(cpu, values, count, min_ms));
      }
    }
  }
  return 0;
}
