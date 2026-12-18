// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Host CPU/OS feature detection and public CPU-level names.

#include "cpu_decode.h"
#include "rj_cpu/rj_cpu.h"

#include <cstring>
#include <stdint.h>

// Fail closed if global ISA options bypass the baseline selected by this target.
#if defined(RJ_CPU_X86_64_QUERY) &&                                                                \
    (defined(__AVX__) || defined(__BMI__) || defined(__BMI2__) || defined(__POPCNT__) ||           \
     defined(__LZCNT__) || defined(__SSE3__))
#error "CPU detection must be compiled for baseline x86-64; do not inject global ISA options"
#endif

#if defined(RJ_CPU_X86_64_QUERY)
#include <cpuid.h>
#include <immintrin.h>
#endif

#if defined(RJ_CPU_X86_64_QUERY)
namespace {

// Returns XCR0. Requires CPUID to report both XSAVE and OSXSAVE support.
[[gnu::target("xsave")]] uint64_t read_xcr0_xsave(void) { return _xgetbv(0); }

} // namespace
#endif

// Query host CPU and OS vector-state support and return usable CPU flags.
static uint64_t detect_cpu_flags() {
#if defined(RJ_CPU_X86_64_QUERY)
  rocjitsu::cpu::CpuState s;
  uint32_t a, b, c, d;
  const uint32_t max_leaf = __get_cpuid_max(0, nullptr);
  if (max_leaf >= 1) {
    __cpuid_count(1, 0, a, b, c, d);
    s.leaf1_ecx = c;
  }

  if (max_leaf >= 7) {
    __cpuid_count(7, 0, a, b, c, d);
    s.leaf7_ebx = b;
    s.leaf7_ecx = c;
    if (a >= 1) {
      __cpuid_count(7, 1, a, b, c, d);
      s.leaf71_eax = a;
    }
  }

  if (__get_cpuid_max(0x80000000u, nullptr) >= 0x80000001u) {
    __cpuid_count(0x80000001u, 0, a, b, c, d);
    s.ext1_ecx = c;
  }

  // CPUID(1, 0).ECX: XSAVE (26) and OSXSAVE (27) make XGETBV available.
  constexpr uint32_t xgetbv_leaf1_ecx = 0x0c000000;
  if ((s.leaf1_ecx & xgetbv_leaf1_ecx) == xgetbv_leaf1_ecx) {
    s.xcr0 = read_xcr0_xsave();
  }

  return rocjitsu::cpu::decode_cpu(s);
#else
  return RJ_INTERNAL_CPU_BASELINE;
#endif
}

namespace {
constexpr struct {
  uint64_t level;
  const char *name;
} cpu_levels[] = {{RJ_INTERNAL_CPU_BASELINE, "scalar"},
                  {RJ_INTERNAL_CPU_X86_64_V3, "x86-64-v3"},
                  {RJ_INTERNAL_CPU_X86_64_V4, "x86-64-v4"},
                  {RJ_INTERNAL_CPU_X86_64_ZEN4, "x86-64-zen4"}};
} // namespace

uint64_t rj_internal_cpu_init_flags(const char *cpu_level) {
  if (!cpu_level) {
    return detect_cpu_flags();
  }
  for (const auto &entry : cpu_levels) {
    if (std::strcmp(cpu_level, entry.name) == 0) {
      return entry.level;
    }
  }
  return RJ_INTERNAL_CPU_BASELINE;
}

const char *rj_internal_cpu_name(uint64_t flags) {
  for (const auto &entry : cpu_levels) {
    if ((flags & RJ_INTERNAL_CPU_LEVEL_MASK) == entry.level) {
      return entry.name;
    }
  }
  return "unknown";
}
