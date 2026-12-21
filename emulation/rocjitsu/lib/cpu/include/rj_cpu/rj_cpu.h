// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Host CPU/OS capabilities shared by runtime-dispatched libraries.
#ifndef RJ_CPU_H_
#define RJ_CPU_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Bits 0..3 select a CPU level: an enumeration, not OR-able feature bits.
// Levels are architecture-specific; other host architectures may reuse the
// numeric values. Prefix their constants with the host architecture name.
// Baseline is always zero and shared by all architectures.
// Callers must select the level returned by rj_internal_cpu_init_flags(nullptr) or a lower
// supported level. Instruction calls do not detect host features; accepting a
// defined level does not establish that the host supports it.
constexpr uint64_t RJ_INTERNAL_CPU_LEVEL_MASK = 0xfULL;
constexpr uint64_t RJ_INTERNAL_CPU_BASELINE = 0ULL;
constexpr uint64_t RJ_INTERNAL_CPU_X86_64_V3 = 1ULL;
constexpr uint64_t RJ_INTERNAL_CPU_X86_64_V4 = 2ULL;
constexpr uint64_t RJ_INTERNAL_CPU_X86_64_ZEN4 = 3ULL;

// Bits 4..15 are reserved for independent CPU features on top of the level.
// This is a bit-field, with architecture-specific feature names and meanings.
// No features are defined yet: callers and detection must leave these bits zero.
constexpr uint64_t RJ_INTERNAL_CPU_FEATURES_MASK = 0xfff0ULL;

// Null detects the levels supported by the CPU and OS. A name selects its level
// without probing the host. The caller guarantees the host supports that level.
// Unknown names return baseline. Cache the result during initialization.
uint64_t rj_internal_cpu_init_flags(const char *cpu_level);

// Return a static CPU-level name, ignoring bits outside RJ_INTERNAL_CPU_LEVEL_MASK.
// Unknown level values produce "unknown".
const char *rj_internal_cpu_name(uint64_t flags);

#ifdef __cplusplus
}
#endif

#endif // RJ_CPU_H_
