// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_ISA_ARCH_AMDGPU_SHARED_ADDR_CALC_LANES_H_
#define ROCJITSU_ISA_ARCH_AMDGPU_SHARED_ADDR_CALC_LANES_H_

/// @file Per-lane address forms of GLOBAL and FLAT accesses via runtime-dispatched rj-array.
///
/// @details Every GLOBAL/FLAT address calculation is this loop:
///
///   for each lane l < wf_size:
///     if l is in EXEC: per_lane_addr[l] = bias + widen(vgpr[l])
///
/// where bias folds the wave-uniform terms (SGPR base, immediate offset) once.
/// Addresses are sums modulo 2^64, so folding them first changes no address.
/// Inactive lanes in @p out are left untouched. @p cpu_flags is the simulation's host
/// dispatch word (ComputeUnitCore::host_cpu_flags()).

#include "rj_array/rj_array.h"

#include <cassert>
#include <cstdint>
#include <span>

namespace rocjitsu {
namespace amdgpu {
namespace addr_calc {

namespace detail {

/// Mask of the lanes below @p wf_size; EXEC may carry bits past the wave.
constexpr uint64_t wave_lanes(uint32_t wf_size) {
  return wf_size >= 64 ? ~uint64_t{0} : (uint64_t{1} << wf_size) - 1;
}

} // namespace detail

/// @brief out[l] = bias + offsets[l] (zero-extended) for lanes in @p exec; inactive lanes kept.
inline void lane_addresses_u32(uint64_t cpu_flags, std::span<const uint32_t> offsets, uint64_t exec,
                               uint32_t wf_size, uint64_t bias, uint64_t *out) {
  assert(offsets.size() >= wf_size);
  assert(wf_size <= 64);
  rj_internal_array_lane_addresses_u32(cpu_flags, out, offsets.data(), static_cast<int>(wf_size),
                                       exec, bias);
}

/// @brief out[l] = bias + int32(offsets[l]) * scale for lanes in @p exec; inactive lanes kept.
/// @details The offset is sign-extended before it is scaled, so the multiply is signed.
inline void lane_addresses_s32(uint64_t cpu_flags, std::span<const uint32_t> offsets, uint64_t exec,
                               uint32_t wf_size, uint64_t bias, uint32_t scale, uint64_t *out) {
  assert(offsets.size() >= wf_size);
  assert(wf_size <= 64);
  assert(scale <= INT32_MAX);
  rj_internal_array_lane_addresses_s32(cpu_flags, out, offsets.data(), static_cast<int>(wf_size),
                                       exec, bias, scale);
}

/// @brief out[l] = bias + (hi[l] << 32 | lo[l]) for lanes in @p exec; inactive lanes kept.
inline void lane_addresses_u64(uint64_t cpu_flags, std::span<const uint32_t> lo,
                               std::span<const uint32_t> hi, uint64_t exec, uint32_t wf_size,
                               uint64_t bias, uint64_t *out) {
  assert(lo.size() >= wf_size && hi.size() >= wf_size);
  assert(wf_size <= 64);
  rj_internal_array_lane_addresses_u64(cpu_flags, out, lo.data(), hi.data(),
                                       static_cast<int>(wf_size), exec, bias);
}

/// @brief Lanes of @p lanes whose (address & keep) - base, modulo 2^64, is below 2^32.
/// @details With keep = ~0 and base = hi << 32 these are exactly the lanes whose upper
/// address word is hi, the private-aperture test. Callers translate the lanes it
/// returns exactly, so a window that over-approximates their test is still exact.
inline uint64_t lanes_in_window(uint64_t cpu_flags, const uint64_t *addresses, uint64_t lanes,
                                uint32_t wf_size, uint64_t keep, uint64_t base) {
  assert(wf_size <= 64);
  return rj_internal_array_lanes_in_window_u64(cpu_flags, addresses, static_cast<int>(wf_size),
                                               lanes, keep, base);
}

} // namespace addr_calc
} // namespace amdgpu
} // namespace rocjitsu

#endif // ROCJITSU_ISA_ARCH_AMDGPU_SHARED_ADDR_CALC_LANES_H_
