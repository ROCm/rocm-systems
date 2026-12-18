// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file aql/aql_packet_types.h
/// @brief Protocol-level constants and normalized fields shared by AQL processing and CP state.

#pragma once

#include <cstddef>
#include <cstdint>

namespace rocjitsu::amdgpu {

inline constexpr std::size_t kAqlPacketBytes = 64;

/// @brief ROCr queue exception status for an aborted wave.
/// @details Matches KFD_EC_MASK(EC_QUEUE_WAVE_ABORT).
inline constexpr uint64_t kAqlQueueWaveAbort = uint64_t{1};

/// @brief ROCr queue exception status for a wave memory violation.
/// @details Matches KFD_EC_MASK(EC_QUEUE_WAVE_MEMORY_VIOLATION).
inline constexpr uint64_t kAqlQueueMemoryViolation = uint64_t{1} << 4;

/// @brief ROCr queue exception matching KFD_EC_MASK(EC_QUEUE_WAVE_APERTURE_VIOLATION).
inline constexpr uint64_t kAqlQueueApertureViolation = uint64_t{1} << 5;

/// @brief ROCr queue exception matching KFD_EC_MASK(EC_QUEUE_PACKET_DISPATCH_REGISTER_INVALID).
inline constexpr uint64_t kAqlQueueDispatchRegisterInvalid = uint64_t{1} << 21;

/// @brief Normalized cluster dimensions decoded from an extended AQL dispatch packet.
struct ClusterDispatchShape {
  uint32_t count_x = 0;
  uint32_t count_y = 0;
  uint32_t count_z = 0;
  uint32_t size_x = 1;
  uint32_t size_y = 1;
  uint32_t size_z = 1;
};

} // namespace rocjitsu::amdgpu
