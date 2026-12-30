// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/generated/shared/operations.h"

#include <array>
#include <cstdint>

namespace rocjitsu::amdgpu {

/// A full-dword LDS load from the first source VGPR into consecutive
/// words of the first destination. Offsets are bytes before relocation.
struct LdsLoad {
  uint8_t words; ///< Number of dwords per address.
  uint8_t parts; ///< Number of addresses. Zero if the instruction has no such load.
  std::array<uint32_t, 2> offsets;
};

constexpr uint32_t ds_byte_offset(uint32_t lo, uint32_t hi) { return lo | (hi << 8); }

/// @brief Decoded addressing family, independent of issue and completion policy.
/// @details FLAT instructions retain Flat until addresses are resolved at issue.
/// The encoded segment selects Global or Scratch when it fixes the address space.
/// LDS transfers keep their source addressing family; their decoded destination
/// and memory issue metadata describe the separate LDS effect.
enum class MemoryAddressing : uint8_t {
  None,
  Scalar,
  Flat,
  Global,
  Scratch,
  Buffer,
  TypedBuffer,
  Image,
  Lds,
  Gds,
  DirectLds,
  Tensor,
  Cluster,
};

/// @brief Architectural memory operation, independent of implemented pipelines.
/// @details Atomic denotes a read-modify-write operation whether or not it returns
/// data to a register. Decoded destination operands describe any returned value.
/// These categories do not imply execution support or a particular wait counter.
enum class MemoryKind : uint8_t {
  None,
  Load,
  Store,
  Atomic,
  Sample,
  Bvh,
  Cache,
  Prefetch,
  Probe,
  Other,
};

} // namespace rocjitsu::amdgpu
