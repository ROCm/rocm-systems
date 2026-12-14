// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <thread>

namespace util {

/// Choose a stable shard for the calling thread, including across shared
/// libraries. Callers must still support multiple readers per shard.
template <std::size_t Count> [[nodiscard]] inline std::size_t reader_shard() {
  static_assert(std::has_single_bit(Count) && Count > 1);
#if defined(__linux__) && defined(__x86_64__)
  // The native thread pointer survives migration and is cheap to read.
  // Fibonacci hashing spreads regularly spaced, aligned thread addresses
  // across the high bits without a TLS cache or a registration counter.
  const auto id = reinterpret_cast<std::uintptr_t>(__builtin_thread_pointer());
  constexpr std::uint64_t multiplier = 0x9e3779b97f4a7c15ULL;
  return (id * multiplier) >> (64 - std::countr_zero(Count));
#else
  static thread_local const std::size_t shard =
      std::hash<std::thread::id>{}(std::this_thread::get_id()) % Count;
  return shard;
#endif
}

} // namespace util
