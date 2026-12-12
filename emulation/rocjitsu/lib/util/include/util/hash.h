// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <functional>
#include <utility>

namespace util {

/// @brief Combine the component hashes of an ordered pair for an unordered container.
class PairHash {
public:
  template <typename First, typename Second>
  std::size_t operator()(const std::pair<First, Second> &key) const noexcept {
    const auto first = std::hash<First>{}(key.first);
    const auto second = std::hash<Second>{}(key.second);
    return first ^
           (second + static_cast<std::size_t>(0x9e3779b97f4a7c15ULL) + (first << 6) + (first >> 2));
  }
};

} // namespace util
