// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>

namespace rocjitsu {

/// @brief Why patch() declines a code object it cannot keep correct.
enum class PatchRefusalCode : uint8_t {
  /// A getpc's value is neither code nor a data address whose literals patch() rewrites, and
  /// growing .text moves the storage after it.
  UnsupportedPcRelativeAddress,
  /// A replacement removes a literal that a rebased PC-relative data reference needs.
  ReplacedPcRelativeLiteral,
};

/// @brief An input form patch() does not support, as opposed to a failed request.
///
/// @details Callers can leave such a code object uninstrumented rather than report an error.
struct PatchRefusal {
  PatchRefusalCode code = PatchRefusalCode::UnsupportedPcRelativeAddress;
  uint64_t offset = 0; ///< .text offset of the instruction the refusal names.
  std::string message;
};

} // namespace rocjitsu
