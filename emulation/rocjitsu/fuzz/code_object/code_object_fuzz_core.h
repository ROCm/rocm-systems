// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "util/diagnostic.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rocjitsu::amdhsa {
struct kernel_descriptor_t;
}

namespace rocjitsu::code_object_fuzz {

/// @brief Maximum byte length accepted by the loader fuzz entry point.
inline constexpr std::size_t kMaxInputSize = 1u << 20;

/// @brief Observable parsing stages reached while processing fuzz inputs.
/// @details A standalone device ELF is inspected both directly and through
/// Executable, so counters describe exercised loader paths rather than unique
/// objects in the input.
struct RunStats {
  uint64_t inputs = 0;
  uint64_t code_objects_valid = 0;
  uint64_t executables_valid = 0;
  uint64_t bundled_code_objects = 0;
  uint64_t sections = 0;
  uint64_t text_sections = 0;
  uint64_t descriptors = 0;
  uint64_t load_segments = 0;
};

/// @brief Accumulate per-stage counters into a campaign total.
RunStats &operator+=(RunStats &left, const RunStats &right);

/// @brief Whether a reported load segment lies entirely within @p image.
[[nodiscard]] bool load_segment_in_bounds(std::span<const uint8_t> image,
                                          std::uintptr_t data_address, std::size_t size);

/// @brief Exercise code-object and executable loading for one byte sequence.
/// @details Oversized inputs fail and emit a diagnostic. Loader invariant
/// violations terminate the process, including in builds with NDEBUG.
util::FailureOr<RunStats> run_input(std::span<const uint8_t> bytes,
                                    util::DiagnosticEmitter diagnostic = {});
/// @brief Wrap a short program in a device ELF with an entry at the start of .text.
/// A null descriptor selects the original loader seed layout.
[[nodiscard]] std::vector<uint8_t> make_device_elf(uint32_t machine_flag,
                                                   std::span<const uint8_t> text,
                                                   const amdhsa::kernel_descriptor_t *kernel);
/// @brief Return the deterministic structured corpus used by the generator.
[[nodiscard]] std::vector<std::vector<uint8_t>> seed_corpus();
/// @brief Generate one bounded input deterministically from @p seed.
[[nodiscard]] std::vector<uint8_t> generate_input(uint64_t seed);

} // namespace rocjitsu::code_object_fuzz
