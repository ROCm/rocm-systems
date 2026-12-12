// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "execution_fuzz_core.h"
#include "multiplexer_fuzz_core.h"
#include "rocjitsu/code/analysis/waitcheck.h"
#include "util/diagnostic.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rocjitsu::waitcheck_fuzz {

/// @brief Bound the number of branches and call sites in a single fuzz input.
inline constexpr std::size_t kMaxProgramSize = 32 * sizeof(uint32_t);
inline constexpr uint8_t kWave64Bit = 1;
inline constexpr uint8_t kInitialSccBit = 2;

/// @brief Check that each observed runtime wait has a sufficient static threshold.
util::Result check_waits(amdgpu::WaitcntModel model, std::span<const WaitcheckDiagnostic> hazards,
                         std::span<const execution_fuzz::WaitRequirement> observed,
                         util::DiagnosticEmitter diagnostic = {});

/// @brief Analyze reachable instructions from the start of the supplied program.
/// @details Unsupported targets and invalid sizes yield an unsupported report with
/// zero work. Only harness errors and inconsistent analysis results return failure.
util::FailureOr<WaitcheckReport> run_input(std::span<const uint8_t> payload,
                                           util::DiagnosticEmitter diagnostic = {},
                                           Analyze analyze = nullptr);

[[nodiscard]] std::vector<std::vector<uint8_t>> seed_corpus();

} // namespace rocjitsu::waitcheck_fuzz
