// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/consan/image/facts.h"
#include "util/sha256.h"

#include <map>
#include <optional>

namespace rocjitsu::consan {

// The runtime enforces this execution contract. Queue, overlap and profiling
// restrictions describe admission; system/fine-grained transport supports host
// visibility. These conditions do not establish guest LDS ordering or race freedom.
inline constexpr uint32_t kExecutionSingleQueue = 1;
inline constexpr uint32_t kExecutionNonoverlapping = 2;
inline constexpr uint32_t kExecutionProfilingDisabled = 4;
inline constexpr uint32_t kExecutionSystemFineGrain = 8;
inline constexpr uint32_t kControlledExecutionConditions =
    kExecutionSingleQueue | kExecutionNonoverlapping | kExecutionProfilingDisabled |
    kExecutionSystemFineGrain;
inline constexpr uint32_t kApplicationExecutionConditions = kExecutionSystemFineGrain;
// Evidence of completion, host visibility and signal forwarding. Each execution
// must match the mode recorded by its capture header, independently of analysis.
inline constexpr uint32_t kCompletionVisibleForwarded = 7;
inline constexpr uint32_t kCompletionVisible = 3;

enum class ExecutionMode { Controlled, Application };

[[nodiscard]] constexpr uint32_t capture_execution_conditions(ExecutionMode mode) {
  switch (mode) {
  case ExecutionMode::Controlled:
    return kControlledExecutionConditions;
  case ExecutionMode::Application:
    return kApplicationExecutionConditions;
  }
  return 0;
}

[[nodiscard]] constexpr std::optional<ExecutionMode> capture_execution_mode(uint32_t conditions) {
  if (conditions == kControlledExecutionConditions) {
    return ExecutionMode::Controlled;
  }
  if (conditions == kApplicationExecutionConditions) {
    return ExecutionMode::Application;
  }
  return std::nullopt;
}

[[nodiscard]] constexpr uint32_t completion_evidence(ExecutionMode mode) {
  switch (mode) {
  case ExecutionMode::Controlled:
    return kCompletionVisibleForwarded;
  case ExecutionMode::Application:
    return kCompletionVisible;
  }
  return 0;
}

class CaptureHeader {
public:
  std::array<uint8_t, 16> run_identity{};
  ImageFacts image;
  uint32_t execution_conditions = kControlledExecutionConditions;
  bool operator==(const CaptureHeader &) const = default;
};

inline constexpr uint32_t kPublicationExclusiveDispatch = 1;

/// @brief Owning evidence for one execution in a capture, not live process state.
class CapturedExecution {
public:
  // Nonzero, increasing identity within the capture's run_identity.
  uint64_t serial = 0;
  EntryKey entry_key = 0;
  LaunchDimensions dimensions;
  uint32_t group_bytes = 0;
  uint32_t private_bytes = 0;
  // Run-local logical report slot. Replacing its allocation during growth does
  // not reset the generation; successive uses of this slot increase it.
  uint32_t storage_slot = 0;
  uint32_t storage_generation = 0;
  // Completion/visibility/forwarding evidence, not a live HSA signal value.
  uint32_t completion = kCompletionVisibleForwarded;
  // Caller attests exclusive, unaliased global storage and immutable kernargs
  // through completion. Only the defined assertion can close external actors.
  uint32_t publication_isolation = 0;
  // Copied dispatch context. Its saved addresses must not be dereferenced by
  // offline readers, which need no live application or HSA allocations.
  std::array<uint8_t, kContextBytes> context{};
  // Original kernarg bytes, including pointer values, without pointed-to data.
  std::vector<uint8_t> arguments;
  // Empty in the pre-submit envelope; snapshot fills an independent host copy
  // of raw report headers/rows/records after completion and visibility proof.
  std::vector<uint8_t> report;
};

struct CaptureLimits {
  uint64_t file_bytes = 512 * 1024 * 1024;
  uint32_t executions = 1024;
  uint32_t argument_bytes = 65536;
  ContractLimits contract;
};

struct Capture {
  CaptureHeader header;
  std::vector<CapturedExecution> executions;
};

/// @brief Check the saved context, launch and ownership without inspecting GPU rows.
[[nodiscard]] Result validate_captured_execution(const Manifest &manifest,
                                                 const CapturedExecution &execution,
                                                 ExecutionMode mode,
                                                 util::DiagnosticEmitter diagnostic = {},
                                                 const CaptureLimits &limits = {});

/// @brief Incremental encoding with an explicit, checksummed End dependency.
/// @details Owns immutable run facts. Returned chunks belong to the caller;
/// failed I/O must poison its writer and prohibit publishing finish(). It never
/// interprets row contents or produces a race diagnosis.
class CaptureEncoder {
public:
  [[nodiscard]] FailureOr<std::vector<uint8_t>> start(const CaptureHeader &header,
                                                      util::DiagnosticEmitter diagnostic = {});
  [[nodiscard]] FailureOr<std::vector<uint8_t>> append(const CapturedExecution &execution,
                                                       util::DiagnosticEmitter diagnostic = {});
  [[nodiscard]] FailureOr<std::vector<uint8_t>> finish(util::DiagnosticEmitter diagnostic = {});

private:
  CaptureHeader header_;
  util::Sha256 hash_;
  uint64_t count_ = 0;
  uint64_t bytes_ = 0;
  std::map<uint32_t, uint32_t> generations_;
  bool started_ = false;
  bool finished_ = false;
};

/// @brief Verify the entire container before exposing owning facts/observations.
/// @details A malformed local GPU row remains raw evidence for the analyzer;
/// framing, missing End/facts, execution identity and bounds reject the file.
[[nodiscard]] FailureOr<Capture> decode_capture(std::span<const uint8_t> bytes,
                                                util::DiagnosticEmitter diagnostic = {},
                                                const CaptureLimits &limits = {});

} // namespace rocjitsu::consan
