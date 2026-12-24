// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file dbt_guest_config.h
/// @brief DBT guest-GPU configuration shared by the launcher, KMD interposer, and HSA hook.

#pragma once

#include "rocjitsu/config/kfd_device_config.h"
#include "util/diagnostic.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include <sys/types.h>

namespace rocjitsu::fb {
struct DbtGuestConfig;
struct ArithmeticPolicyConfig;
} // namespace rocjitsu::fb

namespace rocjitsu::config {

/// @brief Execution target used by DBT guest mode.
enum class DbtExecutionBackend {
  Hardware,  ///< Forward execution-facing operations to a real host GPU.
  Simulator, ///< Forward execution-facing operations to a RocJITsu simulated GPU.
};

/// @brief Silicon revision for a DBT translation side.
///
/// @details gfx1250 A0 and B0 share an ELF machine ID, so the revision is
/// carried out of band and selects the corresponding translation profile.
/// Unspecified is the default for architectures whose machine ID identifies
/// the silicon.
enum class DbtSiliconRevision {
  Unspecified,
  Gfx1250A0,
  Gfx1250B0,
};

/// @brief Host target selected for DBT translation and execution.
struct DbtHostConfig {
  std::string isa;     ///< Host ISA used for DBT output and ROCR execution.
  uint32_t gpu_id = 0; ///< Host KFD topology gpu_id; 0 selects the first ISA match.
  DbtExecutionBackend backend = DbtExecutionBackend::Hardware; ///< Hardware or simulator execution.
  std::string simulator_config_path; ///< Optional external simulator host config.
};

/// @brief DBT guest-GPU discovery configuration.
///
/// @details When enabled, the Linux KFD interposer exposes one synthetic guest
/// GPU. The hardware backend forwards host-facing KFD operations to real
/// `/dev/kfd`; the simulator backend delegates them to SimulatedKfd. The HSA
/// tools hook translates guest code and maps guest-agent execution calls to the
/// selected hardware or simulated host agent.
struct DbtGuestConfig {
  std::optional<uint64_t> host_cpu_flags =
      std::nullopt;              ///< Explicit host dispatch for guest-code translation.
  bool enabled = false;          ///< True when GuestKfd mode is active.
  std::string guest_isa;         ///< Guest ISA advertised by the synthetic agent.
  DbtHostConfig host;            ///< Host translation and execution target.
  int log_level = 0;             ///< DBT hook logging level loaded from the config file.
  bool signal_backtrace = false; ///< Install a best-effort HSA-hook crash backtrace handler.
  KfdDeviceConfig guest_device;  ///< Synthetic guest device appended to KFD topology.
  /// @brief Guest silicon revision (gfx1250 A0/B0 disambiguation); Unspecified otherwise.
  DbtSiliconRevision guest_revision = DbtSiliconRevision::Unspecified;
  /// @brief Host silicon revision for DBT output; Unspecified otherwise.
  DbtSiliconRevision host_revision = DbtSiliconRevision::Unspecified;
};

/// @brief Parsed per-invocation config handoff shared by child runtime layers.
struct DbtRuntimeConfigHandoff {
  std::string config_path;
  std::optional<std::string> resolved_gpu_id;
};

/// @brief Resolve the simulator host config selected by a DBT guest config.
/// @details An empty host_config_path selects dbt_config_path itself. Relative
/// external paths are resolved beside the DBT guest config. A non-empty path
/// selects that external file instead of VM/topology in the DBT guest file.
std::string resolve_dbt_host_config_path(const std::string &dbt_config_path,
                                         const std::string &host_config_path);

/// @brief Reject guest limits that exceed a simulator execution target.
/// @details Simulator-backed discovery must not advertise resource limits that
/// the selected target cannot execute. Limits not represented in KFD device
/// topology, such as per-kernel VGPR usage, remain the translator/runtime's
/// responsibility.
/// @returns Failure with a diagnostic when an execution-relevant guest limit is
/// not supported by the simulator device.
util::Result validate_dbt_simulator_device_limits(const DbtGuestConfig &guest,
                                                  const KfdDeviceConfig &simulator_device,
                                                  util::DiagnosticEmitter emit_error);

/// @brief Convert a generated FlatBuffers DBT guest table into runtime config.
///
/// @details Shared by the DBT-only loader and the full simulation config
/// loader so both paths interpret `dbt_guest` identically.
/// @returns Converted config (defaults when @p guest is null), or failure with
/// a diagnostic for guest-device validation errors from kfd_device_from_fb,
/// including invalid SDMA queue and IP-version fields.
/// Failure also diagnoses inconsistent guest CU/SIMD geometry, invalid
/// execution-backend or guest/host silicon-revision enum values, or an enabled
/// hardware backend that specifies simulator_config.
util::FailureOr<DbtGuestConfig> dbt_guest_from_fb(const fb::DbtGuestConfig *guest,
                                                  const fb::ArithmeticPolicyConfig *arithmetic,
                                                  util::DiagnosticEmitter emit_error);

/// @brief Load only dbt_guest from a rocjitsu JSON config.
///
/// @details DBT guest mode does not instantiate the simulation VM. This helper
/// intentionally accepts configs that contain only the top-level `dbt_guest`
/// table, so guest discovery configs do not need unused `vm` or `topology`
/// sections.
/// @returns Loaded config (defaults when dbt_guest is absent), or failure with
/// a diagnostic on file-open, parse, or guest-device validation errors from
/// kfd_device_from_fb. Invalid execution-backend names in JSON are parse errors.
/// Failure also diagnoses inconsistent guest CU/SIMD geometry, invalid
/// execution-backend or guest/host silicon-revision enum values, or an enabled
/// hardware backend that specifies simulator_config, as in dbt_guest_from_fb.
/// An enabled dbt_guest combined with system also fails with a diagnostic.
util::FailureOr<DbtGuestConfig> load_dbt_guest_config_from_file(const std::string &path,
                                                                util::DiagnosticEmitter emit_error);

/// @brief Apply the launcher's resolved GPU to an automatic DBT host config.
/// @details Child processes read this value from the second line of the
/// per-invocation config handoff. Explicit nonzero config values remain authoritative.
/// @returns Failure with a diagnostic when @p value is not a nonzero KFD gpu_id.
/// On failure, @p config is unchanged.
util::Result apply_resolved_dbt_host_gpu_id(DbtGuestConfig &config, std::string_view value,
                                            util::DiagnosticEmitter emit_error);

/// @brief Atomically write the per-invocation runtime config handoff.
/// @returns false when enabled DBT lacks a resolved host GPU or the handoff cannot be published.
bool write_dbt_runtime_config_handoff(const std::string &config_path, const DbtGuestConfig &config,
                                      const std::filesystem::path &invocation_runtime_dir);

/// @brief Parse the config path and optional resolved GPU ID from a runtime handoff.
/// @returns std::nullopt when the first line does not contain a config path.
std::optional<DbtRuntimeConfigHandoff> parse_dbt_runtime_config_handoff(std::string_view contents);

/// Parse a previously read configuration and validate its resolved host ID.
util::FailureOr<DbtGuestConfig>
parse_dbt_guest_config_from_handoff(const DbtRuntimeConfigHandoff &handoff, const std::string &json,
                                    util::DiagnosticEmitter emit_error);

/// @brief Load and validate the DBT guest config referenced by a runtime handoff.
/// @returns Failure with a diagnostic when loading the referenced config fails,
/// guest settings are invalid, or automatic DBT host selection lacks a valid
/// resolved GPU ID.
util::FailureOr<DbtGuestConfig>
load_dbt_guest_config_from_handoff(const DbtRuntimeConfigHandoff &handoff,
                                   util::DiagnosticEmitter emit_error);

/// @brief Load only dbt_guest from the rocjitsu child-process runtime config file.
///
/// @details HSA tools run inside ROCR initialization and must not depend on the
/// full simulation topology builder. This helper parses the same JSON schema as
/// the main config loader but copies only the DBT guest-GPU block.
/// @returns A successful std::nullopt when no handoff is available or it contains
/// no config path; failure with a diagnostic when reading the handoff or loading
/// its referenced config fails, or its guest settings or resolved GPU ID are invalid.
util::FailureOr<std::optional<DbtGuestConfig>>
load_dbt_guest_config_from_runtime_config(util::DiagnosticEmitter emit_error);

} // namespace rocjitsu::config
