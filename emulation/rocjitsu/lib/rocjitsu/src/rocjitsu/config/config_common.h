// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file config_common.h
/// @brief Shared FlatBuffers config parsing helpers.

#ifndef ROCJITSU_CONFIG_CONFIG_COMMON_H_
#define ROCJITSU_CONFIG_CONFIG_COMMON_H_

#include "rocjitsu/base/host_cpu.h"
#include "rocjitsu/config/json_fields.h"
#include "rocjitsu/config/kfd_device_config.h"
#include "rocjitsu/config/pci_device_config.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"

#include "embedded_schema.h"
#include "flatbuffers/idl.h"
#include "simulation_config_generated.h"
#include "util/diagnostic.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace rocjitsu {
namespace config {
// Decode a trusted host-level override. Absence stays distinct from explicit scalar
// so config validation can check names without probing the CPU or OS.
inline util::FailureOr<std::optional<uint64_t>>
host_cpu_override_from_fb(const fb::SimulationConfig &config, util::DiagnosticEmitter emit_error) {
  const auto *level = config.host_cpu_level();
  if (!level) {
    return std::optional<uint64_t>{};
  }
  const uint64_t flags = resolve_host_cpu_flags(level->c_str());
  if (level->string_view() != rj_internal_cpu_name(flags)) {
    return emit_error.emit() << "Unknown host_cpu_level: " << level->str();
  }
  return std::optional<uint64_t>{flags};
}

/// Parse arithmetic settings through the configuration diagnostic channel.
inline util::FailureOr<amdgpu::ArithmeticPolicy>
parse_arithmetic_config(std::string_view semantics, util::DiagnosticEmitter emit_error, bool strict,
                        std::string_view field = "arithmetic.semantics") {
  auto policy = amdgpu::parse_arithmetic_policy(semantics, strict);
  if (policy.failed()) {
    return emit_error.emit() << field << ": Arithmetic semantics must be loose, bit_exact, "
                             << "bit_exact_nan, or bit_exact_nan_fp_status";
  }
  return policy;
}

/// Decode policy, using Loose for omitted configuration/checkpoint fields.
inline util::FailureOr<amdgpu::ArithmeticPolicy>
arithmetic_from_fb(const fb::ArithmeticPolicyConfig *policy, util::DiagnosticEmitter emit_error) {
  return parse_arithmetic_config(policy && policy->semantics() ? policy->semantics()->string_view()
                                                               : "loose",
                                 emit_error, policy && policy->strict().value_or(false));
}

/// @brief Serialize the global policy using its configuration name.
inline flatbuffers::Offset<fb::ArithmeticPolicyConfig>
arithmetic_to_fb(flatbuffers::FlatBufferBuilder &builder, amdgpu::ArithmeticPolicy policy) {
  return fb::CreateArithmeticPolicyConfig(
      builder, builder.CreateString(amdgpu::arithmetic_semantics_name(policy.semantics)),
      policy.strict);
}

/// @brief Launch override: disable checks, enable ordinary checks, or also enable XCNT.
enum class WaitChecking { Off, On, All };

/// @brief Parse the on/off/all launch modes, distinct from per-CU warn/off policies.
inline std::optional<WaitChecking> parse_wait_checking(std::string_view value) {
  if (value == "off") {
    return WaitChecking::Off;
  }
  if (value == "on") {
    return WaitChecking::On;
  }
  if (value == "all") {
    return WaitChecking::All;
  }
  return std::nullopt;
}

/// @brief Parse a complete unsigned 32-bit decimal value.
inline std::optional<uint32_t> parse_uint32(std::string_view text) {
  uint32_t value = 0;
  const std::from_chars_result result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

inline constexpr int32_t kMinAsyncHelperThreads = -1;
inline constexpr int32_t kMaxAsyncHelperThreads = 128;

/// @brief Parse a complete signed 32-bit decimal value.
inline std::optional<int32_t> parse_int32(std::string_view text) {
  int32_t value = 0;
  const std::from_chars_result result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

/// @brief Return whether an async_helper_threads value is in the accepted range.
inline bool is_valid_async_helper_threads(int32_t value) {
  return value >= kMinAsyncHelperThreads && value <= kMaxAsyncHelperThreads;
}

/// @brief Parse async_helper_threads and reject values outside the supported range.
inline std::optional<int32_t> parse_async_helper_threads(std::string_view text) {
  std::optional<int32_t> value = parse_int32(text);
  if (!value || !is_valid_async_helper_threads(*value)) {
    return std::nullopt;
  }
  return value;
}

/// @brief Read a config file into a string.
/// @param emit_error Destination for failure diagnostics.
/// @returns File contents on success, or failure after emitting a diagnostic
/// containing @p path when the file cannot be opened or read.
inline util::FailureOr<std::string> read_config_file(const std::string &path,
                                                     util::DiagnosticEmitter emit_error) {
  std::ifstream file(path);
  if (!file.is_open()) {
    return emit_error.emit() << "Cannot open file: " << path;
  }

  std::ostringstream contents;
  file >> std::noskipws >> contents.rdbuf();
  if (file.bad() || !file.eof()) {
    return emit_error.emit() << "Cannot read file: " << path;
  }
  return contents.str();
}

/// The only JSON config version this build accepts, spelled as an integer token.
inline constexpr std::string_view kConfigVersion = "3";
inline constexpr std::string_view kConfigVersionGuide =
    "https://rocm.github.io/rocm-systems/rocjitsu/configuration/#config-version";

/// Reuse the embedded schema across related synchronous configuration reads.
/// Only the active scope on this thread owns a parser. Callers still read and
/// validate each input independently, including strict projections and overrides.
class ConfigParseScope {
public:
  ConfigParseScope() : previous_(std::exchange(current_, this)) {}
  ~ConfigParseScope() { current_ = previous_; }
  ConfigParseScope(const ConfigParseScope &) = delete;
  ConfigParseScope &operator=(const ConfigParseScope &) = delete;

  template <typename Parse>
  static auto with_parser(const std::string &schema_text, util::DiagnosticEmitter emit_error,
                          bool skip_unexpected_fields,
                          Parse parse) -> std::invoke_result_t<Parse, flatbuffers::Parser &> {
    ConfigParseScope *scope = current_ && schema_text == kEmbeddedSchema ? current_ : nullptr;
    auto parser = scope ? std::move(scope->parser_) : nullptr;
    if (!parser) {
      flatbuffers::IDLOptions options;
      // Explicit cpu_dispatch_threads=1 differs from an omitted automatic setting.
      options.force_defaults = true;
      parser = std::make_unique<flatbuffers::Parser>(options);
      if (!parser->Parse(schema_text.c_str())) {
        return emit_error.emit() << "Failed to parse schema: " << parser->error_;
      }
    }
    parser->opts.skip_unexpected_fields_in_json = skip_unexpected_fields;
    auto result = parse(*parser);
    // A failed JSON parse can leave partially parsed fields on the parser's stack.
    if (scope && result.succeeded()) {
      scope->parser_ = std::move(parser);
    }
    return result;
  }

private:
  inline static thread_local ConfigParseScope *current_ = nullptr;
  ConfigParseScope *previous_;
  std::unique_ptr<flatbuffers::Parser> parser_;
};

inline util::FailureOr<flatbuffers::DetachedBuffer>
parse_simulation_config_json(const std::string &json, const std::string &schema_text,
                             util::DiagnosticEmitter emit_error, bool skip_unexpected_fields) {
  return ConfigParseScope::with_parser(
      schema_text, emit_error, skip_unexpected_fields,
      [&](flatbuffers::Parser &parser) -> util::FailureOr<flatbuffers::DetachedBuffer> {
        // Check the original token before FlatBuffers can coerce a string or boolean to 1.
        // The version applies to JSON inputs only, not to binary checkpoint restores.
        const auto version = json_top_level_field(json, "config_version", emit_error);
        if (version.failed()) {
          return util::Result::failure();
        }
        if (!version.value().empty() && version.value() != kConfigVersion) {
          return emit_error.emit()
                 << "unsupported config_version " << version.value() << " (only integer "
                 << kConfigVersion << " is supported). See " << kConfigVersionGuide;
        }
        const bool parsed = parser.ParseJson(json.c_str());
        if (version.value().empty()) {
          auto diagnostic = emit_error.emit();
          if (!parsed) {
            diagnostic << "Failed to parse JSON config: " << parser.error_ << ". ";
          }
          return diagnostic << "missing required config_version (only integer " << kConfigVersion
                            << " is supported). See " << kConfigVersionGuide;
        }
        if (!parsed) {
          return emit_error.emit() << "Failed to parse JSON config: " << parser.error_;
        }
        if (validate_arithmetic_scope(json, emit_error).failed()) {
          return util::Result::failure();
        }
        // A callback may recursively parse another config with the same parser.
        return parser.builder_.Release();
      });
}

/// @brief Parse simulation-config JSON and consume the result inside @p callback.
/// @details The FlatBuffer backing the callback's pointers is released on return.
/// The callback must return util::FailureOr<T> or util::Result.
/// @param emit_error Destination for failure diagnostics.
/// @param skip_unexpected_fields Preserve forward-compatible unknown fields by
/// default. Strict sub-configs override this to diagnose misspelled keys.
template <typename Callback>
auto with_parsed_simulation_config_json(const std::string &json, const std::string &schema_text,
                                        util::DiagnosticEmitter emit_error, Callback &&callback,
                                        bool skip_unexpected_fields = true)
    -> std::invoke_result_t<Callback, const fb::SimulationConfig *> {
  auto buffer = parse_simulation_config_json(json, schema_text, emit_error, skip_unexpected_fields);
  if (buffer.failed()) {
    return util::Result::failure();
  }
  return std::forward<Callback>(callback)(
      flatbuffers::GetRoot<fb::SimulationConfig>(buffer.value().data()));
}

/// @brief Strictly validate one section without restricting unrelated config fields.
inline Result validate_config_section_json(const std::string &json, const std::string &schema_text,
                                           util::DiagnosticEmitter emit_error,
                                           std::string_view field, const char *root_type) {
  auto section = json_top_level_field(json, field, emit_error);
  if (section.failed()) {
    return Result::failure();
  }
  return ConfigParseScope::with_parser(
      schema_text, emit_error, false, [&](flatbuffers::Parser &parser) -> Result {
        auto *root = parser.root_struct_def_;
        const bool parsed =
            parser.SetRootType(root_type) && parser.ParseJson(section.value().c_str());
        parser.root_struct_def_ = root;
        if (!parsed) {
          return emit_error.emit() << "Invalid " << field << " config: " << parser.error_;
        }
        return Result::success();
      });
}

inline Result validate_arithmetic_config_json(const std::string &json,
                                              const std::string &schema_text,
                                              util::DiagnosticEmitter emit_error) {
  return validate_config_section_json(json, schema_text, emit_error, "arithmetic",
                                      "rocjitsu.fb.ArithmeticPolicyConfig");
}

inline Result validate_statistics_config_json(const std::string &json,
                                              const std::string &schema_text,
                                              util::DiagnosticEmitter emit_error) {
  return validate_config_section_json(json, schema_text, emit_error, "statistics",
                                      "rocjitsu.fb.StatisticsConfig");
}

/// @brief Convert a FlatBuffers PCI bus table into the runtime config form.
///
/// @details A config that says nothing about the bus gets the defaults, which
/// describe a compute GPU with apertures big enough for the driver to work with.
inline PciDeviceConfig pci_device_from_fb(const fb::PciDeviceInfo *pci) {
  PciDeviceConfig config;
  if (pci == nullptr) {
    return config;
  }

  config.class_code = pci->class_code();
  config.subsystem_vendor_id = pci->subsystem_vendor_id();
  config.subsystem_id = pci->subsystem_id();
  config.vram_aperture_bytes = pci->vram_aperture_bytes();
  config.doorbell_aperture_bytes = pci->doorbell_aperture_bytes();
  config.register_aperture_bytes = pci->register_aperture_bytes();
  return config;
}

/// @brief Convert a FlatBuffers KFD identity table into the runtime config form.
///
/// @details The resulting config owns its strings and IP versions so it is safe
/// after the FlatBuffers parser storage goes out of scope.
/// @param json_path JSON path of @p device, used in validation diagnostics.
/// @param emit_error Destination for failure diagnostics.
inline util::FailureOr<KfdDeviceConfig> kfd_device_from_fb(const fb::KfdDeviceInfo *device,
                                                           std::string_view json_path,
                                                           util::DiagnosticEmitter emit_error) {
  KfdDeviceConfig config;
  if (device == nullptr) {
    return config;
  }

  config.present = true;
  config.gpu_id = device->gpu_id();
  config.gfx_target_version = device->gfx_target_version();
  config.vendor_id = device->vendor_id();
  config.device_id = device->device_id();
  config.family_id = device->family_id();
  config.unique_id = device->unique_id();
  if (device->marketing_name()) {
    config.marketing_name = device->marketing_name()->str();
  }
  config.drm_render_minor = device->drm_render_minor();
  config.revision_id = device->revision_id();
  config.pci_revision_id = device->pci_revision_id();
  config.simd_count = device->simd_count();
  if (const auto value = device->max_waves_per_simd()) {
    config.max_waves_per_simd = *value;
    config.discovery_overrides.max_waves_per_simd = *value;
  }
  if (const auto value = device->num_shader_engines()) {
    config.num_shader_engines = *value;
    config.discovery_overrides.num_shader_engines = *value;
  }
  if (const auto value = device->num_shader_arrays_per_engine()) {
    config.num_shader_arrays_per_engine = *value;
    config.discovery_overrides.num_shader_arrays_per_engine = *value;
  }
  if (const auto value = device->num_cu_per_sh()) {
    config.num_cu_per_sh = *value;
    config.discovery_overrides.num_cu_per_sh = *value;
  }
  config.simd_per_cu = device->simd_per_cu();
  if (const auto value = device->wave_front_size()) {
    config.wave_front_size = *value;
    config.discovery_overrides.wave_front_size = *value;
  }
  if (const auto value = device->max_slots_scratch_cu()) {
    config.max_slots_scratch_cu = *value;
    config.discovery_overrides.max_slots_scratch_cu = *value;
  }
  config.local_mem_size = device->local_mem_size();
  config.vram_type = device->vram_type();
  if (const auto value = device->lds_size_kb()) {
    config.lds_size_kb = *value;
    config.discovery_overrides.lds_size_kb = *value;
  }
  config.mem_width = device->mem_width();
  config.mem_clk_max = device->mem_clk_max();
  config.l1_size_kb = device->l1_size_kb();
  config.l1_line_size = device->l1_line_size();
  config.l1_assoc = device->l1_assoc();
  config.l2_size_kb = device->l2_size_kb();
  config.l2_line_size = device->l2_line_size();
  config.l2_assoc = device->l2_assoc();
  config.num_sdma_engines = device->num_sdma_engines();
  config.num_sdma_xgmi_engines = device->num_sdma_xgmi_engines();
  config.num_sdma_queues_per_engine = device->num_sdma_queues_per_engine();
  if (config.num_sdma_engines != 0 && config.num_sdma_queues_per_engine == 0) {
    return emit_error.emit() << json_path << ".num_sdma_queues_per_engine must be nonzero when "
                             << json_path << ".num_sdma_engines is nonzero";
  }
  config.num_cp_queues = device->num_cp_queues();
  config.max_engine_clk_fcompute = device->max_engine_clk_fcompute();
  config.location_id = device->location_id();
  config.hive_id = device->hive_id();
  config.domain = device->domain();
  config.capability = device->capability();
  config.capability2 = device->capability2();
  config.debug_prop = device->debug_prop();
  if (const auto *versions = device->ip_versions()) {
    for (const auto *version : *versions) {
      if (version->hardware_id() == 0 || version->major() == 0) {
        return emit_error.emit() << json_path
                                 << ".ip_versions requires nonzero hardware_id and major";
      }
      if (std::ranges::any_of(config.ip_versions, [&](const DeviceIpVersion &existing) {
            return existing.hardware_id == version->hardware_id();
          })) {
        return emit_error.emit() << json_path << ".ip_versions contains a duplicate hardware_id";
      }
      config.ip_versions.push_back(
          {version->hardware_id(), version->major(), version->minor(), version->revision()});
    }
  }
  return config;
}
} // namespace config
} // namespace rocjitsu

#endif // ROCJITSU_CONFIG_CONFIG_COMMON_H_
