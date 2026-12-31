// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/consan/application_catalog.h"
#include "rocjitsu/code/patch/consan/prepare.h"
#include "util/log.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <utility>

namespace {

bool write(const std::filesystem::path &path, std::span<const uint8_t> bytes) {
  if (!std::in_range<std::streamsize>(bytes.size())) {
    return false;
  }
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(reinterpret_cast<const char *>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  file.close();
  return !file.fail();
}

struct Preset {
  std::string_view name;
  uint32_t workgroup_stride;
  uint32_t cell_stride;
};

constexpr Preset kDefaultPreset = {.name = "default", .workgroup_stride = 256, .cell_stride = 256};

const Preset *find_preset(std::string_view value) {
  static constexpr Preset presets[] = {
      {"low", 1024, 1024}, kDefaultPreset, {"high", 16, 16}, {"higher", 1, 4}, {"max", 1, 1}};
  std::string lower(value);
  for (char &ch : lower) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  const Preset *found = std::ranges::find(presets, lower, &Preset::name);
  return found == std::end(presets) ? nullptr : found;
}

int run(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--producer-contract") {
    constexpr std::string_view digits = "0123456789abcdef";
    for (const uint8_t byte : rocjitsu::consan::kProducerContract) {
      std::cout << digits[byte >> 4] << digits[byte & 15];
    }
    std::cout << '\n';
    return std::cout ? 0 : 3;
  }
  if (argc == 3 && std::string_view(argv[1]) == "--validate-application-catalog") {
    util::StringDiagnostic diagnostic;
    const rocjitsu::FailureOr<rocjitsu::consan::ApplicationCatalog> catalog =
        rocjitsu::consan::load_application_catalog(argv[2], diagnostic.emitter());
    if (catalog.failed()) {
      std::cerr << diagnostic.message() << '\n';
      return 2;
    }
    std::cout << "images=" << catalog.value().images.size() << '\n';
    return std::cout ? 0 : 3;
  }
  std::vector<std::string_view> entries;
  std::filesystem::path destination;
  if (argc < 4) {
    std::cerr
        << "Usage: rj_consan_prepare ORIGINAL TARGET ENTRY NEW-DIRECTORY [OPTIONS]\n"
           "   or: rj_consan_prepare ORIGINAL TARGET NEW-DIRECTORY [--entry NAME ...] [OPTIONS]\n"
           "Options: [--profile lds|execution-trace] [--flat-policy=likely|strict] "
           "[--require-all]\n"
           "         [--site-stride=N] [--site-offset=N]\n"
           "         [--sampling-preset=low|default|high|higher|max] "
           "[--address-groups-per-site=N]\n"
           "         [--workgroup-stride=N] [--workgroup-offset=N] "
           "[--cell-stride=N] [--cell-offset=N]\n"
           "     or: [--runtime-stride=N] [--runtime-offset=N] for both selectors\n"
           "For LDS, omitting the preset uses default (workgroup and cell strides 256).\n"
           "For LDS, address groups per site default to 4 and must be a power of two up to "
           "the wave size.\n"
           "The execution-trace profile records all admitted workgroups.\n";
    return 2;
  }
  const bool positional_entry = argc >= 5 && !std::string_view(argv[4]).starts_with("--");
  int index = 5;
  if (positional_entry) {
    entries.push_back(argv[3]);
    destination = argv[4];
  } else {
    destination = argv[3];
    index = 4;
  }
  rocjitsu::consan::ScopeKind scope = rocjitsu::consan::ScopeKind::NativeLdsNoSynchronization;
  bool profile_seen = false;
  rocjitsu::consan::FlatPolicy policy = rocjitsu::consan::FlatPolicy::Likely;
  const Preset *preset = nullptr;
  std::optional<uint32_t> site_stride, site_offset, workgroup_stride, workgroup_offset, cell_stride,
      cell_offset, runtime_stride, runtime_offset, address_groups_per_site;
  struct NumericOption {
    std::string_view name;
    std::optional<uint32_t> &value;
  };
  const NumericOption numeric_options[] = {{"--site-stride", site_stride},
                                           {"--site-offset", site_offset},
                                           {"--workgroup-stride", workgroup_stride},
                                           {"--workgroup-offset", workgroup_offset},
                                           {"--cell-stride", cell_stride},
                                           {"--cell-offset", cell_offset},
                                           {"--runtime-stride", runtime_stride},
                                           {"--runtime-offset", runtime_offset},
                                           {"--address-groups-per-site", address_groups_per_site}};
  bool seen_policy = false;
  bool require_all = false;
  for (; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if ((option == "--profile" || (option == "--entry" && !positional_entry)) && index + 1 < argc) {
      const std::string_view value(argv[++index]);
      if (option == "--profile" && !profile_seen &&
          (value == "lds" || value == "execution-trace")) {
        profile_seen = true;
        scope = value == "execution-trace"
                    ? rocjitsu::consan::ScopeKind::ExecutionTrace
                    : rocjitsu::consan::ScopeKind::NativeLdsNoSynchronization;
      } else if (option == "--entry") {
        entries.push_back(value);
      } else {
        std::cerr << "Expected --entry NAME or one --profile lds|execution-trace\n";
        return 2;
      }
      continue;
    }
    if (option == "--require-all") {
      if (require_all) {
        std::cerr << "Unknown or repeated prepare option: " << option << '\n';
        return 2;
      }
      require_all = true;
      continue;
    }
    const size_t equals = option.find('=');
    if (equals == std::string_view::npos || equals + 1 == option.size()) {
      std::cerr << "Expected prepare option with a value: " << option << '\n';
      return 2;
    }
    const std::string_view name = option.substr(0, equals);
    const std::string_view value = option.substr(equals + 1);
    if (!seen_policy && name == "--flat-policy" && (value == "strict" || value == "likely")) {
      seen_policy = true;
      if (value == "strict") {
        policy = rocjitsu::consan::FlatPolicy::Strict;
      }
      continue;
    }
    if (!preset && name == "--sampling-preset") {
      preset = find_preset(value);
      if (!preset) {
        std::cerr << "Unknown sampling preset: " << value << '\n';
        return 2;
      }
      continue;
    }
    const NumericOption *field = std::ranges::find(numeric_options, name, &NumericOption::name);
    if (field == std::end(numeric_options) || field->value) {
      std::cerr << "Unknown or repeated prepare option: " << option << '\n';
      return 2;
    }
    const char *end = value.data() + value.size();
    const std::from_chars_result parsed =
        std::from_chars(value.data(), end, field->value.emplace());
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
      std::cerr << "Expected unsigned 32-bit prepare option value\n";
      return 2;
    }
  }
  const bool execution_trace = scope == rocjitsu::consan::ScopeKind::ExecutionTrace;
  if (execution_trace) {
    if (site_stride || site_offset) {
      std::cerr << "Site selection applies only to the LDS profile\n";
      return 2;
    }
    if (workgroup_stride || workgroup_offset) {
      std::cerr << "Workgroup selection applies only to the LDS profile\n";
      return 2;
    }
    if (cell_stride || cell_offset) {
      std::cerr << "Cell selection applies only to the LDS profile\n";
      return 2;
    }
    if (address_groups_per_site) {
      std::cerr << "Address groups per site apply only to the LDS profile\n";
      return 2;
    }
    if (preset || runtime_stride || runtime_offset) {
      std::cerr << "Sampling presets and runtime selection apply only to the LDS profile\n";
      return 2;
    }
    if (seen_policy) {
      std::cerr << "--flat-policy applies only to the LDS profile\n";
      return 2;
    }
  }
  const uint32_t quota = address_groups_per_site.value_or(rocjitsu::consan::kAddressGroupsPerSite);
  if (!rocjitsu::consan::supported_address_quota(quota,
                                                 rocjitsu::consan::kMaxAddressGroupsPerSite)) {
    std::cerr << "Address groups per site must be a power of two up to the wave size\n";
    return 2;
  }
  const Preset &effective_preset = preset ? *preset : kDefaultPreset;
  if (runtime_stride || runtime_offset) {
    if (workgroup_stride || workgroup_offset || cell_stride || cell_offset) {
      std::cerr << "Coupled runtime and individual workgroup/cell selectors cannot be combined\n";
      return 2;
    }
    workgroup_stride = runtime_stride.value_or(effective_preset.workgroup_stride);
    cell_stride = workgroup_stride;
    workgroup_offset = runtime_offset;
    cell_offset = runtime_offset;
  }
  const rocjitsu::consan::SiteSelection selection = {.stride = site_stride.value_or(1),
                                                     .offset = site_offset.value_or(0)};
  const rocjitsu::consan::WorkgroupSelection workgroups = {
      .stride = workgroup_stride.value_or(execution_trace ? 1 : effective_preset.workgroup_stride),
      .offset = workgroup_offset.value_or(0)};
  const rocjitsu::consan::CellSelection cells = {
      .stride = cell_stride.value_or(execution_trace ? 1 : effective_preset.cell_stride),
      .offset = cell_offset.value_or(0)};
  const rocjitsu::consan::TargetProfile *target = rocjitsu::consan::target_profile(argv[2]);
  if (target == nullptr) {
    std::cerr << "Preparation rejected input: unsupported concrete native LDS target\n";
    return 2;
  }
  std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
  const std::ifstream::pos_type position = file.tellg();
  const std::streamoff size = position;
  const rocjitsu::consan::InputLimits limits;
  if (!file || size <= 0 || !std::in_range<size_t>(size) || !std::in_range<std::streamsize>(size) ||
      std::cmp_greater(size, limits.image_bytes)) {
    std::cerr << "Cannot read bounded original code object\n";
    return 2;
  }
  std::vector<uint8_t> original(static_cast<size_t>(size));
  file.seekg(0);
  file.read(reinterpret_cast<char *>(original.data()), static_cast<std::streamsize>(size));
  if (!file) {
    std::cerr << "Short original code-object read\n";
    return 2;
  }
  rocjitsu::consan::InputError error;
  const rocjitsu::FailureOr<rocjitsu::consan::PreparationResult> preparation =
      rocjitsu::consan::prepare_image_best_effort(original, *target, entries, error, policy, scope,
                                                  selection, workgroups, cells, quota);
  if (preparation.failed()) {
    std::cerr << "Preparation rejected input: " << error.message << '\n';
    return 2;
  }
  const rocjitsu::consan::PreparationResult &result = preparation.value();
  const size_t skipped = static_cast<size_t>(
      std::ranges::count_if(result.entries, [](const rocjitsu::consan::EntryPreparation &entry) {
        return !entry.instrumented && !entry.no_probes_needed;
      }));
  if (require_all && skipped != 0) {
    const std::vector<rocjitsu::consan::EntryPreparation>::const_iterator first =
        std::ranges::find_if(result.entries, [](const rocjitsu::consan::EntryPreparation &entry) {
          return !entry.instrumented && !entry.no_probes_needed;
        });
    std::cerr << "Preparation rejected incomplete requested coverage: " << skipped
              << " requested entries are blocked; " << first->entry << ": " << first->reason.message
              << '\n';
    return 2;
  }
  std::vector<uint8_t> encoded_facts;
  if (result.artifact) {
    const rocjitsu::FailureOr<std::vector<uint8_t>> facts =
        rocjitsu::consan::encode_image_facts(result.artifact->facts);
    if (facts.failed()) {
      std::cerr << "Cannot encode validated static facts\n";
      return 3;
    }
    encoded_facts = facts.value();
  }
  const std::string report = rocjitsu::consan::render_preparation_report(result);
  if (report.empty()) {
    std::cerr << "Cannot encode consistent preparation outcomes\n";
    return 3;
  }
  std::error_code status;
  if (!std::filesystem::create_directory(destination, status)) {
    std::cerr << "Artifact directory must be new: "
              << (status ? status.message() : "already exists") << '\n';
    return 3;
  }
  const std::span<const uint8_t> report_bytes(reinterpret_cast<const uint8_t *>(report.data()),
                                              report.size());
  if (result.artifact) {
    // Incomplete writes never publish the ready marker. Report publication is
    // part of preparation success, while facts retain the exact selected set.
    if (!write(destination / "prepared.hsaco", result.artifact->image) ||
        !write(destination / "facts.bin", encoded_facts) ||
        !write(destination / "preparation.json", report_bytes) ||
        !write(destination / "ready", rocjitsu::consan::kProducerContract)) {
      std::cerr << "Artifact write/close failed\n";
      return 3;
    }
  } else {
    // Native-only output is an explicit no-instrumentation outcome. Configure
    // original.hsaco as a native image; it has no selected facts or capture.
    if (!write(destination / "original.hsaco", original) ||
        !write(destination / "preparation.json", report_bytes)) {
      std::cerr << "Artifact write/close failed\n";
      return 3;
    }
  }
  if (skipped != 0) {
    util::Logger::warn("ConSan requested=", result.entries.size(), " instrumented=",
                       std::ranges::count_if(result.entries,
                                             [](const rocjitsu::consan::EntryPreparation &entry) {
                                               return entry.instrumented;
                                             }),
                       " blocked=", skipped, "; see ", (destination / "preparation.json").string());
  }
  if (!result.artifact) {
    std::cout << "outcome=native_only original=" << (destination / "original.hsaco").string()
              << '\n';
    return std::cout ? 0 : 3;
  }
  const rocjitsu::consan::PreparedImageArtifact &artifact = *result.artifact;
  constexpr std::string_view kHex = "0123456789abcdef";
  std::cout << "selection_profile=";
  for (const uint8_t byte : artifact.facts.selection_profile) {
    std::cout << kHex[byte >> 4] << kHex[byte & 15];
  }
  std::cout << '\n';
  for (const rocjitsu::consan::ImageEntryFacts &entry : artifact.facts.entries) {
    std::cout << "entry=" << entry.binding.name << " key=" << entry.key
              << " disposition=" << (entry.selected ? "selected" : "native") << '\n';
    if (!entry.selected) {
      continue;
    }
    const rocjitsu::consan::Manifest &manifest = *entry.selected;
    std::cout << "prepared_bytes=" << manifest.prepared.bytes << " sites=" << manifest.sites.size()
              << " entry_offset=" << manifest.entry.prepared_entry_offset
              << " sgprs=" << manifest.entry.prepared_sgprs
              << " vgprs=" << manifest.entry.prepared_vgprs << '\n';
    for (const rocjitsu::consan::SiteFacts &site : manifest.sites) {
      std::cout << "site=" << site.id << " original=" << site.original_offset
                << " guest=" << site.prepared_guest_offset << " probe=" << site.probe_offset
                << " probe_bytes=" << site.probe_size << '\n';
    }
  }
  return std::cout ? 0 : 3;
}

} // namespace

int main(int argc, char **argv) { return run(argc, argv); }
