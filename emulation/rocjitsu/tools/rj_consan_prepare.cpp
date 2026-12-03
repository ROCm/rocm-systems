// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/consan/prepare.h"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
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

int run(int argc, char **argv) {
  std::vector<std::string_view> entries;
  std::filesystem::path destination;
  if (argc < 5) {
    std::cerr << "Usage: rj_consan_prepare ORIGINAL TARGET ENTRY NEW-DIRECTORY "
                 "[--profile lds|execution-trace] [--flat-policy=likely|strict] [--site-stride=N] "
                 "[--site-offset=N] [--workgroup-stride=N] [--workgroup-offset=N] "
                 "[--cell-stride=N] [--cell-offset=N]\n"
                 "   or: rj_consan_prepare ORIGINAL TARGET NEW-DIRECTORY "
                 "[--profile lds|execution-trace] --entry NAME "
                 "[--entry NAME] [--flat-policy=likely|strict] [--site-stride=N] [--site-offset=N] "
                 "[--workgroup-stride=N] [--workgroup-offset=N] "
                 "[--cell-stride=N] [--cell-offset=N]\n"
                 "--flat-policy and site, workgroup, and cell selection apply only to the LDS "
                 "profile.\n";
    return 2;
  }
  rocjitsu::consan::ScopeKind scope = rocjitsu::consan::ScopeKind::NativeLdsNoSynchronization;
  rocjitsu::consan::FlatPolicy policy = rocjitsu::consan::FlatPolicy::Likely;
  bool profile_seen = false;
  bool policy_seen = false;
  rocjitsu::consan::SiteSelection selection;
  bool stride_seen = false, offset_seen = false;
  rocjitsu::consan::WorkgroupSelection workgroups;
  bool workgroup_stride_seen = false, workgroup_offset_seen = false;
  rocjitsu::consan::CellSelection cells;
  bool cell_stride_seen = false, cell_offset_seen = false;
  const bool explicit_entries = std::string_view(argv[4]).starts_with("--");
  int index = 5;
  if (!explicit_entries) {
    entries.push_back(argv[3]);
    destination = argv[4];
  } else {
    destination = argv[3];
    index = 4;
  }
  while (index < argc) {
    const std::string_view option(argv[index]);
    if ((option == "--profile" || (option == "--entry" && explicit_entries)) && index + 1 < argc) {
      const std::string_view value(argv[index + 1]);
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
      index += 2;
    } else if (!policy_seen &&
               (option == "--flat-policy=likely" || option == "--flat-policy=strict")) {
      policy_seen = true;
      policy = option == "--flat-policy=strict" ? rocjitsu::consan::FlatPolicy::Strict
                                                : rocjitsu::consan::FlatPolicy::Likely;
      ++index;
    } else {
      std::string_view number = option;
      uint32_t *value = nullptr;
      if (!stride_seen && number.starts_with("--site-stride=")) {
        number.remove_prefix(std::string_view("--site-stride=").size());
        stride_seen = true;
        value = &selection.stride;
      } else if (!offset_seen && number.starts_with("--site-offset=")) {
        number.remove_prefix(std::string_view("--site-offset=").size());
        offset_seen = true;
        value = &selection.offset;
      } else if (!workgroup_stride_seen && number.starts_with("--workgroup-stride=")) {
        number.remove_prefix(std::string_view("--workgroup-stride=").size());
        workgroup_stride_seen = true;
        value = &workgroups.stride;
      } else if (!workgroup_offset_seen && number.starts_with("--workgroup-offset=")) {
        number.remove_prefix(std::string_view("--workgroup-offset=").size());
        workgroup_offset_seen = true;
        value = &workgroups.offset;
      } else if (!cell_stride_seen && number.starts_with("--cell-stride=")) {
        number.remove_prefix(std::string_view("--cell-stride=").size());
        cell_stride_seen = true;
        value = &cells.stride;
      } else if (!cell_offset_seen && number.starts_with("--cell-offset=")) {
        number.remove_prefix(std::string_view("--cell-offset=").size());
        cell_offset_seen = true;
        value = &cells.offset;
      }
      if (!value) {
        std::cerr << "Unknown or repeated prepare option: " << option << '\n';
        return 2;
      }
      const char *end = number.data() + number.size();
      const std::from_chars_result parsed = std::from_chars(number.data(), end, *value);
      if (parsed.ec != std::errc{} || parsed.ptr != end) {
        std::cerr << "Expected unsigned 32-bit selection value\n";
        return 2;
      }
      ++index;
    }
  }
  if ((stride_seen || offset_seen) && scope == rocjitsu::consan::ScopeKind::ExecutionTrace) {
    std::cerr << "Site selection applies only to the LDS profile\n";
    return 2;
  }
  if ((workgroup_stride_seen || workgroup_offset_seen) &&
      scope == rocjitsu::consan::ScopeKind::ExecutionTrace) {
    std::cerr << "Workgroup selection applies only to the LDS profile\n";
    return 2;
  }
  if ((cell_stride_seen || cell_offset_seen) &&
      scope == rocjitsu::consan::ScopeKind::ExecutionTrace) {
    std::cerr << "Cell selection applies only to the LDS profile\n";
    return 2;
  }
  if (entries.empty()) {
    std::cerr << "At least one --entry NAME is required\n";
    return 2;
  }
  if (policy_seen && scope == rocjitsu::consan::ScopeKind::ExecutionTrace) {
    std::cerr << "--flat-policy applies only to the LDS profile\n";
    return 2;
  }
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
  const rocjitsu::FailureOr<rocjitsu::consan::PreparedImageArtifact> artifact =
      rocjitsu::consan::prepare_image(original, *target, entries, error, policy, scope, selection,
                                      workgroups, cells);
  if (artifact.failed()) {
    std::cerr << "Preparation rejected input: " << error.message << '\n';
    return 2;
  }
  const rocjitsu::FailureOr<std::vector<uint8_t>> facts =
      rocjitsu::consan::encode_image_facts(artifact.value().facts);
  if (facts.failed()) {
    std::cerr << "Cannot encode validated static facts\n";
    return 3;
  }
  std::error_code status;
  if (!std::filesystem::create_directory(destination, status)) {
    std::cerr << "Artifact directory must be new: "
              << (status ? status.message() : "already exists") << '\n';
    return 3;
  }
  // Incomplete writes never publish the ready marker. The runtime requires it
  // and still validates both exact image identities and the facts checksum.
  if (!write(destination / "prepared.hsaco", artifact.value().image) ||
      !write(destination / "facts.bin", facts.value()) ||
      !write(destination / "ready", rocjitsu::consan::kProducerContract)) {
    std::cerr << "Artifact write/close failed\n";
    return 3;
  }
  constexpr std::string_view kHex = "0123456789abcdef";
  std::cout << "selection_profile=";
  for (const uint8_t byte : artifact.value().facts.selection_profile) {
    std::cout << kHex[byte >> 4] << kHex[byte & 15];
  }
  std::cout << '\n';
  for (const rocjitsu::consan::ImageEntryFacts &entry : artifact.value().facts.entries) {
    std::cout << "entry=" << entry.binding.name << " key=" << entry.key
              << " disposition=" << (entry.selected ? "selected" : "native") << '\n';
    if (!entry.selected) {
      continue;
    }
    const rocjitsu::consan::Manifest &manifest = *entry.selected;
    std::cout << "prepared_bytes=" << manifest.prepared.bytes << " sites=" << manifest.sites.size()
              << " boundaries=" << manifest.boundaries.size()
              << " entry_offset=" << manifest.entry.prepared_entry_offset
              << " sgprs=" << manifest.entry.prepared_sgprs
              << " vgprs=" << manifest.entry.prepared_vgprs << '\n';
    for (const rocjitsu::consan::SiteFacts &site : manifest.sites) {
      std::cout << "site=" << site.id << " original=" << site.original_offset
                << " guest=" << site.prepared_guest_offset << " probe=" << site.probe_offset
                << " probe_bytes=" << site.probe_size << '\n';
    }
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) { return run(argc, argv); }
