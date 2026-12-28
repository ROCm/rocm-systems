// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/consan/analysis/analyze.h"

#include "util/utf8.h"
#include <algorithm>

namespace rocjitsu::consan {
FailureOr<LdsRaceResult> analyze_capture(const Capture &capture, const AnalysisOptions &options,
                                         util::DiagnosticEmitter diagnostic) {
  if (validate_image_facts(capture.header.image, diagnostic).failed()) {
    return Result::failure();
  }
  if (selected_scope(capture.header.image) == ScopeKind::ExecutionTrace) {
    return diagnostic.emit() << "LDS analysis requires LDS scope";
  }
  // Native names are also rendered as image dispositions, without detector facts.
  for (const ImageEntryFacts &entry : capture.header.image.entries) {
    if (!util::is_valid_utf8(entry.binding.name)) {
      return diagnostic.emit() << "entry name is not valid UTF-8 for JSON output";
    }
  }
  const std::optional<ExecutionMode> mode =
      capture_execution_mode(capture.header.execution_conditions);
  if (!mode) {
    return diagnostic.emit() << "unsupported capture execution conditions";
  }
  if (std::ranges::all_of(capture.header.run_identity, [](uint8_t value) { return value == 0; })) {
    return diagnostic.emit() << "missing capture run identity";
  }
  if (capture.executions.size() > CaptureLimits{}.executions) {
    return diagnostic.emit() << "capture execution budget exceeded";
  }
  if (options.examples > kMaxFindingExamples) {
    return diagnostic.emit() << "finding example budget exceeded";
  }
  LdsRaceResult result;
  result.run_identity = capture.header.run_identity;
  result.suppress_uniform_store_collisions = options.suppress_uniform_store_collisions;
  result.original = capture.header.image.original;
  result.selection_profile = capture.header.image.selection_profile;
  for (const ImageEntryFacts &entry : capture.header.image.entries) {
    LdsRaceImageEntry row = {.key = entry.key,
                             .name = entry.binding.name,
                             .disposition = entry.disposition,
                             .no_probes_needed = entry.no_probes_needed};
    if (entry.selected) {
      // Image qualification requires a common options profile across selected entries.
      result.flat_policy = saved_flat_policy(entry.selected->options);
      row.observed_sites = static_cast<uint32_t>(entry.selected->sites.size());
      row.cell_selection = entry.selected->cell_selection;
      row.address_groups_per_site = entry.selected->address_groups_per_site;
      row.site_selection = entry.selected->site_selection;
      for (const ExcludedAccessSite &site : entry.selected->excluded_sites) {
        row.excluded_offsets.push_back(site.original_offset);
      }
      row.flat_exclusions = entry.selected->flat_exclusions;
      for (const SiteFacts &site : entry.selected->sites) {
        row.selected_offsets.push_back(site.original_offset);
        if (site.origin == AccessOrigin::GroupFlat) {
          row.flat_sites.push_back(site);
          result.has_group_flat = true;
        }
        if (site.uniform_store_proof == UniformStoreProof::BlockLocalBroadcast) {
          row.uniform_store_sites.push_back(site);
        }
        result.has_dual_ranges |= is_dual(site.lds_ranges.shape);
        result.has_transpose |= is_transpose(site.lds_ranges.shape);
      }
    }
    result.entries.push_back(std::move(row));
  }
  if (result.entries.size() == 1) {
    result.entry = result.entries.front().name;
  }
  result.execution_conditions = capture.header.execution_conditions;
  result.target = capture.header.image.target;
  result.wave_size = capture.header.image.wave_size;
  result.scope = selected_scope(capture.header.image);
  result.coverage_complete = !capture.executions.empty();
  std::map<uint32_t, uint32_t> generations;
  for (const CapturedExecution &execution : capture.executions) {
    const Manifest *manifest = selected_manifest(capture.header.image, execution.entry_key);
    if (manifest == nullptr || execution.serial != result.executions.size() + 1 ||
        execution.storage_generation <= generations[execution.storage_slot] ||
        execution.completion != completion_evidence(*mode) ||
        (manifest != nullptr &&
         execution.arguments.size() != manifest->entry.original_kernarg_bytes)) {
      return diagnostic.emit() << "invalid capture entry or execution identity";
    }
    generations[execution.storage_slot] = execution.storage_generation;
    LdsRaceExecutionResult analyzed = analyze_lds_race_execution(
        *manifest, execution, options.examples, options.suppress_uniform_store_collisions);
    analyzed.coverage_complete &=
        manifest->cell_selection == CellSelection{} && manifest->excluded_sites.empty() &&
        std::ranges::none_of(manifest->flat_exclusions, [](const FlatExclusion &site) {
          return site.reason != FlatExclusionReason::NonGroup;
        });
    analyzed.entry_key = execution.entry_key;
    analyzed.entry = manifest->entry.name;
    result.ordered_pairs += analyzed.ordered_pairs;
    result.cross_wave_pairs += analyzed.cross_wave_pairs;
    result.ordering_unresolved_pairs += analyzed.ordering_unresolved_pairs;
    result.collision_groups += analyzed.collision_groups;
    result.collision_lane_pairs += analyzed.collision_lane_pairs;
    result.suppressed_collision_groups += analyzed.suppressed_collision_groups;
    result.suppressed_collision_lane_pairs += analyzed.suppressed_collision_lane_pairs;
    result.coverage_complete &= analyzed.coverage_complete;
    result.executions.push_back(std::move(analyzed));
  }
  result.provided_entry_coverage_complete =
      result.coverage_complete &&
      std::ranges::all_of(capture.header.image.entries, [&](const ImageEntryFacts &entry) {
        if (entry.disposition == EntryDisposition::Native) {
          return entry.no_probes_needed.has_value();
        }
        return std::ranges::any_of(capture.executions, [&](const CapturedExecution &execution) {
          return execution.entry_key == entry.key;
        });
      });
  return result;
}

bool has_findings(const LdsRaceResult &result) {
  return result.cross_wave_pairs != 0 || result.collision_groups != 0;
}

} // namespace rocjitsu::consan
