// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/consan/capture.h"

namespace rocjitsu::consan {

inline constexpr uint32_t kMaxIntegrityIssueExamples = 128;

enum class LdsRaceOrdering { Unordered, Ordered, Unresolved };

enum class LdsRaceFindingKind { CrossWave, InstructionCollision };

struct LdsRaceParticipant {
  uint32_t wave = 0;
  uint32_t site = 0;
  uint32_t sequence = 0;
  uint64_t mask = 0;
  uint32_t offset = 0;
  uint32_t width = 0;
  uint64_t original_offset = 0;
  AccessKind access = AccessKind::Read;
  uint32_t phase = 0;
  uint32_t workgroup = 0;
  uint32_t range_id = 0;
  // For transpose reads, mask identifies physical request lanes and this
  // preserves the distinct guest EXEC at the instruction.
  std::optional<uint64_t> transpose_exec = std::nullopt;
  AccessOrigin origin = AccessOrigin::Native;
  FlatAssumption assumption = FlatAssumption::None;
  bool operator==(const LdsRaceParticipant &) const = default;
};

struct LdsRaceFinding {
  LdsRaceFindingKind kind = LdsRaceFindingKind::CrossWave;
  LdsRaceParticipant first;
  // A collision between two range ordinals carries a second participant.
  LdsRaceParticipant second;
  uint64_t lane_pairs = 0;
  LdsRaceOrdering ordering = LdsRaceOrdering::Unordered;
  bool operator==(const LdsRaceFinding &) const = default;
};

struct LdsRaceIntegrityIssue {
  // UINT32_MAX denotes an execution-wide issue or no particular site.
  uint32_t wave = UINT32_MAX;
  uint32_t site = UINT32_MAX;
  std::string reason;
  uint32_t workgroup = UINT32_MAX;
  bool operator==(const LdsRaceIntegrityIssue &) const = default;
};

struct PublicationOutcome {
  uint32_t wave;
  uint64_t site;
  uint64_t address;
  uint32_t old_value;
  uint32_t new_value;
  uint32_t preceding_sequence;
  bool operator==(const PublicationOutcome &) const = default;
};

struct LdsRaceExecutionResult {
  std::vector<PublicationOutcome> publication_outcomes = {};
  std::vector<uint64_t> possible_token_stores = {};
  bool publication_isolated = false;
  bool publication_modifiers_closed = false;
  bool publication_addend_proven = false;
  bool publication_outcomes_usable = false;
  PublicationRelease publication_release = PublicationRelease::Device;
  uint64_t serial = 0;
  EntryKey entry_key = 0;
  std::string entry = {};
  uint32_t workgroup_count = 1;
  uint32_t waves_per_workgroup = 0;
  WorkgroupSelection workgroup_selection{};
  std::vector<uint32_t> selected_workgroups{};
  std::vector<uint32_t> observed_workgroups{};
  // Addressable starting cells per local LDS instance. These bounds describe
  // the launch extent, independently of how many cells were actually touched.
  uint32_t lds_extent_bytes = 0;
  uint32_t addressable_cells = 0;
  uint32_t selected_addressable_cells = 0;
  bool tensor_element_sampling = false;
  uint64_t valid_observations = 0;
  uint64_t rejected_records = 0;
  // Legacy access-loss total: dropped representatives plus occurrences that
  // exceed the configured address-group quota (four by default). Saturated
  // counts are lower bounds.
  uint64_t lost_occurrences = 0;
  uint64_t dropped_representatives = 0;
  uint64_t synchronization_loss = 0;
  uint64_t address_group_exhaustion = 0;
  uint32_t counter_exhausted_waves = 0;
  // Qualified candidate pairs excluded by a complete workgroup certificate.
  uint64_t ordered_pairs = 0;
  uint64_t ordering_unresolved_pairs = 0;
  uint32_t required_barrier_waves = 0;
  uint32_t completed_barrier_waves = 0;
  // Confirmed unordered address-group pairs, then lane pairs.
  // Read/read pairs contribute to neither count.
  uint64_t cross_wave_pairs = 0;
  uint64_t cross_wave_lane_pairs = 0;
  // Suppressed groups are excluded from the finding totals below.
  uint64_t suppressed_collision_groups = 0;
  uint64_t suppressed_collision_lane_pairs = 0;
  // A write observation with multiple lanes sharing an address, or two
  // cross-range base groups reaching one address in a store, contributes a group.
  uint64_t collision_groups = 0;
  uint64_t collision_lane_pairs = 0;
  bool coverage_complete = true;
  // Unordered applies only to independently valid observations in the admitted
  // scope. Gaps never establish ordering for missing data.
  bool ordering_uncertain = false;
  uint64_t integrity_events = 0;
  // Bounded reasons include coverage loss; integrity_events counts only malformed evidence.
  std::vector<LdsRaceIntegrityIssue> issues;
  std::vector<LdsRaceFinding> cross_wave_examples;
  std::vector<LdsRaceFinding> collision_examples;
  std::vector<LdsRaceFinding> ordered_examples;
  std::vector<LdsRaceFinding> unresolved_examples;
  bool operator==(const LdsRaceExecutionResult &) const = default;
};

class LdsRaceImageEntry {
public:
  EntryKey key = 0;
  std::string name;
  EntryDisposition disposition = EntryDisposition::Native;
  std::optional<NoProbesNeededProof> no_probes_needed = {};
  uint32_t observed_sites = 0;
  uint32_t address_groups_per_site = kAddressGroupsPerSite;
  SiteSelection site_selection{};
  CellSelection cell_selection{};
  std::vector<uint64_t> selected_offsets{};
  std::vector<uint64_t> excluded_offsets{};
  std::vector<SiteFacts> flat_sites{};
  std::vector<SiteFacts> uniform_store_sites{};
  std::vector<FlatExclusion> flat_exclusions{};
  bool operator==(const LdsRaceImageEntry &) const = default;
};

struct LdsRaceResult {
  std::array<uint8_t, 16> run_identity{};
  ImageIdentity original;
  // Single-entry convenience; image entries are authoritative for multiple entries.
  std::string entry;
  std::vector<LdsRaceImageEntry> entries;
  Digest selection_profile{};
  uint32_t execution_conditions = 0;
  uint32_t target = 0;
  uint32_t wave_size = 0;
  // nullopt means the image mixes qualified LDS scopes; executions retain exact manifests.
  std::optional<ScopeKind> scope = ScopeKind::NativeLdsNoSynchronization;
  std::optional<FlatPolicy> flat_policy;
  bool has_group_flat = false;
  bool has_dual_ranges = false;
  bool has_transpose = false;
  // Totals over executions, using the same record-pair/group units as above.
  uint64_t ordered_pairs = 0;
  uint64_t cross_wave_pairs = 0;
  uint64_t ordering_unresolved_pairs = 0;
  // Suppressed groups are excluded from the finding totals below.
  uint64_t suppressed_collision_groups = 0;
  uint64_t suppressed_collision_lane_pairs = 0;
  uint64_t collision_groups = 0;
  uint64_t collision_lane_pairs = 0;
  bool suppress_uniform_store_collisions = false;
  bool coverage_complete = false;
  // Adds original entry inventory to selected-execution observation coverage.
  bool provided_entry_coverage_complete = false;
  std::vector<LdsRaceExecutionResult> executions;
  bool operator==(const LdsRaceResult &) const = default;
};

/// @brief Qualify native LDS rows and run both checks on shared access evidence.
/// @details The coordinator validates static facts, conditions and example budget.
/// Malformed local evidence produces gaps rather than discarding other findings.
/// See docs/consan.md#analysis-and-admission.
[[nodiscard]] LdsRaceExecutionResult
analyze_lds_race_execution(const Manifest &facts, const CapturedExecution &execution,
                           uint32_t examples, bool suppress_uniform_store_collisions = false);

/// @brief Render the concrete LDS result as deterministic JSON.
[[nodiscard]] std::string render_lds_race_analysis(const LdsRaceResult &result);

} // namespace rocjitsu::consan
