// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/consan/analysis/lds_race.h"
#include "rocjitsu/code/consan/encoding.h"
#include "rocjitsu/code/consan/target.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"

#include <algorithm>
#include <array>
#include <bit>
#include <map>
#include <optional>
#include <set>

namespace rocjitsu::consan {
namespace {

static_assert(kSyncCapacity <= 32, "Barrier witness masks must fit in uint32_t");

bool all_zero(std::span<const uint8_t> bytes) {
  return std::ranges::all_of(bytes, [](uint8_t value) { return value == 0; });
}

void issue(LdsRaceExecutionResult &result, uint32_t wave, uint32_t site, const char *reason,
           uint32_t workgroup = UINT32_MAX, bool integrity = true) {
  result.coverage_complete = false;
  result.ordering_uncertain = true;
  if (integrity) {
    ++result.integrity_events;
  }
  if (result.issues.size() < kMaxIntegrityIssueExamples) {
    result.issues.push_back({wave, site, reason, workgroup});
  }
}

struct Observation {
  LdsRaceParticipant participant;
  bool phase_valid = true;
  bool uniform_store = false;
  uint32_t lanes() const {
    return is_tensor_transfer(participant.origin) ? 1 : std::popcount(participant.mask);
  }
};

struct SiteGroup {
  std::vector<Observation> records;
  uint32_t sequence = 0;
  uint64_t occupied_slots = 0;
  uint64_t mask = 0;
  std::optional<uint64_t> transpose_exec;
  std::optional<uint64_t> selected_requests;
  std::set<uint32_t> offsets;
  bool ambiguous = false;
};

// A decoded barrier completion from one wave. read_wave validates its fields
// before retaining it. Ordering across waves additionally requires every
// participant to supply the same (group, occurrence) completion.
struct Completion {
  uint32_t group = 0;      // Index of the qualified static barrier group.
  uint32_t occurrence = 0; // One-based execution; must be 1 in the acyclic profile.
  // Wave-local access-sequence boundary: accesses at or below it precede the
  // completing wait, and accesses above it follow the wait.
  uint32_t sequence = 0;
  uint32_t phase = 0; // Number of completed barriers, including this one.
};

// Retained synchronization evidence for one wave. A missing or invalid journal
// entry does not discard other entries that can still prove ordering.
struct WaveEvidence {
  // Slot i retains completion ordinal i; empty means no validated entry.
  std::array<std::optional<Completion>, kSyncCapacity> journal;
  // The row and journal satisfy the final-phase, sync-loss, and completion checks.
  // This does not imply full access coverage or consistent access phases;
  // read_wave checks those separately for each retained observation.
  bool journal_complete = false;
  uint32_t final_phase = 0;
};

// Each retained group holds one pre-guest base shared by the lanes in its mask.
void expand_dual_group(const SiteGroup &group, const SiteFacts &site, bool coalesce,
                       CellSelection cells, uint32_t extent, uint32_t examples,
                       LdsRaceExecutionResult &result, std::vector<Observation> &observations) {
  const size_t first = observations.size();
  const LdsRangeRecipe &recipe = site.lds_ranges;
  const unsigned count = coalesce && recipe.offset0 == recipe.offset1 ? 1 : 2;
  for (const Observation &raw : group.records) {
    const LdsRaceParticipant &base = raw.participant;
    bool out_of_bounds = false;
    for (unsigned ordinal = 0; ordinal < count; ++ordinal) {
      const uint64_t start = uint64_t{base.offset} + recipe.byte_offset(ordinal, site.width);
      if (!cells.selects(start)) {
        continue;
      }
      if (start > extent || site.width > extent - start) {
        out_of_bounds = true;
        continue;
      }
      Observation access = raw;
      access.participant.offset = static_cast<uint32_t>(start);
      access.participant.range_id = ordinal;
      // Two different address groups in this occurrence can write the same
      // bytes through different ordinals. Their validated lane masks are disjoint.
      if (site.access == AccessKind::Write) {
        for (const Observation &other : std::span(observations).subspan(first)) {
          if (other.participant.offset != start || other.participant.mask == base.mask) {
            continue;
          }
          const uint64_t pairs = uint64_t{other.lanes()} * raw.lanes();
          ++result.collision_groups;
          result.collision_lane_pairs += pairs;
          if (result.collision_examples.size() < examples) {
            result.collision_examples.push_back({LdsRaceFindingKind::InstructionCollision,
                                                 other.participant, access.participant, pairs});
          }
        }
      }
      observations.push_back(access);
    }
    if (out_of_bounds) {
      ++result.rejected_records;
      issue(result, base.wave, base.site, "invalid_or_out_of_bounds_effective_range",
            base.workgroup);
    }
  }
}

void read_publication_outcome(const Manifest &facts, std::span<const uint8_t> row,
                              uint32_t final_sequence, uint32_t wave, uint32_t workgroup,
                              std::span<const Observation> observations,
                              LdsRaceExecutionResult &result) {
  if (!facts.publication) {
    return;
  }
  const std::span<const uint8_t> record = row.last(kPublicationBytes);
  if (all_zero(record)) {
    issue(result, wave, UINT32_MAX, "missing_publication_outcome", workgroup, false);
    return;
  }
  const uint32_t commit = *wire::read_u32(record, wire::kPublicationCommit);
  if (commit == wire::kPublicationOverflow) {
    issue(result, wave, UINT32_MAX, "publication_occurrence_overflow", workgroup, false);
    return;
  }
  const uint64_t address = *wire::read_u64(record, wire::kPublicationAddress);
  const uint32_t old = *wire::read_u32(record, wire::kPublicationOld);
  const uint32_t next = *wire::read_u32(record, wire::kPublicationNew);
  const uint32_t sequence = *wire::read_u32(record, wire::kPublicationSequence);
  if (commit != wire::kPublicationRecorded || wire::read_u32(record, wire::kPublicationMask) != 1 ||
      !address || address % 4 || wire::read_u32(record, wire::kPublicationOccurrence) != 1 ||
      next != old + 1 || sequence > final_sequence) {
    issue(result, wave, UINT32_MAX, "invalid_publication_outcome", workgroup);
    return;
  }

  const uint64_t atomic_offset = facts.publication->atomic_offset;
  // The probe snapshots the wave's access counter after the atomic. A
  // contradiction invalidates that snapshot and leaves the LDS records usable.
  for (const Observation &observation : observations) {
    const LdsRaceParticipant &access = observation.participant;
    if ((access.original_offset < atomic_offset) != (access.sequence <= sequence)) {
      issue(result, wave, access.site, "publication_sequence_contradicts_access", workgroup);
      return;
    }
  }
  result.publication_outcomes.push_back({.wave = wave,
                                         .site = atomic_offset,
                                         .address = address,
                                         .old_value = old,
                                         .new_value = next,
                                         .preceding_sequence = sequence});
}

void read_wave(const Manifest &facts, const CapturedExecution &execution,
               const LaunchLayout &layout, uint32_t row_index, uint32_t examples,
               LdsRaceExecutionResult &result, std::vector<Observation> &observations,
               std::vector<WaveEvidence> &completions) {
  const uint32_t wave = row_index % layout.waves_per_workgroup;
  const uint32_t workgroup = row_index / layout.waves_per_workgroup;
  const std::span<const uint8_t> row =
      std::span(execution.report)
          .subspan(kReportHeaderBytes + row_index * layout.row_stride, layout.row_stride);
  const bool repeated = facts.scope == ScopeKind::NativeLdsWorkgroupBarrierLoop;
  const size_t first_observation = observations.size();
  const uint32_t sync_loss = *wire::read_u32(row, wire::kRowSyncLoss);
  const uint32_t address_loss = *wire::read_u32(row, wire::kRowAddressLoss);
  const uint32_t exhausted = *wire::read_u32(row, wire::kRowCounterExhausted);
  const uint32_t status = *wire::read_u32(row, wire::kRowStatus);
  const uint32_t loss = *wire::read_u32(row, wire::kRowLoss);
  const uint32_t final = *wire::read_u32(row, wire::kRowFinalSequence);
  const uint32_t tensor_status = *wire::read_u32(row, wire::kRowTensorStatus);
  const bool tensor_entry = std::ranges::any_of(
      facts.sites, [](const SiteFacts &site) { return is_tensor_transfer(site.origin); });
  const uint32_t reserved = wire::kRowReservedBegin + (tensor_entry ? 4 : 0);
  constexpr uint32_t kCompletedRowStatus = wire::kRowEntered | wire::kRowExited;
  if (wire::read_u64(row, wire::kRowSerial) != execution.serial ||
      wire::read_u32(row, wire::kRowEntry) != facts.entry.id ||
      wire::read_u32(row, wire::kRowWave) != wave ||
      wire::read_u32(row, wire::kRowWorkgroupX) != workgroup ||
      (status != kCompletedRowStatus && status != (kCompletedRowStatus | wire::kRowExhausted)) ||
      (tensor_status &
       ~(wire::kTensorSampled | wire::kTensorUnsupportedLayout | wire::kTensorOutOfBounds)) ||
      !all_zero(row.subspan(reserved, kRowHeaderBytes - reserved)) ||
      (!repeated && (final > facts.sites.size() || loss > final || address_loss || exhausted)) ||
      exhausted > 1 || address_loss > loss ||
      (((status & wire::kRowExhausted) != 0) != (loss > 0 || sync_loss > 0 || exhausted > 0))) {
    issue(result, wave, UINT32_MAX, "invalid_row_identity_status_or_sequence", workgroup);
    return;
  }
  const uint32_t final_phase = *wire::read_u32(row, wire::kRowFinalPhase);
  if (!facts.workgroup_selection.selects(execution.serial, workgroup)) {
    // Entry and exit still publish actual wave identities. No access or
    // completion may advance counters or occupy a slot in this workgroup.
    if (tensor_status || loss || final || final_phase || sync_loss || address_loss || exhausted ||
        !all_zero(row.subspan(kRowHeaderBytes, row.size() - kRowHeaderBytes -
                                                   (facts.publication ? kPublicationBytes : 0)))) {
      issue(result, wave, UINT32_MAX, "unexpected_unselected_workgroup_evidence", workgroup);
    }
    read_publication_outcome(facts, row, final, wave, workgroup, {}, result);
    return;
  }
  if (tensor_status & wire::kTensorSampled) {
    result.tensor_element_sampling = true;
    result.coverage_complete = false;
  }
  if (tensor_status & wire::kTensorUnsupportedLayout) {
    issue(result, wave, UINT32_MAX, "tensor_unsupported_descriptor_layout", workgroup, false);
  }
  if (tensor_status & wire::kTensorOutOfBounds) {
    issue(result, wave, UINT32_MAX, "tensor_lds_extent_out_of_bounds", workgroup, false);
  }
  WaveEvidence &evidence = completions[row_index];
  evidence.final_phase = final_phase;
  // Without counter exhaustion a loop must finish a whole barrier cycle and
  // account for completions beyond the journal. Two groups over 20 iterations
  // give final_phase=40: sixteen retained completions and sync_loss=24 per wave.
  const bool valid_final = repeated ? (exhausted || final_phase % facts.barriers.size() == 0)
                                    : final_phase == facts.barriers.size();
  const bool valid_loss =
      !repeated || exhausted || sync_loss == final_phase - std::min(final_phase, kSyncCapacity);
  evidence.journal_complete = !exhausted && sync_loss == 0 && valid_final && valid_loss;
  result.synchronization_loss += sync_loss;
  result.address_group_exhaustion += repeated ? address_loss : loss;
  result.dropped_representatives += repeated ? loss - address_loss : 0;
  result.counter_exhausted_waves += exhausted;
  if (!valid_final || !valid_loss) {
    issue(result, wave, UINT32_MAX, "invalid_final_barrier_phase_or_loss", workgroup);
  }
  if (sync_loss) {
    issue(result, wave, UINT32_MAX, "synchronization_journal_exhausted", workgroup, false);
  }
  if (exhausted) {
    issue(result, wave, UINT32_MAX, "counter_exhausted", workgroup, false);
  }
  if (!facts.barriers.empty()) {
    uint32_t previous_sequence = 0;
    for (uint32_t slot = 0; slot < kSyncCapacity; ++slot) {
      const std::span<const uint8_t> record = row.subspan(
          sync_offset(facts.sites.size(), facts.address_groups_per_site) + slot * kSyncRecordBytes,
          kSyncRecordBytes);
      if (slot >= (repeated ? final_phase : facts.barriers.size())) {
        if (!all_zero(record)) {
          evidence.journal_complete = false;
          issue(result, wave, UINT32_MAX, "unexpected_barrier_completion", workgroup);
        }
        continue;
      }
      const Completion completion = {.group = *wire::read_u32(record, wire::kSyncGroup),
                                     .occurrence = *wire::read_u32(record, wire::kSyncOccurrence),
                                     .sequence = *wire::read_u32(record, wire::kSyncSequence),
                                     .phase = *wire::read_u32(record, wire::kSyncPhase)};
      // With two loop groups, slots 0, 1, 2 are (B0,1), (B1,1), (B0,2).
      // Check that identity against the ordinal before matching it across waves.
      if (wire::read_u32(record, wire::kSyncCommit) != wire::kBarrierCompleted ||
          completion.group != (repeated ? slot % facts.barriers.size() : slot) ||
          completion.occurrence != (repeated ? slot / facts.barriers.size() + 1 : 1) ||
          completion.phase != slot + 1 || completion.phase > final_phase ||
          completion.sequence > final || completion.sequence < previous_sequence ||
          wire::read_u32(record, wire::kSyncParticipants) != layout.waves_per_workgroup ||
          !all_zero(record.subspan(wire::kSyncReservedBegin))) {
        evidence.journal_complete = false;
        issue(result, wave, UINT32_MAX, "missing_or_invalid_barrier_completion", workgroup);
        continue;
      }
      previous_sequence = completion.sequence;
      evidence.journal[slot] = completion;
    }
  }
  result.lost_occurrences += loss;
  if (loss != 0) {
    issue(result, wave, UINT32_MAX, "range_reservation_exhausted", workgroup, false);
  }
  using Operation = std::pair<uint32_t, uint32_t>;
  std::map<Operation, SiteGroup> groups;
  std::set<uint32_t> sites_with_unattributed_records;
  const uint32_t lanes =
      std::min(facts.wave_size, execution.dimensions.workgroup[0] - wave * facts.wave_size);
  const uint64_t active_mask = lanes == 64 ? UINT64_MAX : (uint64_t{1} << lanes) - 1;
  // Transpose records identify physical LDS request lanes, including those
  // beyond the logical workitems in a short CDNA5 wave.
  const uint64_t physical_mask = facts.wave_size == 64 ? UINT64_MAX : UINT32_MAX;
  for (const SiteFacts &site : facts.sites) {
    const bool transpose = is_transpose(site.lds_ranges.shape);
    const bool tensor = is_tensor_transfer(site.origin);
    const uint64_t request_mask = transpose || tensor ? physical_mask : active_mask;
    const bool sampled_transpose = transpose && facts.cell_selection != CellSelection{};
    const uint32_t reserved_begin = sampled_transpose ? wire::kRecordSelectedRequestMask + 8
                                    : transpose       ? wire::kRecordAnchorExec + 8
                                                      : wire::kRecordReservedBegin;
    bool vacant = false;
    for (uint32_t address_group = 0; address_group < facts.address_groups_per_site;
         ++address_group) {
      const std::span<const uint8_t> record =
          row.subspan(kRowHeaderBytes + (site.first_slot + address_group) * kAccessRecordBytes,
                      kAccessRecordBytes);
      if (all_zero(record)) {
        vacant = true;
        continue;
      }
      const uint32_t commit = *wire::read_u32(record, wire::kRecordCommit);
      const uint32_t sequence = *wire::read_u32(record, wire::kRecordSequence);
      const uint32_t offset = *wire::read_u32(record, wire::kRecordLdsOffset);
      const uint32_t width = *wire::read_u32(record, wire::kRecordWidth);
      const uint64_t mask = *wire::read_u64(record, wire::kRecordGuestMask);
      const uint32_t flags = *wire::read_u32(record, wire::kRecordFlags);
      const bool identified =
          commit == wire::kAccessCommitted &&
          wire::read_u32(record, wire::kRecordAnalysis) == uint32_t(site.analysis) &&
          wire::read_u32(record, wire::kRecordKind) == uint32_t(site.record) &&
          wire::read_u32(record, wire::kRecordSite) == site.id &&
          wire::read_u32(record, wire::kRecordRange) == 0 && sequence != 0 && sequence <= final;
      // A damaged occupied slot still precludes proving a single group. In a
      // loop only a committed identity can assign the damage to one occurrence.
      SiteGroup &group = groups[{site.id, repeated ? sequence : 0}];
      group.occupied_slots |= uint64_t{1} << address_group;
      if (repeated && !identified) {
        sites_with_unattributed_records.insert(site.id);
      }
      const bool valid_width = tensor ? (tensor_status & wire::kTensorSampled) &&
                                            (width == 1 || width == 2 || width == 4 || width == 8)
                                      : width == site.width;
      if (!identified || !valid_width || mask == 0 || (mask & ~request_mask) != 0 ||
          !all_zero(record.subspan(reserved_begin))) {
        ++result.rejected_records;
        issue(result, wave, site.id, "invalid_record_commit_identity_mask_or_sequence", workgroup);
        continue;
      }
      const uint32_t mask_kind = tensor      ? wire::kTensorSampleMask
                                 : transpose ? wire::kExactTransposeRequestMask
                                             : wire::kExactGuestMask;
      if (flags != mask_kind || offset > execution.group_bytes ||
          width > execution.group_bytes - offset) {
        ++result.rejected_records;
        issue(result, wave, site.id, "invalid_or_out_of_bounds_effective_range", workgroup);
        continue;
      }
      const uint64_t base = offset;
      if (!facts.cell_selection.selects(base + site.lds_ranges.byte_offset(0, width)) &&
          !facts.cell_selection.selects(base + site.lds_ranges.byte_offset(1, width))) {
        ++result.rejected_records;
        issue(result, wave, site.id, "record_for_unselected_cell", workgroup);
        continue;
      }
      if (transpose) {
        const uint64_t anchor_exec = *wire::read_u64(record, wire::kRecordAnchorExec);
        if (group.transpose_exec && *group.transpose_exec != anchor_exec) {
          group.ambiguous = true;
        }
        group.transpose_exec = anchor_exec;
        const uint64_t requests = sampled_transpose
                                      ? *wire::read_u64(record, wire::kRecordSelectedRequestMask)
                                      : physical_mask;
        if ((requests & ~physical_mask) || (mask & ~requests) ||
            (group.selected_requests && *group.selected_requests != requests)) {
          group.ambiguous = true;
        }
        group.selected_requests = requests;
        if (facts.wave_size == 64 && anchor_exec != physical_mask) {
          ++result.rejected_records;
          issue(result, wave, site.id, "partial_exec_lds_transpose", workgroup);
          continue;
        }
        if (anchor_exec & ~physical_mask) {
          ++result.rejected_records;
          issue(result, wave, site.id, "invalid_transpose_anchor_exec", workgroup);
          continue;
        }
      }
      // The qualified three-dword profile conservatively requires 16-byte alignment.
      // Without the launch alignment mode we can only trust mode-independent addresses.
      const uint32_t alignment = width == 12 ? 16 : width;
      if (!tensor && (offset % alignment) != 0) {
        ++result.rejected_records;
        issue(result, wave, site.id, "unaligned_lds_alignment_mode_unavailable", workgroup);
        continue;
      }
      if (vacant && !repeated) {
        issue(result, wave, site.id, "record_after_vacant_reservation", workgroup);
      }
      if (repeated && (std::countr_zero(mask) % facts.address_groups_per_site) != address_group) {
        ++result.rejected_records;
        issue(result, wave, site.id, "invalid_first_publisher_lane_bank", workgroup);
        continue;
      }
      if ((group.sequence != 0 && group.sequence != sequence) || (group.mask & mask) != 0 ||
          !group.offsets.insert(offset).second) {
        group.ambiguous = true;
      }
      group.sequence = sequence;
      group.mask |= mask;
      const uint32_t phase = *wire::read_u32(record, wire::kRecordPhase);
      const uint32_t expected_phase = static_cast<uint32_t>(
          std::ranges::count_if(facts.barriers, [&](const BarrierFacts &barrier) {
            return barrier.original_wait < site.original_offset;
          }));
      // Repetition changes the occurrence, not the site's position within the
      // qualified barrier cycle. Before/after-loop sites both have residue zero,
      // including a zero-iteration exit; interior sites have a fixed nonzero rank.
      const bool static_phase_valid =
          repeated ? (phase % facts.barriers.size() == expected_phase % facts.barriers.size() &&
                      // A loop-prefix access must still complete this iteration;
                      // a suffix has completed at least one, unless bypassed.
                      (expected_phase != 0 || phase == 0 || phase < final_phase) &&
                      (expected_phase != facts.barriers.size() || phase != 0 || final_phase == 0))
                   : phase == expected_phase;
      // The producer can retain a late access after the phase counter reaches
      // its limit, including the last exact increment before exhaustion is set.
      // Its position is unknown; saturation alone is not malformed evidence.
      const bool saturated_phase = repeated && phase == UINT32_MAX;
      const bool phase_consistent =
          phase <= final_phase && (static_phase_valid || (saturated_phase && exhausted));
      const bool phase_valid = phase_consistent && !saturated_phase;
      if (!phase_consistent) {
        issue(result, wave, site.id, "access_phase_contradicts_qualified_program", workgroup);
      }
      group.records.push_back(
          {{wave, site.id, sequence, mask, offset, width, site.original_offset, site.access, phase,
            workgroup, 0, group.transpose_exec, site.origin, site.assumption},
           phase_valid});
    }
  }
  std::map<uint32_t, std::vector<Operation>> occurrences;
  for (const auto &[site, group] : groups) {
    if (!group.records.empty()) {
      occurrences[group.sequence].push_back(site);
    }
  }
  for (const auto &[sequence, sites] : occurrences) {
    (void)sequence;
    if (sites.size() > 1) {
      for (const Operation &site : sites) {
        groups[site].ambiguous = true;
      }
    }
  }
  // Acyclic profiles retain increasing original instruction order. Repeated
  // operations are instead grouped by (site, dynamic sequence).
  std::map<Operation, SiteGroup>::iterator previous = groups.end();
  for (std::map<Operation, SiteGroup>::iterator it = groups.begin(); it != groups.end(); ++it) {
    if (it->second.records.empty()) {
      continue;
    }
    if (!repeated && previous != groups.end() && previous->second.sequence >= it->second.sequence) {
      previous->second.ambiguous = true;
      it->second.ambiguous = true;
    }
    previous = it;
  }
  // final counts active instructions; occurrences counts retained sequences.
  // Every wholly unrepresented instruction needs a loss event, but a partially
  // retained instruction can also lose a group: final=1, retained=1, loss=1.
  // Thus missing occurrences are bounded by loss, not necessarily equal to it.
  if (occurrences.size() > final || final - occurrences.size() > (repeated ? loss : 0)) {
    issue(result, wave, UINT32_MAX, "missing_observed_occurrence", workgroup);
  }
  for (const auto &[site, group] : groups) {
    if (!group.records.empty() && group.selected_requests &&
        group.mask != *group.selected_requests &&
        (loss == 0 || (!repeated && group.records.size() < facts.address_groups_per_site))) {
      result.rejected_records += group.records.size();
      issue(result, wave, site.first, "incomplete_transpose_request_mask", workgroup);
    } else if (group.ambiguous ||
               std::ranges::any_of(group.records, [&](const Observation &record) {
                 return record.participant.phase != group.records.front().participant.phase ||
                        record.participant.width != group.records.front().participant.width;
               })) {
      result.rejected_records += group.records.size();
      issue(result, wave, site.first, "ambiguous_instruction_group_ownership", workgroup);
    } else if (is_dual(facts.sites[site.first].lds_ranges.shape)) {
      const bool coalesce =
          isa_properties(target_profile(facts.target)->arch).coincident_ds_ignores_data1;
      expand_dual_group(group, facts.sites[site.first], coalesce, facts.cell_selection,
                        execution.group_bytes, examples, result, observations);
    } else {
      if (facts.sites[site.first].uniform_store_proof == UniformStoreProof::BlockLocalBroadcast &&
          !group.records.empty()) {
        // Acyclic probes allocate sequential slots starting at zero. A loop
        // occurrence can instead occupy any one lane-selected bank.
        const bool one_slot =
            repeated ? std::has_single_bit(group.occupied_slots) : group.occupied_slots == 1;
        if (one_slot && !sites_with_unattributed_records.contains(site.first)) {
          observations.push_back(group.records.front());
          observations.back().uniform_store = true;
          continue;
        }
        if (group.records.size() > 1) {
          issue(result, wave, site.first, "observed_addresses_contradict_uniform_store_proof",
                workgroup);
        }
      }
      observations.insert(observations.end(), group.records.begin(), group.records.end());
    }
  }
  // Validate every retained endpoint, including disjoint and Read/Read accesses.
  // A boundary contradiction is an integrity issue even without a candidate pair.
  const std::span<Observation> wave_observations =
      std::span(observations).subspan(first_observation);
  bool consistent = true;
  for (Observation &observation : wave_observations) {
    if (!observation.phase_valid) {
      consistent = false;
      continue;
    }
    const LdsRaceParticipant &access = observation.participant;
    for (const std::optional<Completion> &completion : evidence.journal) {
      // A completion's sequence counts accesses already observed by this wave.
      // A post-B0 access with phase=1, sequence=1 needs B0's boundary sequence=0;
      // boundary sequence=1 would instead place that same access before B0.
      if (completion &&
          (access.phase < completion->phase) != (access.sequence <= completion->sequence)) {
        // No boundary can certify this endpoint's position until its phase and
        // sequence agree. Its independently checked range/mask remain usable.
        observation.phase_valid = false;
        consistent = false;
        issue(result, wave, access.site, "access_sequence_contradicts_barrier_phase", workgroup);
      }
    }
  }
  if (!facts.barriers.empty() && evidence.journal_complete && consistent) {
    ++result.completed_barrier_waves;
  }
  read_publication_outcome(facts, row, final, wave, workgroup, wave_observations, result);
}

struct Bucket {
  // Separate by role to skip whole groups of Read/Read and Atomic/Atomic pairs.
  struct Wave {
    std::vector<const Observation *> reads, writes, atomics;
  };
  std::map<uint32_t, Wave> waves;
};

bool close_publication_modifiers(const Manifest &facts, const CapturedExecution &execution,
                                 const LdsRaceExecutionResult &result) {
  const PublicationFacts &pub = *facts.publication;
  if (!result.publication_outcomes_usable || !result.publication_isolated ||
      result.publication_outcomes.size() != 2 || result.publication_outcomes[0].wave != 0 ||
      result.publication_outcomes[1].wave != 1) {
    return false;
  }
  if (pub.possible_stores.empty()) {
    return true;
  }
  const std::optional<uint64_t> base = wire::read_u64(execution.arguments, pub.store_base_argument);
  if (!pub.store_extent || !base || !*base || *base > UINT64_MAX - pub.store_extent) {
    return false;
  }
  return std::ranges::all_of(result.publication_outcomes, [&](const PublicationOutcome &rmw) {
    return rmw.address >= *base + pub.store_extent ||
           (rmw.address < *base && *base - rmw.address >= 4);
  });
}

// Where one LDS access lies relative to validated workgroup barrier witnesses.
// Each mask bit identifies a journal slot. before and after describe the access
// relative to that slot's barrier, as in this two-barrier example:
//
//   B0 (slot 0) ---> access A ---> B1 (slot 1)
//   A.after  = 0b01: A follows B0.
//   A.before = 0b10: A precedes B1.
//
// A shared bit in A.before and B.after proves A -> barrier -> B. Each bit
// requires matching (group, occurrence) completions from every required wave;
// unequal access phases alone cannot supply it. The masks must remain wide
// enough for all kSyncCapacity journal slots (currently 16).
class Position {
public:
  uint32_t before = 0, after = 0;
  // Whether both boundaries close this endpoint's interval. Valid no-sync
  // endpoints need no journal; barrier scopes require the adjacent witnesses.
  bool interval_complete = false;
  uint32_t phase = 0;
  bool publication_closed = false;
  auto operator<=>(const Position &) const = default;
};

Position position(const Observation &observation, const Manifest &facts,
                  std::span<const WaveEvidence> evidence, uint32_t complete_witnesses,
                  bool complete_exit, const LdsRaceExecutionResult &execution) {
  Position result;
  if (!observation.phase_valid) {
    return result;
  }
  // Qualification rules out synchronization throughout this scope. Once the
  // endpoint is valid, no other wave's exit or journal is needed to prove that
  // it is unordered with another valid endpoint in the same workgroup.
  if (facts.publication) {
    // All edges in this profile go forward. A single publication can only order
    // opposite sides of the RMW. Same-side pairs still have a closed interval.
    result.interval_complete = true;
    result.phase = observation.participant.original_offset > facts.publication->atomic_offset;
    if (complete_exit && execution.publication_modifiers_closed &&
        execution.publication_addend_proven) {
      const LdsRaceParticipant &access = observation.participant;
      const PublicationOutcome &event = execution.publication_outcomes[access.wave];
      const PublicationOutcome &peer = execution.publication_outcomes[1 - access.wave];
      const bool before = result.phase == 0;
      if (access.mask == 1 && before == (access.sequence <= event.preceding_sequence) &&
          ((before && access.access == AccessKind::Write) ||
           (!before && access.access == AccessKind::Read)) &&
          std::min(event.old_value, peer.old_value) == 0 &&
          std::max(event.old_value, peer.old_value) == 1) {
        const bool same_token = event.address == peer.address;
        const PublicationRelease release = facts.publication->release;
        result.publication_closed = !same_token || release != PublicationRelease::Unknown;
        if (same_token && release == PublicationRelease::Device) {
          result.before = before && event.old_value == 0;
          result.after = !before && event.old_value == 1;
        }
      }
    }
    return result;
  }
  if (facts.scope == ScopeKind::NativeLdsNoSynchronization) {
    result.interval_complete = true;
    return result;
  }
  const LdsRaceParticipant &access = observation.participant;
  for (uint32_t slot = 0; slot < kSyncCapacity; ++slot) {
    if ((complete_witnesses & (1u << slot)) == 0) {
      continue;
    }
    const Completion &completion = *evidence[access.wave].journal[slot];
    // read_wave already validated this endpoint against every retained boundary.
    const bool before = access.phase < completion.phase;
    (before ? result.before : result.after) |= 1u << slot;
  }
  // An Unordered proof closes the endpoints' own interval. Later journal loss
  // cannot revoke it. Entry is the first lower bound; a validated complete exit
  // may close the final interval. Every other bound needs an actual common
  // (group, occurrence) witness and a consistent endpoint sequence.
  // Phase 1 between B0 (slot 0) and B1 (slot 1) needs after bit 0 and before
  // bit 1. A missing later B2 does not open this interval; either missing
  // adjacent boundary does.
  const bool lower = access.phase == 0 || (access.phase <= kSyncCapacity &&
                                           (result.after & (1u << (access.phase - 1))) != 0);
  const bool upper =
      (access.phase < kSyncCapacity && (result.before & (1u << access.phase)) != 0) ||
      (complete_exit && access.phase == evidence.front().final_phase);
  result.interval_complete = lower && upper;
  // Only closed intervals need distinct phase keys. Truncated observations can
  // have arbitrarily many phases; splitting their identical proof states would
  // turn aggregate counting back into quadratic candidate enumeration.
  if (result.interval_complete) {
    result.phase = access.phase;
  }
  return result;
}

LdsRaceOrdering ordering(const Position &first, const Position &second) {
  // first and second identify candidate accesses, not their execution order.
  // A shared bit proves first -> barrier -> second; the other intersection
  // proves the reverse. With B0 in bit 0, first.before=0b1 and second.after=0b1
  // intersect at B0, establishing an ordering even if unrelated evidence is lost.
  if ((first.before & second.after) || (second.before & first.after)) {
    return LdsRaceOrdering::Ordered;
  }
  // With B0 as the only witness, two accesses before it both have before=0b1,
  // after=0b0, so neither intersection orders them. Unordered requires both
  // endpoints in the same closed interval (same phase); missing or contradictory
  // required boundaries leave the candidate Unresolved.
  return first.interval_complete && second.interval_complete &&
                 (first.phase == second.phase ||
                  (first.publication_closed && second.publication_closed))
             ? LdsRaceOrdering::Unordered
             : LdsRaceOrdering::Unresolved;
}

std::vector<LdsRaceFinding> &examples_for(LdsRaceExecutionResult &result, LdsRaceOrdering order) {
  if (order == LdsRaceOrdering::Ordered) {
    return result.ordered_examples;
  }
  if (order == LdsRaceOrdering::Unresolved) {
    return result.unresolved_examples;
  }
  return result.cross_wave_examples;
}

// Return whether an otherwise valid pair straddles the qualified publication.
bool compare(const std::vector<const Observation *> &first,
             const std::vector<const Observation *> &second, uint32_t examples,
             const Manifest &facts, std::span<const WaveEvidence> evidence,
             uint32_t complete_witnesses, bool complete_exit, LdsRaceExecutionResult &result) {
  if (first.empty() || second.empty()) {
    return false;
  }
  // The caller has selected conflicting ranges and distinct waves. Equal
  // Positions then have identical ordering against another group, so products
  // of group sizes and lane totals count pairs exactly (e.g. 3 * 2 = 6 pairs).
  // Only bounded examples below need individual identities.
  struct OrderingGroup {
    uint64_t count = 0, lanes = 0;
    std::vector<size_t> indices;
  };
  std::map<Position, OrderingGroup> first_groups, second_groups;
  for (const Observation *observation : first) {
    OrderingGroup &group = first_groups[position(*observation, facts, evidence, complete_witnesses,
                                                 complete_exit, result)];
    ++group.count;
    group.lanes += observation->lanes();
  }
  for (size_t index = 0; index < second.size(); ++index) {
    OrderingGroup &group = second_groups[position(*second[index], facts, evidence,
                                                  complete_witnesses, complete_exit, result)];
    ++group.count;
    group.lanes += second[index]->lanes();
    group.indices.push_back(index);
  }
  bool publication_gap = false;
  for (const auto &[left, left_group] : first_groups) {
    for (const auto &[right, right_group] : second_groups) {
      const uint64_t pairs = left_group.count * right_group.count;
      switch (ordering(left, right)) {
      case LdsRaceOrdering::Ordered:
        result.ordered_pairs += pairs;
        break;
      case LdsRaceOrdering::Unordered:
        result.cross_wave_pairs += pairs;
        result.cross_wave_lane_pairs += left_group.lanes * right_group.lanes;
        break;
      case LdsRaceOrdering::Unresolved:
        if (facts.publication && left.interval_complete && right.interval_complete) {
          publication_gap = true;
        }
        result.ordering_unresolved_pairs += pairs;
        result.coverage_complete = false;
        result.ordering_uncertain = true;
        break;
      }
    }
  }
  // Merge group indices so bounded examples preserve the canonical pair order.
  for (const Observation *left : first) {
    if (result.ordered_examples.size() >= examples &&
        result.cross_wave_examples.size() >= examples &&
        result.unresolved_examples.size() >= examples) {
      break;
    }
    const Position left_position =
        position(*left, facts, evidence, complete_witnesses, complete_exit, result);
    std::map<Position, size_t> cursors;
    for (;;) {
      size_t next = second.size();
      Position selected;
      for (const auto &[right_position, group] : second_groups) {
        const size_t cursor = cursors[right_position];
        if (examples_for(result, ordering(left_position, right_position)).size() < examples &&
            cursor < group.indices.size() && group.indices[cursor] < next) {
          next = group.indices[cursor];
          selected = right_position;
        }
      }
      if (next == second.size()) {
        break;
      }
      const LdsRaceOrdering order = ordering(left_position, selected);
      examples_for(result, order)
          .push_back({LdsRaceFindingKind::CrossWave, left->participant, second[next]->participant,
                      uint64_t{left->lanes()} * second[next]->lanes(), order});
      ++cursors[selected];
    }
  }
  return publication_gap;
}

} // namespace

LdsRaceExecutionResult analyze_lds_race_execution(const Manifest &facts,
                                                  const CapturedExecution &execution,
                                                  uint32_t examples,
                                                  bool suppress_uniform_store_collisions) {
  LdsRaceExecutionResult result = {.serial = execution.serial,
                                   .workgroup_selection = facts.workgroup_selection,
                                   .issues = {},
                                   .cross_wave_examples = {},
                                   .collision_examples = {},
                                   .ordered_examples = {},
                                   .unresolved_examples = {}};
  if (facts.publication) {
    result.possible_token_stores = facts.publication->possible_stores;
  }
  if (facts.scope == ScopeKind::ExecutionTrace) {
    issue(result, UINT32_MAX, UINT32_MAX, "LDS analysis requires LDS scope");
    return result;
  }
  const FailureOr<LaunchLayout> layout =
      plan_launch(facts, execution.dimensions, execution.group_bytes, execution.private_bytes);
  if (layout.succeeded()) {
    result.lds_extent_bytes = layout.value().group_bytes;
    result.addressable_cells = result.lds_extent_bytes / 4 + (result.lds_extent_bytes % 4 != 0);
    if (facts.cell_selection.offset < result.addressable_cells) {
      result.selected_addressable_cells =
          1 + (result.addressable_cells - 1 - facts.cell_selection.offset) /
                  facts.cell_selection.stride;
    }
  }
  const std::span<const uint8_t> report = std::span(execution.report);
  if (layout.failed() || report.size() != layout.value().report_bytes ||
      wire::read_u64(report, wire::kReportSerial) != execution.serial ||
      wire::read_u32(report, wire::kReportEntry) != facts.entry.id ||
      wire::read_u32(report, wire::kReportRows) != layout.value().wave_count ||
      wire::read_u32(report, wire::kReportRowStride) != layout.value().row_stride ||
      wire::read_u32(report, wire::kReportSites) != facts.sites.size() ||
      !all_zero(report.subspan(wire::kReportReservedBegin,
                               kReportHeaderBytes - wire::kReportReservedBegin))) {
    issue(result, UINT32_MAX, UINT32_MAX, "invalid_report_parent_or_extent");
    return result;
  }
  std::vector<Observation> observations;
  std::vector<WaveEvidence> completions(layout.value().wave_count);
  for (uint32_t x = 0; x < layout.value().workgroup_count; ++x) {
    if (facts.workgroup_selection.selects(execution.serial, x)) {
      result.selected_workgroups.push_back(x);
    }
  }
  result.coverage_complete = result.selected_workgroups.size() == layout.value().workgroup_count;
  if (!facts.barriers.empty()) {
    result.required_barrier_waves =
        result.selected_workgroups.size() * layout.value().waves_per_workgroup;
  }
  for (uint32_t wave = 0; wave < layout.value().wave_count; ++wave) {
    read_wave(facts, execution, layout.value(), wave, examples, result, observations, completions);
  }
  if (facts.publication) {
    result.publication_release = facts.publication->release;
    if (facts.publication->version == kPublicationOutcomeProofVersion) {
      result.publication_addend_proven = facts.publication->addend_proven;
      result.publication_outcomes_usable = facts.publication->outcomes_usable;
    }
    result.publication_isolated = execution.publication_isolation == kPublicationExclusiveDispatch;
    result.publication_modifiers_closed = close_publication_modifiers(facts, execution, result);
  }
  result.workgroup_count = layout.value().workgroup_count;
  result.waves_per_workgroup = layout.value().waves_per_workgroup;
  result.valid_observations = observations.size();
  using RangeBuckets = std::map<std::pair<uint32_t, uint32_t>, Bucket>;
  std::map<uint32_t, RangeBuckets> domains;
  for (const Observation &observation : observations) {
    const LdsRaceParticipant &participant = observation.participant;
    Bucket &bucket = domains[participant.workgroup][{participant.offset, participant.width}];
    Bucket::Wave &wave = bucket.waves[participant.wave];
    switch (participant.access) {
    case AccessKind::Read:
      wave.reads.push_back(&observation);
      break;
    case AccessKind::Write:
      wave.writes.push_back(&observation);
      break;
    case AccessKind::Atomic:
      wave.atomics.push_back(&observation);
      break;
    }
    if (participant.access == AccessKind::Write && observation.lanes() > 1) {
      const uint64_t pairs = uint64_t{observation.lanes()} * (observation.lanes() - 1) / 2;
      if (suppress_uniform_store_collisions && observation.uniform_store &&
          observation.phase_valid) {
        ++result.suppressed_collision_groups;
        result.suppressed_collision_lane_pairs += pairs;
        continue;
      }
      ++result.collision_groups;
      result.collision_lane_pairs += pairs;
      if (result.collision_examples.size() < examples) {
        result.collision_examples.push_back(
            {LdsRaceFindingKind::InstructionCollision, participant, {}, pairs});
      }
    }
  }
  bool publication_gap = false;
  // LDS identities and certificates are local to each workgroup.
  for (uint32_t workgroup : result.selected_workgroups) {
    const RangeBuckets &ranges = domains[workgroup];
    if (!ranges.empty()) {
      result.observed_workgroups.push_back(workgroup);
    }
    const std::span<const WaveEvidence> domain_completions =
        std::span(completions)
            .subspan(workgroup * layout.value().waves_per_workgroup,
                     layout.value().waves_per_workgroup);
    const bool matching_phases =
        std::ranges::all_of(domain_completions, [&](const WaveEvidence &wave) {
          return wave.final_phase == domain_completions.front().final_phase;
        });
    const bool complete_exit =
        matching_phases && std::ranges::all_of(domain_completions, &WaveEvidence::journal_complete);
    // Qualified loops may have different wave-local trip counts. This opens
    // the final interval without contradicting otherwise valid row evidence.
    if (!matching_phases) {
      issue(result, UINT32_MAX, UINT32_MAX, "mismatched_workgroup_final_phases", workgroup,
            facts.scope != ScopeKind::NativeLdsWorkgroupBarrierLoop);
    }
    uint32_t complete_witnesses = 0;
    for (uint32_t slot = 0; slot < kSyncCapacity; ++slot) {
      const std::optional<Completion> &first = domain_completions.front().journal[slot];
      if (first && std::ranges::all_of(domain_completions, [&](const WaveEvidence &wave) {
            const std::optional<Completion> &other = wave.journal[slot];
            return other && other->group == first->group && other->occurrence == first->occurrence;
          })) {
        complete_witnesses |= 1u << slot;
      }
    }
    const auto compare_waves = [&](const Bucket::Wave &left, const Bucket::Wave &right) {
      const auto pairs = [&](const auto &first, const auto &second) {
        publication_gap |= compare(first, second, examples, facts, domain_completions,
                                   complete_witnesses, complete_exit, result);
      };
      pairs(left.writes, right.writes);
      pairs(left.writes, right.reads);
      pairs(left.reads, right.writes);
      pairs(left.atomics, right.writes);
      pairs(left.atomics, right.reads);
      pairs(left.writes, right.atomics);
      pairs(left.reads, right.atomics);
    };
    // Sweep checked half-open byte ranges. Grouping identical ranges retains
    // aggregate counting for dense no-barrier cases and never enumerates Read/Read
    // pairs. Natural alignment and the admitted widths bound active range shapes.
    struct ActiveRange {
      uint32_t end;
      const Bucket *bucket;
    };
    std::vector<ActiveRange> active;
    for (const auto &[range, bucket] : ranges) {
      std::erase_if(active, [&](const ActiveRange &prior) { return prior.end <= range.first; });
      for (const ActiveRange &prior : active) {
        for (const auto &[prior_wave, prior_accesses] : prior.bucket->waves) {
          for (const auto &[wave, accesses] : bucket.waves) {
            if (prior_wave == wave) {
              continue;
            }
            compare_waves(prior_accesses, accesses);
          }
        }
      }
      Bucket::Wave earlier;
      for (const auto &[wave, accesses] : bucket.waves) {
        (void)wave;
        compare_waves(earlier, accesses);
        earlier.writes.insert(earlier.writes.end(), accesses.writes.begin(), accesses.writes.end());
        earlier.reads.insert(earlier.reads.end(), accesses.reads.begin(), accesses.reads.end());
        earlier.atomics.insert(earlier.atomics.end(), accesses.atomics.begin(),
                               accesses.atomics.end());
      }
      active.push_back({range.first + range.second, &bucket});
    }
  }
  if (publication_gap) {
    issue(result, UINT32_MAX, UINT32_MAX, "device_publication_ordering_unresolved", 0, false);
  }
  return result;
}

} // namespace rocjitsu::consan
