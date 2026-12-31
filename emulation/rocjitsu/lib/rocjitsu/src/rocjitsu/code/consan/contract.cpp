// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/consan/contract.h"
#include "rocjitsu/code/consan/contract_internal.h"
#include "rocjitsu/code/consan/target.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"

#include "util/bit.h"
#include "util/sha256.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <utility>

namespace rocjitsu::consan {

namespace wire {

void encode_identity(Encoder &encoder, const ImageIdentity &identity) {
  encoder.bytes(identity.sha256);
  encoder.u64(identity.bytes);
}

bool decode_identity(Decoder &decoder, ImageIdentity &identity) {
  return decoder.bytes(identity.sha256) && decoder.u64(identity.bytes);
}

void encode_entry(Encoder &encoder, const EntryFacts &entry) {
  encoder.u32(entry.id);
  encoder.string(entry.name);
  encoder.u64(entry.original_descriptor_offset);
  encoder.u64(entry.prepared_descriptor_offset);
  encoder.u64(entry.original_entry_offset);
  encoder.u64(entry.prepared_entry_offset);
  encoder.u32(entry.original_kernarg_bytes);
  encoder.u32(entry.kernarg_alignment);
  encoder.u32(entry.original_group_bytes);
  encoder.u32(entry.prepared_group_bytes);
  encoder.u32(entry.original_private_bytes);
  encoder.u32(entry.prepared_private_bytes);
  encoder.u32(entry.prepared_sgprs);
  encoder.u32(entry.prepared_vgprs);
  encoder.u32(entry.maximum_workgroup_size);
  encoder.u32(entry.workgroup_id_scalar);
  for (const uint32_t dimension : entry.required_workgroup_size) {
    encoder.u32(dimension);
  }
}

bool decode_entry(Decoder &decoder, EntryFacts &entry, uint32_t string_limit) {
  return decoder.u32(entry.id) && decoder.string(entry.name, string_limit) &&
         decoder.u64(entry.original_descriptor_offset) &&
         decoder.u64(entry.prepared_descriptor_offset) &&
         decoder.u64(entry.original_entry_offset) && decoder.u64(entry.prepared_entry_offset) &&
         decoder.u32(entry.original_kernarg_bytes) && decoder.u32(entry.kernarg_alignment) &&
         decoder.u32(entry.original_group_bytes) && decoder.u32(entry.prepared_group_bytes) &&
         decoder.u32(entry.original_private_bytes) && decoder.u32(entry.prepared_private_bytes) &&
         decoder.u32(entry.prepared_sgprs) && decoder.u32(entry.prepared_vgprs) &&
         decoder.u32(entry.maximum_workgroup_size) && decoder.u32(entry.workgroup_id_scalar) &&
         decoder.u32(entry.required_workgroup_size[0]) &&
         decoder.u32(entry.required_workgroup_size[1]) &&
         decoder.u32(entry.required_workgroup_size[2]);
}

} // namespace wire

namespace {

// "RJCSFACT" identifies serialized ConSan facts so readers can reject unrelated
// input before decoding the payload.
constexpr std::array<uint8_t, 8> kFactsMagic = {'R', 'J', 'C', 'S', 'F', 'A', 'C', 'T'};
constexpr size_t kEnvelopeBytes = 8 + 16 + 8 + 32;
constexpr size_t kSiteWireBytes = 68;
constexpr size_t kBarrierWireBytes = 60;
constexpr size_t kBoundaryWireBytes = 36;
// Manifest prefix (144), entry fields including the name length (92), address
// quota (4), and site, barrier, and boundary counts (4 each).
constexpr size_t kFixedPayloadBytes = 144 + 92 + 4 + 4 + 4 + 4;
// The extended table's release word also carries the proof-version tags and
// operand evidence. Older readers reject unknown bits as an invalid release.
constexpr uint32_t kCheckedPublication = 1u << 31;
constexpr uint32_t kPublicationAddendProven = 1u << 30;
constexpr uint32_t kCheckedPublicationOutcomes = 1u << 29;
constexpr uint32_t kPublicationOutcomesUsable = 1u << 28;

void encode_site(wire::Encoder &encoder, const SiteFacts &site) {
  encoder.u32(site.id);
  encoder.u32(site.owner_entry);
  encoder.u32(static_cast<uint32_t>(site.analysis));
  encoder.u32(static_cast<uint32_t>(site.record));
  // The original single-range encoding wrote zero in this word.
  encoder.u32((static_cast<uint32_t>(site.uniform_store_proof) << 28) |
              (static_cast<uint32_t>(site.origin) << 24) |
              (static_cast<uint32_t>(site.assumption) << 20) |
              (static_cast<uint32_t>(site.lds_ranges.shape) << 16) |
              (uint32_t{site.lds_ranges.offset1} << 8) | site.lds_ranges.offset0);
  encoder.u32(static_cast<uint32_t>(site.access));
  encoder.u32(site.width);
  encoder.u64(site.original_offset);
  encoder.u32(site.original_size);
  encoder.u64(site.prepared_guest_offset);
  encoder.u32(site.prepared_guest_size);
  encoder.u64(site.probe_offset);
  encoder.u32(site.probe_size);
  encoder.u32(site.first_slot);
  if (requires_transfer_wait(site.origin)) {
    encoder.u64(site.original_completion_wait);
  }
}

bool decode_site(wire::Decoder &decoder, SiteFacts &site) {
  uint32_t analysis = 0;
  uint32_t record = 0;
  uint32_t ranges = 0;
  uint32_t access = 0;
  if (!decoder.u32(site.id) || !decoder.u32(site.owner_entry) || !decoder.u32(analysis) ||
      !decoder.u32(record) || !decoder.u32(ranges) || !decoder.u32(access) ||
      !decoder.u32(site.width) || !decoder.u64(site.original_offset) ||
      !decoder.u32(site.original_size) || !decoder.u64(site.prepared_guest_offset) ||
      !decoder.u32(site.prepared_guest_size) || !decoder.u64(site.probe_offset) ||
      !decoder.u32(site.probe_size) || !decoder.u32(site.first_slot)) {
    return false;
  }
  site.uniform_store_proof = static_cast<UniformStoreProof>(ranges >> 28);
  site.origin = static_cast<AccessOrigin>((ranges >> 24) & 0xf);
  if (requires_transfer_wait(site.origin) && !decoder.u64(site.original_completion_wait)) {
    return false;
  }
  site.assumption = static_cast<FlatAssumption>((ranges >> 20) & 0xf);
  site.lds_ranges = {.shape = static_cast<LdsRangeShape>((ranges >> 16) & 0xf),
                     .offset0 = static_cast<uint8_t>(ranges),
                     .offset1 = static_cast<uint8_t>(ranges >> 8)};
  site.analysis = static_cast<AnalysisKind>(analysis);
  site.record = static_cast<RecordKind>(record);
  site.access = static_cast<AccessKind>(access);
  return true;
}

Digest flat_options_digest(FlatPolicy policy, bool uniform_store_proofs) {
  util::Sha256 hash;
  hash.update(kMvpOptions);
  hash.update(policy == FlatPolicy::Strict ? "strict" : "likely");
  if (uniform_store_proofs) {
    hash.update(";uniform-store-proof=block-local-broadcast");
  }
  return hash.finish();
}

std::optional<FlatPolicy> uniform_store_profile(const Digest &options) {
  static const Digest likely = mvp_options_digest(FlatPolicy::Likely);
  static const Digest strict = mvp_options_digest(FlatPolicy::Strict);
  if (options == likely) {
    return FlatPolicy::Likely;
  }
  if (options == strict) {
    return FlatPolicy::Strict;
  }
  return std::nullopt;
}

void encode_boundary(wire::Encoder &encoder, const BoundaryFacts &boundary) {
  encoder.u32(static_cast<uint32_t>(boundary.kind));
  encoder.u64(boundary.original_offset);
  encoder.u64(boundary.prepared_guest_offset);
  encoder.u32(boundary.prepared_guest_size);
  encoder.u64(boundary.probe_offset);
  encoder.u32(boundary.probe_size);
}

bool decode_boundary(wire::Decoder &decoder, BoundaryFacts &boundary) {
  uint32_t kind = 0;
  if (!decoder.u32(kind) || !decoder.u64(boundary.original_offset) ||
      !decoder.u64(boundary.prepared_guest_offset) || !decoder.u32(boundary.prepared_guest_size) ||
      !decoder.u64(boundary.probe_offset) || !decoder.u32(boundary.probe_size)) {
    return false;
  }
  boundary.kind = static_cast<BoundaryKind>(kind);
  return true;
}

} // namespace

uint64_t wire::manifest_bytes(const Manifest &manifest) {
  const uint64_t transfers =
      std::ranges::count_if(manifest.sites, requires_transfer_wait, &SiteFacts::origin);
  const uint64_t publication_bytes =
      manifest.publication
          ? sizeof(uint64_t) + sizeof(uint32_t) +
                (manifest.publication->version ? 3 * sizeof(uint32_t) : 0) +
                uint64_t{manifest.publication->possible_stores.size()} * sizeof(uint64_t)
          : 0;
  return kEnvelopeBytes + kFixedPayloadBytes + manifest.entry.name.size() +
         uint64_t{manifest.sites.size()} * kSiteWireBytes + transfers * sizeof(uint64_t) +
         uint64_t{manifest.barriers.size()} * kBarrierWireBytes +
         uint64_t{manifest.boundaries.size()} * kBoundaryWireBytes +
         flat_exclusion_table_bytes(manifest.flat_exclusions.size()) + selection_bytes(manifest) +
         publication_bytes;
}

bool valid_workgroup_requirement(const std::array<uint32_t, 3> &shape, uint32_t maximum) {
  if (shape == std::array<uint32_t, 3>{}) {
    return true;
  }
  uint32_t product = 1;
  for (const uint32_t dimension : shape) {
    if (dimension == 0 || dimension > maximum / product) {
      return false;
    }
    product *= dimension;
  }
  return true;
}

Digest digest(std::span<const uint8_t> bytes) {
  util::Sha256 hash;
  hash.update(bytes.data(), bytes.size());
  return hash.finish();
}

Digest mvp_options_digest(FlatPolicy policy) { return flat_options_digest(policy, true); }

std::optional<FlatPolicy> saved_flat_policy(const Digest &options) {
  if (const std::optional<FlatPolicy> policy = uniform_store_profile(options)) {
    return policy;
  }
  static const Digest likely = flat_options_digest(FlatPolicy::Likely, false);
  static const Digest strict = flat_options_digest(FlatPolicy::Strict, false);
  if (options == likely) {
    return FlatPolicy::Likely;
  }
  if (options == strict) {
    return FlatPolicy::Strict;
  }
  return std::nullopt;
}

Digest profile_options_digest(ScopeKind scope, FlatPolicy policy) {
  if (scope == ScopeKind::DevicePublication || scope == ScopeKind::NativeLdsNoSynchronization ||
      scope == ScopeKind::NativeLdsWorkgroupBarrier ||
      scope == ScopeKind::NativeLdsWorkgroupBarrierLoop) {
    return mvp_options_digest(policy);
  }
  if (scope != ScopeKind::ExecutionTrace) {
    return {};
  }
  util::Sha256 hash;
  hash.update(kExecutionTraceOptions);
  return hash.finish();
}

Result validate_manifest(const Manifest &manifest, util::DiagnosticEmitter diagnostic,
                         const ContractLimits &limits) {
  if (manifest.original.bytes > limits.image_bytes ||
      manifest.prepared.bytes > limits.image_bytes || manifest.sites.size() > limits.sites ||
      manifest.flat_exclusions.size() > limits.sites - manifest.sites.size() ||
      manifest.excluded_sites.size() >
          limits.sites - manifest.sites.size() - manifest.flat_exclusions.size() ||
      manifest.entry.name.size() > limits.string_bytes ||
      manifest.barriers.size() > kSyncCapacity ||
      manifest.boundaries.size() > limits.sites - manifest.sites.size() -
                                       manifest.flat_exclusions.size() -
                                       manifest.excluded_sites.size()) {
    return diagnostic.emit() << "image, site or name budget exceeded";
  }

  if ((manifest.scope == ScopeKind::DevicePublication) != manifest.publication.has_value()) {
    return diagnostic.emit() << "publication scope and site disagree";
  }
  const bool cdna = publication_uses_cdna_recipe(manifest.target);
  const bool rdna3 = manifest.target == 1100;
  const uint32_t publication_before = rdna3 ? 16 : cdna ? 24 : (manifest.target == 1201 ? 12 : 40);
  const uint32_t store_bytes = (cdna || rdna3) ? 8 : 12;
  const uint32_t publication_after = rdna3 ? 28 : cdna ? 20 : (manifest.target == 1201 ? 28 : 36);
  if (manifest.publication) {
    const auto &pub = *manifest.publication;
    if (!supports_publication(manifest.target, manifest.wave_size) ||
        ((rdna3 || cdna || manifest.target == 1201) && !pub.version) ||
        pub.possible_stores.size() > limits.sites || pub.atomic_offset % 4 ||
        !manifest.flat_exclusions.empty() || pub.atomic_offset < publication_before ||
        pub.atomic_offset - publication_before < manifest.entry.original_entry_offset ||
        !util::is_range_in_bounds(pub.atomic_offset, publication_after,
                                  manifest.original_text_bytes)) {
      return diagnostic.emit() << "invalid publication qualification";
    }
    std::optional<uint64_t> previous;
    for (uint64_t store : pub.possible_stores) {
      if ((previous && store < *previous + store_bytes) ||
          store < manifest.entry.original_entry_offset || store % 4 ||
          !util::is_range_in_bounds(store, store_bytes, manifest.original_text_bytes) ||
          (store < pub.atomic_offset + publication_after &&
           store + store_bytes > pub.atomic_offset - publication_before)) {
        return diagnostic.emit() << "invalid possible token modifier";
      }
      previous = store;
    }
    if ((pub.release != PublicationRelease::Device && pub.release != PublicationRelease::Unknown &&
         pub.release != PublicationRelease::Absent) ||
        (!pub.version && pub.release != PublicationRelease::Device)) {
      return diagnostic.emit() << "invalid publication release evidence";
    }
    if (pub.version > kPublicationOutcomeProofVersion ||
        (pub.version < kPublicationProofVersion && pub.addend_proven) ||
        (pub.version < kPublicationOutcomeProofVersion && pub.outcomes_usable)) {
      return diagnostic.emit() << "invalid publication proof version or operand evidence";
    }
    if ((!pub.version && pub.store_extent) || (!pub.store_extent && pub.store_base_argument) ||
        (pub.store_extent &&
         ((pub.version >= kPublicationProofVersion && pub.store_extent < sizeof(uint32_t)) ||
          pub.possible_stores.empty() || pub.store_base_argument % 8 ||
          !util::is_range_in_bounds(pub.store_base_argument, 8,
                                    manifest.entry.original_kernarg_bytes)))) {
      return diagnostic.emit() << "invalid publication store bounds";
    }
  }
  if (wire::manifest_bytes(manifest) > limits.metadata_bytes) {
    return diagnostic.emit() << "static facts exceed metadata budget";
  }

  // Historical LDS options profiles remain admissible within this producer
  // contract. Only admit facts supported by their options profile.
  constexpr Digest kPriorWidths = {
      0x8e, 0x4e, 0x17, 0xc7, 0x9d, 0x00, 0x15, 0x6a, 0x93, 0x8a, 0xeb,
      0xa2, 0x32, 0x06, 0x3d, 0xb0, 0xa7, 0x24, 0x2c, 0x81, 0x8f, 0xe1,
      0x9f, 0xa8, 0x3e, 0x6c, 0x37, 0x78, 0xd4, 0x3c, 0xff, 0x17,
  };
  constexpr Digest kB96Widths = {
      0x0f, 0xd8, 0x00, 0xf0, 0xff, 0xf8, 0x77, 0xb0, 0xf0, 0x51, 0x04,
      0x56, 0xfe, 0x42, 0x8d, 0x4c, 0xab, 0x4e, 0xe3, 0x50, 0x3b, 0xb6,
      0x11, 0xe3, 0x11, 0xda, 0xd5, 0x94, 0x33, 0x0b, 0xd5, 0xf5,
  };
  constexpr Digest kOrdinaryLds = {
      0x0c, 0x9d, 0x4a, 0x7a, 0x78, 0x6b, 0xd8, 0x4a, 0xe6, 0x60, 0xc3,
      0xff, 0xa2, 0xcf, 0xe2, 0xf3, 0x2b, 0xb4, 0x29, 0xc7, 0x23, 0x4b,
      0x13, 0x17, 0x87, 0x26, 0x0f, 0x4d, 0xfa, 0x19, 0xe6, 0x15,
  };
  constexpr Digest kNativeAtomics = {
      0x9d, 0x20, 0x4e, 0x58, 0xc8, 0xf7, 0x59, 0x94, 0x98, 0xf9, 0x43,
      0xf5, 0x88, 0x81, 0x05, 0x51, 0x49, 0x7b, 0x7c, 0xed, 0xc3, 0xa9,
      0x22, 0xd4, 0x08, 0x2a, 0x48, 0x51, 0x1b, 0x62, 0x88, 0x2e,
  };
  constexpr Digest kProvenFlat = {0x25, 0x93, 0xec, 0xdd, 0x1d, 0x63, 0x27, 0x5d, 0x64, 0xc9, 0xad,
                                  0xf3, 0x23, 0x63, 0x16, 0x27, 0x38, 0x1e, 0x43, 0xcf, 0x2b, 0x21,
                                  0xc2, 0xe1, 0xcc, 0x3e, 0x59, 0x39, 0x3,  0x3,  0x79, 0xf6};
  const std::optional<FlatPolicy> policy = saved_flat_policy(manifest.options);
  const bool admits_flat = policy || manifest.options == kProvenFlat;
  const bool admits_atomics = admits_flat || manifest.options == kNativeAtomics;
  const bool admits_bytes = admits_atomics || manifest.options == kOrdinaryLds;
  const bool admits_b96 = admits_bytes || manifest.options == kB96Widths;
  const TargetProfile *target = target_profile(manifest.target);
  const bool trace = manifest.scope == ScopeKind::ExecutionTrace;
  if (manifest.original.bytes == 0 || manifest.prepared.bytes == 0 || target == nullptr ||
      !supports_wave(*target, manifest.wave_size) ||
      !supports_code_object_version(manifest.code_object_abi) ||
      (manifest.scope != ScopeKind::NativeLdsNoSynchronization &&
       manifest.scope != ScopeKind::NativeLdsWorkgroupBarrier &&
       manifest.scope != ScopeKind::NativeLdsWorkgroupBarrierLoop &&
       manifest.scope != ScopeKind::DevicePublication && !trace) ||
      (trace && !supports_execution_trace(*target, manifest.wave_size)) ||
      (trace ? manifest.options != profile_options_digest(manifest.scope)
             : (!admits_b96 && manifest.options != kPriorWidths))) {
    return diagnostic.emit() << "empty image or unsupported target, ABI, scope or options";
  }

  if (!supported_address_quota(manifest.address_groups_per_site, manifest.wave_size)) {
    return diagnostic.emit()
           << "address groups per site must be a power of two up to the wave size";
  }
  if (trace && manifest.address_groups_per_site != kAddressGroupsPerSite) {
    return diagnostic.emit() << "execution trace does not support an address group quota override";
  }
  const EntryFacts &entry = manifest.entry;
  if (!make_kernarg_extension_layout(entry.original_kernarg_bytes, kContextPointerPayloads)) {
    return diagnostic.emit() << "wrapper exceeds descriptor size field";
  }
  if (entry.id != 0 || entry.name.empty() || entry.name.find('\0') != std::string::npos ||
      !std::has_single_bit(entry.kernarg_alignment) || entry.kernarg_alignment < 8 ||
      entry.original_kernarg_bytes == 0 || entry.original_private_bytes != 0 ||
      entry.prepared_private_bytes != 0 ||
      entry.prepared_group_bytes < entry.original_group_bytes ||
      (!trace && entry.prepared_group_bytes < 4) || entry.prepared_group_bytes > 65536 ||
      entry.prepared_sgprs == 0 || entry.prepared_sgprs > 106 || entry.prepared_vgprs == 0 ||
      entry.prepared_vgprs > 256 || (entry.prepared_vgprs % 4) != 0 ||
      entry.maximum_workgroup_size == 0 || entry.maximum_workgroup_size > 1024 ||
      !valid_workgroup_requirement(entry.required_workgroup_size, entry.maximum_workgroup_size) ||
      (entry.workgroup_id_scalar != UINT32_MAX &&
       (isa_properties(target->arch).uses_ttmp_workgroup_ids
            ? entry.workgroup_id_scalar != kWorkgroupIdTtmp9Selector
            : (entry.workgroup_id_scalar < 2 || entry.workgroup_id_scalar > 16 ||
               entry.workgroup_id_scalar >= entry.prepared_sgprs)))) {
    return diagnostic.emit() << "invalid entry ABI or resources";
  }
  if (manifest.publication &&
      !admits_publication_workgroup(entry.maximum_workgroup_size, entry.required_workgroup_size,
                                    manifest.wave_size)) {
    return diagnostic.emit() << "device publication requires metadata permitting a "
                             << publication_workgroup_shape(manifest.wave_size)[0]
                             << "x1x1 workgroup";
  }

  if (!util::is_range_in_bounds(entry.original_descriptor_offset, 64, manifest.original.bytes) ||
      !util::is_range_in_bounds(entry.prepared_descriptor_offset, 64, manifest.prepared.bytes) ||
      manifest.original_text_bytes == 0 || manifest.original_text_bytes > manifest.original.bytes ||
      manifest.prepared_text_bytes == 0 || manifest.prepared_text_bytes > manifest.prepared.bytes ||
      !util::is_range_in_bounds(entry.original_entry_offset, 4, manifest.original_text_bytes) ||
      !util::is_range_in_bounds(entry.prepared_entry_offset, 4, manifest.prepared_text_bytes) ||
      (entry.original_entry_offset % 4) != 0 || (entry.prepared_entry_offset % 4) != 0 ||
      (trace ? (!manifest.sites.empty() || !manifest.flat_exclusions.empty() ||
                manifest.site_selection != SiteSelection{} || !manifest.excluded_sites.empty() ||
                manifest.boundaries.size() < 2)
             : ((manifest.sites.empty() && manifest.excluded_sites.empty()) ||
                !manifest.boundaries.empty()))) {
    return diagnostic.emit() << "entry mapping or text extent is missing";
  }

  const bool barrier_scope = manifest.scope == ScopeKind::NativeLdsWorkgroupBarrier ||
                             manifest.scope == ScopeKind::NativeLdsWorkgroupBarrierLoop;
  if (barrier_scope != !manifest.barriers.empty()) {
    return diagnostic.emit() << "barrier scope and facts disagree";
  }
  if (!manifest.barriers.empty() && entry.maximum_workgroup_size <= manifest.wave_size) {
    return diagnostic.emit()
           << "barrier profile requires a maximum workgroup size permitting two waves";
  }
  std::vector<std::pair<uint64_t, uint64_t>> prepared_ranges;
  prepared_ranges.reserve(
      2 * (manifest.sites.size() + manifest.barriers.size() + manifest.boundaries.size()));
  uint64_t previous_barrier_end = 0;
  const bool split_barrier = uses_split_workgroup_barrier(target->arch);
  for (const BarrierFacts &barrier : manifest.barriers) {
    const bool adjacent = barrier.drain_proof == BarrierDrainProof::AdjacentZeroWait;
    const uint64_t first = adjacent ? barrier.original_drain : barrier.original_signal;
    if ((barrier.drain_proof != BarrierDrainProof::NoOutstandingLds && !adjacent) ||
        (adjacent ? barrier.original_signal != barrier.original_drain + 4
                  : barrier.original_drain != 0) ||
        first < previous_barrier_end || barrier.identity != UINT32_MAX ||
        !util::is_range_in_bounds(first, adjacent ? 8 : 4, manifest.original_text_bytes) ||
        first % 4 != 0 || barrier.original_signal % 4 != 0 ||
        (split_barrier ? barrier.original_wait < barrier.original_signal + 4
                       : barrier.original_wait != barrier.original_signal) ||
        barrier.original_wait % 4 != 0 ||
        !util::is_range_in_bounds(barrier.original_wait, 4, manifest.original_text_bytes) ||
        !util::is_range_in_bounds(barrier.prepared_signal, 4, manifest.prepared_text_bytes) ||
        barrier.prepared_signal % 4 != 0 || barrier.prepared_wait % 4 != 0 ||
        (split_barrier ? barrier.prepared_signal == barrier.prepared_wait
                       : barrier.prepared_signal != barrier.prepared_wait) ||
        !util::is_range_in_bounds(barrier.prepared_wait, 4, manifest.prepared_text_bytes) ||
        barrier.completion_probe != barrier.prepared_wait + 4 || barrier.probe_size == 0 ||
        barrier.probe_size % 4 != 0 ||
        !util::is_range_in_bounds(barrier.completion_probe, barrier.probe_size,
                                  manifest.prepared_text_bytes)) {
      return diagnostic.emit() << "invalid fixed barrier qualification or mapping";
    }
    previous_barrier_end = barrier.original_wait + 4;
    for (const SiteFacts &site : manifest.sites) {
      // Only a legacy combined waitcnt can drain both a transfer and LDS.
      if (split_barrier && adjacent && requires_transfer_wait(site.origin) &&
          site.original_completion_wait == barrier.original_drain) {
        return diagnostic.emit() << "transfer and split barrier require distinct original drains";
      }
      if (requires_transfer_wait(site.origin) && site.original_offset < barrier.original_signal &&
          site.original_completion_wait >= barrier.original_signal) {
        return diagnostic.emit() << "LDS transfer completion crosses a workgroup barrier";
      }
      if (site.original_offset + site.original_size > first &&
          site.original_offset < barrier.original_wait + 4) {
        return diagnostic.emit() << "access overlaps original barrier group";
      }
    }
    // Distinct source operations cannot share prepared instruction bytes.
    // Include each wait's completion callback so partial overlaps fail too.
    if (split_barrier) {
      prepared_ranges.emplace_back(barrier.prepared_signal, barrier.prepared_signal + 4);
    }
    prepared_ranges.emplace_back(barrier.prepared_wait,
                                 barrier.completion_probe + barrier.probe_size);
  }

  uint64_t previous_exit = 0;
  for (size_t index = 0; index < manifest.boundaries.size(); ++index) {
    const BoundaryFacts &boundary = manifest.boundaries[index];
    const bool entry_boundary = index == 0;
    if (boundary.kind != (entry_boundary ? BoundaryKind::Entry : BoundaryKind::Exit) ||
        (entry_boundary && boundary.original_offset != entry.original_entry_offset) ||
        (!entry_boundary && index > 1 && boundary.original_offset <= previous_exit) ||
        boundary.prepared_guest_size != (entry_boundary ? 0u : 4u) || boundary.probe_size == 0 ||
        boundary.probe_size % 4 != 0 || boundary.original_offset % 4 != 0 ||
        boundary.prepared_guest_offset % 4 != 0 || boundary.probe_offset % 4 != 0 ||
        !util::is_range_in_bounds(boundary.original_offset, 4, manifest.original_text_bytes) ||
        boundary.prepared_guest_offset >= manifest.prepared_text_bytes ||
        !util::is_range_in_bounds(boundary.prepared_guest_offset, boundary.prepared_guest_size,
                                  manifest.prepared_text_bytes) ||
        !util::is_range_in_bounds(boundary.probe_offset, boundary.probe_size,
                                  manifest.prepared_text_bytes)) {
      return diagnostic.emit() << "invalid entry/exit boundary mapping";
    }
    if (boundary.prepared_guest_size != 0) {
      prepared_ranges.emplace_back(boundary.prepared_guest_offset,
                                   boundary.prepared_guest_offset + boundary.prepared_guest_size);
    }
    prepared_ranges.emplace_back(boundary.probe_offset,
                                 boundary.probe_offset + boundary.probe_size);
    if (!entry_boundary) {
      previous_exit = boundary.original_offset;
    }
  }

  uint64_t previous_original_end = 0;
  for (size_t index = 0; index < manifest.sites.size(); ++index) {
    const SiteFacts &site = manifest.sites[index];
    if (manifest.publication && site.origin != AccessOrigin::Native) {
      return diagnostic.emit() << "device publication requires native LDS sites";
    }
    const LdsRangeRecipe &ranges = site.lds_ranges;
    bool valid_ranges = ranges.offset0 == 0 && ranges.offset1 == 0;
    if (is_dual(ranges.shape)) {
      valid_ranges = admits_bytes && (site.width == 4 || site.width == 8);
    } else if (is_transpose(ranges.shape)) {
      const bool cdna4 = target->arch == IsaFamily::Cdna4 && manifest.wave_size == 64;
      const bool cdna5 = target->arch == IsaFamily::Cdna5 && manifest.wave_size == 32;
      const uint32_t width = ranges.shape == LdsRangeShape::Transpose6             ? 12
                             : ranges.shape == LdsRangeShape::Transpose16 && cdna5 ? 16
                                                                                   : 8;
      valid_ranges = valid_ranges && admits_bytes && (cdna4 || cdna5) &&
                     site.access == AccessKind::Read && site.width == width;
    } else {
      valid_ranges = valid_ranges && ranges.shape == LdsRangeShape::Single;
    }
    const bool valid_access =
        site.access == AccessKind::Read || site.access == AccessKind::Write ||
        (site.access == AccessKind::Atomic && admits_atomics &&
         ranges.shape == LdsRangeShape::Single && (site.width == 4 || site.width == 8));
    const bool direct_write =
        site.origin == AccessOrigin::DirectToLds && site.access == AccessKind::Write &&
        manifest.wave_size == 64 &&
        ((target->arch == IsaFamily::Cdna3 && site.width == 4) ||
         (target->arch == IsaFamily::Cdna4 && (site.width == 4 || site.width == 16)));
    const bool async_transfer =
        ((site.origin == AccessOrigin::AsyncToLds && site.access == AccessKind::Write) ||
         (site.origin == AccessOrigin::AsyncFromLds && site.access == AccessKind::Read)) &&
        target->arch == IsaFamily::Cdna5 && manifest.wave_size == 32 &&
        (site.width == 1 || site.width == 4 || site.width == 8 || site.width == 16);
    const bool tensor =
        ((site.origin == AccessOrigin::TensorToLds && site.access == AccessKind::Write) ||
         (site.origin == AccessOrigin::TensorFromLds && site.access == AccessKind::Read)) &&
        target->arch == IsaFamily::Cdna5 && manifest.wave_size == 32 && site.width == 0;
    const bool valid_origin =
        (site.origin == AccessOrigin::Native && !site.original_completion_wait) ||
        ((direct_write || async_transfer || tensor) && ranges.shape == LdsRangeShape::Single &&
         site.original_completion_wait % 4 == 0 &&
         site.original_completion_wait > site.original_offset &&
         site.original_completion_wait - site.original_offset >= site.original_size &&
         util::is_range_in_bounds(site.original_completion_wait, 4, manifest.original_text_bytes) &&
         util::is_range_in_bounds(site.original_completion_wait, 4,
                                  manifest.prepared_text_bytes)) ||
        (site.origin == AccessOrigin::GroupFlat && !site.original_completion_wait && admits_flat &&
         (target->arch == IsaFamily::Cdna3 || target->arch == IsaFamily::Cdna4 ||
          target->arch == IsaFamily::Rdna3 || target->arch == IsaFamily::Rdna4 ||
          target->arch == IsaFamily::Cdna5) &&
         (site.access == AccessKind::Read || site.access == AccessKind::Write) &&
         (site.width == 4 ||
          (policy && (site.width == 2 || site.width == 8 || site.width == 16))) &&
         ranges.shape == LdsRangeShape::Single);
    // A nonzero proof is valid only for a producer profile that defines it.
    if (site.uniform_store_proof != UniformStoreProof::None &&
        (site.uniform_store_proof != UniformStoreProof::BlockLocalBroadcast ||
         !uniform_store_profile(manifest.options) || site.origin != AccessOrigin::Native ||
         site.access != AccessKind::Write || ranges.shape != LdsRangeShape::Single)) {
      return diagnostic.emit() << "invalid uniform store proof for site";
    }
    const bool wide_flat = site.origin == AccessOrigin::GroupFlat &&
                           (target->arch == IsaFamily::Rdna4 || target->arch == IsaFamily::Cdna5);
    const uint32_t guest_size = wide_flat || async_transfer || tensor ? 12 : 8;
    if (site.id != index || site.owner_entry != entry.id ||
        site.analysis != AnalysisKind::LdsRaceDetection || site.record != RecordKind::Access ||
        !valid_ranges || !valid_access || !valid_origin ||
        (site.assumption != FlatAssumption::None &&
         !((site.assumption == FlatAssumption::SelectedSharedHigh ||
            (site.assumption == FlatAssumption::HelperLoadAt && site.width == 4 &&
             site.access == AccessKind::Read) ||
            (site.assumption == FlatAssumption::HelperStoreAt && site.width == 4 &&
             site.access == AccessKind::Write)) &&
           site.origin == AccessOrigin::GroupFlat && policy == FlatPolicy::Likely)) ||
        (!tensor && site.width != 2 && site.width != 4 && site.width != 8 && site.width != 16 &&
         (!admits_b96 || site.width != 12) && (!admits_bytes || site.width != 1)) ||
        site.original_size != guest_size || site.prepared_guest_size != guest_size ||
        site.probe_size == 0 || (site.probe_size % 4) != 0 || (site.original_offset % 4) != 0 ||
        (site.prepared_guest_offset % 4) != 0 || (site.probe_offset % 4) != 0 ||
        site.original_offset < previous_original_end ||
        !util::is_range_in_bounds(site.original_offset, site.original_size,
                                  manifest.original_text_bytes) ||
        !util::is_range_in_bounds(site.prepared_guest_offset, site.prepared_guest_size,
                                  manifest.prepared_text_bytes) ||
        !util::is_range_in_bounds(site.probe_offset, site.probe_size,
                                  manifest.prepared_text_bytes) ||
        uint64_t{site.first_slot} != uint64_t{index} * manifest.address_groups_per_site) {
      return diagnostic.emit() << "invalid site identity, mapping or address group";
    }
    previous_original_end = site.original_offset + site.original_size;
    prepared_ranges.emplace_back(site.prepared_guest_offset,
                                 site.prepared_guest_offset + site.prepared_guest_size);
    prepared_ranges.emplace_back(site.probe_offset, site.probe_offset + site.probe_size);
  }
  uint64_t previous_excluded_end = 0;
  for (const FlatExclusion &exclusion : manifest.flat_exclusions) {
    const uint64_t pc = exclusion.original_offset;
    if (!policy || (pc % 4) ||
        exclusion.original_size !=
            (manifest.target == 1201 || manifest.target == 1250 ? 12u : 8u) ||
        pc < previous_excluded_end ||
        !util::is_range_in_bounds(pc, exclusion.original_size, manifest.original_text_bytes) ||
        (exclusion.reason == FlatExclusionReason::Strict
             ? flat_assumption_text(exclusion.assumption).empty()
             : exclusion.assumption != FlatAssumption::None) ||
        (exclusion.reason != FlatExclusionReason::NonGroup &&
         exclusion.reason != FlatExclusionReason::Unresolved &&
         !(exclusion.reason == FlatExclusionReason::Strict && policy == FlatPolicy::Strict))) {
      return diagnostic.emit() << "invalid excluded FLAT site";
    }
    previous_excluded_end = pc + exclusion.original_size;
    const auto next = std::ranges::lower_bound(manifest.sites, pc, {}, &SiteFacts::original_offset);
    if ((next != manifest.sites.end() && next->original_offset < previous_excluded_end) ||
        (next != manifest.sites.begin() &&
         std::prev(next)->original_offset + std::prev(next)->original_size > pc)) {
      return diagnostic.emit() << "FLAT exclusion overlaps an observed site";
    }
    for (const auto &barrier : manifest.barriers) {
      if (pc < barrier.original_wait + 4 && previous_excluded_end > barrier.original_drain) {
        return diagnostic.emit() << "FLAT exclusion overlaps a barrier";
      }
    }
  }
  if (!manifest.cell_selection.valid() ||
      (manifest.cell_selection != CellSelection{} && !uniform_store_profile(manifest.options))) {
    return diagnostic.emit() << "invalid LDS cell selection";
  }
  if (!manifest.workgroup_selection.valid() ||
      (manifest.workgroup_selection != WorkgroupSelection{} &&
       !uniform_store_profile(manifest.options))) {
    return diagnostic.emit() << "invalid workgroup selection";
  }
  const SiteSelection selection = manifest.site_selection;
  if (!selection.stride || selection.offset >= selection.stride ||
      (selection != SiteSelection{} && !uniform_store_profile(manifest.options))) {
    return diagnostic.emit() << "invalid static site selection";
  }

  // Merge the two ordered lists to recover the original eligible ordinal.
  size_t selected = 0;
  size_t excluded = 0;
  uint64_t eligible_end = 0;
  while (selected < manifest.sites.size() || excluded < manifest.excluded_sites.size()) {
    const bool take_selected =
        selected < manifest.sites.size() && (excluded == manifest.excluded_sites.size() ||
                                             manifest.sites[selected].original_offset <
                                                 manifest.excluded_sites[excluded].original_offset);
    if (take_selected != ((selected + excluded) % selection.stride == selection.offset)) {
      return diagnostic.emit() << "site disposition disagrees with static selection";
    }
    uint64_t pc;
    uint32_t size;
    if (take_selected) {
      const SiteFacts &site = manifest.sites[selected++];
      pc = site.original_offset;
      size = site.original_size;
    } else {
      const ExcludedAccessSite &site = manifest.excluded_sites[excluded++];
      pc = site.original_offset;
      size = site.original_size;
      if (pc % 4 || (size != 8 && size != 12) ||
          !util::is_range_in_bounds(pc, size, manifest.original_text_bytes)) {
        return diagnostic.emit() << "invalid sampled-out original instruction";
      }
      const auto flat = std::ranges::lower_bound(manifest.flat_exclusions, pc + size, {},
                                                 &FlatExclusion::original_offset);
      if (flat != manifest.flat_exclusions.begin() &&
          std::prev(flat)->original_offset + std::prev(flat)->original_size > pc) {
        return diagnostic.emit() << "sampled-out site overlaps a FLAT exclusion";
      }
      for (const BarrierFacts &barrier : manifest.barriers) {
        if (pc < barrier.original_wait + 4 && pc + size > barrier.original_drain) {
          return diagnostic.emit() << "sampled-out site overlaps a barrier";
        }
      }
    }
    if (manifest.publication) {
      const auto &pub = *manifest.publication;
      const auto end = std::ranges::lower_bound(pub.possible_stores, pc + size);
      if ((pc < pub.atomic_offset + publication_after &&
           pc + size > pub.atomic_offset - publication_before) ||
          (end != pub.possible_stores.begin() && *std::prev(end) + store_bytes > pc)) {
        return diagnostic.emit() << "LDS instruction overlaps a publication instruction";
      }
    }
    if (pc < eligible_end) {
      return diagnostic.emit() << "overlapping or unsorted eligible sites";
    }
    eligible_end = pc + size;
  }
  std::sort(prepared_ranges.begin(), prepared_ranges.end());
  for (size_t index = 1; index < prepared_ranges.size(); ++index) {
    if (prepared_ranges[index].first < prepared_ranges[index - 1].second) {
      return diagnostic.emit() << "duplicate or overlapping prepared mapping";
    }
  }
  return Result::success();
}

Result match_images(const Manifest &manifest, std::span<const uint8_t> original,
                    std::span<const uint8_t> prepared, util::DiagnosticEmitter diagnostic,
                    const ContractLimits &limits) {
  if (validate_manifest(manifest, diagnostic, limits).failed()) {
    return Result::failure();
  }
  if (original.size() != manifest.original.bytes || prepared.size() != manifest.prepared.bytes ||
      digest(original) != manifest.original.sha256 ||
      digest(prepared) != manifest.prepared.sha256) {
    return diagnostic.emit() << "exact code-object identity mismatch";
  }
  return Result::success();
}

FailureOr<std::vector<uint8_t>> encode_manifest(const Manifest &manifest,
                                                util::DiagnosticEmitter diagnostic,
                                                const ContractLimits &limits) {
  if (validate_manifest(manifest, diagnostic, limits).failed()) {
    return Result::failure();
  }
  wire::Encoder payload;
  wire::encode_identity(payload, manifest.original);
  wire::encode_identity(payload, manifest.prepared);
  payload.bytes(manifest.options);
  payload.u32(manifest.target);
  payload.u32(manifest.wave_size);
  payload.u32(manifest.code_object_abi);
  payload.u32(static_cast<uint32_t>(manifest.scope));
  payload.u64(manifest.original_text_bytes);
  payload.u64(manifest.prepared_text_bytes);
  wire::encode_entry(payload, manifest.entry);
  payload.u32(manifest.address_groups_per_site);
  payload.u32(static_cast<uint32_t>(manifest.sites.size()));
  for (const SiteFacts &site : manifest.sites) {
    encode_site(payload, site);
  }
  payload.u32(static_cast<uint32_t>(manifest.barriers.size()));
  for (const BarrierFacts &barrier : manifest.barriers) {
    payload.u64(barrier.original_drain);
    payload.u64(barrier.original_signal);
    payload.u64(barrier.original_wait);
    payload.u64(barrier.prepared_signal);
    payload.u64(barrier.prepared_wait);
    payload.u64(barrier.completion_probe);
    payload.u32(barrier.probe_size);
    payload.u32(barrier.identity);
    payload.u32(static_cast<uint32_t>(barrier.drain_proof));
  }
  payload.u32(static_cast<uint32_t>(manifest.boundaries.size()));
  for (const BoundaryFacts &boundary : manifest.boundaries) {
    encode_boundary(payload, boundary);
  }
  if (manifest.publication) {
    payload.u64(manifest.publication->atomic_offset);
    const PublicationFacts &pub = *manifest.publication;
    payload.u32(static_cast<uint32_t>(pub.possible_stores.size()) | (pub.version ? 1u << 31 : 0));
    if (pub.version) {
      uint32_t qualification = static_cast<uint32_t>(pub.release);
      if (pub.version >= kPublicationProofVersion) {
        qualification |= kCheckedPublication;
        if (pub.addend_proven) {
          qualification |= kPublicationAddendProven;
        }
      }
      if (pub.version == kPublicationOutcomeProofVersion) {
        qualification |= kCheckedPublicationOutcomes;
        if (pub.outcomes_usable) {
          qualification |= kPublicationOutcomesUsable;
        }
      }
      payload.u32(qualification);
      payload.u32(pub.store_base_argument);
      payload.u32(pub.store_extent);
    }
    for (uint64_t pc : manifest.publication->possible_stores) {
      payload.u64(pc);
    }
  }
  if (manifest.cell_selection != CellSelection{}) {
    payload.u32(UINT32_MAX - 2);
    payload.u32(manifest.cell_selection.stride);
    payload.u32(manifest.cell_selection.offset);
  }
  if (manifest.workgroup_selection != WorkgroupSelection{}) {
    payload.u32(UINT32_MAX - 1);
    payload.u32(manifest.workgroup_selection.stride);
    payload.u32(manifest.workgroup_selection.offset);
  }
  if (manifest.site_selection != SiteSelection{}) {
    // Reserved count distinguishes sampled facts from legacy FLAT exclusions.
    payload.u32(UINT32_MAX);
    payload.u32(manifest.site_selection.stride);
    payload.u32(manifest.site_selection.offset);
    payload.u32(static_cast<uint32_t>(manifest.excluded_sites.size()));
    for (const ExcludedAccessSite &site : manifest.excluded_sites) {
      payload.u64(site.original_offset);
      payload.u32(site.original_size);
    }
  }
  if (!manifest.flat_exclusions.empty()) {
    payload.u32(static_cast<uint32_t>(manifest.flat_exclusions.size()));
    for (const auto &exclusion : manifest.flat_exclusions) {
      payload.u64(exclusion.original_offset);
      payload.u32(exclusion.original_size);
      payload.u32(static_cast<uint32_t>(exclusion.reason));
      payload.u32(static_cast<uint32_t>(exclusion.assumption));
    }
  }
  const std::vector<uint8_t> contents = payload.take();
  wire::Encoder envelope;
  envelope.bytes(kFactsMagic);
  envelope.bytes(kProducerContract);
  envelope.u64(contents.size());
  envelope.bytes(digest(contents));
  envelope.bytes(contents);
  return envelope.take();
}

FailureOr<Manifest> decode_manifest(std::span<const uint8_t> bytes,
                                    util::DiagnosticEmitter diagnostic,
                                    const ContractLimits &limits) {
  if (bytes.size() > limits.metadata_bytes) {
    return diagnostic.emit() << "static facts exceed metadata budget";
  }
  wire::Decoder envelope(bytes);
  std::array<uint8_t, 8> magic{};
  std::array<uint8_t, 16> contract{};
  uint64_t payload_size = 0;
  Digest checksum{};
  if (!envelope.bytes(magic) || !envelope.bytes(contract) || !envelope.u64(payload_size) ||
      !envelope.bytes(checksum) || magic != kFactsMagic || payload_size != envelope.remaining()) {
    return diagnostic.emit() << "invalid static-facts framing";
  }
  if (contract != kProducerContract) {
    return diagnostic.emit() << "producer contract mismatch";
  }
  const std::span<const uint8_t> payload = bytes.subspan(kEnvelopeBytes);
  if (digest(payload) != checksum) {
    return diagnostic.emit() << "static-facts digest mismatch";
  }

  wire::Decoder decoder(payload);
  Manifest manifest;
  uint32_t scope = 0;
  uint32_t count = 0;
  if (!wire::decode_identity(decoder, manifest.original) ||
      !wire::decode_identity(decoder, manifest.prepared) || !decoder.bytes(manifest.options) ||
      !decoder.u32(manifest.target) || !decoder.u32(manifest.wave_size) ||
      !decoder.u32(manifest.code_object_abi) || !decoder.u32(scope) ||
      !decoder.u64(manifest.original_text_bytes) || !decoder.u64(manifest.prepared_text_bytes) ||
      !wire::decode_entry(decoder, manifest.entry, limits.string_bytes) ||
      !decoder.u32(manifest.address_groups_per_site) || !decoder.u32(count)) {
    return diagnostic.emit() << "truncated or oversized static facts";
  }
  manifest.scope = static_cast<ScopeKind>(scope);
  if (count > limits.sites) {
    return diagnostic.emit() << "site count exceeds budget";
  }
  if (uint64_t{count} * kSiteWireBytes + 8 > decoder.remaining()) {
    return diagnostic.emit() << "site count disagrees with extent";
  }
  manifest.sites.resize(count);
  for (SiteFacts &site : manifest.sites) {
    if (!decode_site(decoder, site)) {
      return diagnostic.emit() << "truncated site facts";
    }
  }
  uint32_t groups = 0;
  if (!decoder.u32(groups) || groups > kSyncCapacity ||
      uint64_t{groups} * kBarrierWireBytes + 4 > decoder.remaining()) {
    return diagnostic.emit() << "barrier count disagrees with extent";
  }
  for (uint32_t group = 0; group < groups; ++group) {
    BarrierFacts barrier;
    uint32_t drain_proof = 0;
    if (!decoder.u64(barrier.original_drain) || !decoder.u64(barrier.original_signal) ||
        !decoder.u64(barrier.original_wait) || !decoder.u64(barrier.prepared_signal) ||
        !decoder.u64(barrier.prepared_wait) || !decoder.u64(barrier.completion_probe) ||
        !decoder.u32(barrier.probe_size) || !decoder.u32(barrier.identity) ||
        !decoder.u32(drain_proof)) {
      return diagnostic.emit() << "truncated barrier facts";
    }
    barrier.drain_proof = static_cast<BarrierDrainProof>(drain_proof);
    manifest.barriers.push_back(barrier);
  }
  uint32_t boundaries = 0;
  if (!decoder.u32(boundaries) || boundaries > limits.sites - count ||
      uint64_t{boundaries} * kBoundaryWireBytes > decoder.remaining()) {
    return diagnostic.emit() << "boundary count disagrees with extent";
  }
  manifest.boundaries.resize(boundaries);
  for (BoundaryFacts &boundary : manifest.boundaries) {
    if (!decode_boundary(decoder, boundary)) {
      return diagnostic.emit() << "truncated boundary mapping";
    }
  }
  if (manifest.scope == ScopeKind::DevicePublication) {
    auto &publication = manifest.publication.emplace();
    uint32_t stores = 0;
    if (!decoder.u64(publication.atomic_offset) || !decoder.u32(stores)) {
      return diagnostic.emit() << "truncated publication table";
    }
    publication.version = stores >> 31;
    stores &= 0x7fffffff;
    if (publication.version) {
      uint32_t release = 0;
      if (!decoder.u32(release) || !decoder.u32(publication.store_base_argument) ||
          !decoder.u32(publication.store_extent)) {
        return diagnostic.emit() << "invalid publication proof profile";
      }
      if (release & kCheckedPublication) {
        publication.version = kPublicationProofVersion;
        publication.addend_proven = (release & kPublicationAddendProven) != 0;
        release &= ~(kCheckedPublication | kPublicationAddendProven);
        if (release & kCheckedPublicationOutcomes) {
          publication.version = kPublicationOutcomeProofVersion;
          publication.outcomes_usable = (release & kPublicationOutcomesUsable) != 0;
          release &= ~(kCheckedPublicationOutcomes | kPublicationOutcomesUsable);
        }
        if (!release) {
          return diagnostic.emit() << "invalid checked publication release evidence";
        }
      }
      if (release > static_cast<uint32_t>(PublicationRelease::Absent)) {
        return diagnostic.emit() << "invalid publication release evidence";
      }
      // Legacy zero only described the four NOPs. Earlier waits were unchecked.
      publication.release =
          release == 0 ? PublicationRelease::Unknown : static_cast<PublicationRelease>(release);
    }
    if (stores > limits.sites || stores > decoder.remaining() / 8) {
      return diagnostic.emit() << "invalid publication table";
    }
    publication.possible_stores.resize(stores);
    for (uint64_t &pc : publication.possible_stores) {
      if (!decoder.u64(pc)) {
        return diagnostic.emit() << "truncated possible token modifier";
      }
    }
  }
  if (decoder.remaining()) {
    uint32_t excluded = 0;
    if (!saved_flat_policy(manifest.options) || !decoder.u32(excluded) || !excluded) {
      return diagnostic.emit() << "invalid FLAT exclusion table";
    }
    const auto read_selector = [&](uint32_t tag, auto &selection) {
      if (excluded != tag) {
        return true;
      }
      if (!decoder.u32(selection.stride) || !decoder.u32(selection.offset) ||
          selection.stride <= 1 || !selection.valid()) {
        return false;
      }
      excluded = 0;
      return !decoder.remaining() || (decoder.u32(excluded) && excluded);
    };
    if (!read_selector(UINT32_MAX - 2, manifest.cell_selection) ||
        !read_selector(UINT32_MAX - 1, manifest.workgroup_selection)) {
      return diagnostic.emit() << "invalid runtime selection extension";
    }
    if (excluded == UINT32_MAX) {
      uint32_t sampled = 0;
      if (!decoder.u32(manifest.site_selection.stride) ||
          !decoder.u32(manifest.site_selection.offset) ||
          manifest.site_selection == SiteSelection{} || !decoder.u32(sampled) ||
          sampled > limits.sites - count - boundaries ||
          uint64_t{sampled} * 12 > decoder.remaining()) {
        return diagnostic.emit() << "invalid static selection extent";
      }
      manifest.excluded_sites.resize(sampled);
      for (ExcludedAccessSite &site : manifest.excluded_sites) {
        if (!decoder.u64(site.original_offset) || !decoder.u32(site.original_size)) {
          return diagnostic.emit() << "truncated sampled-out site";
        }
      }
      count += sampled;
      excluded = 0;
      if (decoder.remaining() && (!decoder.u32(excluded) || !excluded)) {
        return diagnostic.emit() << "invalid FLAT exclusion count";
      }
    }
    if (excluded > limits.sites - count - boundaries ||
        uint64_t{excluded} * wire::kFlatExclusionWireBytes != decoder.remaining()) {
      return diagnostic.emit() << "invalid FLAT exclusion table";
    }
    for (uint32_t i = 0; i < excluded; ++i) {
      FlatExclusion exclusion;
      uint32_t reason = 0, assumption = 0;
      if (!decoder.u64(exclusion.original_offset) || !decoder.u32(exclusion.original_size) ||
          !decoder.u32(reason) || !decoder.u32(assumption)) {
        return diagnostic.emit() << "truncated FLAT exclusion";
      }
      exclusion.reason = static_cast<FlatExclusionReason>(reason);
      exclusion.assumption = static_cast<FlatAssumption>(assumption);
      manifest.flat_exclusions.push_back(exclusion);
    }
  }
  if (validate_manifest(manifest, diagnostic, limits).failed()) {
    return Result::failure();
  }
  return manifest;
}

FailureOr<LaunchLayout> plan_launch(const Manifest &manifest, const LaunchDimensions &dimensions,
                                    uint32_t packet_group_bytes, uint32_t packet_private_bytes,
                                    util::DiagnosticEmitter diagnostic,
                                    const ContractLimits &limits) {
  if (validate_manifest(manifest, diagnostic, limits).failed()) {
    return Result::failure();
  }
  const bool trace = manifest.scope == ScopeKind::ExecutionTrace;
  if (dimensions.workgroup[0] == 0 || dimensions.grid[0] == 0 ||
      dimensions.workgroup[0] > manifest.entry.maximum_workgroup_size ||
      dimensions.workgroup[1] != 1 || dimensions.workgroup[2] != 1 || dimensions.grid[1] != 1 ||
      dimensions.grid[2] != 1 || packet_private_bytes != 0 ||
      dimensions.grid[0] % dimensions.workgroup[0] != 0) {
    return diagnostic.emit()
           << "capture requires complete bounded 1D workgroups and no private segment";
  }
  if (manifest.entry.required_workgroup_size != std::array<uint32_t, 3>{} &&
      dimensions.workgroup != manifest.entry.required_workgroup_size) {
    return diagnostic.emit() << "launch differs from original required workgroup shape";
  }
  const uint32_t workgroups = dimensions.grid[0] / dimensions.workgroup[0];
  if ((!trace && workgroups > kWorkgroupCapacity) || (trace && workgroups > kTraceMaxWorkgroups) ||
      (workgroups > 1 && manifest.entry.workgroup_id_scalar == UINT32_MAX)) {
    return diagnostic.emit()
           << (trace ? "trace profile requires at most 512 groups and original workgroup-X input"
                     : "multi-workgroup profile requires at most 16 groups and original "
                       "workgroup-X input");
  }
  if (manifest.publication &&
      (workgroups != 1 ||
       dimensions.workgroup != publication_workgroup_shape(manifest.wave_size))) {
    return diagnostic.emit() << "device publication requires one complete two-wave workgroup";
  }
  const uint64_t row_stride =
      report_row_bytes(manifest.sites.size(), !manifest.barriers.empty(),
                       manifest.address_groups_per_site, manifest.publication.has_value());
  const uint32_t waves_per_group =
      (dimensions.workgroup[0] + manifest.wave_size - 1) / manifest.wave_size;
  if (!manifest.barriers.empty() && waves_per_group < 2) {
    return diagnostic.emit() << "barrier profile requires at least two waves per workgroup";
  }
  const uint64_t rows = uint64_t{workgroups} * waves_per_group;
  if (rows > std::numeric_limits<uint32_t>::max() ||
      row_stride > (std::numeric_limits<uint64_t>::max() - kReportHeaderBytes) / rows) {
    return diagnostic.emit() << "report extent arithmetic overflow";
  }
  const uint64_t report_bytes = kReportHeaderBytes + rows * row_stride;
  const std::optional<KernargExtensionLayout> kernarg =
      make_kernarg_extension_layout(manifest.entry.original_kernarg_bytes, kContextPointerPayloads);
  // row_stride is a 32-bit wire field. The report_bytes cap is a separate bound
  // of this capture profile; the context extent and probe offsets remain 64-bit.
  if (row_stride > std::numeric_limits<uint32_t>::max() ||
      report_bytes > std::numeric_limits<uint32_t>::max() || report_bytes > limits.report_bytes ||
      !kernarg) {
    return diagnostic.emit() << "report or wrapper extent exceeds budget";
  }
  const uint32_t group_bytes = std::max(packet_group_bytes, manifest.entry.prepared_group_bytes);
  if (group_bytes > 65536) {
    return diagnostic.emit() << "LDS extent exceeds subset limit";
  }
  return LaunchLayout{.wrapper_bytes = kernarg->wrapper_size,
                      .original_pointer_offset = kernarg->original_kernarg_pointer_offset,
                      .context_pointer_offset = kernarg->payload_offsets[0],
                      .row_stride = static_cast<uint32_t>(row_stride),
                      .report_bytes = report_bytes,
                      .group_bytes = group_bytes,
                      .private_bytes = 0,
                      .wave_count = static_cast<uint32_t>(rows),
                      .workgroup_count = workgroups,
                      .waves_per_workgroup = waves_per_group};
}

uint32_t WorkgroupSelection::excluded_mask(uint64_t serial, uint32_t workgroups) const {
  static_assert(kWorkgroupCapacity <= 32);
  uint32_t mask = 0;
  for (uint32_t x = 0; x < workgroups; ++x) {
    if (!selects(serial, x)) {
      mask |= 1u << x;
    }
  }
  return mask;
}

FailureOr<TransportImage> initialize_transport(const Manifest &manifest,
                                               const LaunchDimensions &dimensions,
                                               uint32_t group_bytes, uint32_t private_bytes,
                                               uint64_t serial, uint64_t report_address,
                                               util::DiagnosticEmitter diagnostic) {
  const FailureOr<LaunchLayout> layout =
      plan_launch(manifest, dimensions, group_bytes, private_bytes, diagnostic);
  if (layout.failed()) {
    return Result::failure();
  }
  if (serial == 0 || (manifest.publication && serial != 1) || report_address == 0 ||
      (report_address % 64) != 0 ||
      layout.value().report_bytes > std::numeric_limits<uint64_t>::max() - report_address) {
    return diagnostic.emit() << "invalid serial or report address extent";
  }
  TransportImage image;
  image.report.resize(layout.value().report_bytes);
  wire::write_u64(image.context, wire::kContextSerial, serial);
  wire::write_u32(image.context, wire::kContextEntry, manifest.entry.id);
  wire::write_u32(
      image.context, wire::kContextExcludedWorkgroups,
      manifest.workgroup_selection.excluded_mask(serial, layout.value().workgroup_count));
  wire::write_u64(image.context, wire::kContextReportPointer, report_address);
  wire::write_u64(image.context, wire::kContextReportBytes, image.report.size());
  for (size_t dimension = 0; dimension < 3; ++dimension) {
    wire::write_u32(image.context, wire::kContextGrid + dimension * 4, dimensions.grid[dimension]);
    wire::write_u32(image.context, wire::kContextWorkgroup + dimension * 4,
                    dimensions.workgroup[dimension]);
  }
  wire::write_u32(image.context, wire::kContextGroupBytes, layout.value().group_bytes);
  wire::write_u32(image.context, wire::kContextPrivateBytes, layout.value().private_bytes);
  wire::write_u64(image.report, wire::kReportSerial, serial);
  wire::write_u32(image.report, wire::kReportEntry, manifest.entry.id);
  wire::write_u32(image.report, wire::kReportRows, layout.value().wave_count);
  wire::write_u32(image.report, wire::kReportRowStride, layout.value().row_stride);
  wire::write_u32(image.report, wire::kReportSites, static_cast<uint32_t>(manifest.sites.size()));
  for (uint32_t wave = 0; wave < layout.value().wave_count; ++wave) {
    const size_t row = kReportHeaderBytes + size_t{wave} * layout.value().row_stride;
    wire::write_u64(image.report, row + wire::kRowSerial, serial);
    wire::write_u32(image.report, row + wire::kRowEntry, manifest.entry.id);
    wire::write_u32(image.report, row + wire::kRowWave,
                    manifest.scope == ScopeKind::ExecutionTrace
                        ? wave
                        : wave % layout.value().waves_per_workgroup);
    if (manifest.scope != ScopeKind::ExecutionTrace) {
      wire::write_u32(image.report, row + wire::kRowWorkgroupX,
                      wave / layout.value().waves_per_workgroup);
    }
  }
  return image;
}

} // namespace rocjitsu::consan
