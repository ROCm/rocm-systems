// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/patch/kernarg_extension.h"
#include "rocjitsu/isa/arch/amdgpu/shared/ds2_addressing.h"
#include "rocjitsu/result.h"
#include "util/diagnostic.h"

#include <array>
#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu::consan {

using Digest = std::array<uint8_t, 32>;

// Fixed compatibility token: UUIDv4-shaped bytes, chosen arbitrarily once and
// checked in (a replacement can use Python uuid.uuid4().bytes). This identifies
// the shared interpretation of facts, context, records and captures, not an
// image hash, execution or automatically changing build ID. Change it when
// those byte layouts or their meaning become incompatible. Comments, refactors
// and internal API changes alone do not require a new token; no negotiation is
// performed between producers and consumers.
inline constexpr std::array<uint8_t, 16> kProducerContract = {
    0xc1, 0x7b, 0x97, 0x3e, 0x5c, 0xf0, 0x4e, 0x18, 0x88, 0xd8, 0x5b, 0x1f, 0xd8, 0x35, 0x90, 0x5b};
// Canonical hash input for the manifest's options identity. Changing any byte
// changes the identity required by artifact and capture admission.
inline constexpr std::string_view kMvpOptions =
    "native-lds-widths=1,2,4,8,12,16;native-lds-epoch-workgroup-barriers;single-block-loop;"
    "loop-lane-bank=ctz-mod-quota;sync-quota=16;workgroup-id=entry-scalar;workgroups-1d=1..16;"
    "mask64;collision=on;relaxed-lds-atomic=single-range-access;group-flat=";
inline constexpr std::string_view kExecutionTraceOptions =
    "execution-trace;entry-exit;complete-workgroups-1d;max-workgroups=512;lds-analysis=not-"
    "performed";
inline constexpr uint32_t kTraceMaxWorkgroups = 512;
// Default number of software record slots for distinct effective LDS address groups per wave/site.
// Acyclic accesses fill sequential slots; lanes beyond the quota cause loss.
// Repeated accesses instead claim immutable lane-based banks, where a collision
// can lose a representative before every bank is occupied. Neither policy
// describes the GPU's hardware LDS banks.
inline constexpr uint32_t kAddressGroupsPerSite = 4;
inline constexpr uint32_t kMaxAddressGroupsPerSite = 64;
constexpr bool supported_address_quota(uint32_t quota, uint32_t wave_size) {
  return std::has_single_bit(quota) && quota <= wave_size;
}
inline constexpr uint32_t kReportHeaderBytes = 64;
inline constexpr uint32_t kRowHeaderBytes = 64;
inline constexpr uint32_t kAccessRecordBytes = 64;
inline constexpr uint32_t kContextBytes = 64;
inline constexpr uint32_t kPublicationBytes = 32;
inline constexpr uint32_t kSyncRecordBytes = 32;
inline constexpr uint32_t kSyncCapacity = 16;
inline constexpr uint32_t kWorkgroupCapacity = 16;
inline constexpr uint32_t kWorkgroupIdTtmp9Selector = 108 + 9;

constexpr uint64_t sync_offset(uint64_t sites, uint32_t quota = kAddressGroupsPerSite) {
  return kRowHeaderBytes + sites * quota * kAccessRecordBytes;
}
constexpr uint64_t report_row_bytes(uint64_t sites, bool has_barriers,
                                    uint32_t quota = kAddressGroupsPerSite,
                                    bool publication = false) {
  return (publication ? kPublicationBytes : 0) + sync_offset(sites, quota) +
         (has_barriers ? kSyncCapacity * kSyncRecordBytes : 0);
}
inline constexpr std::array<KernargExtensionPayloadLayout, 1> kContextPointerPayloads = {
    {{.size = sizeof(uint64_t), .alignment = alignof(uint64_t)}}};

enum class AnalysisKind : uint32_t { Invalid = 0, LdsRaceDetection = 1 };
enum class RecordKind : uint32_t { Access = 1 };
// A GroupFlat site records the premise, if any, used to interpret the guest address.
enum class FlatPolicy { Likely, Strict };
enum class FlatAssumption : uint32_t { None, SelectedSharedHigh, HelperLoadAt, HelperStoreAt };
constexpr std::string_view flat_assumption_text(FlatAssumption assumption) {
  if (assumption == FlatAssumption::HelperLoadAt) {
    return "the terminal read uses the LDS pointer passed to "
           "hip_moi::context::lds_load_at<unsigned>";
  }
  if (assumption == FlatAssumption::HelperStoreAt) {
    return "the terminal write uses the LDS pointer passed to "
           "hip_moi::context::lds_store_at<unsigned>";
  }
  if (assumption == FlatAssumption::SelectedSharedHigh) {
    return "the selected pointer high word belongs to this workgroup's shared aperture";
  }
  return {};
}
enum class FlatExclusionReason : uint32_t { NonGroup = 1, Unresolved, Strict };
struct FlatExclusion {
  uint64_t original_offset = 0;
  uint32_t original_size = 0;
  FlatExclusionReason reason = FlatExclusionReason::Unresolved;
  FlatAssumption assumption = FlatAssumption::None;
  bool operator==(const FlatExclusion &) const = default;
};
enum class AccessOrigin : uint32_t {
  Native = 0,
  GroupFlat = 1,
  DirectToLds = 2,
  AsyncToLds = 3,
  AsyncFromLds = 4,
  TensorToLds = 5,
  TensorFromLds = 6
};
constexpr bool is_async_transfer(AccessOrigin origin) {
  return origin == AccessOrigin::AsyncToLds || origin == AccessOrigin::AsyncFromLds;
}
constexpr bool is_tensor_transfer(AccessOrigin origin) {
  return origin == AccessOrigin::TensorToLds || origin == AccessOrigin::TensorFromLds;
}
constexpr bool requires_transfer_wait(AccessOrigin origin) {
  return origin == AccessOrigin::DirectToLds || is_async_transfer(origin) ||
         is_tensor_transfer(origin);
}
enum class AccessKind : uint32_t { Read = 1, Write = 2, Atomic = 3 };
enum class ScopeKind : uint32_t {
  NativeLdsNoSynchronization = 1,
  NativeLdsWorkgroupBarrier = 2,
  NativeLdsWorkgroupBarrierLoop = 3,
  ExecutionTrace = 4,
  DevicePublication = 5
};
enum class BoundaryKind : uint32_t { Entry = 1, Exit = 2 };

/// @brief GPU wire offsets; consumers never serialize native C++ struct layout.
namespace wire {
// One slot per wave for the single qualified device-scope acq_rel add-one site.
inline constexpr uint32_t kPublicationCommit = 0;
inline constexpr uint32_t kPublicationMask = 4;
inline constexpr uint32_t kPublicationAddress = 8;
inline constexpr uint32_t kPublicationOld = 16;
inline constexpr uint32_t kPublicationNew = 20;
inline constexpr uint32_t kPublicationSequence = 24;
inline constexpr uint32_t kPublicationOccurrence = 28;
inline constexpr uint32_t kPublicationRecorded = 0x43535041;
inline constexpr uint32_t kPublicationOverflow = 0x43535042;

inline constexpr uint32_t kContextSerial = 0;
inline constexpr uint32_t kContextEntry = 8;
inline constexpr uint32_t kContextExcludedWorkgroups = 12;
inline constexpr uint32_t kContextReportPointer = 16;
inline constexpr uint32_t kContextReportBytes = 24;
inline constexpr uint32_t kContextGrid = 32;
inline constexpr uint32_t kContextWorkgroup = 44;
inline constexpr uint32_t kContextGroupBytes = 56;
inline constexpr uint32_t kContextPrivateBytes = 60;

inline constexpr uint32_t kReportSerial = 0;
inline constexpr uint32_t kReportEntry = 8;
inline constexpr uint32_t kReportRows = 12;
inline constexpr uint32_t kReportRowStride = 16;
inline constexpr uint32_t kReportSites = 20;
inline constexpr uint32_t kReportReservedBegin = 24;

inline constexpr uint32_t kRowSerial = 0;
inline constexpr uint32_t kRowEntry = 8;
inline constexpr uint32_t kRowWave = 12;
inline constexpr uint32_t kRowStatus = 16;
inline constexpr uint32_t kRowLoss = 20;
inline constexpr uint32_t kRowFinalSequence = 24;
inline constexpr uint32_t kRowFinalPhase = 28;
inline constexpr uint32_t kRowSyncLoss = 32;
inline constexpr uint32_t kRowAddressLoss = 36;
inline constexpr uint32_t kRowCounterExhausted = 40;
inline constexpr uint32_t kRowWorkgroupX = 44;
inline constexpr uint32_t kRowReservedBegin = 48;
// Tensor entries use a sticky per-wave bitset for descriptor sampling and exclusions.
inline constexpr uint32_t kRowTensorStatus = kRowReservedBegin;
inline constexpr uint32_t kTensorSampled = 1;
inline constexpr uint32_t kTensorUnsupportedLayout = 2;
inline constexpr uint32_t kTensorOutOfBounds = 4;
inline constexpr uint32_t kRowEntered = 1;
inline constexpr uint32_t kRowExited = 2;
inline constexpr uint32_t kRowExhausted = 4;
// ExecutionTrace interprets words28..40 as boundary identity/counts and
// reserves44..63. Q LDS rows retain phase/loss words28..40 and workgroup-X44.
inline constexpr uint32_t kTraceRowWorkgroup = 28;
inline constexpr uint32_t kTraceRowLocalWave = 32;
inline constexpr uint32_t kTraceRowEntries = 36;
inline constexpr uint32_t kTraceRowExits = 40;
inline constexpr uint32_t kTraceRowReservedBegin = 44;

// Acyclic groups retain slot=group, occurrence=1, phase=slot+1. Repeated
// groups retain the first sixteen completion ordinals: group=slot%groups,
// occurrence=slot/groups+1, phase=slot+1. Later completions add sync loss;
// phase and loss counters saturate and set the sticky exhaustion flag.
// Producer, reader, and compatibility changes must preserve this shared profile.
inline constexpr uint32_t kSyncCommit = 0;
inline constexpr uint32_t kSyncGroup = 4;
inline constexpr uint32_t kSyncOccurrence = 8;
inline constexpr uint32_t kSyncParticipants = 12;
inline constexpr uint32_t kSyncSequence = 16;
inline constexpr uint32_t kSyncPhase = 20;
inline constexpr uint32_t kSyncReservedBegin = 24;
inline constexpr uint32_t kBarrierCompleted = 0x43534243;

inline constexpr uint32_t kRecordCommit = 0;
inline constexpr uint32_t kRecordAnalysis = 4;
inline constexpr uint32_t kRecordKind = 8;
inline constexpr uint32_t kRecordSite = 12;
inline constexpr uint32_t kRecordRange = 16;
inline constexpr uint32_t kRecordSequence = 20;
inline constexpr uint32_t kRecordLdsOffset = 24;
inline constexpr uint32_t kRecordWidth = 28;
inline constexpr uint32_t kRecordGuestMask = 32;
inline constexpr uint32_t kRecordFlags = 40;
inline constexpr uint32_t kRecordPhase = 44;
inline constexpr uint32_t kRecordReservedBegin = 48;
// Transpose records use the first two reserved words for the pre-instruction EXEC.
inline constexpr uint32_t kRecordAnchorExec = kRecordReservedBegin;
inline constexpr uint32_t kRecordSelectedRequestMask = kRecordAnchorExec + 8;
inline constexpr uint32_t kAccessCommitted = 0x43534143;
inline constexpr uint32_t kExactGuestMask = 1;
inline constexpr uint32_t kExactTransposeRequestMask = 4;
inline constexpr uint32_t kTensorSampleMask = 8;
} // namespace wire

/// @brief Initial software budgets, checked before allocating untrusted extents.
/// @details These conservative experimental caps are not measured production
/// thresholds, hardware limits, or the limits of the integer wire fields.
/// Callers may lower them; validation/planning reports ResourceLimit on excess.
struct ContractLimits {
  // Bounds facts parsing/storage, with headroom over 65536 68-byte site maps.
  uint64_t metadata_bytes = 16 * 1024 * 1024;
  // Bounds owning original/prepared image copies and hashing work, also used
  // by the compiler's default input budget. Not a code-object ABI size limit.
  uint64_t image_bytes = 256 * 1024 * 1024;
  // Matches the compiler's initial instruction-analysis cap; one physical
  // access creates at most one site. This is not the u32 site-ID limit.
  uint32_t sites = 65536;
  // Bounds owned entry names and diagnostics, independent of filesystem paths.
  uint32_t string_bytes = 4096;
  // Bounds each launch's report allocation/copy, not the GPU's LDS capacity.
  uint64_t report_bytes = 64 * 1024 * 1024;
};

class ImageIdentity {
public:
  Digest sha256{};
  uint64_t bytes = 0;
  bool operator==(const ImageIdentity &) const = default;
};

enum class LdsRangeShape : uint32_t {
  Single = 0,
  Dual = 1,
  DualStride64 = 2,
  Transpose4 = 3,
  Transpose6 = 4,
  Transpose8 = 5,
  Transpose16 = 6
};

constexpr bool is_dual(LdsRangeShape shape) {
  return shape == LdsRangeShape::Dual || shape == LdsRangeShape::DualStride64;
}

constexpr bool is_transpose(LdsRangeShape shape) {
  return shape >= LdsRangeShape::Transpose4 && shape <= LdsRangeShape::Transpose16;
}

struct LdsRangeRecipe {
  LdsRangeShape shape = LdsRangeShape::Single;
  uint8_t offset0 = 0;
  uint8_t offset1 = 0;

  constexpr uint32_t byte_offset(unsigned ordinal, uint32_t width) const {
    const amdgpu::Ds2Addressing addressing{.element_bytes = width,
                                           .stride64 = shape == LdsRangeShape::DualStride64};
    return addressing.byte_offset(ordinal == 0 ? offset0 : offset1);
  }
  bool operator==(const LdsRangeRecipe &) const = default;
};

// Static proof for the effective address and all stored data under the store EXEC.
enum class UniformStoreProof : uint32_t { None = 0, BlockLocalBroadcast = 1 };

/// @brief One physical native LDS instruction, owned by the sole entry.
/// @details Offsets are .text-relative. A zero mapping size means missing,
/// whereas offset zero is a valid location. Both checks share this reservation.
class SiteFacts {
public:
  uint32_t id = 0;
  uint32_t owner_entry = 0;
  AnalysisKind analysis = AnalysisKind::Invalid;
  RecordKind record = RecordKind::Access;
  AccessKind access = AccessKind::Read;
  // Fixed width in bytes. Tensor DMA uses zero for descriptor-derived record widths.
  uint32_t width = 0;
  LdsRangeRecipe lds_ranges{};
  AccessOrigin origin = AccessOrigin::Native;
  FlatAssumption assumption = FlatAssumption::None;
  uint64_t original_offset = 0;
  uint32_t original_size = 0;
  uint64_t prepared_guest_offset = 0;
  uint32_t prepared_guest_size = 0;
  uint64_t probe_offset = 0;
  uint32_t probe_size = 0;
  uint32_t first_slot = 0;
  UniformStoreProof uniform_store_proof = UniformStoreProof::None;
  // Original same-block VM or ASYNC drain for an LDS transfer, zero otherwise.
  uint64_t original_completion_wait = 0;
  bool operator==(const SiteFacts &) const = default;
};

class EntryFacts {
public:
  uint32_t id = 0;
  std::string name;
  uint64_t original_descriptor_offset = 0;
  uint64_t prepared_descriptor_offset = 0;
  uint64_t original_entry_offset = 0;
  uint64_t prepared_entry_offset = 0;
  uint32_t original_kernarg_bytes = 0;
  uint32_t kernarg_alignment = 0;
  uint32_t original_group_bytes = 0;
  uint32_t prepared_group_bytes = 0;
  uint32_t original_private_bytes = 0;
  uint32_t prepared_private_bytes = 0;
  uint32_t prepared_sgprs = 0;
  uint32_t prepared_vgprs = 0;
  uint32_t maximum_workgroup_size = 1024;
  // Scalar operand selector for the original workgroup-X input: an ordinary
  // SGPR or TTMP9 on gfx12. UINT32_MAX means the descriptor does not request X.
  uint32_t workgroup_id_scalar = UINT32_MAX;
  // All zero means no required shape; otherwise all dimensions are nonzero.
  std::array<uint32_t, 3> required_workgroup_size{};
  bool operator==(const EntryFacts &) const = default;
};

struct BoundaryFacts {
  BoundaryKind kind = BoundaryKind::Entry;
  uint64_t original_offset = 0;
  uint64_t prepared_guest_offset = 0;
  uint32_t prepared_guest_size = 0;
  uint64_t probe_offset = 0;
  uint32_t probe_size = 0;
  bool operator==(const BoundaryFacts &) const = default;
};

/// @brief Check an optional required shape without overflowing its flat size.
[[nodiscard]] bool valid_workgroup_requirement(const std::array<uint32_t, 3> &shape,
                                               uint32_t maximum);

[[nodiscard]] constexpr std::array<uint32_t, 3> publication_workgroup_shape(uint32_t wave_size) {
  return {2 * wave_size, 1, 1};
}

[[nodiscard]] constexpr bool admits_publication_workgroup(uint32_t maximum,
                                                          const std::array<uint32_t, 3> &required,
                                                          uint32_t wave_size) {
  const std::array<uint32_t, 3> shape = publication_workgroup_shape(wave_size);
  return maximum >= shape[0] && (required == std::array<uint32_t, 3>{} || required == shape);
}

enum class BarrierDrainProof : uint32_t {
  AdjacentZeroWait = 0,
  NoOutstandingLds = 1,
};

/// @brief A qualified full-workgroup barrier with an implicit identity.
/// @details Legacy barriers use the same signal/wait position; split barriers use identity -1.
/// An adjacent original zero wait or CFG dataflow proves that no LDS remains pending.
/// For NoOutstandingLds, original_drain is zero. Signal/wait share a block without
/// intervening memory operations or barriers. Acyclic groups dominate every exit and execute once
/// per wave. Loop groups execute once per iteration of the qualified block, which may be bypassed.
/// Completion follows the unchanged scalar wait, independently of EXEC; access positions refer to
/// original guest instructions.
class BarrierFacts {
public:
  uint64_t original_drain = 0;
  uint64_t original_signal = 0;
  uint64_t original_wait = 0;
  uint64_t prepared_signal = 0;
  uint64_t prepared_wait = 0;
  uint64_t completion_probe = 0;
  uint32_t probe_size = 0;
  uint32_t identity = UINT32_MAX;
  BarrierDrainProof drain_proof = BarrierDrainProof::AdjacentZeroWait;
  bool operator==(const BarrierFacts &) const = default;
};

/// @brief Select eligible access ordinals in original text order within each entry.
struct SiteSelection {
  uint32_t stride = 1;
  uint32_t offset = 0;
  bool operator==(const SiteSelection &) const = default;
};

/// Independent runtime selectors use bounded power-of-two strides.
constexpr bool valid_sampling_residue(uint32_t stride, uint32_t offset) {
  return stride && stride <= (1u << 24) && !(stride & (stride - 1)) && offset < stride;
}

struct CellSelection {
  uint32_t stride = 1;
  uint32_t offset = 0;
  bool operator==(const CellSelection &) const = default;
  constexpr bool valid() const { return valid_sampling_residue(stride, offset); }
  constexpr bool selects(uint64_t byte_address) const {
    return ((byte_address >> 2) & (stride - 1)) == offset;
  }
};

/// Dispatch-rotating sampling of complete 1-D workgroups.
struct WorkgroupSelection {
  uint32_t stride = 1;
  uint32_t offset = 0;
  bool operator==(const WorkgroupSelection &) const = default;
  constexpr bool valid() const { return valid_sampling_residue(stride, offset); }
  constexpr bool selects(uint64_t serial, uint32_t group) const {
    // Adapt the prototype's in-probe workgroup mix to a 1-D grid. The serial
    // rotates the sample, and the shift and multiply match the start of
    // MurmurHash3's fmix32. Replay recomputes the mask, so keep this mapping stable.
    uint32_t hash = static_cast<uint32_t>(serial) ^ static_cast<uint32_t>(serial >> 32) ^ group;
    hash ^= hash >> 16;
    return ((hash * 0x85ebca6bu) & (stride - 1)) == offset;
  }
  uint32_t excluded_mask(uint64_t serial, uint32_t workgroups) const;
};

struct ExcludedAccessSite {
  uint64_t original_offset = 0;
  uint32_t original_size = 0;
  bool operator==(const ExcludedAccessSite &) const = default;
};

enum class PublicationRelease : uint32_t {
  Device = 1,
  Unknown = 2,
  Absent = 3,
};

inline constexpr uint32_t kPublicationProofVersion = 2;
inline constexpr uint32_t kPublicationOutcomeProofVersion = 3;

/// One returning device-scope U32 add-one, its original acquire, and evidence
/// about the preceding release.
struct PublicationFacts {
  uint64_t atomic_offset = 0;
  // Every other admitted instruction that could modify global memory.
  std::vector<uint64_t> possible_stores = {};
  // Version two checks ordinary SGPR store bases and pending memory writes to
  // the addend. Version three also checks WMMA spacing and the captured VGPRs.
  uint32_t version = 0;
  PublicationRelease release = PublicationRelease::Device;
  uint32_t store_base_argument = 0;
  uint32_t store_extent = 0;
  bool addend_proven = false;
  bool outcomes_usable = false;
  bool operator==(const PublicationFacts &) const = default;
};

/// @brief Owning static handoff shared by AOT, runtime and offline readers.
/// @details This subset admits one entry, dynamically sized wave rows, native LDS
/// single-range Read/Write, qualified full workgroup barriers, no private frame
/// or segment addends. The compiler must establish the scope from original instructions.
/// Codec validation establishes structural consistency, not ISA safety.
class Manifest {
public:
  ImageIdentity original;
  ImageIdentity prepared;
  Digest options{};
  uint32_t target = 0;
  uint32_t wave_size = 0;
  uint32_t code_object_abi = 0;
  ScopeKind scope = ScopeKind::NativeLdsNoSynchronization;
  uint64_t original_text_bytes = 0;
  uint64_t prepared_text_bytes = 0;
  EntryFacts entry;
  std::vector<SiteFacts> sites;
  std::vector<FlatExclusion> flat_exclusions;
  std::vector<BarrierFacts> barriers;
  std::vector<BoundaryFacts> boundaries;
  std::optional<PublicationFacts> publication = {};
  // The resolved number of access slots per site in each wave row.
  uint32_t address_groups_per_site = kAddressGroupsPerSite;
  SiteSelection site_selection{};
  WorkgroupSelection workgroup_selection{};
  CellSelection cell_selection{};
  std::vector<ExcludedAccessSite> excluded_sites{};
  bool operator==(const Manifest &) const = default;
};

struct LaunchDimensions {
  std::array<uint32_t, 3> grid{};
  std::array<uint32_t, 3> workgroup{};
};

class LaunchLayout {
public:
  uint32_t wrapper_bytes = 0;
  uint32_t original_pointer_offset = 0;
  uint32_t context_pointer_offset = 0;
  uint32_t row_stride = 0;
  uint64_t report_bytes = 0;
  uint32_t group_bytes = 0;
  uint32_t private_bytes = 0;
  // Total report rows: workgroup_count * waves_per_workgroup, grouped by workgroup.
  uint32_t wave_count = 0;
  uint32_t workgroup_count = 1;
  uint32_t waves_per_workgroup = 0;
  bool operator==(const LaunchLayout &) const = default;
};

struct TransportImage {
  std::array<uint8_t, kContextBytes> context{};
  std::vector<uint8_t> report;
};

/// @brief Initialize parent identities and bindings; GPU alone publishes row status.
[[nodiscard]] FailureOr<TransportImage>
initialize_transport(const Manifest &manifest, const LaunchDimensions &dimensions,
                     uint32_t group_bytes, uint32_t private_bytes, uint64_t serial,
                     uint64_t report_address, util::DiagnosticEmitter diagnostic = {});

[[nodiscard]] Digest digest(std::span<const uint8_t> bytes);
[[nodiscard]] Digest mvp_options_digest(FlatPolicy policy = FlatPolicy::Likely);
[[nodiscard]] std::optional<FlatPolicy> saved_flat_policy(const Digest &options);
[[nodiscard]] Digest profile_options_digest(ScopeKind scope,
                                            FlatPolicy policy = FlatPolicy::Likely);

[[nodiscard]] Result validate_manifest(const Manifest &manifest,
                                       util::DiagnosticEmitter diagnostic = {},
                                       const ContractLimits &limits = {});

/// @brief Check exact image bytes separately from static-facts-only decoding.
/// @details Offline captures own facts, but need not retain either code image.
[[nodiscard]] Result match_images(const Manifest &manifest, std::span<const uint8_t> original,
                                  std::span<const uint8_t> prepared,
                                  util::DiagnosticEmitter diagnostic = {},
                                  const ContractLimits &limits = {});

/// @brief Encode canonical, checksummed, explicitly little-endian static facts.
[[nodiscard]] FailureOr<std::vector<uint8_t>>
encode_manifest(const Manifest &manifest, util::DiagnosticEmitter diagnostic = {},
                const ContractLimits &limits = {});

/// @brief Decode bounded, owning facts; reject trailing bytes and absent mappings.
[[nodiscard]] FailureOr<Manifest> decode_manifest(std::span<const uint8_t> bytes,
                                                  util::DiagnosticEmitter diagnostic = {},
                                                  const ContractLimits &limits = {});

/// @brief Check actual launch shape and derive the single canonical storage layout.
/// @details Complete one-dimensional workgroups, bounded by kernel facts and budgets.
/// Segment minima preserve the original packet extents. No dynamic private
/// frame is admitted in MVP.
[[nodiscard]] FailureOr<LaunchLayout>
plan_launch(const Manifest &manifest, const LaunchDimensions &dimensions,
            uint32_t packet_group_bytes, uint32_t packet_private_bytes,
            util::DiagnosticEmitter diagnostic = {}, const ContractLimits &limits = {});

} // namespace rocjitsu::consan
