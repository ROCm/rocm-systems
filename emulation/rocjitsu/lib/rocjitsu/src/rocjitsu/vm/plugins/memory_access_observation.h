// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file memory_access_observation.h
/// @brief What one AMDGPU memory instruction turned out to be, after routing.

#pragma once

#include "rocjitsu/isa/arch/amdgpu/shared/instruction_metadata.h"
#include "rocjitsu/vm/amdgpu/atomic_op.h"
#include "rocjitsu/vm/amdgpu/cu/lds_allocation.h"
#include "rocjitsu/vm/amdgpu/cu/wait_counters.h"
#include "rocjitsu/vm/amdgpu/mtype.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace rocjitsu::amdgpu {

/// @brief The pipeline a memory instruction was actually issued to.
/// @details The enumerators deliberately share MemPipelineTag's numbering. The
/// pairing is pinned by static_assert where the two headers meet, in
/// compute_unit.cpp, so a new pipeline tag cannot gain a route silently.
enum class MemoryRoute : uint8_t {
  UNKNOWN, ///< Not issued to any pipeline; reported so it is not silently lost.
  SCALAR,  ///< Scalar (constant) memory.
  GLOBAL,  ///< Global, buffer, scratch, or mixed-aperture FLAT.
  LOCAL,   ///< Local data share.
};

/// @brief Address space named by the decoded instruction, before routing or
///        per-lane aperture resolution.
enum class DecodedMemorySpace : uint8_t {
  UNKNOWN, ///< The instruction family does not identify a supported space.
  SCALAR,  ///< Scalar memory (SMEM).
  GLOBAL,  ///< Explicit global or buffer memory.
  LOCAL,   ///< Explicit local data share (DS).
  SCRATCH, ///< Explicit scratch/private memory.
  FLAT,    ///< Generic FLAT memory, resolved through the apertures.
  GDS,     ///< Device-wide global data share or streamout register.
};

/// Routing facts needed to track dependencies before the memory pipeline takes
/// the instruction. Operand addresses and counter plans are in the routed
/// instruction's state.
struct RoutedMemoryIssue {
  MemoryRoute route = MemoryRoute::UNKNOWN;
  DecodedMemorySpace decoded_space = DecodedMemorySpace::UNKNOWN;
  bool normalized_to_local = false;
  uint64_t request_lane_mask = 0;
  uint64_t flat_local_lane_mask = 0;
  uint64_t flat_dds_lane_mask = 0;
  uint64_t flat_local_oob_lane_mask = 0;
  std::optional<LdsAllocationRange> lds_allocation;
};

/// @brief Report name for a route. Stable; consumers key output on it.
constexpr const char *memory_route_name(MemoryRoute route) {
  switch (route) {
  case MemoryRoute::SCALAR:
    return "scalar";
  case MemoryRoute::GLOBAL:
    return "global";
  case MemoryRoute::LOCAL:
    return "local";
  case MemoryRoute::UNKNOWN:
    break;
  }
  return "unknown";
}

/// @brief Report name for a decoded address space. Stable; consumers key
///        diagnostics on it.
constexpr const char *decoded_memory_space_name(DecodedMemorySpace space) {
  switch (space) {
  case DecodedMemorySpace::SCALAR:
    return "scalar";
  case DecodedMemorySpace::GLOBAL:
    return "global";
  case DecodedMemorySpace::LOCAL:
    return "local";

  case DecodedMemorySpace::SCRATCH:
    return "scratch";
  case DecodedMemorySpace::FLAT:
    return "flat";
  case DecodedMemorySpace::GDS:
    return "gds";
  case DecodedMemorySpace::UNKNOWN:
    break;
  }
  return "unknown";
}

/// @brief One tap or fragment address set in an image instruction.
struct ImageSampleFootprint {
  std::span<const uint64_t> addresses;
  uint64_t lane_mask = 0;
};

/// @brief One memory instruction as the memory system will see it.
///
/// @details Reported after routing rather than before, which is the whole
/// point. A uniform FLAT access to the shared aperture is issued to the local
/// pipeline with its addresses rewritten into the workgroup's LDS allocation.
/// Mixed-aperture FLAT uses the global pipeline, which separates the lanes for
/// access to each backing store. On either route, the observation reports
/// effective shared addresses in @ref addresses and preserves the originals
/// in @ref pre_routing_addresses. The lanes remain identified by
/// @ref flat_local_lane_mask and @ref flat_dds_lane_mask.
///
/// Everything here is a fact, not an estimate. Where a fact is missing --
/// a lane whose address could not be resolved, a route with no pipeline --
/// it is reported as such rather than filled in.
///
/// The spans borrow execution-owned storage and are valid only for the
/// duration of the callback. A consumer that keeps an observation must copy
/// them.
struct MemoryAccessObservation {
  /// @brief Instruction mnemonic; points at static storage.
  std::string_view mnemonic;
  /// @brief Decoded operation identity, independent of its display spelling.
  Operation operation = Operation::Unknown;
  /// @brief Decoded addressing family before dynamic aperture resolution.
  MemoryAddressing addressing = MemoryAddressing::None;
  uint64_t pc = 0;              ///< PC of the issuing wavefront.
  uint32_t compute_unit_id = 0; ///< Component id of the compute unit that issued it.
  uint32_t dispatch_id = 0;
  uint32_t queue_id = 0; ///< Queue the dispatch was submitted to.
  uint32_t workgroup_id = 0;
  uint32_t wavefront_id = 0; ///< Wavefront slot within the compute unit.
  uint32_t process_id = 0;   ///< VMID of the address space the addresses live in.

  /// @brief The pipeline that took the access.
  ///
  /// @details UNKNOWN means no pipeline did. Every field below is then left at
  /// its default and means nothing; only the identity above and the mnemonic
  /// describe the instruction. Check this before reading anything else.
  MemoryRoute route = MemoryRoute::UNKNOWN;
  /// @brief Address space named by the decoded instruction.
  ///
  /// @details This is intentionally independent of @ref route. A FLAT access
  /// remains FLAT here after an aperture check routes it to GLOBAL or LOCAL;
  /// an explicit SCRATCH access remains distinguishable from FLAT lanes that
  /// resolved to scratch.
  DecodedMemorySpace decoded_space = DecodedMemorySpace::UNKNOWN;
  /// @brief Whether FLAT selected the uniform shared-aperture local route.
  ///
  /// @details True only when all requesting FLAT lanes use the shared aperture.
  /// Mixed requests leave this false even though their LDS addresses are also
  /// normalized. Use @ref flat_local_lane_mask and @ref flat_dds_lane_mask to
  /// account for shared-aperture traffic on either route.
  bool normalized_to_local = false;

  /// @brief Whether the access returns a value to registers.
  ///
  /// @details Not a statement about direction when @ref atomic_op is set: a
  /// returning atomic has this true and a non-returning one false, and both
  /// read and write the line. Split read from write traffic on the pair, not
  /// on this flag alone.
  bool is_load = true;
  /// @brief Atomic read-modify-write operation, NONE for a plain access.
  ///
  /// @details APPEND and CONSUME are wave-collapsing: the whole wavefront
  /// performs one 4-byte LDS read-modify-write at the first valid lane's
  /// address, and the per-lane addresses are all that address. Costing them
  /// per requesting lane over-reports by the lane count.
  AtomicOp atomic_op = AtomicOp::NONE;
  Mtype mtype = Mtype::RW;
  /// @brief The routing-selected counter for this access.
  ///
  /// @details Uniform shared FLAT selects its LDS counter. Mixed FLAT retains
  /// its VMEM counter here, while @ref VectorMemState::routed_issue_info carries
  /// both VMEM and LDS obligations. This scalar field does not describe the
  /// complete wait requirement; for mixed FLAT, consult the routed issue's
  /// counter_obligations().
  WaitCounterType wait_counter = WaitCounterType::VMCNT;

  /// @brief Lanes in the issuing wavefront; 1 for scalar, 0 when the route is
  ///        UNKNOWN and there is no wavefront width to report.
  uint32_t wavefront_size = 0;
  uint32_t element_size_bytes = 0; ///< Bytes per element.
  /// @brief Elements each participating lane moves, through one address set.
  ///
  /// @details A DS dual access has two address sets and moves this many
  /// through each; see @ref secondary_addresses.
  uint32_t elements_per_lane = 0;

  /// @brief Lanes the instruction issued with.
  ///
  /// @details Normally a snapshot of EXEC, but an ISA exception may replace it:
  /// a CDNA5 DS transpose load issues with every lane regardless of EXEC.
  uint64_t active_lane_mask = 0;
  /// @brief The architectural EXEC mask before instruction-specific lane rules.
  ///
  /// @details This normally equals @ref active_lane_mask. It differs for ISA
  /// operations such as CDNA5 transpose loads that execute with more lanes
  /// than the incoming EXEC mask selects, or GFX10 accesses suppressed by an
  /// unallocated destination. It is always limited to
  /// @ref wavefront_size lanes.
  uint64_t architectural_exec_lane_mask = 0;
  /// @brief Lanes whose address resolved for routing. Address-generation bounds
  ///        can remove lanes here; later backing checks can reject bytes from
  ///        a routed request without changing this mask.
  uint64_t valid_lane_mask = 0;
  /// @brief Lanes producing a nominal pipeline request, before backing checks.
  ///
  /// @details Wave64 transpose loads can fetch on behalf of more than one lane.
  /// GFX10 ordered count selects only the first valid lane for its contribution.
  uint64_t request_lane_mask = 0;
  /// GFX10 ordered count sends one wave-level GDS request at addresses[0], even
  /// with empty EXEC or an unallocated destination. request_lane_mask identifies
  /// its single VGPR contribution, if any. This mask identifies its VGPR writes.
  std::optional<uint64_t> ordered_count_result_lane_mask;
  /// @brief Lanes whose addresses are swizzled scratch; see
  ///        @ref scratch_element_stride_bytes. A FLAT wave can mix these with
  ///        global lanes.
  uint64_t scratch_lane_mask = 0;
  /// @brief Requesting FLAT lanes whose original addresses resolve to LDS.
  ///
  /// @details Computed before routing rewrites any address. This remains
  /// meaningful when a FLAT wave mixes LDS and non-LDS lanes on the global
  /// pipeline. It is a subset of @ref request_lane_mask, disjoint from
  /// @ref scratch_lane_mask and @ref flat_dds_lane_mask, and always zero for
  /// non-FLAT instructions.
  uint64_t flat_local_lane_mask = 0;
  /// @brief Requesting FLAT lanes whose original addresses resolve to DDS.
  ///
  /// @details GFX1250 splits its 4-GiB shared aperture at offset bit 31: the
  /// lower half is LDS and the upper half is direct data share (DDS). FFM
  /// reports both as LDS resources, but rejects DDS stores and atomics. This
  /// mask preserves that distinction on either functional route. It is always
  /// zero on other architectures, where shared-aperture lanes remain LDS.
  /// It is a subset of @ref request_lane_mask, disjoint from
  /// @ref scratch_lane_mask and @ref flat_local_lane_mask, and always zero for
  /// non-FLAT instructions.
  uint64_t flat_dds_lane_mask = 0;
  /// @brief Ordinary FLAT LDS requests rejected in full by allocation bounds.
  /// @details A subset of @ref flat_local_lane_mask. Addresses and nominal
  /// counter participation remain intact. RDNA1 through RDNA3.5 reject a lane
  /// when its whole transfer does not fit. On other targets the mask identifies
  /// lanes with no complete element in the allocation.
  uint64_t flat_local_oob_lane_mask = 0;
  /// @brief Exclusive allocation end for an ordinary FLAT LDS request.
  /// @details The captured workgroup limit includes the LDS base and scheduler
  /// rounding and stays fixed across retries. The observation clamps this limit
  /// to the backing size. Exclude @ref flat_local_oob_lane_mask before counting
  /// complete elements below this bound. Atomics require their whole element.
  /// Unset when no lane requests ordinary LDS through FLAT.
  std::optional<uint64_t> flat_local_allocation_end;
  /// @brief Byte stride between consecutive elements of a scratch lane. Zero
  ///        when the access is contiguous, which every non-scratch access is.
  ///
  /// @details Reported from the instruction's own state, so it is set on an
  /// atomic whose lanes are swizzled scratch even though the atomic path
  /// applies no stride.
  uint32_t scratch_element_stride_bytes = 0;

  bool non_temporal = false;    ///< Documented not to allocate in a cache honouring it.
  bool force_l1_bypass = false; ///< Request-side first-level lookup forced to miss.
  /// @brief Global load whose result is written to LDS rather than to VGPRs.
  ///
  /// @details The addresses reported here are the global side only. The LDS
  /// side -- the destination addresses, and the cluster multicast fan-out that
  /// can replicate the write to several workgroups' allocations -- is not part
  /// of this observation, so an LDS bandwidth or bank-conflict model cannot be
  /// built from these accesses.
  bool lds_destination = false;

  /// @brief Address each lane accesses, @ref wavefront_size entries.
  ///
  /// @details Only entries selected by @ref valid_lane_mask are meaningful.
  /// Streamout register operations leave this span and the byte-request masks empty.
  /// Ordinary FLAT LDS lanes report effective allocation addresses on either
  /// route, which can still be outside the LDS backing. CDNA5 DDS lanes also
  /// undergo LDS-base arithmetic, but their values identify neither a DDS
  /// backing location nor a valid LDS allocation address. DDS execution is
  /// unsupported; use @ref flat_dds_lane_mask to distinguish those lanes.
  /// Their original aperture addresses are in @ref pre_routing_addresses.
  std::span<const uint64_t> addresses;
  /// @brief Addresses before shared-aperture normalization, when it occurred.
  ///
  /// @details Empty when the observation required no normalization. Otherwise
  /// it has @ref wavefront_size entries corresponding one-for-one with @ref
  /// addresses; only entries selected by @ref valid_lane_mask are meaningful.
  /// The span is borrowed for the callback just like @ref addresses. A FLAT
  /// access rewritten through the shared aperture uses this to retain the
  /// original aperture addresses while @ref addresses reports the effective
  /// LDS allocation addresses. Both uniform and mixed FLAT execution use the
  /// same normalized addresses as the observation. CDNA5 DDS values are only
  /// arithmetic results, not backing addresses; requesting DDS lanes cause an
  /// unsupported-execution diagnostic and fault before any memory effects.
  std::span<const uint64_t> pre_routing_addresses;
  /// @brief Per-element lanes requesting memory traffic. Buffer bounds can
  ///        narrow later elements; block transfers can have arbitrary M0 holes.
  ///        These masks need not be monotonic. Empty means every element uses
  ///        @ref valid_lane_mask; otherwise there are @ref elements_per_lane masks.
  std::span<const uint64_t> element_lane_masks;
  /// @brief Addresses of the second access of a DS dual-access instruction.
  ///        Empty when the target issues only the first address set.
  ///
  /// @details Equal-offset GFX10 paired DS instructions issue a single access.
  /// The second access, when present, moves the same bytes per lane through the same
  /// lanes as the first, so an instruction with a non-empty set here moves
  /// twice @ref bytes_per_lane().
  std::span<const uint64_t> secondary_addresses;
  /// @brief Footprints of samples, gathers, multisample loads and paired BVH node reads.
  /// @details IMAGE_SAMPLE*, IMAGE_GATHER4* and IMAGE_MSAA_LOAD replace addresses with these
  /// footprints, including point samples. Each has wavefront_size addresses and a lane mask
  /// contained in request_lane_mask. Border/zero-weight taps have cleared masks.
  /// bytes_per_lane() is bytes per texel; all footprints share one instruction
  /// issue and one completion-counter event. A null resource or unbacked sampler
  /// uses the ordinary per-lane addresses span, empty footprints, and a zero
  /// request_lane_mask while retaining the instruction's completion counter.
  /// Paired BVH reads report each fetched 64-byte part as a separate footprint.
  std::span<const ImageSampleFootprint> image_sample_footprints;

  /// Workgroup range intersected with the LDS backing for CDNA2 DS,
  /// LDS-to-buffer sources and ordinary FLAT LDS requests. For FLAT, exclude
  /// @ref flat_local_oob_lane_mask from @ref flat_local_lane_mask before
  /// applying retained_bytes() to each LDS address set. Global lanes of a
  /// mixed FLAT instruction use their own backing.
  std::optional<LdsAllocationRange> lds_allocation;
  /// Issue-time LDS source addresses for LDS-to-buffer stores. Apply the
  /// allocation bound to each requesting lane's payload of bytes_per_lane()
  /// bytes. addresses continues to describe its global destination.
  std::span<const uint32_t> lds_source_addresses;

  /// Lanes with a suppressed native DS access, including the CDNA1 SRC2 read.
  /// Allocation bounds and coincident offsets suppress byte effects while
  /// nominal requests and register/counter dependencies remain observable.
  uint64_t ds_suppressed_lanes = 0;
  uint64_t ds2_suppressed_lanes = 0;

  /// @brief Nominal bytes each participating lane requests through one address
  ///        set, before backing rejection. Double it when @ref
  ///        secondary_addresses is non-empty.
  /// @details For image sampling this is bytes per texel footprint, not the
  /// instruction total. Count each image_sample_footprints lane mask separately.
  uint64_t bytes_per_lane() const {
    return static_cast<uint64_t>(element_size_bytes) * elements_per_lane;
  }

  /// @brief Every lane the wavefront has, whether it participated or not.
  uint64_t wavefront_lane_mask() const {
    return wavefront_size >= 64 ? ~uint64_t{0} : (uint64_t{1} << wavefront_size) - 1;
  }

  /// @brief Lanes EXEC masked off. They cost no traffic, but a model that
  ///        counted them would report a wave64 access for a wave that had
  ///        two lanes on.
  uint64_t inactive_lane_mask() const { return wavefront_lane_mask() & ~active_lane_mask; }

  /// @brief Lanes that issued but whose address the memory system will not use.
  ///
  /// @details Out of bounds, through an unmapped aperture, or belonging to an
  /// access denied wholesale -- a rejected access clears every valid lane
  /// while leaving the active ones, so all of them land here. Enumerated
  /// rather than approximated: a model has no basis for costing these, and the
  /// honest thing is to say how many there were.
  uint64_t unknown_lane_mask() const { return active_lane_mask & ~valid_lane_mask; }
};

} // namespace rocjitsu::amdgpu
