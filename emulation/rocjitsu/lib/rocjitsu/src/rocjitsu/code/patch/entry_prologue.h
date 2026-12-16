// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file entry_prologue.h
/// @brief The DBI kernel-entry prologue: reserved SGPR storage and its words.

#pragma once

#include "rocjitsu/code/analysis/liveness.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/code/patch/kernarg_extension.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace rocjitsu {

/// @brief Distinguish entry-branch reach limits from malformed placement coordinates.
enum class EntryPrologueErrorCode : uint8_t {
  None,
  InvalidPlan,
  UnsupportedControlTransferRange,
};

/// @brief Plan a branch from one word of an appended DBI entry stub.
///
/// @details Uses the shared SOPP branch calculation after checking the stub's
/// word-index addition. Only aligned, representable coordinates whose displacement
/// exceeds the signed 16-bit field report UnsupportedControlTransferRange. Invalid
/// coordinates and arithmetic overflow report InvalidPlan instead, so callers may
/// classify a placement capacity limit without hiding a malformed plan.
///
/// @param error_code Optional; set to None on success and a typed cause on failure.
[[nodiscard]] std::optional<int16_t>
plan_dbi_entry_branch(uint64_t stub_offset, std::size_t word_index, uint64_t target,
                      EntryPrologueErrorCode *error_code = nullptr);

/// @brief SGPRs the entry prologue reserves: a persistent pair plus an
///        entry-only temporary pair, allocated as one aligned run.
inline constexpr uint8_t kDbiEntryStorageRegisters = 4;

/// @brief SGPR pairs the DBI entry prologue owns for the life of the kernel.
struct DbiEntryStorage {
  uint16_t persistent_base = 0; ///< s[base:base+1], written at entry, read at every site.
  uint16_t entry_temp_base = 0; ///< s[base+2:base+3], live only inside the prologue.
};

/// @brief Lowest SGPR index above everything the kernel's own code and ABI name:
///        @ref explicit_ordinary_sgpr_bound at the kernel's wave size, folded
///        with the descriptor's user-SGPR block and its enabled system SGPRs
///        (workgroup IDs and workgroup info).
///
/// @details Deliberately not COMPUTE_PGM_RSRC1's SGPR count. That is an
/// allocation total whose tail can hold VCC, flat scratch, XNACK and granularity
/// padding, so starting new storage there can land in special-SGPR territory.
[[nodiscard]] uint32_t dbi_entry_storage_floor(KernelBlockScope blocks,
                                               const amdhsa::kernel_descriptor_t &desc,
                                               rocjitsu::IsaFamily arch);

/// @brief Choose the SGPR run the entry prologue owns, or fail closed.
///
/// @param blocks Every block reachable from the kernel entry. A partial scope
///        understates the floor and yields a run the kernel is already using.
/// @param desc The kernel's descriptor, read for its user-SGPR ABI.
/// @param arch ISA used to decode @p desc's USER_SGPR_COUNT layout.
/// @param kernel_sgpr_count The kernel's SGPR allocation. The run must fit
///        inside it, and on CDNA below its top @ref kCdnaSpecialSgprTailReserve
///        SGPRs, which can hold special registers; the allocation is not grown.
/// @param reserved Registers the caller has already spoken for, such as the
///        probe-call return-link pair. Skipped rather than treated as a floor,
///        so a kernel can place storage below them.
/// @param error_out Optional; filled with the reason on failure.
/// @returns The chosen storage, or nullopt when the allocation leaves no
///          aligned run of @ref kDbiEntryStorageRegisters above the floor, or
///          when @p blocks has `s_movrel*` access that the floor cannot bound.
[[nodiscard]] std::optional<DbiEntryStorage>
plan_dbi_entry_storage(KernelBlockScope blocks, const amdhsa::kernel_descriptor_t &desc,
                       rocjitsu::IsaFamily arch, uint32_t kernel_sgpr_count,
                       const RegisterSet &reserved, std::string *error_out = nullptr);

/// @brief The one payload DBI appends to a kernel's kernarg wrapper: a 64-bit
///        pointer the prologue loads into its persistent pair.
inline constexpr KernargExtensionPayloadLayout kDbiEntryPayloadLayout{.size = 8, .alignment = 8};

/// @brief Variant name DBI declares its kernarg extension under.
inline constexpr std::string_view kDbiKernargVariantName = "dbi";

/// @brief Payload name within that variant's record.
inline constexpr std::string_view kDbiEntryPayloadName = "dbi-log-buffer";

/// @brief Bounded software restoration of CDNA5 hardware-preloaded arguments.
struct DbiKernargPreload {
  uint32_t dwords = 0;
  uint32_t byte_offset = 0;
};

/// @brief Qualify the preload window restored by the DBI wrapper bootstrap.
/// @details A nonempty window requires a CDNA5 target (gfx1250 or gfx1251), only
/// the conventional kernarg pointer user property, an even window of at most 30
/// dwords, and USER_SGPR_COUNT equal to its two pointer words plus that window.
/// Ordinary system inputs and private frames are excluded. The source extent
/// must cover every loaded byte.
[[nodiscard]] std::optional<DbiKernargPreload>
plan_dbi_kernarg_preload(const amdhsa::kernel_descriptor_t &desc, rocjitsu::IsaFamily arch,
                         uint32_t original_kernarg_size, std::string *error_out = nullptr);

/// @brief Prologue words plus the wrapper offsets they encode.
///
/// @details The offsets are returned rather than recomputed by consumers because
/// they are baked into @ref words as immediates, so whoever writes the matching
/// `.rocjitsu.kernarg` record has something to check against.
struct DbiEntryPrologue {
  std::vector<uint32_t> words;
  std::optional<uint32_t> prepared_user_sgpr_count; ///< CP input count after software restoration.
  uint32_t original_kernarg_size = 0;               ///< Effective original argument extent.
  uint32_t payload_byte_offset = 0;                 ///< Wrapper offset of the DBI payload.
  uint32_t original_kernarg_pointer_offset = 0;     ///< Wrapper offset of the guest's pointer.
};

/// @brief Build the words that run before the kernel's first original instruction.
///
/// @details Loads the DBI payload pointer into the persistent pair and restores
/// the guest's original kernarg segment pointer, which the CP replaced with a
/// pointer to the rocjitsu wrapper. The emitted sequence is laid out in the
/// implementation. A qualified CDNA5 preload is then restored from the
/// original argument pointer. When prepared_user_sgpr_count is present, callers
/// must clear descriptor kernarg_preload and install that CP user-input count.
///
/// @param desc The kernel's raw descriptor. It must enable
///        ENABLE_SGPR_KERNARG_SEGMENT_PTR; a nonzero kernarg_size bounds the wrapper.
/// @param original_kernarg_size Metadata-derived argument extent when the
///        descriptor leaves KERNARG_SIZE unspecified; otherwise it must agree.
/// @param arch ISA to encode for, which sets the SMEM immediate range.
/// @param storage The run from @ref plan_dbi_entry_storage. Must be one
///        contiguous aligned run and must not overlap the kernarg segment pair.
/// @param error_out Optional; filled with the reason on failure.
/// @returns nullopt on a descriptor with no kernarg pointer, storage that is
///          misaligned, out of range, not one run, or overlapping, or a wrapper
///          whose offsets do not fit the target's SMEM immediate, or for a
///          non-AMDGPU architecture.
[[nodiscard]] std::optional<DbiEntryPrologue>
build_dbi_entry_prologue(const amdhsa::kernel_descriptor_t &desc, rocjitsu::IsaFamily arch,
                         DbiEntryStorage storage, std::string *error_out = nullptr,
                         std::optional<uint32_t> original_kernarg_size = std::nullopt);

/// @brief Everything a caller needs to place a prologue in one kernel: the
///        registers it owns and the words that fill them.
struct DbiEntryProloguePlan {
  DbiEntryStorage storage;
  DbiEntryPrologue prologue;
};

/// @brief Decide whether @p desc's kernel can carry an entry prologue, and plan
///        one if it can.
///
/// @details Composes @ref plan_dbi_entry_storage and @ref build_dbi_entry_prologue
/// with bounded CDNA5 software preload restoration. Other preload targets
/// remain unsupported. Placement needs the text rather than the descriptor.
///
/// @param blocks Every block reachable from the kernel entry.
/// @param desc The kernel's descriptor.
/// @param arch ISA to plan and encode for.
/// @param kernel_sgpr_count The kernel's SGPR allocation, which bounds the run.
/// @param reserved Registers the storage must avoid, such as the probe-call link
///        pairs and the probe bodies' own clobbers.
/// @param error_out Optional; filled with the reason on failure.
/// @returns nullopt for an unsupported preload protocol, or for any reason
///          the composed steps report.
[[nodiscard]] std::optional<DbiEntryProloguePlan>
plan_dbi_entry_prologue(KernelBlockScope blocks, const amdhsa::kernel_descriptor_t &desc,
                        rocjitsu::IsaFamily arch, uint32_t kernel_sgpr_count,
                        const RegisterSet &reserved, std::string *error_out = nullptr,
                        std::optional<uint32_t> original_kernarg_size = std::nullopt);

} // namespace rocjitsu
