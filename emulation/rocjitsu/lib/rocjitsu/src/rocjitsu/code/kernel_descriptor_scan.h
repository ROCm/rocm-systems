// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file kernel_descriptor_scan.h
/// @brief Shared AMDHSA kernel-descriptor discovery used by DBT and DBI.

#pragma once

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace rocjitsu {

/// @brief One AMDHSA kernel descriptor located in an ELF image.
struct KernelDescriptorInfo {
  uint64_t descriptor_file_offset =
      0;                   ///< File offset of the 64-byte descriptor in the supplied image.
  std::string kernel_name; ///< Symbol name minus the ".kd" suffix.
  /// Kernel entry relative to the selected executable section (usually .text).
  uint64_t entry_text_offset = 0;
  rocjitsu::amdhsa::kernel_descriptor_t descriptor{}; ///< Raw descriptor bytes.
  uint64_t descriptor_vaddr = 0; ///< ELF virtual address of the descriptor symbol.
};

/// @brief Legacy CDNA preload firmware enters 256 bytes beyond the ordinary entry.
inline constexpr uint64_t kKernargPreloadSkipBytes = 256;
[[nodiscard]] bool uses_kernarg_preload_firmware_skip(rocjitsu::IsaFamily arch);

/// @brief Derive hardware-entry candidates for one descriptor inside the text extent.
/// @details A missing/out-of-range candidate fails. The caller must verify every
/// candidate is a decoded instruction/block boundary before using it as a root.
/// Preloading adds a firmware entry on CDNA2 through CDNA4.
[[nodiscard]] std::optional<std::vector<uint64_t>>
kernel_hardware_entry_candidates(const KernelDescriptorInfo &kernel, rocjitsu::IsaFamily arch,
                                 uint64_t text_size);

/// @brief Whether @p symbol is an object ROCr loads as a kernel descriptor: an STT_OBJECT named
/// `*.kd`, a bare `.kd` included, of any size and any binding but local. ROCr also loads a `.kd`
/// of type STT_AMDGPU_HSA_KERNEL, which this does not match. @p strtab is the symbol table's
/// string table.
[[nodiscard]] bool declares_kernel_descriptor(const Elf64_Sym &symbol,
                                              std::span<const char> strtab);

/// @brief Whether the scan reads @p symbol as a kernel descriptor: a 64-byte object named
/// `<kernel>.kd` with a nonempty kernel name, global or, when @p include_weak is set, weak.
[[nodiscard]] bool names_kernel_descriptor(const Elf64_Sym &symbol, std::span<const char> strtab,
                                           bool include_weak);

/// @brief Virtual address of the kernel entry that the descriptor at @p file_offset names: the
/// value of @p symbol plus the descriptor's signed entry offset. Empty when the descriptor does
/// not fit in @p image or the sum is not representable.
[[nodiscard]] std::optional<uint64_t> kernel_descriptor_entry_vaddr(std::span<const uint8_t> image,
                                                                    uint64_t file_offset,
                                                                    const Elf64_Sym &symbol);

/// @brief File offset of the 64-byte kernel descriptor that @p symbol names.
/// @details Empty unless the section the symbol names exists, has file bytes (not SHT_NOBITS), lies
/// inside an image of @p image_size bytes, and holds the whole descriptor from the symbol's value.
/// A descriptor near its section's end therefore cannot reach into the next section, a symbol
/// without a section names no descriptor, and a zero-fill section's nominal file offset, which
/// may be another section's, is never read as one.
[[nodiscard]] std::optional<uint64_t>
kernel_descriptor_file_offset(std::span<const Elf64_Shdr> sections, uint64_t image_size,
                              const Elf64_Sym &symbol);

/// @brief Locate every ".kd" descriptor whose entry lands in a selected executable section.
///
/// @details text_offset and text_size identify the selected section's file range;
/// text_section_index optionally identifies its section header. The selected section
/// is usually .text. Walks .symtab/.dynsym, decodes each descriptor's file offset and
/// entry, drops entries outside the selected section's half-open virtual-address
/// range, and dedups by descriptor file offset. Returned entry_text_offset values
/// are relative to the selected section's virtual address. This discovery routine
/// is shared by DBT translation and DBI. It reads the supplied raw ELF image;
/// offsets refer to that image's layout, pre-growth when scanning an input object.
[[nodiscard]] std::vector<KernelDescriptorInfo>
scan_kernel_descriptors(std::span<const uint8_t> image, uint64_t text_offset, uint64_t text_size,
                        std::optional<size_t> text_section_index = std::nullopt,
                        bool include_weak = false);

/// @brief SGPRs at the top of a CDNA kernel's allocation that hold special
///        registers rather than ordinary ones.
///
/// @details On CDNA targets COMPUTE_PGM_RSRC1's SGPR count includes
/// FLAT_SCRATCH (N-6), XNACK_MASK (N-4) and VCC (N-2), which alias the
/// allocation's top six SGPRs, matching LLVM's getBaseReservedNumSGPRs.
inline constexpr uint32_t kCdnaSpecialSgprTailReserve = 6;

/// @brief Exclusive upper bound on the ordinary SGPRs of a kernel that allocates
///        @p kernel_sgpr_count SGPRs.
///
/// @details Excludes the CDNA special-register tail, then clamps to
/// REGISTER_SET_ALLOCATABLE_SGPRS. Zero when the allocation is no larger than
/// the tail.
[[nodiscard]] uint32_t ordinary_sgpr_bound(rocjitsu::IsaFamily arch, uint32_t kernel_sgpr_count);

/// @brief Wavefront size (32 or 64) the launch hardware interprets for @p desc.
///
/// @details CDNA is Wave64; gfx1250 is Wave32-only; RDNA opts into Wave32 via the
/// descriptor's ENABLE_WAVEFRONT_SIZE32 (a clear bit means Wave64). Shared by DBT
/// resource accounting and DBI descriptor decoding.
[[nodiscard]] uint8_t kernel_wavefront_size(rocjitsu::IsaFamily arch,
                                            const rocjitsu::amdhsa::kernel_descriptor_t &desc);

/// @brief AMDHSA descriptor encoding granule for GRANULATED_WORKITEM_VGPR_COUNT.
///
/// @details This is the descriptor-encoding granularity (kernel VGPR count =
/// (granulated + 1) * granule), not the physical VGPR allocation block. CDNA1 uses
/// 4, other CDNA 8, gfx1250 16, and RDNA is wave-size dependent: 8 for Wave32, 4
/// for Wave64. Shared by DBT resource accounting and DBI descriptor decoding.
[[nodiscard]] uint32_t descriptor_vgpr_granularity_for_wavefront(rocjitsu::IsaFamily arch,
                                                                 uint32_t wavefront_size);

/// @brief Decode COMPUTE_PGM_RSRC2.USER_SGPR_COUNT using the layout for @p arch.
[[nodiscard]] uint32_t
kernel_descriptor_user_sgpr_count(rocjitsu::IsaFamily arch,
                                  const rocjitsu::amdhsa::kernel_descriptor_t &desc);

/// @brief Encode COMPUTE_PGM_RSRC2.USER_SGPR_COUNT using the layout for @p arch.
void set_kernel_descriptor_user_sgpr_count(rocjitsu::IsaFamily arch,
                                           rocjitsu::amdhsa::kernel_descriptor_t &desc,
                                           uint32_t user_sgpr_count);

/// @brief USER_SGPR_COUNT plus the enabled system SGPRs in launch order.
///        RDNA4/CDNA5 supply workgroup IDs in TTMPs, placing WORKGROUP_INFO
///        directly after the user block. On other targets WORKGROUP_INFO
///        follows the enabled workgroup-ID SGPRs. The private-segment wave
///        offset is last on targets that append it.
///
/// @details One past the last SGPR the launch ABI writes, so DBT uses it as the
/// range to repair when it inserts a kernarg pointer into the user block, and
/// DBI as a floor below which it must not place framework storage.
///
/// ENABLE_PRIVATE_SEGMENT appends one wave-offset SGPR on absolute
/// flat-scratch targets (CDNA1/CDNA2 and RDNA1/RDNA2). Architected-flat-scratch
/// targets initialize FLAT_SCRATCH without appending an ordinary SGPR.
[[nodiscard]] uint32_t
kernel_descriptor_initial_sgpr_count(rocjitsu::IsaFamily arch,
                                     const rocjitsu::amdhsa::kernel_descriptor_t &desc);

/// @brief Does @p desc request a kernarg segment pointer in its user SGPRs?
[[nodiscard]] bool has_kernarg_segment_ptr(const rocjitsu::amdhsa::kernel_descriptor_t &desc);

/// @brief User-SGPR index the kernarg segment pointer would occupy in @p desc,
///        whether or not the descriptor enables it.
///
/// @note Answering for a descriptor that has not enabled the pointer is the
/// point: a caller inserting one needs the slot before setting the bit. Use
/// @ref kernarg_segment_ptr_sgpr to ask about a descriptor as it stands.
[[nodiscard]] uint16_t kernarg_segment_ptr_slot(const rocjitsu::amdhsa::kernel_descriptor_t &desc);

/// @brief User-SGPR index of @p desc's kernarg segment pointer, if it has one.
///
/// @warning Live only at the kernel entry: the register allocator reclaims the
/// pair after its last use. A consumer that needs the value later must capture
/// it at entry.
[[nodiscard]] std::optional<uint16_t>
kernarg_segment_ptr_sgpr(const rocjitsu::amdhsa::kernel_descriptor_t &desc);

/// @brief KERNARG_PRELOAD_SPEC_LENGTH: user SGPRs preloaded with kernarg dwords,
///        zero when the kernel does not use preloading.
[[nodiscard]] uint32_t kernarg_preload_length(const rocjitsu::amdhsa::kernel_descriptor_t &desc);

/// @brief KERNARG_PRELOAD_SPEC_OFFSET: first preloaded kernarg dword index.
[[nodiscard]] uint32_t kernarg_preload_offset(const rocjitsu::amdhsa::kernel_descriptor_t &desc);

} // namespace rocjitsu
