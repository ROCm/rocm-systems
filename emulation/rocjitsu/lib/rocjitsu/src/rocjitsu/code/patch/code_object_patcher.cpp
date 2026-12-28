// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/code_object_patcher.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/amdhsa_metadata.h"
#include "rocjitsu/code/dbt/kernel_descriptor_translator.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/code/kernel_descriptor_rsrc3.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "util/bit.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
// Standard library
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {

using KD = rocjitsu::amdhsa::kernel_descriptor_t;
namespace kd = rocjitsu::amdhsa;

[[nodiscard]] std::vector<Elf64_Shdr> read_section_headers(const std::vector<uint8_t> &image,
                                                           const Elf64_Ehdr &ehdr) {
  assert(ehdr.e_shentsize == sizeof(Elf64_Shdr) && "unsupported section header size");
  assert(ehdr.e_shoff + static_cast<uint64_t>(ehdr.e_shnum) * sizeof(Elf64_Shdr) <= image.size() &&
         "section header table out of bounds");

  std::vector<Elf64_Shdr> shdrs(ehdr.e_shnum);
  std::memcpy(shdrs.data(), image.data() + ehdr.e_shoff, shdrs.size() * sizeof(Elf64_Shdr));
  return shdrs;
}

[[nodiscard]] std::vector<Elf64_Phdr> read_program_headers(const std::vector<uint8_t> &image,
                                                           const Elf64_Ehdr &ehdr) {
  if (ehdr.e_phoff == 0 || ehdr.e_phnum == 0) {
    return {};
  }

  assert(ehdr.e_phentsize == sizeof(Elf64_Phdr) && "unsupported program header size");
  assert(ehdr.e_phoff + static_cast<uint64_t>(ehdr.e_phnum) * sizeof(Elf64_Phdr) <= image.size() &&
         "program header table out of bounds");

  std::vector<Elf64_Phdr> phdrs(ehdr.e_phnum);
  std::memcpy(phdrs.data(), image.data() + ehdr.e_phoff, phdrs.size() * sizeof(Elf64_Phdr));
  return phdrs;
}

template <typename Record>
[[nodiscard]] bool same_records(std::span<const Record> lhs, std::span<const Record> rhs) {
  return std::ranges::equal(std::as_bytes(lhs), std::as_bytes(rhs));
}

void write_elf_tables(std::vector<uint8_t> &image, const Elf64_Ehdr &ehdr,
                      std::span<const Elf64_Shdr> shdrs, std::span<const Elf64_Phdr> phdrs) {
  assert(image.size() >= sizeof(Elf64_Ehdr) && "ELF header out of bounds");
  std::memcpy(image.data(), &ehdr, sizeof(ehdr));

  assert(ehdr.e_shoff + shdrs.size() * sizeof(Elf64_Shdr) <= image.size() &&
         "section header table write out of bounds");
  std::memcpy(image.data() + ehdr.e_shoff, shdrs.data(), shdrs.size() * sizeof(Elf64_Shdr));

  if (!phdrs.empty()) {
    assert(ehdr.e_phoff + phdrs.size() * sizeof(Elf64_Phdr) <= image.size() &&
           "program header table write out of bounds");
    std::memcpy(image.data() + ehdr.e_phoff, phdrs.data(), phdrs.size() * sizeof(Elf64_Phdr));
  }
}

void insert_file_bytes(std::vector<uint8_t> &image, Elf64_Ehdr &ehdr,
                       std::vector<Elf64_Shdr> &shdrs, std::vector<Elf64_Phdr> &phdrs,
                       uint64_t file_offset, std::span<const uint8_t> bytes,
                       std::optional<size_t> grown_section_index, bool grow_load_at_segment_end) {
  assert(file_offset <= image.size() && "ELF insertion offset out of bounds");
  if (bytes.empty()) {
    return;
  }

  const uint64_t delta = bytes.size();
  image.insert(image.begin() + static_cast<std::ptrdiff_t>(file_offset), bytes.begin(),
               bytes.end());

  if (ehdr.e_shoff >= file_offset) {
    ehdr.e_shoff += delta;
  }
  if (ehdr.e_phoff != 0 && ehdr.e_phoff >= file_offset) {
    ehdr.e_phoff += delta;
  }

  // Sections at or after the insertion point move forward, except for the one
  // section that the caller is explicitly extending in place.
  for (size_t i = 0; i < shdrs.size(); ++i) {
    if (grown_section_index && i == *grown_section_index) {
      continue;
    }
    if (shdrs[i].sh_type == SHT_NULL) {
      continue;
    }
    if (shdrs[i].sh_offset >= file_offset) {
      shdrs[i].sh_offset += delta;
    }
  }

  for (Elf64_Phdr &phdr : phdrs) {
    const uint64_t old_end = phdr.p_offset + phdr.p_filesz;
    if (phdr.p_offset >= file_offset) {
      phdr.p_offset += delta;
      continue;
    }

    // If bytes are inserted inside a loaded segment, keep the segment covering
    // the shifted contents. When inserting exactly at the end, only the caller
    // that is adding executable cave bytes should grow the segment.
    const bool inside_segment = file_offset < old_end;
    const bool at_segment_end = grow_load_at_segment_end && file_offset == old_end;
    if (phdr.p_type == PT_LOAD && (inside_segment || at_segment_end)) {
      phdr.p_filesz += delta;
      phdr.p_memsz += delta;
    }
  }
}

[[nodiscard]] uint64_t align_up(uint64_t value, uint64_t alignment) {
  if (alignment <= 1) {
    return value;
  }
  const uint64_t remainder = value % alignment;
  return remainder == 0 ? value : value + alignment - remainder;
}

[[nodiscard]] std::optional<uint64_t>
padded_insertion_size(std::span<const Elf64_Shdr> shdrs, std::span<const Elf64_Phdr> phdrs,
                      uint64_t file_offset, uint64_t vaddr, size_t text_index,
                      uint64_t requested_size, uint64_t max_delta) {
  uint64_t alignment = sizeof(uint32_t);
  uint64_t largest_shifted_end = 0;
  const auto include_alignment = [&](uint64_t required) {
    if (required <= 1) {
      return true;
    }
    const std::optional<uint64_t> combined =
        util::checked_mul(alignment / std::gcd(alignment, required), required);
    if (!combined) {
      return false;
    }
    alignment = *combined;
    return true;
  };
  const auto include_extent = [&](uint64_t offset, uint64_t size) {
    const std::optional<uint64_t> end = util::checked_add(offset, size);
    if (!end) {
      return false;
    }
    largest_shifted_end = std::max(largest_shifted_end, *end);
    return true;
  };
  for (size_t index = 0; index < shdrs.size(); ++index) {
    const Elf64_Shdr &section = shdrs[index];
    if (index == text_index || section.sh_type == SHT_NULL) {
      continue;
    }
    const bool file_moves = section.sh_offset >= file_offset;
    const bool address_moves = (section.sh_flags & SHF_ALLOC) != 0 && section.sh_addr >= vaddr;
    // NOBITS has no file payload, but its offset field still moves with the tables.
    const bool file_backed = section.sh_type != SHT_NOBITS;
    if (((file_moves && file_backed) || address_moves) &&
        !include_alignment(section.sh_addralign)) {
      return std::nullopt;
    }
    if (file_moves && !include_extent(section.sh_offset, file_backed ? section.sh_size : 0)) {
      return std::nullopt;
    }
    if (address_moves && !include_extent(section.sh_addr, section.sh_size)) {
      return std::nullopt;
    }
  }
  // Keep the existing LOAD congruence rule as well as section alignment, even
  // when the object has no program headers or a LOAD's alignment is weaker.
  for (const Elf64_Phdr &phdr : phdrs) {
    if (phdr.p_offset >= file_offset) {
      if (!include_extent(phdr.p_offset, phdr.p_filesz) ||
          (phdr.p_type == PT_LOAD && !include_alignment(phdr.p_align))) {
        return std::nullopt;
      }
      if (phdr.p_vaddr < vaddr) {
        continue;
      }
    } else if (phdr.p_type != PT_LOAD || file_offset - phdr.p_offset > phdr.p_filesz) {
      continue;
    } else if (!include_extent(phdr.p_offset, phdr.p_filesz)) {
      return std::nullopt;
    }
    if (!include_extent(phdr.p_vaddr, phdr.p_memsz) ||
        !include_extent(phdr.p_paddr, phdr.p_memsz)) {
      return std::nullopt;
    }
  }
  const uint64_t remainder = requested_size % alignment;
  const std::optional<uint64_t> padded =
      util::checked_add(requested_size, remainder == 0 ? uint64_t{0} : alignment - remainder);
  if (!padded || *padded > max_delta ||
      *padded > std::numeric_limits<uint64_t>::max() - largest_shifted_end) {
    return std::nullopt;
  }
  return padded;
}

[[nodiscard]] std::optional<size_t> validated_text_section(std::span<const Elf64_Shdr> shdrs,
                                                           std::optional<size_t> text_index,
                                                           uint64_t text_offset,
                                                           uint64_t text_size) {
  if (!text_index || *text_index >= shdrs.size()) {
    return std::nullopt;
  }
  const Elf64_Shdr &text = shdrs[*text_index];
  if (text.sh_type == SHT_NOBITS || text.sh_offset != text_offset || text.sh_size != text_size) {
    return std::nullopt;
  }
  return text_index;
}

[[nodiscard]] bool target_supports_wave32(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2 ||
         arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
}

[[nodiscard]] bool target_uses_gfx10_plus_mode_bits(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2 ||
         arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
}

[[nodiscard]] bool target_uses_wgp_mode(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2 ||
         arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4;
}

[[nodiscard]] bool target_uses_gfx90a_accum_offset(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Cdna2 || arch == rocjitsu::IsaFamily::Cdna3 ||
         arch == rocjitsu::IsaFamily::Cdna4;
}

[[nodiscard]] bool target_clears_rsrc1_mode_bits(rocjitsu::IsaFamily arch) {
  // DX10_CLAMP and IEEE_MODE are deprecated on GFX12. Preserve them for GFX10
  // and GFX11 targets where they still affect floating-point behavior.
  return arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
}

[[nodiscard]] uint32_t target_default_inst_pref_size(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
                 arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5
             ? 2
             : 0;
}

[[nodiscard]] bool image_contains_range(size_t image_size, uint64_t file_offset, uint64_t size) {
  const uint64_t limit = static_cast<uint64_t>(image_size);
  return file_offset <= limit && size <= limit - file_offset;
}

bool load_mappings_preserve_text(std::span<const Elf64_Phdr> segments, size_t image_size,
                                 uint64_t text_offset, uint64_t text_vaddr, uint64_t text_size) {
  if (!image_contains_range(image_size, text_offset, text_size) ||
      text_size > std::numeric_limits<uint64_t>::max() - text_vaddr) {
    return false;
  }
  const uint64_t text_end = text_vaddr + text_size;
  bool has_load = false;
  bool has_full_backing = false;
  for (const Elf64_Phdr &segment : segments) {
    if (segment.p_type != PT_LOAD) {
      continue;
    }
    has_load = true;
    if ((segment.p_filesz != 0 &&
         !image_contains_range(image_size, segment.p_offset, segment.p_filesz)) ||
        segment.p_filesz > segment.p_memsz ||
        segment.p_memsz > std::numeric_limits<uint64_t>::max() - segment.p_vaddr) {
      return false;
    }
    const uint64_t overlap_begin = std::max(text_vaddr, segment.p_vaddr);
    const uint64_t overlap_end = std::min(text_end, segment.p_vaddr + segment.p_memsz);
    if (overlap_begin >= overlap_end) {
      continue;
    }
    // A distinct backing or zero-fill range must not acquire executable bytes.
    if (!elf_load_maps_file_range(segment, text_offset + (overlap_begin - text_vaddr),
                                  overlap_begin, overlap_end - overlap_begin)) {
      return false;
    }
    has_full_backing |= overlap_begin == text_vaddr && overlap_end == text_end;
  }
  // Every LOAD owning the insertion grows by the complete padded delta, so a
  // valid owner supplies the entire appended range. Preserve section-only use.
  return !has_load || has_full_backing;
}

bool load_extent_is_valid(const Elf64_Phdr &segment, size_t image_size) {
  return (segment.p_filesz == 0 ||
          image_contains_range(image_size, segment.p_offset, segment.p_filesz)) &&
         segment.p_filesz <= segment.p_memsz &&
         segment.p_memsz <= std::numeric_limits<uint64_t>::max() - segment.p_vaddr;
}

bool rocr_load_extents_fit_allocation(std::span<const Elf64_Phdr> segments, size_t image_size) {
  const Elf64_Phdr *first = nullptr;
  const Elf64_Phdr *last = nullptr;
  for (const Elf64_Phdr &segment : segments) {
    if (segment.p_type != PT_LOAD) {
      continue;
    }
    if (!load_extent_is_valid(segment, image_size)) {
      return false;
    }
    if (first == nullptr) {
      first = &segment;
    }
    last = &segment;
  }
  if (first == nullptr) {
    return true;
  }
  // ROCr LoadSizeV2 uses the last LOAD's end, not the maximum segment end.
  // LoadSegmentV2 bounds each memory extent relative to the first LOAD's VA.
  const uint64_t allocation_size = last->p_vaddr + last->p_memsz;
  for (const Elf64_Phdr &segment : segments) {
    if (segment.p_type != PT_LOAD) {
      continue;
    }
    if (segment.p_vaddr < first->p_vaddr) {
      return false;
    }
    const uint64_t offset = segment.p_vaddr - first->p_vaddr;
    if (offset > allocation_size || segment.p_memsz > allocation_size - offset) {
      return false;
    }
  }
  return true;
}

bool section_load_backing_is_preserved(std::span<const Elf64_Shdr> original_sections,
                                       std::span<const Elf64_Shdr> sections,
                                       std::span<const Elf64_Phdr> original_segments,
                                       std::span<const Elf64_Phdr> segments,
                                       size_t original_image_size, size_t image_size,
                                       size_t text_index) {
  if (original_sections.size() != sections.size() || original_segments.size() != segments.size()) {
    return false;
  }
  for (size_t index = 0; index < segments.size(); ++index) {
    if (original_segments[index].p_type == PT_LOAD &&
        (segments[index].p_type != PT_LOAD ||
         !load_extent_is_valid(original_segments[index], original_image_size) ||
         !load_extent_is_valid(segments[index], image_size))) {
      return false;
    }
  }
  for (size_t index = 0; index < original_sections.size(); ++index) {
    const Elf64_Shdr &original = original_sections[index];
    const Elf64_Shdr &section = sections[index];
    if (index == text_index || original.sh_type == SHT_NULL ||
        (original.sh_flags & SHF_ALLOC) == 0 || original.sh_size == 0) {
      continue;
    }
    const bool zero_fill = original.sh_type == SHT_NOBITS;
    if (section.sh_size != original.sh_size ||
        original.sh_size > std::numeric_limits<uint64_t>::max() - original.sh_addr ||
        section.sh_size > std::numeric_limits<uint64_t>::max() - section.sh_addr ||
        (!zero_fill &&
         (!image_contains_range(original_image_size, original.sh_offset, original.sh_size) ||
          !image_contains_range(image_size, section.sh_offset, section.sh_size)))) {
      return false;
    }
    for (size_t segment_index = 0; segment_index < original_segments.size(); ++segment_index) {
      const Elf64_Phdr &old_load = original_segments[segment_index];
      if (old_load.p_type != PT_LOAD) {
        continue;
      }
      const uint64_t load_begin = old_load.p_vaddr + (zero_fill ? old_load.p_filesz : 0);
      const uint64_t load_end =
          old_load.p_vaddr + (zero_fill ? old_load.p_memsz : old_load.p_filesz);
      const uint64_t begin = std::max(original.sh_addr, load_begin);
      const uint64_t end = std::min(original.sh_addr + original.sh_size, load_end);
      if (begin >= end) {
        continue;
      }
      const uint64_t section_offset = begin - original.sh_addr;
      const uint64_t size = end - begin;
      if (!zero_fill &&
          !elf_load_maps_file_range(old_load, original.sh_offset + section_offset, begin, size)) {
        return false;
      }
      const Elf64_Phdr &new_load = segments[segment_index];
      const uint64_t target = section.sh_addr + section_offset;
      if (zero_fill) {
        if (target < new_load.p_vaddr) {
          return false;
        }
        const uint64_t offset = target - new_load.p_vaddr;
        if (offset < new_load.p_filesz || offset > new_load.p_memsz ||
            size > new_load.p_memsz - offset) {
          return false;
        }
        for (const Elf64_Phdr &other : segments) {
          if (other.p_type == PT_LOAD && other.p_filesz != 0 &&
              target < other.p_vaddr + other.p_filesz && other.p_vaddr < target + size) {
            return false;
          }
        }
      } else if (!elf_load_maps_file_range(new_load, section.sh_offset + section_offset, target,
                                           size) ||
                 !elf_load_file_mappings_match_range(segments, section.sh_offset + section_offset,
                                                     target, size)) {
        return false;
      }
    }
  }
  return true;
}

/// @brief Read a kernel descriptor struct out of the in-memory image.
///
/// @returns nullopt if the descriptor does not fit within the image. Shared by
/// DBT's resource translation and DBI's narrower scratch-grow so both agree on
/// bounds checking and struct-sized copy.
[[nodiscard]] std::optional<KD> read_kernel_descriptor(std::span<const uint8_t> image,
                                                       uint64_t file_offset) {
  if (!image_contains_range(image.size(), file_offset, sizeof(KD))) {
    return std::nullopt;
  }
  KD desc;
  std::memcpy(&desc, image.data() + file_offset, sizeof(desc));
  return desc;
}

/// @brief Write a kernel descriptor struct back into the in-memory image.
///
/// @returns false if the descriptor does not fit within the image.
[[nodiscard]] bool write_kernel_descriptor(std::span<uint8_t> image, uint64_t file_offset,
                                           const KD &desc) {
  if (!image_contains_range(image.size(), file_offset, sizeof(KD))) {
    return false;
  }
  std::memcpy(image.data() + file_offset, &desc, sizeof(desc));
  return true;
}

/// @brief Write the translated resource fields into a descriptor.
///
/// @returns False when the request cannot be encoded without changing what the
/// kernel body may use, which the caller must surface as a failed translation.
[[nodiscard]] bool apply_kernel_descriptor_resource_translation(KD &desc,
                                                                const KdTranslation &translation,
                                                                rocjitsu::IsaFamily target_arch) {
  RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                     translation.target_vgpr_granulated);
  RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                     translation.target_sgpr_granulated);

  // LLVM's GFX6-GFX9 descriptor ABI reserves RSRC3; CDNA1 has no ACCUM_OFFSET.
  if (rsrc3_layout(target_arch) == Rsrc3Layout::Reserved) {
    desc.compute_pgm_rsrc3 = 0;
  }

  if (target_uses_gfx90a_accum_offset(target_arch) && translation.target_accvgpr_base != 0) {
    // GFX90A-style descriptors encode the first AccVGPR as (field + 1) * 4.
    // KernelDescriptorTranslator may move this base upward when semantic
    // lowering needs ordinary VGPR scratch above the source AccVGPR window, so
    // the patcher must write the recomputed base alongside the VGPR allocation.
    const uint32_t encoded_accum_offset = (translation.target_accvgpr_base / 4) - 1;
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc3, kd::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET,
                       encoded_accum_offset);
  }

  if (target_uses_gfx10_plus_mode_bits(target_arch)) {
    if (target_clears_rsrc1_mode_bits(target_arch)) {
      RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_ENABLE_DX10_CLAMP, 0);
      RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_ENABLE_IEEE_MODE, 0);
    }
    const uint32_t wgp_mode = target_uses_wgp_mode(target_arch) ? 1u : 0u;
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_WGP_MODE, wgp_mode);
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_MEM_ORDERED, 1);
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_FWD_PROGRESS, 1);
  }

  if (target_supports_wave32(target_arch)) {
    const uint32_t wave32 = translation.target_wave_size == 32 ? 1u : 0u;
    RJ_AMDHSA_BITS_SET(desc.kernel_code_properties,
                       kd::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, wave32);
  } else {
    RJ_AMDHSA_BITS_SET(desc.kernel_code_properties,
                       kd::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 0);
  }

  if (target_uses_gfx10_plus_mode_bits(target_arch)) {
    // RSRC3 is not one register; its layout differs per family. A source whose
    // layout does not match the target's must be rebuilt -- a GFX9/CDNA source
    // encodes ACCUM_OFFSET here, GFX10 has no INST_PREF_SIZE at all, and GFX11
    // disagrees with GFX12 on that field's width and on bits 10:11. When the
    // layouts do match, the word is the producing compiler's own
    // configuration -- INST_PREF_SIZE (its sizing of the instruction preload),
    // and on GFX12+ also GLG_EN, NAMED_BAR_CNT, ENABLE_DYNAMIC_VGPR, TCP_SPLIT
    // and ENABLE_DIDT_THROTTLE. None of those are DBT's to invent, and none of
    // them change meaning across a revision translation, so carry the word over
    // verbatim.
    //
    // Rebuilding it instead was a source of real corruption: it discarded
    // NAMED_BAR_CNT (set by 27 of 1036 kernels in the gfx1250 Gluon suites) and,
    // because INST_PREF_SIZE widens from 6 bits on GFX11 to 8 on GFX12+,
    // truncated any preload above 63 units -- 25% of those same kernels.
    const Rsrc3Layout target_layout = rsrc3_layout(target_arch);
    if (!rsrc3_carries_verbatim(translation.source_arch, target_arch)) {
      desc.compute_pgm_rsrc3 = 0;
      if (const uint32_t inst_pref = target_default_inst_pref_size(target_arch); inst_pref != 0) {
        set_inst_pref_size(desc.compute_pgm_rsrc3, target_arch, inst_pref);
      }
    } else if (rsrc3_layout_has_shared_vgpr_count(target_layout)) {
      // SHARED_VGPR_COUNT is the one carried field this function invalidates by
      // its own edits: it rewrites both the wave size and the RSRC1 VGPR
      // allocation that the field is constrained against. Per LLVM the count
      // must be 0 for wave32, and for wave64 must satisfy
      // (compute_pgm_rsrc1.vgprs + 1) * 4 + shared_vgpr_count * 8 <= 256.
      //
      // The count describes registers the unchanged kernel body uses, so a
      // smaller descriptor does not make the body need fewer of them. Clamping
      // the field to fit would therefore hand the target an allocation the body
      // overruns; refuse instead, the way LLVM refuses the same overcommit.
      // Resource planning reserves these blocks before choosing the allocation,
      // so reaching this point means the request was inconsistent.
      const uint32_t shared = RJ_AMDHSA_BITS_GET(
          desc.compute_pgm_rsrc3, kd::COMPUTE_PGM_RSRC3_GFX10_PLUS_SHARED_VGPR_COUNT);
      if (shared != 0) {
        if (translation.target_wave_size == 32) {
          return false;
        }
        const uint32_t granulated = RJ_AMDHSA_BITS_GET(
            desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT);
        const uint32_t arch_vgprs = (granulated + 1u) * 4u;
        if (arch_vgprs + rsrc3_shared_vgpr_reserved_registers(shared) > 256u) {
          return false;
        }
      }
    }
  } else if (target_uses_gfx90a_accum_offset(target_arch) && translation.target_accvgpr_base != 0) {
    // On GFX90A/GFX942/GFX950, AccVGPRs are placed by ACCUM_OFFSET rather than
    // by the ordinary VGPR count. KernelDescriptorTranslator decides whether the
    // base must move up to make room for semantic-lowering scratch; the patcher
    // only materializes that already-translated target base.
    assert(translation.target_accvgpr_base >= 4 &&
           "ACCUM_OFFSET base must encode at least 4 VGPRs");
    assert(translation.target_accvgpr_base % 4 == 0 && "ACCUM_OFFSET base must be 4-VGPR aligned");
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc3, kd::COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET,
                       (translation.target_accvgpr_base / 4 - 1));
  }

  desc.private_segment_fixed_size = translation.target_private_size;
  desc.group_segment_fixed_size = translation.target_lds_size;
  desc.kernarg_size = translation.target_kernarg_size;
  // `kernel_code_properties` is a 16-bit descriptor field. Keep this target ABI
  // bit update explicit so adding the DBT-only kernarg segment pointer cannot
  // be lost through integer-promotion surprises in the AMDHSA field macro.
  constexpr uint16_t kKernargSegmentPtrMask =
      static_cast<uint16_t>(kd::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR);
  if (translation.has_kernarg_segment_ptr) {
    desc.kernel_code_properties =
        static_cast<uint16_t>(desc.kernel_code_properties | kKernargSegmentPtrMask);
  } else {
    desc.kernel_code_properties =
        static_cast<uint16_t>(desc.kernel_code_properties & ~kKernargSegmentPtrMask);
  }
  // The AMDHSA descriptor must not carry a preprogrammed LDS_SIZE in RSRC2.
  // CP derives COMPUTE_PGM_RSRC2.LDS_SIZE from the dispatch packet's group
  // segment size, which already includes descriptor fixed LDS plus dispatch-time
  // dynamic LDS. Leaving a guest value here is especially bad for virtual-LDS
  // sidecars: their packet LDS is zero, but stale descriptor bits can still be
  // ORed into hardware command streams on some runtime paths.
  RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc2, kd::COMPUTE_PGM_RSRC2_GRANULATED_LDS_SIZE, 0);
  set_kernel_descriptor_user_sgpr_count(target_arch, desc, translation.target_user_sgpr_count);
  // Fixed private size can be zero for a kernel that requests its call stack
  // dynamically through the AQL packet. Preserve an existing scratch-enable
  // requirement and also enable it whenever DBT introduces fixed spill space.
  // The skipped-kernel path below intentionally clears the failed guest ABI.
  const uint32_t enable_private_segment =
      RJ_AMDHSA_BITS_GET(desc.compute_pgm_rsrc2, kd::COMPUTE_PGM_RSRC2_ENABLE_PRIVATE_SEGMENT) !=
                  0 ||
              translation.target_private_size != 0
          ? 1u
          : 0u;
  RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc2, kd::COMPUTE_PGM_RSRC2_ENABLE_PRIVATE_SEGMENT,
                     enable_private_segment);
  if (translation.skipped) {
    // Skipped kernels are target-ISA no-op stubs. Do not preserve the
    // failed guest kernel's descriptor ABI inputs: ROCR validates the resource
    // request before the stub can run, and stale kernarg/LDS/private settings
    // can prevent the stub from being loaded because resource validation fails.
    //
    // Keep the same non-resource defaults that amdclang emits for an empty
    // gfx942 kernel: IEEE/DX10 mode with both FP denorm modes enabled, plus
    // SGPR_WORKGROUP_ID_X. A completely zeroed RSRC1/RSRC2 looks smaller, but
    // it is not a reliable dispatchable descriptor on the runtime path used by
    // skipped-kernel stubs.
    desc.kernarg_size = 0;
    desc.compute_pgm_rsrc1 = 0;
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_FLOAT_DENORM_MODE_32, 3);
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_FLOAT_DENORM_MODE_16_64, 3);
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_ENABLE_DX10_CLAMP, 1);
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc1, kd::COMPUTE_PGM_RSRC1_ENABLE_IEEE_MODE, 1);
    desc.compute_pgm_rsrc3 = 0;
    desc.compute_pgm_rsrc2 = 0;
    RJ_AMDHSA_BITS_SET(desc.compute_pgm_rsrc2, kd::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
    desc.kernel_code_properties = 0;
    desc.kernarg_preload = 0;
  }
  return true;
}

[[nodiscard]] bool set_kernel_entry_from_vaddr(KD &desc, uint64_t descriptor_vaddr,
                                               uint64_t text_vaddr,
                                               uint64_t new_entry_text_offset) {
  if (descriptor_vaddr > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return false;
  }
  if (text_vaddr > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
      new_entry_text_offset >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - text_vaddr) {
    return false;
  }

  const int64_t entry_vaddr = static_cast<int64_t>(text_vaddr + new_entry_text_offset);
  const int64_t descriptor = static_cast<int64_t>(descriptor_vaddr);
  desc.kernel_code_entry_byte_offset = entry_vaddr - descriptor;
  return true;
}

void shift_symbols_in_moved_sections(std::vector<uint8_t> &image, const Elf64_Ehdr &ehdr,
                                     std::span<const Elf64_Shdr> shdrs,
                                     const std::vector<bool> &shift_section_vaddr, uint64_t delta) {
  assert(shdrs.size() == shift_section_vaddr.size() && "section shift map size mismatch");
  if (delta == 0 || ehdr.e_type == ET_REL) {
    return;
  }

  // ET_DYN symbol values are virtual addresses. Symbols bound to moved
  // allocated sections must track those sections' new virtual addresses.
  for (const Elf64_Shdr &symtab : shdrs) {
    if (symtab.sh_type != SHT_SYMTAB && symtab.sh_type != SHT_DYNSYM) {
      continue;
    }
    if (symtab.sh_entsize != sizeof(Elf64_Sym)) {
      continue;
    }
    if (!image_contains_range(image.size(), symtab.sh_offset, symtab.sh_size)) {
      continue;
    }

    const size_t count = symtab.sh_size / sizeof(Elf64_Sym);
    for (size_t i = 0; i < count; ++i) {
      const uint64_t symbol_offset = symtab.sh_offset + i * sizeof(Elf64_Sym);
      Elf64_Sym symbol{};
      std::memcpy(&symbol, image.data() + symbol_offset, sizeof(symbol));

      if (symbol.st_shndx == SHN_UNDEF || symbol.st_shndx == SHN_ABS ||
          symbol.st_shndx >= shdrs.size()) {
        continue;
      }
      if (!shift_section_vaddr[symbol.st_shndx]) {
        continue;
      }

      assert(symbol.st_value <= std::numeric_limits<uint64_t>::max() - delta &&
             "ELF symbol value overflow");
      symbol.st_value += delta;
      std::memcpy(image.data() + symbol_offset, &symbol, sizeof(symbol));
    }
  }
}

void grow_text_function_symbols(std::vector<uint8_t> &image, const Elf64_Ehdr &ehdr,
                                std::span<const Elf64_Shdr> shdrs, size_t text_index,
                                uint64_t old_text_size, uint64_t new_text_size) {
  if (new_text_size <= old_text_size) {
    return;
  }

  struct FunctionSymbol {
    uint64_t file_offset;
    uint64_t text_offset;
    Elf64_Sym symbol;
  };
  std::vector<FunctionSymbol> functions;
  uint64_t last_function_start = 0;
  const Elf64_Shdr &text = shdrs[text_index];
  for (const Elf64_Shdr &symtab : shdrs) {
    if (symtab.sh_type != SHT_SYMTAB && symtab.sh_type != SHT_DYNSYM) {
      continue;
    }
    if (symtab.sh_entsize != sizeof(Elf64_Sym)) {
      continue;
    }
    if (!image_contains_range(image.size(), symtab.sh_offset, symtab.sh_size)) {
      continue;
    }

    const size_t count = symtab.sh_size / sizeof(Elf64_Sym);
    for (size_t i = 0; i < count; ++i) {
      const uint64_t symbol_offset = symtab.sh_offset + i * sizeof(Elf64_Sym);
      Elf64_Sym symbol{};
      std::memcpy(&symbol, image.data() + symbol_offset, sizeof(symbol));

      if (symbol.st_shndx != text_index || elf_symbol_type(symbol.st_info) != kElfSymbolTypeFunc) {
        continue;
      }

      // ET_DYN symbols use virtual addresses; ET_REL symbols use section
      // offsets. Normalize both forms before comparing function ranges.
      uint64_t symbol_text_offset = symbol.st_value;
      if (ehdr.e_type != ET_REL) {
        if (symbol.st_value < text.sh_addr) {
          continue;
        }
        symbol_text_offset = symbol.st_value - text.sh_addr;
      }
      if (symbol_text_offset > old_text_size || symbol.st_size == 0 ||
          symbol.st_size > old_text_size - symbol_text_offset) {
        continue;
      }

      last_function_start = std::max(last_function_start, symbol_text_offset);
      functions.push_back(
          {.file_offset = symbol_offset, .text_offset = symbol_text_offset, .symbol = symbol});
    }
  }

  // ELF function extents are contiguous. Growing earlier functions would cover
  // inter-function alignment and other bodies, so extend only the tail aliases.
  for (FunctionSymbol &function : functions) {
    if (function.text_offset != last_function_start) {
      continue;
    }
    const uint64_t grown_size = new_text_size - function.text_offset;
    if (function.symbol.st_size >= grown_size) {
      continue;
    }
    function.symbol.st_size = grown_size;
    std::memcpy(image.data() + function.file_offset, &function.symbol, sizeof(function.symbol));
  }
}

struct TextPlacementIndex {
  std::unordered_map<uint64_t, uint64_t> target_by_source;
  std::unordered_set<uint64_t> conflicting_sources;
};

/// @brief Build the one source-to-output placement policy used by every text reference.
///
/// A shared source block can be emitted into multiple kernel-local bodies. The first
/// placement remains useful for unreferenced tooling/debug labels, but a runtime-dereferenced
/// ABS64 symbol or RELATIVE64 addend cannot safely choose among semantically distinct clones.
/// Construct this index once so named and anonymous runtime references cannot drift into
/// different ambiguity policies.
[[nodiscard]] std::optional<TextPlacementIndex>
build_text_placement_index(uint64_t old_text_size, uint64_t new_text_size,
                           std::span<const TextOffsetRelocation> relocations) {
  TextPlacementIndex placements;
  placements.target_by_source.reserve(relocations.size());
  placements.conflicting_sources.reserve(relocations.size());
  for (const TextOffsetRelocation &relocation : relocations) {
    if (relocation.source_offset > old_text_size || relocation.target_offset > new_text_size) {
      return std::nullopt;
    }
    auto [it, inserted] =
        placements.target_by_source.try_emplace(relocation.source_offset, relocation.target_offset);
    if (!inserted && it->second != relocation.target_offset) {
      placements.conflicting_sources.insert(relocation.source_offset);
    }
  }
  return placements;
}

[[nodiscard]] bool relocate_text_symbols(std::vector<uint8_t> &image, const Elf64_Ehdr &ehdr,
                                         std::span<const Elf64_Shdr> shdrs, size_t text_index,
                                         uint64_t old_text_size,
                                         const TextPlacementIndex &placements,
                                         bool require_every_text_symbol_mapped) {
  if (placements.target_by_source.empty()) {
    return true;
  }

  const Elf64_Shdr &text = shdrs[text_index];
  // Only referenced symbols are correctness-critical. Debug and tooling symbol
  // tables may contain labels in padding or unreachable bytes that DBT does not
  // emit, so requiring an offset-map entry for every text symbol would reject
  // otherwise translatable code objects. Index referenced symbols once here to
  // avoid an O(symbols * relocations) search below.
  std::unordered_map<size_t, std::unordered_set<uint32_t>> referenced_by_symtab;
  for (const Elf64_Shdr &relocs : shdrs) {
    if (relocs.sh_type != SHT_RELA || relocs.sh_entsize != sizeof(Elf64_Rela) ||
        !image_contains_range(image.size(), relocs.sh_offset, relocs.sh_size)) {
      continue;
    }
    const RocrRelocationSectionMode section_mode =
        classify_rocr_relocation_section(ehdr, shdrs, relocs);
    if (section_mode == RocrRelocationSectionMode::Malformed) {
      return false;
    }
    if (relocs.sh_link >= shdrs.size()) {
      continue;
    }
    const Elf64_Shdr &symtab = shdrs[relocs.sh_link];
    if (symtab.sh_entsize != sizeof(Elf64_Sym) ||
        !image_contains_range(image.size(), symtab.sh_offset, symtab.sh_size)) {
      continue;
    }
    // Admission processes complete records before a partial tail. Their symbol
    // references still require mappings when the text is rewritten.
    const size_t count = relocs.sh_size / sizeof(Elf64_Rela);
    for (size_t i = 0; i < count; ++i) {
      Elf64_Rela rela{};
      std::memcpy(&rela, image.data() + relocs.sh_offset + i * sizeof(rela), sizeof(rela));
      if (!elf_relocation_place_is_allocated(ehdr, shdrs, relocs, rela.r_offset)) {
        continue;
      }
      const uint32_t symbol_index = elf_reloc_sym(rela.r_info);
      if (symbol_index == 0 ||
          static_cast<uint64_t>(symbol_index) * sizeof(Elf64_Sym) + sizeof(Elf64_Sym) >
              symtab.sh_size) {
        continue;
      }
      Elf64_Sym symbol{};
      std::memcpy(&symbol, image.data() + symtab.sh_offset + symbol_index * sizeof(symbol),
                  sizeof(symbol));
      const TextSymbolRelocationAction action = classify_text_symbol_relocation(
          section_mode, rela.r_info, /*has_explicit_addend=*/true, rela.r_addend, symbol);
      if (symbol.st_shndx == text_index &&
          (action == TextSymbolRelocationAction::RequiresSymbolMapping ||
           action == TextSymbolRelocationAction::RequiresExecutableEntry)) {
        referenced_by_symtab[relocs.sh_link].insert(symbol_index);
      }
    }
  }

  for (size_t symtab_index = 0; symtab_index < shdrs.size(); ++symtab_index) {
    const Elf64_Shdr &symtab = shdrs[symtab_index];
    if (symtab.sh_type != SHT_SYMTAB && symtab.sh_type != SHT_DYNSYM) {
      continue;
    }
    if (symtab.sh_entsize != sizeof(Elf64_Sym) ||
        !image_contains_range(image.size(), symtab.sh_offset, symtab.sh_size)) {
      continue;
    }

    const size_t count = symtab.sh_size / sizeof(Elf64_Sym);
    for (size_t i = 0; i < count; ++i) {
      const uint64_t symbol_offset = symtab.sh_offset + i * sizeof(Elf64_Sym);
      Elf64_Sym symbol{};
      std::memcpy(&symbol, image.data() + symbol_offset, sizeof(symbol));
      if (symbol.st_shndx != text_index ||
          elf_symbol_type(symbol.st_info) == kElfSymbolTypeSection) {
        continue;
      }

      const auto referenced = referenced_by_symtab.find(symtab_index);
      // An unreferenced symbol normally may stay unmapped, because debug and tooling tables
      // legitimately label padding this translation does not emit. When the caller is relying on
      // every `.text` address being relocated, that tolerance is a hole: a host can resolve such a
      // symbol and hand the stale address back in, so such a symbol may not stay unmapped.
      //
      // The hole is only as wide as what a host can actually resolve, which is external linkage.
      // A local symbol names a compilation-unit-private body that no loader interface hands out,
      // so its address can only come from this object's own getpc builders or relocation addends --
      // and those are exactly what the caller's claim already accounts for, the builders through
      // the code-address audit and the addends through relocate_relative_text_addends(), which
      // still fails closed on an addend it cannot map. Requiring local symbols to map too would
      // refuse every separately compiled device library: RCCL's gfx1250 object carries 21446
      // function symbols, of which 12 are global, and its unreferenced locals are dead bodies no
      // scope needs to emit.
      const bool externally_resolvable =
          elf_symbol_is_externally_resolvable(symbol.st_info, symbol.st_other);
      const bool must_relocate =
          (require_every_text_symbol_mapped && externally_resolvable) ||
          (referenced != referenced_by_symtab.end() && referenced->second.contains(i));

      uint64_t source_text_offset = symbol.st_value;
      if (ehdr.e_type != ET_REL) {
        if (symbol.st_value < text.sh_addr) {
          if (must_relocate) {
            return false;
          }
          // The body this symbol names was not emitted, so its old st_value now points into
          // whatever got relocated onto that address. Left alone it masquerades as a function entry
          // on re-translation -- passing the sized-STT_FUNC filter and being adopted as a root that
          // the first pass never had. Undefine it instead: a symbol with no body is exactly what
          // this is, and saying so keeps the next pass's view identical to this one's.
          // An externally resolvable symbol is part of this object's interface -- HSA hands out
          // indirect-function symbols -- so undefining one would delete an exported entry, and
          // would also change what object_defines_only_kernels() sees on the next pass and with it
          // the kernarg fence. Only a symbol nothing outside can name may be dropped.
          //
          // This is reached only with strict mapping off, so nothing in this translation rests on
          // the promise that the symbol still names its body: an object that could make that
          // promise adopts these bodies up front, under the same predicate that grants it.
          // Refusing here instead was tried and is too strong -- it rejects objects that translate
          // correctly and never claimed anything about the symbol. What is left open is that its
          // st_value is now stale, which a later pass could rediscover as a sized STT_FUNC at an
          // offset that has moved; that hazard predates this change and is not closed here.
          if (externally_resolvable) {
            continue;
          }
          symbol.st_shndx = SHN_UNDEF;
          symbol.st_value = 0;
          symbol.st_size = 0;
          std::memcpy(image.data() + symbol_offset, &symbol, sizeof(symbol));
          continue;
        }
        source_text_offset = symbol.st_value - text.sh_addr;
      }
      if (source_text_offset > old_text_size) {
        if (must_relocate) {
          return false;
        }
        // The body this symbol names was not emitted, so its old st_value now points into
        // whatever got relocated onto that address. Left alone it masquerades as a function entry
        // on re-translation -- passing the sized-STT_FUNC filter and being adopted as a root that
        // the first pass never had. Undefine it instead: a symbol with no body is exactly what
        // this is, and saying so keeps the next pass's view identical to this one's.
        // An externally resolvable symbol is part of this object's interface -- HSA hands out
        // indirect-function symbols -- so undefining one would delete an exported entry, and would
        // also change what object_defines_only_kernels() sees on the next pass and with it the
        // kernarg fence. Only a symbol nothing outside can name may be dropped.
        //
        // This is reached only with strict mapping off, so nothing in this translation rests on the
        // promise that the symbol still names its body: an object that could make that promise
        // adopts these bodies up front, under the same predicate that grants it. Refusing here
        // instead was tried and is too strong -- it rejects objects that translate correctly and
        // never claimed anything about the symbol. What is left open is that its st_value is now
        // stale, which a later pass could rediscover as a sized STT_FUNC at an offset that has
        // moved; that hazard predates this change and is not closed here.
        if (externally_resolvable) {
          continue;
        }
        symbol.st_shndx = SHN_UNDEF;
        symbol.st_value = 0;
        symbol.st_size = 0;
        std::memcpy(image.data() + symbol_offset, &symbol, sizeof(symbol));
        continue;
      }
      if (must_relocate && placements.conflicting_sources.contains(source_text_offset)) {
        return false;
      }
      const auto relocated_start = placements.target_by_source.find(source_text_offset);
      if (relocated_start == placements.target_by_source.end()) {
        if (must_relocate) {
          return false;
        }
        // The body this symbol names was not emitted, so its old st_value now points into
        // whatever got relocated onto that address. Left alone it masquerades as a function entry
        // on re-translation -- passing the sized-STT_FUNC filter and being adopted as a root that
        // the first pass never had. Undefine it instead: a symbol with no body is exactly what
        // this is, and saying so keeps the next pass's view identical to this one's.
        // An externally resolvable symbol is part of this object's interface -- HSA hands out
        // indirect-function symbols -- so undefining one would delete an exported entry, and would
        // also change what object_defines_only_kernels() sees on the next pass and with it the
        // kernarg fence. Only a symbol nothing outside can name may be dropped.
        //
        // This is reached only with strict mapping off, so nothing in this translation rests on the
        // promise that the symbol still names its body: an object that could make that promise
        // adopts these bodies up front, under the same predicate that grants it. Refusing here
        // instead was tried and is too strong -- it rejects objects that translate correctly and
        // never claimed anything about the symbol. What is left open is that its st_value is now
        // stale, which a later pass could rediscover as a sized STT_FUNC at an offset that has
        // moved; that hazard predates this change and is not closed here.
        if (externally_resolvable) {
          continue;
        }
        symbol.st_shndx = SHN_UNDEF;
        symbol.st_value = 0;
        symbol.st_size = 0;
        std::memcpy(image.data() + symbol_offset, &symbol, sizeof(symbol));
        continue;
      }

      const uint64_t old_size = symbol.st_size;
      if (old_size <= old_text_size - source_text_offset) {
        const auto relocated_end = placements.target_by_source.find(source_text_offset + old_size);
        if (relocated_end != placements.target_by_source.end() &&
            relocated_end->second >= relocated_start->second) {
          symbol.st_size = relocated_end->second - relocated_start->second;
        }
      }
      symbol.st_value =
          ehdr.e_type == ET_REL ? relocated_start->second : text.sh_addr + relocated_start->second;
      std::memcpy(image.data() + symbol_offset, &symbol, sizeof(symbol));
    }
  }
  return true;
}

[[nodiscard]] bool relocate_relative_text_addends(
    std::vector<uint8_t> &image, const Elf64_Ehdr &ehdr, std::span<const Elf64_Shdr> shdrs,
    size_t text_index, uint64_t old_text_size, uint64_t new_text_size,
    const TextPlacementIndex &placements,
    const std::unordered_map<uint64_t, uint64_t> *canonical_code_pointer_placement) {
  if (placements.target_by_source.empty() || ehdr.e_type != ET_DYN) {
    return true;
  }

  const Elf64_Shdr &text = shdrs[text_index];
  for (const Elf64_Shdr &relocs : shdrs) {
    if (relocs.sh_type != SHT_RELA || relocs.sh_entsize != sizeof(Elf64_Rela) ||
        !image_contains_range(image.size(), relocs.sh_offset, relocs.sh_size)) {
      continue;
    }

    const size_t count = relocs.sh_size / sizeof(Elf64_Rela);
    for (size_t i = 0; i < count; ++i) {
      const uint64_t rela_offset = relocs.sh_offset + i * sizeof(Elf64_Rela);
      Elf64_Rela rela{};
      std::memcpy(&rela, image.data() + rela_offset, sizeof(rela));
      if (!elf_relocation_place_is_allocated(ehdr, shdrs, relocs, rela.r_offset)) {
        continue;
      }
      if (elf_reloc_type(rela.r_info) != R_AMDGPU_RELATIVE64 || rela.r_addend < 0) {
        continue;
      }

      const uint64_t addend = static_cast<uint64_t>(rela.r_addend);
      if (addend < text.sh_addr) {
        continue;
      }
      const uint64_t source_offset = addend - text.sh_addr;
      if (source_offset >= old_text_size) {
        continue;
      }

      // This addend IS dereferenced as a function pointer. If its source block was emitted at
      // conflicting placements across scopes, nothing drawn from the placement map alone is the
      // right answer -- a pointer holds one value and cannot choose between clones. The translator
      // settles that by nominating one clone canonical for each address-taken body, which is the
      // copy every stored pointer must name. Use it when the caller supplied one, and keep failing
      // closed when it did not.
      uint64_t canonical_target = 0;
      bool have_canonical = false;
      if (canonical_code_pointer_placement != nullptr) {
        const auto canonical = canonical_code_pointer_placement->find(source_offset);
        if (canonical != canonical_code_pointer_placement->end()) {
          canonical_target = canonical->second;
          have_canonical = true;
        }
      }
      if (placements.conflicting_sources.contains(source_offset) && !have_canonical) {
        return false;
      }
      const auto relocated = placements.target_by_source.find(source_offset);
      // Leaving an in-text addend unchanged would silently preserve a stale PC.
      // Compatibility was established from the relocation form, but final
      // materialization must also prove that this exact target was emitted.
      //
      // The proof is unconditional. A canonical entry says WHICH clone a stored pointer must name
      // when several were emitted; it is not evidence that any was. This helper takes the
      // canonical map as an independent input, so treating a canonical hit as its own proof would
      // let a stale or fabricated entry through -- the translator happens to derive both from the
      // same placements today, which is not something this function can check.
      if (relocated == placements.target_by_source.end()) {
        return false;
      }
      const uint64_t placement = have_canonical ? canonical_target : relocated->second;
      // Whichever clone was chosen still has to lie inside the text actually emitted.
      if (placement > new_text_size) {
        return false;
      }
      if (placement > std::numeric_limits<uint64_t>::max() - text.sh_addr) {
        return false;
      }
      const uint64_t target_addend = text.sh_addr + placement;
      if (target_addend > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return false;
      }
      rela.r_addend = static_cast<int64_t>(target_addend);
      std::memcpy(image.data() + rela_offset, &rela, sizeof(rela));
    }
  }
  return true;
}

[[nodiscard]] bool relocation_place_was_moved(uint64_t place, std::span<const Elf64_Shdr> shdrs,
                                              const std::vector<bool> &shift_section_vaddr,
                                              uint64_t delta) {
  // shdrs already contains the new addresses, so recover the previous range
  // before deciding whether an ET_DYN relocation place moved.
  for (size_t i = 0; i < shdrs.size(); ++i) {
    if (!shift_section_vaddr[i]) {
      continue;
    }

    // Shifted sections were moved forward by exactly delta, so their new
    // address must be large enough to recover the pre-insert range.
    assert(shdrs[i].sh_addr >= delta && "moved section address underflow");
    const uint64_t old_addr = shdrs[i].sh_addr - delta;
    if (place >= old_addr && place < old_addr + shdrs[i].sh_size) {
      return true;
    }
  }
  return false;
}

/// @brief Rewrite the relocation fields that name addresses past the growing `.text`, as @p plan
/// moves them, in every relocation whose write address is an address: the write address, and an
/// `R_AMDGPU_RELATIVE64` addend at or above the old `.text` end.
///
/// @details The loader computes a relative relocation as load bias plus addend, so an addend naming
/// moved storage must move with it. Without that, a C++ object's vptr slot is written with the
/// pre-growth vtable address. Addends into `.text` name code, which
/// relocate_relative_text_addends() moves through the block placement map instead, as
/// relocate_text_symbols() moves the `.text` symbols other records name. Both find these records
/// through sections and see every loader write, because each lies in an allocated data section
/// (ElfAssumption::LoaderWritesInData). A record the loader ignores makes no write, so the plan
/// moves its write address when it can and leaves it otherwise. Runs before any byte moves and
/// writes nothing unless the plan can carry every other address.
[[nodiscard]] bool relocate_addresses_past_text(std::vector<uint8_t> &image, const Elf64_Ehdr &ehdr,
                                                std::span<const Elf64_Shdr> shdrs,
                                                const TextGrowthPlan &plan) {
  struct Rewrite {
    uint64_t file_offset = 0;
    Elf64_Rela record = {};
    uint64_t size = 0;
  };
  std::vector<Rewrite> rewrites;
  TextGrowthRefusal reason = TextGrowthRefusal::InvalidLayout;
  for (const Elf64_Shdr &relocs : shdrs) {
    const bool has_addends = relocs.sh_type == SHT_RELA;
    if ((!has_addends && relocs.sh_type != SHT_REL) ||
        relocs.sh_entsize != (has_addends ? sizeof(Elf64_Rela) : sizeof(Elf64_Rel)) ||
        !image_contains_range(image.size(), relocs.sh_offset, relocs.sh_size)) {
      continue;
    }
    // ET_DYN places are virtual addresses unless the section targets nonallocated metadata.
    const bool places_are_addresses =
        ehdr.e_type == ET_DYN &&
        (relocs.sh_info == SHN_UNDEF ||
         (relocs.sh_info < shdrs.size() && (shdrs[relocs.sh_info].sh_flags & SHF_ALLOC) != 0));
    const RocrRelocationSectionMode mode = classify_rocr_relocation_section(ehdr, shdrs, relocs);
    const size_t count = relocs.sh_size / relocs.sh_entsize;
    for (size_t i = 0; i < count; ++i) {
      const uint64_t file_offset = relocs.sh_offset + i * relocs.sh_entsize;
      Elf64_Rela record{};
      std::memcpy(&record, image.data() + file_offset, relocs.sh_entsize);
      const Elf64_Rela original = record;
      if (places_are_addresses && has_addends &&
          elf_reloc_type(record.r_info) == R_AMDGPU_RELATIVE64 && record.r_addend >= 0 &&
          static_cast<uint64_t>(record.r_addend) >= plan.text_end_vaddr()) {
        const FailureOr<uint64_t> addend =
            plan.relocated(static_cast<uint64_t>(record.r_addend), reason);
        if (addend.failed() ||
            addend.value() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          return false;
        }
        record.r_addend = static_cast<int64_t>(addend.value());
      }
      if (places_are_addresses) {
        const FailureOr<uint64_t> place = plan.relocated_place(record.r_offset, reason);
        if (place.failed()) {
          if (classify_rocr_none_relocation(mode, record.r_info) ==
              RocrNoneRelocationAction::Ignored) {
            continue;
          }
          return false;
        }
        record.r_offset = place.value();
      }
      if (record.r_offset != original.r_offset || record.r_addend != original.r_addend) {
        rewrites.push_back(
            {.file_offset = file_offset, .record = record, .size = relocs.sh_entsize});
      }
    }
  }
  for (const Rewrite &rewrite : rewrites) {
    std::memcpy(image.data() + rewrite.file_offset, &rewrite.record, rewrite.size);
  }
  return true;
}

void shift_relocation_offsets_in_moved_sections(std::vector<uint8_t> &image, const Elf64_Ehdr &ehdr,
                                                std::span<const Elf64_Shdr> shdrs,
                                                const std::vector<bool> &shift_section_vaddr,
                                                uint64_t delta) {
  assert(shdrs.size() == shift_section_vaddr.size() && "section shift map size mismatch");
  if (delta == 0 || ehdr.e_type != ET_DYN) {
    return;
  }

  // AMDHSA uses Elf64_Rela records, and ET_DYN relocation r_offset is the
  // relocated storage address. Any relocation whose place is inside a section we
  // moved must track that section's new virtual address.
  for (const Elf64_Shdr &relocs : shdrs) {
    if (relocs.sh_type != SHT_RELA && relocs.sh_type != SHT_REL) {
      continue;
    }
    if (!image_contains_range(image.size(), relocs.sh_offset, relocs.sh_size)) {
      continue;
    }

    if (relocs.sh_type == SHT_RELA) {
      if (relocs.sh_entsize != sizeof(Elf64_Rela)) {
        continue;
      }
      const size_t count = relocs.sh_size / sizeof(Elf64_Rela);
      for (size_t i = 0; i < count; ++i) {
        const uint64_t offset = relocs.sh_offset + i * sizeof(Elf64_Rela);
        Elf64_Rela rela{};
        std::memcpy(&rela, image.data() + offset, sizeof(rela));
        if (!relocation_place_was_moved(rela.r_offset, shdrs, shift_section_vaddr, delta)) {
          continue;
        }
        assert(rela.r_offset <= std::numeric_limits<uint64_t>::max() - delta &&
               "ELF relocation offset overflow");
        rela.r_offset += delta;
        std::memcpy(image.data() + offset, &rela, sizeof(rela));
      }
      continue;
    }

    if (relocs.sh_entsize != sizeof(Elf64_Rel)) {
      continue;
    }
    const size_t count = relocs.sh_size / sizeof(Elf64_Rel);
    for (size_t i = 0; i < count; ++i) {
      const uint64_t offset = relocs.sh_offset + i * sizeof(Elf64_Rel);
      Elf64_Rel rel{};
      std::memcpy(&rel, image.data() + offset, sizeof(rel));
      if (!relocation_place_was_moved(rel.r_offset, shdrs, shift_section_vaddr, delta)) {
        continue;
      }
      assert(rel.r_offset <= std::numeric_limits<uint64_t>::max() - delta &&
             "ELF relocation offset overflow");
      rel.r_offset += delta;
      std::memcpy(image.data() + offset, &rel, sizeof(rel));
    }
  }
}

// AMDHSA descriptors are named "<kernel>.kd". An unnamed 64-byte global object is ambiguous, so
// the ABI suffix is required instead of treating stripped or minimized symbol records as
// descriptors.
[[nodiscard]] bool has_kernel_descriptor_name(const Elf64_Sym &symbol, const char *strtab,
                                              size_t strtab_size) {
  if (strtab == nullptr || strtab_size == 0 || symbol.st_name == 0) {
    return false;
  }
  if (symbol.st_name >= strtab_size) {
    return false;
  }

  const char *name = strtab + symbol.st_name;
  const size_t len = strnlen(name, strtab_size - symbol.st_name);
  return len > 3 && std::memcmp(name + len - 3, ".kd", 3) == 0;
}

[[nodiscard]] bool kernel_descriptor_symbol(const Elf64_Sym &symbol, const char *strtab,
                                            size_t strtab_size) {
  if (symbol.st_size != sizeof(KD)) {
    return false;
  }

  // AMDHSA kernel descriptors are global object symbols. This keeps other
  // sizeof(KD) data objects from being treated as descriptors by accident.
  if (elf_symbol_type(symbol.st_info) != kElfSymbolTypeObject ||
      elf_symbol_bind(symbol.st_info) != kElfSymbolBindGlobal) {
    return false;
  }
  return has_kernel_descriptor_name(symbol, strtab, strtab_size);
}

// File offset of the kernel descriptor @p symbol names, when the patcher can repair its entry
// offset: kernel_descriptor_symbol() holds and the descriptor bytes lie in the image, in the
// section the symbol names. The ElfAssumption check and the repair both use it, so they recognize
// the same descriptors.
[[nodiscard]] std::optional<uint64_t>
repairable_kernel_descriptor(std::span<const uint8_t> image, std::span<const Elf64_Shdr> shdrs,
                             const Elf64_Sym &symbol, const char *strtab, size_t strtab_size) {
  if (!kernel_descriptor_symbol(symbol, strtab, strtab_size) || symbol.st_shndx == SHN_UNDEF ||
      symbol.st_shndx == SHN_ABS || symbol.st_shndx >= shdrs.size()) {
    return std::nullopt;
  }
  return kernel_descriptor_file_offset(shdrs, image.size(), symbol);
}

// The string table a symbol table links to, or an empty span when the link or its bytes are
// outside the image.
[[nodiscard]] std::span<const char> symbol_string_table(std::span<const uint8_t> image,
                                                        std::span<const Elf64_Shdr> shdrs,
                                                        const Elf64_Shdr &symtab) {
  if (symtab.sh_link >= shdrs.size()) {
    return {};
  }
  const Elf64_Shdr &strtab = shdrs[symtab.sh_link];
  if (!image_contains_range(image.size(), strtab.sh_offset, strtab.sh_size)) {
    return {};
  }
  return {reinterpret_cast<const char *>(image.data() + strtab.sh_offset),
          static_cast<size_t>(strtab.sh_size)};
}

void adjust_kernel_descriptor_entry_offsets_in_moved_sections(
    std::vector<uint8_t> &image, std::span<const Elf64_Shdr> shdrs,
    const std::vector<bool> &shift_section_vaddr, uint64_t delta) {
  assert(shdrs.size() == shift_section_vaddr.size() && "section shift map size mismatch");
  if (delta == 0) {
    return;
  }

  // KERNEL_CODE_ENTRY_BYTE_OFFSET is relative to the descriptor address, not to
  // .text. When a .kd object lives in a shifted allocated section, preserve the
  // same absolute entry PC by subtracting the descriptor section's VA delta.
  std::unordered_set<uint64_t> adjusted_file_offsets;
  for (const Elf64_Shdr &symtab : shdrs) {
    if (symtab.sh_type != SHT_SYMTAB && symtab.sh_type != SHT_DYNSYM) {
      continue;
    }
    if (symtab.sh_entsize != sizeof(Elf64_Sym)) {
      continue;
    }
    if (!image_contains_range(image.size(), symtab.sh_offset, symtab.sh_size)) {
      continue;
    }

    const std::span<const char> strtab = symbol_string_table(image, shdrs, symtab);
    const size_t count = symtab.sh_size / sizeof(Elf64_Sym);
    for (size_t i = 0; i < count; ++i) {
      const uint64_t symbol_offset = symtab.sh_offset + i * sizeof(Elf64_Sym);
      Elf64_Sym symbol{};
      std::memcpy(&symbol, image.data() + symbol_offset, sizeof(symbol));

      const std::optional<uint64_t> file_offset =
          repairable_kernel_descriptor(image, shdrs, symbol, strtab.data(), strtab.size());
      if (!file_offset || !shift_section_vaddr[symbol.st_shndx]) {
        continue;
      }
      if (!adjusted_file_offsets.insert(*file_offset).second) {
        continue;
      }

      KD desc{};
      std::memcpy(&desc, image.data() + *file_offset, sizeof(desc));
      assert(delta <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
             "kernel descriptor shift too large");
      desc.kernel_code_entry_byte_offset -= static_cast<int64_t>(delta);
      std::memcpy(image.data() + *file_offset, &desc, sizeof(desc));
    }
  }
}

// Storage that text growth moves: allocated sections at or above the old `.text` end, and
// segments whose address and file bytes both follow `.text`. The moved range starts at the lowest
// nonempty one of them.
struct MovedStorage {
  std::vector<bool> sections;
  std::vector<bool> segments;
  std::optional<uint64_t> start;
};

[[nodiscard]] MovedStorage moved_storage(std::span<const Elf64_Shdr> shdrs,
                                         std::span<const Elf64_Phdr> phdrs, size_t text_index,
                                         uint64_t text_end_vaddr, uint64_t text_end_file) {
  MovedStorage moved{.sections = std::vector<bool>(shdrs.size(), false),
                     .segments = std::vector<bool>(phdrs.size(), false),
                     .start = std::nullopt};
  const auto include_start = [&](uint64_t vaddr) {
    moved.start = moved.start ? std::min(*moved.start, vaddr) : vaddr;
  };
  for (size_t i = 0; i < shdrs.size(); ++i) {
    if (i == text_index || shdrs[i].sh_type == SHT_NULL) {
      continue;
    }
    if ((shdrs[i].sh_flags & SHF_ALLOC) != 0 && shdrs[i].sh_addr >= text_end_vaddr) {
      moved.sections[i] = true;
      if (shdrs[i].sh_size != 0) {
        include_start(shdrs[i].sh_addr);
      }
    }
  }
  for (size_t i = 0; i < phdrs.size(); ++i) {
    const Elf64_Phdr &segment = phdrs[i];
    if (segment.p_vaddr >= text_end_vaddr && segment.p_offset >= text_end_file) {
      moved.segments[i] = true;
      if (segment.p_type == PT_LOAD && segment.p_memsz != 0) {
        include_start(segment.p_vaddr);
      }
    }
  }
  return moved;
}

// True if [vaddr, vaddr + size) lies inside one allocated, non-executable section.
[[nodiscard]] bool write_in_one_data_section(std::span<const Elf64_Shdr> shdrs, uint64_t vaddr,
                                             uint64_t size) {
  return std::ranges::any_of(shdrs, [&](const Elf64_Shdr &section) {
    return (section.sh_flags & SHF_ALLOC) != 0 && (section.sh_flags & SHF_EXECINSTR) == 0 &&
           vaddr >= section.sh_addr && size <= section.sh_size &&
           vaddr - section.sh_addr <= section.sh_size - size;
  });
}

// Whether @p obj has no code (ElfAssumption::ContainsCode). ROCr starts a kernel wherever a loaded
// descriptor's entry points, whatever the section flags, so a descriptor is code: an object
// declares_kernel_descriptor() matches, or a defined STT_AMDGPU_HSA_KERNEL symbol, which ROCr loads
// whatever its name or binding. An unreadable symbol table counts as code, so the checks that
// follow report it.
[[nodiscard]] bool contains_no_code(const AmdGpuCodeObject &obj) {
  if (!std::ranges::all_of(obj.allocated_executable_sections(),
                           [](const Section *section) { return section->size() == 0; })) {
    return false;
  }
  const std::span<const uint8_t> image(reinterpret_cast<const uint8_t *>(obj.image_data()),
                                       obj.image_size());
  if (image.size() < sizeof(Elf64_Ehdr)) {
    return false;
  }
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  const std::optional<std::vector<Elf64_Shdr>> shdrs =
      read_elf_table<Elf64_Shdr>(image, header.e_shoff, header.e_shnum, header.e_shentsize);
  if (header.e_shentsize != sizeof(Elf64_Shdr) || !shdrs) {
    return false;
  }
  for (const Elf64_Shdr &symtab : *shdrs) {
    if (symtab.sh_type != SHT_SYMTAB && symtab.sh_type != SHT_DYNSYM) {
      continue;
    }
    const std::optional<std::vector<Elf64_Sym>> symbols = read_elf_table<Elf64_Sym>(
        image, symtab.sh_offset, symtab.sh_size / sizeof(Elf64_Sym), symtab.sh_entsize);
    if (symtab.sh_entsize != sizeof(Elf64_Sym) || !symbols) {
      return false;
    }
    const std::span<const char> strtab = symbol_string_table(image, *shdrs, symtab);
    if (std::ranges::any_of(*symbols, [&](const Elf64_Sym &symbol) {
          return symbol.st_shndx != SHN_UNDEF &&
                 (elf_symbol_type(symbol.st_info) == kElfSymbolTypeAmdGpuHsaKernel ||
                  declares_kernel_descriptor(symbol, strtab));
        })) {
      return false;
    }
  }
  return true;
}

// The first ElfAssumption @p obj does not satisfy.
[[nodiscard]] std::optional<ElfAssumption> violated_elf_assumption(const AmdGpuCodeObject &obj) {
  if (!obj.is_valid()) {
    return ElfAssumption::WellFormedTables;
  }
  if (contains_no_code(obj)) {
    return ElfAssumption::ContainsCode;
  }
  const std::vector<const Section *> &text = obj.text_sections();
  const std::vector<const Section *> &executable = obj.allocated_executable_sections();
  if (text.size() != 1 || executable.size() != 1 || text.front() != executable.front() ||
      !text.front()->sectionHeaderIndex() || text.front()->size() == 0) {
    return ElfAssumption::OneExecutableText;
  }

  const std::span<const uint8_t> image(reinterpret_cast<const uint8_t *>(obj.image_data()),
                                       obj.image_size());
  if (image.size() < sizeof(Elf64_Ehdr)) {
    return ElfAssumption::WellFormedTables;
  }
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  if (header.e_type != ET_DYN) {
    return ElfAssumption::LinkedSharedObject;
  }
  if (header.e_shentsize != sizeof(Elf64_Shdr) ||
      (header.e_phnum != 0 && header.e_phentsize != sizeof(Elf64_Phdr))) {
    return ElfAssumption::WellFormedTables;
  }
  const std::optional<std::vector<Elf64_Shdr>> shdrs =
      read_elf_table<Elf64_Shdr>(image, header.e_shoff, header.e_shnum, header.e_shentsize);
  const std::optional<std::vector<Elf64_Phdr>> phdrs =
      read_elf_table<Elf64_Phdr>(image, header.e_phoff, header.e_phnum, header.e_phentsize);
  const size_t text_index = *text.front()->sectionHeaderIndex();
  if (!shdrs || !phdrs || text_index >= shdrs->size()) {
    return ElfAssumption::WellFormedTables;
  }
  const Elf64_Shdr &text_header = (*shdrs)[text_index];
  if (text_header.sh_size > std::numeric_limits<uint64_t>::max() - text_header.sh_addr ||
      text_header.sh_size > std::numeric_limits<uint64_t>::max() - text_header.sh_offset) {
    return ElfAssumption::WellFormedTables;
  }
  const uint64_t text_end_vaddr = text_header.sh_addr + text_header.sh_size;
  const uint64_t text_end_file = text_header.sh_offset + text_header.sh_size;
  const MovedStorage moved =
      moved_storage(*shdrs, *phdrs, text_index, text_end_vaddr, text_end_file);

  for (const Elf64_Phdr &segment : *phdrs) {
    if (segment.p_type == PT_LOAD && segment.p_memsz != 0 && segment.p_vaddr >= text_end_vaddr &&
        segment.p_offset < text_end_file) {
      return ElfAssumption::MovedLoadsFollowText;
    }
  }

  const auto in_text_end_gap = [&](uint64_t value) {
    return value == text_end_vaddr ||
           (value > text_end_vaddr && (!moved.start || value < *moved.start));
  };
  for (const Elf64_Shdr &relocs : *shdrs) {
    const RocrRelocationSectionMode mode = classify_rocr_relocation_section(header, *shdrs, relocs);
    if (mode == RocrRelocationSectionMode::Malformed) {
      return ElfAssumption::RelocationsRocrAccepts;
    }
    if (mode != RocrRelocationSectionMode::Dynamic) {
      continue;
    }
    // A partial trailing record is ignored, as every relocation reader does.
    const std::optional<std::vector<Elf64_Rela>> records = read_elf_table<Elf64_Rela>(
        image, relocs.sh_offset, relocs.sh_size / sizeof(Elf64_Rela), relocs.sh_entsize);
    if (relocs.sh_entsize != sizeof(Elf64_Rela) || !records) {
      return ElfAssumption::WellFormedTables;
    }
    std::optional<std::vector<Elf64_Sym>> symbols;
    for (const Elf64_Rela &record : *records) {
      const uint32_t type = elf_reloc_type(record.r_info);
      if (type == R_AMDGPU_NONE) {
        return ElfAssumption::RelocationsRocrAccepts;
      }
      const std::optional<uint64_t> write_size = rocr_dynamic_relocation_write_size(type);
      if (!write_size || !write_in_one_data_section(*shdrs, record.r_offset, *write_size)) {
        return ElfAssumption::LoaderWritesInData;
      }
      std::optional<uint64_t> value;
      if (type == R_AMDGPU_RELATIVE64 && record.r_addend >= 0) {
        value = static_cast<uint64_t>(record.r_addend);
      }
      const uint32_t symbol_index = elf_reloc_sym(record.r_info);
      if (rocr_dynamic_relocation_uses_symbol_value(type) && symbol_index != 0) {
        if (!symbols) {
          if (relocs.sh_link >= shdrs->size()) {
            return ElfAssumption::WellFormedTables;
          }
          const Elf64_Shdr &symtab = (*shdrs)[relocs.sh_link];
          symbols = read_elf_table<Elf64_Sym>(
              image, symtab.sh_offset, symtab.sh_size / sizeof(Elf64_Sym), symtab.sh_entsize);
        }
        if (!symbols || symbol_index >= symbols->size()) {
          return ElfAssumption::WellFormedTables;
        }
        const Elf64_Sym &symbol = (*symbols)[symbol_index];
        if (symbol.st_shndx == SHN_ABS) {
          return ElfAssumption::NoAbsoluteSymbolRelocation;
        }
        // An undefined symbol resolves in another code object.
        if (symbol.st_shndx != SHN_UNDEF) {
          value = symbol.st_value + static_cast<uint64_t>(record.r_addend);
        }
      }
      if (value && in_text_end_gap(*value)) {
        return ElfAssumption::NoPointerAtTextEnd;
      }
    }
  }

  for (const Elf64_Shdr &symtab : *shdrs) {
    if (symtab.sh_type != SHT_SYMTAB && symtab.sh_type != SHT_DYNSYM) {
      continue;
    }
    const std::optional<std::vector<Elf64_Sym>> symbols = read_elf_table<Elf64_Sym>(
        image, symtab.sh_offset, symtab.sh_size / sizeof(Elf64_Sym), symtab.sh_entsize);
    if (symtab.sh_entsize != sizeof(Elf64_Sym) || !symbols) {
      return ElfAssumption::WellFormedTables;
    }
    const std::span<const char> strtab = symbol_string_table(image, *shdrs, symtab);
    for (const Elf64_Sym &symbol : *symbols) {
      if (symbol.st_shndx == SHN_UNDEF) {
        continue;
      }
      if (declares_kernel_descriptor(symbol, strtab)) {
        const std::optional<uint64_t> descriptor =
            names_kernel_descriptor(symbol, strtab, /*include_weak=*/true)
                ? kernel_descriptor_file_offset(*shdrs, image.size(), symbol)
                : std::nullopt;
        const std::optional<uint64_t> entry =
            descriptor ? kernel_descriptor_entry_vaddr(image, *descriptor, symbol) : std::nullopt;
        if (!entry || *entry < text_header.sh_addr || *entry >= text_end_vaddr) {
          return ElfAssumption::ScannableKernelDescriptors;
        }
        // The descriptor's storage must lie outside the .text that a rewrite replaces, by file
        // offset and by address. kernel_descriptor_file_offset() keeps the file range inside the
        // image; an address range that would wrap is refused.
        const bool in_text_file =
            *descriptor < text_end_file && text_header.sh_offset < *descriptor + sizeof(KD);
        const bool in_text_vaddr =
            symbol.st_value > std::numeric_limits<uint64_t>::max() - sizeof(KD) ||
            (symbol.st_value < text_end_vaddr &&
             text_header.sh_addr < symbol.st_value + sizeof(KD));
        if (in_text_file || in_text_vaddr) {
          return ElfAssumption::ScannableKernelDescriptors;
        }
      }
      if (has_kernel_descriptor_name(symbol, strtab.data(), strtab.size()) &&
          symbol.st_shndx < moved.sections.size() && moved.sections[symbol.st_shndx] &&
          !repairable_kernel_descriptor(image, *shdrs, symbol, strtab.data(), strtab.size())) {
        return ElfAssumption::RepairableMovedDescriptors;
      }
    }
  }
  return std::nullopt;
}

} // namespace

std::string_view elf_assumption_message(ElfAssumption assumption) {
  switch (assumption) {
  case ElfAssumption::ContainsCode:
    return "nothing to rewrite: the code object contains no code";
  case ElfAssumption::OneExecutableText:
    return "the code object does not have exactly one allocated executable section named .text, "
           "or that .text is empty";
  case ElfAssumption::WellFormedTables:
    return "the code object has a header, relocation or symbol table rocjitsu cannot read";
  case ElfAssumption::RelocationsRocrAccepts:
    return "the code object has a relocation section with no valid target, or an R_AMDGPU_NONE "
           "record ROCr rejects";
  case ElfAssumption::LoaderWritesInData:
    return "a loader relocation writes outside a single allocated non-executable section";
  case ElfAssumption::NoPointerAtTextEnd:
    return "a relocation value names the end of .text or the gap after it";
  case ElfAssumption::MovedLoadsFollowText:
    return "a LOAD above .text precedes .text in the file";
  case ElfAssumption::NoAbsoluteSymbolRelocation:
    return "a loader relocation names an absolute symbol";
  case ElfAssumption::ScannableKernelDescriptors:
    return "a kernel descriptor symbol is not a global or weak 64-byte descriptor in its "
           "section's file bytes, outside .text, whose entry lies in .text";
  case ElfAssumption::RepairableMovedDescriptors:
    return "a kernel descriptor in storage that text growth moves is not one the patcher repairs";
  case ElfAssumption::LinkedSharedObject:
    return "the code object is not a linked shared object (ET_DYN)";
  }
  return "the code object does not satisfy an ELF layout assumption";
}

FailureOr<RewritableCodeObject> RewritableCodeObject::verify(const AmdGpuCodeObject &obj,
                                                             ElfAssumption &failed) {
  const std::optional<ElfAssumption> violated = violated_elf_assumption(obj);
  if (violated) {
    failed = *violated;
    return Result::failure();
  }
  return RewritableCodeObject(obj);
}

std::optional<AllocatedDataSectionAddress>
resolve_allocated_data_section_address(std::span<const Elf64_Shdr> sections, uint64_t vaddr) {
  const auto section = std::ranges::find_if(sections, [&](const Elf64_Shdr &candidate) {
    return (candidate.sh_flags & SHF_ALLOC) != 0 && (candidate.sh_flags & SHF_EXECINSTR) == 0 &&
           candidate.sh_size != 0 && vaddr >= candidate.sh_addr &&
           vaddr - candidate.sh_addr <= candidate.sh_size;
  });
  if (section == sections.end()) {
    return std::nullopt;
  }
  return AllocatedDataSectionAddress{
      .section_index = static_cast<size_t>(section - sections.begin()),
      .section_offset = vaddr - section->sh_addr,
  };
}

std::optional<AllocatedDataSectionAddress>
resolve_pc_relative_data_section_address(std::span<const Elf64_Shdr> sections, uint64_t vaddr,
                                         uint64_t text_vaddr, uint64_t text_size) {
  if (vaddr >= text_vaddr && vaddr - text_vaddr < text_size) {
    return std::nullopt;
  }
  return resolve_allocated_data_section_address(sections, vaddr);
}

CodeObjectPatcher::CodeObjectPatcher(const AmdGpuCodeObject &obj)
    : image_(obj.image_data(), obj.image_data() + obj.image_size()), text_offset_(0), text_size_(0),
      text_vaddr_(0), text_tail_size_(0) {
  auto &text_secs = obj.text_sections();
  if (!text_secs.empty()) {
    text_section_index_ = text_secs[0]->sectionHeaderIndex();
    text_offset_ = text_secs[0]->sectionOffset();
    text_size_ = text_secs[0]->size();
    text_vaddr_ = text_secs[0]->vaddr();
  }
}

CodeObjectPatcher::CodeObjectPatcher(const RewritableCodeObject &obj)
    : CodeObjectPatcher(obj.object()) {
  rewritable_ = true;
}

std::span<uint8_t> CodeObjectPatcher::text_bytes() {
  return {image_.data() + text_offset_, text_size_};
}

std::span<const uint8_t> CodeObjectPatcher::text_bytes() const {
  return {image_.data() + text_offset_, text_size_};
}

std::vector<Elf64_Shdr> CodeObjectPatcher::section_headers() const {
  if (image_.size() < sizeof(Elf64_Ehdr)) {
    return {};
  }
  Elf64_Ehdr header{};
  std::memcpy(&header, image_.data(), sizeof(header));
  const uint64_t table_size = static_cast<uint64_t>(header.e_shnum) * sizeof(Elf64_Shdr);
  if (header.e_shentsize != sizeof(Elf64_Shdr) || header.e_shoff > image_.size() ||
      table_size > image_.size() - header.e_shoff) {
    return {};
  }
  return read_section_headers(image_, header);
}

bool CodeObjectPatcher::has_relocations_within_text() const {
  if (text_size_ == 0) {
    return false;
  }
  if (image_.size() < sizeof(Elf64_Ehdr)) {
    return false;
  }

  Elf64_Ehdr header = {};
  std::memcpy(&header, image_.data(), sizeof(header));
  const std::vector<Elf64_Shdr> shdrs = read_section_headers(image_, header);
  const std::optional<size_t> text_index =
      validated_text_section(shdrs, text_section_index_, text_offset_, text_size_);
  if (!text_index) {
    return false;
  }

  // A relocation's place (r_offset) is interpreted differently by ELF type:
  //   - ET_DYN/ET_EXEC: r_offset is a virtual address. An in-.text place is one
  //     inside [text.sh_addr, text.sh_addr + size). A supported ROCr dynamic
  //     write can also start before that interval and extend into it.
  //   - ET_REL: r_offset is relative to the section the reloc section applies to,
  //     named by the reloc section's sh_info. Only records whose sh_info is the
  //     text section can land in .text, and there any r_offset < text.sh_size is
  //     in-text. Comparing an ET_REL r_offset against a file offset (text.sh_offset)
  //     is wrong and would miss e.g. an .rela.text record with r_offset == 0.
  const Elf64_Shdr &text = shdrs[*text_index];
  const bool is_rel_object = header.e_type == ET_REL;

  for (const Elf64_Shdr &relocs : shdrs) {
    if (relocs.sh_type != SHT_RELA && relocs.sh_type != SHT_REL) {
      continue;
    }
    if (!image_contains_range(image_.size(), relocs.sh_offset, relocs.sh_size)) {
      continue;
    }
    if (is_rel_object && relocs.sh_info != *text_index) {
      continue; // ET_REL: only relocations that apply to .text matter.
    }
    const bool is_rela = relocs.sh_type == SHT_RELA;
    const size_t entsize = is_rela ? sizeof(Elf64_Rela) : sizeof(Elf64_Rel);
    if (relocs.sh_entsize != entsize) {
      continue;
    }
    const size_t count = relocs.sh_size / entsize;
    for (size_t i = 0; i < count; ++i) {
      const uint64_t offset = relocs.sh_offset + i * entsize;
      uint64_t r_offset = 0;
      uint64_t r_info = 0;
      if (is_rela) {
        Elf64_Rela rela{};
        std::memcpy(&rela, image_.data() + offset, sizeof(rela));
        r_offset = rela.r_offset;
        r_info = rela.r_info;
      } else {
        Elf64_Rel rel{};
        std::memcpy(&rel, image_.data() + offset, sizeof(rel));
        r_offset = rel.r_offset;
        r_info = rel.r_info;
      }
      if (elf_relocation_is_inert(r_info)) {
        continue;
      }
      const bool in_text = is_rel_object
                               ? r_offset < text_size_
                               : (r_offset >= text.sh_addr && r_offset - text.sh_addr < text_size_);
      if (in_text) {
        return true;
      }
    }
  }
  return elf_has_rocr_dynamic_write_in_range(image_, header, shdrs, text.sh_addr, text_size_);
}

bool CodeObjectPatcher::has_rocr_rejected_none_relocation() const {
  if (image_.size() < sizeof(Elf64_Ehdr)) {
    return false;
  }

  const auto header = *reinterpret_cast<const Elf64_Ehdr *>(image_.data());
  const auto shdrs = section_headers();
  if (shdrs.empty()) {
    return false;
  }

  for (const Elf64_Shdr &relocs : shdrs) {
    if (relocs.sh_type != SHT_RELA || relocs.sh_entsize != sizeof(Elf64_Rela) ||
        relocs.sh_size % sizeof(Elf64_Rela) != 0 ||
        !image_contains_range(image_.size(), relocs.sh_offset, relocs.sh_size)) {
      continue;
    }
    const RocrRelocationSectionMode section_mode =
        classify_rocr_relocation_section(header, shdrs, relocs);
    if (section_mode == RocrRelocationSectionMode::Malformed) {
      continue;
    }
    const size_t count = relocs.sh_size / sizeof(Elf64_Rela);
    for (size_t relocation_index = 0; relocation_index < count; ++relocation_index) {
      Elf64_Rela relocation{};
      std::memcpy(&relocation,
                  image_.data() + relocs.sh_offset + relocation_index * sizeof(relocation),
                  sizeof(relocation));
      if (classify_rocr_none_relocation(section_mode, relocation.r_info) ==
          RocrNoneRelocationAction::Rejected) {
        return true;
      }
    }
  }
  return false;
}

bool CodeObjectPatcher::has_malformed_rocr_relocation_section() const {
  if (image_.size() < sizeof(Elf64_Ehdr)) {
    return false;
  }

  const auto header = *reinterpret_cast<const Elf64_Ehdr *>(image_.data());
  const auto shdrs = section_headers();
  return std::ranges::any_of(shdrs, [&](const Elf64_Shdr &section) {
    return classify_rocr_relocation_section(header, shdrs, section) ==
           RocrRelocationSectionMode::Malformed;
  });
}

bool CodeObjectPatcher::has_unsupported_relocation_to_text() const {
  if (text_size_ == 0) {
    return false;
  }
  if (image_.size() < sizeof(Elf64_Ehdr)) {
    return false;
  }

  auto header = *reinterpret_cast<const Elf64_Ehdr *>(image_.data());
  const auto shdrs = read_section_headers(image_, header);
  const auto text_index =
      validated_text_section(shdrs, text_section_index_, text_offset_, text_size_);
  if (!text_index) {
    return false;
  }

  // The virtual-address interval identifies symbol-less RELATIVE64 addends that
  // refer to translated code. Those references are supported because
  // replace_text() rewrites the explicit addend through the final offset map.
  const Elf64_Shdr &text = shdrs[*text_index];
  const uint64_t text_addr_lo = text.sh_addr;
  const uint64_t text_addr_hi = text.sh_addr + text_size_;

  // Return the referenced symbol only when it is defined in .text. Keeping the
  // complete symbol is necessary because the shared relocation policy also
  // classifies how the runtime derives its address.
  auto text_symbol = [&](const Elf64_Shdr &symtab, uint32_t sym_index) -> std::optional<Elf64_Sym> {
    if (symtab.sh_entsize != sizeof(Elf64_Sym)) {
      return std::nullopt;
    }
    if (!image_contains_range(image_.size(), symtab.sh_offset, symtab.sh_size)) {
      return std::nullopt;
    }
    if (static_cast<uint64_t>(sym_index) * sizeof(Elf64_Sym) + sizeof(Elf64_Sym) > symtab.sh_size) {
      return std::nullopt;
    }
    Elf64_Sym symbol{};
    std::memcpy(&symbol, image_.data() + symtab.sh_offset + sym_index * sizeof(Elf64_Sym),
                sizeof(symbol));
    if (symbol.st_shndx != *text_index) {
      return std::nullopt;
    }
    return symbol;
  };

  for (const Elf64_Shdr &relocs : shdrs) {
    if (relocs.sh_type != SHT_RELA && relocs.sh_type != SHT_REL) {
      continue;
    }
    if (!image_contains_range(image_.size(), relocs.sh_offset, relocs.sh_size)) {
      continue;
    }
    const bool is_rela = relocs.sh_type == SHT_RELA;
    const size_t entsize = is_rela ? sizeof(Elf64_Rela) : sizeof(Elf64_Rel);
    if (relocs.sh_entsize != entsize) {
      continue;
    }
    const RocrRelocationSectionMode section_mode =
        classify_rocr_relocation_section(header, shdrs, relocs);
    if (section_mode == RocrRelocationSectionMode::Malformed) {
      continue;
    }
    // sh_link names the symbol table this relocation section indexes into.
    if (relocs.sh_link >= shdrs.size()) {
      continue;
    }
    const Elf64_Shdr &symtab = shdrs[relocs.sh_link];
    // Shared admission permits partial tails; preceding complete records still
    // carry references that can make a text edit unsafe.
    const size_t count = relocs.sh_size / entsize;
    for (size_t i = 0; i < count; ++i) {
      const uint64_t offset = relocs.sh_offset + i * entsize;
      Elf64_Rela rela{};
      uint64_t r_offset = 0;
      uint64_t r_info = 0;
      if (is_rela) {
        std::memcpy(&rela, image_.data() + offset, sizeof(rela));
        r_offset = rela.r_offset;
        r_info = rela.r_info;
      } else {
        Elf64_Rel rel{};
        std::memcpy(&rel, image_.data() + offset, sizeof(rel));
        r_info = rel.r_info;
        r_offset = rel.r_offset;
      }
      if (classify_rocr_none_relocation(section_mode, r_info) !=
          RocrNoneRelocationAction::NotNone) {
        continue;
      }
      if (!elf_relocation_place_is_allocated(header, shdrs, relocs, r_offset)) {
        continue;
      }
      const uint32_t sym_index = elf_reloc_sym(r_info);
      if (sym_index != 0) {
        const auto symbol = text_symbol(symtab, sym_index);
        if (!symbol) {
          continue;
        }

        const TextSymbolRelocationAction action =
            classify_text_symbol_relocation(section_mode, r_info, is_rela, rela.r_addend, *symbol);
        if (action == TextSymbolRelocationAction::Unsupported) {
          return true;
        }
        continue;
      }

      // Symbol index 0 has no st_value to update. RELATIVE64 is the one form for
      // which the target can be derived generically: load bias plus r_addend.
      // replace_text() remaps an in-text addend exactly. Other symbol-zero forms
      // provide no generic way to identify a .text target here.
      if (is_rela && elf_reloc_type(r_info) == R_AMDGPU_RELATIVE64) {
        const uint64_t target = static_cast<uint64_t>(rela.r_addend);
        if (target >= text_addr_lo && target < text_addr_hi) {
          continue;
        }
      }
    }
  }
  return false;
}

std::vector<uint64_t> CodeObjectPatcher::relative_text_addend_offsets() const {
  if (text_size_ == 0 || image_.size() < sizeof(Elf64_Ehdr)) {
    return {};
  }
  Elf64_Ehdr header = {};
  std::memcpy(&header, image_.data(), sizeof(header));
  const std::vector<Elf64_Shdr> sections = section_headers();
  const std::optional<size_t> text_index =
      validated_text_section(sections, text_section_index_, text_offset_, text_size_);
  if (!text_index) {
    return {};
  }
  const uint64_t text_vaddr = sections[*text_index].sh_addr;
  std::vector<uint64_t> offsets;
  for (const Elf64_Shdr &relocs : sections) {
    if (relocs.sh_type != SHT_RELA || relocs.sh_entsize != sizeof(Elf64_Rela) ||
        !image_contains_range(image_.size(), relocs.sh_offset, relocs.sh_size)) {
      continue;
    }
    // Match relocation rewriting: inspect complete records even with a partial tail.
    const size_t count = relocs.sh_size / sizeof(Elf64_Rela);
    for (size_t index = 0; index < count; ++index) {
      Elf64_Rela relocation = {};
      std::memcpy(&relocation, image_.data() + relocs.sh_offset + index * sizeof(Elf64_Rela),
                  sizeof(relocation));
      // ROCr writes load bias plus addend whatever symbol the record names.
      if (elf_reloc_type(relocation.r_info) != R_AMDGPU_RELATIVE64 ||
          !elf_relocation_place_is_allocated(header, sections, relocs, relocation.r_offset)) {
        continue;
      }
      const uint64_t destination = static_cast<uint64_t>(relocation.r_addend);
      if (destination >= text_vaddr && destination - text_vaddr < text_size_) {
        offsets.push_back(destination - text_vaddr);
      }
    }
  }
  return offsets;
}

bool TextGrowthPlan::section_moves(size_t index) const {
  return index < section_moves_.size() && section_moves_[index];
}

bool TextGrowthPlan::segment_moves(size_t index) const {
  return index < segment_moves_.size() && segment_moves_[index];
}

FailureOr<uint64_t> TextGrowthPlan::relocated(uint64_t vaddr, TextGrowthRefusal &refusal) const {
  if (growth_ == 0 || vaddr < text_end_vaddr_) {
    return vaddr;
  }
  if ((load_end_ && vaddr > *load_end_) || vaddr > std::numeric_limits<uint64_t>::max() - delta_) {
    refusal = TextGrowthRefusal::PastLoadEnd;
    return Result::failure();
  }
  // The old end may name the end of .text or the start of what follows it; appended code takes
  // that address over either way. Every LOAD above .text moves
  // (ElfAssumption::MovedLoadsFollowText), so the moved range has no holes of storage that stays in
  // place.
  if (vaddr == text_end_vaddr_ || !moved_vaddr_ || vaddr < *moved_vaddr_) {
    refusal = TextGrowthRefusal::Hole;
    return Result::failure();
  }
  return vaddr + delta_;
}

FailureOr<uint64_t> TextGrowthPlan::relocated_place(uint64_t vaddr,
                                                    TextGrowthRefusal &refusal) const {
  if (growth_ == 0 || vaddr < text_end_vaddr_) {
    return vaddr;
  }
  if ((load_end_ && vaddr >= *load_end_) || vaddr > std::numeric_limits<uint64_t>::max() - delta_) {
    refusal = TextGrowthRefusal::PastLoadEnd;
    return Result::failure();
  }
  if (!moved_vaddr_ || vaddr < *moved_vaddr_) {
    refusal = TextGrowthRefusal::Hole;
    return Result::failure();
  }
  return vaddr + delta_;
}

FailureOr<TextGrowthPlan> CodeObjectPatcher::plan_text_growth(uint64_t growth,
                                                              TextGrowthRefusal &refusal) const {
  if (!rewritable_) {
    refusal = TextGrowthRefusal::NotRewritable;
    return Result::failure();
  }
  const auto refuse = [&refusal] {
    refusal = TextGrowthRefusal::InvalidLayout;
    return Result::failure();
  };
  if (text_size_ == 0 || image_.size() < sizeof(Elf64_Ehdr) ||
      !image_contains_range(image_.size(), text_offset_, text_size_)) {
    return refuse();
  }
  Elf64_Ehdr header{};
  std::memcpy(&header, image_.data(), sizeof(header));
  const std::vector<Elf64_Shdr> shdrs = section_headers();
  const std::vector<Elf64_Phdr> phdrs = read_program_headers(image_, header);
  const std::optional<size_t> text_index =
      validated_text_section(shdrs, text_section_index_, text_offset_, text_size_);
  if (!text_index ||
      text_size_ > std::numeric_limits<uint64_t>::max() - shdrs[*text_index].sh_addr) {
    return refuse();
  }
  const uint64_t text_end_file = text_offset_ + text_size_;
  const uint64_t text_end_vaddr = shdrs[*text_index].sh_addr + text_size_;

  TextGrowthPlan plan;
  plan.growth_ = growth;
  plan.text_vaddr_ = shdrs[*text_index].sh_addr;
  plan.text_end_vaddr_ = text_end_vaddr;
  plan.section_moves_.assign(shdrs.size(), false);
  plan.segment_moves_.assign(phdrs.size(), false);
  plan.sections_ = shdrs;
  plan.segments_ = phdrs;
  if (growth == 0) {
    return plan;
  }

  // insert_file_bytes() extends every LOAD containing the insertion point,
  // including a segment ending there. A divergent mapping would expose cave
  // bytes at another address, potentially replacing its original zero fill.
  for (const Elf64_Phdr &segment : phdrs) {
    if (segment.p_type != PT_LOAD || segment.p_offset >= text_end_file) {
      continue;
    }
    const uint64_t insertion_offset = text_end_file - segment.p_offset;
    if (insertion_offset > segment.p_filesz) {
      continue;
    }
    if (!image_contains_range(image_.size(), segment.p_offset, segment.p_filesz) ||
        segment.p_filesz > segment.p_memsz ||
        segment.p_memsz > std::numeric_limits<uint64_t>::max() - segment.p_vaddr ||
        segment.p_vaddr + insertion_offset != text_end_vaddr) {
      return refuse();
    }
  }

  // Padding preserves moved section alignment and LOAD congruence. It is
  // executable segment filler rather than part of the replacement .text.
  const std::optional<uint64_t> padded =
      padded_insertion_size(shdrs, phdrs, text_end_file, text_end_vaddr, *text_index, growth,
                            image_.max_size() - image_.size());
  if (!padded) {
    return refuse();
  }
  plan.delta_ = *padded;

  MovedStorage moved = moved_storage(shdrs, phdrs, *text_index, text_end_vaddr, text_end_file);
  plan.section_moves_ = std::move(moved.sections);
  plan.segment_moves_ = std::move(moved.segments);
  plan.moved_vaddr_ = moved.start;
  bool appends_over_loaded_tail = false;
  for (const Elf64_Phdr &segment : phdrs) {
    if (segment.p_type != PT_LOAD) {
      continue;
    }
    if (segment.p_memsz > std::numeric_limits<uint64_t>::max() - segment.p_vaddr) {
      return refuse();
    }
    plan.load_end_ = segment.p_vaddr + segment.p_memsz;
    appends_over_loaded_tail |=
        segment.p_vaddr < text_end_vaddr && *plan.load_end_ > text_end_vaddr;
  }
  plan.moves_storage_ = plan.moved_vaddr_.has_value() || appends_over_loaded_tail;
  return plan;
}

bool CodeObjectPatcher::replace_text(
    std::span<const uint8_t> new_text, std::span<const TextOffsetRelocation> text_relocations,
    std::span<const PcRelativeDataRelocation> data_relocations,
    std::span<const PcRelativeTextRelocation> code_relocations,
    bool require_every_text_symbol_mapped,
    const std::unordered_map<uint64_t, uint64_t> *canonical_code_pointer_placement) {
  if (new_text.size() < text_size_) {
    return false;
  }
  TextGrowthRefusal refusal = TextGrowthRefusal::InvalidLayout;
  const FailureOr<TextGrowthPlan> plan = plan_text_growth(new_text.size() - text_size_, refusal);
  return plan.succeeded() &&
         replace_text(new_text, plan.value(), text_relocations, data_relocations, code_relocations,
                      require_every_text_symbol_mapped, canonical_code_pointer_placement);
}

bool CodeObjectPatcher::replace_text(
    std::span<const uint8_t> new_text, const TextGrowthPlan &plan,
    std::span<const TextOffsetRelocation> text_relocations,
    std::span<const PcRelativeDataRelocation> data_relocations,
    std::span<const PcRelativeTextRelocation> code_relocations,
    bool require_every_text_symbol_mapped,
    const std::unordered_map<uint64_t, uint64_t> *canonical_code_pointer_placement) {
  // A plan from a patcher built from a RewritableCodeObject is valid for any patcher with the same
  // headers, so this patcher must carry that proof too.
  if (!rewritable_) {
    return false;
  }
  // Keep fail-closed behavior for callers that assume word-aligned executable
  // sections; accepting a non-word-aligned replacement can break downstream
  // PC-relative patching and branch-distance checks.
  if ((new_text.size() % sizeof(uint32_t)) != 0) {
    return false;
  }

  if (text_size_ == 0) {
    return false;
  }
  if (new_text.size() < text_size_ || new_text.size() - text_size_ != plan.growth()) {
    return false;
  }
  if (!image_contains_range(image_.size(), text_offset_, text_size_)) {
    return false;
  }
  if (has_malformed_rocr_relocation_section() || has_rocr_rejected_none_relocation()) {
    return false;
  }
  if (!text_relocations.empty() && has_unsupported_relocation_to_text()) {
    return false;
  }
  const auto text_placements =
      build_text_placement_index(text_size_, new_text.size(), text_relocations);
  if (!text_placements) {
    return false;
  }

  auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image_.data());
  auto header = *ehdr;
  auto shdrs = section_headers();
  auto phdrs = read_program_headers(image_, header);
  // The plan's masks and delta describe the headers it was made from.
  if (!same_records<Elf64_Shdr>(shdrs, plan.sections_) ||
      !same_records<Elf64_Phdr>(phdrs, plan.segments_)) {
    return false;
  }

  const auto text_index =
      validated_text_section(shdrs, text_section_index_, text_offset_, text_size_);
  if (!text_index) {
    assert(false && "text section header not found");
    return false;
  }

  const auto text_header = shdrs[*text_index];
  if (new_text.size() > std::numeric_limits<uint64_t>::max() - text_header.sh_addr) {
    return false;
  }
  // `.text` is found by name, so equal header tables do not prove the plan was made for this one.
  if (plan.text_vaddr() != text_header.sh_addr ||
      plan.text_end_vaddr() != text_header.sh_addr + text_size_) {
    return false;
  }
  struct RelocatedDataTarget {
    PcRelativeDataRelocation relocation;
    uint64_t target_vaddr = 0;
  };
  std::vector<RelocatedDataTarget> relocated_data_targets;
  relocated_data_targets.reserve(data_relocations.size());
  for (const PcRelativeDataRelocation &relocation : data_relocations) {
    if (relocation.target_getpc_offset > new_text.size() ||
        sizeof(uint32_t) > new_text.size() - relocation.target_getpc_offset ||
        relocation.target_literal_offset > new_text.size() ||
        sizeof(uint64_t) > new_text.size() - relocation.target_literal_offset) {
      return false;
    }
    // A target inside .text is code, which only the caller's placement can move.
    const uint64_t target = relocation.source_target_vaddr;
    if (target >= plan.text_vaddr() && target < plan.text_end_vaddr()) {
      return false;
    }
    TextGrowthRefusal reason = TextGrowthRefusal::InvalidLayout;
    const FailureOr<uint64_t> relocated_target = plan.relocated(target, reason);
    if (relocated_target.failed()) {
      return false;
    }
    relocated_data_targets.push_back(
        {.relocation = relocation, .target_vaddr = relocated_target.value()});
  }
  const uint64_t old_text_end_file = text_offset_ + text_size_;
  const uint64_t old_text_end_vaddr = text_header.sh_addr + text_size_;
  const uint64_t growth = plan.growth();

  if (growth != 0) {
    const std::vector<Elf64_Shdr> original_sections = shdrs;
    const std::vector<Elf64_Phdr> original_segments = phdrs;
    const size_t original_image_size = image_.size();
    // Relocation records still hold their original addresses here; they move with their section.
    if (!relocate_addresses_past_text(image_, header, shdrs, plan)) {
      return false;
    }
    const std::vector<uint8_t> inserted(plan.file_delta(), 0);
    insert_file_bytes(image_, header, shdrs, phdrs, old_text_end_file, inserted, *text_index, true);

    for (size_t i = 0; i < shdrs.size(); ++i) {
      if (!plan.section_moves(i)) {
        continue;
      }
      [[maybe_unused]] const uint64_t old_addr = shdrs[i].sh_addr;
      shdrs[i].sh_addr += plan.vaddr_delta();
      assert((shdrs[i].sh_addralign <= 1 ||
              shdrs[i].sh_addr % shdrs[i].sh_addralign == old_addr % shdrs[i].sh_addralign) &&
             "shifted allocated section lost its address alignment residue");
    }

    shift_symbols_in_moved_sections(image_, header, shdrs, plan.section_moves_, plan.vaddr_delta());
    adjust_kernel_descriptor_entry_offsets_in_moved_sections(image_, shdrs, plan.section_moves_,
                                                             plan.vaddr_delta());

    for (size_t i = 0; i < phdrs.size(); ++i) {
      if (!plan.segment_moves(i)) {
        continue;
      }
      assert((phdrs[i].p_align <= 1 || plan.vaddr_delta() % phdrs[i].p_align == 0) &&
             "text padding does not preserve shifted LOAD alignment");
      phdrs[i].p_vaddr += plan.vaddr_delta();
      phdrs[i].p_paddr += plan.vaddr_delta();
      assert((phdrs[i].p_align <= 1 ||
              phdrs[i].p_offset % phdrs[i].p_align == phdrs[i].p_vaddr % phdrs[i].p_align) &&
             "shifted LOAD lost file/virtual address congruence");
    }
    if (!section_load_backing_is_preserved(original_sections, shdrs, original_segments, phdrs,
                                           original_image_size, image_.size(), *text_index) ||
        (header.e_type == ET_DYN && !rocr_load_extents_fit_allocation(phdrs, image_.size()))) {
      return false;
    }
  }

  // File order and address order can differ. Even a LOAD whose file range
  // precedes the insertion can remain over the newly appended executable bytes.
  if (growth != 0 && !load_mappings_preserve_text(phdrs, image_.size(), old_text_end_file,
                                                  old_text_end_vaddr, growth)) {
    return false;
  }

  // Write addresses have their final values now. A write address below the old .text end stays,
  // and must not overlap the newly appended executable text.
  if (elf_has_rocr_dynamic_write_in_range(image_, header, shdrs, text_header.sh_addr,
                                          new_text.size())) {
    return false;
  }

  std::memcpy(image_.data() + text_offset_, new_text.data(), new_text.size());
  for (const RelocatedDataTarget &data_target : relocated_data_targets) {
    const uint64_t target_vaddr = data_target.target_vaddr;
    if (text_header.sh_addr >
            std::numeric_limits<uint64_t>::max() - data_target.relocation.target_getpc_offset ||
        text_header.sh_addr + data_target.relocation.target_getpc_offset >
            std::numeric_limits<uint64_t>::max() - sizeof(uint32_t)) {
      return false;
    }
    const uint64_t getpc_result =
        text_header.sh_addr + data_target.relocation.target_getpc_offset + sizeof(uint32_t);
    const uint64_t delta = target_vaddr - getpc_result;
    std::memcpy(image_.data() + text_offset_ + data_target.relocation.target_literal_offset, &delta,
                sizeof(delta));
  }

  // A code target needs no section lookup: both ends are offsets in the text just written, so the
  // literal is their difference. `s_get_pc_i64` leaves the address of the following instruction, so
  // the distance to make up is measured from one word past the getpc.
  for (const PcRelativeTextRelocation &relocation : code_relocations) {
    // Subtract from the size only after proving the offset is inside it: a text shorter than the
    // field being written would otherwise wrap the subtraction and admit an out-of-bounds write.
    // The target is a branch destination, so it must be a whole instruction inside the new text.
    // Allowing it to equal the size would name the byte one past the end, which is not an
    // instruction and would leave the literal pointing outside `.text`. Being inside the section
    // is not enough either: an unaligned offset names a byte interior to an instruction, so the
    // literal would send a transfer into the middle of one.
    if (relocation.target_getpc_offset > new_text.size() ||
        sizeof(uint32_t) > new_text.size() - relocation.target_getpc_offset ||
        relocation.target_literal_offset > new_text.size() ||
        sizeof(uint64_t) > new_text.size() - relocation.target_literal_offset ||
        relocation.target_text_offset > new_text.size() ||
        sizeof(uint32_t) > new_text.size() - relocation.target_text_offset ||
        relocation.target_text_offset % sizeof(uint32_t) != 0) {
      return false;
    }
    const uint64_t getpc_result = relocation.target_getpc_offset + sizeof(uint32_t);
    const uint64_t delta = relocation.target_text_offset - getpc_result;
    std::memcpy(image_.data() + text_offset_ + relocation.target_literal_offset, &delta,
                sizeof(delta));
  }
  shdrs[*text_index].sh_size = new_text.size();
  if (!relocate_text_symbols(image_, header, shdrs, *text_index, text_size_, *text_placements,
                             require_every_text_symbol_mapped)) {
    return false;
  }
  if (!relocate_relative_text_addends(image_, header, shdrs, *text_index, text_size_,
                                      new_text.size(), *text_placements,
                                      canonical_code_pointer_placement)) {
    return false;
  }
  // Instrumentation appends a cave without relocating the original body and
  // therefore supplies no offset map. Preserve earlier function boundaries while
  // growing the tail. DBT supplies exact starts/ends and gets precise relocated sizes.
  if (text_relocations.empty()) {
    grow_text_function_symbols(image_, header, shdrs, *text_index, text_size_, new_text.size());
  }
  text_size_ = new_text.size();

  for (const Elf64_Phdr &phdr : phdrs) {
    if (phdr.p_type != PT_LOAD || phdr.p_align <= 1) {
      continue;
    }
    assert(phdr.p_offset % phdr.p_align == phdr.p_vaddr % phdr.p_align &&
           "patched LOAD lost file/virtual address congruence");
  }
  write_elf_tables(image_, header, shdrs, phdrs);
  return true;
}

void CodeObjectPatcher::update_elf_flags(uint32_t new_mach) {
  auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image_.data());
  // Preserve upper bits (XNACK, SRAMECC feature flags); only replace EF_AMDGPU_MACH in low byte.
  ehdr->e_flags = (ehdr->e_flags & ~0xFFu) | (new_mach & 0xFFu);
}

bool CodeObjectPatcher::patch_kernel_descriptor(uint64_t file_offset,
                                                std::span<const uint8_t> descriptor) {
  if (!image_contains_range(image_.size(), file_offset, descriptor.size())) {
    return false;
  }

  std::memcpy(image_.data() + file_offset, descriptor.data(), descriptor.size());
  return true;
}

bool CodeObjectPatcher::patch_kernel_resources(const KernelDescriptorInfo &kernel,
                                               const amdhsa::kernel_descriptor_t &descriptor,
                                               std::optional<uint32_t> sgprs,
                                               std::optional<uint32_t> vgprs, std::string *error) {
  if (!image_contains_range(image_.size(), kernel.descriptor_file_offset, sizeof(descriptor))) {
    if (error != nullptr) {
      *error = "kernel resource descriptor lies outside the image";
    }
    return false;
  }
  const amdhsa::kernel_descriptor_t updated = descriptor;
  if (amdhsa::update_resource_metadata(image_, kernel, updated, sgprs, vgprs, error).failed()) {
    return false;
  }
  return patch_kernel_descriptor(kernel.descriptor_file_offset,
                                 {reinterpret_cast<const uint8_t *>(&updated), sizeof(updated)});
}

bool CodeObjectPatcher::apply_kernel_descriptor_translation(const KdTranslation &translation,
                                                            rocjitsu::IsaFamily target_arch,
                                                            uint64_t code_end_text_offset) {
  auto desc = read_kernel_descriptor(image_, translation.descriptor_file_offset);
  if (!desc) {
    return false;
  }

  if (!apply_kernel_descriptor_resource_translation(*desc, translation, target_arch)) {
    return false;
  }

  if (!write_kernel_descriptor(image_, translation.descriptor_file_offset, *desc)) {
    return false;
  }
  if (!redirect_kernel_entry(translation.descriptor_file_offset, translation.entry_text_offset,
                             translation.target_entry_text_offset, code_end_text_offset,
                             target_arch)) {
    return false;
  }
  return true;
}

std::optional<std::vector<AppendedSidecarDescriptor>>
CodeObjectPatcher::append_sidecar_descriptor_translations(
    std::span<const KdTranslation> translations, rocjitsu::IsaFamily target_arch,
    uint64_t alignment) {
  if (translations.empty()) {
    return std::vector<AppendedSidecarDescriptor>{};
  }
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    return std::nullopt;
  }
  if (text_size_ == 0 || text_vaddr_ == 0) {
    return std::nullopt;
  }
  if (image_.size() < sizeof(Elf64_Ehdr)) {
    return std::nullopt;
  }

  auto header = *reinterpret_cast<const Elf64_Ehdr *>(image_.data());
  auto shdrs = read_section_headers(image_, header);
  auto phdrs = read_program_headers(image_, header);

  const auto text_index =
      validated_text_section(shdrs, text_section_index_, text_offset_, text_size_);
  if (!text_index) {
    return std::nullopt;
  }

  if (!image_contains_range(image_.size(), text_offset_, text_size_) ||
      text_tail_size_ > image_.size() - text_offset_ - text_size_) {
    return std::nullopt;
  }
  const uint64_t insertion_file_offset = text_offset_ + text_size_ + text_tail_size_;
  const std::optional<uint64_t> checked_vaddr =
      util::checked_add(text_vaddr_, insertion_file_offset - text_offset_);
  if (!checked_vaddr) {
    return std::nullopt;
  }
  const uint64_t insertion_vaddr = *checked_vaddr;

  const bool insertion_is_loaded = std::ranges::any_of(phdrs, [&](const Elf64_Phdr &phdr) {
    if (phdr.p_type != PT_LOAD) {
      return false;
    }
    const uint64_t segment_end = phdr.p_offset + phdr.p_filesz;
    return phdr.p_offset <= insertion_file_offset && insertion_file_offset <= segment_end;
  });
  if (!insertion_is_loaded) {
    return std::nullopt;
  }

  std::vector<uint8_t> inserted;
  std::vector<AppendedSidecarDescriptor> appended;
  appended.reserve(translations.size());
  uint64_t cursor_vaddr = insertion_vaddr;
  for (const KdTranslation &translation : translations) {
    const uint64_t descriptor_vaddr = align_up(cursor_vaddr, alignment);
    if (descriptor_vaddr < cursor_vaddr) {
      return std::nullopt;
    }
    const uint64_t padding = descriptor_vaddr - cursor_vaddr;
    if (padding > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) - inserted.size()) {
      return std::nullopt;
    }
    inserted.resize(inserted.size() + static_cast<size_t>(padding), 0);

    // Copy the sidecar template from the source-descriptor snapshot, NOT from
    // translation.descriptor_file_offset: this runs after .text growth, which
    // shifts a descriptor section that follows .text, leaving that offset
    // pointing at relocated instruction bytes.
    static_assert(sizeof(KD) == 64, "sidecar descriptor snapshot size mismatch");
    KD desc{};
    std::memcpy(&desc, translation.source_descriptor_bytes.data(), sizeof(desc));
    if (!apply_kernel_descriptor_resource_translation(desc, translation, target_arch)) {
      return std::nullopt;
    }
    if (!set_kernel_entry_from_vaddr(desc, descriptor_vaddr, text_vaddr_,
                                     translation.target_entry_text_offset)) {
      return std::nullopt;
    }

    const uint64_t descriptor_file_offset = insertion_file_offset + inserted.size();
    const auto *descriptor_bytes = reinterpret_cast<const uint8_t *>(&desc);
    inserted.insert(inserted.end(), descriptor_bytes, descriptor_bytes + sizeof(desc));
    appended.push_back({.file_offset = descriptor_file_offset, .vaddr = descriptor_vaddr});
    cursor_vaddr = descriptor_vaddr + sizeof(desc);
  }

  // Tail padding is unsectioned loaded data; metadata names descriptor starts.
  const std::optional<uint64_t> padded =
      padded_insertion_size(shdrs, phdrs, insertion_file_offset, insertion_vaddr, *text_index,
                            inserted.size(), image_.max_size() - image_.size());
  if (!padded) {
    return std::nullopt;
  }
  inserted.resize(static_cast<size_t>(*padded), 0);

  std::vector<bool> shift_section_vaddr(shdrs.size(), false);
  for (size_t i = 0; i < shdrs.size(); ++i) {
    if (i == *text_index || shdrs[i].sh_type == SHT_NULL) {
      continue;
    }
    if ((shdrs[i].sh_flags & SHF_ALLOC) != 0 && shdrs[i].sh_addr >= insertion_vaddr) {
      shift_section_vaddr[i] = true;
    }
  }

  std::vector<bool> shift_segment_vaddr(phdrs.size(), false);
  for (size_t i = 0; i < phdrs.size(); ++i) {
    if (phdrs[i].p_vaddr >= insertion_vaddr && phdrs[i].p_offset >= insertion_file_offset) {
      shift_segment_vaddr[i] = true;
    }
  }

  insert_file_bytes(image_, header, shdrs, phdrs, insertion_file_offset, inserted, std::nullopt,
                    true);

  const uint64_t delta = inserted.size();
  for (size_t i = 0; i < shdrs.size(); ++i) {
    if (!shift_section_vaddr[i]) {
      continue;
    }
    [[maybe_unused]] const uint64_t old_addr = shdrs[i].sh_addr;
    shdrs[i].sh_addr += delta;
    assert((shdrs[i].sh_addralign <= 1 ||
            shdrs[i].sh_addr % shdrs[i].sh_addralign == old_addr % shdrs[i].sh_addralign) &&
           "shifted allocated section lost its address alignment residue");
  }

  shift_symbols_in_moved_sections(image_, header, shdrs, shift_section_vaddr, delta);
  shift_relocation_offsets_in_moved_sections(image_, header, shdrs, shift_section_vaddr, delta);
  adjust_kernel_descriptor_entry_offsets_in_moved_sections(image_, shdrs, shift_section_vaddr,
                                                           delta);

  for (size_t i = 0; i < phdrs.size(); ++i) {
    if (!shift_segment_vaddr[i]) {
      continue;
    }
    assert((phdrs[i].p_align <= 1 || delta % phdrs[i].p_align == 0) &&
           "descriptor tail padding does not preserve shifted LOAD alignment");
    phdrs[i].p_vaddr += delta;
    phdrs[i].p_paddr += delta;
    assert((phdrs[i].p_align <= 1 ||
            phdrs[i].p_offset % phdrs[i].p_align == phdrs[i].p_vaddr % phdrs[i].p_align) &&
           "shifted LOAD lost file/virtual address congruence");
  }

  for (const Elf64_Phdr &phdr : phdrs) {
    if (phdr.p_type != PT_LOAD || phdr.p_align <= 1) {
      continue;
    }
    assert(phdr.p_offset % phdr.p_align == phdr.p_vaddr % phdr.p_align &&
           "patched LOAD lost file/virtual address congruence");
  }

  text_tail_size_ += delta;
  write_elf_tables(image_, header, shdrs, phdrs);
  return appended;
}

bool CodeObjectPatcher::append_nonalloc_section(std::string_view name,
                                                std::span<const uint8_t> contents,
                                                uint64_t alignment) {
  if (name.empty() || contents.empty()) {
    return false;
  }
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    return false;
  }
  if (image_.size() < sizeof(Elf64_Ehdr)) {
    return false;
  }

  auto header = *reinterpret_cast<const Elf64_Ehdr *>(image_.data());
  if (header.e_shoff == 0 || header.e_shentsize != sizeof(Elf64_Shdr) || header.e_shnum == 0) {
    return false;
  }
  if (header.e_shstrndx == SHN_UNDEF || header.e_shstrndx >= header.e_shnum) {
    return false;
  }
  if (!image_contains_range(image_.size(), header.e_shoff,
                            static_cast<uint64_t>(header.e_shnum) * sizeof(Elf64_Shdr))) {
    return false;
  }

  auto shdrs = read_section_headers(image_, header);
  auto phdrs = read_program_headers(image_, header);
  Elf64_Shdr &shstrtab = shdrs[header.e_shstrndx];
  if (shstrtab.sh_type != SHT_STRTAB) {
    return false;
  }
  if (!image_contains_range(image_.size(), shstrtab.sh_offset, shstrtab.sh_size)) {
    return false;
  }
  if (shstrtab.sh_size > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  if (name.size() > std::numeric_limits<uint32_t>::max() - shstrtab.sh_size - 1) {
    return false;
  }
  if (shdrs.size() >= std::numeric_limits<uint16_t>::max()) {
    return false;
  }

  std::vector<uint8_t> new_shstrtab(
      image_.begin() + static_cast<std::ptrdiff_t>(shstrtab.sh_offset),
      image_.begin() + static_cast<std::ptrdiff_t>(shstrtab.sh_offset + shstrtab.sh_size));
  const uint32_t section_name_offset = static_cast<uint32_t>(new_shstrtab.size());
  new_shstrtab.insert(new_shstrtab.end(), name.begin(), name.end());
  new_shstrtab.push_back('\0');

  const uint64_t payload_offset = align_up(image_.size(), alignment);
  if (payload_offset < image_.size()) {
    return false;
  }
  image_.resize(static_cast<size_t>(payload_offset), 0);
  image_.insert(image_.end(), contents.begin(), contents.end());

  const uint64_t shstrtab_offset = image_.size();
  image_.insert(image_.end(), new_shstrtab.begin(), new_shstrtab.end());

  constexpr uint64_t kSectionHeaderAlignment = 8;
  const uint64_t new_shoff = align_up(image_.size(), kSectionHeaderAlignment);
  if (new_shoff < image_.size()) {
    return false;
  }
  image_.resize(static_cast<size_t>(new_shoff), 0);

  shstrtab.sh_offset = shstrtab_offset;
  shstrtab.sh_size = new_shstrtab.size();
  shstrtab.sh_addralign = 1;

  Elf64_Shdr metadata_section{};
  metadata_section.sh_name = section_name_offset;
  metadata_section.sh_type = SHT_PROGBITS;
  metadata_section.sh_flags = 0;
  metadata_section.sh_addr = 0;
  metadata_section.sh_offset = payload_offset;
  metadata_section.sh_size = contents.size();
  metadata_section.sh_addralign = alignment;
  shdrs.push_back(metadata_section);

  header.e_shoff = new_shoff;
  header.e_shnum = static_cast<uint16_t>(shdrs.size());
  image_.resize(static_cast<size_t>(new_shoff + shdrs.size() * sizeof(Elf64_Shdr)), 0);
  write_elf_tables(image_, header, shdrs, phdrs);
  return true;
}

bool CodeObjectPatcher::redirect_kernel_entry(uint64_t descriptor_file_offset,
                                              uint64_t old_entry_text_offset,
                                              uint64_t new_entry_text_offset,
                                              uint64_t code_end_text_offset,
                                              rocjitsu::IsaFamily arch) {
  if (!image_contains_range(image_.size(), descriptor_file_offset, sizeof(KD)) ||
      new_entry_text_offset >= code_end_text_offset) {
    return false;
  }

  KD desc;
  std::memcpy(&desc, image_.data() + descriptor_file_offset, sizeof(desc));
  const int64_t delta =
      static_cast<int64_t>(new_entry_text_offset) - static_cast<int64_t>(old_entry_text_offset);
  const int64_t redirected = static_cast<int64_t>(desc.kernel_code_entry_byte_offset) + delta;
  // The descriptor field is signed because the entry point may be before or
  // after the descriptor in virtual address order. Preserve that signed value
  // when applying the text-relative delta.
  desc.kernel_code_entry_byte_offset = redirected;

  // LLVM sizes the launch prefetch as the function's bytes rounded up to whole
  // lines; apply that from the new entry's line, in virtual addresses so the
  // lines are the hardware's. All code after the entry stays inside the
  // prefetch, which is what the gfx1250 kernels behind
  // Gfx1250PreservesSourceInstPrefSize depend on.
  const std::optional<uint32_t> lines = inst_pref_size(desc.compute_pgm_rsrc3, arch);
  if (delta != 0 && lines) {
    const uint64_t entry_line =
        (text_vaddr_ + new_entry_text_offset) / kInstPrefLineBytes * kInstPrefLineBytes;
    const uint64_t code_lines =
        util::ceil_div(text_vaddr_ + code_end_text_offset - entry_line, kInstPrefLineBytes);
    if (code_lines < *lines) {
      set_inst_pref_size(desc.compute_pgm_rsrc3, arch, static_cast<uint32_t>(code_lines));
    }
  }
  std::memcpy(image_.data() + descriptor_file_offset, &desc, sizeof(desc));
  return true;
}

std::vector<uint8_t> CodeObjectPatcher::emit() const & { return image_; }

std::vector<uint8_t> CodeObjectPatcher::emit() && { return std::move(image_); }

} // namespace rocjitsu
