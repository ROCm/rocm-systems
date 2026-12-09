// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/waitcheck.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/amdhsa_metadata.h"
#include "rocjitsu/code/analysis/control_flow.h"
#include "rocjitsu/code/analysis/def_use_chain.h"
#include "rocjitsu/code/analysis/liveness.h"
#include "rocjitsu/code/analysis/waitcheck/byte_interval.h"
#include "rocjitsu/code/analysis/waitcheck/state.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/code_object.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/isa/arch/amdgpu/cdna3/sgpr_layout.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/partial_trans.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/arch/amdgpu/shared/accvgpr_layout.h"
#include "rocjitsu/isa/arch/amdgpu/shared/block_memory.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_lane.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/valu_operand_bytes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/vgpr_msb.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_traits.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <charconv>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <sstream>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace rocjitsu {
namespace {

using namespace waitcheck_detail;
[[nodiscard]] bool is_supported_waitcheck_arch(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4 ||
         arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
}

[[nodiscard]] uint32_t descriptor_sgpr_count(rocjitsu::IsaFamily arch, uint32_t rsrc1) {
  if (!isa_properties(arch).descriptor_sgpr_count_encoded) {
    return amdgpu::kVccSelectorFirst;
  }
  // CDNA SGPR allocation is rounded to 16. The gfx950 dispatch ABI reserves s32/s33.
  const uint32_t requested =
      (1 + RJ_AMDHSA_BITS_GET(rsrc1, amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT)) *
      8;
  return (std::max(requested, arch == rocjitsu::IsaFamily::Cdna4 ? 34u : 0u) + 15) & ~15u;
}

[[nodiscard]] uint32_t minimum_pc_sgprs(rocjitsu::IsaFamily arch,
                                        const WaitcheckKernelInfo *kernel) {
  const uint32_t allocated =
      kernel && kernel->min_sgprs ? kernel->min_sgprs : descriptor_sgpr_count(arch, 0);
  if (arch == rocjitsu::IsaFamily::Cdna3) {
    // gfx942 places FLAT_SCRATCH and VCC at the end of the allocation.
    // Writes through their named selectors can clobber a numbered PC pair.
    const uint32_t ordinary = cdna3::flat_scratch_base(cdna3::sgpr_alias_end(allocated));
    return std::min(allocated, ordinary);
  }
  // Special selectors do not name ordinary storage for a PC pair.
  const uint32_t first_special = arch_uses_legacy_flat_scratch_sgprs(arch)
                                     ? amdgpu::kFlatScratchSelectorFirst
                                     : amdgpu::kVccSelectorFirst;
  return std::min(allocated, first_special);
}

[[nodiscard]] bool starts_with(std::string_view text, std::string_view prefix) {
  return text.size() >= prefix.size() && text.substr(0, prefix.size()) == prefix;
}

[[nodiscard]] bool tracks_gfx12_sgpr_hazards(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna4;
}

[[nodiscard]] bool fits_in_image(uint64_t offset, uint64_t size, size_t image_size) {
  return offset <= image_size && size <= image_size - offset;
}

// The load bias is unknown. An address strictly inside a mapped segment
// cannot be zero, since its preceding byte must be mapped without wrapping.
[[nodiscard]] bool nonnull_linked_address(std::span<const uint8_t> image, uint64_t text_offset,
                                          uint64_t next_pc, int64_t displacement) {
  Elf64_Ehdr header;
  if (image.size() < sizeof(header)) {
    return false;
  }
  std::memcpy(&header, image.data(), sizeof(header));
  if (text_offset == 0 || std::memcmp(header.e_ident, EI_MAGIC, EI_MAGIC_SIZE) != 0 ||
      header.e_ident[EI_CLASS] != ELFCLASS64 || header.e_ident[EI_DATA] != 1 ||
      header.e_type != ET_DYN || header.e_machine != EM_AMDGPU ||
      header.e_ident[EI_OSABI] != ELFOSABI_AMDGPU_HSA ||
      header.e_ident[EI_ABIVERSION] < ELFABIVERSION_AMDGPU_HSA_V3 ||
      header.e_ident[EI_ABIVERSION] > ELFABIVERSION_AMDGPU_HSA_V6) {
    return false;
  }
  const auto sections =
      read_elf_table<Elf64_Shdr>(image, header.e_shoff, header.e_shnum, header.e_shentsize);
  const auto segments =
      read_elf_table<Elf64_Phdr>(image, header.e_phoff, header.e_phnum, header.e_phentsize);
  if (!sections || !segments) {
    return false;
  }
  const Elf64_Shdr *text = nullptr;
  for (const auto &section : *sections) {
    // Even a relocation on a different instruction can change the path.
    constexpr uint32_t kShtRelr = 19;
    if (section.sh_type == SHT_RELA || section.sh_type == SHT_REL || section.sh_type == kShtRelr) {
      return false;
    }
    if (section.sh_offset == text_offset && section.sh_type == SHT_PROGBITS &&
        section.sh_flags == (SHF_EXECINSTR | SHF_ALLOC)) {
      if (text) {
        return false;
      }
      text = &section;
    }
  }
  if (!text || next_pc >= text->sh_size ||
      !elf_load_file_mappings_match_range(*segments, text_offset, text->sh_addr, text->sh_size)) {
    return false;
  }
  const auto address = add_signed_offset(text->sh_addr + next_pc, displacement);
  if (!address) {
    return false;
  }
  bool code_mapped = false;
  bool inside_segment = false;
  for (const auto &segment : *segments) {
    if (segment.p_type == PT_DYNAMIC) {
      // Permit only the symbol lookup tables of a fully linked object.
      constexpr int64_t kDtGnuHash = 0x6ffffef5;
      constexpr std::array permitted{DT_NULL,   DT_HASH,   kDtGnuHash, DT_STRSZ,
                                     DT_STRTAB, DT_SYMENT, DT_SYMTAB};
      if (segment.p_filesz > permitted.size() * sizeof(Elf64_Dyn) ||
          segment.p_filesz % sizeof(Elf64_Dyn)) {
        return false;
      }
      const auto tags = read_elf_table<Elf64_Dyn>(
          image, segment.p_offset, segment.p_filesz / sizeof(Elf64_Dyn), sizeof(Elf64_Dyn));
      if (!tags || tags->empty() || tags->back().d_tag != DT_NULL ||
          std::ranges::any_of(*tags, [&](const Elf64_Dyn &tag) {
            return std::ranges::find(permitted, tag.d_tag) == permitted.end();
          })) {
        return false;
      }
    }
    if (segment.p_type != PT_LOAD) {
      continue;
    }
    if (!fits_in_image(segment.p_offset, segment.p_filesz, image.size()) ||
        segment.p_filesz > segment.p_memsz || segment.p_memsz > UINT64_MAX - segment.p_vaddr) {
      return false;
    }
    code_mapped |= (segment.p_flags & PF_X) &&
                   elf_load_maps_file_range(segment, text_offset, text->sh_addr, text->sh_size);
    inside_segment |= segment.p_vaddr < *address && *address - segment.p_vaddr < segment.p_filesz;
  }
  return code_mapped && inside_segment;
}

struct WaitcheckSelection {
  uint64_t entry_offset;
  std::optional<uint32_t> wavefront_size;
  IsaFamily arch;

  // An unsized symbol can still name a complete descriptor. Exclude a
  // definition from coverage only when readable descriptor bytes establish
  // that it selects another entry or a wave outside the requested group.
  bool excludes(const CodeObject &object, const Elf64_Sym &symbol, const Elf64_Shdr &owner,
                uint64_t text_vaddr) const {
    using KD = amdhsa::kernel_descriptor_t;
    if (owner.sh_type != SHT_PROGBITS || symbol.st_value < owner.sh_addr ||
        !fits_in_image(owner.sh_offset, owner.sh_size, object.image_size()) ||
        !fits_in_image(symbol.st_value - owner.sh_addr, sizeof(KD), owner.sh_size)) {
      return false;
    }
    const auto bytes = object.loaded_bytes(symbol.st_value, sizeof(KD));
    if (bytes.empty() ||
        bytes.data() != object.image_data() + owner.sh_offset + (symbol.st_value - owner.sh_addr)) {
      return false;
    }
    KD descriptor;
    std::memcpy(&descriptor, bytes.data(), sizeof(descriptor));
    const auto entry = add_signed_offset(symbol.st_value, descriptor.kernel_code_entry_byte_offset);
    if (!entry) {
      return false;
    }
    return *entry < text_vaddr || *entry - text_vaddr != entry_offset ||
           (wavefront_size && kernel_wavefront_size(arch, descriptor) != *wavefront_size);
  }
};

struct WaitcheckSymbols {
  std::map<uint64_t, uint64_t> function_sizes;
  // Key by descriptor address so aliases and duplicate symbol tables describe
  // a single dispatch. The names borrow bytes from the code object.
  std::map<uint64_t, std::string_view> kernel_definitions;
};

[[nodiscard]] WaitcheckSymbols
find_waitcheck_symbols(const CodeObject &code_object, bool collect_definitions = false,
                       const WaitcheckSelection *selection = nullptr) {
  const Section *text =
      code_object.text_sections().size() == 1 ? code_object.text_sections().front() : nullptr;
  if (!text && !collect_definitions) {
    return {};
  }

  const auto image = std::span(reinterpret_cast<const uint8_t *>(code_object.image_data()),
                               code_object.image_size());
  if (image.size() < sizeof(Elf64_Ehdr)) {
    return {};
  }
  Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, image.data(), sizeof(ehdr));
  if (std::memcmp(ehdr.e_ident, EI_MAGIC, EI_MAGIC_SIZE) != 0 ||
      ehdr.e_ident[EI_CLASS] != ELFCLASS64 || ehdr.e_shentsize != sizeof(Elf64_Shdr)) {
    return {};
  }
  const auto sections =
      read_elf_table<Elf64_Shdr>(image, ehdr.e_shoff, ehdr.e_shnum, ehdr.e_shentsize);
  if (!sections) {
    return {};
  }

  const uint64_t text_vaddr = text ? text->vaddr() : 0;
  const uint64_t text_size = text ? text->size() : 0;
  WaitcheckSymbols result;
  for (const auto &table : *sections) {
    if ((table.sh_type != SHT_SYMTAB && table.sh_type != SHT_DYNSYM) ||
        table.sh_entsize != sizeof(Elf64_Sym) ||
        !fits_in_image(table.sh_offset, table.sh_size, image.size())) {
      continue;
    }

    std::string_view names;
    if (collect_definitions && table.sh_link < sections->size()) {
      const auto &strtab = (*sections)[table.sh_link];
      if (fits_in_image(strtab.sh_offset, strtab.sh_size, image.size())) {
        names = {reinterpret_cast<const char *>(image.data() + strtab.sh_offset), strtab.sh_size};
      }
    }
    const size_t symbol_count = table.sh_size / sizeof(Elf64_Sym);
    for (size_t i = 0; i < symbol_count; ++i) {
      Elf64_Sym sym;
      std::memcpy(&sym, image.data() + table.sh_offset + i * sizeof(sym), sizeof(sym));
      const auto type = elf_symbol_type(sym.st_info);
      if (type == kElfSymbolTypeFunc && sym.st_size != 0 && sym.st_shndx < sections->size() &&
          ((*sections)[sym.st_shndx].sh_flags & SHF_EXECINSTR) != 0 && sym.st_value >= text_vaddr &&
          sym.st_value - text_vaddr < text_size) {
        result.function_sizes.insert_or_assign(sym.st_value - text_vaddr, sym.st_size);
      }

      // ROCr recognizes nonlocal .kd objects regardless of their declared
      // size or where the entry points. Keep those definitions independent
      // of the scanner's stricter checks for a usable descriptor.
      if (!collect_definitions || sym.st_shndx == SHN_UNDEF ||
          (type != kElfSymbolTypeAmdGpuHsaKernel &&
           (type != kElfSymbolTypeObject || elf_symbol_bind(sym.st_info) == kElfSymbolBindLocal))) {
        continue;
      }
      std::string_view name;
      if (sym.st_name < names.size()) {
        name = names.substr(sym.st_name);
        name = name.substr(0, name.find('\0'));
      }
      if (type == kElfSymbolTypeAmdGpuHsaKernel || name.ends_with(".kd")) {
        if (selection && text && type == kElfSymbolTypeObject && sym.st_shndx < sections->size() &&
            selection->excludes(code_object, sym, (*sections)[sym.st_shndx], text_vaddr)) {
          continue;
        }
        result.kernel_definitions.try_emplace(sym.st_value, name);
      }
    }
  }
  return result;
}

// Older hand-written objects can supply the kernel argument extent solely in the
// AMDHSA metadata consumed by the loader. Require an unambiguous descriptor symbol.
std::map<std::string, uint32_t> metadata_kernarg_sizes(std::span<const uint8_t> image) {
  std::map<std::string, uint32_t> sizes;
  const auto document = amdhsa::MetadataDocument::parse(image);
  if (document.failed()) {
    return sizes;
  }
  const auto *kernels = document.value().root().field("amdhsa.kernels");
  if (!kernels) {
    return sizes;
  }
  for (const auto &entry : kernels->array) {
    const auto *symbol = entry.field(".symbol");
    if (!symbol || symbol->kind != amdhsa::MetadataValue::Kind::String ||
        !symbol->string.ends_with(".kd")) {
      continue;
    }
    const auto name = symbol->string.substr(0, symbol->string.size() - 3);
    auto [item, unique] = sizes.try_emplace(
        std::string(name), entry.integer_field(".kernarg_segment_size").value_or(0));
    if (!unique) {
      item->second = 0;
    }
  }
  return sizes;
}

[[nodiscard]] std::vector<WaitcheckKernelInfo>
find_waitcheck_kernels_exact(const CodeObject &code_object, rocjitsu::IsaFamily arch,
                             WaitcheckKernelCoverage *coverage,
                             const WaitcheckSelection *selection = nullptr) {
  auto symbols = find_waitcheck_symbols(code_object, coverage != nullptr, selection);
  std::vector<WaitcheckKernelInfo> kernels;
  if (code_object.text_sections().size() == 1) {
    const Section &text = *code_object.text_sections().front();
    const auto image = std::span(reinterpret_cast<const uint8_t *>(code_object.image_data()),
                                 code_object.image_size());
    for (auto &info : scan_kernel_descriptors(image, text.sectionOffset(), text.size(),
                                              text.sectionHeaderIndex(), /*include_weak=*/true)) {
      symbols.kernel_definitions.erase(info.descriptor_vaddr);
      const auto size = symbols.function_sizes.find(info.entry_text_offset);
      kernels.push_back(waitcheck_kernel_from_descriptor(
          std::move(info.kernel_name), info.descriptor_vaddr, info.entry_text_offset,
          size == symbols.function_sizes.end() ? 0 : size->second, arch, info.descriptor));
    }
  }
  if (coverage) {
    coverage->unindexed = symbols.kernel_definitions.size();
    coverage->error.clear();
    if (coverage->unindexed != 0) {
      coverage->error = "unindexed kernel descriptor: ";
      coverage->error += symbols.kernel_definitions.begin()->second;
    }
  }
  std::ranges::sort(kernels, [](const auto &a, const auto &b) {
    return std::tie(a.entry_offset, a.descriptor_vaddr) <
           std::tie(b.entry_offset, b.descriptor_vaddr);
  });
  return kernels;
}

[[nodiscard]] std::vector<WaitcheckKernelInfo>
find_waitcheck_kernels(const CodeObject &code_object, rocjitsu::IsaFamily arch,
                       WaitcheckKernelCoverage *coverage,
                       const WaitcheckSelection *selection = nullptr) {
  std::map<std::pair<uint64_t, uint32_t>, size_t> entry_modes;
  std::vector<WaitcheckKernelInfo> kernels;
  for (auto &exact : find_waitcheck_kernels_exact(code_object, arch, coverage, selection)) {
    const auto [it, inserted] =
        entry_modes.try_emplace({exact.entry_offset, exact.wavefront_size}, kernels.size());
    if (!inserted) {
      auto &kernel = kernels[it->second];
      kernel.alias_descriptor_vaddrs.push_back(exact.descriptor_vaddr);
      kernel.has_kernarg_preload |= exact.has_kernarg_preload;
      kernel.min_vgprs = std::min(kernel.min_vgprs, exact.min_vgprs);
      kernel.max_vgprs = std::max(kernel.max_vgprs, exact.max_vgprs);
      kernel.min_sgprs = std::min(kernel.min_sgprs, exact.min_sgprs);
      kernel.max_sgprs = std::max(kernel.max_sgprs, exact.max_sgprs);
      kernel.max_memory_vgprs = std::max(kernel.max_memory_vgprs, exact.max_memory_vgprs);
      kernel.max_memory_acc_vgprs =
          std::max(kernel.max_memory_acc_vgprs, exact.max_memory_acc_vgprs);
      continue;
    }
    kernels.push_back(std::move(exact));
  }
  std::ranges::sort(kernels, {}, &WaitcheckKernelInfo::entry_offset);
  return kernels;
}

[[nodiscard]] std::vector<uint64_t> find_waitcheck_function_entries(const CodeObject &code_object) {
  const auto function_sizes = find_waitcheck_symbols(code_object).function_sizes;
  std::vector<uint64_t> entries;
  entries.reserve(function_sizes.size());
  for (const auto &[entry, size] : function_sizes) {
    (void)size;
    entries.push_back(entry);
  }
  return entries;
}
// A literal can resemble an instruction, so inspect every possible aligned
// instruction start. Reject register-sourced MODE writes and any immediate
// whose original or shifted bits might set VGPR_MSB on either gfx1250 revision.
bool image_preserves_zero_vgpr_banks(std::span<const uint8_t> text) {
  if (text.size() % sizeof(uint32_t) != 0) {
    return false;
  }
  const auto word_at = [&](size_t offset) {
    uint32_t word = 0;
    std::memcpy(&word, text.data() + offset, sizeof(word));
    return word;
  };
  constexpr auto set_msb = cdna5::build_sopp(cdna5::kSSetVgprMsbSopp)[0] >> 16;
  constexpr auto setreg = cdna5::build_sopk(cdna5::kSSetregB32Sopk)[0] >> 23;
  constexpr auto setreg_imm = cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk)[0] >> 23;
  for (size_t offset = 0; offset < text.size(); offset += sizeof(uint32_t)) {
    const uint32_t word = word_at(offset);
    if ((word >> 16) == set_msb && (word & 0xffu) != 0) {
      return false;
    }
    const uint32_t opcode = word >> 23;
    if (opcode != setreg && opcode != setreg_imm) {
      continue;
    }
    const auto hwreg = static_cast<uint16_t>(word);
    if (amdgpu::decode_hwreg_slice(hwreg).id != amdgpu::MODE_HWREG) {
      continue;
    }
    if (opcode == setreg || text.size() - offset < 2 * sizeof(uint32_t)) {
      return false;
    }
    const uint32_t literal = word_at(offset + sizeof(uint32_t));
    auto banks = amdgpu::unpack_vgpr_msb_banks(uint8_t{0});
    amdgpu::apply_vgpr_msb_mode_write(banks, hwreg, literal);
    if ((literal & amdgpu::VGPR_MSB_MODE_MASK) != 0 ||
        amdgpu::pack_vgpr_msb_banks(banks) != std::optional<uint8_t>{0}) {
      return false;
    }
  }
  return true;
}

bool needs_indirect_call_target(const BasicBlock &block) {
  const auto *term = block.terminator();
  if (block.successor_issue() != BasicBlock::SuccessorIssue::IndirectControlFlow || !term ||
      term->mnemonic() != "s_swap_pc_i64") {
    return false;
  }
  const auto &targets = block.static_indirect_call_fixups();
  return targets.empty() || std::ranges::any_of(targets, &IndirectCallFixup::source_incomplete);
}

bool has_closed_device_transfers(const BasicBlock &block) {
  if (block.successor_issue() == BasicBlock::SuccessorIssue::None) {
    return true;
  }
  const auto *term = block.terminator();
  if (block.successor_issue() != BasicBlock::SuccessorIssue::IndirectControlFlow || !term) {
    return false;
  }
  const auto &targets = block.static_indirect_call_fixups();
  if (!targets.empty()) {
    return std::ranges::none_of(targets, &IndirectCallFixup::source_incomplete);
  }
  // The ordinary context graph separately verifies that this transfer matches
  // the active incoming call's return register before following it.
  return term->mnemonic() == "s_set_pc_i64" && term->raw_encoding() &&
         (term->raw_encoding()[0] & 0xffu) == 30;
}

void retry_gfx1250_indirect_calls(const CodeObject &code_object, Decoder &decoder,
                                  BasicBlock::BuildOptions options,
                                  std::vector<std::unique_ptr<BasicBlock>> &blocks) {
  if (std::ranges::none_of(blocks,
                           [](const auto &block) { return needs_indirect_call_target(*block); }) ||
      code_object.text_sections().size() != 1) {
    return;
  }
  const auto &section = *code_object.text_sections().front();
  const auto text = std::span(reinterpret_cast<const uint8_t *>(section.data()), section.size());
  if (!image_preserves_zero_vgpr_banks(text)) {
    return;
  }
  const auto symbols = find_waitcheck_symbols(code_object).function_sizes;
  std::set<uint64_t> decoded;
  std::vector<uint64_t> incomplete_calls;
  for (const auto &block : blocks) {
    decoded.insert(block->start_offset());
    // Discovery can find a block-local call before reaching its helper. When
    // it then splits at the call, the target temporarily loses its proof and
    // stays incomplete. Keep that split from the start of the retry so the
    // target must come from reachable predecessors in every round.
    if (needs_indirect_call_target(*block) && !block->static_indirect_call_fixups().empty()) {
      incomplete_calls.push_back(block->terminator()->src_loc());
    }
  }
  // Seed decoding of referenced symbol bodies. A seed adds no call edge. The
  // normal target analysis must still establish the value at every call site.
  constexpr size_t kMaxAdditionalFunctions = 64;
  std::set<uint64_t> candidates;
  for (const auto &block : blocks) {
    for (const auto &builder : block->static_pc_address_builders()) {
      if (!builder.resolved || builder.poisoned || builder.source_target_offset < 0) {
        continue;
      }
      const auto target = static_cast<uint64_t>(builder.source_target_offset);
      if (symbols.contains(target) && !decoded.contains(target)) {
        candidates.insert(target);
      }
      if (candidates.size() > kMaxAdditionalFunctions) {
        return;
      }
    }
  }
  const std::vector<uint64_t> seeds(candidates.begin(), candidates.end());
  options.decode_seeds = seeds;
  options.split_points = incomplete_calls;
  options.verify_closed_zero_bank_calls = true;
  auto candidate = BasicBlock::build_cfg(code_object, decoder, rocjitsu::IsaFamily::Cdna5, options);
  if (candidate.succeeded() && std::ranges::all_of(candidate.value(), [](const auto &block) {
        return has_closed_device_transfers(*block);
      })) {
    blocks = std::move(candidate.value());
  }
}

constexpr size_t kBoundaryLookaheadLimit = 256;
constexpr size_t kParityLookaheadLimit = 200000;

struct CounterParityRequirement {
  PendingEvent event;
  RegisterRef reg{RegClass::VGPR, 0, 1};
  WaitcheckAccessKind access = WaitcheckAccessKind::Use;
  uint32_t required_count = 0;
  const Instruction *consumer = nullptr;
  uint64_t consumer_section_offset = 0;
  uint64_t consumer_file_offset = 0;
  bool witness_unknown = false;

  static bool can_improve(const std::optional<CounterParityRequirement> &current, uint32_t count) {
    return !current || count < current->required_count ||
           (count == current->required_count && current->witness_unknown);
  }
};

constexpr size_t kMaxParityAlternatives = 8;
struct CounterParityAlternatives {
  std::array<std::vector<CounterParityRequirement>, kCounterCount> values;
};

struct PendingWaitGroup {
  PendingState state_before;
  std::array<std::optional<uint32_t>, kCounterCount> emitted_counts;
  std::string section_name;
  uint64_t section_offset = 0;
  uint64_t file_offset = 0;
  std::string instructions;
  bool non_entry_function_prolog = false;
  uint64_t last_wait_section_offset = 0;
  std::optional<size_t> cfg_block;
  std::vector<WaitFields> joint_flat_waits{};
  std::vector<WaitFields> vm_vsrc_companions{};
  std::unique_ptr<PendingState> vm_vsrc_without_field{};
  std::array<uint64_t, kCounterCount> field_offsets{};

  void append(const Instruction &inst, uint64_t offset, const WaitFields &fields) {
    last_wait_section_offset = offset;
    for (size_t i = 0; i < fields.size(); ++i) {
      // Retain the instruction supplying the strongest count. On a tie use
      // the last one, which also guards paths entering later in the group.
      if (fields[i] && (!emitted_counts[i] || *fields[i] <= *emitted_counts[i])) {
        emitted_counts[i] = fields[i];
        field_offsets[i] = offset;
      }
    }
    if (!instructions.empty()) {
      instructions += "; ";
    }
    instructions += inst.disassemble();
  }
};

struct CfgInstructionView {
  uint64_t section_offset = 0;
  const Instruction *instruction = nullptr;
  // Exclusive end of a straight-line run that leaves path-search state intact.
  size_t neutral_run_end = 0;
  size_t predicate_index = std::numeric_limits<size_t>::max();
  uint64_t issued_counters = 0;
  uint64_t issued_scalar_result_counters = 0;
  uint64_t issued_scc_write_counters = 0;
  uint64_t zero_wait_counters = 0;
  std::vector<uint16_t> scalar_result_dest_sgprs;
  bool scalar_result_dest_exec = false;
  bool scalar_result_dest_vcc = false;
  bool scalar_result_dest_scc = false;
  bool scalar_result_dest_unknown = false;
  bool invalidates_scc = false;
  bool invalidates_exec = false;
  bool invalidates_vcc_condition = false;
  VgprMsbState vgpr_msb;
  bool enters_resolved_callee = false;
  std::optional<bool> vector_skip = false;
  std::optional<ExpertSchedulingState> expert_mode_write;
  bool valu_issues_with_empty_exec = false;
  bool scalar_destination_pending = false;
  std::optional<uint16_t> scratch_relative_sgpr;
};

struct PathQueryStart {
  uint64_t offset = 0;
  size_t contexts = 0;
};

struct CfgBlockView {
  const BasicBlock *block = nullptr;
  std::vector<CfgInstructionView> instructions;
  std::vector<size_t> predecessors;
  std::vector<size_t> successors;
  std::optional<size_t> exec_nop_join;
  std::optional<size_t> repeated_exec_filter_arm;
  bool is_entry = false;
};

// Traverse every entry as a child of one virtual root. Keep the same order
// and roots for both the dataflow worklist and the dominator tree.
std::vector<size_t> cfg_reverse_postorder(const std::vector<std::vector<size_t>> &successors,
                                          std::span<uint8_t> is_entry) {
  std::vector<uint8_t> visited(successors.size());
  std::vector<size_t> order;
  order.reserve(successors.size());
  std::vector<std::pair<size_t, size_t>> stack;
  auto visit = [&](size_t root) {
    visited[root] = 1;
    stack.emplace_back(root, 0);
    while (!stack.empty()) {
      auto &[node, index] = stack.back();
      if (index == successors[node].size()) {
        order.push_back(node);
        stack.pop_back();
      } else {
        const size_t next = successors[node][index++];
        if (!visited[next]) {
          visited[next] = 1;
          stack.emplace_back(next, 0);
        }
      }
    }
  };
  for (size_t i = 0; i < successors.size(); ++i) {
    if (is_entry[i] && !visited[i]) {
      visit(i);
    }
  }
  // Whole-section analysis may contain cycles with no predecessorless entry.
  // Treat every node in an unreachable island as a possible entry.
  if (order.size() != successors.size()) {
    for (size_t i = 0; i < successors.size(); ++i) {
      is_entry[i] |= !visited[i];
    }
    for (size_t i = 0; i < successors.size(); ++i) {
      if (!visited[i]) {
        visit(i);
      }
    }
  }
  std::ranges::reverse(order);
  return order;
}

// Count retained vector capacity even after a wait clears its events.
// TRANS can also retain distinct witnesses from many incoming paths.
size_t cfg_event_bytes(const PendingState &state) {
  size_t bytes = state.trans_result_hazards.size() *
                 (sizeof(TransResultHazards::value_type) + 4 * sizeof(void *));
  for (const auto &events : state.pending) {
    bytes += events.capacity() * sizeof(PendingEvent);
  }
  return bytes;
}

struct ScalarValueConstraint {
  std::optional<uint32_t> equal;
  std::set<uint32_t> not_equal;
  std::optional<uint32_t> unsigned_min;
  std::optional<uint32_t> unsigned_max;
};

using ScalarConstraints = std::map<uint16_t, ScalarValueConstraint>;

struct SccPredicate {
  enum class Kind : uint8_t { EqImm, GeUnsignedImm, LeUnsignedImm, Constant };

  Kind kind = Kind::EqImm;
  uint16_t sgpr = 0;
  uint32_t value = 0;
  bool operator==(const SccPredicate &) const = default;
};

struct MaskedSccPredicate {
  uint16_t source;
  uint32_t mask;
  uint32_t value;
  auto operator<=>(const MaskedSccPredicate &) const = default;
};

// Substitute this counter only in the physical wait group. A threshold replay
// can also tighten its encoded minimum or test that exact same value.
struct WaitRange {
  uint64_t first;
  uint64_t last;
  uint32_t count;
  std::optional<uint32_t> original_minimum = {};
  auto operator<=>(const WaitRange &) const = default;
};

struct LoopParity {
  uint16_t saved, live;
  auto operator<=>(const LoopParity &) const = default;
};

struct ParityStep {
  uint8_t pairs;
  uint8_t on_true;
  uint8_t on_false;
};

struct Analyzer : private WaitcheckStateOps {
  [[nodiscard]] static bool is_dsdir(std::string_view mnemonic) {
    return mnemonic == "ds_param_load" || mnemonic == "ds_direct_load" ||
           mnemonic == "lds_param_load" || mnemonic == "lds_direct_load";
  }
  [[nodiscard]] static bool is_scalar_memory_op(std::string_view mnemonic) {
    return mnemonic.starts_with("s_load") || mnemonic.starts_with("s_buffer_load") ||
           mnemonic.starts_with("s_store") || mnemonic.starts_with("s_buffer_store") ||
           mnemonic.starts_with("s_atc_probe") || mnemonic.starts_with("s_atomic_") ||
           mnemonic.starts_with("s_buffer_atomic_") || mnemonic.starts_with("s_scratch_load") ||
           mnemonic.starts_with("s_scratch_store") || mnemonic.starts_with("s_dcache_") ||
           mnemonic == "s_gl1_inv" || mnemonic == "s_memtime" || mnemonic == "s_memrealtime" ||
           mnemonic == "s_get_barrier_state" || mnemonic == "s_get_waveid_in_workgroup";
  }
  [[nodiscard]] static bool is_vmem_store(std::string_view mnemonic) {
    return mnemonic.starts_with("global_store") || mnemonic.starts_with("scratch_store") ||
           mnemonic.starts_with("buffer_store") || mnemonic.starts_with("tbuffer_store") ||
           mnemonic.starts_with("image_store");
  }
  [[nodiscard]] static bool is_vmem_atomic(std::string_view mnemonic) {
    return mnemonic.starts_with("global_atomic") || mnemonic.starts_with("flat_atomic") ||
           mnemonic.starts_with("buffer_atomic") || mnemonic.starts_with("image_atomic");
  }
  [[nodiscard]] static bool is_image_atomic(std::string_view mnemonic) {
    return mnemonic.starts_with("image_atomic");
  }
  [[nodiscard]] static bool is_async_lds_load(std::string_view mnemonic) {
    return mnemonic.starts_with("global_load_async_to_lds") ||
           mnemonic.starts_with("cluster_load_async_to_lds");
  }
  [[nodiscard]] static bool is_async_lds_store(std::string_view mnemonic) {
    return mnemonic.starts_with("global_store_async_from_lds");
  }

  Analyzer(WaitcheckReport &report, WaitcheckOptions options, uint32_t elf_flags = 0,
           std::span<const uint8_t> image = {}, uint8_t hsa_abi = 0)
      : report_(report), options_(options),
        tracks_d16_halves_(tracks_d16_subregisters(report.arch, elf_flags, hsa_abi)),
        image_(image) {
    const auto &registry = options.registry.get();
    if (const auto *arch = registry.find(report.arch)) {
      const auto bound = std::ranges::find(arch->bindings, elf_flags & EF_AMDGPU_MACH,
                                           &IsaTargetBinding::elf_machine);
      const auto selected = options.concrete_gpu_target
                                ? std::ranges::find(arch->bindings, *options.concrete_gpu_target,
                                                    &IsaTargetBinding::public_id)
                                : arch->bindings.end();
      if (options.concrete_gpu_target && selected == arch->bindings.end()) {
        report_.supported = false;
        report_.analysis_error = "concrete GPU target does not match waitcheck architecture";
        return;
      }
      if (selected != arch->bindings.end() && (elf_flags & EF_AMDGPU_MACH) != 0 &&
          selected->elf_machine != (elf_flags & EF_AMDGPU_MACH)) {
        report_.supported = false;
        report_.analysis_error = "concrete GPU target conflicts with ELF machine";
        return;
      }
      const IsaTargetBinding *gpu_target = nullptr;
      if (bound != arch->bindings.end()) {
        gpu_target = &*bound;
      } else if (selected != arch->bindings.end()) {
        gpu_target = &*selected;
      } else {
        gpu_target = registry.find_default_target(*arch);
      }
      // A default target can supply a decoder, but its faster completion
      // windows are not evidence for a target-less input.
      if (bound != arch->bindings.end() || selected != arch->bindings.end()) {
        target_ = gpu_target->public_id;
      }
      setreg_vgpr_msb_fixup_ = target_ != ROCJITSU_CODE_TARGET_INVALID && gpu_target &&
                               gpu_target->capabilities.setreg_vgpr_msb_fixup;
      decoder_ = gpu_target ? Decoder::create(registry, gpu_target->public_id)
                            : Decoder::create(registry, report.arch);
    }
    if (!decoder_) {
      report_.supported = false;
      report_.analysis_error = "failed to create decoder";
    }
  }

  Decoder &decoder() const { return *decoder_; }
  rj_code_target_id_t target() const { return target_; }

  void analyze_stream(std::span<const uint32_t> words, rocjitsu::IsaFamily arch,
                      std::string section_name, uint64_t file_offset_base) {
    legacy_sgpr_aliases_ = arch_uses_legacy_flat_scratch_sgprs(arch);
    current_kernel_ = nullptr;
    source_allocation_may_change_ = false;
    wmma_arb_stall_may_be_disabled_ = false;
    stream_words_ = words;
    track_sgpr_offsets_ = true;
    track_gpr_index_ = isa_properties(arch).mode_has_gpr_idx_en;
    wavefront_size_ = options_.fallback_wavefront_size.value_or(64);
    if (arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4) {
      // Raw streams can establish addresses explicitly, but have no entry ABI.
      lds_dma_lane_.emplace();
    }

    PendingState state;
    state.expert_scheduling.enabled = amdgpu::supports_expert_scheduling(arch);
    std::optional<PendingWaitGroup> pending_wait_group;
    size_t word_index = 0;
    while (word_index < words.size()) {
      std::unique_ptr<Instruction> inst;
      {
        const auto emit_decode_error = [&](std::string_view message) {
          set_analysis_error(section_name, word_index * sizeof(uint32_t), message);
        };
        DecodeResult decoded =
            decoder_->decode_window(words.subspan(word_index), word_index * sizeof(uint32_t),
                                    DecodeErrorEmitter(emit_decode_error));
        if (decoded.failed()) {
          return;
        }
        inst = std::move(decoded).value();
      }
      if (!inst || inst->size() <= 0) {
        break;
      }

      const size_t inst_words = static_cast<size_t>(inst->size()) / sizeof(uint32_t);
      if (inst_words == 0 || word_index + inst_words > words.size()) {
        break;
      }

      const auto section_offset = static_cast<uint64_t>(word_index * sizeof(uint32_t));
      const auto file_offset = file_offset_base + section_offset;
      source_allocation_may_change_ |= inst->mnemonic() == "s_alloc_vgpr";
      wmma_arb_stall_may_be_disabled_ |= wmma_arb_stall_disable_write(*inst, arch);
      update_counter_parity_group(pending_wait_group, state, *inst, section_name, section_offset,
                                  file_offset, arch);
      analyze_instruction(state, *inst, section_name, section_offset, file_offset, arch, true);
      ++report_.instructions_analyzed;
      if (is_control_flow_transfer(*inst) &&
          !is_program_path_terminator(*inst, arch, /*assume_trap_two_aborts=*/false)) {
        // A raw word span has no CFG. Following the next encoded instruction
        // could skip a wait on the taken path and claim a false pass.
        report_.complete = false;
        report_.analysis_error = "raw waitcheck stream control flow requires a code object CFG";
        return;
      }
      word_index += inst_words;
      if (should_stop_after_diagnostic()) {
        break;
      }
    }
    finish_counter_parity_block(pending_wait_group, arch);
  }

  void analyze_cfg(std::vector<std::unique_ptr<BasicBlock>> &blocks,
                   const std::string &section_name, uint64_t file_offset_base,
                   rocjitsu::IsaFamily arch, uint32_t wavefront_size, uint64_t text_size,
                   bool executable_after_text, std::span<const uint64_t> entry_offsets = {},
                   bool non_entry_function = false,
                   std::span<const uint64_t> abi_function_entries = {}) {
    if (blocks.empty()) {
      return;
    }
    wavefront_size_ = wavefront_size;
    rdna1_saved_exec_enabled_ = false;
    path_wait_facts_.clear();
    private_flat_addresses_.clear();
    flat_result_counters_.clear();
    scratch_prologue_cache_.clear();
    scratch_writer_cache_.clear();
    scratch_callee_cache_.clear();
    scalar_apertures_.clear();
    has_scalar_aperture_ = false;
    check_aperture_guards_ = false;
    private_proof_roots_.clear();
    relative_cfg_waits_.clear();
    relative_cfg_m0_.clear();
    indexed_cfg_.clear();
    index_limits_.clear();

    std::unordered_map<const BasicBlock *, size_t> block_index;
    block_index.reserve(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
      block_index.emplace(blocks[i].get(), i);
    }

    // The CFG starts with VSKIP clear. A lane move might be skipped after
    // a mode change or select another register through GPR_IDX or
    // S_ALLOC_VGPR. Check possible callees before trusting a lane spill.
    bool vskip_may_enable = false;
    const auto text =
        file_offset_base <= image_.size() && text_size <= image_.size() - file_offset_base
            ? image_.subspan(file_offset_base, text_size)
            : std::span<const uint8_t>{};
    const bool can_index = isa_properties(arch).mode_has_gpr_idx_en;
    // CDNA1-4 drop writes to unallocated SGPRs and can read s[0:1] instead.
    // A return pair and any scalar backup must fit every matching descriptor.
    const uint32_t link_sgprs = minimum_pc_sgprs(arch, current_kernel_);

    // A named write can invalidate a guard on a numbered gfx942 SGPR even
    // when the pending memory result is in an unrelated register.
    legacy_sgpr_aliases_ = arch == rocjitsu::IsaFamily::Cdna3 && current_kernel_ &&
                           current_kernel_->min_sgprs &&
                           link_sgprs < amdgpu::kFlatScratchSelectorFirst;

    track_gpr_index_ = false;
    uint32_t link_vgprs = current_kernel_ ? current_kernel_->min_vgprs : 0;
    for (const auto &block : blocks) {
      for (const Instruction &inst : block->instructions()) {
        std::optional<bool> skip = false;
        update_vector_skip(skip, inst, arch);
        if (arch_uses_legacy_flat_scratch_sgprs(arch) && !legacy_sgpr_aliases_ &&
            WaitcheckTarget::is_scalar_memory_op(inst)) {
          legacy_sgpr_aliases_ = smem_writes_fixed_scratch(inst);
        }
        vskip_may_enable |= skip != false;
        if (can_index && !track_gpr_index_ && may_enable_gpr_indexing(inst, text, arch)) {
          track_gpr_index_ = true;
        }
        if (inst.mnemonic() == "s_alloc_vgpr" || track_gpr_index_) {
          link_vgprs = 0;
        }
      }
    }

    // A shared helper may be called from many sites. Keep the active return
    // continuation in the analysis-node identity so an s_setpc_b64 return can
    // resume only the call that created that context. Without this expansion,
    // later calls can return into earlier, mutually exclusive continuations and
    // manufacture impossible pending-event paths.
    // Keep the callee entry as well as the return continuation. Generated
    // device helpers can recurse; re-entering an already active callee is
    // summarized at that call's continuation instead of enumerating an
    // exponential family of finite stacks up to the hard depth limit.
    // The optional third component identifies the first block executed after
    // one specific call returns. Keeping it in the node identity consumes the
    // link-register seed after that block, so a later loop backedge does not
    // manufacture another return from the call.
    // A matching s_setpc source is a return only while it still contains the
    // caller's link. LLVM can spill the same word again around a nested
    // call, then restore it from the original prologue spill at function exit.
    struct LinkLaneSpill {
      using Lane = std::pair<uint16_t, uint8_t>;
      std::array<std::array<std::optional<Lane>, 2>, 2> halves;
      uint8_t restored = 0;
      auto operator<=>(const LinkLaneSpill &) const = default;
    };
    using CallFrame = std::tuple<size_t, uint16_t, size_t, uint64_t, bool, std::optional<uint16_t>,
                                 LinkLaneSpill, bool, bool>;
    using CallContinuationSeed = std::pair<uint16_t, uint64_t>;
    using AnalysisNodeKey =
        std::tuple<size_t, std::vector<CallFrame>, std::optional<CallContinuationSeed>,
                   std::pair<bool, uint8_t>, bool>;
    constexpr size_t kMaxCallDepth = 32;
    // Large device helpers can exceed 262,144 distinct block/return-stack
    // pairs despite having under 1,500 physical blocks. Keep a fixed bound
    // independent of physical block count; reaching it reports incomplete.
    constexpr size_t kCallContextNodeAllowance = 524288;
    const size_t max_analysis_nodes =
        std::max(blocks.size() * 32, blocks.size() + kCallContextNodeAllowance);

    std::map<AnalysisNodeKey, size_t> analysis_node_index;
    std::vector<AnalysisNodeKey> analysis_node_keys;
    std::vector<BasicBlock *> analysis_blocks;
    std::vector<std::vector<size_t>> cfg_successors;
    std::vector<uint8_t> conservative_sgpr_entries;
    std::vector<size_t> expansion_worklist;

    auto get_or_add_node = [&](AnalysisNodeKey key) -> std::optional<size_t> {
      if (const auto it = analysis_node_index.find(key); it != analysis_node_index.end()) {
        return it->second;
      }
      if (analysis_node_keys.size() >= max_analysis_nodes) {
        return std::nullopt;
      }
      const size_t index = analysis_node_keys.size();
      analysis_node_index.emplace(key, index);
      analysis_blocks.push_back(blocks[std::get<0>(key)].get());
      analysis_node_keys.push_back(std::move(key));
      cfg_successors.emplace_back();
      conservative_sgpr_entries.push_back(0);
      expansion_worklist.push_back(index);
      return index;
    };

    auto set_call_context_limit_error = [&] {
      size_t deepest_stack = 0;
      size_t setpc_nodes = 0;
      size_t matching_return_nodes = 0;
      for (const auto &key : analysis_node_keys) {
        deepest_stack = std::max(deepest_stack, std::get<1>(key).size());
      }
      for (size_t i = 0; i < analysis_node_keys.size(); ++i) {
        const Instruction *term = analysis_blocks[i]->terminator();
        if (term == nullptr ||
            (term->mnemonic() != "s_setpc_b64" && term->mnemonic() != "s_set_pc_i64")) {
          continue;
        }
        ++setpc_nodes;
        if (!std::get<1>(analysis_node_keys[i]).empty() && term->raw_encoding() != nullptr &&
            static_cast<uint16_t>(term->raw_encoding()[0] & 0xffu) ==
                std::get<1>(std::get<1>(analysis_node_keys[i]).back())) {
          ++matching_return_nodes;
        }
      }
      report_.analysis_error = "waitcheck call-context graph exceeded node limit: nodes=" +
                               std::to_string(analysis_node_keys.size()) +
                               " blocks=" + std::to_string(blocks.size()) +
                               " deepest_call_stack=" + std::to_string(deepest_stack) +
                               " setpc_nodes=" + std::to_string(setpc_nodes) +
                               " matching_return_nodes=" + std::to_string(matching_return_nodes);
    };

    std::vector<size_t> root_blocks;
    if (entry_offsets.empty()) {
      // Symbol-less section analysis has no distinguished entry point.
      root_blocks.resize(blocks.size());
      std::iota(root_blocks.begin(), root_blocks.end(), 0);
    } else {
      // Reachable kernel CFGs must start with an empty call stack only at the
      // real entry points. Seeding every helper as another empty-stack root
      // duplicates its graph and analyzes returns without their callers.
      for (uint64_t entry_offset : entry_offsets) {
        const auto it = std::ranges::find_if(
            blocks, [&](const auto &block) { return block->start_offset() == entry_offset; });
        if (it == blocks.end()) {
          report_.supported = false;
          report_.analysis_error = "waitcheck CFG entry block is missing";
          return;
        }
        root_blocks.push_back(static_cast<size_t>(std::distance(blocks.begin(), it)));
      }
    }
    const bool rdna3 = arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5;
    if (rdna3 || amdgpu::legacy_flat_issues_both_counter_domains(arch)) {
      bool may_index = false;
      for (const auto &block : blocks) {
        for (const auto &inst : block->instructions()) {
          if (const auto aperture = scalar_aperture(inst)) {
            has_scalar_aperture_ = true;
            check_aperture_guards_ |= *aperture == WaitCounterKind::Ds;
          }
          const auto name = inst.mnemonic();
          may_index |= name.starts_with("s_set_gpr_idx") ||
                       (name.starts_with("s_setreg") &&
                        (!inst.num_dst_operands() ||
                         amdgpu::decode_hwreg_slice(inst.dst_operand(0)->encoding_value()).id ==
                             amdgpu::MODE_HWREG));
        }
      }
      // Skipped comparisons and relative source indexing break the tag proof.
      check_aperture_guards_ &= !vskip_may_enable && !may_index;
    }
    if (has_scalar_aperture_ || arch == rocjitsu::IsaFamily::Cdna5) {
      for (size_t root : root_blocks) {
        private_proof_roots_.insert(blocks[root].get());
      }
      for (const auto &block : blocks) {
        for (const BasicBlock::CallEdge &call : block->call_edges()) {
          private_proof_roots_.insert(call.callee);
          if (has_scalar_aperture_) {
            private_proof_roots_.insert(call.continuation);
          }
        }
      }
    }
    std::vector<size_t> root_nodes;
    root_nodes.reserve(root_blocks.size());
    for (size_t i : root_blocks) {
      std::vector<CallFrame> root_stack;
      if (non_entry_function && !entry_offsets.empty() &&
          std::ranges::find(abi_function_entries, entry_offsets.front()) !=
              abi_function_entries.end()) {
        // A standalone AMDHSA function starts with its external return link
        // in s[30:31]. Reuse the ordinary save/restore proof so an overwritten
        // link cannot turn an unresolved jump into an assumed ABI return.
        root_stack.emplace_back(i, 30, i, 0, true, std::nullopt, LinkLaneSpill{}, false, true);
      }
      const auto root = get_or_add_node({i, std::move(root_stack), std::nullopt, {true, 0}, false});
      if (!root) {
        report_.supported = false;
        set_call_context_limit_error();
        return;
      }
      root_nodes.push_back(*root);
      if (tracks_gfx12_sgpr_hazards(arch) && (entry_offsets.empty() || non_entry_function)) {
        conservative_sgpr_entries[*root] = 1;
      }
    }

    std::optional<uint64_t> missing_successor;
    for (size_t work_index = 0; work_index < expansion_worklist.size(); ++work_index) {
      const size_t node_index = expansion_worklist[work_index];
      const AnalysisNodeKey node_key = analysis_node_keys[node_index];
      const BasicBlock &block = *blocks[std::get<0>(node_key)];

      std::vector<CallFrame> call_stack_after_block = std::get<1>(node_key);
      PendingState link_banks;
      link_banks.vgpr_msb = {.mode = std::get<3>(node_key).second,
                             .known = std::get<3>(node_key).first};
      link_banks.vgpr_msb_setreg_hazard = std::get<4>(node_key);
      const auto physical_lane_vgpr = [&](const Operand *operand) -> std::optional<uint16_t> {
        if (!operand) {
          return std::nullopt;
        }
        const auto ref = operand->to_register_ref();
        if (!ref || ref->cls != RegClass::VGPR) {
          return std::nullopt;
        }
        uint16_t index = ref->index;
        if (arch == rocjitsu::IsaFamily::Cdna5 &&
            operand->vgpr_msb_role() != amdgpu::VgprMsbRole::None) {
          if (!link_banks.vgpr_msb.known) {
            return std::nullopt;
          }
          index += 256u * link_banks.vgpr_msb.for_role(operand->vgpr_msb_role());
        }
        // An out-of-range WRITELANE cannot save the link.
        // READLANE can then pick up a different address from VGPR0.
        if (index >= link_vgprs) {
          return std::nullopt;
        }
        return index;
      };
      if (!call_stack_after_block.empty()) {
        size_t innermost_abi_frame = 0;
        for (size_t i = 1; i < call_stack_after_block.size(); ++i) {
          if (std::get<7>(call_stack_after_block[i])) {
            innermost_abi_frame = i;
          }
        }
        for (const Instruction &inst : block.instructions()) {
          const InstDefUse du =
              inst_def_use_for_waitcheck(inst, link_banks.vgpr_msb, arch, wavefront_size);
          const auto name = inst.mnemonic();
          const bool move_pair = inst.mnemonic() == "s_mov_b64" && inst.num_dst_operands() == 1 &&
                                 inst.num_src_operands() == 1;
          const auto dst = move_pair ? inst.dst_operand(0)->to_register_ref() : std::nullopt;
          const auto src = move_pair ? inst.src_operand(0)->to_register_ref() : std::nullopt;
          const bool sgpr_pair = dst && src && dst->cls == RegClass::SGPR &&
                                 src->cls == RegClass::SGPR && dst->width == 2 && src->width == 2;
          const bool relative_sgpr_write =
              name.starts_with("s_movreld") || name.starts_with("s_movrelsd");
          const bool relative_vgpr_write = name.starts_with("v_movreld") ||
                                           name.starts_with("v_movrelsd") ||
                                           name.starts_with("v_swaprel");
          const bool writelane = name == "v_writelane_b32" && inst.num_dst_operands() == 1 &&
                                 inst.num_src_operands() == 3 &&
                                 (!inst.is_vskip_affected() || !vskip_may_enable);
          const bool readlane = name == "v_readlane_b32" && inst.num_dst_operands() == 1 &&
                                inst.num_src_operands() >= 2 &&
                                (!inst.is_vskip_affected() || !vskip_may_enable);
          const auto write_vgpr =
              writelane ? physical_lane_vgpr(inst.dst_operand(0)) : std::nullopt;
          // Decoder operand order differs between VOP3 and VOP1. The saved
          // SGPR and literal lane are adjacent in either form.
          std::optional<RegisterRef> write_source;
          std::optional<uint64_t> write_lane;
          if (writelane) {
            for (int operand = 0; operand + 1 < inst.num_src_operands(); ++operand) {
              const auto source = inst.src_operand(operand)->to_register_ref();
              const auto lane = inst.src_operand(operand + 1)->const_value();
              if (source && source->cls == RegClass::SGPR && lane) {
                write_source = source;
                write_lane = lane;
                break;
              }
            }
          }
          const auto read_sgpr = readlane ? inst.dst_operand(0)->to_register_ref() : std::nullopt;
          const auto read_vgpr = readlane ? physical_lane_vgpr(inst.src_operand(0)) : std::nullopt;
          const auto read_lane = readlane ? inst.src_operand(1)->const_value() : std::nullopt;
          for (size_t frame_index = 0; frame_index < call_stack_after_block.size(); ++frame_index) {
            auto &frame = call_stack_after_block[frame_index];
            const uint16_t link = std::get<1>(frame);
            const auto saved = std::get<5>(frame);
            auto &spill = std::get<6>(frame);
            const bool disjoint_link =
                sgpr_pair && (dst->index + 2 <= link || dst->index >= link + 2);
            const bool copy_link = disjoint_link && std::get<4>(frame) && src->index == link;
            const bool copy_saved = sgpr_pair && saved && src->index == *saved;
            // An AMDHSA callee preserves these VGPRs on return. While it is
            // active, their contents can be temporary values. Keep the
            // caller's spills intact and do not infer new saves or restores
            // in the caller from lane moves using those temporary values.
            const auto preserved_by_callee = [&](uint16_t vgpr) {
              return frame_index < innermost_abi_frame && vgpr >= 40 && vgpr <= 255 &&
                     (vgpr - 40) % 16 < 8;
            };
            // A whole-VGPR write destroys both saved lanes. WRITELANE changes
            // only its selected lane, so the other saved half can survive.
            for (auto &half : spill.halves | std::views::join) {
              if (!half) {
                continue;
              }
              const auto [vgpr, lane] = *half;
              if (preserved_by_callee(vgpr)) {
                continue;
              }
              if (du.defs.intersects(RegisterRef{RegClass::VGPR, vgpr, 1}) &&
                  !(write_vgpr && *write_vgpr == vgpr && write_lane &&
                    *write_lane < wavefront_size && *write_lane != lane)) {
                half.reset();
              }
            }
            if (relative_vgpr_write || name == "s_set_vgpr_msb" || name.starts_with("s_setreg") ||
                name == "s_alloc_vgpr") {
              spill.halves = {};
            }
            if (write_vgpr && !preserved_by_callee(*write_vgpr) && write_source &&
                write_source->cls == RegClass::SGPR && write_source->width == 1 && write_lane &&
                *write_lane < wavefront_size && std::get<4>(frame)) {
              for (unsigned half = 0; half < 2; ++half) {
                if (write_source->index == link + half) {
                  // Bound the call context by keeping the first and most recent
                  // live copy. Dropping a third location only loses precision.
                  auto &copies = spill.halves[half];
                  const LinkLaneSpill::Lane lane{*write_vgpr, static_cast<uint8_t>(*write_lane)};
                  if (!copies[0]) {
                    std::swap(copies[0], copies[1]);
                  }
                  if (copies[0] != lane) {
                    copies[copies[0] ? 1 : 0] = lane;
                  }
                }
              }
            }
            if (relative_sgpr_write || du.defs.intersects(RegisterRef{RegClass::SGPR, link, 2})) {
              std::get<4>(frame) = false;
            }
            if (relative_sgpr_write) {
              spill.restored = 0;
            } else {
              for (unsigned half = 0; half < 2; ++half) {
                if (du.defs.intersects(
                        RegisterRef{RegClass::SGPR, static_cast<uint16_t>(link + half), 1})) {
                  spill.restored &= static_cast<uint8_t>(~(1u << half));
                }
              }
            }
            if (relative_sgpr_write ||
                (saved && du.defs.intersects(RegisterRef{RegClass::SGPR, *saved, 2}))) {
              std::get<5>(frame).reset();
            }
            if ((copy_link || (copy_saved && disjoint_link)) && dst->index + 2u <= link_sgprs) {
              std::get<5>(frame) = dst->index;
            }
            if (copy_saved && dst->index == link) {
              std::get<4>(frame) = true;
            }
            if (read_sgpr && read_sgpr->cls == RegClass::SGPR && read_sgpr->width == 1 &&
                read_vgpr && !preserved_by_callee(*read_vgpr) && read_lane &&
                *read_lane < wavefront_size) {
              for (unsigned half = 0; half < 2; ++half) {
                const auto &copies = spill.halves[half];
                const LinkLaneSpill::Lane lane{*read_vgpr, static_cast<uint8_t>(*read_lane)};
                if (read_sgpr->index == link + half && (copies[0] == lane || copies[1] == lane)) {
                  spill.restored |= static_cast<uint8_t>(1u << half);
                }
              }
              if (spill.restored == 3) {
                std::get<4>(frame) = true;
              }
            }
          }
          if (arch == rocjitsu::IsaFamily::Cdna5) {
            const bool previous_mode_write =
                std::exchange(link_banks.vgpr_msb_setreg_hazard, false);
            apply_vgpr_msb_mode(link_banks, inst, arch, previous_mode_write);
          }
        }
      }
      if (call_stack_after_block.empty() && arch == rocjitsu::IsaFamily::Cdna5) {
        for (const Instruction &inst : block.instructions()) {
          const bool previous_mode_write = std::exchange(link_banks.vgpr_msb_setreg_hazard, false);
          apply_vgpr_msb_mode(link_banks, inst, arch, previous_mode_write);
        }
      }

      auto add_context_edge = [&](size_t target_block_index, std::vector<CallFrame> call_stack,
                                  bool conservative_sgpr_entry = false,
                                  std::optional<CallContinuationSeed> call_continuation =
                                      std::nullopt) -> bool {
        const auto target = get_or_add_node({target_block_index,
                                             std::move(call_stack),
                                             std::move(call_continuation),
                                             {link_banks.vgpr_msb.known, link_banks.vgpr_msb.mode},
                                             link_banks.vgpr_msb_setreg_hazard});
        if (!target) {
          return false;
        }
        if (conservative_sgpr_entry && tracks_gfx12_sgpr_hazards(arch)) {
          conservative_sgpr_entries[*target] = 1;
        }
        auto &successors = cfg_successors[node_index];
        if (std::ranges::find(successors, *target) == successors.end()) {
          successors.push_back(*target);
        }
        return true;
      };

      const Instruction *term = block.terminator();
      if (!call_stack_after_block.empty() && std::get<4>(call_stack_after_block.back()) &&
          term != nullptr && term->size() == static_cast<int>(sizeof(uint32_t)) &&
          (term->mnemonic() == "s_setpc_b64" || term->mnemonic() == "s_set_pc_i64") &&
          block.static_indirect_call_fixups().empty() && term->raw_encoding() != nullptr &&
          static_cast<uint16_t>(term->raw_encoding()[0] & 0xffu) ==
              std::get<1>(call_stack_after_block.back())) {
        if (std::get<8>(call_stack_after_block.back())) {
          continue; // Proven return to the caller outside this code object.
        }
        std::vector<CallFrame> caller_stack = std::move(call_stack_after_block);
        const size_t continuation_index = std::get<0>(caller_stack.back());
        const uint16_t return_sreg = std::get<1>(caller_stack.back());
        const uint64_t source_call_offset = std::get<3>(caller_stack.back());
        caller_stack.pop_back();
        if (!add_context_edge(continuation_index, std::move(caller_stack),
                              /*conservative_sgpr_entry=*/true,
                              CallContinuationSeed{return_sreg, source_call_offset})) {
          report_.supported = false;
          set_call_context_limit_error();
          return;
        }
        continue;
      }

      // A section boundary can cut through executable memory. This also
      // overrides gfx1250's implicit fallthrough terminator at the end of .text.
      if (!missing_successor && executable_after_text && block.end_offset() == text_size &&
          (block.has_implicit_terminator() ||
           block.successor_issue() == BasicBlock::SuccessorIssue::MissingFallthrough)) {
        missing_successor = block.end_offset();
      }
      if (!missing_successor && block.successor_issue() != BasicBlock::SuccessorIssue::None) {
        const auto &fixups = block.static_indirect_call_fixups();
        const bool recovered =
            block.successor_issue() == BasicBlock::SuccessorIssue::IndirectControlFlow &&
            !fixups.empty() && std::ranges::none_of(fixups, &IndirectCallFixup::source_incomplete);
        const bool end_of_region =
            block.successor_issue() == BasicBlock::SuccessorIssue::MissingFallthrough &&
            block.end_offset() == text_size && term && !term->is_branch();
        if (!recovered && !end_of_region) {
          missing_successor = term ? term->src_loc() : block.start_offset();
        }
      }
      for (const BasicBlock *successor : block.successors()) {
        const auto successor_it = block_index.find(successor);
        if (successor_it == block_index.end()) {
          continue;
        }
        const bool is_call_fallthrough =
            std::ranges::any_of(block.call_edges(), [&](const BasicBlock::CallEdge &call) {
              return call.continuation == successor;
            });
        std::optional<CallContinuationSeed> unresolved_call_continuation;
        if (!is_call_fallthrough && term != nullptr && (term->flags() & INDIRECT_CALL) != 0) {
          const Operand *return_operand = term->dst_operand(0);
          const auto return_ref =
              return_operand == nullptr ? std::nullopt : return_operand->to_register_ref();
          if (return_ref && return_ref->cls == RegClass::SGPR) {
            const uint64_t source_call_offset =
                block.end_offset() - static_cast<uint64_t>(term->size());
            unresolved_call_continuation =
                CallContinuationSeed{return_ref->index, source_call_offset};
          }
        }
        if (!is_call_fallthrough && !add_context_edge(successor_it->second, call_stack_after_block,
                                                      unresolved_call_continuation.has_value(),
                                                      unresolved_call_continuation)) {
          report_.supported = false;
          set_call_context_limit_error();
          return;
        }
      }

      for (const BasicBlock::CallEdge &call : block.call_edges()) {
        const auto callee_it = block_index.find(call.callee);
        const auto continuation_it = block_index.find(call.continuation);
        if (callee_it == block_index.end() || continuation_it == block_index.end()) {
          continue;
        }
        if (std::get<1>(node_key).size() >= kMaxCallDepth) {
          report_.supported = false;
          report_.analysis_error = "waitcheck call depth exceeds supported limit";
          return;
        }
        const bool recursive_reentry =
            std::ranges::any_of(std::get<1>(node_key), [&](const CallFrame &frame) {
              return std::get<2>(frame) == callee_it->second;
            });
        if (recursive_reentry) {
          // A returning recursive call can write registers in its callee.
          // Skipping directly to the continuation loses those writes.
          report_.complete = false;
          report_.analysis_error = "recursive call exceeds waitcheck call-context model";
          return;
        }
        std::vector<CallFrame> callee_stack = call_stack_after_block;
        const bool abi_function =
            std::ranges::find(abi_function_entries, call.callee->start_offset()) !=
            abi_function_entries.end();
        callee_stack.emplace_back(continuation_it->second, call.return_sreg, callee_it->second,
                                  call.source_call_offset, call.return_sreg + 2u <= link_sgprs,
                                  std::nullopt, LinkLaneSpill{}, abi_function, false);
        if (!add_context_edge(callee_it->second, std::move(callee_stack),
                              /*conservative_sgpr_entry=*/true)) {
          report_.supported = false;
          set_call_context_limit_error();
          return;
        }
      }
    }

    std::vector<std::vector<size_t>> cfg_predecessors(analysis_blocks.size());
    for (size_t from = 0; from < cfg_successors.size(); ++from) {
      for (size_t to : cfg_successors[from]) {
        cfg_predecessors[to].push_back(from);
      }
    }
    std::vector<uint8_t> is_root_node(analysis_blocks.size());
    for (size_t root : root_nodes) {
      // Full-section expansion starts at every block. Only infer entries
      // from predecessors when no explicit entry offsets were supplied.
      is_root_node[root] = !entry_offsets.empty() || cfg_predecessors[root].empty();
    }
    const auto reverse_postorder = cfg_reverse_postorder(cfg_successors, is_root_node);

    // Dynamic allocation may release even the lowest VGPR block. Without a
    // closed entry graph and a fixed allocation, a returning VMEM can use effective EXEC=0.
    source_allocation_may_change_ =
        amdgpu::supports_expert_scheduling(arch) && wavefront_size == 32 &&
        (missing_successor || std::ranges::any_of(analysis_blocks, [](const BasicBlock *block) {
           return std::ranges::any_of(block->instructions(), [](const Instruction &inst) {
             return inst.mnemonic() == "s_alloc_vgpr";
           });
         }));
    check_aperture_guards_ &= !missing_successor;
    rdna1_saved_exec_enabled_ =
        arch == rocjitsu::IsaFamily::Rdna1 && wavefront_size == 32 && !missing_successor;
    // A mode switch on any reachable path can remove the arbiter stall while
    // a preceding WMMA is outstanding. Do not infer completion from younger
    // core VALUs for any WMMA in such a kernel.
    wmma_arb_stall_may_be_disabled_ =
        std::ranges::any_of(analysis_blocks, [arch](const BasicBlock *block) {
          return std::ranges::any_of(block->instructions(), [arch](const Instruction &inst) {
            return wmma_arb_stall_disable_write(inst, arch);
          });
        });

    // On a guarded edge the instruction itself tests EXEC. No scalar register
    // or pending operand can substitute for that test at a CFG merge.
    const bool track_saved_exec =
        amdgpu::supports_expert_scheduling(arch) || rdna1_saved_exec_enabled_;
    const bool track_trans_exec =
        arch == rocjitsu::IsaFamily::Rdna3 && wavefront_size == 32 && !vskip_may_enable;
    const auto exec_edge_nonzero = [&](size_t predecessor, uint64_t dest) {
      return exec_branch_nonzero(*analysis_blocks[predecessor], dest);
    };
    std::vector<bool> guarded_entry_nonzero(analysis_blocks.size());
    if ((track_saved_exec || track_trans_exec) && !missing_successor) {
      for (size_t i = 0; i < analysis_blocks.size(); ++i) {
        if (is_root_node[i]) {
          continue;
        }
        const auto dest = analysis_blocks[i]->start_offset();
        const auto &preds = cfg_predecessors[i];
        guarded_entry_nonzero[i] = !preds.empty() && std::ranges::all_of(preds, [&](size_t pred) {
          return exec_edge_nonzero(pred, dest) == true;
        });
      }
    }
    if (current_kernel_ && track_gpr_index_ && !missing_successor && !vskip_may_enable &&
        !source_allocation_may_change_) {
      index_limits_ = indexed_move_bounds(analysis_blocks, cfg_successors, root_nodes, arch);
    }
    std::vector<PendingState> in(analysis_blocks.size());
    std::vector<PendingState> out(analysis_blocks.size());
    std::vector<uint8_t> out_initialized(analysis_blocks.size());
    std::unordered_map<uint64_t, const Instruction *> instruction_by_offset;
    track_sgpr_offsets_ = track_gpr_index_;
    for (const auto &block : blocks) {
      for (const Instruction &inst : block->instructions()) {
        instruction_by_offset.emplace(inst.src_loc(), &inst);
        track_sgpr_offsets_ |= is_tensor_lds_store(inst) || relative_wait_operand(inst, arch) ||
                               inst.mnemonic().starts_with("s_movrel") ||
                               inst.mnemonic().starts_with("v_movrel") ||
                               inst.mnemonic().starts_with("v_swaprel");
      }
    }

    // Reverse postorder visits acyclic blocks after all their predecessors.
    // Requeue only successors whose inputs may have changed through a loop.
    std::deque<size_t> dataflow_worklist(reverse_postorder.begin(), reverse_postorder.end());
    std::vector<uint8_t> queued(analysis_blocks.size(), 1);
    size_t retained_event_bytes = 0;
    size_t node_visits = 0;
    size_t last_changed_node = 0;
    std::string last_changed_components;
    auto differing_components = [](const PendingState &lhs, const PendingState &rhs) {
      std::string result;
      auto append = [&](std::string_view component) {
        if (!result.empty()) {
          result += ',';
        }
        result += component;
      };
      for (size_t counter = 0; counter < kCounterCount; ++counter) {
        if (lhs.pending[counter] != rhs.pending[counter]) {
          append(wait_counter_name(static_cast<WaitCounterKind>(counter)));
        }
        if (lhs.pending_event_ages[counter] != rhs.pending_event_ages[counter]) {
          append("pending-event-kinds");
        }
        if (lhs.pending_smem[counter] != rhs.pending_smem[counter]) {
          append("pending-smem");
        }
        if (lhs.uncertain_order[counter] != rhs.uncertain_order[counter]) {
          append("uncertain-order");
        }
      }
      if (lhs.sgpr_hazards != rhs.sgpr_hazards) {
        append("sgpr-hazards");
      }
      if (lhs.va_vdst_hazards != rhs.va_vdst_hazards) {
        append("va-vdst");
      }
      if (lhs.trans_result_hazards != rhs.trans_result_hazards ||
          lhs.trans_exec_copy != rhs.trans_exec_copy) {
        append("trans-results");
      }
      if (lhs.m0 != rhs.m0 || lhs.sgpr_offsets != rhs.sgpr_offsets) {
        append("scalar-offsets");
      }
      if (lhs.expert_exec_empty != rhs.expert_exec_empty) {
        append("expert-empty-exec");
      }
      if (lhs.expert_valu_may_skip != rhs.expert_valu_may_skip) {
        append("expert-valu-may-skip");
      }
      if (lhs.expert_exec_nonzero != rhs.expert_exec_nonzero ||
          lhs.expert_saved_nonzero_exec != rhs.expert_saved_nonzero_exec ||
          lhs.saved_nonzero_if_exec_empty != rhs.saved_nonzero_if_exec_empty) {
        append("expert-saved-mask");
      }
      if (lhs.exec_empty != rhs.exec_empty) {
        append("exec-empty");
      }
      if (lhs.exec_nonzero != rhs.exec_nonzero) {
        append("exec-nonzero");
      }
      if (lhs.gpr_index != rhs.gpr_index) {
        append("gpr-index");
      }
      if (lhs.vgpr_msb != rhs.vgpr_msb) {
        append("vgpr-msb");
      }
      if (lhs.vgpr_msb_setreg_hazard != rhs.vgpr_msb_setreg_hazard) {
        append("vgpr-msb-setreg-hazard");
      }
      if (lhs.previous_vm_vsrc_zero_wait != rhs.previous_vm_vsrc_zero_wait) {
        append("previous-vm-vsrc-zero-wait");
      }
      if (lhs.async_barrier_post_wait != rhs.async_barrier_post_wait) {
        append("async-barrier-post-wait");
      }
      if (lhs.delay_alu != rhs.delay_alu) {
        append("delay-alu");
      }
      if (lhs.expert_scheduling != rhs.expert_scheduling) {
        append("expert-scheduling");
      }
      return result;
    };
    const size_t max_node_visits = analysis_blocks.size() * 64 + 1024;
    while (!dataflow_worklist.empty() && node_visits++ < max_node_visits) {
      const size_t i = dataflow_worklist.front();
      dataflow_worklist.pop_front();
      queued[i] = 0;

      // Accumulate inputs across visits so pending events and conservative
      // ordering facts cannot disappear as earlier states circulate in a loop.
      // An unvisited input is bottom, not an initialized empty state.
      PendingState merged = merge_predecessors(cfg_predecessors[i], out, out_initialized).value();
      if (is_root_node[i]) {
        // A backedge or compatibility prologue can reach a dispatch entry.
        // Neither can establish a mode or saved mask for a fresh launch.
        PendingState dispatch;
        if (current_kernel_ && (rdna1_saved_exec_enabled_ || flat_issues_both_counters(arch))) {
          dispatch.exec_nonzero = true;
          dispatch.expert_exec_nonzero = track_saved_exec;
        }
        const bool has_initialized_predecessor = std::ranges::any_of(
            cfg_predecessors[i], [&](size_t pred) { return out_initialized[pred] != 0; });
        if (has_initialized_predecessor) {
          merge_into(merged, dispatch);
        } else {
          merged = std::move(dispatch);
        }
      }
      if (out_initialized[i]) {
        merge_into(merged, in[i]);
      }
      if (rdna1_saved_exec_enabled_ && !is_root_node[i]) {
        bool have_predecessor = false;
        std::bitset<amdgpu::kVccSelectorLast + 1> saved_on_edges;
        std::optional<decltype(saved_on_edges)> saved_if_empty;
        for (size_t pred : cfg_predecessors[i]) {
          if (!out_initialized[pred]) {
            continue;
          }
          auto saved = out[pred].expert_saved_nonzero_exec;
          const auto active = exec_edge_nonzero(pred, analysis_blocks[i]->start_offset());
          if (active == false) {
            saved |= out[pred].saved_nonzero_if_exec_empty;
          }
          // Only possibly empty incoming edges constrain the conditional fact.
          if (active != true && !out[pred].expert_exec_nonzero) {
            const auto conditional = saved | out[pred].saved_nonzero_if_exec_empty;
            saved_if_empty = saved_if_empty ? *saved_if_empty & conditional : conditional;
          }
          if (!have_predecessor) {
            saved_on_edges = saved;
            have_predecessor = true;
          } else {
            saved_on_edges &= saved;
          }
        }
        if (have_predecessor) {
          merged.expert_saved_nonzero_exec |= saved_on_edges;
          if (saved_if_empty) {
            // Conditional mask tracking only invalidates ordinary SGPR definitions.
            saved_if_empty->reset(amdgpu::kVccSelectorFirst);
            saved_if_empty->reset(amdgpu::kVccSelectorLast);
            merged.saved_nonzero_if_exec_empty |= *saved_if_empty;
          } else {
            merged.expert_exec_nonzero = true;
            merged.exec_nonzero = true;
            merged.expert_exec_empty = false;
            merged.exec_empty = false;
          }
        }
      }
      if (track_trans_exec && guarded_entry_nonzero[i]) {
        // CMPX can empty EXEC. On a proven nonempty edge, resume counting
        // issued VALUs for live TRANS results unless a delayed scalar write
        // could still change the tested mask.
        const auto ds = counter_index(WaitCounterKind::Ds);
        if (!merged.pending_smem[ds] && merged.pending[ds].empty()) {
          for (auto &[key, hazard] : merged.trans_result_hazards) {
            hazard.implies_active_exec = true;
          }
        }
      }
      if (track_saved_exec && guarded_entry_nonzero[i]) {
        merged.expert_exec_nonzero = true;
        if (rdna1_saved_exec_enabled_) {
          merged.exec_nonzero = true;
        }
        merged.expert_exec_empty = false;
        merged.expert_valu_may_skip = false;
        merged.exec_empty = false;
      }
      if (conservative_sgpr_entries[i] != 0) {
        // Linked code objects do not retain whether LLVM's boundary-cull
        // option was enabled. Model its default disabled behavior: every
        // tracked pair and VCC can be live across an externally visible
        // function boundary or a call whose target cannot be recovered.
        merged.sgpr_hazards.tracked_pairs.set();
        merged.sgpr_hazards.tracked_vcc = true;
      }
      if (const auto &continuation = std::get<2>(analysis_node_keys[i])) {
        const auto [return_sreg, source_call_offset] = *continuation;
        const auto source = instruction_by_offset.find(source_call_offset);
        const SgprHazardProducer producer{
            .section_name = section_name,
            .section_offset = source_call_offset,
            .file_offset = file_offset_base + source_call_offset,
            .instruction = source == instruction_by_offset.end() ? std::string{}
                                                                 : source->second->disassemble(),
        };
        set_sgpr_hazard(merged.sgpr_hazards, RegisterRef{RegClass::SGPR, return_sreg, 1},
                        /*is_valu=*/false, producer);
        if (return_sreg < 127) {
          set_sgpr_hazard(merged.sgpr_hazards,
                          RegisterRef{RegClass::SGPR, static_cast<uint16_t>(return_sreg + 1), 1},
                          /*is_valu=*/false, producer);
        }
      }
      PendingState next_out = analyze_block(*analysis_blocks[i], merged, section_name,
                                            file_offset_base, arch, false, i);
      const bool input_changed = !(merged == in[i]);
      const bool output_changed = out_initialized[i] == 0 || !(next_out == out[i]);
      if (!input_changed && !output_changed) {
        continue;
      }

      last_changed_node = i;
      last_changed_components.clear();
      if (input_changed) {
        last_changed_components = "in:" + differing_components(merged, in[i]);
      }
      if (output_changed) {
        if (!last_changed_components.empty()) {
          last_changed_components += ';';
        }
        last_changed_components += "out:" + differing_components(next_out, out[i]);
      }
      retained_event_bytes -= cfg_event_bytes(in[i]) + cfg_event_bytes(out[i]);
      retained_event_bytes += cfg_event_bytes(merged) + cfg_event_bytes(next_out);
      if (retained_event_bytes > options_.max_cfg_event_bytes) {
        report_.complete = false;
        std::ostringstream message;
        message << "waitcheck CFG pending-event storage exceeded " << options_.max_cfg_event_bytes
                << " bytes at " << section_name << "+0x" << std::hex
                << analysis_blocks[i]->start_offset();
        report_.analysis_error = message.str();
        return;
      }
      in[i] = std::move(merged);
      out[i] = std::move(next_out);
      out_initialized[i] = 1;

      if (output_changed) {
        for (size_t successor : cfg_successors[i]) {
          if (queued[successor] != 0) {
            continue;
          }
          queued[successor] = 1;
          dataflow_worklist.push_back(successor);
        }
      }
    }

    if (!dataflow_worklist.empty()) {
      report_.supported = false;
      std::ostringstream os;
      os << "waitcheck CFG dataflow did not converge at .text+0x" << std::hex
         << analysis_blocks[last_changed_node]->start_offset();
      if (!last_changed_components.empty()) {
        os << " (" << last_changed_components << ')';
      }
      report_.analysis_error = os.str();
      return;
    }

    cfg_has_unknown_successor_ = missing_successor.has_value();
    prepare_cfg_path_filter(analysis_blocks, cfg_predecessors, cfg_successors, is_root_node,
                            reverse_postorder, in, arch, file_offset_base);
    cfg_inputs_ = in;
    cfg_outputs_ = out;
    relative_entry_proven_ = current_kernel_ && !missing_successor;
    for (size_t i = 0; i < analysis_blocks.size(); ++i) {
      current_cfg_view_index_ = i;
      const auto &stack = std::get<1>(analysis_node_keys[i]);
      current_function_entry_.reset();
      current_call_return_sreg_.reset();
      if (!stack.empty()) {
        current_function_entry_ = blocks[std::get<2>(stack.back())]->start_offset();
        current_call_return_sreg_ = std::get<1>(stack.back());
      } else if (non_entry_function && !entry_offsets.empty()) {
        current_function_entry_ = entry_offsets.front();
        current_call_return_sreg_ = 30;
      }
      (void)analyze_block(*analysis_blocks[i], in[i], section_name, file_offset_base, arch, true);
      if (should_stop_after_diagnostic()) {
        break;
      }
    }
    if (!defer_shared_parity_finalization_) {
      finish_shared_parity();
    }
    instruction_diagnostic_keys_.clear();
    shared_diagnostic_keys_.clear();
    cfg_outputs_ = {};
    cfg_inputs_ = {};
    current_cfg_view_index_.reset();
    current_function_entry_.reset();
    current_call_return_sreg_.reset();
    clear_cfg_path_filter();
    if (missing_successor) {
      report_.complete = false;
      std::ostringstream message;
      message << "incomplete control flow in " << section_name << "+0x" << std::hex
              << *missing_successor;
      report_.analysis_error = message.str();
    }
  }

  void set_kernel_context(const WaitcheckKernelInfo *kernel) { current_kernel_ = kernel; }

  void defer_shared_parity_finalization(bool defer) { defer_shared_parity_finalization_ = defer; }

  void finish_shared_parity() {
    // One physical wait protects every path from every dispatch entry. A
    // completed proof in one caller rules out a weaker setting even if
    // another caller reaches the same wait with no dependency.
    for (auto &entry : shared_parity_) {
      auto &result = entry.second;
      const uint32_t emitted_count = std::get<2>(entry.first);
      if (result.too_weak) {
        continue;
      }
      if (result.exact && (emitted_count == 0 || !result.cannot_relax)) {
        ++report_.counter_parity_exact;
        continue;
      }
      if (result.cannot_relax || !result.diagnostic) {
        continue;
      }
      // Another caller can stop at a partial drain before its first
      // dependent instruction. Its surviving requests could tighten the
      // concrete threshold found in this caller.
      if (result.diagnostic->has_required_dependency && result.partial_policy) {
        result.diagnostic = std::move(result.partial_policy);
        result.diagnostic->message += " (strongest required count across partial waits in other "
                                      "callers is unresolved)";
      }
      record_counter_underaccounting(std::move(*result.diagnostic));
    }
    shared_parity_.clear();
  }

private:
  [[nodiscard]] static bool is_counter_token_only(const PendingEvent &event) {
    // Events without a dependency payload exist only to advance the age of
    // older events on the same hardware counter. Once those ages have been
    // advanced, retaining one static PendingEvent per token adds no
    // information and makes large store-heavy CFGs quadratic in memory.
    return event.regs.size() == 0 && !event.special_reg && !event.barrier_id && !event.check_uses &&
           !event.check_defs && !event.check_exec_defs && !event.check_memory_order &&
           !event.check_program_end && !event.check_counter_parity_order;
  }

  [[nodiscard]] static auto find_event(auto &events, const PendingEvent &event) {
    auto position = std::ranges::lower_bound(events, event, event_identity_less);
    if (position != events.end() && same_event_identity(*position, event)) {
      return position;
    }
    return events.end();
  }

  [[nodiscard]] static bool contains_event(const std::vector<PendingEvent> &events,
                                           const PendingEvent &event) {
    return std::ranges::any_of(
        events, [&](const PendingEvent &existing) { return same_event_identity(existing, event); });
  }

  [[nodiscard]] bool should_stop_after_diagnostic() const { return report_.stopped_early; }

  struct KernargRead {
    ByteInterval bytes;
    RegisterRef destination;
  };

  std::optional<KernargRead> kernarg_read(const Instruction &inst, RegisterRef base) const {
    if (!inst.mnemonic().starts_with("s_load_dword") || inst.num_dst_operands() != 1 ||
        inst.num_src_operands() != 3 || inst.src_operand(0)->to_register_ref() != base ||
        !inst.raw_encoding() || inst.size() != sizeof(amdgpu::SmemMachineInst)) {
      return std::nullopt;
    }
    amdgpu::SmemMachineInst smem{};
    std::memcpy(&smem, inst.raw_encoding(), sizeof(smem));
    const auto dst = inst.dst_operand(0)->to_register_ref();
    if (!dst || dst->cls != RegClass::SGPR ||
        dst->index + dst->width > current_kernel_->min_sgprs || !smem.imm || smem.soffset_en ||
        smem.offset >= (1u << 20) || smem.offset % 4) {
      return std::nullopt;
    }
    // A positive CDNA3 SMEM immediate has only 20 bits. The last byte fits in uint32_t.
    return KernargRead{{smem.offset, smem.offset + static_cast<uint32_t>(dst->width) * 4}, *dst};
  }

  bool repeats_kernarg_read(uint64_t producer, const Instruction &consumer) {
    if (report_.arch != rocjitsu::IsaFamily::Cdna3 || !current_kernel_ ||
        !current_kernel_->kernarg_sgpr || !current_kernel_->alias_descriptor_vaddrs.empty() ||
        image_.size() < sizeof(Elf64_Ehdr) || image_[EI_OSABI] != ELFOSABI_AMDGPU_HSA ||
        cfg_has_unknown_successor_ || current_cfg_view_index_ != 0 || cfg_views_.empty()) {
      return false;
    }
    const auto &entry = cfg_views_.front();
    if (!entry.predecessors.empty() || entry.instructions.empty() ||
        entry.block->start_offset() != current_kernel_->entry_offset ||
        path_query_starts_.at(entry.block->start_offset()).contexts != 1) {
      return false;
    }

    const RegisterRef base{RegClass::SGPR, *current_kernel_->kernarg_sgpr, 2};
    const auto later = kernarg_read(consumer, base);
    if (!later) {
      return false;
    }
    // Only prove a straight-line prefix of the ABI entry. Everything past the
    // budget keeps its original overwrite diagnostic.
    constexpr size_t max_preceding_instructions = 32;
    auto prefix = std::span(entry.instructions)
                      .first(std::min(entry.instructions.size(), max_preceding_instructions + 1));
    auto pos = std::ranges::lower_bound(prefix, consumer.src_loc(), {},
                                        &CfgInstructionView::section_offset);
    if (pos == prefix.end() || pos->instruction != &consumer) {
      return false;
    }
    auto prior = std::ranges::lower_bound(prefix.begin(), pos, producer, {},
                                          &CfgInstructionView::section_offset);
    if (prior == pos || prior->section_offset != producer) {
      return false;
    }
    const auto earlier = kernarg_read(*prior->instruction, base);
    if (!earlier || earlier->destination != later->destination ||
        compare_intervals(earlier->bytes, later->bytes) != IntervalRelation::Identical) {
      return false;
    }

    const RegisterRef high{RegClass::SGPR, static_cast<uint16_t>(base.index + 1), 1};
    while (pos != prefix.begin()) {
      --pos;
      const auto &inst = *pos->instruction;
      const auto &defs = path_scalar_defs_.at(&inst);
      if (std::ranges::find(defs, base.index) == defs.end() &&
          std::ranges::find(defs, high.index) == defs.end()) {
        continue;
      }
      // CDNA3 GPUVM uses 48 address bits. Clearing higher bits preserves the address.
      if (inst.mnemonic() == "s_and_b32" && inst.dst_operand(0)->to_register_ref() == high &&
          inst.src_operand(0)->to_register_ref() == high &&
          inst.src_operand(1)->const_value() == 0xffffu) {
        continue;
      }
      return false;
    }

    if (!metadata_sizes_) {
      metadata_sizes_ = metadata_kernarg_sizes(image_);
    }
    uint32_t extent = current_kernel_->kernarg_size;
    const auto metadata = metadata_sizes_->find(current_kernel_->name);
    if (metadata != metadata_sizes_->end()) {
      extent = extent ? std::min(extent, metadata->second) : metadata->second;
    }
    return later->bytes.end <= extent;
  }

  uint32_t minimum_source_vgprs(rocjitsu::IsaFamily arch) const {
    if (source_allocation_may_change_) {
      return 0;
    }
    const auto floor =
        descriptor_vgpr_count_granule_for_wavefront(arch, wavefront_size_).value_or(0);
    if (current_kernel_ && (arch == rocjitsu::IsaFamily::Cdna5 || wavefront_size_ == 64)) {
      return std::max(floor, current_kernel_->min_vgprs);
    }
    return floor;
  }

  // A still-live source proves its original EXEC contained a lane. Record a
  // set of wave32 SGPRs that each retain all those lanes. Explicit writes
  // invalidate the corresponding copy; relative writes and calls invalidate all.
  void transfer_saved_source_mask(const Instruction &inst, bool writes_exec, bool km_pending,
                                  std::span<const uint16_t> defs, bool &active, bool &expanded,
                                  std::bitset<128> &saved) const {
    const auto name = inst.mnemonic();
    const bool indirect = (inst.flags() & (INDIRECT_CALL | INDIRECT_BRANCH)) ||
                          name.starts_with("s_call") || name.starts_with("s_rfe");
    if (indirect || name.starts_with("s_movrel")) {
      saved.reset();
    }
    for (const auto reg : defs) {
      if (reg < saved.size()) {
        saved.reset(reg);
      }
    }
    if (!writes_exec && !indirect) {
      return;
    }
    bool restored = false;
    if (name == "s_and_saveexec_b32" && active && !indirect) {
      const auto dst = inst.dst_operand(0)->to_register_ref();
      if (dst && dst->cls == RegClass::SGPR && dst->width == 1 && dst->index < 128 &&
          dst->index < current_kernel_->min_sgprs && !km_pending &&
          !valu_source_mask_writes_.test(dst->index)) {
        saved.set(dst->index);
      }
    } else if (saved.any() && name == "s_or_b32" &&
               low_selector(inst.dst_operand(0), amdgpu::kExecSelectorFirst)) {
      for (int i = 0; i < inst.num_src_operands(); ++i) {
        const auto ref = inst.src_operand(i)->to_register_ref();
        restored |= ref && ref->cls == RegClass::SGPR && ref->width == 1 &&
                    ref->index < saved.size() && saved.test(ref->index);
      }
    }
    active = restored || (active && preserves_exec_lanes(inst));
    expanded = active;
  }

  void index_repeated_exec_guards() {
    for (size_t guard = 0; guard < cfg_views_.size(); ++guard) {
      const auto &first = cfg_views_[guard];
      if (first.instructions.size() < 2 || first.successors.size() != 2) {
        continue;
      }
      const auto &branch = first.instructions.back();
      const auto &save = *first.instructions[first.instructions.size() - 2].instruction;
      if (branch.instruction->mnemonic() != "s_cbranch_execz" ||
          save.mnemonic() != "s_and_saveexec_b32") {
        continue;
      }
      const auto saved = save.dst_operand(0)->to_register_ref();
      const auto mask = save.src_operand(0)->to_register_ref();
      if (!saved || !mask || saved->cls != RegClass::SGPR || mask->cls != RegClass::SGPR ||
          saved->index == mask->index || !current_kernel_ ||
          std::max(saved->index, mask->index) >= current_kernel_->min_sgprs) {
        continue;
      }
      size_t arm = first.successors[0], merge = first.successors[1];
      const auto next = branch.section_offset + branch.instruction->size();
      if (cfg_views_[arm].block->start_offset() != next) {
        std::swap(arm, merge);
      }
      const auto &body = cfg_views_[arm];
      const auto &join = cfg_views_[merge];
      const auto target = branch.instruction->branch_offset_bytes();
      if (body.is_entry || join.is_entry || !target || *target <= 0 ||
          body.block->start_offset() != next || join.block->start_offset() != next + *target ||
          body.block->end_offset() != next + *target || body.predecessors.size() != 1 ||
          body.predecessors.front() != guard || body.successors.size() != 1 ||
          body.successors.front() != merge || join.predecessors.size() != 2 ||
          join.instructions.size() != 3 ||
          join.instructions.back().instruction->mnemonic() != "s_cbranch_execz") {
        continue;
      }
      const auto &restore = *join.instructions[0].instruction;
      const auto &repeat = *join.instructions[1].instruction;
      if (restore.mnemonic() != "s_or_b32" ||
          !low_selector(restore.dst_operand(0), amdgpu::kExecSelectorFirst) ||
          !low_selector(restore.src_operand(0), amdgpu::kExecSelectorFirst) ||
          restore.src_operand(1)->to_register_ref() != saved ||
          repeat.mnemonic() != "s_and_saveexec_b32" ||
          repeat.dst_operand(0)->to_register_ref() != saved ||
          repeat.src_operand(0)->to_register_ref() != mask) {
        continue;
      }
      const bool clobber = std::ranges::any_of(body.instructions, [&](const auto &view) {
        const auto &inst = *view.instruction;
        const auto &defs = path_scalar_defs_.at(&inst);
        return view.invalidates_exec || inst.is_branch() || inst.flags() & INDIRECT_CALL ||
               inst.mnemonic().starts_with("s_movrel") || inst.mnemonic().starts_with("s_call") ||
               std::ranges::find(defs, saved->index) != defs.end() ||
               std::ranges::find(defs, mask->index) != defs.end();
      });
      if (!clobber) {
        // Both incoming edges carry E & M. The two adjacent instructions compute
        // ((E & M) | E) & M, restoring that exact mask before it is tested again.
        cfg_views_[merge].repeated_exec_filter_arm = arm;
        cfg_has_repeated_exec_filter_ = true;
      }
    }
  }

  [[nodiscard]] bool is_wave64_exec_scc_guard(const CfgInstructionView &ones_view,
                                              const Instruction &mask,
                                              const Instruction &branch) const {
    const Instruction &ones = *ones_view.instruction;
    if (!is_scc_conditional_branch(branch.mnemonic()) || mask.mnemonic() != "s_and_b64" ||
        ones.mnemonic() != "s_mov_b64" || ones_view.scalar_destination_pending ||
        mask.is_vskip_affected() || ones.is_vskip_affected() || branch.is_vskip_affected()) {
      return false;
    }
    const auto allocated_pair = [&](const Operand *op) -> std::optional<RegisterRef> {
      if (!op) {
        return {};
      }
      const auto reg = op->to_register_ref();
      if (reg && reg->cls == RegClass::SGPR && reg->width == 2 && reg->index <= 100 &&
          reg->index % 2 == 0 && reg->index + reg->width <= current_kernel_->min_sgprs) {
        return reg;
      }
      return {};
    };
    const auto all_ones = allocated_pair(ones.dst_operand(0));
    if (!all_ones || !inline_minus_one(ones.src_operand(0)) ||
        !allocated_pair(mask.dst_operand(0))) {
      return false;
    }
    for (unsigned operand = 0; operand < 2; ++operand) {
      if (low_selector(mask.src_operand(operand), amdgpu::kExecSelectorFirst) &&
          allocated_pair(mask.src_operand(1 - operand)) == all_ones) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] static bool inline_minus_one(const Operand *operand) {
    constexpr int kInlineMinusOne = 193;
    return operand && operand->encoding_value() == kInlineMinusOne;
  }

  [[nodiscard]] bool wave64_guard_drains_load(size_t block_index, size_t producer,
                                              rocjitsu::IsaFamily arch) const {
    const auto *block = &cfg_views_[block_index];
    size_t index = producer;
    const auto advance = [&](int32_t displacement = 0) {
      const auto &current = block->instructions[index];
      const uint64_t next = current.section_offset + current.instruction->size() + displacement;
      if (++index == block->instructions.size()) {
        if (block->successors.size() != 1) {
          return false;
        }
        block = &cfg_views_[block->successors.front()];
        index = 0;
      }
      return !block->instructions.empty() && block->instructions[index].section_offset == next;
    };
    if (!advance()) {
      return false;
    }
    const auto &after_load = *block->instructions[index].instruction;
    if (after_load.mnemonic() == "s_branch") {
      const auto target = after_load.branch_offset_bytes();
      if (!target || !advance(*target)) {
        return false;
      }
    }
    // Other predecessors can join between these instructions. The path from
    // this producer still executes the adjacent all-ones write before S_AND.
    const auto &ones = block->instructions[index];
    if (!advance()) {
      return false;
    }
    const auto &mask = *block->instructions[index].instruction;
    if (!advance() || index + 1 != block->instructions.size() || block->successors.size() != 2) {
      return false;
    }
    const auto &branch = *block->instructions[index].instruction;
    if (!is_wave64_exec_scc_guard(ones, mask, branch)) {
      return false;
    }
    const auto end = block->block->end_offset();
    const auto delta = branch.branch_offset_bytes();
    if (!delta || !*delta) {
      return false;
    }
    const auto nonempty_offset = branch.mnemonic() == "s_cbranch_scc0" ? end : end + *delta;
    const auto empty_offset = nonempty_offset == end ? end + *delta : end;
    if (std::ranges::none_of(block->successors, [&](size_t successor) {
          return cfg_views_[successor].block->start_offset() == empty_offset;
        })) {
      return false;
    }
    for (size_t successor : block->successors) {
      const auto &next = cfg_views_[successor];
      if (next.block->start_offset() != nonempty_offset) {
        continue;
      }
      // The guard tests the same EXEC that controlled the load. The empty
      // edge issued no result. The other edge drains before any VGPR access.
      block = &next;
      index = 0;
      bool crossed_prefix_boundary = false;
      while (index < block->instructions.size()) {
        const auto &view = block->instructions[index];
        const auto &inst = *view.instruction;
        if (inst.mnemonic() == "s_waitcnt") {
          const auto fields = explicit_wait_fields(inst, arch).value();
          return fields && (*fields)[counter_index(WaitCounterKind::Load)] == 0;
        }
        if (inst.mnemonic() != "s_mov_b32" || view.invalidates_exec) {
          break;
        }
        const auto dst = inst.dst_operand(0)->to_register_ref();
        if (!dst || dst->cls != RegClass::SGPR || dst->width != 1) {
          break;
        }
        if (index + 1 == block->instructions.size()) {
          // Another edge may target the wait directly and split this prefix.
          if (crossed_prefix_boundary) {
            break;
          }
          crossed_prefix_boundary = true;
        }
        if (!advance()) {
          break;
        }
      }
      return false;
    }
    return false;
  }

  void index_wave64_guarded_loads(rocjitsu::IsaFamily arch) {
    std::unordered_map<uint64_t, bool> drains;
    for (size_t block = 0; block < cfg_views_.size(); ++block) {
      const auto &instructions = cfg_views_[block].instructions;
      for (size_t i = 0; i < instructions.size(); ++i) {
        const auto &view = instructions[i];
        if (view.instruction->mnemonic() != "global_load_dwordx2") {
          continue;
        }
        const auto *issue = view.instruction->amdgpu_memory_issue_info();
        const bool drained =
            issue && issue->exec_masked && wave64_guard_drains_load(block, i, arch);
        auto [entry, inserted] = drains.try_emplace(view.section_offset, drained);
        if (!inserted) {
          entry->second &= drained;
        }
      }
    }
    for (const auto &[offset, drained] : drains) {
      if (drained) {
        wave64_guarded_loads_.insert(offset);
      }
    }
  }

  // A branch or select can use a comparison of a linked address against null.
  // Both halves and the low add's carry must come from this block. Keep the
  // comparison so replay can rule out outstanding writes to the address.
  [[nodiscard]] const Instruction *nonnull_pc_guard(std::span<const CfgInstructionView> prior,
                                                    const Instruction &use,
                                                    uint64_t text_offset) const {
    if (prior.size() < 4) {
      return nullptr;
    }
    const auto &cmp = *prior.back().instruction;
    if ((cmp.mnemonic() != "s_cmp_eq_u64" && cmp.mnemonic() != "s_cmp_lg_u64") ||
        cmp.src_operand(1)->const_value() != 0) {
      return nullptr;
    }
    if (use.mnemonic() == "s_cselect_b32") {
      const auto dst = use.dst_operand(0)->to_register_ref();
      if (!dst || dst->cls != RegClass::SGPR || dst->index >= current_kernel_->min_sgprs ||
          cmp.mnemonic() != "s_cmp_eq_u64" || use.src_operand(1)->const_value() != 0) {
        return nullptr;
      }
    }
    const auto pair = cmp.src_operand(0)->to_register_ref();
    if (!pair || pair->cls != RegClass::SGPR || pair->width != 2 || pair->index % 2 ||
        pair->index + 2u > current_kernel_->min_sgprs) {
      return nullptr;
    }
    size_t high = prior.size() - 2;
    if (prior[high].instruction->mnemonic() == "s_mov_b64") {
      const auto moved = prior[high].instruction->dst_operand(0)->to_register_ref();
      if (!moved || moved->cls != RegClass::SGPR || moved->width != 2 || moved->index % 2 ||
          moved == pair || high < 3) {
        return nullptr;
      }
      --high;
    }
    const auto &pc = *prior[high - 2].instruction;
    if (pc.mnemonic() != "s_getpc_b64" || pc.size() != 4 ||
        pc.dst_operand(0)->to_register_ref() != pair) {
      return nullptr;
    }
    uint64_t displacement = 0;
    for (unsigned i = 0; i != 2; ++i) {
      const auto &add = *prior[high - 1 + i].instruction;
      const RegisterRef half{RegClass::SGPR, static_cast<uint16_t>(pair->index + i), 1};
      if (add.mnemonic() != (i ? "s_addc_u32" : "s_add_u32") ||
          add.dst_operand(0)->to_register_ref() != half ||
          add.src_operand(0)->to_register_ref() != half) {
        return nullptr;
      }
      const auto value = add.src_operand(1)->const_value();
      if (!value) {
        return nullptr;
      }
      displacement |= (*value & UINT32_MAX) << (i * 32);
    }
    return nonnull_linked_address(image_, text_offset, prior[high - 1].section_offset,
                                  std::bit_cast<int64_t>(displacement))
               ? &cmp
               : nullptr;
  }

  void prepare_cfg_path_filter(const std::vector<BasicBlock *> &blocks,
                               const std::vector<std::vector<size_t>> &predecessors,
                               const std::vector<std::vector<size_t>> &successors,
                               std::span<const uint8_t> is_entry,
                               std::span<const size_t> reverse_postorder,
                               std::span<const PendingState> inputs, rocjitsu::IsaFamily arch,
                               uint64_t text_offset) {
    cfg_views_.clear();
    feasible_path_cache_.clear();
    copy_lane_cache_.clear();
    flat_pending_cache_.clear();
    path_scalar_defs_.clear();
    nonnull_pc_guards_.clear();
    path_predicates_.clear();
    masked_predicates_.clear();
    repeated_masked_predicate_.reset();
    indexed_masked_predicates_ = false;
    indexed_loop_parity_ = false;
    loop_parity_.reset();
    path_mask_inputs_.clear();
    rdna1_scalar_results_.reset();
    if (rdna1_saved_exec_enabled_) {
      rdna1_scalar_results_.emplace();
    }
    cfg_ds_wait_offsets_.clear();
    cfg_has_scratch_zero_exit_ = false;
    path_exec_inputs_.clear();
    exec_masked_results_.clear();
    cfg_has_mask_branches_ = false;
    cfg_has_saved_source_exec_ = false;
    source_save_destinations_.reset();
    valu_source_mask_writes_.reset();
    cfg_has_constant_scc_ = false;
    cfg_has_exec_guards_ = false;
    cfg_has_salu_exec_write_ = false;
    cfg_has_scalar_prefetch_ = false;
    cfg_has_repeated_exec_filter_ = false;
    wave64_guarded_loads_.clear();
    path_query_starts_.clear();
    reverse_reachability_cache_.clear();
    forward_reachability_cache_.clear();
    reachability_cache_bytes_ = 0;
    cfg_component_.clear();
    dominator_preorder_.clear();
    dominator_subtree_end_.clear();

    const bool track_wave32_vcc_lo =
        wavefront_size_ == 32 && amdgpu::supports_expert_scheduling(arch) &&
        std::ranges::any_of(blocks, [](const BasicBlock *block) {
          const auto *terminator = block->terminator();
          return terminator && mask_branch_class(terminator->mnemonic()) == RegClass::VCC;
        });
    const bool gfx11_wave32 =
        current_kernel_ && !cfg_has_unknown_successor_ && track_sgpr_offsets_ &&
        wavefront_size_ == 32 &&
        (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5);
    const bool track_wave64_exec_scc = current_kernel_ && !cfg_has_unknown_successor_ &&
                                       arch == rocjitsu::IsaFamily::Cdna4 && wavefront_size_ == 64;
    bool may_defer_guard_mask_write = false;
    bool has_wave64_ones = false;
    bool may_defer_m0_write = false;
    cfg_views_.reserve(blocks.size());
    for (size_t block_index = 0; block_index < blocks.size(); ++block_index) {
      BasicBlock *block = blocks[block_index];
      CfgBlockView view;
      view.block = block;
      view.is_entry = is_entry[block_index] != 0;
      view.predecessors = predecessors[block_index];
      view.successors = successors[block_index];
      const bool track_banks = arch == rocjitsu::IsaFamily::Cdna5;
      PendingState banks;
      banks.vgpr_msb = inputs[block_index].vgpr_msb;
      banks.vgpr_msb_setreg_hazard = inputs[block_index].vgpr_msb_setreg_hazard;
      const bool track_saved_exec =
          current_kernel_ && wavefront_size_ == 32 && amdgpu::supports_expert_scheduling(arch);
      std::bitset<128> pending_scalar_writes;
      const bool track_pending_scalar = track_saved_exec || track_wave64_exec_scc;
      const auto scalar_counter = track_wave64_exec_scc ? WaitCounterKind::Ds : WaitCounterKind::Km;
      if (track_pending_scalar) {
        for (const auto &event : inputs[block_index].pending[counter_index(scalar_counter)]) {
          if (event.kind == WaitEventKind::Smem || event.kind == WaitEventKind::SqMessage) {
            event.regs.for_each([&](RegisterRef r) {
              if (r.cls == RegClass::SGPR && r.index < pending_scalar_writes.size()) {
                pending_scalar_writes.set(r.index);
              }
            });
          }
        }
      }
      auto vector_skip = inputs[block_index].vector_skip;
      uint64_t section_offset = block->start_offset();
      for (const Instruction &inst : block->instructions()) {
        if (options_.check_counter_parity && track_banks && is_scalar_prefetch(inst.mnemonic())) {
          cfg_has_scalar_prefetch_ = true;
        }
        if (arch == rocjitsu::IsaFamily::Rdna1 && current_kernel_ && !cfg_has_unknown_successor_ &&
            wavefront_size_ == 32 &&
            (inst.mnemonic() == "s_cselect_b32" || is_scc_conditional_branch(inst.mnemonic()))) {
          if (const auto *cmp = nonnull_pc_guard(view.instructions, inst, text_offset)) {
            nonnull_pc_guards_.emplace(&inst, cmp);
          }
        }
        const auto predicate = scalar_scc_predicate(inst, arch);
        const size_t predicate_index =
            predicate ? path_predicates_.size() : std::numeric_limits<size_t>::max();
        if (predicate) {
          path_predicates_.emplace_back(block_index, section_offset, *predicate);
          cfg_has_constant_scc_ |= predicate->kind == SccPredicate::Kind::Constant;
        }
        const InstDefUse du =
            inst_def_use_for_waitcheck(inst, banks.vgpr_msb, arch, wavefront_size_);
        auto [defs, inserted] = path_scalar_defs_.try_emplace(&inst);
        if (inserted) {
          du.defs.for_each([&](RegisterRef ref) {
            if (ref.cls == RegClass::SGPR) {
              defs->second.push_back(ref.index);
            }
          });
        }
        static_assert(kCounterCount <= 64);
        uint64_t issued_counters = 0;
        uint64_t issued_scalar_result_counters = 0;
        uint64_t issued_scc_write_counters = 0;
        bool scalar_result_from_operand = false;
        bool scalar_result_dest_scc = false;
        const auto classified = effective_events(inst, banks.vgpr_msb, arch);
        may_defer_m0_write |= gfx11_wave32 && du.defs.contains({RegClass::M0, 0, 1}) &&
                              std::ranges::any_of(classified, [](const ClassifiedEvent &event) {
                                return is_completion_counter(event.counter) &&
                                       event.registers == TrackedRegisterSource::Defs;
                              });
        bool scalar_destination_pending = false;
        if (track_pending_scalar) {
          const bool save = track_saved_exec && inst.mnemonic() == "s_and_saveexec_b32";
          cfg_has_saved_source_exec_ |= save;
          if (track_saved_exec &&
              (save || (options_.check_counter_parity && inst.mnemonic() == "s_mov_b32"))) {
            const auto dst = inst.dst_operand(0)->to_register_ref();
            if (dst && dst->cls == RegClass::SGPR && dst->index < pending_scalar_writes.size()) {
              scalar_destination_pending = pending_scalar_writes.test(dst->index);
              if (save && !scalar_destination_pending) {
                source_save_destinations_.set(dst->index);
              }
            }
          }
          if (track_wave64_exec_scc && inst.mnemonic() == "s_mov_b64" &&
              inline_minus_one(inst.src_operand(0))) {
            const auto dst = inst.dst_operand(0)->to_register_ref();
            if (dst && dst->cls == RegClass::SGPR && dst->width == 2 && dst->index < 127) {
              has_wave64_ones = true;
              scalar_destination_pending = pending_scalar_writes.test(dst->index) ||
                                           pending_scalar_writes.test(dst->index + 1);
            }
          }
          // A full scalar memory wait drains returning memory and messages.
          // Other waits conservatively retain these destinations within this block.
          if (inst.is_waitcnt()) {
            const auto fields = explicit_wait_fields(inst, arch).value();
            if (fields && (*fields)[counter_index(scalar_counter)] == 0) {
              pending_scalar_writes.reset();
            }
          }
          const bool deferred = std::ranges::any_of(classified, [](const ClassifiedEvent &event) {
            return (event.kind == WaitEventKind::Smem || event.kind == WaitEventKind::SqMessage) &&
                   event.registers == TrackedRegisterSource::Defs;
          });
          may_defer_guard_mask_write |=
              track_wave64_exec_scc && deferred &&
              (du.defs.contains({RegClass::EXEC, 0, 1}) || du.defs.contains({RegClass::SCC, 0, 1}));
          if (deferred || (tracks_gfx12_sgpr_hazards(arch) && (inst.flags() & VALU))) {
            for (const auto reg : defs->second) {
              if (reg < pending_scalar_writes.size()) {
                if (deferred) {
                  pending_scalar_writes.set(reg);
                } else {
                  valu_source_mask_writes_.set(reg);
                }
              }
            }
          }
        }
        for (const auto &event : classified) {
          issued_counters |= uint64_t{1} << counter_index(event.counter);
        }
        if (wavefront_size_ == 32 &&
            (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
            std::ranges::any_of(classified, [](const ClassifiedEvent &event) {
              return (event.counter == WaitCounterKind::Ds ||
                      event.counter == WaitCounterKind::Load) &&
                     event.registers == TrackedRegisterSource::Defs;
            })) {
          const auto *issue = inst.amdgpu_memory_issue_info();
          if (issue && issue->exec_masked) {
            amdgpu::RegisterModifiers mods;
            inst.amdgpu_register_modifiers(mods);
            // Track the physical lanes of each result. GFX11 VALU
            // dependencies can also cover unwritten lanes.
            if (!mods.exec_whole_quads && !mods.exec_all_if_nonzero) {
              exec_masked_results_.insert(section_offset);
            }
          }
        }
        for (const auto &event : classified) {
          if (event.registers == TrackedRegisterSource::Defs &&
              (event.kind == WaitEventKind::Smem || event.kind == WaitEventKind::SqMessage)) {
            issued_scalar_result_counters |= uint64_t{1} << counter_index(event.counter);
            scalar_result_from_operand = true;
          }
          if (event.kind == WaitEventKind::SccWrite &&
              event.special_reg == RegisterRef{RegClass::SCC, 0, 1}) {
            issued_scalar_result_counters |= uint64_t{1} << counter_index(event.counter);
            issued_scc_write_counters |= uint64_t{1} << counter_index(event.counter);
            scalar_result_dest_scc = true;
          }
        }
        std::vector<uint16_t> scalar_result_dest_sgprs;
        bool scalar_result_dest_exec = false, scalar_result_dest_vcc = false,
             scalar_result_dest_unknown = false;
        if (scalar_result_from_operand) {
          const auto *dst = inst.dst_operand(0);
          const auto dest = dst ? dst->to_register_ref() : std::nullopt;
          scalar_result_dest_unknown = !dest;
          const auto mark_destination = [&](RegisterRef ref) {
            if (ref.cls == RegClass::SGPR) {
              for (uint16_t reg = ref.index; reg < ref.index + ref.width; ++reg) {
                scalar_result_dest_sgprs.push_back(reg);
              }
            } else if (ref.cls == RegClass::EXEC) {
              scalar_result_dest_exec = true;
            } else if (ref.cls == RegClass::VCC) {
              scalar_result_dest_vcc = true;
            } else if (ref.cls == RegClass::SCC) {
              scalar_result_dest_scc = true;
            }
          };
          if (dest) {
            mark_destination(*dest);
          }
          du.defs.for_each(mark_destination);
        }
        // A bounded source replay can start with an older scalar load still pending.
        // Collect a superset of possible destinations before trimming any paths.
        if (rdna1_scalar_results_ && issued_scalar_result_counters) {
          if (scalar_result_dest_unknown || scalar_result_dest_exec || scalar_result_dest_vcc ||
              scalar_result_dest_scc || scalar_result_dest_sgprs.empty() ||
              std::ranges::any_of(scalar_result_dest_sgprs,
                                  [](uint16_t reg) { return reg >= amdgpu::kVccSelectorFirst; })) {
            rdna1_scalar_results_.reset();
          } else {
            rdna1_scalar_results_->insert(scalar_result_dest_sgprs.begin(),
                                          scalar_result_dest_sgprs.end());
          }
        }
        uint64_t zero_wait_counters = 0;
        if (inst.is_waitcnt()) {
          if (const auto fields = explicit_wait_fields(inst, arch).value(); fields) {
            for (size_t i = 0; i < kCounterCount; ++i) {
              if ((*fields)[i] == 0) {
                zero_wait_counters |= uint64_t{1} << i;
              }
            }
            if (arch == rocjitsu::IsaFamily::Rdna1 &&
                (*fields)[counter_index(WaitCounterKind::Ds)]) {
              cfg_ds_wait_offsets_.push_back(section_offset);
            }
          }
        }
        const bool invalidates_scc = du.defs.contains({RegClass::SCC, 0, 1}) ||
                                     instruction_defines_special(inst, {RegClass::SCC, 0, 1}) ||
                                     instruction_uses_special(inst, {RegClass::SCC, 0, 1});
        const bool invalidates_exec =
            writes_exec_mask(inst) || du.defs.contains({RegClass::EXEC, 0, 1});
        cfg_has_salu_exec_write_ |= invalidates_exec && inst.mnemonic().starts_with("s_");
        const bool invalidates_vcc = instruction_defines_vcc(inst, du);
        const bool invalidates_vcc_condition =
            invalidates_vcc && (!track_wave32_vcc_lo || !only_defines_vcc_hi(inst, du, arch));
        if (mask_branch_class(inst.mnemonic()) == RegClass::EXEC ||
            ((inst.mnemonic() == "s_mov_b64" || inst.mnemonic() == "s_mov_b32") &&
             low_selector(inst.dst_operand(0), amdgpu::kExecSelectorFirst))) {
          cfg_has_exec_guards_ = true;
        }
        if (mask_branch_class(inst.mnemonic())) {
          cfg_has_mask_branches_ = true;
        }
        if (wavefront_size_ == 32 &&
            (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
            inst.mnemonic() == "s_mov_b32" &&
            low_selector(inst.dst_operand(0), amdgpu::kExecSelectorFirst)) {
          const auto ref = inst.src_operand(0)->to_register_ref();
          if (ref && ref->cls == RegClass::SGPR && ref->width == 1) {
            path_exec_inputs_.insert(ref->index);
          }
        }
        if (wavefront_size_ == 32 && inst.mnemonic() == "s_and_b32" &&
            operand_is_vcc(inst.dst_operand(0)) &&
            (low_selector(inst.src_operand(0), amdgpu::kExecSelectorFirst) ||
             low_selector(inst.src_operand(1), amdgpu::kExecSelectorFirst))) {
          cfg_has_exec_guards_ = true;
          for (int i = 0; i < inst.num_src_operands(); ++i) {
            const auto ref = inst.src_operand(i)->to_register_ref();
            if (ref && ref->cls == RegClass::SGPR && ref->width == 1) {
              path_mask_inputs_.insert(ref->index);
            }
          }
        }
        const auto mode_write = expert_scheduling_mode_write(inst, arch);
        const bool valu_issues_with_empty_exec =
            (issued_counters & (uint64_t{1} << counter_index(WaitCounterKind::VaVdst))) &&
            (invalidates_vcc ||
             expert_valu_issues_without_active_lanes(inst, du.defs, arch, wavefront_size_));
        const bool neutral =
            !invalidates_exec && !invalidates_vcc && defs->second.empty() && !predicate &&
            !inst.is_branch() && !inst.is_waitcnt() && !is_program_end(inst.mnemonic()) &&
            !releases_gfx10_scalar_sources(inst, arch) && !vinterp_wait_exp(inst) &&
            dsdir_wait_vm_vsrc(inst) != 0 && !invalidates_scc && issued_counters == 0;
        const size_t index = view.instructions.size();
        const auto scratch_relative_sgpr =
            gfx11_wave32 && index
                ? resolve_scratch_relative_sgpr(inst, *view.instructions.back().instruction, arch)
                : std::nullopt;
        view.instructions.push_back({section_offset,
                                     &inst,
                                     index + (neutral ? 1 : 0),
                                     predicate_index,
                                     issued_counters,
                                     issued_scalar_result_counters,
                                     issued_scc_write_counters,
                                     zero_wait_counters,
                                     std::move(scalar_result_dest_sgprs),
                                     scalar_result_dest_exec,
                                     scalar_result_dest_vcc,
                                     scalar_result_dest_scc,
                                     scalar_result_dest_unknown,
                                     invalidates_scc,
                                     invalidates_exec,
                                     invalidates_vcc_condition,
                                     banks.vgpr_msb,
                                     false,
                                     vector_skip,
                                     mode_write,
                                     valu_issues_with_empty_exec,
                                     scalar_destination_pending,
                                     scratch_relative_sgpr});
        update_vector_skip(vector_skip, inst, arch);
        if ((inst.flags() & INDIRECT_CALL || inst.mnemonic().starts_with("s_call")) &&
            (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
            wavefront_size_ == 32 && !view.successors.empty()) {
          // Unresolved calls have a continuation edge.
          // A fully traversed callee accounts for its own register writes.
          view.instructions.back().enters_resolved_callee =
              std::ranges::all_of(view.successors, [&](size_t succ) {
                bool enters_callee = false;
                for (const auto &edge : block->call_edges()) {
                  if (edge.continuation == blocks[succ]) {
                    return false;
                  }
                  enters_callee |= edge.callee == blocks[succ];
                }
                return enters_callee;
              });
        }
        if (track_banks) {
          const bool previous_mode_write = std::exchange(banks.vgpr_msb_setreg_hazard, false);
          apply_vgpr_msb_mode(banks, inst, arch, previous_mode_write);
        }
        section_offset += static_cast<uint64_t>(inst.size());
      }
      if (wavefront_size_ == 32 &&
          (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
          view.successors.size() == 2 && !view.instructions.empty()) {
        const CfgInstructionView &last = view.instructions.back();
        const auto &branch = *last.instruction;
        const auto delta = branch.branch_offset_bytes();
        if (mask_branch_class(branch.mnemonic()) == RegClass::EXEC && delta && *delta > 0) {
          const auto next = last.section_offset + static_cast<uint64_t>(branch.size());
          const auto target = next + *delta;
          size_t fallthrough = view.successors[0], join = view.successors[1];
          if (blocks[fallthrough]->start_offset() != next) {
            std::swap(fallthrough, join);
          }
          const BasicBlock &arm = *blocks[fallthrough];
          // Check the actual context edges. The skipped instructions must preserve
          // every path fact, issue age, and lane mask until that same join.
          if (arm.start_offset() == next && arm.end_offset() == target &&
              blocks[join]->start_offset() == target && successors[fallthrough].size() == 1 &&
              successors[fallthrough].front() == join &&
              std::ranges::all_of(arm.instructions(),
                                  [](const Instruction &i) { return i.mnemonic() == "s_nop"; })) {
            view.exec_nop_join = join;
          }
        }
      }
      for (size_t index = view.instructions.size(); index-- > 0;) {
        auto &inst = view.instructions[index];
        if (inst.neutral_run_end == index + 1 && index + 1 < view.instructions.size()) {
          inst.neutral_run_end = view.instructions[index + 1].neutral_run_end;
        }
      }
      // Track scalar inputs to an EXEC-derived SCC only when that SCC guards
      // control flow before another instruction can replace it. Unrelated
      // scalar ANDs are common in large elementwise kernels and would multiply
      // every lane-feasibility search through their constant assignments.
      if (wavefront_size_ == 32) {
        for (size_t index = 0; index < view.instructions.size(); ++index) {
          const Instruction &mask = *view.instructions[index].instruction;
          if (mask.mnemonic() != "s_and_b32") {
            continue;
          }
          const auto *dst_operand = mask.dst_operand(0);
          const auto dst = dst_operand ? dst_operand->to_register_ref() : std::nullopt;
          if (!dst || dst->cls != RegClass::SGPR || dst->width != 1 ||
              (!low_selector(mask.src_operand(0), amdgpu::kExecSelectorFirst) &&
               !low_selector(mask.src_operand(1), amdgpu::kExecSelectorFirst))) {
            continue;
          }
          bool guarded = false;
          for (size_t next = index + 1; next < view.instructions.size() && next <= index + 16;
               ++next) {
            const auto &following = view.instructions[next];
            if (is_scc_conditional_branch(following.instruction->mnemonic())) {
              guarded = true;
              break;
            }
            if (following.invalidates_scc || (following.instruction->flags() & INDIRECT_CALL)) {
              break;
            }
          }
          if (!guarded) {
            continue;
          }
          cfg_has_exec_guards_ = true;
          for (int source = 0; source < mask.num_src_operands(); ++source) {
            const auto ref = mask.src_operand(source)->to_register_ref();
            if (ref && ref->cls == RegClass::SGPR && ref->width == 1) {
              path_mask_inputs_.insert(ref->index);
            }
          }
        }
      }
      if (!cfg_has_scratch_zero_exit_ && wavefront_size_ == 32 &&
          (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
          view.instructions.size() >= 2 &&
          view.instructions.back().instruction->mnemonic() == "s_cbranch_vccz") {
        const auto &mask = *view.instructions[view.instructions.size() - 2].instruction;
        const auto offset = view.instructions.back().instruction->branch_offset_bytes();
        if (offset && mask.mnemonic() == "s_and_b32" &&
            low_selector(mask.dst_operand(0), amdgpu::kVccSelectorFirst)) {
          for (unsigned source = 0; source < 2; ++source) {
            if (!low_selector(mask.src_operand(source), amdgpu::kExecSelectorFirst)) {
              continue;
            }
            const auto input = mask.src_operand(1 - source)->to_register_ref();
            if (!input || input->cls != RegClass::SGPR || input->width != 1) {
              continue;
            }
            const auto exit = static_cast<uint64_t>(block->end_offset() + *offset);
            cfg_has_scratch_zero_exit_ = std::ranges::any_of(view.successors, [&](size_t succ) {
              const auto &target = *blocks[succ];
              const auto first = target.instructions().begin();
              return target.start_offset() == exit && first != target.instructions().end() &&
                     std::next(first) == target.instructions().end() &&
                     is_program_end((*first).mnemonic());
            });
          }
        }
      }
      size_t run_begin = 0;
      for (size_t index = 0; index < view.instructions.size(); ++index) {
        const auto &inst = view.instructions[index];
        uint64_t query_start = inst.section_offset;
        if (inst.neutral_run_end > index) {
          query_start = view.instructions[run_begin].section_offset;
        } else {
          run_begin = index + 1;
        }
        auto [entry, inserted] =
            path_query_starts_.try_emplace(inst.section_offset, PathQueryStart{query_start, 0});
        ++entry->second.contexts;
        // Overlapping blocks or call contexts must agree on the whole run.
        if (entry->second.offset != query_start) {
          entry->second.offset = inst.section_offset;
        }
      }
      cfg_views_.push_back(std::move(view));
    }
    std::ranges::sort(cfg_ds_wait_offsets_);
    cfg_ds_wait_offsets_.erase(
        std::unique(cfg_ds_wait_offsets_.begin(), cfg_ds_wait_offsets_.end()),
        cfg_ds_wait_offsets_.end());

    // A deferred write to M0 may complete between the literal and the
    // relative move. Keep the general transfer in that case.
    cfg_can_resolve_scratch_relative_ = gfx11_wave32 && !may_defer_m0_write;
    if (has_wave64_ones && !may_defer_guard_mask_write) {
      index_wave64_guarded_loads(arch);
    }

    if (amdgpu::supports_expert_scheduling(arch) && wavefront_size_ == 32 &&
        !cfg_has_unknown_successor_) {
      index_repeated_exec_guards();
    }

    // A pending event whose block dominates the current wait is structurally
    // guaranteed to have a path to that wait. Cache a compact dominator tree
    // so the path-sensitive scalar-predicate search remains reserved for
    // branch-correlated events. Large generated kernels otherwise repeat the
    // same whole-CFG predicate scan for thousands of ordinary wait fields.
    const size_t node_count = cfg_views_.size();
    const size_t virtual_root = node_count;
    // A predecessor closes a loop exactly when both ends of its edge
    // belong to one strongly connected component. The dataflow DFS
    // already produced the order needed for Kosaraju's reverse traversal.
    cfg_component_.assign(node_count, node_count);
    for (size_t root : reverse_postorder) {
      if (cfg_component_[root] != node_count) {
        continue;
      }
      std::vector<size_t> stack{root};
      cfg_component_[root] = root;
      while (!stack.empty()) {
        const size_t block = stack.back();
        stack.pop_back();
        for (size_t pred : cfg_views_[block].predecessors) {
          if (cfg_component_[pred] == node_count) {
            cfg_component_[pred] = root;
            stack.push_back(pred);
          }
        }
      }
    }
    std::vector<size_t> rpo_index(node_count + 1); // The virtual root has index zero.
    for (size_t index = 0; index < reverse_postorder.size(); ++index) {
      rpo_index[reverse_postorder[index]] = index + 1;
    }
    std::vector<size_t> immediate_dominator(node_count + 1, node_count + 1);
    immediate_dominator[virtual_root] = virtual_root;
    auto intersect = [&](size_t lhs, size_t rhs) {
      while (lhs != rhs) {
        while (rpo_index[lhs] > rpo_index[rhs]) {
          lhs = immediate_dominator[lhs];
        }
        while (rpo_index[rhs] > rpo_index[lhs]) {
          rhs = immediate_dominator[rhs];
        }
      }
      return lhs;
    };
    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t node : reverse_postorder) {
        size_t new_dominator = node_count + 1;
        auto merge_predecessor = [&](size_t predecessor) {
          if (immediate_dominator[predecessor] == node_count + 1) {
            return;
          }
          new_dominator =
              new_dominator == node_count + 1 ? predecessor : intersect(new_dominator, predecessor);
        };
        if (is_entry[node]) {
          merge_predecessor(virtual_root);
        }
        for (size_t predecessor : cfg_views_[node].predecessors) {
          merge_predecessor(predecessor);
        }
        if (new_dominator != node_count + 1 && immediate_dominator[node] != new_dominator) {
          immediate_dominator[node] = new_dominator;
          changed = true;
        }
      }
    }

    std::vector<std::vector<size_t>> dominator_children(node_count + 1);
    for (size_t node = 0; node < node_count; ++node) {
      const size_t parent = immediate_dominator[node];
      if (parent <= node_count) {
        dominator_children[parent].push_back(node);
      }
    }
    dominator_preorder_.resize(node_count);
    dominator_subtree_end_.resize(node_count);
    size_t next_preorder = 0;
    std::vector<std::tuple<size_t, size_t, bool>> stack{{virtual_root, 0, false}};
    while (!stack.empty()) {
      auto &[node, child_index, entered] = stack.back();
      if (!entered) {
        entered = true;
        if (node != virtual_root) {
          dominator_preorder_[node] = next_preorder++;
        }
      }
      if (child_index < dominator_children[node].size()) {
        stack.emplace_back(dominator_children[node][child_index++], 0, false);
        continue;
      }
      if (node != virtual_root) {
        dominator_subtree_end_[node] = next_preorder;
      }
      stack.pop_back();
    }
  }

  void clear_cfg_path_filter() {
    cfg_has_repeated_exec_filter_ = false;
    cfg_views_.clear();
    feasible_path_cache_.clear();
    copy_lane_cache_.clear();
    flat_pending_cache_.clear();
    path_scalar_defs_.clear();
    nonnull_pc_guards_.clear();
    path_predicates_.clear();
    masked_predicates_.clear();
    repeated_masked_predicate_.reset();
    indexed_masked_predicates_ = false;
    indexed_loop_parity_ = false;
    loop_parity_.reset();
    path_query_starts_.clear();
    reverse_reachability_cache_.clear();
    forward_reachability_cache_.clear();
    reachability_cache_bytes_ = 0;
    cfg_component_.clear();
    dominator_preorder_.clear();
    dominator_subtree_end_.clear();
  }

  [[nodiscard]] bool cfg_block_dominates(size_t dominator, size_t node) const {
    if (dominator >= dominator_preorder_.size() || node >= dominator_preorder_.size()) {
      return false;
    }
    return dominator_preorder_[dominator] <= dominator_preorder_[node] &&
           dominator_preorder_[node] < dominator_subtree_end_[dominator];
  }

  void record_diagnostic(WaitcheckDiagnostic diag) {
    if (should_stop_after_diagnostic()) {
      return;
    }
    // Within one entry and wave mode, section offsets identify the decoded
    // instructions. Only consumers with multiple CFG contexts can be visited
    // again after their current instruction has finished.
    const auto location = path_query_starts_.find(diag.section_offset);
    const bool shared = location != path_query_starts_.end() && location->second.contexts > 1;
    auto &keys = shared ? shared_diagnostic_keys_ : instruction_diagnostic_keys_;
    if (!shared && !keys.empty() && std::get<0>(*keys.begin()) != diag.section_offset) {
      keys.clear();
    }
    const auto key =
        std::make_tuple(diag.section_offset, diag.producer_section_offset, diag.required_count,
                        diag.reg.index, diag.reg.width, diag.reg.cls, diag.counter, diag.access,
                        !diag.producer_instruction.empty());
    if (!keys.insert(key).second) {
      return;
    }

    ++report_.diagnostics_observed;
    if (options_.stop_after_first_diagnostic) {
      report_.stopped_early = true;
      report_.diagnostics_truncated = true;
    }
    if (report_.diagnostics.size() < options_.max_diagnostics) {
      if (current_kernel_) {
        diag.has_kernel = true;
        diag.kernel_name = current_kernel_->name;
        diag.kernel_entry_offset = current_kernel_->entry_offset;
      }
      report_.diagnostics.push_back(std::move(diag));
    } else {
      report_.diagnostics_truncated = true;
      return;
    }
  }

  using ResolvedCfgWait = std::pair<size_t, const Instruction *>;

  [[nodiscard]] std::optional<WaitFields> cfg_explicit_wait_fields(size_t block_index,
                                                                   const Instruction &inst,
                                                                   rocjitsu::IsaFamily arch) const {
    if (auto it = relative_cfg_waits_.find({block_index, &inst}); it != relative_cfg_waits_.end()) {
      return it->second;
    }
    return explicit_wait_fields(inst, arch).value();
  }

  [[nodiscard]] std::optional<uint32_t> cfg_counter_wait(size_t block_index,
                                                         const Instruction &inst,
                                                         WaitCounterKind counter,
                                                         rocjitsu::IsaFamily arch) const {
    const size_t index = counter_index(counter);
    if (counter == WaitCounterKind::VmVsrc && releases_gfx10_scalar_sources(inst, arch)) {
      return 0;
    }
    if (const auto fields = cfg_explicit_wait_fields(block_index, inst, arch);
        fields && (*fields)[index]) {
      return (*fields)[index];
    }
    if (const auto fields = embedded_wait_fields(inst, arch).value(); fields && (*fields)[index]) {
      return (*fields)[index];
    }
    return std::nullopt;
  }

  static void apply_counter_parity_wait(PendingState &state, WaitCounterKind counter,
                                        uint32_t count, rocjitsu::IsaFamily arch) {
    switch (counter) {
    case WaitCounterKind::Load:
    case WaitCounterKind::Store:
    case WaitCounterKind::Ds:
    case WaitCounterKind::Sample:
    case WaitCounterKind::Bvh:
    case WaitCounterKind::Async:
      (void)apply_memory_wait(state, counter, count, arch);
      break;
    case WaitCounterKind::Km:
      (void)apply_kmcnt_wait(state, count, arch);
      break;
    case WaitCounterKind::X:
      apply_xcnt_wait(state, count);
      break;
    case WaitCounterKind::Exp:
    case WaitCounterKind::Tensor:
    case WaitCounterKind::VmVsrc:
    case WaitCounterKind::VaVdst:
      (void)apply_counter_wait(state, counter, count, arch);
      break;
    case WaitCounterKind::Depctr:
    case WaitCounterKind::Count:
      break;
    }
  }

  // Preserve encoded joint waits when comparing a field against its omission.
  // Replaying the individual counters loses FLAT completion and its X prefix.
  static void apply_joint_parity_waits(PendingState &state, const PendingWaitGroup &group,
                                       WaitCounterKind audited, bool include_audited,
                                       rocjitsu::IsaFamily arch) {
    for (auto fields : group.joint_flat_waits) {
      if (!include_audited) {
        fields[counter_index(audited)].reset();
      }
      (void)apply_wait_fields(state, fields, arch);
    }
  }

  static bool is_vm_vsrc_primary_counter(WaitCounterKind counter) {
    return counter == WaitCounterKind::Load || counter == WaitCounterKind::Store ||
           counter == WaitCounterKind::Ds || counter == WaitCounterKind::Sample ||
           counter == WaitCounterKind::Bvh;
  }

  static void record_vm_vsrc_parity_companions(PendingWaitGroup &group, const WaitFields &fields,
                                               rocjitsu::IsaFamily arch) {
    if (!amdgpu::supports_expert_scheduling(arch) ||
        group.state_before.pending[counter_index(WaitCounterKind::VmVsrc)].empty()) {
      return;
    }
    WaitFields primary{};
    for (size_t i = 0; i < fields.size(); ++i) {
      if (is_vm_vsrc_primary_counter(static_cast<WaitCounterKind>(i))) {
        primary[i] = fields[i];
      }
    }
    if (std::ranges::any_of(primary, [](auto count) { return count.has_value(); })) {
      group.vm_vsrc_companions.push_back(primary);
    }
  }

  [[nodiscard]] static bool has_counter_parity_candidate(const PendingState &state,
                                                         WaitCounterKind counter) {
    if (counter == WaitCounterKind::VaVdst) {
      return !state.pending[counter_index(counter)].empty() ||
             !state.va_vdst_hazards.hazards.empty();
    }
    if (counter == WaitCounterKind::Depctr || counter == WaitCounterKind::Count) {
      return false;
    }
    if (!state.pending[counter_index(counter)].empty()) {
      return true;
    }

    // Split memory-counter waits may also retire an older VM_VSRC event, and
    // LOADCNT/KMCNT may imply an X_CNT wait. A future dependency can justify
    // the current wait only when one of those events already existed before
    // the wait. Events issued after it cannot retroactively make it useful.
    switch (counter) {
    case WaitCounterKind::Load:
    case WaitCounterKind::Store:
    case WaitCounterKind::Ds:
    case WaitCounterKind::Sample:
    case WaitCounterKind::Bvh:
      return !state.pending[counter_index(WaitCounterKind::VmVsrc)].empty() ||
             !state.pending[counter_index(WaitCounterKind::X)].empty();
    case WaitCounterKind::Km:
    case WaitCounterKind::Async:
      return !state.pending[counter_index(WaitCounterKind::X)].empty();
    case WaitCounterKind::Exp:
    case WaitCounterKind::X:
    case WaitCounterKind::Tensor:
    case WaitCounterKind::VmVsrc:
    case WaitCounterKind::VaVdst:
    case WaitCounterKind::Depctr:
    case WaitCounterKind::Count:
      return false;
    }
    return false;
  }

  [[nodiscard]] static bool counter_may_retire_event(WaitCounterKind emitted_counter,
                                                     const PendingEvent &event) {
    if (event.counter == emitted_counter) {
      return true;
    }
    if (event.counter == WaitCounterKind::VmVsrc) {
      return emitted_counter == WaitCounterKind::Load ||
             emitted_counter == WaitCounterKind::Store || emitted_counter == WaitCounterKind::Ds ||
             emitted_counter == WaitCounterKind::Sample || emitted_counter == WaitCounterKind::Bvh;
    }
    return event.counter == WaitCounterKind::X &&
           (emitted_counter == WaitCounterKind::Load || emitted_counter == WaitCounterKind::Store ||
            emitted_counter == WaitCounterKind::Ds || emitted_counter == WaitCounterKind::Sample ||
            emitted_counter == WaitCounterKind::Bvh || emitted_counter == WaitCounterKind::Km ||
            emitted_counter == WaitCounterKind::Async);
  }

  [[nodiscard]] static std::optional<uint32_t>
  implied_counter_requirement(const PendingState &state, const PendingEvent &event,
                              WaitCounterKind emitted_counter, rocjitsu::IsaFamily arch) {
    const auto no_wait = counter_no_wait_value(arch, emitted_counter).value();
    if (!no_wait || event.counter == emitted_counter ||
        !counter_may_retire_event(emitted_counter, event)) {
      return std::nullopt;
    }

    auto is_sufficient = [&](uint32_t count) {
      PendingState after = state;
      apply_counter_parity_wait(after, emitted_counter, count, arch);
      const auto &pending = after.pending[counter_index(event.counter)];
      return !std::ranges::any_of(pending, [&](const PendingEvent &candidate) {
        return same_event_identity(candidate, event);
      });
    };
    if (!is_sufficient(0)) {
      return std::nullopt;
    }

    // Sufficiency is monotonic: a lower counter is always at least as strong.
    // Find the weakest sufficient value without copying a potentially large
    // pending state once for every representable counter value.
    uint32_t lower = 0;
    uint32_t upper = *no_wait;
    while (lower + 1 < upper) {
      const uint32_t middle = lower + (upper - lower) / 2;
      if (is_sufficient(middle)) {
        lower = middle;
      } else {
        upper = middle;
      }
    }
    return lower;
  }

  void record_counter_underaccounting(WaitcheckCounterUnderaccountingDiagnostic diag) {
    if (current_kernel_ && !diag.has_kernel) {
      diag.has_kernel = true;
      diag.kernel_name = current_kernel_->name;
      diag.kernel_entry_offset = current_kernel_->entry_offset;
    }
    const auto key =
        std::make_tuple(diag.kernel_name, diag.counter, diag.wait_section_offset,
                        diag.consumer_section_offset, diag.producer_section_offset,
                        diag.emitted_count, diag.required_count, diag.has_required_dependency);
    if (!counter_underaccounting_keys_.insert(key).second) {
      return;
    }

    ++report_.counter_underaccounting_observed;
    if (!diag.has_required_dependency) {
      ++report_.counter_unmodeled_wait_observed;
    }
    if (report_.counter_underaccounting_diagnostics.size() <
        options_.max_counter_parity_diagnostics) {
      report_.counter_underaccounting_diagnostics.push_back(std::move(diag));
    } else {
      report_.counter_parity_diagnostics_truncated = true;
    }
  }

  static unsigned gfx12_memory_scope(const Instruction &instruction) {
    // VGLOBAL and VFLAT encode SCOPE in the same position on RDNA4 and CDNA5.
    const auto opcode = instruction.mnemonic();
    if ((!opcode.starts_with("global_") && !opcode.starts_with("flat_")) ||
        !instruction.raw_encoding() || instruction.size() != sizeof(cdna5::VglobalMachineInst)) {
      return 0;
    }
    cdna5::VglobalMachineInst encoding{};
    std::memcpy(&encoding, instruction.raw_encoding(), sizeof(encoding));
    return encoding.scope;
  }

  bool gfx12_cache_wait_matches(const PendingWaitGroup &group, const Instruction &consumer,
                                WaitCounterKind counter, rocjitsu::IsaFamily arch) const {
    const bool cdna5 = arch == rocjitsu::IsaFamily::Cdna5;
    if ((!cdna5 && arch != rocjitsu::IsaFamily::Rdna4) ||
        (counter != WaitCounterKind::Load && counter != WaitCounterKind::Store) ||
        !consumer.parent()) {
      return false;
    }
    const auto idx = counter_index(counter);
    const auto &ages = group.state_before.pending_event_ages[idx].values;
    const bool pending_wb = counter == WaitCounterKind::Store &&
                            ages[static_cast<size_t>(WaitEventKind::GlobalWb)] == 0;
    if ((!cdna5 && !pending_wb) ||
        std::ranges::all_of(ages, [](uint8_t age) { return age == kNoPendingEventAge; })) {
      return false;
    }

    // Cache scope and the affected operation both matter. The compact queue
    // state alone cannot distinguish a scratch store from a global store,
    // or a returning atomic from an ordinary read on LOADCNT.
    const auto &instructions = consumer.parent()->instructions();
    auto it = decltype(instructions.begin())(&consumer);
    const auto end = instructions.end();
    auto transparent = [](const Instruction &inst) {
      if (!(inst.flags() & (VALU | SALU)) ||
          (inst.flags() &
           (MEMORY_OP | MEMORY_WAIT_PRODUCER | EMBEDDED_MEMORY_WAIT | BARRIER | BRANCH |
            COND_BRANCH | INDIRECT_CALL | INDIRECT_BRANCH | PROGRAM_TERMINATOR | WAITCNT))) {
        return false;
      }
      const auto op = inst.mnemonic();
      return !op.starts_with("s_setreg") && !op.starts_with("s_sendmsg") &&
             !op.starts_with("s_trap") && !op.starts_with("s_wait");
    };

    unsigned steps = 0;
    for (; it != end && steps < 32; ++it, ++steps) {
      if ((*it).flags() & WAITCNT) {
        const auto fields = explicit_wait_fields(*it, arch).value();
        if (fields && !(*fields)[idx]) {
          continue; // An independent wait cannot retire this cache operation.
        }
      }
      if (!transparent(*it)) {
        break;
      }
    }
    if (it == end) {
      return false;
    }
    const auto next = (*it).mnemonic();
    const bool writeback = cdna5 && next == "global_wb" && gfx12_memory_scope(*it) >= 2;
    const bool follow_load =
        cdna5 && counter == WaitCounterKind::Load &&
        (next.starts_with("global_load_") || next.starts_with("buffer_load_") ||
         next.starts_with("tbuffer_load_"));
    // Release sequences wait for GLOBAL_WB's acknowledgment before a store,
    // atomic or acquire invalidate at the same scope. GFX120x needs writeback
    // only at system scope. GFX125x also uses it at device scope.
    const unsigned scope = pending_wb ? gfx12_memory_scope(*it) : 0;
    const bool wb_ack = scope >= (cdna5 ? 2u : 3u) &&
                        (next == "global_inv" || next.starts_with("global_store_") ||
                         next.starts_with("global_atomic_") || next.starts_with("flat_store_") ||
                         next.starts_with("flat_atomic_"));
    if (!writeback && !follow_load && !wb_ack) {
      return false;
    }

    // Work backwards within this basic block, across scalar/vector arithmetic
    // and the wait group itself. A prior wait on this field, branch, or memory
    // operation for which we have no ordering proof ends the search.
    it = decltype(instructions.begin())(&consumer);
    for (unsigned step = 0; step < 64 && it != instructions.begin(); ++step) {
      const Instruction &previous = *--it;
      if (previous.src_loc() >= group.section_offset) {
        // An embedded wait can share the consumer, but memory between a wait
        // group and its first consumer is never part of that wait group.
        if (!(previous.flags() & WAITCNT)) {
          return false;
        }
        continue;
      }
      if (transparent(previous)) {
        continue;
      }
      if (previous.flags() & WAITCNT) {
        const auto fields = explicit_wait_fields(previous, arch).value();
        if (!fields || (*fields)[idx]) {
          return false;
        }
        continue;
      }
      const auto op = previous.mnemonic();
      if (wb_ack) {
        return op == "global_wb" && gfx12_memory_scope(previous) == scope;
      }
      if (follow_load) {
        return op == "global_inv" && gfx12_memory_scope(previous) >= 2;
      }
      if (!(op.starts_with("global_") || op.starts_with("buffer_") || op.starts_with("tbuffer_"))) {
        return false;
      }
      if (!is_vmem_store(op) && !is_vmem_atomic(op)) {
        return false;
      }
      // Global reads never dirty L2. Only writes and read-modify-writes
      // have data that a release writeback needs to publish.
      const auto events = effective_events(previous, {.known = false}, arch);
      return std::ranges::any_of(
          events, [counter](const ClassifiedEvent &event) { return event.counter == counter; });
    }
    return false;
  }

  bool legacy_buffer_wbl2_wait_matches(const PendingWaitGroup &group, WaitCounterKind counter,
                                       rocjitsu::IsaFamily arch) {
    if ((arch != rocjitsu::IsaFamily::Cdna2 && arch != rocjitsu::IsaFamily::Cdna3 &&
         arch != rocjitsu::IsaFamily::Cdna4) ||
        counter != WaitCounterKind::Load) {
      return false;
    }
    // BUFFER_WBL2 raises legacy VM_CNT and its ACK must complete before a
    // release can proceed. A register dependency on an older load may need
    // only vmcnt(1), but cannot justify weakening this vmcnt(0).
    return std::ranges::any_of(group.state_before.pending[counter_index(counter)],
                               [&](const PendingEvent &event) {
                                 return event.kind == WaitEventKind::GlobalWb &&
                                        event.instruction.starts_with("buffer_wbl2") &&
                                        event_can_reach_wait(event, group.section_offset, arch);
                               });
  }

  // LLVM drains a returning atomic or an atomic load before invalidating
  // L1 and then L0 for an agent- or system-scope acquire. Require both
  // invalidations and the directly preceding issue and wait in one block.
  [[nodiscard]] const Instruction *legacy_rdna_acquire_issue(const PendingWaitGroup &group,
                                                             const Instruction &consumer,
                                                             rocjitsu::IsaFamily arch) const {
    if (consumer.mnemonic() != "buffer_gl1_inv" || !consumer.parent() || !current_kernel_ ||
        group.state_before.exec_empty || group.state_before.expert_exec_empty ||
        group.emitted_counts[counter_index(WaitCounterKind::Load)] != 0 ||
        group.section_offset != group.last_wait_section_offset) {
      return nullptr;
    }
    const auto &instructions = consumer.parent()->instructions();
    auto it = decltype(instructions.begin())(&consumer);
    auto next = it;
    if (++next == instructions.end() || (*next).mnemonic() != "buffer_gl0_inv" ||
        it == instructions.begin()) {
      return nullptr;
    }
    const auto &wait = *--it;
    if (wait.mnemonic() != "s_waitcnt" || wait.src_loc() != group.section_offset ||
        it == instructions.begin()) {
      return nullptr;
    }
    const auto &issue = *--it;
    const bool atomic = issue.mnemonic().starts_with("global_atomic_");
    if ((!atomic && !issue.mnemonic().starts_with("global_load_")) || !issue.raw_encoding()) {
      return nullptr;
    }
    // A returning atomic can also have a memory destination.
    bool allocated_result = false;
    for (int i = 0; i < issue.num_dst_operands(); ++i) {
      if (const auto reg = issue.dst_operand(i)->decoded_vgpr()) {
        if (reg->index + reg->width > current_kernel_->min_vgprs) {
          return nullptr;
        }
        allocated_result = true;
      }
    }
    if (!allocated_result) {
      return nullptr;
    }
    // For loads GFX10 bypasses both caches with GLC + DLC. GFX11 uses
    // GLC alone. On atomics GLC requests the result on the load counter.
    if (arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2) {
      rdna1::FlatMachineInst op{};
      if (issue.size() != sizeof(op)) {
        return nullptr;
      }
      std::memcpy(&op, issue.raw_encoding(), sizeof(op));
      return op.glc && (atomic || op.dlc) && !op.lds ? &issue : nullptr;
    }
    if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) {
      rdna3::FlatGlobalMachineInst op{};
      if (issue.size() != sizeof(op)) {
        return nullptr;
      }
      std::memcpy(&op, issue.raw_encoding(), sizeof(op));
      return op.glc ? &issue : nullptr;
    }
    return nullptr;
  }

  static bool is_constant_vgpr_overwrite(const Instruction &inst, RegisterRef reg) {
    if (reg.cls != RegClass::VGPR || inst.mnemonic() != "v_mov_b32_e32") {
      return false;
    }
    const auto *source = inst.src_operand(0);
    return source && source->const_value().has_value();
  }

  bool needs_constant_overwrite_parity_path(const CounterParityRequirement &candidate,
                                            const Instruction &immediate_consumer,
                                            WaitCounterKind counter, uint32_t emitted_count,
                                            rocjitsu::IsaFamily arch) const {
    return candidate.required_count == emitted_count && candidate.event.counter == counter &&
           !candidate.event.present_on_all_paths && candidate.consumer == &immediate_consumer &&
           candidate.access == WaitcheckAccessKind::Def &&
           is_constant_vgpr_overwrite(immediate_consumer, candidate.reg) &&
           access_requires_active_lane(immediate_consumer, candidate.reg) &&
           !guarded_lane_operand(candidate.event, immediate_consumer, candidate.reg,
                                 candidate.access, arch) &&
           !has_guarded_scratch_result(candidate.event);
  }

  void collect_counter_parity_requirements(
      const PendingWaitGroup &group, const Instruction &consumer, const InstDefUse &du,
      uint64_t consumer_section_offset, uint64_t consumer_file_offset, rocjitsu::IsaFamily arch,
      std::array<std::optional<CounterParityRequirement>, kCounterCount> &requirements,
      std::optional<WaitCounterKind> drained = {}, bool forward_search = false,
      CounterParityAlternatives *alternatives = nullptr,
      const GprIndexState &lookahead_index = {}) {
    const PendingState *requirement_state = &group.state_before;
    const auto &gpr_index = forward_search ? lookahead_index : requirement_state->gpr_index;
    auto current_events = effective_events(consumer, requirement_state->vgpr_msb, arch);
    if (!expert_waits_enabled(*requirement_state)) {
      std::erase_if(current_events, [](const ClassifiedEvent &event) {
        return event.requires_expert_scheduling();
      });
    }
    const bool prefetch =
        arch == rocjitsu::IsaFamily::Cdna5 && is_scalar_prefetch(consumer.mnemonic());
    if (prefetch && requirement_state->prefetch_enabled == false) {
      return;
    }
    std::optional<PendingState> xcnt_adjusted_state;
    if (!prefetch && std::ranges::any_of(current_events, [](const ClassifiedEvent &event) {
          return event.counter == WaitCounterKind::X;
        })) {
      xcnt_adjusted_state.emplace(group.state_before);
      apply_implicit_xcnt_ordering(*xcnt_adjusted_state, consumer, du, current_events, arch);
      requirement_state = &*xcnt_adjusted_state;
    }
    std::optional<PendingState> x_without_field;
    if (arch == rocjitsu::IsaFamily::Cdna5 &&
        group.emitted_counts[counter_index(WaitCounterKind::X)] &&
        !requirement_state->pending[counter_index(WaitCounterKind::X)].empty()) {
      for (size_t i = 0; i < group.emitted_counts.size(); ++i) {
        if (i == counter_index(WaitCounterKind::X) || !group.emitted_counts[i]) {
          continue;
        }
        if (!x_without_field) {
          x_without_field = *requirement_state;
          apply_joint_parity_waits(*x_without_field, group, WaitCounterKind::X, false, arch);
        }
        apply_counter_parity_wait(*x_without_field, static_cast<WaitCounterKind>(i),
                                  *group.emitted_counts[i], arch);
      }
    }
    // If the companion waits leave any prefetch translation live, X must
    // still protect it. Keep that encoded X count when deciding whether
    // a companion is independently needed for the other translations.
    const bool prefetch_needs_x =
        prefetch && x_without_field &&
        std::ranges::any_of(x_without_field->pending[counter_index(WaitCounterKind::X)],
                            [&](const PendingEvent &event) {
                              return event_can_reach_wait(event, group.section_offset, arch);
                            });
    auto record_dependency = [&](const PendingEvent &event, RegisterRef reg,
                                 WaitcheckAccessKind access, uint32_t required_count) {
      // A branch, bank update, or other implicit X wait retires replay
      // sources before this instruction observes or changes registers.
      if (drained == event.counter ||
          (event.counter == WaitCounterKind::X && arch == rocjitsu::IsaFamily::Cdna5 &&
           is_xcnt_drain(consumer))) {
        return;
      }
      bool can_improve = CounterParityRequirement::can_improve(
          requirements[counter_index(event.counter)], required_count);
      const auto can_retain_equal = [&](WaitCounterKind counter, uint32_t count) {
        const auto index = counter_index(counter);
        const auto &current = requirements[index];
        return alternatives && counter == event.counter && group.emitted_counts[index] && current &&
               current->required_count == count &&
               needs_constant_overwrite_parity_path(*current, consumer, counter,
                                                    *group.emitted_counts[index], arch);
      };
      can_improve |= can_retain_equal(event.counter, required_count);
      for (size_t counter_idx = 0; !can_improve && counter_idx < group.emitted_counts.size();
           ++counter_idx) {
        if (!group.emitted_counts[counter_idx]) {
          continue;
        }
        const auto emitted_counter = static_cast<WaitCounterKind>(counter_idx);
        const auto &current = requirements[counter_idx];
        can_improve = counter_may_retire_event(emitted_counter, event) &&
                      (!current || current->required_count != 0);
      }
      if (!can_improve) {
        return;
      }
      if (!event_can_reach_wait(event, group.section_offset, arch)) {
        return;
      }
      auto record_requirement = [&](WaitCounterKind counter, uint32_t count) {
        const auto index = counter_index(counter);
        auto &strongest = requirements[index];
        if (!CounterParityRequirement::can_improve(strongest, count) &&
            can_retain_equal(counter, count)) {
          auto &pool = alternatives->values[index];
          if (pool.size() < kMaxParityAlternatives) {
            pool.push_back(CounterParityRequirement{event, reg, access, count, &consumer,
                                                    consumer_section_offset, consumer_file_offset});
          }
          return;
        }
        if (CounterParityRequirement::can_improve(strongest, count)) {
          CounterParityRequirement candidate{
              event, reg, access, count, &consumer, consumer_section_offset, consumer_file_offset};
          if (counter == event.counter) {
            if (counter == WaitCounterKind::VmVsrc && group.vm_vsrc_without_field) {
              const auto &sources = group.vm_vsrc_without_field->pending[counter_index(counter)];
              if (find_event(sources, event) == sources.end()) {
                return;
              }
            }
            const auto witness = cross_lane_parity_witness(group, candidate, arch);
            if (witness == false) {
              return;
            }
            candidate.witness_unknown =
                !witness.has_value() || uncertain_indexed_access(consumer, reg, access, gpr_index);
            if (!refine_guarded_load_count(group, arch, candidate)) {
              return;
            }
          }
          if (CounterParityRequirement::can_improve(strongest, candidate.required_count)) {
            strongest = std::move(candidate);
            if (alternatives) {
              alternatives->values[index].clear();
            }
          }
        }
      };
      const bool translation_order = access == WaitcheckAccessKind::MemoryOrder &&
                                     event.counter == WaitCounterKind::X &&
                                     (prefetch || is_vmem_atomic(consumer.mnemonic()));
      const bool direct =
          event.counter != WaitCounterKind::X || !x_without_field ||
          std::ranges::any_of(
              x_without_field->pending[counter_index(WaitCounterKind::X)],
              [&](const PendingEvent &remaining) { return same_event_identity(remaining, event); });
      if (direct) {
        record_requirement(event.counter, required_count);
      }
      if (translation_order && (prefetch_needs_x || !prefetch) &&
          group.emitted_counts[counter_index(WaitCounterKind::X)].value_or(UINT32_MAX) <=
              required_count) {
        return;
      }

      // A split GFX12 memory-counter wait may also retire the
      // corresponding VM_VSRC or X_CNT event. Attribute that
      // dependency to the emitted field so a compiler using
      // the implied form compares against its effective
      // semantic strength rather than looking redundant.
      for (size_t counter_idx = 0; counter_idx < group.emitted_counts.size(); ++counter_idx) {
        if (!group.emitted_counts[counter_idx]) {
          continue;
        }
        const auto emitted_counter = static_cast<WaitCounterKind>(counter_idx);
        if (const auto implied =
                implied_counter_requirement(*requirement_state, event, emitted_counter, arch)) {
          record_requirement(emitted_counter, *implied);
        }
      }
    };
    if (prefetch && drained != WaitCounterKind::X && !forward_search) {
      for (const auto &event : requirement_state->pending[counter_index(WaitCounterKind::X)]) {
        record_dependency(event, {RegClass::PC, 0, 1}, WaitcheckAccessKind::MemoryOrder,
                          dependency_required_count(*requirement_state, event, arch).value());
      }
    }
    visit_dependencies(*requirement_state, consumer, du, current_events, arch, record_dependency);

    // Later TRANS uses require the staged search, which advances the issue
    // windows and EXEC together. A fixed snapshot is only valid at this use.
    if (!forward_search && group.emitted_counts[counter_index(WaitCounterKind::VaVdst)]) {
      auto &requirement = requirements[counter_index(WaitCounterKind::VaVdst)];
      if (CounterParityRequirement::can_improve(requirement, 0)) {
        if (auto trans =
                trans_result_requirement(*requirement_state, consumer, du, arch,
                                         consumer_section_offset, consumer_file_offset, &group)) {
          requirement = std::move(trans);
        }
      }
    }

    if (expert_waits_enabled(*requirement_state) && dsdir_wait_va_vdst(consumer)) {
      auto &strongest = requirements[counter_index(WaitCounterKind::VaVdst)];
      du.defs.for_each([&](RegisterRef ref) {
        if (ref.cls != RegClass::VGPR || ref.index >= REGISTER_SET_MAX_VGPRS) {
          return;
        }
        const auto [hazard, required_count] =
            requirement_state->va_vdst_hazards.requirement(ref.index);
        if (!hazard || (strongest && strongest->required_count <= required_count)) {
          return;
        }

        PendingEvent producer;
        producer.counter = WaitCounterKind::VaVdst;
        producer.section_name = hazard->producer.section_name;
        producer.section_offset = hazard->producer.section_offset;
        producer.file_offset = hazard->producer.file_offset;
        producer.instruction = hazard->producer.instruction;
        strongest =
            CounterParityRequirement{std::move(producer), ref,       WaitcheckAccessKind::Def,
                                     required_count,      &consumer, consumer_section_offset,
                                     consumer_file_offset};
      });
    }

    if (amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
        consumer.mnemonic() == "s_barrier") {
      // LLVM synchronization lowering may attach a local-memory ordering
      // requirement to a barrier even when the final instruction has no
      // explicit register operands. Attribute a legacy LGKM drain to the
      // strongest outstanding LGKM event instead of losing that final-ISA
      // intent as an unmodeled wait.
      auto &strongest = requirements[counter_index(WaitCounterKind::Ds)];
      for (const PendingEvent &event :
           requirement_state->pending[counter_index(WaitCounterKind::Ds)]) {
        if (!event_can_reach_wait(event, group.section_offset, arch)) {
          continue;
        }
        const uint32_t required_count =
            dependency_required_count(*requirement_state, event, arch).value();
        if (!strongest || required_count < strongest->required_count) {
          strongest = CounterParityRequirement{event,
                                               RegisterRef{RegClass::PC, 0, 1},
                                               WaitcheckAccessKind::MemoryOrder,
                                               required_count,
                                               &consumer,
                                               consumer_section_offset,
                                               consumer_file_offset};
        }
      }
    }

    if (!amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
        starts_with(consumer.mnemonic(), "s_barrier_signal")) {
      // Split barriers do not encode an implicit DS drain. LLVM-produced
      // synchronization sequences therefore place s_wait_dscnt 0 before the
      // signal when LDS operations are outstanding. Attribute that field to
      // the barrier's memory-order requirement; otherwise forward lookahead
      // can incorrectly attach the deliberately strong wait to a register
      // dependency after the matching barrier wait.
      auto &strongest = requirements[counter_index(WaitCounterKind::Ds)];
      for (const PendingEvent &event :
           requirement_state->pending[counter_index(WaitCounterKind::Ds)]) {
        if (!event_can_reach_wait(event, group.section_offset, arch)) {
          continue;
        }
        strongest = CounterParityRequirement{event,
                                             RegisterRef{RegClass::PC, 0, 1},
                                             WaitcheckAccessKind::MemoryOrder,
                                             0,
                                             &consumer,
                                             consumer_section_offset,
                                             consumer_file_offset};
        break;
      }
    }

    const auto *legacy_issue = legacy_rdna_acquire_issue(group, consumer, arch);
    if (legacy_issue || (!amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
                         consumer.mnemonic() == "global_inv")) {
      // GLOBAL_INV can order several address spaces. In the legacy sequence
      // only the VM zero for the adjacent global result has a known purpose.
      constexpr std::array fence_counters{WaitCounterKind::Load, WaitCounterKind::Store,
                                          WaitCounterKind::Ds, WaitCounterKind::Sample,
                                          WaitCounterKind::Bvh};
      for (WaitCounterKind counter : fence_counters) {
        const size_t counter_idx = counter_index(counter);
        if (!group.emitted_counts[counter_idx] ||
            (legacy_issue && counter != WaitCounterKind::Load)) {
          continue;
        }
        auto &strongest = requirements[counter_idx];
        for (const PendingEvent &event : requirement_state->pending[counter_idx]) {
          if ((legacy_issue && (event.section_offset != legacy_issue->src_loc() ||
                                event.kind != WaitEventKind::VmemNoSamplerLoad)) ||
              !event_can_reach_wait(event, group.section_offset, arch)) {
            continue;
          }
          strongest = CounterParityRequirement{event,
                                               RegisterRef{RegClass::PC, 0, 1},
                                               WaitcheckAccessKind::MemoryOrder,
                                               0,
                                               &consumer,
                                               consumer_section_offset,
                                               consumer_file_offset};
          break;
        }
      }
    }

    if (consumer.mnemonic() == "s_barrier" || starts_with(consumer.mnemonic(), "ds_")) {
      for (size_t counter_idx = 0; counter_idx < requirement_state->pending.size(); ++counter_idx) {
        auto &strongest = requirements[counter_idx];
        for (const PendingEvent &event : requirement_state->pending[counter_idx]) {
          if (!event.check_counter_parity_order ||
              !event_can_reach_wait(event, group.section_offset, arch)) {
            continue;
          }
          const uint32_t required_count =
              dependency_required_count(*requirement_state, event, arch).value();
          if (!strongest || required_count < strongest->required_count) {
            strongest = CounterParityRequirement{event,
                                                 RegisterRef{RegClass::PC, 0, 1},
                                                 WaitcheckAccessKind::MemoryOrder,
                                                 required_count,
                                                 &consumer,
                                                 consumer_section_offset,
                                                 consumer_file_offset};
          }
        }
      }
    }
  }

  [[nodiscard]] std::optional<CounterParityRequirement> find_forward_counter_parity_requirement(
      const PendingWaitGroup &group, const Instruction &first_consumer,
      uint64_t first_consumer_section_offset, WaitCounterKind counter, uint32_t emitted_count,
      rocjitsu::IsaFamily arch, bool function_boundary, bool &complete, bool &reached_partial_wait,
      bool &reached_expert_completion) {
    if (!current_cfg_view_index_ || *current_cfg_view_index_ >= cfg_views_.size()) {
      return std::nullopt;
    }

    const CfgBlockView &start_block = cfg_views_[*current_cfg_view_index_];
    const auto start_it = std::ranges::find_if(start_block.instructions, [&](const auto &view) {
      return view.instruction == &first_consumer &&
             view.section_offset == first_consumer_section_offset;
    });
    if (start_it == start_block.instructions.end()) {
      return std::nullopt;
    }

    RegisterSet possible_uses;
    RegisterSet possible_defs;
    bool may_define_exec = false;
    bool may_use_special = false;
    bool may_define_special = false;
    bool may_require_memory_order = false;
    bool may_require_program_end = false;
    bool may_require_counter_order = false;
    for (const auto &events : group.state_before.pending) {
      for (const PendingEvent &event : events) {
        if (!counter_may_retire_event(counter, event)) {
          continue;
        }
        if (event.check_uses) {
          possible_uses |= event.regs;
        }
        if (event.check_defs) {
          possible_defs |= event.regs;
        }
        may_define_exec |= event.check_exec_defs;
        may_use_special |= event.check_uses && event.special_reg.has_value();
        may_define_special |= event.check_defs && event.special_reg.has_value();
        may_require_memory_order |= event.check_memory_order;
        may_require_program_end |= event.check_program_end;
        may_require_counter_order |= event.check_counter_parity_order;
      }
    }

    const bool may_track_xcnt =
        arch == rocjitsu::IsaFamily::Cdna5 &&
        !group.state_before.pending[counter_index(WaitCounterKind::X)].empty();
    const bool may_retire_source = counter == WaitCounterKind::VmVsrc &&
                                   amdgpu::supports_expert_scheduling(arch) &&
                                   expert_waits_enabled(group.state_before);
    const bool track_rdna1_source =
        arch == rocjitsu::IsaFamily::Rdna1 && is_vm_vsrc_primary_counter(counter) &&
        !group.state_before.pending[counter_index(WaitCounterKind::VmVsrc)].empty();
    using Position = std::tuple<size_t, size_t, std::optional<WaitCounterKind>>;
    // At ABI boundaries spend the short search budget on both sides of a
    // branch before a long path can hide a dependency in a nearby caller.
    const size_t max_lookahead_positions =
        function_boundary ? kBoundaryLookaheadLimit : kParityLookaheadLimit;
    std::deque<Position> worklist{{
        *current_cfg_view_index_,
        static_cast<size_t>(std::distance(start_block.instructions.begin(), start_it)),
        std::nullopt,
    }};
    std::set<Position> visited;
    std::set<std::tuple<const Instruction *, std::optional<WaitCounterKind>, bool, uint8_t>>
        dependencies_checked;
    std::optional<CounterParityRequirement> strongest;
    while (!worklist.empty() && visited.size() < max_lookahead_positions) {
      auto [block_index, instruction_index, drained] =
          function_boundary ? worklist.front() : worklist.back();
      if (function_boundary) {
        worklist.pop_front();
      } else {
        worklist.pop_back();
      }
      if (!visited.insert({block_index, instruction_index, drained}).second) {
        continue;
      }

      const CfgBlockView &block = cfg_views_[block_index];
      if (instruction_index >= block.instructions.size()) {
        for (size_t successor : block.successors) {
          worklist.emplace_back(successor, 0, drained);
        }
        continue;
      }

      const CfgInstructionView &view = block.instructions[instruction_index];
      const Instruction &instruction = *view.instruction;
      if (instruction.is_vskip_affected() && view.vector_skip != false) {
        if (!view.vector_skip.has_value()) {
          complete = false;
          return std::nullopt;
        }
        worklist.emplace_back(block_index, instruction_index + 1, drained);
        continue;
      }
      // The explicit wait separates the first looked-ahead bank change from
      // MODE writes. Any later adjacent MODE write itself already drains X.
      if (may_track_xcnt && is_xcnt_drain(instruction)) {
        drained = WaitCounterKind::X;
      }
      // On RDNA1 a primary wait can also cover VM_VSRC. Once a later
      // instruction drains those sources independently, keep looking for
      // primary results without attributing subsequent scalar writes to them.
      if (track_rdna1_source && !drained &&
          cfg_counter_wait(block_index, instruction, WaitCounterKind::VmVsrc, arch) == 0) {
        drained = WaitCounterKind::VmVsrc;
      }
      if (counter == drained) {
        continue;
      }
      const auto wait_count = cfg_counter_wait(block_index, instruction, counter, arch);
      if (wait_count) {
        reached_partial_wait |= *wait_count != 0;
        if (!relative_wait_operand(instruction, arch)) {
          continue;
        }
      }
      if (!reached_expert_completion) {
        if (may_retire_source && instruction.is_waitcnt()) {
          if (const auto fields = cfg_explicit_wait_fields(block_index, instruction, arch)) {
            for (size_t i = 0; i < fields->size(); ++i) {
              reached_expert_completion |=
                  (*fields)[i] && is_vm_vsrc_primary_counter(static_cast<WaitCounterKind>(i));
            }
          }
        }
      }

      // A physical VGPR operand uses the bank selected at this instruction. A
      // helper reached through two calls can have different incoming banks.
      const auto index = indexed_cfg_.find({block_index, &instruction});
      const bool indexed_alias =
          legacy_sgpr_aliases_ && instruction.mnemonic().starts_with("s_movrel");
      if (indexed_alias || index != indexed_cfg_.end() ||
          dependencies_checked
              .emplace(&instruction, drained, view.vgpr_msb.known, view.vgpr_msb.mode)
              .second) {
        // The offset can differ between caller contexts, even with the same
        // VGPR banks. Avoid attributing a wait to the opposite scalar word.
        const auto offset = indexed_alias ? relative_cfg_m0_.find({block_index, &instruction})
                                          : relative_cfg_m0_.end();
        const auto selected_index = index == indexed_cfg_.end() ? GprIndexState{} : index->second;
        const InstDefUse du = inst_def_use_for_waitcheck(
            instruction, view.vgpr_msb, arch, wavefront_size_,
            offset == relative_cfg_m0_.end() ? ScalarOffsetValues{} : offset->second,
            selected_index);
        const auto may_depend_on_mask = [&](RegClass cls) {
          return (possible_uses.contains({cls, 0, 1}) &&
                  mask_access_halves(cls, instruction, du, WaitcheckAccessKind::Use, arch,
                                     wavefront_size_)) ||
                 (possible_defs.contains({cls, 0, 1}) &&
                  mask_access_halves(cls, instruction, du, WaitcheckAccessKind::Def, arch,
                                     wavefront_size_));
        };
        const bool may_depend_on_register =
            possible_uses.intersects(du.uses) || possible_defs.intersects(du.defs) ||
            may_depend_on_mask(RegClass::VCC) || may_depend_on_mask(RegClass::EXEC);
        const bool may_depend_on_special =
            (may_use_special &&
             instruction_uses_special(instruction, RegisterRef{RegClass::SCC, 0, 1})) ||
            (may_define_special &&
             instruction_defines_special(instruction, RegisterRef{RegClass::SCC, 0, 1}));
        const bool may_depend_on_exec = may_define_exec && writes_exec_mask(instruction);
        const bool is_barrier = instruction.mnemonic() == "s_barrier";
        const bool is_ds = starts_with(instruction.mnemonic(), "ds_");
        const bool may_depend_on_order =
            may_require_memory_order ||
            (may_require_program_end && is_program_end(instruction.mnemonic())) ||
            (may_require_counter_order && (is_barrier || is_ds)) ||
            (counter == WaitCounterKind::Ds &&
             instruction.mnemonic().starts_with("s_barrier_signal")) ||
            (may_track_xcnt && counter == WaitCounterKind::X &&
             (is_scalar_prefetch(instruction.mnemonic()) ||
              is_vmem_atomic(instruction.mnemonic()))) ||
            instruction.mnemonic() == "global_inv" ||
            (amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
             counter == WaitCounterKind::Ds && is_barrier) ||
            (counter == WaitCounterKind::VaVdst && dsdir_wait_va_vdst(instruction));
        if (may_depend_on_register || may_depend_on_special || may_depend_on_exec ||
            may_depend_on_order) {
          std::array<std::optional<CounterParityRequirement>, kCounterCount> requirements;
          collect_counter_parity_requirements(
              group, instruction, du, view.section_offset,
              group.file_offset - group.section_offset + view.section_offset, arch, requirements,
              drained, /*forward_search=*/true, nullptr, selected_index);
          if (const auto &requirement = requirements[counter_index(counter)]) {
            if (CounterParityRequirement::can_improve(strongest, requirement->required_count)) {
              strongest = requirement;
            }
            // Counter-parity auditing is intentionally one-sided. As soon as
            // one guarded dependency requires a value no weaker than the
            // emitted field, this wait cannot be an N > M under-accounting
            // candidate. Avoid scanning the rest of a large CFG solely to
            // discover an even stronger ordinary-hazard requirement.
            if (!strongest->witness_unknown && strongest->required_count <= emitted_count) {
              return strongest;
            }
          }
        }
      }
      if (wait_count || is_program_end(instruction.mnemonic())) {
        continue;
      }
      worklist.emplace_back(block_index, instruction_index + 1, drained);
    }
    if (!worklist.empty()) {
      complete = false;
    }
    return strongest;
  }

  [[nodiscard]] bool explicit_va_vdst_zero(size_t block, const Instruction &inst,
                                           rocjitsu::IsaFamily arch) const {
    const auto fields = cfg_explicit_wait_fields(block, inst, arch);
    return fields && (*fields)[counter_index(WaitCounterKind::VaVdst)] == 0u;
  }

  [[nodiscard]] bool tracks_partial_forwarding(rocjitsu::IsaFamily arch) const {
    return wavefront_size_ == 64 &&
           (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5);
  }

  static constexpr uint8_t kMaxPartialForwardingWriterAge = 7;

  // An RDNA3 wave64 can partially forward two VGPR operands across a scalar
  // EXEC write. Walk backwards on individual CFG paths: combining register
  // writers or EXEC from different predecessors would produce a false hazard.
  [[nodiscard]] std::optional<CounterParityRequirement>
  partial_forwarding_requirement(const Instruction &consumer, uint64_t section_offset,
                                 uint64_t file_offset, const std::string &section_name,
                                 rocjitsu::IsaFamily arch, size_t consumer_block,
                                 const PendingWaitGroup *wait = nullptr) {
    if (!tracks_partial_forwarding(arch) || !cfg_has_salu_exec_write_ || !is_vector_alu(consumer)) {
      return std::nullopt;
    }
    struct Source {
      RegisterRef reg;
      uint8_t bytes;
      bool operator==(const Source &) const = default;
    };
    std::vector<Source> sources;
    for (int i = 0; i < consumer.num_src_operands(); ++i) {
      const auto *op = consumer.src_operand(i);
      const auto reg = op ? op->to_register_ref() : std::nullopt;
      if (!reg || reg->cls != RegClass::VGPR || !consumer.tracks_explicit_source(i)) {
        continue;
      }
      const Source source{*reg, amdgpu::valu_operand_bytes(consumer, *op, i)};
      if (std::ranges::find(sources, source) == sources.end()) {
        sources.push_back(source);
      }
    }
    if (sources.size() < 2) {
      return std::nullopt;
    }

    const auto &block = cfg_views_[consumer_block];
    const auto pos = std::ranges::lower_bound(block.instructions, section_offset, {},
                                              &CfgInstructionView::section_offset);
    if (pos == block.instructions.end() || pos->instruction != &consumer) {
      return std::nullopt;
    }
    // At most eight preceding VALUs can participate. For each source keep its
    // most recent overlapping VALU writer. LLVM's window is <=4 VALUs after
    // the younger writer and <=2 *between* the two writers.
    constexpr uint8_t unseen = 0xff;
    struct History {
      uint8_t age = 0;
      uint8_t exec = unseen;
      std::vector<uint8_t> writers;
      bool crossed_wait = false;
      auto operator<=>(const History &) const = default;
    };
    struct Cursor {
      size_t block;
      size_t end;
      History history;
    };
    std::vector<Cursor> work{{consumer_block,
                              size_t(pos - block.instructions.begin()),
                              {0, unseen, std::vector<uint8_t>(sources.size(), unseen), false}}};
    std::set<std::pair<size_t, History>> at_entry;
    while (!work.empty()) {
      auto [block_index, end, history] = std::move(work.back());
      work.pop_back();
      const auto &view = cfg_views_[block_index];
      bool expired = false;
      while (end && !expired) {
        const auto &entry = view.instructions[--end];
        const Instruction &inst = *entry.instruction;
        if (wait && block_index == wait->cfg_block &&
            entry.section_offset == wait->section_offset) {
          history.crossed_wait = true;
        }
        if (is_va_vdst_expiring_instruction(inst.mnemonic())) {
          expired = true;
          break;
        }
        if (((inst.is_waitcnt() && explicit_va_vdst_zero(block_index, inst, arch)) ||
             dsdir_wait_va_vdst(inst) == 0u) &&
            !(wait && block_index == wait->cfg_block &&
              entry.section_offset >= wait->section_offset &&
              entry.section_offset <= wait->last_wait_section_offset)) {
          expired = true;
          break;
        }
        if (!is_vector_alu(inst)) {
          if (history.exec == unseen && inst.mnemonic().starts_with("s_") &&
              entry.invalidates_exec &&
              std::ranges::any_of(history.writers, [=](uint8_t a) { return a != unseen; })) {
            history.exec = history.age;
          }
          continue;
        }
        const auto du = inst_def_use_for_waitcheck(inst, entry.vgpr_msb, arch, wavefront_size_);
        for (size_t i = 0; i < sources.size(); ++i) {
          if (history.writers[i] != unseen || !du.defs.intersects(sources[i].reg) ||
              (sources[i].bytes != 0xf &&
               !(trans_operand_bytes(inst, sources[i].reg, false, entry.vgpr_msb, arch) &
                 sources[i].bytes))) {
            continue;
          }
          history.writers[i] = history.age;
          if (history.exec == unseen || (wait && !history.crossed_wait)) {
            continue;
          }
          const auto post = std::ranges::min(history.writers);
          if (post >= history.exec || post > 4 || history.age - post > 3) {
            continue;
          }
          PendingEvent producer;
          producer.counter = WaitCounterKind::VaVdst;
          producer.section_name = section_name;
          producer.section_offset = entry.section_offset;
          producer.file_offset = file_offset - section_offset + entry.section_offset;
          producer.instruction = inst.disassemble();
          return CounterParityRequirement{
              std::move(producer), sources[i].reg, WaitcheckAccessKind::Use, 0, &consumer,
              section_offset,      file_offset};
        }
        expired = ++history.age > kMaxPartialForwardingWriterAge ||
                  (history.age > 4 &&
                   std::ranges::all_of(history.writers, [=](uint8_t a) { return a == unseen; }));
      }
      if (end || expired || !at_entry.emplace(block_index, history).second) {
        continue;
      }
      for (size_t pred : view.predecessors) {
        work.push_back({pred, cfg_views_[pred].instructions.size(), history});
      }
    }
    return std::nullopt;
  }

  // A wait can guard any consumer reachable while its oldest possible writer
  // is still in the eight-VALU window. Reconstruct each candidate on one path
  // through this exact wait, so a producer on another arm cannot justify it.
  std::optional<CounterParityRequirement>
  find_partial_forwarding_after_wait(const PendingWaitGroup &group,
                                     const Instruction &first_consumer, rocjitsu::IsaFamily arch) {
    if (!current_cfg_view_index_ || !cfg_has_salu_exec_write_) {
      return std::nullopt;
    }
    const auto &start = cfg_views_[*current_cfg_view_index_].instructions;
    const auto it = std::ranges::find(start, &first_consumer, &CfgInstructionView::instruction);
    if (it == start.end()) {
      return std::nullopt;
    }
    struct Cursor {
      size_t block;
      size_t index;
      unsigned age;
    };
    std::vector<Cursor> work{{*current_cfg_view_index_, size_t(it - start.begin()), 0}};
    std::map<size_t, unsigned> visited;
    while (!work.empty()) {
      auto [block, index, age] = work.back();
      work.pop_back();
      if (index == 0) {
        const auto [pos, inserted] = visited.try_emplace(block, age);
        if (!inserted && pos->second <= age) {
          continue;
        }
        pos->second = age;
      }
      const auto &view = cfg_views_[block];
      for (; index < view.instructions.size(); ++index) {
        const auto &entry = view.instructions[index];
        const auto &inst = *entry.instruction;
        if (is_va_vdst_expiring_instruction(inst.mnemonic()) ||
            (inst.is_waitcnt() && explicit_va_vdst_zero(block, inst, arch)) ||
            dsdir_wait_va_vdst(inst) == 0u) {
          break;
        }
        if (is_vector_alu(inst)) {
          const auto file_offset = group.file_offset - group.section_offset + entry.section_offset;
          if (auto hazard =
                  partial_forwarding_requirement(inst, entry.section_offset, file_offset,
                                                 group.section_name, arch, block, &group)) {
            return hazard;
          }
          if (++age > kMaxPartialForwardingWriterAge) {
            break;
          }
        }
      }
      if (index == view.instructions.size()) {
        for (size_t successor : view.successors) {
          work.push_back({successor, 0, age});
        }
      }
    }
    return std::nullopt;
  }

  using DependencyObserver =
      std::function<void(const PendingEvent &, RegisterRef, WaitcheckAccessKind, uint32_t)>;

  enum class SourceUseComparison { Preserved, AddedUse, Incomplete };

  // Keeping an older VM source kind live can prevent a later partial VM_VSRC
  // wait from retiring even sources issued after this field. Check the proposed
  // thresholds through their common suffix, holding the other fields fixed.
  SourceUseComparison compare_vm_vsrc_uses(const PendingWaitGroup &group,
                                           const Instruction &consumer, uint64_t consumer_offset,
                                           WaitCounterKind field, uint32_t reference_count,
                                           uint32_t candidate_count, rocjitsu::IsaFamily arch) {
    constexpr auto source = WaitCounterKind::VmVsrc;
    const auto source_idx = counter_index(source);
    if (group.state_before.pending[source_idx].empty() &&
        std::ranges::all_of(group.state_before.pending_event_ages[source_idx].values,
                            [](uint8_t age) { return age == kNoPendingEventAge; })) {
      return SourceUseComparison::Preserved;
    }
    PendingState reference = group.state_before;
    PendingState candidate = reference;
    auto fields = group.emitted_counts;
    fields[counter_index(field)] = reference_count;
    (void)apply_wait_fields(reference, fields, arch);
    fields[counter_index(field)] = candidate_count;
    (void)apply_wait_fields(candidate, fields, arch);
    const bool loses_explicit_drain =
        field == source && reference_count == 0 && candidate_count != 0;
    if (reference == candidate) {
      return SourceUseComparison::Preserved;
    }

    auto block_index = current_cfg_view_index_;
    const CfgBlockView *block = block_index ? &cfg_views_[*block_index] : nullptr;
    // The ordinary checker merges all incoming source kinds before applying
    // a partial VM_VSRC wait. Both trials need the unaffected arms of a join.
    // A backedge can depend on the edited field and needs a new fixed point.
    const auto enter_block = [&](size_t from, size_t to) {
      if (group.cfg_block == to) {
        return false;
      }
      for (size_t pred : cfg_views_[to].predecessors) {
        if (pred == from) {
          continue;
        }
        if (cfg_component_[pred] == cfg_component_[to]) {
          return false;
        }
        merge_into(reference, cfg_outputs_[pred]);
        merge_into(candidate, cfg_outputs_[pred]);
      }
      block = &cfg_views_[to];
      block_index = to;
      return true;
    };
    size_t pos = consumer_offset / sizeof(uint32_t);
    if (block) {
      if (cfg_has_unknown_successor_) {
        return SourceUseComparison::Incomplete;
      }
      if (group.cfg_block && group.cfg_block != current_cfg_view_index_ &&
          !enter_block(*group.cfg_block, *current_cfg_view_index_)) {
        return SourceUseComparison::Incomplete;
      }
      auto start =
          std::ranges::find(block->instructions, &consumer, &CfgInstructionView::instruction);
      if (start == block->instructions.end() || start->section_offset != consumer_offset) {
        return SourceUseComparison::Incomplete;
      }
      pos = static_cast<size_t>(start - block->instructions.begin());
    }
    for (size_t steps = 0; steps < 256; ++steps) {
      uint64_t pc = 0;
      std::unique_ptr<Instruction> decoded;
      const Instruction *inst = nullptr;
      if (block) {
        if (pos == block->instructions.size()) {
          if (block->successors.empty()) {
            return SourceUseComparison::Preserved;
          }
          if (block->successors.size() != 1) {
            return SourceUseComparison::Incomplete;
          }
          if (!enter_block(*block_index, block->successors.front())) {
            return SourceUseComparison::Incomplete;
          }
          pos = 0;
          continue;
        }
        const auto &view = block->instructions[pos++];
        pc = view.section_offset;
        inst = view.instruction;
      } else {
        if (stream_words_.empty()) {
          return SourceUseComparison::Incomplete;
        }
        if (pos >= stream_words_.size()) {
          return SourceUseComparison::Preserved;
        }
        pc = pos * sizeof(uint32_t);
        auto result = decoder_->decode_window(stream_words_.subspan(pos), pc);
        if (result.failed() || !(decoded = std::move(result).value()) || decoded->size() <= 0) {
          return SourceUseComparison::Incomplete;
        }
        inst = decoded.get();
        pos += static_cast<size_t>(decoded->size()) / sizeof(uint32_t);
      }
      // Returning earlier requires equality of all live events and ages,
      // including the counter-only credits used to decide partial retirement.
      if (loses_explicit_drain && pc == consumer_offset &&
          inst->mnemonic() == "ds_atomic_async_barrier_arrive_b64") {
        return SourceUseComparison::AddedUse;
      }
      auto transfer = [&](PendingState &state) {
        using Use = std::tuple<uint64_t, RegClass, uint16_t, uint16_t, WaitcheckAccessKind>;
        std::map<Use, uint32_t> uses;
        const DependencyObserver observe = [&](const PendingEvent &event, RegisterRef reg,
                                               WaitcheckAccessKind access, uint32_t required) {
          if (event.counter == source) {
            const Use use{event.section_offset, reg.cls, reg.index, reg.width, access};
            auto [it, inserted] = uses.try_emplace(use, required);
            if (!inserted) {
              it->second = std::min(it->second, required);
            }
          }
        };
        analyze_instruction(state, *inst, group.section_name, pc,
                            group.file_offset - group.section_offset + pc, arch, false, &observe);
        return uses;
      };
      const auto prior_uses = transfer(reference);
      const auto new_uses = transfer(candidate);
      for (const auto &[use, required] : new_uses) {
        auto prior = prior_uses.find(use);
        if (prior == prior_uses.end() || required < prior->second) {
          return SourceUseComparison::AddedUse;
        }
      }
      if (reference == candidate || is_program_end(inst->mnemonic())) {
        return SourceUseComparison::Preserved;
      }
      if (!block && inst->is_branch()) {
        return SourceUseComparison::Incomplete;
      }
    }
    return SourceUseComparison::Incomplete;
  }

  enum class StagedWait { OmitField, CheckQueueAdmission, ApplyField };

  [[nodiscard]] std::optional<CounterParityRequirement> find_staged_counter_parity_requirement(
      const PendingWaitGroup &group, const Instruction &first_consumer,
      uint64_t first_consumer_section_offset, WaitCounterKind counter, uint32_t emitted_count,
      rocjitsu::IsaFamily arch, size_t step_limit, bool &complete,
      bool *guarded_flat_dependency = nullptr, std::optional<uint32_t> weakened_flat_count = {},
      StagedWait mode = StagedWait::OmitField) {
    const bool actual = mode == StagedWait::ApplyField;
    // Mark later issues from backedges separately from requests that crossed
    // the wait. Their counter credits and all companion facets remain live.
    const std::string issued_after_wait =
        actual ? group.section_name + " (after wait)" : group.section_name;
    const bool staged_vm_vsrc = counter == WaitCounterKind::VmVsrc && group.vm_vsrc_without_field;
    PendingState initial_state = staged_vm_vsrc ? *group.vm_vsrc_without_field : group.state_before;
    if (!staged_vm_vsrc) {
      apply_joint_parity_waits(initial_state, group, counter, actual, arch);
    }
    for (size_t i = 0; i < group.emitted_counts.size(); ++i) {
      const auto companion = static_cast<WaitCounterKind>(i);
      if (companion != counter && group.emitted_counts[i] &&
          !(staged_vm_vsrc && is_vm_vsrc_primary_counter(companion))) {
        apply_counter_parity_wait(initial_state, companion, *group.emitted_counts[i], arch);
      }
    }
    if (actual) {
      WaitFields field{};
      field[counter_index(counter)] = group.emitted_counts[counter_index(counter)];
      (void)apply_wait_fields(initial_state, field, arch);
    }
    const auto &translations = initial_state.pending[counter_index(WaitCounterKind::X)];
    const bool prefetch_companion = cfg_has_scalar_prefetch_ && counter != WaitCounterKind::X &&
                                    std::ranges::any_of(translations, [&](const auto &e) {
                                      return counter_may_retire_event(counter, e);
                                    });
    auto eligible = [&](const PendingEvent &event) {
      return event.counter == counter ||
             ((actual || (prefetch_companion && event.counter == WaitCounterKind::X)) &&
              counter_may_retire_event(counter, event));
    };
    auto original_event = [&](const PendingEvent &event) -> const PendingEvent * {
      if (!eligible(event)) {
        return nullptr;
      }
      const auto &originals = initial_state.pending[counter_index(event.counter)];
      auto it = find_event(originals, event);
      return it == originals.end() ? nullptr : &*it;
    };
    auto has_original = [&](const PendingState &state) {
      if (counter == WaitCounterKind::VaVdst &&
          (!state.va_vdst_hazards.hazards.empty() || !state.trans_result_hazards.empty())) {
        return true;
      }
      for (auto kind : {counter, WaitCounterKind::X, WaitCounterKind::VmVsrc}) {
        if (std::ranges::any_of(state.pending[counter_index(kind)], original_event)) {
          return true;
        }
      }
      return false;
    };
    if (!has_original(initial_state)) {
      return std::nullopt;
    }
    using Position = std::pair<size_t, size_t>;
    const bool stream = actual && !current_cfg_view_index_ && !stream_words_.empty();
    Position start_position{0, first_consumer_section_offset / sizeof(uint32_t)};
    if (!stream) {
      if (!current_cfg_view_index_ || *current_cfg_view_index_ >= cfg_views_.size() ||
          (counter == WaitCounterKind::VaVdst && !actual &&
           initial_state.pending[counter_index(counter)].empty() &&
           initial_state.trans_result_hazards.empty())) {
        if (weakened_flat_count || mode != StagedWait::OmitField) {
          complete = false;
        }
        return std::nullopt;
      }
      const auto &start = cfg_views_[*current_cfg_view_index_].instructions;
      auto it = std::ranges::find(start, &first_consumer, &CfgInstructionView::instruction);
      if (it == start.end() || it->section_offset != first_consumer_section_offset) {
        if (weakened_flat_count || mode != StagedWait::OmitField) {
          complete = false;
        }
        return std::nullopt;
      }
      start_position = {*current_cfg_view_index_, static_cast<size_t>(it - start.begin())};
      if (actual && cfg_has_unknown_successor_) {
        complete = false;
      }
      if (actual && counter == WaitCounterKind::VaVdst && tracks_partial_forwarding(arch)) {
        if (auto hazard = find_partial_forwarding_after_wait(group, first_consumer, arch)) {
          return hazard;
        }
      }
    }
    // Interior instructions have a single predecessor. Carry their state forward
    // and retain it only at CFG entries, where incoming paths can meet again.
    std::map<Position, PendingState> states;
    std::vector<Position> worklist;
    std::optional<std::pair<Position, PendingState>> linear;
    if (stream || start_position.second != 0) {
      linear.emplace(start_position, initial_state);
    } else {
      states.emplace(start_position, initial_state);
      worklist.push_back(start_position);
    }
    std::optional<CounterParityRequirement> strongest;
    size_t steps = 0;

    auto enqueue = [&](Position position, const PendingState &state) {
      auto [it, inserted] = states.try_emplace(position, state);
      if (inserted) {
        worklist.push_back(position);
        return;
      }
      PendingState merged = it->second;
      merge_into(merged, state);
      if (merged != it->second) {
        it->second = std::move(merged);
        worklist.push_back(position);
      }
    };

    while ((linear || !worklist.empty()) && steps++ < step_limit) {
      Position position;
      PendingState state;
      if (linear) {
        position = linear->first;
        state = std::move(linear->second);
        linear.reset();
      } else {
        position = worklist.back();
        worklist.pop_back();
        state = states.at(position);
      }
      const auto [block_index, instruction_index] = position;
      std::unique_ptr<Instruction> decoded;
      CfgInstructionView view;
      Position next{block_index, instruction_index + 1};
      if (stream) {
        if (instruction_index >= stream_words_.size()) {
          continue;
        }
        view.section_offset = instruction_index * sizeof(uint32_t);
        auto result =
            decoder_->decode_window(stream_words_.subspan(instruction_index), view.section_offset);
        if (result.failed() || !(decoded = std::move(result).value()) || decoded->size() <= 0) {
          complete = false;
          continue;
        }
        view.instruction = decoded.get();
        next.second = instruction_index + static_cast<size_t>(decoded->size()) / sizeof(uint32_t);
      } else {
        const CfgBlockView &block = cfg_views_[block_index];
        if (instruction_index >= block.instructions.size()) {
          for (size_t successor : block.successors) {
            enqueue({successor, 0}, state);
          }
          continue;
        }
        view = block.instructions[instruction_index];
      }
      const Instruction &instruction = *view.instruction;
      if (instruction.is_vskip_affected() && state.vector_skip != false) {
        if (!state.vector_skip.has_value()) {
          complete = false;
          return std::nullopt;
        }
        linear.emplace(next, std::move(state));
        continue;
      }
      if (!actual && view.section_offset == group.section_offset && position != start_position &&
          cfg_counter_wait(block_index, instruction, counter, arch)) {
        // A loop can reach the same physical field again. While testing a
        // weakened field, keep a superset of its original events around
        // the backedge. The path query applies each actual field and its
        // companions on every visit before admitting a consumer.
        if (weakened_flat_count || mode == StagedWait::CheckQueueAdmission) {
          linear.emplace(next, std::move(state));
        }
        continue;
      }

      if (actual) {
        // Embedded fields retire their requests before this instruction uses its operands.
        (void)apply_embedded_waitcnt(state, instruction, arch);
      }
      const PendingState *dependency_state = &state;
      const InstDefUse du =
          inst_def_use_for_waitcheck(instruction, dependency_state->vgpr_msb, arch, wavefront_size_,
                                     dependency_state->m0, dependency_state->gpr_index);
      auto current_events = effective_events(instruction, state.vgpr_msb, arch);
      if (!expert_waits_enabled(*dependency_state)) {
        std::erase_if(current_events, [](const ClassifiedEvent &event) {
          return event.requires_expert_scheduling();
        });
      }
      if (mode != StagedWait::OmitField) {
        apply_admission(state, instruction, current_events, arch, false);
      }
      const bool prefetch =
          arch == rocjitsu::IsaFamily::Cdna5 && is_scalar_prefetch(instruction.mnemonic());
      if (prefetch && state.prefetch_enabled == false) {
        analyze_instruction(state, instruction, issued_after_wait, view.section_offset,
                            group.file_offset - group.section_offset + view.section_offset, arch,
                            /*emit_diagnostics=*/false);
        linear.emplace(next, std::move(state));
        continue;
      }
      std::optional<PendingState> xcnt_adjusted_state;
      if (!prefetch && std::ranges::any_of(current_events, [](const ClassifiedEvent &event) {
            return event.counter == WaitCounterKind::X;
          })) {
        xcnt_adjusted_state.emplace(state);
        apply_implicit_xcnt_ordering(*xcnt_adjusted_state, instruction, du, current_events, arch);
        dependency_state = &*xcnt_adjusted_state;
      }
      if (counter == WaitCounterKind::VaVdst) {
        auto hazard =
            trans_result_requirement(state, instruction, du, arch, view.section_offset,
                                     group.file_offset - group.section_offset + view.section_offset,
                                     actual ? nullptr : &group);
        if (hazard) {
          if (stream) {
            hazard->consumer = nullptr;
          }
          return hazard;
        }
      }
      if (actual && counter == WaitCounterKind::VaVdst) {
        if (expert_waits_enabled(state) && dsdir_wait_va_vdst(instruction)) {
          du.defs.for_each([&](RegisterRef ref) {
            if (ref.cls != RegClass::VGPR) {
              return;
            }
            for (bool trans : {true, false}) {
              const auto &originals = initial_state.va_vdst_hazards.hazards;
              const auto it = originals.find({ref.index, trans});
              if (it == originals.end() ||
                  !state.va_vdst_hazards.contains_producer(ref.index, it->second.producer)) {
                continue;
              }
              const uint32_t count = trans ? 0u : it->second.age;
              if (strongest && strongest->required_count <= count) {
                continue;
              }
              PendingEvent source;
              source.counter = counter;
              source.section_offset = it->second.producer.section_offset;
              strongest = CounterParityRequirement{source,
                                                   ref,
                                                   WaitcheckAccessKind::Def,
                                                   count,
                                                   &instruction,
                                                   view.section_offset,
                                                   group.file_offset - group.section_offset +
                                                       view.section_offset};
            }
          });
        }
      }
      auto record_if_original = [&](const PendingEvent &event, RegisterRef reg,
                                    WaitcheckAccessKind access) {
        const PendingEvent *original = original_event(event);
        if (!original || (actual && reg.cls == RegClass::VGPR &&
                          scratch_access_excludes_flat_result(event, instruction, arch))) {
          return;
        }
        std::optional<uint32_t> threshold;
        if (original->counter == counter) {
          threshold = dependency_required_count(initial_state, *original, arch).value();
        } else {
          threshold = implied_counter_requirement(initial_state, *original, counter, arch);
        }
        if (!threshold) {
          return;
        }
        const uint32_t required_count = *threshold;
        if (CounterParityRequirement::can_improve(strongest, required_count)) {
          CounterParityRequirement candidate{*original,
                                             reg,
                                             access,
                                             required_count,
                                             &instruction,
                                             view.section_offset,
                                             group.file_offset - group.section_offset +
                                                 view.section_offset};
          if (weakened_flat_count) {
            const auto witness =
                guarded_flat_wait_witness(group, candidate, arch, *weakened_flat_count);
            if (!witness) {
              complete = false;
            } else if (*witness) {
              strongest = std::move(candidate);
            }
            return;
          }
          // A merged zero can belong to an older conditional FLAT. Check this
          // event before stopping, so another operand or later partial wait
          // can still establish a real zero-count dependency.
          const auto witness =
              stream   ? std::optional<bool>{true}
              : actual ? has_cfg_path_with_event_pending(
                             event, view.section_offset, arch,
                             relative_wait_operand(instruction, arch) != nullptr,
                             access_requires_active_lane(instruction, reg), 0, {},
                             guarded_lane_operand(event, instruction, reg, access, arch))
                       : cross_lane_parity_witness(group, candidate, arch);
          if (stream) {
            candidate.consumer = nullptr; // The decoded stream instruction is temporary.
          }
          if (actual && !witness) {
            complete = false;
          }
          if (witness == false ||
              prolog_flat_lacks_zero_witness(group, counter, emitted_count, arch, candidate)) {
            if (guarded_flat_dependency) {
              *guarded_flat_dependency = true;
            }
          } else {
            candidate.witness_unknown =
                !witness.has_value() ||
                uncertain_indexed_access(instruction, reg, access, state.gpr_index);
            if (!stream && counter == event.counter &&
                !refine_guarded_load_count(group, arch, candidate)) {
              return;
            }
            if (actual && candidate.witness_unknown) {
              complete = false;
            }
            if (CounterParityRequirement::can_improve(strongest, candidate.required_count)) {
              strongest = std::move(candidate);
            }
          }
        }
      };
      if (prefetch && (counter == WaitCounterKind::X || prefetch_companion)) {
        for (const auto &event : state.pending[counter_index(WaitCounterKind::X)]) {
          record_if_original(event, {RegClass::PC, 0, 1}, WaitcheckAccessKind::MemoryOrder);
        }
      }
      visit_dependencies(
          *dependency_state, instruction, du, current_events, arch,
          [&](const PendingEvent &event, RegisterRef reg, WaitcheckAccessKind access, uint32_t) {
            if ((actual || event.counter == counter) &&
                !(event.counter == WaitCounterKind::X && arch == rocjitsu::IsaFamily::Cdna5 &&
                  is_xcnt_drain(instruction, state.vgpr_msb_setreg_hazard))) {
              record_if_original(event, reg, access);
            }
          });

      // Compiler barrier/fence policy can explain the strength of an adjacent wait.
      // It does not create a later operand use of each outstanding register result.
      if (!actual && amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) &&
          instruction.mnemonic() == "s_barrier" && counter == WaitCounterKind::Ds) {
        for (const PendingEvent &event :
             dependency_state->pending[counter_index(WaitCounterKind::Ds)]) {
          if (event.kind != WaitEventKind::Smem) {
            record_if_original(event, RegisterRef{RegClass::PC, 0, 1},
                               WaitcheckAccessKind::MemoryOrder);
          }
        }
      }
      if (instruction.mnemonic() == "s_barrier" || starts_with(instruction.mnemonic(), "ds_")) {
        for (const PendingEvent &event : dependency_state->pending[counter_index(counter)]) {
          if (event.check_counter_parity_order) {
            record_if_original(event, RegisterRef{RegClass::PC, 0, 1},
                               WaitcheckAccessKind::MemoryOrder);
          }
        }
      }
      if (strongest && !strongest->witness_unknown &&
          (weakened_flat_count || strongest->required_count <= emitted_count)) {
        return strongest;
      }

      if (actual) {
        if (auto fields = relative_cfg_waits_.find({block_index, &instruction});
            fields != relative_cfg_waits_.end()) {
          (void)apply_wait_fields(state, fields->second, arch);
        }
      }
      analyze_instruction(state, instruction, issued_after_wait, view.section_offset,
                          group.file_offset - group.section_offset + view.section_offset, arch,
                          /*emit_diagnostics=*/false);
      if (is_program_end(instruction.mnemonic())) {
        continue;
      }

      if (actual && counter == WaitCounterKind::VaVdst) {
        std::erase_if(state.va_vdst_hazards.hazards, [&](const auto &entry) {
          return !initial_state.va_vdst_hazards.contains_producer(entry.first.first,
                                                                  entry.second.producer);
        });
      }
      if (counter == WaitCounterKind::VaVdst) {
        // A measured LDS_DIRECT wait is embedded in the first consumer.
        // Omit its drain, but keep the rest of that instruction's effects.
        if (!actual && position == start_position &&
            view.section_offset == group.last_wait_section_offset &&
            dsdir_wait_va_vdst(instruction) == 0u) {
          state.trans_result_hazards = initial_state.trans_result_hazards;
        }
        // Later TRANS instructions age earlier results. Their own results
        // cannot justify a field that preceded their issue.
        std::erase_if(state.trans_result_hazards, [&](const auto &entry) {
          return !initial_state.trans_result_hazards.contains(entry.first);
        });
      }
      if (!has_original(state)) {
        continue;
      }
      if (stream && instruction.is_branch()) {
        complete = false;
        continue;
      }
      linear.emplace(next, std::move(state));
    }
    if (linear || !worklist.empty()) {
      complete = false;
    }
    return strongest;
  }

  [[nodiscard]] bool guarded_gfx11_flat_result(WaitCounterKind counter, rocjitsu::IsaFamily arch,
                                               const CounterParityRequirement &requirement) const {
    return current_kernel_ && cfg_has_exec_guards_ &&
           (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
           (counter == WaitCounterKind::Ds ||
            (counter == WaitCounterKind::Load && wavefront_size_ == 32)) &&
           requirement.event.counter == counter &&
           requirement.event.kind == WaitEventKind::FlatLoad &&
           requirement.reg.cls == RegClass::VGPR;
  }

  std::optional<bool> guarded_flat_wait_witness(const PendingWaitGroup &group,
                                                const CounterParityRequirement &candidate,
                                                rocjitsu::IsaFamily arch, uint32_t count) {
    return has_cfg_path_with_event_pending(
        candidate.event, candidate.consumer_section_offset, arch, false,
        access_requires_active_lane(*candidate.consumer, candidate.reg), 0,
        WaitRange{group.section_offset, group.last_wait_section_offset, count},
        guarded_lane_operand(candidate.event, *candidate.consumer, candidate.reg, candidate.access,
                             arch));
  }

  // A VCCZ fallthrough cannot consume a producer whose every route to the
  // branch sets the captured wave32 mask to zero. Qualify the field at its
  // incoming edge, before any counter threshold or consumer operand applies.
  bool producer_skips_masked_parity_wait(const PendingWaitGroup &group, const PendingEvent &event,
                                         rocjitsu::IsaFamily arch) {
    if (!current_kernel_ || !amdgpu::supports_expert_scheduling(arch) || wavefront_size_ != 32 ||
        event.counter != WaitCounterKind::VaVdst || cfg_has_unknown_successor_ ||
        path_mask_inputs_.empty() || !group.cfg_block || *group.cfg_block >= cfg_views_.size()) {
      return false;
    }
    const auto &wait = cfg_views_[*group.cfg_block];
    if (wait.is_entry || wait.predecessors.size() != 1) {
      return false;
    }
    const auto guard_index = wait.predecessors.front();
    const auto &guard = cfg_views_[guard_index];
    if (guard.is_entry || guard.successors.size() != 2 || guard.instructions.empty() ||
        guard.instructions.size() > 64 || guard.block->end_offset() != wait.block->start_offset() ||
        guard.instructions.back().instruction->mnemonic() != "s_cbranch_vccz" ||
        guard.predecessors.empty() || guard.predecessors.size() > 8) {
      return false;
    }
    // Only the last VCC write matters. The scalar input may be overwritten
    // after the AND without changing the branch.
    const auto writer = std::ranges::find_if(guard.instructions | std::views::reverse,
                                             &CfgInstructionView::invalidates_vcc_condition);
    if (writer == guard.instructions.rend()) {
      return false;
    }
    const auto &mask = *writer->instruction;
    if (mask.mnemonic() != "s_and_b32" ||
        !low_selector(mask.dst_operand(0), amdgpu::kVccSelectorFirst)) {
      return false;
    }
    const bool exec_first = low_selector(mask.src_operand(0), amdgpu::kExecSelectorFirst);
    if (!exec_first && !low_selector(mask.src_operand(1), amdgpu::kExecSelectorFirst)) {
      return false;
    }
    const auto input = mask.src_operand(exec_first ? 1 : 0)->to_register_ref();
    if (!input || input->cls != RegClass::SGPR || input->width != 1 ||
        input->index >= valu_source_mask_writes_.size() ||
        valu_source_mask_writes_.test(input->index)) {
      return false;
    }
    const auto clobbers = [](const CfgInstructionView &view) {
      const auto &inst = *view.instruction;
      return (inst.flags() & INDIRECT_CALL) || inst.mnemonic().starts_with("s_call") ||
             inst.mnemonic().starts_with("s_movrel");
    };
    const auto writes_input = [&](const CfgInstructionView &view) {
      const auto &defs = path_scalar_defs_.at(view.instruction);
      return std::ranges::find(defs, input->index) != defs.end();
    };
    if (std::ranges::any_of(guard.instructions, clobbers) ||
        std::any_of(guard.instructions.begin(), writer.base() - 1, writes_input)) {
      return false;
    }
    const auto blocks = cfg_block_indices_containing(event.section_offset);
    if (blocks.empty() || std::ranges::find(blocks, guard_index) != blocks.end() ||
        std::ranges::find(blocks, *group.cfg_block) != blocks.end()) {
      return false;
    }
    const auto reachable = reachable_blocks(blocks, true);
    for (size_t pred : guard.predecessors) {
      if (!(*reachable)[pred]) {
        continue;
      }
      const auto &arm = cfg_views_[pred];
      if (arm.instructions.size() > 64) {
        return false;
      }
      bool zero = false;
      for (const auto &view : arm.instructions | std::views::reverse) {
        if (clobbers(view)) {
          return false;
        }
        if (writes_input(view)) {
          const auto &inst = *view.instruction;
          const auto *src = inst.src_operand(0);
          zero = !view.scalar_destination_pending && inst.mnemonic() == "s_mov_b32" && src &&
                 src->const_value() == 0;
          break;
        }
      }
      if (!zero) {
        return false;
      }
    }
    return true;
  }

  bool wait_in_repeated_exec_region(const PendingWaitGroup &group, rocjitsu::IsaFamily arch) const {
    if (!cfg_has_repeated_exec_filter_ || !group.cfg_block) {
      return false;
    }
    const auto first_arm_has_wait = [&](size_t arm) {
      return std::ranges::any_of(cfg_views_[arm].instructions, [&](const auto &view) {
        return view.instruction->mnemonic() == "s_wait_alu" &&
               cfg_counter_wait(arm, *view.instruction, WaitCounterKind::VaVdst, arch).has_value();
      });
    };
    size_t block = *group.cfg_block;
    const auto &measured = cfg_views_[block];
    if (measured.successors.size() == 1 &&
        cfg_views_[measured.successors.front()].repeated_exec_filter_arm == block) {
      return first_arm_has_wait(block);
    }

    // A branch-only block with one incoming and one outgoing edge forwards
    // the guarded fallthrough without changing its state. Bound cyclic walks.
    for (size_t hops = 0; hops < cfg_views_.size(); ++hops) {
      const auto &current = cfg_views_[block];
      if (current.is_entry || current.predecessors.size() != 1) {
        return false;
      }
      const size_t predecessor = current.predecessors.front();
      const auto &previous = cfg_views_[predecessor];
      if (previous.repeated_exec_filter_arm &&
          previous.block->end_offset() == current.block->start_offset()) {
        return first_arm_has_wait(*previous.repeated_exec_filter_arm);
      }
      if (previous.instructions.size() != 1 || previous.successors.size() != 1 ||
          previous.instructions.front().instruction->mnemonic() != "s_branch") {
        return false;
      }
      block = predecessor;
    }
    return false;
  }

  std::optional<bool> cross_lane_parity_witness(const PendingWaitGroup &group,
                                                const CounterParityRequirement &requirement,
                                                rocjitsu::IsaFamily arch) {
    const auto operand = guarded_lane_operand(requirement.event, *requirement.consumer,
                                              requirement.reg, requirement.access, arch);
    if (!group.emitted_counts[counter_index(requirement.event.counter)]) {
      return true;
    }
    if (producer_skips_masked_parity_wait(group, requirement.event, arch)) {
      return false;
    }
    // A DS result cannot justify a stronger later field if every active
    // path already drained the result through one of two masked arms.
    if (rdna1_saved_exec_enabled_ && current_kernel_ && cfg_has_exec_guards_ &&
        requirement.event.kind == WaitEventKind::Ds &&
        requirement.event.counter == WaitCounterKind::Ds && requirement.reg.cls == RegClass::VGPR &&
        requirement.required_count > *group.emitted_counts[counter_index(WaitCounterKind::Ds)] &&
        has_cfg_path_with_event_pending(requirement.event, group.section_offset, arch,
                                        /*before_target=*/true, /*requires_active_lane=*/true, 0,
                                        {}, {}, /*scalar_full_drains_only=*/true, false, {}, {}, {},
                                        /*source_lookback=*/0) == false) {
      return false;
    }
    const bool scratch =
        requirement.reg.cls == RegClass::VGPR && has_guarded_scratch_result(requirement.event);
    const bool active =
        operand.has_value() || access_requires_active_lane(*requirement.consumer, requirement.reg);
    // Reapplying the same EXEC filter can correlate the two guarded arms.
    // Replay paths that execute the measured VA field with that field disabled.
    const bool repeated_exec_wait = active &&
                                    requirement.event.counter == WaitCounterKind::VaVdst &&
                                    wait_in_repeated_exec_region(group, arch);
    // An issued slot closes the source-read window and allows VALU
    // forwarding. Memory reads still require the result to reach the VGPR.
    const bool trans_slot =
        !cfg_has_unknown_successor_ && is_short_cdna5_trans_event(requirement.event, arch) &&
        (!requirement.event.check_uses || (requirement.consumer->flags() & VALU));
    // After the slot, a full overwrite can replace the result on every
    // lane used by a later memory operand. Replay the same mask proof as
    // the missing-wait check before choosing the limiting dependency.
    const bool trans_overwrite =
        !cfg_has_unknown_successor_ && !trans_slot &&
        tracks_short_trans_overwrite(requirement.event, *requirement.consumer, requirement.reg,
                                     requirement.access, arch);
    if (!operand && !scratch && !repeated_exec_wait && !trans_slot && !trans_overwrite) {
      return true;
    }
    // The emitted wait can itself retire the producer. Remove just this
    // field when testing its candidate consumer; all later waits still apply.
    const auto pending = has_cfg_path_with_event_pending(
        requirement.event, requirement.consumer_section_offset, arch, false,
        active || trans_overwrite, 0,
        WaitRange{group.section_offset, group.last_wait_section_offset,
                  *counter_no_wait_value(arch, requirement.event.counter).value()},
        operand, false, false, {}, {},
        trans_overwrite ? std::optional{requirement.access} : std::nullopt);
    if (pending == true && operand && operand->first_lane) {
      // The age from a different path can be smaller. Check that one
      // count weaker leaves this physical lane pending on the read path.
      const auto encoded = group.emitted_counts[counter_index(requirement.event.counter)];
      if (has_cfg_path_with_event_pending(
              requirement.event, requirement.consumer_section_offset, arch, false, active, 0,
              WaitRange{group.section_offset, group.last_wait_section_offset,
                        requirement.required_count + 1, encoded},
              operand) != true) {
        return std::nullopt;
      }
    }
    // Keep the original witness if the extra path proof was bounded.
    if (!operand && !scratch) {
      return pending.value_or(true);
    }
    return pending;
  }

  [[nodiscard]] bool has_guarded_scratch_result(const PendingEvent &event) const {
    return cfg_has_scratch_zero_exit_ && event.counter == WaitCounterKind::Load &&
           event.instruction.starts_with("scratch_load");
  }

  [[nodiscard]] bool prolog_flat_lacks_zero_witness(const PendingWaitGroup &group,
                                                    WaitCounterKind counter, uint32_t emitted_count,
                                                    rocjitsu::IsaFamily arch,
                                                    const CounterParityRequirement &requirement) {
    return group.non_entry_function_prolog && emitted_count == 0 &&
           requirement.required_count == 0 &&
           guarded_gfx11_flat_result(counter, arch, requirement) &&
           !has_cfg_path_with_event_pending(
                requirement.event, requirement.consumer_section_offset, arch,
                /*before_target=*/false,
                access_requires_active_lane(*requirement.consumer, requirement.reg),
                /*minimum_younger=*/0,
                WaitRange{group.section_offset, group.last_wait_section_offset, 1},
                guarded_lane_operand(requirement.event, *requirement.consumer, requirement.reg,
                                     requirement.access, arch))
                .value_or(false);
  }

  bool refine_guarded_flat_requirement(const PendingWaitGroup &group,
                                       const Instruction &first_consumer,
                                       uint64_t first_consumer_offset, WaitCounterKind counter,
                                       uint32_t emitted_count, rocjitsu::IsaFamily arch,
                                       std::optional<CounterParityRequirement> &requirement) {
    if (!guarded_gfx11_flat_result(counter, arch, *requirement) ||
        group.state_before.pending[counter_index(counter)].size() != 1 ||
        group.last_wait_section_offset != group.section_offset ||
        requirement->required_count <= emitted_count) {
      return true;
    }
    if (wavefront_size_ != 32 && (requirement->consumer_section_offset != first_consumer_offset ||
                                  requirement->access != WaitcheckAccessKind::Use)) {
      return true;
    }

    const uint32_t no_wait = *counter_no_wait_value(arch, counter).value();
    uint32_t safe = requirement->required_count;
    // With one original result, every consumer is safe if the weakened
    // field still retires this result on every path reaching the wait.
    auto retires = [&](uint32_t count) {
      return has_cfg_path_with_event_pending(requirement->event, group.section_offset, arch,
                                             /*before_target=*/true, /*requires_active_lane=*/true,
                                             count) == false;
    };
    if (safe + 1 < no_wait && retires(safe + 1)) {
      ++safe;
      uint32_t upper = no_wait;
      while (safe + 1 < upper) {
        const uint32_t middle = safe + (upper - safe) / 2;
        if (retires(middle)) {
          safe = middle;
        } else {
          upper = middle;
        }
      }
      requirement->required_count = safe;
    }
    if (wavefront_size_ != 32 ||
        guarded_flat_wait_witness(group, *requirement, arch, safe + 1) != false) {
      return true;
    }

    // This particular access cannot see the result at safe+1. Another
    // register use, overwrite or ordering constraint may still require it.
    // Follow the original issue through later waits and every successor.
    auto witness = [&](uint32_t count, bool &complete) {
      return find_staged_counter_parity_requirement(
          group, first_consumer, first_consumer_offset, counter, emitted_count, arch,
          kParityLookaheadLimit, complete, nullptr, count);
    };
    uint32_t lower = safe;
    uint32_t upper = no_wait;
    bool complete = true;
    auto surviving = witness(upper, complete);
    if (!surviving) {
      if (!complete) {
        return false;
      }
      requirement.reset();
      return true;
    }
    while (lower + 1 < upper) {
      const uint32_t middle = lower + (upper - lower) / 2;
      complete = true;
      if (auto found = witness(middle, complete)) {
        upper = middle;
        surviving = std::move(found);
      } else if (complete) {
        lower = middle;
      } else {
        break;
      }
    }
    surviving->required_count = lower;
    requirement = std::move(surviving);
    return true;
  }

  // Check every potential dependency, including producers omitted from
  // the bounded pool of equal-count constant VGPR overwrites.
  bool excludes_load_overwrite_dependencies(const PendingWaitGroup &group,
                                            const CounterParityRequirement &overwrite,
                                            rocjitsu::IsaFamily arch) {
    constexpr auto counter = WaitCounterKind::Load;
    if (!current_kernel_ || cfg_has_unknown_successor_ || !group.cfg_block ||
        group.section_offset != group.last_wait_section_offset ||
        overwrite.event.counter != counter ||
        !amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value()) ||
        isa_properties(arch).mode_has_gpr_idx_en) {
      return false;
    }
    const auto &state = group.state_before;
    const auto &loads = state.pending[counter_index(counter)];
    if (std::ranges::any_of(loads, [](const auto &event) {
          return event.kind != WaitEventKind::VmemNoSamplerLoad;
        })) {
      return false;
    }
    const auto &block = cfg_views_[*group.cfg_block].instructions;
    const auto move = std::ranges::lower_bound(block, overwrite.consumer_section_offset, {},
                                               &CfgInstructionView::section_offset);
    if (move == block.end() || move->instruction != overwrite.consumer) {
      return false;
    }
    auto drain = move + 1;
    if (drain != block.end() && drain->instruction->mnemonic() == "s_mov_b32" &&
        !drain->invalidates_exec) {
      ++drain;
    }
    if (drain == block.end() || drain->instruction->mnemonic() != "s_waitcnt" ||
        cfg_counter_wait(*group.cfg_block, *drain->instruction, counter, arch) != 0) {
      // Without a full drain, a later operand may still need any result
      // present at the wait. Prove that none can reach it from an active
      // issue. The wait itself can execute even with empty EXEC.
      constexpr size_t kMaxConditionalLoads = 16;
      return !loads.empty() && loads.size() <= kMaxConditionalLoads &&
             state.pending[counter_index(WaitCounterKind::VmVsrc)].empty() &&
             state.pending[counter_index(WaitCounterKind::X)].empty() &&
             std::ranges::all_of(loads, [&](const PendingEvent &event) {
               return !event.present_on_all_paths &&
                      has_cfg_path_with_event_pending(event, group.section_offset, arch,
                                                      /*before_target=*/true,
                                                      /*requires_active_lane=*/true) == false;
             });
    }
    const WaitRange omitted{group.section_offset, group.last_wait_section_offset,
                            *counter_no_wait_value(arch, counter).value()};
    size_t checked = 0;
    for (auto it = move; it != drain; ++it) {
      const auto &instruction = *it->instruction;
      const auto du = inst_def_use_for_waitcheck(instruction, state.vgpr_msb, arch, wavefront_size_,
                                                 state.m0, state.gpr_index);
      bool unresolved = false;
      visit_dependencies(
          state, instruction, du, {}, arch,
          [&](const PendingEvent &event, RegisterRef reg, WaitcheckAccessKind access, uint32_t) {
            if (unresolved || !counter_may_retire_event(counter, event)) {
              return;
            }
            // An implied source wait or any different operand keeps the field
            // indeterminate. Only exclude this exact overwrite on all its paths.
            unresolved = it != move || event.counter != counter || reg != overwrite.reg ||
                         access != WaitcheckAccessKind::Def ||
                         ++checked > kMaxParityAlternatives + 1 ||
                         has_cfg_path_with_event_pending(event, it->section_offset, arch, false,
                                                         true, 0, omitted) != false;
          });
      if (unresolved) {
        return false;
      }
    }
    return checked != 0;
  }

  [[nodiscard]] bool has_shared_wait_contexts(uint64_t field_offset) const {
    if (defer_shared_parity_finalization_) {
      return true;
    }
    const auto start = path_query_starts_.find(field_offset);
    return start != path_query_starts_.end() && start->second.contexts > 1;
  }

  void record_indeterminate_wait_group(const PendingWaitGroup &group) {
    ++report_.counter_parity_indeterminate_groups;
    // An unaudited context can require a stronger wait than every audited
    // caller. Veto relaxation at the instruction supplying each field.
    for (size_t i = 0; i < group.emitted_counts.size(); ++i) {
      const auto offset = group.field_offsets[i];
      if (group.emitted_counts[i] && has_shared_wait_contexts(offset)) {
        const auto key =
            std::tuple{offset, static_cast<WaitCounterKind>(i), *group.emitted_counts[i]};
        shared_parity_[key].cannot_relax = true;
      }
    }
  }

  void audit_counter_parity_group(PendingWaitGroup &group, const Instruction &consumer,
                                  uint64_t consumer_section_offset, uint64_t consumer_file_offset,
                                  rocjitsu::IsaFamily arch) {
    ++report_.counter_parity_wait_groups;
    if (consumer.is_vskip_affected() && group.state_before.vector_skip != false) {
      record_indeterminate_wait_group(group);
      return;
    }
    // Only direct VM_VSRC attribution uses the state with its field omitted.
    // Apply the primary waits in encoded order to preserve FLAT route checks.
    if (group.emitted_counts[counter_index(WaitCounterKind::VmVsrc)] &&
        !group.vm_vsrc_companions.empty()) {
      group.vm_vsrc_without_field = std::make_unique<PendingState>(group.state_before);
      for (const auto &fields : group.vm_vsrc_companions) {
        (void)apply_wait_fields(*group.vm_vsrc_without_field, fields, arch);
      }
    }

    std::array<std::optional<CounterParityRequirement>, kCounterCount> strongest_requirements;
    CounterParityAlternatives alternatives;
    const InstDefUse du =
        inst_def_use_for_waitcheck(consumer, group.state_before.vgpr_msb, arch, wavefront_size_,
                                   group.state_before.m0, group.state_before.gpr_index);
    collect_counter_parity_requirements(group, consumer, du, consumer_section_offset,
                                        consumer_file_offset, arch, strongest_requirements, {},
                                        false, &alternatives);

    bool group_indeterminate = false;
    for (size_t counter_idx = 0; counter_idx < group.emitted_counts.size(); ++counter_idx) {
      if (!group.emitted_counts[counter_idx]) {
        continue;
      }
      const auto counter = static_cast<WaitCounterKind>(counter_idx);
      const auto no_wait = counter_no_wait_value(arch, counter).value();
      const bool ordered_result_counter =
          (arch == rocjitsu::IsaFamily::Cdna4 && counter == WaitCounterKind::Ds) ||
          (arch == rocjitsu::IsaFamily::Cdna5 && counter == WaitCounterKind::Load);
      if (!no_wait) {
        continue;
      }
      const uint32_t emitted_count = *group.emitted_counts[counter_idx];

      auto &requirement = strongest_requirements[counter_idx];
      // LLVM inserts zero waits on legacy result counters at non-entry
      // boundaries. Its split-counter ABI also excludes STORE, X, ASYNC and
      // TENSOR. Only LLVM's actual entry and return fields get the short
      // boundary search and policy attribution.
      const bool function_boundary_policy =
          emitted_count == 0 && counter != WaitCounterKind::Store &&
          counter != WaitCounterKind::X && counter != WaitCounterKind::Async &&
          counter != WaitCounterKind::Tensor &&
          (group.non_entry_function_prolog || is_non_entry_function_return(consumer));
      // The caller's continuation can reach the same native instruction both
      // after a return and from an ordinary branch. One qualifying path can
      // require the encoded field even if another path arrived with no work.
      const auto field_offset = group.field_offsets[counter_idx];
      const bool shared = function_boundary_policy || has_shared_wait_contexts(field_offset);
      const auto key = std::tuple{field_offset, counter, emitted_count};
      if (!shared || !std::exchange(shared_parity_[key].checked, true)) {
        ++report_.counter_parity_fields_checked;
      }
      auto mark_exact = [&] {
        if (shared) {
          shared_parity_.at(key).exact = true;
        } else {
          ++report_.counter_parity_exact;
        }
      };
      const auto mark_indeterminate = [&] {
        if (shared) {
          shared_parity_.at(key).cannot_relax = true;
        }
        group_indeterminate = true;
      };
      // A previous global write/atomic may need to reach L2 before WB, and
      // a following global read may need to wait for INV itself to complete.
      // A release may also wait for GLOBAL_WB or BUFFER_WBL2 itself.
      if (emitted_count == 0 && (!requirement || requirement->required_count != 0) &&
          (gfx12_cache_wait_matches(group, consumer, counter, arch) ||
           legacy_buffer_wbl2_wait_matches(group, counter, arch))) {
        mark_exact();
        continue;
      }
      if (!requirement && counter == WaitCounterKind::VaVdst && tracks_partial_forwarding(arch)) {
        requirement = find_partial_forwarding_after_wait(group, consumer, arch);
      }
      bool boundary_policy_fallback = false;
      bool guarded_flat_dependency = false;
      bool unexamined_partial = false;
      bool reached_expert_completion = false;
      const bool trans_results =
          counter == WaitCounterKind::VaVdst && !group.state_before.trans_result_hazards.empty();
      if ((trans_results || has_counter_parity_candidate(group.state_before, counter)) &&
          (!requirement || requirement->witness_unknown ||
           requirement->required_count > emitted_count)) {
        bool lookahead_complete = true;
        bool reached_partial_wait = false;
        // GFX1250 implicitly drains the preceding translation class at a
        // VMEM/SMEM switch. Completion waits can also retire a prefix of X.
        // Carry the original events through those instructions before naming
        // a later register as the reason for the explicit X field.
        const bool track_translations =
            arch == rocjitsu::IsaFamily::Cdna5 && counter == WaitCounterKind::X;
        const auto forward_requirement =
            (track_translations || trans_results)
                ? find_staged_counter_parity_requirement(group, consumer, consumer_section_offset,
                                                         counter, emitted_count, arch,
                                                         kParityLookaheadLimit, lookahead_complete)
                : find_forward_counter_parity_requirement(
                      group, consumer, consumer_section_offset, counter, emitted_count, arch,
                      function_boundary_policy, lookahead_complete, reached_partial_wait,
                      reached_expert_completion);
        if (!lookahead_complete) {
          if (function_boundary_policy) {
            boundary_policy_fallback = true;
          } else {
            mark_indeterminate();
            continue;
          }
        }
        if (forward_requirement && CounterParityRequirement::can_improve(
                                       requirement, forward_requirement->required_count)) {
          requirement = forward_requirement;
        }
        // For an emitted zero, only a reachable partial wait can hide an
        // additional dependency beyond the forward search's stopping point.
        // A bounded ABI search without a prefix dependency retains its policy
        // diagnostic. A different caller may still propose a weaker count.
        const bool guarded_prolog_partial =
            !requirement && reached_partial_wait && group.non_entry_function_prolog &&
            (counter == WaitCounterKind::Ds ||
             (counter == WaitCounterKind::Load && wavefront_size_ == 32)) &&
            current_kernel_ && cfg_has_exec_guards_ &&
            (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
            std::ranges::any_of(group.state_before.pending[counter_idx], [](const PendingEvent &e) {
              return e.kind == WaitEventKind::FlatLoad && !e.present_on_all_paths;
            });
        unexamined_partial = function_boundary_policy && reached_partial_wait && !requirement &&
                             !boundary_policy_fallback;
        const bool prefetch_companion =
            cfg_has_scalar_prefetch_ && !track_translations &&
            std::ranges::any_of(
                group.state_before.pending[counter_index(WaitCounterKind::X)],
                [&](const PendingEvent &e) { return counter_may_retire_event(counter, e); });
        if (!track_translations &&
            (!function_boundary_policy ||
             ((requirement || guarded_prolog_partial) && !boundary_policy_fallback)) &&
            (emitted_count != 0 || reached_partial_wait || prefetch_companion) &&
            (!requirement || requirement->witness_unknown ||
             requirement->required_count > emitted_count)) {
          const auto staged_requirement = find_staged_counter_parity_requirement(
              group, consumer, consumer_section_offset, counter, emitted_count, arch,
              function_boundary_policy ? kBoundaryLookaheadLimit : kParityLookaheadLimit,
              lookahead_complete, &guarded_flat_dependency, {},
              ordered_result_counter ? StagedWait::CheckQueueAdmission : StagedWait::OmitField);
          if (!lookahead_complete) {
            if (function_boundary_policy) {
              boundary_policy_fallback = true;
            } else {
              mark_indeterminate();
              continue;
            }
          }
          if (function_boundary_policy && staged_requirement &&
              !staged_requirement->witness_unknown &&
              staged_requirement->required_count == emitted_count) {
            shared_parity_.at(key).exact = true;
            continue;
          }
          if (guarded_flat_dependency) {
            boundary_policy_fallback = true;
          }
          // A prefix with no known dependency retains the ABI policy unless
          // the staged search establishes that one count weaker is unsafe.
          if (!guarded_prolog_partial && staged_requirement &&
              CounterParityRequirement::can_improve(requirement,
                                                    staged_requirement->required_count)) {
            requirement = staged_requirement;
          }
        }
      }
      if (reached_expert_completion && requirement) {
        // The initial lookahead identifies potential uses of the original
        // events. Revisit them with the field omitted and replay later
        // instructions that independently retire those operands.
        bool complete = true;
        requirement = find_staged_counter_parity_requirement(
            group, consumer, consumer_section_offset, counter, emitted_count, arch,
            function_boundary_policy ? kBoundaryLookaheadLimit : kParityLookaheadLimit, complete);
        if (!complete) {
          mark_indeterminate();
          continue;
        }
      }
      // A bounded ABI search can find a local dependency without proving
      // that this is the strongest requirement on every path.
      const bool cyclic_cfg_fixed_point_policy =
          has_loop_carried_events(counter, group.state_before, group.section_offset, arch);
      if (requirement &&
          prolog_flat_lacks_zero_witness(group, counter, emitted_count, arch, *requirement)) {
        // The first merged zero was disproved on its producer paths. Follow
        // the original events through other operands, instructions and partial
        // waits before falling back to the unknown-input ABI policy.
        bool complete = true;
        const auto other = find_staged_counter_parity_requirement(
            group, consumer, consumer_section_offset, counter, emitted_count, arch,
            kBoundaryLookaheadLimit, complete);
        if (other && !other->witness_unknown && other->required_count == emitted_count) {
          shared_parity_.at(key).exact = true;
          continue;
        }
        boundary_policy_fallback = true;
      } else if (requirement && !function_boundary_policy &&
                 !refine_guarded_flat_requirement(group, consumer, consumer_section_offset, counter,
                                                  emitted_count, arch, requirement)) {
        mark_indeterminate();
        continue;
      }
      if (requirement && requirement->witness_unknown) {
        if (!function_boundary_policy) {
          mark_indeterminate();
          continue;
        }
        boundary_policy_fallback = true;
      }
      // Queue admission can retire an operand at its consumer. A fence orders
      // every applicable request, even when no later register use observes it.
      if (ordered_result_counter && requirement &&
          requirement->access != WaitcheckAccessKind::MemoryOrder &&
          requirement->event.counter == counter &&
          (requirement->event.kind == WaitEventKind::Ds ||
           requirement->event.kind == WaitEventKind::VmemNoSamplerLoad)) {
        // A non-memory consumer accesses the very same pending state that an
        // adjacent wait tested. An issuing consumer may retire an older
        // result at admission, before reading even its own address operand.
        const bool immediate = requirement->consumer_section_offset == consumer_section_offset;
        bool verify = !immediate;
        if (immediate) {
          const auto events = effective_events(consumer, group.state_before.vgpr_msb, arch);
          const auto capacity = *no_wait;
          verify = std::ranges::any_of(events, [&](const ClassifiedEvent &event) {
            if (event.counter != counter) {
              return false;
            }
            const uint32_t incoming = issue_units(consumer, event, arch);
            return std::ranges::any_of(group.state_before.pending[counter_idx],
                                       [&](const PendingEvent &pending) {
                                         return pending.min_younger + incoming >= capacity;
                                       }) ||
                   std::ranges::any_of(
                       group.state_before.pending_event_ages[counter_idx].values, [&](uint8_t age) {
                         return age != kNoPendingEventAge && age + incoming >= capacity;
                       });
          });
        }
        if (verify) {
          // A prefix that matches the emitted count can also point to a
          // retired result. Replay all pending events and competing uses.
          bool complete = true;
          requirement = find_staged_counter_parity_requirement(
              group, consumer, consumer_section_offset, counter, emitted_count, arch,
              function_boundary_policy ? kBoundaryLookaheadLimit : kParityLookaheadLimit, complete,
              nullptr, {}, StagedWait::CheckQueueAdmission);
          if (!complete) {
            if (function_boundary_policy) {
              boundary_policy_fallback = true;
            } else {
              mark_indeterminate();
              continue;
            }
          }
        }
      }
      const bool known_boundary_dependency =
          function_boundary_policy && (requirement.has_value() || guarded_flat_dependency);
      const bool needs_boundary_policy =
          function_boundary_policy && (boundary_policy_fallback || !requirement);
      const bool affects_source_wait =
          arch == rocjitsu::IsaFamily::Cdna5 &&
          (counter == WaitCounterKind::VmVsrc || counter == WaitCounterKind::Load ||
           counter == WaitCounterKind::Store || counter == WaitCounterKind::Ds ||
           counter == WaitCounterKind::Sample || counter == WaitCounterKind::Bvh);
      if (affects_source_wait && requirement && requirement->required_count > emitted_count &&
          !needs_boundary_policy) {
        // Positive counts can leave the same later source locked across several
        // thresholds. Keep all companions and use the zero field as the reference.
        const auto comparison = compare_vm_vsrc_uses(group, consumer, consumer_section_offset,
                                                     counter, 0, requirement->required_count, arch);
        if (comparison != SourceUseComparison::Preserved) {
          mark_indeterminate();
          continue;
        }
      }
      if (needs_boundary_policy) {
        requirement.reset();
      }
      // The fast parity path can name a conditional vector producer because
      // it reaches the wait on one CFG route, even when no active lane can
      // carry that producer through the measured field to its consumer.
      // Check only an otherwise exact attribution; the full path replay is
      // considerably more expensive than the counter dataflow pass.
      const auto needs_path = [&](const CounterParityRequirement &candidate) {
        return needs_constant_overwrite_parity_path(candidate, consumer, counter, emitted_count,
                                                    arch);
      };
      if (requirement && needs_path(*requirement)) {
        const auto has_witness = [&](CounterParityRequirement &candidate) {
          const auto lane = guarded_lane_operand(candidate.event, *candidate.consumer,
                                                 candidate.reg, candidate.access, arch);
          const bool active =
              lane.has_value() || access_requires_active_lane(*candidate.consumer, candidate.reg);
          const auto pending = [&](uint32_t count, std::optional<uint32_t> encoded = {}) {
            return has_cfg_path_with_event_pending(
                candidate.event, candidate.consumer_section_offset, arch, false, active, 0,
                WaitRange{group.section_offset, group.last_wait_section_offset, count, encoded},
                lane);
          };
          // Omission shows that some drain matters. An exact threshold also
          // needs the same operand to conflict one count weaker.
          return pending(*no_wait) == true && refine_guarded_load_count(group, arch, candidate) &&
                 candidate.required_count == emitted_count &&
                 pending(emitted_count + 1, emitted_count) == true;
        };
        bool validated = has_witness(*requirement);
        if (!validated) {
          for (auto candidate : alternatives.values[counter_idx]) {
            if (has_witness(candidate)) {
              requirement = std::move(candidate);
              validated = true;
              break;
            }
          }
        }
        // A failed equal-count search can still miss a different operand
        // or weaker requirement. Only discard it after a complete exclusion.
        if (!validated && !function_boundary_policy &&
            excludes_load_overwrite_dependencies(group, *requirement, arch)) {
          requirement.reset();
        } else if (!validated) {
          mark_indeterminate();
          continue;
        }
      }
      const uint32_t required_count = requirement ? requirement->required_count : *no_wait;
      if (requirement && required_count == emitted_count) {
        if (emitted_count != 0) {
          if (affects_source_wait) {
            // A tighter field can discharge a younger source that is still live
            // with the emitted count, even when the first use agrees with it.
            const auto comparison = compare_vm_vsrc_uses(group, consumer, consumer_section_offset,
                                                         counter, 0, emitted_count, arch);
            if (comparison != SourceUseComparison::Preserved) {
              if (comparison == SourceUseComparison::Incomplete) {
                mark_indeterminate();
              } else if (shared) {
                shared_parity_.at(key).too_weak = true;
              }
              continue;
            }
          }
          // The first matching use rules out relaxation. Check whether the
          // encoded field leaves another original request live at a later use.
          bool complete = true;
          const auto stricter = find_staged_counter_parity_requirement(
              group, consumer, consumer_section_offset, counter, emitted_count - 1, arch,
              kParityLookaheadLimit, complete, nullptr, {}, StagedWait::ApplyField);
          if (stricter && !stricter->witness_unknown && stricter->required_count < emitted_count) {
            if (shared) {
              shared_parity_.at(key).too_weak = true;
            }
            continue;
          }
          if (!complete || (stricter && stricter->witness_unknown)) {
            mark_indeterminate();
            continue;
          }
        }
        mark_exact();
      }
      if (required_count <= emitted_count) {
        if (shared && required_count < emitted_count) {
          shared_parity_.at(key).too_weak = true;
        }
        continue;
      }

      WaitcheckCounterUnderaccountingDiagnostic diag;
      if (current_kernel_) {
        diag.has_kernel = true;
        diag.kernel_name = current_kernel_->name;
        diag.kernel_entry_offset = current_kernel_->entry_offset;
      }
      diag.counter = counter;
      diag.emitted_count = emitted_count;
      diag.required_count = required_count;
      diag.has_required_dependency = requirement.has_value();
      diag.section_name = group.section_name;
      diag.wait_section_offset = group.section_offset;
      diag.wait_file_offset = group.file_offset;
      diag.wait_instruction = group.instructions;
      diag.consumer_section_offset =
          requirement ? requirement->consumer_section_offset : consumer_section_offset;
      diag.consumer_file_offset =
          requirement ? requirement->consumer_file_offset : consumer_file_offset;
      diag.consumer_instruction =
          requirement ? requirement->consumer->disassemble() : consumer.disassemble();
      if (requirement) {
        diag.access = requirement->access;
        diag.reg = requirement->reg;
        diag.producer_section_offset = requirement->event.section_offset;
        diag.producer_file_offset = requirement->event.file_offset;
        diag.producer_instruction = requirement->event.instruction;
      } else {
        diag.reg = RegisterRef{RegClass::PC, 0, 1};
      }
      std::ostringstream message;
      message << "emitted " << wait_expression(counter, emitted_count, arch).value();
      if (requirement) {
        message << " is stronger than the modeled dependency requires ("
                << wait_expression(counter, required_count, arch).value() << ")";
      } else if (needs_boundary_policy) {
        message << " follows function-boundary policy";
        if (boundary_policy_fallback) {
          message << (known_boundary_dependency ? "; a dependency was found, but its strongest "
                                                  "required count is unresolved"
                                                : "; the bounded dependency search was incomplete");
        }
      } else {
        message << " has no attributable modeled dependency";
      }
      message << " before " << diag.consumer_instruction;
      if (cyclic_cfg_fixed_point_policy && requirement) {
        message << " (loop-carried requests may also affect the emitted count)";
      }
      if (function_boundary_policy && requirement) {
        message << " (the function ABI may require the stronger emitted count)";
      }
      diag.message = message.str();
      if (shared) {
        auto &result = shared_parity_[key];
        if (unexamined_partial && !result.partial_policy) {
          result.partial_policy = diag;
        }
        // An incomplete context prevents advertising a weaker threshold
        // across all callers. Otherwise keep the tightest concrete witness.
        if (boundary_policy_fallback || !result.diagnostic ||
            (!result.incomplete && requirement &&
             (!result.diagnostic->has_required_dependency ||
              required_count < result.diagnostic->required_count))) {
          result.diagnostic = std::move(diag);
        }
        result.incomplete |= boundary_policy_fallback;
      } else {
        record_counter_underaccounting(std::move(diag));
      }
    }
    if (group_indeterminate) {
      ++report_.counter_parity_indeterminate_groups;
    }
  }

  void update_counter_parity_group(std::optional<PendingWaitGroup> &pending_group,
                                   const PendingState &state, const Instruction &inst,
                                   const std::string &section_name, uint64_t section_offset,
                                   uint64_t file_offset, rocjitsu::IsaFamily arch) {
    if (!options_.check_counter_parity) {
      return;
    }
    if (inst.is_vskip_affected() && state.vector_skip == true) {
      return;
    }

    if (pending_group && relative_wait_operand(inst, arch)) {
      // The selector observes the state after earlier waits in this group
      // and before this instruction applies its own counter field.
      audit_counter_parity_group(*pending_group, inst, section_offset, file_offset, arch);
      pending_group.reset();
    }
    const auto emitted_fields = resolved_wait_fields(state, inst, arch).value();
    if (emitted_fields) {
      const bool has_wait =
          std::ranges::any_of(*emitted_fields, [](const auto &value) { return value.has_value(); });
      if (!pending_group && has_wait) {
        pending_group = PendingWaitGroup{state,
                                         {},
                                         section_name,
                                         section_offset,
                                         file_offset,
                                         {},
                                         is_non_entry_function_prolog(section_offset),
                                         0,
                                         current_cfg_view_index_};
      }
      if (!pending_group) {
        return;
      }
      if (arch == rocjitsu::IsaFamily::Cdna5 &&
          (*emitted_fields)[counter_index(WaitCounterKind::Ds)] &&
          ((*emitted_fields)[counter_index(WaitCounterKind::Load)] ||
           (*emitted_fields)[counter_index(WaitCounterKind::Store)])) {
        pending_group->joint_flat_waits.push_back(*emitted_fields);
      }
      record_vm_vsrc_parity_companions(*pending_group, *emitted_fields, arch);
      pending_group->append(inst, section_offset, *emitted_fields);
      return;
    }

    if (const auto embedded_fields = embedded_wait_fields(inst, arch).value()) {
      if (!pending_group) {
        pending_group = PendingWaitGroup{state,
                                         {},
                                         section_name,
                                         section_offset,
                                         file_offset,
                                         {},
                                         is_non_entry_function_prolog(section_offset),
                                         0,
                                         current_cfg_view_index_};
      }
      record_vm_vsrc_parity_companions(*pending_group, *embedded_fields, arch);
      pending_group->append(inst, section_offset, *embedded_fields);
      audit_counter_parity_group(*pending_group, inst, section_offset, file_offset, arch);
      pending_group.reset();
      return;
    }

    if (!pending_group) {
      return;
    }
    const std::string_view mnemonic = inst.mnemonic();
    const bool known_non_counter_wait =
        mnemonic == "s_waitcnt_depctr" || mnemonic == "s_wait_event";
    if (inst.is_waitcnt() && !known_non_counter_wait) {
      record_indeterminate_wait_group(*pending_group);
    } else {
      audit_counter_parity_group(*pending_group, inst, section_offset, file_offset, arch);
    }
    pending_group.reset();
  }

  void finish_counter_parity_block(std::optional<PendingWaitGroup> &pending_group,
                                   rocjitsu::IsaFamily arch) {
    if (!pending_group) {
      return;
    }

    // A basic block can end at a label even when the final instruction is not
    // a control-flow instruction. In that case an emitted wait at the block
    // boundary still guards the first instruction in its sole fallthrough
    // successor. Continue the pending wait group across that structural split.
    // A block ending in a wait cannot itself branch, so multiple successors
    // remain explicitly indeterminate.
    if (current_cfg_view_index_ && *current_cfg_view_index_ < cfg_views_.size()) {
      const CfgBlockView &block = cfg_views_[*current_cfg_view_index_];
      if (block.successors.size() == 1) {
        const size_t successor_index = block.successors.front();
        if (successor_index < cfg_views_.size() &&
            !cfg_views_[successor_index].instructions.empty()) {
          const CfgInstructionView consumer = cfg_views_[successor_index].instructions.front();
          bool unresolved_overlap = false;
          if (const auto fields =
                  cfg_explicit_wait_fields(successor_index, *consumer.instruction, arch)) {
            for (size_t i = 0; i < fields->size(); ++i) {
              unresolved_overlap |=
                  (*fields)[i].has_value() && pending_group->emitted_counts[i].has_value();
            }
            // An adjacent repeat of an explicit full drain guards all of
            // its fields before any access. Audit the prefix up to that
            // drain and retain the successor's independent incoming paths.
            if (unresolved_overlap && !block.instructions.empty() &&
                std::ranges::all_of(*fields,
                                    [](const auto &count) { return !count || *count == 0; })) {
              const auto &last = block.instructions.back();
              const auto &wait = *last.instruction;
              if (last.section_offset + static_cast<uint64_t>(wait.size()) ==
                      consumer.section_offset &&
                  wait.mnemonic() == consumer.instruction->mnemonic() &&
                  !relative_wait_operand(wait, arch) &&
                  explicit_wait_fields(wait, arch).value() == fields) {
                unresolved_overlap = false;
              }
            }
          }
          if ((!unresolved_overlap || relative_wait_operand(*consumer.instruction, arch)) &&
              !embedded_wait_fields(*consumer.instruction, arch).value()) {
            const size_t saved_block_index = *current_cfg_view_index_;
            current_cfg_view_index_ = successor_index;
            audit_counter_parity_group(*pending_group, *consumer.instruction,
                                       consumer.section_offset,
                                       pending_group->file_offset - pending_group->section_offset +
                                           consumer.section_offset,
                                       arch);
            current_cfg_view_index_ = saved_block_index;
            pending_group.reset();
            return;
          }
        }
      }
    }
    record_indeterminate_wait_group(*pending_group);
    pending_group.reset();
  }

  [[nodiscard]] bool is_non_entry_function_prolog(uint64_t section_offset) const {
    return current_function_entry_ == section_offset;
  }

  [[nodiscard]] bool is_non_entry_function_return(const Instruction &instruction) const {
    if (!current_call_return_sreg_ || instruction.size() != static_cast<int>(sizeof(uint32_t)) ||
        (instruction.mnemonic() != "s_setpc_b64" && instruction.mnemonic() != "s_set_pc_i64") ||
        instruction.raw_encoding() == nullptr) {
      return false;
    }
    return static_cast<uint16_t>(instruction.raw_encoding()[0] & 0xffu) ==
           *current_call_return_sreg_;
  }

  [[nodiscard]] bool has_loop_carried_events(WaitCounterKind counter, const PendingState &at_wait,
                                             uint64_t wait_offset, rocjitsu::IsaFamily arch) {
    if (!current_cfg_view_index_ || *current_cfg_view_index_ >= cfg_views_.size()) {
      return false;
    }
    const size_t block_index = *current_cfg_view_index_;
    const size_t index = counter_index(counter);
    if (at_wait.pending[index].empty()) {
      return false;
    }
    return std::ranges::any_of(cfg_views_[block_index].predecessors, [&](size_t predecessor) {
      if (cfg_component_[predecessor] != cfg_component_[block_index] ||
          cfg_outputs_[predecessor].pending[index].empty()) {
        return false;
      }
      // Replay the block's waits on the incoming requests alone. A full drain
      // before this group separates fresh requests from the previous iteration.
      PendingState incoming = cfg_outputs_[predecessor];
      for (const auto &view : cfg_views_[block_index].instructions) {
        if (view.section_offset >= wait_offset) {
          break;
        }
        if (view.instruction->is_waitcnt()) {
          (void)apply_waitcnt(incoming, *view.instruction, arch);
        } else {
          (void)apply_embedded_waitcnt(incoming, *view.instruction, arch);
        }
        if (incoming.pending[index].empty()) {
          return false;
        }
      }
      return std::ranges::any_of(incoming.pending[index], [&](const PendingEvent &carried) {
        return std::ranges::any_of(at_wait.pending[index], [&](const PendingEvent &event) {
          return same_event_identity(carried, event);
        });
      });
    });
  }

  [[nodiscard]] PendingState analyze_block(BasicBlock &block, const PendingState &input,
                                           const std::string &section_name,
                                           uint64_t file_offset_base, rocjitsu::IsaFamily arch,
                                           bool emit_diagnostics, size_t block_index = 0) {
    PendingState state = input;
    std::optional<PendingWaitGroup> pending_wait_group;
    uint64_t section_offset = block.start_offset();
    if (emit_diagnostics) {
      lds_dma_lane_.reset();
      if (current_kernel_ && !current_function_entry_ &&
          section_offset == current_kernel_->entry_offset &&
          (arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4) &&
          std::ranges::any_of(block.instructions(), [&](const Instruction &i) {
            return is_cdna_lds_dma_load(i, arch);
          })) {
        // Work-item (0, 0, 0) is active in lane zero of the first wave.
        lds_dma_lane_.emplace().vgprs.emplace(0, 0);
      }
    }
    for (const Instruction &inst : block.instructions()) {
      if (!emit_diagnostics && options_.check_counter_parity &&
          ((arch == rocjitsu::IsaFamily::Rdna3 && (inst.mnemonic().starts_with("v_movrel") ||
                                                   inst.mnemonic().starts_with("v_swaprel"))) ||
           (legacy_sgpr_aliases_ && inst.mnemonic().starts_with("s_movrel")))) {
        relative_cfg_m0_[{block_index, &inst}] = state.m0;
      }
      if (!emit_diagnostics && options_.check_counter_parity && track_gpr_index_ &&
          (inst.flags() & VALU)) {
        if (state.gpr_index.enabled != false) {
          indexed_cfg_[{block_index, &inst}] = state.gpr_index;
        } else {
          indexed_cfg_.erase({block_index, &inst});
        }
      }
      if (!emit_diagnostics && options_.check_counter_parity && relative_wait_operand(inst, arch)) {
        // The worklist revisits this contextual block whenever its input changes.
        // Retain its final incoming value for lookahead across calls and loops.
        relative_cfg_waits_[{block_index, &inst}] =
            *resolved_wait_fields(state, inst, arch).value();
      }
      if (!emit_diagnostics && inst.is_waitcnt()) {
        // The path search tracks a single event. Keep the hardware ordering
        // facts for this wait across all its incoming analysis contexts.
        auto &facts = path_wait_facts_[&inst];
        for (const auto counter :
             {WaitCounterKind::Load, WaitCounterKind::Store, WaitCounterKind::Ds}) {
          const uint64_t bit = uint64_t{1} << counter_index(counter);
          if (counter_has_event_kind(state, counter, WaitEventKind::FlatLoad)) {
            facts.flat_load_routes |= bit;
          }
          if (counter_has_event_kind(state, counter, WaitEventKind::FlatStore)) {
            facts.flat_store_routes |= bit;
          }
        }
        for (size_t i = 0; i < state.pending.size(); ++i) {
          if (state.pending[i].empty()) {
            continue;
          }
          auto mixed = counter_out_of_order(state, static_cast<WaitCounterKind>(i), arch);
          if (state.uncertain_order[i] || mixed.failed() || mixed.value()) {
            facts.unordered |= uint64_t{1} << i;
          }
        }
      }
      if (emit_diagnostics) {
        update_counter_parity_group(pending_wait_group, state, inst, section_name, section_offset,
                                    file_offset_base + section_offset, arch);
      }
      analyze_instruction(state, inst, section_name, section_offset,
                          file_offset_base + section_offset, arch, emit_diagnostics);
      if (emit_diagnostics) {
        ++report_.instructions_analyzed;
      }
      section_offset += static_cast<uint64_t>(inst.size());
      if (emit_diagnostics && should_stop_after_diagnostic()) {
        break;
      }
    }
    if (emit_diagnostics) {
      finish_counter_parity_block(pending_wait_group, arch);
    }
    return state;
  }

  [[nodiscard]] static bool expert_waits_enabled(const PendingState &state) {
    return !state.expert_scheduling.known || state.expert_scheduling.enabled;
  }

  static void clear_expert_wait_state(PendingState &state) {
    for (const auto counter : {WaitCounterKind::VmVsrc, WaitCounterKind::VaVdst}) {
      const auto i = counter_index(counter);
      state.pending[i].clear();
      state.pending_event_ages[i] = {};
      state.uncertain_order[i] = false;
    }
    clear_va_vdst_hazards(state.va_vdst_hazards);
  }

  static void clear_all_sgpr_hazards(SgprHazardState &state) {
    clear_salu_sgpr_hazards(state);
    clear_valu_sgpr_hazards(state);
    clear_valu_vcc_hazard(state);
  }

  [[nodiscard]] static DelayAluEffect decode_delay_alu_effect(uint32_t instid) {
    if (instid >= 1 && instid <= 8) {
      return DelayAluEffect::Valu;
    }
    if (instid >= 9 && instid <= 11) {
      return DelayAluEffect::Salu;
    }
    return DelayAluEffect::None;
  }

  static void append_delay_alu(PendingState &state, uint32_t countdown, DelayAluEffect effect) {
    if (effect == DelayAluEffect::None) {
      return;
    }
    PendingDelayAlu delay{static_cast<uint8_t>(countdown), effect};
    if (std::find(state.delay_alu.begin(), state.delay_alu.end(), delay) == state.delay_alu.end()) {
      state.delay_alu.push_back(delay);
    }
  }

  static void apply_s_delay_alu(PendingState &state, const Instruction &inst) {
    constexpr uint32_t kInstidMask = 0xfu;
    constexpr uint32_t kInstskipShift = 4;
    constexpr uint32_t kInstskipMask = 0x7u;
    constexpr uint32_t kInstid1Shift = 7;

    const Operand *op = inst.src_operand(0);
    const uint32_t value = op ? static_cast<uint32_t>(op->encoding_value()) : 0;
    append_delay_alu(state, 0, decode_delay_alu_effect(value & kInstidMask));
    append_delay_alu(state, (value >> kInstskipShift) & kInstskipMask,
                     decode_delay_alu_effect((value >> kInstid1Shift) & kInstidMask));
    state.sgpr_hazards.consecutive_ds_nops = 0;
  }

  static void apply_due_delay_alu(PendingState &state) {
    for (const PendingDelayAlu &delay : state.delay_alu) {
      if (delay.countdown != 0) {
        continue;
      }
      switch (delay.effect) {
      case DelayAluEffect::Valu:
        clear_valu_sgpr_hazards(state.sgpr_hazards);
        clear_valu_vcc_hazard(state.sgpr_hazards);
        break;
      case DelayAluEffect::Salu:
        clear_salu_sgpr_hazards(state.sgpr_hazards);
        break;
      case DelayAluEffect::None:
        break;
      }
    }
    std::erase_if(state.delay_alu,
                  [](const PendingDelayAlu &delay) { return delay.countdown == 0; });
  }

  static void advance_delay_alu(PendingState &state) {
    for (PendingDelayAlu &delay : state.delay_alu) {
      if (delay.countdown > 0) {
        --delay.countdown;
      }
    }
  }

  [[nodiscard]] static bool is_vm_vsrc_zero_wait(const Instruction &inst) {
    if (inst.mnemonic() != "s_wait_alu") {
      return false;
    }
    const Operand *op = inst.src_operand(0);
    if (!op) {
      return false;
    }
    constexpr uint32_t kDepctrVmVsrcShift = 2;
    constexpr uint32_t kDepctrVmVsrcWidth = 3;
    return depctr_field(static_cast<uint32_t>(op->encoding_value()), kDepctrVmVsrcShift,
                        kDepctrVmVsrcWidth) == 0;
  }

  [[nodiscard]] static std::optional<int64_t> first_operand_value(const Instruction &inst) {
    const Operand *op = inst.src_operand(0);
    if (!op) {
      return std::nullopt;
    }
    return static_cast<int64_t>(static_cast<int32_t>(op->encoding_value()));
  }

  [[nodiscard]] static bool is_xcnt_drain(const Instruction &inst,
                                          bool immediately_after_mode_setreg = false) {
    if ((inst.flags() &
         (BRANCH | COND_BRANCH | INDIRECT_BRANCH | INDIRECT_CALL | PROGRAM_TERMINATOR)) != 0) {
      return true;
    }

    const std::string_view mnemonic = inst.mnemonic();
    return mnemonic == "s_trap" || mnemonic == "s_getreg_b32" ||
           starts_with(mnemonic, "s_setreg") || starts_with(mnemonic, "s_sendmsg") ||
           starts_with(mnemonic, "s_barrier_wait") || starts_with(mnemonic, "s_barrier_signal") ||
           (mnemonic == "s_set_vgpr_msb" && !immediately_after_mode_setreg);
  }

  static void apply_xcnt_drain(PendingState &state, const Instruction &inst,
                               rocjitsu::IsaFamily arch, bool immediately_after_mode_setreg) {
    if (arch == rocjitsu::IsaFamily::Cdna5 && is_xcnt_drain(inst, immediately_after_mode_setreg)) {
      apply_xcnt_wait(state, 0);
    }
  }

  bool apply_vgpr_msb_mode(PendingState &state, const Instruction &inst, rocjitsu::IsaFamily arch,
                           bool immediately_after_mode_setreg) const {
    if (arch != rocjitsu::IsaFamily::Cdna5) {
      return false;
    }

    const std::string_view mnemonic = inst.mnemonic();
    if (mnemonic == "s_set_vgpr_msb") {
      // GFX1250 silently drops this instruction when it immediately follows
      // S_SETREG_IMM32_B32 targeting MODE. AMDGPULowerVGPREncoding inserts an
      // S_NOP for exactly this hazard.
      if (!immediately_after_mode_setreg) {
        const auto value = first_operand_value(inst);
        state.vgpr_msb.mode = value ? static_cast<uint8_t>(*value) : 0;
        state.vgpr_msb.known = true;
      }
      return true;
    }

    if (mnemonic != "s_setreg_imm32_b32" && mnemonic != "s_setreg_b32") {
      return false;
    }
    const Operand *hwreg = inst.dst_operand(0);
    if (hwreg == nullptr) {
      return false;
    }
    constexpr uint32_t kHwRegMode = 1;
    if ((static_cast<uint32_t>(hwreg->encoding_value()) & 0x3fu) != kHwRegMode) {
      return false;
    }

    if (arch == rocjitsu::IsaFamily::Cdna5 && target_ == ROCJITSU_CODE_TARGET_INVALID) {
      report_.complete = false;
      if (report_.analysis_error.empty()) {
        report_.analysis_error = "CDNA5 MODE bank writes need a concrete GPU target";
      }
    }

    const bool immediate = mnemonic == "s_setreg_imm32_b32" && inst.raw_encoding() &&
                           inst.size() >= 2 * static_cast<int>(sizeof(uint32_t));
    const auto value = immediate ? std::optional{inst.raw_encoding()[1]} : std::nullopt;
    const auto slice = amdgpu::decode_hwreg_slice(hwreg->encoding_value());
    if (slice.begin <= 24 && slice.begin + slice.width > 24) {
      state.prefetch_enabled =
          value ? std::optional{((*value >> (24 - slice.begin)) & 1u) != 0} : std::nullopt;
    }
    if (setreg_vgpr_msb_fixup_) {
      // gfx1250 reads all four VGPR banks from the unshifted source bits
      // [19:12], even for MODE writes to unrelated fields such as REPLAY_MODE.
      const auto layout = static_cast<uint8_t>(value.value_or(0) >> amdgpu::VGPR_MSB_MODE_SHIFT);
      state.vgpr_msb = {.mode = amdgpu::mode_layout_to_set_vgpr_msb(layout),
                        .known = value.has_value()};
      state.vgpr_msb_setreg_hazard = immediate;
    } else {
      auto banks = amdgpu::unpack_vgpr_msb_banks(
          state.vgpr_msb.known ? std::optional{state.vgpr_msb.mode} : std::nullopt);
      amdgpu::apply_vgpr_msb_mode_write(banks, hwreg->encoding_value(), value);
      const auto packed = amdgpu::pack_vgpr_msb_banks(banks);
      state.vgpr_msb = {.mode = packed.value_or(0), .known = packed.has_value()};
    }
    return false;
  }

  static void update_vector_skip(std::optional<bool> &skip, const Instruction &inst,
                                 rocjitsu::IsaFamily arch) {
    const auto name = inst.mnemonic();
    if (name == "s_setvskip") {
      const auto source = inst.src_operand(0)->const_value();
      const auto bit = inst.src_operand(1)->const_value();
      if (source == 0) {
        skip = false;
      } else if (source && bit) {
        skip = ((static_cast<uint32_t>(*source) >> (*bit & 31u)) & 1u) != 0;
      } else {
        skip.reset();
      }
      return;
    }
    if (name != "s_setreg_b32" && name != "s_setreg_imm32_b32") {
      return;
    }
    if (arch != rocjitsu::IsaFamily::Cdna1 && arch != rocjitsu::IsaFamily::Cdna2 &&
        arch != rocjitsu::IsaFamily::Cdna3 && arch != rocjitsu::IsaFamily::Cdna4) {
      return;
    }
    const auto *hwreg = inst.dst_operand(0);
    if (!hwreg) {
      return;
    }
    const auto slice = amdgpu::decode_hwreg_slice(hwreg->encoding_value());
    constexpr unsigned skip_bit = 28;
    if (slice.id != amdgpu::MODE_HWREG || slice.begin > skip_bit ||
        slice.begin + slice.width <= skip_bit) {
      return;
    }
    if (name == "s_setreg_imm32_b32" && inst.raw_encoding() && inst.size() == 8) {
      skip = ((inst.raw_encoding()[1] >> (skip_bit - slice.begin)) & 1u) != 0;
    } else {
      skip.reset();
    }
  }

  static std::optional<ExpertSchedulingState>
  expert_scheduling_mode_write(const Instruction &inst, rocjitsu::IsaFamily arch) {
    if (arch != rocjitsu::IsaFamily::Cdna5 && arch != rocjitsu::IsaFamily::Rdna4) {
      return std::nullopt;
    }
    if (inst.mnemonic() != "s_setreg_imm32_b32" && inst.mnemonic() != "s_setreg_b32") {
      return std::nullopt;
    }

    constexpr uint32_t kHwRegWaveSchedMode = 26;
    constexpr uint32_t kSchedModeValue = 2;
    const Operand *hwreg = inst.dst_operand(0);
    if (hwreg == nullptr) {
      return std::nullopt;
    }

    const uint32_t value = static_cast<uint32_t>(hwreg->encoding_value());
    const uint32_t reg_id = value & 0x3fu;
    const uint32_t offset = (value >> 6u) & 0x1fu;
    const uint32_t size = ((value >> 11u) & 0x1fu) + 1u;
    if (reg_id != kHwRegWaveSchedMode || offset >= 2) {
      return std::nullopt;
    }

    if (inst.mnemonic() != "s_setreg_imm32_b32" || inst.raw_encoding() == nullptr ||
        inst.size() < 2 * static_cast<int>(sizeof(uint32_t)) || offset != 0 || size < 2) {
      return ExpertSchedulingState{.enabled = true, .known = false};
    }
    return ExpertSchedulingState{.enabled = (inst.raw_encoding()[1] & 0x3u) == kSchedModeValue};
  }

  static bool wmma_arb_stall_disable_write(const Instruction &inst, rocjitsu::IsaFamily arch) {
    if (arch != rocjitsu::IsaFamily::Cdna5 ||
        (inst.mnemonic() != "s_setreg_imm32_b32" && inst.mnemonic() != "s_setreg_b32")) {
      return false;
    }
    const Operand *hwreg = inst.dst_operand(0);
    if (!hwreg) {
      return false;
    }
    const uint32_t value = static_cast<uint32_t>(hwreg->encoding_value());
    const uint32_t reg_id = value & 0x3fu;
    const uint32_t offset = (value >> 6u) & 0x1fu;
    const uint32_t size = ((value >> 11u) & 0x1fu) + 1u;
    constexpr uint32_t kHwRegWaveSchedMode = 26;
    constexpr uint32_t kDisableArbStallBit = 2;
    if (reg_id != kHwRegWaveSchedMode || offset > kDisableArbStallBit ||
        offset + size <= kDisableArbStallBit) {
      return false;
    }
    if (inst.mnemonic() == "s_setreg_imm32_b32" && inst.raw_encoding() &&
        inst.size() >= 2 * static_cast<int>(sizeof(uint32_t))) {
      return (inst.raw_encoding()[1] & (1u << (kDisableArbStallBit - offset))) != 0;
    }
    return true;
  }

  [[nodiscard]] static bool is_exec_masked_def(RegisterRef ref) {
    return ref.cls == RegClass::VGPR || ref.cls == RegClass::ACC_VGPR;
  }

  static void expand_vgpr_msb_ref(RegisterSet &regs, RegisterRef ref, const Operand &op,
                                  const VgprMsbState &state, rocjitsu::IsaFamily arch) {
    if (arch != rocjitsu::IsaFamily::Cdna5 || ref.cls != RegClass::VGPR ||
        op.vgpr_msb_role() == amdgpu::VgprMsbRole::None) {
      regs.expand(ref);
      return;
    }

    if (!state.known) {
      for (uint32_t high = 0; high < 4; ++high) {
        RegisterRef banked = ref;
        banked.index = static_cast<uint16_t>(ref.index + high * 256u);
        regs.expand(banked);
      }
      return;
    }

    ref.index = static_cast<uint16_t>(ref.index + state.for_role(op.vgpr_msb_role()) * 256u);
    regs.expand(ref);
  }

  [[nodiscard]] bool has_multiple_vgpr_allocations() const {
    return current_kernel_ && current_kernel_->min_vgprs != current_kernel_->max_vgprs;
  }

  // GFX9 redirects an unallocated scalar source tuple to the same width
  // starting at s0. When matching descriptors disagree, both reads are
  // possible and neither source can identify a stable branch predicate.
  [[nodiscard]] std::optional<RegisterRef> scalar_source(RegisterRef ref) const {
    const uint32_t end = ref.index + ref.width;
    if (ref.cls != RegClass::SGPR || !arch_is_cdna_4_or_lower(report_.arch) || !current_kernel_ ||
        !current_kernel_->min_sgprs || end <= current_kernel_->min_sgprs ||
        (ref.index >= amdgpu::kFlatScratchSelectorFirst &&
         report_.arch != rocjitsu::IsaFamily::Cdna4)) {
      return ref;
    }
    if (!current_kernel_->max_sgprs || end <= current_kernel_->max_sgprs) {
      return std::nullopt;
    }
    ref.index = 0;
    return ref;
  }

  void add_source_use(RegisterSet &uses, RegisterRef ref, const Operand &op,
                      const Instruction &inst, const VgprMsbState &banks, rocjitsu::IsaFamily arch,
                      bool guaranteed_vmem_sources = false) const {
    if (ref.cls == RegClass::SGPR && !inst.is_memory_op()) {
      if (const auto physical = scalar_source(ref)) {
        uses.expand(*physical);
      } else {
        uses.expand(ref);
        uses.expand({RegClass::SGPR, 0, ref.width});
      }
      return;
    }
    // WRITELANE's tied destination preserves untouched lanes. Keep its
    // physical register for dataflow, but it cannot read a source fallback.
    if (ref.cls != RegClass::VGPR || !current_kernel_ ||
        (inst.amdgpu_operation() == amdgpu::Operation::V_WRITELANE_B32 &&
         &op == inst.dst_operand(0))) {
      expand_vgpr_msb_ref(uses, ref, op, banks, arch);
      return;
    }
    // Memory sources substitute VGPR0 for each out-of-range dword. On GFX11/12,
    // VALU instead substitutes the base of the whole tuple when
    // any dword is out of range; VOPD preserves the low two source-index bits.
    // Different descriptor aliases, or S_ALLOC_VGPR, may leave both the
    // encoded operand and its fallback possible.
    const uint32_t guaranteed = source_allocation_may_change_ ? 0 : current_kernel_->min_vgprs;
    const uint32_t possible = source_allocation_may_change_ || !current_kernel_->max_vgprs
                                  ? std::numeric_limits<uint32_t>::max()
                                  : current_kernel_->max_vgprs;
    const bool valu_tuple_fallback =
        (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5) &&
        (inst.flags() & VALU);
    const bool vopd_source =
        op.is_vopd_source() || inst.mnemonic().find(" :: ") != std::string_view::npos;
    const auto add_at = [&](uint32_t base) {
      if (valu_tuple_fallback) {
        if (base + ref.width <= possible) {
          uses.expand({RegClass::VGPR, static_cast<uint16_t>(base), ref.width});
        }
        if (base + ref.width > guaranteed) {
          const uint32_t low = vopd_source ? base % 4 : 0;
          uses.expand({RegClass::VGPR, static_cast<uint16_t>(low), ref.width});
          // CDNA5 appends VGPR_MSB before the allocation check. The manual
          // leaves the subsequent fallback's bank selection unstated, so keep
          // the selected-bank reading possible until hardware resolves it.
          if (arch == rocjitsu::IsaFamily::Cdna5 && base >= 256) {
            uses.expand({RegClass::VGPR, static_cast<uint16_t>((base & ~255u) + low), ref.width});
          }
        }
        return;
      }
      if (base + ref.width <= guaranteed) {
        uses.expand({RegClass::VGPR, static_cast<uint16_t>(base), ref.width});
        return;
      }
      for (uint32_t index = base; index < base + ref.width; ++index) {
        // One descriptor uses the encoded word, another substitutes v0.
        // Neither is an unconditional witness for this source.
        if (guaranteed_vmem_sources && index >= guaranteed && index < possible) {
          continue;
        }
        if (index < possible) {
          uses.expand({RegClass::VGPR, static_cast<uint16_t>(index), 1});
        }
        if (index >= guaranteed) {
          uses.expand({RegClass::VGPR, 0, 1});
        }
      }
    };
    if (arch != rocjitsu::IsaFamily::Cdna5 || op.vgpr_msb_role() == amdgpu::VgprMsbRole::None) {
      add_at(ref.index);
    } else if (banks.known) {
      add_at(ref.index + banks.for_role(op.vgpr_msb_role()) * 256u);
    } else {
      for (uint32_t bank = 0; bank < 4; ++bank) {
        add_at(ref.index + bank * 256u);
      }
    }
  }

  static void add_def(InstDefUse &du, RegisterRef ref, const Operand &op, const VgprMsbState &state,
                      rocjitsu::IsaFamily arch) {
    expand_vgpr_msb_ref(du.defs, ref, op, state, arch);
    if (is_exec_masked_def(ref)) {
      du.has_exec_masked_vector_def = true;
    }
  }

  [[nodiscard]] static bool is_vop3_carry_in(std::string_view mnemonic) {
    return mnemonic == "v_add_co_ci_u32" || mnemonic == "v_sub_co_ci_u32" ||
           mnemonic == "v_subrev_co_ci_u32";
  }

  [[nodiscard]] bool add_adjusted_source_use(InstDefUse &du, const Instruction &inst,
                                             const Operand &op, int operand_index,
                                             uint32_t wavefront_size) const {
    const std::string_view mnemonic = inst.mnemonic();
    const bool is_vop3_mask =
        (starts_with(mnemonic, "v_cndmask_b32") || starts_with(mnemonic, "v_cndmask_b16")) &&
        operand_index == 2;
    const bool is_vopd_mask = mnemonic.find("v_dual_cndmask_b32") != std::string_view::npos &&
                              op.vgpr_msb_role() == amdgpu::VgprMsbRole::Src2;
    const bool is_vop3_carry_mask = operand_index == 2 && is_vop3_carry_in(mnemonic);
    if (is_vop3_mask || is_vopd_mask || is_vop3_carry_mask) {
      if (auto ref = op.to_register_ref(); ref && ref->cls == RegClass::SGPR) {
        // LLVM's BoolRC predicate is one physical SGPR in Wave32 and a pair in
        // Wave64. VOP3/VOPD keep the maximum-width encoded operand in the
        // generated decoder, just like VOPC destinations above.
        ref->width = wavefront_size == 32 ? 1 : 2;
        add_source_use(du.uses, *ref, op, inst, {}, report_.arch);
        return true;
      }
    }
    if (operand_index == 0 && starts_with(mnemonic, "s_buffer_")) {
      if (auto ref = op.to_register_ref(); ref && ref->cls == RegClass::SGPR) {
        ref->width = 4;
        du.uses.expand(*ref);
      }
      return true;
    }

    return false;
  }

  [[nodiscard]] static bool is_cdna4_mubuf_lds_load(const Instruction &inst,
                                                    rocjitsu::IsaFamily arch) {
    if (arch != rocjitsu::IsaFamily::Cdna4 || !starts_with(inst.mnemonic(), "buffer_load") ||
        inst.raw_encoding() == nullptr || inst.size() < 2 * static_cast<int>(sizeof(uint32_t))) {
      return false;
    }

    constexpr uint32_t kCdna4MubufLdsBit = 1u << 16u;
    return (inst.raw_encoding()[0] & kCdna4MubufLdsBit) != 0;
  }

  void update_scalar_offsets(PendingState &state, const Instruction &inst, const InstDefUse &du,
                             rocjitsu::IsaFamily arch) const {
    if (inst.flags() & INDIRECT_CALL) {
      state.m0 = {};
      state.sgpr_offsets.clear();
      return;
    }
    const RegisterRef m0{RegClass::M0, 0, 1};
    const bool writes_m0 = du.defs.contains(m0);
    if (!writes_m0 && (!track_sgpr_offsets_ ||
                       !du.defs.intersects({RegClass::SGPR, 0, amdgpu::kVccSelectorFirst}))) {
      return;
    }

    std::optional<RegisterRef> dst;
    ScalarOffsetValues result;
    const std::string_view name = inst.mnemonic();
    const bool add = name == "s_add_i32" || name == "s_add_u32";
    const bool mask = track_sgpr_offsets_ && name == "s_and_b32";
    const bool bit_xor = track_sgpr_offsets_ && name == "s_xor_b32";
    const bool bit_or = track_sgpr_offsets_ && name == "s_or_b32";
    const bool shift = track_sgpr_offsets_ && name == "s_lshl_b32";
    if (name == "s_mov_b32" || add || mask || bit_xor || bit_or || shift) {
      dst = register_operand(*inst.dst_operand(0), arch);
      const Operand *src = inst.src_operand(0);
      const Operand *rhs = inst.num_src_operands() > 1 ? inst.src_operand(1) : nullptr;
      if ((mask || bit_xor || bit_or) && src->const_value()) {
        std::swap(src, rhs);
      }
      if (const auto value = src->const_value()) {
        result = {{static_cast<uint32_t>(*value)}, 1};
      } else if (const auto reg = register_operand(*src, arch)) {
        if (reg->cls == RegClass::M0) {
          result = state.m0;
        } else if (reg->cls == RegClass::SGPR) {
          if (const auto physical = scalar_source(*reg)) {
            const auto known = state.sgpr_offsets.find(physical->index);
            if (known != state.sgpr_offsets.end()) {
              result = known->second;
            }
          }
        }
      }
      if (rhs) {
        const auto literal = rhs->const_value();
        if (!literal) {
          result = {};
        } else {
          const uint32_t value = static_cast<uint32_t>(*literal);
          if (mask && result.count == 0 &&
              std::popcount(value) <= std::countr_zero(result.literals.size())) {
            // All submasks, including zero, are possible with an unknown source.
            uint32_t submask = 0;
            do {
              result.literals[result.count++] = submask;
              submask = (submask - value) & value;
            } while (submask != 0);
          } else {
            for (unsigned i = 0; i < result.count; ++i) {
              uint32_t &offset = result.literals[i];
              if (mask) {
                offset &= value;
              } else if (bit_xor) {
                offset ^= value;
              } else if (bit_or) {
                offset |= value;
              } else if (shift) {
                offset <<= value & 31u;
              } else {
                offset += value;
              }
            }
            auto first = result.literals.begin();
            auto end = first + result.count;
            std::sort(first, end);
            result.count = static_cast<unsigned>(std::unique(first, end) - first);
            std::fill(first + result.count, end, 0u);
          }
        }
      }
    }
    if (writes_m0) {
      state.m0 = {};
    }
    std::erase_if(state.sgpr_offsets, [&](const auto &entry) {
      return du.defs.contains({RegClass::SGPR, entry.first, 1});
    });
    if (!dst || result.count == 0 || (dst->cls != RegClass::SGPR && dst->cls != RegClass::M0)) {
      return;
    }
    // A prior asynchronous write may still replace this scalar move's result.
    for (const auto &queue : state.pending) {
      for (const auto &event : queue) {
        if (event.check_uses && event.regs.contains(*dst)) {
          return;
        }
      }
    }
    if (dst->cls == RegClass::M0) {
      state.m0 = result;
    } else if (track_sgpr_offsets_) {
      const unsigned guaranteed_sgprs =
          current_kernel_ && current_kernel_->min_sgprs
              ? current_kernel_->min_sgprs
              : (isa_properties(arch).descriptor_sgpr_count_encoded ? 16u
                                                                    : amdgpu::kVccSelectorFirst);
      // An index can be copied through several SGPRs. A numbered alias of
      // VCC or FLAT_SCRATCH can change through its named selector, so never
      // cache such a scalar even when it is inside the physical allocation.
      if (dst->index < guaranteed_sgprs &&
          (!track_gpr_index_ || dst->index < minimum_pc_sgprs(arch, current_kernel_))) {
        state.sgpr_offsets.emplace(dst->index, result);
      }
    }
  }

  [[nodiscard]] static std::optional<uint16_t>
  resolve_scratch_relative_sgpr(const Instruction &inst, const Instruction &previous,
                                rocjitsu::IsaFamily arch) {
    if (inst.mnemonic() != "s_movreld_b32" || previous.mnemonic() != "s_mov_b32" ||
        inst.is_vskip_affected() || previous.is_vskip_affected() ||
        !low_selector(previous.dst_operand(0), amdgpu::scalar_m0_selector(arch))) {
      return std::nullopt;
    }
    const auto m0 = previous.src_operand(0)->const_value();
    const auto *dst = inst.dst_operand(0);
    if (!m0 || !dst || !dst->has_register_selector()) {
      return std::nullopt;
    }
    // Both SALU instructions are unmasked and share a block. A destination
    // outside the guaranteed allocation can suppress the write, so retaining
    // its resolved SGPR as a possible def is conservative.
    const auto selector = amdgpu::relative_scalar_selector(
        arch, dst->encoding_value(), static_cast<uint32_t>(*m0), 1, true, false);
    if (!selector || *selector >= amdgpu::kVccSelectorFirst) {
      return std::nullopt;
    }
    return static_cast<uint16_t>(*selector);
  }

  // A merged entry supplies the smallest and largest matching allocations.
  // Consider every physical layout in those bounds, up to the selector limit.
  [[nodiscard]] auto legacy_alias_ends() const {
    const auto blocks = [](uint32_t requested) {
      return cdna3::physical_sgpr_count(std::min(108u, requested)) / 16;
    };
    // Only gfx942 moves the named pairs with the allocation. On gfx950
    // or without a descriptor, keep the two independent FLAT_SCRATCH
    // words at the fixed positions of their selectors.
    const bool movable =
        report_.arch == rocjitsu::IsaFamily::Cdna3 && current_kernel_ && current_kernel_->min_sgprs;
    const auto first = blocks(movable ? current_kernel_->min_sgprs : amdgpu::kVccSelectorLast + 1);
    const auto last = movable ? std::max(first, blocks(current_kernel_->max_sgprs)) : first;
    return std::views::iota(first, last + 1) |
           std::views::transform([](uint32_t n) { return cdna3::sgpr_alias_end(n * 16); });
  }

  // With no movable aliases, expand accesses only if a scalar load can
  // target FLAT_SCRATCH directly or span its fixed positions on gfx942.
  [[nodiscard]] bool smem_writes_fixed_scratch(const Instruction &inst) const {
    const Operand *operand = inst.num_dst_operands() ? inst.dst_operand(0) : nullptr;
    if (WaitcheckTarget::legacy_scratch_halves(operand)) {
      return true;
    }
    if (report_.arch != rocjitsu::IsaFamily::Cdna3 || !operand || !current_kernel_ ||
        !current_kernel_->min_sgprs) {
      return false;
    }
    const auto dst = operand->to_register_ref();
    return dst && dst->cls == RegClass::SGPR && dst->index <= amdgpu::kFlatScratchSelectorLast &&
           uint32_t{dst->index} + dst->width > amdgpu::kFlatScratchSelectorFirst;
  }

  void expand_legacy_sgpr_aliases(const Instruction &inst, InstDefUse &du,
                                  const ScalarOffsetValues &m0) const {
    const auto arch = report_.arch;
    const auto expand = [&](RegisterSet &regs, WaitcheckAccessKind access) {
      const uint8_t vcc =
          mask_access_halves(RegClass::VCC, inst, du, access, arch, wavefront_size_, m0);
      const bool read = access == WaitcheckAccessKind::Use;
      const auto addressing = inst.amdgpu_memory_addressing();
      // SCRATCH accesses and FLAT accesses that may select private memory
      // consume both dwords of the base. GLOBAL does not.
      uint8_t scratch = read && (addressing == amdgpu::MemoryAddressing::Scratch ||
                                 addressing == amdgpu::MemoryAddressing::Flat)
                            ? 3u
                            : 0u;
      const auto name = inst.mnemonic();
      const bool relative = read ? name.starts_with("s_movrels")
                                 : name.starts_with("s_movreld") || name.starts_with("s_movrelsd");
      // The indexed side of MOVREL was resolved against M0 in relative_def_use.
      if (!relative) {
        const int count = read ? inst.num_src_operands() : inst.num_dst_operands();
        for (int i = 0; i < count; ++i) {
          if (!read || inst.tracks_explicit_source(i)) {
            scratch |= WaitcheckTarget::legacy_scratch_halves(read ? inst.src_operand(i)
                                                                   : inst.dst_operand(i));
          }
        }
      }
      if (!vcc && !scratch) {
        return;
      }
      for (uint32_t end : legacy_alias_ends()) {
        for (unsigned i = 0; i < 2; ++i) {
          if ((vcc & (1u << i)) && cdna3::vcc_base(end) < amdgpu::kFlatScratchSelectorFirst) {
            regs.expand({RegClass::SGPR, static_cast<uint16_t>(cdna3::vcc_base(end) + i), 1});
          }
          if (scratch & (1u << i)) {
            regs.expand(
                {RegClass::SGPR, static_cast<uint16_t>(cdna3::flat_scratch_base(end) + i), 1});
          }
        }
      }
    };
    expand(du.uses, WaitcheckAccessKind::Use);
    expand(du.defs, WaitcheckAccessKind::Def);
  }

  // A MOVREL indexes a physical register after bank selection. Resolve every
  // possible M0 value, or all addressable targets if its value is unknown.
  void relative_def_use(InstDefUse &du, const Instruction &inst, const ScalarOffsetValues &m0,
                        const VgprMsbState &banks, rocjitsu::IsaFamily arch) const {
    const std::string_view name = inst.mnemonic();
    const bool vector = name.starts_with("v_");
    const bool swap = name.starts_with("v_swaprel");
    const bool split = swap || name.find("movrelsd_2") != std::string_view::npos;
    const bool relative_src = swap || name.find("movrels") != std::string_view::npos;
    const bool relative_dst = swap || name.find("movreld") != std::string_view::npos ||
                              name.find("movrelsd") != std::string_view::npos;
    const auto &props = isa_properties(arch);
    const unsigned min_vgprs =
        current_kernel_ && current_kernel_->min_vgprs
            ? current_kernel_->min_vgprs
            : descriptor_vgpr_count_granule_for_wavefront(arch, wavefront_size_).value_or(0);
    const unsigned max_vgprs =
        current_kernel_ && current_kernel_->max_vgprs
            ? std::min(current_kernel_->max_vgprs, props.max_addressable_vgprs_per_wf)
            : props.max_addressable_vgprs_per_wf;
    const unsigned min_sgprs =
        current_kernel_ && current_kernel_->min_sgprs
            ? current_kernel_->min_sgprs
            : (props.descriptor_sgpr_count_encoded ? 16u : amdgpu::kVccSelectorFirst);
    const unsigned max_sgprs = current_kernel_ && current_kernel_->max_sgprs
                                   ? current_kernel_->max_sgprs
                                   : amdgpu::kVccSelectorFirst;

    du.uses.expand({RegClass::M0, 0, 1});
    const auto resolve = [&](const Operand &op, bool relative, bool dst, RegisterSet &regs) {
      if (!relative) {
        if (auto ref = register_operand(op, arch)) {
          if (!dst) {
            add_source_use(regs, *ref, op, inst, banks, arch);
          } else {
            expand_vgpr_msb_ref(regs, *ref, op, banks, arch);
          }
        }
        return true;
      }
      const unsigned width = std::max(1, op.size_bits() / 32);
      bool valid = false;
      bool may_read_zero = m0.count == 0;
      if (vector) {
        const auto ref = op.to_register_ref();
        if (ref && ref->cls == RegClass::VGPR) {
          const bool banked =
              arch == rocjitsu::IsaFamily::Cdna5 && op.vgpr_msb_role() != amdgpu::VgprMsbRole::None;
          const unsigned first = banked && banks.known ? banks.for_role(op.vgpr_msb_role()) : 0;
          const unsigned last = banked && !banks.known ? 3 : first;
          for (unsigned bank = first; bank <= last; ++bank) {
            const unsigned base = bank * 256 + ref->index;
            const auto add = [&](uint32_t offset) {
              auto index = amdgpu::relative_vgpr_index(base, offset, width, max_vgprs, arch);
              if (index) {
                valid = true;
                regs.expand({RegClass::VGPR, static_cast<uint16_t>(*index), ref->width});
              }
              may_read_zero |= !index || *index + width > min_vgprs;
            };
            if (m0.count != 0) {
              for (uint32_t value : m0.values()) {
                add(split ? (value >> (dst ? 16 : 0)) & 0x3ff : value);
              }
            } else {
              for (unsigned offset = 0; base + offset < max_vgprs; ++offset) {
                add(offset);
              }
            }
          }
        } else {
          may_read_zero = true;
        }
      } else {
        const auto add = [&](uint32_t m0_value) {
          const auto selector = amdgpu::relative_scalar_selector(arch, op.encoding_value(),
                                                                 m0_value, width, dst, split);
          if (selector) {
            const auto range = amdgpu::resolve_scalar_storage_range(arch, *selector, width);
            if (range->storage != amdgpu::ScalarRegisterStorage::SGPR ||
                range->index + width <= max_sgprs) {
              valid = true;
              if (auto ref = range->register_ref()) {
                if (legacy_sgpr_aliases_ && ref->cls == RegClass::FLAT_SCRATCH) {
                  for (uint32_t end : legacy_alias_ends()) {
                    regs.expand({RegClass::SGPR,
                                 static_cast<uint16_t>(cdna3::flat_scratch_base(end) + ref->index),
                                 ref->width});
                  }
                } else {
                  regs.expand(*ref);
                }
              }
              may_read_zero |= range->storage == amdgpu::ScalarRegisterStorage::SGPR &&
                               range->index + width > min_sgprs;
              return;
            }
          }
          may_read_zero = true;
        };
        if (m0.count != 0) {
          for (uint32_t value : m0.values()) {
            add(value);
          }
        } else {
          for (unsigned offset = 0; offset <= amdgpu::kTtmpSelectorLast; ++offset) {
            add(split && dst ? offset << 16 : offset);
          }
        }
      }
      // An out-of-allocation source falls back to register zero. SWAPREL
      // suppresses both sides when either indexed register is unavailable.
      if (!dst && !swap && may_read_zero) {
        regs.expand({vector ? RegClass::VGPR : RegClass::SGPR, 0, static_cast<uint8_t>(width)});
      }
      return valid;
    };

    const auto &dst = *inst.dst_operand(0);
    const auto &src = *(swap ? inst.dst_operand(1) : inst.src_operand(0));
    RegisterSet writes, reads;
    if (!resolve(dst, relative_dst, true, writes)) {
      return;
    }
    if (!resolve(src, relative_src, false, reads) && swap) {
      return;
    }
    du.defs |= writes;
    du.uses |= reads;
    if (swap) {
      du.defs |= reads;
      du.uses |= writes;
    }
    du.has_exec_masked_vector_def = vector;
  }

  // GFX11/12 discard a direct VALU when any destination exceeds every
  // applicable allocation. Matrix instructions have execution-specific widths.
  [[nodiscard]] bool discards_direct_valu(const Instruction &inst, const VgprMsbState &banks,
                                          rocjitsu::IsaFamily arch) const {
    if (!(inst.flags() & VALU) || (inst.flags() & MATRIX_REGISTER_ACCESSES)) {
      return false;
    }
    if ((arch != rocjitsu::IsaFamily::Rdna3 && arch != rocjitsu::IsaFamily::Rdna3_5 &&
         arch != rocjitsu::IsaFamily::Rdna4 && arch != rocjitsu::IsaFamily::Cdna5) ||
        !current_kernel_ || !current_kernel_->max_vgprs || source_allocation_may_change_) {
      return false;
    }
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const auto &dst = *inst.dst_operand(i);
      if (const auto reg = dst.decoded_vgpr(); reg && dst.size_bits()) {
        // Bank zero gives a lower bound when the bank selection is unknown.
        const uint32_t bank = arch == rocjitsu::IsaFamily::Cdna5 && banks.known
                                  ? banks.for_role(dst.vgpr_msb_role()) * 256u
                                  : 0;
        if (bank + reg->index + reg->width > current_kernel_->max_vgprs) {
          return true;
        }
      }
    }
    return false;
  }

  // A proven out-of-allocation result nullifies its vector memory operation.
  // CDNA2–4 still occupy a counter position. GFX12 can reserve a conditional
  // empty-EXEC position while an older request is outstanding.
  [[nodiscard]] bool rejects_memory_destination(const Instruction &inst, const VgprMsbState &banks,
                                                rocjitsu::IsaFamily arch) const {
    if (!current_kernel_ || !current_kernel_->max_memory_vgprs || source_allocation_may_change_ ||
        !inst.is_memory_op()) {
      return false;
    }
    const bool gfx12 = arch == rocjitsu::IsaFamily::Cdna5 || arch == rocjitsu::IsaFamily::Rdna4;
    bool buffer_load = false;
    if (gfx12) {
      const auto name = inst.mnemonic();
      buffer_load = name.starts_with("buffer_load_") || name.starts_with("tbuffer_load_");
      const bool d16_load =
          name.find("_d16") != std::string_view::npos &&
          (name.starts_with("global_load_") || name.starts_with("scratch_load_")) &&
          !name.ends_with("_block");
      const bool ds_result = name.starts_with("ds_");
      if (!(inst.flags() & SIMPLE_MEMORY_RESULT) && !name.starts_with("flat_") && !buffer_load &&
          !d16_load && !ds_result &&
          !(is_vmem_atomic(name) && (name.starts_with("global_") || name.starts_with("buffer_")))) {
        return false;
      }
    }
    amdgpu::RegisterModifiers modifiers;
    if (buffer_load) {
      inst.amdgpu_register_modifiers(modifiers);
    }
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const auto *dst = inst.dst_operand(i);
      const auto reg = dst->decoded_vgpr();
      if (!reg) {
        continue;
      }
      const bool acc = !gfx12 && reg->index >= amdgpu::ACC_VGPR_OFFSET;
      const uint32_t base = acc ? amdgpu::ACC_VGPR_OFFSET : 0;
      const uint32_t count =
          acc ? current_kernel_->max_memory_acc_vgprs : current_kernel_->max_memory_vgprs;
      const uint32_t bank = arch == rocjitsu::IsaFamily::Cdna5 && banks.known
                                ? banks.for_role(dst->vgpr_msb_role()) * 256u
                                : 0;
      const uint32_t result_width =
          gfx12 && wavefront_size_ == 64 && (inst.flags() & COMPACT_WAVE64_MEMORY_RESULT)
              ? std::max(1u, uint32_t{reg->width} / 2)
              : reg->width;
      const uint32_t width = result_width + (buffer_load && modifiers.buffer_tfe);
      // If the bank is unknown, bank zero is the smallest possible address.
      // Crossing the limit there proves rejection for every possible bank.
      if (reg->index - base + bank + width > count) {
        return true;
      }
    }
    return false;
  }

  // A nonempty EXEC guarantees GFX11 generic FLAT issue only when every
  // possible allocation can hold the complete returned tuple.
  bool gfx11_flat_result_allocated(const Instruction &inst, rocjitsu::IsaFamily arch,
                                   const PendingEvent *live = nullptr) const {
    auto count = !source_allocation_may_change_ && current_kernel_ && current_kernel_->min_vgprs
                     ? current_kernel_->min_vgprs
                     : minimum_source_vgprs(arch);
    // When replaying a live FLAT result, its destination proves a minimum
    // allocation on this path, even if smaller descriptors share the entry.
    if (live && live->counter == WaitCounterKind::Ds && live->kind == WaitEventKind::FlatLoad &&
        !source_allocation_may_change_) {
      const auto granule =
          descriptor_vgpr_count_granule_for_wavefront(arch, wavefront_size_).value_or(1);
      live->regs.for_each_ordinary([&](RegisterRef reg) {
        const uint32_t end = reg.index + reg.width;
        if (reg.cls == RegClass::VGPR && end > count) {
          count = ((end + granule - 1) / granule) * granule;
        }
      });
    }
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const auto &dst = *inst.dst_operand(i);
      if (const auto reg = dst.decoded_vgpr();
          reg && dst.size_bits() && reg->index + reg->width > count) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] std::vector<ClassifiedEvent>
  effective_events(const Instruction &inst, const VgprMsbState &banks, rocjitsu::IsaFamily arch,
                   const PendingEvent *live = nullptr) const {
    auto events = classify_events(inst, arch).value();
    if (options_.assume_gfx101x_scalar_invalidations && arch == rocjitsu::IsaFamily::Rdna1) {
      for (auto &event : events) {
        event.assume_gfx101x_scalar_invalidations(inst);
      }
    }
    const bool gfx11_flat =
        (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
        inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Flat;
    if (gfx11_flat && !gfx11_flat_result_allocated(inst, arch, live)) {
      // A live VM request can force its own queue position. A live LDS
      // request alone cannot force a younger nullified FLAT to issue.
      for (auto &event : events) {
        event.conditional_issue = event.counter == WaitCounterKind::Ds;
      }
    }
    if ((gfx11_flat || arch == rocjitsu::IsaFamily::Cdna5 || arch == rocjitsu::IsaFamily::Rdna4) &&
        rejects_memory_destination(inst, banks, arch)) {
      // The nullified instruction reads no address and returns no value,
      // but an older outstanding request can still force its counter slots.
      for (auto &event : events) {
        event.registers = TrackedRegisterSource::None;
        event.check_uses = false;
        event.check_defs = false;
        event.check_exec_defs = false;
        event.check_memory_order = false;
        event.check_program_end = false;
      }
    }
    return events;
  }

  [[nodiscard]] static ScalarOffsetValues guaranteed_block_mask(const ScalarOffsetValues &m0) {
    uint32_t mask = m0.count ? amdgpu::kUnmaskedBlockDwordMask : 0;
    for (uint32_t value : m0.values()) {
      mask &= value;
    }
    return {{mask}, 1};
  }

#include "rocjitsu/code/analysis/waitcheck/gpr_index.inc"

  [[nodiscard]] InstDefUse
  inst_def_use_for_waitcheck(const Instruction &inst, const VgprMsbState &state,
                             rocjitsu::IsaFamily arch, uint32_t wavefront_size,
                             const ScalarOffsetValues &m0 = {}, const GprIndexState &index = {},
                             bool guaranteed_vmem_sources = false) const {
    InstDefUse du(inst, wavefront_size);
    du.defs = {};
    du.uses = {};
    du.has_exec_masked_vector_def = false;
    du.has_predicated_def = inst.flags() & PREDICATED_DEF;
    if (rejects_memory_destination(inst, state, arch)) {
      return du;
    }

    const bool relative = inst.mnemonic().starts_with("s_movrel") ||
                          inst.mnemonic().starts_with("v_movrel") ||
                          inst.mnemonic().starts_with("v_swaprel");
    if (!relative && discards_direct_valu(inst, state, arch)) {
      return du;
    }
    if (relative) {
      relative_def_use(du, inst, m0, state, arch);
    }
    // M0 selects individual data dwords. Address operands are independent,
    // even when their VGPRs overlap masked store data.
    const Operand *block_data = nullptr;
    uint32_t block_mask = 0;
    if (m0.count && inst.mnemonic().ends_with("_block")) {
      amdgpu::RegisterModifiers modifiers;
      inst.amdgpu_register_modifiers(modifiers);
      block_data = modifiers.block_data;
      for (uint32_t mask : m0.values()) {
        block_mask |= mask;
      }
    }
    const auto add_operand = [&](const Operand &op, RegisterRef ref, bool def) {
      if (add_indexed_access(du, inst, ref, op, index, def, arch)) {
        return;
      }
      const auto add = [&](RegisterRef part) {
        if (def) {
          add_def(du, part, op, state, arch);
        } else {
          add_source_use(du.uses, part, op, inst, state, arch, guaranteed_vmem_sources);
        }
      };
      if (&op != block_data) {
        add(ref);
        return;
      }
      for (uint32_t i = 0; i < ref.width; ++i) {
        if (amdgpu::block_dword_enabled(block_mask, i)) {
          add({ref.cls, static_cast<uint16_t>(ref.index + i), 1});
        }
      }
    };
    if (!relative && !is_cdna4_mubuf_lds_load(inst, arch)) {
      for (int i = 0; i < inst.num_dst_operands(); ++i) {
        const Operand *op = inst.dst_operand(i);
        if (op == nullptr) {
          continue;
        }
        if (auto ref = register_operand(*op, arch)) {
          add_operand(*op, inst.wave_sized_destination(*op, *ref, wavefront_size), true);
          if (arch == rocjitsu::IsaFamily::Rdna3 && op->size_bits() >= 64 &&
              ((inst.flags() & SMEM) ||
               inst.amdgpu_operation() == amdgpu::Operation::S_SENDMSG_RTN_B64)) {
            // RDNA3 ISA 3.3.1.3 requires aligned SGPRs and describes ignoring low
            // selector bits. For malformed encodings retain both possible ranges.
            const auto selector = static_cast<uint32_t>(op->encoding_value());
            const auto aligned = selector & (op->size_bits() == 64 ? ~1u : ~3u);
            if (aligned != selector && aligned < amdgpu::kVccSelectorFirst) {
              du.defs.expand(
                  {RegClass::SGPR, static_cast<uint16_t>(aligned),
                   static_cast<uint8_t>(std::min(selector, amdgpu::kVccSelectorFirst) - aligned)});
            }
          }
        }
      }
    }
    inst.implicit_defs(du.defs);

    for (int i = 0; !relative && i < inst.num_src_operands(); ++i) {
      const Operand *op = inst.src_operand(i);
      if (op == nullptr || !inst.tracks_explicit_source(i)) {
        continue;
      }
      if (add_adjusted_source_use(du, inst, *op, i, wavefront_size)) {
        continue;
      }
      if (auto ref = register_operand(*op, arch)) {
        add_operand(*op, *ref, false);
      }
    }
    RegisterSet implicit_uses;
    inst.implicit_uses(implicit_uses);
    if (arch == rocjitsu::IsaFamily::Cdna5) {
      // The flat hook loses each operand's VGPR-MSB role. Keep its non-VGPR
      // reads (including encoded-field SGPRs), and resolve implicit VGPR reads
      // through their operands, just as for explicit sources above.
      implicit_uses.clear_class(RegClass::VGPR);
      std::vector<const Operand *> operands;
      inst.implicit_use_operands(operands);
      for (const Operand *op : operands) {
        if (op == nullptr) {
          continue;
        }
        if (auto ref = op->to_register_ref(); ref && ref->cls == RegClass::VGPR) {
          add_source_use(implicit_uses, *ref, *op, inst, state, arch, guaranteed_vmem_sources);
        }
      }
    }
    // Unlike other memory results, a block load skips only the individual
    // out-of-range words. Intersect the banked, M0-selected destinations
    // with the largest allocation across descriptors at this entry.
    if (inst.mnemonic().ends_with("_load_block") && current_kernel_ &&
        current_kernel_->max_memory_vgprs && !source_allocation_may_change_) {
      RegisterSet selected;
      du.defs.for_each([&](RegisterRef word) {
        if (word.cls != RegClass::VGPR || word.index < current_kernel_->max_memory_vgprs) {
          selected.expand(word);
        }
      });
      du.defs = selected;
      du.has_exec_masked_vector_def = selected.size() != 0;
    }
    // D16 memory loads preserve the opposite half for liveness, but the two
    // asynchronous half writes do not consume one another at issue time.
    if (const auto partial = partial_load_destination(inst, state, arch)) {
      implicit_uses.erase(partial->reg);
    }
    du.uses |= implicit_uses;
    if (legacy_sgpr_aliases_) {
      expand_legacy_sgpr_aliases(inst, du, m0);
    }
    return du;
  }

  static void clear_matching_barrier_scc_write(PendingState &state, const Instruction &inst) {
    if (inst.mnemonic() != "s_barrier_wait") {
      return;
    }
    const auto barrier_id = first_barrier_id(inst);
    if (!barrier_id) {
      return;
    }

    auto &events = state.pending[counter_index(WaitCounterKind::Km)];
    std::erase_if(events, [&](const PendingEvent &event) {
      return event.kind == WaitEventKind::SccWrite && event.barrier_id == barrier_id;
    });
  }

  [[nodiscard]] static bool is_nonflat_vmem_op(std::string_view mnemonic) {
    return starts_with(mnemonic, "global_") || starts_with(mnemonic, "buffer_") ||
           starts_with(mnemonic, "tbuffer_") || starts_with(mnemonic, "image_");
  }

  static void apply_sgpr_hazard_memory_cull(SgprHazardState &state, std::string_view mnemonic) {
    if (!is_scalar_memory_op(mnemonic) && !is_nonflat_vmem_op(mnemonic)) {
      return;
    }
    clear_all_sgpr_hazards(state);
  }

  [[nodiscard]] static bool apply_sgpr_hazard_ds_nop_cull(SgprHazardState &state,
                                                          std::string_view mnemonic) {
    constexpr uint8_t kWave32DsNopCullCount = 4;
    if (mnemonic != "ds_nop") {
      state.consecutive_ds_nops = 0;
      return false;
    }

    if (state.consecutive_ds_nops < kWave32DsNopCullCount) {
      ++state.consecutive_ds_nops;
    }
    if (state.consecutive_ds_nops >= kWave32DsNopCullCount) {
      state.tracked_pairs.reset();
      state.tracked_vcc = false;
    }
    return true;
  }

  [[nodiscard]] static bool is_scalar_alu(const Instruction &inst) {
    const auto mnemonic = inst.mnemonic();
    return starts_with(mnemonic, "s_") && !inst.is_waitcnt() && !inst.is_barrier() &&
           !inst.is_branch() && !is_scalar_memory_op(mnemonic);
  }

  static bool has_implicit_registers(const Instruction &inst) {
    RegisterSet registers;
    inst.implicit_uses(registers);
    inst.implicit_defs(registers);
    return !registers.none();
  }

  [[nodiscard]] static bool instruction_has_register_operand(const Instruction &inst) {
    if (has_implicit_registers(inst) || inst.mnemonic() == "s_setreg_imm32_b32") {
      return true;
    }
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const Operand *operand = inst.dst_operand(i);
      if (operand != nullptr &&
          (operand->to_register_ref() || operand->to_special_reg_class() ||
           (operand->has_register_selector() && operand->encoding_value() >= 235 &&
            operand->encoding_value() <= 239))) {
        return true;
      }
    }
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      const Operand *operand = inst.src_operand(i);
      if (operand != nullptr &&
          (operand->to_register_ref() || operand->to_special_reg_class() ||
           (operand->has_register_selector() && operand->encoding_value() >= 235 &&
            operand->encoding_value() <= 239))) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] static bool is_sgpr_hazard_control_transfer(const Instruction &inst) {
    constexpr uint64_t kControlTransferFlags = INDIRECT_CALL | INDIRECT_BRANCH;
    return (inst.flags() & kControlTransferFlags) != 0;
  }

  [[nodiscard]] static bool instruction_waits_for_valu_sgpr_writes(const Instruction &inst) {
    // Scalar memory is handled by apply_sgpr_hazard_memory_cull(). For SALU,
    // model the issue stall used by LLVM's
    // AMDGPUInsertDelayAlu::instructionWaitsForSGPRWrites: any explicit or
    // implicit register operand waits for VA_SDST==0, even when unrelated to
    // the outstanding destination. This deliberately differs from the more
    // conservative data-dependency repair in AMDGPUWaitSGPRHazards; see
    // llvm-project#131111 and llvm-project#145728.
    return !is_scalar_memory_op(inst.mnemonic()) && starts_with(inst.mnemonic(), "s_") &&
           instruction_has_register_operand(inst);
  }

  [[nodiscard]] static bool is_vector_alu(const Instruction &inst) {
    const auto mnemonic = inst.mnemonic();
    return starts_with(mnemonic, "v_") && !inst.is_memory_op();
  }

  [[nodiscard]] static bool is_trans_valu(const Instruction &inst) {
    const auto mnemonic = inst.mnemonic();
    return starts_with(mnemonic, "v_exp_") || starts_with(mnemonic, "v_log_") ||
           starts_with(mnemonic, "v_rcp_") || starts_with(mnemonic, "v_rsq_") ||
           starts_with(mnemonic, "v_sqrt_") || starts_with(mnemonic, "v_sin_") ||
           starts_with(mnemonic, "v_cos_");
  }

  [[nodiscard]] static bool is_short_cdna5_trans_event(const PendingEvent &event,
                                                       rocjitsu::IsaFamily arch) {
    return arch == rocjitsu::IsaFamily::Cdna5 && event.counter == WaitCounterKind::VaVdst &&
           event.kind == WaitEventKind::ValuTrans &&
           event.instruction.find("_f64") == std::string::npos;
  }

  [[nodiscard]] static bool is_gfx1250_smem(std::string_view mnemonic) {
    return is_scalar_memory_op(mnemonic);
  }

  [[nodiscard]] static bool is_scratch_store(std::string_view mnemonic) {
    return starts_with(mnemonic, "scratch_store");
  }

  [[nodiscard]] static bool is_ds_store(std::string_view mnemonic) {
    return starts_with(mnemonic, "ds_store") || starts_with(mnemonic, "ds_write") ||
           starts_with(mnemonic, "ds_cmpstore") || starts_with(mnemonic, "ds_mskor");
  }

  [[nodiscard]] static bool tensor_store_reads_lds_only(const PendingState &state,
                                                        const Instruction &inst) {
    // CDNA5 ISA 10.11.3 and Table 63. A store reads its payload from LDS,
    // but bit 18 of descriptor group 1 requests an atomic write to LDS too.
    const auto group = inst.src_operand(1)->to_register_ref();
    if (!group || group->cls != RegClass::SGPR) {
      return false;
    }
    const auto control = state.sgpr_offsets.find(group->index);
    return control != state.sgpr_offsets.end() && control->second.count != 0 &&
           std::ranges::all_of(control->second.values(),
                               [](uint32_t word) { return (word & (1u << 18u)) == 0; });
  }

  [[nodiscard]] static bool is_lds_transfer_consumer(const PendingEvent &event,
                                                     const Instruction &inst) {
    const auto mnemonic = inst.mnemonic();
    if (starts_with(mnemonic, "s_barrier_wait")) {
      return true;
    }
    if (event.kind == WaitEventKind::AsyncBarrier || !starts_with(mnemonic, "ds_") ||
        mnemonic == "ds_atomic_async_barrier_arrive_b64" || mnemonic == "ds_nop") {
      return false;
    }
    // A global async store only reads its LDS source (CDNA5 ISA 10.8).
    if ((event.kind == WaitEventKind::AsyncLdsStore || event.tensor_store_reads_lds_only) &&
        inst.amdgpu_memory_kind() == amdgpu::MemoryKind::Load) {
      return false;
    }
    // Lane permutes use the LDS hardware and count on DScnt without accessing
    // LDS memory (CDNA5 ISA 11.2.3).
    amdgpu::RegisterModifiers modifiers;
    inst.amdgpu_register_modifiers(modifiers);
    return modifiers.ds_permutation == amdgpu::DsPermutation::None;
  }

  [[nodiscard]] static bool is_memory_ordering_consumer(std::string_view mnemonic) {
    return starts_with(mnemonic, "global_") || starts_with(mnemonic, "flat_") ||
           starts_with(mnemonic, "scratch_") || starts_with(mnemonic, "buffer_") ||
           starts_with(mnemonic, "tbuffer_") || starts_with(mnemonic, "image_") ||
           starts_with(mnemonic, "ds_") || starts_with(mnemonic, "s_load") ||
           starts_with(mnemonic, "s_buffer_load") || mnemonic == "export";
  }

  [[nodiscard]] static bool is_va_vdst_expiring_instruction(std::string_view mnemonic) {
    const bool vmem = starts_with(mnemonic, "flat_") || starts_with(mnemonic, "global_") ||
                      starts_with(mnemonic, "scratch_") || starts_with(mnemonic, "buffer_") ||
                      starts_with(mnemonic, "tbuffer_") || starts_with(mnemonic, "image_");
    const bool ds = starts_with(mnemonic, "ds_") && !is_dsdir(mnemonic);
    return vmem || ds || mnemonic == "export";
  }

  [[nodiscard]] static bool is_program_end(std::string_view mnemonic) {
    return mnemonic == "s_endpgm" || mnemonic == "s_endpgm_saved";
  }

  [[nodiscard]] bool source_operand_contains(const Instruction &inst, const Operand &op,
                                             RegisterRef word, const VgprMsbState &banks,
                                             rocjitsu::IsaFamily arch) const {
    const auto ref = op.to_register_ref();
    if (!ref || ref->cls != word.cls) {
      return false;
    }
    if (ref->cls != RegClass::VGPR) {
      return word.index >= ref->index && word.index < ref->index + ref->width;
    }
    RegisterSet physical;
    add_source_use(physical, *ref, op, inst, banks, arch);
    return physical.contains(word);
  }

  [[nodiscard]] RegisterRef half_destination(RegisterRef ref, const Operand &dst,
                                             const VgprMsbState &banks,
                                             rocjitsu::IsaFamily arch) const {
    if (tracks_d16_halves_ && arch == rocjitsu::IsaFamily::Cdna5 && banks.known &&
        ref.cls == RegClass::VGPR) {
      ref.index = static_cast<uint16_t>(ref.index + banks.for_role(dst.vgpr_msb_role()) * 256u);
    }
    return ref;
  }

  [[nodiscard]] std::optional<PartialRegisterAccess>
  partial_load_destination(const Instruction &inst, const VgprMsbState &banks,
                           rocjitsu::IsaFamily arch) const {
    auto partial = partial_d16_load_def(inst, tracks_d16_halves_);
    if (partial) {
      // Def/use and pending results use physical VGPRs. Retain the half
      // selector on the same bank, even if MODE changes before a later use.
      partial->reg = half_destination(partial->reg, *inst.dst_operand(0), banks, arch);
    }
    return partial;
  }

  static uint8_t vgpr_half_mask(uint8_t bytes) {
    return ((bytes & 0x3) ? kVgprLow16Mask : 0) | ((bytes & 0xc) ? kVgprHigh16Mask : 0);
  }

  [[nodiscard]] uint8_t memory_source_mask(const Instruction &inst, RegisterRef word,
                                           const VgprMsbState &banks,
                                           rocjitsu::IsaFamily arch) const {
    // A store can name the same VGPR as both data and an address component.
    // Union the bytes actually read by each decoded operand before narrowing.
    uint8_t bytes = 0;
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      const Operand *op = inst.src_operand(i);
      if (!op || !inst.tracks_explicit_source(i)) {
        continue;
      }
      if (source_operand_contains(inst, *op, word, banks, arch)) {
        bytes |= op->register_byte_mask();
      }
    }
    // An implicit use has no decoded subregister selection.
    if (!bytes) {
      return kVgprFull32Mask;
    }
    return vgpr_half_mask(bytes);
  }

  [[nodiscard]] uint8_t instruction_register_mask(const Instruction &inst, RegisterRef ref,
                                                  WaitcheckAccessKind access,
                                                  const VgprMsbState &banks,
                                                  rocjitsu::IsaFamily arch) const {
    if (access == WaitcheckAccessKind::Use && ref.cls == RegClass::VGPR && tracks_d16_halves_) {
      if (inst.is_memory_op()) {
        return memory_source_mask(inst, ref, banks, arch);
      }
      if ((inst.flags() & VALU) && (inst.flags() & DIRECT_REGISTER_ACCESSES) &&
          amdgpu::has_wide_true16_dependencies(arch)) {
        uint8_t bytes = trans_operand_bytes(inst, ref, true, banks, arch);
        // A partial VALU destination also reads its preserved half when
        // that half has a pending memory result. The written half remains
        // a definition unless an explicit source reads it too.
        const Operand *dst = inst.dst_operand(0);
        if (dst && dst->size_bits() == 16 &&
            source_operand_contains(inst, *dst, ref, banks, arch)) {
          bytes |= 0xf & ~amdgpu::valu_operand_bytes(inst, *dst, 0);
        }
        return vgpr_half_mask(bytes);
      }
    }
    const auto partial = access == WaitcheckAccessKind::Def
                             ? partial_load_destination(inst, banks, arch)
                             : std::nullopt;
    return partial && partial->reg == ref ? partial->mask : kVgprFull32Mask;
  }

  [[nodiscard]] static bool reads_exec_implicitly(const Instruction &inst) {
    const auto operation = inst.amdgpu_operation();
    if (mask_branch_class(inst.mnemonic()) == RegClass::EXEC ||
        operation == amdgpu::Operation::V_READFIRSTLANE_B32 ||
        (inst.flags() & FIRST_ACTIVE_MEMORY_LANE)) {
      return true;
    }
    if ((inst.flags() & (IGNORES_EXEC | MATRIX_REGISTER_ACCESSES)) ||
        operation == amdgpu::Operation::V_READLANE_B32 ||
        operation == amdgpu::Operation::V_WRITELANE_B32) {
      return false;
    }
    const auto *issue = inst.amdgpu_memory_issue_info();
    return issue ? issue->exec_masked : (inst.flags() & (VALU | LDS));
  }

  [[nodiscard]] static uint8_t mask_access_halves(RegClass cls, const Instruction &inst,
                                                  const InstDefUse &du, WaitcheckAccessKind access,
                                                  rocjitsu::IsaFamily arch, uint32_t wave_size,
                                                  const ScalarOffsetValues &m0 = {}) {
    const bool read = access == WaitcheckAccessKind::Use;
    const auto name = inst.mnemonic();
    const bool relative_scalar =
        read ? name.starts_with("s_movrels")
             : name.starts_with("s_movreld") || name.starts_with("s_movrelsd");
    if (relative_scalar) {
      // Relative scalar indexing stops at TTMP and cannot reach EXEC.
      if (cls != RegClass::VCC || !(read ? du.uses : du.defs).contains({cls, 0, 1})) {
        return 0;
      }
      if (m0.count == 0) {
        return 3;
      }
      const Operand *op = read ? inst.src_operand(0) : inst.dst_operand(0);
      const unsigned width = std::max(1, op->size_bits() / 32);
      const bool split = name.starts_with("s_movrelsd_2");
      uint8_t halves = 0;
      for (uint32_t value : m0.values()) {
        const auto selector = amdgpu::relative_scalar_selector(arch, op->encoding_value(), value,
                                                               width, !read, split);
        if (selector &&
            (*selector == amdgpu::kVccSelectorFirst || *selector == amdgpu::kVccSelectorLast)) {
          halves |= static_cast<uint8_t>(((1u << std::min(2u, width)) - 1u)
                                         << (*selector - amdgpu::kVccSelectorFirst)) &
                    3u;
        }
      }
      return halves;
    }
    const uint8_t wave_mask = wave_size == 32 ? 1u : 3u;
    uint8_t halves = 0;
    const int count = read ? inst.num_src_operands() : inst.num_dst_operands();
    for (int i = 0; i < count; ++i) {
      const Operand *op = read ? inst.src_operand(i) : inst.dst_operand(i);
      if (!op || (read && !inst.tracks_explicit_source(i))) {
        continue;
      }
      // VCCZ and EXECZ observe the active wave. Scalar SAVEEXEC and
      // WREXEC operate on their encoded width even in a wave32 kernel.
      if (read && op->has_register_selector() &&
          op->encoding_value() == (cls == RegClass::VCC ? 251 : 252)) {
        halves |= wave_mask;
      } else if (op->is_fieldless() && op->to_special_reg_class() == cls) {
        if (cls == RegClass::EXEC && (name.find("_saveexec_") != std::string_view::npos ||
                                      name.find("_wrexec_") != std::string_view::npos)) {
          halves |= name.ends_with("_b64") ? 3u : 1u;
        } else {
          halves |= wave_mask;
        }
      } else if (const auto ref = register_operand(*op, arch); ref && ref->cls == cls) {
        auto sized = read ? *ref : inst.wave_sized_destination(*op, *ref, wave_size);
        const bool mask_src =
            read &&
            (inst.mnemonic().starts_with("v_cndmask") || is_vop3_carry_in(inst.mnemonic())) &&
            i == 2;
        if (mask_src || op->is_wave_mask()) {
          sized.width = wave_size / 32;
        }
        halves |=
            static_cast<uint8_t>(((1u << std::min<unsigned>(sized.width, 2)) - 1u) << sized.index) &
            3u;
      }
    }
    if (cls == RegClass::EXEC) {
      if (read ? reads_exec_implicitly(inst) : name.starts_with("v_cmpx_")) {
        halves |= wave_mask;
      }
    } else if (read
                   ? instruction_uses_vcc_implicit(inst) || mask_branch_class(name) == RegClass::VCC
                   : instruction_defines_vcc_implicit(inst, du)) {
      halves |= wave_mask;
    }
    return halves;
  }

  [[nodiscard]] static bool only_defines_vcc_hi(const Instruction &inst, const InstDefUse &du,
                                                rocjitsu::IsaFamily arch) {
    // Wave32 VCCZ depends on VCC_LO. Special, deferred, or indirect writes
    // may affect the condition even when their encoded destination is VCC_HI.
    if (inst.is_memory_op() || inst.mnemonic().starts_with("s_sendmsg") ||
        inst.mnemonic().starts_with("s_movrel")) {
      return false;
    }
    if (mask_access_halves(RegClass::VCC, inst, du, WaitcheckAccessKind::Def, arch, 32) != 2) {
      return false;
    }
    RegisterSet implicit_defs;
    inst.implicit_defs(implicit_defs);
    if (implicit_defs.contains({RegClass::VCC, 0, 1})) {
      return false;
    }
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const auto *op = inst.dst_operand(i);
      if (low_selector(op, amdgpu::kVccSelectorLast) && op->size_bits() == 32) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] std::optional<RegisterRef>
  first_dependency_intersection(const PendingEvent &event, const Instruction &inst,
                                const InstDefUse &du, WaitcheckAccessKind access,
                                rocjitsu::IsaFamily arch, const ScalarOffsetValues &m0,
                                const VgprMsbState &banks) const {
    const RegisterSet &current_regs = access == WaitcheckAccessKind::Use ? du.uses : du.defs;
    std::optional<RegisterRef> result;
    event.regs.for_each([&](RegisterRef ref) {
      if (!result &&
          (ref.cls == RegClass::VCC || (ref.cls == RegClass::EXEC && event.exec_halves))) {
        if (ref.cls == RegClass::EXEC && du.defs.none() && du.uses.none() &&
            (rejects_memory_destination(inst, banks, arch) ||
             discards_direct_valu(inst, banks, arch))) {
          return;
        }
        const uint8_t pending = ref.cls == RegClass::VCC ? event.vcc_halves : event.exec_halves;
        const auto overlap =
            pending & mask_access_halves(ref.cls, inst, du, access, arch, wavefront_size_, m0);
        if (overlap) {
          result = RegisterRef{ref.cls, static_cast<uint16_t>(overlap & 1 ? 0 : 1), 1};
        }
      } else if (!result && current_regs.contains(ref) &&
                 (!event.partial_reg || *event.partial_reg != ref ||
                  (event.partial_reg_mask &
                   instruction_register_mask(inst, ref, access, banks, arch)))) {
        if (legacy_sgpr_aliases_ && ref.cls == RegClass::SGPR &&
            (ref.index == amdgpu::kFlatScratchSelectorFirst ||
             ref.index == amdgpu::kFlatScratchSelectorLast)) {
          ref = {RegClass::FLAT_SCRATCH,
                 static_cast<uint16_t>(ref.index - amdgpu::kFlatScratchSelectorFirst), 1};
        }
        result = ref;
      }
    });
    return result;
  }

  // A smaller descriptor can nullify a tuple result. Block loads
  // independently skip invalid words, leaving in-range overlaps valid.
  [[nodiscard]] bool allocation_dependent_result(const Instruction &inst, const InstDefUse &du,
                                                 const VgprMsbState &banks) const {
    if ((banks.known && !has_multiple_vgpr_allocations()) ||
        inst.mnemonic().ends_with("_load_block")) {
      return false;
    }
    bool conditional = false;
    du.defs.for_each([&](RegisterRef word) {
      conditional |= word.cls == RegClass::VGPR &&
                     (!current_kernel_ || word.index >= current_kernel_->min_vgprs);
    });
    return conditional;
  }

  void apply_implicit_xcnt_ordering(PendingState &state, const Instruction &inst,
                                    const InstDefUse &du,
                                    std::span<const ClassifiedEvent> current_events,
                                    rocjitsu::IsaFamily arch) {
    const bool current_vmem = std::ranges::any_of(current_events, [](const ClassifiedEvent &event) {
      return event.counter == WaitCounterKind::X && is_xcnt_vmem_kind(event.kind);
    });
    const bool current_smem = std::ranges::any_of(current_events, [](const ClassifiedEvent &event) {
      return event.counter == WaitCounterKind::X && event.kind == WaitEventKind::Smem;
    });
    if (!current_vmem && !current_smem) {
      return;
    }

    const size_t idx = counter_index(WaitCounterKind::X);
    const auto &pending = state.pending[idx];
    const bool opposite_group = current_vmem ? std::ranges::any_of(pending, is_xcnt_smem_event)
                                             : std::ranges::any_of(pending, is_xcnt_vmem_event);
    if (opposite_group) {
      if (!is_vmem_atomic(inst.mnemonic())) {
        apply_xcnt_group_wait(state, 0);
        return;
      }
      // A joined VMEM path can still carry earlier replay candidates when
      // another predecessor is SMEM. Only the scalar group is guaranteed to
      // drain along the edge entering this atomic.
      apply_xcnt_smem_group_wait(state);
    }

    // Unknown MODE expands each VGPR into possible banks. SRC and DST
    // can select different banks, so an intersection alone cannot release
    // another operand of the older translation.
    if (!current_vmem || !state.vgpr_msb.known || source_allocation_may_change_) {
      return;
    }
    if (allocation_dependent_result(inst, du, state.vgpr_msb)) {
      return;
    }

    // VMEM address translations are ordered. If this VMEM instruction would
    // overwrite a source of an older VMEM operation, LLVM internally applies
    // just the X_CNT wait required for that dependency instead of emitting an
    // instruction. Preserve younger, unrelated translations.
    const bool single_access = is_vmem_atomic(inst.mnemonic());
    // A conditional overlap orders the overlapping destination itself. It
    // cannot retire other sources on paths where M0 skips that dword.
    const bool masked_load = inst.mnemonic().ends_with("_load_block") && state.m0.count != 1;
    const auto overwrites_source = [&](const PendingEvent &event) {
      if (!is_xcnt_vmem_event(event) ||
          !first_dependency_intersection(event, inst, du, WaitcheckAccessKind::Def, arch, state.m0,
                                         state.vgpr_msb)) {
        return false;
      }
      if (masked_load || event.guaranteed_replay_sources) {
        const RegisterSet &sources =
            event.guaranteed_replay_sources
                ? guaranteed_replay_sources_[event.guaranteed_replay_sources - 1]
                : event.regs;
        if (masked_load) {
          if (!state.m0.count) {
            return false;
          }
          for (uint32_t mask : state.m0.values()) {
            const auto selected = inst_def_use_for_waitcheck(inst, state.vgpr_msb, arch,
                                                             wavefront_size_, {{mask}, 1});
            if (!sources.intersects(selected.defs)) {
              return false;
            }
          }
        } else if (!sources.intersects(du.defs)) {
          return false;
        }
      }
      if (!inst.mnemonic().starts_with("flat_")) {
        return true;
      }
      // An LDS result cannot order earlier VMEM translations. A proven scratch
      // load uses VMEM; private returning atomics additionally require a dword.
      for (int i = 0; i < inst.num_dst_operands(); ++i) {
        const auto reg = inst.dst_operand(i)->to_register_ref();
        if (reg && reg->cls == RegClass::VGPR) {
          return (!single_access || reg->width == 1) && cdna5_flat_uses_scratch(inst, state);
        }
      }
      return false;
    };
    std::optional<uint32_t> required_count;
    for (const PendingEvent &event : state.pending[idx]) {
      if (!overwrites_source(event) || event.may_skip_replay_sources ||
          (single_access && !event.present_on_all_paths)) {
        continue;
      }
      required_count = required_count ? std::min(*required_count, event.min_younger)
                                      : std::optional<uint32_t>(event.min_younger);
    }
    if (required_count) {
      apply_xcnt_group_wait(state, *required_count);
    }
    // A conditional witness cannot retire unrelated translations on the
    // alternate path, but whenever the witness exists its own source is safe.
    if (single_access || has_multiple_vgpr_allocations()) {
      std::erase_if(state.pending[idx], overwrites_source);
    }
  }

  [[nodiscard]] static std::string reg_name(RegisterRef ref) {
    const char *prefix = "?";
    switch (ref.cls) {
    case RegClass::SGPR:
      prefix = "s";
      break;
    case RegClass::VGPR:
      prefix = "v";
      break;
    case RegClass::ACC_VGPR:
      prefix = "acc";
      break;
    case RegClass::FLAT_SCRATCH:
      return ref.index == 1 ? "flat_scratch_hi" : "flat_scratch";
    case RegClass::EXEC:
      return ref.index == 1 ? "exec_hi" : "exec";
    case RegClass::VCC:
      return ref.index == 1 ? "vcc_hi" : "vcc";
    case RegClass::SCC:
      return "scc";
    case RegClass::PC:
      return "memory operation";
    default:
      break;
    }
    if (ref.width <= 1) {
      return std::string(prefix) + std::to_string(ref.index);
    }
    return std::string(prefix) + "[" + std::to_string(ref.index) + ":" +
           std::to_string(ref.index + ref.width - 1) + "]";
  }

  static bool has_guarded_matrix_input(const Instruction &inst, rocjitsu::IsaFamily arch) {
    // CDNA3 software pipelines can unpack the buffer result before MFMA.
    return (inst.flags() & MATRIX_REGISTER_ACCESSES) ||
           (arch == rocjitsu::IsaFamily::Cdna3 && inst.mnemonic() == "v_perm_b32");
  }

  // Scalar guards can control younger buffer loads, their matrix input
  // preparation, or an accumulator write.
  std::optional<bool> guarded_load_witness(const PendingEvent &event, const Instruction &inst,
                                           uint64_t offset, rocjitsu::IsaFamily arch,
                                           std::optional<WaitRange> field = {}) {
    if (event.counter != WaitCounterKind::Load) {
      return true;
    }
    auto query = [&](bool younger, std::optional<MaskedSccPredicate> mask,
                     std::optional<LoopParity> parity) {
      return has_cfg_path_with_event_pending(event, offset, arch, false, false, 0, field, {}, false,
                                             younger, mask, parity);
    };
    if (has_guarded_matrix_input(inst, arch)) {
      auto witness = query(true, {}, {});
      if (witness != false && arch == rocjitsu::IsaFamily::Cdna3) {
        if (const auto pair = loop_parity()) {
          const auto other = query(false, {}, pair);
          if (other != true) {
            return other;
          }
        }
      }
      return witness;
    }
    if (inst.mnemonic().starts_with("v_accvgpr_write")) {
      index_masked_predicates();
      if (repeated_masked_predicate_) {
        return query(false, repeated_masked_predicate_, {});
      }
    }
    return true;
  }

  // The merged age is a lower bound. Establish the first count that can
  // leave this producer live at this consumer before comparing other uses.
  void refine_masked_count(const PendingEvent &event, const Instruction &inst, RegisterRef reg,
                           uint64_t consumer, rocjitsu::IsaFamily arch, uint32_t &count,
                           std::optional<WaitRange> field = {}) {
    const bool requires_lane = access_requires_active_lane(inst, reg);
    const bool repeated_valu = cfg_has_repeated_exec_filter_ &&
                               event.counter == WaitCounterKind::VaVdst &&
                               event.kind == WaitEventKind::ValuCore && requires_lane;
    const bool nested_vm = event.counter == WaitCounterKind::VmVsrc &&
                           !cfg_has_unknown_successor_ && source_save_destinations_.count() >= 2;
    const bool load_overwrite = event.counter == WaitCounterKind::Load &&
                                event.kind == WaitEventKind::VmemNoSamplerLoad &&
                                !event.present_on_all_paths && !cfg_has_unknown_successor_ &&
                                requires_lane && is_constant_vgpr_overwrite(inst, reg);
    if (!repeated_valu && !nested_vm && !load_overwrite) {
      return;
    }
    const auto no_wait = *counter_no_wait_value(arch, event.counter).value();
    // An inactive arm can lower the merged age. Only refine a conditional
    // load if an active overwrite survives omission of the measured field.
    if (load_overwrite && field &&
        has_cfg_path_with_event_pending(event, consumer, arch, false, true, 0,
                                        WaitRange{field->first, field->last, no_wait}) != true) {
      return;
    }
    for (uint32_t next = count + 1; next < no_wait; ++next) {
      if (field) {
        field->count = next;
      }
      const auto pending = has_cfg_path_with_event_pending(event, consumer, arch, false,
                                                           requires_lane, field ? 0 : next, field);
      if (pending != false) {
        break;
      }
      count = next;
    }
  }

  bool refine_guarded_load_count(const PendingWaitGroup &group, rocjitsu::IsaFamily arch,
                                 CounterParityRequirement &candidate) {
    const auto &event = candidate.event;
    const auto &inst = *candidate.consumer;
    const auto encoded = group.emitted_counts[counter_index(event.counter)];
    if (encoded && group.cfg_block) {
      refine_masked_count(
          event, inst, candidate.reg, candidate.consumer_section_offset, arch,
          candidate.required_count,
          WaitRange{group.section_offset, group.last_wait_section_offset, 0, encoded});
    }
    if (!encoded || !group.cfg_block || event.counter != WaitCounterKind::Load ||
        (!has_guarded_matrix_input(inst, arch) &&
         !inst.mnemonic().starts_with("v_accvgpr_write"))) {
      return true;
    }
    const auto no_wait = *counter_no_wait_value(arch, event.counter).value();
    auto pending = [&](uint32_t count) {
      return guarded_load_witness(
          event, inst, candidate.consumer_section_offset, arch,
          WaitRange{group.section_offset, group.last_wait_section_offset, count, encoded});
    };
    uint32_t safe = candidate.required_count;
    if (safe >= no_wait) {
      return false;
    }
    auto first = pending(safe + 1);
    if (first != false) {
      candidate.witness_unknown |= !first.has_value();
      return true;
    }
    ++safe;
    if (safe == no_wait) {
      return false;
    }
    candidate.required_count = safe;
    auto last = pending(no_wait);
    if (last == false) {
      return false;
    }
    if (!last) {
      candidate.witness_unknown = true;
      return true;
    }
    uint32_t upper = no_wait;
    while (safe + 1 < upper) {
      const uint32_t middle = safe + (upper - safe) / 2;
      const auto reaches = pending(middle);
      if (!reaches) {
        candidate.witness_unknown = true;
        return true;
      }
      if (*reaches) {
        upper = middle;
      } else {
        safe = middle;
      }
    }
    candidate.required_count = safe;
    return true;
  }

  void emit_diagnostic(const Instruction &inst, const PendingEvent &event, RegisterRef reg,
                       WaitcheckAccessKind access, uint32_t required_count, uint64_t section_offset,
                       uint64_t file_offset, rocjitsu::IsaFamily arch) {
    if (!should_emit_cfg_diagnostic(event, inst, reg, access, section_offset, arch)) {
      return;
    }
    if (reg.cls == RegClass::VGPR && gfx11_flat_wait_covers(event, section_offset, arch)) {
      return;
    }
    if (guarded_load_witness(event, inst, section_offset, arch) == false) {
      return;
    }
    // An outstanding dedicated VMEM producer can be older than the merged
    // queue state shows. Use the same loop proof to refine a wait inserted
    // immediately before this matrix operand is read.
    if (required_count == 0 && (inst.flags() & MATRIX_REGISTER_ACCESSES) &&
        arch == rocjitsu::IsaFamily::Cdna3 && event.counter == WaitCounterKind::Load &&
        event.kind == WaitEventKind::VmemNoSamplerLoad && !cfg_has_unknown_successor_ &&
        has_cfg_path_with_event_pending(event, section_offset, arch, /*before_target=*/true,
                                        /*requires_active_lane=*/false, /*minimum_younger=*/1, {},
                                        {}, /*scalar_full_drains_only=*/false,
                                        /*track_younger_predicates=*/true) == false) {
      required_count = 1;
    }

    refine_masked_count(event, inst, reg, section_offset, arch, required_count);

    WaitcheckDiagnostic diag;
    diag.kind = WaitcheckDiagnosticKind::WaitCounter;
    diag.counter = event.counter;
    diag.access = access;
    diag.reg = reg;
    diag.section_name = event.section_name;
    diag.section_offset = section_offset;
    diag.file_offset = file_offset;
    diag.instruction = inst.disassemble();
    diag.producer_section_offset = event.section_offset;
    diag.producer_file_offset = event.file_offset;
    diag.producer_instruction = event.instruction;
    diag.required_count = required_count;

    std::ostringstream msg;
    msg << "missing " << wait_expression(event.counter, required_count, arch).value() << " before ";
    if (access == WaitcheckAccessKind::MemoryOrder) {
      msg << "memory operation";
    } else if (access == WaitcheckAccessKind::ProgramEnd) {
      msg << "program end";
    } else {
      msg << (access == WaitcheckAccessKind::Use ? "use" : "def") << " of " << reg_name(reg);
    }
    diag.message = msg.str();
    record_diagnostic(std::move(diag));
  }

  void emit_sgpr_hazard_diagnostic(const Instruction &inst, const SgprHazardProducer *producer,
                                   RegisterRef reg, std::string_view depctr_field,
                                   uint64_t section_offset, uint64_t file_offset,
                                   WaitcheckAccessKind access = WaitcheckAccessKind::Use) {
    WaitcheckDiagnostic diag;
    diag.kind = WaitcheckDiagnosticKind::SgprDepctr;
    diag.counter = WaitCounterKind::Depctr;
    diag.access = access;
    diag.reg = reg;
    diag.section_offset = section_offset;
    diag.file_offset = file_offset;
    diag.instruction = inst.disassemble();
    diag.required_count = 0;
    if (producer) {
      diag.section_name = producer->section_name;
      diag.producer_section_offset = producer->section_offset;
      diag.producer_file_offset = producer->file_offset;
      diag.producer_instruction = producer->instruction;
    }

    std::ostringstream msg;
    msg << "missing s_wait_alu " << depctr_field << "(0) before ";
    if (access == WaitcheckAccessKind::ControlTransfer) {
      msg << "control transfer with outstanding " << reg_name(reg);
    } else {
      msg << "use of " << reg_name(reg);
    }
    diag.message = msg.str();
    record_diagnostic(std::move(diag));
  }

  void emit_async_barrier_pipe_diagnostic(const Instruction &inst,
                                          const SgprHazardProducer &barrier,
                                          bool missing_after_barrier, uint64_t section_offset,
                                          uint64_t file_offset) {
    WaitcheckDiagnostic diag;
    diag.kind = missing_after_barrier ? WaitcheckDiagnosticKind::AsyncBarrierPostWait
                                      : WaitcheckDiagnosticKind::AsyncBarrierPreWait;
    diag.counter = WaitCounterKind::VmVsrc;
    diag.access = WaitcheckAccessKind::MemoryOrder;
    diag.reg = RegisterRef{RegClass::PC, 0, 1};
    diag.section_name = barrier.section_name;
    diag.section_offset = section_offset;
    diag.file_offset = file_offset;
    diag.instruction = inst.disassemble();
    diag.producer_section_offset = barrier.section_offset;
    diag.producer_file_offset = barrier.file_offset;
    diag.producer_instruction = barrier.instruction;
    diag.required_count = 0;
    diag.message = std::string("missing s_wait_alu depctr_vm_vsrc(0) immediately ") +
                   (missing_after_barrier ? "after" : "before") +
                   " ds_atomic_async_barrier_arrive_b64";
    record_diagnostic(std::move(diag));
  }

  void emit_va_vdst_hazard_diagnostic(const Instruction &inst, const VaVdstHazard &hazard,
                                      RegisterRef reg, uint32_t encoded_wait,
                                      uint32_t required_wait, uint64_t section_offset,
                                      uint64_t file_offset) {
    WaitcheckDiagnostic diag;
    diag.kind = WaitcheckDiagnosticKind::VaVdst;
    diag.counter = WaitCounterKind::VaVdst;
    diag.access = WaitcheckAccessKind::Def;
    diag.reg = reg;
    diag.section_name = hazard.producer.section_name;
    diag.section_offset = section_offset;
    diag.file_offset = file_offset;
    diag.instruction = inst.disassemble();
    diag.producer_section_offset = hazard.producer.section_offset;
    diag.producer_file_offset = hazard.producer.file_offset;
    diag.producer_instruction = hazard.producer.instruction;
    diag.required_count = required_wait;

    std::ostringstream msg;
    msg << "missing wait_va_vdst <= " << required_wait << " before def of " << reg_name(reg)
        << " (encoded wait_va_vdst=" << encoded_wait << ")";
    diag.message = msg.str();
    record_diagnostic(std::move(diag));
  }

  void check_va_vdst_hazard(const VaVdstHazardState &state, const Instruction &inst,
                            const InstDefUse &du, uint64_t section_offset, uint64_t file_offset) {
    const auto encoded_wait = dsdir_wait_va_vdst(inst);
    if (!encoded_wait) {
      return;
    }

    bool emitted = false;
    du.defs.for_each([&](RegisterRef ref) {
      if (emitted || ref.cls != RegClass::VGPR || ref.index >= REGISTER_SET_MAX_VGPRS) {
        return;
      }
      const auto [hazard, required_wait] = state.requirement(ref.index);
      if (!hazard || *encoded_wait <= required_wait) {
        return;
      }

      emit_va_vdst_hazard_diagnostic(inst, *hazard, ref, *encoded_wait, required_wait,
                                     section_offset, file_offset);
      emitted = true;
    });
  }

  uint8_t trans_operand_bytes(const Instruction &inst, RegisterRef word, bool read,
                              const VgprMsbState &banks, rocjitsu::IsaFamily arch) const {
    uint8_t bytes = 0;
    for (int i = 0; i < (read ? inst.num_src_operands() : inst.num_dst_operands()); ++i) {
      const auto *op = read ? inst.src_operand(i) : inst.dst_operand(i);
      if (!op || (read && !inst.tracks_explicit_source(i))) {
        continue;
      }
      const auto ref = op->to_register_ref();
      if (!ref || ref->cls != RegClass::VGPR ||
          (read ? !source_operand_contains(inst, *op, word, banks, arch)
                : word.index < ref->index || word.index >= ref->index + ref->width)) {
        continue;
      }
      bytes |= amdgpu::valu_operand_bytes(inst, *op, i);
    }
    if (bytes) {
      return bytes;
    }
    // A direct true16 VALU preserves the unwritten destination half for
    // liveness. Only its source operands (including tied accumulators) read
    // VGPR data for the TRANS hazard. DPP can also read an old destination.
    if (read && (inst.flags() & DIRECT_REGISTER_ACCESSES)) {
      const auto *dst = inst.dst_operand(0);
      const auto ref = dst && dst->size_bits() == 16 ? dst->to_register_ref() : std::nullopt;
      if (ref && half_destination(*ref, *dst, banks, arch) == word) {
        amdgpu::RegisterModifiers modifiers;
        inst.amdgpu_register_modifiers(modifiers);
        if (!modifiers.dpp && !modifiers.dpp8 && !modifiers.sdwa) {
          return 0;
        }
      }
    }
    return 0xf;
  }

  [[nodiscard]] std::optional<CounterParityRequirement>
  trans_result_requirement(const PendingState &state, const Instruction &consumer,
                           const InstDefUse &du, rocjitsu::IsaFamily arch, uint64_t section_offset,
                           uint64_t file_offset, const PendingWaitGroup *omitted = nullptr) {
    if (state.trans_result_hazards.empty() || !is_vector_alu(consumer) ||
        (state.exec_empty &&
         !expert_valu_issues_without_active_lanes(consumer, du.defs, arch, wavefront_size_))) {
      return std::nullopt;
    }
    const bool partial = arch == rocjitsu::IsaFamily::Cdna5;
    const auto access = partial ? WaitcheckAccessKind::Def : WaitcheckAccessKind::Use;
    for (const auto &[key, hazard] : state.trans_result_hazards) {
      const auto &[word_half, producer] = key;
      const RegisterRef reg{RegClass::VGPR, static_cast<uint16_t>(word_half / 2), 1};
      const uint8_t half = word_half % 2 ? 0xc : 0x3;
      if (partial) {
        if (!du.defs.contains(reg) || cdna5::true16_destination_bytes(consumer) != (half ^ 0xf)) {
          continue;
        }
      } else if (!du.uses.contains(reg) ||
                 !(trans_operand_bytes(consumer, reg, true, state.vgpr_msb, arch) & half)) {
        continue;
      }
      PendingEvent event;
      event.counter = WaitCounterKind::VaVdst;
      event.partial_trans_write = partial;
      event.section_name = producer.section_name;
      event.section_offset = producer.section_offset;
      event.file_offset = producer.file_offset;
      event.instruction = producer.instruction;
      // An issued wave32 TRANS proves nonempty EXEC, even when the
      // dispatch prefix is too large to replay. Test the short window with
      // otherwise unconstrained inputs before searching from the entry.
      if (arch == rocjitsu::IsaFamily::Rdna3 && !omitted && wavefront_size_ == 32 &&
          !cfg_has_unknown_successor_ && access_requires_active_lane(consumer, reg) &&
          has_cfg_path_with_event_pending(event, section_offset, arch, false, true, 0, {}, {},
                                          false, false, {}, {}, access, 0u) == false) {
        continue;
      }
      // Reject only this producer. Another arm or another operand can
      // still require a full drain at the same instruction.
      if (omitted) {
        const WaitRange range{omitted->section_offset, omitted->last_wait_section_offset,
                              *counter_no_wait_value(arch, event.counter).value()};
        if (has_cfg_path_with_event_pending(
                event, section_offset, arch, false, access_requires_active_lane(consumer, reg), 0,
                range, guarded_lane_operand(event, consumer, reg, access, arch), false, false, {},
                {}, access) == false) {
          continue;
        }
      } else if (!should_emit_cfg_diagnostic(event, consumer, reg, access, section_offset, arch)) {
        continue;
      }
      return CounterParityRequirement{std::move(event), reg,        access, 0, &consumer,
                                      section_offset,   file_offset};
    }
    return std::nullopt;
  }

  static bool export_issues_without_active_lanes(const Instruction &inst) {
    amdgpu::RegisterModifiers modifiers;
    inst.amdgpu_register_modifiers(modifiers);
    const auto &output = modifiers.shader_export;
    return output &&
           (output->done || output->target == amdgpu::ShaderExportOperands::kFirstPosition);
  }

  void advance_trans_result_hazards(PendingState &state, const Instruction &inst,
                                    const InstDefUse &du, rocjitsu::IsaFamily arch) const {
    auto &hazards = state.trans_result_hazards;
    if (hazards.empty()) {
      return;
    }
    const bool flat = inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Flat;
    if (arch == rocjitsu::IsaFamily::Rdna3 &&
        (flat || inst.amdgpu_operation() == amdgpu::Operation::EXP)) {
      // Neither a modeled VM event nor a pending TRANS proves that the
      // physical VM queue still forces issue with an effectively empty EXEC.
      if (flat && !gfx11_flat_result_allocated(inst, arch)) {
        return;
      }
      const bool guaranteed =
          state.exec_nonzero || (!flat && export_issues_without_active_lanes(inst));
      std::erase_if(hazards, [&](const auto &entry) {
        return guaranteed || entry.second.implies_active_exec;
      });
      return;
    }
    if (arch == rocjitsu::IsaFamily::Rdna3 && is_va_vdst_expiring_instruction(inst.mnemonic())) {
      hazards.clear();
      return;
    }
    if (!(inst.flags() & VALU)) {
      return;
    }
    const bool guaranteed =
        state.exec_nonzero || state.expert_exec_nonzero ||
        expert_valu_issues_without_active_lanes(inst, du.defs, arch, wavefront_size_);
    const bool trans = arch == rocjitsu::IsaFamily::Rdna3 && inst.is_transcendental();
    for (auto it = hazards.begin(); it != hazards.end();) {
      auto &hazard = it->second;
      // A live result proves EXEC was nonempty at issue. Once that proof
      // is lost, retain the younger window if this VALU could be skipped.
      if (!guaranteed && !hazard.implies_active_exec) {
        ++it;
        continue;
      }
      if (trans) {
        hazard.slots_after_trans = std::exchange(hazard.slots, 0);
      }
      if (hazard.slots) {
        --hazard.slots;
      }
      if (hazard.slots_after_trans) {
        --hazard.slots_after_trans;
      }
      if (!hazard.slots && !hazard.slots_after_trans) {
        it = hazards.erase(it);
      } else {
        ++it;
      }
    }
  }

  void update_trans_exec_mask(PendingState &state, const Instruction &inst, const RegisterSet &defs,
                              bool writes_exec, bool rdna3_wave32, uint32_t allocated_sgprs) const {
    const auto name = inst.mnemonic();
    const bool unknown = (inst.flags() & (INDIRECT_CALL | INDIRECT_BRANCH)) ||
                         name.starts_with("s_call") || name.starts_with("s_rfe") ||
                         name.starts_with("s_movrel");
    auto &copy = state.trans_exec_copy;
    if (rdna3_wave32 &&
        (unknown || defs.intersects({RegClass::SGPR, 0, amdgpu::kVccSelectorFirst}))) {
      if (copy && (unknown || defs.contains({RegClass::SGPR, *copy, 1}))) {
        copy.reset();
      }
      for (auto &[key, hazard] : state.trans_result_hazards) {
        auto &mask = hazard.nonzero_if_exec_empty;
        if (mask && (unknown || defs.contains({RegClass::SGPR, *mask, 1}))) {
          mask.reset();
        }
      }
    }
    const bool save_copy = rdna3_wave32 && name == "s_mov_b32" &&
                           low_selector(inst.src_operand(0), amdgpu::kExecSelectorFirst);
    if (!writes_exec && !save_copy) {
      return;
    }

    // A live TRANS proves its issuing mask A was nonempty. AND_SAVEEXEC
    // saves A, and XOR with B leaves (A ^ B) | B = A | B. In both cases
    // an OR with the unchanged SGPR proves the following VALUs can issue.
    const bool preserves = preserves_exec_lanes(inst);
    const Operand *operand = nullptr;
    if (save_copy || (rdna3_wave32 && name == "s_and_saveexec_b32")) {
      operand = inst.dst_operand(0);
    } else if (rdna3_wave32 && (name == "s_xor_b32" || name == "s_or_b32") &&
               low_selector(inst.dst_operand(0), amdgpu::kExecSelectorFirst)) {
      for (int i = 0; i < 2; ++i) {
        if (low_selector(inst.src_operand(i), amdgpu::kExecSelectorFirst)) {
          operand = inst.src_operand(1 - i);
        }
      }
    }
    const auto reg = operand ? operand->to_register_ref() : std::nullopt;
    const auto ds = counter_index(WaitCounterKind::Ds);
    // Result-producing SMEM retains its destination in the DS queue.
    // Unrelated writes and counter-only events cannot overwrite either mask.
    std::optional<uint16_t> mask;
    if (reg && reg->cls == RegClass::SGPR && reg->width == 1 &&
        reg->index < std::min(allocated_sgprs, amdgpu::kVccSelectorFirst) &&
        std::ranges::none_of(state.pending[ds], [&](const PendingEvent &event) {
          return event.check_uses && (event.regs.none() || event.regs.contains(*reg) ||
                                      event.regs.contains({RegClass::EXEC, 0, 1}));
        })) {
      mask = reg->index;
    }
    if (!writes_exec) {
      if (mask) {
        copy = mask;
      }
      return;
    }
    // CMPX can empty EXEC. An unchanged copy, even one saved before the
    // TRANS, supplies the same nonzero lane guarantee as AND_SAVEEXEC.
    if (name.starts_with("v_cmpx_")) {
      mask = copy;
    }
    copy.reset();
    for (auto &[key, hazard] : state.trans_result_hazards) {
      const bool restored = preserves && mask && mask == hazard.nonzero_if_exec_empty;
      hazard.nonzero_if_exec_empty = !preserves && hazard.implies_active_exec ? mask : std::nullopt;
      hazard.implies_active_exec = restored || (preserves && hazard.implies_active_exec);
    }
  }

  static void age_va_vdst_hazards(VaVdstHazardState &state, bool trans_seen) {
    constexpr uint8_t kNoHazardWaitStates = 15;
    for (auto it = state.hazards.begin(); it != state.hazards.end();) {
      if (++it->second.age >= kNoHazardWaitStates) {
        it = state.hazards.erase(it);
      } else {
        ++it;
      }
    }
    if (!trans_seen) {
      return;
    }
    // All surviving paths have now issued a TRANS, with their actual ages.
    for (auto it = state.hazards.begin(); it != state.hazards.end();) {
      if (it->first.second) {
        ++it;
        continue;
      }
      auto node = state.hazards.extract(it++);
      state.merge_hazard({node.key().first, true}, node.mapped());
    }
  }

  static void clear_va_vdst_hazards(VaVdstHazardState &state) { state.hazards.clear(); }

  static void set_va_vdst_hazard_for_regs(VaVdstHazardState &state, const RegisterSet &regs,
                                          bool trans_seen, const SgprHazardProducer &producer) {
    regs.for_each([&](RegisterRef ref) {
      if (ref.cls != RegClass::VGPR || ref.index >= REGISTER_SET_MAX_VGPRS) {
        return;
      }
      state.hazards.erase({ref.index, !trans_seen});
      state.hazards.insert_or_assign({ref.index, trans_seen}, VaVdstHazard{0, producer});
    });
  }

  static void update_va_vdst_hazards(VaVdstHazardState &state, const Instruction &inst,
                                     const InstDefUse &du, const std::string &section_name,
                                     uint64_t section_offset, uint64_t file_offset) {
    if (is_va_vdst_expiring_instruction(inst.mnemonic())) {
      clear_va_vdst_hazards(state);
      return;
    }
    if (!is_vector_alu(inst)) {
      return;
    }

    const bool trans_seen = is_trans_valu(inst);
    age_va_vdst_hazards(state, trans_seen);

    const SgprHazardProducer producer{section_name, section_offset, file_offset,
                                      inst.disassemble()};
    set_va_vdst_hazard_for_regs(state, du.uses, trans_seen, producer);
    set_va_vdst_hazard_for_regs(state, du.defs, trans_seen, producer);
  }

  using Reachability = std::vector<uint8_t>;
  using SharedReachability = std::shared_ptr<const Reachability>;

  template <typename Cache>
  [[nodiscard]] SharedReachability
  cache_reachability(Cache &cache, const std::vector<size_t> &roots, Reachability reachable) {
    const size_t bytes =
        reachable.size() * sizeof(Reachability::value_type) + roots.size() * sizeof(size_t);
    auto result = std::make_shared<const Reachability>(std::move(reachable));
    if (bytes <= options_.max_reachability_cache_bytes -
                     std::min(reachability_cache_bytes_, options_.max_reachability_cache_bytes)) {
      reachability_cache_bytes_ += bytes;
      cache.emplace(roots, result);
    }
    return result;
  }

  // A physical instruction may occur in many expanded call contexts. A
  // multi-source search computes the union of their reachability in one walk.
  [[nodiscard]] SharedReachability reachable_blocks(const std::vector<size_t> &roots,
                                                    bool forward) {
    auto &cache = forward ? forward_reachability_cache_ : reverse_reachability_cache_;
    if (auto cached = cache.find(roots); cached != cache.end()) {
      return cached->second;
    }
    Reachability reachable(cfg_views_.size());
    std::vector<size_t> worklist(roots);
    for (size_t root : roots) {
      reachable[root] = 1;
    }
    while (!worklist.empty()) {
      const size_t block = worklist.back();
      worklist.pop_back();
      const auto &edges = forward ? cfg_views_[block].successors : cfg_views_[block].predecessors;
      for (size_t next : edges) {
        if (reachable[next] == 0) {
          reachable[next] = 1;
          worklist.push_back(next);
        }
      }
    }
    return cache_reachability(cache, roots, std::move(reachable));
  }

  [[nodiscard]] std::vector<size_t> cfg_block_indices_containing(uint64_t section_offset) const {
    std::vector<size_t> result;
    for (size_t i = 0; i < cfg_views_.size(); ++i) {
      const BasicBlock *block = cfg_views_[i].block;
      if (block != nullptr && section_offset >= block->start_offset() &&
          section_offset < block->end_offset()) {
        result.push_back(i);
      }
    }
    return result;
  }

#include "rocjitsu/code/analysis/waitcheck/path_replay.inc"

  [[nodiscard]] static bool instruction_uses_special(const Instruction &inst, RegisterRef ref) {
    if (ref.cls != RegClass::SCC) {
      return false;
    }

    const std::string_view mnemonic = inst.mnemonic();
    return mnemonic == "s_cselect_b32" || mnemonic == "s_cselect_b64" ||
           mnemonic == "s_cbranch_scc0" || mnemonic == "s_cbranch_scc1" ||
           mnemonic == "s_addc_u32" || mnemonic == "s_subb_u32";
  }

  [[nodiscard]] static bool instruction_defines_special(const Instruction &inst, RegisterRef ref) {
    if (ref.cls != RegClass::SCC) {
      return false;
    }

    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const auto *operand = inst.dst_operand(i);
      if (operand && operand->to_special_reg_class() == ref.cls) {
        return true;
      }
    }
    const std::string_view mnemonic = inst.mnemonic();
    return mnemonic == "s_barrier_signal_isfirst" || starts_with(mnemonic, "s_cmp_") ||
           starts_with(mnemonic, "s_bitcmp") || starts_with(mnemonic, "s_addk_co_") ||
           starts_with(mnemonic, "s_add_co_") || starts_with(mnemonic, "s_sub_co_") ||
           starts_with(mnemonic, "s_addc_") || starts_with(mnemonic, "s_subb_");
  }

  // Loop backedges may lose an induction variable's precise value after the
  // load has already drained. Recheck MOVREL on the incoming edges on which
  // this specific load is still pending. Unknown offsets retain all aliases.
  bool relative_load_disjoint_on_incoming_edges(const PendingEvent &event,
                                                const Instruction &consumer,
                                                rocjitsu::IsaFamily arch) {
    if (!current_cfg_view_index_ || cfg_outputs_.empty() || current_function_entry_.has_value() ||
        !relative_entry_proven_) {
      return false;
    }
    const auto &block = cfg_views_[*current_cfg_view_index_];
    if (block.predecessors.size() < 2 || block.predecessors.size() > 8 ||
        block.instructions.size() > 256 ||
        (event.section_offset >= block.block->start_offset() &&
         event.section_offset < block.block->end_offset())) {
      return false;
    }
    const auto position =
        std::ranges::find(block.instructions, &consumer, &CfgInstructionView::instruction);
    if (position == block.instructions.end()) {
      return false;
    }

    bool reached = false;
    for (const auto predecessor : block.predecessors) {
      const auto &output = cfg_outputs_[predecessor];
      const auto &pending = output.pending[counter_index(event.counter)];
      if (!std::ranges::any_of(pending, [&](const PendingEvent &candidate) {
            return same_event_identity(candidate, event);
          })) {
        continue;
      }
      reached = true;
      PendingState incoming = output;
      for (auto it = block.instructions.begin(); it != position; ++it) {
        analyze_instruction(incoming, *it->instruction, event.section_name, it->section_offset,
                            it->section_offset, arch, false);
      }
      if (incoming.m0.count == 0) {
        return false;
      }
      const auto operands = inst_def_use_for_waitcheck(
          consumer, incoming.vgpr_msb, arch, wavefront_size_, incoming.m0, incoming.gpr_index);
      if ((event.check_uses &&
           first_dependency_intersection(event, consumer, operands, WaitcheckAccessKind::Use, arch,
                                         incoming.m0, incoming.vgpr_msb)) ||
          (event.check_defs &&
           first_dependency_intersection(event, consumer, operands, WaitcheckAccessKind::Def, arch,
                                         incoming.m0, incoming.vgpr_msb))) {
        return false;
      }
    }
    return reached;
  }

  // Track one arbitrary issuing lane. A bitwise full-width operation applies
  // to either half of a wave64. Any partial SGPR write invalidates its pair.
  struct LaneFacts {
    static constexpr unsigned exec = 128;
    std::array<std::optional<bool>, exec + 1> bits{};
    unsigned younger_flat = 0; // Guaranteed later GFX11 DS FIFO credits.
    bool operator==(const LaneFacts &) const = default;
    void join(const LaneFacts &other) {
      younger_flat = std::min(younger_flat, other.younger_flat);
      for (size_t i = 0; i != bits.size(); ++i) {
        if (bits[i] != other.bits[i]) {
          bits[i].reset();
        }
      }
    }
  };

  std::optional<unsigned> lane_mask_register(const Operand &operand) const {
    const auto ref = operand.to_register_ref();
    if (operand.size_bits() != static_cast<int>(wavefront_size_)) {
      return std::nullopt;
    }
    if (low_selector(&operand, amdgpu::kExecSelectorFirst)) {
      return LaneFacts::exec;
    }
    if (!ref) {
      return std::nullopt;
    }
    if (ref->cls != RegClass::SGPR || ref->width != wavefront_size_ / 32 ||
        (ref->width == 2 && (ref->index & 1)) || !current_kernel_ ||
        ref->index + ref->width > current_kernel_->min_sgprs || ref->index >= 128) {
      return std::nullopt;
    }
    return ref->index;
  }

  void update_lane_facts(LaneFacts &state, const Instruction &inst, const InstDefUse &du) {
    const auto input = [&](unsigned n) -> std::optional<bool> {
      const auto &op = *inst.src_operand(n);
      if (const auto pair = lane_mask_register(op)) {
        return state.bits[*pair];
      }
      if (const auto value = op.const_value()) {
        if (*value == 0) {
          return false;
        }
        if (static_cast<int64_t>(*value) == -1) {
          return true;
        }
      }
      return std::nullopt;
    };
    const auto neg = [](std::optional<bool> a) -> std::optional<bool> {
      return a ? std::optional{!*a} : std::nullopt;
    };
    const auto both = [](std::optional<bool> a, std::optional<bool> b) -> std::optional<bool> {
      if (a == false || b == false) {
        return false;
      }
      return a && b ? std::optional{true} : std::nullopt;
    };
    const auto old_exec = state.bits[LaneFacts::exec];
    const auto a = inst.num_src_operands() ? input(0) : std::nullopt;
    const auto b = inst.num_src_operands() > 1 ? input(1) : std::nullopt;
    du.defs.for_each([&](const RegisterRef &ref) {
      if (ref.cls == RegClass::SGPR) {
        for (unsigned i = ref.index; i < ref.index + ref.width && i < 128; ++i) {
          state.bits[wavefront_size_ == 32 ? i : i & ~1u].reset();
        }
      } else if (ref.cls == RegClass::EXEC) {
        state.bits[LaneFacts::exec].reset();
      }
    });
    if (writes_exec_mask(inst) ||
        (inst.num_dst_operands() &&
         (low_selector(inst.dst_operand(0), amdgpu::kExecSelectorFirst) ||
          low_selector(inst.dst_operand(0), amdgpu::kExecSelectorLast)))) {
      state.bits[LaneFacts::exec].reset();
    }
    if (inst.mnemonic().starts_with("v_cmpx") && old_exec == false) {
      state.bits[LaneFacts::exec] = false;
    }
    if (!inst.num_dst_operands()) {
      return;
    }
    const auto name = inst.mnemonic();
    const auto dst = lane_mask_register(*inst.dst_operand(0));
    const auto op = name.substr(0, name.rfind('_'));

    if (op == "s_and_saveexec" && dst) {
      state.bits[*dst] = old_exec;
      state.bits[LaneFacts::exec] = both(old_exec, a);
    } else if (op == "s_or_saveexec" && dst) {
      state.bits[*dst] = old_exec;
      state.bits[LaneFacts::exec] = neg(both(neg(old_exec), neg(a)));
    } else if ((op == "s_and_not1_saveexec" || op == "s_andn2_saveexec") && dst) {
      state.bits[*dst] = old_exec;
      state.bits[LaneFacts::exec] = both(a, neg(old_exec));
    } else if (dst) {
      if (op == "s_mov") {
        state.bits[*dst] = a;
      } else if (op == "s_and") {
        state.bits[*dst] = both(a, b);
      } else if (op == "s_or") {
        state.bits[*dst] = neg(both(neg(a), neg(b)));
      } else if (op == "s_orn2" || op == "s_or_not1") {
        state.bits[*dst] = neg(both(neg(a), b));
      } else if (op == "s_andn2" || op == "s_and_not1") {
        state.bits[*dst] = both(a, neg(b));
      } else if (op == "s_xor" && a && b) {
        state.bits[*dst] = *a != *b;
      }
    }
  }

  struct LanePosition {
    size_t block;
    size_t index;
    auto operator<=>(const LanePosition &) const = default;
  };

  // Walk until a covering LGKM wait or program end. At joins discard
  // conflicting lane facts and take the lower queue age. A loop that repeats
  // the capture or producer, a call, or an unresolved exit invalidates the proof.
  bool excluded_copy_lanes(LanePosition start, LanePosition stop, LaneFacts initial,
                           std::optional<LanePosition> capture, unsigned saved,
                           const std::set<size_t> &reachable, rocjitsu::IsaFamily arch,
                           unsigned &budget) {
    std::map<LanePosition, LaneFacts> inputs;
    std::vector<std::pair<LanePosition, LaneFacts>> todo{{start, initial}};
    bool reached = false;
    const bool track_fifo = !capture && arch == rocjitsu::IsaFamily::Rdna3;
    while (!todo.empty()) {
      auto [pos, state] = todo.back();
      todo.pop_back();
      auto [it, first] = inputs.try_emplace(pos, state);
      if (!first) {
        state.join(it->second);
        if (state == it->second) {
          continue;
        }
        it->second = state;
      }
      const auto &block = cfg_views_[pos.block];
      for (size_t i = pos.index; i != block.instructions.size(); ++i) {
        if (!budget) {
          return false;
        }
        --budget;
        const auto &item = block.instructions[i];
        const auto &inst = *item.instruction;
        if (pos.block == stop.block && i == stop.index) {
          if (state.bits[LaneFacts::exec] != false) {
            return false;
          }
          reached = true;
          if (capture) {
            break;
          }
        }
        if (capture) {
          // A new invocation, call or overwrite would invalidate the saved bit.
          if (pos.block == capture->block && i == capture->index) {
            return false;
          }
          const auto du = inst_def_use_for_waitcheck(inst, {}, arch, wavefront_size_);
          if (du.defs.intersects({RegClass::SGPR, static_cast<uint16_t>(saved),
                                  static_cast<uint8_t>(wavefront_size_ / 32)})) {
            return false;
          }
        } else {
          const auto wait = cfg_counter_wait(pos.block, inst, WaitCounterKind::Ds, arch);
          if (is_program_end(inst.mnemonic()) || (wait && *wait <= state.younger_flat)) {
            break;
          }
          // A lane that issued the original FLAT proves a younger ordinary
          // FLAT issues even if other lanes or the VM queue are idle.
          const auto op = inst.mnemonic();
          if (track_fifo && !(pos.block == start.block && i == start.index) &&
              state.bits[LaneFacts::exec] == true && op == "flat_load_b32" &&
              inst.num_dst_operands() == 1 && inst.num_src_operands() && state.younger_flat < 15) {
            const auto allocated_vgpr = [&](const Operand &operand, unsigned width) {
              const auto ref = operand.to_register_ref();
              return ref && ref->cls == RegClass::VGPR && ref->width == width &&
                     ref->index + width <= current_kernel_->min_vgprs;
            };
            if (allocated_vgpr(*inst.dst_operand(0), 1) &&
                allocated_vgpr(*inst.src_operand(0), 2)) {
              ++state.younger_flat;
            }
          }
        }
        if ((inst.flags() & INDIRECT_CALL) || inst.mnemonic().starts_with("s_call") ||
            inst.mnemonic().starts_with("s_setpc") || inst.mnemonic().starts_with("s_swappc") ||
            inst.mnemonic().starts_with("s_rfe")) {
          return false;
        }
        update_lane_facts(state, inst, inst_def_use_for_waitcheck(inst, {}, arch, wavefront_size_));
        if (i + 1 != block.instructions.size()) {
          continue;
        }
        if (block.successors.empty()) {
          return false;
        }
        for (size_t next : block.successors) {
          // Before the producer only paths reaching it matter.
          if (capture && !reachable.contains(next)) {
            continue;
          }
          if ((capture && next == capture->block) || (!capture && next == start.block)) {
            return false;
          }
          todo.push_back({{next, 0}, state});
        }
      }
    }
    return reached || !capture;
  }

  static std::optional<bool> exec_branch_nonzero(const BasicBlock &pred, uint64_t dest) {
    const auto *branch = pred.terminator();
    if (!branch ||
        (branch->mnemonic() != "s_cbranch_execz" && branch->mnemonic() != "s_cbranch_execnz")) {
      return std::nullopt;
    }
    const auto delta = branch->branch_offset_bytes();
    if (!delta || *delta == 0) {
      return std::nullopt;
    }
    const auto taken = pred.end_offset() + *delta;
    const auto fallthrough = pred.end_offset();
    if (dest != taken && dest != fallthrough) {
      return std::nullopt;
    }
    return branch->mnemonic() == "s_cbranch_execz" ? dest == fallthrough : dest == taken;
  }

  // A nonempty GFX11 FLAT reserves an LGKM FIFO position even if all addresses
  // route to VMEM. Count only ordinary allocated loads and stores.
  bool gfx11_flat_credit(const Instruction &inst) const {
    const auto name = inst.mnemonic();
    if (inst.amdgpu_memory_addressing() != amdgpu::MemoryAddressing::Flat ||
        (!name.starts_with("flat_load_") && !name.starts_with("flat_store_"))) {
      return false;
    }
    const auto *issue = inst.amdgpu_memory_issue_info();
    amdgpu::RegisterModifiers mods;
    inst.amdgpu_register_modifiers(mods);
    if (!issue || !issue->exec_masked || !mods.flat_address || mods.flat_scalar_address) {
      return false;
    }
    const auto allocated = [&](const Operand *op) {
      const auto ref = op ? op->to_register_ref() : std::nullopt;
      return ref && ref->cls == RegClass::VGPR &&
             ref->index + ref->width <= current_kernel_->min_vgprs;
    };
    if (!allocated(mods.flat_address) || mods.flat_address->to_register_ref()->width != 2) {
      return false;
    }
    if (name.starts_with("flat_load_")) {
      return inst.num_dst_operands() == 1 && allocated(inst.dst_operand(0));
    }
    return inst.num_src_operands() >= 2 && allocated(inst.src_operand(1));
  }

  // Last location a pending result could reach in each CFG block. Starting
  // from issue lets all consumers of a shared helper reuse one bounded walk.
  using FlatPendingRanges = std::unordered_map<size_t, uint64_t>;

  std::optional<FlatPendingRanges> gfx11_pending_flat(uint64_t producer, rocjitsu::IsaFamily arch) {
    struct Cursor {
      LanePosition pos;
      LaneFacts facts;
      bool nonempty;
    };
    std::vector<Cursor> work;
    const auto blocks = cfg_block_indices_containing(producer);
    if (blocks.empty() || blocks.size() > 16) {
      return std::nullopt;
    }
    constexpr auto exec = LaneFacts::exec;
    constexpr auto ds = WaitCounterKind::Ds;
    const auto opaque_scalar = [](std::string_view name) {
      return name.starts_with("s_setreg") || name.starts_with("s_movrel") ||
             name.starts_with("s_swaprel");
    };
    for (size_t b : blocks) {
      const auto &items = cfg_views_[b].instructions;
      auto pos = std::ranges::lower_bound(items, producer, {}, &CfgInstructionView::section_offset);
      if (pos == items.end() || pos->section_offset != producer ||
          !gfx11_flat_credit(*pos->instruction)) {
        return std::nullopt;
      }
      // On the straight-line prefix with unchanged EXEC, a saved mask already
      // includes this lane. Avoid inferring bits from delayed scalar results.
      bool deferred = counter_has_event_kind(cfg_inputs_[b], ds, WaitEventKind::Smem) ||
                      counter_has_event_kind(cfg_inputs_[b], ds, WaitEventKind::SqMessage);
      LaneFacts seed;
      seed.bits[exec] = true;
      for (auto it = items.begin(); it != pos; ++it) {
        if (it->zero_wait_counters & (uint64_t{1} << counter_index(ds))) {
          deferred = false;
        }
        deferred |= it->issued_scalar_result_counters != 0;
        const Instruction &inst = *it->instruction;
        if (deferred || it->invalidates_exec || opaque_scalar(inst.mnemonic()) ||
            it->vector_skip != false) {
          seed = {};
          seed.bits[exec] = true;
        } else if (!path_scalar_defs_.at(&inst).empty()) {
          update_lane_facts(seed, inst,
                            inst_def_use_for_waitcheck(inst, {}, arch, wavefront_size_));
        }
      }
      if (deferred) {
        return std::nullopt;
      }
      work.push_back({{b, static_cast<size_t>(pos - items.begin()) + 1}, seed, true});
    }

    FlatPendingRanges pending;
    std::set<std::tuple<LanePosition, decltype(LaneFacts::bits), unsigned, bool>> seen;
    size_t budget = 200000;
    const auto max_age = maximum_dependency_wait(arch, ds).value();
    while (!work.empty()) {
      auto [pos, facts, nonempty] = work.back();
      work.pop_back();
      if (!seen.emplace(pos, facts.bits, facts.younger_flat, nonempty).second) {
        continue;
      }
      if (seen.size() + work.size() > 65536 || pending.size() > 4096) {
        return std::nullopt;
      }
      const auto &block = cfg_views_[pos.block];
      bool deferred = false;
      for (; pos.index < block.instructions.size(); ++pos.index) {
        if (!budget) {
          return std::nullopt;
        }
        --budget;
        const auto &view = block.instructions[pos.index];
        const Instruction &inst = *view.instruction;
        const auto name = inst.mnemonic();
        auto &last = pending[pos.block];
        last = std::max(last, view.section_offset);
        const auto wait =
            name == "s_waitcnt" ? cfg_counter_wait(pos.block, inst, ds, arch) : std::nullopt;
        if (is_program_end(name) || (wait && *wait <= facts.younger_flat)) {
          break;
        }
        if (view.section_offset == producer || view.vector_skip != false || opaque_scalar(name) ||
            name.starts_with("s_rfe") ||
            ((inst.flags() & INDIRECT_CALL || name.starts_with("s_call") ||
              name.starts_with("s_setpc") || name.starts_with("s_set_pc")) &&
             !view.enters_resolved_callee)) {
          return std::nullopt;
        }
        // After a delayed SGPR write, rely only on waits within this block.
        deferred |= view.issued_scalar_result_counters != 0;
        if (deferred) {
          continue;
        }
        if (nonempty && gfx11_flat_credit(inst) && facts.younger_flat < max_age) {
          ++facts.younger_flat;
        }
        if (view.invalidates_exec || !path_scalar_defs_.at(&inst).empty()) {
          update_lane_facts(facts, inst,
                            inst_def_use_for_waitcheck(inst, {}, arch, wavefront_size_));
          if (view.invalidates_exec) {
            // Keep the two possible values separate. Subsequent XOR and OR
            // of saved masks can then prove restoration on either arm.
            if (!facts.bits[exec].has_value()) {
              facts.bits[exec] = false;
              work.push_back({{pos.block, pos.index + 1}, facts, false});
              facts.bits[exec] = true;
            }
            nonempty = *facts.bits[exec];
          }
        }
      }
      if (pos.index != block.instructions.size()) {
        continue;
      }
      if (deferred || block.successors.empty()) {
        return std::nullopt;
      }
      for (size_t next : block.successors) {
        const auto edge = exec_branch_nonzero(*block.block, cfg_views_[next].block->start_offset());
        if (edge == false && nonempty) {
          continue;
        }
        work.push_back({{next, 0}, facts, nonempty || edge == true});
      }
    }
    return pending;
  }

  bool gfx11_flat_wait_covers(const PendingEvent &event, uint64_t offset,
                              rocjitsu::IsaFamily arch) {
    if ((arch != rocjitsu::IsaFamily::Rdna3 && arch != rocjitsu::IsaFamily::Rdna3_5) ||
        event.counter != WaitCounterKind::Ds || event.kind != WaitEventKind::FlatLoad ||
        !current_kernel_ || !current_cfg_view_index_ || wavefront_size_ != 32 ||
        cfg_has_unknown_successor_ || source_allocation_may_change_ || !cfg_has_exec_guards_ ||
        !has_gfx11_exec_masked_result(event)) {
      return false;
    }
    auto it = flat_pending_cache_.find(event.section_offset);
    if (it == flat_pending_cache_.end()) {
      if (flat_pending_cache_.size() >= 128) {
        return false;
      }
      it = flat_pending_cache_
               .emplace(event.section_offset, gfx11_pending_flat(event.section_offset, arch))
               .first;
    }
    if (!it->second) {
      return false;
    }
    const auto last = it->second->find(*current_cfg_view_index_);
    return last == it->second->end() || offset > last->second;
  }

  bool scratch_access_excludes_flat_result(const PendingEvent &event, const Instruction &consumer,
                                           rocjitsu::IsaFamily arch) {
    if (!((arch == rocjitsu::IsaFamily::Cdna4 && wavefront_size_ == 64) ||
          (arch == rocjitsu::IsaFamily::Rdna3 && wavefront_size_ == 32)) ||
        !current_kernel_ || !current_cfg_view_index_ || cfg_has_unknown_successor_ ||
        event.kind != WaitEventKind::FlatLoad || event.counter != WaitCounterKind::Ds ||
        (!consumer.mnemonic().starts_with("scratch_store") &&
         !(arch == rocjitsu::IsaFamily::Rdna3 &&
           consumer.mnemonic().starts_with("scratch_load")))) {
      return false;
    }
    const auto key = std::tuple{event.section_offset, *current_cfg_view_index_, consumer.src_loc()};
    // The current CFG block can contain multiple scratch consumers.
    auto [cached, fresh] = copy_lane_cache_.try_emplace(key, false);
    if (!fresh) {
      return cached->second;
    }
    const auto consumer_block = *current_cfg_view_index_;
    const auto producers = cfg_block_indices_containing(event.section_offset);
    if (producers.empty() || producers.size() > 16 || consumer.src_loc() <= event.section_offset ||
        consumer.src_loc() - event.section_offset > 2048) {
      return false;
    }
    const auto position = [&](size_t b, uint64_t offset) {
      const auto &instructions = cfg_views_[b].instructions;
      return LanePosition{
          b, static_cast<size_t>(std::ranges::lower_bound(instructions, offset, {},
                                                          &CfgInstructionView::section_offset) -
                                 instructions.begin())};
    };
    const size_t pb = producers.front();
    const auto source = position(pb, event.section_offset);
    const auto sink = position(consumer_block, consumer.src_loc());
    unsigned budget = 4096;
    if (arch == rocjitsu::IsaFamily::Rdna3 && consumer.mnemonic().starts_with("scratch_load")) {
      LaneFacts issued;
      issued.bits[LaneFacts::exec] = true;
      return cached->second = std::ranges::all_of(producers, [&](size_t b) {
               return excluded_copy_lanes(position(b, event.section_offset), sink, issued,
                                          std::nullopt, 0, {}, arch, budget);
             });
    }
    if (producers.size() != 1 || cfg_block_indices_containing(consumer.src_loc()).size() != 1) {
      return false;
    }
    // Look for a dominating SAVEEXEC close to this producer. The pre-issue
    // proof excludes lanes that were inactive at that save. From issue onward
    // the saved bit is therefore one for every lane that could still be pending.
    std::vector<LanePosition> captures;
    std::set<size_t> reachable;
    std::vector<size_t> work{pb};
    while (!work.empty()) {
      const size_t b = work.back();
      work.pop_back();
      if (!reachable.insert(b).second) {
        continue;
      }
      if (reachable.size() > 64) {
        return false;
      }
      const auto &block = cfg_views_[b];
      for (size_t i = 0; i < block.instructions.size(); ++i) {
        const auto &item = block.instructions[i];
        const auto &inst = *item.instruction;
        const bool captures_exec =
            inst.mnemonic() ==
                (wavefront_size_ == 64 ? "s_and_saveexec_b64" : "s_and_saveexec_b32") ||
            (inst.mnemonic() == (wavefront_size_ == 64 ? "s_mov_b64" : "s_mov_b32") &&
             lane_mask_register(*inst.src_operand(0)) == LaneFacts::exec);
        if (captures_exec && item.section_offset < event.section_offset &&
            event.section_offset - item.section_offset <= 512) {
          captures.push_back({b, i});
        }
      }
      for (size_t pred : block.predecessors) {
        const auto address = cfg_views_[pred].block->end_offset();
        if (address <= event.section_offset && event.section_offset - address <= 512) {
          work.push_back(pred);
        }
      }
    }
    std::set<const Instruction *> tested;
    for (auto c : captures) {
      const auto &save = *cfg_views_[c.block].instructions[c.index].instruction;
      if (!tested.insert(&save).second) {
        continue;
      }
      const auto pair = lane_mask_register(*save.dst_operand(0));
      if (!pair || *pair == LaneFacts::exec) {
        continue;
      }
      // Build the complete inverse slice from this specific producer to its
      // dominating capture. A detour that leaves the window and returns must
      // either be included here or make the proof fail.
      reachable.clear();
      std::vector<size_t> pending{pb}, origins;
      bool valid = true;
      while (!pending.empty()) {
        const auto b = pending.back();
        pending.pop_back();
        if (!reachable.insert(b).second) {
          continue;
        }
        // A conditional call can create several analysis contexts for the
        // same native continuation. Every predecessor path must cross this
        // physical capture before it can reach the issuing instruction.
        if (cfg_views_[b].block == cfg_views_[c.block].block) {
          origins.push_back(b);
          continue;
        }
        if (reachable.size() > 32 || cfg_views_[b].is_entry) {
          valid = false;
          break;
        }
        for (auto pred : cfg_views_[b].predecessors) {
          pending.push_back(pred);
        }
      }
      if (!valid || origins.empty()) {
        continue;
      }
      LaneFacts before, after;
      before.bits[LaneFacts::exec] = before.bits[*pair] = false;
      after.bits[LaneFacts::exec] = after.bits[*pair] = true;
      // The capture saved an inactive lane. Begin at its successor instruction.
      // A capture at a block terminator would require starting at its edges.
      if (c.index + 1 >= cfg_views_[c.block].instructions.size()) {
        continue;
      }
      if (std::ranges::all_of(origins,
                              [&](size_t origin) {
                                return excluded_copy_lanes({origin, c.index + 1}, source, before,
                                                           LanePosition{origin, c.index}, *pair,
                                                           reachable, arch, budget);
                              }) &&
          excluded_copy_lanes(source, sink, after, std::nullopt, *pair, reachable, arch, budget)) {
        return cached->second = true;
      }
    }
    return false;
  }

  template <typename Visitor>
  void visit_dependencies(const PendingState &state, const Instruction &inst, const InstDefUse &du,
                          std::span<const ClassifiedEvent> current_events, rocjitsu::IsaFamily arch,
                          Visitor &&visit) {
    const bool single_access =
        arch == rocjitsu::IsaFamily::Cdna5 && is_vmem_atomic(inst.mnemonic());
    for (size_t counter_idx = 0; counter_idx < state.pending.size(); ++counter_idx) {
      const auto &events = state.pending[counter_idx];
      for (size_t i = 0; i < events.size(); ++i) {
        const PendingEvent &event = events[i];
        // Ordinary VALU-to-VALU and TRANS-to-TRANS hazards are interlocked.
        // A CDNA5 TRANS needs one independent slot before an ordinary VALU may
        // use its result or overwrite its source.
        if ((event.counter == WaitCounterKind::VaVdst &&
             (((inst.flags() & VALU) &&
               (!is_short_cdna5_trans_event(event, arch) || inst.is_transcendental())) ||
              dsdir_wait_va_vdst(inst))) ||
            !checks_scalar_source(event.kind, inst)) {
          continue;
        }
        std::optional<RegisterRef> reg;
        WaitcheckAccessKind access = WaitcheckAccessKind::Use;
        // An earlier value or a later synchronous write does not make a pending
        // physical destination ready. Keep both RAW and WAW dependencies until
        // an explicit wait or a qualified ordering rule retires the event.
        if (event.check_uses) {
          reg = first_dependency_intersection(event, inst, du, WaitcheckAccessKind::Use, arch,
                                              state.m0, state.vgpr_msb);
        }
        if (!reg && event.check_defs) {
          reg = first_dependency_intersection(event, inst, du, WaitcheckAccessKind::Def, arch,
                                              state.m0, state.vgpr_msb);
          access = WaitcheckAccessKind::Def;
        }
        // If a conditional overlap actually occurs, the VMEM result is ordered.
        // Keep the older event for later operands when that overlap was only
        // possible. Unresolved FLAT results may instead come from LDS.
        if (reg && access == WaitcheckAccessKind::Def && event.counter == WaitCounterKind::X &&
            is_xcnt_vmem_event(event) &&
            (!state.vgpr_msb.known || source_allocation_may_change_ ||
             has_multiple_vgpr_allocations() || event.guaranteed_replay_sources ||
             inst.mnemonic().ends_with("_load_block")) &&
            !inst.mnemonic().starts_with("flat_") &&
            std::ranges::any_of(current_events, [](const ClassifiedEvent &e) {
              return e.counter == WaitCounterKind::X && is_xcnt_vmem_kind(e.kind);
            })) {
          reg.reset();
        }
        if (reg && guarded_lane_operand(event, inst, *reg, access, arch)) {
          // A tuple can overlap a routed source, an ordinary source and the
          // destination in different lanes. Proving the first one disjoint
          // does not discharge the other physical operands of this event.
          const auto count = dependency_required_count(state, event, arch).value();
          event.regs.for_each([&](RegisterRef part) {
            if (part.cls != RegClass::VGPR) {
              return;
            }
            for (const auto kind : {WaitcheckAccessKind::Use, WaitcheckAccessKind::Def}) {
              const bool read = kind == WaitcheckAccessKind::Use;
              if (read ? !event.check_uses || !du.uses.contains(part)
                       : !event.check_defs || !du.defs.contains(part) ||
                             ordered_waw(event, current_events, arch)) {
                continue;
              }
              if (event.partial_reg == part &&
                  !(event.partial_reg_mask &
                    instruction_register_mask(inst, part, kind, state.vgpr_msb, arch))) {
                continue;
              }
              if (read && inst.mnemonic().starts_with("v_writelane") && du.defs.contains(part)) {
                continue;
              }
              visit(event, part, kind, count);
            }
          });
          continue;
        }
        if (reg && reg->cls == RegClass::VGPR && state.m0.count == 0 &&
            event.counter == WaitCounterKind::Load && inst.mnemonic().starts_with("v_movrel") &&
            relative_load_disjoint_on_incoming_edges(event, inst, arch)) {
          continue;
        }
        if (!reg && event.special_reg) {
          if (event.check_uses && instruction_uses_special(inst, *event.special_reg)) {
            reg = event.special_reg;
            access = WaitcheckAccessKind::Use;
          } else if (event.check_defs && (du.defs.contains(*event.special_reg) ||
                                          instruction_defines_special(inst, *event.special_reg))) {
            reg = event.special_reg;
            access = WaitcheckAccessKind::Def;
          }
        }
        // VMEM atomics must execute once across a page fault. A run of RMWs
        // is replay-safe after its first drain; an intervening non-atomic
        // translation can introduce a new replay point. Source-level volatile
        // loads and atomic stores have no unique ordinary load/store encoding.
        if (!reg && single_access && event.counter == WaitCounterKind::X &&
            !is_vmem_atomic(event.instruction)) {
          reg = RegisterRef{RegClass::PC, 0, 1};
          access = WaitcheckAccessKind::MemoryOrder;
        }
        if (!reg && event.check_memory_order) {
          const bool is_consumer =
              event.counter == WaitCounterKind::Async || event.counter == WaitCounterKind::Tensor
                  ? is_lds_transfer_consumer(event, inst)
                  : is_memory_ordering_consumer(inst.mnemonic());
          if (is_consumer) {
            reg = RegisterRef{RegClass::PC, 0, 1};
            access = WaitcheckAccessKind::MemoryOrder;
          }
        }
        if (!reg && event.check_program_end && is_program_end(inst.mnemonic())) {
          reg = RegisterRef{RegClass::PC, 0, 1};
          access = WaitcheckAccessKind::ProgramEnd;
        }
        if (!reg) {
          continue;
        }
        // Writelane's destination input preserves the other lanes for whole-
        // register dataflow; it is not a hardware read. A pending definition
        // overlapping this destination conflicts with the selected lane write.
        if (access == WaitcheckAccessKind::Use && event.check_defs &&
            inst.mnemonic() == "v_writelane_b32" && du.defs.contains(*reg)) {
          access = WaitcheckAccessKind::Def;
        }
        // The HSA argument segment is immutable throughout dispatch. Two loads
        // writing identical bytes into the same dwords can finish in either order.
        // Both results remain outstanding for reads and other overwrites.
        if (access == WaitcheckAccessKind::Def && event.counter == WaitCounterKind::Ds &&
            event.kind == WaitEventKind::Smem && repeats_kernarg_read(event.section_offset, inst)) {
          continue;
        }
        if (access == WaitcheckAccessKind::Def &&
            !(event.counter == WaitCounterKind::Load &&
              inst.mnemonic().find("atomic") != std::string_view::npos) &&
            ordered_waw(event, current_events, arch)) {
          continue;
        }

        const auto required_count = dependency_required_count(state, event, arch).value();
        visit(event, *reg, access, required_count);
      }
    }

    if (!writes_exec_mask(inst)) {
      return;
    }

    for (size_t counter_idx = 0; counter_idx < state.pending.size(); ++counter_idx) {
      const auto &events = state.pending[counter_idx];
      for (size_t i = 0; i < events.size(); ++i) {
        const PendingEvent &event = events[i];
        if (!event.check_exec_defs || !checks_scalar_source(event.kind, inst)) {
          continue;
        }
        const auto required_count = dependency_required_count(state, event, arch).value();
        visit(event, RegisterRef{RegClass::EXEC, 0, 1}, WaitcheckAccessKind::Def, required_count);
      }
    }
  }

  // Final machine code lacks LLVM's alias scopes for independently pipelined
  // LDS buffers. Diagnose a direct load only with an overlapping byte range
  // for one active lane. These facts never cross a block or EXEC change.
  struct LdsDmaLane {
    std::unordered_map<uint16_t, uint32_t> vgprs;
    std::unordered_map<uint64_t, ByteInterval> destinations;

    [[nodiscard]] std::optional<ByteInterval> ds_access(const Instruction &inst,
                                                        uint32_t lds_bytes) const {
      if (inst.amdgpu_memory_addressing() != amdgpu::MemoryAddressing::Lds ||
          !inst.raw_encoding()) {
        return std::nullopt;
      }
      // These indexed DS operations use VGPR[ADDR] + {OFFSET1, OFFSET0}.
      // Paired, transposed and lane-permutation forms have different addressing.
      using amdgpu::Operation;
      switch (inst.amdgpu_operation()) {
      case Operation::DS_READ_B32:
      case Operation::DS_READ_B64:
      case Operation::DS_READ_B96:
      case Operation::DS_READ_B128:
      case Operation::DS_WRITE_B32:
      case Operation::DS_WRITE_B64:
      case Operation::DS_WRITE_B96:
      case Operation::DS_WRITE_B128: {
        const auto addr = inst.src_operand(0)->to_register_ref();
        const auto base = addr ? vgprs.find(addr->index) : vgprs.end();
        if (base != vgprs.end() && base->second < lds_bytes) {
          return ByteInterval::within(base->second + (inst.raw_encoding()[0] & 0xffffu),
                                      inst.dst_operand(0)->size_bits() / 8, lds_bytes);
        }
        return std::nullopt;
      }
      default:
        return std::nullopt;
      }
    }
  };
  std::optional<LdsDmaLane> lds_dma_lane_;

  void check_lds_dma(const PendingState &state, const Instruction &inst, const InstDefUse &du,
                     uint64_t section_offset, uint64_t file_offset, rocjitsu::IsaFamily arch) {
    if (state.exec_empty || state.gpr_index.enabled != false || state.vector_skip != false ||
        writes_exec_mask(inst) || du.defs.contains({RegClass::EXEC, 0, 1}) ||
        is_control_flow_transfer(inst)) {
      lds_dma_lane_.reset();
      return;
    }
    auto &lane = *lds_dma_lane_;
    const auto &loads = state.pending[counter_index(WaitCounterKind::Load)];
    if (is_cdna_lds_dma_load(inst, arch)) {
      if (loads.empty()) {
        lane.destinations.clear();
      }
      if (state.m0.count == 1 && inst.raw_encoding()) {
        // CDNA3/4 ISA 9.1.9 and 10.3. MUBUF adds an unsigned 12-bit offset
        // to a byte address. GLOBAL/SCRATCH add a signed 13-bit offset to
        // aligned M0. Lane zero contributes no additional stride.
        const uint32_t m0 = state.m0.literals[0];
        const uint32_t word = inst.raw_encoding()[0];
        const uint32_t buffer_mask = arch == rocjitsu::IsaFamily::Cdna4 ? 0x3ffffu : 0xffffu;
        const uint32_t address = inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Buffer
                                     ? (m0 & buffer_mask) + (word & 0xfffu)
                                     : (m0 & 0x3fffcu) + (static_cast<int32_t>(word << 19) >> 19);
        const auto name = inst.mnemonic();
        const unsigned bytes = name.ends_with("dwordx4") ? 16 : name.ends_with("dwordx3") ? 12 : 4;
        if (auto range = ByteInterval::within(address, bytes, arch_lds_bytes(arch))) {
          lane.destinations.emplace(section_offset, *range);
        }
      }
      return; // Direct loads have no VGPR result.
    }
    if (!loads.empty() && !lane.destinations.empty()) {
      if (const auto access = lane.ds_access(inst, arch_lds_bytes(arch))) {
        for (const auto &event : loads) {
          const auto destination = lane.destinations.find(event.section_offset);
          if (destination == lane.destinations.end()) {
            continue;
          }
          const auto overlap = compare_intervals(destination->second, access);
          if (overlap == IntervalRelation::Identical || overlap == IntervalRelation::Overlap) {
            emit_diagnostic(inst, event, {RegClass::PC, 0, 1}, WaitcheckAccessKind::MemoryOrder,
                            dependency_required_count(state, event, arch).value(), section_offset,
                            file_offset, arch);
          }
        }
      }
    }
    std::erase_if(lane.vgprs, [&](const auto &entry) {
      return du.defs.contains({RegClass::VGPR, entry.first, 1});
    });
    if (inst.mnemonic() == "v_mov_b32_e32") {
      const auto dst = inst.dst_operand(0)->to_register_ref();
      const auto value = inst.src_operand(0)->const_value();
      if (value && dst && dst->cls == RegClass::VGPR &&
          (!current_kernel_ || dst->index < current_kernel_->min_vgprs)) {
        lane.vgprs[dst->index] = static_cast<uint32_t>(*value);
      }
    }
  }

  void check_dependencies(const PendingState &state, const Instruction &inst, const InstDefUse &du,
                          std::span<const ClassifiedEvent> current_events, uint64_t section_offset,
                          uint64_t file_offset, rocjitsu::IsaFamily arch) {
    if (lds_dma_lane_) {
      check_lds_dma(state, inst, du, section_offset, file_offset, arch);
    }
    visit_dependencies(state, inst, du, current_events, arch,
                       [&](const PendingEvent &event, RegisterRef reg, WaitcheckAccessKind access,
                           uint32_t required_count) {
                         // The bounded walk uses actual emitted waits. Parity evaluates
                         // counterfactual executions with the measured wait removed.
                         if (reg.cls == RegClass::VGPR &&
                             scratch_access_excludes_flat_result(event, inst, arch)) {
                           return;
                         }
                         emit_diagnostic(inst, event, reg, access, required_count, section_offset,
                                         file_offset, arch);
                       });
  }

  [[nodiscard]] static RegisterSet
  registers_for_event(const Instruction &inst, const InstDefUse &du, ClassifiedEvent classification,
                      const VgprMsbState &state, rocjitsu::IsaFamily arch) {
    switch (classification.registers) {
    case TrackedRegisterSource::None:
      return {};
    case TrackedRegisterSource::Defs:
      return du.defs;
    case TrackedRegisterSource::Uses:
      if (classification.kind == WaitEventKind::Gfx10ScalarSource &&
          !classification.check_exec_defs) {
        auto uses = du.uses;
        uses.erase({RegClass::EXEC, 0, 1});
        return uses;
      }
      return du.uses;
    case TrackedRegisterSource::VectorUses:
      return vector_registers(du.uses);
    case TrackedRegisterSource::VectorDefs:
      return vector_registers(du.defs);
    case TrackedRegisterSource::StoreDataUses:
      return store_data_registers(inst, state, arch);
    }
    return {};
  }

  [[nodiscard]] static RegisterSet vector_registers(const RegisterSet &all) {
    RegisterSet regs;
    all.for_each([&](RegisterRef ref) {
      if (ref.cls == RegClass::VGPR || ref.cls == RegClass::ACC_VGPR) {
        regs.expand(ref);
      }
    });
    return regs;
  }

  [[nodiscard]] static RegisterSet store_data_registers(const Instruction &inst,
                                                        const VgprMsbState &state,
                                                        rocjitsu::IsaFamily arch) {
    RegisterSet regs;
    const auto mnemonic = inst.mnemonic();
    if (is_ds_store(mnemonic)) {
      for (int i = 0; i < inst.num_src_operands(); ++i) {
        const Operand *op = inst.src_operand(i);
        if (!op) {
          continue;
        }
        if (auto ref = op->to_register_ref()) {
          expand_vgpr_msb_ref(regs, *ref, *op, state, arch);
        }
      }
      return regs;
    }

    const int data_operand_index =
        starts_with(mnemonic, "buffer_store") || starts_with(mnemonic, "tbuffer_store") ||
                starts_with(mnemonic, "image_store") || is_image_atomic(mnemonic)
            ? 0
            : 1;
    const Operand *op = inst.src_operand(data_operand_index);
    if (op) {
      if (auto ref = op->to_register_ref()) {
        expand_vgpr_msb_ref(regs, *ref, *op, state, arch);
      }
    }
    return regs;
  }

  [[nodiscard]] static bool writes_exec_mask(const Instruction &inst) {
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const Operand *op = inst.dst_operand(i);
      if (!op) {
        continue;
      }
      const auto ref = op->to_register_ref();
      if ((ref && ref->cls == RegClass::EXEC) ||
          (!ref && op->to_special_reg_class() == RegClass::EXEC)) {
        return true;
      }
    }

    const std::string_view mnemonic = inst.mnemonic();
    return starts_with(mnemonic, "v_cmpx_") ||
           mnemonic.find("_saveexec_") != std::string_view::npos ||
           mnemonic.find("_wrexec_") != std::string_view::npos;
  }

  [[nodiscard]] static uint16_t sgpr_pair(RegisterRef ref) {
    return static_cast<uint16_t>((ref.index >> 1u) & 0x3fu);
  }

  static void track_sgpr_uses(SgprHazardState &state, const RegisterSet &uses) {
    uses.for_each([&](RegisterRef ref) {
      if (ref.cls == RegClass::SGPR) {
        state.tracked_pairs.set(sgpr_pair(ref));
      }
    });
  }

  [[nodiscard]] static bool operand_is_vcc(const Operand *op) {
    if (op == nullptr) {
      return false;
    }
    const auto ref = op->to_register_ref();
    return (ref && ref->cls == RegClass::VCC) || op->to_special_reg_class() == RegClass::VCC ||
           (op->has_register_selector() && (op->encoding_value() == amdgpu::kVccSelectorFirst ||
                                            op->encoding_value() == amdgpu::kVccSelectorLast));
  }

  [[nodiscard]] static bool instruction_uses_vcc_explicit(const Instruction &inst) {
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      if (operand_is_vcc(inst.src_operand(i))) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] static bool instruction_defines_vcc_explicit(const Instruction &inst) {
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      if (operand_is_vcc(inst.dst_operand(i))) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] static bool has_sgpr_def(const RegisterSet &defs) {
    bool result = false;
    defs.for_each([&](RegisterRef ref) {
      if (ref.cls == RegClass::SGPR) {
        result = true;
      }
    });
    return result;
  }

  [[nodiscard]] static bool instruction_uses_vcc_implicit(const Instruction &inst) {
    const std::string_view mnemonic = inst.mnemonic();
    constexpr uint16_t kVopdXyEncodingId = 0x32;
    constexpr uint16_t kVopdCndmaskOp = 9;
    const bool vopd_xy_uses_vcc =
        inst.encoding_id() == kVopdXyEncodingId &&
        ((inst.opcode() >> 8u) == kVopdCndmaskOp || (inst.opcode() & 0xffu) == kVopdCndmaskOp);
    return mnemonic == "v_cndmask_b32_e32" || mnemonic == "v_add_co_ci_u32_e32" ||
           mnemonic == "v_sub_co_ci_u32_e32" || mnemonic == "v_subrev_co_ci_u32_e32" ||
           vopd_xy_uses_vcc;
  }

  [[nodiscard]] static bool instruction_defines_vcc_implicit(const Instruction &inst,
                                                             const InstDefUse &du) {
    const std::string_view mnemonic = inst.mnemonic();
    if (starts_with(mnemonic, "v_cmp_") && !has_sgpr_def(du.defs)) {
      return true;
    }
    return mnemonic == "v_add_co_ci_u32_e32" || mnemonic == "v_sub_co_ci_u32_e32" ||
           mnemonic == "v_subrev_co_ci_u32_e32";
  }

  [[nodiscard]] static bool instruction_uses_vcc(const Instruction &inst) {
    RegisterSet uses;
    inst.implicit_uses(uses);
    return uses.contains({RegClass::VCC, 0, 1}) || instruction_uses_vcc_explicit(inst) ||
           instruction_uses_vcc_implicit(inst);
  }

  [[nodiscard]] static bool instruction_defines_vcc(const Instruction &inst, const InstDefUse &du) {
    return du.defs.contains({RegClass::VCC, 0, 1}) || instruction_defines_vcc_explicit(inst) ||
           instruction_defines_vcc_implicit(inst, du);
  }

  static void set_sgpr_hazard(SgprHazardState &state, RegisterRef ref, bool is_valu,
                              const SgprHazardProducer &producer) {
    if (ref.cls != RegClass::SGPR || ref.index >= 128) {
      return;
    }
    if (!state.tracked_pairs.test(sgpr_pair(ref))) {
      return;
    }

    if (is_valu) {
      state.valu_hazards.set(ref.index);
      state.valu_producers.insert_or_assign(ref.index, producer);
    } else {
      state.salu_hazards.set(ref.index);
      state.salu_producers.insert_or_assign(ref.index, producer);
    }
  }

  static void set_vcc_hazard(SgprHazardState &state, bool is_valu,
                             const SgprHazardProducer &producer) {
    if (!state.tracked_vcc) {
      return;
    }

    state.vcc_hazard = is_valu ? kSgprHazardValu : kSgprHazardSalu;
    if (is_valu) {
      state.valu_vcc_producer = producer;
      state.salu_vcc_producer.reset();
    } else {
      state.salu_vcc_producer = producer;
      state.valu_vcc_producer.reset();
    }
  }

  [[nodiscard]] static std::optional<uint16_t>
  first_sgpr_hazard_lane(const std::bitset<128> &hazards) {
    for (uint16_t lane = 0; lane < hazards.size(); ++lane) {
      if (hazards.test(lane)) {
        return lane;
      }
    }
    return std::nullopt;
  }

  // Branch relaxation emits a getpc-relative SETPC after LLVM's SGPR hazard pass.
  // A scalar target pair does not read VCC. With only program exits as targets,
  // no instruction in a caller or callee can subsequently observe that VCC write.
  static bool branches_directly_to_program_end(const Instruction &inst) {
    const BasicBlock *block = inst.parent();
    if (!block || inst.mnemonic() != "s_setpc_b64" || inst.num_src_operands() != 1 ||
        block->terminator() != &inst || !block->call_edges().empty() ||
        block->successor_issue() != BasicBlock::SuccessorIssue::IndirectControlFlow) {
      return false;
    }
    const auto pair = inst.src_operand(0)->to_register_ref();
    if (!pair || pair->cls != RegClass::SGPR || pair->width != 2) {
      return false;
    }
    const auto &fixups = block->static_indirect_call_fixups();
    return !fixups.empty() && std::ranges::all_of(fixups, [&](const IndirectCallFixup &fixup) {
      if (fixup.source_incomplete || fixup.source_is_call ||
          fixup.source_call_sreg != pair->index) {
        return false;
      }
      return std::ranges::any_of(block->successors(), [&](const BasicBlock *target) {
        return target->start_offset() == fixup.source_target_offset && target->terminator() &&
               target->terminator()->src_loc() == target->start_offset() &&
               target->terminator()->mnemonic() == "s_endpgm";
      });
    });
  }

  void check_sgpr_control_transfer_hazards(const SgprHazardState &state, const Instruction &inst,
                                           uint64_t section_offset, uint64_t file_offset) {
    // One all-zero depctr field repairs every register in that hazard class.
    // Emit its lowest-numbered representative instead of one diagnostic per
    // outstanding lane; VCC represents the field only when no SGPR lane does.
    const bool check_vcc = state.vcc_hazard && !branches_directly_to_program_end(inst);
    if (const auto lane = first_sgpr_hazard_lane(state.salu_hazards)) {
      const auto producer = state.salu_producers.find(*lane);
      emit_sgpr_hazard_diagnostic(
          inst, producer == state.salu_producers.end() ? nullptr : &producer->second,
          RegisterRef{RegClass::SGPR, *lane, 1}, "depctr_sa_sdst", section_offset, file_offset,
          WaitcheckAccessKind::ControlTransfer);
    } else if (check_vcc && (state.vcc_hazard & kSgprHazardSalu) != 0) {
      emit_sgpr_hazard_diagnostic(
          inst, state.salu_vcc_producer ? &*state.salu_vcc_producer : nullptr,
          RegisterRef{RegClass::VCC, 0, 1}, "depctr_sa_sdst", section_offset, file_offset,
          WaitcheckAccessKind::ControlTransfer);
    }

    if (const auto lane = first_sgpr_hazard_lane(state.valu_hazards)) {
      const auto producer = state.valu_producers.find(*lane);
      emit_sgpr_hazard_diagnostic(
          inst, producer == state.valu_producers.end() ? nullptr : &producer->second,
          RegisterRef{RegClass::SGPR, *lane, 1}, "depctr_va_sdst", section_offset, file_offset,
          WaitcheckAccessKind::ControlTransfer);
    }
    if (check_vcc && (state.vcc_hazard & kSgprHazardValu) != 0) {
      emit_sgpr_hazard_diagnostic(inst,
                                  state.valu_vcc_producer ? &*state.valu_vcc_producer : nullptr,
                                  RegisterRef{RegClass::VCC, 0, 1}, "depctr_va_vcc", section_offset,
                                  file_offset, WaitcheckAccessKind::ControlTransfer);
    }
  }

  void check_sgpr_hazard_uses(const SgprHazardState &state, const Instruction &inst,
                              const RegisterSet &uses, bool is_valu, uint64_t section_offset,
                              uint64_t file_offset) {
    uses.for_each([&](RegisterRef ref) {
      if (ref.cls != RegClass::SGPR || ref.index >= 128) {
        return;
      }
      if (!state.tracked_pairs.test(sgpr_pair(ref))) {
        return;
      }

      if (is_valu && state.salu_hazards.test(ref.index)) {
        const auto producer = state.salu_producers.find(ref.index);
        emit_sgpr_hazard_diagnostic(
            inst, producer == state.salu_producers.end() ? nullptr : &producer->second, ref,
            "depctr_sa_sdst", section_offset, file_offset);
      }
      if (is_valu && state.valu_hazards.test(ref.index)) {
        const auto producer = state.valu_producers.find(ref.index);
        emit_sgpr_hazard_diagnostic(
            inst, producer == state.valu_producers.end() ? nullptr : &producer->second, ref,
            "depctr_va_sdst", section_offset, file_offset);
      }
    });
  }

  void check_vcc_hazard_use(const SgprHazardState &state, const Instruction &inst, bool is_valu,
                            uint64_t section_offset, uint64_t file_offset) {
    if (!state.tracked_vcc) {
      return;
    }

    RegisterRef vcc{RegClass::VCC, 0, 1};
    if (is_valu && (state.vcc_hazard & kSgprHazardSalu)) {
      emit_sgpr_hazard_diagnostic(inst,
                                  state.salu_vcc_producer ? &*state.salu_vcc_producer : nullptr,
                                  vcc, "depctr_sa_sdst", section_offset, file_offset);
    }
    if (is_valu && (state.vcc_hazard & kSgprHazardValu)) {
      emit_sgpr_hazard_diagnostic(inst,
                                  state.valu_vcc_producer ? &*state.valu_vcc_producer : nullptr,
                                  vcc, "depctr_va_vcc", section_offset, file_offset);
    }
  }

  void update_sgpr_hazards(SgprHazardState &state, const Instruction &inst, const InstDefUse &du,
                           const std::string &section_name, uint64_t section_offset,
                           uint64_t file_offset, bool emit_diagnostics) {
    if (is_sgpr_hazard_control_transfer(inst)) {
      if (emit_diagnostics) {
        check_sgpr_control_transfer_hazards(state, inst, section_offset, file_offset);
      }
      // Calls, returns, and indirect branches do not carry the hardware hazard
      // chain across the transfer. Report every required field at the source,
      // then begin the target context without stale producer state. CFG edge
      // construction separately marks callees and return continuations as
      // conservatively tracked and injects a call's link-register write only
      // into that call's matching continuation.
      clear_all_sgpr_hazards(state);
      return;
    }

    if (instruction_waits_for_valu_sgpr_writes(inst)) {
      clear_valu_sgpr_hazards(state);
    }

    // SOPP VCC branches read the VALU result before either successor issues.
    if (mask_branch_class(inst.mnemonic()) == RegClass::VCC) {
      clear_valu_vcc_hazard(state);
      return;
    }

    const bool is_salu = is_scalar_alu(inst);
    const bool is_valu = is_vector_alu(inst);
    if (!is_salu && !is_valu) {
      return;
    }

    const bool uses_vcc = instruction_uses_vcc(inst);
    const bool defines_vcc = instruction_defines_vcc(inst, du);
    if (is_salu && uses_vcc) {
      clear_valu_vcc_hazard(state);
    }
    if (emit_diagnostics) {
      check_sgpr_hazard_uses(state, inst, du.uses, is_valu, section_offset, file_offset);
      if (uses_vcc) {
        check_vcc_hazard_use(state, inst, is_valu, section_offset, file_offset);
      }
    }

    if (is_valu) {
      track_sgpr_uses(state, du.uses);
      if (uses_vcc) {
        state.tracked_vcc = true;
      }
    }

    SgprHazardProducer producer{section_name, section_offset, file_offset, inst.disassemble()};
    du.defs.for_each([&](RegisterRef ref) { set_sgpr_hazard(state, ref, is_valu, producer); });
    if (defines_vcc) {
      set_vcc_hazard(state, is_valu, producer);
    }
  }

  // Both VOPD formats concatenate the X and Y source lists. Use the
  // physical destination to select the slot, including when both opcodes match.
  static std::optional<int> vopd_source_begin(const Instruction &inst, RegisterRef dst,
                                              std::string_view op, int arity) {
    constexpr unsigned vopd_xy = 0x32, vopd3 = 0xcf;
    const bool extended = inst.encoding_id() == vopd3;
    // The extended shift has the same two inputs in either slot. Other
    // extended opcodes can have a third input, e.g. CNDMASK's explicit mask.
    if ((extended ? op != "v_dual_lshlrev_b32" : inst.encoding_id() != vopd_xy) ||
        (inst.flags() & INVALID_VOPD_OPERANDS) || inst.num_dst_operands() != 2 ||
        inst.num_src_operands() <= arity) {
      return std::nullopt;
    }
    const auto name = inst.mnemonic();
    const auto sep = name.find(" :: ");
    if (sep != std::string_view::npos) {
      // Require zero NEG bits for the selected slot of an extended encoding.
      const auto modifiers = extended ? inst.raw_encoding()[1] : 0u;
      if (name.substr(0, sep) == op && inst.dst_operand(0)->to_register_ref() == dst &&
          !(modifiers & (7u << 9))) {
        return 0;
      }
      if (name.substr(sep + 4) == op && inst.dst_operand(1)->to_register_ref() == dst &&
          !(modifiers & (7u << 12))) {
        return inst.num_src_operands() - arity;
      }
    }
    return std::nullopt;
  }

  static std::optional<WaitCounterKind> scalar_aperture(const Instruction &inst) {
    if (inst.mnemonic() != "s_mov_b64" || inst.num_src_operands() != 1 ||
        !inst.src_operand(0)->has_register_selector()) {
      return std::nullopt;
    }
    const unsigned selector = inst.src_operand(0)->encoding_value();
    if (selector == 237) { // SRC_PRIVATE_BASE
      return WaitCounterKind::Load;
    }
    if (selector == 235) { // SRC_SHARED_BASE
      return WaitCounterKind::Ds;
    }
    return std::nullopt;
  }

  // A scalar high word can outlive a local vector copy by many blocks. Require
  // every reaching definition to select the same aperture. EXEC cannot alter an
  // SGPR copy. Keep the lane-sensitive vector part inside the local proof.
  std::optional<WaitCounterKind> saved_aperture(const BasicBlock *start, const Instruction *before,
                                                uint16_t sgpr, rocjitsu::IsaFamily arch) {
    if (!has_scalar_aperture_) {
      return std::nullopt;
    }
    using BlockWord = std::pair<const BasicBlock *, uint16_t>;
    std::vector<BlockWord> work{{start, sgpr}};
    std::set<BlockWord> seen;
    std::optional<WaitCounterKind> result;
    unsigned budget = 16384;
    while (!work.empty()) {
      auto [block, word] = work.back();
      work.pop_back();
      const auto &instructions = block->instructions();
      auto pos = before ? decltype(instructions.begin())(before) : instructions.end();
      if (!std::exchange(before, nullptr)) {
        const BlockWord key{block, word};
        if (!seen.insert(key).second) {
          continue;
        }
        if (auto it = scalar_apertures_.find(key); it != scalar_apertures_.end()) {
          if (result && *result != it->second) {
            return std::nullopt;
          }
          result = it->second;
          continue;
        }
      }
      bool defined = false;
      while (pos != instructions.begin()) {
        if (!budget--) {
          return std::nullopt;
        }
        const Instruction &inst = *--pos;
        const auto name = inst.mnemonic();
        if ((inst.flags() & INDIRECT_CALL) || name.starts_with("s_call") ||
            name.starts_with("s_swappc") || name.starts_with("s_setpc") ||
            name.starts_with("s_setreg") || name.find("movrel") != std::string_view::npos) {
          return std::nullopt;
        }
        const RegisterRef wanted{RegClass::SGPR, word, 1};
        if (!inst_def_use_for_waitcheck(inst, {}, arch, wavefront_size_).defs.intersects(wanted)) {
          continue;
        }
        if (inst.num_dst_operands() != 1 || inst.num_src_operands() != 1) {
          return std::nullopt;
        }
        const auto dst = inst.dst_operand(0)->to_register_ref();
        if (!dst || dst->cls != RegClass::SGPR ||
            dst->index + dst->width > current_kernel_->min_sgprs) {
          return std::nullopt;
        }
        if (const auto aperture = scalar_aperture(inst)) {
          if (dst->width != 2 || word != dst->index + 1 || (result && result != aperture)) {
            return std::nullopt;
          }
          result = aperture;
          defined = true;
          break;
        }
        const auto src = inst.src_operand(0)->to_register_ref();
        if ((name != "s_mov_b32" && name != "s_mov_b64") || !src || src->cls != RegClass::SGPR ||
            src->width != dst->width || src->index + src->width > current_kernel_->min_sgprs) {
          return std::nullopt;
        }
        word = src->index + word - dst->index;
      }
      if (defined) {
        continue;
      }
      if (private_proof_roots_.contains(block) || block->predecessors().empty()) {
        return std::nullopt;
      }
      for (const BasicBlock *pred : block->predecessors()) {
        work.emplace_back(pred, word);
      }
    }
    if (result) {
      for (const auto &key : seen) {
        scalar_apertures_.emplace(key, *result);
      }
    }
    return result;
  }

  // On GFX9-11 AMDHSA, LDS occupies one 4-GiB aligned aperture.
  // Consider a lane with an LDS tag. Comparing the address high word against
  // SRC_SHARED_BASE.hi with V_CMP_NE_U32 clears its mask bit, even when that
  // lane is inactive. Track this bit through EXEC and saved SGPR masks. Only
  // an excluded lane at every visit to the load proves a VM-only result.
  bool flat_excludes_shared_lanes(const Instruction &load, RegisterRef high,
                                  rocjitsu::IsaFamily arch) {
    const auto compares_shared = [&](const Instruction &inst) {
      if (inst.num_src_operands() != 2) {
        return false;
      }
      auto a = inst.src_operand(0)->to_register_ref();
      auto b = inst.src_operand(1)->to_register_ref();
      if (a == high) {
        std::swap(a, b);
      }
      return b == high && a && a->cls == RegClass::SGPR && a->width == 1 &&
             saved_aperture(inst.parent(), &inst, a->index, arch) == WaitCounterKind::Ds;
    };
    const auto guard = [&](const Instruction &inst,
                           const Instruction *previous) -> std::optional<unsigned> {
      if (inst.mnemonic() == "v_cmpx_ne_u32_e32" && inst.size() == 4 && compares_shared(inst)) {
        return LaneFacts::exec;
      }
      // V_CMP_NE_U32_E32 writes VCC. Require an adjacent capture in the same
      // block so no intervening VCC write or incoming edge can bypass it.
      if (inst.mnemonic() ==
              (wavefront_size_ == 64 ? "s_and_saveexec_b64" : "s_and_saveexec_b32") &&
          inst.num_dst_operands() && inst.num_src_operands() &&
          low_selector(inst.src_operand(0), amdgpu::kVccSelectorFirst) && previous &&
          previous->mnemonic() == "v_cmp_ne_u32_e32" && previous->size() == 4) {
        const auto saved = lane_mask_register(*inst.dst_operand(0));
        if (saved && *saved != LaneFacts::exec && compares_shared(*previous)) {
          return LaneFacts::exec;
        }
      }
      // VOP3 without ABS, OP_SEL, CLAMP, OMOD or NEG modifiers.
      // Requiring the two-word encoding also excludes DPP lane permutations.
      const auto raw = inst.raw_encoding();
      if (inst.mnemonic() != "v_cmp_ne_u32" || !raw || inst.size() != 8 || (raw[0] & 0xff00u) ||
          (raw[1] & 0xf8000000u) || inst.num_dst_operands() != 1) {
        return std::nullopt;
      }
      const auto dst = inst.dst_operand(0)->to_register_ref();
      if (!dst || dst->cls != RegClass::SGPR || dst->index >= LaneFacts::exec ||
          dst->index % (wavefront_size_ / 32) ||
          dst->index + wavefront_size_ / 32 > current_kernel_->min_sgprs ||
          !compares_shared(inst)) {
        return std::nullopt;
      }
      return dst->index;
    };

    // Cut the inverse slice at guards. Reaching an entry without a
    // comparison, crossing a call, or exceeding the budget keeps both routes.
    std::map<const BasicBlock *, const Instruction *> region;
    std::map<const BasicBlock *, LaneFacts> inputs;
    std::vector<const BasicBlock *> todo{load.parent()};
    std::deque<const BasicBlock *> work;
    unsigned budget = 1024;
    while (!todo.empty()) {
      const auto *block = todo.back();
      todo.pop_back();
      auto [entry, fresh] = region.emplace(block, nullptr);
      if (!fresh) {
        continue;
      }
      const auto &instructions = block->instructions();
      auto pos =
          block == load.parent() ? decltype(instructions.begin())(&load) : instructions.end();
      while (pos != instructions.begin()) {
        const auto &inst = *--pos;
        if (!budget--) {
          return false;
        }
        const auto *previous = pos == instructions.begin() ? nullptr : &*std::prev(pos);
        if (const auto mask = guard(inst, previous)) {
          entry->second = &inst;
          inputs[block].bits[*mask] = false;
          work.push_back(block);
          break;
        }
        if (inst_def_use_for_waitcheck(inst, {}, arch, wavefront_size_).defs.intersects(high)) {
          return false;
        }
      }
      if (!entry->second) {
        if (private_proof_roots_.contains(block) || block->predecessors().empty()) {
          return false;
        }
        for (const auto *pred : block->predecessors()) {
          todo.push_back(pred);
        }
      }
    }
    bool reached = false;
    while (!work.empty()) {
      const auto *block = work.front();
      work.pop_front();
      auto facts = inputs.at(block);
      const auto &instructions = block->instructions();
      const auto *start = region.at(block);
      auto pos = start ? std::next(decltype(instructions.begin())(start)) : instructions.begin();
      for (; pos != instructions.end(); ++pos) {
        const auto &inst = *pos;
        if (!budget--) {
          return false;
        }
        if (&inst == &load) {
          if (facts.bits[LaneFacts::exec] != false) {
            return false;
          }
          reached = true;
        }
        // Include the tail after the load if a backedge can reach it again.
        const auto du = inst_def_use_for_waitcheck(inst, {}, arch, wavefront_size_);
        if ((inst.flags() & (INDIRECT_BRANCH | INDIRECT_CALL)) ||
            inst.mnemonic().starts_with("s_call") || du.defs.intersects(high)) {
          facts = {};
        } else {
          update_lane_facts(facts, inst, du);
        }
      }
      for (const auto *succ : block->successors()) {
        const auto it = region.find(succ);
        if (it == region.end() || it->second) {
          continue;
        }
        auto [input, fresh] = inputs.emplace(succ, facts);
        if (!fresh) {
          const auto old = input->second;
          input->second.join(facts);
          if (old == input->second) {
            continue;
          }
        }
        work.push_back(succ);
      }
    }
    return reached;
  }

  // Unknown pointers keep both result dependencies, including at joins.
  std::optional<WaitCounterKind> flat_result_counter(const Instruction &load,
                                                     rocjitsu::IsaFamily arch) {
    const bool rdna3 = arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5;
    if ((!rdna3 && !check_aperture_guards_) || !current_kernel_ || !load.parent()) {
      return std::nullopt;
    }
    if (auto it = flat_result_counters_.find(&load); it != flat_result_counters_.end()) {
      return it->second;
    }
    auto entry = flat_result_counters_.emplace(&load, std::nullopt).first;
    amdgpu::RegisterModifiers modifiers;
    load.amdgpu_register_modifiers(modifiers);
    if (!modifiers.flat_address || modifiers.flat_scalar_address) {
      return std::nullopt;
    }
    const auto address = modifiers.flat_address->to_register_ref();
    if (!address || address->cls != RegClass::VGPR || address->width != 2 ||
        address->index + 2u > current_kernel_->min_vgprs) {
      return std::nullopt;
    }
    RegisterRef wanted{RegClass::VGPR, static_cast<uint16_t>(address->index + 1), 1};
    if (check_aperture_guards_ && !modifiers.flat_offset &&
        flat_excludes_shared_lanes(load, wanted, arch)) {
      return entry->second = WaitCounterKind::Load;
    }
    if (!rdna3) {
      return std::nullopt;
    }
    // On RDNA3 an explicit tag also routes a pointer with a displacement.
    const auto &instructions = load.parent()->instructions();
    auto position = decltype(instructions.begin())(&load);
    for (unsigned i = 0; i < 64 && position != instructions.begin(); ++i) {
      const Instruction &inst = *--position;
      const auto du = inst_def_use_for_waitcheck(inst, {}, arch, wavefront_size_);
      if (wanted.cls == RegClass::VGPR &&
          (writes_exec_mask(inst) || du.defs.intersects({RegClass::EXEC, 0, 1}))) {
        return std::nullopt;
      }
      if (!du.defs.intersects(wanted)) {
        continue;
      }
      const auto name = inst.mnemonic();
      const Operand *source = nullptr;
      if (name == "v_mov_b32_e32" && inst.num_src_operands() == 1 && inst.num_dst_operands() == 1) {
        source = inst.src_operand(0);
      } else if (const auto begin = vopd_source_begin(inst, wanted, "v_dual_mov_b32", 1)) {
        source = inst.src_operand(*begin);
      }
      if (!source) {
        return std::nullopt;
      }
      const auto ref = source->to_register_ref();
      if (!ref || (ref->cls != RegClass::SGPR && ref->cls != RegClass::VGPR) || ref->width != 1) {
        return std::nullopt;
      }
      if (ref->index >=
          (ref->cls == RegClass::VGPR ? current_kernel_->min_vgprs : current_kernel_->min_sgprs)) {
        return std::nullopt;
      }
      if (ref->cls == RegClass::SGPR) {
        entry->second = saved_aperture(load.parent(), &inst, ref->index, arch);
        return entry->second;
      }
      wanted = *ref;
    }
    return entry->second;
  }

  // A wave32 scratch pointer has a private aperture prefix and zero lane bits
  // in [56:52]. Adding a 32-bit byte offset and a lane number in [56:52]
  // cannot carry into [63:58], even when the low 52 bits of the base are full.
  enum class ScratchWord { FlatHigh, Address, BaseHigh, OffsetHigh, LaneIndex };

  // One bit per physical dword whose value is a subset of the EXEC at the
  // scratch-offset writer. Joint predecessors retain only facts true on both.
  using ScratchMaskFacts = std::bitset<129>;
  static constexpr size_t scratch_exec_bit = 128;

  static ScratchMaskFacts transfer_scratch_masks(const Instruction &inst, ScratchMaskFacts facts,
                                                 const InstDefUse &du) {
    const auto name = inst.mnemonic();
    const auto index = [](RegisterRef ref) -> std::optional<size_t> {
      if (ref.cls == RegClass::EXEC) {
        return scratch_exec_bit;
      }
      if (ref.cls == RegClass::SGPR && ref.width == 1 && ref.index < scratch_exec_bit) {
        return ref.index;
      }
      return std::nullopt;
    };
    // RegisterSet tracks EXEC as a singleton. A wave32 proof describes only
    // the low dword; an explicit high-half operand has independent contents.
    const auto low_exec = [](const Operand &op) {
      return op.has_register_selector() && op.encoding_value() == amdgpu::kExecSelectorFirst;
    };
    const auto known = [&](int i) {
      if (i >= inst.num_src_operands()) {
        return false;
      }
      const auto &op = *inst.src_operand(i);
      if (op.const_value() == 0) {
        return true;
      }
      const auto reg = op.to_register_ref();
      const auto bit = reg ? index(*reg) : std::nullopt;
      return bit && (*bit != scratch_exec_bit || low_exec(op)) && facts[*bit];
    };
    const bool old_exec = facts[scratch_exec_bit];
    const bool a = known(0), b = known(1);
    const Operand *destination = inst.num_dst_operands() ? inst.dst_operand(0) : nullptr;
    const auto dest = destination ? destination->to_register_ref() : std::nullopt;
    const auto bit = dest ? index(*dest) : std::nullopt;
    const bool high_only_move = name == "s_mov_b32" && bit == scratch_exec_bit &&
                                destination->has_register_selector() &&
                                destination->encoding_value() == amdgpu::kExecSelectorLast;
    du.defs.for_each([&](RegisterRef r) {
      if (const auto k = index(r); k && (*k != scratch_exec_bit || !high_only_move)) {
        facts.reset(*k);
      }
    });
    if (high_only_move) {
      return facts;
    }
    if (name.starts_with("v_cmpx")) {
      facts[scratch_exec_bit] = old_exec;
    } else if (name.find("saveexec") != std::string_view::npos) {
      // NOT1 complements the old EXEC, NOT0 complements the explicit source.
      if (!bit || *bit == scratch_exec_bit) {
        return {};
      }
      facts[*bit] = old_exec;
      facts[scratch_exec_bit] =
          name == "s_and_saveexec_b32"        ? old_exec || a
          : name == "s_and_not1_saveexec_b32" ? a
          : name == "s_and_not0_saveexec_b32"
              ? old_exec
              : (name == "s_or_saveexec_b32" || name == "s_xor_saveexec_b32") && old_exec && a;
    } else if (bit) {
      // Only explicit scalar destination operands select a low or high dword.
      // V_CMPX writes its implicit EXEC as a subset of the previous mask.
      if (bit == scratch_exec_bit && !low_exec(*destination)) {
        return facts;
      }
      if (name == "s_mov_b32") {
        facts[*bit] = a;
      } else if (name == "s_and_b32") {
        facts[*bit] = a || b;
      } else if (name == "s_and_not1_b32") {
        facts[*bit] = a;
      } else if (name == "s_and_not0_b32") {
        facts[*bit] = b;
      } else if (name == "s_or_b32" || name == "s_xor_b32" || name == "s_cselect_b32") {
        facts[*bit] = a && b;
      }
    }
    return facts;
  }

  bool cdna5_prologue_word(const Instruction &use, RegisterRef high, bool address) {
    const auto key = std::tuple{&use, high.index, address};
    auto [saved, fresh] = scratch_prologue_cache_.try_emplace(key, false);
    if (!fresh) {
      return saved->second;
    }
    // Find the predecessor region before the scratch add. Crossing another
    // function, exhausting the bound, or losing the sole root leaves it unknown.
    std::vector<const BasicBlock *> work{use.parent()};
    std::set<const BasicBlock *> region;
    const BasicBlock *root = nullptr;
    while (!work.empty()) {
      const BasicBlock *block = work.back();
      work.pop_back();
      if (!region.insert(block).second) {
        continue;
      }
      if (region.size() > 2048 || !block->call_edges().empty()) {
        return false;
      }
      if (private_proof_roots_.contains(block) || block->predecessors().empty()) {
        if (root && root != block) {
          return false;
        }
        root = block;
        continue;
      }
      for (const BasicBlock *pred : block->predecessors()) {
        work.push_back(pred);
      }
    }
    if (!root || !root->predecessors().empty()) {
      return false;
    }

    const RegisterRef exec{RegClass::EXEC, 0, 1};
    const Instruction *writer = nullptr;
    unsigned prologue_budget = 96;
    for (const Instruction &inst : root->instructions()) {
      if (!prologue_budget--) {
        break;
      }
      const auto name = inst.mnemonic();
      const auto du = inst_def_use_for_waitcheck(inst, {}, rocjitsu::IsaFamily::Cdna5, 32);
      if (du.defs.intersects(exec) || writes_exec_mask(inst) ||
          name.find("movrel") != std::string_view::npos || name == "s_set_vgpr_msb" ||
          (inst.flags() & INDIRECT_CALL)) {
        break;
      }
      if (!du.defs.intersects(high)) {
        continue;
      }
      if (address) {
        const auto *raw = inst.raw_encoding();
        const auto pair =
            inst.num_dst_operands() ? inst.dst_operand(0)->to_register_ref() : std::nullopt;
        if (name != "v_add_nc_u64_e32" || inst.size() != 4 || !raw ||
            (raw[0] & 0xfe0001ffU) != 0x500000e6U || !pair || pair->width != 2 ||
            pair->cls != RegClass::VGPR || pair->index + 1 != high.index) {
          continue;
        }
        const auto offset = inst.src_operand(1)->to_register_ref();
        if (!offset || offset->cls != RegClass::VGPR || offset->width != 2) {
          continue;
        }
        const RegisterRef offset_high{RegClass::VGPR, static_cast<uint16_t>(offset->index + 1), 1};
        if (cdna5_prologue_word(inst, offset_high, false)) {
          writer = &inst;
          break;
        }
        continue;
      }
      const auto begin = vopd_source_begin(inst, high, "v_dual_lshlrev_b32", 2);
      if (!begin && (name != "v_lshlrev_b32_e32" || inst.size() != 4 ||
                     inst.dst_operand(0)->to_register_ref() != high)) {
        continue;
      }
      const auto source = begin.value_or(0);
      if (inst.src_operand(source)->const_value() != 20) {
        continue;
      }
      const auto lane = inst.src_operand(source + 1)->to_register_ref();
      if (!lane || lane->cls != RegClass::VGPR || lane->width != 1) {
        continue;
      }
      for (auto pos = decltype(root->instructions().begin())(&inst);
           pos != root->instructions().begin();) {
        const Instruction &prior = *--pos;
        if (!inst_def_use_for_waitcheck(prior, {}, rocjitsu::IsaFamily::Cdna5, 32)
                 .defs.intersects(*lane)) {
          continue;
        }
        const auto *raw = prior.raw_encoding();
        if (prior.mnemonic() == "v_mbcnt_lo_u32_b32" && prior.size() == 8 && raw &&
            (raw[0] & 0xffff0000U) == 0xd71f0000U && raw[1] == 0x020100c1U &&
            prior.dst_operand(0)->to_register_ref() == lane) {
          writer = &inst;
        }
        break;
      }
      if (writer) {
        break;
      }
    }
    if (!writer) {
      return false;
    }

    std::map<const BasicBlock *, ScratchMaskFacts> incoming;
    std::deque<const BasicBlock *> queue{root};
    incoming[root].set(scratch_exec_bit);
    bool reached = false;
    unsigned budget = 65536;
    while (!queue.empty()) {
      const BasicBlock *block = queue.front();
      queue.pop_front();
      auto facts = incoming.at(block);
      bool passed_writer = block != root;
      for (const Instruction &inst : block->instructions()) {
        if (!budget--) {
          return false;
        }
        const auto name = inst.mnemonic();
        if ((inst.flags() & INDIRECT_CALL) || name.starts_with("s_call") ||
            name.starts_with("s_swappc") || (name.starts_with("s_setreg") && passed_writer) ||
            name == "s_set_vgpr_msb" || name.find("movrel") != std::string_view::npos) {
          return false;
        }
        if (&inst == &use) {
          if (!passed_writer || !facts[scratch_exec_bit]) {
            return false;
          }
          reached = true;
          break;
        }
        const auto du = inst_def_use_for_waitcheck(inst, {}, rocjitsu::IsaFamily::Cdna5, 32);
        if (passed_writer && du.defs.intersects(high)) {
          return false;
        }
        passed_writer |= &inst == writer;
        facts = transfer_scratch_masks(inst, facts, du);
      }
      // Re-entering this use after a backedge must also preserve its value.
      // The bounded certificate intentionally excludes a use on a cycle.
      if (block == use.parent()) {
        for (const BasicBlock *succ : block->successors()) {
          if (region.contains(succ)) {
            return false;
          }
        }
        continue;
      }
      for (const BasicBlock *succ : block->successors()) {
        if (!region.contains(succ)) {
          continue;
        }
        if (succ == root) {
          return false;
        }
        auto [it, inserted] = incoming.emplace(succ, facts);
        if (!inserted && (it->second & facts) == it->second) {
          continue;
        }
        it->second &= facts;
        queue.push_back(succ);
      }
    }
    return saved->second = reached;
  }

  struct ScratchCallEffect {
    ScratchMaskFacts clobber;
    bool preserves_word = false;
  };

  // A proven direct call may preserve this particular VGPR without promising
  // to preserve any caller-saved SGPR. Check the decoded body and every exit.
  ScratchCallEffect cdna5_scratch_callee(const BasicBlock::CallEdge &edge, RegisterRef word) {
    const auto key = std::tuple{edge.callee, edge.return_sreg, word.index};
    auto [saved, inserted] = scratch_callee_cache_.try_emplace(key);
    if (!inserted) {
      return saved->second;
    }
    ScratchCallEffect effect;
    if (!edge.callee) {
      return effect;
    }
    std::map<const BasicBlock *, ScratchMaskFacts> incoming;
    std::deque<const BasicBlock *> work{edge.callee};
    incoming[edge.callee].set(scratch_exec_bit);
    unsigned budget = 32768;
    bool returned = false;
    const RegisterRef link{RegClass::SGPR, edge.return_sreg, 2};
    while (!work.empty()) {
      const auto *block = work.front();
      work.pop_front();
      auto facts = incoming.at(block);
      if (!block->call_edges().empty()) {
        return {};
      }
      bool ret = false;
      for (const auto &inst : block->instructions()) {
        if (!budget--) {
          return {};
        }
        const auto name = inst.mnemonic();
        if (name == "s_set_pc_i64" || name == "s_setpc_b64") {
          if (&inst != block->terminator() || !inst.num_src_operands() ||
              inst.src_operand(0)->to_register_ref() != link || !facts[scratch_exec_bit]) {
            return {};
          }
          ret = true;
          break;
        }
        if ((inst.flags() & (INDIRECT_BRANCH | INDIRECT_CALL | PROGRAM_TERMINATOR)) ||
            name.starts_with("s_call") || name.starts_with("s_setreg") ||
            name == "s_set_vgpr_msb" || name.find("movrel") != std::string_view::npos) {
          return {};
        }
        const auto du = inst_def_use_for_waitcheck(inst, {}, rocjitsu::IsaFamily::Cdna5, 32);
        if (du.defs.intersects(word) || du.defs.intersects(link)) {
          return {};
        }
        du.defs.for_each([&](RegisterRef r) {
          if (r.cls == RegClass::SGPR) {
            for (size_t i = r.index; i < r.index + r.width && i < scratch_exec_bit; ++i) {
              effect.clobber.set(i);
            }
          }
        });
        facts = transfer_scratch_masks(inst, facts, du);
      }
      if (ret) {
        returned = true;
        continue;
      }
      if (block->successor_issue() != BasicBlock::SuccessorIssue::None ||
          block->successors().empty()) {
        return {};
      }
      for (const auto *succ : block->successors()) {
        auto [it, fresh] = incoming.emplace(succ, facts);
        if (!fresh && (it->second & facts) == it->second) {
          continue;
        }
        it->second &= facts;
        work.push_back(succ);
      }
    }
    effect.preserves_word = returned;
    return saved->second = effect;
  }

  ScratchCallEffect cdna5_scratch_call(const BasicBlock &caller, const Instruction &inst,
                                       RegisterRef word) {
    ScratchCallEffect effect;
    if (&inst != caller.terminator() || caller.call_edges().empty() ||
        (caller.successor_issue() != BasicBlock::SuccessorIssue::None &&
         caller.successor_issue() != BasicBlock::SuccessorIssue::IndirectControlFlow)) {
      return {};
    }
    if (caller.successors().size() != 1) {
      return {};
    }
    if (std::ranges::any_of(caller.call_edges(), [](const BasicBlock::CallEdge &edge) {
          return edge.kind == BasicBlock::CallEdgeKind::IndirectSwapPc;
        })) {
      const auto &fixups = caller.static_indirect_call_fixups();
      if (fixups.empty() || std::ranges::any_of(fixups, [&](const IndirectCallFixup &fixup) {
            return !fixup.source_is_call || fixup.source_incomplete ||
                   std::ranges::none_of(caller.call_edges(), [&](const BasicBlock::CallEdge &edge) {
                     return edge.callee &&
                            edge.callee->start_offset() == fixup.source_target_offset;
                   });
          })) {
        return {};
      }
    }
    for (const auto &edge : caller.call_edges()) {
      if (edge.continuation != caller.successors().front()) {
        return {};
      }
      const auto summary = cdna5_scratch_callee(edge, word);
      if (!summary.preserves_word) {
        return {};
      }
      effect.clobber |= summary.clobber;
      if (edge.return_sreg + 1u >= scratch_exec_bit) {
        return {};
      }
      effect.clobber.set(edge.return_sreg);
      effect.clobber.set(edge.return_sreg + 1);
    }
    effect.preserves_word = true;
    return effect;
  }

  // Find the only reaching physical writer, admitting both masked and
  // unmasked writes as possible clobbers. Then show that every issuing
  // consumer lane was active after that writer. A repeated definition begins
  // a new proof interval; a path reaching a function entry invalidates it.
  bool cdna5_covered_scratch_word(const Instruction &use, RegisterRef word, ScratchWord goal) {
    const auto key = std::tuple{&use, word.index, goal};
    auto [saved, fresh] = scratch_writer_cache_.try_emplace(key, false);
    if (!fresh) {
      return saved->second;
    }
    using Position = std::pair<const BasicBlock *, const Instruction *>;
    const auto next = [](const BasicBlock *block, const Instruction &inst) {
      auto pos = decltype(block->instructions().begin())(&inst);
      return ++pos == block->instructions().end() ? nullptr : &*pos;
    };
    unsigned budget = 65536;
    std::vector<Position> work{{use.parent(), &use}};
    std::set<Position> region;
    const Instruction *writer = nullptr;
    std::map<const Instruction *, ScratchMaskFacts> call_clobbers;
    while (!work.empty()) {
      auto [block, after] = work.back();
      work.pop_back();
      if (!region.emplace(block, after).second) {
        continue;
      }
      if (!budget--) {
        return false;
      }
      const auto &instructions = block->instructions();
      auto pos = after ? decltype(instructions.begin())(after) : instructions.end();
      if (pos == instructions.begin()) {
        if (private_proof_roots_.contains(block) || block->predecessors().empty()) {
          return false;
        }
        for (const auto *pred : block->predecessors()) {
          work.emplace_back(pred, nullptr);
        }
        continue;
      }
      const Instruction &inst = *--pos;
      const auto name = inst.mnemonic();
      if ((inst.flags() & INDIRECT_CALL) || name.starts_with("s_call") ||
          name.starts_with("s_swappc") || name == "s_swap_pc_i64") {
        const auto effect = cdna5_scratch_call(*block, inst, word);
        if (!effect.preserves_word) {
          return false;
        }
        call_clobbers[&inst] = effect.clobber;
      }
      if (name.starts_with("s_setreg") || name == "s_set_vgpr_msb" ||
          name.find("movrel") != std::string_view::npos) {
        return false;
      }
      if (!inst_def_use_for_waitcheck(inst, {}, rocjitsu::IsaFamily::Cdna5, 32)
               .defs.intersects(word)) {
        work.emplace_back(block, &inst);
        continue;
      }
      if (writer && writer != &inst) {
        return false;
      }
      writer = &inst;
    }
    if (!writer) {
      return false;
    }
    const auto *raw = writer->raw_encoding();
    const auto name = writer->mnemonic();
    if (goal == ScratchWord::LaneIndex) {
      if (name != "v_mbcnt_lo_u32_b32" || writer->size() != 8 || !raw ||
          (raw[0] & 0xffff0000U) != 0xd71f0000U || raw[1] != 0x020100c1U ||
          writer->dst_operand(0)->to_register_ref() != word) {
        return false;
      }
    } else if (goal == ScratchWord::OffsetHigh) {
      const auto begin = vopd_source_begin(*writer, word, "v_dual_lshlrev_b32", 2);
      if (!begin && (name != "v_lshlrev_b32_e32" || writer->size() != 4 ||
                     writer->dst_operand(0)->to_register_ref() != word)) {
        return false;
      }
      const auto i = begin.value_or(0);
      const auto lane = writer->src_operand(i + 1)->to_register_ref();
      if (writer->src_operand(i)->const_value() != 20 || !lane || lane->cls != RegClass::VGPR ||
          lane->width != 1 || !cdna5_covered_scratch_word(*writer, *lane, ScratchWord::LaneIndex)) {
        return false;
      }
    } else {
      const auto dst =
          writer->num_dst_operands() ? writer->dst_operand(0)->to_register_ref() : std::nullopt;
      if (goal != ScratchWord::Address || name != "v_add_nc_u64_e32" || writer->size() != 4 ||
          !raw || (raw[0] & 0xfe0001ffU) != 0x500000e6U || !dst || dst->width != 2 ||
          dst->index + 1 != word.index) {
        return false;
      }
      const auto offset = writer->src_operand(1)->to_register_ref();
      if (!offset || offset->cls != RegClass::VGPR || offset->width != 2) {
        return false;
      }
      const RegisterRef high{RegClass::VGPR, static_cast<uint16_t>(offset->index + 1), 1};
      if (!cdna5_covered_scratch_word(*writer, high, ScratchWord::OffsetHigh)) {
        return false;
      }
    }

    // Facts represent subsets of the mask at this particular writer. Join by
    // intersection; forgetting a mask can never promote a previously inactive
    // lane. Propagate only on paths between that writer and the consuming use.
    std::map<Position, ScratchMaskFacts> in;
    std::deque<Position> queue;
    const auto enqueue = [&](Position p, ScratchMaskFacts facts) {
      if (!region.contains(p)) {
        return;
      }
      auto [it, ins] = in.emplace(p, facts);
      if (!ins && (it->second & facts) == it->second) {
        return;
      }
      it->second &= facts;
      queue.push_back(p);
    };
    ScratchMaskFacts initial;
    initial.set(scratch_exec_bit);
    // An SGPR saved just before the writer can cover exactly its issuing
    // lanes. Replay only a straight-line suffix with an unchanged EXEC.
    const auto &writer_block = writer->parent()->instructions();
    const auto end = decltype(writer_block.begin())(writer);
    auto start = end;
    for (unsigned n = 0; n != 64 && start != writer_block.begin(); ++n) {
      auto previous = start;
      const Instruction &inst = *--previous;
      const auto name = inst.mnemonic();
      const auto du = inst_def_use_for_waitcheck(inst, {}, rocjitsu::IsaFamily::Cdna5, 32);
      if (writes_exec_mask(inst) || du.defs.intersects({RegClass::EXEC, 0, 1}) ||
          (inst.flags() & INDIRECT_CALL) || name.starts_with("s_call") ||
          name.starts_with("s_swappc") || name.starts_with("s_setreg") ||
          name == "s_set_vgpr_msb" || name.find("movrel") != std::string_view::npos) {
        break;
      }
      start = previous;
    }
    for (; start != end; ++start) {
      const auto du = inst_def_use_for_waitcheck(*start, {}, rocjitsu::IsaFamily::Cdna5, 32);
      initial = transfer_scratch_masks(*start, initial, du);
    }
    // The writer may itself define an SGPR in a dual-issue slot.
    initial = transfer_scratch_masks(
        *writer, initial, inst_def_use_for_waitcheck(*writer, {}, rocjitsu::IsaFamily::Cdna5, 32));
    enqueue({writer->parent(), next(writer->parent(), *writer)}, initial);
    bool reached = false;
    while (!queue.empty()) {
      auto [block, inst] = queue.front();
      queue.pop_front();
      if (!budget--) {
        return false;
      }
      const auto facts = in.at({block, inst});
      if (inst == &use) {
        if (!facts[scratch_exec_bit]) {
          return false;
        }
        reached = true;
      }
      if (!inst) {
        for (const auto *succ : block->successors()) {
          if (!succ->instructions().empty()) {
            enqueue({succ, &*succ->instructions().begin()}, facts);
          }
        }
      } else {
        if (const auto call = call_clobbers.find(inst); call != call_clobbers.end()) {
          enqueue({block, next(block, *inst)}, facts & ~call->second);
        } else {
          const auto du = inst_def_use_for_waitcheck(*inst, {}, rocjitsu::IsaFamily::Cdna5, 32);
          enqueue({block, next(block, *inst)}, transfer_scratch_masks(*inst, facts, du));
        }
      }
    }
    return saved->second = reached;
  }

  bool cdna5_scratch_definition(const Instruction &inst, RegisterRef word, ScratchWord goal,
                                unsigned &budget) {
    const auto name = inst.mnemonic();
    const auto scratch_base = [](const Operand &source) {
      return source.has_register_selector() &&
             source.encoding_value() == amdgpu::kFlatScratchBaseSelectorFirst;
    };
    const auto trace = [&](const Operand &source, ScratchWord next) {
      const auto ref = source.to_register_ref();
      return ref && ref->width == 1 && cdna5_scratch_word(inst, *ref, next, budget);
    };
    if (goal == ScratchWord::FlatHigh) {
      if (const auto begin = vopd_source_begin(inst, word, "v_dual_cndmask_b32", 2)) {
        // Zero cannot select an enabled LDS aperture. The low word and mask
        // value are immaterial when both possible high words exclude LDS.
        return inst.src_operand(*begin)->const_value() == 0 &&
               trace(*inst.src_operand(*begin + 1), ScratchWord::Address);
      }
      goal = ScratchWord::Address;
    }
    if (goal == ScratchWord::OffsetHigh) {
      const auto begin = vopd_source_begin(inst, word, "v_dual_lshlrev_b32", 2);
      if (begin || (name == "v_lshlrev_b32_e32" && inst.size() == 4 &&
                    inst.dst_operand(0)->to_register_ref() == word)) {
        const auto i = begin.value_or(0);
        return inst.src_operand(i)->const_value() == 20 &&
               trace(*inst.src_operand(i + 1), ScratchWord::LaneIndex);
      }
      return false;
    }
    if (!inst.num_dst_operands()) {
      return false;
    }
    const auto dst = inst.dst_operand(0)->to_register_ref();
    if (!dst || dst->cls != RegClass::VGPR) {
      return false;
    }
    if (goal == ScratchWord::LaneIndex) {
      return name == "v_mbcnt_lo_u32_b32" && *dst == word && inst.size() == 8 &&
             inst.src_operand(0)->const_value() &&
             static_cast<uint32_t>(*inst.src_operand(0)->const_value()) == UINT32_MAX &&
             inst.src_operand(1)->const_value() == 0;
    }
    const bool high_of_pair = dst->width == 2 && word.index == dst->index + 1;
    if (goal == ScratchWord::BaseHigh) {
      return name == "v_mov_b64_e32" && inst.size() == 4 && high_of_pair &&
             scratch_base(*inst.src_operand(0));
    }
    if (name == "v_add_co_ci_u32" && *dst == word && inst.size() == 8) {
      // The carry into this high-word addition is one bit. Even an arbitrary
      // carry plus the shifted wave32 lane stays below the aperture tag.
      return trace(*inst.src_operand(0), ScratchWord::OffsetHigh) &&
             trace(*inst.src_operand(1), ScratchWord::BaseHigh);
    }
    if (name != "v_add_nc_u64_e32" || inst.size() != 4 || !high_of_pair ||
        !scratch_base(*inst.src_operand(0))) {
      return false;
    }
    const auto offset = inst.src_operand(1)->to_register_ref();
    if (!offset || offset->cls != RegClass::VGPR || offset->width != 2) {
      return false;
    }
    const RegisterRef high{RegClass::VGPR, static_cast<uint16_t>(offset->index + 1), 1};
    return cdna5_scratch_word(inst, high, ScratchWord::OffsetHigh, budget) ||
           cdna5_prologue_word(inst, high, false) ||
           cdna5_covered_scratch_word(inst, high, ScratchWord::OffsetHigh);
  }

  bool cdna5_scratch_word(const Instruction &use, RegisterRef word, ScratchWord goal,
                          unsigned &budget) {
    if (!current_kernel_ || word.cls != RegClass::VGPR ||
        word.index >= current_kernel_->min_vgprs) {
      return false;
    }
    using Position = std::tuple<const BasicBlock *, const Instruction *, bool>;
    std::vector<Position> work{{use.parent(), &use, true}};
    std::set<Position> seen;
    bool found = false;
    while (!work.empty()) {
      const auto [block, before, active] = work.back();
      work.pop_back();
      if (!block || !seen.emplace(block, before, active).second) {
        continue;
      }
      const auto &instructions = block->instructions();
      auto pos = before ? decltype(instructions.begin())(before) : instructions.end();
      if (pos == instructions.begin()) {
        if (private_proof_roots_.contains(block) || block->predecessors().empty()) {
          return false;
        }
        for (const BasicBlock *pred : block->predecessors()) {
          work.emplace_back(pred, nullptr, active);
        }
        continue;
      }
      if (!budget) {
        return false;
      }
      --budget;
      const Instruction &inst = *--pos;
      const auto name = inst.mnemonic();
      // A call, register-bank switch or indirect register write can invalidate
      // the assumed physical word; avoid searching across any of them.
      if ((inst.flags() & INDIRECT_CALL) || !block->call_edges().empty() ||
          name.starts_with("s_setreg") || name == "s_set_vgpr_msb" ||
          name.find("movrel") != std::string_view::npos) {
        return false;
      }
      const auto du = inst_def_use_for_waitcheck(inst, {}, rocjitsu::IsaFamily::Cdna5, 32);
      const bool defines_word = du.defs.intersects(word);
      // Ordinary VALU writes are lane-masked. Other operations, such as
      // WRITELANE, can change a VGPR even while that lane is inactive.
      if (!active && defines_word && name != "v_add_nc_u64_e32" && name != "v_lshlrev_b32_e32" &&
          name != "v_mbcnt_lo_u32_b32" && name != "v_mov_b32_e32") {
        return false;
      }
      if (active && defines_word) {
        if (!cdna5_scratch_definition(inst, word, goal, budget)) {
          return false;
        }
        found = true;
        continue;
      }
      if (writes_exec_mask(inst) || du.defs.intersects({RegClass::EXEC, 0, 1})) {
        // Inactive prior lanes cannot become active through an AND/compare.
        // An arbitrary EXEC write may restore them, in which case their old
        // VGPR value survived intervening masked writes.
        const auto exec_source = [&](int i) {
          const Operand &source = *inst.src_operand(i);
          return source.has_register_selector() &&
                 source.encoding_value() == amdgpu::kExecSelectorFirst;
        };
        const bool narrowing = name.starts_with("v_cmpx") || name.starts_with("s_and_saveexec") ||
                               (name == "s_and_b32" && inst.num_src_operands() == 2 &&
                                (exec_source(0) || exec_source(1)));
        if (!narrowing || !active) {
          work.emplace_back(block, &inst, !active);
        }
      }
      work.emplace_back(block, &inst, active);
    }
    return found;
  }

  // Starting in a lane that issued the earlier read, follow bit-preserving
  // EXEC operations until the later use. NOT1 excludes that lane after an OR
  // retained it. All paths to the use must retain the resulting exclusion.
  bool cdna5_disjoint_flat_read(const Instruction &load, const Instruction &use,
                                const std::unordered_set<const BasicBlock *> &region) {
    enum class Membership { Unknown, Included, Excluded };
    using Point = std::tuple<const BasicBlock *, const Instruction *, Membership>;
    std::vector<Point> work{{load.parent(), &load, Membership::Included}};
    std::set<Point> seen;
    bool reached = false;
    while (!work.empty()) {
      const auto [block, after, known] = work.back();
      work.pop_back();
      if (!seen.emplace(block, after, known).second) {
        continue;
      }
      if (seen.size() > 64 || !block->call_edges().empty()) {
        return false;
      }
      const auto &instructions = block->instructions();
      auto it = after ? std::next(decltype(instructions.begin())(after)) : instructions.begin();
      Membership mask = known;
      for (; it != instructions.end(); ++it) {
        const Instruction &inst = *it;
        if (&inst == &use) {
          if (mask != Membership::Excluded) {
            return false;
          }
          reached = true;
          break;
        }
        const auto name = inst.mnemonic();
        if ((inst.flags() & (INDIRECT_CALL | INDIRECT_BRANCH)) || name.starts_with("s_call") ||
            name.starts_with("s_setreg") || name == "s_set_vgpr_msb") {
          return false;
        }
        const auto du = inst_def_use_for_waitcheck(inst, {}, rocjitsu::IsaFamily::Cdna5, 32);
        if (!writes_exec_mask(inst) && !du.defs.intersects({RegClass::EXEC, 0, 1})) {
          continue;
        }
        const auto low = [](const Operand &op) {
          return op.has_register_selector() && op.encoding_value() == amdgpu::kExecSelectorFirst;
        };
        if (name == "s_or_b32" && low(*inst.dst_operand(0)) &&
            (low(*inst.src_operand(0)) || low(*inst.src_operand(1))) &&
            mask == Membership::Included) {
          continue;
        }
        if (name == "s_and_not1_saveexec_b32" && mask == Membership::Included) {
          mask = Membership::Excluded;
        } else if (mask != Membership::Excluded ||
                   !(name.starts_with("v_cmpx") || name == "s_and_saveexec_b32" ||
                     name == "s_and_not0_saveexec_b32")) {
          mask = Membership::Unknown;
        }
      }
      if (it != instructions.end()) {
        continue;
      }
      if (block->successor_issue() != BasicBlock::SuccessorIssue::None) {
        return false;
      }
      for (const BasicBlock *next : block->successors()) {
        if (!region.contains(next)) {
          continue;
        }
        if (next->start_offset() <= block->start_offset()) {
          return false;
        }
        work.emplace_back(next, nullptr, mask);
      }
    }
    return reached;
  }

  // For multiple physical definitions, track the union of lanes covered by
  // any authenticated scratch constructor. An unknown incoming dword starts
  // with empty coverage. Alternate writes are clobbers unless the later FLAT
  // provably issues in disjoint lanes.
  bool cdna5_multiple_scratch_addresses(const Instruction &use, RegisterRef high) {
    std::unordered_set<const BasicBlock *> region;
    std::vector<const BasicBlock *> pending{use.parent()};
    std::deque<const BasicBlock *> queue;
    std::map<const BasicBlock *, ScratchMaskFacts> incoming;
    std::unordered_set<const Instruction *> constructors;
    unsigned count = 0;
    while (!pending.empty()) {
      const BasicBlock *block = pending.back();
      pending.pop_back();
      if (!region.insert(block).second) {
        continue;
      }
      if ((count += block->num_instructions()) > 512) {
        return false;
      }
      bool fresh = private_proof_roots_.contains(block) || block->predecessors().empty();
      if (!fresh) {
        for (const auto *pred : block->predecessors()) {
          if (pred->call_edges().empty()) {
            pending.push_back(pred);
          } else {
            fresh = true;
          }
        }
      }
      if (fresh) {
        incoming.emplace(block, ScratchMaskFacts{});
        queue.push_back(block);
      }
    }
    // Cut only at true call continuations. An unknown incoming physical value
    // is conservative and a later constructor can establish fresh coverage.
    for (const auto *block : region) {
      if (!block->call_edges().empty() ||
          block->successor_issue() != BasicBlock::SuccessorIssue::None) {
        return false;
      }
      for (const auto &inst : block->instructions()) {
        if (&inst == &use) {
          break;
        }
        const auto name = inst.mnemonic();
        const bool replay_control = name == "s_setreg_imm32_b32" && inst.size() == 8 &&
                                    inst.raw_encoding() && inst.raw_encoding()[0] == 0xb9800641U;
        if ((inst.flags() & (INDIRECT_BRANCH | INDIRECT_CALL)) || name.starts_with("s_call") ||
            (name.starts_with("s_setreg") && !replay_control) || name == "s_set_vgpr_msb" ||
            name.find("movrel") != std::string_view::npos) {
          return false;
        }
        const auto du = inst_def_use_for_waitcheck(inst, {}, rocjitsu::IsaFamily::Cdna5, 32);
        if (!du.defs.intersects(high)) {
          continue;
        }
        const auto dst =
            inst.num_dst_operands() ? inst.dst_operand(0)->to_register_ref() : std::nullopt;
        const auto raw = inst.raw_encoding();
        if (name == "v_add_nc_u64_e32" && raw && (raw[0] & 0xfe0001ffU) == 0x500000e6U && dst &&
            dst->cls == RegClass::VGPR && dst->width == 2 && dst->index + 1 == high.index) {
          const auto offset = inst.src_operand(1)->to_register_ref();
          if (!offset || offset->cls != RegClass::VGPR || offset->width != 2) {
            return false;
          }
          const RegisterRef upper{RegClass::VGPR, static_cast<uint16_t>(offset->index + 1), 1};
          if (!cdna5_covered_scratch_word(inst, upper, ScratchWord::OffsetHigh)) {
            return false;
          }
          constructors.insert(&inst);
        } else if (!(name == "flat_load_b64" && cdna5_disjoint_flat_read(inst, use, region))) {
          return false;
        }
      }
    }
    if (constructors.size() < 2) {
      return false;
    }
    bool reached = false;
    unsigned budget = 8192;
    while (!queue.empty()) {
      const auto *block = queue.front();
      queue.pop_front();
      auto facts = incoming.at(block);
      for (const auto &inst : block->instructions()) {
        if (!budget--) {
          return false;
        }
        if (&inst == &use) {
          if (!facts[scratch_exec_bit]) {
            return false;
          }
          reached = true;
          break;
        }
        facts = transfer_scratch_masks(
            inst, facts, inst_def_use_for_waitcheck(inst, {}, rocjitsu::IsaFamily::Cdna5, 32));
        if (constructors.contains(&inst)) {
          facts.set(scratch_exec_bit);
        }
      }
      for (const auto *succ : block->successors()) {
        if (!region.contains(succ)) {
          continue;
        }
        if (block == use.parent()) {
          return false;
        }
        auto [it, fresh] = incoming.emplace(succ, facts);
        if (!fresh && (it->second & facts) == it->second) {
          continue;
        }
        it->second &= facts;
        queue.push_back(succ);
      }
    }
    return reached;
  }

  bool cdna5_flat_uses_scratch(const Instruction &inst, const PendingState &state) {
    if (!current_kernel_ || wavefront_size_ != 32 || !inst.parent() || !state.vgpr_msb.known ||
        state.vgpr_msb.mode != 0) {
      return false;
    }
    if (auto it = private_flat_addresses_.find(&inst); it != private_flat_addresses_.end()) {
      return it->second;
    }
    auto cache = private_flat_addresses_.emplace(&inst, false).first;
    amdgpu::RegisterModifiers modifiers;
    inst.amdgpu_register_modifiers(modifiers);
    if (!modifiers.flat_address || modifiers.flat_scalar_address || modifiers.flat_offset) {
      return false;
    }
    const auto address = modifiers.flat_address->to_register_ref();
    if (!address || address->cls != RegClass::VGPR || address->width != 2) {
      return false;
    }
    unsigned budget = 1500;
    // With no instruction displacement, only the high word can select LDS.
    RegisterRef hi{RegClass::VGPR, static_cast<uint16_t>(address->index + 1), 1};
    cache->second = cdna5_scratch_word(inst, hi, ScratchWord::FlatHigh, budget) ||
                    cdna5_prologue_word(inst, hi, true) ||
                    cdna5_covered_scratch_word(inst, hi, ScratchWord::Address) ||
                    cdna5_multiple_scratch_addresses(inst, hi);
    return cache->second;
  }

  void add_event(PendingState &state, ClassifiedEvent classification, const Instruction &inst,
                 const InstDefUse &du, std::string section_name, uint64_t section_offset,
                 uint64_t file_offset, std::string instruction, rocjitsu::IsaFamily arch,
                 bool record_stats) {
    // A scratch-routed FLAT translation completes on the ordinary VM queue.
    // Its DS issue credit remains independent of this translation obligation.
    if (arch == rocjitsu::IsaFamily::Cdna5 && classification.counter == WaitCounterKind::X &&
        (classification.kind == WaitEventKind::FlatLoad ||
         classification.kind == WaitEventKind::FlatStore) &&
        cdna5_flat_uses_scratch(inst, state)) {
      classification.kind = classification.kind == WaitEventKind::FlatLoad
                                ? WaitEventKind::VmemNoSamplerLoad
                                : WaitEventKind::VmemStore;
    }
    // An issued generic FLAT still occupies both queues. When its tag is
    // proven, only its selected pipeline can supply destination register data.
    if ((classification.counter == WaitCounterKind::Ds ||
         classification.counter == WaitCounterKind::Load) &&
        classification.kind == WaitEventKind::FlatLoad &&
        classification.registers == TrackedRegisterSource::Defs) {
      const auto result_counter = flat_result_counter(inst, arch);
      if (result_counter && classification.counter != *result_counter) {
        classification.registers = TrackedRegisterSource::None;
        classification.check_uses = false;
        classification.check_defs = false;
      }
    }
    if (rejects_memory_destination(inst, state.vgpr_msb, arch)) {
      classification.registers = TrackedRegisterSource::None;
      classification.check_uses = false;
      classification.check_defs = false;
    }
    PendingEvent event;
    event.counter = classification.counter;
    event.kind = classification.kind;
    if (event.kind == WaitEventKind::ValuMatrix) {
      event.wmma_wait_states = wmma_arb_stall_may_be_disabled_
                                   ? 0
                                   : WaitcheckTarget::wmma_valu_wait_states(inst, arch, target_);
      if (event.wmma_wait_states && state.vgpr_msb.known &&
          ordered_xdl(inst, event.kind, target_, wavefront_size_)) {
        event.wmma_operands =
            dense_wmma_operands(inst, state.vgpr_msb.mode, minimum_source_vgprs(arch));
      }
    }
    event.regs = registers_for_event(inst, du, classification, state.vgpr_msb, arch);
    const bool masked_store = event.counter == WaitCounterKind::X && state.m0.count != 1 &&
                              inst.mnemonic().ends_with("_store_block");
    event.may_skip_replay_sources =
        is_xcnt_vmem_event(event) && allocation_dependent_result(inst, du, state.vgpr_msb);
    if (is_xcnt_vmem_event(event) && (masked_store || has_multiple_vgpr_allocations())) {
      const auto guaranteed = inst_def_use_for_waitcheck(
          inst, state.vgpr_msb, arch, wavefront_size_,
          masked_store ? guaranteed_block_mask(state.m0) : state.m0, state.gpr_index, true);
      auto sources = registers_for_event(inst, guaranteed, classification, state.vgpr_msb, arch);
      if (sources != event.regs) {
        const auto it = std::ranges::find(guaranteed_replay_sources_, sources);
        event.guaranteed_replay_sources =
            static_cast<uint32_t>(it - guaranteed_replay_sources_.begin()) + 1;
        if (it == guaranteed_replay_sources_.end()) {
          guaranteed_replay_sources_.push_back(std::move(sources));
        }
      }
    }
    if (classification.registers == TrackedRegisterSource::Defs ||
        classification.registers == TrackedRegisterSource::Uses) {
      const auto access = classification.registers == TrackedRegisterSource::Defs
                              ? WaitcheckAccessKind::Def
                              : WaitcheckAccessKind::Use;
      event.vcc_halves =
          mask_access_halves(RegClass::VCC, inst, du, access, arch, wavefront_size_, state.m0);
      if (event.vcc_halves) {
        event.regs.expand({RegClass::VCC, 0, 1});
      }
    }
    if (classification.registers == TrackedRegisterSource::Defs) {
      if (event.regs.contains({RegClass::EXEC, 0, 1})) {
        event.exec_halves = mask_access_halves(RegClass::EXEC, inst, du, WaitcheckAccessKind::Def,
                                               arch, wavefront_size_);
      }
      if (const auto partial = partial_load_destination(inst, state.vgpr_msb, arch);
          partial && event.regs.contains(partial->reg)) {
        event.partial_reg = partial->reg;
        event.partial_reg_mask = partial->mask;
      }
    }
    event.special_reg = classification.special_reg;
    event.barrier_id = classification.barrier_id;
    event.check_uses = classification.check_uses;
    event.check_defs = classification.check_defs;
    if ((arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
        event.counter == WaitCounterKind::Ds &&
        classification.registers == TrackedRegisterSource::Defs &&
        (event.kind == WaitEventKind::Ds || event.kind == WaitEventKind::FlatLoad)) {
      const auto *issue = inst.amdgpu_memory_issue_info();
      event.implies_active_exec = issue && issue->exec_masked;
    }
    if (event.counter == WaitCounterKind::VmVsrc &&
        event.kind != WaitEventKind::Gfx10ScalarSource) {
      if (state.expert_exec_empty) {
        event.regs = {};
      }
      event.implies_active_exec = !event.regs.none();
    } else if (event.kind == WaitEventKind::Gfx10ScalarSource) {
      // Empty EXEC can reach the scalar-source hazard without proving
      // that the primary counter has a request to drain.
      event.implies_active_exec = state.exec_nonzero;
      const auto addressing = inst.amdgpu_memory_addressing();
      const bool global = addressing == amdgpu::MemoryAddressing::Global;
      if (global && inst.amdgpu_memory_kind() == amdgpu::MemoryKind::Store) {
        event.gfx10_vmem_primary = WaitEventKind::VmemStore;
      } else if ((global || addressing == amdgpu::MemoryAddressing::Flat) &&
                 inst.amdgpu_memory_kind() == amdgpu::MemoryKind::Load && current_kernel_ &&
                 inst.num_dst_operands() == 1 && !(inst.flags() & RESERVES_UNWRITTEN_VGPR)) {
        // An unallocated destination can suppress the request (RDNA 1.0, 3.6.1).
        const auto dst = inst.dst_operand(0)->decoded_vgpr();
        if (dst && dst->index + dst->width <= current_kernel_->min_vgprs) {
          if (!global) {
            event.gfx10_vmem_primary = WaitEventKind::FlatLoad;
          } else if (const auto *issue = inst.amdgpu_memory_issue_info();
                     issue && issue->exec_masked && issue->counter_obligations().size() == 1 &&
                     issue->counter_obligations().front().wait_counter_type() ==
                         amdgpu::WaitCounterType::VMCNT) {
            event.gfx10_vmem_primary = WaitEventKind::VmemNoSamplerLoad;
          }
        }
      }
    }
    event.check_exec_defs = classification.check_exec_defs;
    event.section_name = std::move(section_name);
    event.section_offset = section_offset;
    event.file_offset = file_offset;
    event.instruction = std::move(instruction);
    event.check_memory_order = classification.check_memory_order;
    event.tensor_store_reads_lds_only =
        event.kind == WaitEventKind::TensorLdsStore && tensor_store_reads_lds_only(state, inst);
    event.check_program_end = classification.check_program_end;
    event.check_counter_parity_order = classification.check_counter_parity_order;
    const size_t idx = counter_index(classification.counter);
    if (classification.kind == WaitEventKind::Smem) {
      state.pending_smem[idx] = true;
    }
    const auto units =
        track_issue_units(state, inst, classification, du.defs, arch, wavefront_size_);
    if (!units) {
      return;
    }
    const bool vm_source =
        event.counter == WaitCounterKind::VmVsrc && amdgpu::supports_expert_scheduling(arch);
    const bool allocated = !vm_source || vm_source_results_allocated(inst, arch, state.vgpr_msb,
                                                                     minimum_source_vgprs(arch));
    age_events(state, event, arch, maximum_dependency_wait(arch, event.counter).value(), *units,
               vm_source && dedicated_source_issues(inst), allocated,
               ordered_xdl(inst, event.kind, target_, wavefront_size_));
    if (record_stats && event.counter != WaitCounterKind::VaVdst) {
      ++report_.memory_events_tracked;
    }
    if (event.counter == WaitCounterKind::VaVdst && tracks_d16_halves_) {
      const bool read = classification.registers == TrackedRegisterSource::VectorUses;
      RegisterSet full;
      event.regs.for_each([&](RegisterRef ref) {
        const uint8_t bytes = trans_operand_bytes(inst, ref, read, state.vgpr_msb, arch);
        if (bytes == 0xf) {
          full.expand(ref);
        } else if (bytes) {
          auto part = event;
          part.regs = {};
          part.regs.expand(ref);
          part.partial_reg = ref;
          part.partial_reg_mask =
              ((bytes & 3) ? kVgprLow16Mask : 0) | ((bytes & 12) ? kVgprHigh16Mask : 0);
          materialize_event(state.pending[idx], std::move(part));
        }
      });
      event.regs = std::move(full);
    }
    if (is_counter_token_only(event)) {
      return;
    }
    materialize_event(state.pending[idx], std::move(event));
  }

  static void materialize_event(std::vector<PendingEvent> &pending, PendingEvent event) {
    auto position = std::ranges::lower_bound(pending, event, event_identity_less);
    if (position != pending.end() && same_event_identity(*position, event)) {
      // A reissued store may use a different descriptor from its pending predecessor.
      event.tensor_store_reads_lds_only &= position->tensor_store_reads_lds_only;
      if (event.kind == WaitEventKind::Gfx10ScalarSource) {
        // Reissuing at the same PC cannot give an older skipped-EXEC
        // source a primary counter position.
        event.implies_active_exec &= position->implies_active_exec;
        event.present_on_all_paths &= position->present_on_all_paths;
        event.min_younger = std::min(event.min_younger, position->min_younger);
        event.min_younger_primary =
            std::min(event.min_younger_primary, position->min_younger_primary);
        event.younger_source_primaries &= position->younger_source_primaries;
      }
      *position = std::move(event);
    } else {
      pending.insert(position, std::move(event));
    }
  }

  void analyze_instruction(PendingState &state, const Instruction &inst,
                           const std::string &section_name, uint64_t section_offset,
                           uint64_t file_offset, rocjitsu::IsaFamily arch, bool emit_diagnostics,
                           const DependencyObserver *observe = nullptr) {
    update_vector_skip(state.vector_skip, inst, arch);
    if (inst.is_vskip_affected() && state.vector_skip != false) {
      if (state.vector_skip == true) {
        return;
      }
      // A dynamic MODE bit can bypass this entire instruction, including its
      // counter credit, register effects and embedded wait. Retain both paths.
      PendingState skipped = state;
      state.vector_skip = false;
      analyze_instruction(state, inst, section_name, section_offset, file_offset, arch,
                          emit_diagnostics, observe);
      skipped.vector_skip = true;
      merge_into(state, skipped);
      return;
    }
    const bool record_stats = emit_diagnostics;
    // The cap limits stored details, not detection or the observed count.
    const bool emit_report_diagnostics = emit_diagnostics;
    const bool immediately_after_mode_setreg = std::exchange(state.vgpr_msb_setreg_hazard, false);
    const bool previous_vm_vsrc_zero_wait = std::exchange(state.previous_vm_vsrc_zero_wait, false);
    const bool current_vm_vsrc_zero_wait = is_vm_vsrc_zero_wait(inst);
    if (state.async_barrier_post_wait) {
      if (!current_vm_vsrc_zero_wait && emit_report_diagnostics) {
        emit_async_barrier_pipe_diagnostic(inst, *state.async_barrier_post_wait,
                                           /*missing_after_barrier=*/true, section_offset,
                                           file_offset);
      }
      state.async_barrier_post_wait.reset();
    }
    if (inst.mnemonic() == "s_delay_alu") {
      apply_s_delay_alu(state, inst);
      return;
    }
    apply_due_delay_alu(state);
    auto finish_instruction = [&]() { advance_delay_alu(state); };
    const bool prefetch = arch == rocjitsu::IsaFamily::Cdna5 && is_scalar_prefetch(inst.mnemonic());
    if (prefetch && state.prefetch_enabled == false) {
      finish_instruction();
      return;
    }
    const bool empty_export =
        state.exec_empty && (inst.amdgpu_operation() == amdgpu::Operation::EXP ||
                             inst.amdgpu_operation() == amdgpu::Operation::EXPORT);
    if (empty_export &&
        (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
         arch == rocjitsu::IsaFamily::Rdna4) &&
        !export_issues_without_active_lanes(inst)) {
      finish_instruction();
      return;
    }
    if (apply_sgpr_hazard_ds_nop_cull(state.sgpr_hazards, inst.mnemonic())) {
      clear_va_vdst_hazards(state.va_vdst_hazards);
    }
    apply_xcnt_drain(state, inst, arch, immediately_after_mode_setreg);
    if (inst.is_waitcnt()) {
      if ((emit_report_diagnostics || observe) && relative_wait_operand(inst, arch)) {
        const auto uses = inst_def_use_for_waitcheck(inst, state.vgpr_msb, arch, wavefront_size_,
                                                     state.m0, state.gpr_index);
        if (observe) {
          visit_dependencies(state, inst, uses, {}, arch, *observe);
        }
        if (emit_report_diagnostics) {
          check_dependencies(state, inst, uses, {}, section_offset, file_offset, arch);
        }
      }
      (void)apply_waitcnt(state, inst, arch);
      state.previous_vm_vsrc_zero_wait = current_vm_vsrc_zero_wait;
      finish_instruction();
      return;
    }
    if (apply_vgpr_msb_mode(state, inst, arch, immediately_after_mode_setreg)) {
      finish_instruction();
      return;
    }
    if (const auto mode = expert_scheduling_mode_write(inst, arch)) {
      state.expert_scheduling = *mode;
      if (!mode->enabled) {
        clear_expert_wait_state(state);
      }
    }
    if (wmma_arb_stall_disable_write(inst, arch)) {
      wmma_arb_stall_may_be_disabled_ = true;
      for (auto &event : state.pending[counter_index(WaitCounterKind::VaVdst)]) {
        event.wmma_wait_states = 0;
        event.min_younger_core = 0;
      }
    }
    clear_matching_barrier_scc_write(state, inst);
    // LLVM's AMDGPUWaitSGPRHazards pass models this RDNA4 hardware hazard
    // independently of expert scheduling mode. Do not couple SA_SDST,
    // VA_SDST, or VA_VCC tracking to the expert-only VM/VALU counters.
    if (tracks_gfx12_sgpr_hazards(arch)) {
      apply_sgpr_hazard_memory_cull(state.sgpr_hazards, inst.mnemonic());
    }
    (void)apply_embedded_waitcnt(state, inst, arch);

    InstDefUse du = inst_def_use_for_waitcheck(inst, state.vgpr_msb, arch, wavefront_size_,
                                               state.m0, state.gpr_index);
    if (empty_export) {
      // POS0 and DONE still reserve an export position and protect EXEC when
      // every lane is inactive, but read no enabled VGPR channel.
      du.uses.clear_class(RegClass::VGPR);
      du.uses.clear_class(RegClass::ACC_VGPR);
    }
    auto events = effective_events(inst, state.vgpr_msb, arch);
    apply_admission(state, inst, events, arch, false);
    const bool is_async_barrier = arch == rocjitsu::IsaFamily::Cdna5 &&
                                  inst.mnemonic() == "ds_atomic_async_barrier_arrive_b64";
    if (is_async_barrier && !previous_vm_vsrc_zero_wait && emit_report_diagnostics) {
      const SgprHazardProducer barrier{section_name, section_offset, file_offset,
                                       inst.disassemble()};
      emit_async_barrier_pipe_diagnostic(inst, barrier, /*missing_after_barrier=*/false,
                                         section_offset, file_offset);
    }
    if (!expert_waits_enabled(state)) {
      std::erase_if(
          events, [](const ClassifiedEvent &event) { return event.requires_expert_scheduling(); });
    }
    if (prefetch) {
      if (emit_report_diagnostics) {
        for (const auto &event : state.pending[counter_index(WaitCounterKind::X)]) {
          emit_diagnostic(inst, event, {RegClass::PC, 0, 1}, WaitcheckAccessKind::MemoryOrder, 0,
                          section_offset, file_offset, arch);
        }
      }
    } else {
      apply_implicit_xcnt_ordering(state, inst, du, events, arch);
    }
    if (observe) {
      visit_dependencies(state, inst, du, events, arch, *observe);
    }
    if (emit_report_diagnostics) {
      check_dependencies(state, inst, du, events, section_offset, file_offset, arch);
      if (current_cfg_view_index_) {
        if (auto hazard = partial_forwarding_requirement(
                inst, section_offset, file_offset, section_name, arch, *current_cfg_view_index_)) {
          emit_diagnostic(inst, hazard->event, hazard->reg, WaitcheckAccessKind::Use, 0,
                          section_offset, file_offset, arch);
        }
      }
      if (expert_waits_enabled(state)) {
        check_va_vdst_hazard(state.va_vdst_hazards, inst, du, section_offset, file_offset);
      }
    }
    apply_admission(state, inst, events, arch, true);
    const bool partial_trans = arch == rocjitsu::IsaFamily::Cdna5;
    if ((arch == rocjitsu::IsaFamily::Rdna3 || partial_trans) &&
        (!state.trans_result_hazards.empty() || inst.is_transcendental())) {
      if (emit_report_diagnostics) {
        if (auto hazard =
                trans_result_requirement(state, inst, du, arch, section_offset, file_offset)) {
          emit_diagnostic(inst, hazard->event, hazard->reg, hazard->access, 0, section_offset,
                          file_offset, arch);
        }
      }
      advance_trans_result_hazards(state, inst, du, arch);
      const uint8_t partial_bytes =
          partial_trans && inst.is_transcendental() ? cdna5::true16_destination_bytes(inst) : 0;
      if (!state.exec_empty && inst.is_transcendental() && (!partial_trans || partial_bytes)) {
        const SgprHazardProducer producer{section_name, section_offset, file_offset,
                                          inst.disassemble()};
        du.defs.for_each([&](RegisterRef ref) {
          if (ref.cls != RegClass::VGPR) {
            return;
          }
          const uint8_t bytes = partial_trans
                                    ? partial_bytes
                                    : trans_operand_bytes(inst, ref, false, state.vgpr_msb, arch);
          for (uint16_t half = 0; half < 2; ++half) {
            if (bytes & (half ? 0xc : 0x3)) {
              auto &hazard = state.trans_result_hazards[{
                  static_cast<uint16_t>(2 * ref.index + half), producer}];
              hazard.slots = partial_trans ? cdna5::kPartialTransValuDistance : 6;
            }
          }
        });
      }
    }
    if (tracks_gfx12_sgpr_hazards(arch)) {
      update_sgpr_hazards(state.sgpr_hazards, inst, du, section_name, section_offset, file_offset,
                          emit_report_diagnostics);
    }
    if (expert_waits_enabled(state)) {
      update_va_vdst_hazards(state.va_vdst_hazards, inst, du, section_name, section_offset,
                             file_offset);
    }

    if (is_program_end(inst.mnemonic()) ||
        is_program_path_terminator(inst, arch, /*assume_trap_two_aborts=*/false)) {
      state = {};
      return;
    }

    for (const ClassifiedEvent &event : events) {
      add_event(state, event, inst, du, section_name, section_offset, file_offset,
                inst.disassemble(), arch, record_stats);
    }
    update_scalar_offsets(state, inst, du, arch);
    if (track_gpr_index_) {
      update_gpr_index(state, inst, du, arch);
    }
    const bool writes_exec = writes_exec_mask(inst) || du.defs.contains({RegClass::EXEC, 0, 1}) ||
                             (inst.flags() & INDIRECT_CALL);
    const bool rdna1_wave32 = rdna1_saved_exec_enabled_;
    const auto allocated_sgprs = current_kernel_ && current_kernel_->min_sgprs
                                     ? current_kernel_->min_sgprs
                                     : amdgpu::kVccSelectorFirst;
    bool restores_partition = false;
    if (rdna1_wave32) {
      auto &conditional = state.saved_nonzero_if_exec_empty;
      const auto name = inst.mnemonic();
      const auto available = [&](RegisterRef reg) {
        return reg.index < allocated_sgprs && !state.sgpr_hazards.valu_hazards.test(reg.index) &&
               !state.sgpr_hazards.salu_hazards.test(reg.index) &&
               std::ranges::none_of(state.pending, [&](const auto &queue) {
                 return std::ranges::any_of(queue, [&](const PendingEvent &event) {
                   return event.check_uses &&
                          (event.regs.contains(reg) || event.regs.contains({RegClass::EXEC, 0, 1}));
                 });
               });
      };
      const auto partition = exec_partition_update(
          inst, state.expert_exec_nonzero, state.expert_saved_nonzero_exec, conditional, available);
      restores_partition = partition.restores_exec;
      const bool unknown_transfer = name.starts_with("s_call") || name.starts_with("s_swappc") ||
                                    name.starts_with("s_movrel") || name.starts_with("s_setpc") ||
                                    name.starts_with("s_set_pc") || name.starts_with("s_rfe");
      if (writes_exec || unknown_transfer) {
        conditional.reset();
      } else {
        du.defs.for_each([&](RegisterRef reg) {
          if (reg.cls == RegClass::SGPR) {
            for (unsigned i = reg.index; i < reg.index + reg.width && i < conditional.size(); ++i) {
              conditional.reset(i);
            }
          }
        });
      }
      if (partition.nonzero_if_empty) {
        conditional.set(*partition.nonzero_if_empty);
      }
      if (unknown_transfer) {
        state.expert_saved_nonzero_exec.reset();
        state.expert_exec_nonzero = false;
        state.expert_exec_empty = false;
        state.expert_valu_may_skip = true;
        state.exec_nonzero = false;
        state.exec_empty = false;
      }
    }
    const bool rdna3_wave32 = arch == rocjitsu::IsaFamily::Rdna3 && wavefront_size_ == 32;
    if (!state.trans_result_hazards.empty() || state.trans_exec_copy ||
        (rdna3_wave32 && inst.mnemonic() == "s_mov_b32")) {
      update_trans_exec_mask(state, inst, du.defs, writes_exec, rdna3_wave32, allocated_sgprs);
    }
    if (writes_exec) {
      state.exec_empty = constant_exec_nonzero(inst, wavefront_size_) == false;
    }
    if ((amdgpu::supports_expert_scheduling(arch) || rdna1_wave32) &&
        (writes_exec || state.expert_saved_nonzero_exec.any() ||
         (state.expert_exec_nonzero && inst.mnemonic() == "s_mov_b32"))) {
      update_expert_valu_mask(state, inst, du.defs, wavefront_size_, allocated_sgprs, writes_exec);
      if (restores_partition) {
        state.expert_exec_nonzero = true;
        state.expert_valu_may_skip = false;
      }
    }
    if (flat_issues_both_counters(arch) && writes_exec) {
      if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) {
        for (auto &pending : state.pending[counter_index(WaitCounterKind::Ds)]) {
          pending.implies_active_exec = false;
        }
      }
      state.exec_nonzero =
          constant_exec_nonzero(inst, 32) == true || (rdna1_wave32 && state.expert_exec_nonzero);
      if (amdgpu::supports_expert_scheduling(arch)) {
        const bool preserves = preserves_exec_lanes(inst);
        for (auto &source : state.pending[counter_index(WaitCounterKind::VmVsrc)]) {
          source.implies_active_exec &= preserves;
          source.crossed_exec_expansion = source.implies_active_exec;
        }
      }
    }
    if (is_async_barrier) {
      state.async_barrier_post_wait =
          SgprHazardProducer{section_name, section_offset, file_offset, inst.disassemble()};
    }
    finish_instruction();
  }

  void set_analysis_error(std::string_view section_name, uint64_t section_offset,
                          std::string_view error) {
    report_.supported = false;
    std::ostringstream os;
    os << "decode failed in " << section_name << "+0x" << std::hex << section_offset << ": "
       << error;
    report_.analysis_error = os.str();
  }

  struct SharedParity {
    bool checked = false;
    bool cannot_relax = false;
    bool exact = false;
    bool too_weak = false;
    bool incomplete = false;
    std::optional<WaitcheckCounterUnderaccountingDiagnostic> partial_policy;
    std::optional<WaitcheckCounterUnderaccountingDiagnostic> diagnostic;
  };
  std::map<std::tuple<uint64_t, WaitCounterKind, uint32_t>, SharedParity> shared_parity_;
  bool defer_shared_parity_finalization_ = false;
  WaitcheckReport &report_;
  WaitcheckOptions options_;
  std::unique_ptr<Decoder> decoder_;
  bool track_sgpr_offsets_ = true;
  bool track_gpr_index_ = false;
  bool legacy_sgpr_aliases_ = false;
  rj_code_target_id_t target_ = ROCJITSU_CODE_TARGET_INVALID;
  bool setreg_vgpr_msb_fixup_ = false;
  bool tracks_d16_halves_ = false;
  // Borrowed from the current linear analysis for on-demand parity lookahead.
  std::span<const uint32_t> stream_words_;
  // Intern the exceptional source sets instead of adding another full
  // RegisterSet to every pending event.
  std::vector<RegisterSet> guaranteed_replay_sources_;
  const WaitcheckKernelInfo *current_kernel_ = nullptr;
  uint32_t wavefront_size_ = 64;
  using DiagnosticKey = std::tuple<uint64_t, uint64_t, uint32_t, uint16_t, uint8_t, RegClass,
                                   WaitCounterKind, WaitcheckAccessKind, bool>;
  std::set<DiagnosticKey> instruction_diagnostic_keys_;
  std::set<DiagnosticKey> shared_diagnostic_keys_;
  std::set<std::tuple<std::string, WaitCounterKind, uint64_t, uint64_t, uint64_t, uint32_t,
                      uint32_t, bool>>
      counter_underaccounting_keys_;
  std::span<const uint8_t> image_;
  std::optional<std::map<std::string, uint32_t>> metadata_sizes_;
  bool cfg_has_unknown_successor_ = false;
  bool rdna1_saved_exec_enabled_ = false;
  std::unordered_map<const Instruction *, const Instruction *> nonnull_pc_guards_;
  std::unordered_map<const Instruction *, std::vector<uint16_t>> path_scalar_defs_;
  std::unordered_map<const Instruction *, MaskedSccPredicate> masked_predicates_;
  std::optional<MaskedSccPredicate> repeated_masked_predicate_;
  bool indexed_masked_predicates_ = false;
  bool indexed_loop_parity_ = false;
  std::optional<LoopParity> loop_parity_;
  std::set<uint16_t> path_mask_inputs_;
  std::optional<std::set<uint16_t>> rdna1_scalar_results_;
  std::vector<uint64_t> cfg_ds_wait_offsets_;
  bool cfg_has_scratch_zero_exit_ = false;
  bool cfg_can_resolve_scratch_relative_ = false;
  std::set<uint16_t> path_exec_inputs_;
  std::unordered_set<uint64_t> exec_masked_results_;
  bool cfg_has_mask_branches_ = false;
  bool cfg_has_constant_scc_ = false;
  bool cfg_has_exec_guards_ = false;
  bool cfg_has_salu_exec_write_ = false;
  std::bitset<128> source_save_destinations_;
  bool source_allocation_may_change_ = false;
  bool wmma_arb_stall_may_be_disabled_ = false;
  bool cfg_has_saved_source_exec_ = false;
  std::bitset<128> valu_source_mask_writes_;
  bool cfg_has_scalar_prefetch_ = false;
  bool cfg_has_repeated_exec_filter_ = false;
  std::unordered_set<uint64_t> wave64_guarded_loads_;
  std::vector<std::tuple<size_t, uint64_t, SccPredicate>> path_predicates_;
  std::unordered_map<uint64_t, PathQueryStart> path_query_starts_;
  struct PathWaitFacts {
    uint64_t unordered = 0;
    uint64_t flat_load_routes = 0;
    uint64_t flat_store_routes = 0;
  };
  std::unordered_map<const Instruction *, PathWaitFacts> path_wait_facts_;
  std::map<ResolvedCfgWait, WaitFields> relative_cfg_waits_;
  std::map<ResolvedCfgWait, ScalarOffsetValues> relative_cfg_m0_;
  std::map<ResolvedCfgWait, GprIndexState> indexed_cfg_;
  std::unordered_map<const Instruction *, uint8_t> index_limits_;
  std::map<std::tuple<const Instruction *, uint16_t, ScratchWord>, bool> scratch_writer_cache_;
  std::map<std::tuple<const BasicBlock *, uint16_t, uint16_t>, ScratchCallEffect>
      scratch_callee_cache_;
  std::map<std::tuple<const Instruction *, uint16_t, bool>, bool> scratch_prologue_cache_;
  std::unordered_map<const Instruction *, bool> private_flat_addresses_;
  std::unordered_map<const Instruction *, std::optional<WaitCounterKind>> flat_result_counters_;
  std::map<std::pair<const BasicBlock *, uint16_t>, WaitCounterKind> scalar_apertures_;
  bool has_scalar_aperture_ = false;
  bool check_aperture_guards_ = false;
  std::unordered_set<const BasicBlock *> private_proof_roots_;
  std::vector<CfgBlockView> cfg_views_;
  std::map<std::tuple<uint64_t, size_t, uint64_t>, bool> copy_lane_cache_;
  std::unordered_map<uint64_t, std::optional<FlatPendingRanges>> flat_pending_cache_;
  std::optional<size_t> current_cfg_view_index_;
  std::span<const PendingState> cfg_inputs_;
  std::span<const PendingState> cfg_outputs_;
  bool relative_entry_proven_ = false;
  std::optional<uint64_t> current_function_entry_;
  std::optional<uint16_t> current_call_return_sreg_;
  std::map<std::tuple<uint64_t, uint64_t, WaitCounterKind, bool, bool, uint32_t,
                      std::optional<WaitRange>, std::optional<LaneOperand>, bool, bool,
                      std::optional<MaskedSccPredicate>, std::optional<LoopParity>, WaitEventKind,
                      bool, uint8_t, bool, uint16_t, bool, std::optional<unsigned>>,
           std::optional<bool>>
      feasible_path_cache_;
  std::map<std::vector<size_t>, SharedReachability> reverse_reachability_cache_;
  std::map<std::vector<size_t>, SharedReachability> forward_reachability_cache_;
  size_t reachability_cache_bytes_ = 0;
  std::vector<size_t> cfg_component_;
  std::vector<size_t> dominator_preorder_;
  std::vector<size_t> dominator_subtree_end_;
};

} // namespace

WaitcheckKernelInfo waitcheck_kernel_from_descriptor(
    std::string name, uint64_t descriptor_vaddr, uint64_t entry_text_offset, uint64_t code_size,
    rocjitsu::IsaFamily arch, const amdhsa::kernel_descriptor_t &descriptor) {
  const auto wave = kernel_wavefront_size(arch, descriptor);
  const auto rsrc1 = descriptor.compute_pgm_rsrc1;
  const uint32_t vgprs =
      (1 + RJ_AMDHSA_BITS_GET(rsrc1, amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT)) *
      descriptor_vgpr_count_granule_for_wavefront(arch, wave).value_or(0);
  const uint32_t sgprs = descriptor_sgpr_count(arch, rsrc1);
  uint16_t ordinary = 0, accumulators = 0;
  if (arch == rocjitsu::IsaFamily::Cdna2 || arch == rocjitsu::IsaFamily::Cdna3 ||
      arch == rocjitsu::IsaFamily::Cdna4) {
    ordinary = std::min(vgprs, amdhsa::gfx90a_accum_vgpr_base(descriptor.compute_pgm_rsrc3));
    accumulators = std::min(vgprs - ordinary, amdgpu::ACC_VGPR_OFFSET);
  } else if (arch == rocjitsu::IsaFamily::Cdna5 || arch == rocjitsu::IsaFamily::Rdna3 ||
             arch == rocjitsu::IsaFamily::Rdna3_5 || arch == rocjitsu::IsaFamily::Rdna4) {
    ordinary = vgprs;
  }
  // An ordinary VGPR source beyond ACCUM_OFFSET selects v0 on CDNA2–4.
  // Bound ordinary indices by their own bank, including across aliases.
  const uint32_t source_vgprs = ordinary ? ordinary : vgprs;
  return {std::move(name),
          descriptor_vaddr,
          entry_text_offset,
          code_size,
          wave,
          {},
          source_vgprs,
          source_vgprs,
          sgprs,
          sgprs,
          kernarg_segment_ptr_sgpr(descriptor),
          descriptor.kernarg_size,
          ordinary,
          accumulators,
          kernarg_preload_length(descriptor) != 0};
}

rocjitsu::IsaFamily waitcheck_arch_for_target(rj_code_target_id_t target) {
  switch (target) {
  case ROCJITSU_CODE_TARGET_GFX942:
    return rocjitsu::IsaFamily::Cdna3;
  case ROCJITSU_CODE_TARGET_GFX1100:
    return rocjitsu::IsaFamily::Rdna3;
  case ROCJITSU_CODE_TARGET_GFX1150:
  case ROCJITSU_CODE_TARGET_GFX1151:
    return rocjitsu::IsaFamily::Rdna3_5;
  case ROCJITSU_CODE_TARGET_GFX1200:
  case ROCJITSU_CODE_TARGET_GFX1201:
    return rocjitsu::IsaFamily::Rdna4;
  case ROCJITSU_CODE_TARGET_GFX1250:
  case ROCJITSU_CODE_TARGET_GFX1251:
    return rocjitsu::IsaFamily::Cdna5;
  case ROCJITSU_CODE_TARGET_GFX950:
    return rocjitsu::IsaFamily::Cdna4;
  default:
    return rocjitsu::IsaFamily::Invalid;
  }
}

uint32_t waitcheck_default_wavefront_size(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
                 arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5
             ? 32
             : 64;
}

std::vector<WaitcheckKernelInfo> waitcheck_kernels(const AmdGpuCodeObject &code_object,
                                                   WaitcheckKernelCoverage *coverage) {
  return find_waitcheck_kernels(code_object, waitcheck_arch_for_target(code_object.target_id()),
                                coverage);
}

std::vector<WaitcheckKernelInfo> waitcheck_kernels_exact(const AmdGpuCodeObject &code_object,
                                                         WaitcheckKernelCoverage *coverage) {
  return find_waitcheck_kernels_exact(code_object,
                                      waitcheck_arch_for_target(code_object.target_id()), coverage);
}

WaitcheckReport analyze_waitcnts(std::span<const uint32_t> words, rocjitsu::IsaFamily arch,
                                 WaitcheckOptions options) {
  WaitcheckReport report;
  report.arch = arch;
  if (!is_supported_waitcheck_arch(arch)) {
    report.supported = false;
    report.analysis_error = "unsupported architecture";
    return report;
  }
  if (options.fallback_wavefront_size && *options.fallback_wavefront_size != 32 &&
      *options.fallback_wavefront_size != 64) {
    report.supported = false;
    report.analysis_error = "raw waitcheck stream wavefront size must be 32 or 64";
    return report;
  }

  Analyzer analyzer(report, options);
  if (report.supported) {
    analyzer.analyze_stream(words, arch, ".text", 0);
  }
  return report;
}

namespace {

// Loaded executable bytes need not belong to any section. Check the
// virtual address of the next instruction, including zero-filled segments.
bool text_has_executable_continuation(const CodeObject &object, const Elf64_Ehdr &header) {
  if (object.text_sections().size() != 1) {
    return true;
  }
  const auto &text = *object.text_sections().front();
  if (text.size() > UINT64_MAX - text.vaddr()) {
    return true;
  }
  const uint64_t next = text.vaddr() + text.size();
  const auto contains = [next](uint64_t base, uint64_t size) {
    return next >= base && next - base < size;
  };
  for (const auto *section : object.allocated_executable_sections()) {
    if (contains(section->vaddr(), section->size())) {
      return true;
    }
  }
  const auto image =
      std::span(reinterpret_cast<const uint8_t *>(object.image_data()), object.image_size());
  const auto segments =
      read_elf_table<Elf64_Phdr>(image, header.e_phoff, header.e_phnum, header.e_phentsize);
  return !segments || std::ranges::any_of(*segments, [&](const Elf64_Phdr &segment) {
    return segment.p_type == PT_LOAD && (segment.p_flags & PF_X) &&
           contains(segment.p_vaddr, segment.p_memsz);
  });
}

WaitcheckReport analyze_code_object(const CodeObject &code_object, rocjitsu::IsaFamily arch,
                                    std::optional<uint64_t> selected_kernel_entry,
                                    std::span<const WaitcheckKernelInfo> known_kernels,
                                    bool kernels_known, WaitcheckOptions options,
                                    bool admit_rdna1 = false,
                                    std::optional<uint32_t> selected_wave = std::nullopt) {
  WaitcheckReport report;
  report.arch = arch;
  if (!is_supported_waitcheck_arch(arch) && !(admit_rdna1 && arch == rocjitsu::IsaFamily::Rdna1)) {
    report.supported = false;
    report.analysis_error = "unsupported architecture";
    return report;
  }
  if (options.fallback_wavefront_size && *options.fallback_wavefront_size != 32 &&
      *options.fallback_wavefront_size != 64) {
    report.supported = false;
    report.analysis_error = "fallback waitcheck wavefront size must be 32 or 64";
    return report;
  }
  uint32_t elf_flags = 0;
  uint8_t hsa_abi = 0;
  bool amd_gpu_elf = false;
  bool executable_after_text = false;
  if (code_object.image_size() >= sizeof(Elf64_Ehdr)) {
    Elf64_Ehdr ehdr{};
    std::memcpy(&ehdr, code_object.image_data(), sizeof(ehdr));
    if (std::memcmp(ehdr.e_ident, EI_MAGIC, EI_MAGIC_SIZE) == 0) {
      if (ehdr.e_type == ET_REL) {
        report.supported = false;
        report.analysis_error = "relocatable AMDGPU objects are not final loadable code objects";
        return report;
      }
      if (ehdr.e_machine == EM_AMDGPU && ehdr.e_type == ET_DYN &&
          ehdr.e_ident[EI_CLASS] == ELFCLASS64 && ehdr.e_ident[EI_DATA] == ELFDATA2LSB) {
        amd_gpu_elf = true;
        executable_after_text = text_has_executable_continuation(code_object, ehdr);
        elf_flags = ehdr.e_flags;
        if (ehdr.e_ident[EI_OSABI] == ELFOSABI_AMDGPU_HSA) {
          hsa_abi = ehdr.e_ident[EI_ABIVERSION];
        }
      } else {
        report.supported = false;
        report.analysis_error = "expected a little-endian AMDGPU ELF64 shared object";
        return report;
      }
    }
  }
  if (const auto *amdgpu = dynamic_cast<const AmdGpuCodeObject *>(&code_object);
      amdgpu && amdgpu->target_id() != ROCJITSU_CODE_TARGET_INVALID) {
    if (options.concrete_gpu_target && *options.concrete_gpu_target != amdgpu->target_id()) {
      report.supported = false;
      report.analysis_error = (elf_flags & EF_AMDGPU_MACH) != 0
                                  ? "concrete GPU target conflicts with ELF machine"
                                  : "concrete GPU target conflicts with code object target";
      return report;
    }
    options.concrete_gpu_target = amdgpu->target_id();
  }

  std::vector<WaitcheckKernelInfo> discovered_kernels;
  WaitcheckKernelCoverage coverage;
  if (!kernels_known) {
    const WaitcheckSelection selection{selected_kernel_entry.value_or(0), selected_wave, arch};
    discovered_kernels = find_waitcheck_kernels(code_object, arch, &coverage,
                                                selected_kernel_entry ? &selection : nullptr);
    if (selected_wave && !discovered_kernels.empty()) {
      std::erase_if(discovered_kernels, [&](const WaitcheckKernelInfo &kernel) {
        return kernel.entry_offset != selection.entry_offset ||
               kernel.wavefront_size != *selected_wave;
      });
      if (discovered_kernels.empty() && coverage.unindexed == 0) {
        report.supported = false;
        report.analysis_error = "kernel entry with the requested wave size was not found";
        return report;
      }
    }
  }
  if (coverage.unindexed != 0) {
    report.complete = false;
    report.analysis_error = std::move(coverage.error);
  }
  const std::span<const WaitcheckKernelInfo> kernels =
      kernels_known ? known_kernels : std::span<const WaitcheckKernelInfo>{discovered_kernels};
  report.kernels_discovered = kernels.size() + coverage.unindexed;
  if (coverage.unindexed != 0 && selected_kernel_entry &&
      std::ranges::find(kernels, *selected_kernel_entry, &WaitcheckKernelInfo::entry_offset) ==
          kernels.end()) {
    return report;
  }

  if (!selected_kernel_entry) {
    for (const auto &owned_section : code_object.all_sections()) {
      const Section *section = owned_section.get();
      if ((section->flags() & SHF_EXECINSTR) == 0 || section->size() == 0) {
        continue;
      }
      if (std::ranges::find(code_object.text_sections(), section) !=
          code_object.text_sections().end()) {
        continue;
      }
      // CFG construction only covers text sections. A linear pass through
      // another executable section could miss a branch that skips a wait.
      report.complete = false;
      report.analysis_error =
          "executable section outside waitcheck CFG coverage: " + std::string(section->name());
      return report;
    }
  }

  const uint32_t fallback_wavefront_size =
      options.fallback_wavefront_size.value_or(waitcheck_default_wavefront_size(arch));
  const auto image = std::span(reinterpret_cast<const uint8_t *>(code_object.image_data()),
                               code_object.image_size());
  Analyzer analyzer(report, options, elf_flags, image, hsa_abi);
  if (!report.supported) {
    return report;
  }

  const auto text_file_offset = code_object.text_sections().size() == 1
                                    ? code_object.text_sections().front()->sectionOffset()
                                    : 0;
  const auto text_size =
      code_object.text_sections().size() == 1 ? code_object.text_sections().front()->size() : 0;
  const auto cfg_error = [&](std::string_view message) {
    report.supported = false;
    report.analysis_error = "decode failed while building CFG: " + std::string(message);
  };
  bool descriptorless_without_allocation = false;
  {
    const auto all_function_entries = find_waitcheck_function_entries(code_object);
    const auto abi_function_entries = hsa_abi != 0 ? all_function_entries : std::vector<uint64_t>{};
    const auto function_entries =
        !kernels_known && kernels.empty() ? all_function_entries : std::vector<uint64_t>{};
    const bool has_executable_text = std::ranges::any_of(
        code_object.text_sections(), [](const auto *section) { return section->size() != 0; });
    const bool selected_descriptorless_entry =
        amd_gpu_elf && !kernels_known && kernels.empty() && selected_kernel_entry &&
        std::ranges::find(function_entries, *selected_kernel_entry) == function_entries.end() &&
        has_executable_text;
    if (selected_descriptorless_entry &&
        (code_object.text_sections().size() != 1 || *selected_kernel_entry >= text_size ||
         (*selected_kernel_entry & 3u) != 0)) {
      report.supported = false;
      report.analysis_error = "descriptorless kernel entry is outside aligned executable text";
      return report;
    }
    if (selected_descriptorless_entry && !options.fallback_wavefront_size) {
      report.supported = false;
      report.analysis_error = "descriptorless kernel entry needs an explicit wavefront size";
      return report;
    }
    const bool explicit_descriptorless_entry =
        selected_descriptorless_entry && options.fallback_wavefront_size;
    descriptorless_without_allocation = amd_gpu_elf && kernels.empty() && has_executable_text;
    analyzer.defer_shared_parity_finalization(kernels.size() + function_entries.size() > 1);
    if (kernels_known && kernels.empty()) {
      if (has_executable_text) {
        report.supported = false;
        report.complete = false;
        report.analysis_error = "no kernel descriptors supplied for executable code";
      }
      return report;
    }
    if (selected_kernel_entry &&
        std::ranges::find(kernels, *selected_kernel_entry, &WaitcheckKernelInfo::entry_offset) ==
            kernels.end() &&
        std::ranges::find(function_entries, *selected_kernel_entry) == function_entries.end() &&
        !explicit_descriptorless_entry) {
      report.supported = false;
      report.analysis_error = "kernel entry offset is not present in the code object";
      return report;
    }
    if (kernels.empty() && function_entries.empty() && !explicit_descriptorless_entry) {
      auto blocks = BasicBlock::build_cfg(
          code_object, analyzer.decoder(), arch,
          {.decode_policy = BasicBlock::DecodePolicy::FullSection,
           .target = analyzer.target(),
           .entry_policy = ExternalEntryPolicy::InferPredecessorless,
           .wave_size = static_cast<uint8_t>(fallback_wavefront_size),
           .trap_two_may_resume = !options.assume_trap_two_aborts,
           .register_bounds = IndirectRegisterBounds{minimum_pc_sgprs(arch, nullptr), 0}},
          DecodeErrorEmitter(cfg_error));
      if (blocks.failed()) {
        return report;
      }
      analyzer.set_kernel_context(nullptr);
      analyzer.analyze_cfg(blocks.value(), ".text", text_file_offset, arch, fallback_wavefront_size,
                           text_size, executable_after_text);
    } else {
      // Analyze each kernel independently. Building one combined CFG for a
      // multi-kernel library keeps two large wait states per basic block alive
      // at once; generated Tensile libraries can contain hundreds of kernels.
      const auto analyze_entry = [&](uint64_t entry_offset, const WaitcheckKernelInfo *kernel,
                                     uint32_t wavefront_size) {
        // The compatibility prologue can branch past code exclusive to a
        // preload-capable launch. Both roots belong to the same kernel.
        std::array<uint64_t, 2> roots{entry_offset};
        std::span<const uint64_t> entry(roots.data(), 1);
        if (kernel && kernel->has_kernarg_preload && uses_kernarg_preload_firmware_skip(arch)) {
          if (entry_offset >= text_size || text_size - entry_offset <= kKernargPreloadSkipBytes) {
            cfg_error("kernarg preload firmware entry is outside executable text");
            return;
          }
          roots[1] = entry_offset + kKernargPreloadSkipBytes;
          entry = roots;
        }
        const auto start = std::chrono::steady_clock::now();
        const BasicBlock::BuildOptions cfg_options{
            .target = analyzer.target(),
            .entries = entry,
            .wave_size = static_cast<uint8_t>(wavefront_size),
            .trap_two_may_resume = !options.assume_trap_two_aborts,
            .register_bounds = IndirectRegisterBounds{minimum_pc_sgprs(arch, kernel),
                                                      kernel ? kernel->min_vgprs : 0}};
        auto blocks = BasicBlock::build_cfg(code_object, analyzer.decoder(), arch, cfg_options,
                                            DecodeErrorEmitter(cfg_error));
        if (blocks.failed()) {
          return;
        }
        if (arch == rocjitsu::IsaFamily::Cdna5) {
          retry_gfx1250_indirect_calls(code_object, analyzer.decoder(), cfg_options,
                                       blocks.value());
        }
        analyzer.set_kernel_context(kernel);
        const bool preceding_entries_complete = report.complete;
        report.complete = true;
        analyzer.analyze_cfg(blocks.value(), ".text", text_file_offset, arch, wavefront_size,
                             text_size, executable_after_text, entry,
                             /*non_entry_function=*/kernel == nullptr, abi_function_entries);
        const bool entry_complete = report.complete;
        report.complete &= preceding_entries_complete;
        if (kernel && report.supported && entry_complete && !report.stopped_early) {
          ++report.kernels_analyzed;
          if (options.kernel_analyzed_callback) {
            options.kernel_analyzed_callback();
          }
          if (options.kernel_timing_callback) {
            options.kernel_timing_callback(*kernel,
                                           std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now() - start));
          }
        }
      };
      for (const WaitcheckKernelInfo &kernel : kernels) {
        if (selected_kernel_entry && kernel.entry_offset != *selected_kernel_entry) {
          continue;
        }
        analyze_entry(kernel.entry_offset, &kernel, kernel.wavefront_size);
        if (!report.supported || report.stopped_early) {
          break;
        }
      }
      if (report.supported && !report.stopped_early) {
        for (uint64_t entry_offset : function_entries) {
          if (selected_kernel_entry && entry_offset != *selected_kernel_entry) {
            continue;
          }
          analyze_entry(entry_offset, nullptr, fallback_wavefront_size);
          if (!report.supported || report.stopped_early) {
            break;
          }
        }
      }
      if (explicit_descriptorless_entry && report.supported && !report.stopped_early) {
        analyze_entry(*selected_kernel_entry, nullptr, fallback_wavefront_size);
      }
      if (report.supported && !report.stopped_early) {
        analyzer.finish_shared_parity();
      }
    }
  }
  if (!report.supported) {
    return report;
  }
  if (descriptorless_without_allocation) {
    report.complete = false;
    if (report.analysis_error.empty()) {
      report.analysis_error = selected_kernel_entry && options.fallback_wavefront_size
                                  ? "descriptorless code has no VGPR allocation; wait analysis "
                                    "cannot be complete"
                                  : "descriptorless code needs an explicit entry offset and "
                                    "wavefront size and has no VGPR allocation; wait analysis "
                                    "cannot be complete";
    }
  }
  if (report.stopped_early) {
    return report;
  }
  if (selected_kernel_entry || kernels_known) {
    return report;
  }

  return report;
}

} // namespace

WaitcheckReport analyze_waitcnts(const CodeObject &code_object, rocjitsu::IsaFamily arch,
                                 WaitcheckOptions options) {
  return analyze_code_object(code_object, arch, std::nullopt, {}, false, options);
}

WaitcheckReport analyze_rdna1_waitcnts_for_qualification(const CodeObject &code_object,
                                                         WaitcheckOptions options) {
  return analyze_code_object(code_object, rocjitsu::IsaFamily::Rdna1, std::nullopt, {}, false,
                             options, true);
}

WaitcheckReport analyze_waitcnts_for_kernel(const CodeObject &code_object, rocjitsu::IsaFamily arch,
                                            uint64_t kernel_entry_offset, WaitcheckOptions options,
                                            std::optional<uint32_t> wavefront_size) {
  if (wavefront_size) {
    options.fallback_wavefront_size = wavefront_size;
  }
  return analyze_code_object(code_object, arch, kernel_entry_offset, {}, false, options,
                             /*admit_rdna1=*/false, wavefront_size);
}

WaitcheckReport analyze_waitcnts_for_kernel(const CodeObject &code_object, rocjitsu::IsaFamily arch,
                                            const WaitcheckKernelInfo &kernel,
                                            WaitcheckOptions options) {
  return analyze_code_object(code_object, arch, kernel.entry_offset,
                             std::span<const WaitcheckKernelInfo>{&kernel, 1}, true, options);
}

WaitcheckReport analyze_waitcnts_for_kernels(const CodeObject &code_object,
                                             rocjitsu::IsaFamily arch,
                                             std::span<const WaitcheckKernelInfo> kernels,
                                             WaitcheckOptions options) {
  return analyze_code_object(code_object, arch, std::nullopt, kernels, true, options);
}

} // namespace rocjitsu
