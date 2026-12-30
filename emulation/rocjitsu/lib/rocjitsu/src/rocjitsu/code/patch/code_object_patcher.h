// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/result.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rocjitsu {

class AmdGpuCodeObject;
struct KdTranslation;

/// @brief One exact source-to-target offset mapping inside `.text`.
///
/// @details DBT supplies instruction starts and block ends after final kernel
/// placement. The ELF patcher uses these mappings to keep local labels and
/// function symbols attached to relocated code without interpreting the ISA.
struct TextOffsetRelocation {
  uint64_t source_offset = 0;
  uint64_t target_offset = 0;
};

/// @brief One relocated literal64 PC builder whose target is outside `.text`.
struct PcRelativeDataRelocation {
  uint64_t target_getpc_offset = 0;
  uint64_t target_literal_offset = 0;
  uint64_t source_target_vaddr = 0;
};

/// @brief Section-relative location of an address in allocated non-executable storage.
struct AllocatedDataSectionAddress {
  size_t section_index = 0;
  uint64_t section_offset = 0;
};

/// @brief Resolve a data address, including a nonempty section's one-past-end value.
///
/// @details Returns the first allocated, non-executable, nonempty section that contains @p vaddr or
/// ends there. Empty sections do not own an endpoint. If two sections meet at @p vaddr, callers
/// must not rely on which one is returned.
[[nodiscard]] std::optional<AllocatedDataSectionAddress>
resolve_allocated_data_section_address(std::span<const Elf64_Shdr> sections, uint64_t vaddr);

/// @brief Resolve a PC-relative data target without reclassifying an address inside source text.
[[nodiscard]] std::optional<AllocatedDataSectionAddress>
resolve_pc_relative_data_section_address(std::span<const Elf64_Shdr> sections, uint64_t vaddr,
                                         uint64_t text_vaddr, uint64_t text_size);

/// @brief One relocated literal64 PC builder whose target is inside `.text`.
///
/// @details Separate from PcRelativeDataRelocation because the target is named by a final `.text`
/// offset rather than a virtual address: a code target moves with the body that holds it, so it
/// cannot be resolved by locating the section that contains a fixed address. The literal is
/// recomputed as @c target_text_offset - (target_getpc_offset + 4), the distance an `s_get_pc_i64`
/// leaves to be made up, using only offsets within the emitted text.
struct PcRelativeTextRelocation {
  uint64_t target_getpc_offset = 0;
  uint64_t target_literal_offset = 0;
  uint64_t target_text_offset = 0;
};

/// @brief Location of a sidecar kernel descriptor appended into a loaded ELF segment.
struct AppendedSidecarDescriptor {
  uint64_t file_offset = 0;
  uint64_t vaddr = 0;
};

/// @brief Why growing `.text`, or carrying an address across that growth, is refused.
enum class TextGrowthRefusal {
  /// The `.text` header, a LOAD that maps the end of `.text`, or the alignment padding cannot
  /// describe the growth.
  InvalidLayout,
  /// The address is the old end of `.text`, or lies above it and below the first byte that moves.
  /// The plan refuses references into these ranges.
  Hole,
  /// The address lies past the end of the last PT_LOAD, outside the loader's allocation, or too
  /// high in the address space to move.
  PastLoadEnd,
  /// The patcher was not built from a RewritableCodeObject, so nothing has checked that its image
  /// satisfies the ElfAssumption values growth relies on.
  NotRewritable,
};

/// @brief What growing `.text` by a fixed number of bytes moves, decided before any mutation.
///
/// @details CodeObjectPatcher::plan_text_growth() builds a plan from the patcher's current
/// headers, and replace_text() executes it. Allocated storage that starts at or above the old
/// `.text` end moves, in memory by vaddr_delta() and in the file by file_delta(). Addresses move by
/// range rather than by owning section: a PC-relative constant can fold an offset that leaves
/// every section yet still names storage that moves.
class TextGrowthPlan {
public:
  /// @brief Bytes appended to `.text`.
  [[nodiscard]] uint64_t growth() const { return growth_; }

  /// @brief Address of the first byte of `.text`.
  [[nodiscard]] uint64_t text_vaddr() const { return text_vaddr_; }

  /// @brief Address one past the last byte of `.text` before growth.
  [[nodiscard]] uint64_t text_end_vaddr() const { return text_end_vaddr_; }

  /// @brief Distance file content after `.text` moves: growth() padded so that every moved
  /// section and LOAD keeps its alignment.
  [[nodiscard]] uint64_t file_delta() const { return delta_; }

  /// @brief Distance moved storage moves in memory. Equal to file_delta(), so moved LOADs keep
  /// their file-to-address offset.
  [[nodiscard]] uint64_t vaddr_delta() const { return delta_; }

  /// @brief True if the section with header index @p index moves to a new address.
  [[nodiscard]] bool section_moves(size_t index) const;

  /// @brief True if the program header at @p index moves to a new address.
  [[nodiscard]] bool segment_moves(size_t index) const;

  /// @brief True if growth moves any allocated or loaded byte above `.text`, or appends over a
  /// loaded tail of the LOAD that holds `.text`.
  [[nodiscard]] bool moves_storage() const { return moves_storage_; }

  /// @brief Where an address value (a stored pointer or a PC-relative target) points after growth.
  ///
  /// @details Addresses below the old `.text` end are returned unchanged, including addresses
  /// inside `.text`: the plan describes appended code only, so a caller that moves code inside
  /// `.text` owns those. The end of the last LOAD is accepted as the end of a range. @p refusal is
  /// written only when the address is refused.
  [[nodiscard]] FailureOr<uint64_t> relocated(uint64_t vaddr, TextGrowthRefusal &refusal) const;

  /// @brief Where a relocation writes after growth.
  ///
  /// @details A write address names one byte. Unlike relocated(), the first byte of moved storage
  /// moves even when it is also the old `.text` end, and the end of the last LOAD is refused.
  /// @p refusal is written only when the address is refused.
  [[nodiscard]] FailureOr<uint64_t> relocated_place(uint64_t vaddr,
                                                    TextGrowthRefusal &refusal) const;

private:
  friend class CodeObjectPatcher;

  TextGrowthPlan() = default;

  uint64_t growth_ = 0;
  uint64_t delta_ = 0;
  uint64_t text_vaddr_ = 0;
  uint64_t text_end_vaddr_ = 0;
  /// Lowest address of storage that moves; empty when nothing above `.text` moves.
  std::optional<uint64_t> moved_vaddr_;
  /// End of the last PT_LOAD in header order, which ROCr uses to size its allocation.
  std::optional<uint64_t> load_end_;
  bool moves_storage_ = false;
  std::vector<bool> section_moves_;
  std::vector<bool> segment_moves_;
  /// Section and program headers the plan was made from; replace_text() refuses the plan once
  /// they change.
  std::vector<Elf64_Shdr> sections_;
  std::vector<Elf64_Phdr> segments_;
};

/// @brief An ELF layout assumption that rewriting `.text` relies on.
///
/// @details RewritableCodeObject::verify() checks these once on the original image, so the code
/// that grows or rearranges `.text` relies on them instead of checking each layout again. Each
/// value names the readers that need it.
enum class ElfAssumption {
  /// The object contains code: an allocated executable section holds bytes, or a symbol defines a
  /// kernel descriptor ROCr loads (declares_kernel_descriptor(), or any defined
  /// STT_AMDGPU_HSA_KERNEL symbol, whatever its name or binding). ROCr starts a kernel wherever a
  /// descriptor's entry points, so a descriptor with no executable bytes breaks OneExecutableText.
  /// An object with neither has nothing to rewrite, verify() checks nothing else, and each tool
  /// decides what to do with it.
  ContainsCode,
  /// Exactly one section is named `.text`, it holds bytes, exactly one allocated section is
  /// executable, and they are the same section. Text growth moves every other allocated section
  /// above `.text` as data, so a branch into a second executable section would not follow it;
  /// DBT translates and checked edits decode `.text` only.
  OneExecutableText,
  /// The section and program header tables lie in the image, every target-less SHT_RELA holds
  /// Elf64_Rela records inside the image, and every symbol table holds Elf64_Sym records inside
  /// the image. The readers named below walk these tables directly.
  WellFormedTables,
  /// Each SHT_RELA section either has sh_info zero or names a valid target section, and no
  /// target-less SHT_RELA holds an R_AMDGPU_NONE record; ROCr refuses to load an object that
  /// breaks either. SHT_REL sections are not checked; ROCr does not apply them. Readers sort each
  /// relocation section by its target before reading records, and
  /// has_unsupported_relocation_to_text(), which checked edits use, skips a section it cannot
  /// sort, so it would miss that section's references to `.text`.
  RelocationsRocrAccepts,
  /// Every record of a target-less SHT_RELA writes all of its bytes inside one allocated,
  /// non-executable section. The plan moves a write by its address, but the passes that look for
  /// loader writes find them through sections and skip the rest: DBT's code-pointer remap and
  /// entry discovery, and the reference collection of checked edits. A loader write into `.text`
  /// would overwrite rewritten instructions.
  LoaderWritesInData,
  /// No RELATIVE64 addend, and no symbol value plus addend of a record that names a symbol, is the
  /// old `.text` end or lies between it and the first byte that moves. The plan cannot tell
  /// whether a pointer at the old end names the end of `.text` or the storage after it, and grown
  /// `.text` takes over the addresses in between.
  NoPointerAtTextEnd,
  /// Every nonempty LOAD at or above the old `.text` end follows `.text` in the file. Growth
  /// inserts file bytes after `.text` and moves only the LOADs whose bytes follow them; a LOAD
  /// above `.text` whose bytes come first would stay in place while storage moves onto it.
  MovedLoadsFollowText,
  /// No record of a target-less SHT_RELA whose value ROCr computes from its symbol (an
  /// R_AMDGPU_ABS* type, rocr_dynamic_relocation_uses_symbol_value()) names an SHN_ABS symbol.
  /// Growth moves a symbol only with its section, and an absolute symbol has none, so ROCr would
  /// still compute its old address.
  NoAbsoluteSymbolRelocation,
  /// Every STT_OBJECT ROCr loads as a kernel descriptor (declares_kernel_descriptor(): named
  /// `*.kd`, any size, any binding but local) is one the descriptor scan reads
  /// (names_kernel_descriptor(): global or weak, 64 bytes, named `<kernel>.kd`), inside the file
  /// bytes of the section it names (kernel_descriptor_file_offset(); a zero-fill section has
  /// none), outside `.text` by file offset and address, with its entry in `.text`
  /// (kernel_descriptor_entry_vaddr()). The descriptor scan does not read a descriptor that breaks
  /// this, and a rewrite of `.text` would overwrite one stored there; the descriptor repair finds
  /// a descriptor through the section its symbol names. Holding this does not mean every tool
  /// reads the kernel: DBT's descriptor translator currently reads global descriptors only, and a
  /// `.kd` of type STT_AMDGPU_HSA_KERNEL, which ROCr also loads, is not checked.
  ScannableKernelDescriptors,
  /// Every `*.kd` symbol in a section that growth moves names a kernel descriptor the patcher
  /// recognizes and repairs. A descriptor locates its kernel entry by an offset from itself, so a
  /// moved descriptor the patcher leaves alone would start its kernel at the wrong address.
  RepairableMovedDescriptors,
  /// The code object is a linked shared object (ET_DYN), which the AMDHSA ABI requires for loading
  /// (LLVM AMDGPUUsage, `e_type`). In a relocatable object the linker still writes kernel
  /// descriptor entries and PC-relative literals from relocation records; the patcher moves
  /// addresses, symbols and relocation places only in a linked image, and a descriptor entry it
  /// rewrites would be overwritten at link time.
  LinkedSharedObject,
};

/// @brief Refusal text for @p assumption, naming what the image does instead.
[[nodiscard]] std::string_view elf_assumption_message(ElfAssumption assumption);

/// @brief An AmdGpuCodeObject whose image satisfies every ElfAssumption.
///
/// @details Only verify() constructs one, so holding one shows that the checks passed for this
/// object. CodeObjectPatcher grows or rearranges `.text` only for a patcher built from one. It
/// refers to the object and must not outlive it.
class RewritableCodeObject {
public:
  /// @brief Checks every ElfAssumption on @p obj. @p failed is written only on failure, with the
  /// first assumption that does not hold.
  [[nodiscard]] static FailureOr<RewritableCodeObject> verify(const AmdGpuCodeObject &obj,
                                                              ElfAssumption &failed);

  /// @brief The verified object.
  [[nodiscard]] const AmdGpuCodeObject &object() const { return *obj_; }

private:
  explicit RewritableCodeObject(const AmdGpuCodeObject &obj) : obj_(&obj) {}

  const AmdGpuCodeObject *obj_;
};

class CodeObjectPatcher {
public:
  /// @brief A patcher for edits that move no storage, such as kernel descriptor fields;
  /// plan_text_growth() and replace_text() refuse.
  explicit CodeObjectPatcher(const AmdGpuCodeObject &obj);

  /// @brief A patcher that may also grow or rearrange `.text`.
  explicit CodeObjectPatcher(const RewritableCodeObject &obj);

  std::span<uint8_t> text_bytes();
  std::span<const uint8_t> text_bytes() const;

  std::span<const uint8_t> image_bytes() const { return {image_.data(), image_.size()}; }
  /// @brief Validated raw section headers, including SHT_NOBITS entries.
  [[nodiscard]] std::vector<Elf64_Shdr> section_headers() const;
  uint64_t text_offset() const { return text_offset_; }
  uint64_t text_size() const { return text_size_; }

  /// @brief Plan growing `.text` by @p growth bytes without changing the image.
  ///
  /// @details replace_text() executes the same plan for a replacement of text_size() + @p growth
  /// bytes. Refuses with TextGrowthRefusal::InvalidLayout when `.text` has no valid header, a LOAD
  /// that maps the end of `.text` would expose appended bytes at another address, or no padding
  /// keeps the moved sections and LOADs aligned, and with TextGrowthRefusal::NotRewritable unless
  /// the patcher was built from a RewritableCodeObject. @p refusal is written only when planning
  /// fails.
  [[nodiscard]] FailureOr<TextGrowthPlan> plan_text_growth(uint64_t growth,
                                                           TextGrowthRefusal &refusal) const;

  /// @brief Replace the original .text payload with DBT-relocated code.
  ///
  /// @details Updates the .text section size, shifts later file contents, grows
  /// the executable LOAD segment that contains .text, preserves LOAD alignment,
  /// updates moved symbols and relocation places, and keeps descriptor-relative
  /// entries coherent with explicit descriptor patches applied by DBT.
  /// Rejects growth that would extend a divergent LOAD mapping and supported
  /// dynamic relocation writes that overlap final .text after place remapping.
  /// Appended text must also have equivalent file backing in every overlapping
  /// final LOAD mapping, including segments that remain at their original address.
  /// Loaded section backing must remain coherent after movement, and final LOAD
  /// memory extents, including padding, must fit ROCr's combined allocation.
  /// Plans the growth to @p new_text with plan_text_growth() and executes that plan.
  [[nodiscard]] bool replace_text(
      std::span<const uint8_t> new_text,
      std::span<const TextOffsetRelocation> text_relocations = {},
      std::span<const PcRelativeDataRelocation> data_relocations = {},
      std::span<const PcRelativeTextRelocation> code_relocations = {},
      bool require_every_text_symbol_mapped = false,
      const std::unordered_map<uint64_t, uint64_t> *canonical_code_pointer_placement = nullptr);

  /// @brief Replace `.text` as above, executing a plan made by plan_text_growth().
  ///
  /// @details Refuses a plan made for another growth than @p new_text's, a plan whose section or
  /// program headers no longer match this patcher's, because another edit changed the image after
  /// planning, and a plan made for another `.text`. Refuses before any change unless this patcher
  /// was built from a RewritableCodeObject, even for a plan another patcher made.
  [[nodiscard]] bool replace_text(
      std::span<const uint8_t> new_text, const TextGrowthPlan &plan,
      std::span<const TextOffsetRelocation> text_relocations = {},
      std::span<const PcRelativeDataRelocation> data_relocations = {},
      std::span<const PcRelativeTextRelocation> code_relocations = {},
      bool require_every_text_symbol_mapped = false,
      const std::unordered_map<uint64_t, uint64_t> *canonical_code_pointer_placement = nullptr);

  /// @brief Whether a relocation place or supported dynamic write affects .text.
  ///
  /// @details DBT compacts/expands/moves instructions within .text but does not
  /// remap relocation places that land in .text — replace_text() only shifts
  /// relocation offsets for whole sections moved *after* .text. An in-.text
  /// relocation would therefore be applied to the wrong translated bytes.
  /// Supported ROCr dynamic writes also reject when their complete write
  /// interval enters .text from before it, or its end address overflows.
  /// Other forms retain the existing place-based check.
  /// R_AMDGPU_NONE performs no write at its relocation place. Runtime acceptance
  /// of that record is checked separately by has_rocr_rejected_none_relocation().
  /// BinaryTranslator and shared BI admission fail closed on these inputs.
  [[nodiscard]] bool has_relocations_within_text() const;

  /// @brief True if ROCr cannot resolve an ET_DYN SHT_RELA section target.
  ///
  /// @details ROCr accepts section zero as the target-less dynamic form and a
  /// valid non-null section as an explicit target. A nonzero SHT_NULL target or
  /// an out-of-range sh_info fails before relocation records are dispatched.
  [[nodiscard]] bool has_malformed_rocr_relocation_section() const;

  /// @brief True if ROCr rejects an R_AMDGPU_NONE record before DBT can rewrite the image.
  ///
  /// @details Target-less SHT_RELA sections in ET_DYN code objects are processed as
  /// dynamic relocations, where ROCr has no R_AMDGPU_NONE case. Detect those records by
  /// section mode and type alone, before consulting their place or symbol metadata.
  /// Malformed section metadata is owned by has_malformed_rocr_relocation_section().
  [[nodiscard]] bool has_rocr_rejected_none_relocation() const;

  /// @brief True if any relocation references .text in a form DBT cannot remap.
  ///
  /// @details DBT can remap zero-addend RELA references to ordinary symbols
  /// defined in .text by updating the symbol value, and symbol-less
  /// R_AMDGPU_RELATIVE64 references by updating their explicit addend. Section
  /// symbols, REL records with implicit addends, and named-symbol references
  /// with nonzero addends require relocation-specific address reconstruction
  /// that is not implemented. BinaryTranslator uses this predicate to reject
  /// only those unsupported forms while allowing relocation-backed function
  /// tables that the text offset map can update safely.
  [[nodiscard]] bool has_unsupported_relocation_to_text() const;

  /// @brief Raw .text offsets referenced by RELATIVE64 addends, including records that name a
  /// symbol, which ROCr ignores for this type.
  /// @details Collects references across ELF types when the shared relocation-place policy
  /// classifies their storage as allocated. Unlike function-entry discovery, retains interior
  /// and unaligned destinations for byte-edit preflight.
  /// This query does not replace the existing malformed/unsupported relocation checks.
  [[nodiscard]] std::vector<uint64_t> relative_text_addend_offsets() const;

  void update_elf_flags(uint32_t new_flags);

  [[nodiscard]] bool patch_kernel_descriptor(uint64_t file_offset,
                                             std::span<const uint8_t> descriptor);

  /// @brief Patch a planned descriptor and its matching numeric metadata together.
  /// @details The caller encodes architecture-specific allocation fields in the
  /// descriptor. Missing metadata or insufficient note padding reject before
  /// either representation changes. Absent register counts retain their fields.
  [[nodiscard]] bool patch_kernel_resources(const KernelDescriptorInfo &kernel,
                                            const amdhsa::kernel_descriptor_t &descriptor,
                                            std::optional<uint32_t> sgprs,
                                            std::optional<uint32_t> vgprs,
                                            std::string *error = nullptr);

  /// @brief Apply a descriptor translation plan to the in-memory ELF image.
  ///
  /// KernelDescriptorTranslator owns the resource/ABI decision. BinaryTranslator
  /// owns text relocation and any local prologue layout. The patcher only
  /// mutates descriptor bytes and redirects the descriptor to the already-known
  /// relocated entry offset.
  ///
  /// @p code_end_text_offset is where the translated code ends in `.text`; see
  /// redirect_kernel_entry().
  [[nodiscard]] bool apply_kernel_descriptor_translation(const KdTranslation &translation,
                                                         rocjitsu::IsaFamily target_arch,
                                                         uint64_t code_end_text_offset);

  /// @brief Append non-symbolized sidecar descriptors in loaded memory after .text.
  ///
  /// @details Sidecar descriptors must be visible to the GPU loader, but they
  /// do not need to be discoverable through the AMDHSA symbol table. The patcher
  /// therefore places descriptor bytes in the executable LOAD tail immediately
  /// after the translated .text payload, without growing the .text section
  /// itself. Runtime metadata records the returned virtual addresses.
  [[nodiscard]] std::optional<std::vector<AppendedSidecarDescriptor>>
  append_sidecar_descriptor_translations(std::span<const KdTranslation> translations,
                                         rocjitsu::IsaFamily target_arch, uint64_t alignment = 64);

  /// @brief Append a named, non-allocated ELF section without moving loadable bytes.
  ///
  /// @details DBT runtime metadata must not perturb code-object load addresses:
  /// ROCR and the kernel descriptor ABI have already consumed those addresses.
  /// This helper appends the payload, a copied section-string table, and a new
  /// section-header table at EOF. Program headers and allocated sections are
  /// left untouched, so the new section is available to tools and rocjitsu's
  /// own loader-side metadata parser but is not mapped into GPU code memory.
  [[nodiscard]] bool append_nonalloc_section(std::string_view name,
                                             std::span<const uint8_t> contents,
                                             uint64_t alignment = 1);

  /// @brief Redirect one kernel descriptor from @p old_entry_text_offset to @p
  /// new_entry_text_offset, in a `.text` whose code ends at @p
  /// code_end_text_offset (before any code-end padding).
  ///
  /// AMDHSA stores the entry as a signed KD-relative byte offset. The
  /// text-offset delta is the same delta in KD-relative coordinates, so the
  /// patcher does not need symbol virtual addresses here.
  ///
  /// A GFX11+ wave prefetches INST_PREF_SIZE instruction-cache lines from its
  /// entry at launch, and a prefetch past the loaded code object faults. The
  /// compiler sized it for the original entry, so when the entry moves on a
  /// GFX11+ target it is lowered to the lines from the new entry's line to the
  /// end of the code, and never raised.
  ///
  /// @returns false if the descriptor does not fit in the image, or if the new
  /// entry is at or past @p code_end_text_offset.
  [[nodiscard]] bool redirect_kernel_entry(uint64_t descriptor_file_offset,
                                           uint64_t old_entry_text_offset,
                                           uint64_t new_entry_text_offset,
                                           uint64_t code_end_text_offset, rocjitsu::IsaFamily arch);

  std::vector<uint8_t> emit() const &;
  std::vector<uint8_t> emit() &&;

private:
  std::vector<uint8_t> image_;
  /// Built from a RewritableCodeObject; required to plan or replace `.text`.
  bool rewritable_ = false;
  std::optional<size_t> text_section_index_;
  uint64_t text_offset_;
  uint64_t text_size_;
  uint64_t text_vaddr_;
  uint64_t text_tail_size_;
};

} // namespace rocjitsu
