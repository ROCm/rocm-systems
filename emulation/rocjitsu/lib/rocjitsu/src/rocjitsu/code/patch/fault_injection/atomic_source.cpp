// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/atomic_source.h"
#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/analysis/instruction_boundaries.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/kernel_scope.h"
#include "rocjitsu/code/patch/fault_injection/fault_mutation_internal.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocjitsu::fault_mutation_detail {

bool atomic_mnemonic(std::string_view form) {
  if (form.starts_with("flat_atomic") || form.starts_with("global_atomic") ||
      form.starts_with("scratch_atomic") || form.starts_with("buffer_atomic") ||
      form.starts_with("s_atomic")) {
    return true;
  }
  constexpr std::array<std::string_view, 19> ds_prefixes = {
      "ds_add",      "ds_sub",       "ds_rsub",   "ds_inc",       "ds_dec",
      "ds_min",      "ds_max",       "ds_and",    "ds_or",        "ds_xor",
      "ds_mskor",    "ds_cmpstore",  "ds_cmpst",  "ds_storexchg", "ds_condxchg",
      "ds_cond_sub", "ds_sub_clamp", "ds_pk_add", "ds_wrxchg"};
  return std::ranges::any_of(ds_prefixes,
                             [&](std::string_view prefix) { return form.starts_with(prefix); });
}

namespace {
bool supported_wave(IsaFamily arch, const KernelDescriptorInfo &kernel) {
  const uint32_t wave = kernel_wavefront_size(arch, kernel.descriptor);
  if (arch == IsaFamily::Rdna3 || arch == IsaFamily::Rdna4) {
    return wave == 32 || wave == 64;
  }
  if (arch == IsaFamily::Cdna5) {
    return wave == 32;
  }
  return wave == 64 && (kernel.descriptor.kernel_code_properties &
                        amdhsa::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32) == 0;
}

bool valid_extent(const FaultMutationSection &section, uint64_t offset, uint32_t size,
                  std::span<const uint8_t> image) {
  return size && size % sizeof(uint32_t) == 0 && offset <= section.size &&
         size <= section.size - offset && section.file_offset <= image.size() &&
         offset <= image.size() - section.file_offset &&
         size <= image.size() - section.file_offset - offset;
}
} // namespace

FailureOr<AtomicSourceRecord> AtomicSourceRecord::discover(const FaultMutationContext &context,
                                                           std::string_view entry,
                                                           FaultMutationError &error) {
  error = {};
  const rj_code_target_id_t target = context.source().target_id();
  const IsaTargetDescriptor *target_facts = default_isa_target_registry().find(target);
  if (std::ranges::find(kAtomicTargets, target) == kAtomicTargets.end() || !target_facts) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedTarget,
                                 "target has no atomic inventory profile");
  }
  FailureOr<const FaultSourceFacts *> found = context.source_facts(entry, error);
  const KernelOwnership *ownership = nullptr;
  std::optional<std::span<const KernelDescriptorInfo>> owner_kernels;
  std::optional<KernelOwnerFlow> selected_flow;
  size_t selected_owner = 0;
  FaultSourceFacts shared_facts;
  if (found.failed()) {
    if (!context.state_->complete_ownership_needed) {
      return Result::failure();
    }
    FailureOr<const KernelOwnership *> owner_result = context.execution_ownership(error);
    if (owner_result.failed()) {
      return Result::failure();
    }
    ownership = owner_result.value();
    owner_kernels = ownership->kernels();
    if (!owner_kernels) {
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                   "expired atomic owner facts");
    }
    const std::ptrdiff_t matches =
        std::ranges::count_if(*owner_kernels, [&](const KernelDescriptorInfo &kernel) {
          return kernel.kernel_name == entry;
        });
    if (matches == 0) {
      std::string message = "entry must match one exact kernel name; descriptor entries:";
      for (const KernelDescriptorInfo &kernel : *owner_kernels) {
        message += " " + kernel.kernel_name;
      }
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity, std::move(message));
    }
    if (matches > 1) {
      return reject_fault_mutation(error, FaultMutationErrorCode::AmbiguousSelection,
                                   "exact entry name identifies multiple descriptors");
    }
    const std::span<const KernelDescriptorInfo>::iterator kernel =
        std::ranges::find_if(*owner_kernels, [&](const KernelDescriptorInfo &item) {
          return item.kernel_name == entry;
        });
    selected_owner = static_cast<size_t>(kernel - owner_kernels->begin());
    selected_flow = ownership->owner_flow(selected_owner);
    if (!selected_flow) {
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                   "missing atomic owner flow");
    }
    const Section &section = *context.source().text_sections().front();
    TextEditError edit_error;
    const InstructionBoundaries *boundaries =
        context.state_->instrumentor->instruction_boundaries(edit_error);
    if (!boundaries) {
      error = translate_fault_mutation_edit_error(edit_error);
      return Result::failure();
    }
    shared_facts = {.section = {.index = *section.sectionHeaderIndex(),
                                .file_offset = section.sectionOffset(),
                                .vaddr = section.vaddr(),
                                .size = section.size()},
                    .owner = {.entry = kernel->kernel_name,
                              .entry_offset = kernel->entry_text_offset,
                              .descriptor_file_offset = kernel->descriptor_file_offset},
                    .descriptor = *kernel,
                    .blocks = {selected_flow->blocks.begin(), selected_flow->blocks.end()},
                    .boundaries = boundaries};
  }
  error = {};
  const FaultSourceFacts &facts = ownership ? shared_facts : *found.value();
  if (!supported_wave(target_facts->family, facts.descriptor)) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                 "unsupported atomic wave size");
  }
  AtomicSourceRecord record;
  record.source = context.source_;
  record.section = facts.section;
  record.owner = facts.owner;
  const std::span<const uint8_t> image = context.image();
  for (const BasicBlock *block : facts.blocks) {
    for (const Instruction &instruction : block->instructions()) {
      if (instruction.amdgpu_memory_kind() != amdgpu::MemoryKind::Atomic &&
          !atomic_mnemonic(instruction.mnemonic())) {
        continue;
      }
      const uint64_t offset = instruction.src_loc();
      const uint32_t size = instruction.size();
      if (!valid_extent(facts.section, offset, size, image)) {
        return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                     "invalid atomic source extent", offset);
      }
      std::vector<FaultMutationOwner> affected;
      if (ownership) {
        const std::optional<std::span<const KernelExecutionOwner>> owners =
            ownership->owners_at(offset);
        if (!owners || std::ranges::none_of(*owners, [&](const KernelExecutionOwner &owner) {
              return owner.kernel_index == selected_owner;
            })) {
          return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                       "atomic site has incomplete execution owners", offset);
        }
        for (const KernelExecutionOwner &owner : *owners) {
          if (owner.kernel_index >= owner_kernels->size()) {
            return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                         "atomic owner index is out of range", offset);
          }
          const KernelDescriptorInfo &kernel = (*owner_kernels)[owner.kernel_index];
          if (!supported_wave(target_facts->family, kernel)) {
            return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                         "unsupported affected atomic owner wave", offset);
          }
          affected.push_back({.entry = kernel.kernel_name,
                              .entry_offset = kernel.entry_text_offset,
                              .descriptor_file_offset = kernel.descriptor_file_offset});
        }
      } else {
        affected.push_back(facts.owner);
      }
      std::vector<uint32_t> words(size / sizeof(uint32_t));
      std::memcpy(words.data(), image.data() + facts.section.file_offset + offset, size);
      const InstructionBoundaries::Entry *boundary = facts.boundaries->find(offset);
      record.sites.push_back({.offset = offset,
                              .form = std::string(instruction.mnemonic()),
                              .operation = instruction.amdgpu_operation(),
                              .words = std::move(words),
                              .standalone_instruction = boundary && boundary->size == size &&
                                                        !boundary->clause &&
                                                        !boundary->clause_member,
                              .affected_owners = std::move(affected)});
    }
  }
  std::ranges::sort(record.sites, {}, &AtomicSourceSite::offset);
  if (std::ranges::adjacent_find(record.sites, {}, &AtomicSourceSite::offset) !=
      record.sites.end()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::AmbiguousSelection,
                                 "atomic inventory contains duplicate source sites");
  }
  return record;
}

std::optional<size_t> AtomicSourceRecord::index_at(uint64_t offset) const {
  const std::vector<AtomicSourceSite>::const_iterator it =
      std::ranges::lower_bound(sites, offset, {}, &AtomicSourceSite::offset);
  if (it == sites.end() || it->offset != offset) {
    return std::nullopt;
  }
  return static_cast<size_t>(it - sites.begin());
}

FailureOr<size_t> select_atomic_source(const AtomicSourceRecord *inventory,
                                       std::optional<AtomicSourceExact> exact, size_t ordinal,
                                       FaultMutationError &error) {
  error = {};
  if (!inventory || inventory->source.expired()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "source context expired");
  }
  if (exact) {
    const std::optional<size_t> index = inventory->index_at(exact->offset);
    const std::optional<size_t> original =
        exact->record ? exact->record->index_at(exact->offset) : std::nullopt;
    if (index && original && exact->record->source.lock() == inventory->source.lock()) {
      const AtomicSourceSite &candidate = inventory->sites[*index];
      if (candidate == exact->record->sites[*original] &&
          std::ranges::find(candidate.affected_owners, inventory->owner) !=
              candidate.affected_owners.end()) {
        return *index;
      }
    }
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "exact atomic selection does not match source and owner");
  }
  if (inventory->sites.empty()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::NoCandidates,
                                 "no owned atomic site");
  }
  if (ordinal >= inventory->sites.size()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::OrdinalOutOfRange,
                                 "atomic ordinal out of range");
  }
  return ordinal;
}

FailureOr<size_t> identify_atomic_source(const FaultMutationContext &context,
                                         AtomicSourceExact exact, FaultMutationError &error) {
  error = {};
  if (exact.record && exact.record->source.lock().get() == &context.source()) {
    if (const std::optional<size_t> index = exact.record->index_at(exact.offset)) {
      return *index;
    }
  }
  return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                               "selection belongs to another or expired atomic source");
}

Result check_atomic_source(const FaultMutationContext &context, const AtomicSourceRecord &record,
                           const AtomicSourceSite &site, FaultMutationError &error) {
  const uint64_t offset = site.offset;
  const uint32_t size = site.size();
  const std::span<const uint8_t> image = context.image();
  if (!valid_extent(record.section, offset, size, image)) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "invalid atomic extent", offset);
  }
  if (std::memcmp(image.data() + record.section.file_offset + offset, site.words.data(), size) !=
      0) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "atomic source bytes changed", offset);
  }
  std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), context.source().target_id());
  if (!decoder) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "missing atomic decoder", offset);
  }
  const DecodeResult decoded = decoder->decode_window(site.words, offset);
  if (decoded.failed() || static_cast<uint32_t>(decoded.value()->size()) != size ||
      decoded.value()->mnemonic() != site.form ||
      decoded.value()->amdgpu_operation() != site.operation) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "stale atomic form or offset", offset);
  }
  return Result::success();
}

FailureOr<std::vector<uint8_t>> emit_atomic_replacement(const FaultMutationContext &context,
                                                        const AtomicSourceSite &site,
                                                        std::span<const uint32_t> replacement,
                                                        FaultMutationError &error) {
  if (replacement.size() != site.words.size()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "atomic replacement has a different extent", site.offset);
  }
  FailureOr<std::unique_ptr<Instrumentor>> fork = context.fork_instrumentor(error);
  if (fork.failed()) {
    return Result::failure();
  }
  InstructionReplacement edit = {.expected_bytes = std::vector<uint8_t>(site.size()),
                                 .replacement_bytes =
                                     std::vector<uint8_t>(replacement.size_bytes())};
  std::memcpy(edit.expected_bytes.data(), site.words.data(), site.size());
  std::memcpy(edit.replacement_bytes.data(), replacement.data(), replacement.size_bytes());
  std::unique_ptr<Instrumentor> instrumentor = std::move(fork).value();
  instrumentor->add_point({.anchor_offset = site.offset,
                           .kind = InstrumentationKind::ReplaceWithInst,
                           .probe_symbol = {},
                           .probe_args = {},
                           .replacement = std::move(edit)});
  InstrumentedCodeObject applied = instrumentor->patch();
  if (applied.edit_error) {
    error = translate_fault_mutation_edit_error(*applied.edit_error);
    return Result::failure();
  }
  if (!applied.errors.empty()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 applied.errors.front(), site.offset);
  }
  return std::move(applied.elf_bytes);
}

} // namespace rocjitsu::fault_mutation_detail
