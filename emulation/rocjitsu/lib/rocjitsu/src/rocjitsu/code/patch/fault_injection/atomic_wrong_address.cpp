// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/atomic_wrong_address.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/patch/fault_injection/atomic_legacy_fields.h"
#include "rocjitsu/code/patch/fault_injection/atomic_source.h"
#include "rocjitsu/code/patch/fault_injection/fault_mutation_internal.h"
#include "rocjitsu/isa/arch/amdgpu/shared/ds_offset_encoded_fields.h"
#include "rocjitsu/isa/arch/amdgpu/shared/memory_displacement_encoded_fields.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocjitsu {

using fault_mutation_detail::AtomicSourceExact;
using fault_mutation_detail::AtomicSourceRecord;
using fault_mutation_detail::AtomicSourceSite;

struct AtomicRecord {
  AtomicSourceRecord physical;
  std::vector<AtomicSite> sites;
};

const FaultMutationOwner *AtomicSelection::owner() const {
  return record_ ? &record_->physical.owner : nullptr;
}

namespace {

bool modern_atomic_target(rj_code_target_id_t target) {
  return target == ROCJITSU_CODE_TARGET_GFX1200 || target == ROCJITSU_CODE_TARGET_GFX1201 ||
         target == ROCJITSU_CODE_TARGET_GFX1250 || target == ROCJITSU_CODE_TARGET_GFX1251;
}

bool flat_like_atomic(std::string_view form) {
  return form.starts_with("flat_atomic") || form.starts_with("global_atomic");
}

uint32_t atomic_alignment(amdgpu::Operation operation) {
  // Alignment follows the memory element, not CAS's two-element input or the
  // scalar type of a packed operation. Unknown operations have no recipe.
  switch (operation) {
  case amdgpu::Operation::FLAT_ATOMIC_ADD_F32:
  case amdgpu::Operation::FLAT_ATOMIC_ADD_U32:
  case amdgpu::Operation::FLAT_ATOMIC_AND_B32:
  case amdgpu::Operation::FLAT_ATOMIC_CMPSWAP_B32:
  case amdgpu::Operation::FLAT_ATOMIC_COND_SUB_U32:
  case amdgpu::Operation::FLAT_ATOMIC_DEC_U32:
  case amdgpu::Operation::FLAT_ATOMIC_INC_U32:
  case amdgpu::Operation::FLAT_ATOMIC_MAX_I32:
  case amdgpu::Operation::FLAT_ATOMIC_MAX_NUM_F32:
  case amdgpu::Operation::FLAT_ATOMIC_MAX_U32:
  case amdgpu::Operation::FLAT_ATOMIC_MIN_I32:
  case amdgpu::Operation::FLAT_ATOMIC_MIN_NUM_F32:
  case amdgpu::Operation::FLAT_ATOMIC_MIN_U32:
  case amdgpu::Operation::FLAT_ATOMIC_OR_B32:
  case amdgpu::Operation::FLAT_ATOMIC_PK_ADD_BF16:
  case amdgpu::Operation::FLAT_ATOMIC_PK_ADD_F16:
  case amdgpu::Operation::FLAT_ATOMIC_SUB_CLAMP_U32:
  case amdgpu::Operation::FLAT_ATOMIC_SUB_U32:
  case amdgpu::Operation::FLAT_ATOMIC_SWAP_B32:
  case amdgpu::Operation::FLAT_ATOMIC_XOR_B32:
  case amdgpu::Operation::GLOBAL_ATOMIC_ADD_F32:
  case amdgpu::Operation::GLOBAL_ATOMIC_ADD_U32:
  case amdgpu::Operation::GLOBAL_ATOMIC_AND_B32:
  case amdgpu::Operation::GLOBAL_ATOMIC_CMPSWAP_B32:
  case amdgpu::Operation::GLOBAL_ATOMIC_COND_SUB_U32:
  case amdgpu::Operation::GLOBAL_ATOMIC_DEC_U32:
  case amdgpu::Operation::GLOBAL_ATOMIC_INC_U32:
  case amdgpu::Operation::GLOBAL_ATOMIC_MAX_I32:
  case amdgpu::Operation::GLOBAL_ATOMIC_MAX_NUM_F32:
  case amdgpu::Operation::GLOBAL_ATOMIC_MAX_U32:
  case amdgpu::Operation::GLOBAL_ATOMIC_MIN_I32:
  case amdgpu::Operation::GLOBAL_ATOMIC_MIN_NUM_F32:
  case amdgpu::Operation::GLOBAL_ATOMIC_MIN_U32:
  case amdgpu::Operation::GLOBAL_ATOMIC_OR_B32:
  case amdgpu::Operation::GLOBAL_ATOMIC_PK_ADD_BF16:
  case amdgpu::Operation::GLOBAL_ATOMIC_PK_ADD_F16:
  case amdgpu::Operation::GLOBAL_ATOMIC_SUB_CLAMP_U32:
  case amdgpu::Operation::GLOBAL_ATOMIC_SUB_U32:
  case amdgpu::Operation::GLOBAL_ATOMIC_SWAP_B32:
  case amdgpu::Operation::GLOBAL_ATOMIC_XOR_B32:
  case amdgpu::Operation::BUFFER_ATOMIC_ADD_F32:
  case amdgpu::Operation::BUFFER_ATOMIC_ADD_U32:
  case amdgpu::Operation::BUFFER_ATOMIC_AND_B32:
  case amdgpu::Operation::BUFFER_ATOMIC_CMPSWAP_B32:
  case amdgpu::Operation::BUFFER_ATOMIC_COND_SUB_U32:
  case amdgpu::Operation::BUFFER_ATOMIC_DEC_U32:
  case amdgpu::Operation::BUFFER_ATOMIC_INC_U32:
  case amdgpu::Operation::BUFFER_ATOMIC_MAX_I32:
  case amdgpu::Operation::BUFFER_ATOMIC_MAX_NUM_F32:
  case amdgpu::Operation::BUFFER_ATOMIC_MAX_U32:
  case amdgpu::Operation::BUFFER_ATOMIC_MIN_I32:
  case amdgpu::Operation::BUFFER_ATOMIC_MIN_NUM_F32:
  case amdgpu::Operation::BUFFER_ATOMIC_MIN_U32:
  case amdgpu::Operation::BUFFER_ATOMIC_OR_B32:
  case amdgpu::Operation::BUFFER_ATOMIC_PK_ADD_BF16:
  case amdgpu::Operation::BUFFER_ATOMIC_PK_ADD_F16:
  case amdgpu::Operation::BUFFER_ATOMIC_SUB_CLAMP_U32:
  case amdgpu::Operation::BUFFER_ATOMIC_SUB_U32:
  case amdgpu::Operation::BUFFER_ATOMIC_SWAP_B32:
  case amdgpu::Operation::BUFFER_ATOMIC_XOR_B32:
  case amdgpu::Operation::BUFFER_ATOMIC_ADD:
  case amdgpu::Operation::BUFFER_ATOMIC_AND:
  case amdgpu::Operation::BUFFER_ATOMIC_CMPSWAP:
  case amdgpu::Operation::BUFFER_ATOMIC_DEC:
  case amdgpu::Operation::BUFFER_ATOMIC_INC:
  case amdgpu::Operation::BUFFER_ATOMIC_OR:
  case amdgpu::Operation::BUFFER_ATOMIC_SMAX:
  case amdgpu::Operation::BUFFER_ATOMIC_SMIN:
  case amdgpu::Operation::BUFFER_ATOMIC_SUB:
  case amdgpu::Operation::BUFFER_ATOMIC_SWAP:
  case amdgpu::Operation::BUFFER_ATOMIC_UMAX:
  case amdgpu::Operation::BUFFER_ATOMIC_UMIN:
  case amdgpu::Operation::BUFFER_ATOMIC_XOR:
  case amdgpu::Operation::FLAT_ATOMIC_ADD:
  case amdgpu::Operation::FLAT_ATOMIC_AND:
  case amdgpu::Operation::FLAT_ATOMIC_CMPSWAP:
  case amdgpu::Operation::FLAT_ATOMIC_DEC:
  case amdgpu::Operation::FLAT_ATOMIC_INC:
  case amdgpu::Operation::FLAT_ATOMIC_OR:
  case amdgpu::Operation::FLAT_ATOMIC_SMAX:
  case amdgpu::Operation::FLAT_ATOMIC_SMIN:
  case amdgpu::Operation::FLAT_ATOMIC_SUB:
  case amdgpu::Operation::FLAT_ATOMIC_SWAP:
  case amdgpu::Operation::FLAT_ATOMIC_UMAX:
  case amdgpu::Operation::FLAT_ATOMIC_UMIN:
  case amdgpu::Operation::FLAT_ATOMIC_XOR:
  case amdgpu::Operation::GLOBAL_ATOMIC_ADD:
  case amdgpu::Operation::GLOBAL_ATOMIC_AND:
  case amdgpu::Operation::GLOBAL_ATOMIC_CMPSWAP:
  case amdgpu::Operation::GLOBAL_ATOMIC_DEC:
  case amdgpu::Operation::GLOBAL_ATOMIC_INC:
  case amdgpu::Operation::GLOBAL_ATOMIC_OR:
  case amdgpu::Operation::GLOBAL_ATOMIC_SMAX:
  case amdgpu::Operation::GLOBAL_ATOMIC_SMIN:
  case amdgpu::Operation::GLOBAL_ATOMIC_SUB:
  case amdgpu::Operation::GLOBAL_ATOMIC_SWAP:
  case amdgpu::Operation::GLOBAL_ATOMIC_UMAX:
  case amdgpu::Operation::GLOBAL_ATOMIC_UMIN:
  case amdgpu::Operation::GLOBAL_ATOMIC_XOR:
    return 4;
  case amdgpu::Operation::FLAT_ATOMIC_ADD_F64:
  case amdgpu::Operation::FLAT_ATOMIC_ADD_U64:
  case amdgpu::Operation::FLAT_ATOMIC_AND_B64:
  case amdgpu::Operation::FLAT_ATOMIC_CMPSWAP_B64:
  case amdgpu::Operation::FLAT_ATOMIC_DEC_U64:
  case amdgpu::Operation::FLAT_ATOMIC_INC_U64:
  case amdgpu::Operation::FLAT_ATOMIC_MAX_I64:
  case amdgpu::Operation::FLAT_ATOMIC_MAX_NUM_F64:
  case amdgpu::Operation::FLAT_ATOMIC_MAX_U64:
  case amdgpu::Operation::FLAT_ATOMIC_MIN_I64:
  case amdgpu::Operation::FLAT_ATOMIC_MIN_NUM_F64:
  case amdgpu::Operation::FLAT_ATOMIC_MIN_U64:
  case amdgpu::Operation::FLAT_ATOMIC_OR_B64:
  case amdgpu::Operation::FLAT_ATOMIC_SUB_U64:
  case amdgpu::Operation::FLAT_ATOMIC_SWAP_B64:
  case amdgpu::Operation::FLAT_ATOMIC_XOR_B64:
  case amdgpu::Operation::GLOBAL_ATOMIC_ADD_F64:
  case amdgpu::Operation::GLOBAL_ATOMIC_ADD_U64:
  case amdgpu::Operation::GLOBAL_ATOMIC_AND_B64:
  case amdgpu::Operation::GLOBAL_ATOMIC_CMPSWAP_B64:
  case amdgpu::Operation::GLOBAL_ATOMIC_DEC_U64:
  case amdgpu::Operation::GLOBAL_ATOMIC_INC_U64:
  case amdgpu::Operation::GLOBAL_ATOMIC_MAX_I64:
  case amdgpu::Operation::GLOBAL_ATOMIC_MAX_NUM_F64:
  case amdgpu::Operation::GLOBAL_ATOMIC_MAX_U64:
  case amdgpu::Operation::GLOBAL_ATOMIC_MIN_I64:
  case amdgpu::Operation::GLOBAL_ATOMIC_MIN_NUM_F64:
  case amdgpu::Operation::GLOBAL_ATOMIC_MIN_U64:
  case amdgpu::Operation::GLOBAL_ATOMIC_ORDERED_ADD_B64:
  case amdgpu::Operation::GLOBAL_ATOMIC_OR_B64:
  case amdgpu::Operation::GLOBAL_ATOMIC_SUB_U64:
  case amdgpu::Operation::GLOBAL_ATOMIC_SWAP_B64:
  case amdgpu::Operation::GLOBAL_ATOMIC_XOR_B64:
  case amdgpu::Operation::BUFFER_ATOMIC_ADD_F64:
  case amdgpu::Operation::BUFFER_ATOMIC_ADD_U64:
  case amdgpu::Operation::BUFFER_ATOMIC_AND_B64:
  case amdgpu::Operation::BUFFER_ATOMIC_CMPSWAP_B64:
  case amdgpu::Operation::BUFFER_ATOMIC_DEC_U64:
  case amdgpu::Operation::BUFFER_ATOMIC_INC_U64:
  case amdgpu::Operation::BUFFER_ATOMIC_MAX_I64:
  case amdgpu::Operation::BUFFER_ATOMIC_MAX_NUM_F64:
  case amdgpu::Operation::BUFFER_ATOMIC_MAX_U64:
  case amdgpu::Operation::BUFFER_ATOMIC_MIN_I64:
  case amdgpu::Operation::BUFFER_ATOMIC_MIN_NUM_F64:
  case amdgpu::Operation::BUFFER_ATOMIC_MIN_U64:
  case amdgpu::Operation::BUFFER_ATOMIC_OR_B64:
  case amdgpu::Operation::BUFFER_ATOMIC_SUB_U64:
  case amdgpu::Operation::BUFFER_ATOMIC_SWAP_B64:
  case amdgpu::Operation::BUFFER_ATOMIC_XOR_B64:
  case amdgpu::Operation::BUFFER_ATOMIC_ADD_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_AND_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_CMPSWAP_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_DEC_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_INC_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_MAX_F64:
  case amdgpu::Operation::BUFFER_ATOMIC_MIN_F64:
  case amdgpu::Operation::BUFFER_ATOMIC_OR_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_SMAX_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_SMIN_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_SUB_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_SWAP_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_UMAX_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_UMIN_X2:
  case amdgpu::Operation::BUFFER_ATOMIC_XOR_X2:
  case amdgpu::Operation::FLAT_ATOMIC_ADD_X2:
  case amdgpu::Operation::FLAT_ATOMIC_AND_X2:
  case amdgpu::Operation::FLAT_ATOMIC_CMPSWAP_X2:
  case amdgpu::Operation::FLAT_ATOMIC_DEC_X2:
  case amdgpu::Operation::FLAT_ATOMIC_INC_X2:
  case amdgpu::Operation::FLAT_ATOMIC_MAX_F64:
  case amdgpu::Operation::FLAT_ATOMIC_MIN_F64:
  case amdgpu::Operation::FLAT_ATOMIC_OR_X2:
  case amdgpu::Operation::FLAT_ATOMIC_SMAX_X2:
  case amdgpu::Operation::FLAT_ATOMIC_SMIN_X2:
  case amdgpu::Operation::FLAT_ATOMIC_SUB_X2:
  case amdgpu::Operation::FLAT_ATOMIC_SWAP_X2:
  case amdgpu::Operation::FLAT_ATOMIC_UMAX_X2:
  case amdgpu::Operation::FLAT_ATOMIC_UMIN_X2:
  case amdgpu::Operation::FLAT_ATOMIC_XOR_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_ADD_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_AND_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_CMPSWAP_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_DEC_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_INC_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_MAX_F64:
  case amdgpu::Operation::GLOBAL_ATOMIC_MIN_F64:
  case amdgpu::Operation::GLOBAL_ATOMIC_OR_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_SMAX_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_SMIN_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_SUB_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_SWAP_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_UMAX_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_UMIN_X2:
  case amdgpu::Operation::GLOBAL_ATOMIC_XOR_X2:
    return 8;
  default:
    return 0;
  }
}

bool admitted_modern_atomic_form(std::string_view form, std::optional<int32_t> byte_offset) {
  if (!byte_offset) {
    return false;
  }
  if (flat_like_atomic(form)) {
    return true;
  }
  if (!form.starts_with("buffer_atomic")) {
    return false;
  }
  // Both modern families require nonnegative VBUFFER immediates despite the signed raw field.
  return *byte_offset >= 0;
}

bool ds_atomic32(std::string_view form) {
  if (!form.starts_with("ds_") || !fault_mutation_detail::atomic_mnemonic(form)) {
    return false;
  }
  // Preserve the prototype's width admission, including its stride64 exchange exclusion.
  for (std::string_view wider : {"128", "96", "64", "x4", "x3", "x2"}) {
    if (form.find(wider) != std::string_view::npos) {
      return false;
    }
  }
  return form.find("32") != std::string_view::npos || form.find("dword") != std::string_view::npos;
}

std::optional<int32_t> read_atomic_offset(rj_code_target_id_t target, std::string_view form,
                                          std::span<const uint32_t> words) {
  if (words.size() == 2 && form.starts_with("ds_")) {
    const std::optional<uint32_t> offset = amdgpu::read_ds_offset0_field(target, words);
    return offset ? std::optional<int32_t>{static_cast<int32_t>(*offset)} : std::nullopt;
  }
  if (words.size() == 2) {
    return fault_mutation_detail::read_legacy_atomic_byte_offset(target, form, words);
  }
  return amdgpu::read_vmem_signed24_offset(target, words);
}

bool admitted_atomic_form(rj_code_target_id_t target, std::string_view form, uint32_t size,
                          std::optional<int32_t> offset) {
  if (!offset) {
    return false;
  }
  if (size == 8 && ds_atomic32(form)) {
    return true;
  }
  if (size == 8 && fault_mutation_detail::legacy_atomic_target(target) &&
      (flat_like_atomic(form) || form.starts_with("buffer_atomic"))) {
    return true;
  }
  return size == 12 && modern_atomic_target(target) && admitted_modern_atomic_form(form, offset);
}

std::optional<std::vector<uint32_t>> replace_atomic_offset(rj_code_target_id_t target,
                                                           std::string_view form,
                                                           std::span<const uint32_t> words,
                                                           int64_t offset) {
  if (words.size() == 2 && ds_atomic32(form)) {
    if (offset < 0 || offset > 255 || offset % 4 != 0) {
      return std::nullopt;
    }
    const std::optional<std::array<uint32_t, 2>> replacement =
        amdgpu::replace_ds_offset0_field(target, words, static_cast<uint32_t>(offset));
    if (!replacement) {
      return std::nullopt;
    }
    return std::vector<uint32_t>(replacement->begin(), replacement->end());
  }
  if (words.size() == 2) {
    const std::optional<std::array<uint32_t, 2>> replacement =
        fault_mutation_detail::replace_legacy_atomic_byte_offset(target, form, words, offset);
    if (!replacement) {
      return std::nullopt;
    }
    return std::vector<uint32_t>(replacement->begin(), replacement->end());
  }
  const std::optional<std::array<uint32_t, 3>> replacement =
      amdgpu::replace_vmem_signed24_offset(target, words, offset);
  if (!replacement) {
    return std::nullopt;
  }
  return std::vector<uint32_t>(replacement->begin(), replacement->end());
}

} // namespace

std::vector<AtomicCapability> atomic_wrong_address_capabilities() {
  const IsaTargetRegistry &registry = default_isa_target_registry();
  std::vector<AtomicCapability> capabilities;
  for (rj_code_target_id_t target : fault_mutation_detail::kAtomicTargets) {
    if (!registry.find_target(target) || !Decoder::create(registry, target)) {
      continue;
    }
    const bool cdna5 =
        target == ROCJITSU_CODE_TARGET_GFX1250 || target == ROCJITSU_CODE_TARGET_GFX1251;
    const bool rdna = target == ROCJITSU_CODE_TARGET_GFX1100 ||
                      target == ROCJITSU_CODE_TARGET_GFX1200 ||
                      target == ROCJITSU_CODE_TARGET_GFX1201;
    for (std::string_view form : {"flat_atomic", "global_atomic", "buffer_atomic", "ds_atomic"}) {
      if (!modern_atomic_target(target) && !fault_mutation_detail::legacy_atomic_target(target) &&
          form != "ds_atomic") {
        continue;
      }
      capabilities.push_back({.target = target, .wave_size = cdna5 ? 32u : 64u, .form = form});
      if (rdna) {
        capabilities.push_back({.target = target, .wave_size = 32u, .form = form});
      }
    }
  }
  return capabilities;
}

std::span<const AtomicSite> AtomicInventory::sites() const {
  return record_ ? std::span<const AtomicSite>(record_->sites) : std::span<const AtomicSite>();
}

FailureOr<AtomicInventory> discover_atomic_wrong_address(const FaultMutationContext &context,
                                                         std::string_view entry,
                                                         FaultMutationError &error) {
  FailureOr<AtomicSourceRecord> found = AtomicSourceRecord::discover(context, entry, error);
  if (found.failed()) {
    return Result::failure();
  }
  auto record = std::make_shared<AtomicRecord>();
  record->physical = std::move(found).value();
  const rj_code_target_id_t target = context.source().target_id();
  record->sites.reserve(record->physical.sites.size());
  for (const AtomicSourceSite &site : record->physical.sites) {
    const std::optional<int32_t> offset = read_atomic_offset(target, site.form, site.words);
    record->sites.push_back(
        {.offset = site.offset,
         .instruction_size = site.size(),
         .form = site.form,
         .byte_offset = offset,
         .address_supported = site.standalone_instruction &&
                              admitted_atomic_form(target, site.form, site.size(), offset) &&
                              (ds_atomic32(site.form) || atomic_alignment(site.operation) != 0),
         .affected_owners = site.affected_owners});
  }
  AtomicInventory inventory;
  inventory.record_ = std::move(record);
  return inventory;
}

FailureOr<AtomicSelection> select_atomic_wrong_address(const AtomicInventory &inventory,
                                                       const AtomicSelector &selector,
                                                       FaultMutationError &error) {
  std::optional<AtomicSourceExact> exact;
  if (selector.exact) {
    const AtomicSelection &selected = *selector.exact;
    exact = {.record = selected.record_ ? &selected.record_->physical : nullptr,
             .offset = selected.site_.offset};
  }
  const FailureOr<size_t> index = select_atomic_source(
      inventory.record_ ? &inventory.record_->physical : nullptr, exact, selector.ordinal, error);
  if (index.failed()) {
    return Result::failure();
  }
  const AtomicSite &site = inventory.record_->sites[index.value()];
  if (selector.exact && site != selector.exact->site_) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "exact atomic selection does not match source and owner");
  }
  AtomicSelection selection;
  selection.record_ = inventory.record_;
  selection.site_ = site;
  return selection;
}

FailureOr<AtomicResult> apply_atomic_wrong_address(const FaultMutationContext &context,
                                                   const AtomicSelection &selection,
                                                   std::optional<uint32_t> byte_delta,
                                                   FaultMutationError &error) {
  const FailureOr<size_t> index = fault_mutation_detail::identify_atomic_source(
      context,
      {.record = selection.record_ ? &selection.record_->physical : nullptr,
       .offset = selection.site_.offset},
      error);
  if (index.failed()) {
    return Result::failure();
  }
  const AtomicSourceSite &site = selection.record_->physical.sites[index.value()];
  if (selection.record_->sites[index.value()] != selection.site_) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "selection belongs to another or expired atomic source");
  }
  const uint64_t offset = selection.site_.offset;
  if (!byte_delta || *byte_delta == 0 || *byte_delta % sizeof(uint32_t) != 0 ||
      *byte_delta > 0x7fffffu) {
    return reject_fault_mutation(
        error, FaultMutationErrorCode::InvalidParameters,
        "atomic byte delta must be positive, four-byte aligned, and at most 0x7fffff", offset);
  }
  const uint32_t size = selection.site_.instruction_size;
  if (!selection.site_.address_supported ||
      !admitted_atomic_form(context.source().target_id(), selection.site_.form, size,
                            selection.site_.byte_offset)) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                 "selected atomic form has no address recipe", offset);
  }
  if (check_atomic_source(context, selection.record_->physical, site, error).failed()) {
    return Result::failure();
  }
  const std::optional<int32_t> original_offset =
      read_atomic_offset(context.source().target_id(), site.form, site.words);
  if (!original_offset || original_offset != selection.site_.byte_offset) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "stale atomic form or offset", offset);
  }
  const uint32_t alignment =
      ds_atomic32(selection.site_.form) ? 4u : atomic_alignment(site.operation);
  if (alignment == 0) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                 "selected atomic operation has no alignment recipe", offset);
  }
  if (*byte_delta % alignment != 0) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "atomic byte delta must preserve the selected operation's " +
                                     std::to_string(alignment) + "-byte natural alignment",
                                 offset);
  }
  const int64_t replacement_offset = static_cast<int64_t>(*original_offset) + *byte_delta;
  const std::optional<std::vector<uint32_t>> replacement = replace_atomic_offset(
      context.source().target_id(), site.form, site.words, replacement_offset);
  if (!replacement) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "atomic delta exceeds the form's offset range or alignment",
                                 offset);
  }
  FailureOr<std::vector<uint8_t>> image =
      emit_atomic_replacement(context, site, *replacement, error);
  if (image.failed()) {
    return Result::failure();
  }
  return AtomicResult{.selection = selection, .image = std::move(image).value()};
}

} // namespace rocjitsu
