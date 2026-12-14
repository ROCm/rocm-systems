// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/ordinary_weaken_order.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/patch/fault_injection/fault_mutation_internal.h"
#include "rocjitsu/code/patch/fault_injection/ordinary_acquire_internal.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace {

bool admitted_order_profile(rj_code_target_id_t target, const OrdinaryAcquireSite &site) {
  switch (site.profile) {
  case OrdinaryAcquireProfile::Rdna4GlobalB32:
    return (target == ROCJITSU_CODE_TARGET_GFX1200 || target == ROCJITSU_CODE_TARGET_GFX1201) &&
           site.instruction_size == 12 && site.form == "global_load_b32" &&
           site.cache_members.size() == 1 && site.cache_members[0].instruction_size == 12 &&
           site.cache_members[0].form == "global_inv";
  case OrdinaryAcquireProfile::Cdna5GlobalB32:
    return (target == ROCJITSU_CODE_TARGET_GFX1250 || target == ROCJITSU_CODE_TARGET_GFX1251) &&
           site.instruction_size == 12 && site.form == "global_load_b32" &&
           site.cache_members.size() == 1 && site.cache_members[0].instruction_size == 12 &&
           site.cache_members[0].form == "global_inv";
  case OrdinaryAcquireProfile::Cdna34GlobalDword:
    return (target == ROCJITSU_CODE_TARGET_GFX950 || target == ROCJITSU_CODE_TARGET_GFX942) &&
           site.instruction_size == 8 && site.form == "global_load_dword" && !site.raw_scope &&
           site.cache_members.size() == 1 && site.cache_members[0].instruction_size == 8 &&
           site.cache_members[0].form == "buffer_inv";
  case OrdinaryAcquireProfile::Rdna3GlobalB32Pair:
    return target == ROCJITSU_CODE_TARGET_GFX1100 && site.instruction_size == 8 &&
           site.form == "global_load_b32" && !site.raw_scope && site.cache_members.size() == 2 &&
           site.cache_members[0].instruction_size == 8 &&
           site.cache_members[0].form == "buffer_gl1_inv" &&
           site.cache_members[1].instruction_size == 8 &&
           site.cache_members[1].form == "buffer_gl0_inv";
  }
  return false;
}

Result verify_captured_instruction(const OrdinaryAcquireRecord &record,
                                   std::span<const uint8_t> image, Decoder &decoder,
                                   uint64_t offset, uint32_t expected_size,
                                   std::string_view expected_form,
                                   const std::vector<uint8_t> *&bytes_out,
                                   FaultMutationError &error) {
  const std::map<uint64_t, std::vector<uint8_t>>::const_iterator captured =
      record.source_bytes.find(offset);
  if (captured == record.source_bytes.end() || captured->second.size() != expected_size ||
      expected_size == 0 || expected_size % sizeof(uint32_t) != 0 ||
      !valid_ordinary_acquire_extent(record.section, image, offset, expected_size)) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "invalid ordinary acquire member extent", offset);
  }
  std::vector<uint32_t> words(expected_size / sizeof(uint32_t));
  std::memcpy(words.data(), captured->second.data(), expected_size);
  const DecodeResult decoded = decoder.decode_window(words, offset);
  if (decoded.failed() || static_cast<uint32_t>(decoded.value()->size()) != expected_size ||
      decoded.value()->mnemonic() != expected_form) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "stale ordinary acquire instruction form or extent", offset);
  }
  bytes_out = &captured->second;
  return Result::success();
}

} // namespace

std::vector<OrdinaryWeakenOrderCapability> ordinary_weaken_order_capabilities() {
  std::vector<OrdinaryWeakenOrderCapability> capabilities;
  const IsaTargetRegistry &registry = default_isa_target_registry();
  for (const rj_code_target_id_t target :
       {ROCJITSU_CODE_TARGET_GFX1250, ROCJITSU_CODE_TARGET_GFX1251, ROCJITSU_CODE_TARGET_GFX1201,
        ROCJITSU_CODE_TARGET_GFX1200}) {
    if (!registry.find_target(target) || !Decoder::create(registry, target)) {
      continue;
    }
    const bool cdna5 =
        target == ROCJITSU_CODE_TARGET_GFX1250 || target == ROCJITSU_CODE_TARGET_GFX1251;
    const OrdinaryAcquireProfile profile =
        cdna5 ? OrdinaryAcquireProfile::Cdna5GlobalB32 : OrdinaryAcquireProfile::Rdna4GlobalB32;
    capabilities.push_back({.target = target, .wave_size = 32, .profile = profile});
    if (!cdna5) {
      capabilities.push_back({.target = target, .wave_size = 64, .profile = profile});
    }
  }
  for (const rj_code_target_id_t target :
       {ROCJITSU_CODE_TARGET_GFX950, ROCJITSU_CODE_TARGET_GFX942}) {
    if (registry.find_target(target) && Decoder::create(registry, target)) {
      capabilities.push_back({.target = target,
                              .wave_size = 64,
                              .profile = OrdinaryAcquireProfile::Cdna34GlobalDword});
    }
  }
  if (registry.find_target(ROCJITSU_CODE_TARGET_GFX1100) &&
      Decoder::create(registry, ROCJITSU_CODE_TARGET_GFX1100)) {
    for (const uint32_t wave : {32u, 64u}) {
      capabilities.push_back({.target = ROCJITSU_CODE_TARGET_GFX1100,
                              .wave_size = wave,
                              .profile = OrdinaryAcquireProfile::Rdna3GlobalB32Pair});
    }
  }
  return capabilities;
}

FailureOr<OrdinaryAcquireInventory>
discover_ordinary_weaken_order(const FaultMutationContext &context, std::string_view entry,
                               FaultMutationError &error) {
  const FailureOr<OrdinaryAcquireInventory> shared =
      discover_ordinary_acquires(context, entry, error);
  if (shared.failed()) {
    return Result::failure();
  }
  const rj_code_target_id_t target = context.source().target_id();
  const IsaTargetRegistry &registry = default_isa_target_registry();
  const IsaTargetDescriptor *target_facts = registry.find(target);
  if (!target_facts) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedTarget,
                                 "missing ordinary ordering target descriptor");
  }
  const bool can_encode_nop = build_s_nop(0, target_facts->family).succeeded();
  const bool has_decoder = Decoder::create(registry, target) != nullptr;
  const std::shared_ptr<const OrdinaryAcquireRecord> &base = shared.value().record_;
  std::shared_ptr<OrdinaryAcquireRecord> filtered = std::make_shared<OrdinaryAcquireRecord>();
  filtered->source = base->source;
  filtered->section = base->section;
  filtered->owner = base->owner;
  filtered->source_bytes = base->source_bytes;
  if (can_encode_nop && has_decoder) {
    for (const OrdinaryAcquireSite &site : base->sites) {
      if (admitted_order_profile(target, site) && site.cache_boundary_exclusive) {
        filtered->sites.push_back(site);
      }
    }
  }
  OrdinaryAcquireInventory inventory;
  inventory.record_ = std::move(filtered);
  return inventory;
}

FailureOr<OrdinaryWeakenOrderResult>
apply_ordinary_weaken_order(const FaultMutationContext &context,
                            const OrdinaryAcquireSelection &selection, FaultMutationError &error) {
  error = {};
  if (validate_ordinary_acquire_identity(selection.record_.get(), selection.site_, context.source_,
                                         error)
          .failed()) {
    return Result::failure();
  }
  const OrdinaryAcquireRecord &record = *selection.record_;
  const OrdinaryAcquireSite &site = selection.site_;
  const rj_code_target_id_t target = context.source().target_id();
  if (!admitted_order_profile(target, site)) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedForm,
                                 "selected acquire profile has no ordinary ordering recipe",
                                 site.offset);
  }
  if (!site.cache_boundary_exclusive) {
    return reject_fault_mutation(
        error, FaultMutationErrorCode::UnsupportedForm,
        "selected acquire cache boundary is reachable without executing the selected load",
        site.offset);
  }
  if (validate_ordinary_acquire_proof(record, context.image(), error).failed()) {
    return Result::failure();
  }

  const IsaTargetRegistry &registry = default_isa_target_registry();
  const IsaTargetDescriptor *target_facts = registry.find(target);
  if (!target_facts) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedTarget,
                                 "missing ordinary ordering target descriptor", site.offset);
  }
  const FailureOr<uint32_t> encoded_nop = build_s_nop(0, target_facts->family);
  if (encoded_nop.failed()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedTarget,
                                 "target cannot encode the ordinary ordering replacement NOP",
                                 site.offset);
  }
  std::unique_ptr<Decoder> decoder = Decoder::create(registry, target);
  if (!decoder) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "missing ordinary ordering decoder", site.offset);
  }

  const std::vector<uint8_t> *load_bytes = nullptr;
  if (verify_captured_instruction(record, context.image(), *decoder, site.offset,
                                  site.instruction_size, site.form, load_bytes, error)
          .failed()) {
    return Result::failure();
  }

  const uint32_t nop = encoded_nop.value();
  std::vector<uint8_t> nop_bytes(sizeof(nop));
  std::memcpy(nop_bytes.data(), &nop, sizeof(nop));

  FailureOr<std::unique_ptr<Instrumentor>> fork = context.fork_instrumentor(error);
  if (fork.failed()) {
    return Result::failure();
  }
  std::unique_ptr<Instrumentor> instrumentor = std::move(fork).value();
  for (const OrdinaryAcquireMember &member : site.cache_members) {
    const std::vector<uint8_t> *cache_bytes = nullptr;
    if (verify_captured_instruction(record, context.image(), *decoder, member.offset,
                                    member.instruction_size, member.form, cache_bytes, error)
            .failed()) {
      return Result::failure();
    }
    InstructionReplacement replacement = {.expected_bytes = *cache_bytes,
                                          .replacement_bytes = nop_bytes};
    InstrumentationPoint point = {.anchor_offset = member.offset,
                                  .kind = InstrumentationKind::ReplaceWithInst,
                                  .probe_symbol = {},
                                  .probe_args = {},
                                  .replacement = std::move(replacement)};
    instrumentor->add_point(std::move(point));
  }

  InstrumentedCodeObject applied = instrumentor->patch();
  if (applied.edit_error) {
    error = translate_fault_mutation_edit_error(*applied.edit_error);
    return Result::failure();
  }
  if (!applied.errors.empty()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 applied.errors.front(), site.offset);
  }
  if (applied.sites.size() != site.cache_members.size()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "replacement edit count mismatch for ordinary ordering mutation",
                                 site.offset);
  }
  return OrdinaryWeakenOrderResult{.selection = selection,
                                   .image = std::move(applied.elf_bytes),
                                   .logical_mutation_count = 1,
                                   .physical_edit_count = site.cache_members.size()};
}

} // namespace rocjitsu
