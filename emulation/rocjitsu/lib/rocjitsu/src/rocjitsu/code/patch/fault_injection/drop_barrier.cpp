// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/fault_injection/drop_barrier.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/analysis/instruction_boundaries.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/patch/fault_injection/fault_mutation_internal.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace rocjitsu {

// Cached per-kernel qualification, owned by the context and any returned inventories.
// Its weak source link lets a retained inventory detect context expiry.
struct FaultBarrierRecord {
  FaultMutationSection section;
  FaultMutationOwner owner;
  std::vector<StaticBarrier> barriers;
  std::vector<PhysicalDropSite> sites;
  FaultMutationError physical_error;
  std::vector<NamedBarrierLifecycle> lifecycles;
  FaultMutationError named_error;
  std::weak_ptr<const AmdGpuCodeObject> source;
  FaultMutationError error; // Kernel-local qualification failure; siblings may still be usable.
};

bool DropBarrierSelection::belongs_to(const FaultMutationContext &context) const {
  return source_.lock().get() == &context.source();
}

const FaultMutationSection &FaultBarrierInventory::section() const { return record_->section; }
const FaultMutationOwner &FaultBarrierInventory::owner() const { return record_->owner; }
std::span<const StaticBarrier> FaultBarrierInventory::barriers() const {
  if (profile_ != DropProfile::Logical) {
    return {};
  }
  return record_->barriers;
}

std::span<const NamedBarrierLifecycle> FaultBarrierInventory::named_lifecycles() const {
  if (profile_ != DropProfile::Named) {
    return {};
  }
  return record_->lifecycles;
}

std::span<const PhysicalDropSite> FaultBarrierInventory::physical_sites() const {
  if (profile_ != DropProfile::Physical) {
    return {};
  }
  return record_->sites;
}

FailureOr<DropBarrierSelection> select_physical_drop(const FaultBarrierInventory &inventory,
                                                     const PhysicalDropSelector &selector,
                                                     FaultMutationError &error) {
  error = {};
  const std::shared_ptr<const FaultBarrierRecord> &record = inventory.record_;
  if (!record || record->source.expired() || inventory.profile_ != DropProfile::Physical ||
      (selector.exact &&
       (!selector.exact->physical_site_ || selector.exact->record_.lock() != record))) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "requires a live matching physical Drop inventory");
  }
  const size_t ordinal = selector.exact ? selector.exact->ordinal_ : selector.ordinal;
  if (ordinal >= record->sites.size()) {
    return reject_fault_mutation(error,
                                 record->sites.empty() ? FaultMutationErrorCode::NoCandidates
                                                       : FaultMutationErrorCode::OrdinalOutOfRange,
                                 "physical Drop ordinal out of range");
  }
  const PhysicalDropSite &site = record->sites[ordinal];
  if (site.peer_offset && !selector.allow_destructive) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "dropping one half of a barrier pair requires destructive opt-in",
                                 site.member.offset);
  }
  DropBarrierSelection selection;
  selection.owner_ = record->owner;
  selection.physical_site_ = site;
  selection.source_ = record->source;
  selection.record_ = record;
  selection.ordinal_ = ordinal;
  return selection;
}

FailureOr<DropBarrierSelection> select_drop_barrier(const FaultBarrierInventory &inventory,
                                                    const DropBarrierSelector &selector,
                                                    FaultMutationError &error) {
  error = {};
  const std::shared_ptr<const FaultBarrierRecord> &record = inventory.record_;
  if (!record || record->source.expired() || inventory.profile_ == DropProfile::Physical) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "expired or unbound inventory");
  }
  const bool named = inventory.profile_ == DropProfile::Named;
  // TODO(hanchung): Add a better barrier-selection heuristic while preserving explicit selection
  // and reproducibility.
  if (selector.exact) {
    if (selector.exact->physical_site_ || selector.exact->lifecycle_.has_value() != named ||
        selector.exact->record_.lock() != record) {
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                   "exact selector belongs to another source or kernel");
    }
    return *selector.exact;
  }
  const size_t count = named ? record->lifecycles.size() : record->barriers.size();
  if (count == 0) {
    return reject_fault_mutation(error, FaultMutationErrorCode::NoCandidates,
                                 "no complete qualified barriers");
  }
  if (selector.ordinal >= count) {
    return reject_fault_mutation(error, FaultMutationErrorCode::OrdinalOutOfRange,
                                 "logical barrier ordinal out of range");
  }
  DropBarrierSelection selection;
  selection.owner_ = record->owner;
  if (named) {
    selection.lifecycle_ = record->lifecycles[selector.ordinal];
    selection.barrier_ = selection.lifecycle_->pair;
  } else {
    selection.barrier_ = record->barriers[selector.ordinal];
  }
  selection.source_ = record->source;
  selection.record_ = record;
  selection.ordinal_ = selector.ordinal;
  return selection;
}

FailureOr<DropBarrierSelection> select_drop_barrier_group(const DropBarrierSelection &primary,
                                                          const DropBarrierSelection &companion,
                                                          FaultMutationError &error) {
  error = {};
  // One record binds the source, section, and exclusive kernel owner of both barriers.
  const std::shared_ptr<const FaultBarrierRecord> record = primary.record_.lock();
  if (!record || record->source.expired() || companion.record_.lock() != record) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "both barriers must belong to the same live kernel inventory");
  }
  if (primary.lifecycle_ || companion.lifecycle_ || primary.physical_site_ ||
      companion.physical_site_ || primary.companion_ordinal_ || companion.companion_ordinal_) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "a Drop group requires two individual barriers");
  }
  const StaticBarrierMember &last = record->barriers[primary.ordinal_].members.back();
  const StaticBarrier &second = record->barriers[companion.ordinal_];
  if (last.offset + last.bytes.size() > second.members.front().offset) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "Drop barriers must be disjoint and in source order");
  }
  DropBarrierSelection group = primary;
  group.companion_ = second;
  group.companion_ordinal_ = companion.ordinal_;
  return group;
}

std::vector<FaultMutationCapability> fault_mutation_capabilities() {
  const IsaTargetRegistry &registry = default_isa_target_registry();
  std::vector<FaultMutationCapability> capabilities;
  for (const IsaTargetDescriptor &family : registry.targets()) {
    for (const IsaTargetBinding &binding : family.bindings) {
      const std::optional<StaticBarrierPolicy> policy =
          static_barrier_policy(binding.public_id, registry);
      if (!policy || !Decoder::create(registry, binding.public_id)) {
        continue;
      }
      for (const uint32_t wave : policy->wave_sizes) {
        std::string_view physical;
        if (family.family == IsaFamily::Rdna4) {
          physical = "standalone-wait-0,destructive-pair-member";
        } else if (family.family == IsaFamily::Cdna5) {
          physical = "destructive-pair-member";
        }
        capabilities.push_back(
            {.kind = FaultMutationKind::DropBarrier,
             .form = policy->form,
             .architecture = family.family,
             .target = binding.public_id,
             .wave_size = wave,
             .admission = "shared DBI ELF admission; file-backed text/descriptors; exact kernel; "
                          "independent siblings; closed direct CFG; complete builtin barrier or "
                          "ordered exact group of two",
             .physical_forms = physical,
             .named_drop = family.family == IsaFamily::Cdna5});
      }
    }
  }
  return capabilities;
}

// A single block iterator cannot cross a branch target or another block boundary.
// CDNA5 SOP1 init/join/signal use SSRC0[7:0] = 128 + ID for immediate IDs
// or 125 for an M0 init. All require zero SDST[22:16].
// Check the whole word to exclude aliases. On CDNA5, any nonnegative wait SIMM16
// refers to the last joined barrier, as does leave with its fixed-zero SIMM16.
// Both profiles additionally require the wait immediate to match the joined ID.
FaultMutationError qualify_named_lifecycles(const FaultSourceFacts &facts, NamedInit form,
                                            std::vector<NamedBarrierLifecycle> &lifecycles) {
  std::vector<NamedBarrierLifecycle> runs;
  for (const BasicBlock *block : facts.blocks) {
    const InstructionList &instructions = block->instructions();
    const Instruction *previous = nullptr;
    InstructionList::ConstIterator cursor = instructions.begin();
    while (cursor != instructions.end()) {
      const Instruction &init = *cursor;
      const std::string_view name = init.mnemonic();
      if (!init.is_barrier() && name.find("barrier") == std::string_view::npos) {
        previous = &init;
        ++cursor;
        continue;
      }
      uint64_t offset = init.src_loc();
      NamedBarrierLifecycle run;
      uint32_t id = init.raw_encoding()[0] - 0xbe805180u;
      if (form == NamedInit::LiteralM0) {
        // Only the immediate predecessor in this block can establish M0.
        // Match the entire SOP1 (SDST=M0, SSRC0=literal) including its extent.
        const FailureOr<uint32_t> mov = build_s_mov_b32(125, 255, IsaFamily::Cdna5);
        const InstructionBoundaries::Entry *entry =
            previous ? facts.boundaries->find(previous->src_loc()) : nullptr;
        if (!previous || !entry || entry->size != 8 || entry->clause || entry->clause_member ||
            previous->src_loc() + 8 != offset || previous->size() != 8 ||
            previous->mnemonic() != "s_mov_b32" || mov.failed() ||
            previous->raw_encoding()[0] != mov.value() || init.raw_encoding()[0] != 0xbe80517du) {
          return {.code = FaultMutationErrorCode::UnsupportedForm,
                  .offset = offset,
                  .message = "expected literal s_mov_b32 m0 immediately before s_barrier_init m0"};
        }
        const uint32_t literal = previous->raw_encoding()[1];
        id = literal & 0x3fu;
        if ((literal & ~0x003f003fu) != 0 || (literal >> 16) == 0) {
          return {.code = FaultMutationErrorCode::UnsupportedForm,
                  .offset = previous->src_loc(),
                  .message = "expected count 1..63 and no mask or reserved bits"};
        }
        const auto *bytes = reinterpret_cast<const uint8_t *>(previous->raw_encoding());
        run.count_setup = BarrierCountSetup{
            .mov = {.offset = previous->src_loc(), .bytes = std::vector<uint8_t>(bytes, bytes + 8)},
            .count = literal >> 16};
      }
      previous = nullptr;
      if (name != "s_barrier_init" || id < 1 || id > 16) {
        return {.code = FaultMutationErrorCode::UnsupportedForm,
                .offset = offset,
                .message = "expected canonical named barrier init with ID 1..16"};
      }
      auto consume = [&](std::string_view opcode, uint32_t word, StaticBarrierMember &member) {
        const InstructionBoundaries::Entry *entry = facts.boundaries->find(offset);
        if (cursor == instructions.end()) {
          return false;
        }
        const Instruction &inst = *cursor;
        if (inst.src_loc() != offset || !entry || entry->size != 4 || entry->clause ||
            entry->clause_member || inst.size() != 4 || inst.mnemonic() != opcode ||
            inst.raw_encoding()[0] != word) {
          return false;
        }
        member.offset = offset;
        member.bytes.resize(4);
        std::memcpy(member.bytes.data(), inst.raw_encoding(), 4);
        offset += 4;
        ++cursor;
        return true;
      };
      run.pair = {.form = StaticBarrierForm::NamedSplitPair,
                  .block_offset = block->start_offset(),
                  .barrier_id = static_cast<int32_t>(id),
                  .scope = StaticBarrierScope::Workgroup,
                  .members = std::vector<StaticBarrierMember>(2)};
      if (!consume("s_barrier_init", run.count_setup ? 0xbe80517du : 0xbe805180u + id, run.init)) {
        return {.code = FaultMutationErrorCode::UnsupportedForm,
                .offset = offset,
                .message = "invalid named barrier init boundary"};
      }
      StaticBarrierMember join;
      while (consume("s_barrier_join", 0xbe805280u + id, join)) {
        run.joins.push_back(std::move(join));
      }
      if (run.joins.empty() ||
          !consume("s_barrier_signal", 0xbe804e80u + id, run.pair.members[0]) ||
          !consume("s_barrier_wait", 0xbf940000u + id, run.pair.members[1]) ||
          !consume("s_barrier_leave", 0xbf950000u, run.leave)) {
        return {.code = FaultMutationErrorCode::IncompleteSelection,
                .offset = offset,
                .message = "expected contiguous matching joins, signal, wait and fixed-zero leave"};
      }
      runs.push_back(std::move(run));
    }
  }
  std::ranges::sort(runs, {}, [](const NamedBarrierLifecycle &run) { return run.init.offset; });
  lifecycles = std::move(runs);
  return {};
}

namespace {
// This is a separate RDNA4 profile. Every barrier-like instruction in the
// kernel must be a canonical wait 0 outside a clause, including unselected sites.
bool standalone_waits(const FaultSourceFacts &facts, std::vector<PhysicalDropSite> &sites) {
  for (BasicBlock *block : facts.blocks) {
    for (const Instruction &instruction : block->instructions()) {
      const std::string_view name = instruction.mnemonic();
      if (!instruction.is_barrier() && name.find("barrier") == std::string_view::npos) {
        continue;
      }
      const uint64_t offset = instruction.src_loc();
      const InstructionBoundaries::Entry *boundary = facts.boundaries->find(offset);
      if (name != "s_barrier_wait" || !boundary || boundary->size != 4 || instruction.size() != 4 ||
          boundary->clause || boundary->clause_member ||
          instruction.raw_encoding()[0] != 0xbf940000u) {
        return false;
      }
      StaticBarrierMember member{.offset = offset, .bytes = std::vector<uint8_t>(4)};
      std::memcpy(member.bytes.data(), instruction.raw_encoding(), 4);
      sites.push_back({.member = std::move(member),
                       .form = PhysicalDropForm::StandaloneWait,
                       .barrier_id = 0,
                       .peer_offset = std::nullopt});
    }
  }
  std::ranges::sort(sites, {}, [](const PhysicalDropSite &site) { return site.member.offset; });
  return !sites.empty();
}

void qualify_physical(const FaultSourceFacts &facts, IsaFamily family, FaultBarrierRecord &record) {
  if (facts.owner.entry.starts_with("__amd_rocclr_") ||
      (family != IsaFamily::Rdna4 && family != IsaFamily::Cdna5)) {
    record.physical_error = {
        .code = FaultMutationErrorCode::UnsupportedForm,
        .offset = 0,
        .message = "physical Drop excludes ROCclr helpers and requires RDNA4 or CDNA5"};
    return;
  }
  if (record.error.code != FaultMutationErrorCode::None) {
    if (family != IsaFamily::Rdna4 || !standalone_waits(facts, record.sites)) {
      record.physical_error = record.error;
    }
    return;
  }
  for (const StaticBarrier &pair : record.barriers) {
    const StaticBarrierMember &signal = pair.members.front();
    const StaticBarrierMember &wait = pair.members.back();
    // SOP1 signal has no destination. Reject aliases with nonzero SDST.
    uint32_t word = 0;
    std::memcpy(&word, signal.bytes.data(), sizeof(word));
    if ((word & 0x007f0000u) != 0) {
      record.physical_error = {.code = FaultMutationErrorCode::UnsupportedForm,
                               .offset = signal.offset,
                               .message = "noncanonical barrier signal"};
      return;
    }
    record.sites.push_back({.member = signal,
                            .form = PhysicalDropForm::Signal,
                            .barrier_id = pair.barrier_id,
                            .peer_offset = wait.offset});
    record.sites.push_back({.member = wait,
                            .form = PhysicalDropForm::Wait,
                            .barrier_id = pair.barrier_id,
                            .peer_offset = signal.offset});
  }
}
} // namespace

void FaultMutationContext::qualify_drop() const {
  const rj_code_target_id_t target = source().target_id();
  const IsaTargetRegistry &registry = default_isa_target_registry();
  const IsaTargetDescriptor *target_facts = registry.find(target);
  const std::optional<StaticBarrierPolicy> policy = static_barrier_policy(target, registry);
  assert(target_facts && policy);
  for (const FaultSourceFacts &facts : state_->sources) {
    auto record = std::make_shared<FaultBarrierRecord>();
    record->section = facts.section;
    record->owner = facts.owner;
    record->source = source_;
    const uint32_t wave = kernel_wavefront_size(target_facts->family, facts.descriptor.descriptor);
    // CDNA3/4 normalize to Wave64 even when the raw Wave32 bit is set.
    // Check that bit against the recipe's allowed wave sizes independently.
    const bool descriptor_requests_wave32 =
        (facts.descriptor.descriptor.kernel_code_properties &
         amdhsa::KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32) != 0;
    if (std::ranges::find(policy->wave_sizes, wave) == policy->wave_sizes.end() ||
        (descriptor_requests_wave32 &&
         std::ranges::find(policy->wave_sizes, 32u) == policy->wave_sizes.end())) {
      record->error = {.code = FaultMutationErrorCode::UnsupportedForm,
                       .offset = 0,
                       .message = "descriptor wave mode is not admitted by this barrier family"};
      record->physical_error = record->error;
      record->named_error = record->error;
    } else {
      StaticBarrierError barrier_error;
      FailureOr<std::vector<StaticBarrier>> barriers =
          qualify_static_barriers(facts.blocks, target, *facts.boundaries, barrier_error);
      if (barriers.failed()) {
        record->error = {.code = barrier_error.code == StaticBarrierErrorCode::IncompleteBarrier
                                     ? FaultMutationErrorCode::IncompleteSelection
                                     : FaultMutationErrorCode::UnsupportedForm,
                         .offset = barrier_error.offset,
                         .message = barrier_error.message};
      } else {
        record->barriers = std::move(barriers).value();
        std::ranges::sort(record->barriers, {}, [](const StaticBarrier &barrier) {
          return barrier.members.front().offset;
        });
      }
      qualify_physical(facts, target_facts->family, *record);
      if (target_facts->family != IsaFamily::Cdna5 ||
          facts.owner.entry.starts_with("__amd_rocclr_")) {
        record->named_error = {.code = FaultMutationErrorCode::UnsupportedForm,
                               .offset = 0,
                               .message = "named barriers require a CDNA5 user kernel"};
      } else {
        record->named_error =
            qualify_named_lifecycles(facts, NamedInit::Immediate, record->lifecycles);
      }
    }
    state_->kernels.push_back(std::move(record));
  }
}

FailureOr<const FaultSourceFacts *> barrier_source_facts(const FaultMutationContext &context,
                                                         std::string_view entry,
                                                         FaultMutationError &error) {
  // Preserve header and recipe-policy error precedence before structural analysis.
  const std::span<const uint8_t> image = context.image();
  Elf64_Ehdr header = {};
  if (validate_fault_mutation_source_header(image, header, error).failed()) {
    return Result::failure();
  }
  const rj_code_target_id_t target = context.source().target_id();
  const IsaTargetRegistry &registry = default_isa_target_registry();
  const IsaTargetDescriptor *target_facts = registry.find(target);
  const IsaTargetBinding *binding = registry.find_target(target);
  if (!target_facts || !binding || !static_barrier_policy(target, registry) ||
      (header.e_flags & EF_AMDGPU_MACH) != binding->elf_machine ||
      (header.e_flags & ~uint32_t{0xfff}) != 0) {
    return reject_fault_mutation(
        error, FaultMutationErrorCode::UnsupportedTarget,
        "requires a registered complete-barrier target with matching ELF flags");
  }
  return context.source_facts(entry, error);
}

FailureOr<FaultBarrierInventory> discover_drop_barriers(const FaultMutationContext &context,
                                                        std::string_view entry,
                                                        FaultMutationError &error,
                                                        DropProfile profile) {
  error = {};
  if (profile != DropProfile::Logical && profile != DropProfile::Physical &&
      profile != DropProfile::Named) {
    return reject_fault_mutation(error, FaultMutationErrorCode::InvalidParameters,
                                 "unknown Drop profile");
  }
  const FailureOr<const FaultSourceFacts *> facts = barrier_source_facts(context, entry, error);
  if (facts.failed()) {
    return Result::failure();
  }
  std::call_once(context.state_->drop_once, [&] { context.qualify_drop(); });
  // First choose one exact kernel record; ambiguous names never select the first.
  // Logical-barrier ordering and exact-handle precedence apply within that record.
  const std::vector<std::shared_ptr<const FaultBarrierRecord>> &kernels = context.state_->kernels;
  const std::ptrdiff_t matches =
      std::ranges::count_if(kernels, [&](const std::shared_ptr<const FaultBarrierRecord> &record) {
        return record->owner.entry == entry;
      });
  if (matches > 1) {
    return reject_fault_mutation(error, FaultMutationErrorCode::AmbiguousSelection,
                                 "exact entry name identifies multiple descriptors");
  }
  if (entry.empty() || matches == 0) {
    std::string message = "entry must match one exact kernel name; descriptor entries:";
    for (const std::shared_ptr<const FaultBarrierRecord> &record : kernels) {
      message += " " + record->owner.entry;
    }
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity, std::move(message));
  }
  const std::shared_ptr<const FaultBarrierRecord> record = *std::ranges::find_if(
      kernels, [&](const std::shared_ptr<const FaultBarrierRecord> &candidate) {
        return candidate->owner.entry == entry;
      });
  error = profile == DropProfile::Named      ? record->named_error
          : profile == DropProfile::Physical ? record->physical_error
                                             : record->error;
  if (error.code != FaultMutationErrorCode::None) {
    return Result::failure();
  }
  FaultBarrierInventory inventory;
  inventory.record_ = record;
  inventory.profile_ = profile;
  return inventory;
}

FailureOr<DropBarrierResult> apply_drop_barrier(const FaultMutationContext &context,
                                                const DropBarrierSelection &selection,
                                                FaultMutationError &error) {
  error = {};
  if (!selection.belongs_to(context)) {
    return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                 "selection belongs to another or expired source context");
  }
  const std::shared_ptr<const FaultBarrierRecord> record = selection.record_.lock();
  // Only selection can bind the private record and validated ordinal. The matching
  // live context retains that immutable record throughout apply.
  assert(record);
  const PhysicalDropSite *site =
      selection.physical_site_ ? &record->sites[selection.ordinal_] : nullptr;
  const StaticBarrier *barrier = site ? nullptr
                                 : selection.lifecycle_
                                     ? &record->lifecycles[selection.ordinal_].pair
                                     : &record->barriers[selection.ordinal_];
  const IsaTargetDescriptor *target =
      default_isa_target_registry().find(context.source().target_id());
  // Only successful analyze/discover can produce a bound selection. That path
  // admits the immutable source target and initializes the shared source facts.
  assert(target && context.state_->instrumentor);
  FailureOr<std::unique_ptr<Instrumentor>> fork = context.fork_instrumentor(error);
  if (fork.failed()) {
    return Result::failure();
  }
  std::unique_ptr<Instrumentor> instrumentor = std::move(fork).value();
  const FailureOr<uint32_t> encoded_nop = build_s_nop(0, target->family);
  if (encoded_nop.failed()) {
    return reject_fault_mutation(error, FaultMutationErrorCode::UnsupportedTarget,
                                 "target cannot encode the Drop replacement NOP");
  }
  const uint32_t nop = encoded_nop.value();
  const StaticBarrier *companion =
      selection.companion_ordinal_ ? &record->barriers[*selection.companion_ordinal_] : nullptr;
  std::vector<uint64_t> offsets;
  auto queue_barrier = [&](std::span<const StaticBarrierMember> members) {
    for (const StaticBarrierMember &member : members) {
      offsets.push_back(member.offset);
      InstructionReplacement replacement = {.expected_bytes = member.bytes,
                                            .replacement_bytes =
                                                std::vector<uint8_t>(member.bytes.size())};
      std::memcpy(replacement.replacement_bytes.data(), &nop, sizeof(nop));
      InstrumentationPoint point = {.anchor_offset = member.offset,
                                    .kind = InstrumentationKind::ReplaceWithInst,
                                    .probe_symbol = {},
                                    .probe_args = {},
                                    .replacement = std::move(replacement)};
      instrumentor->add_point(std::move(point));
    }
  };
  if (site) {
    queue_barrier({&site->member, 1});
  } else {
    queue_barrier(barrier->members);
  }
  if (companion) {
    queue_barrier(companion->members);
  }
  InstrumentedCodeObject applied = instrumentor->patch();
  if (applied.edit_error) {
    error = translate_fault_mutation_edit_error(*applied.edit_error);
    return Result::failure();
  }
  if (!applied.errors.empty()) {
    std::string message;
    for (const std::string &diagnostic : applied.errors) {
      if (!message.empty()) {
        message += "; ";
      }
      message += diagnostic;
    }
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 std::move(message));
  }
  if (!std::ranges::equal(
          applied.sites, offsets, [](const InstrumentedSite &site, uint64_t offset) {
            return site.kind == InstrumentationKind::ReplaceWithInst &&
                   site.original_offset == offset && site.original_size == sizeof(uint32_t) &&
                   site.guest_size == sizeof(uint32_t);
          })) {
    return reject_fault_mutation(error, FaultMutationErrorCode::ValidationFailure,
                                 "emitted sites do not match the selected Drop members");
  }
  DropBarrierResult result = {
      .selection = selection,
      .image = std::move(applied.elf_bytes),
      .physical_edit_count = applied.sites.size(),
      .assumptions = {
          "Static mutation affects every executed occurrence of each selected logical barrier.",
          "Same-block membership does not prove barrier convergence.",
          "Execution and detector qualification have not been performed."}};
  if (site) {
    result.assumptions.front() =
        "Static mutation affects every executed occurrence of the selected instruction.";
  }
  if (selection.lifecycle()) {
    result.assumptions.emplace_back(
        "Named Drop does not verify that the kernel descriptor allocates the selected ID, "
        "that dispatch uses multi-wave workgroups, or that M0 holds a valid participant count.");
    result.assumptions.emplace_back(
        "Named Drop does not verify that all participating waves finish init before the first "
        "required signal. Each s_barrier_init resets the shared signal count, so the original "
        "kernel can hang even if all waves reach the wait.");
  }
  if (site && site->peer_offset) {
    result.assumptions.emplace_back(kDestructiveDropWarning);
  } else if (site && site->form == PhysicalDropForm::StandaloneWait) {
    result.assumptions.emplace_back(kStandaloneWaitAssumption);
  }
  if ((site && site->barrier_id == -3) ||
      (barrier && barrier->scope == StaticBarrierScope::Cluster) ||
      (companion && companion->scope == StaticBarrierScope::Cluster)) {
    result.assumptions.emplace_back(kClusterBarrierAssumption);
  }
  return result;
}

} // namespace rocjitsu
