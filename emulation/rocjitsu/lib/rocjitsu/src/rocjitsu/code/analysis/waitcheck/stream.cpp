// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/waitcheck/stream.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/analysis/control_flow.h"
#include "rocjitsu/code/analysis/waitcheck/state.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <array>
#include <cassert>

namespace rocjitsu {
namespace {
using namespace waitcheck_detail;
using Ops = WaitcheckStateOps;
using amdgpu::MemoryAddressing;
using amdgpu::MemoryKind;
using amdgpu::Operation;

bool has_committed_generations(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4;
}

// Reuse the original checker's whole-register view, including selector-encoded
// special registers. Liveness deliberately omits those singleton aliases, so
// its ordinary-register projection is insufficient for memory source lifetimes.
struct RegisterEffects {
  RegisterSet defs;
  RegisterSet uses;
};

// SVE controls scratch vector addressing; an enabled register index of zero is v0.
bool scratch_vector_address_enabled(const Instruction &inst, rocjitsu::IsaFamily arch) {
  // Only successfully decoded scratch instructions reach this private helper.
  const uint32_t *words = inst.raw_encoding();
  assert(words && inst.size() >= static_cast<int>(2 * sizeof(uint32_t)));
  constexpr uint32_t kCdnaScratchSveBit = 1u << 13;
  constexpr uint32_t kRdna3ScratchSveBit = 1u << 23;
  constexpr uint32_t kGfx12ScratchSveBit = 1u << 17;
  if (arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4) {
    return (words[0] & kCdnaScratchSveBit) != 0;
  }
  if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) {
    return (words[1] & kRdna3ScratchSveBit) != 0;
  }
  assert(arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5);
  return (words[1] & kGfx12ScratchSveBit) != 0;
}

RegisterEffects register_effects(const Instruction &inst, rocjitsu::IsaFamily arch,
                                 uint32_t wave_size) {
  RegisterEffects effects;
  const MemoryAddressing addressing = inst.amdgpu_memory_addressing();
  const bool scalar_address = [&] {
    if ((addressing != MemoryAddressing::Global && addressing != MemoryAddressing::Scratch) ||
        (inst.flags() & SMEM)) {
      return false;
    }
    for (int i = 1; i < inst.num_src_operands(); ++i) {
      if (!inst.tracks_explicit_source(i)) {
        continue;
      }
      const auto *op = inst.src_operand(i);
      if (op) {
        const auto ref = op->to_register_ref();
        if (ref && ref->cls == RegClass::SGPR) {
          return true;
        }
      }
    }
    return false;
  }();
  if (!Ops::is_cdna_lds_dma_load(inst, arch)) {
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const auto *op = inst.dst_operand(i);
      if (!op) {
        continue;
      }
      if (auto ref = WaitcheckTarget::register_operand(*op, arch)) {
        effects.defs.expand(inst.wave_sized_destination(*op, *ref, wave_size));
      }
    }
  }
  inst.implicit_defs(effects.defs);
  for (int i = 0; i < inst.num_src_operands(); ++i) {
    if (!inst.tracks_explicit_source(i)) {
      continue;
    }
    const auto *op = inst.src_operand(i);
    if (!op) {
      continue;
    }
    auto ref = WaitcheckTarget::register_operand(*op, arch);
    if (!ref) {
      continue;
    }
    if (i == 0 && addressing == MemoryAddressing::Scratch && !(inst.flags() & SMEM) &&
        !scratch_vector_address_enabled(inst, arch)) {
      continue;
    }
    if (i == 0 && scalar_address && ref->cls == RegClass::VGPR) {
      ref->width = 1;
    }
    effects.uses.expand(wave_sized_register(*op, *ref, wave_size));
  }
  inst.implicit_uses(effects.uses);
  if (inst.flags() & WRITES_EXEC) {
    effects.defs.expand({RegClass::EXEC, 0, 1});
  }
  return effects;
}

std::optional<std::string_view> deferred_reason(const Instruction &inst,
                                                std::span<const ClassifiedEvent> events) {
  const Operation operation = inst.amdgpu_operation();
  // RegisterSet deliberately omits trap temporaries. Stop before silently
  // dropping either a pending result or one of its consumers.
  for (int i = 0; i < inst.num_src_operands() + inst.num_dst_operands(); ++i) {
    const bool destination = i >= inst.num_src_operands();
    if (!destination && !inst.tracks_explicit_source(i)) {
      continue;
    }
    const auto *op =
        destination ? inst.dst_operand(i - inst.num_src_operands()) : inst.src_operand(i);
    if (!op) {
      continue;
    }
    const auto ref = op->to_register_ref();
    if (ref && ref->cls == RegClass::TTMP) {
      return "trap-temporary registers are not tracked";
    }
    // Selector-encoded VCC, FLAT_SCRATCH and XNACK_MASK destinations are
    // not all represented by the ordinary-register operand projection.
    if (destination && inst.is_memory_op() && (inst.flags() & (SALU | SMEM)) &&
        !op->is_fieldless() && op->size_bits() > 0 && !ref) {
      return "scalar-memory destination is not represented by register tracking";
    }
  }
  if (is_control_flow_transfer(inst) && !is_program_path_terminator(inst)) {
    return "control flow requires CFG analysis";
  }
  switch (operation) {
  case Operation::S_SET_VGPR_MSB:
  case Operation::S_SETREG_B32:
  case Operation::S_SETREG_IMM32_B32:
  case Operation::S_SET_GPR_IDX_IDX:
  case Operation::S_SET_GPR_IDX_ON:
  case Operation::S_SET_GPR_IDX_OFF:
  case Operation::S_SET_GPR_IDX_MODE:
  case Operation::S_SETVSKIP:
  case Operation::S_WAITCNT_DEPCTR:
  case Operation::S_WAIT_ALU:
    // Dependency waits themselves are handled by the transfer layer, below.
    if (!inst.is_waitcnt()) {
      return "scheduling or register-mode state is not analyzed";
    }
    break;
  default:
    break;
  }
  if (inst.flags() & (RELATIVE_SGPR_SOURCE | RELATIVE_SGPR_DESTINATION | RELATIVE_VGPR_SOURCE |
                      RELATIVE_VGPR_DESTINATION)) {
    return "relative-register operands are not analyzed";
  }
  if (inst.has_d16_memory_data() || inst.amdgpu_secondary_operation() != Operation::Unknown) {
    return "partial-register or dual-issue semantics are not analyzed";
  }
  const MemoryAddressing addressing = inst.amdgpu_memory_addressing();
  // Ordinary DS read-modify-write operations use the same operand tracking as
  // DS loads/stores. Barrier atomics have separate ordering semantics.
  const bool ds = addressing == MemoryAddressing::Lds || addressing == MemoryAddressing::Gds;
  if (addressing == MemoryAddressing::Image ||
      (inst.amdgpu_memory_kind() == MemoryKind::Atomic && !ds) ||
      operation == Operation::DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64 ||
      operation == Operation::DS_ATOMIC_BARRIER_ARRIVE_RTN_B64) {
    return "image and atomic operand semantics are not analyzed";
  }
  for (const auto &event : events) {
    if (event.check_counter_parity_order) {
      return "counter parity ordering is not analyzed";
    }
    if (event.counter == WaitCounterKind::Async || event.counter == WaitCounterKind::Tensor ||
        event.check_memory_order || event.barrier_id) {
      return "async, tensor or barrier ordering is not analyzed";
    }
  }
  if (inst.is_barrier()) {
    return "barrier ordering is not analyzed";
  }
  if (inst.is_memory_op() && events.empty()) {
    return "memory instruction has no event policy";
  }
  if ((inst.flags() & (SALU | SMEM)) && events.empty() && !inst.is_waitcnt() &&
      !is_program_path_terminator(inst) && operation != Operation::S_NOP &&
      operation != Operation::S_DELAY_ALU && inst.num_src_operands() == 0 &&
      inst.num_dst_operands() == 0) {
    return "unmodeled scalar control instruction";
  }
  return std::nullopt;
}

RegisterSet registers_for_event(const ClassifiedEvent &event, const RegisterEffects &effects,
                                const Instruction &inst) {
  switch (event.registers) {
  case TrackedRegisterSource::None:
    return {};
  case TrackedRegisterSource::Defs:
    return effects.defs;
  case TrackedRegisterSource::Uses:
    return effects.uses;
  case TrackedRegisterSource::VectorUses:
    return effects.uses.vector_only();
  case TrackedRegisterSource::VectorDefs:
    return effects.defs.vector_only();
  case TrackedRegisterSource::StoreDataUses: {
    const auto name = inst.mnemonic();
    const int index = name.starts_with("buffer_") || name.starts_with("tbuffer_") ? 0 : 1;
    RegisterSet regs;
    if (inst.tracks_explicit_source(index)) {
      if (const auto *op = inst.src_operand(index)) {
        if (auto ref = op->to_register_ref()) {
          regs.expand(*ref);
        }
      }
    }
    return regs;
  }
  }
  return {};
}

bool ordered_waw(const PendingEvent &event, std::span<const ClassifiedEvent> current,
                 rocjitsu::IsaFamily arch) {
  if (amdgpu::has_ordered_lds_direct_writeback(arch) && event.counter == WaitCounterKind::Exp &&
      event.kind == WaitEventKind::LdsDirect) {
    return std::ranges::any_of(current, [](const auto &other) {
      return other.counter == WaitCounterKind::Exp && other.kind == WaitEventKind::LdsDirect;
    });
  }
  // LDS instructions stay in order with other LDS instructions from the same
  // wave. GDS and SMEM are separate event kinds that are not ordered with LDS.
  // Only DS-counter results qualify: expert scheduling also tracks DS sources
  // on VmVsrc, and result ordering does not end those source lifetimes.
  if (event.counter == WaitCounterKind::Ds && event.kind == WaitEventKind::Ds) {
    return std::ranges::any_of(current, [](const auto &other) {
      return other.counter == WaitCounterKind::Ds && other.kind == WaitEventKind::Ds;
    });
  }
  if (!amdgpu::has_ordered_vmem_writeback(arch)) {
    return false;
  }
  if (event.kind == WaitEventKind::FlatLoad) {
    if (event.counter != WaitCounterKind::Load) {
      return false;
    }
    return std::ranges::any_of(current, [](const auto &other) {
      return other.counter == WaitCounterKind::Load &&
             other.kind == WaitEventKind::VmemNoSamplerLoad;
    });
  }
  if (event.kind != WaitEventKind::VmemNoSamplerLoad) {
    return false;
  }
  return std::ranges::any_of(current, [&](const auto &other) { return other.kind == event.kind; });
}

class StreamAnalyzer {
public:
  StreamAnalyzer(rocjitsu::IsaFamily arch, WaitcheckStreamOptions options,
                 WaitcheckStreamReport &report)
      : arch_(arch), options_(options), report_(report) {
    state_.expert_scheduling.enabled = options.expert_scheduling;
  }

  // Control-flow operands are modeled even though this driver does not follow
  // their edges. Check them without issuing events or transferring state.
  util::Result check_control_flow_operands(const Instruction &inst, uint64_t offset) {
    return check_dependencies(inst, register_effects(inst, arch_, options_.wave_size), {}, offset);
  }

  util::Result analyze(const Instruction &inst, std::span<const ClassifiedEvent> events,
                       uint64_t offset) {
    if (inst.is_waitcnt()) {
      return Ops::apply_waitcnt(state_, inst, arch_);
    }
    if (Ops::apply_embedded_waitcnt(state_, inst, arch_).failed()) {
      return util::Result::failure();
    }
    const auto effects = register_effects(inst, arch_, options_.wave_size);
    apply_translation_ordering(effects, events);
    if (check_dependencies(inst, effects, events, offset).failed()) {
      return util::Result::failure();
    }
    RegisterSet async_defs;
    for (const auto &event : events) {
      if (event.registers == TrackedRegisterSource::Defs ||
          event.registers == TrackedRegisterSource::VectorDefs) {
        async_defs |= registers_for_event(event, effects, inst);
      }
      if (add_event(event, effects, inst, offset).failed()) {
        return util::Result::failure();
      }
    }
    update_committed_registers(effects, async_defs);
    return util::Result::success();
  }

private:
  rocjitsu::IsaFamily arch_;
  WaitcheckStreamOptions options_;
  PendingState state_;
  RegisterSet local_ready_;
  WaitcheckStreamReport &report_;

  util::Result check_dependencies(const Instruction &inst, const RegisterEffects &effects,
                                  std::span<const ClassifiedEvent> current, uint64_t offset) {
    for (const auto &pending : state_.pending) {
      for (const auto &event : pending) {
        std::optional<RegisterRef> reg;
        auto access = WaitcheckAccess::Read;
        if (event.check_uses) {
          reg = event.regs.first_intersection(effects.uses, &event.old_value_regs);
        }
        if (!reg && event.check_defs) {
          // A visible old value can satisfy a read, but an outstanding memory
          // response can still overwrite a newer synchronous definition.
          if (!ordered_waw(event, current, arch_)) {
            reg = event.regs.first_intersection(effects.defs);
          }
          access = WaitcheckAccess::Write;
        }
        if (!reg && event.check_exec_defs && effects.defs.contains({RegClass::EXEC, 0, 1})) {
          reg = RegisterRef{RegClass::EXEC, 0, 1};
          access = WaitcheckAccess::Write;
        }
        if (!reg) {
          continue;
        }
        const auto count = Ops::dependency_required_count(state_, event, arch_);
        if (count.failed()) {
          return util::Result::failure();
        }
        auto wait = wait_expression(event.counter, count.value(), arch_);
        if (wait.failed()) {
          return util::Result::failure();
        }
        report_.diagnostics.push_back({event.section_offset, offset, event.counter, *reg, access,
                                       count.value(), event.instruction, inst.disassemble(),
                                       std::move(wait).value()});
      }
    }
    return util::Result::success();
  }

  util::Result add_event(const ClassifiedEvent &classification, const RegisterEffects &effects,
                         const Instruction &inst, uint64_t offset) {
    PendingEvent event;
    event.counter = classification.counter;
    event.kind = classification.kind;
    event.regs = registers_for_event(classification, effects, inst);
    event.produces_regs = has_committed_generations(arch_) &&
                          (classification.registers == TrackedRegisterSource::Defs ||
                           classification.registers == TrackedRegisterSource::VectorDefs) &&
                          event.regs == (event.regs).vector_only();
    if (event.produces_regs) {
      event.old_value_regs = event.regs & (state_.ready_regs | local_ready_);
    }
    event.check_uses = classification.check_uses;
    event.check_defs = classification.check_defs;
    event.check_exec_defs = classification.check_exec_defs;
    event.special_reg = classification.special_reg;
    event.section_offset = offset;
    event.instruction = inst.disassemble();
    const auto idx = Ops::counter_index(event.counter);
    if (event.kind == WaitEventKind::Smem) {
      state_.pending_smem[idx] = true;
    }
    const auto max_wait = Ops::maximum_dependency_wait(arch_, event.counter);
    if (max_wait.failed()) {
      return util::Result::failure();
    }
    auto &ages = state_.pending_event_ages[idx].values;
    for (auto &age : ages) {
      if (age != kNoPendingEventAge && age < max_wait.value()) {
        ++age;
      }
    }
    ages[static_cast<size_t>(event.kind)] = 0;
    const bool ordered_exp =
        event.counter == WaitCounterKind::Exp && amdgpu::has_typed_export_waits(arch_) &&
        (event.kind == WaitEventKind::ExportMrt || event.kind == WaitEventKind::ExportZ ||
         event.kind == WaitEventKind::ExportPosition ||
         event.kind == WaitEventKind::ExportPrimitive ||
         event.kind == WaitEventKind::ExportDualSourceBlend ||
         event.kind == WaitEventKind::LdsDirect);
    for (auto &pending : state_.pending[idx]) {
      if (pending.min_younger < max_wait.value()) {
        ++pending.min_younger;
      }
      if (ordered_exp && pending.kind == event.kind &&
          pending.min_younger_in_fifo < max_wait.value()) {
        ++pending.min_younger_in_fifo;
      }
    }
    // Counter-only operations must age older requests without accumulating a
    // dependency record of their own (notably long sequences of stores).
    if (!event.regs.none() || event.check_exec_defs || event.special_reg) {
      state_.pending[idx].push_back(std::move(event));
    }
    return util::Result::success();
  }

  void update_committed_registers(const RegisterEffects &effects, const RegisterSet &async_defs) {
    if (!has_committed_generations(arch_)) {
      return;
    }
    const auto defs = effects.defs.vector_words();
    const auto uses = effects.uses.vector_words();
    const auto async = async_defs.vector_words();
    auto ready = state_.ready_regs.vector_words();
    // With no pending events, both sets can be updated directly.
    if (std::ranges::all_of(state_.pending, [](const auto &bucket) { return bucket.empty(); })) {
      auto local = local_ready_.vector_words();
      for (size_t i = 0; i < defs.size(); ++i) {
        ready[i] |= defs[i] & ~async[i];
        local[i] |= uses[i];
      }
      return;
    }
    std::array<uint64_t, decltype(defs)::extent> synchronous;
    std::array<uint64_t, decltype(defs)::extent> available_uses;
    for (size_t i = 0; i < synchronous.size(); ++i) {
      synchronous[i] = defs[i] & ~async[i];
      ready[i] |= synchronous[i];
      available_uses[i] = uses[i];
    }
    for (auto &pending : state_.pending) {
      for (auto &event : pending) {
        if (event.produces_regs) {
          const auto produced = event.regs.vector_words();
          auto old = event.old_value_regs.vector_words();
          for (size_t i = 0; i < synchronous.size(); ++i) {
            // Test the old generation before publishing this instruction's definitions.
            available_uses[i] &= ~(produced[i] & ~old[i]);
            old[i] |= produced[i] & synchronous[i];
          }
        }
      }
    }
    auto local = local_ready_.vector_words();
    for (size_t i = 0; i < available_uses.size(); ++i) {
      local[i] |= available_uses[i];
    }
  }

  void apply_translation_ordering(const RegisterEffects &effects,
                                  std::span<const ClassifiedEvent> current) {
    const bool vmem = std::ranges::any_of(current, [](const auto &event) {
      return event.counter == WaitCounterKind::X && Ops::is_xcnt_vmem_kind(event.kind);
    });
    const bool smem = std::ranges::any_of(current, [](const auto &event) {
      return event.counter == WaitCounterKind::X && event.kind == WaitEventKind::Smem;
    });
    if ((vmem && Ops::has_xcnt_smem(state_)) || (smem && Ops::has_xcnt_vmem(state_))) {
      // Switching translation groups implicitly drains the old group.
      Ops::apply_xcnt_wait(state_, 0);
      return;
    }
    if (!vmem) {
      return;
    }
    std::optional<uint32_t> count;
    for (const auto &event : state_.pending[Ops::counter_index(WaitCounterKind::X)]) {
      if (Ops::is_xcnt_vmem_event(event) && event.regs.intersects(effects.defs)) {
        count = count ? std::min(*count, event.min_younger) : event.min_younger;
      }
    }
    // A newer VMEM result cannot overwrite an older VMEM translation input
    // before that translation completes. Other outstanding inputs remain live.
    if (count) {
      Ops::apply_xcnt_wait(state_, *count);
    }
  }
};

util::FailureOr<WaitcheckStreamReport> analyze_stream(std::span<const uint32_t> words,
                                                      rocjitsu::IsaFamily arch, Decoder &decoder,
                                                      WaitcheckStreamOptions options,
                                                      const util::DiagnosticEmitter &emit_error) {
  // Runtime diagnostics share the counter model but also support older GPUs.
  // Keep stream analysis limited to its independently qualified architectures.
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna3:
  case rocjitsu::IsaFamily::Cdna4:
  case rocjitsu::IsaFamily::Cdna5:
  case rocjitsu::IsaFamily::Rdna3:
  case rocjitsu::IsaFamily::Rdna3_5:
  case rocjitsu::IsaFamily::Rdna4:
    break;
  default:
    return emit_error.emit() << "unsupported waitcheck architecture";
  }
  if ((options.wave_size != 32 && options.wave_size != 64) ||
      (has_committed_generations(arch) && options.wave_size != 64)) {
    return emit_error.emit() << "invalid waitcheck wave size";
  }
  if (options.expert_scheduling && !amdgpu::supports_expert_scheduling(arch)) {
    return emit_error.emit() << "expert scheduling is unavailable on this architecture";
  }
  WaitcheckStreamReport report;
  StreamAnalyzer analyzer{arch, options, report};
  size_t index = 0;
  while (index < words.size()) {
    const uint64_t offset = index * sizeof(uint32_t);
    auto decoded = decoder.decode_window(words.subspan(index), offset, emit_error);
    if (decoded.failed()) {
      return util::Result::failure();
    }
    const auto &inst = *decoded.value();
    auto events = waitcheck_detail::WaitcheckTarget::classify_events(inst, arch);
    if (events.failed()) {
      return util::Result::failure();
    }
    if (auto reason = deferred_reason(inst, events.value())) {
      if (is_control_flow_transfer(inst) &&
          analyzer.check_control_flow_operands(inst, offset).failed()) {
        return emit_error.emit() << "waitcheck dependency check failed at byte " << offset;
      }
      report.incomplete = WaitcheckStreamStop{offset, inst.disassemble(), std::string(*reason)};
      break;
    }
    // Expert mode adds memory source checks. VALU sources and results share
    // an issue position, which this memory-only driver cannot represent.
    std::erase_if(events.value(), [&](const auto &event) {
      return event.counter == WaitCounterKind::VaVdst ||
             (!options.expert_scheduling && event.counter == WaitCounterKind::VmVsrc);
    });
    if (analyzer.analyze(inst, events.value(), offset).failed()) {
      return emit_error.emit() << "waitcheck transfer failed at byte " << offset;
    }
    ++report.instructions_analyzed;
    index += static_cast<size_t>(inst.size()) / sizeof(uint32_t);
    if (is_program_path_terminator(inst)) {
      break;
    }
  }
  return report;
}
} // namespace

util::FailureOr<WaitcheckStreamReport>
analyze_waitcheck_stream(std::span<const uint32_t> words, const IsaTargetRegistry &registry,
                         rj_code_target_id_t target, WaitcheckStreamOptions options,
                         const util::DiagnosticEmitter &emit_error) {
  const IsaTargetDescriptor *descriptor = registry.find(target);
  if (!descriptor) {
    return emit_error.emit() << "unknown waitcheck target";
  }
  auto decoder = Decoder::create(registry, target);
  if (!decoder) {
    return emit_error.emit() << "missing waitcheck ISA decoder";
  }
  return analyze_stream(words, descriptor->family, *decoder, options, emit_error);
}

util::FailureOr<WaitcheckStreamReport>
analyze_waitcheck_stream(std::span<const uint32_t> words, rocjitsu::IsaFamily arch,
                         WaitcheckStreamOptions options,
                         const util::DiagnosticEmitter &emit_error) {
  auto decoder = Decoder::create(arch);
  if (!decoder) {
    return emit_error.emit() << "missing waitcheck ISA decoder";
  }
  return analyze_stream(words, arch, *decoder, options, emit_error);
}
} // namespace rocjitsu
