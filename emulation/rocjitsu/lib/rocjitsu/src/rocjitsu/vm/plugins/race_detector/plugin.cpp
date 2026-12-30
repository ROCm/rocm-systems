// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/race_detector/plugin.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/isa_traits.h"

#include "rocjitsu/code/analysis/waitcheck/target.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/shared/addr_calc_buffer.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_metadata.h"
#include "rocjitsu/isa/arch/amdgpu/shared/memory_issue.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/isa/register_name.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/indexed_ds_bounds.h"
#include "rocjitsu/vm/amdgpu/cu/lds.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "util/log.h"
#include "util/result.h"

#include "flatbuffers/flexbuffers.h"
#include "flatbuffers/idl.h"

#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "rocjitsu/vm/plugins/race_detector/core/common_register.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include "rocjitsu/vm/plugins/race_detector/core/lds_flush.h"
#include "rocjitsu/vm/plugins/race_detector/core/lds_footprint_cache.h"
#include "rocjitsu/vm/plugins/race_detector/core/race_detector.h"
#include "rocjitsu/vm/plugins/race_detector/core/wave_race_state.h"
#include "rocjitsu/vm/plugins/tensor_dma_issue_observation.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <ios>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

namespace {

std::string_view register_space(RegClass cls) {
  switch (cls) {
  case RegClass::VGPR:
    return "VGPR";
  case RegClass::SGPR:
    return "SGPR";
  case RegClass::TTMP:
    return "TTMP";
  case RegClass::ACC_VGPR:
    return "ACC_VGPR";
  case RegClass::EXEC:
    return "EXEC";
  case RegClass::VCC:
    return "VCC";
  case RegClass::SCC:
    return "SCC";
  case RegClass::M0:
    return "M0";
  case RegClass::FLAT_SCRATCH:
    return "FLAT_SCRATCH";
  case RegClass::PC:
    return "PC";
  }
  return "UNKNOWN";
}

void report_plugin_failure(const amdgpu::Wavefront &wf, const char *detail) {
  if (!wf.instruction_execution_failed()) {
    wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::PluginFailure, detail);
  }
}

util::FailureOr<InstructionSnapshot> capture_instruction(uint64_t pc, const Instruction &inst,
                                                         const amdgpu::Wavefront &wf) {
  static_assert(InstructionSnapshot::kMaxWords == amdgpu::DecodedInstructionCache::kNumWords);
  if (auto snapshot = InstructionSnapshot::capture(pc, inst)) {
    return *snapshot;
  }
  report_plugin_failure(wf, "race detector instruction has no valid encoding");
  return util::Result::failure();
}

// Before-execute records the instruction before its register or memory hooks.
// Reports may also be requested after a rejected capture; fail closed in that case.
const InstructionSnapshot *current_instruction(const RaceWavefrontState &state,
                                               const amdgpu::Wavefront &wf) {
  if (state.trace.size() == 0) {
    report_plugin_failure(wf, "race detector has no current instruction");
    return nullptr;
  }
  return &state.trace[state.trace.size() - 1];
}

/// The bytes of `ranges` that lie within the LDS allocation, for the LDS flush check.
IntervalSet lds_range_bytes(const RaceDetector &detector, std::span<const LdsByteRange> ranges) {
  IntervalSet bytes;
  for (const LdsByteRange &range : ranges) {
    const uint64_t n = detector.ldsBytesInRange(range.address, range.bytes, /*elementBytes=*/1);
    if (n != 0) {
      bytes.append(static_cast<int>(range.address), static_cast<int>(range.address + n));
    }
  }
  bytes.finalize();
  return bytes;
}

/// Match the OR in LLVM's LDS flush: lanes 0 to 5 OR zero into one dword in
/// a single `ds_or_b32`. The wait is checked separately. We don't combine
/// lanes across instructions, so six one-lane ORs or two three-lane ORs on
/// the same dword can still lead to a MISSING_FLUSH report.
bool is_lds_flush(const Instruction &inst, const amdgpu::VectorMemState &d,
                  std::span<const uint32_t, 64> laneBytes, std::span<const uint64_t> addresses) {
  constexpr uint32_t kLanes = 6;
  if (inst.mnemonic() != "ds_or_b32" || d.wf_size < kLanes) {
    return false;
  }
  const size_t stride = d.store_data.size() / d.wf_size;
  if (stride < sizeof(uint32_t)) {
    return false;
  }
  for (uint32_t lane = 0; lane < laneBytes.size(); ++lane) {
    if ((laneBytes[lane] != 0) != (lane < kLanes)) {
      return false;
    }
  }
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    uint32_t operand = 0;
    std::memcpy(&operand, &d.store_data[lane * stride], sizeof(operand));
    if (laneBytes[lane] != 4 || addresses[lane] != addresses[0] || operand != 0) {
      return false;
    }
  }
  return addresses[0] % 4 == 0;
}

void warn_cluster_peer_writes_ignored_once() {
  static std::once_flag warned;
  std::call_once(warned, [] {
    util::Logger::warn(
        "race detector does not model cluster LDS multicast peer writes; peer writes are ignored");
  });
}

bool exec_zero_memory_issue_counts(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Cdna1 || arch == rocjitsu::IsaFamily::Cdna2 ||
         arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4 ||
         arch == rocjitsu::IsaFamily::Cdna5;
}

bool is_buffer_load(const Instruction &inst) {
  return inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Buffer &&
         inst.amdgpu_memory_kind() == amdgpu::MemoryKind::Load;
}

/// Ordinary buffer loads retain their counter slot when TYPE suppresses data.
/// Other mismatched VBUFFER operations remain conservatively uncounted pending
/// validation of their counter behavior; that omission can cause false positives.
bool omits_buffer_counter(const Instruction &inst, const amdgpu::Wavefront &wf) {
  // Every gfx1250 VBUFFER instruction has conditional memory lanes, so others
  // skip decoding their register modifiers.
  if (wf.cu().arch() != rocjitsu::IsaFamily::Cdna5 || !(inst.flags() & CONDITIONAL_MEMORY_LANES)) {
    return false;
  }
  if (is_buffer_load(inst)) {
    return false;
  }
  amdgpu::RegisterModifiers modifiers;
  inst.amdgpu_register_modifiers(modifiers);
  return amdgpu::addr_calc::cdna5_ignores_buffer_resource(modifiers, wf);
}

/// Record a counter position without LDS bytes.
EventId register_counter_slot(WaveRaceState &race, const InstructionSnapshot &instruction,
                              std::span<const amdgpu::MemoryCounterObligation> obligations,
                              MemoryOrderClass memoryOrder, bool is_load) {
  if (obligations.empty()) {
    return {};
  }
  const auto type = is_load ? MemoryEventType::GLOBAL_TO_VGPR : MemoryEventType::VGPR_TO_GLOBAL;
  return race.registerEventWithIntervals(instruction, type, {}, obligations, memoryOrder);
}

bool ordinary_global_access(amdgpu::Operation operation) {
  using enum amdgpu::Operation;
  switch (operation) {
  case GLOBAL_LOAD_I8:
  case GLOBAL_LOAD_U8:
  case GLOBAL_LOAD_I16:
  case GLOBAL_LOAD_U16:
  case GLOBAL_LOAD_B32:
  case GLOBAL_LOAD_B64:
  case GLOBAL_LOAD_B96:
  case GLOBAL_LOAD_B128:
  case GLOBAL_LOAD_ADDTID_B32:
  case GLOBAL_LOAD_D16_U8:
  case GLOBAL_LOAD_D16_I8:
  case GLOBAL_LOAD_D16_B16:
  case GLOBAL_LOAD_D16_HI_U8:
  case GLOBAL_LOAD_D16_HI_I8:
  case GLOBAL_LOAD_D16_HI_B16:
  case GLOBAL_STORE_B8:
  case GLOBAL_STORE_B16:
  case GLOBAL_STORE_B32:
  case GLOBAL_STORE_B64:
  case GLOBAL_STORE_B96:
  case GLOBAL_STORE_B128:
  case GLOBAL_STORE_ADDTID_B32:
  case GLOBAL_STORE_D16_HI_B8:
  case GLOBAL_STORE_D16_HI_B16:
    return true;
  default:
    return false;
  }
}

// The simulator's mtype also encodes the temporal hint, so it cannot
// distinguish all scope and NV combinations. Call only for CDNA5 VGLOBAL.
std::optional<cdna5::VglobalMachineInst> vglobal_fields(const InstructionSnapshot &instruction) {
  cdna5::VglobalMachineInst fields{};
  if (instruction.encoding().size_bytes() != sizeof(fields)) {
    return std::nullopt;
  }
  std::memcpy(&fields, instruction.encoding().data(), sizeof(fields));
  return fields;
}

/// The counter slot a gfx1250 wait-counter producer without memory issue
/// metadata takes when it issues, and whether it returns data:
/// - GLOBAL_INV counts on LOADcnt, and GLOBAL_WB and GLOBAL_WBINV on STOREcnt
///   (CDNA5 ISA 5.7.1.2), in order with the VMEM operations on that counter, as
///   LLVM orders GLOBAL_INV with VMEM reads. None is skipped for EXEC zero
///   (CDNA5 ISA 3.2.2.1).
/// - The LDS lane permutes and DS_SWIZZLE_B32 use the LDS hardware without LDS
///   memory (CDNA5 ISA 11.2.3), and LDS operations count on DScnt and are kept
///   in order (CDNA5 ISA 5.7.1.4). With EXEC zero one is skipped only when
///   DScnt is zero (CDNA5 ISA 3.2.2.1), so its admission is sound either way.
/// - DS_NOP holds an ordered DScnt slot too, as the core memory-wait checker
///   models it; the ISA describes it only as "Do nothing".
struct CounterOnlySlot {
  amdgpu::MemoryCounterObligation obligation;
  bool is_load;
};

std::optional<CounterOnlySlot> counter_only_slot(amdgpu::Operation operation) {
  using amdgpu::MemoryCompletionClass;
  using amdgpu::WaitCounterType;
  if (operation == amdgpu::Operation::GLOBAL_INV) {
    return CounterOnlySlot{{WaitCounterType::LOADCNT, MemoryCompletionClass::VMEM}, true};
  }
  if (operation == amdgpu::Operation::GLOBAL_WB || operation == amdgpu::Operation::GLOBAL_WBINV) {
    return CounterOnlySlot{{WaitCounterType::STORECNT, MemoryCompletionClass::VMEM}, false};
  }
  if (operation == amdgpu::Operation::DS_PERMUTE_B32 ||
      operation == amdgpu::Operation::DS_BPERMUTE_B32 ||
      operation == amdgpu::Operation::DS_BPERMUTE_FI_B32 ||
      operation == amdgpu::Operation::DS_SWIZZLE_B32 || operation == amdgpu::Operation::DS_NOP) {
    return CounterOnlySlot{{WaitCounterType::DSCNT, MemoryCompletionClass::LDS}, true};
  }
  return std::nullopt;
}

void apply_wait_fields(WaveRaceState &state, const amdgpu::WaitFields &fields,
                       rocjitsu::IsaFamily arch) {
  const auto model = amdgpu::waitcnt_model(arch).value();
  PendingWaitCount wait;
  for (size_t i = 0; i < fields.size(); ++i) {
    if (fields[i]) {
      if (const auto counter =
              amdgpu::memory_wait_counter_type(static_cast<amdgpu::WaitCounterKind>(i), model)) {
        wait.add(*counter, static_cast<int>(*fields[i]));
      }
    }
  }
  if (!wait.empty()) {
    state.dispatch(wait);
  }
}

void drain_wave_counters(WaveRaceState &state, rocjitsu::IsaFamily arch) {
  amdgpu::WaitFields drained;
  drained.fill(0);
  apply_wait_fields(state, drained, arch);
}

std::optional<amdgpu::MemoryIssueInfo>
routed_flat_issue_info(const amdgpu::RoutedMemoryIssue &access,
                       const amdgpu::MemoryIssueInfo &decoded, const Instruction &inst,
                       bool issue_both) {
  if (access.decoded_space != amdgpu::DecodedMemorySpace::FLAT ||
      (access.route != amdgpu::MemoryRoute::GLOBAL && access.route != amdgpu::MemoryRoute::LOCAL)) {
    return std::nullopt;
  }

  if (const auto &routed = inst.data_as<amdgpu::VectorMemState>()->routed_issue_info) {
    return routed;
  }
  return issue_both ? decoded : decoded.for_flat_memory_domains(false, false);
}

} // namespace

util::FailureOr<MarkedInstruction> findConflict(const RaceViolation &v, RaceDetector &detector) {
  EventId event_id = v.conflictingEvent;
  if (!detector.events().contains(event_id)) {
    return util::Result::failure();
  }
  return MarkedInstruction{detector.events().instruction(event_id),
                           detector.events().waveId(event_id).value, -1};
}

util::FailureOr<std::string> formatTrace(
    const RingBuffer<InstructionSnapshot, kTraceHistorySize> &trace,
    const std::function<util::FailureOr<std::string>(const InstructionSnapshot &)> &disassemble,
    std::optional<MarkedInstruction> conflict, MarkedInstruction access,
    size_t context_instructions, uint64_t code_base) {
  assert(context_instructions >= 2 && context_instructions <= kTraceHistorySize);
  // A PC below the load address is not in this code object; print it unchanged.
  auto displayed_pc = [code_base](uint64_t pc) {
    return code_base != 0 && pc >= code_base ? pc - code_base : pc;
  };
  const size_t trace_size = trace.size();
  std::optional<size_t> access_index;
  for (size_t i = 0; i < trace_size; ++i) {
    if (trace[i] == access.instruction) {
      access_index = i;
    }
  }
  std::optional<size_t> conflict_index;
  const bool same_wave =
      conflict && conflict->wave == access.wave && conflict->workgroup == access.workgroup;
  if (same_wave) {
    for (size_t i = 0; i < trace_size; ++i) {
      if (trace[i] == conflict->instruction) {
        conflict_index = i;
        break;
      }
    }
  }
  assert((!conflict_index || !access_index || *conflict_index <= *access_index) &&
         "race conflict follows the current access in the wave trace");
  const size_t last = access_index ? *access_index + 1 : trace_size;
  size_t first = access_index.value_or(trace_size);
  if (same_wave) {
    first = conflict_index.value_or(0);
  } else if (conflict) {
    // Waves usually run the same code, so start where this wave last ran the
    // conflicting instruction; that shows its own path to the access.
    first = last - std::min({last, kOtherWaveTraceContext, context_instructions});
    for (size_t i = 0; i < last; ++i) {
      if (trace[i] == conflict->instruction) {
        first = i;
      }
    }
  }
  const size_t span = last > first ? last - first : 0;
  std::vector<bool> shown(trace_size);
  const size_t head = context_instructions / 2;
  const size_t tail = context_instructions - head;
  for (size_t i = first; i < last; ++i) {
    shown[i] = span <= context_instructions || i - first < head || last - i <= tail ||
               trace[i].preserve_in_trace();
  }
  // An elision notice takes a line, so hiding a single instruction saves nothing.
  for (size_t i = first; i < last; ++i) {
    if (!shown[i] && (i == first || shown[i - 1]) && (i + 1 == last || shown[i + 1])) {
      shown[i] = true;
    }
  }
  // Pad PCs to the widest printed one so the instruction column lines up.
  uint64_t widest_pc = 0;
  for (size_t i = first; i < last; ++i) {
    if (shown[i]) {
      widest_pc = std::max(widest_pc, displayed_pc(trace[i].pc()));
    }
  }
  if (conflict && !conflict_index) {
    widest_pc = std::max(widest_pc, displayed_pc(conflict->instruction.pc()));
  }
  if (!access_index) {
    widest_pc = std::max(widest_pc, displayed_pc(access.instruction.pc()));
  }
  const size_t pc_width = std::format("{:#x}", widest_pc).size();
  auto format_pc = [&](uint64_t pc) {
    return std::format("{:<{}}", std::format("{:#x}", displayed_pc(pc)), pc_width);
  };
  std::ostringstream oss;
  if (code_base != 0) {
    oss << std::format("       Code object addresses; the code object is loaded at {:#x}.\n",
                       code_base);
  }
  oss << "       " << std::format("{:<{}}", "PC", pc_width) << "  Instruction\n";
  auto annotation = [&](const MarkedInstruction &mark) {
    oss << "  ; <-- wave " << mark.wave;
    if (mark.lane >= 0) {
      oss << " lane " << mark.lane;
    }
    if (mark.workgroup) {
      oss << " workgroup " << *mark.workgroup;
    }
  };
  auto external = [&](const MarkedInstruction &mark, std::string_view note) -> util::Result {
    const InstructionSnapshot &instruction = mark.instruction;
    util::FailureOr<std::string> text = disassemble(instruction);
    if (text.failed()) {
      return util::Result::failure();
    }
    oss << "  ==>  " << format_pc(instruction.pc()) << "  " << text.value() << note;
    annotation(mark);
    oss << '\n';
    return util::Result::success();
  };
  if (conflict && !conflict_index) {
    if (external(*conflict, same_wave ? "  (before trace window)" : "").failed()) {
      return util::Result::failure();
    }
    if (same_wave) {
      oss << "       ... earlier instructions not recorded ...\n";
    } else {
      oss << "       Execution trace below is for wave " << access.wave;
      if (access.workgroup) {
        oss << " in workgroup " << *access.workgroup;
      }
      oss << ".\n";
    }
  }
  auto is_marked = [&](size_t i) {
    return (conflict_index && i == *conflict_index) || (access_index && i == *access_index);
  };
  auto can_compact = [&](size_t i) {
    return trace[i].is_nop() && !trace[i].preserve_in_trace() && !is_marked(i);
  };
  auto emit = [&](size_t i, size_t end) -> util::Result {
    const bool is_conflict = conflict_index && i == *conflict_index;
    const bool is_access = access_index && i == *access_index;
    const InstructionSnapshot &instruction = trace[i];
    util::FailureOr<std::string> text = disassemble(instruction);
    if (text.failed()) {
      return util::Result::failure();
    }
    oss << ((is_conflict || is_access) ? "  ==>  " : "       ") << format_pc(instruction.pc())
        << "  " << text.value();
    if (is_conflict) {
      annotation(*conflict);
    }
    if (is_access) {
      annotation(access);
    }
    if (end > i + 1) {
      oss << "  ; " << end - i << " executions, through PC "
          << std::format("{:#x}", displayed_pc(trace[end - 1].pc()));
    }
    oss << '\n';
    return util::Result::success();
  };
  for (size_t i = first; i < last;) {
    if (shown[i]) {
      size_t end = i + 1;
      if (can_compact(i)) {
        while (end < last && shown[end] && can_compact(end) &&
               trace[end].pc() > trace[end - 1].pc() &&
               trace[end].pc() - trace[end - 1].pc() == trace[end - 1].encoding().size_bytes() &&
               std::ranges::equal(trace[i].encoding(), trace[end].encoding())) {
          ++end;
        }
      }
      if (emit(i, end).failed()) {
        return util::Result::failure();
      }
      i = end;
    } else {
      const size_t gap = i;
      while (i < last && !shown[i]) {
        ++i;
      }
      oss << "       ... " << i - gap << " instructions elided ...\n";
    }
  }
  if (!access_index && external(access, "  (outside recorded trace)").failed()) {
    return util::Result::failure();
  }
  return oss.str();
}

namespace {

// Load events do not retain a reliable source memory space: FLAT lanes can
// resolve differently, and scalar and direct-to-LDS loads can read scratch.
util::FailureOr<std::string_view> event_description(const EventRegistry &events, EventId event,
                                                    util::DiagnosticEmitter diagnostic) {
  // A barrier arrive is an atomic update that is kept as a read only.
  if (events.barrierArrive(event)) {
    return events.type(event) == MemoryEventType::LDS_TO_VGPR
               ? "arrival at an LDS barrier cell returning the cell to VGPRs"
               : "arrival at an LDS barrier cell";
  }
  if (events.readsLds(event) && events.writesLds(event)) {
    return events.type(event) == MemoryEventType::LDS_TO_VGPR
               ? "atomic update of LDS returning values to VGPRs"
               : "atomic update of LDS";
  }
  using enum MemoryEventType;
  switch (events.type(event)) {
  case LDS_TO_VGPR:
    return "transfer from LDS into VGPRs";
  case VGPR_TO_LDS:
    return "transfer from VGPRs into LDS";
  case GLOBAL_TO_LDS:
    return "load into LDS";
  case LDS_TO_GLOBAL:
    return "transfer from LDS into global memory";
  case LDS_OPERAND_READ:
    return "read from LDS";
  case LDS_TO_LDS:
    return "write from an LDS source";
  case GLOBAL_TO_VGPR:
  case VGPR_TO_GLOBAL:
  case GLOBAL_TO_SGPR:
  case GLOBAL_TO_TTMP:
  case SCALAR_TO_GLOBAL:
    break;
  }
  return diagnostic.emit() << "race event has an unknown memory operation";
}

} // namespace

std::string formatCodePc(uint64_t pc, uint64_t code_base) {
  if (code_base == 0 || pc < code_base) {
    return std::format("{:#x}", pc);
  }
  return std::format("{:#x} (code object {:#x})", pc, pc - code_base);
}

namespace {

// Header field giving the code object load address, omitted when unknown.
std::string codeBaseField(uint64_t code_base) {
  return code_base == 0 ? std::string() : std::format(" code_base={:#x}", code_base);
}

std::string_view ldsHazard(const RaceViolation &v) {
  switch (v.hazard) {
  case LdsHazard::ReadAfterWrite:
    return "RAW";
  case LdsHazard::WriteAfterRead:
    return "WAR";
  case LdsHazard::WriteAfterWrite:
    return "WAW";
  }
  return "unknown";
}

std::string_view hazardDescription(std::string_view conflict) {
  return conflict == "RAW"   ? "read-after-write (RAW)"
         : conflict == "WAR" ? "write-after-read (WAR)"
                             : "write-after-write (WAW)";
}

} // namespace

util::FailureOr<std::string> formatRaceDescription(const RaceViolation &v,
                                                   const EventRegistry &events, uint64_t access_pc,
                                                   rocjitsu::IsaFamily arch,
                                                   util::DiagnosticEmitter diagnostic,
                                                   uint64_t code_base) {
  if (!events.contains(v.conflictingEvent)) {
    return diagnostic.emit() << "race violation references an unavailable conflicting event";
  }
  const util::FailureOr<amdgpu::WaitcntModel> model = amdgpu::waitcnt_model(arch);
  if (model.failed()) {
    return diagnostic.emit() << "race report has an unsupported architecture";
  }
  const EventId event = v.conflictingEvent;
  std::ostringstream oss;
  oss << "Race on LDS byte " << v.index;
  oss << " [workgroup (" << v.workgroupId.x << ", " << v.workgroupId.y << ", " << v.workgroupId.z
      << "), wave " << v.wave;
  if (v.lane >= 0) {
    oss << ", lane " << v.lane;
  }
  oss << "]: " << hazardDescription(ldsHazard(v)) << ".\n";
  oss << "  Current access: " << (v.isWrite ? "write" : "read") << " at PC "
      << formatCodePc(access_pc, code_base) << ".\n";
  std::string_view description;
  if (v.conflictsWithSrc2Read) {
    description = "read of LDS source operand";
  } else if (v.conflictsWithBarrierArrive) {
    description = "arrival at an LDS barrier cell";
  } else {
    const util::FailureOr<std::string_view> event_text =
        event_description(events, event, diagnostic);
    if (event_text.failed()) {
      return util::Result::failure();
    }
    description = event_text.value();
  }
  const int owner = events.waveId(event).value;
  oss << "  Conflict: " << description;
  oss << " at PC " << formatCodePc(events.instruction(event).pc(), code_base) << ", wave " << owner
      << ".\n";
  const bool flat_lds = events.usesFlatLds(event);
  const auto status = events.status(event);
  if (status == EventStatus::ACTIVE && flat_lds && events.ldsAccessComplete(event)) {
    oss << "  Wait requirements satisfied for the LDS access in wave " << owner << ".\n";
  } else if (status == EventStatus::ACTIVE) {
    oss << (flat_lds ? "  Completion of the LDS access for wave " : "  Completion for wave ")
        << owner << " is not guaranteed; pending counters: ";
    std::vector<amdgpu::WaitCounterKind> displayed;
    for (const amdgpu::MemoryCounterObligation obligation : events.counterObligations(event)) {
      const amdgpu::WaitCounterType counter = obligation.wait_counter_type();
      if (!events.hasPendingWaitCounter(event, counter)) {
        continue;
      }
      const amdgpu::WaitCounterKind kind = amdgpu::canonical_wait_counter(counter, model.value());
      if ((flat_lds && kind != amdgpu::WaitCounterKind::Ds) ||
          std::ranges::find(displayed, kind) != displayed.end()) {
        continue;
      }
      if (!displayed.empty()) {
        oss << ", ";
      }
      oss << amdgpu::wait_counter_name(kind, model.value());
      displayed.push_back(kind);
    }
    oss << ".\n";
  } else if (status == EventStatus::WAVE_COMPLETE) {
    oss << "  Wait requirements satisfied for this operation in wave " << owner << ".\n";
  } else {
    return diagnostic.emit() << "race violation references a retired memory event";
  }
  if (owner != v.wave) {
    oss << "  The detector observed no synchronization between waves " << owner << " and " << v.wave
        << " for this access.\n";
  }
  return oss.str();
}

RaceDetectorPlugin::RaceDetectorPlugin() : ExecutionPlugin("race") {}

util::Result RaceDetectorPlugin::initialize(const char *config_json,
                                            util::DiagnosticEmitter diagnostic) {
  initialization_failed_ = false;
  global_max_records_ = 0;
  workgroup_trace_.reset();
  trace_events_ = kDefaultTraceEvents;
  if (!config_json || !*config_json) {
    return util::Result::success();
  }
  flexbuffers::Builder builder;
  flatbuffers::Parser parser;
  if (!parser.ParseFlexBuffer(config_json, nullptr, &builder)) {
    initialization_failed_ = true;
    return diagnostic.emit() << "Race plugin configuration is not valid JSON";
  }
  const flexbuffers::Reference root = flexbuffers::GetRoot(builder.GetBuffer());
  if (!root.IsMap()) {
    initialization_failed_ = true;
    return diagnostic.emit() << "Race plugin configuration must be an object";
  }
  const auto global = root.AsMap()["global_max_records"];
  if (!global.IsNull()) {
    if (!global.IsIntOrUint() || (global.IsInt() && global.AsInt64() < 0) ||
        global.AsUInt64() > std::numeric_limits<uint32_t>::max()) {
      initialization_failed_ = true;
      return diagnostic.emit()
             << "Race plugin 'global_max_records' must be an unsigned 32-bit integer";
    }
    global_max_records_ = global.AsUInt32();
  }
  const flexbuffers::Reference lds_waw = root.AsMap()["lds_waw"];
  if (!lds_waw.IsNull()) {
    if (!lds_waw.IsBool()) {
      initialization_failed_ = true;
      return diagnostic.emit() << "Race plugin 'lds_waw' must be a boolean";
    }
    lds_waw_ = lds_waw.AsBool();
  }
  const flexbuffers::Reference lds_flush = root.AsMap()["lds_flush"];
  if (!lds_flush.IsNull()) {
    if (!lds_flush.IsBool()) {
      initialization_failed_ = true;
      return diagnostic.emit() << "Race plugin 'lds_flush' must be a boolean";
    }
    lds_flush_ = lds_flush.AsBool();
  }
  const auto trace = root.AsMap()["trace"];
  if (!trace.IsNull()) {
    const auto valid_id = [](flexbuffers::Reference id) {
      return id.IsIntOrUint() && (!id.IsInt() || id.AsInt64() >= 0) &&
             id.AsUInt64() <= std::numeric_limits<uint32_t>::max();
    };
    const auto dispatch = trace.AsMap()["dispatch"];
    const auto workgroup = trace.AsMap()["workgroup"];
    if (!trace.IsMap() || !valid_id(dispatch) || !valid_id(workgroup)) {
      initialization_failed_ = true;
      return diagnostic.emit()
             << "Race plugin 'trace' requires unsigned 32-bit 'dispatch' and 'workgroup' IDs";
    }
    const auto event_config = trace.AsMap()["events"];
    if (!event_config.IsNull()) {
      if (!event_config.IsUntypedVector() || event_config.AsVector().size() == 0) {
        initialization_failed_ = true;
        return diagnostic.emit() << "Race plugin 'trace.events' must be a nonempty array";
      }
      constexpr std::pair<std::string_view, TraceEvent> options[] = {
          {"lds", TraceLds},
          {"wait", TraceWait},
          {"barrier", TraceBarrier},
          {"instruction", TraceInstruction}};
      const auto events = event_config.AsVector();
      trace_events_ = 0;
      for (size_t i = 0; i < events.size(); ++i) {
        const auto event = events[i];
        const auto entry = std::ranges::find(options, event.AsString().str(),
                                             &std::pair<std::string_view, TraceEvent>::first);
        if (!event.IsString() || entry == std::end(options)) {
          initialization_failed_ = true;
          return diagnostic.emit()
                 << "Race plugin trace event must be lds, wait, barrier, or instruction";
        }
        trace_events_ |= entry->second;
      }
    }
    workgroup_trace_ = TraceWorkgroup{dispatch.AsUInt32(), workgroup.AsUInt32()};
  }
  const flexbuffers::Reference context = root.AsMap()["trace_context"];
  if (context.IsNull()) {
    return util::Result::success();
  }
  if (!context.IsIntOrUint() || (context.IsInt() && context.AsInt64() < 2) ||
      context.AsUInt64() < 2 || context.AsUInt64() > kTraceHistorySize) {
    initialization_failed_ = true;
    return diagnostic.emit() << "Race plugin 'trace_context' must be an integer between 2 and "
                             << kTraceHistorySize;
  }
  trace_context_ = static_cast<size_t>(context.AsUInt64());
  return util::Result::success();
}

RaceDetectorPlugin::~RaceDetectorPlugin() {
  if (!initialization_failed_) {
    sink().write(getSummary());
  }
}

std::string RaceDetectorPlugin::getSummary() const {
  std::lock_guard<std::mutex> lock(report_mutex_);
  const char *banner = "\n========================================\n"
                       " ROCJITSU RACE DETECTION SUMMARY\n"
                       "========================================\n";
  const std::string missing_flush =
      lds_flush_checked_
          ? "  " + std::to_string(missing_flush_reports_) + " missing LDS flush report(s)\n"
          : std::string();
  const auto global =
      global_max_records_
          ? std::format("  gfx1250 ordinary global checks: {} dispatch(es) exceeded "
                        "the history limit\n",
                        global_overflows_)
          : std::string();
  if (reports_emitted_) {
    return std::string(banner) + "  " + std::to_string(reports_emitted_) +
           " race report(s) emitted; " + std::to_string(observations_suppressed_) +
           " observation(s) suppressed by PC deduplication\n" + missing_flush + global +
           "========================================\n";
  }
  return std::string(banner) + "  No races detected.\n" + missing_flush + global +
         "========================================\n";
}

bool RaceDetectorPlugin::observes_hot_hooks_for_wavefront(const amdgpu::Wavefront *wf) const {
  return wf != nullptr && wf->has_plugin_state(slot_index());
}

void RaceDetectorPlugin::onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) {
  std::lock_guard<std::mutex> lock(report_mutex_);
  // The packet starts a new incarnation even if the CP has wrapped its ID.
  auto &reports =
      dispatch_reports_.insert_or_assign(info.dispatch_id, DispatchReports{}).first->second;
  reports.kernel_name = info.kernelNameOrUnknown();
  reports.kernel_symbol = info.kernelSymbolOrUnknown();
  reports.entry_pc = info.entry_pc;
  if (global_max_records_) {
    if (info.code_target == ROCJITSU_CODE_TARGET_GFX1250) {
      reports.global_history = std::make_shared<GlobalHistory>(global_max_records_);
    } else {
      sink().write(std::format("[rocjitsu] dispatch={} global checking skipped: requires gfx1250\n",
                               info.dispatch_id));
    }
  }
  sink().write(std::format("[rocjitsu] Kernel dispatch: \"{}\" symbol=\"{}\"\n",
                           reports.kernel_name, reports.kernel_symbol));
}

void RaceDetectorPlugin::onAmdgpuDispatchExecutionEnd(uint32_t dispatch_id) {
  std::erase_if(draining_members_,
                [dispatch_id](const auto &member) { return member.first.first == dispatch_id; });
  std::lock_guard lock(report_mutex_);
  dispatch_reports_.erase(dispatch_id);
}

void RaceDetectorPlugin::onAmdgpuDispatchCancelled(uint32_t dispatch_id) {
  onAmdgpuDispatchExecutionEnd(dispatch_id);
}

void RaceDetectorPlugin::onAmdgpuWorkgroupCompleted(uint32_t dispatch_id, uint32_t wg_id) {
  draining_members_.erase({dispatch_id, wg_id});
}

void RaceDetectorPlugin::writeReport(uint32_t dispatch, const DispatchReports &reports,
                                     std::string_view space, bool write, int index, int wave,
                                     int lane, Dim3d workgroup, std::string_view conflict,
                                     std::string_view fields, std::string_view details) {
  sink().write(std::format("RACE kernel={} symbol={} dispatch={} type={} access={} reg={} wave={} "
                           "lane={} wg={},{},{} conflict={}{}\n{}END_RACE\n",
                           reports.kernel_name, reports.kernel_symbol, dispatch, space,
                           write ? "write" : "read", index, wave, lane, workgroup.x, workgroup.y,
                           workgroup.z, conflict, fields, details));
  ++reports_emitted_;
}

void RaceDetectorPlugin::commitGlobalIssue(const amdgpu::Wavefront &wf, RaceWavefrontState &state) {
  auto &race = *state.race_state;
  auto *global = race.global();
  if (!global || !global->hasIssue()) {
    return;
  }
  // An unavailable request blocks the wave and may still be cancelled.
  // Publish as soon as the wave can advance, before processing any wait,
  // signal or other effect of its next instruction.
  const auto check = global->commit(race.getDetector()->acquiredEpochs(race.getWaveId()));
  if (check.firstOverflow) {
    std::lock_guard lock(report_mutex_);
    ++global_overflows_;
    sink().write(std::format("[rocjitsu] dispatch={} incomplete global coverage: "
                             "global_max_records={} exhausted, checking retained ranges only\n",
                             wf.dispatch_id(), global_max_records_));
  }
  if (check.conflict) {
    reportGlobalConflict(wf, state, *check.conflict);
  }
}

void RaceDetectorPlugin::reportGlobalConflict(const amdgpu::Wavefront &wf,
                                              const RaceWavefrontState &state,
                                              const GlobalConflict &conflict) {
  const uint32_t dispatch = wf.dispatch_id();
  const auto &prior = conflict.earlier;
  const auto &current = conflict.later;
  const std::string_view kind = conflict.missingVisibility ? "VISIBILITY"
                                : !current.write           ? "RAW"
                                : prior.write              ? "WAW"
                                                           : "WAR";
  const uint64_t producer_pc = prior.instruction.pc();
  const uint64_t consumer_pc = current.instruction.pc();
  {
    // Claim the report before disassembling, leaving other workers free
    // to publish unrelated findings while we build the trace.
    std::lock_guard lock(report_mutex_);
    const auto entry = dispatch_reports_.find(dispatch);
    if (entry == dispatch_reports_.end()) {
      return; // Another XCD cancelled this dispatch.
    }
    if (!entry->second.global_sites.emplace(producer_pc, consumer_pc, kind).second) {
      ++observations_suppressed_;
      return;
    }
  }
  const auto fields =
      std::format(" address={:#x} producer_wg={} producer_wave={} producer_lane={} "
                  "producer_pc={:#x} consumer_pc={:#x}{}",
                  conflict.address, prior.workgroup, prior.wave.value, conflict.earlierLane,
                  producer_pc, consumer_pc, codeBaseField(wf.code_load_bias()));
  auto description = std::format("Race on GLOBAL byte {:#x} [workgroup {}, wave {} lane {}]: {}.\n"
                                 "  Conflicting {} by workgroup {}, wave {} lane {}.\n",
                                 conflict.address, current.workgroup, current.wave.value,
                                 conflict.laterLane, kind, prior.write ? "write" : "read",
                                 prior.workgroup, prior.wave.value, conflict.earlierLane);
  if (conflict.missingVisibility) {
    description += "  The load can read a stale cache line after the ordered store. "
                   "Use an SE or wider invalidate after the handoff or an SE or wider load.\n";
  } else if (conflict.completed) {
    description += "  The accessing wave lacks an acquire for the completed access.\n";
  } else {
    description += "  The earlier access was still pending at its wave's wait counter.\n";
  }
  util::StringDiagnostic diagnostic;
  const auto trace = formatTrace(
      state.trace,
      [&wf, &diagnostic](const InstructionSnapshot &inst) {
        return wf.disassemble_instruction(inst.encoding(), inst.pc(), diagnostic.emitter());
      },
      MarkedInstruction{prior.instruction, prior.wave.value, conflict.earlierLane, prior.workgroup},
      MarkedInstruction{current.instruction, current.wave.value, conflict.laterLane,
                        current.workgroup},
      trace_context_, wf.code_load_bias());
  if (trace.failed()) {
    report_plugin_failure(wf, "race detector could not disassemble the global access trace");
    std::lock_guard lock(report_mutex_);
    sink().write(diagnostic.message());
    return;
  }
  description += trace.value();
  const auto &coord = wf.wg_coord();
  // The existing report format uses a signed register index. Keep the
  // full 64-bit virtual address in the address field.
  std::lock_guard lock(report_mutex_);
  if (const auto entry = dispatch_reports_.find(dispatch); entry != dispatch_reports_.end()) {
    writeReport(dispatch, entry->second, "GLOBAL", current.write, /*index=*/-1, current.wave.value,
                conflict.laterLane, Dim3d(coord[0], coord[1], coord[2]), kind, fields, description);
  }
}

void RaceDetectorPlugin::writeLdsTrace(const amdgpu::Wavefront &wf, WaveId wave,
                                       const Instruction &inst, std::string_view access,
                                       const IntervalSet &intervals) {
  if (intervals.empty()) {
    return;
  }
  std::string ranges;
  for (const auto &interval : intervals) {
    append_trace_range(ranges, interval.start, interval.end);
  }
  sink().write(std::format("{} event=lds access={} ranges={} inst={}\n",
                           trace_instruction(wf, wave.value, wf.pc), access, ranges,
                           inst.disassemble()));
}

void RaceDetectorPlugin::onAmdgpuRegisterHazard(const amdgpu::RegisterHazardObservation &hazard,
                                                const amdgpu::Wavefront &wf) {
  auto *state = get_state(wf);
  assert(state && state->race_state);
  auto &pending = hazard.write ? state->register_writes : state->register_reads;
  if (!pending.empty() && pending.front().consumer_pc != hazard.consumer_pc) {
    flushRegisterHazards(wf, pending);
  }
  {
    std::lock_guard lock(report_mutex_);
    // Repeated operands can produce identical hazards. Repeated executions of
    // the producer can have different waits and overlap masks at the same PC.
    if (dispatch_reports_[wf.dispatch_id()].register_sites.contains(
            RegisterSite{hazard.consumer_pc, hazard.write}) ||
        std::ranges::find(pending, hazard) != pending.end()) {
      ++observations_suppressed_;
      return;
    }
  }
  pending.push_back(hazard);
  wf.request_plugin_after_execute();
}

void RaceDetectorPlugin::flushRegisterHazards(
    const amdgpu::Wavefront &wf, std::vector<amdgpu::RegisterHazardObservation> &pending) {
  if (pending.empty()) {
    return;
  }
  auto *state = get_state(wf);
  assert(state && state->race_state);
  const auto hazards = std::exchange(pending, {});
  // The dependency with the lowest threshold names the report. Thresholds of
  // different counters are independent, so the description gives each one.
  using Hazard = amdgpu::RegisterHazardObservation;
  const Hazard &hazard = *std::ranges::min_element(hazards, {}, &Hazard::required_wait);
  std::array<const Hazard *, amdgpu::kWaitCounterCount> strictest{};
  for (const Hazard &other : hazards) {
    const Hazard *&current = strictest[amdgpu::WaitCounterPolicy::counter_index(other.counter)];
    if (!current || other.required_wait < current->required_wait) {
      current = &other;
    }
  }
  const uint32_t dispatch = wf.dispatch_id();
  const int wave = state->race_state->getWaveId().value;
  const bool vector = hazard.reg.cls == RegClass::VGPR || hazard.reg.cls == RegClass::ACC_VGPR;
  const int lane = vector && hazard.lane_mask ? std::countr_zero(hazard.lane_mask) : -1;
  const uint64_t code_base = wf.code_load_bias();
  util::StringDiagnostic diagnostic;
  const auto disassemble = [&wf, &diagnostic](const InstructionSnapshot &instruction) {
    return wf.disassemble_instruction(instruction.encoding(), instruction.pc(),
                                      diagnostic.emitter());
  };
  auto details = [&]() -> util::FailureOr<std::string> {
    if (hazard.producer_instruction && hazard.consumer_instruction) {
      // The consumer's instruction notification may not have run yet. Include
      // its owned encoding in a copy of the trace only when emitting a report.
      auto trace = state->trace;
      if (trace.size() == 0 || trace[trace.size() - 1] != *hazard.consumer_instruction) {
        trace.push(*hazard.consumer_instruction);
      }
      return formatTrace(
          trace, disassemble, MarkedInstruction{*hazard.producer_instruction, wave, -1},
          MarkedInstruction{*hazard.consumer_instruction, wave, lane}, trace_context_, code_base);
    }
    // Do not recover historical bytes by reading the code mapping at a saved PC.
    const auto describe =
        [&](const std::optional<InstructionSnapshot> &instruction) -> util::FailureOr<std::string> {
      if (!instruction) {
        return std::string("(encoding unavailable)");
      }
      return disassemble(*instruction);
    };
    auto producer = describe(hazard.producer_instruction);
    if (producer.failed()) {
      return util::Result::failure();
    }
    auto consumer = describe(hazard.consumer_instruction);
    if (consumer.failed()) {
      return util::Result::failure();
    }
    return std::format("  ==>  {}  {}  ; <-- producer, wave {}\n"
                       "  ==>  {}  {}  ; <-- consumer, wave {}\n",
                       formatCodePc(hazard.producer_pc, code_base), producer.value(), wave,
                       formatCodePc(hazard.consumer_pc, code_base), consumer.value(), wave);
  }();
  if (details.failed()) {
    report_plugin_failure(wf, "race detector could not disassemble the instruction trace");
    std::lock_guard lock(report_mutex_);
    sink().write(diagnostic.message());
    return;
  }
  const auto &wg = wf.wg_coord();
  const auto space = register_space(hazard.reg.cls);
  std::string target(space);
  if (vector || hazard.reg.cls == RegClass::SGPR || hazard.reg.cls == RegClass::TTMP) {
    target += " " + format_register_name({hazard.reg.cls, hazard.reg.index});
  }
  using Dependency = amdgpu::RegisterHazardObservation::Dependency;
  const std::string_view conflict = !hazard.write                                   ? "RAW"
                                    : hazard.dependency == Dependency::MemoryResult ? "WAW"
                                                                                    : "WAR";
  const auto previous = hazard.dependency == Dependency::GdsSource      ? "GDS source read"
                        : hazard.dependency == Dependency::ExportSource ? "export source read"
                                                                        : "pending register result";
  const auto model = amdgpu::waitcnt_model(wf.cu().arch());
  if (model.failed()) {
    report_plugin_failure(wf, "race report has an unsupported architecture");
    return;
  }
  const auto counter = amdgpu::wait_counter_name(hazard.counter, model.value());
  std::string waits;
  for (const Hazard *required : strictest) {
    if (required) {
      waits += std::format("{}{} <= {}", waits.empty() ? "" : ", ",
                           amdgpu::wait_counter_name(required->counter, model.value()),
                           required->required_wait);
    }
  }
  std::string registers;
  std::vector<RegisterRef> listed;
  std::string others;
  for (const Hazard &other : hazards) {
    if (std::ranges::find(listed, other.reg) == listed.end()) {
      registers +=
          std::format("{}{}", registers.empty() ? "" : ",", format_register_name(other.reg));
      listed.push_back(other.reg);
    }
    if (&other == &hazard) {
      continue;
    }
    others +=
        std::format("    {}: {} at PC {}, {} <= {}\n", format_register_name(other.reg),
                    other.dependency == Dependency::GdsSource      ? "GDS source read"
                    : other.dependency == Dependency::ExportSource ? "export source read"
                                                                   : "result",
                    formatCodePc(other.producer_pc, code_base),
                    amdgpu::wait_counter_name(other.counter, model.value()), other.required_wait);
  }
  if (!others.empty()) {
    others = "  The access also depends on:\n" + others;
  }
  const auto fields = std::format(
      " producer_pc={:#x} consumer_pc={:#x} checker=core counter={} required_wait={} "
      "width={} lanes={:#x} bytes={:#x} registers={}{}",
      hazard.producer_pc, hazard.consumer_pc, counter, hazard.required_wait, hazard.reg.width,
      hazard.lane_mask, hazard.byte_mask, registers, codeBaseField(code_base));
  const auto description = std::format(
      "Race on {} [workgroup ({}, {}, {}), wave {}{}]: {}.\n"
      "  Current access: {} at PC {}.\n  Conflict: {} at PC {}, wave {}.\n"
      "  Completion for wave {} is not guaranteed; pending counters: {}.\n{}{}",
      target, wg[0], wg[1], wg[2], wave, lane < 0 ? "" : std::format(", lane {}", lane),
      hazardDescription(conflict), hazard.write ? "write" : "read",
      formatCodePc(hazard.consumer_pc, code_base), previous,
      formatCodePc(hazard.producer_pc, code_base), wave, wave, waits, others, details.value());
  std::lock_guard lock(report_mutex_);
  auto &reports = dispatch_reports_[dispatch];
  if (!reports.register_sites.insert(RegisterSite{hazard.consumer_pc, hazard.write}).second) {
    observations_suppressed_ += hazards.size();
    return;
  }
  writeReport(dispatch, reports, space, hazard.write, hazard.reg.index, wave, lane,
              Dim3d(wg[0], wg[1], wg[2]), conflict, fields, description);
}

void RaceDetectorPlugin::onAmdgpuWorkgroupDispatched(uint32_t dispatch_id, uint32_t wg_id, uint32_t,
                                                     uint32_t,
                                                     std::span<amdgpu::Wavefront *> wavefronts) {
  util::StringDiagnostic diagnostic;
  if (RaceDetector::validate_wave_count(wavefronts.size(), diagnostic.emitter()).failed()) {
    for (amdgpu::Wavefront *wavefront : wavefronts) {
      report_plugin_failure(*wavefront, "race detector workgroup exceeds wave capacity");
    }
    std::lock_guard<std::mutex> lock(report_mutex_);
    sink().write(diagnostic.message());
    return;
  }
  if (wavefronts.empty()) {
    return;
  }
  uint32_t num_waves = static_cast<uint32_t>(wavefronts.size());

  auto handler = [this, wf_ptrs = std::vector(wavefronts.begin(), wavefronts.end()),
                  dispatch_id](RaceViolation v) {
    assert(v.wave >= 0 && static_cast<size_t>(v.wave) < wf_ptrs.size() &&
           "wave index out of range");
    amdgpu::Wavefront *wf = wf_ptrs[v.wave];
    auto *ws = get_state(wf);
    assert(ws && ws->race_state && "no wavefront state for race");
    const InstructionSnapshot *current = current_instruction(*ws, *wf);
    if (!current) {
      return;
    }
    uint64_t pc = current->pc();

    {
      std::lock_guard<std::mutex> lock(report_mutex_);
      if (dispatch_reports_[dispatch_id].lds_pcs.contains(pc)) {
        ++observations_suppressed_;
        return;
      }
    }

    auto *detector = ws->race_state->getDetector();
    util::FailureOr<MarkedInstruction> maybe_conflict = findConflict(v, *detector);
    if (maybe_conflict.failed()) {
      report_plugin_failure(*wf, "race violation references an unavailable conflicting event");
      return;
    }
    const MarkedInstruction &conflict = maybe_conflict.value();

    util::StringDiagnostic diagnostic;
    const uint64_t code_base = wf->code_load_bias();
    const util::FailureOr<std::string> description = formatRaceDescription(
        v, detector->events(), pc, wf->cu().arch(), diagnostic.emitter(), code_base);
    if (description.failed()) {
      report_plugin_failure(*wf, "race detector could not describe the conflicting event");
      std::lock_guard<std::mutex> lock(report_mutex_);
      sink().write(diagnostic.message());
      return;
    }
    std::ostringstream oss;
    oss << description.value();
    const std::string_view hazard = ldsHazard(v);

    MarkedInstruction access_mark{*current, v.wave, v.lane};
    util::FailureOr<std::string> trace = formatTrace(
        ws->trace,
        [wf, &diagnostic](const InstructionSnapshot &instruction) {
          return wf->disassemble_instruction(instruction.encoding(), instruction.pc(),
                                             diagnostic.emitter());
        },
        conflict, access_mark, trace_context_, code_base);
    if (trace.failed()) {
      report_plugin_failure(*wf, "race detector could not disassemble the instruction trace");
      std::lock_guard<std::mutex> lock(report_mutex_);
      sink().write(diagnostic.message());
      return;
    }
    oss << trace.value();

    {
      std::lock_guard<std::mutex> lock(report_mutex_);
      auto &reports = dispatch_reports_[dispatch_id];
      const uint64_t conflict_pc = conflict.instruction.pc();
      const bool is_new = !reports.lds_pcs.contains(pc) && !reports.lds_pcs.contains(conflict_pc);
      reports.lds_pcs.insert(pc);
      if (is_new) {
        reports.lds_pcs.insert(conflict_pc);
        const std::string fields =
            std::format(" producer_wave={} producer_pc={:#x} consumer_pc={:#x}{}", conflict.wave,
                        conflict_pc, pc, codeBaseField(code_base));
        writeReport(dispatch_id, reports, "LDS", v.isWrite, v.index, v.wave, v.lane, v.workgroupId,
                    hazard, fields, oss.str());
      } else {
        ++observations_suppressed_;
      }
    }
  };

  auto detector = std::make_shared<RaceDetector>(
      static_cast<int>(num_waves), Dim3d(static_cast<int>(wg_id)), std::move(handler),
      counterCapacitiesForArch(wavefronts.front()->cu().arch()),
      wavefronts.front()->lds().size_bytes(), lds_waw_, wavefronts.front()->cluster_size(),
      wavefronts.front()->cluster_rank());
  if (lds_flush_ && wavefronts.front()->cu().arch() == rocjitsu::IsaFamily::Cdna5) {
    detector->enableLdsFlush();
    lds_flush_checked_ = true;
  }

  std::shared_ptr<GlobalHistory> history;
  if (global_max_records_) {
    std::lock_guard lock(report_mutex_);
    const auto dispatch = dispatch_reports_.find(dispatch_id);
    if (dispatch != dispatch_reports_.end()) {
      history = dispatch->second.global_history;
    }
  }

  for (uint32_t w = 0; w < num_waves; ++w) {
    auto state = std::make_unique<RaceWavefrontState>();
    state->race_state =
        std::shared_ptr<WaveRaceState>(detector, &detector->getWaveRaceState(static_cast<int>(w)));
    if (history) {
      state->race_state->enableGlobalChecking(history);
    }
    wavefronts[w]->set_plugin_state(slot_index(), std::move(state));
  }
}

void RaceDetectorPlugin::onAmdgpuWavefrontHalted(amdgpu::Wavefront &wf) {
  if (wf.has_plugin_state(slot_index())) {
    // An immediately halting s_endpgm gets no after-execute notification.
    auto *state = get_state(wf);
    flushRegisterHazards(wf, state->register_reads);
    flushRegisterHazards(wf, state->register_writes);
    WaveRaceState &race = *state->race_state;
    commitGlobalIssue(wf, *state);
    if (wf.end_reason() != amdgpu::Wavefront::EndReason::None && wf.wait_counters().empty()) {
      drain_wave_counters(race, wf.cu().arch());
    }
    // A workgroup round this wave has not signalled could not complete until
    // now, so the next such round releases what the wave completed.
    auto *detector = race.getDetector();
    detector->waveEnded(race.getWaveId());
    if (wf.cluster_size() > 1 && detector->liveWaves_ == 0 && detector->openBarrierRounds()) {
      draining_members_[{wf.dispatch_id(), wf.wg_id()}] = {wf.cluster_base_wg_id(),
                                                           state->race_state};
    }
  }
  release_wave_state(wf);
}

void RaceDetectorPlugin::onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wf) {
  release_wave_state(wf);
}

void RaceDetectorPlugin::onAmdgpuMemoryAccessCancelled(const Instruction &inst,
                                                       amdgpu::Wavefront &wf) {
  if (wf.has_plugin_state(slot_index())) {
    auto *state = get_state(wf);
    // A cancelled image access no longer reports whether it writes feedback.
    flushRegisterHazards(wf, state->register_writes);
    // Cancelling an issue other than the pending mixed FLAT access leaves that
    // access pending.
    if (state->mixed_lds && state->mixed_lds->instruction == &inst) {
      state->mixed_lds.reset();
    } else if (state->mixed_lds && state->mixed_lds->flush_after_instruction == &inst) {
      state->mixed_lds->flush_after = EventId{};
      state->mixed_lds->flush_after_instruction = nullptr;
    }
    state->race_state->cancelRoutedIssue(inst);
  }
}

void RaceDetectorPlugin::onAmdgpuMixedFlatLdsAccess(const Instruction &, amdgpu::Wavefront &wf) {
  auto *s = get_state(wf);
  if (!s || !s->mixed_lds) {
    return;
  }
  auto &pending = *s->mixed_lds;
  auto &rs = *s->race_state;
  auto &detector = *rs.getDetector();
  const auto wave = rs.getWaveId();
  const bool reads =
      pending.reads && detector.mayConflict(pending.intervals, wave, false, pending.order);
  const bool writes =
      pending.writes && detector.mayConflict(pending.intervals, wave, true, pending.order);
  if (reads || writes) {
    for (const auto &access : pending.lanes) {
      if (reads) {
        detector.validateRead(access.address, wave, access.lane, access.bytes, pending.order,
                              access.atomic_bytes);
      }
      if (writes) {
        detector.validateWriteAfterRead(access.address, wave, access.lane, access.bytes,
                                        pending.order, access.atomic_bytes);
      }
    }
  }
  if (writes && lds_waw_) {
    for (const auto &access : pending.lanes) {
      detector.validateWriteAfterWrite(access.address, wave, access.lane, access.bytes,
                                       pending.order, access.atomic_bytes);
    }
  }
  if (pending.acquires_barrier_cells) {
    detector.acquireBarrierCells(wave, pending.intervals);
  }
  // A flush issued after the access (flush_after), as LLVM places it, covers
  // the write.
  if (auto *tracker = detector.ldsFlush(); tracker && pending.flush_writer) {
    tracker->recordLateWrite(wave, pending.event, pending.intervals, *pending.flush_writer,
                             pending.flush_after);
  }
  detector.attachLdsIntervals(pending.event, std::move(pending.intervals));
  s->mixed_lds.reset();
}

void RaceDetectorPlugin::onAmdgpuImageFeedbackQualified(const Instruction &,
                                                        amdgpu::Wavefront &wf) {
  flushRegisterHazards(wf, get_state(wf)->register_writes);
}

void RaceDetectorPlugin::onAmdgpuRoutedMemoryIssue(const amdgpu::RoutedMemoryIssue &access,
                                                   const Instruction &inst, amdgpu::Wavefront &wf) {
  auto *s = get_state(wf);
  assert(s && s->race_state);
  auto *rs = s->race_state.get();
  // Image store data is checked just before routing.
  flushRegisterHazards(wf, s->register_reads);
  rs->beginRoutedIssue(inst);
  auto *detector = rs->getDetector();
  auto waveId = rs->getWaveId();
  const InstructionSnapshot *current = current_instruction(*s, wf);
  if (!current) {
    return;
  }
  const InstructionSnapshot &instruction = *current;
  // One DDS request faults the entire FLAT operation before any segment accesses memory.
  if (access.flat_dds_lane_mask) {
    return;
  }
  if (const auto *data = inst.data();
      data && (data->tag() == amdgpu::LOCAL_MEM || data->tag() == amdgpu::GLOBAL_MEM) &&
      inst.data_as<amdgpu::VectorMemState>()->rejects_routed_access()) {
    return;
  }
  const auto *decoded = inst.amdgpu_memory_issue_info();
  assert(decoded && "memory instruction reached the race detector without issue metadata");
  if (!decoded) {
    return;
  }
  const auto arch = wf.cu().arch();
  const bool issue_both = amdgpu::flat_issues_both_counter_domains(arch, wf.exec());
  auto routed = routed_flat_issue_info(access, *decoded, inst, issue_both);
  const uint64_t shared_lanes = access.flat_local_lane_mask | access.flat_dds_lane_mask;
  const auto *flat_state = routed ? inst.data_as<amdgpu::VectorMemState>() : nullptr;
  const bool split_flat = flat_state && issue_both && (flat_state->is_load || shared_lanes != 0) &&
                          !flat_state->lds_dst;
  const bool gfx10 = arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2;
  if (split_flat) {
    const auto &state = *flat_state;
    // Only the LDS pipeline carries LDS bytes, but both pipelines occupy a counter position.
    const auto vmem = decoded->for_flat_memory_domains(true, false);
    register_counter_slot(*rs, instruction, vmem.counter_obligations(),
                          memoryOrderForObligations(vmem.counter_obligations()), state.is_load);
    routed = decoded->for_flat_memory_domains(false, true);
    if (!(state.exec_mask & shared_lanes)) {
      const auto obligations = routed->counter_obligations();
      const auto type = state.is_load ? MemoryEventType::LDS_TO_VGPR : MemoryEventType::VGPR_TO_LDS;
      rs->registerEvent(instruction, type, obligations, memoryOrderForObligations(obligations));
      return;
    }
  } else if (flat_state && issue_both && !flat_state->is_load && flat_state->exec_mask) {
    // A VMEM-only store leaves the LDS slot without a memory dependency.
    routed = decoded->for_flat_memory_domains(true, false);
  }
  const auto &issue = routed ? *routed : *decoded;
  const auto obligations = issue.counter_obligations();
  const MemoryOrderClass memoryOrder = memoryOrderForObligations(obligations);
  if (inst.data()->tag() == amdgpu::LOCAL_MEM || inst.data()->tag() == amdgpu::GLOBAL_MEM) {
    const auto &d = *inst.data_as<amdgpu::VectorMemState>();
    // The pipeline plan also contains any slots with no data dependency,
    // including both domains of an empty GFX10-GFX12 generic FLAT instruction.
    const auto &issued = d.routed_issue_info ? *d.routed_issue_info : issue;
    if (d.exec_mask == 0 && !(gfx10 && inst.mnemonic().starts_with("ds_gws_")) &&
        !d.ordered_count && !d.gds_m0) {
      if (omits_buffer_counter(inst, wf) ||
          (!arch_is_rdna(arch) && !exec_zero_memory_issue_counts(arch)) ||
          (arch_is_cdna_4_or_lower(arch) && wf.exec() != 0 && !(routed && issue_both))) {
        return;
      }
      auto counted = issued;
      if (exec_zero_memory_issue_counts(arch) && wf.exec() == 0) {
        counted = issued.for_exec_zero(arch, inst.mnemonic());
      }
      if (counted.empty()) {
        return;
      }
      if (arch_is_cdna_4_or_lower(arch)) {
        register_counter_slot(*rs, instruction, counted.counter_obligations(),
                              memoryOrderForObligations(counted.counter_obligations()), d.is_load);
        return;
      }
      // An empty CDNA5 async copy still takes an ASYNCcnt slot. Keep its direction
      // for barrier arrivals and partial waits even though it touches no LDS bytes.
      if ((d.lds_src || d.lds_dst) && std::ranges::any_of(obligations, [](const auto &obligation) {
            return obligation.wait_counter_type() == amdgpu::WaitCounterType::ASYNCCNT;
          })) {
        rs->registerLdsRangeEvent(instruction,
                                  d.lds_src ? MemoryEventType::LDS_TO_GLOBAL
                                            : MemoryEventType::GLOBAL_TO_LDS,
                                  {}, obligations, memoryOrder);
        return;
      }
      if (arch == rocjitsu::IsaFamily::Cdna5 && wf.exec() != 0 && !routed &&
          !is_buffer_load(inst)) {
        return;
      }
      const bool local = access.route == amdgpu::MemoryRoute::LOCAL;
      if (local || access.route == amdgpu::MemoryRoute::GLOBAL) {
        // An instruction can occupy counter slots without reading or writing any lanes.
        const auto reg_load =
            local ? MemoryEventType::LDS_TO_VGPR : MemoryEventType::GLOBAL_TO_VGPR;
        const auto reg_store =
            local ? MemoryEventType::VGPR_TO_LDS : MemoryEventType::VGPR_TO_GLOBAL;
        const bool unconditional = gfx10 || issued.counts_with_empty_exec ||
                                   (routed && issue_both) ||
                                   (arch == rocjitsu::IsaFamily::Cdna5 &&
                                    (wf.exec() != 0 || !rs->getWaveMemoryEvents().empty()));
        for (const auto &obligation : counted.counter_obligations()) {
          if (!unconditional && !rs->hasPendingCounter(obligation.wait_counter_type())) {
            continue;
          }
          const bool returns =
              d.is_load && obligation.wait_counter_type() != amdgpu::WaitCounterType::EXPCNT;
          rs->registerEvent(instruction, returns ? reg_load : reg_store, std::span(&obligation, 1),
                            obligation.completion_class());
        }
      }
      return;
    }
    if (routed && !split_flat && issue_both) {
      for (const auto &obligation : decoded->counter_obligations()) {
        const auto counter = obligation.wait_counter_type();
        if (std::ranges::find(obligations, counter,
                              &amdgpu::MemoryCounterObligation::wait_counter_type) ==
            obligations.end()) {
          rs->registerEvent(instruction,
                            d.is_load ? MemoryEventType::GLOBAL_TO_VGPR
                                      : MemoryEventType::VGPR_TO_GLOBAL,
                            std::span(&obligation, 1), obligation.completion_class());
        }
      }
    }
  }

  // RDNA2 issues vector memory instructions with empty effective EXEC,
  // including loads and returning atomics nullified by VGPR tuple bounds.
  // Keep each routed counter obligation in order without LDS bytes.
  const auto count_empty_issue = [&](MemoryEventType type) {
    if (wf.cu().arch() == rocjitsu::IsaFamily::Rdna2 && !obligations.empty()) {
      rs->registerEvent(instruction, type, obligations, memoryOrder);
    }
  };
  const bool mixedFlat = inst.data()->tag() == amdgpu::GLOBAL_MEM && shared_lanes != 0;
  if (inst.data()->tag() == amdgpu::LOCAL_MEM || mixedFlat) {
    auto &d = *inst.data_as<amdgpu::VectorMemState>();
    const bool ordered_gds = amdgpu::has_ordered_gds_writeback(arch);
    const bool protect_gds_sources = amdgpu::checks_gds_source_lifetime(arch);
    if ((ordered_gds || protect_gds_sources) &&
        (d.gds_m0 || std::ranges::any_of(obligations, [](auto o) {
           return o.completion_class() == MemoryOrderClass::GDS;
         }))) {
      for (const auto &obligation : obligations) {
        register_counter_slot(*rs, instruction, std::span(&obligation, 1),
                              obligation.completion_class(), d.is_load);
      }
      return;
    }
    const uint64_t execMask = split_flat ? d.exec_mask & shared_lanes : d.exec_mask;
    const bool native_ds =
        (arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5) &&
        !inst.mnemonic().starts_with("flat_") && !d.lds_stack_inputs;

    const uint32_t granule = native_ds && d.atomic_op == amdgpu::AtomicOp::NONE
                                 ? (d.is_load ? std::min(d.elem_size, 4u) : 1u)
                                 : d.elem_size;
    // DDS and allocation-OOB lanes participate in the instruction's
    // dependencies, but do not access bytes in the ordinary LDS allocation.
    uint64_t activeLdsLanes =
        (d.ds_src2 || arch == rocjitsu::IsaFamily::Cdna3) ? d.lane_mask : execMask;
    // LDS byte checks follow requesting lanes. Register dependencies can cover more lanes.
    // A parameter load writes all four quad lanes while only three lanes read LDS.
    if (access.decoded_space == amdgpu::DecodedMemorySpace::LOCAL) {
      activeLdsLanes = access.request_lane_mask;
    }
    const uint64_t ldsMask =
        d.gds || d.gds_m0 ? 0
                          : (mixedFlat || access.normalized_to_local
                                 ? activeLdsLanes & access.flat_local_lane_mask
                                 : activeLdsLanes) &
                                ~(access.flat_dds_lane_mask | access.flat_local_oob_lane_mask);
    const bool src2Write = d.is_ds_write_src2();
    LdsAccess ldsAccess{
        .uses_flat_lds = routed.has_value(),
        .read_modify_write =
            (routed.has_value() || access.decoded_space == amdgpu::DecodedMemorySpace::LOCAL) &&
            d.atomic_op != amdgpu::AtomicOp::NONE && !src2Write};
    ldsAccess.aligned_atomic_bytes = ldsAccess.read_modify_write ? d.elem_size : 0;
    // The DS barrier arrives update an LDS barrier cell (CDNA5 ISA 11.2.2).
    // Each arrival is reported through onAmdgpuLdsBarrierArrived() once the
    // instruction executes.
    ldsAccess.barrier_arrive =
        ldsAccess.read_modify_write && d.atomic_op == amdgpu::AtomicOp::BARRIER_ARRIVE;
    const auto ldsOrder = ldsAccess.order(memoryOrder);
    const auto type = src2Write   ? MemoryEventType::LDS_TO_LDS
                      : d.is_load ? MemoryEventType::LDS_TO_VGPR
                                  : MemoryEventType::VGPR_TO_LDS;
    if (amdgpu::cdna1_ds_atomic_nullified(d, arch, wf.vgpr_alloc())) {
      if (!obligations.empty()) {
        rs->registerEvent(instruction, type, obligations, memoryOrder);
      }
      return;
    }
    if (execMask == 0) {
      count_empty_issue(type);
      return;
    }
    const uint32_t perLaneBytes = d.num_elems * d.elem_size;
    const uint32_t elementBytes = d.atomic_op == amdgpu::AtomicOp::NONE ? granule : perLaneBytes;
    const uint32_t wholeLaneBytes = elementBytes ? perLaneBytes / elementBytes * elementBytes : 0;
    const auto allocation = access.lds_allocation;
    const uint64_t begin = allocation ? allocation->begin : 0;
    const uint64_t allocationEnd =
        allocation ? allocation->end : std::numeric_limits<uint64_t>::max();
    // Both limits use the same element size, so intersect them before rounding.
    const uint64_t end = std::min<uint64_t>(wf.lds().size_bytes(), allocationEnd);

    const auto bounds =
        amdgpu::indexed_ds_access_bounds(d, wf.cu().arch(), wf.lds_base(), wf.lds_size());
    const auto atomicWidth = [&](uint64_t address, uint64_t bytes) -> uint8_t {
      return ldsAccess.read_modify_write && bytes == d.elem_size && address % d.elem_size == 0
                 ? d.elem_size
                 : 0;
    };
    const bool secondAccess = d.has_second_ds_address(wf.cu().arch(), ldsMask);
    IntervalSet src2Reads;
    const std::array<std::span<const uint64_t>, 2> addressSets{d.per_lane_addr,
                                                               d.ds2_per_lane_addr};
    const size_t numAddressSets = secondAccess || d.ds_src2 ? 2 : 1;
    std::array<uint64_t, 2> setLanes{};
    for (size_t set = 0; set < numAddressSets; ++set) {
      setLanes[set] = ldsMask & ~(set == 0 ? d.ds_oob_lane_mask : d.ds2_oob_lane_mask);
      if (wf.wf_size() < 64) {
        setLanes[set] &= (1ULL << wf.wf_size()) - 1;
      }
    }
    // Retain each address set's own in-bounds lanes and bytes within the LDS allocation.
    std::array<std::array<uint32_t, 64>, 2> laneBytes;
    bool laneBytesKnown = false;
    IntervalSet intervals;
    const bool wholeElements = perLaneBytes != 0 && wholeLaneBytes == perLaneBytes;
    // Allocate on first use so static TLS stays small on preloaded host threads.
    thread_local std::unique_ptr<LdsFootprintCache> footprintCache;
    if (!footprintCache) {
      footprintCache = std::make_unique<LdsFootprintCache>();
    }
    LdsFootprintCache &footprints = *footprintCache;
    const LdsFootprintCache::Access footprint{instruction.pc(), perLaneBytes, wf.wf_size(),
                                              setLanes, addressSets};
    const bool cacheable = wholeElements && !d.ds_src2 && !ldsAccess.read_modify_write &&
                           std::ranges::all_of(std::array{size_t{0}, size_t{1}}, [&](size_t set) {
                             return !setLanes[set] || addressSets[set].size() >= wf.wf_size();
                           });
    const std::optional<uint64_t> base =
        cacheable ? LdsFootprintCache::base(footprint) : std::nullopt;
    const LdsFootprintCache::Shape *shape = base ? footprints.find(footprint, *base) : nullptr;
    if (shape) {
      const uint64_t lowest = *base + shape->lowest();
      const uint64_t highest = *base + shape->highest();
      const bool fits = lowest >= begin &&
                        (!bounds || (bounds->contains(lowest) && bounds->contains(highest))) &&
                        highest < end && end - highest >= perLaneBytes &&
                        highest + perLaneBytes <= std::numeric_limits<int>::max();
      if (fits) {
        shape->appendTo(intervals, *base);
      } else {
        shape = nullptr;
      }
    }
    // Appending one address set at a time lets neighboring lanes merge into
    // the previous interval before the final sort.
    bool everyLaneKeepsAllBytes = true;
    for (size_t set = 0; !shape && set < numAddressSets; ++set) {
      if (set == 0) {
        laneBytes = {};
        laneBytesKnown = true;
      }
      for (uint64_t lanes = setLanes[set]; lanes; lanes &= lanes - 1) {
        const auto lane = static_cast<uint32_t>(std::countr_zero(lanes));
        const uint64_t address = addressSets[set][lane];
        if (address < begin || address >= end || (bounds && !bounds->contains(address))) {
          everyLaneKeepsAllBytes = false;
          continue;
        }
        const uint64_t available = end - address;
        const uint64_t bytes =
            available >= wholeLaneBytes ? wholeLaneBytes : available / elementBytes * elementBytes;
        if (bytes == 0) {
          everyLaneKeepsAllBytes = false;
          continue;
        }
        // Interval endpoints use signed indices even when the configured LDS
        // backing is larger. Keep its counter position below.
        if (address + bytes > std::numeric_limits<int>::max()) {
          everyLaneKeepsAllBytes = false;
          continue;
        }
        if (set == 1 && d.ds_src2) {
          detector->validateRead(static_cast<int>(address), waveId, lane, bytes, ldsOrder);
          src2Reads.append(static_cast<int>(address), static_cast<int>(address + bytes));
          continue;
        }
        if (ldsAccess.aligned_atomic_bytes && !atomicWidth(address, bytes)) {
          ldsAccess.aligned_atomic_bytes = 0;
        }
        everyLaneKeepsAllBytes &= bytes == perLaneBytes;
        laneBytes[set][lane] = static_cast<uint32_t>(bytes);
        intervals.append(static_cast<int>(address), static_cast<int>(address + bytes));
      }
    }
    if (!shape) {
      intervals.finalize();
      if (base && everyLaneKeepsAllBytes && !intervals.empty()) {
        footprints.store(footprint, *base, intervals);
      }
    }
    if (traces(wf, TraceLds)) {
      const auto direction = ldsAccess.read_modify_write ? "read_write"
                             : d.is_load                 ? "read"
                                                         : "write";
      writeLdsTrace(wf, waveId, inst, direction, intervals);
      src2Reads.finalize();
      writeLdsTrace(wf, waveId, inst, "read", src2Reads);
    }
    const auto knownLaneBytes = [&]() -> const std::array<std::array<uint32_t, 64>, 2> & {
      if (!laneBytesKnown) {
        laneBytes = {};
        for (size_t set = 0; set < numAddressSets; ++set) {
          for (uint64_t lanes = setLanes[set]; lanes; lanes &= lanes - 1) {
            laneBytes[set][std::countr_zero(lanes)] = perLaneBytes;
          }
        }
        laneBytesKnown = true;
      }
      return laneBytes;
    };
    // The global pipeline validates translations before touching mixed FLAT's LDS lanes.
    // Keep the counter positions at issue, and attach the LDS bytes at access.
    const bool defer_lds =
        mixedFlat && d.routed_issue_info && !intervals.empty() && !obligations.empty();
    if (defer_lds) {
      auto &pending = s->mixed_lds.emplace(RaceWavefrontState::MixedLdsAccess{});
      pending.instruction = &inst;
      pending.order = ldsOrder;
      pending.reads = d.is_load || ldsAccess.read_modify_write;
      pending.writes = !d.is_load || ldsAccess.read_modify_write;
    }
    // When every lane is an aligned atomic of one width, the instruction-wide
    // check exempts matching atomics as each lane's check does.
    const bool checkReads = !defer_lds && (d.is_load || ldsAccess.read_modify_write) &&
                            detector->mayConflict(intervals, waveId, /*isWrite=*/false, ldsOrder,
                                                  ldsAccess.aligned_atomic_bytes);
    // A barrier arrive updates its cell atomically, so it races with no read
    // of the cell and is checked only as a read, against writes of it.
    const bool checkWrites = !defer_lds && (!d.is_load || ldsAccess.read_modify_write) &&
                             !ldsAccess.barrier_arrive &&
                             detector->mayConflict(intervals, waveId, /*isWrite=*/true, ldsOrder,
                                                   ldsAccess.aligned_atomic_bytes);
    if (defer_lds || checkReads || checkWrites) {
      const auto &bytesByLane = knownLaneBytes();
      for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
        for (size_t set = 0; set < numAddressSets; ++set) {
          const int bytes = static_cast<int>(bytesByLane[set][lane]);
          if (bytes == 0) {
            continue;
          }
          const int address = static_cast<int>(addressSets[set][lane]);
          const auto atomicBytes = atomicWidth(address, bytes);
          if (defer_lds) {
            s->mixed_lds->lanes.push_back({address, static_cast<int>(lane), bytes, atomicBytes});
            continue;
          }
          if (checkReads) {
            detector->validateRead(address, waveId, static_cast<int>(lane), bytes, ldsOrder,
                                   atomicBytes);
          }
          if (checkWrites) {
            detector->validateWriteAfterRead(address, waveId, static_cast<int>(lane), bytes,
                                             ldsOrder, atomicBytes);
          }
        }
      }
    }
    // Finish WAR checks for the whole instruction before WAW can claim its PC.
    if (checkWrites && lds_waw_) {
      const auto &bytesByLane = knownLaneBytes();
      for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
        for (size_t set = 0; set < numAddressSets; ++set) {
          const int bytes = static_cast<int>(bytesByLane[set][lane]);
          if (bytes == 0) {
            continue;
          }
          const int address = static_cast<int>(addressSets[set][lane]);
          detector->validateWriteAfterWrite(address, waveId, static_cast<int>(lane), bytes,
                                            ldsOrder, atomicWidth(address, bytes));
        }
      }
    }
    // A load, or an atomic that returns the old value, of an LDS barrier cell
    // observes its phase, and acquires what its completed phases released. A
    // mixed FLAT load does so when its LDS lanes are accessed.
    if (defer_lds) {
      s->mixed_lds->acquires_barrier_cells = d.is_load;
    } else if (d.is_load) {
      detector->acquireBarrierCells(waveId, intervals);
    }
    if (obligations.empty()) {
      return;
    }
    // Only ordinary LDS lanes contribute intervals. When results split by route,
    // the vector-memory lanes have already been registered separately.
    if (defer_lds) {
      s->mixed_lds->intervals = std::exchange(intervals, IntervalSet{});
    }
    const auto event =
        rs->registerEventWithIntervals(instruction, type, std::move(intervals), obligations,
                                       memoryOrder, ldsAccess, defer_lds || d.ds_src2);
    if (auto *tracker = detector->ldsFlush();
        tracker && event.isValid() && !ldsAccess.barrier_arrive &&
        (!d.is_load || d.atomic_op != amdgpu::AtomicOp::NONE)) {
      if (defer_lds) {
        // A mixed FLAT access writes its LDS lanes after its global lanes
        // complete, if its issue is not cancelled, possibly after a later flush
        // issues; onAmdgpuMixedFlatLdsAccess() records the write.
        s->mixed_lds->flush_writer = instruction;
      } else if (numAddressSets == 1 && is_lds_flush(inst, d, laneBytes[0], addressSets[0])) {
        tracker->recordFlush(waveId, event);
        if (s->mixed_lds && s->mixed_lds->flush_writer && !s->mixed_lds->flush_after.isValid()) {
          s->mixed_lds->flush_after = event;
          s->mixed_lds->flush_after_instruction = &inst;
        }
      } else {
        tracker->recordWrite(waveId, event, detector->events().ldsIntervals(event), instruction);
      }
    }
    if (event.isValid() && d.ds_src2) {
      src2Reads.finalize();
      detector->attachSrc2Source(event, std::move(src2Reads));
    }
    if (defer_lds) {
      if (event.isValid()) {
        s->mixed_lds->event = event;
      } else {
        s->mixed_lds.reset();
      }
    }
    return;
  }

  if (inst.data()->tag() == amdgpu::GLOBAL_MEM) {
    auto &d = *inst.data_as<amdgpu::VectorMemState>();
    const bool trace = traces(wf, TraceLds);
    if (d.lds_dst) {
      uint32_t perLaneBytes = d.buffer_components
                                  ? 4u * d.destination_vgpr_count()
                                  : d.num_elems * (d.lds_dword_extend ? 4u : d.elem_size);
      // A cluster load outside a cluster is an ordinary global load (CDNA5 ISA
      // 10.7), so the mask selects targets only when the wave is in a cluster,
      // as in the memory pipeline.
      if (d.cluster_multicast && d.cluster_mcast_mask != 0 && wf.cluster_size() > 1) {
        uint32_t selfMask = amdgpu::cluster_multicast_rank_mask(wf.cluster_rank());
        uint32_t peerMask = d.cluster_mcast_mask & ~selfMask;
        if (peerMask != 0) {
          warn_cluster_peer_writes_ignored_once();
        }
        if ((d.cluster_mcast_mask & selfMask) == 0) {
          // A peer-only multicast writes no local LDS, but the issuing wave still
          // gets its completion (CDNA5 ISA 10.7), in issue order with its other
          // async loads (10.8). Register an event without LDS lanes so it takes
          // its counter slot.
          if (!obligations.empty()) {
            const uint32_t noAddrs[64] = {};
            rs->registerLdsEvent(instruction, MemoryEventType::GLOBAL_TO_LDS, /*execMask=*/0,
                                 wf.wf_size(), std::span<const uint32_t>(noAddrs, wf.wf_size()),
                                 perLaneBytes, obligations, memoryOrder);
          }
          return;
        }
      }
      uint32_t ldsAddrs[64];
      IntervalSet trace_ranges;
      const uint64_t validLaneMask = amdgpu::lds_destination_write_mask(d, wf.cu().arch());
      for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
        ldsAddrs[lane] =
            d.lds_per_lane_addr ? d.per_lane_lds_addr[lane] : d.lds_base + lane * perLaneBytes;
        // Check each written lane against pending LDS accesses, such as a tensor
        // store's source or a DS read, as the DS write path does. That includes
        // the wave's own pending DS reads: the ISA does not establish that a
        // direct-to-LDS write waits for them, so as a conservative rule the
        // overlap is reported until a DS wait completes the read.
        if (!(validLaneMask & (1ULL << lane))) {
          continue;
        }
        const auto bytes = detector->ldsBytesInRange(ldsAddrs[lane], perLaneBytes, perLaneBytes);
        if (bytes != 0) {
          if (trace) {
            trace_ranges.append(ldsAddrs[lane], ldsAddrs[lane] + bytes);
          }
          // An async barrier arrival, tracked as a read of its cell, stays in
          // order with the same wave's async loads to LDS (CDNA5 ISA 11.2.2).
          detector->validateWriteAfterRead(static_cast<int>(ldsAddrs[lane]), waveId,
                                           static_cast<int>(lane), static_cast<int>(bytes),
                                           memoryOrder);
        }
      }
      if (trace) {
        trace_ranges.finalize();
        writeLdsTrace(wf, waveId, inst, "write", trace_ranges);
      }
      if (lds_waw_) {
        // Two async loads can write LDS out of order even though they decrement
        // ASYNCcnt in order (CDNA5 ISA 10.8).
        const auto ldsWriteOrder =
            memoryOrder == MemoryOrderClass::ASYNC_LOAD ? MemoryOrderClass::UNORDERED : memoryOrder;
        for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
          if (!(validLaneMask & (1ULL << lane))) {
            continue;
          }
          const auto bytes = detector->ldsBytesInRange(ldsAddrs[lane], perLaneBytes, perLaneBytes);
          if (bytes != 0) {
            detector->validateWriteAfterWrite(static_cast<int>(ldsAddrs[lane]), waveId,
                                              static_cast<int>(lane), static_cast<int>(bytes),
                                              ldsWriteOrder);
          }
        }
      }
      if (lds_waw_ && detector->ldsFlush()) {
        IntervalSet flush_bytes;
        for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
          const auto bytes =
              validLaneMask & (1ULL << lane)
                  ? detector->ldsBytesInRange(ldsAddrs[lane], perLaneBytes, perLaneBytes)
                  : 0;
          if (bytes != 0) {
            flush_bytes.append(static_cast<int>(ldsAddrs[lane]),
                               static_cast<int>(ldsAddrs[lane] + bytes));
          }
        }
        flush_bytes.finalize();
        check_lds_flush(wf, instruction, flush_bytes);
      }
      if (obligations.empty()) {
        return;
      }
      rs->registerLdsEvent(instruction, MemoryEventType::GLOBAL_TO_LDS, validLaneMask, wf.wf_size(),
                           std::span<const uint32_t>(ldsAddrs, wf.wf_size()), perLaneBytes,
                           obligations, memoryOrder);
    } else if (d.lds_src) {
      // An async store reads its LDS source, which stays an LDS read until a
      // wait retires the store. Async copies may access LDS out of order with
      // each other (CDNA5 ISA 10.8). The ISA does not establish their LDS access
      // order relative to DS instructions or tensor DMA, so as a conservative
      // rule the read is checked as unordered against every pending LDS write,
      // including the wave's own DS writes, async loads and tensor loads.
      // Each lane reads the leading bytes the execution recorded: the bytes of
      // its source inside the allocation. They are checked and registered at
      // byte granularity.
      std::vector<LdsByteRange> ranges;
      ranges.reserve(wf.wf_size());
      IntervalSet trace_ranges;
      for (uint32_t lane = 0; lane < wf.wf_size(); ++lane) {
        const uint32_t address = d.per_lane_lds_addr[lane];
        const uint32_t laneBytes = d.per_lane_lds_src_bytes[lane];
        if (!(d.exec_mask & (1ULL << lane)) || address == amdgpu::kInvalidLdsAddress ||
            laneBytes == 0) {
          continue;
        }
        ranges.push_back({.address = address, .bytes = laneBytes});
        const auto bytes = detector->ldsBytesInRange(address, laneBytes, /*elementBytes=*/1);
        if (bytes != 0) {
          if (trace) {
            trace_ranges.append(address, address + bytes);
          }
          detector->validateRead(static_cast<int>(address), waveId, static_cast<int>(lane),
                                 static_cast<int>(bytes), MemoryOrderClass::UNORDERED);
        }
      }
      if (trace) {
        trace_ranges.finalize();
        writeLdsTrace(wf, waveId, inst, "read", trace_ranges);
      }
      if (detector->ldsFlush()) {
        check_lds_flush(wf, instruction, lds_range_bytes(*detector, ranges));
      }
      if (obligations.empty()) {
        return;
      }
      // One event per instruction, so the store takes one ASYNCcnt slot, also
      // when no lane reads LDS.
      rs->registerLdsRangeEvent(instruction, MemoryEventType::LDS_TO_GLOBAL, ranges, obligations,
                                memoryOrder);
    } else if (!d.is_load && d.lds_per_lane_addr) {
      // The global request owns both counter obligations. Its LDS reads
      // participate in races even though the payload never uses a VGPR.
      const uint32_t bytes = d.num_elems * d.elem_size;
      uint64_t sourceLanes = 0;
      IntervalSet trace_ranges;
      for (uint64_t lanes = access.request_lane_mask; lanes; lanes &= lanes - 1) {
        const unsigned lane = std::countr_zero(lanes);
        const uint32_t address = d.per_lane_lds_addr[lane];
        if (detector->ldsBytesInRange(address, bytes, bytes) != bytes ||
            (access.lds_allocation &&
             access.lds_allocation->retained_bytes(address, bytes, bytes) != bytes)) {
          continue;
        }
        sourceLanes |= uint64_t{1} << lane;
        if (trace) {
          trace_ranges.append(address, address + bytes);
        }
        detector->validateRead(static_cast<int>(address), waveId, static_cast<int>(lane),
                               static_cast<int>(bytes), MemoryOrderClass::UNORDERED);
      }
      if (trace) {
        trace_ranges.finalize();
        writeLdsTrace(wf, waveId, inst, "read", trace_ranges);
      }
      if (detector->ldsFlush()) {
        std::vector<LdsByteRange> sources;
        for (uint64_t lanes = sourceLanes; lanes; lanes &= lanes - 1) {
          sources.push_back(
              {.address = d.per_lane_lds_addr[std::countr_zero(lanes)], .bytes = bytes});
        }
        check_lds_flush(wf, instruction, lds_range_bytes(*detector, sources));
      }
      if (!obligations.empty()) {
        rs->registerLdsEvent(instruction, MemoryEventType::LDS_TO_GLOBAL, d.exec_mask, wf.wf_size(),
                             std::span(d.per_lane_lds_addr).first(wf.wf_size()), bytes, obligations,
                             memoryOrder, sourceLanes, bytes);
      }
    } else {
      const EventId event =
          register_counter_slot(*rs, instruction, obligations, memoryOrder, d.is_load);
      if (auto *global = rs->global(); global && event.isValid() && access.request_lane_mask &&
                                       ordinary_global_access(inst.amdgpu_operation())) {
        const auto fields = vglobal_fields(instruction);
        if (!fields || fields->nv) {
          std::lock_guard lock(report_mutex_);
          const auto entry = dispatch_reports_.find(wf.dispatch_id());
          if (entry != dispatch_reports_.end() &&
              !std::exchange(entry->second.global_nv_skipped, true)) {
            sink().write(std::format("[rocjitsu] dispatch={} incomplete global coverage: "
                                     "NV or missing VGLOBAL encoding at {:#x}\n",
                                     wf.dispatch_id(), instruction.pc()));
          }
          return;
        }
        const GlobalSite site{
            instruction, wf.wg_id(), wf.cluster_base_wg_id(), detector->clusterIndex(waveId),
            waveId,      !d.is_load, fields->scope >= 1};
        global->stage(event, site, access.request_lane_mask, d.per_lane_addr,
                      d.num_elems * d.elem_size);
      }
    }
  }

  if (inst.data()->tag() == amdgpu::SCALAR_MEM) {
    const auto &d = *inst.data_as<amdgpu::ScalarMemState>();
    register_counter_slot(*rs, instruction, obligations, memoryOrder, d.is_load);
  }
}

void RaceDetectorPlugin::onAmdgpuLdsDirectRead(const amdgpu::Wavefront &wf, uint32_t address,
                                               uint32_t bytes, uint32_t lane) {
  auto *s = get_state(wf);
  assert(s && s->race_state);
  wf.request_plugin_after_execute();
  // A broadcast can materialize once per lane. Keep one observation per range
  // and retain distinct interpolation coefficients from the same instruction.
  if (std::ranges::none_of(s->lds_operand_reads, [&](const auto &read) {
        return read.address == address && read.bytes == bytes;
      })) {
    s->lds_operand_reads.push_back({address, bytes, lane});
    if (traces(wf, TraceLds)) {
      sink().write(std::format("{} event=lds access=read ranges=[{},{}) lane={}\n",
                               trace_instruction(wf, s->race_state->getWaveId().value, wf.pc),
                               address, uint64_t{address} + bytes, lane));
    }
  }
}

void RaceDetectorPlugin::onAmdgpuTensorDmaIssued(const amdgpu::TensorDmaIssueObservation &issue,
                                                 const amdgpu::Wavefront &wf) {
  auto *s = get_state(wf);
  assert(s && s->race_state);
  s->tensor_transfer = {};
  // The hook fires in the tensor instruction's own step, before the transfer's
  // global requests and LDS writes, as onAmdgpuRoutedMemoryIssue() does for
  // other memory instructions.
  const InstructionSnapshot *current = current_instruction(*s, wf);
  if (!current) {
    return;
  }
  const InstructionSnapshot &instruction = *current;
  auto *rs = s->race_state.get();
  auto *detector = rs->getDetector();
  const auto waveId = rs->getWaveId();
  // Tensor transfers from one wave complete on TENSORCNT in issue order (CDNA5
  // ISA 10.11.1), which partial waits rely on, so the event takes the TENSOR
  // class. The ISA does not specify the relative timing of their LDS reads and
  // writes, so as a conservative rule, check the transfer's LDS bytes as
  // unordered with every pending access, including the wave's own transfers in
  // the other direction: a load against a pending store's source, and a store
  // against a pending load's destination.
  constexpr MemoryOrderClass memoryOrder = MemoryOrderClass::TENSOR;
  constexpr MemoryOrderClass ldsAccessOrder = MemoryOrderClass::UNORDERED;
  // Tensor instructions carry no memory issue metadata, so their TENSORcnt
  // backpressure is applied here, once per tensor instruction, before the
  // transfer's LDS bytes are checked. That way the issue can complete the
  // oldest transfer first, as the stall at a full TENSORcnt does.
  if (rs->prepareForCounterIncrement(amdgpu::WaitCounterType::TENSORCNT).failed()) {
    report_plugin_failure(wf, "race detector counter capacity or increment is invalid");
    return;
  }
  // An observed range can end mid-element: an element that straddles the end
  // of the wave's LDS allocation transfers only its leading bytes. Validate the
  // ranges at byte granularity, as registerLdsRangeEvent registers them;
  // rounding them to whole elements would drop those bytes.
  constexpr int kByteGranularity = 1;

  // A transfer has no lanes; its violations report lane -1. The core takes
  // its own range type, independent of the observation protocol.
  const auto clipped_range =
      [&](const amdgpu::TensorDmaLdsRange &range) -> std::optional<Interval> {
    const uint64_t bytes = detector->ldsBytesInRange(range.address, range.bytes, kByteGranularity);
    const uint64_t end = range.address + bytes;
    if (bytes == 0 || end > std::numeric_limits<int>::max()) {
      return std::nullopt;
    }
    return Interval{static_cast<int>(range.address), static_cast<int>(end)};
  };
  IntervalSet intervals;
  for (const auto &range : issue.lds_ranges) {
    const auto clipped = clipped_range(range);
    if (!clipped) {
      continue;
    }
    const int bytes = clipped->end - clipped->start;
    if (issue.is_load) {
      detector->validateWriteAfterRead(clipped->start, waveId, -1, bytes, ldsAccessOrder);
    } else {
      detector->validateRead(clipped->start, waveId, -1, bytes, ldsAccessOrder);
    }
    intervals.append(clipped->start, clipped->end);
  }
  intervals.finalize();
  if (traces(wf, TraceLds)) {
    std::string lds_ranges;
    for (const auto &range : issue.lds_ranges) {
      const uint64_t bytes =
          detector->ldsBytesInRange(range.address, range.bytes, kByteGranularity);
      if (bytes != 0) {
        append_trace_range(lds_ranges, range.address, range.address + bytes);
      }
    }
    util::StringDiagnostic diagnostic;
    const auto disassembly =
        wf.disassemble_instruction(instruction.encoding(), instruction.pc(), diagnostic.emitter());
    sink().write(std::format("{} event=lds access={} ranges={} inst={}\n",
                             trace_instruction(wf, waveId.value, instruction.pc()),
                             issue.is_load ? "write" : "read",
                             lds_ranges.empty() ? "[]" : lds_ranges,
                             disassembly.succeeded() ? disassembly.value() : "<unavailable>"));
  }
  if (issue.is_load && lds_waw_) {
    // The first report for this instruction wins. Check WAW in issue order,
    // after every range has been checked for WAR.
    for (const auto &range : issue.lds_ranges) {
      if (const auto clipped = clipped_range(range)) {
        detector->validateWriteAfterWrite(clipped->start, waveId, -1, clipped->end - clipped->start,
                                          ldsAccessOrder);
      }
    }
  }

  // TENSORcnt counts each tensor instruction (CDNA5 ISA 10.11.1), so one that
  // moves no data, such as a gather with no valid indices or a store wholly
  // outside the tensor, still occupies a TENSORCNT slot, and its event is
  // registered even without LDS ranges. A NULL descriptor and a NOP tile (zero
  // tile_dim0) are registered the same way, matching the emulator's assumption
  // that they count on TENSORCNT; hardware behavior for them is not
  // established.
  const std::array obligations{
      amdgpu::MemoryCounterObligation{amdgpu::WaitCounterType::TENSORCNT, memoryOrder}};
  s->tensor_transfer = rs->registerEventWithIntervals(
      instruction, issue.is_load ? MemoryEventType::GLOBAL_TO_LDS : MemoryEventType::LDS_TO_GLOBAL,
      std::move(intervals), obligations, memoryOrder);
  if (detector->ldsFlush() && (!issue.is_load || lds_waw_) && s->tensor_transfer.isValid()) {
    check_lds_flush(wf, instruction, detector->events().ldsIntervals(s->tensor_transfer));
  }
}

void RaceDetectorPlugin::check_lds_flush(const amdgpu::Wavefront &wf,
                                         const InstructionSnapshot &instruction,
                                         const IntervalSet &bytes) {
  auto *s = get_state(wf);
  if (!s || !s->race_state) {
    return;
  }
  auto *rs = s->race_state.get();
  LdsFlushTracker *tracker = rs->getDetector()->ldsFlush();
  if (!tracker) {
    return;
  }
  const WaveId waveId = rs->getWaveId();
  const uint32_t dispatch_id = wf.dispatch_id();
  for (const LdsFlushTracker::Finding &finding : tracker->checkCopy(waveId, bytes)) {
    const uint64_t writer_pc = finding.writer.pc();
    std::string kernel_name;
    std::string kernel_symbol;
    uint64_t entry_pc = 0;
    {
      std::lock_guard<std::mutex> lock(report_mutex_);
      DispatchReports &reports = dispatch_reports_[dispatch_id];
      if (!reports.missing_flush_sites.emplace(instruction.pc(), writer_pc).second) {
        continue;
      }
      ++missing_flush_reports_;
      kernel_name = reports.kernel_name;
      kernel_symbol = reports.kernel_symbol;
      entry_pc = reports.entry_pc;
    }
    const MarkedInstruction writer{finding.writer, finding.writerWave.value, -1};
    util::StringDiagnostic diagnostic;
    const util::FailureOr<std::string> trace = formatTrace(
        s->trace,
        [&wf, &diagnostic](const InstructionSnapshot &traced) {
          return wf.disassemble_instruction(traced.encoding(), traced.pc(), diagnostic.emitter());
        },
        writer, MarkedInstruction{instruction, waveId.value, -1}, trace_context_);
    // Format an address as an offset from the kernel's entry, like the
    // <kernel+offset> labels in llvm-objdump's disassembly.
    const auto offset = [&](uint64_t pc) {
      return entry_pc != 0 && pc >= entry_pc ? std::format("{:#x}", pc - entry_pc)
                                             : std::string("unknown");
    };
    std::string text = std::format(
        "MISSING_FLUSH kernel={} symbol={} dispatch={} wg={} wave={} pc=0x{:x} offset={} "
        "writer_wave={} writer_pc=0x{:x} writer_offset={} bytes=[{},{})\n"
        "  This tensor or asynchronous copy accesses LDS bytes stored by an earlier write, and no "
        "LDS flush is ordered between the write and the copy.\n",
        kernel_name, kernel_symbol, dispatch_id, wf.wg_id(), waveId.value, instruction.pc(),
        offset(instruction.pc()), finding.writerWave.value, writer_pc, offset(writer_pc),
        finding.bytes.start, finding.bytes.end);
    text += trace.failed() ? "  (trace unavailable)\n" : trace.value();
    text += "END_MISSING_FLUSH\n";
    std::lock_guard<std::mutex> lock(report_mutex_);
    sink().write(text);
  }
}

void RaceDetectorPlugin::onAmdgpuLdsBarrierArrived(
    const amdgpu::LdsBarrierArrivalObservation &arrival, const amdgpu::Wavefront &wf) {
  using Source = amdgpu::LdsBarrierArrivalObservation::Source;
  auto *s = get_state(wf);
  assert(s && s->race_state);
  auto *rs = s->race_state.get();
  auto *detector = rs->getDetector();
  const auto waveId = rs->getWaveId();
  // The simulator reports a cell inside the wave's LDS allocation.
  assert(detector->validLdsRange(arrival.cell_address, kBarrierCellBytes));
  if (!detector->validLdsRange(arrival.cell_address, kBarrierCellBytes) ||
      arrival.cell_address >
          static_cast<uint32_t>(std::numeric_limits<int>::max()) - kBarrierCellBytes) {
    return;
  }
  // ds_atomic_barrier_arrive_rtn_b64 with an update of zero leaves the cell
  // unchanged: it reads the cell without arriving, so it releases nothing. No
  // phase waits for it, and it can execute after the phase it is reported in
  // completes. Its read of the cell acquired when the instruction issued.
  if (arrival.old_state == arrival.new_state) {
    return;
  }
  const auto [kind, source_name] = [&] {
    switch (arrival.source) {
    case Source::DsAtomic:
      return std::pair{BarrierCellArrival::Ds, "ds_atomic"};
    case Source::AsyncDsAtomic:
      return std::pair{BarrierCellArrival::Async, "async_ds_atomic"};
    case Source::TensorDma:
      break;
    }
    return std::pair{BarrierCellArrival::Tensor, "tensor_dma"};
  }();
  // The DS arrives were checked as LDS atomics when they issued. A tensor
  // transfer's arrival is checked here, against non-atomic writes of the cell:
  // the ISA does not order it with the wave's DS instructions (CDNA5 ISA
  // 10.11.1), so as a conservative rule that includes the wave's own pending
  // writes. A transfer has no lanes, so a violation reports lane -1.
  // The arrival's atomic update of the cell is then attached to the transfer's
  // event, so a later write of the cell that the transfer is not ordered before
  // races with it. The transfer holds the one TENSORcnt slot for both. A
  // transfer that touches no LDS bytes still has an event, so its arrival is
  // attached the same way.
  if (kind == BarrierCellArrival::Tensor) {
    detector->validateRead(static_cast<int>(arrival.cell_address), waveId, /*lane=*/-1,
                           kBarrierCellBytes, MemoryOrderClass::UNORDERED, kBarrierCellBytes);
    if (const EventId transfer = std::exchange(s->tensor_transfer, {}); transfer.isValid()) {
      detector->attachBarrierArrive(transfer, arrival.cell_address);
    }
  }
  detector->barrierCellArrived(waveId, arrival.cell_address, kind, arrival.phase_completed);
  if (traces(wf, TraceBarrier)) {
    sink().write(
        std::format("{} event=barrier_arrive source={} ranges=[{},{}) phase_completed={}\n",
                    trace_wave(wf, waveId.value), source_name, arrival.cell_address,
                    arrival.cell_address + kBarrierCellBytes, arrival.phase_completed));
  }
}

void RaceDetectorPlugin::onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &inst,
                                                          amdgpu::Wavefront &wf) {
  util::FailureOr<InstructionSnapshot> instruction = capture_instruction(pc, inst, wf);
  if (instruction.failed()) {
    return;
  }
  auto *s = get_state(wf);
  assert(s && s->race_state);
  // The scoreboard may already have checked operands of this instruction.
  for (auto *pending : {&s->register_reads, &s->register_writes}) {
    if (!pending->empty() && pending->front().consumer_pc != pc) [[unlikely]] {
      flushRegisterHazards(wf, *pending);
    }
  }
  commitGlobalIssue(wf, *s);
  s->race_state->finishRoutedIssue();
  s->trace.push(instruction.value());
  if (traces(wf)) {
    const char *event = nullptr;
    if ((trace_events_ & TraceWait) && (inst.is_waitcnt() || inst.has_embedded_memory_wait())) {
      event = "wait";
    } else if ((trace_events_ & TraceBarrier) && is_barrier_for_trace(inst)) {
      event = "barrier";
    } else if (trace_events_ & TraceInstruction) {
      event = "instruction";
    }
    if (event) {
      sink().write(std::format("{} event={} inst={}\n",
                               trace_instruction(wf, s->race_state->getWaveId().value, pc), event,
                               inst.disassemble()));
    }
  }
  if (inst.has_embedded_memory_wait() && !inst.is_waitcnt()) {
    const auto fields =
        waitcheck_detail::WaitcheckTarget::embedded_wait_fields(inst, wf.cu().arch());
    if (fields.succeeded() && fields.value()) {
      apply_wait_fields(*s->race_state, *fields.value(), wf.cu().arch());
    }
  }
  // Failed instructions skip the after-execute callback. A retried query
  // starts a fresh capture and can publish only its own result.
  s->lds_operand_reads.clear();
  s->image_query_counter.reset();
  const auto arch = wf.cu().arch();
  const auto operation = inst.amdgpu_operation();
  // Inline queries reserve their issue slot before accessing mip/coordinate
  // operands. Successful execution adds one counter position.
  const bool legacy_lod =
      operation == amdgpu::Operation::IMAGE_GET_LOD && amdgpu::has_ordered_vmem_reads(arch);
  if (inst.is_memory_wait_producer() && !inst.is_memory_op() &&
      (operation == amdgpu::Operation::IMAGE_GET_RESINFO || legacy_lod)) {
    const auto counter = arch == rocjitsu::IsaFamily::Rdna4 ? amdgpu::WaitCounterType::LOADCNT
                                                            : amdgpu::WaitCounterType::VMCNT;
    if (s->race_state->prepareForCounterIncrement(counter).failed()) {
      report_plugin_failure(wf, "race detector counter capacity or increment is invalid");
      return;
    }
    s->image_query_counter = counter;
    wf.request_plugin_after_execute();
  }
  // Fixed-domain FLAT reserves both slots before reading its address.
  // Other FLAT requests reserve their slots at routing.
  if (inst.is_memory_op() && (inst.amdgpu_memory_addressing() != amdgpu::MemoryAddressing::Flat ||
                              amdgpu::flat_issues_both_counter_domains(arch, wf.exec()))) {
    const auto *info = inst.amdgpu_memory_issue_info();
    assert(info && "memory instruction reached the race detector without issue metadata");
    util::Result admitted = util::Result::success();
    if (info && !omits_buffer_counter(inst, wf)) {
      if (!info->exec_masked || wf.exec() != 0 || arch_is_rdna(arch)) {
        admitted = s->race_state->prepareForMemoryIssue(*info);
      } else if (exec_zero_memory_issue_counts(arch)) {
        admitted = s->race_state->prepareForMemoryIssue(info->for_exec_zero(arch, inst.mnemonic()));
      }
    }
    if (admitted.failed()) {
      report_plugin_failure(wf, "race detector counter capacity or increment is invalid");
      return;
    }
  }

  // Wait-counter producers without memory issue metadata, such as GLOBAL_INV
  // and the LDS lane permutes, apply their gfx1250 backpressure here and then
  // hold their slot (see counter_only_slot()).
  if (wf.cu().arch() == rocjitsu::IsaFamily::Cdna5 && inst.is_memory_wait_producer() &&
      !inst.is_memory_op()) {
    if (const auto slot = counter_only_slot(inst.amdgpu_operation())) {
      const std::span<const amdgpu::MemoryCounterObligation> obligations{&slot->obligation, 1};
      if (s->race_state->prepareForCounterIncrement(slot->obligation.wait_counter_type())
              .failed()) {
        report_plugin_failure(wf, "race detector counter capacity or increment is invalid");
        return;
      }
      register_counter_slot(*s->race_state, instruction.value(), obligations,
                            memoryOrderForObligations(obligations), slot->is_load);
      if (auto *global = s->race_state->global();
          global && (operation == amdgpu::Operation::GLOBAL_INV ||
                     operation == amdgpu::Operation::GLOBAL_WBINV)) {
        if (const auto fields = vglobal_fields(instruction.value()); fields && fields->scope >= 1) {
          // CDNA5 orders invalidation with following loads at issue. Only
          // epochs already acquired by this wave gain visibility.
          global->invalidate(
              s->race_state->getDetector()->acquiredEpochs(s->race_state->getWaveId()));
        }
      }
    }
  }

  // Messages are not memory instructions, so they remain outside memory
  // issue metadata. They count on LGKMCNT before GFX12 and on KMcnt on
  // gfx1250 (CDNA5 ISA 5.7.1.5), where S_SENDMSG_RTN_B* adds two tokens, one
  // for the message and one for its returned data (CDNA5 ISA 5.4).
  if ((operation == amdgpu::Operation::S_SENDMSG || operation == amdgpu::Operation::S_SENDMSGHALT ||
       operation == amdgpu::Operation::S_SENDMSG_RTN_B32 ||
       operation == amdgpu::Operation::S_SENDMSG_RTN_B64) &&
      (arch == rocjitsu::IsaFamily::Cdna5 || counterCapacitiesForArch(arch).lgkmcnt != 0)) {
    const bool cdna5 = wf.cu().arch() == rocjitsu::IsaFamily::Cdna5;
    const auto counter = cdna5 ? amdgpu::WaitCounterType::KMCNT : amdgpu::WaitCounterType::LGKMCNT;
    const uint8_t increment = cdna5 && (operation == amdgpu::Operation::S_SENDMSG_RTN_B32 ||
                                        operation == amdgpu::Operation::S_SENDMSG_RTN_B64)
                                  ? 2
                                  : 1;
    if (s->race_state->prepareForCounterIncrement(counter, increment).failed()) {
      report_plugin_failure(wf, "race detector counter capacity or increment is invalid");
      return;
    }
  }
}

void RaceDetectorPlugin::onAmdgpuAfterExecuteInstruction(uint64_t /*pc*/, const Instruction &inst,
                                                         amdgpu::Wavefront &wf) {
  auto *s = get_state(wf);
  assert(s && s->race_state);
  const auto *memory = inst.data() && inst.data()->tag() == amdgpu::GLOBAL_MEM
                           ? inst.data_as<amdgpu::VectorMemState>()
                           : nullptr;
  // The CU checks image store data just before routing the store.
  if (!memory || !memory->image_store_component_mask) {
    flushRegisterHazards(wf, s->register_reads);
  }
  // Translation decides which lanes write image feedback, possibly after a
  // retry. onAmdgpuImageFeedbackQualified() follows those hazards.
  if (!memory || !memory->feedback_wait) {
    flushRegisterHazards(wf, s->register_writes);
  }
  // S_TRAP reaches after-execute only after the CU enters the configured handler.
  if (wf.in_trap_handler() && ((inst.flags() & SOFTWARE_TRAP) || inst.mnemonic() == "s_trap")) {
    drain_wave_counters(*s->race_state, wf.cu().arch());
    return;
  }
  if (!s->lds_operand_reads.empty()) {
    const auto *instruction = current_instruction(*s, wf);
    if (!instruction) {
      return;
    }
    for (const auto &read : s->lds_operand_reads) {
      s->race_state->recordLdsOperandRead(*instruction, read.address, read.bytes, read.lane);
    }
    s->lds_operand_reads.clear();
  }
  if (auto &counter = s->image_query_counter) {
    const auto *instruction = current_instruction(*s, wf);
    if (!instruction) {
      return;
    }
    const std::array obligations{amdgpu::MemoryCounterObligation{*counter, MemoryOrderClass::VMEM}};
    register_counter_slot(*s->race_state, *instruction, obligations, MemoryOrderClass::VMEM, true);
    counter.reset();
    return;
  }
  // Embedded waits (e.g. VINTERP wait_exp) must retire before operand access.
  if (!inst.is_waitcnt()) {
    return;
  }
  const auto arch = wf.cu().arch();
  const auto executed_limits = wf.wait_target().gfx10_wait_fields();
  const auto fields = amdgpu::WaitCounterPolicy::executed_wait_fields(inst, arch, executed_limits);
  if (fields.failed() || !fields.value()) {
    return;
  }

  onAmdgpuImplicitMemoryWait(wf, *fields.value());
}

void RaceDetectorPlugin::onAmdgpuImplicitMemoryWait(amdgpu::Wavefront &wf,
                                                    const amdgpu::WaitFields &fields) {
  auto *s = get_state(wf);
  assert(s && s->race_state);
  apply_wait_fields(*s->race_state, fields, wf.cu().arch());
}

void RaceDetectorPlugin::onAmdgpuTrapEntered(amdgpu::Wavefront &wf) {
  if (wf.cu().arch() != rocjitsu::IsaFamily::Cdna2) {
    return;
  }
  auto *s = get_state(wf);
  if (!s || !s->race_state) {
    return;
  }
  PendingWaitCount drain;
  for (const auto counter : {amdgpu::WaitCounterType::VMCNT, amdgpu::WaitCounterType::EXPCNT,
                             amdgpu::WaitCounterType::LGKMCNT}) {
    drain.add(counter, 0);
  }
  s->race_state->dispatch(drain);
}

namespace {

BarrierRoundId roundId(const BarrierRound &round) {
  return {
      .barrier = round.completion_bit, .namedId = round.named_id, .generation = round.generation};
}

} // namespace

void RaceDetectorPlugin::onAmdgpuNamedBarrierThreshold(const amdgpu::Wavefront &wf, uint32_t id,
                                                       NamedBarrierThresholdChange change) {
  if (auto *race = tracked_race_state(wf)) {
    auto *detector = race->getDetector();
    if (change == NamedBarrierThresholdChange::Replace) {
      detector->replaceNamedThreshold(id);
    } else {
      detector->namedBarrierLeft(race->getWaveId(), id,
                                 change == NamedBarrierThresholdChange::LeaveAtZero);
    }
  }
}

void RaceDetectorPlugin::onAmdgpuBarrierSignaled(const amdgpu::Wavefront &wf,
                                                 const BarrierRound &round) {
  // The barrier hooks are not filtered by wave subscription, so a wave this
  // plugin does not track can reach them.
  WaveRaceState *race = tracked_race_state(wf);
  if (!race) {
    return;
  }
  race->getDetector()->barrierSignaled(race->getWaveId(), roundId(round));
  if (traces(wf, TraceBarrier)) {
    sink().write(std::format("{} event=barrier_signal bit={} id={} generation={}\n",
                             trace_wave(wf, race->getWaveId().value), round.completion_bit,
                             round.named_id, round.generation));
  }
}

void RaceDetectorPlugin::onAmdgpuBarrierStateRead(const amdgpu::Wavefront &wf,
                                                  const BarrierRound &round) {
  WaveRaceState *race = tracked_race_state(wf);
  if (!race) {
    return;
  }
  race->getDetector()->barrierStateRead(race->getWaveId(), roundId(round));
}

void RaceDetectorPlugin::onAmdgpuBarrierRoundCompleted(std::span<amdgpu::Wavefront *> notified,
                                                       std::span<amdgpu::Wavefront *> armed,
                                                       const BarrierRound &round) {
  const bool wholeWorkgroup = round.kind == BarrierKind::Workgroup;
  // Each notified workgroup's detector hears of the completion, with its
  // armed waves, which it then awaits. A detector whose waves were all
  // notified with their bit already set has none to await and closes the
  // round.
  if (round.kind != BarrierKind::Cluster) {
    // Workgroup and named rounds notify the waves of one workgroup, and so of
    // one detector, which holds at most RaceDetector::kMaxWaves waves.
    RaceDetector *detector = nullptr;
    for (auto *wf : notified) {
      if (WaveRaceState *race = tracked_race_state(*wf)) {
        detector = race->getDetector();
        break;
      }
    }
    if (!detector) {
      return;
    }
    std::array<WaveId, RaceDetector::kMaxWaves> waves;
    size_t count = 0;
    for (auto *wf : armed) {
      WaveRaceState *race = tracked_race_state(*wf);
      if (!race) {
        continue;
      }
      assert(detector == race->getDetector());
      assert(count < waves.size());
      waves[count++] = race->getWaveId();
    }
    detector->barrierRoundCompleted(roundId(round), std::span(waves.data(), count), wholeWorkgroup);
    return;
  }
  // A cluster round's members span workgroups, and so detectors.
  std::vector<std::pair<RaceDetector *, std::vector<WaveId>>> members;
  const auto entry = [&](RaceDetector *detector) -> std::vector<WaveId> & {
    auto it = std::ranges::find(members, detector, &decltype(members)::value_type::first);
    if (it == members.end()) {
      it = members.insert(members.end(), {detector, {}});
    }
    return it->second;
  };
  for (auto *wf : notified) {
    if (WaveRaceState *race = tracked_race_state(*wf)) {
      entry(race->getDetector());
    }
  }
  for (auto *wf : armed) {
    if (WaveRaceState *race = tracked_race_state(*wf)) {
      entry(race->getDetector()).push_back(race->getWaveId());
    }
  }
  if (!members.empty() && notified.front()->cluster_size() > 1) {
    std::vector<RaceDetector *> contributors;
    contributors.reserve(notified.front()->cluster_size());
    for (const auto &member : members) {
      contributors.push_back(member.first);
    }
    // A whole workgroup can halt between a counted signal and the CP
    // resolving that round. Once the CP retires the workgroup it withdraws
    // its outstanding signals, and onAmdgpuWorkgroupCompleted drops it.
    for (const auto &[key, member] : draining_members_) {
      if (key.first == notified.front()->dispatch_id() &&
          member.cluster_base == notified.front()->cluster_base_wg_id()) {
        auto *detector = member.last_wave->getDetector();
        if (detector->findRound(roundId(round))) {
          contributors.push_back(detector);
        }
      }
    }
    RaceDetector::joinClusterReleases(roundId(round), contributors);
  }
  for (auto &[detector, waves] : members) {
    detector->barrierRoundCompleted(roundId(round), waves, wholeWorkgroup);
  }
}

void RaceDetectorPlugin::onAmdgpuBarrierWaitPassed(const amdgpu::Wavefront &wf,
                                                   const BarrierRound &round) {
  WaveRaceState *race = tracked_race_state(wf);
  if (!race) {
    return;
  }
  race->getDetector()->barrierWaitPassed(race->getWaveId(), roundId(round));
  if (traces(wf, TraceBarrier)) {
    sink().write(std::format("{} event=barrier_pass bit={} id={} generation={}\n",
                             trace_wave(wf, race->getWaveId().value), round.completion_bit,
                             round.named_id, round.generation));
  }
}

} // namespace rocjitsu::plugins::race_detector
