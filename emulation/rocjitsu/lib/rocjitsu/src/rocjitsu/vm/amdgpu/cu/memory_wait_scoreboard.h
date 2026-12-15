// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/code/analysis/waitcheck/target.h"
#include "rocjitsu/isa/arch/amdgpu/cdna3/sgpr_layout.h"
#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu {
class Instruction;
class Operand;
namespace amdgpu {
class Wavefront;
class ComputeUnitCore;
enum class WaitCounterType : uint8_t;
struct RegisterModifiers;

/// A per-wave register filter owned exclusively by the instruction issuer.
/// Instruction-boundary validation completes before async work is published;
/// helper threads and plugin observers never access this filter.
class MemoryWaitShadow {
public:
  // Reserve scalar encoding slots separately from allocatable SGPRs. ACC
  // registers are not destinations of the modeled memory producers.
  static constexpr size_t kSgprEncodingSlots = 128;
  static constexpr size_t kTtmpBase = REGISTER_SET_MAX_VGPRS + kSgprEncodingSlots;
  static constexpr size_t kSpecialBase = kTtmpBase + REGISTER_SET_MAX_TTMPS;
  static constexpr size_t kScalarShadowSlots = 256;
  static constexpr size_t kRegisters = REGISTER_SET_MAX_VGPRS + kScalarShadowSlots;
  /// Map the named gfx942 special registers into the SGPR dependence space.
  void set_sgpr_alias_end(uint16_t end) { sgpr_alias_end_ = end; }
  RegisterRef canonical(RegisterRef reg) const {
    if (sgpr_alias_end_) {
      if (reg.cls == RegClass::VCC) {
        return {RegClass::SGPR, static_cast<uint16_t>(cdna3::vcc_base(sgpr_alias_end_) + reg.index),
                reg.width};
      }
      if (reg.cls == RegClass::FLAT_SCRATCH) {
        return {RegClass::SGPR,
                static_cast<uint16_t>(cdna3::flat_scratch_base(sgpr_alias_end_) + reg.index),
                reg.width};
      }
    }
    return reg;
  }
  static size_t index(RegisterRef reg) {
    if (reg.cls == RegClass::VGPR && reg.index < REGISTER_SET_MAX_VGPRS) {
      return reg.index;
    }
    if (reg.cls == RegClass::SGPR && reg.index < kSgprEncodingSlots) {
      return REGISTER_SET_MAX_VGPRS + reg.index;
    }
    if (reg.cls == RegClass::TTMP && reg.index < REGISTER_SET_MAX_TTMPS) {
      return kTtmpBase + reg.index;
    }
    if (is_special_reg_class(reg.cls)) {
      return kSpecialBase + static_cast<size_t>(reg.cls);
    }
    return kRegisters;
  }
  static constexpr uint8_t kResult = 1;
  static constexpr uint8_t kSource = 2;
  bool test(size_t i, bool write = false) const {
    return i < kRegisters && (bytes_[i] & (write ? kResult | kSource : kResult));
  }
  bool pending_vgpr(uint16_t index, uint8_t width) const {
    assert(index + width <= REGISTER_SET_MAX_VGPRS);
    if (width == 1) {
      return bytes_[index] != 0;
    }
    for (unsigned i = 0; i < width; ++i) {
      if (bytes_[index + i]) {
        return true;
      }
    }
    return false;
  }

  bool pending(RegisterRef reg, bool write = false) const {
    reg = canonical(reg);
    for (unsigned r = 0; r < reg.width; ++r) {
      auto element = reg;
      element.index += r;
      if (test(index(element), write)) {
        return true;
      }
    }
    return false;
  }
  void set(size_t i, uint8_t bits = kResult) { bytes_[i] |= bits; }
  void clear(size_t i) { bytes_[i] = 0; }

  // Result ranges are normally contiguous physical VGPRs. Resolve their file
  // once and combine the overlap probe with marking the same shadow bytes.
  bool mark(RegisterRef reg, uint8_t bits) {
    reg = canonical(reg);
    bool overlap = false;
    if (reg.cls == RegClass::VGPR && reg.index + reg.width <= REGISTER_SET_MAX_VGPRS) {
      for (unsigned r = 0; r < reg.width; ++r) {
        auto &byte = bytes_[reg.index + r];
        overlap |= byte != 0;
        byte |= bits;
      }
    } else {
      for (unsigned r = 0; r < reg.width; ++r) {
        auto element = reg;
        element.index += r;
        if (const auto i = index(element); i < kRegisters) {
          overlap |= bytes_[i] != 0;
          bytes_[i] |= bits;
        }
      }
    }
    return overlap;
  }
  void clear(RegisterRef reg) {
    reg = canonical(reg);
    if (reg.cls == RegClass::VGPR && reg.index + reg.width <= REGISTER_SET_MAX_VGPRS) {
      for (unsigned r = 0; r < reg.width; ++r) {
        bytes_[reg.index + r] = 0;
      }
    } else {
      for (unsigned r = 0; r < reg.width; ++r) {
        auto element = reg;
        element.index += r;
        if (const auto i = index(element); i < kRegisters) {
          bytes_[i] = 0;
        }
      }
    }
  }
  void reset() { bytes_.fill(0); }

private:
  uint16_t sgpr_alias_end_ = 0;
  std::array<uint8_t, kRegisters> bytes_{};
};

/// Tracks software-visible memory dependencies independently of eager writeback.
/// No memory payloads, decoder objects, or helper threads are retained here.
class MemoryWaitScoreboard {
public:
  static constexpr uint8_t kFullDwordByteMask = 0xf;
  static constexpr uint16_t kUnordered = UINT16_MAX;
  class WriteOrder {
  public:
    constexpr WriteOrder(uint16_t fifo, VmemWriteback writeback = VmemWriteback::Ordinary)
        : fifo(fifo), writeback(writeback) {}
    uint16_t fifo;
    VmemWriteback writeback;
    bool native_vmem = false;
  };
  explicit MemoryWaitScoreboard(MemoryWaitShadow &shadow, const Wavefront *wave = nullptr);
  ~MemoryWaitScoreboard();
  /// Check an issued instruction before its architectural register effects.
  void check_issue(const Instruction &inst, Wavefront &wf, ComputeUnitCore &cu);
  /// Check MODE before skipping vector issue, without advancing any dependency.
  void check_skipped_issue(const Instruction &inst, Wavefront &wf, ComputeUnitCore &cu) const;
  /// Tie a GFX10.1 EXEC source to the native memory position just issued.
  void capture_exec_source(WaitCounterKind counter, uint64_t pc);
  class Event {
  public:
    uint64_t sequence;
    uint64_t pc;
    uint64_t lanes;
    RegisterRef reg;
    WaitCounterKind counter;
    uint8_t bytes;
    bool reported = false;
    uint16_t order = kUnordered;
    // Whether this pending result can be overwritten without a wait by a later
    // load in the same order class. That also requires the incoming load to
    // qualify for ordered writeback (see access_pending). Results whose counter
    // decrements in order are not necessarily written to registers in order.
    bool ordered_overwrite = true;
    VmemWriteback writeback = VmemWriteback::Ordinary;
    bool gds_source_lock = false;
    bool export_source = false; // EXP reads its original VGPR and EXEC values at completion.
    uint64_t order_sequence = 0;
    // GFX11 FLAT reads need both counters, while an ordered incoming memory
    // write competes only with lanes written by this counter's pipeline.
    uint64_t writeback_lanes = ~uint64_t{0};
    std::optional<InstructionSnapshot> instruction = std::nullopt;
    // CDNA3 immediate scalar loads in a proven HSA argument segment.
    uint32_t kernarg_offset = UINT32_MAX;
    bool holds_source() const {
      return gds_source_lock || export_source || counter == WaitCounterKind::X;
    }
    uint8_t shadow_kind() const {
      return holds_source() ? MemoryWaitShadow::kSource : MemoryWaitShadow::kResult;
    }
  };
  struct DeferredWrite {
    Event result{};
    bool ordered_native_result = false;
    struct ProducerThreshold {
      WaitCounterKind counter;
      uint64_t sequence;
      uint32_t required;
    };
    std::vector<ProducerThreshold> producers;
  };
  struct Hazard {
    Event producer;
    uint64_t consumer_pc;
    RegisterRef reg;
    bool write;
    uint32_t required_wait;
    uint64_t lanes;
    uint8_t bytes;
    std::optional<InstructionSnapshot> consumer_instruction;
  };
  using Reporter = void (*)(void *, const Hazard &);

  bool empty() const { return events_.empty(); }
  void clear();
  /// Cancel the latest instruction's dependency and counter positions before
  /// debugger replay, preserving older producers and coalesced source records.
  bool cancel_last_issue(uint64_t pc, std::span<const WaitCounterType> counters,
                         rocjitsu::IsaFamily arch, bool xcnt);
  using IssueSnapshot = std::array<uint64_t, static_cast<size_t>(WaitCounterKind::Count)>;
  /// Capture positions before tracking one instruction. No further instruction
  /// may issue before cancelling that instruction with this snapshot.
  IssueSnapshot issue_snapshot() const { return issued_; }
  bool cancel_last_issue(uint64_t pc, const IssueSnapshot &before);
  /// Whether an ordered class could force progress on admission.
  bool may_need_backpressure() const { return may_need_backpressure_; }
  /// Apply counter capacity for the given EXEC mask and any explicit instruction waits.
  void before(const Instruction &inst, rocjitsu::IsaFamily arch, uint64_t exec = ~uint64_t{0});
  /// Whether an instruction issued with EXEC zero can count toward this classified counter.
  bool counts_with_zero_exec(const Instruction &inst, rocjitsu::IsaFamily arch,
                             WaitCounterKind counter) const;
  /// Return whether address preparation can change which lanes supply VDATA.
  static bool needs_prepared_payload_lanes(const Instruction &inst, rocjitsu::IsaFamily arch);
  void check_instruction(const Instruction &inst, Wavefront &wf);
  /// Check the GFX11/12 image store's payload after addressing has selected the requested lanes.
  void check_image_store_payload(const Instruction &inst, const Wavefront &wf);
  struct MemoryLanes {
    uint64_t issue;
    uint64_t result;
  };
  static MemoryLanes memory_lanes(const Instruction &inst, Wavefront &wf);
  static uint64_t result_lanes(const Instruction &inst, Wavefront &wf);
  static bool result_is_written(const Instruction &inst, Wavefront &wf);
  struct FlatLanes {
    uint64_t requests;
    uint64_t shared;
  };
  static FlatLanes flat_lanes(const Instruction &inst, Wavefront &wf, uint64_t shared_base,
                              uint64_t shared_limit);
  /// X has one translation group at a time, independent of completion queues.
  void xcnt_group(bool scalar);
  /// Map translation to this instruction's completion position, if it received one.
  uint64_t issue_xcnt(std::optional<WaitCounterKind> completion, bool scalar);
  /// A VMEM destination orders translation of older overlapping VMEM sources.
  void xcnt_ordered_write(RegisterRef reg, uint64_t lanes, uint8_t bytes);
  /// Count every operation, including stores without a register destination.
  uint64_t issue(WaitCounterKind counter, bool unordered = false, uint32_t ordering_kind = 0,
                 uint32_t units = 1, bool backpressure_ordered = true);
  uint64_t issue(const waitcheck_detail::ClassifiedEvent &event, rocjitsu::IsaFamily arch,
                 uint32_t units = 1);
  /// Use the same decoded counter units for admission and issue accounting.
  static uint32_t issue_units(const Instruction &inst,
                              const waitcheck_detail::ClassifiedEvent &event,
                              rocjitsu::IsaFamily arch);
  /// Find the incoming producer's writeback order without issuing its completion.
  WriteOrder ordered_write_order(const waitcheck_detail::ClassifiedEvent &event,
                                 rocjitsu::IsaFamily arch) const;
  /// Admission can force completion before the incoming instruction reads its operands.
  void backpressure(WaitCounterKind counter, uint32_t capacity, uint32_t incoming_units = 1);
  void add(Event event, bool ordered_native_result = false);
  /// Capture older overwrite thresholds before the conditional result occupies a counter position.
  std::unique_ptr<DeferredWrite> defer_write(RegisterRef reg) const;
  void complete_deferred_write(DeferredWrite &write, uint64_t lanes, const Wavefront &wave);
  void wait(WaitCounterKind counter, uint32_t threshold);
  void wait(const WaitFields &fields);
  uint64_t outstanding(WaitCounterKind counter) const {
    const auto i = static_cast<size_t>(counter);
    return issued_[i] - retired_[i];
  }
  [[gnu::always_inline]] void access(RegisterRef reg, uint64_t lanes, uint8_t bytes, bool write,
                                     WriteOrder ordered_write_order = kUnordered) {
    if (!lanes || !bytes) {
      return;
    }
    if (!pending_.pending(reg, write)) {
      return;
    }
    access_pending(pending_.canonical(reg), lanes, bytes, write, ordered_write_order);
  }

  const std::optional<InstructionSnapshot> &bound_instruction() const { return instruction_; }

  /// With an observer, retain ordinary dependencies until the modeled wait or completion.
  void bind(uint64_t pc, void *context, Reporter reporter, const Instruction *observed = nullptr) {
    pc_ = pc;
    kernarg_offset_ = UINT32_MAX;
    context_ = context;
    reporter_ = reporter;
    if (observed || observing_) [[unlikely]] {
      bind_observation(observed);
    }
  }
  void set_kernarg(uint16_t pair, uint64_t address, uint32_t size, uint64_t entry) {
    kernarg_ = {pair, size, address, entry};
  }
  void bind_kernarg_read(const Instruction &inst, const Wavefront &wf);
  const std::vector<Event> &events() const { return events_; }

private:
  [[gnu::cold]] void bind_observation(const Instruction *observed);
  static constexpr size_t kCounters = static_cast<size_t>(WaitCounterKind::Count);
  bool cancel_issue_units(uint64_t pc, const std::array<uint32_t, kCounters> &units);
  static constexpr size_t kRegisters = MemoryWaitShadow::kRegisters;
  static size_t index(RegisterRef reg) { return MemoryWaitShadow::index(reg); }

  struct InstructionState;
  std::unique_ptr<InstructionState> instruction_state_;
  template <typename Visitor>
  void visit_registers(const Instruction &inst, Wavefront &wf, bool all, Visitor &&access);
  [[gnu::cold]] RJ_NOINLINE void check_instruction_pending(const Instruction &inst, Wavefront &wf);
  void check_memory_result(const Instruction &inst, Wavefront &wf, uint64_t vector_lanes,
                           const RegisterModifiers &modifiers);
  void access_pending(RegisterRef reg, uint64_t lanes, uint8_t bytes, bool write,
                      WriteOrder ordered_write_order);
  void check_pending(RegisterRef reg, uint64_t lanes, uint8_t bytes, bool write,
                     WriteOrder ordered_write_order, const DeferredWrite *deferred);
  void rebuild_mask();
  void clear_destination(const Event &event);
  void record_event(Event &event, bool ordered_native_result);
  void check_image_atomic_payload(const Instruction &inst, const Operand &payload,
                                  const Wavefront &wf, uint64_t lanes);
  void retire_completed();
  void supersede_flat_result(const Event &replacement);
  bool apply_wait(WaitCounterKind counter, uint32_t threshold);
  bool completed(WaitCounterKind counter, uint64_t sequence, uint16_t order,
                 uint64_t order_sequence) const;
  void stamp_order(Event &event) const;
  uint32_t required_wait(const Event &event) const;

  // Bind and the common dependency checks touch these fields every instruction.
  std::vector<Event> events_;
  uint64_t pc_ = 0;
  void *context_ = nullptr;
  Reporter reporter_ = nullptr;
  bool observing_ = false;
  bool pending_scalar_ = false;
  uint32_t kernarg_offset_ = UINT32_MAX;
  struct {
    uint16_t pair;
    uint32_t size;
    uint64_t address;
    uint64_t entry;
    RegisterRef destination{};
  } kernarg_{};
  // Once any FIFO nears capacity, keep using the exact admission scan until clear().
  bool may_need_backpressure_ = false;
  // Once two events share a shadow slot, retirement must restore overlapping
  // entries until the wave has no pending events. Lane/byte disjointness does
  // not make their shared register byte independently clearable.
  bool may_overlap_ = false;
  MemoryWaitShadow &pending_;
  const Wavefront *wave_;
  std::array<uint64_t, kCounters> issued_{};
  std::array<uint64_t, kCounters> retired_{};
  std::array<bool, kCounters> unordered_{};
  std::array<uint32_t, kCounters> ordering_kinds_{};
  struct Order {
    WaitCounterKind counter;
    VmemWriteback last_writeback;
    uint32_t kind;
    uint64_t issued = 0;
    uint64_t retired = 0;
  };
  // Counter membership is not completion order. Only operations in the same
  // ordered class can prove that an old result must have completed.
  std::vector<Order> orders_;
  std::array<uint16_t, kCounters> last_order_{};
  bool xcnt_scalar_ = false;
  struct Completion {
    uint64_t sequence;
    WaitCounterKind counter;
    uint16_t order;
    uint64_t order_sequence;
  };
  Completion last_issue(WaitCounterKind counter) const;
  bool completed(const Completion &position) const {
    return completed(position.counter, position.sequence, position.order, position.order_sequence);
  }
  struct Translation {
    uint64_t sequence;
    Completion primary;
  };
  std::vector<Translation> translations_;
  // Reuse classification storage for consecutive pending-result and counter-capacity checks.
  std::vector<waitcheck_detail::ClassifiedEvent> classification_scratch_;
  struct SupersededEvent {
    Event event;
    WaitCounterKind replacement_counter;
    uint64_t replacement_sequence;
    uint64_t replacement_pc;
  };
  // Keep predecessors of only the newest coalescing issue in each counter,
  // without adding history work to the usual non-overlapping issue path.
  std::vector<SupersededEvent> superseded_;
  std::optional<InstructionSnapshot> instruction_;
};

} // namespace amdgpu
} // namespace rocjitsu
