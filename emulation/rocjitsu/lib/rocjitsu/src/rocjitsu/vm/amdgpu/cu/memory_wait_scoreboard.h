// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/isa/arch/amdgpu/cdna3/sgpr_layout.h"
#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/register_set.h"
#include "rocjitsu/vm/amdgpu/cu/runtime_wait_target.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace rocjitsu {
class Instruction;
namespace amdgpu {
class Wavefront;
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
  };
  explicit MemoryWaitScoreboard(MemoryWaitShadow &shadow, const Wavefront *wave = nullptr)
      : pending_(shadow), wave_(wave) {
    last_order_.fill(kUnordered);
    last_capacity_eligible_.fill(false);
  }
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
    // An ordered incoming memory write competes only with lanes written by
    // this counter's pipeline.
    uint64_t writeback_lanes = ~uint64_t{0};
    std::optional<InstructionSnapshot> instruction = std::nullopt;
    bool holds_source() const { return protects_source(); }
    uint64_t capacity_order_sequence = 0;
    bool valu_source = false;
    // CDNA5 two-cycle TRANS operands stop needing a VA register wait after
    // one subsequently issued independent VALU or V_NOP. The output remains
    // pending for non-VALU consumers until an explicit VA wait.
    bool short_trans = false;
    bool trans_valu_ready = false;
    uint8_t wmma_wait_states = 0;
    uint8_t early_matrices = 0;
    // On RDNA3 a TRANS result needs VA_VDST zero for a nearby VALU read.
    uint8_t rdna3_trans_slots = 0;
    uint8_t partial_trans_slots = 0;
    bool can_inherit_window = false;
    waitcheck_detail::DenseWmmaOperands wmma_operands{};
    // A later full ordinary VALU write can replace the old TRANS output for
    // reads on the lanes it wrote. The old VA event remains for later writes.
    uint64_t trans_use_superseded_lanes = 0;
    // Canceling an ordered issue must undo the window update it supplied.
    uint64_t window_update_xdl = 0;
    uint64_t preceding_core_valu = 0;
    // GFX11 VALU must also wait when accessing lanes untouched by the load.
    bool gfx11_memory_result = false;
    // An async transfer's possible replay source uses its ASYNC completion
    // position. It contributes no proven credit to the ordered X queue.
    bool async_replay_source = false;
    bool atomic_replay_source = false;
    // A GFX10 scalar source may also retire when its primary counter drains.
    // Keep candidate requests separate until issue is confirmed.
    WaitCounterKind gfx10_source_primary = WaitCounterKind::VmVsrc;
    // Load, Store and Ds bits are set only after issue confirmation.
    uint8_t gfx10_pending_drains = 0;
    bool gfx10_flat_load = false; // This primary requires both VM and LGKM completion.
    bool protects_replay_source() const {
      return counter == WaitCounterKind::X || async_replay_source;
    }
    bool protects_source() const {
      return gds_source_lock || protects_replay_source() || export_source ||
             counter == WaitCounterKind::VmVsrc || valu_source;
    }
    uint8_t shadow_bits() const {
      return protects_source() ? MemoryWaitShadow::kSource : MemoryWaitShadow::kResult;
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
                         rocjitsu::IsaFamily arch, bool xcnt, bool vm_vsrc = false);
  struct IssueSnapshot {
    std::array<uint64_t, static_cast<size_t>(WaitCounterKind::Count)> issued;
    uint64_t ordered_xdl_issued;
  };
  /// Capture positions before tracking one instruction. No further instruction
  /// may issue before cancelling that instruction with this snapshot.
  IssueSnapshot issue_snapshot() const { return {issued_, ordered_xdl_issued_}; }
  bool cancel_last_issue(uint64_t pc, const IssueSnapshot &before);
  /// Whether an ordered class could force progress on admission.
  bool may_need_backpressure() const { return may_need_backpressure_; }
  /// Apply counter capacity for the given EXEC mask and any explicit instruction waits.
  void before(const Instruction &inst, rocjitsu::IsaFamily arch, uint64_t exec = ~uint64_t{0},
              Wavefront *wf = nullptr);
  /// Whether an instruction issued with EXEC zero can count toward this classified counter.
  static bool counts_with_zero_exec(const Instruction &inst, rocjitsu::IsaFamily arch,
                                    WaitCounterKind counter);
  bool issues_flat_counter(const Instruction &inst, Wavefront &wf, uint64_t requests,
                           uint64_t returned_without_request, WaitCounterKind counter) const;

  void track_gfx10_scalar_sources(const Instruction &inst, Wavefront &wf,
                                  const waitcheck_detail::ClassifiedEvent &source,
                                  WaitCounterKind vmem_primary);
  void confirm_gfx10_source_issue(uint64_t pc, WaitCounterKind primary);
  /// Return whether address preparation can change which lanes supply VDATA.
  static bool needs_prepared_payload_lanes(const Instruction &inst, rocjitsu::IsaFamily arch);
  void check_instruction(const Instruction &inst, Wavefront &wf);
  struct SourceRoute {
    WaitCounterKind counter = WaitCounterKind::Count;
    uint64_t sequence = 0;
    uint64_t lanes = 0;
    uint16_t order = kUnordered;
    uint64_t order_sequence = 0;
    uint64_t capacity_order_sequence = 0;
  };
  [[nodiscard]] SourceRoute source_route(WaitCounterKind counter, uint64_t sequence,
                                         uint64_t lanes) const;
  void track_expert_vm_sources(const Instruction &inst, Wavefront &wf,
                               const waitcheck_detail::ClassifiedEvent &event,
                               std::span<const SourceRoute> routes);
  void leave_expert_scheduling();
  void track_rdna3_trans(const Instruction &inst, Wavefront &wf);
  bool has_partial_trans() const { return !partial_trans_.empty(); }
  void track_partial_trans(const Instruction &inst, Wavefront &wf);
  void track_expert_valu(const Instruction &inst, Wavefront &wf,
                         waitcheck_detail::WaitEventKind kind, rj_code_target_id_t target);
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
    uint64_t private_oob_results;
  };
  static FlatLanes flat_lanes(const Instruction &inst, Wavefront &wf, uint64_t shared_base,
                              uint64_t shared_limit);
  /// X has one translation group at a time, independent of completion queues.
  void check_prefetch_xcnt() const;
  void check_atomic_xcnt() const;
  void xcnt_group(bool scalar);
  /// Map translation to this instruction's completion position, if it received one.
  uint64_t issue_xcnt(std::optional<WaitCounterKind> completion, bool scalar);
  /// A VMEM destination orders translation of older overlapping VMEM sources.
  void xcnt_ordered_write(RegisterRef reg, uint64_t lanes, uint8_t bytes);
  /// Query the implicit wait before checking independently completing FLAT lanes.
  std::optional<uint32_t> xcnt_ordered_threshold(RegisterRef reg, uint64_t lanes,
                                                 uint8_t bytes) const;
  /// Apply VMEM translation progress without draining asynchronous replay sources.
  void wait_ordered_xcnt(uint32_t threshold);
  /// Count every operation, including stores without a register destination.
  uint64_t issue(WaitCounterKind counter, bool unordered = false, uint32_t ordering_kind = 0,
                 uint32_t units = 1, bool capacity_eligible = true);
  uint64_t issue(const waitcheck_detail::ClassifiedEvent &event, rocjitsu::IsaFamily arch,
                 uint32_t units = 1, bool capacity_eligible = true);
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
  void wait(const WaitFields &fields, rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Invalid);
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
    context_ = context;
    reporter_ = reporter;
    if (observed || observing_) [[unlikely]] {
      bind_observation(observed);
    }
  }
  const std::vector<Event> &events() const { return events_; }

private:
  [[gnu::cold]] void bind_observation(const Instruction *observed);
  static constexpr size_t kCounters = static_cast<size_t>(WaitCounterKind::Count);
  bool cancel_issue_units(uint64_t pc, const std::array<uint32_t, kCounters> &units);
  static constexpr size_t kRegisters = MemoryWaitShadow::kRegisters;
  static size_t index(RegisterRef reg) { return MemoryWaitShadow::index(reg); }

  template <typename Visit>
  void visit_register_accesses(const Instruction &inst, Wavefront &wf, Visit &&visit,
                               bool check_result = true);
  [[gnu::cold]] RJ_NOINLINE void check_instruction_pending(const Instruction &inst, Wavefront &wf);
  void check_memory_result(const Instruction &inst, Wavefront &wf, uint64_t vector_lanes,
                           const RegisterModifiers &modifiers);
  void access_pending(RegisterRef reg, uint64_t lanes, uint8_t bytes, bool write,
                      WriteOrder ordered_write_order);
  void check_pending(RegisterRef reg, uint64_t lanes, uint8_t bytes, bool write,
                     WriteOrder ordered_write_order, const DeferredWrite *deferred,
                     uint8_t excluded_bytes = 0);
  void rebuild_mask();
  void clear_destination(const Event &event);
  void record_event(Event &event, bool ordered_native_result);
  void retire_completed();
  void supersede_flat_result(const Event &replacement);
  bool drain_async_replay();
  bool apply_wait(WaitCounterKind counter, uint32_t threshold);
  bool completed(WaitCounterKind counter, uint64_t sequence, uint16_t order,
                 uint64_t order_sequence, uint64_t capacity_order_sequence) const;
  void stamp_order(Event &event) const;
  uint32_t required_wait(const Event &event) const;

  // Bind and the common dependency checks touch these fields every instruction.
  std::vector<Event> events_;
  uint64_t pc_ = 0;
  void *context_ = nullptr;
  Reporter reporter_ = nullptr;
  bool observing_ = false;
  bool pending_scalar_ = false;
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
    uint64_t capacity_issued = 0;
    uint64_t capacity_retired = 0;
    // A VA_VDST position counting this pipe and later ordered XDLs.
    // Keep the native counts separate for the WMMA-to-core overlap proof.
    uint64_t retired_with_xdl = 0;
    // Completed positions in this projection plus the native core FIFO.
    uint64_t retired_with_core = 0;
  };
  // Keep a separate completion order for each pipeline on a shared counter.
  const Order *expert_core_valu_order() const;
  uint64_t order_position(const Order &order) const;
  uint64_t ordered_xdl_issued_ = 0;
  std::optional<uint8_t> core_scalar_result_;
  uint64_t core_scalar_position_ = 0;
  uint64_t core_scalar_sequence_ = 0;
  std::vector<Order> orders_;
  std::array<uint16_t, kCounters> last_order_{};
  std::array<bool, kCounters> last_capacity_eligible_{};
  bool xcnt_scalar_ = false;
  uint64_t async_replay_drained_ = 0;
  struct Translation {
    uint64_t sequence;
    uint64_t completion_sequence;
    WaitCounterKind completion;
    uint16_t order;
    uint64_t order_sequence;
    uint64_t capacity_order_sequence;
  };
  std::vector<Translation> translations_;
  // Reuse classification storage for consecutive pending-result and counter-capacity checks.
  std::vector<waitcheck_detail::ClassifiedEvent> classification_scratch_;
  std::map<uint64_t, std::array<SourceRoute, 2>> expert_source_completions_;
  // CDNA5 partial writes have their own issue window, independent of the
  // expert VA queue and its co-execution and completion rules.
  std::vector<Event> partial_trans_;
  bool checking_valu_ = false;
  bool checking_trans_ = false;

  // Once two events share a shadow slot, retirement must restore overlapping
  // entries until the wave has no pending events. Lane/byte disjointness does
  // not make their shared register byte independently clearable.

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
