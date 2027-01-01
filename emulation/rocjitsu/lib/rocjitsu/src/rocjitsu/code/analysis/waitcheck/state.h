// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// \file
/// Abstract state and transfer operations for forward waitcheck dataflow.
///
/// A PendingState combines possible pending events/hazards (may facts) with
/// guaranteed counter progress and operation coverage (must facts).
/// States are ordered by loss of information: a less precise state may contain
/// more hazards, smaller lower bounds on progress, and fewer coverage facts.
/// For a CFG block B, the intended dataflow equations are
///   IN[B] = join(OUT[P] for each reachable predecessor P),
///   OUT[B] = transfer_B(IN[B]),
/// with an explicit initial state at the entry. The driver owns instruction
/// issue/aging, block traversal and fixed-point iteration; this file supplies
/// joins and wait transfers independently of traversal and diagnostic emission.
///
/// merge_predecessors distinguishes unvisited outputs (bottom, tracked by
/// output_initialized) from an initialized state with no pending events. The
/// latter is a real path and must participate in intersections of must facts.
/// merge_into joins initialized states as follows:
/// - Pending event identities and possible hazards are unioned. Events are
///   sorted by static identity for stable equality, not by hardware issue order.
/// - min_younger is a lower bound on younger requests on that event's counter.
///   Matching events join by minimum age; absence on a path imposes no bound.
///   Per-kind ages similarly summarize the newest possibly pending request;
///   they include counter-only requests and are not additional event counts.
/// - Event presence on every incoming path is a must fact: matching events
///   intersect it, and an absent event clears it. Implied cross-counter waits
///   use this coverage when proving completion of another facet of an operation.
/// - Conflicting mode values become unknown; possible scalar-memory presence
///   and uncertain ordering are ORed. Delayed clears survive only if guaranteed
///   on both paths, with the later of their earliest guaranteed clear times.
///
/// Wait transfers refine these facts using guaranteed completion: they remove
/// possibly pending events once the wait proves retirement. A register remains
/// unavailable while any conflicting physical access is still pending.
/// For a completion FIFO, threshold n proves retirement at min_younger >= n;
/// zero proves completion of the whole counter. Unordered events have no younger
/// FIFO credits. Admission and waits use those lower bounds even across mixed
/// queues and CFG joins. See PendingState and PendingEvent for the
/// representation.

#include "rocjitsu/code/analysis/waitcheck/byte_interval.h"
#include "rocjitsu/code/analysis/waitcheck/target.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/vgpr_msb.h"
#include "rocjitsu/isa/isa_family.h"
#include "util/intrusive_shared_ptr.h"

#include <array>
#include <bitset>
#include <compare>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu::waitcheck_detail {

/// Lower bounds on the age of the newest possibly pending request of each kind.
/// kNoPendingEventAge denotes absence. These summaries include counter-only
/// requests and may overlap materialized PendingEvents; they are not token counts.
/// Byte storage keeps the dense per-counter summaries compact. Ages stay below
/// the reserved absence value and may exceed a dependency wait's encodable range
/// when another counter can apply a wider implied wait.
struct PendingEventAges {
  std::array<uint8_t, kWaitEventKindCount> values = [] {
    std::array<uint8_t, kWaitEventKindCount> result;
    result.fill(kNoPendingEventAge);
    return result;
  }();

  bool operator==(const PendingEventAges &) const = default;
};

inline constexpr uint8_t kVgprLow16Mask = 0x1;
inline constexpr uint8_t kVgprHigh16Mask = 0x2;
inline constexpr uint8_t kVgprFull32Mask = kVgprLow16Mask | kVgprHigh16Mask;

/// One physical register access, with a mask selecting its low/high 16-bit halves.
/// Full-lane accesses use kVgprFull32Mask; partial accesses select the relevant half.
struct PartialRegisterAccess {
  RegisterRef reg;
  uint8_t mask = kVgprFull32Mask;
};

// Pending states are private to one analysis thread. Copies share immutable
// payloads and diagnostics own any text returned to the caller.
template <typename T>
using EventStorage = util::IntrusiveSharedPtr<util::RefCountedNonAtomic<const T>>;

/// All operand details are fixed at issue and participate in event identity.
struct EventOperands {
  RegisterSet regs;
  // An allocation alias or block mask may capture only some of regs.
  // Zero means all are eligible to witness implicit VMEM ordering.
  uint32_t guaranteed_replay_sources = 0;
  // An unallocated VMEM destination can suppress the entire address request.
  bool may_skip_replay_sources = false;
  // RegisterSet treats wave masks as singletons. Keep physical dwords
  // for VCC operands and for asynchronous writes to EXEC.
  uint8_t vcc_halves = 0;
  uint8_t exec_halves = 0;
  // LLVM tracks the low/high 16-bit physical subregisters used by D16 memory
  // operations independently. Keep the exceptional partial destination
  // sparse: almost every event still covers whole 32-bit register lanes.
  std::optional<RegisterRef> partial_reg;
  uint8_t partial_reg_mask = kVgprFull32Mask;
  std::optional<RegisterRef> special_reg;
  std::optional<int64_t> barrier_id;

  bool operator==(const EventOperands &) const = default;
};

/// Retain one set of operand details across all copies of an event and
/// reserve no storage when all fields have their default values.
class EventRegisters {
public:
  EventRegisters() = default;
  explicit EventRegisters(const EventOperands &operands) {
    if (operands != empty_) {
      operands_ = EventStorage<EventOperands>::make(operands);
    }
  }

  [[nodiscard]] const EventOperands &operands() const {
    return operands_ ? operands_->value : empty_;
  }
  [[nodiscard]] const RegisterSet &get() const { return operands().regs; }
  [[nodiscard]] bool none() const { return get().none(); }
  [[nodiscard]] bool contains(RegisterRef reg) const { return get().contains(reg); }
  [[nodiscard]] bool may_overlap(const RegisterSet &regs) const {
    if (!operands_) {
      return false;
    }
    // Mask operands can overlap through implicit VCC or EXEC accesses. All
    // other conflicts require a shared register before any subregister checks.
    const auto &pending = operands_->value;
    return pending.vcc_halves || pending.exec_halves || pending.regs.intersects(regs);
  }

  void expand(RegisterRef reg) {
    auto extended = operands();
    extended.regs.expand(reg);
    *this = EventRegisters(extended);
  }

  bool operator==(const EventRegisters &other) const {
    return operands_ == other.operands_ || operands() == other.operands();
  }

private:
  inline static const EventOperands empty_{};
  EventStorage<EventOperands> operands_;
};

/// CFG instructions outlive all analysis states derived from them. Defer
/// formatting these witnesses until needed. Streams decode into temporary
/// instructions, so retain their text across state copies instead.
class ProducerText {
public:
  using Formatter = std::string (*)(const Instruction &);

  ProducerText() = default;
  ProducerText(const Instruction &inst, Formatter format)
      : source_(EventStorage<Source>::make(&inst, format, std::nullopt)) {}
  ProducerText(std::string text)
      : source_(EventStorage<Source>::make(nullptr, nullptr, std::move(text))) {}
  ProducerText(const char *text) : ProducerText(std::string(text)) {}

  [[nodiscard]] const std::string &str() const {
    if (!source_) {
      static const std::string empty;
      return empty;
    }
    const auto &source = source_->value;
    if (!source.text) {
      // Scheduling checks on different paths can consult the same witness.
      source.text = source.format(*source.inst);
    }
    return *source.text;
  }

  std::strong_ordering operator<=>(const ProducerText &other) const {
    if (source_ == other.source_ || (source_ && other.source_ && source_->value.inst &&
                                     source_->value.inst == other.source_->value.inst &&
                                     source_->value.format == other.source_->value.format)) {
      return std::strong_ordering::equal;
    }
    return str() <=> other.str();
  }
  bool operator==(const ProducerText &other) const { return (*this <=> other) == 0; }

private:
  struct Source {
    const Instruction *inst;
    Formatter format;
    mutable std::optional<std::string> text;
  };
  EventStorage<Source> source_;
};

/// A possibly outstanding operation on one wait counter, identified by its static
/// instruction location, event kind, register payload and hazard-check flags.
/// One instruction can have multiple counter facets. regs describes the affected
/// physical registers. Age and path coverage are dataflow facts, excluded from
/// static identity. PendingState stores events sorted by that identity, with at
/// most one event for each identity per counter.
template <typename Registers, typename Section, typename Text> struct BasicPendingEvent {
  Registers regs;
  [[nodiscard]] const EventOperands &operands() const { return regs.operands(); }
  // A newly issued event is pending on every path reaching that instruction.
  // Joins clear this must fact when any incoming path lacks the event. It is
  // state information, not part of the static event identity.
  bool present_on_all_paths = true;
  // If this GFX11 LDS result or expert memory-source read is pending,
  // its issuing EXEC was nonempty until the mask is overwritten.
  bool implies_active_exec = false;
  // For an XCNT or dedicated VM_VSRC store source, guaranteed younger primary FIFO credits.
  // A CDNA5 FLAT translation has two possible completion FIFOs. Track
  // their ages independently, with kNoPendingEventAge for a completed route.
  uint8_t min_younger_primary = 0;
  uint8_t min_younger_ds = 0;
  // GFX10 scalar sources can retire when the same primary operation completes.
  // A generic FLAT load also requires its matching LGKM position.
  WaitEventKind gfx10_vmem_primary = WaitEventKind::Unknown;
  // Proven VM/LGKM zero drains for this FLAT scalar source. Intersect on
  // joins and start with neither domain proven when the load reissues.
  uint8_t gfx10_flat_drained = 0;
  bool crossed_exec_expansion = false;
  // Every outstanding tensor store represented here disabled the LDS atomic arrival.
  bool tensor_store_reads_lds_only = false;
  // Bounds the LDS bytes of every outstanding tensor transfer represented here.
  std::optional<ByteInterval> tensor_lds_bytes;
  // Every async transfer represented here issued without an active lane.
  bool async_exec_empty = false;
  // While this source is still live, a younger active same-FIFO source
  // cannot have completed its primary operation before reading its operands.
  uint8_t younger_source_primaries = 0;
  bool check_uses = true;
  bool check_defs = true;
  bool check_exec_defs = false;
  // A synthetic witness from the CDNA5 TRANS issue window is independent
  // of expert scheduling and takes no VA completion queue position.
  bool partial_trans_write = false;
  Section section_name;
  uint64_t section_offset = 0;
  uint64_t file_offset = 0;
  Text instruction;
  WaitEventKind kind = WaitEventKind::Unknown;
  // Lower bound on younger requests issued on this counter, independent of the
  // event's canonical vector position. Matching events join by minimum. Use the
  // wait-threshold width for arithmetic; only dense per-kind summaries are packed.
  uint32_t min_younger = 0;
  WaitCounterKind counter = WaitCounterKind::Load;
  bool vmem_atomic = false;
  bool point_sample_accel = false;
  bool check_memory_order = false;
  bool check_program_end = false;
  bool check_counter_parity_order = false;
  // Core progress past this window proves a CDNA5 WMMA complete.
  // Earlier TRANS/DP events can inherit the window of a later ordered WMMA.
  uint8_t wmma_wait_states = 0;
  // Before the window fills, an independent WMMA also occupies a slot.
  // Only younger core issues can advance this count beyond the window.
  uint8_t min_younger_core = 0;
  DenseWmmaOperands wmma_operands;

  bool operator==(const BasicPendingEvent &) const = default;
};

// The stream or CFG section label and the analyzer's post-wait label outlive
// all states in that analysis. Diagnostics copy the label before returning.
using PendingEvent = BasicPendingEvent<EventRegisters, std::string_view, ProducerText>;

/// A representative instruction location used to explain a scheduling hazard.
/// Joins can retain either incoming witness for the same hazard; the chosen
/// location affects diagnostics, not the hazard's completion guarantee.
template <typename Section, typename Text> struct BasicSgprHazardProducer {
  Section section_name;
  uint64_t section_offset = 0;
  uint64_t file_offset = 0;
  Text instruction;

  auto operator<=>(const BasicSgprHazardProducer &) const = default;
};

using SgprHazardProducer = BasicSgprHazardProducer<std::string_view, ProducerText>;

constexpr uint8_t kSgprHazardSalu = 1u << 0u;
constexpr uint8_t kSgprHazardValu = 1u << 1u;

/// Scalar-register scheduling hazards and progress toward clearing them.
/// tracked_pairs/tracked_vcc record scalar sources whose later writes may need
/// a dependency wait; SALU
/// and VALU hazard bits select lanes requiring the corresponding wait.
/// Sparse producer maps retain diagnostic witnesses. Joins union possible hazards
/// and take the minimum guaranteed consecutive DS-NOP progress.
struct SgprHazardState {
  std::bitset<64> tracked_pairs;
  bool tracked_vcc = false;
  std::bitset<128> salu_hazards;
  std::bitset<128> valu_hazards;
  uint8_t vcc_hazard = 0;
  std::unordered_map<uint16_t, SgprHazardProducer> salu_producers;
  std::unordered_map<uint16_t, SgprHazardProducer> valu_producers;
  std::optional<SgprHazardProducer> salu_vcc_producer;
  std::optional<SgprHazardProducer> valu_vcc_producer;
  uint8_t consecutive_ds_nops = 0;

  bool operator==(const SgprHazardState &) const = default;
};

/// A possible VA_VDST producer, ordered by least VALU progress then stable location.
struct VaVdstHazard {
  uint8_t age = 0;
  SgprHazardProducer producer;

  auto operator<=>(const VaVdstHazard &) const = default;
};

// RDNA3 allows at most five intervening VALUs and one intervening TRANS.
// Keep remaining slots separate by TRANS count so CFG joins cannot combine
// distances from incompatible paths. CDNA5 only uses the first window.
struct TransResultHazard {
  uint8_t slots = 0;
  uint8_t slots_after_trans = 0;
  bool implies_active_exec = true;
  // While this result is live, EXEC_LO or this SGPR contains an active lane.
  std::optional<uint16_t> nonzero_if_exec_empty;

  bool operator==(const TransResultHazard &) const = default;
};
// Reachability and lane overlap depend on the producer, even when several
// possible writes target the same physical 16-bit VGPR half.
using TransResultHazards = std::map<std::pair<uint16_t, SgprHazardProducer>, TransResultHazard>;

/// Both paths expire at age 15. A path containing a TRANS needs a zero wait
/// until then. Keep its age and witness separate from an ordinary path.
struct VaVdstHazardState {
  using Key = std::pair<uint16_t, bool>; // VGPR and whether a TRANS has issued.
  std::map<Key, VaVdstHazard> hazards;

  void merge_hazard(Key key, const VaVdstHazard &hazard);
  [[nodiscard]] std::pair<const VaVdstHazard *, uint32_t> requirement(uint16_t reg) const;
  [[nodiscard]] bool contains_producer(uint16_t reg, const SgprHazardProducer &producer) const;

  bool operator==(const VaVdstHazardState &) const = default;
};

/// Packed VGPR-bank selection for the four operand roles. known=false means
/// incoming modes disagree; the driver must handle that uncertainty before using
/// for_role, which extracts bits from a known mode.
struct VgprMsbState {
  uint8_t mode = 0;
  bool known = true;

  [[nodiscard]] uint32_t for_role(amdgpu::VgprMsbRole role) const;

  bool operator==(const VgprMsbState &) const = default;
};

/// The dependency domain cleared when a delayed ALU wait takes effect.
enum class DelayAluEffect : uint8_t {
  None,
  Valu,
  Salu,
};

/// A scheduled dependency clear that becomes effective after countdown steps.
/// All incoming paths must agree on the effect and its countdown.
struct PendingDelayAlu {
  uint8_t countdown = 0;
  DelayAluEffect effect = DelayAluEffect::None;

  bool operator==(const PendingDelayAlu &) const = default;
};

/// Whether instructions use expert scheduling. Conflicting incoming values set
/// known=false and conservatively retain enabled=true until the mode is resolved.
struct ExpertSchedulingState {
  bool enabled = false;
  bool known = true;

  bool operator==(const ExpertSchedulingState &) const = default;
};

/// Possible values of a scalar source for MOVREL. An empty set means unknown.
/// Once a join exceeds the bound, retain every possible register alias.
struct ScalarOffsetValues {
  std::array<uint32_t, 16> literals{};
  unsigned count = 0;

  [[nodiscard]] std::span<const uint32_t> values() const { return {literals.data(), count}; }
  void merge(const ScalarOffsetValues &other);
  bool operator==(const ScalarOffsetValues &) const = default;
};

/// GFX9 MODE.GPR_IDX_EN and the operand-role mask and offset in M0.
/// Missing fields retain every possible value across control-flow joins.
struct GprIndexState {
  std::optional<bool> enabled = false;
  std::optional<uint8_t> roles;
  std::optional<uint8_t> offset;

  bool operator==(const GprIndexState &) const = default;
};

/// Snapshots retained at block boundaries or waits can share each unchanged counter's
/// sorted events. Mutable vectors remain private to the working state.
class PendingQueues {
  using Events = std::vector<PendingEvent>;
  std::array<Events, kCounterCount> owned_;
  std::array<EventStorage<Events>, kCounterCount> shared_;

public:
  size_t size() const { return owned_.size(); }

  const Events &operator[](size_t i) const { return shared_[i] ? shared_[i]->value : owned_[i]; }

  // Mutable access always returns private storage. Only freeze() publishes it.
  Events &operator[](size_t i) {
    if (shared_[i]) {
      owned_[i] = shared_[i]->value;
      shared_[i].reset();
    }
    return owned_[i];
  }

  auto all() const {
    return std::views::iota(size_t{0}, size()) |
           std::views::transform([this](size_t i) -> const Events & { return (*this)[i]; });
  }

  bool operator==(const PendingQueues &other) const {
    for (size_t i = 0; i < size(); ++i) {
      const auto &lhs = (*this)[i];
      const auto &rhs = other[i];
      if (&lhs != &rhs && lhs != rhs) {
        return false;
      }
    }
    return true;
  }

  /// Keep an immutable snapshot. For block accounting return the capacity
  /// retained by independent vectors, including storage cleared by waits.
  /// An untouched shared queue would have been copied with no spare capacity.
  size_t freeze() {
    size_t count = 0;
    for (size_t i = 0; i < size(); ++i) {
      if (shared_[i]) {
        count += shared_[i]->value.size();
        continue;
      }
      auto &events = owned_[i];
      count += events.capacity();
      if (events.size() != events.capacity()) {
        // libstdc++ may ignore shrink_to_fit in builds without exceptions.
        events =
            Events(std::make_move_iterator(events.begin()), std::make_move_iterator(events.end()));
      }
      if (!events.empty()) {
        shared_[i] = EventStorage<Events>::make(std::move(events));
      }
    }
    return count;
  }
};

/// Dataflow facts at an instruction or block boundary on an initialized path.
/// Counter-indexed events/ages and auxiliary hazards describe possible pending
/// work; readiness, progress and known modes describe guarantees. The default
/// state has no pending work or readiness proofs. It is a real empty path, not
/// the unvisited bottom state, which the driver records separately.
struct PendingState {
  // Vectors stay sorted by static event identity so CFG equality is stable.
  // min_younger, rather than vector position, represents hardware issue order.
  PendingQueues pending;
  // LLVM keeps the newest score for every hardware-event kind, including
  // counter-only operations with no register or ordering payload.  Their
  // presence determines whether a counter may retire out of order.  Store the
  // equivalent age rather than materializing one PendingEvent per token.
  std::array<PendingEventAges, kCounterCount> pending_event_ages;
  // Keep scalar-memory presence even for counter-only requests that do not
  // need a full PendingEvent. Scalar memory makes its counter out of order.
  std::array<bool, kCounterCount> pending_smem{};
  std::array<bool, kCounterCount> uncertain_order{};
  SgprHazardState sgpr_hazards;
  VaVdstHazardState va_vdst_hazards;
  TransResultHazards trans_result_hazards;
  std::optional<uint16_t> trans_exec_copy; ///< Ordinary SGPR equal to the current RDNA3 EXEC_LO.
  VgprMsbState vgpr_msb;
  GprIndexState gpr_index;
  ScalarOffsetValues m0;
  std::unordered_map<uint16_t, ScalarOffsetValues> sgpr_offsets;
  /// Ordinary scalar registers holding the high word of SRC_PRIVATE_BASE.
  std::bitset<amdgpu::kVccSelectorFirst> private_hi;
  std::optional<bool> prefetch_enabled;
  std::optional<bool> vector_skip = false;
  bool expert_exec_empty = false; ///< All lanes are known inactive for expert memory sources.
  // A live vector operand implies the producer had an active lane. The same
  // EXEC remains active until an intervening write can disable every lane.
  bool expert_valu_may_skip = false;
  bool expert_exec_nonzero = false;
  std::bitset<amdgpu::kVccSelectorLast + 1> expert_saved_nonzero_exec;
  // An XOR of EXEC with a saved nonzero mask recovers that mask on an EXEC=0 edge.
  std::bitset<amdgpu::kVccSelectorLast + 1> saved_nonzero_if_exec_empty;
  bool exec_empty = false;   ///< Every incoming path has a proven zero EXEC mask.
  bool exec_nonzero = false; ///< All incoming paths have at least one active lane.
  bool vgpr_msb_setreg_hazard = false;
  bool previous_vm_vsrc_zero_wait = false;
  std::optional<SgprHazardProducer> async_barrier_post_wait;
  std::vector<PendingDelayAlu> delay_alu;
  ExpertSchedulingState expert_scheduling;

  bool operator==(const PendingState &) const = default;
};

static_assert(sizeof(PendingState) < 4096,
              "waitcheck CFG states must keep architecture-specific hazard storage sparse");

/// Stateless joins and wait transfers shared by straight-line and CFG drivers.
/// Inputs must maintain PendingState's canonical event order and counter facts.
/// The driver owns issue/aging and traversal; these operations update supplied
/// states without emitting diagnostics. Architecture-aware transfers report
/// unsupported targets through Result/FailureOr.
struct WaitcheckStateOps : WaitcheckTarget {
  static bool tracks_d16_subregisters(rocjitsu::IsaFamily arch, uint32_t flags = 0,
                                      uint8_t hsa_abi = 0);
  static std::optional<PartialRegisterAccess> partial_d16_load_def(const Instruction &inst,
                                                                   bool tracks_halves);
  static void update_expert_valu_mask(PendingState &state, const Instruction &inst,
                                      const RegisterSet &defs, uint32_t wave_size,
                                      uint32_t allocated_sgprs, bool writes_exec);
  [[nodiscard]] static std::optional<bool> constant_exec_nonzero(const Instruction &inst,
                                                                 uint32_t wave_size);
  [[nodiscard]] static std::optional<uint32_t>
  track_issue_units(PendingState &state, const Instruction &inst, const ClassifiedEvent &event,
                    const RegisterSet &defs, rocjitsu::IsaFamily arch, uint32_t wave_size);
  [[nodiscard]] static bool preserves_exec_lanes(const Instruction &inst);
  [[nodiscard]] static bool saves_old_exec_b32(std::string_view mnemonic);
  [[nodiscard]] static bool vm_source_results_allocated(const Instruction &inst,
                                                        rocjitsu::IsaFamily arch,
                                                        const VgprMsbState &banks,
                                                        uint32_t min_vgprs);
  [[nodiscard]] static bool dedicated_source_issues(const Instruction &inst);
  [[nodiscard]] static uint8_t dedicated_source_primary(WaitEventKind kind);
  [[nodiscard]] static bool pending_source_forces_issue(WaitEventKind older, WaitEventKind younger,
                                                        bool empty_exec);
  static void age_events(PendingState &state, const PendingEvent &event, rocjitsu::IsaFamily arch,
                         uint32_t maximum_wait, uint32_t units = 1,
                         bool expanded_source_issues = false, bool results_allocated = true,
                         bool ordered_xdl = false, bool ordered_vmcnt = false);

  [[nodiscard]] static bool is_completion_counter(WaitCounterKind counter);
  [[nodiscard]] static std::optional<uint32_t>
  guaranteed_issue_order(WaitCounterKind counter, WaitEventKind kind, rocjitsu::IsaFamily arch,
                         bool exec_nonzero, bool ordered_vmcnt = false);
  static void apply_admission(PendingState &state, const Instruction &inst,
                              std::span<const ClassifiedEvent> events, rocjitsu::IsaFamily arch,
                              bool after_source_reads);
  [[nodiscard]] static bool ordered_waw(const PendingEvent &event,
                                        std::span<const ClassifiedEvent> incoming,
                                        rocjitsu::IsaFamily arch);

  [[nodiscard]] static bool same_event_identity(const PendingEvent &lhs, const PendingEvent &rhs);

  [[nodiscard]] static bool event_identity_less(const PendingEvent &lhs, const PendingEvent &rhs);

  static void merge_va_vdst_hazards(VaVdstHazardState &dst, const VaVdstHazardState &src);

  static void merge_delay_alu(std::vector<PendingDelayAlu> &dst,
                              const std::vector<PendingDelayAlu> &src);

  // Join two initialized states. An unvisited predecessor is not an empty state.
  static void merge_into(PendingState &dst, const PendingState &src);

  // Skip valid unvisited predecessors; fail if any index is outside either
  // input array. An invalid edge must not silently drop hazards or must facts.
  [[nodiscard]] static util::FailureOr<PendingState>
  merge_predecessors(std::span<const size_t> predecessors, const std::vector<PendingState> &outputs,
                     std::span<const uint8_t> output_initialized);

  static void apply_wait_to_event_ages(PendingState &state, WaitCounterKind counter,
                                       uint32_t count);

  static void apply_wait(PendingState &state, WaitCounterKind counter, uint32_t count);

  static util::Result apply_kmcnt_wait(PendingState &state, uint32_t count,
                                       rocjitsu::IsaFamily arch);

  static void apply_implied_vm_vsrc_wait(PendingState &state, WaitCounterKind counter,
                                         uint32_t count);

  [[nodiscard]] static bool is_xcnt_smem_event(const PendingEvent &event);

  [[nodiscard]] static bool is_xcnt_vmem_event(const PendingEvent &event);

  static void apply_xcnt_wait(PendingState &state, uint32_t count);
  static void apply_xcnt_group_wait(PendingState &state, uint32_t count);
  static void apply_xcnt_smem_group_wait(PendingState &state);

  // Includes counter-only requests as well as materialized register hazards.
  [[nodiscard]] static bool has_xcnt_smem(const PendingState &state);
  [[nodiscard]] static bool has_xcnt_vmem(const PendingState &state);

  static void apply_xcnt_wait_implied_by_kmcnt(PendingState &state, uint32_t count);

  static void apply_xcnt_wait_implied_by_memory(PendingState &state, WaitCounterKind counter,
                                                uint32_t count);

  [[nodiscard]] static bool scalar_memory_makes_counter_out_of_order(const PendingState &state,
                                                                     WaitCounterKind counter,
                                                                     WaitcntModel model);

  [[nodiscard]] static bool counter_has_event_kind(const PendingState &state,
                                                   WaitCounterKind counter, WaitEventKind kind);

  [[nodiscard]] static bool flat_memory_makes_counter_out_of_order(const PendingState &state,
                                                                   WaitCounterKind counter,
                                                                   rocjitsu::IsaFamily arch);

  [[nodiscard]] static util::FailureOr<bool> counter_out_of_order(const PendingState &state,
                                                                  WaitCounterKind counter,
                                                                  rocjitsu::IsaFamily arch);

  static util::Result apply_counter_wait(PendingState &state, WaitCounterKind counter,
                                         uint32_t count, rocjitsu::IsaFamily arch);

  [[nodiscard]] static util::FailureOr<uint32_t>
  dependency_required_count(const PendingState &state, const PendingEvent &event,
                            rocjitsu::IsaFamily arch);

  static util::Result apply_memory_wait(PendingState &state, WaitCounterKind counter,
                                        uint32_t count, rocjitsu::IsaFamily arch);

  static void clear_salu_sgpr_hazards(SgprHazardState &state);

  static void clear_valu_sgpr_hazards(SgprHazardState &state);

  static void clear_valu_vcc_hazard(SgprHazardState &state);

  static void merge_lane_producers(std::unordered_map<uint16_t, SgprHazardProducer> &dst,
                                   const std::unordered_map<uint16_t, SgprHazardProducer> &src);

  static void merge_sgpr_hazards(SgprHazardState &dst, const SgprHazardState &src);

  static void apply_sgpr_hazard_wait(SgprHazardState &state, uint32_t depctr);

  static util::Result apply_wait_fields(PendingState &state, const WaitFields &fields,
                                        rocjitsu::IsaFamily arch);

  static util::Result apply_embedded_waitcnt(PendingState &state, const Instruction &inst,
                                             rocjitsu::IsaFamily arch);

  [[nodiscard]] static util::FailureOr<std::optional<amdgpu::WaitFields>>
  resolved_wait_fields(const PendingState &state, const Instruction &inst,
                       rocjitsu::IsaFamily arch);
  static util::Result apply_waitcnt(PendingState &state, const Instruction &inst,
                                    rocjitsu::IsaFamily arch);

private:
  // Counter facets of one static operation can track different registers and
  // hazard flags. Location, instruction and event kind identify their operation.
  [[nodiscard]] static bool same_operation(const PendingEvent &lhs, const PendingEvent &rhs);

  template <typename Predicate>
  static void retire_event_kind_ages(PendingState &state, WaitCounterKind counter,
                                     Predicate belongs_to_group, uint32_t minimum_age = 0);

  template <typename Predicate>
  static void apply_filtered_vm_vsrc_wait(PendingState &state, Predicate is_implied,
                                          uint32_t count);

  template <typename Predicate>
  static void retire_completed_xcnt(PendingState &state, Predicate completed);

  template <typename Predicate>
  static void retire_xcnt_group(PendingState &state, Predicate belongs_to_group,
                                uint32_t count = 0);
};

} // namespace rocjitsu::waitcheck_detail
