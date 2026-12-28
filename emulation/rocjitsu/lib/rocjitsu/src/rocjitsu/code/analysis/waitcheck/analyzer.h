// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// @file analyzer.h
/// @brief Control-flow, counter and register state for a single waitcheck analysis.

#include "rocjitsu/code/analysis/control_flow.h"
#include "rocjitsu/code/analysis/waitcheck.h"
#include "rocjitsu/code/analysis/waitcheck/byte_interval.h"
#include "rocjitsu/code/analysis/waitcheck/state.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/arch/amdgpu/shared/vgpr_msb.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/operand.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocjitsu::waitcheck_detail {

[[nodiscard]] uint32_t minimum_pc_sgprs(rocjitsu::IsaFamily arch,
                                        const WaitcheckKernelInfo *kernel);

inline constexpr size_t kBoundaryLookaheadLimit = 256;
inline constexpr size_t kParityLookaheadLimit = 200000;

/// Registers an instruction may write or read at issue, including possible aliases.
struct WaitDefUse {
  RegisterSet defs;
  RegisterSet uses;
};

struct CounterParityRequirement {
  PendingEvent event;
  RegisterRef reg{RegClass::VGPR, 0, 1};
  WaitcheckAccessKind access = WaitcheckAccessKind::Use;
  uint32_t required_count = 0;
  const Instruction *consumer = nullptr;
  uint64_t consumer_section_offset = 0;
  uint64_t consumer_file_offset = 0;
  bool witness_unknown = false;

  static bool can_improve(const std::optional<CounterParityRequirement> &current, uint32_t count) {
    return !current || count < current->required_count ||
           (count == current->required_count && current->witness_unknown);
  }
};

inline constexpr size_t kMaxParityAlternatives = 8;
struct CounterParityAlternatives {
  std::array<std::vector<CounterParityRequirement>, kCounterCount> values;
};

struct PendingWaitGroup {
  PendingState state_before;
  std::array<std::optional<uint32_t>, kCounterCount> emitted_counts;
  std::string_view section_name;
  uint64_t section_offset = 0;
  uint64_t file_offset = 0;
  std::string instructions;
  bool non_entry_function_prolog = false;
  uint64_t last_wait_section_offset = 0;
  std::optional<size_t> cfg_block;
  std::vector<WaitFields> joint_flat_waits{};
  std::vector<WaitFields> vm_vsrc_companions{};
  std::unique_ptr<PendingState> vm_vsrc_without_field{};
  std::array<uint64_t, kCounterCount> field_offsets{};

  void append(const Instruction &inst, uint64_t offset, const WaitFields &fields) {
    last_wait_section_offset = offset;
    for (size_t i = 0; i < fields.size(); ++i) {
      // Retain the instruction supplying the strongest count. On a tie use
      // the last one, which also guards paths entering later in the group.
      if (fields[i] && (!emitted_counts[i] || *fields[i] <= *emitted_counts[i])) {
        emitted_counts[i] = fields[i];
        field_offsets[i] = offset;
      }
    }
    if (!instructions.empty()) {
      instructions += "; ";
    }
    instructions += inst.disassemble();
  }
};

struct CfgInstructionView {
  uint64_t section_offset = 0;
  const Instruction *instruction = nullptr;
  // Exclusive end of a straight-line run that leaves path-search state intact.
  size_t neutral_run_end = 0;
  size_t predicate_index = std::numeric_limits<size_t>::max();
  uint64_t issued_counters = 0;
  uint64_t issued_scalar_result_counters = 0;
  uint64_t issued_scc_write_counters = 0;
  uint64_t zero_wait_counters = 0;
  std::vector<uint16_t> scalar_result_dest_sgprs;
  bool scalar_result_dest_exec = false;
  bool scalar_result_dest_vcc = false;
  bool scalar_result_dest_scc = false;
  bool scalar_result_dest_unknown = false;
  bool invalidates_scc = false;
  bool invalidates_exec = false;
  bool invalidates_vcc_condition = false;
  bool preserves_scalar_facts = false;
  VgprMsbState vgpr_msb;
  bool enters_resolved_callee = false;
  std::optional<bool> vector_skip = false;
  std::optional<ExpertSchedulingState> expert_mode_write;
  bool valu_issues_with_empty_exec = false;
  bool scalar_destination_pending = false;
  std::optional<uint16_t> scratch_relative_sgpr;
  size_t scalar_defs_begin = 0;
  size_t scalar_defs_count = 0;
};

struct PathQueryStart {
  uint64_t offset = 0;
  size_t contexts = 0;
};

struct CfgBlockView {
  const BasicBlock *block = nullptr;
  size_t first_position = 0;
  std::vector<CfgInstructionView> instructions;
  std::vector<size_t> predecessors;
  std::vector<size_t> successors;
  std::optional<size_t> exec_nop_join;
  std::optional<size_t> repeated_exec_filter_arm;
  bool is_entry = false;
};

struct ScalarValueConstraint {
  std::optional<uint32_t> equal;
  // Branches copy these facts. Keep exclusions in one allocation and in
  // ascending order so equivalent paths still produce identical keys.
  std::vector<uint32_t> not_equal;
  std::optional<uint32_t> unsigned_min;
  std::optional<uint32_t> unsigned_max;

  [[nodiscard]] bool excludes(uint32_t value) const {
    return std::ranges::binary_search(not_equal, value);
  }

  void exclude(uint32_t value) {
    const auto pos = std::ranges::lower_bound(not_equal, value);
    if (pos == not_equal.end() || *pos != value) {
      not_equal.insert(pos, value);
    }
  }
};

// Branches copy the small set of live scalar facts. Keep it contiguous and
// sorted by register, so paths with identical facts have the same key.
class ScalarConstraints {
  using Entry = std::pair<uint16_t, ScalarValueConstraint>;
  std::vector<Entry> entries_;

public:
  [[nodiscard]] auto begin() const { return entries_.begin(); }
  [[nodiscard]] auto end() const { return entries_.end(); }
  void clear() { entries_.clear(); }

  [[nodiscard]] auto find(uint16_t reg) const {
    const auto it = std::ranges::lower_bound(entries_, reg, {}, &Entry::first);
    return it != end() && it->first == reg ? it : end();
  }

  bool erase(uint16_t reg) {
    const auto it = find(reg);
    if (it == end()) {
      return false;
    }
    entries_.erase(it);
    return true;
  }

  ScalarValueConstraint &operator[](uint16_t reg) {
    auto it = std::ranges::lower_bound(entries_, reg, {}, &Entry::first);
    if (it == entries_.end() || it->first != reg) {
      it = entries_.emplace(it, reg, ScalarValueConstraint{});
    }
    return it->second;
  }
};

struct SccPredicate {
  enum class Kind : uint8_t { EqImm, GeUnsignedImm, LeUnsignedImm, Constant };

  Kind kind = Kind::EqImm;
  uint16_t sgpr = 0;
  uint32_t value = 0;
  bool operator==(const SccPredicate &) const = default;
};

struct MaskedSccPredicate {
  uint16_t source;
  uint32_t mask;
  uint32_t value;
  auto operator<=>(const MaskedSccPredicate &) const = default;
};

// Substitute this counter only in the physical wait group. A threshold replay
// can also tighten its encoded minimum or test that exact same value.
struct WaitRange {
  uint64_t first;
  uint64_t last;
  uint32_t count;
  std::optional<uint32_t> original_minimum = {};
  auto operator<=>(const WaitRange &) const = default;
};

struct LoopParity {
  uint16_t saved, live;
  auto operator<=>(const LoopParity &) const = default;
};

struct ParityStep {
  uint8_t pairs;
  uint8_t on_true;
  uint8_t on_false;
};

class Analyzer : private WaitcheckStateOps {
public:
  Analyzer(WaitcheckReport &report, WaitcheckOptions options, const ImageMetadata &metadata,
           uint32_t elf_flags = 0, std::span<const uint8_t> image = {}, uint8_t hsa_abi = 0);
  Decoder &decoder() const { return *decoder_; }
  rj_code_target_id_t target() const { return target_; }

  void analyze_stream(std::span<const uint32_t> words, rocjitsu::IsaFamily arch,
                      std::string_view section_name, uint64_t file_offset_base);

  void analyze_cfg(std::vector<std::unique_ptr<BasicBlock>> &blocks, std::string_view section_name,
                   uint64_t file_offset_base, rocjitsu::IsaFamily arch, uint32_t wavefront_size,
                   uint64_t text_size, bool executable_after_text,
                   std::span<const uint64_t> entry_offsets = {}, bool non_entry_function = false,
                   std::span<const uint64_t> abi_function_entries = {});
  void set_kernel_context(const WaitcheckKernelInfo *kernel) { current_kernel_ = kernel; }

  void defer_shared_parity_finalization(bool defer) { defer_shared_parity_finalization_ = defer; }

  void finish_shared_parity();

private:
  // A matching s_setpc source is a return only while it still contains the
  // caller's link. LLVM can spill the same word again around a nested
  // call, then restore it from the original prologue spill at function exit.
  struct LinkLaneSpill {
    using Lane = std::pair<uint16_t, uint8_t>;
    std::array<std::array<std::optional<Lane>, 2>, 2> halves;
    uint8_t restored = 0;
    auto operator<=>(const LinkLaneSpill &) const = default;
  };

  [[nodiscard]] static bool is_counter_token_only(const PendingEvent &event);
  [[nodiscard]] static auto find_event(auto &events, const PendingEvent &event) {
    auto position = std::ranges::lower_bound(events, event, event_identity_less);
    if (position != events.end() && same_event_identity(*position, event)) {
      return position;
    }
    return events.end();
  }

  [[nodiscard]] bool should_stop_after_diagnostic() const { return report_.stopped_early; }

  struct KernargRead {
    ByteInterval bytes;
    RegisterRef destination;
  };
  std::optional<KernargRead> kernarg_read(const Instruction &inst, RegisterRef base) const;
  bool repeats_kernarg_read(uint64_t producer, const Instruction &consumer);
  uint32_t minimum_source_vgprs(rocjitsu::IsaFamily arch) const;
  void transfer_saved_source_mask(const Instruction &inst, bool writes_exec, bool km_pending,
                                  std::span<const uint16_t> defs, bool &active, bool &expanded,
                                  std::bitset<128> &saved) const;
  void index_repeated_exec_guards();
  [[nodiscard]] bool is_wave64_exec_scc_guard(const CfgInstructionView &ones_view,
                                              const Instruction &mask,
                                              const Instruction &branch) const;
  [[nodiscard]] static bool inline_minus_one(const Operand *operand) {
    constexpr int kInlineMinusOne = 193;
    return operand && operand->encoding_value() == kInlineMinusOne;
  }

  [[nodiscard]] bool wave64_guard_drains_load(size_t block_index, size_t producer,
                                              rocjitsu::IsaFamily arch) const;
  void index_wave64_guarded_loads(rocjitsu::IsaFamily arch);
  [[nodiscard]] const Instruction *nonnull_pc_guard(std::span<const CfgInstructionView> prior,
                                                    const Instruction &use,
                                                    uint64_t text_offset) const;
  void prepare_cfg_path_filter(const std::vector<BasicBlock *> &blocks,
                               const std::vector<std::vector<size_t>> &predecessors,
                               const std::vector<std::vector<size_t>> &successors,
                               std::span<const uint8_t> is_entry,
                               std::span<const size_t> reverse_postorder,
                               std::span<const PendingState> inputs, rocjitsu::IsaFamily arch,
                               uint64_t text_offset);
  void ensure_cfg_path_filter() {
    if (deferred_path_filter_) {
      std::exchange(deferred_path_filter_, {})();
    }
  }
  void clear_cfg_path_filter();
  [[nodiscard]] std::span<const uint16_t> path_scalar_defs(const CfgInstructionView &view) const {
    return std::span(path_scalar_defs_).subspan(view.scalar_defs_begin, view.scalar_defs_count);
  }
  [[nodiscard]] bool cfg_block_dominates(size_t dominator, size_t node) const;
  void record_diagnostic(WaitcheckDiagnostic diag);
  using ResolvedCfgWait = std::pair<size_t, const Instruction *>;
  [[nodiscard]] std::optional<WaitFields> cfg_explicit_wait_fields(size_t block_index,
                                                                   const Instruction &inst,
                                                                   rocjitsu::IsaFamily arch) const;
  [[nodiscard]] std::optional<uint32_t> cfg_counter_wait(size_t block_index,
                                                         const Instruction &inst,
                                                         WaitCounterKind counter,
                                                         rocjitsu::IsaFamily arch) const;

  // Wait threshold comparisons.
  static void apply_counter_parity_wait(PendingState &state, WaitCounterKind counter,
                                        uint32_t count, rocjitsu::IsaFamily arch);
  static void apply_joint_parity_waits(PendingState &state, const PendingWaitGroup &group,
                                       WaitCounterKind audited, bool include_audited,
                                       rocjitsu::IsaFamily arch);
  static bool is_vm_vsrc_primary_counter(WaitCounterKind counter);
  static void record_vm_vsrc_parity_companions(PendingWaitGroup &group, const WaitFields &fields,
                                               rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool has_counter_parity_candidate(const PendingState &state,
                                                         WaitCounterKind counter);
  [[nodiscard]] static bool counter_may_retire_event(WaitCounterKind emitted_counter,
                                                     WaitCounterKind pending_counter);
  [[nodiscard]] static std::optional<uint32_t>
  implied_counter_requirement(const PendingState &state, const PendingEvent &event,
                              WaitCounterKind emitted_counter, rocjitsu::IsaFamily arch);
  void record_counter_underaccounting(WaitcheckCounterUnderaccountingDiagnostic diag);
  static unsigned gfx12_memory_scope(const Instruction &instruction);
  bool gfx12_cache_wait_matches(const PendingWaitGroup &group, const Instruction &consumer,
                                WaitCounterKind counter, rocjitsu::IsaFamily arch) const;
  bool legacy_buffer_wbl2_wait_matches(const PendingWaitGroup &group, WaitCounterKind counter,
                                       rocjitsu::IsaFamily arch);
  [[nodiscard]] const Instruction *legacy_rdna_acquire_issue(const PendingWaitGroup &group,
                                                             const Instruction &consumer,
                                                             rocjitsu::IsaFamily arch) const;
  static bool is_constant_vgpr_overwrite(const Instruction &inst, RegisterRef reg);
  bool needs_constant_overwrite_parity_path(const CounterParityRequirement &candidate,
                                            const Instruction &immediate_consumer,
                                            WaitCounterKind counter, uint32_t emitted_count,
                                            rocjitsu::IsaFamily arch) const;
  void collect_counter_parity_requirements(
      const PendingWaitGroup &group, const Instruction &consumer, const WaitDefUse &du,
      uint64_t consumer_section_offset, uint64_t consumer_file_offset, rocjitsu::IsaFamily arch,
      std::array<std::optional<CounterParityRequirement>, kCounterCount> &requirements,
      std::optional<WaitCounterKind> drained = {}, bool forward_search = false,
      CounterParityAlternatives *alternatives = nullptr, const GprIndexState &lookahead_index = {});
  [[nodiscard]] std::optional<CounterParityRequirement> find_forward_counter_parity_requirement(
      const PendingWaitGroup &group, const Instruction &first_consumer,
      uint64_t first_consumer_section_offset, WaitCounterKind counter, uint32_t emitted_count,
      rocjitsu::IsaFamily arch, bool function_boundary, bool &complete, bool &reached_partial_wait,
      bool &reached_expert_completion);
  [[nodiscard]] bool explicit_va_vdst_zero(size_t block, const Instruction &inst,
                                           rocjitsu::IsaFamily arch) const;
  [[nodiscard]] bool tracks_partial_forwarding(rocjitsu::IsaFamily arch) const;
  static constexpr uint8_t kMaxPartialForwardingWriterAge = 7;
  struct PartialForwardingHistory {
    static constexpr uint8_t kUnseen = 0xff;
    uint8_t age = 0;
    uint8_t exec = kUnseen;
    std::vector<uint8_t> writers;
    bool crossed_wait = false;
    auto operator<=>(const PartialForwardingHistory &) const = default;
  };
  [[nodiscard]] std::optional<CounterParityRequirement>
  partial_forwarding_requirement(const Instruction &consumer, uint64_t section_offset,
                                 uint64_t file_offset, std::string_view section_name,
                                 rocjitsu::IsaFamily arch, size_t consumer_block,
                                 const PendingWaitGroup *wait = nullptr);
  std::optional<CounterParityRequirement>
  find_partial_forwarding_after_wait(const PendingWaitGroup &group,
                                     const Instruction &first_consumer, rocjitsu::IsaFamily arch);
  using DependencyObserver =
      std::function<void(const PendingEvent &, RegisterRef, WaitcheckAccessKind, uint32_t)>;
  enum class SourceUseComparison { Preserved, AddedUse, Incomplete };
  SourceUseComparison compare_vm_vsrc_uses(const PendingWaitGroup &group,
                                           const Instruction &consumer, uint64_t consumer_offset,
                                           WaitCounterKind field, uint32_t reference_count,
                                           uint32_t candidate_count, rocjitsu::IsaFamily arch);
  enum class StagedWait { OmitField, CheckQueueAdmission, ApplyField };
  [[nodiscard]] std::optional<CounterParityRequirement> find_staged_counter_parity_requirement(
      const PendingWaitGroup &group, const Instruction &first_consumer,
      uint64_t first_consumer_section_offset, WaitCounterKind counter, uint32_t emitted_count,
      rocjitsu::IsaFamily arch, size_t step_limit, bool &complete,
      bool *guarded_flat_dependency = nullptr, std::optional<uint32_t> weakened_flat_count = {},
      StagedWait mode = StagedWait::OmitField);
  [[nodiscard]] bool guarded_gfx11_flat_result(WaitCounterKind counter, rocjitsu::IsaFamily arch,
                                               const CounterParityRequirement &requirement) const;
  std::optional<bool> guarded_flat_wait_witness(const PendingWaitGroup &group,
                                                const CounterParityRequirement &candidate,
                                                rocjitsu::IsaFamily arch, uint32_t count);
  bool producer_skips_masked_parity_wait(const PendingWaitGroup &group, const PendingEvent &event,
                                         rocjitsu::IsaFamily arch);
  bool wait_in_repeated_exec_region(const PendingWaitGroup &group, rocjitsu::IsaFamily arch) const;
  std::optional<bool> cross_lane_parity_witness(const PendingWaitGroup &group,
                                                const CounterParityRequirement &requirement,
                                                rocjitsu::IsaFamily arch);
  [[nodiscard]] bool has_guarded_scratch_result(const PendingEvent &event) const;
  [[nodiscard]] bool prolog_flat_lacks_zero_witness(const PendingWaitGroup &group,
                                                    WaitCounterKind counter, uint32_t emitted_count,
                                                    rocjitsu::IsaFamily arch,
                                                    const CounterParityRequirement &requirement);
  bool refine_guarded_flat_requirement(const PendingWaitGroup &group,
                                       const Instruction &first_consumer,
                                       uint64_t first_consumer_offset, WaitCounterKind counter,
                                       uint32_t emitted_count, rocjitsu::IsaFamily arch,
                                       std::optional<CounterParityRequirement> &requirement);
  bool excludes_load_overwrite_dependencies(const PendingWaitGroup &group,
                                            const CounterParityRequirement &overwrite,
                                            rocjitsu::IsaFamily arch);
  // Path proofs are shared only within this CFG. Parity reports may span kernels.
  [[nodiscard]] bool has_shared_cfg_contexts(uint64_t section_offset) const {
    const auto start = path_query_starts_.find(section_offset);
    return start != path_query_starts_.end() && start->second.contexts > 1;
  }
  [[nodiscard]] bool has_shared_wait_contexts(uint64_t field_offset) const;
  void record_indeterminate_wait_group(const PendingWaitGroup &group);
  void audit_counter_parity_group(PendingWaitGroup &group, const Instruction &consumer,
                                  uint64_t consumer_section_offset, uint64_t consumer_file_offset,
                                  rocjitsu::IsaFamily arch);
  void update_counter_parity_group(std::optional<PendingWaitGroup> &pending_group,
                                   const PendingState &state, const Instruction &inst,
                                   std::string_view section_name, uint64_t section_offset,
                                   uint64_t file_offset, rocjitsu::IsaFamily arch);
  void finish_counter_parity_block(std::optional<PendingWaitGroup> &pending_group,
                                   rocjitsu::IsaFamily arch);

  [[nodiscard]] bool is_non_entry_function_prolog(uint64_t section_offset) const {
    return current_function_entry_ == section_offset;
  }

  [[nodiscard]] bool is_non_entry_function_return(const Instruction &instruction) const;
  [[nodiscard]] bool has_loop_carried_events(WaitCounterKind counter, const PendingState &at_wait,
                                             uint64_t wait_offset, rocjitsu::IsaFamily arch);
  [[nodiscard]] PendingState analyze_block(BasicBlock &block, const PendingState &input,
                                           std::string_view section_name, uint64_t file_offset_base,
                                           rocjitsu::IsaFamily arch, bool emit_diagnostics,
                                           size_t block_index = 0);
  [[nodiscard]] static bool expert_waits_enabled(const PendingState &state) {
    return !state.expert_scheduling.known || state.expert_scheduling.enabled;
  }

  static void clear_expert_wait_state(PendingState &state);
  static void clear_all_sgpr_hazards(SgprHazardState &state);
  [[nodiscard]] static DelayAluEffect decode_delay_alu_effect(uint32_t instid);
  static void append_delay_alu(PendingState &state, uint32_t countdown, DelayAluEffect effect);
  static void apply_s_delay_alu(PendingState &state, const Instruction &inst);
  static void apply_due_delay_alu(PendingState &state);
  static void advance_delay_alu(PendingState &state);
  [[nodiscard]] static bool is_vm_vsrc_zero_wait(const Instruction &inst);
  [[nodiscard]] static std::optional<int64_t> first_operand_value(const Instruction &inst);
  [[nodiscard]] static bool is_xcnt_drain(const Instruction &inst,
                                          bool immediately_after_mode_setreg = false);
  static void apply_xcnt_drain(PendingState &state, const Instruction &inst,
                               rocjitsu::IsaFamily arch, bool immediately_after_mode_setreg);
  bool apply_vgpr_msb_mode(PendingState &state, const Instruction &inst, rocjitsu::IsaFamily arch,
                           bool immediately_after_mode_setreg) const;
  static void update_vector_skip(std::optional<bool> &skip, const Instruction &inst,
                                 rocjitsu::IsaFamily arch);
  static std::optional<ExpertSchedulingState>
  expert_scheduling_mode_write(const Instruction &inst, rocjitsu::IsaFamily arch);
  static bool wmma_arb_stall_disable_write(const Instruction &inst, rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool is_exec_masked_def(RegisterRef ref) {
    return ref.cls == RegClass::VGPR || ref.cls == RegClass::ACC_VGPR;
  }

  static void expand_vgpr_msb_ref(RegisterSet &regs, RegisterRef ref, const Operand &op,
                                  const VgprMsbState &state, rocjitsu::IsaFamily arch);
  [[nodiscard]] bool has_multiple_vgpr_allocations() const {
    return current_kernel_ && current_kernel_->min_vgprs != current_kernel_->max_vgprs;
  }

  [[nodiscard]] std::optional<RegisterRef> scalar_source(RegisterRef ref) const;
  void add_source_use(RegisterSet &uses, RegisterRef ref, const Operand &op,
                      const Instruction &inst, const VgprMsbState &banks, rocjitsu::IsaFamily arch,
                      bool guaranteed_vmem_sources = false) const;
  [[nodiscard]] static bool is_vop3_carry_in(std::string_view mnemonic) {
    return mnemonic == "v_add_co_ci_u32" || mnemonic == "v_sub_co_ci_u32" ||
           mnemonic == "v_subrev_co_ci_u32";
  }

  [[nodiscard]] bool add_adjusted_source_use(WaitDefUse &du, const Instruction &inst,
                                             const Operand &op, int operand_index,
                                             uint32_t wavefront_size) const;
  [[nodiscard]] static bool is_cdna4_mubuf_lds_load(const Instruction &inst,
                                                    rocjitsu::IsaFamily arch);
  void update_scalar_offsets(PendingState &state, const Instruction &inst, const WaitDefUse &du,
                             rocjitsu::IsaFamily arch) const;
  [[nodiscard]] static std::optional<uint16_t>
  resolve_scratch_relative_sgpr(const Instruction &inst, const Instruction &previous,
                                rocjitsu::IsaFamily arch);
  [[nodiscard]] auto legacy_alias_ends() const;
  [[nodiscard]] bool smem_writes_fixed_scratch(const Instruction &inst) const;
  void expand_legacy_sgpr_aliases(const Instruction &inst, WaitDefUse &du,
                                  const ScalarOffsetValues &m0, WaitcheckAccessKind access) const;
  void relative_def_use(WaitDefUse &du, const Instruction &inst, const ScalarOffsetValues &m0,
                        const VgprMsbState &banks, rocjitsu::IsaFamily arch) const;
  [[nodiscard]] bool discards_direct_valu(const Instruction &inst, const VgprMsbState &banks,
                                          rocjitsu::IsaFamily arch) const;
  [[nodiscard]] bool rejects_memory_destination(const Instruction &inst, const VgprMsbState &banks,
                                                rocjitsu::IsaFamily arch) const;
  bool gfx11_flat_result_allocated(const Instruction &inst, rocjitsu::IsaFamily arch,
                                   const PendingEvent *live = nullptr) const;
  [[nodiscard]] std::vector<ClassifiedEvent>
  effective_events(const Instruction &inst, const VgprMsbState &banks, rocjitsu::IsaFamily arch,
                   const PendingEvent *live = nullptr, bool include_expert = true) const;
  // Expert-only counters cannot force queue admission. Apply the mode
  // during classification so disabled VALU facets need no storage.
  [[nodiscard]] std::vector<ClassifiedEvent> issued_events(const Instruction &inst,
                                                           const PendingState &state,
                                                           rocjitsu::IsaFamily arch) const {
    return effective_events(inst, state.vgpr_msb, arch, nullptr, expert_waits_enabled(state));
  }
  [[nodiscard]] static ScalarOffsetValues guaranteed_block_mask(const ScalarOffsetValues &m0);

  // GFX9 indexed operands.
  [[nodiscard]] std::unordered_map<const Instruction *, uint8_t>
  indexed_move_bounds(const std::vector<BasicBlock *> &blocks,
                      const std::vector<std::vector<size_t>> &successors,
                      const std::vector<size_t> &roots, rocjitsu::IsaFamily arch) const;
  static void update_gpr_index(PendingState &state, const Instruction &inst, const WaitDefUse &du,
                               rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool uncertain_indexed_access(const Instruction &inst, RegisterRef reg,
                                                     WaitcheckAccessKind access,
                                                     const GprIndexState &index);
  [[nodiscard]] bool add_indexed_access(WaitDefUse &du, const Instruction &inst, RegisterRef reg,
                                        const Operand &op, const GprIndexState &index, bool writes,
                                        rocjitsu::IsaFamily arch) const;

  enum class SourceAccess { All, GuaranteedVmem, Unused };

  [[nodiscard]] WaitDefUse
  inst_def_use_for_waitcheck(const Instruction &inst, const VgprMsbState &state,
                             rocjitsu::IsaFamily arch, uint32_t wavefront_size,
                             const ScalarOffsetValues &m0 = {}, const GprIndexState &index = {},
                             SourceAccess sources = SourceAccess::All) const;
  static void clear_matching_barrier_scc_write(PendingState &state, const Instruction &inst);
  [[nodiscard]] static bool is_nonflat_vmem_op(std::string_view mnemonic) {
    return mnemonic.starts_with("global_") || mnemonic.starts_with("buffer_") ||
           mnemonic.starts_with("tbuffer_") || mnemonic.starts_with("image_");
  }

  static void apply_sgpr_hazard_memory_cull(SgprHazardState &state, const Instruction &inst);
  [[nodiscard]] static bool apply_sgpr_hazard_ds_nop_cull(SgprHazardState &state,
                                                          std::string_view mnemonic);
  [[nodiscard]] static bool is_scalar_alu(const Instruction &inst);
  static bool has_implicit_registers(const Instruction &inst);
  [[nodiscard]] static bool instruction_has_register_operand(const Instruction &inst);
  [[nodiscard]] static bool is_sgpr_hazard_control_transfer(const Instruction &inst) {
    constexpr uint64_t kControlTransferFlags = INDIRECT_CALL | INDIRECT_BRANCH;
    return (inst.flags() & kControlTransferFlags) != 0;
  }

  [[nodiscard]] static bool instruction_waits_for_valu_sgpr_writes(const Instruction &inst);
  [[nodiscard]] static bool is_vector_alu(const Instruction &inst) {
    const auto mnemonic = inst.mnemonic();
    return mnemonic.starts_with("v_") && !inst.is_memory_op();
  }

  [[nodiscard]] static bool is_trans_valu(const Instruction &inst);
  [[nodiscard]] static bool is_short_cdna5_trans_event(const PendingEvent &event,
                                                       rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool is_ds_store(std::string_view mnemonic) {
    return mnemonic.starts_with("ds_store") || mnemonic.starts_with("ds_write") ||
           mnemonic.starts_with("ds_cmpstore") || mnemonic.starts_with("ds_mskor");
  }

  [[nodiscard]] static bool tensor_store_reads_lds_only(const PendingState &state,
                                                        const Instruction &inst);
  [[nodiscard]] IntervalRelation async_lds_access_relation(const PendingEvent &event,
                                                           const Instruction &inst,
                                                           uint32_t lds_bytes) const;
  [[nodiscard]] bool is_lds_transfer_consumer(const PendingEvent &event, const Instruction &inst,
                                              bool exec_empty) const;
  [[nodiscard]] static bool is_memory_ordering_consumer(std::string_view mnemonic);
  [[nodiscard]] static bool is_va_vdst_expiring_instruction(const Instruction &inst);
  [[nodiscard]] static bool is_program_end(std::string_view mnemonic) {
    return mnemonic == "s_endpgm" || mnemonic == "s_endpgm_saved";
  }

  [[nodiscard]] bool source_operand_contains(const Instruction &inst, const Operand &op,
                                             RegisterRef word, const VgprMsbState &banks,
                                             rocjitsu::IsaFamily arch) const;
  [[nodiscard]] RegisterRef half_destination(RegisterRef ref, const Operand &dst,
                                             const VgprMsbState &banks,
                                             rocjitsu::IsaFamily arch) const;
  [[nodiscard]] std::optional<PartialRegisterAccess>
  partial_load_destination(const Instruction &inst, const VgprMsbState &banks,
                           rocjitsu::IsaFamily arch) const;
  static uint8_t vgpr_half_mask(uint8_t bytes) {
    return ((bytes & 0x3) ? kVgprLow16Mask : 0) | ((bytes & 0xc) ? kVgprHigh16Mask : 0);
  }

  [[nodiscard]] uint8_t memory_source_mask(const Instruction &inst, RegisterRef word,
                                           const VgprMsbState &banks,
                                           rocjitsu::IsaFamily arch) const;
  [[nodiscard]] uint8_t instruction_register_mask(const Instruction &inst, RegisterRef ref,
                                                  WaitcheckAccessKind access,
                                                  const VgprMsbState &banks,
                                                  rocjitsu::IsaFamily arch) const;
  [[nodiscard]] static bool reads_exec_implicitly(const Instruction &inst);
  [[nodiscard]] static uint8_t mask_access_halves(RegClass cls, const Instruction &inst,
                                                  const WaitDefUse &du, WaitcheckAccessKind access,
                                                  rocjitsu::IsaFamily arch, uint32_t wave_size,
                                                  const ScalarOffsetValues &m0 = {});
  [[nodiscard]] static bool only_defines_vcc_hi(const Instruction &inst, const WaitDefUse &du,
                                                rocjitsu::IsaFamily arch);
  [[nodiscard]] std::optional<RegisterRef>
  first_dependency_intersection(const PendingEvent &event, const Instruction &inst,
                                const WaitDefUse &du, WaitcheckAccessKind access,
                                rocjitsu::IsaFamily arch, const ScalarOffsetValues &m0,
                                const VgprMsbState &banks) const;
  [[nodiscard]] bool allocation_dependent_result(const Instruction &inst, const WaitDefUse &du,
                                                 const VgprMsbState &banks) const;
  void apply_implicit_xcnt_ordering(PendingState &state, const Instruction &inst,
                                    const WaitDefUse &du,
                                    std::span<const ClassifiedEvent> current_events,
                                    rocjitsu::IsaFamily arch);
  [[nodiscard]] static std::string reg_name(RegisterRef ref);
  static bool has_guarded_matrix_input(const Instruction &inst, rocjitsu::IsaFamily arch);
  std::optional<bool> guarded_load_witness(const PendingEvent &event, const Instruction &inst,
                                           uint64_t offset, rocjitsu::IsaFamily arch,
                                           std::optional<WaitRange> field = {});
  void refine_masked_count(const PendingEvent &event, const Instruction &inst, RegisterRef reg,
                           uint64_t consumer, rocjitsu::IsaFamily arch, uint32_t &count,
                           std::optional<WaitRange> field = {});
  bool refine_guarded_load_count(const PendingWaitGroup &group, rocjitsu::IsaFamily arch,
                                 CounterParityRequirement &candidate);
  void emit_diagnostic(const Instruction &inst, const PendingEvent &event, RegisterRef reg,
                       WaitcheckAccessKind access, uint32_t required_count, uint64_t section_offset,
                       uint64_t file_offset, rocjitsu::IsaFamily arch,
                       bool path_search_incomplete = false);
  void emit_sgpr_hazard_diagnostic(const Instruction &inst, const SgprHazardProducer *producer,
                                   RegisterRef reg, std::string_view depctr_field,
                                   uint64_t section_offset, uint64_t file_offset,
                                   WaitcheckAccessKind access = WaitcheckAccessKind::Use);
  void emit_async_barrier_pipe_diagnostic(const Instruction &inst,
                                          const SgprHazardProducer &barrier,
                                          bool missing_after_barrier, uint64_t section_offset,
                                          uint64_t file_offset);
  void emit_va_vdst_hazard_diagnostic(const Instruction &inst, const VaVdstHazard &hazard,
                                      RegisterRef reg, uint32_t encoded_wait,
                                      uint32_t required_wait, uint64_t section_offset,
                                      uint64_t file_offset);
  void check_va_vdst_hazard(const VaVdstHazardState &state, const Instruction &inst,
                            const WaitDefUse &du, uint64_t section_offset, uint64_t file_offset);
  uint8_t trans_operand_bytes(const Instruction &inst, RegisterRef word, bool read,
                              const VgprMsbState &banks, rocjitsu::IsaFamily arch) const;
  [[nodiscard]] std::optional<CounterParityRequirement>
  trans_result_requirement(const PendingState &state, const Instruction &consumer,
                           const WaitDefUse &du, rocjitsu::IsaFamily arch, uint64_t section_offset,
                           uint64_t file_offset, const PendingWaitGroup *omitted = nullptr,
                           bool *path_search_incomplete = nullptr);
  static bool export_issues_without_active_lanes(const Instruction &inst);
  void advance_trans_result_hazards(PendingState &state, const Instruction &inst,
                                    const WaitDefUse &du, rocjitsu::IsaFamily arch) const;
  void update_trans_exec_mask(PendingState &state, const Instruction &inst, const RegisterSet &defs,
                              bool writes_exec, bool rdna3_wave32, uint32_t allocated_sgprs) const;
  static void age_va_vdst_hazards(VaVdstHazardState &state, bool trans_seen);
  static void clear_va_vdst_hazards(VaVdstHazardState &state) { state.hazards.clear(); }

  static void set_va_vdst_hazard_for_regs(VaVdstHazardState &state, const RegisterSet &regs,
                                          bool trans_seen, const SgprHazardProducer &producer);
  void update_va_vdst_hazards(VaVdstHazardState &state, const Instruction &inst,
                              const WaitDefUse &du, std::string_view section_name,
                              uint64_t section_offset, uint64_t file_offset);
  using Reachability = std::vector<uint8_t>;
  using SharedReachability = std::shared_ptr<const Reachability>;
  template <typename Cache>
  [[nodiscard]] SharedReachability
  cache_reachability(Cache &cache, const std::vector<size_t> &roots, Reachability reachable) {
    const size_t bytes =
        reachable.size() * sizeof(Reachability::value_type) + roots.size() * sizeof(size_t);
    auto result = std::make_shared<const Reachability>(std::move(reachable));
    if (bytes <= options_.max_reachability_cache_bytes -
                     std::min(reachability_cache_bytes_, options_.max_reachability_cache_bytes)) {
      reachability_cache_bytes_ += bytes;
      cache.emplace(roots, result);
    }
    return result;
  }

  [[nodiscard]] SharedReachability reachable_blocks(const std::vector<size_t> &roots, bool forward);
  [[nodiscard]] std::vector<size_t> cfg_block_indices_containing(uint64_t section_offset) const;

  // Bounded path replay.
  // These counts belong to the replay prefix, independent of the dataflow
  // event supplied at the consumer. In particular, a later core VALU cannot
  // help a VA_VDST wait that precedes it.
  struct PathCounters {
    uint32_t age = 0;
    uint16_t store_age = 0;
    uint8_t core = 0;
    uint8_t inherited_window = 0;
    uint8_t younger_source_primaries = 0;
    uint8_t gfx10_younger_ds = 0;
    bool expert_enabled = false;
    bool source_implies_nonempty_exec = false;
    bool crossed_exec_expansion = false;
    bool trans_slot_ready = false;
    bool trans_exec_covered = false;
    bool gfx10_ds_source_active = false;
    std::bitset<128> trans_saved_exec_covered;
    std::bitset<128> saved_source_exec;
    bool operator==(const PathCounters &) const = default;
  };
  struct PathProgress : PathCounters {
    std::optional<uint8_t> core_scalar_result;
    bool operator==(const PathProgress &other) const {
      if (core_scalar_result != other.core_scalar_result) {
        return false;
      }
      const PathCounters &a = *this;
      const PathCounters &b = other;
      // Dense, padding-free counters can be compared in vector-sized chunks.
      if constexpr (sizeof(PathCounters) == 48 &&
                    std::has_unique_object_representations_v<PathCounters>) {
        return std::memcmp(&a, &b, sizeof(PathCounters)) == 0;
      }
      return a == b;
    }
  };
  void apply_path_pre_dependency_waits(const Instruction &inst, const PendingEvent &event,
                                       rocjitsu::IsaFamily arch, bool &pending,
                                       PathProgress &progress, bool expert,
                                       const WaitFields *replacement = nullptr);
  [[nodiscard]] static std::optional<int64_t> parse_operand_immediate(const Operand *op);
  std::optional<LoopParity> loop_parity();
  static ParityStep step_parity(const Instruction &inst, LoopParity pair, uint8_t pairs,
                                std::span<const uint16_t> defs,
                                const ScalarConstraints &constraints);
  void index_masked_predicates();
  std::optional<MaskedSccPredicate> masked_scc_predicate(const Instruction &compare,
                                                         std::span<const CfgInstructionView> prior);
  [[nodiscard]] std::optional<SccPredicate> scalar_scc_predicate(const Instruction &inst,
                                                                 rocjitsu::IsaFamily arch) const;
  [[nodiscard]] static bool is_scc_conditional_branch(std::string_view mnemonic);
  [[nodiscard]] static bool
  apply_scc_branch_constraint(ScalarConstraints &constraints,
                              const std::optional<SccPredicate> &predicate,
                              bool branch_condition_true);
  [[nodiscard]] static std::optional<RegClass> mask_branch_class(std::string_view mnemonic);
  struct Wave32Lanes {
    // Any participating lane must be in this set. An unknown literal mask
    // therefore starts with all lanes possible.
    uint32_t possible = UINT32_MAX;
    std::optional<uint16_t> source{};
    bool inverted = false;
    bool exact = false;

    bool operator==(const Wave32Lanes &) const = default;

    bool overlaps(const Wave32Lanes &other) const {
      return (possible & other.possible) != 0 &&
             !(source && source == other.source && inverted != other.inverted);
    }

    void include(const Wave32Lanes &other) {
      exact &= other.exact && possible == other.possible;
      possible |= other.possible;
      // Repeated issues at the same PC may write different lanes. Preserve a
      // symbolic mask only when it describes both outstanding issues.
      if (source != other.source || inverted != other.inverted) {
        source.reset();
        inverted = false;
      }
    }

    void append_key(std::string &key, char tag) const;
  };

  // Until a branch samples SCC, the result of S_AND_B32 may be unknown.
  // Afterwards it describes (EXEC_LO & sN) independently of later SCC writes.
  struct ExecIntersection {
    uint16_t sgpr;
    std::optional<bool> nonzero;
    bool operator==(const ExecIntersection &) const = default;
  };
  struct PathMasks {
    // Nonempty is weaker than full. A partially populated workgroup can start
    // with only some lanes active.
    std::optional<bool> exec;
    std::optional<bool> vcc;
    std::optional<bool> scc;
    bool vcc_is_exec = false;
    bool vcc_subset_exec = false;
    bool active_exec_overlaps_vcc = false;
    bool scc_is_exec = false;
    std::vector<ExecIntersection> intersections;
    std::bitset<128> saved_nonzero_exec;
    std::bitset<128> saved_nonzero_if_exec_empty;
    Wave32Lanes exec_lanes{};
    Wave32Lanes issue_lanes{};
    bool unchanged_issue_exec = false;
    uint64_t scalar_pending_counters = 0;
    // Sorted and unique. A path can copy these short destination lists often.
    std::vector<uint16_t> scalar_pending_sgprs;
    bool scalar_pending_exec = false;
    bool scalar_pending_vcc = false;
    bool scalar_pending_scc = false;
    bool scalar_pending_unknown = false;
    uint64_t pending_scc_write_counters = 0;
    bool has_pending_sgpr(uint16_t reg) const {
      return std::ranges::binary_search(scalar_pending_sgprs, reg);
    }
    bool operator==(const PathMasks &) const = default;
  };
  [[nodiscard]] static bool path_operand_has_pending_scalar_result(const Operand *op,
                                                                   const PathMasks &masks);
  [[nodiscard]] std::optional<uint16_t>
  signed_mask_select(std::span<const CfgInstructionView> prior, const PathMasks &masks) const;
  [[nodiscard]] static std::optional<uint32_t> path_dword(const Operand *op,
                                                          const ScalarConstraints &facts);
  [[nodiscard]] static bool low_selector(const Operand *op, uint32_t selector);
  struct ExecPartitionUpdate {
    std::optional<uint16_t> nonzero_if_empty = std::nullopt;
    bool restores_exec = false;
  };

  // These instructions can change EXEC or the registers holding a saved mask.
  [[nodiscard]] static bool is_unknown_mask_transfer(std::string_view name) {
    return name.starts_with("s_call") || name.starts_with("s_swappc") ||
           name.starts_with("s_setpc") || name.starts_with("s_set_pc") ||
           name.starts_with("s_rfe") || name.starts_with("s_movrel");
  }

  // Track a mask that must be nonzero whenever EXEC_LO is empty. No
  // specific lane, full-wave dispatch or value of the other mask is assumed.
  template <size_t N, typename Available>
  static ExecPartitionUpdate
  exec_partition_update(const Instruction &inst, bool active, const std::bitset<N> &saved,
                        const std::bitset<N> &conditional, Available available) {
    const auto name = inst.mnemonic();
    if (name != "s_xor_b32" && name != "s_andn2_saveexec_b32" && name != "s_andn2_b32" &&
        name != "s_or_b32" && name != "s_or_saveexec_b32") {
      return {};
    }
    const auto index = [&](const Operand *operand) -> std::optional<uint16_t> {
      const auto reg = operand ? operand->to_register_ref() : std::nullopt;
      if (reg && reg->cls == RegClass::SGPR && reg->width == 1 && reg->index < N &&
          available(*reg)) {
        return reg->index;
      }
      return std::nullopt;
    };
    const auto *dst = inst.dst_operand(0);
    const auto *a = inst.src_operand(0);
    const auto *b = inst.src_operand(1);
    const auto exec = [](const Operand *op) {
      return low_selector(op, amdgpu::kExecSelectorFirst);
    };
    if (name == "s_andn2_b32") {
      // If E was active and E & ~B is empty, B removed every active lane.
      return {active && exec(dst) && exec(a) ? index(b) : std::nullopt};
    }
    const bool save_or = name == "s_or_saveexec_b32";
    const bool explicit_mask = name == "s_xor_b32" || name == "s_or_b32";
    if (explicit_mask && !exec(a) && !exec(b)) {
      return {};
    }
    const auto mask = index(explicit_mask && exec(a) ? b : a);
    if (name == "s_xor_b32" && exec(dst)) {
      // An empty XOR result means the other mask equaled the old EXEC.
      return {active ? mask : std::nullopt};
    }
    const bool covers_empty = mask && (saved.test(*mask) || conditional.test(*mask));
    if (save_or || name == "s_or_b32") {
      // OR_SAVEEXEC reads its input before replacing the explicit destination
      // with the old EXEC, even when both operands name the same SGPR.
      const bool writes_mask = save_or ? index(dst).has_value() : exec(dst);
      return {.restores_exec = writes_mask && (active || covers_empty)};
    }
    // XOR with E leaves the mask unchanged if E is empty. ANDN2_SAVEEXEC
    // writes D = E, E' = A & ~E. Both outputs can be zero only if E = A = 0.
    return {covers_empty ? index(dst) : std::nullopt};
  }

  bool guarded_tensor_drain(uint64_t producer, uint64_t consumer,
                            std::span<const size_t> consumers);
  bool prove_tensor_drain(uint64_t consumer, std::optional<uint64_t> producer) const;
  std::unordered_map<uint64_t, bool> tensor_drain_cache_;
  static void update_path_scalar_results(PathMasks &masks, const CfgInstructionView &view);
  void update_path_masks(PathMasks &masks, const CfgInstructionView &view,
                         const ScalarConstraints &facts, bool track_exec_source,
                         bool writes_only_sgpr, bool track_saved_exec, bool track_rdna1_ds_result,
                         uint32_t allocated_sgprs) const;
  static void update_trans_overwrite_mask(PathProgress &progress, const CfgInstructionView &view,
                                          const PathMasks &masks,
                                          std::span<const uint16_t> scalar_defs,
                                          uint32_t allocated_sgprs);
  struct LaneOperand {
    uint16_t index;
    WaitcheckAccessKind access;
    bool first_lane = false;
    std::array<std::optional<uint16_t>, 2> selector_sgprs{};
    auto operator<=>(const LaneOperand &) const = default;
  };
  static const Operand *single_lane_selector(const Instruction &inst);
  static bool has_cross_lane_access(const Instruction &inst, const amdgpu::RegisterModifiers &m);
  bool has_gfx11_exec_masked_result(const PendingEvent &event) const;
  std::optional<LaneOperand> guarded_lane_operand(const PendingEvent &event,
                                                  const Instruction &inst, RegisterRef reg,
                                                  WaitcheckAccessKind access,
                                                  rocjitsu::IsaFamily arch) const;
  std::optional<bool> physical_lane_witness(const Instruction &inst, LaneOperand operand,
                                            const PathMasks &masks, const ScalarConstraints &facts,
                                            rocjitsu::IsaFamily arch,
                                            bool include_unwritten_lanes = false) const;
  [[nodiscard]] std::optional<bool> has_cfg_path_with_event_pending(
      const PendingEvent &event, uint64_t consumer_offset, rocjitsu::IsaFamily arch,
      bool before_target = false, bool requires_active_lane = false, uint32_t minimum_younger = 0,
      std::optional<WaitRange> weakened = {}, std::optional<LaneOperand> lane_operand = {},
      bool scalar_full_drains_only = false, bool track_younger_predicates = false,
      std::optional<MaskedSccPredicate> masked_guard = {}, std::optional<LoopParity> parity = {},
      std::optional<WaitcheckAccessKind> query_access = {},
      std::optional<unsigned> source_lookback = {});
  [[nodiscard]] static bool is_exec_masked_lane_access(const Instruction &consumer,
                                                       RegisterRef reg);
  [[nodiscard]] bool access_requires_active_lane(const Instruction &consumer,
                                                 RegisterRef reg) const;
  bool cdna5_guarded_va_drain(const PendingEvent &event, const Instruction &consumer,
                              RegisterRef reg, rocjitsu::IsaFamily arch);
  bool consumer_exec_proves_flat_wait(const PendingEvent &event, const Instruction &consumer,
                                      rocjitsu::IsaFamily arch) const;
  [[nodiscard]] bool tracks_short_trans_overwrite(const PendingEvent &event,
                                                  const Instruction &consumer, RegisterRef reg,
                                                  WaitcheckAccessKind access,
                                                  rocjitsu::IsaFamily arch) const;
  /// @brief Whether a CFG candidate is reported, and whether its path search was conclusive.
  enum class CfgDiagnosticDecision : uint8_t { Suppress, Report, ReportIncompleteSearch };
  [[nodiscard]] CfgDiagnosticDecision
  cfg_diagnostic_decision(const PendingEvent &event, const Instruction &consumer, RegisterRef reg,
                          WaitcheckAccessKind access, uint64_t consumer_offset,
                          rocjitsu::IsaFamily arch);
  [[nodiscard]] bool event_can_reach_wait(const PendingEvent &event, uint64_t wait_offset,
                                          rocjitsu::IsaFamily arch);

  [[nodiscard]] static bool instruction_uses_special(const Instruction &inst, RegisterRef ref);
  [[nodiscard]] static bool instruction_defines_special(const Instruction &inst, RegisterRef ref);
  bool relative_load_disjoint_on_incoming_edges(const PendingEvent &event,
                                                const Instruction &consumer,
                                                rocjitsu::IsaFamily arch);

  // Track one arbitrary issuing lane. A bitwise full-width operation applies
  // to either half of a wave64. Any partial SGPR write invalidates its pair.
  struct LaneFacts {
    static constexpr unsigned exec = 128;
    std::array<std::optional<bool>, exec + 1> bits{};
    unsigned younger_issues = 0; // Guaranteed DS credits or issued vector instructions.
    bool operator==(const LaneFacts &) const = default;
    void join(const LaneFacts &other) {
      younger_issues = std::min(younger_issues, other.younger_issues);
      for (size_t i = 0; i != bits.size(); ++i) {
        if (bits[i] != other.bits[i]) {
          bits[i].reset();
        }
      }
    }
  };
  std::optional<unsigned> lane_mask_register(const Operand &operand) const;
  void update_lane_facts(LaneFacts &state, const Instruction &inst, const WaitDefUse &du);
  struct LanePosition {
    size_t block;
    size_t index;
    auto operator<=>(const LanePosition &) const = default;
  };
  bool excluded_copy_lanes(LanePosition start, LanePosition stop, LaneFacts initial,
                           std::optional<LanePosition> capture, unsigned saved,
                           const std::set<size_t> &reachable, rocjitsu::IsaFamily arch,
                           unsigned &budget);
  static std::optional<bool> exec_branch_nonzero(const BasicBlock &pred, uint64_t dest);
  bool gfx11_flat_credit(const Instruction &inst) const;

  // Starting from issue lets all consumers reuse one bounded walk.
  struct Gfx11PendingResults {
    // FLAT is pending through the last recorded location in each block.
    std::unordered_map<size_t, uint64_t> last_flat;
    // A change of EXEC can invalidate a gap inferred from a masked read.
    // Record individual locations, including all contexts sharing the code.
    std::unordered_set<uint64_t> masked_trans;
  };
  std::optional<Gfx11PendingResults> gfx11_pending_results(const PendingEvent &event,
                                                           rocjitsu::IsaFamily arch);
  // An applicable retirement search returns nullopt if it cannot finish.
  std::optional<bool> gfx11_result_retired(const PendingEvent &event, uint64_t offset,
                                           rocjitsu::IsaFamily arch);
  bool scratch_access_excludes_flat_result(const PendingEvent &event, const Instruction &consumer,
                                           rocjitsu::IsaFamily arch);
  template <typename Visitor>
  void visit_dependencies(const PendingState &state, const Instruction &inst, const WaitDefUse &du,
                          std::span<const ClassifiedEvent> current_events, rocjitsu::IsaFamily arch,
                          Visitor &&visit) {
    const bool single_access = arch == rocjitsu::IsaFamily::Cdna5 && is_vmem_atomic(inst);
    const RegisterSet accessed = du.uses | du.defs;
    for (const auto &events : state.pending.all()) {
      if (events.empty()) {
        continue;
      }
      // VA_VDST protects only vector sources and results.
      // Ordinary VALU-to-VALU and TRANS-to-TRANS hazards are interlocked.
      // Only a short CDNA5 TRANS can conflict with an ordinary VALU. Its
      // summary age never exceeds the age of any pending TRANS request.
      const bool va_vdst = events.front().counter == WaitCounterKind::VaVdst;
      const bool trans_only = va_vdst && (inst.flags() & VALU);
      if ((trans_only &&
           (arch != rocjitsu::IsaFamily::Cdna5 || inst.is_transcendental() ||
            !counter_has_event_kind(state, WaitCounterKind::VaVdst, WaitEventKind::ValuTrans))) ||
          (va_vdst && (accessed.vector_only().none() || dsdir_wait_va_vdst(inst)))) {
        continue;
      }
      for (const PendingEvent &event : events) {
        if ((trans_only && !is_short_cdna5_trans_event(event, arch)) ||
            !checks_scalar_source(event.kind, inst)) {
          continue;
        }
        const auto &operands = event.operands();
        std::optional<RegisterRef> reg;
        WaitcheckAccessKind access = WaitcheckAccessKind::Use;
        // An earlier value or a later synchronous write does not make a pending
        // physical destination ready. Keep both RAW and WAW dependencies until
        // an explicit wait or a qualified ordering rule retires the event.
        const bool check_regs = event.regs.may_overlap(accessed);
        if (check_regs && event.check_uses) {
          reg = first_dependency_intersection(event, inst, du, WaitcheckAccessKind::Use, arch,
                                              state.m0, state.vgpr_msb);
        }
        if (check_regs && !reg && event.check_defs) {
          reg = first_dependency_intersection(event, inst, du, WaitcheckAccessKind::Def, arch,
                                              state.m0, state.vgpr_msb);
          access = WaitcheckAccessKind::Def;
        }
        // If a conditional overlap actually occurs, the VMEM result is ordered.
        // Keep the older event for later operands when that overlap was only
        // possible. Unresolved FLAT results may instead come from LDS.
        if (reg && access == WaitcheckAccessKind::Def && event.counter == WaitCounterKind::X &&
            is_xcnt_vmem_event(event) &&
            (!state.vgpr_msb.known || source_allocation_may_change_ ||
             has_multiple_vgpr_allocations() || operands.guaranteed_replay_sources ||
             inst.mnemonic().ends_with("_load_block")) &&
            !inst.mnemonic().starts_with("flat_") &&
            std::ranges::any_of(current_events, [](const ClassifiedEvent &e) {
              return e.counter == WaitCounterKind::X && is_xcnt_vmem_kind(e.kind);
            })) {
          reg.reset();
        }
        if (reg) {
          ensure_cfg_path_filter();
        }
        if (reg && guarded_lane_operand(event, inst, *reg, access, arch)) {
          // A tuple can overlap a routed source, an ordinary source and the
          // destination in different lanes. Proving the first one disjoint
          // does not discharge the other physical operands of this event.
          const auto count = dependency_required_count(state, event, arch).value();
          event.regs.get().for_each([&](RegisterRef part) {
            if (part.cls != RegClass::VGPR) {
              return;
            }
            for (const auto kind : {WaitcheckAccessKind::Use, WaitcheckAccessKind::Def}) {
              const bool read = kind == WaitcheckAccessKind::Use;
              if (read ? !event.check_uses || !du.uses.contains(part)
                       : !event.check_defs || !du.defs.contains(part) ||
                             ordered_waw(event, current_events, arch)) {
                continue;
              }
              if (operands.partial_reg == part &&
                  !(operands.partial_reg_mask &
                    instruction_register_mask(inst, part, kind, state.vgpr_msb, arch))) {
                continue;
              }
              if (read && inst.mnemonic().starts_with("v_writelane") && du.defs.contains(part)) {
                continue;
              }
              visit(event, part, kind, count);
            }
          });
          continue;
        }
        if (reg && reg->cls == RegClass::VGPR && state.m0.count == 0 &&
            event.counter == WaitCounterKind::Load && inst.mnemonic().starts_with("v_movrel") &&
            relative_load_disjoint_on_incoming_edges(event, inst, arch)) {
          continue;
        }
        if (!reg && operands.special_reg) {
          if (event.check_uses && instruction_uses_special(inst, *operands.special_reg)) {
            reg = operands.special_reg;
            access = WaitcheckAccessKind::Use;
          } else if (event.check_defs &&
                     (du.defs.contains(*operands.special_reg) ||
                      instruction_defines_special(inst, *operands.special_reg))) {
            reg = operands.special_reg;
            access = WaitcheckAccessKind::Def;
          }
        }
        // VMEM atomics must execute once across a page fault. A run of RMWs
        // is replay-safe after its first drain; an intervening non-atomic
        // translation can introduce a new replay point. Source-level volatile
        // loads and atomic stores have no unique ordinary load/store encoding.
        if (!reg && single_access && event.counter == WaitCounterKind::X && !event.vmem_atomic) {
          reg = RegisterRef{RegClass::PC, 0, 1};
          access = WaitcheckAccessKind::MemoryOrder;
        }
        if (!reg && event.check_memory_order) {
          if (event.counter == WaitCounterKind::Async) {
            ensure_cfg_path_filter();
          }
          const bool is_consumer =
              event.counter == WaitCounterKind::Async || event.counter == WaitCounterKind::Tensor
                  ? is_lds_transfer_consumer(event, inst, state.exec_empty)
                  : is_memory_ordering_consumer(inst.mnemonic());
          if (is_consumer) {
            reg = RegisterRef{RegClass::PC, 0, 1};
            access = WaitcheckAccessKind::MemoryOrder;
          }
        }
        if (!reg && event.check_program_end && is_program_end(inst.mnemonic())) {
          reg = RegisterRef{RegClass::PC, 0, 1};
          access = WaitcheckAccessKind::ProgramEnd;
        }
        if (!reg) {
          continue;
        }
        // Writelane's destination input preserves the other lanes for whole-
        // register dataflow; it is not a hardware read. A pending definition
        // overlapping this destination conflicts with the selected lane write.
        if (access == WaitcheckAccessKind::Use && event.check_defs &&
            inst.mnemonic() == "v_writelane_b32" && du.defs.contains(*reg)) {
          access = WaitcheckAccessKind::Def;
        }
        // The HSA argument segment is immutable throughout dispatch. Two loads
        // writing identical bytes into the same dwords can finish in either order.
        // Both results remain outstanding for reads and other overwrites.
        if (access == WaitcheckAccessKind::Def && event.counter == WaitCounterKind::Ds &&
            event.kind == WaitEventKind::Smem && repeats_kernarg_read(event.section_offset, inst)) {
          continue;
        }
        if (access == WaitcheckAccessKind::Def &&
            !(event.counter == WaitCounterKind::Load &&
              inst.mnemonic().find("atomic") != std::string_view::npos) &&
            ordered_waw(event, current_events, arch)) {
          continue;
        }

        const auto required_count = dependency_required_count(state, event, arch).value();
        visit(event, *reg, access, required_count);
      }
    }

    if (!writes_exec_mask(inst)) {
      return;
    }

    for (const auto &events : state.pending.all()) {
      for (const PendingEvent &event : events) {
        if (!event.check_exec_defs || !checks_scalar_source(event.kind, inst)) {
          continue;
        }
        const auto required_count = dependency_required_count(state, event, arch).value();
        visit(event, RegisterRef{RegClass::EXEC, 0, 1}, WaitcheckAccessKind::Def, required_count);
      }
    }
  }

  // Final machine code lacks LLVM's alias scopes for independently pipelined
  // LDS buffers. Diagnose a direct load only with an overlapping byte range
  // for one active lane. These facts never cross a block or EXEC change.
  struct LdsDmaLane {
    std::unordered_map<uint16_t, uint32_t> vgprs;
    std::unordered_map<uint64_t, ByteInterval> destinations;

    [[nodiscard]] std::optional<ByteInterval> ds_access(const Instruction &inst,
                                                        uint32_t lds_bytes) const {
      if (inst.amdgpu_memory_addressing() != amdgpu::MemoryAddressing::Lds ||
          !inst.raw_encoding()) {
        return std::nullopt;
      }
      // These indexed DS operations use VGPR[ADDR] + {OFFSET1, OFFSET0}.
      // Paired, transposed and lane-permutation forms have different addressing.
      using amdgpu::Operation;
      switch (inst.amdgpu_operation()) {
      case Operation::DS_READ_B32:
      case Operation::DS_READ_B64:
      case Operation::DS_READ_B96:
      case Operation::DS_READ_B128:
      case Operation::DS_WRITE_B32:
      case Operation::DS_WRITE_B64:
      case Operation::DS_WRITE_B96:
      case Operation::DS_WRITE_B128: {
        const auto addr = inst.src_operand(0)->to_register_ref();
        const auto base = addr ? vgprs.find(addr->index) : vgprs.end();
        if (base != vgprs.end()) {
          // The VGPR and instruction offset form a 32-bit address before the LDS bounds check.
          const uint32_t address = base->second + (inst.raw_encoding()[0] & 0xffffu);
          return ByteInterval::within(address, inst.dst_operand(0)->size_bits() / 8, lds_bytes);
        }
        return std::nullopt;
      }
      default:
        return std::nullopt;
      }
    }
  };
  std::optional<LdsDmaLane> lds_dma_lane_;
  void check_lds_dma(const PendingState &state, const Instruction &inst, const WaitDefUse &du,
                     uint64_t section_offset, uint64_t file_offset, rocjitsu::IsaFamily arch);
  void check_dependencies(const PendingState &state, const Instruction &inst, const WaitDefUse &du,
                          std::span<const ClassifiedEvent> current_events, uint64_t section_offset,
                          uint64_t file_offset, rocjitsu::IsaFamily arch);
  [[nodiscard]] static RegisterSet
  registers_for_event(const Instruction &inst, const WaitDefUse &du, ClassifiedEvent classification,
                      const VgprMsbState &state, rocjitsu::IsaFamily arch);
  [[nodiscard]] static RegisterSet store_data_registers(const Instruction &inst,
                                                        const VgprMsbState &state,
                                                        rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool writes_exec_mask(const Instruction &inst);
  [[nodiscard]] static uint16_t sgpr_pair(RegisterRef ref) {
    return static_cast<uint16_t>((ref.index >> 1u) & 0x3fu);
  }

  static void track_sgpr_uses(SgprHazardState &state, const RegisterSet &uses);
  [[nodiscard]] static bool operand_is_vcc(const Operand *op);
  [[nodiscard]] static bool instruction_uses_vcc_explicit(const Instruction &inst);
  [[nodiscard]] static bool instruction_defines_vcc_explicit(const Instruction &inst);
  [[nodiscard]] static bool has_sgpr_def(const RegisterSet &defs);
  [[nodiscard]] static bool instruction_uses_vcc_implicit(const Instruction &inst);
  [[nodiscard]] static bool instruction_defines_vcc_implicit(const Instruction &inst,
                                                             const WaitDefUse &du);
  [[nodiscard]] static bool instruction_uses_vcc(const Instruction &inst);
  [[nodiscard]] static bool instruction_defines_vcc(const Instruction &inst, const WaitDefUse &du) {
    return du.defs.contains({RegClass::VCC, 0, 1}) || instruction_defines_vcc_explicit(inst) ||
           instruction_defines_vcc_implicit(inst, du);
  }

  static void set_sgpr_hazard(SgprHazardState &state, RegisterRef ref, bool is_valu,
                              const SgprHazardProducer &producer);
  static void set_vcc_hazard(SgprHazardState &state, bool is_valu,
                             const SgprHazardProducer &producer);
  [[nodiscard]] static std::optional<uint16_t>
  first_sgpr_hazard_lane(const std::bitset<128> &hazards);
  static bool branches_directly_to_program_end(const Instruction &inst);
  void check_sgpr_control_transfer_hazards(const SgprHazardState &state, const Instruction &inst,
                                           uint64_t section_offset, uint64_t file_offset);
  void check_sgpr_hazard_uses(const SgprHazardState &state, const Instruction &inst,
                              const RegisterSet &uses, bool is_valu, uint64_t section_offset,
                              uint64_t file_offset);
  void check_vcc_hazard_use(const SgprHazardState &state, const Instruction &inst, bool is_valu,
                            uint64_t section_offset, uint64_t file_offset);
  void update_sgpr_hazards(SgprHazardState &state, const Instruction &inst, const WaitDefUse &du,
                           std::string_view section_name, uint64_t section_offset,
                           uint64_t file_offset, bool emit_diagnostics);
  static std::optional<int> vopd_source_begin(const Instruction &inst, RegisterRef dst,
                                              std::string_view op, int arity);
  static std::optional<WaitCounterKind> scalar_aperture(const Instruction &inst);
  std::optional<WaitCounterKind> saved_aperture(const BasicBlock *start, const Instruction *before,
                                                uint16_t sgpr, rocjitsu::IsaFamily arch);
  bool flat_excludes_shared_lanes(const Instruction &load, RegisterRef high,
                                  rocjitsu::IsaFamily arch);
  std::optional<WaitCounterKind> flat_result_counter(const Instruction &load,
                                                     rocjitsu::IsaFamily arch);

  // A wave32 scratch pointer has a private aperture prefix and zero lane bits
  // in [56:52]. Adding a 32-bit byte offset and a lane number in [56:52]
  // cannot carry into [63:58], even when the low 52 bits of the base are full.
  enum class ScratchWord { FlatHigh, Address, BaseHigh, OffsetHigh, LaneIndex };

  // One bit per physical dword whose value is a subset of the EXEC at the
  // scratch-offset writer. Joint predecessors retain only facts true on both.
  using ScratchMaskFacts = std::bitset<129>;
  static constexpr size_t scratch_exec_bit = 128;
  static ScratchMaskFacts transfer_scratch_masks(const Instruction &inst, ScratchMaskFacts facts,
                                                 const WaitDefUse &du);
  bool cdna5_prologue_word(const Instruction &use, RegisterRef high, bool address);
  struct ScratchCallEffect {
    ScratchMaskFacts clobber;
    bool preserves_word = false;
  };
  ScratchCallEffect cdna5_scratch_callee(const BasicBlock::CallEdge &edge, RegisterRef word);
  ScratchCallEffect cdna5_scratch_call(const BasicBlock &caller, const Instruction &inst,
                                       RegisterRef word);
  bool cdna5_covered_scratch_word(const Instruction &use, RegisterRef word, ScratchWord goal);
  bool cdna5_scratch_definition(const Instruction &inst, RegisterRef word, ScratchWord goal,
                                unsigned &budget);
  bool cdna5_scratch_word(const Instruction &use, RegisterRef word, ScratchWord goal,
                          unsigned &budget);
  bool cdna5_disjoint_flat_read(const Instruction &load, const Instruction &use,
                                const std::unordered_set<const BasicBlock *> &region);
  bool cdna5_multiple_scratch_addresses(const Instruction &use, RegisterRef high);
  bool cdna5_flat_uses_scratch(const Instruction &inst, const PendingState &state);
  using PrivateWords = std::unordered_map<uint16_t, uint64_t>;
  bool update_private_words(PrivateWords &words, PendingState &state, const Instruction &inst,
                            const WaitDefUse &du) const;
  bool track_private_words_ = false;
  ProducerText producer_text(const Instruction &inst, bool lds_offsets = false) const;
  void add_event(PendingState &state, ClassifiedEvent classification, const Instruction &inst,
                 const WaitDefUse &du, std::string_view section_name, uint64_t section_offset,
                 uint64_t file_offset, const ProducerText &text, rocjitsu::IsaFamily arch,
                 bool record_stats, bool private_store);
  static void materialize_event(std::vector<PendingEvent> &pending, PendingEvent event);
  struct InstructionEffects {
    const Instruction *instruction;
    VgprMsbState banks;
    bool expert;
    std::vector<ClassifiedEvent> events;
    WaitDefUse registers;

    InstructionEffects(const Analyzer &analyzer, const PendingState &state, const Instruction &inst,
                       rocjitsu::IsaFamily arch, bool inspect_sources = true)
        : instruction(&inst), banks(state.vgpr_msb), expert(expert_waits_enabled(state)),
          events(analyzer.issued_events(inst, state, arch)),
          registers(analyzer.inst_def_use_for_waitcheck(
              inst, banks, arch, analyzer.wavefront_size_, state.m0, state.gpr_index,
              inspect_sources || !events.empty() ? SourceAccess::All : SourceAccess::Unused)) {}
  };
  std::vector<std::optional<InstructionEffects>> staged_effects_;
  void analyze_instruction(PendingState &state, const Instruction &inst,
                           std::string_view section_name, uint64_t section_offset,
                           uint64_t file_offset, rocjitsu::IsaFamily arch, bool emit_diagnostics,
                           const DependencyObserver *observe = nullptr,
                           const InstructionEffects *effects = nullptr,
                           PrivateWords *words = nullptr);
  void set_analysis_error(std::string_view section_name, uint64_t section_offset,
                          std::string_view error);
  struct SharedParity {
    bool checked = false;
    bool cannot_relax = false;
    bool exact = false;
    bool too_weak = false;
    bool incomplete = false;
    std::optional<WaitcheckCounterUnderaccountingDiagnostic> partial_policy;
    std::optional<WaitcheckCounterUnderaccountingDiagnostic> diagnostic;
  };
  std::map<std::tuple<uint64_t, WaitCounterKind, uint32_t>, SharedParity> shared_parity_;
  bool defer_shared_parity_finalization_ = false;
  std::string after_wait_section_;
  WaitcheckReport &report_;
  WaitcheckOptions options_;
  std::unique_ptr<Decoder> decoder_;
  bool track_sgpr_offsets_ = true;
  bool track_gpr_index_ = false;
  bool legacy_sgpr_aliases_ = false;
  rj_code_target_id_t target_ = ROCJITSU_CODE_TARGET_INVALID;
  bool setreg_vgpr_msb_fixup_ = false;
  bool tracks_d16_halves_ = false;
  // Borrowed from the current linear analysis for on-demand parity lookahead.
  std::span<const uint32_t> stream_words_;
  // Intern the exceptional source sets instead of adding another full
  // RegisterSet to every pending event.
  std::vector<RegisterSet> guaranteed_replay_sources_;
  const WaitcheckKernelInfo *current_kernel_ = nullptr;
  uint32_t wavefront_size_ = 64;
  using DiagnosticKey = std::tuple<uint64_t, uint64_t, uint32_t, uint16_t, uint8_t, RegClass,
                                   WaitCounterKind, WaitcheckAccessKind, bool>;
  std::set<DiagnosticKey> instruction_diagnostic_keys_;
  std::set<DiagnosticKey> shared_diagnostic_keys_;
  std::set<std::tuple<std::string, WaitCounterKind, uint64_t, uint64_t, uint64_t, uint32_t,
                      uint32_t, bool>>
      counter_underaccounting_keys_;
  std::span<const uint8_t> image_;
  const ImageMetadata &metadata_;
  bool cfg_has_unknown_successor_ = false;
  bool rdna1_saved_exec_enabled_ = false;
  std::unordered_map<const Instruction *, const Instruction *> nonnull_pc_guards_;
  std::vector<uint16_t> path_scalar_defs_;
  std::unordered_map<const Instruction *, MaskedSccPredicate> masked_predicates_;
  std::optional<MaskedSccPredicate> repeated_masked_predicate_;
  bool indexed_masked_predicates_ = false;
  bool indexed_loop_parity_ = false;
  std::optional<LoopParity> loop_parity_;
  std::set<uint16_t> path_mask_inputs_;
  std::optional<std::set<uint16_t>> rdna1_scalar_results_;
  std::vector<uint64_t> cfg_ds_wait_offsets_;
  bool cfg_has_scratch_zero_exit_ = false;
  bool cfg_can_resolve_scratch_relative_ = false;
  std::set<uint16_t> path_exec_inputs_;
  std::unordered_set<uint64_t> exec_masked_results_;
  bool cfg_has_mask_branches_ = false;
  bool cfg_has_constant_scc_ = false;
  /// @brief Counter mask that can carry scalar or SCC results on the analyzed target.
  ///
  /// @details Code the path search cannot follow, such as an unresolved call,
  /// can leave scalar or SCC results pending only on this counter (LGKM on
  /// legacy targets, KM on split-counter targets). A wait that zeroes it
  /// retires those results.
  uint64_t cfg_scalar_result_counters_ = UINT64_MAX;
  bool cfg_has_exec_guards_ = false;
  bool cfg_has_salu_exec_write_ = false;
  std::bitset<128> source_save_destinations_;
  bool source_allocation_may_change_ = false;
  bool wmma_arb_stall_may_be_disabled_ = false;
  bool cfg_has_saved_source_exec_ = false;
  std::bitset<128> valu_source_mask_writes_;
  bool cfg_has_scalar_prefetch_ = false;
  bool cfg_has_repeated_exec_filter_ = false;
  std::unordered_set<uint64_t> wave64_guarded_loads_;
  std::vector<std::tuple<size_t, uint64_t, SccPredicate>> path_predicates_;
  std::unordered_map<uint64_t, PathQueryStart> path_query_starts_;
  struct PathWaitFacts {
    uint64_t unordered = 0;
    uint64_t flat_load_routes = 0;
    uint64_t flat_store_routes = 0;
  };
  std::unordered_map<const Instruction *, PathWaitFacts> path_wait_facts_;
  std::map<ResolvedCfgWait, WaitFields> relative_cfg_waits_;
  std::map<ResolvedCfgWait, ScalarOffsetValues> relative_cfg_m0_;
  std::map<ResolvedCfgWait, GprIndexState> indexed_cfg_;
  std::unordered_map<const Instruction *, uint8_t> index_limits_;
  std::map<std::tuple<const Instruction *, uint16_t, ScratchWord>, bool> scratch_writer_cache_;
  std::map<std::tuple<const BasicBlock *, uint16_t, uint16_t>, ScratchCallEffect>
      scratch_callee_cache_;
  std::map<std::tuple<const Instruction *, uint16_t, bool>, bool> scratch_prologue_cache_;
  std::unordered_map<const Instruction *, bool> private_flat_addresses_;
  std::unordered_map<const Instruction *, std::optional<WaitCounterKind>> flat_result_counters_;
  std::map<std::pair<const BasicBlock *, uint16_t>, WaitCounterKind> scalar_apertures_;
  bool has_scalar_aperture_ = false;
  bool check_aperture_guards_ = false;
  std::unordered_set<const BasicBlock *> private_proof_roots_;
  // One completed, conflict-free continuation of a strict parity check.
  struct StrictWaitTail {
    PendingState at_exit;
    size_t block;
    WaitCounterKind counter;
    bool prefetch_companion;
    size_t steps;
  };
  std::unique_ptr<StrictWaitTail> strict_wait_tail_;
  // Borrows the converged graph only during the CFG diagnostic pass.
  std::function<void()> deferred_path_filter_;
  std::vector<CfgBlockView> cfg_views_;
  std::map<std::tuple<uint64_t, size_t, uint64_t>, bool> copy_lane_cache_;
  std::unordered_map<uint64_t, std::optional<Gfx11PendingResults>> gfx11_pending_cache_;
  std::optional<size_t> current_cfg_view_index_;
  std::span<const PendingState> cfg_inputs_;
  std::span<const PendingState> cfg_outputs_;
  bool relative_entry_proven_ = false;
  std::optional<uint64_t> current_function_entry_;
  std::optional<uint16_t> current_call_return_sreg_;
  std::map<std::tuple<uint64_t, uint64_t, WaitCounterKind, bool, bool, uint32_t,
                      std::optional<WaitRange>, std::optional<LaneOperand>, bool, bool,
                      std::optional<MaskedSccPredicate>, std::optional<LoopParity>, WaitEventKind,
                      bool, uint8_t, bool, uint16_t, bool, std::optional<unsigned>>,
           std::optional<bool>>
      feasible_path_cache_;
  // Keep the latest bound per producer only while diagnosing this block.
  struct PendingRange {
    decltype(feasible_path_cache_)::key_type query;
    PendingEvent event;
    bool trans_valu_consumer;
    size_t end;
  };
  std::unordered_map<uint64_t, PendingRange> pending_ranges_;
  struct ReplayPrefix;
  std::shared_ptr<const ReplayPrefix> replay_prefix_;
  std::map<std::vector<size_t>, SharedReachability> reverse_reachability_cache_;
  std::map<std::vector<size_t>, SharedReachability> forward_reachability_cache_;
  size_t reachability_cache_bytes_ = 0;
  std::vector<size_t> cfg_component_;
  std::vector<size_t> dominator_preorder_;
  std::vector<size_t> dominator_subtree_end_;
};

} // namespace rocjitsu::waitcheck_detail
