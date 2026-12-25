// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/waitcheck/analyzer.h"

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/partial_trans.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand_types.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_lane.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <charconv>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <memory_resource>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu::waitcheck_detail {

void Analyzer::apply_path_pre_dependency_waits(const Instruction &inst, const PendingEvent &event,
                                               rocjitsu::IsaFamily arch, bool &pending,
                                               PathProgress &progress, bool expert,
                                               const WaitFields *replacement) {
  // Most path instructions cannot retire an event. Avoid constructing and
  // copying a full pending state merely to apply an identity transition.
  const auto wait_vm_vsrc = dsdir_wait_vm_vsrc(inst);
  if (!replacement && !inst.is_waitcnt() && !releases_gfx10_scalar_sources(inst, arch) &&
      !vinterp_wait_exp(inst) && (!wait_vm_vsrc || *wait_vm_vsrc != 0)) {
    return;
  }

  PendingEvent path_event = event;
  const auto ordering = path_wait_facts_.find(&inst);
  const bool ordered =
      ordering != path_wait_facts_.end() &&
      !(ordering->second.unordered & (uint64_t{1} << counter_index(event.counter)));
  path_event.min_younger =
      is_completion_counter(event.counter) || expert || ordered ? progress.age : 0;
  path_event.min_younger_core = progress.core;
  if (inherits_wmma_window(event.kind)) {
    path_event.wmma_wait_states = progress.inherited_window;
  }
  path_event.younger_source_primaries = progress.younger_source_primaries;
  PendingState state;
  path_event.min_younger_primary = progress.store_age;
  // Replay has no lower bound for this path's FLAT LDS progress.
  path_event.min_younger_ds = 0;
  state.pending[counter_index(event.counter)].push_back(path_event);
  if ((event.counter == WaitCounterKind::VmVsrc || event.counter == WaitCounterKind::X) &&
      ordering != path_wait_facts_.end() &&
      (event.kind == WaitEventKind::FlatLoad || event.kind == WaitEventKind::FlatStore)) {
    const uint64_t routes = event.kind == WaitEventKind::FlatLoad
                                ? ordering->second.flat_load_routes
                                : ordering->second.flat_store_routes;
    for (const auto counter :
         {WaitCounterKind::Load, WaitCounterKind::Store, WaitCounterKind::Ds}) {
      const auto index = counter_index(counter);
      if (routes & (uint64_t{1} << index)) {
        state.pending_event_ages[index].values[static_cast<size_t>(event.kind)] = 0;
      }
    }
  }

  if (replacement) {
    (void)apply_wait_fields(state, *replacement, arch);
  } else if (inst.is_waitcnt()) {
    (void)apply_waitcnt(state, inst, arch);
  } else {
    (void)apply_embedded_waitcnt(state, inst, arch);
  }

  auto &events = state.pending[counter_index(event.counter)];
  auto found = find_event(events, path_event);
  if (found == events.end()) {
    pending = false;
    progress.age = 0;
    progress.store_age = 0;
    progress.core = 0;
    progress.inherited_window = 0;
    return;
  }
  progress.age = found->min_younger;
  progress.younger_source_primaries = found->younger_source_primaries;
}

std::optional<int64_t> Analyzer::parse_operand_immediate(const Operand *op) {
  if (op == nullptr || op->to_register_ref()) {
    return std::nullopt;
  }

  std::string name = op->name();
  int base = 10;
  std::string_view text(name);
  if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
    text.remove_prefix(2);
    base = 16;
  }
  int64_t value = 0;
  auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (ec != std::errc{} || ptr != text.data() + text.size()) {
    return std::nullopt;
  }
  return value;
}

// A saved trip count and its decreasing copy can select opposite matrix
// epilogues. Track their low bits only if a kernel both copies the count
// and tests the saved low bit. One pair bounds the search to four states.
std::optional<LoopParity> Analyzer::loop_parity() {
  if (indexed_loop_parity_) {
    return loop_parity_;
  }
  indexed_loop_parity_ = true;
  std::set<LoopParity> copies;
  std::set<uint16_t> tested, decremented;
  for (const auto &block : cfg_views_) {
    for (const auto &view : block.instructions) {
      const auto &inst = *view.instruction;
      const auto name = inst.mnemonic();
      if (name != "s_mov_b32" && name != "s_and_b32" && name != "s_sub_u32") {
        continue;
      }
      const auto dst = inst.dst_operand(0)->to_register_ref();
      const auto src = inst.src_operand(0)->to_register_ref();
      if (!dst || !src || dst->cls != RegClass::SGPR || src->cls != RegClass::SGPR ||
          dst->width != 1 || src->width != 1) {
        continue;
      }
      if (name == "s_mov_b32") {
        if (dst != src) {
          copies.insert({dst->index, src->index});
        }
      } else if (inst.src_operand(1)->const_value() == 1) {
        if (name == "s_and_b32") {
          tested.insert(src->index);
        } else if (dst == src) {
          decremented.insert(src->index);
        }
      }
    }
  }
  for (auto pair : copies) {
    if (tested.contains(pair.saved) && decremented.contains(pair.live) &&
        (!current_kernel_ || std::max(pair.saved, pair.live) < current_kernel_->min_sgprs)) {
      loop_parity_ = pair;
      break;
    }
  }
  return loop_parity_;
}

ParityStep Analyzer::step_parity(const Instruction &inst, LoopParity pair, uint8_t pairs,
                                 std::span<const uint16_t> defs,
                                 const ScalarConstraints &constraints) {
  unsigned written = 0;
  for (auto reg : defs) {
    written |= reg == pair.saved ? 2 : reg == pair.live ? 1 : 0;
  }
  auto source = [](const Operand *operand) {
    return operand ? operand->to_register_ref() : std::optional<RegisterRef>{};
  };
  const auto lhs = source(inst.src_operand(0));
  const auto dst = source(inst.dst_operand(0));
  const auto name = inst.mnemonic();
  const auto *rhs = inst.src_operand(1);
  const auto constant = rhs ? rhs->const_value() : std::nullopt;
  const uint64_t immediate = constant.value_or(0);
  const bool live = lhs && lhs->cls == RegClass::SGPR && lhs->width == 1 && lhs->index == pair.live;
  const bool saved =
      lhs && lhs->cls == RegClass::SGPR && lhs->width == 1 && lhs->index == pair.saved;
  const bool writes_saved =
      dst && dst->cls == RegClass::SGPR && dst->width == 1 && dst->index == pair.saved;
  const bool writes_live =
      dst && dst->cls == RegClass::SGPR && dst->width == 1 && dst->index == pair.live;
  const bool copy = name == "s_mov_b32" && live && writes_saved;
  const bool subtract = name == "s_sub_u32" && live && writes_live && constant;
  const bool equals = (name == "s_cmp_eq_i32" || name == "s_cmp_eq_u32") && live && constant;
  // The source bit is tested before the AND writes its destination.
  const bool test_saved = name == "s_and_b32" && saved && immediate == 1;
  unsigned bounded_parities = 3;
  if (live && name == "s_cmp_le_u32" && constant && immediate <= 8) {
    // A pipeline can test 0 and 1 before the small unroll limit. Retain
    // only low bits actually admitted by those earlier feasible branches.
    bounded_parities = 0;
    const auto known = constraints.find(pair.live);
    for (uint32_t x = 0; x <= immediate; ++x) {
      if (known == constraints.end() ||
          ((!known->second.equal || *known->second.equal == x) && !known->second.excludes(x) &&
           (!known->second.unsigned_min || *known->second.unsigned_min <= x) &&
           (!known->second.unsigned_max || *known->second.unsigned_max >= x))) {
        bounded_parities |= 1u << (x & 1);
      }
    }
  }
  ParityStep step{};
  for (unsigned before = 0; before < 4; ++before) {
    if (!(pairs & (1u << before))) {
      continue;
    }
    for (unsigned after = 0; after < 4; ++after) {
      if (((before ^ after) & ~written) || (copy && (after >> 1) != (before & 1)) ||
          (subtract && (after & 1) != ((before ^ immediate) & 1))) {
        continue;
      }
      const uint8_t mask = 1u << after;
      step.pairs |= mask;
      if ((bounded_parities & (1u << (before & 1))) &&
          (!equals || (before & 1) == (immediate & 1)) && (!test_saved || (before & 2))) {
        step.on_true |= mask;
      }
      // A mismatched full value can have either parity.
      if (!test_saved || !(before & 2)) {
        step.on_false |= mask;
      }
    }
  }
  return step;
}

// Only an ordinary load-to-ACC diagnostic needs these comparisons. Intern
// equal expressions in a stable order and inspect each instruction once.
void Analyzer::index_masked_predicates() {
  if (indexed_masked_predicates_) {
    return;
  }
  indexed_masked_predicates_ = true;
  std::set<MaskedSccPredicate> seen;
  for (const auto &block : cfg_views_) {
    for (size_t i = 0; i < block.instructions.size(); ++i) {
      const auto *inst = block.instructions[i].instruction;
      if (masked_predicates_.contains(inst)) {
        continue;
      }
      const auto guard = masked_scc_predicate(*inst, std::span(block.instructions).first(i));
      if (guard) {
        masked_predicates_.emplace(inst, *guard);
        if (!seen.insert(*guard).second &&
            (!repeated_masked_predicate_ || *guard < *repeated_masked_predicate_)) {
          repeated_masked_predicate_ = guard;
        }
      }
    }
  }
}

// Recover (sN & mask) == value from a short, straight-line chain. The
// optional subtraction is modulo 2^32, as is equality for either spelling
// of S_CMP_EQ. Never take a definition from another block or across a call.
std::optional<MaskedSccPredicate>
Analyzer::masked_scc_predicate(const Instruction &compare,
                               std::span<const CfgInstructionView> prior) {
  if (compare.mnemonic() != "s_cmp_eq_i32" && compare.mnemonic() != "s_cmp_eq_u32") {
    return std::nullopt;
  }
  auto compared = compare.src_operand(0)->to_register_ref();
  const auto imm = compare.src_operand(1)->const_value();
  if (!compared || compared->cls != RegClass::SGPR || compared->width != 1 || !imm) {
    return std::nullopt;
  }
  compared = scalar_source(*compared);
  if (!compared) {
    return std::nullopt;
  }
  uint32_t value = static_cast<uint32_t>(*imm);
  bool subtracted = false;
  const size_t first = prior.size() - std::min<size_t>(prior.size(), 8);
  std::set<uint16_t> overwritten;
  for (size_t i = prior.size(); i-- > first;) {
    const auto &inst = *prior[i].instruction;
    const auto name = inst.mnemonic();
    if (inst.is_branch() || name.starts_with("s_movrel") || name.starts_with("s_call")) {
      return std::nullopt;
    }
    const auto defs = path_scalar_defs(prior[i]);
    if (std::ranges::find(defs, compared->index) == defs.end()) {
      overwritten.insert(defs.begin(), defs.end());
      continue;
    }
    if (!inst.dst_operand(0) || inst.dst_operand(0)->to_register_ref() != compared) {
      return std::nullopt;
    }
    if (name != "s_and_b32" && name != "s_sub_i32" && name != "s_sub_u32") {
      return std::nullopt;
    }
    const auto encoded = inst.src_operand(0)->to_register_ref();
    const auto src = encoded ? scalar_source(*encoded) : std::nullopt;
    const auto literal = inst.src_operand(1)->const_value();
    if (!src || src->cls != RegClass::SGPR || src->width != 1 || !literal) {
      return std::nullopt;
    }
    if (name == "s_and_b32") {
      // The same physical root must still hold the sampled value at compare.
      if (src == compared || overwritten.contains(src->index)) {
        return std::nullopt;
      }
      return MaskedSccPredicate{src->index, static_cast<uint32_t>(*literal), value};
    }
    if (subtracted) {
      return std::nullopt;
    }
    overwritten.insert(compared->index);
    compared = src;
    value += static_cast<uint32_t>(*literal);
    subtracted = true;
  }
  return std::nullopt;
}

std::optional<SccPredicate> Analyzer::scalar_scc_predicate(const Instruction &inst,
                                                           rocjitsu::IsaFamily arch) const {
  SccPredicate::Kind kind;
  if (inst.mnemonic() == "s_cmp_eq_u32") {
    kind = SccPredicate::Kind::EqImm;
  } else if (inst.mnemonic() == "s_cmp_ge_u32") {
    kind = SccPredicate::Kind::GeUnsignedImm;
  } else if (arch == rocjitsu::IsaFamily::Cdna3 && inst.mnemonic() == "s_cmp_le_u32") {
    kind = SccPredicate::Kind::LeUnsignedImm;
  } else {
    return std::nullopt;
  }
  const Operand *lhs = inst.src_operand(0);
  const Operand *rhs = inst.src_operand(1);
  if (lhs == nullptr || rhs == nullptr) {
    return std::nullopt;
  }

  auto lhs_ref = lhs->to_register_ref();
  if ((arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) && lhs_ref &&
      lhs_ref->cls == RegClass::SGPR && lhs_ref->width == 1 && lhs_ref == rhs->to_register_ref()) {
    return SccPredicate{SccPredicate::Kind::Constant, 0, 1};
  }
  auto rhs_imm = parse_operand_immediate(rhs);
  if (!lhs_ref || lhs_ref->cls != RegClass::SGPR || lhs_ref->width != 1 || !rhs_imm ||
      *rhs_imm < std::numeric_limits<int32_t>::min() ||
      *rhs_imm > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }

  const auto physical = scalar_source(*lhs_ref);
  if (!physical) {
    return std::nullopt;
  }
  return SccPredicate{kind, physical->index, static_cast<uint32_t>(*rhs_imm)};
}

bool Analyzer::is_scc_conditional_branch(std::string_view mnemonic) {
  return mnemonic == "s_cbranch_scc0" || mnemonic == "s_cbranch_scc1";
}

bool Analyzer::apply_scc_branch_constraint(ScalarConstraints &constraints,
                                           const std::optional<SccPredicate> &predicate,
                                           bool branch_condition_true) {
  if (!predicate) {
    return true;
  }
  if (predicate->kind == SccPredicate::Kind::Constant) {
    return branch_condition_true == (predicate->value != 0);
  }

  ScalarValueConstraint &constraint = constraints[predicate->sgpr];
  auto is_satisfiable = [&]() {
    if (constraint.unsigned_min && constraint.unsigned_max &&
        *constraint.unsigned_min > *constraint.unsigned_max) {
      return false;
    }
    if (constraint.equal) {
      if (constraint.excludes(*constraint.equal)) {
        return false;
      }
      if (constraint.unsigned_min && *constraint.equal < *constraint.unsigned_min) {
        return false;
      }
      if (constraint.unsigned_max && *constraint.equal > *constraint.unsigned_max) {
        return false;
      }
    }
    if (constraint.unsigned_min && constraint.unsigned_max &&
        *constraint.unsigned_min == *constraint.unsigned_max &&
        constraint.excludes(*constraint.unsigned_min)) {
      return false;
    }
    return true;
  };

  switch (predicate->kind) {
  case SccPredicate::Kind::Constant:
    break; // Handled before looking up an SGPR.
  case SccPredicate::Kind::EqImm:
    if (branch_condition_true) {
      if (constraint.equal && *constraint.equal != predicate->value) {
        return false;
      }
      if (constraint.excludes(predicate->value)) {
        return false;
      }
      constraint.equal = predicate->value;
      return is_satisfiable();
    }
    if (constraint.equal && *constraint.equal == predicate->value) {
      return false;
    }
    constraint.exclude(predicate->value);
    return is_satisfiable();
  case SccPredicate::Kind::LeUnsignedImm:
  case SccPredicate::Kind::GeUnsignedImm: {
    uint32_t bound = predicate->value;
    if (predicate->kind == SccPredicate::Kind::LeUnsignedImm) {
      if (bound == UINT32_MAX) {
        return branch_condition_true;
      }
      ++bound; // x <= n is the complement of x >= n+1.
      branch_condition_true = !branch_condition_true;
    }
    if (branch_condition_true) {
      if (!constraint.unsigned_min || *constraint.unsigned_min < bound) {
        constraint.unsigned_min = bound;
      }
    } else {
      if (bound == 0) {
        return false;
      }
      const uint32_t upper_bound = bound - 1;
      if (!constraint.unsigned_max || *constraint.unsigned_max > upper_bound) {
        constraint.unsigned_max = upper_bound;
      }
    }
    return is_satisfiable();
  }
  }
  return true;
}

namespace {

// Keys are compared only within this search. Tags identify optional or
// repeated fields, each followed by a fixed-width integer in host byte order.
template <typename... T> void append_fields(std::string &key, T... fields) {
  static_assert(((std::is_integral_v<T> && std::has_unique_object_representations_v<T>) && ...));
  // Write each field separately to avoid padding, then grow the string once.
  std::array<char, (sizeof(T) + ...)> bytes;
  auto *out = bytes.data();
  const auto write = [&](auto value) {
    std::memcpy(out, &value, sizeof(value));
    out += sizeof(value);
  };
  (write(fields), ...);
  key.append(bytes.data(), bytes.size());
}

void append_constraints(std::string &key, const ScalarConstraints &constraints,
                        const std::optional<SccPredicate> &predicate) {
  for (const auto &[sgpr, constraint] : constraints) {
    if (constraint.equal) {
      append_fields(key, 's', sgpr, '=', *constraint.equal);
    } else {
      append_fields(key, 's', sgpr);
    }
    for (uint32_t value : constraint.not_equal) {
      append_fields(key, '!', value);
    }
    if (constraint.unsigned_min) {
      append_fields(key, '>', *constraint.unsigned_min);
    }
    if (constraint.unsigned_max) {
      append_fields(key, '<', *constraint.unsigned_max);
    }
  }
  if (predicate) {
    append_fields(key, 'p', static_cast<char>(predicate->kind), predicate->sgpr, predicate->value);
  }
}

} // namespace

void Analyzer::Wave32Lanes::append_key(std::string &key, char tag) const {
  if (source) {
    append_fields(key, tag, possible, inverted ? '~' : '=', *source);
  } else {
    append_fields(key, tag, possible);
  }
}

std::optional<RegClass> Analyzer::mask_branch_class(std::string_view mnemonic) {
  if (mnemonic == "s_cbranch_execz" || mnemonic == "s_cbranch_execnz") {
    return RegClass::EXEC;
  }
  if (mnemonic == "s_cbranch_vccz" || mnemonic == "s_cbranch_vccnz") {
    return RegClass::VCC;
  }
  return std::nullopt;
}

bool Analyzer::path_operand_has_pending_scalar_result(const Operand *op, const PathMasks &masks) {
  if (masks.scalar_pending_unknown) {
    return true;
  }
  const auto ref = op ? op->to_register_ref() : std::nullopt;
  if (!ref || ref->cls != RegClass::SGPR) {
    return false;
  }
  for (uint16_t reg = ref->index; reg < ref->index + ref->width; ++reg) {
    if (masks.has_pending_sgpr(reg)) {
      return true;
    }
  }
  return false;
}

// (n > k) and (n < k + 1) are complementary signed tests. When
// S_CSELECT turns the first test into a lane mask, a branch on the
// second test determines the entire mask. Require a single block and
// widen the arithmetic so INT32_MAX cannot wrap into INT32_MIN.
std::optional<uint16_t> Analyzer::signed_mask_select(std::span<const CfgInstructionView> prior,
                                                     const PathMasks &masks) const {
  if (prior.size() < 3 || masks.scalar_pending_scc || masks.pending_scc_write_counters ||
      masks.scalar_pending_unknown || !current_kernel_) {
    return std::nullopt;
  }
  const auto &lower = *prior[prior.size() - 3].instruction;
  const auto &select = *prior[prior.size() - 2].instruction;
  const auto &upper = *prior.back().instruction;
  if (upper.mnemonic() != "s_cmp_lt_i32" || select.mnemonic() != "s_cselect_b32" ||
      lower.mnemonic() != "s_cmp_gt_i32" || !inline_minus_one(select.src_operand(0)) ||
      select.src_operand(1)->const_value() != 0) {
    return std::nullopt;
  }
  const auto lo = lower.src_operand(1)->const_value();
  const auto hi = upper.src_operand(1)->const_value();
  const auto n = lower.src_operand(0)->to_register_ref();
  const auto dst = select.dst_operand(0)->to_register_ref();
  if (!lo || !hi || int64_t{static_cast<int32_t>(*lo)} + 1 != static_cast<int32_t>(*hi) || !n ||
      n->cls != RegClass::SGPR || n->width != 1 || upper.src_operand(0)->to_register_ref() != n ||
      !dst || dst->cls != RegClass::SGPR || dst->width != 1 || dst == n ||
      std::max(n->index, dst->index) >= current_kernel_->min_sgprs ||
      !path_mask_inputs_.contains(dst->index) || masks.has_pending_sgpr(n->index) ||
      masks.has_pending_sgpr(dst->index)) {
    return std::nullopt;
  }
  return dst->index;
}

// Reuse equalities from the SCC path filter. Only literals and SGPRs feeding
// a mask or the queried lane selector are materialized, so unrelated scalar
// computations do not multiply the search states.
std::optional<uint32_t> Analyzer::path_dword(const Operand *op, const ScalarConstraints &facts) {
  if (op == nullptr) {
    return std::nullopt;
  }
  if (const auto value = op->const_value()) {
    return static_cast<uint32_t>(*value);
  }
  if (const auto ref = op->to_register_ref();
      ref && ref->cls == RegClass::SGPR && ref->width == 1) {
    if (auto found = facts.find(ref->index); found != facts.end()) {
      return found->second.equal;
    }
  }
  return std::nullopt;
}

bool Analyzer::low_selector(const Operand *op, uint32_t selector) {
  return op && op->has_register_selector() && op->encoding_value() == static_cast<int>(selector);
}

void Analyzer::update_path_scalar_results(PathMasks &masks, const CfgInstructionView &view) {
  // A nonzero wait can leave any unordered scalar result pending.
  masks.scalar_pending_counters &= ~view.zero_wait_counters;
  if (masks.scalar_pending_counters == 0) {
    masks.scalar_pending_sgprs.clear();
    masks.scalar_pending_exec = false;
    masks.scalar_pending_vcc = false;
    masks.scalar_pending_scc = false;
    masks.scalar_pending_unknown = false;
  }
  masks.scalar_pending_counters |= view.issued_scalar_result_counters;
  for (uint16_t reg : view.scalar_result_dest_sgprs) {
    auto &pending = masks.scalar_pending_sgprs;
    const auto pos = std::ranges::lower_bound(pending, reg);
    if (pos == pending.end() || *pos != reg) {
      pending.insert(pos, reg);
    }
  }
  masks.scalar_pending_exec |= view.scalar_result_dest_exec;
  masks.scalar_pending_vcc |= view.scalar_result_dest_vcc;
  masks.scalar_pending_scc |= view.scalar_result_dest_scc;
  masks.scalar_pending_unknown |= view.scalar_result_dest_unknown;
}

void Analyzer::update_path_masks(PathMasks &masks, const CfgInstructionView &view,
                                 const ScalarConstraints &facts, bool track_exec_source,
                                 bool writes_only_sgpr, bool track_saved_exec,
                                 bool track_rdna1_ds_result, uint32_t allocated_sgprs) const {
  const auto scalar_defs = path_scalar_defs(view);
  const Instruction &inst = *view.instruction;
  const auto name = inst.mnemonic();
  const auto old_exec = masks.exec;
  const bool saved_exec_unknown_transfer = track_saved_exec && is_unknown_mask_transfer(name);
  bool restored_nonzero = false;
  std::optional<uint16_t> saved_destination;
  if (track_saved_exec) {
    const auto *dst = inst.dst_operand(0);
    const auto dst_reg = dst ? dst->to_register_ref() : std::nullopt;
    const auto available = [&](RegisterRef reg) {
      return reg.index < allocated_sgprs && !masks.scalar_pending_unknown &&
             !masks.scalar_pending_exec && !masks.has_pending_sgpr(reg.index);
    };
    const auto partition = exec_partition_update(inst, old_exec == true, masks.saved_nonzero_exec,
                                                 masks.saved_nonzero_if_exec_empty, available);
    restored_nonzero = partition.restores_exec;
    // A scalar move can save the dispatch mask before a later EXEC filter.
    const bool copies_exec = target_ == ROCJITSU_CODE_TARGET_GFX1250 && name == "s_mov_b32" &&
                             low_selector(inst.src_operand(0), amdgpu::kExecSelectorFirst);
    if ((saves_old_exec_b32(name) || copies_exec) && old_exec == true && dst_reg &&
        dst_reg->cls == RegClass::SGPR && dst_reg->width == 1 &&
        dst_reg->index < masks.saved_nonzero_exec.size() && available(*dst_reg)) {
      saved_destination = dst_reg->index;
    }
    if (name == "s_mov_b32" && low_selector(dst, amdgpu::kExecSelectorFirst)) {
      const auto *source = inst.src_operand(0);
      const auto reg = source ? source->to_register_ref() : std::nullopt;
      restored_nonzero = reg && reg->cls == RegClass::SGPR && reg->width == 1 &&
                         reg->index < masks.saved_nonzero_exec.size() &&
                         masks.saved_nonzero_exec.test(reg->index) && available(*reg);
    }
    if (track_rdna1_ds_result && name == "s_xor_b32" && old_exec == true &&
        low_selector(dst, amdgpu::kExecSelectorFirst)) {
      for (int i = 0; i < 2; ++i) {
        const auto *source = inst.src_operand(1 - i);
        restored_nonzero |= low_selector(inst.src_operand(i), amdgpu::kExecSelectorFirst) &&
                            !path_operand_has_pending_scalar_result(source, masks) &&
                            path_dword(source, facts) == 0;
      }
    }
    restored_nonzero |= old_exec == true && preserves_exec_lanes(inst);
    if (saved_exec_unknown_transfer || view.scalar_result_dest_unknown ||
        view.scalar_result_dest_exec) {
      masks.saved_nonzero_exec.reset();
      masks.saved_nonzero_if_exec_empty.reset();
      restored_nonzero = false;
      saved_destination.reset();
    } else {
      for (uint16_t reg : scalar_defs) {
        if (reg < masks.saved_nonzero_exec.size()) {
          masks.saved_nonzero_exec.reset(reg);
          masks.saved_nonzero_if_exec_empty.reset(reg);
        }
      }
      for (uint16_t reg : view.scalar_result_dest_sgprs) {
        if (reg < masks.saved_nonzero_exec.size()) {
          masks.saved_nonzero_exec.reset(reg);
          masks.saved_nonzero_if_exec_empty.reset(reg);
        }
      }
      if (view.invalidates_exec && !writes_only_sgpr) {
        masks.saved_nonzero_if_exec_empty.reset();
      }
      if (saved_destination) {
        masks.saved_nonzero_exec.set(*saved_destination);
      }
      if (partition.nonzero_if_empty) {
        masks.saved_nonzero_if_exec_empty.set(*partition.nonzero_if_empty);
      }
    }
  }
  // A summarized call may change every mask and scalar that describes it.
  if ((inst.flags() & INDIRECT_CALL || (track_exec_source && name.starts_with("s_call")) ||
       saved_exec_unknown_transfer) &&
      !(track_exec_source && view.enters_resolved_callee)) {
    masks = {};
    masks.scalar_pending_counters = UINT64_MAX;
    masks.scalar_pending_unknown = true;
    return;
  }
  update_path_scalar_results(masks, view);
  if (masks.scalar_pending_unknown || masks.scalar_pending_exec ||
      (view.invalidates_exec && !writes_only_sgpr)) {
    masks.unchanged_issue_exec = false;
  }
  if (masks.scalar_pending_unknown) {
    masks.exec.reset();
    masks.vcc.reset();
    masks.scc.reset();
    masks.vcc_is_exec = false;
    masks.vcc_subset_exec = false;
    masks.scc_is_exec = false;
    masks.exec_lanes = {};
  }
  if (masks.scalar_pending_scc) {
    masks.scc.reset();
    masks.scc_is_exec = false;
  }
  if (view.scalar_result_dest_exec) {
    masks.exec.reset();
    masks.exec_lanes = {};
    if (masks.vcc_is_exec) {
      masks.vcc.reset();
    }
    if (masks.scc_is_exec) {
      masks.scc.reset();
    }
    masks.vcc_is_exec = false;
    masks.vcc_subset_exec = false;
    masks.scc_is_exec = false;
  }
  if (view.scalar_result_dest_vcc) {
    masks.vcc.reset();
    masks.vcc_is_exec = false;
    masks.vcc_subset_exec = false;
  }
  const Operand *dst = inst.dst_operand(0);
  if (track_saved_exec) {
    if (view.invalidates_vcc_condition || masks.scalar_pending_vcc || masks.scalar_pending_exec ||
        masks.scalar_pending_unknown) {
      masks.active_exec_overlaps_vcc = false;
    } else if (view.invalidates_exec) {
      // After EXEC &= VCC, nonempty EXEC implies a shared lane. An OR
      // retains that lane only if EXEC was known nonempty before the OR.
      const bool overlap = masks.active_exec_overlaps_vcc && old_exec == true;
      const bool filter = name == "s_and_saveexec_b32" &&
                          low_selector(inst.src_operand(0), amdgpu::kVccSelectorFirst);
      restored_nonzero |= filter && overlap;
      masks.active_exec_overlaps_vcc = filter || (overlap && preserves_exec_lanes(inst));
    }
  }
  if (view.invalidates_exec && !writes_only_sgpr) {
    if (masks.vcc_is_exec) {
      masks.vcc = masks.exec;
      masks.vcc_is_exec = false;
    }
    if (masks.scc_is_exec) {
      masks.scc = masks.exec;
      masks.scc_is_exec = false;
    }
    masks.vcc_subset_exec = false;
  }
  std::optional<bool> and_exec_result;
  bool and_exec_relation = false;
  std::optional<ExecIntersection> tested;
  // An unprivileged TTMP destination can suppress even the SCC update.
  // Derive a branch outcome only from an unconditional write to an
  // allocated SGPR, VCC_LO or EXEC_LO.
  const auto writes_mask = [&] {
    if (low_selector(dst, amdgpu::kVccSelectorFirst) ||
        low_selector(dst, amdgpu::kExecSelectorFirst)) {
      return true;
    }
    const auto reg = dst ? dst->to_register_ref() : std::nullopt;
    return reg && reg->cls == RegClass::SGPR && reg->width == 1 && reg->index < allocated_sgprs;
  };
  if (wavefront_size_ == 32 && !masks.scalar_pending_exec && !masks.scalar_pending_unknown &&
      inst.mnemonic() == "s_and_b32" && writes_mask()) {
    for (unsigned i = 0; i < 2; ++i) {
      if (!low_selector(inst.src_operand(i), amdgpu::kExecSelectorFirst) ||
          path_operand_has_pending_scalar_result(inst.src_operand(1 - i), masks)) {
        continue;
      }
      const auto mask = path_dword(inst.src_operand(1 - i), facts);
      if (masks.exec == false || mask == 0) {
        and_exec_result = false;
      } else if (mask == UINT32_MAX) {
        and_exec_result = masks.exec;
        and_exec_relation = !masks.exec.has_value();
      } else if (track_saved_exec && rdna1_saved_exec_enabled_ && !masks.scalar_pending_scc &&
                 !masks.pending_scc_write_counters && dst) {
        const auto source = inst.src_operand(1 - i)->to_register_ref();
        const auto result = dst->to_register_ref();
        if (source && source->cls == RegClass::SGPR && source->width == 1 &&
            source->index < allocated_sgprs && result && result->cls == RegClass::SGPR &&
            result->width == 1 && result->index < allocated_sgprs) {
          // Read the old mask before replacing an aliased destination.
          auto found =
              std::ranges::find(masks.intersections, source->index, &ExecIntersection::sgpr);
          if (found != masks.intersections.end()) {
            and_exec_result = found->nonzero;
          }
          // Replacing the source by (source & EXEC) preserves its
          // intersection with the same EXEC.
          tested = ExecIntersection{source->index, and_exec_result};
        }
      }
    }
  }
  // A test of another mask cannot invalidate a known intersection. Only
  // the most recent SCC test can still be waiting for its branch outcome.
  if (!masks.intersections.empty()) {
    std::erase_if(masks.intersections, [&](const ExecIntersection &fact) {
      return view.invalidates_exec || masks.scalar_pending_unknown || masks.scalar_pending_exec ||
             masks.scalar_pending_scc || masks.has_pending_sgpr(fact.sgpr) ||
             std::ranges::find(scalar_defs, fact.sgpr) != scalar_defs.end() ||
             (!fact.nonzero && view.invalidates_scc && !is_scc_conditional_branch(name));
    });
  }
  if (tested) {
    auto pos =
        std::ranges::lower_bound(masks.intersections, tested->sgpr, {}, &ExecIntersection::sgpr);
    if (pos == masks.intersections.end() || pos->sgpr != tested->sgpr) {
      masks.intersections.insert(pos, *tested);
    }
  }
  if (view.invalidates_vcc_condition && !writes_only_sgpr) {
    const bool tracks_result = low_selector(dst, amdgpu::kVccSelectorFirst);
    masks.vcc = tracks_result && !masks.scalar_pending_vcc ? and_exec_result : std::nullopt;
    masks.vcc_is_exec = tracks_result && !masks.scalar_pending_vcc && and_exec_relation;
    // The lanes in (EXEC & mask) are a subset of EXEC even when mask is
    // unknown. A nonempty VCC branch therefore proves active EXEC.
    masks.vcc_subset_exec = tracks_result && !masks.scalar_pending_vcc &&
                            !masks.scalar_pending_exec && !masks.scalar_pending_unknown &&
                            inst.mnemonic() == "s_and_b32" &&
                            (low_selector(inst.src_operand(0), amdgpu::kExecSelectorFirst) ||
                             low_selector(inst.src_operand(1), amdgpu::kExecSelectorFirst));
  }
  if (view.invalidates_scc && !is_scc_conditional_branch(inst.mnemonic())) {
    masks.scc = masks.scalar_pending_scc ? std::nullopt : and_exec_result;
    masks.scc_is_exec = !masks.scalar_pending_scc && and_exec_relation;
  }
  if (view.invalidates_exec && !writes_only_sgpr) {
    masks.exec.reset();
    masks.exec_lanes = {};
    if (track_saved_exec && restored_nonzero && !masks.scalar_pending_exec &&
        !masks.scalar_pending_unknown) {
      masks.exec = true;
    }
    if (!masks.scalar_pending_exec && !masks.scalar_pending_unknown &&
        low_selector(dst, amdgpu::kExecSelectorFirst)) {
      if (inst.mnemonic() == "s_mov_b64") {
        if (const auto value = inst.src_operand(0)->const_value()) {
          masks.exec = (wavefront_size_ == 32 ? static_cast<uint32_t>(*value) : *value) != 0;
          if (track_exec_source) {
            masks.exec_lanes.possible = static_cast<uint32_t>(*value);
            masks.exec_lanes.exact = true;
          }
        }
      } else if (wavefront_size_ == 32 && (inst.mnemonic() == "s_mov_b32" ||
                                           (track_exec_source && inst.mnemonic() == "s_not_b32"))) {
        const auto op = inst.src_operand(0);
        const bool inverted = inst.mnemonic() == "s_not_b32";
        const auto source = op->to_register_ref();
        const bool pending_source = path_operand_has_pending_scalar_result(op, masks);
        if (track_exec_source && !pending_source && source && source->cls == RegClass::SGPR &&
            source->width == 1) {
          masks.exec_lanes.source = source->index;
          masks.exec_lanes.inverted = inverted;
        }
        if (!pending_source) {
          if (const auto value = path_dword(op, facts)) {
            const auto lanes = inverted ? ~*value : *value;
            masks.exec = lanes != 0;
            if (track_exec_source) {
              masks.exec_lanes.possible = lanes;
              masks.exec_lanes.exact = true;
            }
          }
        }
        if (!masks.exec && masks.exec_lanes.source && !pending_source) {
          const auto known = facts.find(*masks.exec_lanes.source);
          if (known != facts.end() && known->second.excludes(inverted ? UINT32_MAX : 0)) {
            masks.exec = true;
          }
        }
      }
    }
  }
}

// A full VALU overwrite covers only the lanes active at that instruction.
// Keep the relation between current EXEC and saved EXEC values through
// simple subset-preserving scalar operations. Any unmodeled transfer loses
// the proof while the original VA event remains pending.
void Analyzer::update_trans_overwrite_mask(PathProgress &progress, const CfgInstructionView &view,
                                           const PathMasks &masks,
                                           std::span<const uint16_t> scalar_defs,
                                           uint32_t allocated_sgprs) {
  const Instruction &inst = *view.instruction;
  const auto name = inst.mnemonic();
  if (masks.scalar_pending_exec || masks.scalar_pending_unknown || view.scalar_result_dest_exec ||
      view.scalar_result_dest_unknown || name.starts_with("s_setreg") ||
      name.starts_with("s_setmode") || name.starts_with("s_set_vgpr_msb")) {
    progress.trans_exec_covered = false;
    progress.trans_saved_exec_covered.reset();
    return;
  }
  const bool old_covered = progress.trans_exec_covered;
  const auto saved_destination = [&]() -> std::optional<uint16_t> {
    const auto *dst = inst.dst_operand(0);
    const auto reg = dst ? dst->to_register_ref() : std::nullopt;
    if (!reg || reg->cls != RegClass::SGPR || reg->width != 1 || reg->index >= allocated_sgprs ||
        reg->index >= progress.trans_saved_exec_covered.size() ||
        path_operand_has_pending_scalar_result(dst, masks)) {
      return std::nullopt;
    }
    return reg->index;
  };
  const auto source_covered = [&](const Operand *source) {
    if (!source || path_operand_has_pending_scalar_result(source, masks)) {
      return false;
    }
    if (low_selector(source, amdgpu::kExecSelectorFirst)) {
      return old_covered;
    }
    if (const auto literal = source->const_value(); literal && *literal == 0) {
      return true;
    }
    const auto reg = source->to_register_ref();
    return reg && reg->cls == RegClass::SGPR && reg->width == 1 &&
           reg->index < progress.trans_saved_exec_covered.size() &&
           progress.trans_saved_exec_covered.test(reg->index);
  };
  std::optional<uint16_t> saved;
  if (old_covered &&
      (name == "s_and_saveexec_b32" ||
       (name == "s_mov_b32" && low_selector(inst.src_operand(0), amdgpu::kExecSelectorFirst)))) {
    saved = saved_destination();
  }
  if (view.invalidates_exec) {
    const bool dst_exec = low_selector(inst.dst_operand(0), amdgpu::kExecSelectorFirst);
    if (name == "s_and_saveexec_b32" || name.starts_with("v_cmpx")) {
      progress.trans_exec_covered = old_covered;
    } else if (dst_exec && name == "s_mov_b32" && inst.num_src_operands() == 1) {
      progress.trans_exec_covered = source_covered(inst.src_operand(0));
    } else if (dst_exec && name == "s_or_b32" && inst.num_src_operands() == 2) {
      progress.trans_exec_covered =
          source_covered(inst.src_operand(0)) && source_covered(inst.src_operand(1));
    } else if (dst_exec && name == "s_and_b32" && inst.num_src_operands() == 2) {
      progress.trans_exec_covered =
          source_covered(inst.src_operand(0)) || source_covered(inst.src_operand(1));
    } else {
      progress.trans_exec_covered = false;
    }
  }
  for (uint16_t reg : scalar_defs) {
    if (reg < progress.trans_saved_exec_covered.size()) {
      progress.trans_saved_exec_covered.reset(reg);
    }
  }
  for (uint16_t reg : view.scalar_result_dest_sgprs) {
    if (reg < progress.trans_saved_exec_covered.size()) {
      progress.trans_saved_exec_covered.reset(reg);
    }
  }
  if (saved) {
    progress.trans_saved_exec_covered.set(*saved);
  }
}

const Operand *Analyzer::single_lane_selector(const Instruction &inst) {
  const int last = inst.num_src_operands() - 1;
  const auto *op = inst.src_operand(last);
  return op == inst.dst_operand(0) ? inst.src_operand(last - 1) : op;
}

bool Analyzer::has_cross_lane_access(const Instruction &inst, const amdgpu::RegisterModifiers &m) {
  const auto name = inst.mnemonic();
  return m.dpp || m.dpp8 || m.exec_whole_quads ||
         m.valu_permutation != amdgpu::ValuPermutation::None ||
         m.ds_permutation != amdgpu::DsPermutation::None || name == "lds_param_load" ||
         name.starts_with("v_interp_") || name.starts_with("v_readlane") ||
         name.starts_with("v_readfirstlane") || name.starts_with("v_writelane");
}

bool Analyzer::has_gfx11_exec_masked_result(const PendingEvent &event) const {
  return (event.counter == WaitCounterKind::Ds || event.counter == WaitCounterKind::Load) &&
         exec_masked_results_.contains(event.section_offset);
}

std::optional<Analyzer::LaneOperand>
Analyzer::guarded_lane_operand(const PendingEvent &event, const Instruction &inst, RegisterRef reg,
                               WaitcheckAccessKind access, rocjitsu::IsaFamily arch) const {
  if (!current_kernel_ || !cfg_has_exec_guards_ || wavefront_size_ != 32 ||
      (arch != rocjitsu::IsaFamily::Rdna3 && arch != rocjitsu::IsaFamily::Rdna3_5) ||
      !has_gfx11_exec_masked_result(event) || reg.cls != RegClass::VGPR) {
    return {};
  }
  amdgpu::RegisterModifiers m;
  inst.amdgpu_register_modifiers(m);
  if (!has_cross_lane_access(inst, m)) {
    return {};
  }
  LaneOperand result{reg.index, access, inst.mnemonic().starts_with("v_readfirstlane")};
  auto selector_sgpr = [](const Operand *op) -> std::optional<uint16_t> {
    const auto ref = op ? op->to_register_ref() : std::nullopt;
    if (ref && ref->cls == RegClass::SGPR && ref->width == 1) {
      return ref->index;
    }
    return {};
  };
  const auto name = inst.mnemonic();
  if (name.starts_with("v_readlane") || name.starts_with("v_writelane")) {
    result.selector_sgprs[0] = selector_sgpr(single_lane_selector(inst));
  } else if (m.valu_permutation != amdgpu::ValuPermutation::None &&
             m.valu_permutation != amdgpu::ValuPermutation::Perm64) {
    result.selector_sgprs = {selector_sgpr(inst.src_operand(1)),
                             selector_sgpr(inst.src_operand(2))};
  }
  return result;
}

// Resolve the physical VGPR lanes for this particular operand. An unknown
// selector can justify an ordinary warning, but cannot establish an exact
// zero for a compiler ABI wait. Other matching operands can still prove it.
std::optional<bool> Analyzer::physical_lane_witness(const Instruction &inst, LaneOperand operand,
                                                    const PathMasks &masks,
                                                    const ScalarConstraints &facts,
                                                    rocjitsu::IsaFamily arch,
                                                    bool include_unwritten_lanes) const {
  using namespace amdgpu;
  const bool write = operand.access == WaitcheckAccessKind::Def;
  const auto name = inst.mnemonic();
  const uint32_t active = masks.exec == false ? 0 : masks.exec_lanes.possible;
  const uint32_t produced = include_unwritten_lanes ? UINT32_MAX : masks.issue_lanes.possible;
  const bool complementary = !include_unwritten_lanes && masks.exec_lanes.source &&
                             masks.exec_lanes.source == masks.issue_lanes.source &&
                             masks.exec_lanes.inverted != masks.issue_lanes.inverted;
  const auto lane_bit = [](unsigned lane) { return uint32_t{1} << lane; };
  auto matches = [&](const Operand *op) {
    // The GFX11 source may substitute v0 in some or all descriptors.
    return op && source_operand_contains(inst, *op, {RegClass::VGPR, operand.index, 1}, {}, arch);
  };
  if (name.starts_with("v_readlane") || name.starts_with("v_writelane")) {
    const auto lane = path_dword(single_lane_selector(inst), facts);
    return lane ? std::optional<bool>{bool(produced & lane_bit(*lane & 31))} : std::nullopt;
  }
  if (operand.first_lane) {
    // With the same nonempty mask, the first active lane necessarily
    // participated in the producer. Its index need not be known.
    if (masks.unchanged_issue_exec && masks.exec == true) {
      return true;
    }
    if (!active || masks.exec_lanes.exact) {
      return bool(produced & lane_bit(active ? std::countr_zero(active) : 0));
    }
    if (!masks.exec && (produced & 1u)) {
      return std::nullopt;
    }
    if (complementary || !(produced & active)) {
      return false;
    }
    return std::nullopt;
  }
  if (!active) {
    return false;
  }

  RegisterModifiers m;
  inst.amdgpu_register_modifiers(m);
  const bool dpp = m.dpp || m.dpp8;
  amdgpu::dpp::DppPlan plan;
  if (dpp) {
    plan = m.dpp ? amdgpu::dpp::make_dpp_plan(32, m.control, m.row_mask, m.bank_mask, m.bound_ctrl,
                                              m.fi, active, m.inactive_uses_bound_ctrl)
                 : amdgpu::dpp::make_dpp8_plan(32, m.control, m.fi, active);
  }
  bool unknown = false;
  for (unsigned dest = 0; dest < 32; ++dest) {
    const uint32_t lane = lane_bit(dest);
    if (!(active & lane)) {
      continue;
    }
    // A complementary mask excludes a same-lane access. It can still
    // select a different, inactive source when fetch-inactive is enabled.
    auto hit = [&](uint32_t sources, bool require_active, bool proven = true) {
      if (require_active) {
        sources = complementary ? 0 : sources & active;
      } else if (complementary) {
        sources &= ~lane;
      }
      if (!(produced & sources)) {
        return false;
      }
      if (!proven) {
        unknown = true;
      }
      return proven;
    };
    if (m.exec_whole_quads || name == "lds_param_load") {
      // Both opcodes write complete active quads. LDS_DIRECT_LOAD also
      // requires a valid data type and alignment in M0.
      if (hit(0xfu << (dest & ~3u), false, name == "lds_param_load")) {
        return true;
      }
      continue;
    }
    const auto kind = m.valu_permutation;
    if (kind != ValuPermutation::None) {
      if (kind == ValuPermutation::Perm64) {
        continue; // XOR 32 is outside wave32.
      }
      const unsigned row = (dest & ~15u) ^ (kind == ValuPermutation::X16 ? 16u : 0u);
      const auto *control = inst.src_operand((dest & 15) < 8 ? 1 : 2);
      if (!write && matches(control) && hit(1u, false)) {
        return true;
      }
      const auto selector = path_dword(control, facts);
      const uint32_t sources =
          selector ? lane_bit(valu_permutation_source(kind, dest,
                                                      (*selector >> ((dest & 7) * 4)) & 15, 16, 32))
                   : 0xffffu << row;
      if (write) {
        if ((m.fi || m.bound_ctrl || (sources & active)) &&
            hit(lane, true, m.fi || m.bound_ctrl || selector.has_value())) {
          return true;
        }
      } else if (matches(inst.src_operand(0)) && hit(sources, !m.fi, selector.has_value())) {
        return true;
      }
      continue;
    }
    if (write) {
      if ((!dpp || (plan.row_bank_mask & plan.source_write_mask & lane)) && hit(lane, true)) {
        return true;
      }
      continue;
    }
    const auto ds = m.ds_permutation;
    if (ds != DsPermutation::None) {
      if (matches(m.src1) && hit(lane, true)) {
        return true;
      }
      if (matches(m.src0)) {
        if (ds == DsPermutation::Swizzle &&
            hit(lane_bit(ds_swizzle_lane(dest, m.ds_offset)), true)) {
          return true;
        }
        if (ds == DsPermutation::Permute && hit(lane, true)) {
          return true;
        }
        if (ds == DsPermutation::Bpermute) {
          hit(active, true, false);
        }
      }
      continue;
    }
    for (int i = 0; i < inst.num_src_operands(); ++i) {
      const auto *op = inst.src_operand(i);
      if (!inst.tracks_explicit_source(i) || !matches(op)) {
        continue;
      }
      if (dpp && op == m.src0) {
        if ((plan.physical_read_dest_mask & lane) &&
            hit(lane_bit(plan.source_lanes[dest]), !m.fi)) {
          return true;
        }
      } else if (dpp && op == m.dpp_masked_compare_rhs) {
        if ((plan.row_bank_mask & plan.source_write_mask & lane) && hit(lane, true)) {
          return true;
        }
      } else if (name.starts_with("v_interp_") &&
                 (i == 0 || (i == 2 && !name.starts_with("v_interp_p2")))) {
        const unsigned part = i == 2 ? 0 : name.starts_with("v_interp_p2") ? 2 : 1;
        if (hit(lane_bit((dest & ~3u) + part), false)) {
          return true;
        }
      } else if (hit(lane, true)) {
        return true;
      }
    }
  }
  return unknown ? std::nullopt : std::optional<bool>{false};
}

// A mask can protect both an unconditional tensor issue and a later zero wait.
// Follow only the existence of one shared lane, so unrelated branch predicates
// and partial waits cannot multiply the cost of proving the full drain.
bool Analyzer::guarded_tensor_drain(uint64_t producer, uint64_t consumer,
                                    std::span<const size_t> consumers) {
  if (!current_kernel_ || wavefront_size_ != 32 || !current_kernel_->min_sgprs ||
      source_allocation_may_change_ || track_gpr_index_ || cfg_has_unknown_successor_) {
    return false;
  }
  // Spend the extra search only at joins where one arm contains a drain.
  const auto drains = [](const CfgInstructionView &view) {
    return view.zero_wait_counters & (uint64_t{1} << counter_index(WaitCounterKind::Tensor));
  };
  const auto has_drain_arm = [&](size_t block) {
    const auto &pred = cfg_views_[block].predecessors;
    return pred.size() > 1 && std::ranges::any_of(pred, [&](size_t p) {
             return std::ranges::any_of(cfg_views_[p].instructions, drains);
           });
  };
  if (!std::ranges::any_of(consumers, has_drain_arm)) {
    return false;
  }
  // Count every tensor issue so all producers at this join share the proof.
  const auto [found, inserted] = tensor_drain_cache_.try_emplace(consumer, false);
  if (inserted) {
    found->second = prove_tensor_drain(consumer, std::nullopt);
  }
  // An outstanding operation need not conflict with this consumer.
  // Keep the producer-specific proof if another arm can leave work pending.
  return found->second || prove_tensor_drain(consumer, producer);
}

bool Analyzer::prove_tensor_drain(uint64_t consumer, std::optional<uint64_t> producer) const {
  const auto tensor = uint64_t{1} << counter_index(WaitCounterKind::Tensor);
  using Slot = std::optional<uint16_t>;
  // The guard is a known nonempty intersection of a scalar mask with EXEC,
  // or with an earlier EXEC held in the saved register.
  using State = std::tuple<size_t, bool, Slot, Slot, uint64_t, std::set<uint16_t>>;
  std::vector<State> work;
  std::set<State> seen;
  for (size_t b = 0; b < cfg_views_.size(); ++b) {
    if (cfg_views_[b].is_entry) {
      work.emplace_back(b, false, Slot{}, Slot{}, 0, std::set<uint16_t>{});
    }
  }
  if (work.empty()) {
    return false;
  }
  constexpr size_t kMaxInstructions = 16384;
  size_t visits = 0;
  while (!work.empty()) {
    auto state = std::move(work.back());
    work.pop_back();
    if (!seen.insert(state).second) {
      continue;
    }
    auto &[b, pending, guard, saved, delayed, destinations] = state;
    const auto &block = cfg_views_[b];
    auto scalar = [&](const Operand *op) -> Slot {
      const auto reg = op ? op->to_register_ref() : std::nullopt;
      if (reg && reg->cls == RegClass::SGPR && reg->width == 1 &&
          reg->index < current_kernel_->min_sgprs && reg->index < amdgpu::kVccSelectorFirst &&
          !destinations.contains(reg->index)) {
        return reg->index;
      }
      return {};
    };
    // Only recognize an AND and its conditional branch in the same block.
    Slot tested;
    bool through_vcc = false;
    for (const auto &v : block.instructions) {
      if (++visits > kMaxInstructions || (pending && v.section_offset == consumer)) {
        return false;
      }
      if (v.zero_wait_counters & tensor) {
        pending = false;
      }
      if ((v.issued_counters & tensor) && (!producer || v.section_offset == *producer)) {
        pending = true;
      }
      const auto &inst = *v.instruction;
      const auto op = inst.mnemonic();
      if ((inst.is_vskip_affected() && v.vector_skip != false) || (inst.flags() & INDIRECT_CALL) ||
          op.starts_with("s_call") || op.starts_with("s_swappc") || op.starts_with("s_setpc") ||
          op.starts_with("s_set_pc") || op.starts_with("s_rfe") || op.starts_with("s_trap") ||
          op.find("movrel") != std::string_view::npos) {
        return false;
      }
      // A load may arrive after a later synchronous write to the same
      // SGPR. Keep its destinations ineligible until a full drain.
      if (v.scalar_result_dest_exec || v.scalar_result_dest_scc || v.scalar_result_dest_vcc ||
          v.scalar_result_dest_unknown) {
        return false;
      }
      delayed &= ~v.zero_wait_counters;
      if (!delayed) {
        destinations.clear();
      }
      delayed |= v.issued_scalar_result_counters;
      destinations.insert(v.scalar_result_dest_sgprs.begin(), v.scalar_result_dest_sgprs.end());
      if (guard || tested) {
        const auto defs = path_scalar_defs(v);
        const auto clobbered = [&](Slot slot) {
          return slot &&
                 (destinations.contains(*slot) || std::ranges::find(defs, *slot) != defs.end());
        };
        if (clobbered(guard) || clobbered(saved)) {
          guard.reset();
          saved.reset();
        }
        if (clobbered(tested)) {
          tested.reset();
        }
      }
      if (v.invalidates_exec ||
          (through_vcc ? v.invalidates_vcc_condition
                       : v.invalidates_scc && !is_scc_conditional_branch(op))) {
        tested = {};
      }
      // Restoring even a superset of the saved lanes preserves nonemptiness.
      if (v.invalidates_exec && guard) {
        if (!saved) {
          if (saves_old_exec_b32(op)) {
            saved = scalar(inst.dst_operand(0));
          }
          if (!saved) {
            guard = {};
          }
        } else if ((op == "s_mov_b32" || op == "s_or_b32") &&
                   low_selector(inst.dst_operand(0), amdgpu::kExecSelectorFirst)) {
          for (int i = 0; i < inst.num_src_operands(); ++i) {
            if (scalar(inst.src_operand(i)) == saved) {
              saved.reset();
              break;
            }
          }
        }
      }
      if (op == "s_and_b32") {
        const auto *dst = inst.dst_operand(0);
        through_vcc = low_selector(dst, amdgpu::kVccSelectorFirst);
        tested.reset();
        if (through_vcc || scalar(dst)) {
          for (unsigned i = 0; i < 2; ++i) {
            if (low_selector(inst.src_operand(i), amdgpu::kExecSelectorFirst)) {
              tested = scalar(inst.src_operand(1 - i));
            }
          }
        }
      }
    }
    for (size_t next : block.successors) {
      Slot fact = guard;
      Slot backup = saved;
      if (tested) {
        const auto &last = block.instructions.back();
        const auto &branch = *last.instruction;
        const auto name = branch.mnemonic();
        const auto delta = branch.branch_offset_bytes();
        const auto fall = last.section_offset + branch.size();
        const auto dest = cfg_views_[next].block->start_offset();
        if ((through_vcc ? mask_branch_class(name) == RegClass::VCC
                         : is_scc_conditional_branch(name)) &&
            delta && *delta && (dest == fall || dest == fall + *delta)) {
          const bool nonempty = (dest != fall) == (name.ends_with("nz") || name.ends_with("1"));
          if (!nonempty && guard == tested && !saved) {
            continue;
          }
          if (nonempty && (!pending || !guard)) {
            fact = tested;
            backup.reset();
          }
        }
      }
      if (work.size() + seen.size() >= kMaxInstructions) {
        return false;
      }
      work.emplace_back(next, pending, fact, backup, delayed, destinations);
    }
  }
  return true;
}

// Snapshot of the last replay before it entered a block containing either
// endpoint. Preserve the frontier, visited states and charges together.
struct Analyzer::ReplayPrefix {
  struct SearchState {
    size_t block_index = 0;
    size_t inst_index = 0;
    bool pending = false;
    PathProgress progress;
    ScalarConstraints constraints;
    std::optional<SccPredicate> scc_predicate;
    std::optional<uint32_t> constraint_id = std::nullopt;
    PathMasks masks{};
    bool crossed_wait = false;
    ParityStep parity{15, 15, 15};
  };

  // Several nearby instructions often see the same path facts. Store their
  // visited bits together, keeping instruction boundaries and budget charges
  // independent even when the facts match.
  struct SearchKey {
    size_t position_group;
    uint32_t progress_id;
    uint32_t constraint_id;
    bool pending;
    bool crossed_wait;
    bool operator==(const SearchKey &) const = default;
  };
  struct SearchHash {
    static size_t combine(size_t hash, std::initializer_list<size_t> values) noexcept {
      for (size_t value : values) {
        hash ^= value + 0x9e3779b9u + (hash << 6) + (hash >> 2);
      }
      return hash;
    }

    size_t operator()(const SearchKey &key) const noexcept {
      return combine(key.position_group * 4 + 2 * key.pending + key.crossed_wait,
                     {key.progress_id, key.constraint_id});
    }

    size_t operator()(const PathProgress &progress) const noexcept {
      return combine(progress.age,
                     {progress.core, progress.inherited_window,
                      progress.core_scalar_result.value_or(UINT8_MAX), progress.store_age,
                      progress.expert_enabled, progress.source_implies_nonempty_exec,
                      progress.crossed_exec_expansion, progress.trans_slot_ready,
                      progress.trans_exec_covered,
                      std::hash<std::bitset<128>>{}(progress.trans_saved_exec_covered),
                      progress.younger_source_primaries, progress.gfx10_younger_ds,
                      progress.gfx10_ds_source_active,
                      std::hash<std::bitset<128>>{}(progress.saved_source_exec)});
    }
  };

  struct Rules {
    size_t producer_block;
    size_t consumer_block;
    WaitCounterKind counter;
    bool track_masks;
    bool track_exec_source;
    bool track_saved_exec;
    bool expert;
    bool resolve_scratch_relative;
    bool operator==(const Rules &) const = default;
  };

  static constexpr size_t kPositionsPerGroup = 256;

  explicit ReplayPrefix(std::pmr::memory_resource *nodes)
      : constraint_ids(nodes), progress_ids(nodes), visited(nodes) {}

  Rules rules{};
  std::vector<SearchState> frontier;
  std::pmr::unordered_map<std::string, uint32_t> constraint_ids;
  std::pmr::unordered_map<PathProgress, uint32_t, SearchHash> progress_ids;
  std::pmr::unordered_map<SearchKey, std::bitset<kPositionsPerGroup>, SearchHash> visited;
  size_t states_processed = 0;
};

std::optional<bool> Analyzer::has_cfg_path_with_event_pending(
    const PendingEvent &event, uint64_t consumer_offset, rocjitsu::IsaFamily arch,
    bool before_target, bool requires_active_lane, uint32_t minimum_younger,
    std::optional<WaitRange> weakened, std::optional<LaneOperand> lane_operand,
    bool scalar_full_drains_only, bool track_younger_predicates,
    std::optional<MaskedSccPredicate> masked_guard, std::optional<LoopParity> parity,
    std::optional<WaitcheckAccessKind> query_access, std::optional<unsigned> source_lookback,
    bool include_post_issue_repeats) {
  include_post_issue_repeats &= !scalar_full_drains_only && !track_younger_predicates;
  const bool producer_root = source_lookback.has_value();
  const bool partial_trans = event.partial_trans_write;
  const bool rdna3_trans_root = producer_root && arch == rocjitsu::IsaFamily::Rdna3 &&
                                event.counter == WaitCounterKind::VaVdst;
  requires_active_lane |= lane_operand.has_value() || partial_trans;
  if (cfg_views_.empty()) {
    return std::nullopt;
  }

  // A guarded barrier arrive ages an older ASYNC load only on a nonempty
  // EXEC edge. Its LDS memory-order dependency has no masked register operand.
  const bool track_async_issue =
      event.counter == WaitCounterKind::Async && cfg_has_exec_guards_ &&
      (event.kind == WaitEventKind::AsyncLdsLoad || event.kind == WaitEventKind::AsyncBarrier);

  const bool expert = !partial_trans && amdgpu::supports_expert_scheduling(arch) &&
                      (event.counter == WaitCounterKind::VaVdst ||
                       (event.counter == WaitCounterKind::VmVsrc &&
                        event.kind != WaitEventKind::Gfx10ScalarSource));
  const bool track_core_scalar =
      event.counter == WaitCounterKind::VaVdst && !event.check_uses &&
      (event.kind == WaitEventKind::ValuCore || event.kind == WaitEventKind::ValuMatrix) &&
      target_ == ROCJITSU_CODE_TARGET_GFX1250 && wavefront_size_ == 32;
  const unsigned sgprs = current_kernel_ && current_kernel_->min_sgprs ? current_kernel_->min_sgprs
                                                                       : amdgpu::kVccSelectorFirst;
  const bool cdna5_short_trans =
      is_short_cdna5_trans_event(event, arch) && !cfg_has_unknown_successor_;
  std::optional<RegisterRef> trans_output;
  if (cdna5_short_trans && event.check_uses && event.regs.get().size() == 1) {
    event.regs.get().for_each([&](RegisterRef reg) {
      if (reg.cls == RegClass::VGPR) {
        trans_output = reg;
      }
    });
  }
  const bool scratch_guard = !scalar_full_drains_only && has_guarded_scratch_result(event);
  const bool resolve_scratch_relative = scratch_guard && cfg_can_resolve_scratch_relative_;
  // A branch can place the native DS wait outside the producer/consumer
  // offset interval. Only a straight-line path can use that interval.
  const bool may_drain_native_ds =
      !before_target && !cfg_has_unknown_successor_ && arch == rocjitsu::IsaFamily::Rdna1 &&
      event.kind == WaitEventKind::Gfx10ScalarSource &&
      event.instruction.str().starts_with("ds_") && !cfg_ds_wait_offsets_.empty();
  // A mapped-pointer check may rule out the entire issuing block,
  // even if the producer and scalar overwrite are adjacent.
  const bool pc_guard = !before_target && !weakened &&
                        event.kind == WaitEventKind::Gfx10ScalarSource &&
                        !nonnull_pc_guards_.empty();
  // Every consumer in a neutral run observes the same pending-event state.
  // Reuse one path query for the run instead of repeating the CFG search for
  // every arithmetic use of the same asynchronous load. A producer between
  // the run's start and the consumer, or additional overlapping contexts,
  // prevents this equivalence. Producers later in the block are safe too:
  // their loop-carried state is unchanged throughout this prefix of the run.
  if (!before_target && !requires_active_lane && !weakened && !expert && !scratch_guard) {
    const auto query = path_query_starts_.find(consumer_offset);
    if (query != path_query_starts_.end() && query->second.offset < consumer_offset &&
        (event.section_offset < query->second.offset || event.section_offset > consumer_offset)) {
      const auto start = path_query_starts_.find(query->second.offset);
      if (start != path_query_starts_.end() && start->second.contexts == query->second.contexts) {
        consumer_offset = query->second.offset;
      }
    }
  }
  const auto cache_key = std::tuple{event.section_offset,
                                    consumer_offset,
                                    event.counter,
                                    before_target,
                                    requires_active_lane,
                                    minimum_younger,
                                    weakened,
                                    lane_operand,
                                    scalar_full_drains_only,
                                    track_younger_predicates,
                                    include_post_issue_repeats,
                                    masked_guard,
                                    parity,
                                    expert ? event.kind : WaitEventKind::Unknown,
                                    expert && !event.regs.none(),
                                    expert ? event.wmma_wait_states : uint8_t{0},
                                    event.counter == WaitCounterKind::VaVdst && event.check_uses,
                                    trans_output ? trans_output->index : UINT16_MAX,
                                    query_access == WaitcheckAccessKind::Use,
                                    source_lookback};
  if (auto cached = feasible_path_cache_.find(cache_key); cached != feasible_path_cache_.end()) {
    return cached->second;
  }

  // The dataflow state passed to the current instruction already proves
  // that an earlier event in the same straight-line block is still pending.
  // Avoid launching the path-sensitive CFG search for the overwhelmingly
  // common compiler pattern of a wait shortly after its producer.
  if (!cdna5_short_trans && !track_core_scalar && !requires_active_lane && !track_async_issue &&
      !weakened && !scratch_guard && !pc_guard && current_cfg_view_index_ &&
      *current_cfg_view_index_ < cfg_views_.size()) {
    const BasicBlock *current_block = cfg_views_[*current_cfg_view_index_].block;
    if (current_block != nullptr && event.section_offset < consumer_offset &&
        event.section_offset >= current_block->start_offset() &&
        consumer_offset < current_block->end_offset()) {
      const auto ds_wait = std::ranges::upper_bound(cfg_ds_wait_offsets_, event.section_offset);
      if (!may_drain_native_ds || ds_wait == cfg_ds_wait_offsets_.end() ||
          *ds_wait >= consumer_offset) {
        feasible_path_cache_[cache_key] = true;
        return true;
      }
    }
  }

  // RDNA1 scalar-source capture ends at the next VALU. Even when the
  // dispatch prefix exceeds the replay budget, this window can be small.
  // Only use a producer-rooted search to disprove a path. A positive or
  // inconclusive result still needs the original entry predicates.
  // A dominating producer may still reach the wait only through a VALU.
  // Check that window before accepting dominance as a witness.
  if (!producer_root && !weakened && !requires_active_lane && arch == rocjitsu::IsaFamily::Rdna1 &&
      event.kind == WaitEventKind::Gfx10ScalarSource && current_kernel_ && wavefront_size_ == 32 &&
      cfg_has_exec_guards_ && !cfg_has_unknown_successor_ &&
      (before_target || query_access == WaitcheckAccessKind::Def)) {
    for (unsigned lookback : {0u, 3u}) {
      if (has_cfg_path_with_event_pending(event, consumer_offset, arch, before_target, false, 0, {},
                                          {}, false, false, {}, {}, query_access, lookback,
                                          include_post_issue_repeats) == false) {
        return feasible_path_cache_[cache_key] = false;
      }
    }
  }

  const std::vector<size_t> producer_block_indices =
      cfg_block_indices_containing(event.section_offset);
  if (before_target && !producer_root && minimum_younger == 0 && !track_async_issue &&
      !cdna5_short_trans && !track_core_scalar && current_cfg_view_index_ &&
      *current_cfg_view_index_ < cfg_views_.size() &&
      std::ranges::any_of(producer_block_indices, [&](size_t producer_block_index) {
        return cfg_block_dominates(producer_block_index, *current_cfg_view_index_);
      })) {
    feasible_path_cache_[cache_key] = true;
    return true;
  }
  const std::vector<size_t> consumer_block_indices = cfg_block_indices_containing(consumer_offset);
  if (producer_block_indices.empty() || consumer_block_indices.empty()) {
    return std::nullopt;
  }

  // The one-slot rule closes the TRANS source-read coexecution window. Its
  // output can then be forwarded to ordinary VALU, but a non-VALU consumer
  // still needs VA completion before reading the register file.
  const bool trans_valu_consumer =
      cdna5_short_trans && !before_target &&
      std::ranges::all_of(consumer_block_indices, [&](size_t block_index) {
        const auto &instructions = cfg_views_[block_index].instructions;
        const auto found = std::ranges::lower_bound(instructions, consumer_offset, {},
                                                    &CfgInstructionView::section_offset);
        return found != instructions.end() && found->section_offset == consumer_offset &&
               (found->instruction->flags() & VALU) && is_vector_alu(*found->instruction) &&
               !found->instruction->is_transcendental();
      });
  const bool track_trans_overwrite =
      trans_output && !trans_valu_consumer && !before_target && requires_active_lane &&
      query_access == WaitcheckAccessKind::Use && current_kernel_ && wavefront_size_ == 32;

  // One issued VALU slot closes the TRANS source-read window and permits
  // ordinary VALU forwarding. Decode every producer context so a banked
  // operand cannot be missed at a join.
  RegisterSet trans_uses;
  RegisterSet trans_defs;
  bool trans_registers_known = cdna5_short_trans;
  if (cdna5_short_trans) {
    for (size_t block_index : producer_block_indices) {
      const auto &instructions = cfg_views_[block_index].instructions;
      const auto found = std::ranges::lower_bound(instructions, event.section_offset, {},
                                                  &CfgInstructionView::section_offset);
      if (found == instructions.end() || found->section_offset != event.section_offset) {
        trans_registers_known = false;
        break;
      }
      const auto du =
          inst_def_use_for_waitcheck(*found->instruction, found->vgpr_msb, arch, wavefront_size_);
      trans_uses |= du.uses.vector_only();
      trans_defs |= du.defs.vector_only();
    }
    trans_registers_known &= !trans_defs.none();
  }
  auto full_trans_output_overwrite = [&](const CfgInstructionView &view, const WaitDefUse &du) {
    const Instruction &inst = *view.instruction;
    if (!track_trans_overwrite || isa_properties(arch).mode_has_gpr_idx_en || !trans_output ||
        !(inst.flags() & VALU) || !(inst.flags() & DIRECT_REGISTER_ACCESSES) ||
        (inst.flags() & (MATRIX_REGISTER_ACCESSES | IGNORES_EXEC | PREDICATED_DEF)) ||
        inst.is_transcendental() || view.vector_skip != false || !view.vgpr_msb.known ||
        du.uses.contains(*trans_output) || !du.defs.contains(*trans_output)) {
      return false;
    }
    amdgpu::RegisterModifiers modifiers;
    inst.amdgpu_register_modifiers(modifiers);
    if (modifiers.dpp || modifiers.dpp8 || modifiers.sdwa || modifiers.exec_whole_quads ||
        modifiers.ds_permutation != amdgpu::DsPermutation::None ||
        modifiers.valu_permutation != amdgpu::ValuPermutation::None) {
      return false;
    }
    for (int i = 0; i < inst.num_dst_operands(); ++i) {
      const Operand *dst = inst.dst_operand(i);
      if (!dst || dst->register_byte_mask() != 0xf || dst->preserve_unwritten_bytes()) {
        continue;
      }
      auto ref = register_operand(*dst, arch);
      if (!ref || ref->cls != RegClass::VGPR) {
        continue;
      }
      if (dst->vgpr_msb_role() != amdgpu::VgprMsbRole::None) {
        ref->index =
            static_cast<uint16_t>(ref->index + view.vgpr_msb.for_role(dst->vgpr_msb_role()) * 256u);
      }
      if (ref->index <= trans_output->index && trans_output->index - ref->index < ref->width) {
        return true;
      }
    }
    return false;
  };

  const SharedReachability consumer_reaching = reachable_blocks(consumer_block_indices, false);
  const auto &can_reach_consumer = *consumer_reaching;
  const bool producer_can_reach_consumer =
      std::ranges::any_of(producer_block_indices, [&](size_t producer_block_index) {
        return can_reach_consumer[producer_block_index] != 0;
      });
  if (!producer_can_reach_consumer) {
    feasible_path_cache_[cache_key] = false;
    return false;
  }

  if (event.counter == WaitCounterKind::Tensor && !before_target && !weakened &&
      guarded_tensor_drain(event.section_offset, consumer_offset, consumer_block_indices)) {
    return feasible_path_cache_[cache_key] = false;
  }

  const SharedReachability producer_reaching = reachable_blocks(producer_block_indices, false);
  const SharedReachability producer_reachable = reachable_blocks(producer_block_indices, true);
  const auto &can_reach_producer = *producer_reaching;
  const auto &reachable_from_producer = *producer_reachable;

  // Tests before issue can select the producer. Repeated tests after issue
  // can tie a younger operation to the partial wait that depends on it.
  using PredicateKey = std::tuple<SccPredicate::Kind, uint16_t, uint32_t>;
  std::set<PredicateKey> predicates_before_producer;
  std::set<PredicateKey> predicates_after_producer;
  std::set<PredicateKey> lower_address_successor_predicates;
  std::set<PredicateKey> repeated_after_producer;
  std::set<uint16_t> split_counts;
  // The CFG is immutable during these searches. Index scalar comparisons
  // once rather than re-decoding every instruction for every event pair.
  std::set<PredicateKey> relevant_predicates;
  // A single SCC comparison can guard two visits to a VMEM producer.
  // Only track literal assignments for one equality register in its loop.
  const bool find_cyclic_vmem_guard = track_younger_predicates && current_kernel_ &&
                                      cfg_has_exec_guards_ && arch == rocjitsu::IsaFamily::Cdna3 &&
                                      event.counter == WaitCounterKind::Load &&
                                      event.kind == WaitEventKind::VmemNoSamplerLoad;
  std::set<uint16_t> cyclic_guard_registers;
  for (const auto &[block_index, section_offset, predicate] : path_predicates_) {
    const PredicateKey key{predicate.kind, predicate.sgpr, predicate.value};
    if (predicate.kind == SccPredicate::Kind::LeUnsignedImm && !track_younger_predicates) {
      continue;
    }
    if (can_reach_producer[block_index] != 0 && section_offset < event.section_offset) {
      predicates_before_producer.insert(key);
    }
    if (reachable_from_producer[block_index] == 0 || can_reach_consumer[block_index] == 0) {
      continue;
    }
    if (section_offset < event.section_offset) {
      // A successor at a lower address can still run after issue. If it
      // cannot return to the producer, it is safe to count as a later test.
      if (include_post_issue_repeats && can_reach_producer[block_index] == 0 &&
          !lower_address_successor_predicates.insert(key).second) {
        repeated_after_producer.insert(key);
      }
      continue;
    }
    const bool repeated = !predicates_after_producer.insert(key).second;
    if (include_post_issue_repeats && repeated) {
      repeated_after_producer.insert(key);
    }
    if (track_younger_predicates && section_offset <= consumer_offset) {
      if (repeated) {
        relevant_predicates.insert(key);
      }
      if (predicate.kind == SccPredicate::Kind::LeUnsignedImm) {
        split_counts.insert(predicate.sgpr);
      }
      if (find_cyclic_vmem_guard && predicate.kind == SccPredicate::Kind::EqImm &&
          std::ranges::any_of(producer_block_indices, [&](size_t producer) {
            return cfg_component_[producer] == cfg_component_[block_index] &&
                   std::ranges::any_of(cfg_views_[producer].predecessors, [&](size_t pred) {
                     return cfg_component_[pred] == cfg_component_[producer];
                   });
          })) {
        cyclic_guard_registers.insert(predicate.sgpr);
      }
    }
  }
  for (const auto &key : lower_address_successor_predicates) {
    if (predicates_before_producer.contains(key) || predicates_after_producer.contains(key)) {
      repeated_after_producer.insert(key);
    }
  }
  // The same count can skip younger issues at equality and select its
  // consuming unroll stage with an upper bound. Use the existing scalar
  // constraints on both arms, without tracing arithmetic across a write.
  if (!split_counts.empty()) {
    for (const auto &[kind, reg, value] : predicates_after_producer) {
      if (split_counts.contains(reg) &&
          (kind == SccPredicate::Kind::EqImm || kind == SccPredicate::Kind::LeUnsignedImm)) {
        relevant_predicates.emplace(kind, reg, value);
      }
    }
  }
  const std::optional<uint16_t> cyclic_guard =
      cyclic_guard_registers.size() == 1 ? std::optional<uint16_t>{*cyclic_guard_registers.begin()}
                                         : std::nullopt;
  if (track_younger_predicates && !cyclic_guard &&
      (relevant_predicates.empty() || (before_target && minimum_younger != 0))) {
    return feasible_path_cache_[cache_key] = true;
  }
  std::ranges::set_intersection(predicates_before_producer, predicates_after_producer,
                                std::inserter(relevant_predicates, relevant_predicates.end()));
  const size_t original_predicate_count = relevant_predicates.size();
  relevant_predicates.merge(repeated_after_producer);
  const bool added_predicates = relevant_predicates.size() != original_predicate_count;
  if (added_predicates) {
    // Repeated tests after issue only refine a path that the original
    // predicates admit. Keep the original answer if it is a disproof or the
    // search ran out of states. If the expanded search runs out of states,
    // the query stays inconclusive: the path that the original predicates
    // admit may contradict a repeated test.
    const auto original = has_cfg_path_with_event_pending(
        event, consumer_offset, arch, before_target, requires_active_lane, minimum_younger,
        weakened, lane_operand, scalar_full_drains_only, track_younger_predicates, masked_guard,
        parity, query_access, source_lookback, /*include_post_issue_repeats=*/false);
    if (original != true) {
      return feasible_path_cache_[cache_key] = original;
    }
  }
  // Scalar memory is unordered, so a zero wait discharges its result on a
  // particular path. Wave32 EXEC_LO and VCC_LO each describe the whole wave.
  const bool track_masks =
      requires_active_lane || weakened || track_async_issue || cyclic_guard || expert ||
      scratch_guard || pc_guard ||
      // GFX10 memory sources issue even with empty EXEC. Track branch
      // masks to reject infeasible paths without requiring active lanes.
      (event.kind == WaitEventKind::Gfx10ScalarSource && current_kernel_ && wavefront_size_ == 32 &&
       cfg_has_exec_guards_) ||
      (!before_target && event.kind == WaitEventKind::Smem && event.counter != WaitCounterKind::X &&
       current_kernel_ && wavefront_size_ == 32 && cfg_has_mask_branches_);
  // A comparison before a scalar load drains may observe a different value
  // from a later comparison, even on paths that never change EXEC. Without
  // mask tracking, a pending destination matters only if a correlated
  // comparison or the masked or parity proof reads it. Dropping the others
  // keeps unrelated scalar loads from multiplying the replay states.
  std::vector<uint16_t> correlated_sgprs;
  if (!track_masks) {
    for (const auto &[kind, reg, value] : relevant_predicates) {
      correlated_sgprs.push_back(reg);
    }
    if (masked_guard) {
      correlated_sgprs.push_back(masked_guard->source);
    }
    if (parity) {
      correlated_sgprs.push_back(parity->saved);
      correlated_sgprs.push_back(parity->live);
    }
    std::ranges::sort(correlated_sgprs);
    const auto duplicates = std::ranges::unique(correlated_sgprs);
    correlated_sgprs.erase(duplicates.begin(), duplicates.end());
  }
  const bool track_scalar_results = track_masks || !correlated_sgprs.empty();
  const bool track_exec_source =
      track_masks && wavefront_size_ == 32 &&
      (partial_trans ||
       ((arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
        has_gfx11_exec_masked_result(event)));
  const bool track_gfx10_ds_completion = track_masks && may_drain_native_ds;
  const bool track_rdna1_ds_result = producer_root && event.kind == WaitEventKind::Ds;
  // A restored dispatch mask can guarantee the core issues after a WMMA
  // even if the save and restore both precede the matrix instruction.
  const bool track_matrix_saved_exec =
      track_core_scalar && event.kind == WaitEventKind::ValuMatrix && event.wmma_wait_states &&
      current_kernel_ && cfg_has_saved_source_exec_ && !cfg_has_unknown_successor_;
  const bool track_saved_exec =
      track_matrix_saved_exec ||
      (rdna1_saved_exec_enabled_ &&
       ((track_masks && event.kind == WaitEventKind::Gfx10ScalarSource) || track_rdna1_ds_result));
  if (relevant_predicates.empty() && !cfg_has_constant_scc_ && !track_masks && !masked_guard &&
      !parity) {
    // Without a supported repeated scalar predicate there is no correlation
    // for the path filter to prove. The converged dataflow state already
    // established a structural path on which this event remains pending.
    feasible_path_cache_[cache_key] = true;
    return true;
  }

  using SearchState = ReplayPrefix::SearchState;
  constexpr uint32_t kMaxTrackedAge = 255;
  constexpr size_t kMaxPathSearchStates = 200000;
  constexpr size_t kMaxSourceWindowStates = 256;
  const size_t max_path_states = producer_root ? kMaxSourceWindowStates : kMaxPathSearchStates;
  const bool cdna3_vmem_pending =
      arch == rocjitsu::IsaFamily::Cdna3 && event.counter == WaitCounterKind::Load;
  const uint32_t cdna3_vmem_capacity =
      cdna3_vmem_pending ? maximum_dependency_wait(arch, event.counter).value() + 1 : 0;
  bool unknown_lane_witness = false;
  std::pmr::monotonic_buffer_resource nodes{std::pmr::new_delete_resource()};
  ReplayPrefix search{&nodes};
  auto &worklist = search.frontier;
  if (producer_root) {
    // A nonempty mask branch may precede a short diamond before issue.
    // Move the frontier across every predecessor. Stop at dispatch
    // or a previous issue so each dynamic issue is rooted independently.
    std::set<size_t> roots(producer_block_indices.begin(), producer_block_indices.end());
    for (unsigned i = 0; i < *source_lookback; ++i) {
      std::set<size_t> next;
      for (size_t block : roots) {
        const auto &preds = cfg_views_[block].predecessors;
        if (cfg_views_[block].is_entry || std::ranges::any_of(preds, [&](size_t pred) {
              return std::ranges::find(producer_block_indices, pred) !=
                     producer_block_indices.end();
            })) {
          next.insert(block);
        } else {
          next.insert(preds.begin(), preds.end());
        }
      }
      if (next.size() > kMaxSourceWindowStates) {
        return feasible_path_cache_[cache_key] = std::nullopt;
      }
      roots = std::move(next);
    }
    for (size_t block : roots) {
      if (block >= cfg_inputs_.size()) {
        return feasible_path_cache_[cache_key] = std::nullopt;
      }
      // An EXEC guard can precede the whole window. Carry only nonemptiness
      // proved on every incoming edge, with no possible late write to EXEC.
      PathMasks masks;
      if (event.kind == WaitEventKind::Gfx10ScalarSource && rdna1_scalar_results_ &&
          cfg_inputs_[block].exec_nonzero) {
        masks.exec = true;
      }
      // Until a drain, let every scalar load overwrite its destination.
      const auto ds = counter_index(WaitCounterKind::Ds);
      if (rdna3_trans_root && !cfg_inputs_[block].pending[ds].empty()) {
        return feasible_path_cache_[cache_key] = std::nullopt;
      }
      if (cfg_inputs_[block].pending_smem[ds]) {
        if (!rdna1_scalar_results_) {
          return feasible_path_cache_[cache_key] = std::nullopt;
        }
        masks.scalar_pending_counters = uint64_t{1} << ds;
        masks.scalar_pending_sgprs.assign(rdna1_scalar_results_->begin(),
                                          rdna1_scalar_results_->end());
      }
      worklist.push_back({block, 0, false, {}, {}, std::nullopt, std::nullopt, std::move(masks)});
    }
  }
  for (size_t i = 0; !producer_root && i < cfg_views_.size(); ++i) {
    if (!cfg_views_[i].is_entry || !can_reach_producer[i]) {
      continue;
    }
    PathMasks masks;
    if ((track_masks || scalar_full_drains_only) && current_kernel_) {
      masks.exec = true;
    } else if (track_masks) {
      masks.scalar_pending_counters = UINT64_MAX;
      masks.scalar_pending_unknown = true;
    }
    worklist.push_back({i, 0, false, {}, {}, std::nullopt, std::nullopt, masks});
  }
  if (worklist.empty() && track_masks && current_kernel_) {
    feasible_path_cache_[cache_key] = true;
    return true;
  }
  if (worklist.empty()) {
    if (weakened) {
      return std::nullopt;
    }
    for (size_t producer_block_index : producer_block_indices) {
      PathMasks masks;
      masks.pending_scc_write_counters = UINT64_MAX;
      if (track_scalar_results) {
        masks.scalar_pending_counters = UINT64_MAX;
        masks.scalar_pending_unknown = true;
      }
      worklist.push_back(
          {producer_block_index, 0, false, {}, {}, std::nullopt, std::nullopt, masks});
    }
  }
  if (expert && !current_kernel_) {
    for (auto &root : worklist) {
      root.progress.expert_enabled = true;
    }
  }
  using SearchKey = ReplayPrefix::SearchKey;
  // Most instructions preserve scalar facts. Intern them only when they
  // change and reuse the lookup buffer. Only new keys need a stored copy.
  std::string constraint_key;
  auto &constraint_ids = search.constraint_ids;
  // Before issue, many visits have identical counter progress. Intern
  // it once and reuse the last lookup while equal. Rehash preserves
  // pointers to map elements.
  static_assert(kMaxPathSearchStates < UINT32_MAX && kMaxSourceWindowStates < UINT32_MAX);
  auto &progress_ids = search.progress_ids;
  const decltype(ReplayPrefix::progress_ids)::value_type *last_progress = nullptr;
  constexpr size_t kPositionsPerGroup = ReplayPrefix::kPositionsPerGroup;
  auto &visited = search.visited;
  decltype(ReplayPrefix::visited)::value_type *last_visit = nullptr;
  auto &states_processed = search.states_processed;

  const size_t producer_block = producer_block_indices.front();
  const size_t target_block = consumer_block_indices.front();
  const bool single_context_endpoints =
      producer_block_indices.size() == 1 && consumer_block_indices.size() == 1;
  const auto endpoint_index = [&](size_t block, uint64_t offset) {
    const auto &instructions = cfg_views_[block].instructions;
    const auto pos =
        std::ranges::lower_bound(instructions, offset, {}, &CfgInstructionView::section_offset);
    return pos != instructions.end() && pos->section_offset == offset
               ? static_cast<size_t>(pos - instructions.begin())
               : instructions.size();
  };
  const size_t target_index =
      consumer_block_indices.size() == 1 ? endpoint_index(target_block, consumer_offset) : 0;

  // A complete search bounds the last possible pending instruction in the
  // target block. Reuse this bound only when changing the target instruction
  // cannot change predicate selection, TRANS forwarding, or split a neutral
  // run. The search then takes the same paths and incurs the same charges.
  auto block_query = cache_key;
  std::get<1>(block_query) = target_block;
  // Replay derives these ages at issue and substitutes its own progress
  // before applying each wait. Match all remaining event facts exactly.
  const auto replay_event = [&] {
    auto request = event;
    request.min_younger = 0;
    request.min_younger_core = 0;
    return request;
  };
  bool record_range = false;
  size_t pending_end = 0;
  if (!track_younger_predicates && !producer_root && consumer_block_indices.size() == 1) {
    const auto &instructions = cfg_views_[target_block].instructions;
    if (target_index < instructions.size() &&
        instructions[target_index].neutral_run_end == target_index) {
      record_range = true;
      const auto it = pending_ranges_.find(event.section_offset);
      if (it != pending_ranges_.end() && it->second.end <= target_index &&
          it->second.query == block_query &&
          it->second.trans_valu_consumer == trans_valu_consumer &&
          it->second.event == replay_event()) {
        return feasible_path_cache_[cache_key] = false;
      }
    }
  }
  const size_t producer_index =
      single_context_endpoints ? endpoint_index(producer_block, event.section_offset) : 0;

  // For ordinary entry queries, only the producer's block determines which
  // successors to traverse until first issue. Neither endpoint can split a
  // neutral run or affect ages in the blocks preceding both. Match every
  // scalar transfer mode and leave specialized predicates on the full walk.
  const ReplayPrefix::Rules rules{producer_block_indices.front(),
                                  consumer_block_indices.front(),
                                  event.counter,
                                  track_masks,
                                  track_exec_source,
                                  track_saved_exec,
                                  expert,
                                  resolve_scratch_relative};
  bool record_prefix = producer_block_indices.size() == 1 && consumer_block_indices.size() == 1 &&
                       !producer_root && !scalar_full_drains_only && !track_gfx10_ds_completion &&
                       !pc_guard && !masked_guard && !parity && !cyclic_guard && !lane_operand &&
                       relevant_predicates.empty();
  if (record_prefix && replay_prefix_ && replay_prefix_->rules == rules) {
    record_prefix = false;
    search = *replay_prefix_;
  } else {
    replay_prefix_.reset();
  }

  auto can_continue_from = [&](size_t block_index, bool pending) {
    return pending ? can_reach_consumer[block_index] != 0 : can_reach_producer[block_index] != 0;
  };

  // A single continuation is always next in this depth-first search. Keep
  // its scalar facts in place and use the worklist for alternate paths.
  SearchState state;
  bool advance = false;
  const auto reset_event_progress = [&] {
    // Scheduling mode belongs to the path and survives issue and retirement.
    const bool enabled = state.progress.expert_enabled;
    state.progress = {};
    state.progress.expert_enabled = enabled;
  };
  // Successors with identical incoming facts need one copy per alternate
  // path. Follow the last successor first, just as with the LIFO worklist.
  const auto advance_to = [&](size_t successor) {
    if (advance) {
      worklist.push_back(state);
    }
    state.block_index = successor;
    state.inst_index = 0;
    advance = true;
  };
  while (advance || !worklist.empty()) {
    if (!advance) {
      state = std::move(worklist.back());
      worklist.pop_back();
    }
    advance = false;
    if (record_prefix && state.inst_index == 0 &&
        (state.block_index == rules.producer_block || state.block_index == rules.consumer_block)) {
      record_prefix = false;
      // Limit the optional copy, counting the visited entries and the
      // frontier including this state. Larger searches continue in place
      // with their original budget.
      constexpr size_t kMaxPrefixEntries = 4096;
      if (states_processed && visited.size() < kMaxPrefixEntries &&
          worklist.size() < kMaxPrefixEntries - visited.size()) {
        // Copy assignment keeps each table's allocator. The saved frontier
        // must outlive the local arena and include the state about to run.
        auto saved = std::make_shared<ReplayPrefix>(std::pmr::new_delete_resource());
        saved->frontier.reserve(worklist.size() + 1);
        *saved = search;
        saved->rules = rules;
        saved->frontier.push_back(state);
        replay_prefix_ = std::move(saved);
      }
    }
    if (state.progress.age > kMaxTrackedAge) {
      state.progress.age = kMaxTrackedAge;
    }
    if (!state.constraint_id) {
      auto &key = constraint_key;
      key.clear();
      append_constraints(key, state.constraints, state.scc_predicate);
      append_fields(key, ':', state.masks.pending_scc_write_counters);
      if (parity) {
        append_fields(key, static_cast<char>(state.parity.pairs),
                      static_cast<char>(state.parity.on_true),
                      static_cast<char>(state.parity.on_false));
      }
      const auto flag = [](std::optional<bool> value) { return !value ? '?' : *value ? '1' : '0'; };
      if (track_scalar_results) {
        const auto &masks = state.masks;
        append_fields(key, ':', masks.scalar_pending_counters);
        for (uint16_t reg : masks.scalar_pending_sgprs) {
          append_fields(key, ':', reg);
        }
        append_fields(key, ';', flag(masks.scalar_pending_exec), flag(masks.scalar_pending_vcc),
                      flag(masks.scalar_pending_scc), flag(masks.scalar_pending_unknown));
      }
      if (track_masks) {
        const auto &masks = state.masks;
        append_fields(key, flag(masks.exec), flag(masks.vcc), flag(masks.scc),
                      flag(masks.vcc_is_exec), flag(masks.vcc_subset_exec),
                      flag(masks.scc_is_exec));
        for (const auto &mask : masks.intersections) {
          append_fields(key, 'i', mask.sgpr, !mask.nonzero ? '?' : *mask.nonzero ? '+' : '-');
        }
        if (track_saved_exec) {
          key.push_back(masks.active_exec_overlaps_vcc ? '1' : '0');
          for (const auto *facts :
               {&masks.saved_nonzero_exec, &masks.saved_nonzero_if_exec_empty}) {
            for (unsigned base = 0; base < facts->size(); base += 8) {
              unsigned byte = 0;
              for (unsigned bit = 0; bit < 8; ++bit) {
                byte |= unsigned(facts->test(base + bit)) << bit;
              }
              key.push_back(static_cast<char>(byte));
            }
          }
        }
        if (track_exec_source) {
          masks.exec_lanes.append_key(key, 'e');
          if (lane_operand && masks.exec_lanes.exact) {
            key.push_back('!');
          }
          if (state.pending) {
            masks.issue_lanes.append_key(key, 'p');
            if (masks.unchanged_issue_exec) {
              key.push_back('!');
            }
          }
        }
      }
      const auto [entry, inserted] =
          constraint_ids.try_emplace(key, static_cast<uint32_t>(constraint_ids.size()));
      state.constraint_id = entry->second;
    }
    if (!last_progress || last_progress->first != state.progress) {
      const auto id = static_cast<uint32_t>(progress_ids.size());
      last_progress = &*progress_ids.try_emplace(state.progress, id).first;
    }
    const CfgBlockView &block_view = cfg_views_[state.block_index];
    const size_t position = block_view.first_position + state.inst_index;
    const SearchKey visit{position / kPositionsPerGroup, last_progress->second,
                          *state.constraint_id, state.pending, state.crossed_wait};
    if (!last_visit || last_visit->first != visit) {
      last_visit = &*visited.try_emplace(visit).first;
    }
    const size_t bit = position % kPositionsPerGroup;
    if (last_visit->second.test(bit)) {
      continue;
    }
    last_visit->second.set(bit);
    if (++states_processed > max_path_states) {
      feasible_path_cache_[cache_key] = std::nullopt;
      return std::nullopt;
    }

    if (state.inst_index >= block_view.instructions.size()) {
      if (block_view.block == nullptr) {
        continue;
      }
      for (size_t successor : block_view.successors) {
        if (can_continue_from(successor, state.pending)) {
          advance_to(successor);
        }
      }
      continue;
    }

    const CfgInstructionView &inst_view = block_view.instructions[state.inst_index];
    if (state.pending && state.block_index == target_block) {
      pending_end = std::max(pending_end, state.inst_index + 1);
    }
    const bool scratch_sgpr_write = resolve_scratch_relative && inst_view.scratch_relative_sgpr;
    size_t run_end = inst_view.neutral_run_end;
    if (expert) {
      // A scheduling-mode write is neutral to ordinary path queries. An
      // expert event cannot survive a switch back to automatic scheduling.
      for (size_t i = state.inst_index; i < run_end; ++i) {
        if (block_view.instructions[i].expert_mode_write) {
          run_end = i;
          break;
        }
      }
    }
    if ((producer_root || masked_guard || parity || cyclic_guard ||
         !state.masks.intersections.empty() || state.progress.saved_source_exec.any()) &&
        run_end > state.inst_index) {
      // Relative SGPR writes may select the root even if the encoded register
      // differs. Inspect them before skipping any cached neutral operations.
      for (size_t i = state.inst_index; i < run_end; ++i) {
        const auto &view = block_view.instructions[i];
        if (!view.instruction->mnemonic().starts_with("s_movrel")) {
          continue;
        }
        if (!(resolve_scratch_relative && view.scratch_relative_sgpr)) {
          return feasible_path_cache_[cache_key] = std::nullopt;
        }
        run_end = i;
        break;
      }
    }
    if (run_end > state.inst_index) {
      // A neutral run has one entry and changes no pending-event, age, or
      // scalar-predicate state. Its entry's visited key therefore covers its
      // interior. Keep query endpoints explicit and charge every skipped
      // instruction to the original conservative search budget.
      if (single_context_endpoints) {
        if (state.block_index == producer_block && producer_index >= state.inst_index) {
          run_end = std::min(run_end, producer_index);
        }
        if (state.block_index == target_block && target_index >= state.inst_index) {
          run_end = std::min(run_end, target_index);
        }
      } else {
        for (uint64_t offset : {event.section_offset, consumer_offset}) {
          const auto run = std::span(block_view.instructions)
                               .subspan(state.inst_index, run_end - state.inst_index);
          const auto endpoint =
              std::ranges::lower_bound(run, offset, {}, &CfgInstructionView::section_offset);
          if (endpoint != run.end() && endpoint->section_offset == offset) {
            run_end = state.inst_index + static_cast<size_t>(endpoint - run.begin());
          }
        }
      }
      if (run_end > state.inst_index) {
        const size_t additional_states = run_end - state.inst_index - 1;
        if (additional_states > max_path_states - states_processed) {
          feasible_path_cache_[cache_key] = std::nullopt;
          return std::nullopt;
        }
        states_processed += additional_states;
        state.inst_index = run_end;
        advance = true;
        continue;
      }
    }
    const Instruction &inst = *inst_view.instruction;
    if (pc_guard && inst_view.scalar_result_dest_unknown) {
      return feasible_path_cache_[cache_key] = std::nullopt;
    }
    if ((pc_guard || producer_root || (cdna5_short_trans && state.pending)) &&
        is_unknown_mask_transfer(inst.mnemonic())) {
      // A transfer can change EXEC or the physical register mapping before
      // the next visible instruction. Preserve the warning if so.
      return feasible_path_cache_[cache_key] = std::nullopt;
    }
    if (inst_view.vector_skip != false && inst.is_vskip_affected()) {
      if (!inst_view.vector_skip.has_value()) {
        return feasible_path_cache_[cache_key] = std::nullopt;
      }
      ++state.inst_index;
      advance = true;
      continue;
    }
    if (before_target && inst_view.section_offset == consumer_offset && state.pending &&
        (!minimum_younger || state.progress.age < minimum_younger)) {
      return feasible_path_cache_[cache_key] = true;
    }
    std::optional<WaitFields> replacement;
    if (weakened && state.pending && inst_view.section_offset >= weakened->first &&
        inst_view.section_offset <= weakened->last) {
      replacement = inst.is_waitcnt() ? cfg_explicit_wait_fields(state.block_index, inst, arch)
                                      : embedded_wait_fields(inst, arch).value();
      const auto field = replacement ? (*replacement)[counter_index(event.counter)] : std::nullopt;
      if (field && (*field < weakened->count || weakened->original_minimum == field)) {
        auto &limit = (*replacement)[counter_index(event.counter)];
        // An omitted field must leave even an event older than the largest
        // encodable wait pending. Preserve any other fields in this word.
        if (counter_no_wait_value(arch, event.counter).value() == weakened->count) {
          limit.reset();
        } else {
          limit = weakened->count;
        }
        state.crossed_wait = true;
      } else {
        replacement.reset();
      }
    }
    if (expert && inst_view.expert_mode_write) {
      state.progress.expert_enabled = inst_view.expert_mode_write->enabled;
      if (!state.progress.expert_enabled) {
        state.pending = false;
      }
    }
    const bool had_source = producer_root && state.pending;
    // Keep this local proof within the issuing mask. A delayed scalar
    // result could change either the mask itself or a branch predicate.
    if (rdna3_trans_root && state.pending &&
        (inst_view.invalidates_exec || state.masks.scalar_pending_counters)) {
      return feasible_path_cache_[cache_key] = std::nullopt;
    }
    if (scalar_full_drains_only) {
      // Only a full explicit drain proves completion here. Do not use
      // conditional younger issues to discharge the event.
      if (inst.flags() & INDIRECT_CALL || inst.mnemonic().starts_with("s_call") ||
          inst.mnemonic().starts_with("s_movrel")) {
        return feasible_path_cache_[cache_key] = std::nullopt;
      }
      if (state.pending && inst.is_waitcnt()) {
        const auto fields = explicit_wait_fields(inst, arch).value();
        if (fields && (*fields)[counter_index(event.counter)] == 0) {
          state.pending = false;
        }
      }
    } else if (rdna3_trans_root && state.pending && state.masks.exec == true &&
               inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Global &&
               inst.amdgpu_memory_kind() == amdgpu::MemoryKind::Store) {
      // A dedicated GLOBAL store has no return allocation to reject.
      state.pending = false;
    } else if (partial_trans || rdna3_trans_root) {
      if (replacement ? (*replacement)[counter_index(WaitCounterKind::VaVdst)] == 0
                      : (inst_view.zero_wait_counters &
                         (uint64_t{1} << counter_index(WaitCounterKind::VaVdst))) != 0) {
        state.pending = false;
      }
    } else if (state.pending) {
      apply_path_pre_dependency_waits(inst, event, arch, state.pending, state.progress, expert,
                                      replacement ? &*replacement : nullptr);
    }
    if (track_gfx10_ds_completion && state.pending && state.progress.gfx10_ds_source_active &&
        inst.is_waitcnt()) {
      const auto fields =
          replacement ? replacement : cfg_explicit_wait_fields(state.block_index, inst, arch);
      const auto ds = fields ? (*fields)[counter_index(WaitCounterKind::Ds)] : std::nullopt;
      // Native DS requests complete in issue order within their FIFO.
      // This wait must have retired the original when enough younger DS
      // requests are known to have issued on the same path.
      if (ds && state.progress.gfx10_younger_ds >= *ds) {
        state.pending = false;
      }
    }
    if (state.pending && state.progress.core_scalar_result &&
        consumes_core_scalar_result(inst, state.progress.core_scalar_result)) {
      state.pending = false;
    }
    const bool same_producer = inst_view.section_offset == event.section_offset;
    const bool preserves_scalar_facts = inst_view.preserves_scalar_facts &&
                                        !state.masks.scalar_pending_counters &&
                                        !state.masks.pending_scc_write_counters;
    if (!state.pending) {
      // Every reissue is already covered by the unconstrained roots.
      if (had_source) {
        continue;
      }
      state.crossed_wait = false;
      reset_event_progress();
      // With stale progress cleared, only the producer can start an issue
      // window. Keep GFX10 DS classification, including its failure path.
      if (!same_producer && preserves_scalar_facts && !track_gfx10_ds_completion) {
        ++state.inst_index;
        advance = true;
        continue;
      }
    }

    if (!before_target && inst_view.section_offset == consumer_offset && state.pending &&
        (!minimum_younger || state.progress.age < minimum_younger) &&
        (!weakened || state.crossed_wait) &&
        !(track_trans_overwrite && state.progress.trans_exec_covered)) {
      const std::optional<bool> reaches =
          lane_operand
              ? physical_lane_witness(inst, *lane_operand, state.masks, state.constraints, arch)
              : std::optional<bool>{!requires_active_lane ||
                                    (state.masks.exec != false &&
                                     (!track_exec_source ||
                                      state.masks.issue_lanes.overlaps(state.masks.exec_lanes)))};
      if (reaches == true) {
        return feasible_path_cache_[cache_key] = true;
      }
      // On GFX11 a VALU access to an unwritten lane of a pending
      // VMEM/DS destination can still require a wait. Preserve the
      // warning without inventing an overlapping lane for parity.
      // A routed operand must actually access some lane of the VGPR.
      if (reaches == false && track_exec_source &&
          (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) &&
          is_vector_alu(inst)) {
        unknown_lane_witness |= lane_operand
                                    ? physical_lane_witness(inst, *lane_operand, state.masks,
                                                            state.constraints, arch, true) != false
                                    : state.masks.exec != false;
      }
      unknown_lane_witness |= !reaches.has_value();
    }

    const auto *issue = inst.amdgpu_memory_issue_info();
    const bool vector_issue_masked =
        (issue && issue->exec_masked) ||
        ((partial_trans || rdna3_trans_root || expert) &&
         event.counter == WaitCounterKind::VaVdst && !inst_view.valu_issues_with_empty_exec);
    const bool may_skip_lanes = (requires_active_lane || weakened || cyclic_guard || expert) &&
                                state.masks.exec != true && vector_issue_masked;
    const bool no_result = may_skip_lanes && state.masks.exec == false;
    // Every reissue has its own unconstrained root. An empty issue
    // cannot leave an outstanding VGPR result at the measured field.
    if ((track_rdna1_ds_result || rdna3_trans_root) && same_producer && !state.pending &&
        vector_issue_masked) {
      if (no_result) {
        continue;
      }
      if (!state.masks.scalar_pending_exec && !state.masks.scalar_pending_unknown) {
        state.masks.exec = true;
        state.constraint_id.reset();
      }
    }
    uint32_t native_ds_issues = 0;
    if (track_gfx10_ds_completion && state.masks.exec == true && (inst.flags() & LDS)) {
      const auto classified = classify_events(inst, arch);
      if (classified.failed()) {
        return feasible_path_cache_[cache_key] = std::nullopt;
      }
      // GFX10 LGKMCNT charges one position per native LDS instruction.
      for (const auto &issued : classified.value()) {
        if (issued.counter == WaitCounterKind::Ds && issued.kind == WaitEventKind::Ds) {
          ++native_ds_issues;
        }
      }
    }
    // CDNA3 dedicated VMEM still occupies VMCNT with empty EXEC while the
    // tracked producer is outstanding. VSKIP was handled above.
    if (same_producer &&
        (!no_result ||
         (!cdna3_vmem_pending && !(expert && event.counter == WaitCounterKind::VmVsrc))) &&
        (!expert || state.progress.expert_enabled)) {
      // A masked issue with empty EXEC cannot replace the original result.
      if (!no_result) {
        if (track_exec_source) {
          state.masks.unchanged_issue_exec = lane_operand && lane_operand->first_lane &&
                                             !state.masks.scalar_pending_exec &&
                                             !state.masks.scalar_pending_unknown;
          if (state.pending) {
            state.masks.issue_lanes.include(state.masks.exec_lanes);
          } else {
            state.masks.issue_lanes = state.masks.exec_lanes;
          }
          state.constraint_id.reset();
        }
        const bool ds_source_active =
            native_ds_issues != 0 && (!state.pending || state.progress.gfx10_ds_source_active);
        reset_event_progress();
        state.progress.gfx10_ds_source_active = ds_source_active;
        // A live physical VGPR result proves its issue had an active lane.
        // Keep that fact only for this pending event until EXEC changes.
        state.progress.source_implies_nonempty_exec =
            partial_trans || (expert && !event.regs.none() &&
                              (event.counter == WaitCounterKind::VmVsrc ||
                               (!inst_view.valu_issues_with_empty_exec &&
                                (cdna5_short_trans || (cfg_has_repeated_exec_filter_ &&
                                                       event.kind == WaitEventKind::ValuCore)))));
        state.pending = true;
        // Delivering a lane or compare result requires its own VGPR inputs.
        if (track_core_scalar && event.kind == WaitEventKind::ValuCore) {
          state.progress.core_scalar_result = core_scalar_result(inst, sgprs);
        }
      } else if (state.pending) {
        state.progress.age = 0;
        state.progress.store_age = 0;
        state.progress.core = 0;
        state.progress.inherited_window = 0;
        state.progress.core_scalar_result.reset();
      }
    } else if (state.pending && !inst.is_waitcnt() && is_program_end(inst.mnemonic())) {
      state.pending = false;
      state.progress.age = 0;
      state.progress.store_age = 0;
    } else if (partial_trans && state.pending) {
      if ((inst.flags() & VALU) &&
          (inst_view.valu_issues_with_empty_exec || state.masks.exec == true ||
           state.progress.source_implies_nonempty_exec) &&
          ++state.progress.age >= cdna5::kPartialTransValuDistance) {
        state.pending = false;
      }
    } else if (!scalar_full_drains_only && state.pending && !inst.is_waitcnt() &&
               (expert || !may_skip_lanes || cdna3_vmem_pending) &&
               (inst_view.issued_counters & (uint64_t{1} << counter_index(event.counter))) != 0) {
      if (expert) {
        const auto model = amdgpu::waitcnt_model(arch).value();
        const auto order = normalized_hardware_event_kind(event.counter, event.kind, model);
        const bool vm_source = event.counter == WaitCounterKind::VmVsrc;
        const bool dedicated = vm_source && dedicated_source_issues(inst);
        const bool allocated =
            !vm_source ||
            vm_source_results_allocated(inst, arch, inst_view.vgpr_msb, minimum_source_vgprs(arch));
        const bool active = allocated && state.masks.exec.value_or(
                                             state.progress.source_implies_nonempty_exec &&
                                             (!state.progress.crossed_exec_expansion || dedicated));
        const auto current = effective_events(inst, inst_view.vgpr_msb, arch);
        for (const auto &issued : current) {
          if (vm_source && event.kind == WaitEventKind::VmemStore &&
              issued.counter == WaitCounterKind::Store && issued.kind == WaitEventKind::VmemStore) {
            state.progress.store_age = std::min<unsigned>(
                state.progress.store_age + issue_units(inst, issued, arch), kMaxTrackedAge);
          }
          if (issued.counter != event.counter) {
            continue;
          }
          const auto units = issue_units(inst, issued, arch);
          if (!units) {
            continue;
          }
          const bool source_issues =
              event.counter == WaitCounterKind::VmVsrc &&
              (pending_source_forces_issue(event.kind, issued.kind, state.masks.exec == false) ||
               (state.progress.younger_source_primaries & dedicated_source_primary(issued.kind)));
          if (!active && !source_issues && !inst_view.valu_issues_with_empty_exec) {
            continue;
          }
          if (order &&
              order == normalized_hardware_event_kind(issued.counter, issued.kind, model)) {
            state.progress.age = std::min(state.progress.age + units, kMaxTrackedAge);
            if (dedicated && active && dedicated_source_primary(issued.kind)) {
              const auto du =
                  inst_def_use_for_waitcheck(inst, inst_view.vgpr_msb, arch, wavefront_size_);
              if (!registers_for_event(inst, du, issued, inst_view.vgpr_msb, arch).none()) {
                state.progress.younger_source_primaries |= dedicated_source_primary(issued.kind);
              }
            }
          } else if (ordered_xdl(inst, issued.kind, target_, wavefront_size_)) {
            state.progress.age = std::min(state.progress.age + 1u, kMaxTrackedAge);
            if (!wmma_arb_stall_may_be_disabled_ && inherits_wmma_window(event.kind) &&
                !state.progress.inherited_window) {
              state.progress.inherited_window = wmma_valu_wait_states(inst, arch, target_);
            }
          }
          const auto window = inherits_wmma_window(event.kind) ? state.progress.inherited_window
                                                               : event.wmma_wait_states;
          if (state.progress.core < window && issued.kind == WaitEventKind::ValuMatrix &&
              inst_view.vgpr_msb.known && !wmma_arb_stall_may_be_disabled_ &&
              ordered_xdl(inst, issued.kind, target_, wavefront_size_) &&
              wmma_valu_wait_states(inst, arch, target_) &&
              event.wmma_operands.independent(
                  dense_wmma_operands(inst, inst_view.vgpr_msb.mode, minimum_source_vgprs(arch)))) {
            ++state.progress.core;
          }
          if (window && issued.kind == WaitEventKind::ValuCore) {
            state.progress.core = std::min<unsigned>(state.progress.core + 1, window + 16);
          }
          if (track_core_scalar && issued.kind == WaitEventKind::ValuCore &&
              (event.kind == WaitEventKind::ValuCore ||
               wmma_core_wait_bound(state.progress.core, window))) {
            if (const auto result = core_scalar_result(inst, sgprs)) {
              state.progress.core_scalar_result = result;
            }
          }
        }
      } else if (is_completion_counter(event.counter)) {
        const bool ordered_vmcnt = current_kernel_ && current_kernel_->ordered_vmcnt;
        const auto order = completion_order_kind(event.counter, event.kind, arch, ordered_vmcnt);
        const auto current = effective_events(inst, inst_view.vgpr_msb, arch, &event);
        for (const auto &issued : current) {
          const bool dedicated_vmem = issued.kind == WaitEventKind::VmemNoSamplerLoad ||
                                      issued.kind == WaitEventKind::VmemStore;
          if (issued.counter == event.counter && order && (!may_skip_lanes || dedicated_vmem) &&
              guaranteed_issue_order(issued.counter, issued.kind, arch, state.masks.exec == true,
                                     ordered_vmcnt) == order) {
            state.progress.age =
                std::min(state.progress.age + issue_units(inst, issued, arch), kMaxTrackedAge);
            // If the tracked result survives, every guaranteed younger
            // operation in its FIFO must also occupy a VMCNT position.
            if (cdna3_vmem_pending && state.progress.age >= cdna3_vmem_capacity) {
              state.pending = false;
            }
          }
        }
      } else if (event.counter != WaitCounterKind::X ||
                 (!is_async_transfer_kind(event.kind) && !is_async_lds_load(inst) &&
                  !is_async_lds_store(inst))) {
        state.progress.age = std::min<uint32_t>(state.progress.age + 1, kMaxTrackedAge);
      }
    }
    const bool trans_slot_ready_before_inst = state.progress.trans_slot_ready;
    if (state.pending && trans_registers_known && !same_producer && (inst.flags() & VALU) &&
        is_vector_alu(inst) && inst_view.vector_skip == false &&
        !discards_direct_valu(inst, inst_view.vgpr_msb, arch) &&
        (inst_view.valu_issues_with_empty_exec || state.masks.exec == true ||
         state.progress.source_implies_nonempty_exec)) {
      const auto du = inst_def_use_for_waitcheck(inst, inst_view.vgpr_msb, arch, wavefront_size_);
      // Another TRANS does not coexecute with this one. Ordinary VALU needs
      // a disjoint RAW/WAR/WAW slot; read/read sharing is independent.
      bool independent = inst.is_transcendental() ||
                         (!du.uses.intersects(trans_defs) && !du.defs.intersects(trans_uses) &&
                          !du.defs.intersects(trans_defs));
      if (independent && state.progress.crossed_exec_expansion) {
        // When relying on a restored issue mask, also require allocated
        // operands. An out-of-range source can alias v0.
        const uint32_t limit = minimum_source_vgprs(arch);
        const auto regs = trans_defs | trans_uses | du.uses.vector_only() | du.defs.vector_only();
        regs.for_each_ordinary([&](RegisterRef reg) { independent &= reg.index < limit; });
      }
      if (independent) {
        if (track_trans_overwrite) {
          state.progress.trans_slot_ready = true;
        }
        if (!event.check_uses || trans_valu_consumer) {
          state.pending = false;
        }
      }
    }
    if (track_trans_overwrite && state.pending) {
      update_trans_overwrite_mask(
          state.progress, inst_view, state.masks, path_scalar_defs(inst_view),
          current_kernel_->min_sgprs ? current_kernel_->min_sgprs : amdgpu::kVccSelectorFirst);
      if (trans_slot_ready_before_inst && !same_producer &&
          full_trans_output_overwrite(
              inst_view,
              inst_def_use_for_waitcheck(inst, inst_view.vgpr_msb, arch, wavefront_size_))) {
        state.progress.trans_exec_covered = true;
      }
    }
    if (track_gfx10_ds_completion && state.pending && !same_producer &&
        state.progress.gfx10_ds_source_active && native_ds_issues) {
      state.progress.gfx10_younger_ds =
          std::min<unsigned>(UINT8_MAX, state.progress.gfx10_younger_ds + native_ds_issues);
    }

    // Issues and waits can change event progress without changing scalar
    // facts. Delayed scalar writes still require updating the path masks.
    if (preserves_scalar_facts) {
      ++state.inst_index;
      advance = true;
      continue;
    }

    // A pending short TRANS source also proves that its issue mask was nonempty.
    // Restoring those lanes guarantees that a later independent VALU slot issues.
    if (state.pending && expert && cfg_has_saved_source_exec_ && !cfg_has_unknown_successor_ &&
        (event.counter == WaitCounterKind::VmVsrc || (cdna5_short_trans && !event.check_uses))) {
      transfer_saved_source_mask(
          inst, inst_view.invalidates_exec, inst_view.scalar_destination_pending,
          path_scalar_defs(inst_view), state.progress.source_implies_nonempty_exec,
          state.progress.crossed_exec_expansion, state.progress.saved_source_exec);
    } else if (inst_view.invalidates_exec || (inst.flags() & INDIRECT_CALL)) {
      if (event.counter == WaitCounterKind::VmVsrc && state.progress.source_implies_nonempty_exec &&
          preserves_exec_lanes(inst)) {
        state.progress.crossed_exec_expansion = true;
      } else {
        state.progress.source_implies_nonempty_exec = false;
      }
    }

    // This extra query tracks just one masked expression. Its Boolean value
    // uses a constraint slot outside the physical SGPR range.
    constexpr uint16_t kMaskedGuard = std::numeric_limits<uint16_t>::max();
    if ((masked_guard || parity || cyclic_guard) &&
        ((inst.flags() & INDIRECT_CALL) || inst.mnemonic().starts_with("s_call") ||
         (inst.mnemonic().starts_with("s_movrel") && !scratch_sgpr_write))) {
      return feasible_path_cache_[cache_key] = std::nullopt;
    }
    // The masked and parity proofs treat every read of their inputs as
    // seeing the same value. A read before a scalar load into an input
    // returns may see an older one. Check the read itself: a drain between
    // an AND and the comparison of its result comes too late.
    if (masked_guard || parity) {
      const auto proof_input = [&](uint16_t reg) {
        return (masked_guard && reg == masked_guard->source) ||
               (parity && (reg == parity->saved || reg == parity->live));
      };
      for (int i = 0; i < inst.num_src_operands(); ++i) {
        const auto *op = inst.src_operand(i);
        const auto ref = op ? op->to_register_ref() : std::nullopt;
        if (!ref || ref->cls != RegClass::SGPR) {
          continue;
        }
        for (uint16_t reg = ref->index; reg < ref->index + ref->width; ++reg) {
          if (proof_input(reg) &&
              (state.masks.scalar_pending_unknown || state.masks.has_pending_sgpr(reg))) {
            return feasible_path_cache_[cache_key] = std::nullopt;
          }
        }
      }
    }
    std::span<const uint16_t> scalar_defs = path_scalar_defs(inst_view);
    if (scratch_sgpr_write) {
      scalar_defs = std::span{&*inst_view.scratch_relative_sgpr, 1};
    }
    const auto path_name = inst.mnemonic();
    const bool unknown_path_transfer =
        (inst.flags() & INDIRECT_CALL || (track_exec_source && path_name.starts_with("s_call")) ||
         (track_saved_exec && is_unknown_mask_transfer(path_name))) &&
        !(track_exec_source && inst_view.enters_resolved_callee);
    const bool scc_branch = is_scc_conditional_branch(path_name);
    if (parity && !scc_branch && (inst_view.invalidates_scc || !scalar_defs.empty())) {
      // An independent SGPR definition can change a tracked bit before the
      // SCC branch. Widen both arms if the new definition is unsupported.
      state.parity = step_parity(inst, *parity, state.parity.pairs, scalar_defs, state.constraints);
      state.constraint_id.reset();
    }
    const auto previous_predicate = state.scc_predicate;
    bool constraints_changed = false;
    std::optional<ScalarValueConstraint> assigned_constraint;
    std::optional<RegisterRef> assigned_reg;
    uint64_t pending_scc_write_counters = state.masks.pending_scc_write_counters;
    pending_scc_write_counters &= ~inst_view.zero_wait_counters;
    pending_scc_write_counters |= inst_view.issued_scc_write_counters;
    if (unknown_path_transfer) {
      pending_scc_write_counters = UINT64_MAX;
      if (track_scalar_results) {
        state.constraints.clear();
        state.scc_predicate.reset();
        state.constraint_id.reset();
      }
    }
    if (track_masks) {
      // A skipped then-arm saves zero EXEC. XORing its saved value
      // into the restored mask therefore leaves the else-arm active.
      if (track_rdna1_ds_result && state.masks.exec == false && path_name == "s_or_saveexec_b32" &&
          inst.dst_operand(0) && !state.masks.scalar_pending_exec &&
          !path_operand_has_pending_scalar_result(inst.dst_operand(0), state.masks)) {
        assigned_reg = inst.dst_operand(0)->to_register_ref();
        if (assigned_reg && assigned_reg->cls == RegClass::SGPR && assigned_reg->width == 1 &&
            current_kernel_ && assigned_reg->index < current_kernel_->min_sgprs) {
          assigned_constraint.emplace().equal = 0;
        }
      }

      // Ordinary SGPR writes only affect mask relations when tracking saved
      // EXEC or an intersection. Scalar and lane facts are handled below.
      if (inst_view.invalidates_exec || inst_view.invalidates_vcc_condition ||
          (inst_view.invalidates_scc && !scc_branch) || inst_view.issued_scalar_result_counters ||
          state.masks.scalar_pending_counters || unknown_path_transfer || track_saved_exec ||
          !state.masks.intersections.empty()) {
        const auto previous_masks = state.masks;
        update_path_masks(state.masks, inst_view, state.constraints, track_exec_source,
                          scratch_sgpr_write, track_saved_exec, track_rdna1_ds_result, sgprs);
        if (expert && block_view.repeated_exec_filter_arm && state.inst_index < 2) {
          state.masks.exec = previous_masks.exec;
        }
        if (state.masks != previous_masks) {
          state.constraint_id.reset();
        }
      }
      if (pc_guard && !pending_scc_write_counters && !state.masks.scalar_pending_scc &&
          (inst.mnemonic() == "s_cselect_b32" || scc_branch)) {
        const auto guard = nonnull_pc_guards_.find(&inst);
        if (guard != nonnull_pc_guards_.end() &&
            !path_operand_has_pending_scalar_result(guard->second->src_operand(0), state.masks)) {
          if (scc_branch) {
            const bool nonzero = guard->second->mnemonic() == "s_cmp_lg_u64";
            state.scc_predicate = SccPredicate{SccPredicate::Kind::Constant, 0, nonzero};
          } else if (!path_operand_has_pending_scalar_result(inst.dst_operand(0), state.masks)) {
            assigned_reg = inst.dst_operand(0)->to_register_ref();
            assigned_constraint.emplace().equal = 0;
          }
        }
      }
      if (inst.mnemonic() == "s_mov_b32" && inst.dst_operand(0)) {
        assigned_reg = inst.dst_operand(0)->to_register_ref();
        if (assigned_reg && assigned_reg->cls == RegClass::SGPR && assigned_reg->index < sgprs &&
            (path_mask_inputs_.contains(assigned_reg->index) ||
             assigned_reg->index == cyclic_guard ||
             (track_exec_source && path_exec_inputs_.contains(assigned_reg->index)) ||
             (lane_operand &&
              std::ranges::find(lane_operand->selector_sgprs, assigned_reg->index) !=
                  lane_operand->selector_sgprs.end())) &&
            !path_operand_has_pending_scalar_result(inst.dst_operand(0), state.masks) &&
            !path_operand_has_pending_scalar_result(inst.src_operand(0), state.masks)) {
          if (const auto value = path_dword(inst.src_operand(0), state.constraints)) {
            assigned_constraint.emplace().equal = *value;
          } else if (const auto source = inst.src_operand(0)->to_register_ref();
                     track_exec_source && source && source->cls == RegClass::SGPR &&
                     source->width == 1) {
            const auto known = state.constraints.find(source->index);
            if (known != state.constraints.end()) {
              assigned_constraint = known->second;
            }
          }
        }
      }
    } else if (track_scalar_results &&
               (inst_view.issued_scalar_result_counters ||
                (state.masks.scalar_pending_counters & inst_view.zero_wait_counters))) {
      auto &masks = state.masks;
      update_path_scalar_results(masks, inst_view);
      std::erase_if(masks.scalar_pending_sgprs, [&](uint16_t reg) {
        return !std::ranges::binary_search(correlated_sgprs, reg);
      });
      // Once no correlated register is pending, the remaining results
      // cannot change a trusted comparison. Treat them as drained so their
      // counters do not split the replay states.
      if (masks.scalar_pending_sgprs.empty() && !masks.scalar_pending_unknown) {
        masks.scalar_pending_counters = 0;
        masks.scalar_pending_exec = false;
        masks.scalar_pending_vcc = false;
        masks.scalar_pending_scc = false;
      }
      state.constraint_id.reset();
    }
    if (state.masks.pending_scc_write_counters != pending_scc_write_counters) {
      state.masks.pending_scc_write_counters = pending_scc_write_counters;
      state.constraint_id.reset();
    }
    if (pending_scc_write_counters) {
      state.scc_predicate.reset();
      if (parity) {
        state.parity.on_true = state.parity.on_false = state.parity.pairs;
      }
    }
    for (uint16_t reg : scalar_defs) {
      constraints_changed |= state.constraints.erase(reg) != 0;
      if (masked_guard && reg == masked_guard->source) {
        constraints_changed |= state.constraints.erase(kMaskedGuard) != 0;
        if (state.scc_predicate && state.scc_predicate->sgpr == kMaskedGuard) {
          state.scc_predicate.reset();
        }
      }
      for (Wave32Lanes *lanes : {&state.masks.exec_lanes, &state.masks.issue_lanes}) {
        if (lanes->source == reg) {
          lanes->source.reset();
          lanes->inverted = false;
          state.constraint_id.reset();
        }
      }
      if (state.scc_predicate && state.scc_predicate->kind != SccPredicate::Kind::Constant &&
          state.scc_predicate->sgpr == reg) {
        state.scc_predicate.reset();
      }
    }

    if (assigned_constraint) {
      state.constraints[assigned_reg->index] = std::move(*assigned_constraint);
      constraints_changed = true;
    }
    if (const auto branch = mask_branch_class(inst.mnemonic()); track_masks && branch) {
      if (track_exec_source && block_view.exec_nop_join) {
        // Either edge arrives with the same incoming state. Separately retaining
        // each edge's EXEC constraint can multiply identical NOP-only paths.
        const size_t join = *block_view.exec_nop_join;
        if (can_continue_from(join, state.pending)) {
          advance_to(join);
        }
        continue;
      }
      const bool pending_write = state.masks.scalar_pending_unknown ||
                                 (*branch == RegClass::EXEC ? state.masks.scalar_pending_exec
                                                            : state.masks.scalar_pending_vcc);
      const auto nonempty =
          *branch == RegClass::EXEC || state.masks.vcc_is_exec ? state.masks.exec : state.masks.vcc;
      const auto delta = inst.branch_offset_bytes();
      if (delta) {
        const auto next = inst_view.section_offset + static_cast<uint64_t>(inst.size());
        const auto target = next + *delta;
        if (target != next) {
          const auto take_mask_edge = [&](SearchState &successor, size_t succ) {
            successor.block_index = succ;
            successor.inst_index = 0;
            const auto dest = cfg_views_[succ].block->start_offset();
            if (dest == target || dest == next) {
              const bool edge_nonempty = (dest == target) == inst.mnemonic().ends_with("nz");
              if (!pending_write && nonempty && *nonempty != edge_nonempty) {
                return false;
              }
              auto &mask = *branch == RegClass::EXEC ? successor.masks.exec : successor.masks.vcc;
              mask = pending_write ? std::optional<bool>{} : std::optional<bool>{edge_nonempty};
              if (!pending_write && !edge_nonempty && *branch == RegClass::EXEC &&
                  track_saved_exec) {
                successor.masks.saved_nonzero_exec |= successor.masks.saved_nonzero_if_exec_empty;
              }
              if (!pending_write && *branch == RegClass::VCC) {
                if (successor.masks.vcc_is_exec) {
                  successor.masks.exec = edge_nonempty;
                } else if (edge_nonempty && successor.masks.vcc_subset_exec) {
                  successor.masks.exec = true;
                }
                successor.masks.vcc_is_exec = false;
                successor.masks.vcc_subset_exec = false;
              }
              if (!pending_write && *branch == RegClass::EXEC &&
                  successor.masks.exec_lanes.source &&
                  !apply_scc_branch_constraint(
                      successor.constraints,
                      SccPredicate{SccPredicate::Kind::EqImm, *successor.masks.exec_lanes.source,
                                   successor.masks.exec_lanes.inverted ? UINT32_MAX : 0},
                      !edge_nonempty)) {
                return false;
              }
              successor.constraint_id.reset();
            }
            return true;
          };
          // Each edge refines its own mask. Keep the parent available to
          // fork alternate paths, then reuse it for the last reachable edge.
          std::optional<size_t> last;
          for (size_t succ : block_view.successors) {
            if (!can_continue_from(succ, state.pending)) {
              continue;
            }
            if (last && !take_mask_edge(worklist.emplace_back(state), *last)) {
              worklist.pop_back();
            }
            last = succ;
          }
          advance = last && take_mask_edge(state, *last);
          continue;
        }
      }
    }
    const auto selected_mask =
        masked_guard ? masked_predicates_.find(&inst) : masked_predicates_.end();
    if (selected_mask != masked_predicates_.end() && selected_mask->second == *masked_guard &&
        !pending_scc_write_counters) {
      state.scc_predicate = SccPredicate{SccPredicate::Kind::EqImm, kMaskedGuard, 1};
    } else if (inst_view.predicate_index != std::numeric_limits<size_t>::max()) {
      const auto &predicate = std::get<2>(path_predicates_[inst_view.predicate_index]);
      if (!pending_scc_write_counters && !state.masks.scalar_pending_unknown &&
          !state.masks.has_pending_sgpr(predicate.sgpr) &&
          (predicate.kind == SccPredicate::Kind::Constant ||
           (parity && predicate.sgpr == parity->live) || predicate.sgpr == cyclic_guard ||
           relevant_predicates.contains({predicate.kind, predicate.sgpr, predicate.value}) ||
           (track_exec_source && path_exec_inputs_.contains(predicate.sgpr)))) {
        state.scc_predicate = predicate;
      } else {
        state.scc_predicate.reset();
      }
    } else if (scc_branch) {
      const auto mask =
          track_masks && track_saved_exec && rdna1_saved_exec_enabled_
              ? signed_mask_select(std::span(block_view.instructions).first(state.inst_index),
                                   state.masks)
              : std::nullopt;
      const auto take_scc_edge = [&](SearchState &edge, bool scc_true) {
        const uint8_t pairs = scc_true ? edge.parity.on_true : edge.parity.on_false;
        if (!pairs ||
            !apply_scc_branch_constraint(edge.constraints, edge.scc_predicate, scc_true)) {
          return false;
        }
        edge.scc_predicate.reset();
        edge.constraint_id.reset();
        edge.parity = {pairs, pairs, pairs};
        if (mask) {
          edge.constraints[*mask].equal = scc_true ? 0u : UINT32_MAX;
        }
        if (!track_masks) {
          return true;
        }
        auto &masks = edge.masks;
        const bool pending_write = masks.scalar_pending_scc || masks.pending_scc_write_counters;
        const auto known = pending_write       ? std::optional<bool>{}
                           : masks.scc_is_exec ? masks.exec
                                               : masks.scc;
        if (known && *known != scc_true) {
          return false;
        }
        if (!pending_write && masks.scc_is_exec) {
          masks.exec = scc_true;
          masks.scc_is_exec = false;
        }
        if (!pending_write) {
          for (auto &fact : masks.intersections) {
            if (!fact.nonzero) {
              fact.nonzero = scc_true;
            }
          }
          masks.scc = scc_true;
        }
        return true;
      };
      const auto branch_delta = inst.branch_offset_bytes();
      const auto fallthrough_offset = inst_view.section_offset + static_cast<uint64_t>(inst.size());
      if (branch_delta) {
        const int64_t target =
            static_cast<int64_t>(fallthrough_offset) + static_cast<int64_t>(*branch_delta);
        if (target >= 0) {
          for (size_t successor : block_view.successors) {
            const BasicBlock *successor_block = cfg_views_[successor].block;
            if (successor_block == nullptr ||
                successor_block->start_offset() != static_cast<uint64_t>(target) ||
                !can_continue_from(successor, state.pending)) {
              continue;
            }
            auto &taken = worklist.emplace_back(state);
            taken.block_index = successor;
            taken.inst_index = 0;
            if (!take_scc_edge(taken, inst.mnemonic() == "s_cbranch_scc1")) {
              worklist.pop_back();
            }
          }
        }
      }

      if (take_scc_edge(state, inst.mnemonic() == "s_cbranch_scc0")) {
        bool found_fallthrough = false;
        for (size_t successor : block_view.successors) {
          const BasicBlock *successor_block = cfg_views_[successor].block;
          if (successor_block == nullptr || successor_block->start_offset() != fallthrough_offset) {
            continue;
          }
          found_fallthrough = true;
          if (can_continue_from(successor, state.pending)) {
            advance_to(successor);
          }
        }
        if (!found_fallthrough && state.inst_index + 1 < block_view.instructions.size()) {
          ++state.inst_index;
          advance = true;
        }
      }
      continue;
    } else if (inst_view.invalidates_scc) {
      state.scc_predicate.reset();
    }

    if (constraints_changed || previous_predicate != state.scc_predicate) {
      state.constraint_id.reset();
    }
    ++state.inst_index;
    advance = true;
  }

  if (!unknown_lane_witness && record_range &&
      pending_end < cfg_views_[target_block].instructions.size()) {
    pending_ranges_.insert_or_assign(
        event.section_offset,
        PendingRange{block_query, replay_event(), trans_valu_consumer, pending_end});
  }
  return feasible_path_cache_[cache_key] =
             unknown_lane_witness ? std::nullopt : std::optional<bool>{false};
}

bool Analyzer::is_exec_masked_lane_access(const Instruction &consumer, RegisterRef reg) {
  const auto mnemonic = consumer.mnemonic();
  const auto *issue = consumer.amdgpu_memory_issue_info();
  // Lane transfers and matrix instructions may inspect inactive VGPRs.
  // Scalar operands and unconditional memory accesses retain their checks.
  return is_exec_masked_def(reg) &&
         !(consumer.flags() & (IGNORES_EXEC | MATRIX_REGISTER_ACCESSES)) &&
         !mnemonic.starts_with("v_readlane") && !mnemonic.starts_with("v_readfirstlane") &&
         !mnemonic.starts_with("v_writelane") &&
         (is_vector_alu(consumer) || (issue && issue->exec_masked));
}

bool Analyzer::access_requires_active_lane(const Instruction &consumer, RegisterRef reg) const {
  return current_kernel_ && cfg_has_exec_guards_ && is_exec_masked_lane_access(consumer, reg);
}

// A later lane mask can be a subset of the mask guarding a full VA drain.
// Prove that relation only for one bounded, fully decoded kernel CFG. The
// ordinary path search deliberately treats unrelated VOP3 mask values as
// independent, so this query is made only for a candidate diagnostic.
bool Analyzer::cdna5_guarded_va_drain(const PendingEvent &event, const Instruction &consumer,
                                      RegisterRef reg, rocjitsu::IsaFamily arch) {
  if (arch != rocjitsu::IsaFamily::Cdna5 || wavefront_size_ != 32 || !current_kernel_ ||
      cfg_has_unknown_successor_ || event.counter != WaitCounterKind::VaVdst ||
      reg.cls != RegClass::VGPR || !is_exec_masked_lane_access(consumer, reg) ||
      event.section_offset >= consumer.src_loc() ||
      consumer.src_loc() - event.section_offset > 1024) {
    return false;
  }

  struct Location {
    size_t block = 0;
    size_t index = 0;
    const CfgInstructionView *view = nullptr;
    [[nodiscard]] const Instruction &inst() const { return *view->instruction; }
    [[nodiscard]] uint64_t offset() const { return view->section_offset; }
  };
  constexpr size_t kMaxInstructions = 32768;
  std::map<uint64_t, Location> code;
  for (size_t block = 0; block < cfg_views_.size(); ++block) {
    const auto &instructions = cfg_views_[block].instructions;
    for (size_t index = 0; index < instructions.size(); ++index) {
      const auto &view = instructions[index];
      if (code.size() == kMaxInstructions ||
          !code.emplace(view.section_offset, Location{block, index, &view}).second) {
        return false; // A repeated call context or an oversized CFG needs its own proof.
      }
    }
  }
  if (code.empty() || code.begin()->first != current_kernel_->entry_offset) {
    return false;
  }
  const auto consumer_it = code.find(consumer.src_loc());
  if (consumer_it == code.end() || consumer_it->second.view->instruction != &consumer) {
    return false;
  }

  auto branch_target = [](const Location &location) -> std::optional<uint64_t> {
    const auto delta = location.inst().branch_offset_bytes();
    if (!delta) {
      return std::nullopt;
    }
    const int64_t target = static_cast<int64_t>(location.offset()) + location.inst().size() +
                           static_cast<int64_t>(*delta);
    if (target < 0) {
      return std::nullopt;
    }
    return static_cast<uint64_t>(target);
  };
  std::vector<std::pair<uint64_t, uint64_t>> branch_edges;
  for (const auto &[offset, location] : code) {
    const auto name = location.inst().mnemonic();
    if (!name.starts_with("s_branch") && !name.starts_with("s_cbranch")) {
      continue;
    }
    const auto target = branch_target(location);
    if (!target || !code.contains(*target)) {
      return false;
    }
    branch_edges.emplace_back(offset, *target);
  }

  // Preserve physical VGPR identity, including s_set_vgpr_msb banks. A join
  // with an unknown bank cannot establish an equality between expressions.
  auto operand_ref = [&](const Location &where,
                         const Operand *operand) -> std::optional<RegisterRef> {
    if (!operand || !where.view->vgpr_msb.known) {
      return std::nullopt;
    }
    auto ref = register_operand(*operand, arch);
    if (!ref || ref->width != 1) {
      return std::nullopt;
    }
    if (ref->cls == RegClass::VGPR && operand->vgpr_msb_role() != amdgpu::VgprMsbRole::None) {
      ref->index = static_cast<uint16_t>(
          ref->index + where.view->vgpr_msb.for_role(operand->vgpr_msb_role()) * 256u);
    }
    return ref;
  };

  std::map<const Instruction *, RegisterSet> defs_cache;
  auto defs = [&](const Location &where) -> const RegisterSet & {
    auto [it, inserted] = defs_cache.try_emplace(where.view->instruction);
    if (inserted) {
      it->second =
          inst_def_use_for_waitcheck(where.inst(), where.view->vgpr_msb, arch, wavefront_size_)
              .defs;
    }
    return it->second;
  };
  // A register can change at completion of an earlier asynchronous writer
  // without any intervening instruction definition. Reconstruct the state
  // at the expression use, then require its value to be settled.
  auto settled_before = [&](RegisterRef wanted, const Location &use) {
    if (use.block >= cfg_inputs_.size()) {
      return false;
    }
    PendingState state = cfg_inputs_[use.block];
    for (size_t index = 0; index < use.index; ++index) {
      const auto &view = cfg_views_[use.block].instructions[index];
      analyze_instruction(state, *view.instruction, event.section_name, view.section_offset, 0,
                          arch, false);
    }
    for (const auto &counter : state.pending.all()) {
      for (const auto &pending : counter) {
        if (pending.check_uses && pending.regs.get().intersects(wanted) &&
            has_cfg_path_with_event_pending(pending, use.offset(), arch, false, false)
                .value_or(true)) {
          return false;
        }
      }
    }
    if (wanted.cls == RegClass::VCC) {
      return state.sgpr_hazards.vcc_hazard == 0;
    }
    if (wanted.cls == RegClass::SGPR && wanted.index < 128) {
      return !state.sgpr_hazards.salu_hazards.test(wanted.index) &&
             !state.sgpr_hazards.valu_hazards.test(wanted.index);
    }
    return true;
  };
  // Return a definition only when it is the sole writer on every predecessor
  // path. This is deliberately lazy and returns unknown at the finite cutoff.
  auto unique_writer = [&](RegisterRef wanted, Location use) -> std::optional<Location> {
    std::vector<std::pair<size_t, size_t>> work{{use.block, use.index}};
    std::set<std::pair<size_t, size_t>> seen;
    std::optional<Location> writer;
    while (!work.empty()) {
      if (seen.size() >= kMaxInstructions) {
        return std::nullopt;
      }
      const auto [block, index] = work.back();
      work.pop_back();
      if (!seen.emplace(block, index).second) {
        continue;
      }
      if (index != 0) {
        const Location previous{block, index - 1, &cfg_views_[block].instructions[index - 1]};
        if (defs(previous).intersects(wanted)) {
          if (writer && writer->view->instruction != previous.view->instruction) {
            return std::nullopt;
          }
          writer = previous;
        } else {
          work.emplace_back(block, index - 1);
        }
        continue;
      }
      const auto &predecessors = cfg_views_[block].predecessors;
      if (cfg_views_[block].is_entry) {
        return std::nullopt;
      }
      for (size_t predecessor : predecessors) {
        work.emplace_back(predecessor, cfg_views_[predecessor].instructions.size());
      }
    }
    return writer;
  };
  auto previous_matching = [&](uint64_t before, uint64_t floor,
                               auto predicate) -> std::optional<Location> {
    auto it = code.lower_bound(before);
    while (it != code.begin()) {
      --it;
      if (it->first < floor) {
        break;
      }
      if (predicate(it->second)) {
        return it->second;
      }
    }
    return std::nullopt;
  };
  auto is_exec_restore = [&](const Location &where, RegisterRef saved) {
    const auto &inst = where.inst();
    return inst.mnemonic() == "s_or_b32" && inst.num_src_operands() == 2 &&
           low_selector(inst.dst_operand(0), amdgpu::kExecSelectorFirst) &&
           low_selector(inst.src_operand(0), amdgpu::kExecSelectorFirst) &&
           operand_ref(where, inst.src_operand(1)) == saved;
  };

  // Validate every EXEC save/restore before the comparisons. Outside each
  // complete pair, the entry EXEC is unchanged. Direct branches may skip an
  // entire pair, but may not enter its interior or leave before restoration.
  auto exec_pairs_preserve_entry = [&](uint64_t begin, uint64_t end,
                                       std::span<const uint64_t> checkpoints) {
    std::optional<Location> save;
    for (auto it = code.lower_bound(begin); it != code.end() && it->first < end; ++it) {
      const Location &where = it->second;
      if (std::ranges::find(checkpoints, where.offset()) != checkpoints.end() && save) {
        return false;
      }
      if (!where.view->invalidates_exec) {
        continue;
      }
      if (!save) {
        if (where.inst().mnemonic() != "s_and_saveexec_b32" ||
            where.inst().num_dst_operands() < 1 || where.inst().num_src_operands() < 1) {
          return false;
        }
        save = where;
        continue;
      }
      const auto saved = operand_ref(*save, save->inst().dst_operand(0));
      if (!saved || saved->cls != RegClass::SGPR || !is_exec_restore(where, *saved)) {
        return false;
      }
      const auto writer = unique_writer(*saved, where);
      if (!writer || writer->view->instruction != save->view->instruction) {
        return false;
      }
      std::optional<Location> branch;
      for (auto middle = code.upper_bound(save->offset()); middle != it; ++middle) {
        if (middle->second.inst().is_branch()) {
          if (branch) {
            return false;
          }
          branch = middle->second;
        }
      }
      if (!branch || branch->inst().mnemonic() != "s_cbranch_execz") {
        return false;
      }
      const auto target = branch_target(*branch);
      if (!target || *target <= branch->offset() || *target > where.offset()) {
        return false;
      }
      for (const auto &[source, destination] : branch_edges) {
        if (save->offset() < destination && destination <= where.offset() &&
            !(save->offset() <= source && source < where.offset())) {
          return false;
        }
      }
      save.reset();
    }
    return !save;
  };

  // Find the nearest full VA drain after this producer, then its guarded
  // branch and the later branch that selects the consumer.
  const uint64_t consumer_pc = consumer.src_loc();
  const auto wait =
      previous_matching(consumer_pc, event.section_offset + 1, [&](const Location &where) {
        if (where.inst().mnemonic() != "s_wait_alu") {
          return false;
        }
        const auto fields = cfg_explicit_wait_fields(where.block, where.inst(), arch);
        return fields && (*fields)[counter_index(WaitCounterKind::VaVdst)] == 0u;
      });
  if (!wait) {
    return false;
  }
  const auto wait_branch =
      previous_matching(wait->offset(), wait->offset() - std::min<uint64_t>(wait->offset(), 32),
                        [](const Location &where) { return where.inst().is_branch(); });
  if (!wait_branch || wait_branch->inst().mnemonic() != "s_cbranch_execz") {
    return false;
  }
  const auto wait_save = previous_matching(
      wait_branch->offset(), wait_branch->offset() - std::min<uint64_t>(wait_branch->offset(), 32),
      [](const Location &where) { return where.view->invalidates_exec; });
  if (!wait_save || wait_save->inst().mnemonic() != "s_and_saveexec_b32") {
    return false;
  }
  const auto load_branch =
      previous_matching(consumer_pc, consumer_pc - std::min<uint64_t>(consumer_pc, 128),
                        [](const Location &where) { return where.inst().is_branch(); });
  if (!load_branch || load_branch->inst().mnemonic() != "s_cbranch_execz" ||
      load_branch->offset() <= wait->offset()) {
    return false;
  }
  const auto load_target = branch_target(*load_branch);
  if (!load_target || *load_target <= consumer_pc) {
    return false;
  }
  const auto load_save = previous_matching(
      load_branch->offset(), load_branch->offset() - std::min<uint64_t>(load_branch->offset(), 32),
      [](const Location &where) { return where.view->invalidates_exec; });
  if (!load_save || load_save->inst().mnemonic() != "s_and_saveexec_b32") {
    return false;
  }
  const auto wait_guard = operand_ref(*wait_save, wait_save->inst().src_operand(0));
  const auto load_guard = operand_ref(*load_save, load_save->inst().src_operand(0));
  if (!wait_guard || !load_guard || wait_guard->cls != RegClass::SGPR ||
      load_guard->cls != RegClass::SGPR) {
    return false;
  }
  const auto mask_a = unique_writer(*wait_guard, *wait_save);
  const auto mask_b = unique_writer(*load_guard, *load_save);
  if (!mask_a || !mask_b || mask_a->inst().mnemonic() != "s_and_b32" ||
      mask_b->inst().mnemonic() != "s_and_b32" || mask_a->offset() >= mask_b->offset()) {
    return false;
  }

  // A single conditional backedge may skip this iteration's wait only when
  // it returns before the producer. A later consumer then passes its own
  // wait, which drains earlier iterations too. Reject all other branches
  // that could bypass the wait or enter after its mask was formed.
  std::optional<std::pair<uint64_t, uint64_t>> loop_backedge;
  for (const auto &[offset, where] : code) {
    if (event.section_offset >= offset || offset >= consumer_pc || !where.inst().is_branch() ||
        where.inst().mnemonic() == "s_cbranch_execz") {
      continue;
    }
    const auto target = branch_target(where);
    if (loop_backedge || !where.inst().mnemonic().starts_with("s_cbranch_scc") || !target ||
        !code.contains(*target) || *target >= event.section_offset || offset >= mask_a->offset()) {
      return false;
    }
    loop_backedge = std::pair{offset, *target};
  }
  for (const auto &[source, destination] : branch_edges) {
    if (event.section_offset < source && source < consumer_pc && destination <= source &&
        (!loop_backedge || loop_backedge->first != source ||
         loop_backedge->second != destination)) {
      return false;
    }
    if (mask_a->offset() < destination && destination <= consumer_pc &&
        !(event.section_offset <= source && source < consumer_pc)) {
      return false;
    }
    if (source != wait_branch->offset() && event.section_offset <= source &&
        source < wait->offset() && wait->offset() < destination && destination <= consumer_pc) {
      return false;
    }
  }
  const auto wait_target = branch_target(*wait_branch);
  if (!wait_target || *wait_target <= wait->offset()) {
    return false;
  }
  const auto saved_wait = operand_ref(*wait_save, wait_save->inst().dst_operand(0));
  if (!saved_wait || saved_wait->cls != RegClass::SGPR) {
    return false;
  }
  std::optional<Location> wait_restore;
  for (auto it = code.upper_bound(wait->offset()); it != code.end() && it->first < consumer_pc;
       ++it) {
    if (is_exec_restore(it->second, *saved_wait)) {
      wait_restore = it->second;
      break;
    }
  }
  const auto saved_writer = wait_restore ? unique_writer(*saved_wait, *wait_restore) : std::nullopt;
  if (!wait_restore || wait_restore->offset() < *wait_target ||
      wait_restore->offset() >= mask_b->offset() || !saved_writer ||
      saved_writer->view->instruction != wait_save->view->instruction) {
    return false;
  }

  auto and_sources = [&](const Location &where) -> std::optional<std::array<RegisterRef, 2>> {
    const auto &inst = where.inst();
    // SALU bitwise ops also expose their implicit SCC result as a second
    // destination. The first destination is the mask SGPR.
    if (inst.num_src_operands() != 2 || inst.num_dst_operands() < 1) {
      return std::nullopt;
    }
    const auto lhs = operand_ref(where, inst.src_operand(0));
    const auto rhs = operand_ref(where, inst.src_operand(1));
    const auto dst = operand_ref(where, inst.dst_operand(0));
    if (!lhs || !rhs || !dst || dst->cls != RegClass::SGPR) {
      return std::nullopt;
    }
    return std::array{*lhs, *rhs};
  };
  const auto first = and_sources(*mask_a);
  const auto second = and_sources(*mask_b);
  if (!first || !second) {
    return false;
  }
  if (operand_ref(*mask_a, mask_a->inst().dst_operand(0)) != wait_guard ||
      operand_ref(*mask_b, mask_b->inst().dst_operand(0)) != load_guard) {
    return false;
  }
  std::optional<RegisterRef> common;
  std::optional<RegisterRef> cmp_mask_a;
  std::optional<RegisterRef> cmp_mask_b;
  for (unsigned i = 0; i < 2; ++i) {
    for (unsigned j = 0; j < 2; ++j) {
      if ((*first)[i] == (*second)[j] && !common) {
        common = (*first)[i];
        cmp_mask_a = (*first)[1 - i];
        cmp_mask_b = (*second)[1 - j];
      }
    }
  }
  if (!common || !cmp_mask_a || !cmp_mask_b ||
      (common->cls != RegClass::SGPR && common->cls != RegClass::VCC) ||
      cmp_mask_a->cls != RegClass::SGPR || cmp_mask_b->cls != RegClass::SGPR) {
    return false;
  }
  if (!settled_before(*common, *mask_a) || !settled_before(*cmp_mask_a, *mask_a) ||
      !settled_before(*cmp_mask_b, *mask_b)) {
    return false;
  }
  for (auto it = code.upper_bound(mask_a->offset());
       it != code.end() && it->first < mask_b->offset(); ++it) {
    if (defs(it->second).intersects(*common) ||
        (common->cls == RegClass::VCC && it->second.view->invalidates_vcc_condition)) {
      return false;
    }
  }

  const auto cmp_a = unique_writer(*cmp_mask_a, *mask_a);
  const auto cmp_b = unique_writer(*cmp_mask_b, *mask_b);
  if (!cmp_a || !cmp_b || cmp_a->offset() >= cmp_b->offset()) {
    return false;
  }
  if (loop_backedge && loop_backedge->second <= cmp_b->offset()) {
    return false;
  }
  if (operand_ref(*cmp_a, cmp_a->inst().dst_operand(0)) != cmp_mask_a ||
      operand_ref(*cmp_b, cmp_b->inst().dst_operand(0)) != cmp_mask_b) {
    return false;
  }
  auto compare_operands =
      [&](const Location &where) -> std::optional<std::pair<RegisterRef, RegisterRef>> {
    const auto &inst = where.inst();
    if (inst.mnemonic() != "v_cmp_gt_i32" || inst.size() != 8 || inst.num_src_operands() != 2 ||
        inst.num_dst_operands() != 1 || !inst.raw_encoding() || where.view->vector_skip != false) {
      return std::nullopt;
    }
    cdna5::Vop3MachineInst encoding{};
    std::memcpy(&encoding, inst.raw_encoding(), sizeof(encoding));
    if (encoding.abs || encoding.opsel || encoding.clamp || encoding.omod || encoding.neg) {
      return std::nullopt;
    }
    const auto bound = operand_ref(where, inst.src_operand(0));
    const auto index = operand_ref(where, inst.src_operand(1));
    if (!bound || !index || bound->cls != RegClass::SGPR || index->cls != RegClass::VGPR) {
      return std::nullopt;
    }
    return std::pair{*bound, *index};
  };
  const auto operands_a = compare_operands(*cmp_a);
  const auto operands_b = compare_operands(*cmp_b);
  if (!operands_a || !operands_b) {
    return false;
  }
  const auto bound_a = unique_writer(operands_a->first, *cmp_a);
  const auto bound_b = unique_writer(operands_b->first, *cmp_b);
  if (!bound_a || !bound_b) {
    return false;
  }

  // Two decoded loads can supply the same bound when they read identical
  // immutable kernarg bytes through the descriptor's unchanged ABI pointer.
  // A register name alone does not establish this equality across a reload.
  auto same_kernarg_bound = [&] {
    if (!current_kernel_->kernarg_sgpr || !current_kernel_->alias_descriptor_vaddrs.empty() ||
        image_.size() < sizeof(Elf64_Ehdr) || image_[EI_OSABI] != ELFOSABI_AMDGPU_HSA) {
      return false;
    }
    const RegisterRef base{RegClass::SGPR, *current_kernel_->kernarg_sgpr, 2};
    auto read = [&](const Location &where, RegisterRef bound) -> std::optional<ByteInterval> {
      const auto &inst = where.inst();
      if (inst.mnemonic() != "s_load_b64" || inst.size() != sizeof(cdna5::SmemMachineInst) ||
          !inst.raw_encoding() || inst.num_dst_operands() != 1 || bound.cls != RegClass::SGPR ||
          bound.width != 1) {
        return std::nullopt;
      }
      cdna5::SmemMachineInst encoding{};
      std::memcpy(&encoding, inst.raw_encoding(), sizeof(encoding));
      const auto destination = inst.dst_operand(0)->to_register_ref();
      if (!destination || destination->cls != RegClass::SGPR || destination->width != 2 ||
          destination->index != bound.index || encoding.sdata != bound.index ||
          destination->index + destination->width > current_kernel_->min_sgprs ||
          encoding.sbase * 2u != base.index || encoding.soffset != cdna5::OPR_SMEM_OFFSET_NULL ||
          encoding.scale_offset || encoding.ioffset >= (1u << 23)) {
        return std::nullopt;
      }
      return ByteInterval{encoding.ioffset, encoding.ioffset + 8u};
    };
    const auto earlier = read(*bound_a, operands_a->first);
    const auto later = read(*bound_b, operands_b->first);
    if (!earlier || !later || compare_intervals(*earlier, *later) != IntervalRelation::Identical) {
      return false;
    }
    if (earlier->end > metadata_.kernarg_extent(image_, *current_kernel_)) {
      return false;
    }

    // Follow every predecessor back to the ABI entry, including backedges.
    // Unknown predecessor roots or a write to either pointer SGPR fail closed.
    auto base_unchanged = [&](const Location &load) {
      std::vector<std::pair<size_t, size_t>> work{{load.block, load.index}};
      std::set<std::pair<size_t, size_t>> seen;
      bool reached_entry = false;
      while (!work.empty()) {
        if (seen.size() >= kMaxInstructions) {
          return false;
        }
        const auto [block, index] = work.back();
        work.pop_back();
        if (!seen.emplace(block, index).second) {
          continue;
        }
        if (index != 0) {
          const Location previous{block, index - 1, &cfg_views_[block].instructions[index - 1]};
          const auto name = previous.inst().mnemonic();
          if (defs(previous).intersects(base) || name.starts_with("s_swap_pc") ||
              name.starts_with("s_call") || name.starts_with("s_setpc") ||
              name.starts_with("s_movrel")) {
            return false;
          }
          work.emplace_back(block, index - 1);
          continue;
        }
        if (cfg_views_[block].is_entry) {
          if (cfg_views_[block].block->start_offset() != current_kernel_->entry_offset) {
            return false;
          }
          reached_entry = true;
        }
        for (size_t predecessor : cfg_views_[block].predecessors) {
          work.emplace_back(predecessor, cfg_views_[predecessor].instructions.size());
        }
      }
      return reached_entry;
    };
    return base_unchanged(*bound_a) && base_unchanged(*bound_b);
  };
  // One wide scalar load writes independent dwords. Matching writer PCs do
  // not make its low and high result words equal.
  if (bound_a->view->instruction == bound_b->view->instruction) {
    if (operands_a->first != operands_b->first) {
      return false;
    }
  } else if (!same_kernarg_bound()) {
    return false;
  }

  // A scalar load can complete after its instruction definition. Require a
  // full KMCNT drain on every path from each load to its own comparison.
  auto bound_completed = [&](const Location &writer, const Location &compare) {
    if (!writer.inst().is_memory_op()) {
      return true;
    }
    if (!writer.inst().mnemonic().starts_with("s_load")) {
      return false;
    }
    std::vector<std::pair<size_t, size_t>> work{{writer.block, writer.index + 1}};
    std::set<std::pair<size_t, size_t>> seen;
    bool crossed_drain = false;
    while (!work.empty()) {
      if (seen.size() >= kMaxInstructions) {
        return false;
      }
      const auto [block, index] = work.back();
      work.pop_back();
      if (!seen.emplace(block, index).second) {
        continue;
      }
      if (index == cfg_views_[block].instructions.size()) {
        for (size_t successor : cfg_views_[block].successors) {
          work.emplace_back(successor, 0);
        }
        continue;
      }
      const auto &view = cfg_views_[block].instructions[index];
      if (view.instruction == compare.view->instruction) {
        return false;
      }
      const auto fields = view.instruction->is_waitcnt()
                              ? cfg_explicit_wait_fields(block, *view.instruction, arch)
                              : std::nullopt;
      if (fields && (*fields)[counter_index(WaitCounterKind::Km)] == 0u) {
        crossed_drain = true;
        continue;
      }
      work.emplace_back(block, index + 1);
    }
    return crossed_drain;
  };
  if (!bound_completed(*bound_a, *cmp_a) || !bound_completed(*bound_b, *cmp_b)) {
    return false;
  }

  auto or_index = [&](const Location &compare, RegisterRef index)
      -> std::optional<std::pair<Location, std::pair<uint32_t, RegisterRef>>> {
    const auto writer = unique_writer(index, compare);
    if (!writer || writer->inst().mnemonic() != "v_or_b32_e32" ||
        writer->inst().num_src_operands() != 2 || writer->view->vector_skip != false) {
      return std::nullopt;
    }
    const auto constant = writer->inst().src_operand(0)->const_value();
    const auto base = operand_ref(*writer, writer->inst().src_operand(1));
    if (!constant || *constant >= 8 || !base || base->cls != RegClass::VGPR) {
      return std::nullopt;
    }
    return std::pair{*writer, std::pair{static_cast<uint32_t>(*constant), *base}};
  };
  const auto index_a = or_index(*cmp_a, operands_a->second);
  const auto index_b = or_index(*cmp_b, operands_b->second);
  if (!index_a || !index_b || index_a->second.second != index_b->second.second ||
      index_a->second.first >= index_b->second.first) {
    return false;
  }
  const auto base_a = unique_writer(index_a->second.second, index_a->first);
  const auto base_b = unique_writer(index_b->second.second, index_b->first);
  if (!base_a || !base_b || base_a->view->instruction != base_b->view->instruction ||
      base_a->view->vector_skip != false) {
    return false;
  }
  const auto &base_inst = base_a->inst();
  std::optional<int> shift_source;
  if (base_inst.mnemonic() == "v_lshlrev_b32_e32") {
    shift_source = 0;
  } else if (base_inst.mnemonic().starts_with("v_dual_lshlrev_b32")) {
    shift_source = vopd_source_begin(base_inst, index_a->second.second, "v_dual_lshlrev_b32", 2);
  }
  bool aligned = false;
  if (shift_source && base_inst.num_src_operands() > *shift_source) {
    const auto amount = base_inst.src_operand(*shift_source)->const_value();
    aligned = amount && *amount >= 3 && *amount < 32;
  } else if (base_inst.mnemonic() == "v_and_b32_e32" && base_inst.num_src_operands() == 2) {
    const auto mask = base_inst.src_operand(0)->const_value();
    aligned = mask && (static_cast<uint32_t>(*mask) & 7u) == 0;
  }
  if (!aligned) {
    return false;
  }

  // A branch from outside the expression interval must not import a
  // different EXEC, and a backedge must not reuse an earlier mask after a
  // later iteration changes its inputs. This also rules out a reissued
  // producer reaching the consumer through an earlier physical wait.
  for (const auto &[source, destination] : branch_edges) {
    if (source > base_a->offset() && destination <= base_a->offset()) {
      return false;
    }
    if (base_a->offset() < destination && destination <= cmp_b->offset() &&
        !(base_a->offset() <= source && source < cmp_b->offset())) {
      return false;
    }
    if (event.section_offset < destination && destination <= consumer_pc && source >= consumer_pc) {
      return false;
    }
  }

  const std::array<uint64_t, 5> expression_points{base_a->offset(), index_a->first.offset(),
                                                  index_b->first.offset(), cmp_a->offset(),
                                                  cmp_b->offset()};
  if (!exec_pairs_preserve_entry(current_kernel_->entry_offset, cmp_b->offset(),
                                 expression_points) ||
      !exec_pairs_preserve_entry(mask_a->offset(), mask_b->offset(), {})) {
    return false;
  }
  return true;
}

// If this masked VGPR access executes, earlier FLAT loads under the same
// EXEC also issue on the LDS FIFO. Count them backwards from a covering
// wait, stopping before any possible reissue of the reported producer.
bool Analyzer::consumer_exec_proves_flat_wait(const PendingEvent &event,
                                              const Instruction &consumer,
                                              rocjitsu::IsaFamily arch) const {
  if ((arch != rocjitsu::IsaFamily::Rdna3 && arch != rocjitsu::IsaFamily::Rdna3_5) ||
      !current_kernel_ || wavefront_size_ != 32 || cfg_has_unknown_successor_ ||
      !current_cfg_view_index_ || event.kind != WaitEventKind::FlatLoad ||
      event.counter != WaitCounterKind::Ds || event.section_offset == consumer.src_loc()) {
    return false;
  }
  const auto &instructions = cfg_views_[*current_cfg_view_index_].instructions;
  auto pos = std::ranges::lower_bound(instructions, consumer.src_loc(), {},
                                      &CfgInstructionView::section_offset);
  if (pos == instructions.end() || pos->instruction != &consumer) {
    return false;
  }
  std::optional<uint32_t> remaining;
  for (unsigned distance = 0; pos != instructions.begin() && distance < 16; ++distance) {
    --pos;
    const Instruction &inst = *pos->instruction;
    if (pos->section_offset == event.section_offset || pos->invalidates_exec) {
      break;
    }
    if (inst.is_waitcnt()) {
      if (const auto wait = cfg_counter_wait(*current_cfg_view_index_, inst, event.counter, arch)) {
        remaining = std::min(remaining.value_or(*wait), *wait);
      }
      if (remaining == 0) {
        return true;
      }
      continue;
    }
    const auto name = inst.mnemonic();
    if ((name == "flat_load_b32" || name == "flat_load_b64") && remaining) {
      amdgpu::RegisterModifiers mods;
      inst.amdgpu_register_modifiers(mods);
      const auto allocated = [&](const Operand *op, unsigned width) {
        const auto ref = op ? op->to_register_ref() : std::nullopt;
        return ref && ref->cls == RegClass::VGPR && ref->width == width &&
               ref->index + width <= current_kernel_->min_vgprs;
      };
      if (!mods.flat_scalar_address && allocated(mods.flat_address, 2) &&
          allocated(inst.dst_operand(0), name == "flat_load_b64" ? 2 : 1) && --*remaining == 0) {
        return true;
      }
      continue;
    }
    // ALU instructions that preserve EXEC and scratch loads leave the proof
    // intact. A scratch load itself contributes no LGKM credit.
    if (!is_vector_alu(inst) && name != "scratch_load_b32" && name != "s_clause" &&
        name != "s_nop" && name != "s_delay_alu" && name != "s_mov_b32" && name != "s_mov_b64" &&
        name != "s_getpc_b64" && name != "s_add_u32" && name != "s_add_i32" &&
        name != "s_addc_u32") {
      break;
    }
  }
  return false;
}

bool Analyzer::tracks_short_trans_overwrite(const PendingEvent &event, const Instruction &consumer,
                                            RegisterRef reg, WaitcheckAccessKind access,
                                            rocjitsu::IsaFamily arch) const {
  return is_short_cdna5_trans_event(event, arch) && event.check_uses &&
         access == WaitcheckAccessKind::Use && current_kernel_ && wavefront_size_ == 32 &&
         is_exec_masked_lane_access(consumer, reg);
}

bool Analyzer::should_emit_cfg_diagnostic(const PendingEvent &event, const Instruction &consumer,
                                          RegisterRef reg, WaitcheckAccessKind access,
                                          uint64_t consumer_offset, rocjitsu::IsaFamily arch) {
  const auto lane_operand = guarded_lane_operand(event, consumer, reg, access, arch);
  const bool trans_overwrite_candidate =
      tracks_short_trans_overwrite(event, consumer, reg, access, arch);
  const bool active = access_requires_active_lane(consumer, reg) || trans_overwrite_candidate;
  if (reg.cls == RegClass::VGPR && event.counter == WaitCounterKind::Load &&
      wave64_guarded_loads_.contains(event.section_offset) &&
      is_exec_masked_lane_access(consumer, reg)) {
    return false;
  }
  if (reg.cls == RegClass::VGPR && is_exec_masked_lane_access(consumer, reg) &&
      consumer_exec_proves_flat_wait(event, consumer, arch)) {
    return false;
  }
  // An SGPR relative-wait selector is consumed before this instruction's drain.
  const bool before_wait = relative_wait_operand(consumer, arch) != nullptr;
  const auto reaches =
      has_cfg_path_with_event_pending(event, consumer_offset, arch, before_wait, active, 0, {},
                                      lane_operand, false, false, {}, {}, access);
  if (reaches != false && active && !before_wait &&
      cdna5_guarded_va_drain(event, consumer, reg, arch)) {
    return false;
  }
  if (reaches || !active || cfg_has_unknown_successor_ || !is_completion_counter(event.counter)) {
    return reaches.value_or(true);
  }
  // A lane search may exceed its bound even if scalar branches force every
  // producer-to-consumer path through a full drain. Ignore lane facts and
  // partial waits in this independent, conservative disproof.
  return has_cfg_path_with_event_pending(event, consumer_offset, arch, false, false, 0, {}, {},
                                         /*scalar_full_drains_only=*/true)
      .value_or(true);
}

bool Analyzer::event_can_reach_wait(const PendingEvent &event, uint64_t wait_offset,
                                    rocjitsu::IsaFamily arch) {
  return has_cfg_path_with_event_pending(event, wait_offset, arch, true).value_or(true);
}

} // namespace rocjitsu::waitcheck_detail
