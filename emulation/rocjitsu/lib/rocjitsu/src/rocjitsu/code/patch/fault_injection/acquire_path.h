// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/kernel_scope.h"
#include "rocjitsu/code/patch/fault_injection/fault_mutation_internal.h"
#include "rocjitsu/isa/instruction.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_set>

namespace rocjitsu::fault_mutation_detail {

inline Result collect_acquire_entries(const KernelOwnership &ownership, size_t owner_count,
                                      std::unordered_set<const BasicBlock *> &entries,
                                      FaultMutationError &error) {
  // All owners' hardware roots and call/return targets can bypass the
  // originating memory instruction even with a single ordinary predecessor.
  for (size_t owner_index = 0; owner_index < owner_count; ++owner_index) {
    const std::optional<KernelOwnerFlow> flow = ownership.owner_flow(owner_index);
    if (!flow) {
      return reject_fault_mutation(error, FaultMutationErrorCode::BadIdentity,
                                   "missing acquire owner flow");
    }
    for (const BasicBlock *root : flow->roots) {
      if (root) {
        entries.insert(root);
      }
    }
    for (const ScopedCfgEdge &edge : flow->call_return_edges) {
      if (edge.to) {
        entries.insert(edge.to);
      }
    }
  }
  return Result::success();
}

inline bool has_external_entry(const BasicBlock &block, std::span<const FaultMutationOwner> owners,
                               const std::unordered_set<const BasicBlock *> &entries) {
  return entries.contains(&block) ||
         std::ranges::any_of(owners, [&](const FaultMutationOwner &owner) {
           return owner.entry_offset == block.start_offset();
         });
}

inline std::optional<uint32_t> native_global_cache_scope(std::span<const uint8_t> bytes,
                                                         uint32_t opcode_word) {
  if (bytes.size() != 12) {
    return std::nullopt;
  }
  std::array<uint32_t, 3> words = {};
  std::memcpy(words.data(), bytes.data(), bytes.size());
  // Only SCOPE may vary in the native operand-free encoding.
  constexpr uint32_t kScopeMask = 3u << 18;
  if (words[0] != opcode_word || (words[1] & ~kScopeMask) != 0 || words[2] != 0) {
    return std::nullopt;
  }
  return (words[1] & kScopeMask) >> 18;
}

inline bool fence_like_form(std::string_view form) {
  constexpr std::array<std::string_view, 10> kFencePrefixes = {
      "s_dcache",  "s_icache",   "global_wb",    "global_inv",     "global_wbinv",
      "buffer_wb", "buffer_inv", "buffer_wbinv", "buffer_gl0_inv", "buffer_gl1_inv"};
  return std::ranges::any_of(kFencePrefixes,
                             [&](std::string_view prefix) { return form.starts_with(prefix); });
}

inline bool bounded_bookkeeping(const Instruction &instruction) {
  constexpr uint64_t kControlFlow =
      BRANCH | COND_BRANCH | INDIRECT_BRANCH | INDIRECT_CALL | PROGRAM_TERMINATOR;
  const std::string_view form = instruction.mnemonic();
  // Tensor and image loads can carry a decoded memory kind without the generic flag.
  return instruction.size() > 0 && instruction.amdgpu_memory_kind() == amdgpu::MemoryKind::None &&
         (!instruction.is_memory_op() || form.starts_with("s_wait")) && !instruction.is_barrier() &&
         form.find("barrier") == std::string_view::npos && !fence_like_form(form) &&
         form != "s_clause" && (instruction.flags() & kControlFlow) == 0 &&
         !instruction.branch_offset_bytes();
}

inline bool exact_fallthrough(const BasicBlock &source, const BasicBlock &destination) {
  return !source.has_terminator() && source.end_offset() == destination.start_offset() &&
         source.successors().size() == 1 && source.successors().front() == &destination;
}

// Each recipe computes the coverage of a complete invalidate in its own scope domain.
template <typename Point, typename Scope, typename Points>
bool has_later_invalidate(const Point &last_cache, Scope scope, const Points &points) {
  const BasicBlock *block = last_cache.block;
  for (typename Points::const_iterator next = points.upper_bound(last_cache.instruction->src_loc());
       next != points.end(); ++next) {
    const Point &point = next->second;
    if (point.block != block && !exact_fallthrough(*block, *point.block)) {
      break;
    }
    block = point.block;
    // Waits and writebacks can separate two fences before the first payload read.
    if (point.instruction->amdgpu_memory_kind() == amdgpu::MemoryKind::Load) {
      break;
    }
    if (point.coverage >= scope) {
      return true;
    }
  }
  return false;
}

} // namespace rocjitsu::fault_mutation_detail
