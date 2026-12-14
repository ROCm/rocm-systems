// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/arch/amdgpu/generated/shared/operations.h"
#include "rocjitsu/isa/instruction.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace rocjitsu {

/// Some barrier instructions, including state reads and LDS arrivals, lack the BARRIER flag.
inline bool is_barrier_for_trace(const Instruction &inst) {
  return inst.is_barrier() || inst.mnemonic().find("barrier") != std::string_view::npos;
}

/// @brief A copy of one executed instruction's PC and encoding.
///
/// @details The copy does not depend on code mappings or decoded-instruction
/// lifetimes, so a report can disassemble it after the code is rewritten or
/// unmapped. Every snapshot holds an encoding of 1 to kMaxWords words; the
/// caller must validate this length before construction, so encoding() is never empty.
class InstructionSnapshot {
public:
  /// @brief Maximum encoding length in words, matching the CU decode
  /// window, including the optional GFX10 MIMG extension.
  static constexpr size_t kMaxWords = 5;

  /// @brief Copy the complete encoding of the instruction at `pc`.
  /// @param preserve_in_trace Whether reports keep this instruction when eliding a trace.
  /// @param is_nop Whether the decoded instruction is an s_nop.
  /// @pre `encoding` contains between one and kMaxWords words.
  constexpr InstructionSnapshot(uint64_t pc, std::span<const uint32_t> encoding,
                                bool preserve_in_trace = false, bool is_nop = false)
      : pc_(pc), word_count_(static_cast<uint8_t>(encoding.size())),
        preserve_in_trace_(preserve_in_trace), is_nop_(is_nop) {
    assert(!encoding.empty() && encoding.size() <= kMaxWords);
    std::ranges::copy(encoding, words_.begin());
  }

  /// Synthetic instructions can lack a complete encoding.
  static std::optional<InstructionSnapshot> capture(uint64_t pc, const Instruction &inst) {
    auto snapshot = capture_encoding(pc, inst);
    if (snapshot) {
      snapshot->preserve_in_trace_ = preserves_in_trace(inst);
      snapshot->is_nop_ = is_nop_instruction(inst);
    }
    return snapshot;
  }

  /// Copy only the PC and encoding, for consumers that do not format traces.
  /// preserve_in_trace() and is_nop() are false.
  static std::optional<InstructionSnapshot> capture_encoding(uint64_t pc, const Instruction &inst) {
    if (!inst.raw_encoding() || inst.size() <= 0 || inst.size() % sizeof(uint32_t) != 0 ||
        static_cast<size_t>(inst.size()) > InstructionSnapshot::kMaxWords * sizeof(uint32_t)) {
      return std::nullopt;
    }
    return InstructionSnapshot{pc, std::span(inst.raw_encoding(), inst.size() / sizeof(uint32_t))};
  }

  /// Whether reports keep `inst` when eliding a trace.
  static bool preserves_in_trace(const Instruction &inst) {
    if (inst.is_waitcnt() || inst.has_embedded_memory_wait() || inst.is_barrier() ||
        inst.writes_pc()) {
      return true;
    }
    switch (inst.amdgpu_operation()) {
    case amdgpu::Operation::DS_ATOMIC_ASYNC_BARRIER_ARRIVE_B64:
    case amdgpu::Operation::DS_ATOMIC_BARRIER_ARRIVE_RTN_B64:
    case amdgpu::Operation::DS_GWS_BARRIER:
    case amdgpu::Operation::DS_GWS_INIT:
    case amdgpu::Operation::DS_GWS_SEMA_BR:
    case amdgpu::Operation::DS_GWS_SEMA_P:
    case amdgpu::Operation::DS_GWS_SEMA_RELEASE_ALL:
    case amdgpu::Operation::DS_GWS_SEMA_V:
    case amdgpu::Operation::S_BARRIER:
    case amdgpu::Operation::S_BARRIER_INIT:
    case amdgpu::Operation::S_BARRIER_JOIN:
    case amdgpu::Operation::S_BARRIER_LEAVE:
    case amdgpu::Operation::S_BARRIER_SIGNAL:
    case amdgpu::Operation::S_BARRIER_SIGNAL_ISFIRST:
    case amdgpu::Operation::S_BARRIER_WAIT:
    case amdgpu::Operation::S_GET_BARRIER_STATE:
    case amdgpu::Operation::S_WAKEUP_BARRIER:
      return true;
    case amdgpu::Operation::Unknown:
      return inst.mnemonic().find("barrier") != std::string_view::npos ||
             inst.mnemonic().starts_with("ds_gws_");
    default:
      return false;
    }
  }

  static bool is_nop_instruction(const Instruction &inst) {
    const auto op = inst.amdgpu_operation();
    if (op != amdgpu::Operation::Unknown) {
      return op == amdgpu::Operation::S_NOP;
    }
    return inst.mnemonic() == "s_nop";
  }

  constexpr uint64_t pc() const { return pc_; }
  constexpr std::span<const uint32_t> encoding() const {
    return std::span(words_).first(word_count_);
  }

  /// Whether reports keep this instruction when eliding a trace.
  constexpr bool preserve_in_trace() const { return preserve_in_trace_; }
  constexpr bool is_nop() const { return is_nop_; }

  /// Equal when the PCs and encodings are equal, regardless of reporting metadata.
  friend constexpr bool operator==(const InstructionSnapshot &lhs, const InstructionSnapshot &rhs) {
    return lhs.pc_ == rhs.pc_ && std::ranges::equal(lhs.encoding(), rhs.encoding());
  }

private:
  uint64_t pc_;
  std::array<uint32_t, kMaxWords> words_{};
  uint8_t word_count_;
  bool preserve_in_trace_;
  bool is_nop_;
};

} // namespace rocjitsu
