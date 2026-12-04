// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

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
  /// @param signals_barrier Whether the instruction signals a barrier: s_barrier
  ///        or s_barrier_signal, with or without _isfirst.
  /// @pre `encoding` contains between one and kMaxWords words.
  constexpr InstructionSnapshot(uint64_t pc, std::span<const uint32_t> encoding,
                                bool preserve_in_trace = false, bool is_nop = false,
                                bool signals_barrier = false)
      : pc_(pc), word_count_(static_cast<uint8_t>(encoding.size())),
        preserve_in_trace_(preserve_in_trace), is_nop_(is_nop), signals_barrier_(signals_barrier) {
    assert(!encoding.empty() && encoding.size() <= kMaxWords);
    std::ranges::copy(encoding, words_.begin());
  }

  /// Synthetic instructions can lack a complete encoding.
  static std::optional<InstructionSnapshot> capture(uint64_t pc, const Instruction &inst) {
    if (!inst.raw_encoding() || inst.size() <= 0 || inst.size() % sizeof(uint32_t) != 0 ||
        static_cast<size_t>(inst.size()) > InstructionSnapshot::kMaxWords * sizeof(uint32_t)) {
      return std::nullopt;
    }
    // Some synchronization operations lack the BARRIER flag.
    const std::string_view mnemonic = inst.mnemonic();
    const bool names_barrier = mnemonic.find("barrier") != std::string_view::npos;
    const bool preserve_in_trace = inst.is_waitcnt() || inst.has_embedded_memory_wait() ||
                                   inst.is_barrier() || names_barrier ||
                                   mnemonic.starts_with("ds_gws_") || inst.writes_pc();
    // This runs for every instruction, so the mnemonic is compared with the
    // signalling instructions only when it names a barrier at all. The other
    // s_barrier_* instructions (wait, init, join, leave) signal nothing.
    const bool signals_barrier =
        names_barrier && (mnemonic == "s_barrier" || mnemonic == "s_barrier_signal" ||
                          mnemonic == "s_barrier_signal_isfirst");
    return InstructionSnapshot{pc, std::span(inst.raw_encoding(), inst.size() / sizeof(uint32_t)),
                               preserve_in_trace, mnemonic == "s_nop", signals_barrier};
  }

  constexpr uint64_t pc() const { return pc_; }
  constexpr std::span<const uint32_t> encoding() const {
    return std::span(words_).first(word_count_);
  }

  /// Whether reports keep this instruction when eliding a trace.
  constexpr bool preserve_in_trace() const { return preserve_in_trace_; }
  constexpr bool is_nop() const { return is_nop_; }
  /// Whether the instruction signals a barrier (s_barrier, s_barrier_signal).
  constexpr bool signals_barrier() const { return signals_barrier_; }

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
  bool signals_barrier_;
};

} // namespace rocjitsu
