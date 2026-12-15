// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file register_set.h
/// @brief Register references and register sets for ISA-level register files.
///
/// @details Tracks the ordinary indexed register files (SGPR, VGPR, AccVGPR) as
/// per-index bitsets and the architectural special registers (EXEC, VCC, SCC,
/// M0, FLAT_SCRATCH, PC, MODE) as a compact singleton mask in the same set.
/// Consumers that only reason about allocatable/indexed registers (scratch
/// liveness, spilling) project the special members out with `ordinary_only()`.

#pragma once

#include "rj_array/rj_array.h"
#include "rocjitsu/base/host_cpu.h"
#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/arch/amdgpu/shared/cdna_isa_base.h"
#include "rocjitsu/isa/arch/amdgpu/shared/rdna_isa_base.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>

namespace rocjitsu {

/// @brief RegisterSet storage capacities, derived from AMDGPU family traits.
///
/// @details These are storage bounds for an ISA-independent analysis set, not
/// per-kernel allocation limits. Wave32 vs. Wave64 changes lane count, not the
/// number of SGPR/VGPR indices addressable within a wavefront register file.
inline constexpr size_t REGISTER_SET_MAX_SGPRS =
    std::max<size_t>(amdgpu::CdnaIsaBase::MAX_SGPRS_PER_WF, amdgpu::RdnaIsaBase::MAX_SGPRS_PER_WF);
inline constexpr size_t REGISTER_SET_MAX_VGPRS = MAX_SUPPORTED_ADDRESSABLE_VGPRS_PER_WF;
inline constexpr size_t REGISTER_SET_MAX_ACC_VGPRS = REGISTER_SET_MAX_VGPRS;
inline constexpr size_t REGISTER_SET_MAX_TTMPS = 16;

/// @brief Normal SGPRs safe for scratch allocation across supported families.
///
/// @details CDNA exposes 102 ordinary SGPRs per wavefront while RDNA exposes
/// 106. Liveness itself tracks the union, but generic scratch selection must be
/// conservative unless it is made target-ISA-specific.
inline constexpr size_t REGISTER_SET_ALLOCATABLE_SGPRS =
    std::min<size_t>(amdgpu::CdnaIsaBase::MAX_SGPRS_PER_WF, amdgpu::RdnaIsaBase::MAX_SGPRS_PER_WF);

/// @brief ISA-independent register-file class.
///
/// @details Each class has its own namespace. For example SGPR 4 and VGPR 4 are
/// different registers, so they must not collide in the same flat bitset. The
/// enum is deliberately small and hardware-oriented; operands that are literals,
/// labels, waitcnt immediates, message IDs, and other non-register values should
/// not produce a RegisterRef.
/// @details SGPR, VGPR, and ACC_VGPR are ordinary indexed register files with a
/// per-index bitset. EXEC, VCC, SCC, M0, FLAT_SCRATCH, PC and MODE are architectural
/// special registers: singletons (there is one EXEC, one SCC, ...), not used for
/// scratch allocation, stored in a compact membership mask. TTMP is a per-index
/// trap-temporary file that this set deliberately does not track — it has
/// neither a bitset nor a mask bit. `is_special_reg_class()` therefore names
/// specifically "held in the special mask" (including MODE), not "is it
/// indexed": it is false for TTMP just as for the ordinary classes.
enum class RegClass : uint8_t {
  SGPR,         ///< Scalar general-purpose register, indexed as sN. Ordinary, per-index.
  VGPR,         ///< Vector general-purpose register, indexed as vN. Ordinary, per-index.
  ACC_VGPR,     ///< CDNA accumulator VGPR, indexed as accN. Ordinary, per-index.
  EXEC,         ///< EXEC mask. Special singleton register.
  VCC,          ///< VCC condition mask. Special singleton register.
  SCC,          ///< Scalar condition code bit. Special singleton register.
  M0,           ///< M0 special scalar register. Special singleton register.
  FLAT_SCRATCH, ///< Flat-scratch base pair. Special singleton register.
  TTMP,         ///< Trap-temporary file (ttmpN). Per-index, but untracked here.
  PC,           ///< Program counter/control-flow dep. Special singleton register.
  MODE,         ///< Wave execution mode. Special singleton register.
};

/// @brief True if @p cls is an architectural special register (EXEC, VCC, SCC,
/// M0, FLAT_SCRATCH, PC, MODE) rather than an ordinary indexed register file
/// (SGPR, VGPR, ACC_VGPR). Special registers are singletons held in the set's
/// special mask; ordinary ones occupy per-index bitsets.
[[nodiscard]] constexpr bool is_special_reg_class(RegClass cls) {
  switch (cls) {
  case RegClass::EXEC:
  case RegClass::VCC:
  case RegClass::SCC:
  case RegClass::M0:
  case RegClass::FLAT_SCRATCH:
  case RegClass::MODE:
  case RegClass::PC:
    return true;
  case RegClass::SGPR:
  case RegClass::VGPR:
  case RegClass::ACC_VGPR:
  case RegClass::TTMP: // per-index, but held in no mask: untracked, not special
    return false;
  }
  return false;
}

/// @brief Widest special-class value that can set a bit in a special mask.
/// @details Derived from `is_special_reg_class` rather than a named enumerator,
/// so appending a RegClass keeps the bound correct without updating callers.
[[nodiscard]] constexpr uint8_t widest_special_reg_class() {
  uint8_t widest = 0;
  for (unsigned v = 0; v <= 0xFF; ++v) {
    if (is_special_reg_class(static_cast<RegClass>(v))) {
      widest = static_cast<uint8_t>(v);
    }
  }
  return widest;
}

/// @brief A contiguous register reference within one register file.
///
/// @details `index` is relative to `cls`, not a raw operand encoding value.
/// `width` is measured in 32-bit register lanes. A 64-bit SGPR pair is
/// `{RegClass::SGPR, base, 2}`. The current MR ISA max tracked operand width
/// is 32 lanes (1024-bit MFMA accumulator operands), so uint8_t has ample room.
struct RegisterRef {
  RegClass cls;
  uint16_t index;
  uint8_t width = 1;

  constexpr bool operator==(const RegisterRef &) const = default;
};

namespace register_set_detail {
struct WordOps {
  using Word = uint64_t;
  static constexpr size_t kWordBits = std::numeric_limits<Word>::digits;
  static Word word_all_bits() { return std::numeric_limits<Word>::max(); }
  static Word word_or(Word a, Word b) { return a | b; }
  static Word word_and(Word a, Word b) { return a & b; }
  static Word word_and_not(Word a, Word b) { return a & ~b; }
  static bool word_none(Word a) { return a == 0; }
  static bool word_equal(Word a, Word b) { return a == b; }
  static Word word_bit_mask(unsigned bitIndex) { return Word{1} << bitIndex; }
  // A prefix of [0, end), including the empty and full-word cases.
  static Word word_prefix(unsigned end) {
    return end == kWordBits ? word_all_bits() : (Word{1} << end) - 1;
  }
};

// Inline range operations on the compact scalar-word representation.
struct WordArrayOps final : WordOps {
  using Word = WordOps::Word;
  using WordOps::kWordBits;
  using WordOps::word_all_bits;
  using WordOps::word_and;
  using WordOps::word_and_not;
  using WordOps::word_bit_mask;
  using WordOps::word_equal;
  using WordOps::word_none;
  using WordOps::word_or;
  using WordOps::word_prefix;
  // Single-bit helpers require bitIndex < kWordBits.
  static void word_set_bit(Word &word, unsigned bitIndex) {
    word = word_or(word, word_bit_mask(bitIndex));
  }
  static void word_reset_bit(Word &word, unsigned bitIndex) {
    word = word_and_not(word, word_bit_mask(bitIndex));
  }
  static bool word_test_bit(Word word, unsigned bitIndex) {
    return !word_none(word_and(word, word_bit_mask(bitIndex)));
  }
  static Word word_range(unsigned begin, unsigned end) {
    return word_and_not(word_prefix(end), word_prefix(begin));
  }

  // Visit a nonempty, in-bounds bit range. Stop when an operation returns a
  // value other than kContinue; otherwise return kContinue after the last word.
  // Full words need no range mask. Inline to retain the caller's capacity bounds.
  template <typename WordType, size_t NumWords, typename Operation>
  [[gnu::always_inline]] static inline bool visit_range(std::span<WordType, NumWords> words,
                                                        size_t startBit, size_t endBit,
                                                        Operation operation) {
    // Prologue: initial partial word.
    size_t word = startBit / kWordBits;
    const size_t firstBitInWord = startBit % kWordBits;
    if (firstBitInWord != 0) {
      const size_t endBitInWord = std::min(kWordBits, endBit - word * kWordBits);
      const Word mask = word_range(firstBitInWord, endBitInWord);
      if (operation.partial_word(words[word], mask) != Operation::kContinue) {
        return !Operation::kContinue;
      }
      if (endBitInWord < kWordBits) {
        return Operation::kContinue;
      }
      ++word;
    }

    // Middle loop: full words.
    const size_t endWord = endBit / kWordBits;
    for (; word < endWord; ++word) {
      if (operation.full_word(words[word]) != Operation::kContinue) {
        return !Operation::kContinue;
      }
    }

    // Epilogue: final partial word.
    const size_t endBitInWord = endBit % kWordBits;
    if (endBitInWord != 0) {
      const Word mask = word_prefix(endBitInWord);
      return operation.partial_word(words[word], mask);
    }
    return Operation::kContinue;
  }

  struct ContainsWords {
    static constexpr bool kContinue = true;
    bool partial_word(const Word &word, Word mask) const {
      return word_none(word_and_not(mask, word));
    }
    bool full_word(const Word &word) const { return word_equal(word, word_all_bits()); }
  };
  struct IntersectsWords {
    static constexpr bool kContinue = false;
    bool partial_word(const Word &word, Word mask) const {
      return !word_none(word_and(word, mask));
    }
    bool full_word(const Word &word) const { return !word_none(word); }
  };

  template <typename Update> struct UpdateWords {
    static constexpr bool kContinue = true;
    Update update;
    bool partial_word(Word &word, Word mask) const {
      word = update(word, mask);
      return true;
    }
    bool full_word(Word &word) const {
      word = update(word, word_all_bits());
      return true;
    }
  };

  template <size_t CapacityBits, size_t NumWords, typename Update>
  static void update_range(std::span<Word, NumWords> words, size_t startBit, size_t numBits,
                           Update update) {
    if (numBits == 0) {
      return;
    }
    if (startBit >= CapacityBits) {
      return;
    }
    const size_t endBit = startBit + std::min(numBits, CapacityBits - startBit);
    visit_range(words, startBit, endBit, UpdateWords<Update>{update});
  }
  template <size_t CapacityBits, size_t NumWords>
  static void set_range(std::span<Word, NumWords> words, size_t startBit, size_t numBits) {
    if (numBits == 1) {
      if (startBit < CapacityBits) {
        word_set_bit(words[startBit / kWordBits], startBit % kWordBits);
      }
      return;
    }
    update_range<CapacityBits>(words, startBit, numBits, word_or);
  }
  template <size_t CapacityBits, size_t NumWords>
  static void reset_range(std::span<Word, NumWords> words, size_t startBit, size_t numBits) {
    if (numBits == 1) {
      if (startBit < CapacityBits) {
        word_reset_bit(words[startBit / kWordBits], startBit % kWordBits);
      }
      return;
    }
    update_range<CapacityBits>(words, startBit, numBits, word_and_not);
  }
  template <size_t CapacityBits, size_t NumWords>
  static bool contains_range(std::span<const Word, NumWords> words, size_t startBit,
                             size_t numBits) {
    if (startBit >= CapacityBits || numBits > CapacityBits - startBit) {
      return false;
    }
    if (numBits == 1) {
      return word_test_bit(words[startBit / kWordBits], startBit % kWordBits);
    }
    if (numBits == 0) {
      return true;
    }
    const size_t endBit = startBit + numBits;

    return visit_range(words, startBit, endBit, ContainsWords{});
  }
  template <size_t CapacityBits, size_t NumWords>
  static bool intersects_range(std::span<const Word, NumWords> words, size_t startBit,
                               size_t numBits) {
    if (numBits == 1) {
      return startBit < CapacityBits &&
             word_test_bit(words[startBit / kWordBits], startBit % kWordBits);
    }
    if (numBits == 0 || startBit >= CapacityBits) {
      return false;
    }
    const size_t endBit = startBit + std::min(numBits, CapacityBits - startBit);

    return visit_range(words, startBit, endBit, IntersectsWords{});
  }
};
} // namespace register_set_detail

/// @brief Per-class register set used for def/use and liveness dataflow.
///
/// @details A RegisterSet can represent an instruction's use set, def set,
/// basic-block live-in/live-out set, or live-before/live-after set. It stores
/// the ordinary indexed classes (SGPR, VGPR, AccVGPR) as per-index bitsets and
/// the architectural special registers (EXEC, VCC, ...) as a singleton
/// membership mask. Set operations are member-wise, so the ordinary classes
/// and the special mask all stay disjoint.
///
/// @details Special classes are singleton resources: `expand`, `erase`, and
/// `contains` ignore a special `RegisterRef`'s index/width and act on the
/// class as a whole, and full iteration emits a canonical `{cls, 0, 1}` ref
/// per present special class. The general APIs (`size`, `none`, `for_each`)
/// describe the full set; consumers that reason only about allocatable/indexed
/// registers use the ordinary views (`ordinary_size`, `for_each_ordinary`,
/// `ordinary_only`) so singleton special state never looks spillable or indexed.
class RegisterSet {
  using Ops = register_set_detail::WordArrayOps;
  using Word = Ops::Word;
  static constexpr int kSgprWords = (REGISTER_SET_MAX_SGPRS + 63) / 64;
  static constexpr int kVgprWords = (REGISTER_SET_MAX_VGPRS + 63) / 64;
  static constexpr int kAccWords = (REGISTER_SET_MAX_ACC_VGPRS + 63) / 64;
  static constexpr int kWords = kSgprWords + kVgprWords + kAccWords;
  std::span<Word, kSgprWords> sgprs() {
    return std::span<Word, kSgprWords>(words_ + 0, kSgprWords);
  }
  std::span<const Word, kSgprWords> sgprs() const {
    return std::span<const Word, kSgprWords>(words_ + 0, kSgprWords);
  }
  std::span<Word, kVgprWords> vgprs() {
    return std::span<Word, kVgprWords>(words_ + kSgprWords, kVgprWords);
  }
  std::span<const Word, kVgprWords> vgprs() const {
    return std::span<const Word, kVgprWords>(words_ + kSgprWords, kVgprWords);
  }
  std::span<Word, kAccWords> acc_vgprs() {
    return std::span<Word, kAccWords>(words_ + kSgprWords + kVgprWords, kAccWords);
  }
  std::span<const Word, kAccWords> acc_vgprs() const {
    return std::span<const Word, kAccWords>(words_ + kSgprWords + kVgprWords, kAccWords);
  }

public:
  // Flat storage for whole-set algorithms; bits outside valid register ranges
  // must stay zero. The final word holds the special singletons, not padding.
  std::span<uint64_t, kWords + 1> bit_words() { return words_; }
  std::span<const uint64_t, kWords + 1> bit_words() const { return words_; }

  // Consecutive VGPR and accumulator words for vector-only state updates.
  auto vector_words() { return bit_words().subspan<kSgprWords, kVgprWords + kAccWords>(); }
  auto vector_words() const { return bit_words().subspan<kSgprWords, kVgprWords + kAccWords>(); }

  // Read-only logical class storage for bounded allocation searches; untracked
  // classes have no words. Padding bits remain zero and are not real registers.
  std::span<const uint64_t> class_words(RegClass cls) const {
    switch (cls) {
    case RegClass::SGPR:
      return sgprs();
    case RegClass::VGPR:
      return vgprs();
    case RegClass::ACC_VGPR:
      return acc_vgprs();
    default:
      return {};
    }
  }

  /// @brief Add `ref`. For ordinary classes this marks every 32-bit lane it
  /// covers; for special classes it marks the singleton (index/width ignored).
  // Keep constant register classes and widths visible in iteration callbacks.
  [[gnu::always_inline]] inline void expand(RegisterRef ref);

  /// @brief Remove `ref`. For ordinary classes this clears every lane it
  /// covers; for special classes it clears the singleton (index/width ignored).
  void erase(RegisterRef ref);

  /// @brief Remove every register in one class (ordinary bitset or special bit).
  void clear_class(RegClass cls);

  /// @brief Return true if `ref` is present. For ordinary classes every covered
  /// lane must be present; for special classes only membership is checked.
  // Inline the class/width dispatch and expose the read-only contract so
  // iteration can omit mutation checks around callbacks using contains().
  [[nodiscard, gnu::pure, gnu::always_inline]] inline bool contains(RegisterRef ref) const;

  /// @brief Return true if any lane covered by `ref` is present.
  ///
  /// @details The any-of counterpart to contains(). Register allocation asks
  /// this to reject a candidate tuple: a run is usable only when none of its
  /// lanes is in the unavailable set. Classes RegisterSet does not track answer
  /// false, matching contains().
  // Keep the class/range dispatch visible, as for contains(): outlining it adds
  // aggregate-argument packing and saved-register costs to allocation queries.
  [[nodiscard, gnu::pure, gnu::always_inline]] inline bool intersects(RegisterRef ref) const;

  /// @brief Return true when neither the ordinary bitsets nor the special mask
  /// hold any member.
  [[nodiscard]] bool none() const;

  /// @brief Total number of members: ordinary single-lane registers plus
  /// distinct special singletons.
  [[nodiscard]] size_t size(uint64_t cpu_flags = resolve_host_cpu_flags()) const;

  /// @brief Number of ordinary single-lane registers only (SGPR + VGPR +
  /// AccVGPR), excluding special singletons. Use this for scratch/slot sizing.
  [[nodiscard]] size_t ordinary_size(uint64_t cpu_flags = resolve_host_cpu_flags()) const;

  /// @brief True if any special singleton is present.
  [[nodiscard]] bool has_specials() const { return special_regs() != 0; }

  /// @brief Return true if any member is present in both sets (ordinary or special).
  [[nodiscard]] bool intersects(const RegisterSet &rhs) const;

  // Keep adjacent set operations visible for fusion. Clang otherwise outlines
  // these short scalar loops before it can optimize their constant extents.
  [[gnu::always_inline]] RegisterSet &operator|=(const RegisterSet &rhs);
  [[gnu::always_inline]] RegisterSet &operator&=(const RegisterSet &rhs);
  [[gnu::always_inline]] RegisterSet &operator-=(const RegisterSet &rhs);

  friend RegisterSet operator|(RegisterSet lhs, const RegisterSet &rhs) {
    lhs |= rhs;
    return lhs;
  }
  friend RegisterSet operator&(RegisterSet lhs, const RegisterSet &rhs) {
    lhs &= rhs;
    return lhs;
  }
  friend RegisterSet operator-(RegisterSet lhs, const RegisterSet &rhs) {
    lhs -= rhs;
    return lhs;
  }

  friend bool operator==(const RegisterSet &a, const RegisterSet &b) {
    if (a.special_regs() != b.special_regs()) {
      return false;
    }
    // Check the small scalar prefix before scanning the vector classes.
    uint64_t different = 0;
    for (int i = 0; i < kSgprWords; ++i) {
      different |= a.words_[i] ^ b.words_[i];
    }
    if (different != 0) {
      return false;
    }
    uint64_t different_vector = 0;
    for (int i = kSgprWords; i < kWords; ++i) {
      different_vector |= a.words_[i] ^ b.words_[i];
    }
    return different_vector == 0;
  }

  /// @brief Return a copy holding only the ordinary members; special singletons
  /// are dropped. This is the projection scratch/liveness/spill consumers use.
  [[nodiscard]] RegisterSet ordinary_only() const {
    RegisterSet copy = *this;
    copy.special_regs() = 0;
    return copy;
  }

  // Return only vector registers without enumerating and rebuilding their members.
  [[nodiscard, gnu::always_inline]] RegisterSet vector_only() const {
    RegisterSet copy;
    for (int i = kSgprWords; i < kWords; ++i) {
      copy.words_[i] = words_[i];
    }
    return copy;
  }

  // Return the first shared member in for_each order, optionally excluding a set.
  // No temporary intersection or per-member callbacks are needed.
  [[nodiscard]] std::optional<RegisterRef>
  first_intersection(const RegisterSet &rhs, const RegisterSet *excluded = nullptr,
                     uint64_t cpu_flags = resolve_host_cpu_flags()) const {
    const int64_t bit = rj_array_first_intersection_u64(
        cpu_flags, words_, rhs.words_, excluded ? excluded->words_ : nullptr, kWords + 1);
    if (bit < 0) {
      return std::nullopt;
    }
    if (bit < kSgprWords * 64) {
      return RegisterRef{RegClass::SGPR, static_cast<uint16_t>(bit), 1};
    }
    if (bit < (kSgprWords + kVgprWords) * 64) {
      return RegisterRef{RegClass::VGPR, static_cast<uint16_t>(bit - kSgprWords * 64), 1};
    }
    if (bit < kWords * 64) {
      return RegisterRef{RegClass::ACC_VGPR,
                         static_cast<uint16_t>(bit - (kSgprWords + kVgprWords) * 64), 1};
    }
    return RegisterRef{static_cast<RegClass>(bit - kWords * 64), 0, 1};
  }

  // Compare the sequences emitted by for_each, including the proper-prefix rule.
  // The missing side at the first differing bit may already be exhausted.
  [[nodiscard]] bool lexicographically_less(const RegisterSet &rhs,
                                            uint64_t cpu_flags = resolve_host_cpu_flags()) const {
    if (*this == rhs) {
      return false;
    }
    const int64_t bit = rj_array_first_difference_u64(cpu_flags, words_, rhs.words_, kWords + 1);
    if (bit < 0) {
      return false;
    }
    const int word = static_cast<int>(bit / 64);
    const int offset = static_cast<int>(bit % 64);
    const bool left_has = ((words_[word] >> offset) & 1) != 0;
    const RegisterSet &missing = left_has ? rhs : *this;
    if ((missing.words_[word] >> offset) != 0) {
      return left_has;
    }
    uint64_t remaining = 0;
    for (int i = word + 1; i <= kWords; ++i) {
      remaining |= missing.words_[i];
    }
    return remaining ? left_has : !left_has;
  }

  // Liveness updates indexable registers only; singleton effects are tracked separately.
  [[gnu::always_inline]] void apply_ordinary_transfer(const RegisterSet &kill,
                                                      const RegisterSet &gen) {
    transfer_words<0, kWords>(*this, kill, gen);
  }

  enum class Portion { All, Ordinary, Vector };

  // Include members of value outside excluded, restricted to the selected classes.
  template <Portion portion = Portion::All>
  [[gnu::always_inline]] void add_difference(const RegisterSet &value,
                                             const RegisterSet &excluded) {
    constexpr int begin = portion == Portion::Vector ? kSgprWords : 0;
    constexpr int end = portion == Portion::All ? kWords + 1 : kWords;
    transfer_words<begin, end>(value, excluded, *this);
  }

  /// @brief Invoke @p f with each member of the full set.
  ///
  /// @details Visits ordinary SGPRs, VGPRs, then AccVGPRs in ascending index
  /// order (each as a @c width=1 RegisterRef), then each present special class
  /// in ascending `RegClass` order as a canonical `{cls, 0, 1}` ref.
  template <typename F> void for_each(F &&f) const {
    for_each_ordinary(f);
    for_each_special([&](RegClass cls) { f(RegisterRef{cls, 0, 1}); });
  }

  /// @brief Invoke @p f with each ordinary single-lane register (SGPR, VGPR,
  /// AccVGPR) in ascending index order. Special singletons are not visited.
  template <typename F> void for_each_ordinary(F &&f) const {
    for_each_bits<RegClass::SGPR>(sgprs(), f);
    for_each_bits<RegClass::VGPR>(vgprs(), f);
    for_each_bits<RegClass::ACC_VGPR>(acc_vgprs(), f);
  }

  /// @brief Invoke @p f with each present special class, in ascending
  /// `RegClass` value order.
  template <typename F> void for_each_special(F &&f) const {
    uint16_t bits = static_cast<uint16_t>(special_regs());
    while (bits != 0) {
      const auto i = static_cast<uint8_t>(std::countr_zero(bits));
      f(static_cast<RegClass>(i));
      bits &= static_cast<uint16_t>(bits - 1);
    }
  }

private:
  /// @brief Mask bit for a special class. Only valid for special classes.
  static constexpr uint16_t special_bit(RegClass cls) {
    return static_cast<uint16_t>(1u << static_cast<uint8_t>(cls));
  }

  // Special-class helpers use a 16-bit logical mask within the final word.
  // Widen those helpers too if more RegClass bits become necessary.
  static_assert(widest_special_reg_class() < 16,
                "the logical special mask must hold a bit for every special RegClass");

  // Keep construction and the callback together so the class stays constant.
  // Clang needs a call-site hint for larger callbacks, such as string formatting.
  // Their callees still follow the compiler's normal inlining decisions.
  template <RegClass cls, typename F>
  [[gnu::always_inline]] static inline void emit_register(F &f, uint16_t index) {
#if defined(__clang__)
    [[clang::always_inline]]
#endif
    f(RegisterRef{cls, index, 1});
  }

  // Keep the class constant even when this helper is not inlined.
  // Reload after callbacks so forward membership edits remain observable.
  template <RegClass cls, size_t Words, typename F>
  static void for_each_bits(std::span<const Word, Words> words, F &f) {
    constexpr size_t group = Words >= 4 ? 4 : 1;
    static_assert(Words % group == 0);
    for (size_t base = 0; base < Words; base += group) {
      // Skip empty groups only before callbacks. Reload each subsequent word so
      // forward membership edits remain visible even within a group.
      if constexpr (group == 4) {
        if ((words[base] | words[base + 1] | words[base + 2] | words[base + 3]) == 0) {
          continue;
        }
      }
      for (size_t word = base; word < base + group; ++word) {
        uint64_t members = words[word], remaining = members;
        unsigned cursor = 0;
        if (members == UINT64_MAX) {
          RJ_UNROLL(8)
          for (; cursor < 64; ++cursor) {
            emit_register<cls>(f, static_cast<uint16_t>(word * 64 + cursor));
            members = words[word];
            if (members != UINT64_MAX) {
              // This excludes the visited bit and naturally becomes zero at bit 63.
              remaining = members & (~uint64_t{1} << cursor);
              break;
            }
          }
          if (cursor == 64) {
            remaining = 0;
          }
        }
        while (remaining) {
          const unsigned bit = std::countr_zero(remaining);
          emit_register<cls>(f, static_cast<uint16_t>(word * 64 + bit));
          const uint64_t updated = words[word];
          if (updated != members) [[unlikely]] {
            remaining = updated & (~uint64_t{1} << bit);
            members = updated;
          } else {
            remaining &= remaining - 1;
          }
        }
      }
    }
  }

  // Exact aliases are safe because each word depends only on that index.
  template <int begin, int end>
  [[gnu::always_inline]] void transfer_words(const RegisterSet &value, const RegisterSet &kill,
                                             const RegisterSet &gen) {
    for (int i = begin; i < end; ++i) {
      words_[i] = (value.words_[i] & ~kill.words_[i]) | gen.words_[i];
    }
  }

  // One actual array permits bulk calls across classes without pointer arithmetic
  // crossing separate member arrays. Unused class-tail bits remain zero.
  Word words_[kWords + 1]{};

  /// @brief Bit `static_cast<uint8_t>(cls)` set iff special class `cls` is
  /// present. Only special-class bits are ever set (see `expand`).
  Word &special_regs() { return words_[kWords]; }
  Word special_regs() const { return words_[kWords]; }
};

inline void RegisterSet::expand(RegisterRef ref) {
  const size_t numBits = std::max<size_t>(1, ref.width);
  switch (ref.cls) {
  case RegClass::SGPR:
    Ops::set_range<REGISTER_SET_MAX_SGPRS>(sgprs(), ref.index, numBits);
    break;
  case RegClass::VGPR:
    Ops::set_range<REGISTER_SET_MAX_VGPRS>(vgprs(), ref.index, numBits);
    break;
  case RegClass::ACC_VGPR:
    Ops::set_range<REGISTER_SET_MAX_ACC_VGPRS>(acc_vgprs(), ref.index, numBits);
    break;
  case RegClass::TTMP:
    // Trap temporaries are known to the ISA but not tracked by this set: no
    // bitset and no mask bit, so index/width are dropped (as they are on the
    // general def/use path). Explicit arm keeps the switch exhaustive.
    break;
  case RegClass::EXEC:
  case RegClass::VCC:
  case RegClass::SCC:
  case RegClass::M0:
  case RegClass::FLAT_SCRATCH:
  case RegClass::MODE:
  case RegClass::PC:
    // Special singleton: index/width are meaningless, so just set its bit.
    special_regs() |= special_bit(ref.cls);
    break;
  }
}

inline void RegisterSet::erase(RegisterRef ref) {
  const size_t numBits = std::max<size_t>(1, ref.width);
  switch (ref.cls) {
  case RegClass::SGPR:
    Ops::reset_range<REGISTER_SET_MAX_SGPRS>(sgprs(), ref.index, numBits);
    break;
  case RegClass::VGPR:
    Ops::reset_range<REGISTER_SET_MAX_VGPRS>(vgprs(), ref.index, numBits);
    break;
  case RegClass::ACC_VGPR:
    Ops::reset_range<REGISTER_SET_MAX_ACC_VGPRS>(acc_vgprs(), ref.index, numBits);
    break;
  case RegClass::TTMP: // untracked: nothing to clear
    break;
  case RegClass::EXEC:
  case RegClass::VCC:
  case RegClass::SCC:
  case RegClass::M0:
  case RegClass::FLAT_SCRATCH:
  case RegClass::MODE:
  case RegClass::PC:
    special_regs() &= static_cast<uint16_t>(~special_bit(ref.cls));
    break;
  }
}

inline void RegisterSet::clear_class(RegClass cls) {
  switch (cls) {
  case RegClass::SGPR:
    std::fill(std::begin(sgprs()), std::end(sgprs()), Word{});
    break;
  case RegClass::VGPR:
    std::fill(std::begin(vgprs()), std::end(vgprs()), Word{});
    break;
  case RegClass::ACC_VGPR:
    std::fill(std::begin(acc_vgprs()), std::end(acc_vgprs()), Word{});
    break;
  case RegClass::TTMP: // untracked: nothing to clear
    break;
  case RegClass::EXEC:
  case RegClass::VCC:
  case RegClass::SCC:
  case RegClass::M0:
  case RegClass::FLAT_SCRATCH:
  case RegClass::MODE:
  case RegClass::PC:
    special_regs() &= static_cast<uint16_t>(~special_bit(cls));
    break;
  }
}

inline bool RegisterSet::contains(RegisterRef ref) const {
  const size_t numBits = std::max<size_t>(1, ref.width);
  switch (ref.cls) {
  case RegClass::SGPR:
    return Ops::contains_range<REGISTER_SET_MAX_SGPRS>(sgprs(), ref.index, numBits);
  case RegClass::VGPR:
    return Ops::contains_range<REGISTER_SET_MAX_VGPRS>(vgprs(), ref.index, numBits);
  case RegClass::ACC_VGPR:
    return Ops::contains_range<REGISTER_SET_MAX_ACC_VGPRS>(acc_vgprs(), ref.index, numBits);
  case RegClass::TTMP: // untracked: never present
    return false;
  case RegClass::EXEC:
  case RegClass::VCC:
  case RegClass::SCC:
  case RegClass::M0:
  case RegClass::FLAT_SCRATCH:
  case RegClass::MODE:
  case RegClass::PC:
    return (special_regs() & special_bit(ref.cls)) != 0;
  }
  return false; // unreachable for a valid RegClass; a new class trips -Wswitch first
}

inline bool RegisterSet::none() const {
  if (special_regs() != 0) {
    return false;
  }
  uint64_t present = 0;
  for (int i = 0; i < kSgprWords; ++i) {
    present |= words_[i];
  }
  if (present != 0) {
    return false;
  }
  uint64_t vector_bits = 0;
  for (int i = kSgprWords; i < kWords; ++i) {
    vector_bits |= words_[i];
  }
  return vector_bits == 0;
}

inline size_t RegisterSet::size(uint64_t cpu_flags) const {
  return rj_array_count_bits_u64(cpu_flags, words_, kWords + 1);
}

inline size_t RegisterSet::ordinary_size(uint64_t cpu_flags) const {
  return rj_array_count_bits_u64(cpu_flags, words_, kWords);
}

inline bool RegisterSet::intersects(RegisterRef ref) const {
  const size_t numBits = std::max<size_t>(1, ref.width);
  switch (ref.cls) {
  case RegClass::SGPR:
    return Ops::intersects_range<REGISTER_SET_MAX_SGPRS>(sgprs(), ref.index, numBits);
  case RegClass::VGPR:
    return Ops::intersects_range<REGISTER_SET_MAX_VGPRS>(vgprs(), ref.index, numBits);
  case RegClass::ACC_VGPR:
    return Ops::intersects_range<REGISTER_SET_MAX_ACC_VGPRS>(acc_vgprs(), ref.index, numBits);
  default:
    return false;
  }
}

inline bool RegisterSet::intersects(const RegisterSet &rhs) const {
  if ((special_regs() & rhs.special_regs()) != 0) {
    return true;
  }
  uint64_t common = 0;
  for (int i = 0; i < kSgprWords; ++i) {
    common |= words_[i] & rhs.words_[i];
  }
  if (common != 0) {
    return true;
  }
  uint64_t vector_bits = 0;
  for (int i = kSgprWords; i < kWords; ++i) {
    vector_bits |= words_[i] & rhs.words_[i];
  }
  return vector_bits != 0;
}

inline RegisterSet &RegisterSet::operator|=(const RegisterSet &rhs) {
  for (int i = 0; i < kWords; ++i) {
    words_[i] |= rhs.words_[i];
  }
  special_regs() |= rhs.special_regs();
  return *this;
}

inline RegisterSet &RegisterSet::operator&=(const RegisterSet &rhs) {
  for (int i = 0; i < kWords; ++i) {
    words_[i] &= rhs.words_[i];
  }
  special_regs() &= rhs.special_regs();
  return *this;
}

inline RegisterSet &RegisterSet::operator-=(const RegisterSet &rhs) {
  for (int i = 0; i < kWords; ++i) {
    words_[i] &= ~rhs.words_[i];
  }
  special_regs() &= static_cast<uint16_t>(~rhs.special_regs());
  return *this;
}

} // namespace rocjitsu
