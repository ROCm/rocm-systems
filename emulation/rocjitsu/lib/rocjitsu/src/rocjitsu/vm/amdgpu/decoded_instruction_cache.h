// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <memory>
#include <span>

namespace rocjitsu::amdgpu {

/// @brief Reuse completed instructions on one CU's issue path.
///
/// @details Fetchability and the byte I$ remain authoritative: lookups compare
/// all fetched words, including literals, so code maintenance and debugger
/// writes cannot reuse stale decodes.
/// Instructions that borrow the fetch buffer cannot be retained. Entries use
/// heap storage because a CU can run on different workers. Re-execution follows
/// the Instruction::execute contract; completed memory state is retired before
/// return and reset before its next preparation. The decoder consumes bytes, not
/// their PC: identical fetched windows can share a decode at different addresses.
/// PC-relative execution still reads the issuing wave's current PC.
/// Up to kNumEntries consecutive four-byte instructions occupy distinct primary
/// slots, so content-hash collisions cannot evict them from a contiguous loop.
/// A secondary content-to-slot hint permits reuse after relocation without
/// changing primary placement. Hint collisions only lose sharing opportunities;
/// both lookups validate the full fetched window and address-space namespace.
class DecodedInstructionCache {
public:
  // Bounded host-speed choice; direct indexing requires a power of two.
  static constexpr size_t kNumEntries = 256;
  static_assert(kNumEntries != 0 && (kNumEntries & (kNumEntries - 1)) == 0);
  // The CU fetches four words plus a fifth for GFX10 MIMG with NSA=3.
  // The fifth word in the key is zero for ordinary four-word fetches.
  static constexpr size_t kNumWords = 5;
  using Words = std::span<const uint32_t, kNumWords>;

  ~DecodedInstructionCache() { clear(); }

  /// @brief Decode from freshly fetched words, or take the matching cached object.
  ///
  /// @details The CU uses heap storage for every miss, including uncached
  /// asynchronous operations and debugger execution. The allocation guard also
  /// bypasses an unrelated decoder pool installed by the caller.
  /// @param enabled False bypasses reuse and table allocation while debugging.
  [[gnu::always_inline]] DecodeResult decode(Decoder &decoder, uint64_t pc, uint32_t vmid,
                                             Words words, const DecodeErrorEmitter &emit_error,
                                             bool enabled = true) {
    if (enabled && entries_) [[likely]] {
      auto &entry = entries_->slots[pc_index(pc)];
      if (entry.instruction && entry.matches(vmid, words)) [[likely]] {
        primary_hit_ = reinterpret_cast<uintptr_t>(entry.instruction.get());
        return std::move(entry.instruction);
      }
    }
    return decode_miss(decoder, vmid, words, emit_error, enabled);
  }

  /// Return an instruction with the PC, VMID and words passed to decode().
  /// A deferred pipeline may already own it, and tensor DMA retains its
  /// continuation outside this cache.
  [[gnu::always_inline]] void return_completed(uint64_t pc, uint32_t vmid, Words words,
                                               DecodeResult &decoded) {
    if (decoded.failed()) {
      return;
    }
    auto &instruction = decoded.value();
    if (instruction->amdgpu_memory_addressing() != MemoryAddressing::Tensor &&
        !instruction->data() && !borrows_fetch_buffer(*instruction, words)) {
      if (primary_hit_ == reinterpret_cast<uintptr_t>(instruction.get())) {
        // decode() validated this key and took the sole instruction owner.
        // A nested decode, installation or clear replaces the hint, so no
        // intervening operation could have reused the empty slot.
        auto &entry = entries_->slots[pc_index(pc)];
        assert(!entry.instruction && entry.matches(vmid, words));
        entry.instruction.swap(instruction);
        return;
      }
      put(pc, vmid, words, instruction);
    }
  }

  /// @brief Drop entries before replacing the decoder/target, or destroying this CU.
  void clear() {
    Instruction::ScopedHeapAllocation heap_allocation;
    primary_hit_ = 0;
    entries_.reset();
  }

private:
  struct Entry {
    // Compare the ordinary 16-byte fetch as one unit. Pair the rarely used
    // extension with the namespace so all five fetched words still count.
    static uint64_t suffix(uint32_t vmid, Words words) {
      return (uint64_t{words.back()} << 32) | vmid;
    }

    [[gnu::always_inline]] bool matches(uint32_t vmid, Words words) const {
      return extension == suffix(vmid, words) &&
             std::equal(window.begin(), window.end(), words.begin());
    }

    std::array<uint32_t, kNumWords - 1> window{};
    uint64_t extension = 0;
    std::unique_ptr<Instruction> instruction;
  };

  static_assert(kNumEntries <= 256, "Content hints store eight-bit slot indices");

  struct Table {
    std::array<Entry, kNumEntries> slots;
    std::array<uint8_t, kNumEntries> content_slots{};
  };

  static size_t pc_index(uint64_t pc) { return (pc / sizeof(uint32_t)) & (kNumEntries - 1); }

  static size_t content_index(Words words) {
    const uint64_t low = uint64_t{words[0]} | (uint64_t{words[1]} << 32);
    const uint64_t high = uint64_t{words[2]} | (uint64_t{words[3]} << 32);
    uint64_t hash = low ^ std::rotl(high, 21) ^ std::rotl(uint64_t{words[4]}, 43);
    hash ^= hash >> 32;
    hash *= 0xd6e8feb86659fd93ULL;
    hash ^= hash >> 32;
    return hash & (kNumEntries - 1);
  }

  // Keep allocation and decoder setup out of the per-instruction cache-hit path.
  // Pass the borrowed sink by value so a hit need not materialize an emitter in memory.
  RJ_NOINLINE DecodeResult decode_miss(Decoder &decoder, uint32_t vmid, Words words,
                                       DecodeErrorEmitter emit_error, bool enabled) {
    if (enabled) {
      if (entries_) {
        primary_hit_ = 0;
        auto &shared = entries_->slots[entries_->content_slots[content_index(words)]];
        if (shared.instruction && shared.matches(vmid, words)) {
          return std::move(shared.instruction);
        }
      } else {
        entries_ = std::make_unique<Table>();
      }
    }
    Instruction::ScopedHeapAllocation heap_allocation;
    auto decoded = decoder.decode(words.data(), emit_error);
    // The decoder or its diagnostic callback may have reentered this cache.
    primary_hit_ = 0;
    return decoded;
  }

  [[gnu::always_inline]] static bool borrows_fetch_buffer(const Instruction &inst, Words words) {
    const auto raw = reinterpret_cast<uintptr_t>(inst.raw_encoding());
    const auto begin = reinterpret_cast<uintptr_t>(words.data());
    return raw >= begin && raw - begin < words.size_bytes();
  }

  RJ_NOINLINE void put(uint64_t pc, uint32_t vmid, Words words,
                       std::unique_ptr<Instruction> &instruction) {
    primary_hit_ = 0;
    // A callback can clear the table during issue.
    if (!entries_) {
      return;
    }
    const auto slot = pc_index(pc);
    auto &entry = entries_->slots[slot];
    if (entry.instruction) {
      evict(entry);
    }
    entry.extension = Entry::suffix(vmid, words);
    std::copy_n(words.begin(), entry.window.size(), entry.window.begin());
    entry.instruction = std::move(instruction);
    entries_->content_slots[content_index(words)] = static_cast<uint8_t>(slot);
  }

  RJ_NOINLINE static void evict(Entry &entry) {
    Instruction::ScopedHeapAllocation heap_allocation;
    entry.instruction.reset();
  }

  std::unique_ptr<Table> entries_;
  /// Identity only. A caller can destroy a borrowed instruction without returning it.
  uintptr_t primary_hit_ = 0;
};

} // namespace rocjitsu::amdgpu
