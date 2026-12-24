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
#include <utility>

namespace rocjitsu::amdgpu {

/// @brief Reuse completed instructions within a single decoder configuration.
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
/// A contiguous loop fitting the current PC window has distinct primary slots,
/// even if its content hashes collide. Repeated replacements grow that window
/// once, from 1 KiB to 8 KiB.
/// A secondary content-to-slot hint permits reuse after relocation without
/// changing primary placement. Hint collisions only lose sharing opportunities;
/// both lookups validate the full fetched window and address-space namespace.
class DecodedInstructionCache {
public:
  // Maximum number of decoded instructions retained by one cache.
  static constexpr size_t kMaxEntries = 2048;
  static_assert(std::has_single_bit(kMaxEntries));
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
      auto &entry = entries_[pc_index(pc)];
      if (entry.instruction && entry.matches(vmid, words)) [[likely]] {
        primary_hit_ = reinterpret_cast<uintptr_t>(entry.instruction.get());
        return std::move(entry.instruction);
      }
    }
    return decode_miss(decoder, vmid, words, emit_error, enabled);
  }

  /// Another issue of this exact key would take the same owner. A nested
  /// decode or clear changes the hint, and unfinished state cannot be shared.
  bool can_repeat_primary(const Instruction &inst, Words words) const {
    return primary_hit_ == reinterpret_cast<uintptr_t>(&inst) && !inst.data() &&
           !borrows_fetch_buffer(inst, words);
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
        auto &entry = entries_[pc_index(pc)];
        assert(!entry.instruction && entry.matches(vmid, words));
        entry.instruction.swap(instruction);
        return;
      }
      put(pc, vmid, words, instruction);
    }
  }

  /// @brief Drop entries before changing decoder configuration.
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

  // Start with a 1 KiB PC window. A replacement counts only when a returned
  // instruction displaces another completed instruction.
  static constexpr size_t kInitialEntries = 256;
  static_assert(std::has_single_bit(kInitialEntries) && kInitialEntries < kMaxEntries);

  // Wait for a full table's worth of replacements so short kernels can
  // finish without allocating the larger table.
  static constexpr size_t kGrowAfter = kMaxEntries;

  // Keep the relocation index small even when the primary table grows.
  static constexpr size_t kNumHints = 256;
  static_assert(std::has_single_bit(kNumHints));
  static_assert(kMaxEntries - 1 <= UINT16_MAX, "Content hints store 16-bit slot indices");

  size_t pc_index(uint64_t pc) const { return (pc / sizeof(uint32_t)) & slot_mask_; }

  static size_t content_index(Words words) {
    const uint64_t low = uint64_t{words[0]} | (uint64_t{words[1]} << 32);
    const uint64_t high = uint64_t{words[2]} | (uint64_t{words[3]} << 32);
    uint64_t hash = low ^ std::rotl(high, 21) ^ std::rotl(uint64_t{words[4]}, 43);
    hash ^= hash >> 32;
    hash *= 0xd6e8feb86659fd93ULL;
    hash ^= hash >> 32;
    return hash & (kNumHints - 1);
  }

  // Keep allocation and decoder setup out of the per-instruction cache-hit path.
  // Pass the borrowed sink by value so a hit need not materialize an emitter in memory.
  RJ_NOINLINE DecodeResult decode_miss(Decoder &decoder, uint32_t vmid, Words words,
                                       DecodeErrorEmitter emit_error, bool enabled) {
    if (enabled) {
      if (entries_) {
        primary_hit_ = 0;
        auto &shared = entries_[content_slots_[content_index(words)]];
        if (shared.instruction && shared.matches(vmid, words)) {
          return std::move(shared.instruction);
        }
      } else {
        allocate(kInitialEntries);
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
    auto slot = pc_index(pc);
    if (entries_[slot].instruction) {
      if (slot_mask_ + 1 < kMaxEntries && ++replacements_ == kGrowAfter) {
        // Entries omit the PC, so we cannot reindex them. Start empty and
        // repopulate from fresh fetches. In-flight objects are owned by callers.
        allocate(kMaxEntries);
        slot = pc_index(pc);
      } else {
        evict(entries_[slot]);
      }
    }
    auto &entry = entries_[slot];
    entry.extension = Entry::suffix(vmid, words);
    std::copy_n(words.begin(), entry.window.size(), entry.window.begin());
    entry.instruction = std::move(instruction);
    content_slots_[content_index(words)] = static_cast<uint16_t>(slot);
  }

  void allocate(size_t capacity) {
    assert(std::has_single_bit(capacity) && capacity <= kMaxEntries);
    // Growing also destroys the old table, possibly on a different worker.
    Instruction::ScopedHeapAllocation heap_allocation;
    entries_ = std::make_unique<Entry[]>(capacity);
    slot_mask_ = capacity - 1;
    replacements_ = 0;
    content_slots_.fill(0); // Hints from a previous, larger table may be out of range.
  }

  RJ_NOINLINE static void evict(Entry &entry) {
    Instruction::ScopedHeapAllocation heap_allocation;
    entry.instruction.reset();
  }

  std::unique_ptr<Entry[]> entries_;
  size_t slot_mask_ = 0;
  size_t replacements_ = 0;
  /// Identity only. A caller can destroy a borrowed instruction without returning it.
  uintptr_t primary_hit_ = 0;
  std::array<uint16_t, kNumHints> content_slots_{};
};

/// Lend one cache to functional quanta on the current thread. A worker or
/// VM run owns the instructions, so a host can unload the library after
/// the run without waiting for its thread to exit.
class WorkerDecodeCacheScope {
public:
  // Bound retained instructions across a repeated chain of dispatches.
  static constexpr size_t kMaxResidentKernels = 32;

  WorkerDecodeCacheScope() : enclosing_(std::exchange(current_, this)) {}
  ~WorkerDecodeCacheScope() { current_ = enclosing_; }
  WorkerDecodeCacheScope(const WorkerDecodeCacheScope &) = delete;
  WorkerDecodeCacheScope &operator=(const WorkerDecodeCacheScope &) = delete;

private:
  friend class ComputeUnitCore;
  struct Kernel {
    IsaFamily arch = IsaFamily::Invalid;
    rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID;
    uint64_t entry_pc = 0;
    uint32_t vmid = 0;
    bool operator==(const Kernel &) const = default;
  };

  struct Resident {
    // The CU keeps a direct cache address throughout the loan.
    DecodedInstructionCache cache;
    WorkerDecodeCacheScope *owner = nullptr;
    Kernel kernel;
  };

  Resident *borrow(Kernel kernel) {
    const auto previous = std::exchange(previous_, kernel);
    if (!recent_.front() || recent_.front()->kernel != kernel) {
      auto slot = std::find_if(recent_.begin(), recent_.end(), [&](const auto &entry) {
        return !entry || entry->kernel == kernel;
      });
      if (slot == recent_.end() || !*slot) {
        // Leave a transient kernel on the CU until the worker sees it twice.
        if (recent_.front() && kernel != previous) {
          return nullptr;
        }
        if (slot == recent_.end()) {
          --slot;
          // The decoder's legality checks depend on the family and target.
          const auto &old = (*slot)->kernel;
          if (old.arch != kernel.arch || old.target != kernel.target) {
            (*slot)->cache.clear();
          }
        } else {
          *slot = std::make_unique<Resident>();
          (*slot)->owner = this;
        }
        (*slot)->kernel = kernel;
      }
      // Keep recently promoted kernels warm across repeated dispatch chains.
      std::rotate(recent_.begin(), slot, slot + 1);
    }
    // Hide the loan from nested callbacks until this quantum returns.
    current_ = nullptr;
    return recent_.front().get();
  }

  static constinit thread_local WorkerDecodeCacheScope *current_;
  std::array<std::unique_ptr<Resident>, kMaxResidentKernels> recent_;
  Kernel previous_;
  WorkerDecodeCacheScope *enclosing_;
};

} // namespace rocjitsu::amdgpu
