// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file cache.h
/// @brief Set-associative cache data structure with LRU replacement and MOESI coherence tags.

#ifndef SIMDOJO_COMPONENTS_CACHE_H_
#define SIMDOJO_COMPONENTS_CACHE_H_

#include "util/bit.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace simdojo {

/// @brief Least Recently Used (LRU) replacement policy for a set-associative cache.
///
/// @details Maintains per-set recency order using a compact array of way indices.
/// access() promotes a way to Most Recently Used (MRU) position; victim()
/// returns the LRU way for eviction.
///
/// @tparam NumSets Number of sets in the cache (must be a power of 2).
/// @tparam Associativity Number of ways per set.
template <uint32_t NumSets, uint32_t Associativity> class LRUPolicy {
public:
  LRUPolicy() : order_(static_cast<size_t>(NumSets) * Associativity) {
    for (uint32_t s = 0; s < NumSets; ++s) {
      for (uint32_t w = 0; w < Associativity; ++w) {
        order_[static_cast<size_t>(s) * Associativity + w] = static_cast<WayIndex>(w);
      }
    }
  }

  /// @brief Promote a way to MRU position within a set.
  /// @param set Set index.
  /// @param way Way index within the set.
  void access(uint32_t set, uint32_t way) {
    WayIndex *o = &order_[static_cast<size_t>(set) * Associativity];
    uint32_t pos = 0;
    for (; pos < Associativity; ++pos) {
      if (o[pos] == way) {
        break;
      }
    }
    for (uint32_t i = pos; i + 1 < Associativity; ++i) {
      o[i] = o[i + 1];
    }
    o[Associativity - 1] = static_cast<WayIndex>(way);
  }

  /// @brief Return the LRU way index for a set (eviction candidate).
  /// @param set Set index.
  /// @returns Way index of the least recently used entry.
  uint32_t victim(uint32_t set) const { return order_[static_cast<size_t>(set) * Associativity]; }

private:
  // Compact indices reduce construction traffic; larger ways retain 32-bit indices.
  using WayIndex = std::conditional_t<(Associativity <= std::numeric_limits<uint8_t>::max() + 1u),
                                      uint8_t, uint32_t>;
  std::vector<WayIndex> order_;
};

/// LRU and a compact address index for a shared sixteen-way cache. Keep
/// independently locked sets on separate host cache lines. Controllers
/// choosing this policy must leave the address tag of each live way unchanged.
/// The optional controller mutex shares the index's host cache line.
template <uint32_t NumSets, typename Mutex = std::nullptr_t> class IndexedLRU16 {
public:
  IndexedLRU16() : sets_(NumSets) {}

  Mutex &set_mutex(uint32_t set) const
    requires(!std::is_null_pointer_v<Mutex>)
  {
    return sets_[set].mutex;
  }

  void access(uint32_t set, uint32_t way) {
    assert(way < 16);
    const uint64_t order = sets_[set].order;
    if ((order >> 60) == way) {
      return;
    }

    // XOR makes the selected nibble zero. Subtraction sets its high bit.
    // A borrow can produce higher false matches, but never a lower one.
    constexpr uint64_t ones = 0x1111111111111111ULL;
    const uint64_t diff = order ^ (ones * way);
    const uint64_t matches = (diff - ones) & ~diff & 0x8888888888888888ULL;

    // Keep every nibble below the first match. Shift the newer ways down
    // one position to make room for the selected way at the top.
    const uint64_t older = ((matches - 1) & ~matches) >> 3;
    sets_[set].order = (order & older) | ((order >> 4) & ~older) | (uint64_t{way} << 60);
  }

  uint32_t victim(uint32_t set) const { return static_cast<uint32_t>(sets_[set].order & 0xfu); }

  void record_tag(uint32_t set, uint32_t way, uint64_t tag) {
    sets_[set].keys[way] = static_cast<uint16_t>(tag);
  }

  uint32_t matching_ways(uint32_t set, uint64_t tag) const {
    uint32_t mask = 0;
    for (uint32_t way = 0; way < 16; ++way) {
      if (sets_[set].keys[way] == static_cast<uint16_t>(tag)) {
        mask |= uint32_t{1} << way;
      }
    }
    return mask;
  }

private:
  struct alignas(64) Set {
    std::array<uint16_t, 16> keys{};
    // The low nibble is the oldest way, the high nibble the newest.
    uint64_t order = 0xfedcba9876543210ULL;
    mutable Mutex mutex{};
  };
  std::vector<Set> sets_;
};

/// @brief Coherence state for a cache line (MOESI protocol).
enum class CoherenceState : uint8_t {
  INVALID,
  SHARED,
  EXCLUSIVE,
  MODIFIED,
  OWNED,
};

/// @brief Tag and metadata for a single cache line.
///
/// @details Controllers may use numeric @c vmid routing, a distinct
/// @c address_space_identity, or both. Lines with the same address and
/// different address-space keys are distinct entries.
/// The translated-local policy keeps backing and publication metadata inline
/// so fills, hits, and eviction do not allocate or consult a side table. This
/// makes the generic tag 96 bytes instead of 40, including in controllers
/// that do not use those fields. Keep that storage cost in mind when changing
/// cache geometry or adding controller-specific metadata.
struct CacheTag {
  uint64_t tag = 0;
  uint64_t coherence_epoch = 0;      ///< Controller-defined lazy-invalidation generation.
  uint64_t admission_generation = 0; ///< Address-space admission generation at fill.
  uint64_t cache_identity = 0;       ///< Controller-defined backing namespace identity.
  /// Controller-owned address-space identity. Zero preserves numeric VMID
  /// routing; a nonzero value separates handle-bound entries without treating
  /// a process identifier as a hardware VMID.
  uint64_t address_space_identity = 0;
  uint64_t backing_address = 0;     ///< Physical line address for translated tags.
  uint64_t mapping_attributes = 0;  ///< Controller-defined exact translation policy.
  uint64_t local_backing_epoch = 0; ///< Controller-defined local-memory visibility generation.
  uint64_t local_line_epoch = 0;    ///< Physical-line publication generation for translated tags.
  /// Byte-validity mask for partial-line fills. Current cache geometries use
  /// at most 128-byte lines, so two words cover every byte.
  std::array<uint64_t, 2> valid_bytes = {~uint64_t{0}, ~uint64_t{0}};
  uint32_t vmid = 0;
  /// Validity generation of the owning cache; zero is always invalid. Tags
  /// handed out by a cache are current, so callers may test it as a boolean.
  uint16_t valid = 0;
  bool dirty = false;
  CoherenceState coherence = CoherenceState::INVALID;
};

/// @brief Set-associative cache data structure with configurable geometry and replacement policy.
///
/// @details Pure data structure, not a simulation Component. Cache controllers wrap
/// this to implement protocol-specific behavior (write-back, write-through,
/// coherence transitions).
/// Only allocation and invalidation methods may change residency. Controllers may update dirty
/// and coherence metadata on resident lines returned by the cache.
///
/// @tparam LineSizeBits Log2 of the cache line size in bytes.
/// @tparam NumSets Number of sets in the cache.
/// @tparam Associativity Number of ways per set.
/// @tparam Policy Replacement policy (default: LRU).
/// @tparam LazyStorage Whether backing allocation is deferred for private caches with exclusive
/// access. Shared caches with concurrent per-set access must keep the default.
template <uint32_t LineSizeBits, uint32_t NumSets, uint32_t Associativity,
          typename Policy = LRUPolicy<NumSets, Associativity>, bool LazyStorage = false>
class Cache {
public:
  static constexpr uint32_t LINE_SIZE = 1u << LineSizeBits;
  // Range masks below specialize the two-word byte-validity geometry.
  static_assert(LINE_SIZE <= 128, "Cache byte-validity mask supports lines up to 128 bytes");
  static constexpr uint32_t LINE_MASK = LINE_SIZE - 1;
  static constexpr uint64_t TAG_SHIFT = LineSizeBits;
  static constexpr uint64_t SET_MASK = NumSets - 1;
  static constexpr size_t TOTAL_SIZE = static_cast<size_t>(LINE_SIZE) * NumSets * Associativity;

  struct Allocation {
    CacheTag *tag = nullptr;
    uint8_t *data = nullptr;
  };

  Cache() : touched_sets_(NumSets, 0) {
    static_assert(util::is_power_of_2(NumSets), "NumSets must be a power of 2");
  }

  Cache(const Cache &) = default;
  Cache &operator=(const Cache &)
    requires(!LazyStorage)
  = default;
  Cache &operator=(const Cache &other)
    requires(LazyStorage)
  {
    if (this != &other) {
      // Finish every allocation before changing tags, bytes or touched markers.
      Cache replacement(other);
      *this = std::move(replacement);
    }
    return *this;
  }

  Cache(Cache &&) = default;
  Cache &operator=(Cache &&) = default;

  /// The controller owns admission. Invalidation leaves set locks in place.
  auto &set_mutex(uint32_t set) const
    requires requires(const Policy &p) { p.set_mutex(set); }
  {
    return policy_.set_mutex(set);
  }

  /// @brief Return whether every byte in one line-relative range is present.
  static bool bytes_valid(const CacheTag &tag, uint32_t offset, uint32_t size) {
    assert(offset <= LINE_SIZE && size <= LINE_SIZE - offset);
    if (size == 0) {
      return true;
    }
    // Missing-byte fills probe individual bytes; retain their single-bit test.
    if (size == 1) {
      return (tag.valid_bytes[offset / 64] & (uint64_t{1} << (offset % 64))) != 0;
    }
    const uint32_t word = offset / 64;
    const uint32_t shift = offset % 64;
    const uint32_t first_size = std::min(size, 64u - shift);
    const uint64_t first_mask = util::mask<uint64_t>(first_size) << shift;
    if ((tag.valid_bytes[word] & first_mask) != first_mask) {
      return false;
    }
    if (first_size == size) {
      return true;
    }
    const uint64_t second_mask = util::mask<uint64_t>(size - first_size);
    return (tag.valid_bytes[word + 1] & second_mask) == second_mask;
  }

  /// @brief Mark every byte of a newly allocated line absent.
  static void clear_valid_bytes(CacheTag &tag) { tag.valid_bytes = {}; }

  /// @brief Mark one line-relative byte range present.
  static void mark_valid_bytes(CacheTag &tag, uint32_t offset, uint32_t size) {
    assert(offset <= LINE_SIZE && size <= LINE_SIZE - offset);
    if (size == 0) {
      return;
    }
    const uint32_t word = offset / 64;
    const uint32_t shift = offset % 64;
    const uint32_t first_size = std::min(size, 64u - shift);
    tag.valid_bytes[word] |= util::mask<uint64_t>(first_size) << shift;
    if (first_size != size) {
      tag.valid_bytes[word + 1] |= util::mask<uint64_t>(size - first_size);
    }
  }

  /// @brief Look up an address in the cache.
  ///
  /// @param addr The memory address to look up.
  /// @param tag_out If non-null and hit, set to point at the matching tag.
  /// @param vmid Numeric hardware or compatibility route.
  /// @param address_space_identity Optional exact handle-bound namespace.
  /// @retval true Cache hit.
  /// @retval false Cache miss.
  bool lookup(uint64_t addr, CacheTag **tag_out = nullptr, uint32_t vmid = 0,
              uint64_t address_space_identity = 0) {
    const Allocation line = lookup_with_data(addr, vmid, address_space_identity);
    if (line.tag && tag_out) {
      *tag_out = line.tag;
    }
    return line.tag != nullptr;
  }

  /// Look up and promote a line, borrowing its tag and bytes together.
  Allocation lookup_with_data(uint64_t addr, uint32_t vmid = 0,
                              uint64_t address_space_identity = 0) {
    uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      // No set can be touched before the tags exist, but spelling that out keeps
      // GCC from reading the tag_at() below as a subscript of the empty array.
      if (!touched_sets_[set] || !tags_.materialized()) {
        return {};
      }
    }
    const uint32_t way = find_way(set, tag_bits(addr), vmid, address_space_identity);
    if (way == Associativity) {
      return {};
    }
    policy_.access(set, way);
    return {&tag_at(set, way), line_data(set, way)};
  }

  /// Inspect residency without changing replacement order or cache contents.
  const CacheTag *peek(uint64_t addr, uint32_t vmid = 0,
                       uint64_t address_space_identity = 0) const {
    const uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      if (!touched_sets_[set]) {
        return nullptr;
      }
    }
    const uint32_t way = find_way(set, tag_bits(addr), vmid, address_space_identity);
    return way == Associativity ? nullptr : &tag_at(set, way);
  }

  /// @brief Allocate a cache line for an address, evicting the LRU victim if needed.
  ///
  /// @param addr The memory address to allocate for.
  /// @param vmid Owning process address space recorded in the new line's tag.
  /// @param evicted_tag If non-null, filled with the evicted tag (caller checks dirty,
  ///        and uses @c evicted_tag->vmid for the writeback address space).
  /// @param evicted_data If non-null and the victim is dirty, its line data is
  ///        copied here; otherwise the buffer is left untouched.
  /// @returns Pointer to the allocated tag entry.
  CacheTag *allocate(uint64_t addr, uint32_t vmid = 0, CacheTag *evicted_tag = nullptr,
                     uint8_t *evicted_data = nullptr, uint64_t address_space_identity = 0) {
    return allocate_with_data(addr, vmid, evicted_tag, evicted_data, address_space_identity).tag;
  }

  /// @brief Allocate a cache line and return both tag and data pointers.
  ///
  /// @details Used by cache controllers that fill a newly allocated line
  /// directly from a backing level, avoiding a second tag scan in fill_line().
  Allocation allocate_with_data(uint64_t addr, uint32_t vmid = 0, CacheTag *evicted_tag = nullptr,
                                uint8_t *evicted_data = nullptr,
                                uint64_t address_space_identity = 0) {
    // Complete deferred allocations before publishing a resident tag.
    tags_.materialize();
    data_.materialize();
    uint32_t set = set_index(addr);
    uint64_t tag = tag_bits(addr);

    uint32_t way = first_invalid_way(set);
    if (way == Associativity) {
      way = policy_.victim(set);
      const auto &victim = tag_at(set, way);
      if (evicted_tag) {
        *evicted_tag = victim;
      }
      if (evicted_data && victim.dirty) {
        std::memcpy(evicted_data, line_data(set, way), LINE_SIZE);
      }
    } else {
      record_live_way(set, way);
      if (evicted_tag) {
        *evicted_tag = {};
      }
    }
    record_tag(set, way, tag);
    auto &t = tag_at(set, way);
    t = {};
    t.tag = tag;
    t.address_space_identity = address_space_identity;
    t.vmid = vmid;
    t.valid = validity_generation_;
    policy_.access(set, way);
    return {&t, line_data(set, way)};
  }

  /// Allocate only if an invalid way or clean LRU victim is available.
  /// A dirty-victim refusal leaves tags, data, and replacement order unchanged.
  /// The caller must exclude concurrent accesses to this set and handle an
  /// already resident address before calling this method.
  Allocation allocate_clean_victim_with_data(uint64_t addr, uint32_t vmid = 0,
                                             CacheTag *evicted_tag = nullptr,
                                             uint8_t *evicted_data = nullptr,
                                             uint64_t address_space_identity = 0) {
    // Lazy private caches can reach this path on their first translated fill.
    // Materialize tags before looking for an invalid way; allocate_with_data
    // materializes bytes only after the clean-victim check succeeds.
    tags_.materialize();
    const uint32_t set = set_index(addr);
    if (first_invalid_way(set) == Associativity && tag_at(set, policy_.victim(set)).dirty) {
      return {};
    }
    return allocate_with_data(addr, vmid, evicted_tag, evicted_data, address_space_identity);
  }

  /// @brief Return the LRU victim only when allocation would replace a valid line.
  /// @details The caller must hold the set's synchronization through its allocation.
  const CacheTag *full_set_victim(uint64_t addr) const {
    const uint32_t set = set_index(addr);
    if (first_invalid_way(set) != Associativity) {
      return nullptr;
    }
    return &tag_at(set, policy_.victim(set));
  }

  /// Invalidate a known resident way without changing replacement order.
  void invalidate_tag(CacheTag &tag) {
    if constexpr (indexed) {
      const size_t slot = static_cast<size_t>(&tag - &tags_[0]);
      assert(slot < static_cast<size_t>(NumSets) * Associativity);
      touched_sets_[slot / Associativity] &= ~(1u << (slot % Associativity));
    }
    tag.coherence_epoch = 0;
    tag.admission_generation = 0;
    tag.cache_identity = 0;
    tag.address_space_identity = 0;
    tag.backing_address = 0;
    tag.mapping_attributes = 0;
    tag.local_backing_epoch = 0;
    tag.local_line_epoch = 0;
    tag.valid = false;
    tag.dirty = false;
    tag.coherence = CoherenceState::INVALID;
  }

  /// @brief Invalidate the cache line for an address (if present).
  /// @param addr The memory address whose cache line to invalidate.
  /// @param vmid Owning process address space.
  void invalidate(uint64_t addr, uint32_t vmid = 0, uint64_t address_space_identity = 0) {
    uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      if (!touched_sets_[set]) {
        return;
      }
    }
    uint64_t tag = tag_bits(addr);
    for (uint32_t w = 0; w < Associativity; ++w) {
      auto &t = tag_at(set, w);
      if (is_valid(t) && t.tag == tag && t.vmid == vmid &&
          t.address_space_identity == address_space_identity) {
        invalidate_tag(t);
        return;
      }
    }
  }

  /// @brief Invalidate all cache lines for an address across all address spaces.
  /// @param addr The memory address whose cache line to invalidate.
  void invalidate_all_vmids(uint64_t addr) {
    uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      if (!touched_sets_[set]) {
        return;
      }
    }
    uint64_t tag = tag_bits(addr);
    for (uint32_t w = 0; w < Associativity; ++w) {
      auto &t = tag_at(set, w);
      if (is_valid(t) && t.tag == tag) {
        invalidate_tag(t);
      }
    }
  }

  /// @brief Invalidate all cache lines, optionally restricted to one VMID.
  /// @details Whole-cache invalidation clears the set markers and advances
  /// the validity generation. It walks the tags only when the generation wraps.
  /// Discarded lines keep stale metadata that no accessor reads while invalid.
  void invalidate_all(std::optional<uint32_t> vmid = std::nullopt) {
    if (!vmid) {
      std::fill(touched_sets_.begin(), touched_sets_.end(), uint8_t{0});
      if (++validity_generation_ != 0) {
        return;
      }
      // A wrapped generation would revive lines left from an older one.
      if (tags_.materialized()) {
        for (size_t i = 0; i < static_cast<size_t>(NumSets) * Associativity; ++i) {
          tags_[i].valid = 0;
        }
      }
      validity_generation_ = 1;
      return;
    }
    constexpr uint32_t per_word = sizeof(uint64_t) / sizeof(SetMarker);
    for (uint32_t first = 0; first < NumSets; first += per_word) {
      const uint32_t end = std::min(first + per_word, NumSets);
      uint64_t touched = 0;
      // Full-cache maintenance already excludes concurrent set accesses.
      // Scan empty marker groups together without changing fill-side writes.
      std::memcpy(&touched, touched_sets_.data() + first, (end - first) * sizeof(SetMarker));
      if (touched == 0) {
        continue;
      }
      for (uint32_t s = first; s < end; ++s) {
        if (!touched_sets_[s]) {
          continue;
        }
        for (uint32_t w = 0; w < Associativity; ++w) {
          auto &t = tag_at(s, w);
          if (t.vmid != *vmid) {
            continue;
          }
          invalidate_tag(t);
        }
      }
    }
  }

  /// @brief Invalidate clean cache lines, preserving unpublished dirty state.
  /// @details The caller must exclude concurrent accesses during this traversal.
  void invalidate_clean() {
    invalidate_clean_if([](const CacheTag &) { return true; });
  }

  /// Invalidate clean lines matching a controller's maintenance policy.
  /// The caller must exclude concurrent accesses during this traversal.
  template <typename Predicate> void invalidate_clean_if(Predicate matches) {
    for (uint32_t set = 0; set < NumSets; ++set) {
      if (!touched_sets_[set]) {
        continue;
      }
      for (uint32_t way = 0; way < Associativity; ++way) {
        CacheTag &tag = tag_at(set, way);
        if (is_valid(tag) && !tag.dirty && matches(tag)) {
          if constexpr (indexed) {
            touched_sets_[set] &= ~(1u << way);
          }
          tag.coherence_epoch = 0;
          tag.valid = 0;
          tag.coherence = CoherenceState::INVALID;
        }
      }
    }
  }

  /// @brief Read from a cache line (must be a hit - caller ensures via lookup).
  /// @param addr The memory address identifying the cache line.
  /// @param dst Destination buffer for the read data.
  /// @param offset Byte offset within the cache line.
  /// @param size Number of bytes to read.
  void read_line(uint64_t addr, uint8_t *dst, uint32_t offset, uint32_t size, uint32_t vmid = 0,
                 uint64_t address_space_identity = 0) const {
    uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      if (!touched_sets_[set]) {
        assert(false && "read_line called on a miss");
        return;
      }
    }
    uint64_t tag = tag_bits(addr);
    for (uint32_t w = 0; w < Associativity; ++w) {
      const auto &t = tag_at(set, w);
      if (is_valid(t) && t.tag == tag && t.vmid == vmid &&
          t.address_space_identity == address_space_identity) {
        assert(offset + size <= LINE_SIZE);
        assert(bytes_valid(t, offset, size) && "read_line called for absent bytes");
        std::memcpy(dst, line_data(set, w) + offset, size);
        return;
      }
    }
    assert(false && "read_line called on a miss");
  }

  /// @brief Return a const pointer to the data for a cache line.
  ///
  /// @param addr The memory address identifying the cache line.
  /// @returns Pointer to the line data, or nullptr if not found.
  const uint8_t *line_data_for_read(uint64_t addr, uint32_t vmid = 0,
                                    uint64_t address_space_identity = 0) {
    return line_data_for_read_if(addr, vmid, address_space_identity,
                                 [](const CacheTag &) { return true; });
  }

  /// Update replacement order only when the caller accepts the resident tag.
  template <typename Predicate>
  const uint8_t *line_data_for_read_if(uint64_t addr, uint32_t vmid,
                                       uint64_t address_space_identity, Predicate accept) {
    uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      if (!touched_sets_[set]) {
        return nullptr;
      }
    }
    uint64_t tag = tag_bits(addr);
    for (uint32_t w = 0; w < Associativity; ++w) {
      auto &t = tag_at(set, w);
      if (is_valid(t) && t.tag == tag && t.vmid == vmid &&
          t.address_space_identity == address_space_identity && accept(t)) {
        policy_.access(set, w);
        return line_data(set, w);
      }
    }
    return nullptr;
  }

  /// @brief Write to a cache line (must be a hit - caller ensures via lookup/allocate).
  /// @param addr The memory address identifying the cache line.
  /// @param src Source buffer containing data to write.
  /// @param offset Byte offset within the cache line.
  /// @param size Number of bytes to write.
  void write_line(uint64_t addr, const uint8_t *src, uint32_t offset, uint32_t size,
                  uint32_t vmid = 0, uint64_t address_space_identity = 0) {
    uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      if (!touched_sets_[set]) {
        assert(false && "write_line called on a miss");
        return;
      }
    }
    uint64_t tag = tag_bits(addr);
    for (uint32_t w = 0; w < Associativity; ++w) {
      auto &t = tag_at(set, w);
      if (is_valid(t) && t.tag == tag && t.vmid == vmid &&
          t.address_space_identity == address_space_identity) {
        write_line({&t, line_data(set, w)}, src, offset, size);
        return;
      }
    }
    assert(false && "write_line called on a miss");
  }

  static void write_line(Allocation line, const uint8_t *src, uint32_t offset, uint32_t size) {
    assert(offset <= LINE_SIZE && size <= LINE_SIZE - offset);
    std::memcpy(line.data + offset, src, size);
    mark_valid_bytes(*line.tag, offset, size);
  }

  /// @brief Fill an entire cache line with data (used after allocate on a miss).
  /// @param addr The memory address identifying the cache line.
  /// @param data Source buffer containing a full cache line of data.
  void fill_line(uint64_t addr, const uint8_t *data, uint32_t vmid = 0,
                 uint64_t address_space_identity = 0) {
    uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      if (!touched_sets_[set]) {
        assert(false && "fill_line called on a miss");
        return;
      }
    }
    uint64_t tag = tag_bits(addr);
    for (uint32_t w = 0; w < Associativity; ++w) {
      auto &t = tag_at(set, w);
      if (is_valid(t) && t.tag == tag && t.vmid == vmid &&
          t.address_space_identity == address_space_identity) {
        std::memcpy(line_data(set, w), data, LINE_SIZE);
        t.valid_bytes = {~uint64_t{0}, ~uint64_t{0}};
        return;
      }
    }
    assert(false && "fill_line called on a miss");
  }

  /// @brief Fill only bytes that are absent from a resident partial line.
  /// @details Preserves bytes already supplied by stores or earlier partial
  /// reads while completing the line from a backing-level snapshot.
  void fill_missing_bytes(uint64_t addr, const uint8_t *data, uint32_t vmid = 0,
                          uint64_t address_space_identity = 0) {
    uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      if (!touched_sets_[set]) {
        assert(false && "fill_missing_bytes called on a miss");
        return;
      }
    }
    uint64_t tag = tag_bits(addr);
    for (uint32_t w = 0; w < Associativity; ++w) {
      auto &t = tag_at(set, w);
      if (is_valid(t) && t.tag == tag && t.vmid == vmid &&
          t.address_space_identity == address_space_identity) {
        fill_missing_bytes({&t, line_data(set, w)}, data);
        return;
      }
    }
    assert(false && "fill_missing_bytes called on a miss");
  }

  static void fill_missing_bytes(Allocation line, const uint8_t *data) {
    for (uint32_t byte = 0; byte < LINE_SIZE; ++byte) {
      if (!bytes_valid(*line.tag, byte, 1)) {
        line.data[byte] = data[byte];
      }
    }
    line.tag->valid_bytes = {~uint64_t{0}, ~uint64_t{0}};
  }

  /// @brief Return a mutable pointer to the data for a cache line (must be a hit).
  ///
  /// Used by atomic RMW operations that need to read-modify-write in place.
  /// @param addr The memory address identifying the cache line.
  /// @returns Pointer to the line data, or nullptr if not found.
  uint8_t *line_data_for_write(uint64_t addr, uint32_t vmid = 0,
                               uint64_t address_space_identity = 0) {
    uint32_t set = set_index(addr);
    if constexpr (LazyStorage) {
      if (!touched_sets_[set]) {
        return nullptr;
      }
    }
    uint64_t tag = tag_bits(addr);
    for (uint32_t w = 0; w < Associativity; ++w) {
      auto &t = tag_at(set, w);
      if (is_valid(t) && t.tag == tag && t.vmid == vmid &&
          t.address_space_identity == address_space_identity) {
        policy_.access(set, w);
        return line_data(set, w);
      }
    }
    return nullptr;
  }

  /// @brief Iterate over all dirty lines, calling fn(tag, line_addr, data_ptr) for each.
  /// @tparam F Callable with signature void(CacheTag&, uint64_t, uint8_t*).
  /// @param fn Callback invoked for each dirty cache line.
  template <typename F> void for_each_dirty(F &&fn) {
    for (uint32_t s = 0; s < NumSets; ++s) {
      if (!touched_sets_[s]) {
        continue;
      }
      for (uint32_t w = 0; w < Associativity; ++w) {
        auto &t = tag_at(s, w);
        if (is_valid(t) && t.dirty) {
          uint64_t line_addr =
              (t.tag << (LineSizeBits + log2_sets())) | (static_cast<uint64_t>(s) << LineSizeBits);
          fn(t, line_addr, line_data(s, w));
        }
      }
    }
  }

  /// @brief Visit resident lines without changing their replacement order.
  /// @details The caller must exclude concurrent cache access. The callback
  /// may invalidate the current line, but must not allocate another line.
  /// Iteration is bounded by the cache's sets and ways, even for a full
  /// address-space range.
  /// @tparam F Callable with signature void(CacheTag&, uint64_t, uint8_t*).
  template <typename F> void for_each_valid_line(F &&fn) {
    for (uint32_t s = 0; s < NumSets; ++s) {
      if (!touched_sets_[s]) {
        continue;
      }
      const uint32_t ways = touched_ways(s);
      SetMarker retained = 0;
      for (uint32_t w = 0; w < ways; ++w) {
        auto &t = tag_at(s, w);
        if (!is_valid(t)) {
          continue;
        }
        const uint64_t line_addr =
            (t.tag << (LineSizeBits + log2_sets())) | (static_cast<uint64_t>(s) << LineSizeBits);
        fn(t, line_addr, line_data(s, w));
        if (is_valid(t)) {
          retained = with_live_way(retained, w);
        }
      }
      // The walk excludes other accesses and allocations. A completion
      // callback often discards this entire set.
      if (retained < touched_sets_[s]) {
        touched_sets_[s] = retained;
      }
    }
  }

  /// @brief Reconstruct the line-aligned address from a tag entry and set index.
  /// @param addr The memory address.
  /// @returns Line-aligned address with offset bits cleared.
  static uint64_t line_address(uint64_t addr) { return addr & ~static_cast<uint64_t>(LINE_MASK); }

  /// @brief Return the byte offset within a cache line.
  /// @param addr The memory address.
  /// @returns Offset within the cache line.
  static uint32_t line_offset(uint64_t addr) { return static_cast<uint32_t>(addr & LINE_MASK); }

  /// @brief Return the set index for an address.
  /// @param addr The memory address.
  /// @returns Set index.
  static uint32_t set_index(uint64_t addr) {
    return static_cast<uint32_t>((addr >> LineSizeBits) & SET_MASK);
  }

  /// @brief Return the tag bits for an address.
  /// @param addr The memory address.
  /// @returns Tag bits.
  static uint64_t tag_bits(uint64_t addr) { return addr >> (LineSizeBits + log2_sets()); }

private:
  // Zero bytes represent unused data and invalid tags. Allocation initializes
  // valid_bytes before making a tag valid, so its nonzero default is unnecessary
  // for unused tags. Keep calloc storage restricted to these types.
  template <typename T, size_t Count> class ZeroStorage {
  public:
    static_assert(std::is_trivially_copyable_v<T>, "Cache storage requires trivial copies");
    static_assert(std::is_trivially_destructible_v<T>,
                  "Cache storage requires trivial destruction");
    static_assert(std::is_same_v<T, uint8_t> || std::is_same_v<T, CacheTag>,
                  "Cache storage only supports byte data and CacheTag");
    // Bind every field so additions require checking the unused-tag representation.
    static_assert(
        [] {
          const auto [tag, coherence_epoch, admission_generation, cache_identity,
                      address_space_identity, backing_address, mapping_attributes,
                      local_backing_epoch, local_line_epoch, valid_bytes, vmid, valid, dirty,
                      coherence] = CacheTag{};
          return tag == 0 && coherence_epoch == 0 && admission_generation == 0 &&
                 cache_identity == 0 && address_space_identity == 0 && backing_address == 0 &&
                 mapping_attributes == 0 && local_backing_epoch == 0 && local_line_epoch == 0 &&
                 vmid == 0 && !valid && !dirty && static_cast<uint8_t>(coherence) == 0 &&
                 valid_bytes == std::array<uint64_t, 2>{~uint64_t{0}, ~uint64_t{0}};
        }(),
        "CacheTag fields must permit zero-initialized invalid entries");

    // Private controller caches need no backing until their first access. Keep
    // shared caches eager: their separate set locks do not serialize a first
    // allocation of the whole store.
    ZeroStorage() : elements_(LazyStorage ? nullptr : allocate()) {}
    ZeroStorage(const ZeroStorage &other) : elements_(other.elements_ ? allocate() : nullptr) {
      if (elements_) {
        std::memcpy(elements_.get(), other.elements_.get(), Count * sizeof(T));
      }
    }
    ZeroStorage &operator=(const ZeroStorage &other) {
      if (this != &other) {
        if (other.elements_) {
          if (!elements_) {
            elements_.reset(allocate());
          }
          std::memcpy(elements_.get(), other.elements_.get(), Count * sizeof(T));
        } else {
          elements_.reset();
        }
      }
      return *this;
    }
    ZeroStorage(ZeroStorage &&) noexcept = default;
    ZeroStorage &operator=(ZeroStorage &&) noexcept = default;

    T &operator[](size_t index) {
      assert(elements_);
      return elements_[index];
    }
    const T &operator[](size_t index) const {
      assert(elements_);
      return elements_[index];
    }

    bool materialized() const { return elements_ != nullptr; }

    void materialize() {
      if constexpr (LazyStorage) {
        if (!elements_) {
          elements_.reset(allocate());
        }
      }
    }

  private:
    class Free {
    public:
      void operator()(T *ptr) const { std::free(ptr); }
    };
    static T *allocate() {
      while (true) {
        auto *ptr = static_cast<T *>(std::calloc(Count, sizeof(T)));
        if (ptr || Count == 0) {
          return ptr;
        }
        std::new_handler handler = std::get_new_handler();
        if (!handler) {
          std::abort();
        }
        handler();
      }
    }
    std::unique_ptr<T[], Free> elements_;
  };

  static constexpr uint32_t log2_sets() {
    uint32_t n = NumSets, bits = 0;
    while (n > 1) {
      n >>= 1;
      ++bits;
    }
    return bits;
  }

  // Leave the small lazy caches' fixed-size probes unrolled. Eager caches
  // can bound probes at the last allocated way in the current generation.
  static constexpr bool tracks_way_limit =
      !LazyStorage && Associativity <= std::numeric_limits<uint8_t>::max();

  static constexpr bool indexed = requires(Policy &p) {
    p.matching_ways(0, 0);
    p.record_tag(0, 0, 0);
  };
  static_assert(!indexed || (!LazyStorage && Associativity == 16));
  using SetMarker = std::conditional_t<indexed, uint16_t, uint8_t>;

  static SetMarker with_live_way(SetMarker marker, uint32_t way) {
    if constexpr (indexed) {
      return static_cast<SetMarker>(marker | (1u << way));
    }
    return tracks_way_limit ? static_cast<SetMarker>(way + 1) : 1;
  }

  void record_live_way(uint32_t set, uint32_t way) {
    auto &marker = touched_sets_[set];
    const SetMarker updated = with_live_way(marker, way);
    if (updated > marker) {
      marker = updated;
    }
  }

  uint32_t touched_ways(uint32_t set) const {
    if constexpr (indexed) {
      return std::bit_width(touched_sets_[set]);
    }
    if constexpr (tracks_way_limit) {
      return touched_sets_[set];
    }
    return Associativity;
  }

  uint32_t first_invalid_way(uint32_t set) const {
    if constexpr (indexed) {
      return std::countr_one(touched_sets_[set]);
    }
    for (uint32_t way = 0; way < Associativity; ++way) {
      if (!is_valid(tag_at(set, way))) {
        return way;
      }
    }
    return Associativity;
  }

  void record_tag(uint32_t set, uint32_t way, uint64_t tag) {
    if constexpr (indexed) {
      policy_.record_tag(set, way, tag);
    }
  }

  uint32_t find_way(uint32_t set, uint64_t tag, uint32_t vmid,
                    uint64_t address_space_identity) const {
    const auto matches = [&](uint32_t way) {
      const auto &entry = tag_at(set, way);
      return is_valid(entry) && entry.tag == tag && entry.vmid == vmid &&
             entry.address_space_identity == address_space_identity;
    };
    if constexpr (indexed) {
      const uint32_t live = touched_sets_[set];
      if (live <= 1) {
        return live && matches(0) ? 0 : Associativity;
      }

      // Short keys can collide or survive an invalidation. Check full live
      // tags in the same order as an unfiltered lookup.
      uint32_t mask = policy_.matching_ways(set, tag) & live;
      for (; mask; mask &= mask - 1) {
        const uint32_t way = std::countr_zero(mask);
        if (matches(way)) {
          return way;
        }
      }
    } else {
      const uint32_t ways = touched_ways(set);
      for (uint32_t way = 0; way < ways; ++way) {
        if (matches(way)) {
          return way;
        }
      }
    }
    return Associativity;
  }

  bool is_valid(const CacheTag &tag) const { return tag.valid == validity_generation_; }

  CacheTag &tag_at(uint32_t set, uint32_t way) {
    return tags_[static_cast<size_t>(set) * Associativity + way];
  }

  const CacheTag &tag_at(uint32_t set, uint32_t way) const {
    return tags_[static_cast<size_t>(set) * Associativity + way];
  }

  static size_t data_offset(uint32_t set, uint32_t way) {
    // Neighboring lines usually occupy the same way of adjacent sets.
    // Keep their bytes together in shared caches to avoid large host strides.
    if constexpr (!LazyStorage) {
      return (static_cast<size_t>(way) * NumSets + set) * LINE_SIZE;
    }
    return (static_cast<size_t>(set) * Associativity + way) * LINE_SIZE;
  }

  uint8_t *line_data(uint32_t set, uint32_t way) { return &data_[data_offset(set, way)]; }

  const uint8_t *line_data(uint32_t set, uint32_t way) const {
    return &data_[data_offset(set, way)];
  }

  ZeroStorage<CacheTag, static_cast<size_t>(NumSets) * Associativity> tags_;
  ZeroStorage<uint8_t, TOTAL_SIZE> data_;
  Policy policy_;
  // The indexed cache tracks actual residency for fast lowest-free-way
  // allocation. Other caches keep a way limit or a single touched flag.
  // Separate markers let callers synchronize each set independently.
  std::vector<SetMarker> touched_sets_;
  // Tags whose token differs are invalid. Zero is never current.
  uint16_t validity_generation_ = 1;
};

} // namespace simdojo

#endif // SIMDOJO_COMPONENTS_CACHE_H_
