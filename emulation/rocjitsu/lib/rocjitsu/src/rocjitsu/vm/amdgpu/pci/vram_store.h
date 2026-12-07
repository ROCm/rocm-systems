// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file vram_store.h
/// @brief The device's video memory: a descriptor a guest can map, and the
///        window it maps.
///
/// @details Separate from the device because it is the one part of it that owns
/// operating-system resources. Keeping the descriptor, the mapping and their
/// lifetimes in one object means the device cannot half-release them, and means
/// the register model being split into per-IP-block units does not have to carry
/// memory ownership along with it.
///
/// The whole of memory is backed, sparsely at first; only the aperture is
/// mapped. The driver reaches past the aperture through the indirect window,
/// which is why the file is larger than the mapping and why reads and writes
/// here take a file offset. A range inside the aperture is served from the
/// mapping; only a range that reaches past it needs file I/O.
///
/// How long a page stays a hole depends on how it is reached. A page inside
/// the mapped aperture is allocated on its first touch by either side, read or
/// write, through this process's mapping or a VMM's mapping of the descriptor:
/// a fault on a hole in shared memory allocates a zero page, and there is no
/// shared zero page to read instead. A page reached by file offset, which is
/// every page past the aperture and every page of a store that maps nothing,
/// is allocated only when it is written; reading a hole there copies zeroes.
/// At worst the whole aperture becomes resident shared memory.
///
/// The mapping needs util/shared_memory.h, which is implemented for x86-64
/// only. Every other host, and a caller that asks for it, gets a store with no
/// mapping, which serves the whole of memory by file offset under its mutex.
///
/// Linux-only, like the device that owns it: sharing memory with a VMM by
/// descriptor is how every POSIX transport does it, and there is no portable
/// equivalent.

#pragma once

#include "simdojo/components/retained_memory_range.h"

#include "util/bit.h"
#include "util/host_target.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>

namespace rocjitsu {

struct VramAtomicCompareExchangeResult {
  uint64_t observed = 0;
  bool exchanged = false;
};

struct VramAtomicLoadResult {
  uint64_t value = 0;
};

/// @brief Memfd-backed video memory, with a mapped window onto its start.
///
/// @details Safe to use from several threads at once. The bytes inside the
/// aperture are served from the mapping and reached only through
/// util/shared_memory.h: read(), read_all(), write() and write_all() copy with
/// util::load_once() and util::store_once(), and atomic_load(), atomic_store()
/// and compare_exchange() use the single-word operations. A plain read or
/// write that lies wholly inside the aperture takes no lock, so concurrent
/// dispatch threads do not serialize on it. Such a read is a memory access
/// rather than a file read, so it allocates the page it lands on if nothing
/// has touched that page before. Every access to the aperture is
/// therefore an aligned atomic access of at most eight bytes, which gives
/// callers this much and no more:
///
/// - a write stores each byte once, so it cannot undo a concurrent
///   compare_exchange() or atomic_store() on a word it covers;
/// - a 2-, 4- or 8-byte read or write at an offset aligned for its length is
///   one access, and neither sees nor leaves part of a concurrent one;
/// - a longer or misaligned range is several accesses, so a read may return
///   some of them from before a concurrent write and some from after it.
///
/// The same holds against a VMM that maps the descriptor, on the terms set out
/// in util/shared_memory.h. The mapping is not handed out, because a plain
/// access to it would race these.
///
/// The bytes past the aperture are not mapped and are transferred by file
/// offset under a mutex, which also makes the compare/exchange emulated
/// there atomic against those transfers. A range that crosses the aperture end
/// takes the mutex and is served in two parts, each as its side is.
///
/// A store built with Access::FileOnly maps nothing, so all of the above about
/// the bytes past the aperture holds for every byte of it: each accessor takes
/// the mutex, and none is atomic against a VMM that maps the descriptor. The
/// device therefore does not offer such a store's descriptor for mapping.
class VramStore final {
public:
  /// @brief How the store reaches the bytes inside the aperture.
  enum class Access : uint8_t {
    /// Through a mapping, without a lock. Needs util/shared_memory.h.
    MappedAperture,
    /// By file offset under the mutex, like the bytes past the aperture.
    FileOnly,
  };

  /// @brief Whether this host can serve the aperture from a mapping.
  static constexpr bool kCanMapAperture = RJ_HOST_ARCH_X86_64 != 0;

  /// @brief What a store uses unless it is told otherwise: the mapping
  ///        wherever this host supports one.
  static constexpr Access kDefaultAccess =
      kCanMapAperture ? Access::MappedAperture : Access::FileOnly;

  /// @brief Back @p bytes of memory and map its first @p aperture_bytes.
  ///
  /// @details Reports its own failures against @p name and leaves the object
  /// unusable rather than throwing, matching how the device reports a
  /// configuration it cannot present.
  ///
  /// @param[in] name Owner's name, for diagnostics.
  /// @param[in] bytes Total memory to back.
  /// @param[in] aperture_bytes Window to map, which must not exceed @p bytes.
  /// @param[in] access How to reach the aperture. Access::MappedAperture on a
  ///            host that cannot map it is served as Access::FileOnly.
  VramStore(const std::string &name, uint64_t bytes, uint64_t aperture_bytes,
            Access access = kDefaultAccess);
  ~VramStore();

  // Owns a descriptor and a mapping, and hands the descriptor to a transport.
  VramStore(const VramStore &) = delete;
  VramStore &operator=(const VramStore &) = delete;
  VramStore(VramStore &&) = delete;
  VramStore &operator=(VramStore &&) = delete;

  /// @brief Whether memory was backed, sealed and, where asked for, mapped.
  [[nodiscard]] bool usable() const { return fd_ >= 0; }

  /// @brief Whether the aperture is served from a mapping. False when unusable.
  [[nodiscard]] bool maps_aperture() const { return mapping_ != nullptr; }

  /// Stable canonical identity for this usable backing; zero on failure.
  [[nodiscard]] uint64_t backing_id() const noexcept { return usable() ? backing_identity_.id : 0; }

  /// @brief The descriptor to share with a transport, or negative when unusable.
  [[nodiscard]] int fd() const { return fd_; }

  /// @brief Read one register-sized word at @p offset.
  /// @param[in] offset Byte offset into memory, which may lie past the aperture.
  /// @param[out] value The word read.
  /// @retval false The offset is outside memory, or the read failed.
  [[nodiscard]] bool read(uint64_t offset, uint32_t &value) const;

  /// @brief Read a whole buffer at @p at, resuming after a short read.
  /// @param[out] bytes Buffer to fill.
  /// @param[in] at Byte offset into memory.
  /// @retval false The read failed or memory ended before the buffer did.
  [[nodiscard]] bool read_all(std::span<std::byte> bytes, uint64_t at) const;

  /// @brief Write one register-sized word at @p offset.
  /// @param[in] offset Byte offset into memory, which may lie past the aperture.
  /// @param[in] value The word to store.
  /// @retval false The offset is outside memory, or the write failed.
  bool write(uint64_t offset, uint32_t value);

  /// @brief Store a whole buffer at @p at, resuming after a short write.
  ///
  /// @details A single write is permitted to transfer less than asked for, and
  /// a partial store of something the driver parses -- a discovery table, whose
  /// signature sits at the front -- surfaces as a malformed record rather than
  /// as an absent one, which is the harder failure to read.
  ///
  /// @param[in] bytes Buffer to store.
  /// @param[in] at Byte offset into memory.
  /// @retval false The store failed or memory would take no more.
  [[nodiscard]] bool write_all(std::span<const std::byte> bytes, uint64_t at);

  /// @brief Perform a strong 4- or 8-byte compare/exchange on the backing.
  /// @returns Empty for an invalid range, width, alignment, or backing.
  [[nodiscard]] std::optional<VramAtomicCompareExchangeResult>
  compare_exchange(uint64_t offset, uint32_t width, uint64_t expected, uint64_t desired);
  [[nodiscard]] std::optional<VramAtomicLoadResult> atomic_load(uint64_t offset, uint32_t width);
  [[nodiscard]] bool atomic_store(uint64_t offset, uint32_t width, uint64_t value);

private:
  /// @brief Whether a range lies wholly in the mapped window, so that it can
  ///        be reached through the mapping rather than by file offset.
  [[nodiscard]] bool in_aperture(uint64_t offset, uint64_t length) const {
    return mapping_ != nullptr && util::is_range_in_bounds(offset, length, aperture_bytes_);
  }

  /// @brief How many of @p length bytes at @p offset lie in the mapped window.
  [[nodiscard]] std::size_t mapped_prefix(uint64_t offset, std::size_t length) const {
    if (mapping_ == nullptr || offset >= aperture_bytes_) {
      return 0;
    }
    return static_cast<std::size_t>(std::min<uint64_t>(length, aperture_bytes_ - offset));
  }

  uint64_t bytes_ = 0;
  uint64_t aperture_bytes_ = 0;
  int fd_ = -1;
  simdojo::BackingStoreIdentity backing_identity_;
  std::byte *mapping_ = nullptr;
  mutable std::mutex access_mutex_;
};

} // namespace rocjitsu
