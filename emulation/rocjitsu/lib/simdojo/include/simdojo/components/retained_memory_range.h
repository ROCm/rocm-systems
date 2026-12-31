// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file retained_memory_range.h
/// @brief A bounded view that keeps the owner of a memory range alive.
///
/// SparseMemory owns the pages of a simulated address space. A
/// RetainedMemoryRange refers to bytes that a caller has already resolved,
/// for example a range of a shared file mapping. Copies keep the same owner
/// alive and access the same bytes.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <variant>

namespace simdojo {

/// A storage owner holds one identity for its lifetime. Its mappings and
/// subranges copy the numeric ID so aliases identify the same backing bytes.
/// Zero is reserved for storage whose identity is unknown.
class BackingStoreIdentity {
public:
  BackingStoreIdentity() noexcept = default;
  BackingStoreIdentity(const BackingStoreIdentity &) = delete;
  BackingStoreIdentity &operator=(const BackingStoreIdentity &) = delete;

  const uint64_t id = allocate_id();

private:
  static uint64_t allocate_id() noexcept {
    static std::atomic<uint64_t> next{1};
    auto current = next.load(std::memory_order_relaxed);
    while (current != std::numeric_limits<uint64_t>::max()) {
      if (next.compare_exchange_weak(current, current + 1, std::memory_order_relaxed)) {
        return current;
      }
    }
    std::terminate();
  }
};

/// Optional access to storage through owner-supplied read/write operations.
/// A contiguous mapping can use RetainedMemoryRange::from_mapping() directly.
/// Offsets are measured from the storage origin. The ID, base and extent
/// must stay fixed while a range retains this object.
class BackingRangeAccess {
public:
  virtual ~BackingRangeAccess() = default;
  [[nodiscard]] virtual uint64_t base_offset() const noexcept = 0;
  [[nodiscard]] virtual size_t extent() const noexcept = 0;
  [[nodiscard]] virtual uint64_t backing_id() const noexcept { return 0; }
  [[nodiscard]] virtual bool read(uint64_t backing_offset,
                                  std::span<std::byte> result) noexcept = 0;
  /// A failed write leaves every byte unchanged.
  [[nodiscard]] virtual bool write(uint64_t backing_offset,
                                   std::span<const std::byte> bytes) noexcept = 0;
};

/// A copyable view of a fixed interval in an existing storage object. A
/// queued operation can keep the selected bytes alive after the mapping used
/// to find them is retired. The caller checks access rights and revocation
/// before using the range and synchronizes conflicting accesses.
class RetainedMemoryRange {
public:
  RetainedMemoryRange() = default;
  RetainedMemoryRange(std::shared_ptr<BackingRangeAccess> access, uint64_t backing_offset,
                      size_t extent) noexcept {
    if (access && valid_extent(backing_offset, extent) &&
        contains(access->base_offset(), access->extent(), backing_offset, extent)) {
      id_ = access->backing_id();
      backing_offset_ = backing_offset;
      extent_ = extent;
      storage_ = std::move(access);
    }
  }

  /// first_byte points at the start of the requested range and retains its
  /// mapping. The caller must establish that extent bytes are accessible
  /// there. backing_offset identifies that byte relative to the storage origin
  /// (for example a file offset).
  [[nodiscard]] static RetainedMemoryRange from_mapping(std::shared_ptr<std::byte> first_byte,
                                                        uint64_t id, uint64_t backing_offset,
                                                        size_t extent) noexcept {
    RetainedMemoryRange view;
    if (first_byte && valid_extent(backing_offset, extent)) {
      view.storage_ = std::move(first_byte);
      view.id_ = id;
      view.backing_offset_ = backing_offset;
      view.extent_ = extent;
    }
    return view;
  }
  [[nodiscard]] explicit operator bool() const noexcept {
    return std::visit([](const auto &owner) { return static_cast<bool>(owner); }, storage_);
  }
  [[nodiscard]] uint64_t backing_id() const noexcept { return id_; }
  /// Byte offset from the start of the underlying backing.
  [[nodiscard]] uint64_t backing_offset() const noexcept { return backing_offset_; }
  [[nodiscard]] size_t extent() const noexcept { return extent_; }

  /// Select a child by byte offset from the same storage origin as
  /// backing_offset(). The child must fit inside this view.
  [[nodiscard]] RetainedMemoryRange subview(uint64_t backing_offset, size_t extent) const noexcept {
    if (!*this || !contains(backing_offset_, extent_, backing_offset, extent)) {
      return {};
    }
    RetainedMemoryRange child = *this;
    if (const auto *first_byte = std::get_if<std::shared_ptr<std::byte>>(&storage_)) {
      child.storage_ = std::shared_ptr<std::byte>(
          *first_byte, first_byte->get() + (backing_offset - backing_offset_));
    }
    child.backing_offset_ = backing_offset;
    child.extent_ = extent;
    return child;
  }

  /// Copy exactly extent() bytes into the caller's buffer.
  [[nodiscard]] bool read(std::span<std::byte> result) const noexcept {
    if (!*this || result.size() != extent_) {
      return false;
    }
    if (const auto *first_byte = std::get_if<std::shared_ptr<std::byte>>(&storage_)) {
      if (!result.empty()) {
        std::memmove(result.data(), first_byte->get(), extent_);
      }
      return true;
    }
    return std::get<std::shared_ptr<BackingRangeAccess>>(storage_)->read(backing_offset_, result);
  }

  /// Replace exactly extent() bytes in the retained storage.
  [[nodiscard]] bool write(std::span<const std::byte> bytes) const noexcept {
    if (!*this || bytes.size() != extent_) {
      return false;
    }
    if (const auto *first_byte = std::get_if<std::shared_ptr<std::byte>>(&storage_)) {
      if (!bytes.empty()) {
        std::memmove(first_byte->get(), bytes.data(), extent_);
      }
      return true;
    }
    return std::get<std::shared_ptr<BackingRangeAccess>>(storage_)->write(backing_offset_, bytes);
  }

private:
  static bool valid_extent(uint64_t offset, size_t extent) noexcept {
    return extent == 0 || extent - 1 <= std::numeric_limits<uint64_t>::max() - offset;
  }

  static bool contains(uint64_t base, size_t length, uint64_t offset, size_t extent) noexcept {
    return offset >= base && offset - base <= length && extent <= length - (offset - base);
  }

  std::variant<std::shared_ptr<BackingRangeAccess>, std::shared_ptr<std::byte>> storage_;
  uint64_t id_ = 0;
  uint64_t backing_offset_ = 0;
  size_t extent_ = 0;
};

} // namespace simdojo
