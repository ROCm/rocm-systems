// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef ROCJITSU_VM_AMDGPU_LDS_H_
#define ROCJITSU_VM_AMDGPU_LDS_H_

#include "rocjitsu/base/api.h"
#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/isa/isa_family.h"
#include "simdojo/components/memory_interface.h"
#include "util/bit.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <utility>

namespace rocjitsu {
namespace amdgpu {

/// \NPI Review allocation and addressable granules for each new ISA.
/// Physical workgroup allocations are rounded separately from the kernel descriptor encoding.
constexpr uint32_t lds_allocation_granule(rocjitsu::IsaFamily arch) {
  switch (arch) {
  case rocjitsu::IsaFamily::Cdna1:
  case rocjitsu::IsaFamily::Cdna2:
  case rocjitsu::IsaFamily::Cdna3:
  case rocjitsu::IsaFamily::Rdna1:
    return 512;
  case rocjitsu::IsaFamily::Rdna2:
  case rocjitsu::IsaFamily::Rdna3:
  case rocjitsu::IsaFamily::Rdna3_5:
  case rocjitsu::IsaFamily::Rdna4:
    return 1024;
  case rocjitsu::IsaFamily::Cdna4:
    return 1280;
  case rocjitsu::IsaFamily::Cdna5:
    return 2048;
  default:
    // Legacy fallback for architectures without an AMDGPU ISA profile.
    return 256;
  }
}

constexpr uint64_t lds_allocation_bytes(rocjitsu::IsaFamily arch, uint32_t requested) {
  const uint64_t granule = lds_allocation_granule(arch);
  return (uint64_t{requested} + granule - 1) / granule * granule;
}

/// Size visible to DS and FLAT-LDS instructions, in bytes.
constexpr uint64_t lds_workgroup_window_bytes(rocjitsu::IsaFamily arch, uint32_t requested) {
  // GFX11 and GFX12 place workgroups on 1 KiB boundaries but program LDS_SIZE in 512-byte units.
  if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5 ||
      arch == rocjitsu::IsaFamily::Rdna4) {
    return util::align_up(uint64_t{requested}, uint64_t{512});
  }
  // RDNA2 ISA §3.6.6 restricts accesses to the allocated 256-DWORD blocks.
  // LDS_SIZE encoding and HWREG reporting units do not reduce this window.
  return lds_allocation_bytes(arch, requested);
}

/// Reserved value used when an instruction lane has no valid LDS address.
constexpr uint32_t kInvalidLdsAddress = UINT32_MAX;

/// @brief Local Data Share (LDS) memory backing for a dispatch placement.
///
/// @details CU-mode workgroups use the backing owned by one ComputeUnitCore.
/// RDNA WGP-mode workgroups use a backing owned by the sibling-CU pair. The
/// latter has the combined capacity of both physical CUs. Addresses are
/// byte-granularity and local to the selected placement (not globally visible).
/// Logical capacity is independent of host storage: unmaterialized bytes read
/// as zero, while writes and workgroup reservations grow a contiguous
/// prefix in fixed 4 KiB backing granules. Clearing LDS retains the materialized
/// prefix for reuse.
class Lds : public simdojo::MemoryInterface {
public:
  /// @brief Construct LDS with the given size in kilobytes.
  explicit Lds(uint32_t size_kb) : capacity_bytes_(static_cast<size_t>(size_kb) * 1024) {}

  Lds(const Lds &other) : capacity_bytes_(other.capacity_bytes_) {
    if (other.materialized_bytes_ != 0) {
      grow_backing(other.materialized_bytes_);
      std::memcpy(data_.get(), other.data_.get(), materialized_bytes_);
    }
  }

  Lds(Lds &&other) noexcept
      : capacity_bytes_(other.capacity_bytes_), data_(std::move(other.data_)),
        materialized_bytes_(std::exchange(other.materialized_bytes_, 0)),
        allocated_bytes_(std::exchange(other.allocated_bytes_, 0)) {}

  Lds &operator=(Lds other) noexcept {
    capacity_bytes_ = other.capacity_bytes_;
    data_ = std::move(other.data_);
    materialized_bytes_ = other.materialized_bytes_;
    allocated_bytes_ = other.allocated_bytes_;
    return *this;
  }

  /// @brief Return the total size in bytes.
  size_t size_bytes() const { return capacity_bytes_; }

  /// @brief Return the bytes currently backed by host storage.
  ///
  /// @details The remaining logical capacity reads as zero and is materialized
  /// on the first write or workgroup reservation that reaches it. This accessor
  /// is intended for diagnostics and allocation tests.
  size_t materialized_size_bytes() const { return materialized_bytes_; }

  /// Borrow existing bytes for a synchronous read. Growth invalidates the span.
  std::span<const uint8_t> materialized_prefix() const {
    return {data_.get(), materialized_bytes_};
  }

  /// Borrow a fully resident destination for synchronous writes without growing
  /// the backing. A write or reservation that grows the backing invalidates it.
  std::span<uint8_t> materialized_write_range(uint32_t offset, uint64_t size) {
    if (offset >= materialized_bytes_ || size > materialized_bytes_ - offset) {
      return {};
    }
    return {data_.get() + offset, static_cast<size_t>(size)};
  }

  /// @brief Read a single byte from LDS. OOB returns 0.
  uint8_t read8(uint32_t addr) const {
    if (addr >= capacity_bytes_ || addr >= materialized_bytes_) {
      return 0;
    }
    return data_[addr];
  }

  /// @brief Write a single byte to LDS. OOB writes are dropped.
  void write8(uint32_t addr, uint8_t val) {
    if (addr >= capacity_bytes_) {
      return;
    }
    ensure_materialized(static_cast<size_t>(addr) + 1);
    data_[addr] = val;
  }

  /// @brief Read 16 bits (little-endian) from LDS. OOB returns 0.
  uint16_t read16(uint32_t addr) const {
    if (!contains(addr, 2)) {
      return 0;
    }
    uint16_t val = 0;
    read_backing(addr, reinterpret_cast<uint8_t *>(&val), sizeof(val));
    return val;
  }

  /// @brief Write 16 bits (little-endian) to LDS. OOB writes are dropped.
  void write16(uint32_t addr, uint16_t val) {
    if (!contains(addr, 2)) {
      return;
    }
    write_backing(addr, reinterpret_cast<const uint8_t *>(&val), sizeof(val));
  }

  /// @brief Read 32 bits (little-endian) from LDS. OOB returns 0.
  uint32_t read32(uint32_t addr) const {
    if (!contains(addr, 4)) {
      return 0;
    }
    uint32_t val = 0;
    read_backing(addr, reinterpret_cast<uint8_t *>(&val), sizeof(val));
    return val;
  }

  /// @brief Write 32 bits (little-endian) to LDS. OOB writes are dropped.
  void write32(uint32_t addr, uint32_t val) {
    if (!contains(addr, 4)) {
      return;
    }
    write_backing(addr, reinterpret_cast<const uint8_t *>(&val), sizeof(val));
  }

  /// @brief Read 64 bits (little-endian) from LDS. OOB returns 0.
  uint64_t read64(uint32_t addr) const {
    if (!contains(addr, 8)) {
      return 0;
    }
    uint64_t val = 0;
    read_backing(addr, reinterpret_cast<uint8_t *>(&val), sizeof(val));
    return val;
  }

  /// @brief Write 64 bits (little-endian) to LDS. OOB writes are dropped.
  void write64(uint32_t addr, uint64_t val) {
    if (!contains(addr, 8)) {
      return;
    }
    write_backing(addr, reinterpret_cast<const uint8_t *>(&val), sizeof(val));
  }

  /// @brief Bulk read of arbitrary size from LDS. OOB returns 0.
  void read(uint32_t addr, uint8_t *dst, uint32_t size) const {
    if (size == 0) {
      return;
    }
    if (!contains(addr, size)) {
      std::memset(dst, 0, size);
      return;
    }
    read_backing(addr, dst, size);
  }

  /// @brief Bulk write of arbitrary size to LDS. OOB writes are dropped.
  void write(uint32_t addr, const uint8_t *src, uint32_t size) {
    if (size == 0 || !contains(addr, size)) {
      return;
    }
    write_backing(addr, src, size);
  }

  /// @brief MemoryInterface read (truncates addr to 32-bit local address).
  void read(uint64_t addr, uint8_t *dst, uint32_t size) override {
    if (size == 0) {
      return;
    }
    auto a = static_cast<uint32_t>(addr);
    assert(contains(a, size));
    read_backing(a, dst, size);
  }

  /// @brief MemoryInterface write (truncates addr to 32-bit local address).
  void write(uint64_t addr, const uint8_t *src, uint32_t size) override {
    if (size == 0) {
      return;
    }
    auto a = static_cast<uint32_t>(addr);
    assert(contains(a, size));
    write_backing(a, src, size);
  }

  /// Transfer 32 or 64 lanes only if every payload fits in [base, end) and its
  /// materialized backing. Supply either a load destination or a store source.
  /// A rejected transfer leaves both LDS and the load destination untouched.
  bool try_dense_transfer(uint64_t cpu_flags, std::span<const uint64_t> addresses,
                          uint32_t bytes_per_lane, uint64_t base, uint64_t end, uint8_t *dst,
                          const uint8_t *src);

  /// @brief Per-lane vector load from LDS.
  ///
  /// Reads `num_elems` elements of `elem_size` bytes for each active lane.
  /// Output layout: `dst[lane * stride + elem * elem_size]` where
  /// `stride = num_elems * elem_size`.
  /// @param addrs Per-lane LDS byte addresses (64 entries).
  /// @param lane_mask Bitmask of active lanes.
  /// @param elem_size Size of each element in bytes.
  /// @param num_elems Number of elements per lane.
  /// @param[out] dst Destination buffer.
  /// @param base_offset Per-workgroup LDS base offset added to each lane's address.
  ///        Callers should set this from the dispatch packet's LDS allocation
  ///        to enable per-workgroup LDS partitioning. Defaults to 0.
  void vector_load(const uint64_t *addrs, uint64_t lane_mask, uint32_t elem_size,
                   uint32_t num_elems, uint8_t *dst, uint32_t base_offset = 0) {
    uint32_t stride = num_elems * elem_size;
    for (uint32_t lane = 0; lane < 64; ++lane) {
      if (!(lane_mask & (1ULL << lane))) {
        continue;
      }
      uint64_t base = static_cast<uint64_t>(static_cast<uint32_t>(addrs[lane])) + base_offset;
      for (uint32_t e = 0; e < num_elems; ++e) {
        uint64_t ea = base + static_cast<uint64_t>(e) * elem_size;
        if (ea + elem_size > capacity_bytes_) {
          std::memset(dst + lane * stride + e * elem_size, 0, elem_size);
          continue;
        }
        read_backing(static_cast<uint32_t>(ea), dst + lane * stride + e * elem_size, elem_size);
      }
    }
  }

  /// @brief Per-lane vector store to LDS. OOB writes are dropped.
  void vector_store(const uint64_t *addrs, uint64_t lane_mask, uint32_t elem_size,
                    uint32_t num_elems, const uint8_t *src, uint32_t base_offset = 0) {
    uint32_t stride = num_elems * elem_size;
    for (uint32_t lane = 0; lane < 64; ++lane) {
      if (!(lane_mask & (1ULL << lane))) {
        continue;
      }
      uint64_t base = static_cast<uint64_t>(static_cast<uint32_t>(addrs[lane])) + base_offset;
      for (uint32_t e = 0; e < num_elems; ++e) {
        uint64_t ea = base + static_cast<uint64_t>(e) * elem_size;
        if (ea + elem_size > capacity_bytes_) {
          continue;
        }
        write_backing(static_cast<size_t>(ea), src + lane * stride + e * elem_size, elem_size);
      }
    }
  }

  /// @brief Zero all LDS contents.
  void clear() {
    if (materialized_bytes_ != 0) {
      std::memset(data_.get(), 0, materialized_bytes_);
    }
  }

  /// @brief Materialize a reservation without clearing previously written bytes.
  void materialize_range(uint32_t offset, uint32_t len) {
    const size_t begin = offset;
    const size_t end = std::min(capacity_bytes_, begin + static_cast<size_t>(len));
    if (begin < end) {
      ensure_materialized(end);
    }
  }

  void zero_range(uint32_t offset, uint32_t len) {
    const size_t begin = offset;
    const size_t end = std::min(capacity_bytes_, begin + static_cast<size_t>(len));
    if (begin >= end) {
      return;
    }
    ensure_materialized(end);
    std::memset(&data_[begin], 0, end - begin);
  }

private:
  bool contains(uint32_t addr, uint32_t size) const {
    return static_cast<uint64_t>(addr) + size <= capacity_bytes_;
  }

  static void copy_bytes(uint8_t *dst, const uint8_t *src, size_t size) {
    switch (size) {
    case 2:
      std::memcpy(dst, src, 2);
      break;
    case 4:
      std::memcpy(dst, src, 4);
      break;
    case 8:
      std::memcpy(dst, src, 8);
      break;
    case 16:
      std::memcpy(dst, src, 16);
      break;
    default:
      std::memcpy(dst, src, size);
    }
  }

  void read_backing(uint32_t addr, uint8_t *dst, uint32_t size) const {
    const size_t begin = addr;
    if (begin < materialized_bytes_ && size <= materialized_bytes_ - begin) {
      copy_bytes(dst, data_.get() + begin, size);
      return;
    }
    for (uint32_t i = 0; i < size; ++i) {
      dst[i] = begin + i < materialized_bytes_ ? data_[begin + i] : 0;
    }
  }

  void write_backing(size_t offset, const uint8_t *src, size_t size) {
    assert(offset <= capacity_bytes_ && size <= capacity_bytes_ - offset);
    ensure_materialized(offset + size);
    copy_bytes(data_.get() + offset, src, size);
  }

  void ensure_materialized(size_t required) {
    if (required > materialized_bytes_) {
      grow_backing(required);
    }
  }

  // Keep the resize out of line so GCC does not carry an old allocation's size into later stores.
  RJ_NOINLINE void grow_backing(size_t required) {
    assert(required <= capacity_bytes_);

    // Keep the materialized prefix in 4 KiB granules, independent of spare capacity.
    constexpr size_t kBackingGranuleBytes = 4096;
    size_t rounded = required;
    const size_t remainder = rounded % kBackingGranuleBytes;
    if (remainder != 0) {
      const size_t increment = kBackingGranuleBytes - remainder;
      rounded = increment <= capacity_bytes_ - rounded ? rounded + increment : capacity_bytes_;
    }
    if (rounded > allocated_bytes_) {
      const size_t growth = std::min(allocated_bytes_, capacity_bytes_ - allocated_bytes_);
      const size_t allocation = std::max(rounded, allocated_bytes_ + growth);
      // Workgroups may reserve more LDS than they touch. Let the host supply
      // zero pages without writing the entire reservation on dispatch.
      uint8_t *bytes;
      while (!(bytes = static_cast<uint8_t *>(std::calloc(allocation, 1)))) {
        const auto handler = std::get_new_handler();
        if (!handler) {
          std::abort();
        }
        handler();
      }
      if (materialized_bytes_ != 0) {
        std::memcpy(bytes, data_.get(), materialized_bytes_);
      }
      data_.reset(bytes);
      allocated_bytes_ = allocation;
    }
    // The prefix never shrinks. Spare bytes still contain their initial zeros.
    materialized_bytes_ = rounded;
  }

  class Free {
  public:
    void operator()(uint8_t *bytes) const { std::free(bytes); }
  };

  size_t capacity_bytes_ = 0;
  std::unique_ptr<uint8_t[], Free> data_;
  size_t materialized_bytes_ = 0;
  size_t allocated_bytes_ = 0;
};

} // namespace amdgpu
} // namespace rocjitsu

#endif // ROCJITSU_VM_AMDGPU_LDS_H_
