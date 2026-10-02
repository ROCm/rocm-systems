// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/graphics/image_metadata.h"
#include <cerrno>
#include <cstring>
#include <vector>

namespace rocjitsu::amdgpu {

/// Padded GFX11 metadata envelope, including all bytes permuted by block XOR.
inline std::optional<VmRamRange> gfx11_metadata_range(uint64_t base, uint32_t width,
                                                      uint32_t height, uint32_t bytes, bool depth,
                                                      bool pipe_aligned, uint32_t first_layer,
                                                      uint32_t last_layer) {
  if (!width || !height || !std::has_single_bit(bytes) || bytes > 16 || first_layer > last_layer)
    return std::nullopt;
  const uint32_t block_log2 = depth ? 17 : pipe_aligned ? 14 : 12;
  const uint32_t pixel_bits = depth ? 21 : block_log2 + 8 - std::countr_zero(bytes);
  const uint32_t xb = (pixel_bits + 1) / 2, yb = pixel_bits / 2;
  const uint64_t slice =
      ((uint64_t{width} + (1u << xb) - 1) >> xb) * ((uint64_t{height} + (1u << yb) - 1) >> yb)
      << block_log2;
  base &= ~((uint64_t{1} << block_log2) - 1);
  if (first_layer && slice > (UINT64_MAX - base) / first_layer)
    return std::nullopt;
  const uint64_t begin = base + first_layer * slice;
  const uint64_t layers = uint64_t{last_layer} - first_layer + 1;
  if (slice > (UINT64_MAX - begin) / layers)
    return std::nullopt;
  return VmRamRange{begin, layers * slice};
}

/// Read the current D32 HTILE words in draw order without per-word VM admission.
/// The caller excludes observers and debugging. Only private RAM with a stable
/// strict-transport span is admitted; refusal has no stores or fault callbacks.
/// A non-expanded word must use the original loop, not a saved clear key: an
/// earlier pixel store can alias a later metadata word.
inline bool try_gfx11_expanded_htile(const GpuVmAccess &memory, uint64_t metadata, uint32_t width,
                                     uint32_t height, uint32_t swizzle) {
  struct RestoreErrno {
    int value = errno;
    ~RestoreErrno() { errno = value; }
  } restore_errno;
  // Match the bounded graphics attachment dimensions. This is not a general
  // image-transfer shortcut; shader materialization retains its own ordering.
  if (!width || !height || width > 4096 || height > 4096)
    return false;
  std::vector<uint64_t> addresses;
  addresses.reserve(size_t{(width + 7) / 8} * ((height + 7) / 8));
  uint64_t begin = UINT64_MAX, end = 0;
  for (uint32_t y = 0; y < height; y += 8) {
    for (uint32_t x = 0; x < width; x += 8) {
      const auto address = gfx11_metadata_address(metadata, x, y, width, height, 4, swizzle, true);
      if (!address || *address > UINT64_MAX - 4)
        return false;
      addresses.push_back(*address);
      begin = std::min(begin, *address);
      end = std::max(end, *address + 4);
    }
  }
  // All storage, including the lease's prepared request, precedes admission.
  // The envelope may include unused gaps, but only original logical words are
  // read. Unknown or fragmented backing declines before any bytes are copied.
  auto lease = memory.try_lease_ram(begin, end - begin);
  if (!lease)
    return false;
  const auto bytes = lease->bytes();
  for (uint64_t address : addresses) {
    uint32_t key;
    std::memcpy(&key, bytes.data() + (address - begin), sizeof(key));
    if ((key & 15) != 15)
      return false;
  }
  return true;
}

/// Inspect one color layer's current DCC keys without per-byte VM admission.
/// As with HTILE, the caller excludes observers and debugging. A non-expanded
/// key must restart the scalar loop: pixel stores can alias subsequent keys.
inline bool try_gfx11_expanded_dcc(const GpuVmAccess &memory, uint64_t metadata, uint32_t width,
                                   uint32_t height, uint32_t bytes, uint32_t swizzle,
                                   bool pipe_aligned, uint32_t layer) {
  struct RestoreErrno {
    int value = errno;
    ~RestoreErrno() { errno = value; }
  } restore_errno;
  if (!width || !height || width > 4096 || height > 4096 || !std::has_single_bit(bytes) ||
      bytes > 16)
    return false;
  const uint32_t bits = 8 - std::countr_zero(bytes);
  const uint32_t bw = 1u << ((bits + 1) / 2), bh = 1u << (bits / 2);
  std::vector<uint64_t> addresses;
  addresses.reserve(size_t{(width + bw - 1) / bw} * ((height + bh - 1) / bh));
  uint64_t begin = UINT64_MAX, end = 0;
  for (uint32_t y = 0; y < height; y += bh) {
    for (uint32_t x = 0; x < width; x += bw) {
      const auto address = gfx11_metadata_address(metadata, x, y, width, height, bytes, swizzle,
                                                  false, pipe_aligned, layer);
      if (!address || *address == UINT64_MAX)
        return false;
      addresses.push_back(*address);
      begin = std::min(begin, *address);
      end = std::max(end, *address + 1);
    }
  }
  // Acquire a fresh strict RAM lease after preparing all storage. Read only
  // the original key bytes; the enclosing range may contain unused gaps.
  auto lease = memory.try_lease_ram(begin, end - begin);
  if (!lease)
    return false;
  const auto values = lease->bytes();
  for (uint64_t address : addresses)
    if (values[address - begin] != std::byte{0xff})
      return false;
  return true;
}

template <typename Memory>
util::Result materialize_gfx11_dcc(const Memory &memory, uint64_t base, uint64_t metadata,
                                   uint32_t x, uint32_t y, uint32_t width, uint32_t height,
                                   uint32_t bytes, uint32_t swizzle, bool pipe_aligned = true,
                                   uint32_t layer = 0, uint64_t slice_size = 0) {
  ImageMetadataProgress progress{};
  auto result = materialize_gfx11_dcc(memory, progress, base, metadata, x, y, width, height, bytes,
                                      swizzle, pipe_aligned, layer, slice_size);
  return result.succeeded() && result.value() == VmAccessOutcome::Complete
             ? util::Result::success()
             : util::Result::failure();
}

template <typename Memory>
util::Result materialize_gfx11_htile(const Memory &memory, uint64_t base, uint64_t metadata,
                                     uint32_t x, uint32_t y, uint32_t width, uint32_t height,
                                     uint32_t bytes, uint32_t swizzle,
                                     std::optional<uint32_t> clear_bits = std::nullopt,
                                     bool has_stencil = false) {
  ImageMetadataProgress progress{};
  auto result = materialize_gfx11_htile(memory, progress, base, metadata, x, y, width, height,
                                        bytes, swizzle, clear_bits, has_stencil);
  return result.succeeded() && result.value() == VmAccessOutcome::Complete
             ? util::Result::success()
             : util::Result::failure();
}

namespace image_metadata_detail {

// This adapter executes the same scalar block/pixel/key order as ordinary VM
// accesses. The joint lease has already proved every access is private RAM.
class RamAccess {
public:
  RamAccess(const std::array<VmRamRange, 2> &ranges, const VmRamLease &lease)
      : ranges_(ranges), bytes_{lease.bytes(0), lease.bytes(1)} {}
  bool has_ram() const { return true; }
  VmAccessOutcome read(uint64_t address, std::span<std::byte> bytes) const {
    const auto *source = pointer(address, bytes.size());
    if (!source)
      return VmAccessOutcome::Faulted;
    std::memcpy(bytes.data(), source, bytes.size());
    return VmAccessOutcome::Complete;
  }
  VmAccessOutcome write(uint64_t address, std::span<const std::byte> bytes) const {
    auto *destination = pointer(address, bytes.size());
    if (!destination)
      return VmAccessOutcome::Faulted;
    std::memcpy(destination, bytes.data(), bytes.size());
    return VmAccessOutcome::Complete;
  }

private:
  std::byte *pointer(uint64_t address, size_t size) const {
    for (size_t i = 0; i < ranges_.size(); ++i)
      if (address >= ranges_[i].address && address - ranges_[i].address <= bytes_[i].size() &&
          size <= bytes_[i].size() - (address - ranges_[i].address))
        return bytes_[i].data() + address - ranges_[i].address;
    return nullptr;
  }
  const std::array<VmRamRange, 2> &ranges_;
  std::array<std::span<std::byte>, 2> bytes_;
};

template <bool Depth>
util::FailureOr<bool> try_materialize_layer(const GpuVmAccess &memory, uint64_t base,
                                            uint64_t metadata, uint32_t width, uint32_t height,
                                            uint32_t bytes, uint32_t swizzle, bool pipe_aligned,
                                            uint32_t layer, uint64_t slice_size,
                                            uint32_t clear_bits, bool has_stencil = false) {
  // A negative immutable capability avoids new prepare callbacks on default
  // custom transports; positive eligibility still requires the live joint
  // lease.
  if (!memory.supports_ram_word_reads() || !width || !height || width > 4096 || height > 4096 ||
      (Depth ? (bytes != 4 || (swizzle != 24 && swizzle != 28))
             : (!std::has_single_bit(bytes) || bytes > 16 || (swizzle != 27 && swizzle != 31))))
    return false;
  const auto mip = image_mip_layout(false, swizzle, bytes, width, height, 1, 0);
  if (!mip || (layer && (!slice_size || slice_size > (UINT64_MAX - base) / layer)))
    return false;
  const uint32_t pixel_block_log2 = image_block_log2(false, swizzle);
  const uint64_t pixel_base = image_layer_base(false, base, slice_size, layer, bytes, swizzle) &
                              ~((uint64_t{1} << pixel_block_log2) - 1);
  if (mip->slice_size > UINT64_MAX - pixel_base)
    return false;
  // The image equation permutes bytes within each padded block; layer XOR is
  // confined to that block too. The single-level padded slice bounds all
  // pixels.
  const auto metadata_range =
      gfx11_metadata_range(metadata, width, height, bytes, Depth, pipe_aligned, layer, layer);
  if (!metadata_range)
    return false;
  const uint64_t metadata_layer = metadata_range->address;
  const uint64_t metadata_slice = metadata_range->size;
  const uint32_t bits = 8 - std::countr_zero(bytes);
  const uint32_t bw = Depth ? 8 : 1u << ((bits + 1) / 2), bh = Depth ? 8 : 1u << (bits / 2);
  constexpr uint32_t key_bytes = Depth ? 4 : 1;
  uint64_t begin = UINT64_MAX, end = 0;
  for (uint32_t y = 0; y < height; y += bh) {
    for (uint32_t x = 0; x < width; x += bw) {
      const auto address = gfx11_metadata_address(metadata, x, y, width, height, bytes, swizzle,
                                                  Depth, pipe_aligned, layer);
      if (!address || *address < metadata_layer ||
          *address - metadata_layer > metadata_slice - key_bytes)
        return false;
      begin = std::min(begin, *address);
      end = std::max(end, *address + key_bytes);
    }
  }
  const std::array<VmRamRange, 2> ranges{{{begin, end - begin}, {pixel_base, mip->slice_size}}};
  const int saved_errno = errno;
  auto lease = memory.try_lease_ram(ranges);
  errno = saved_errno;
  if (!lease)
    return false;
  const RamAccess ram(ranges, *lease);
  auto result = util::Result::success();
  for (uint32_t y = 0; y < height && result.succeeded(); y += bh) {
    for (uint32_t x = 0; x < width && result.succeeded(); x += bw) {
      if constexpr (Depth)
        result = materialize_gfx11_htile(ram, base, metadata, x, y, width, height, bytes, swizzle,
                                         clear_bits, has_stencil);
      else
        result = materialize_gfx11_dcc(ram, base, metadata, x, y, width, height, bytes, swizzle,
                                       pipe_aligned, layer, slice_size);
    }
  }
  lease.reset();
  errno = saved_errno;
  // Never replay a prefix after committing a clear block.
  if (result.failed())
    return result;
  return true;
}

} // namespace image_metadata_detail

/// Caller opt-in excludes observers/debugging. An all-expanded probe comes
/// first so unchanged layers do not acquire or validate pixel backing
/// unnecessarily.
inline util::FailureOr<bool>
try_materialize_gfx11_dcc_layer(const GpuVmAccess &memory, uint64_t base, uint64_t metadata,
                                uint32_t width, uint32_t height, uint32_t bytes, uint32_t swizzle,
                                bool pipe_aligned, uint32_t layer, uint64_t slice_size) {
  return image_metadata_detail::try_materialize_layer<false>(
      memory, base, metadata, width, height, bytes, swizzle, pipe_aligned, layer, slice_size, 0);
}

/// D32-only depth materialization, preserving shared stencil metadata bits.
/// Stencil pixels retain their original separate materialization path.
inline util::FailureOr<bool>
try_materialize_gfx11_htile_layer(const GpuVmAccess &memory, uint64_t base, uint64_t metadata,
                                  uint32_t width, uint32_t height, uint32_t swizzle,
                                  uint32_t clear_bits, bool has_stencil = false) {
  return image_metadata_detail::try_materialize_layer<true>(
      memory, base, metadata, width, height, 4, swizzle, true, 0, 0, clear_bits, has_stencil);
}

/// Expand a fast stencil clear while preserving the shared depth metadata.
inline util::Result materialize_gfx11_stencil_htile(const GpuVmAccess &memory, uint64_t base,
                                                    uint64_t metadata, uint32_t x, uint32_t y,
                                                    uint32_t width, uint32_t height,
                                                    uint32_t depth_bytes, uint32_t depth_swizzle,
                                                    uint32_t stencil_swizzle, uint8_t clear) {
  const auto address =
      gfx11_metadata_address(metadata, x, y, width, height, depth_bytes, depth_swizzle, true);
  if (!address)
    return util::Result::failure();
  uint32_t key;
  if (memory.read(*address, std::as_writable_bytes(std::span{&key, 1})) !=
      VmAccessOutcome::Complete)
    return util::Result::failure();
  const uint32_t smem = (key >> 8) & 3;
  if (smem == 3)
    return util::Result::success();
  if (smem)
    return util::Result::failure();
  x &= ~7u;
  y &= ~7u;
  for (uint32_t py = y; py < std::min(y + 8, height); ++py)
    for (uint32_t px = x; px < std::min(x + 8, width); ++px) {
      const auto pixel = gfx11_image_address(base, px, py, width, 1, stencil_swizzle);
      if (!pixel ||
          memory.write(*pixel, std::as_bytes(std::span{&clear, 1})) != VmAccessOutcome::Complete)
        return util::Result::failure();
    }
  key |= 0x3f0u;
  return memory.write(*address, std::as_bytes(std::span{&key, 1})) == VmAccessOutcome::Complete
             ? util::Result::success()
             : util::Result::failure();
}

} // namespace rocjitsu::amdgpu
