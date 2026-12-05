// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/graphics/image_metadata.h"
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <type_traits>
#include <utility>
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

namespace image_metadata_detail {

struct KeyLayout {
  uint64_t metadata;
  uint32_t width, height, bytes, swizzle;
  bool pipe_aligned;
  uint32_t layer;
  bool operator==(const KeyLayout &) const = default;
};

/// The caller excludes observers and debugging. Only private RAM with a stable
/// strict-transport span is admitted. A non-expanded key must restart the
/// scalar loop: pixel stores can alias subsequent keys.
template <bool Depth>
bool try_expanded(const GpuVmAccess &memory, KeyLayout layout, uint32_t expanded_mask) {
  struct RestoreErrno {
    int value = errno;
    ~RestoreErrno() { errno = value; }
  } restore_errno;
  const auto [metadata, width, height, bytes, swizzle, pipe_aligned, layer] = layout;
  if (!width || !height || width > 4096 || height > 4096 || !std::has_single_bit(bytes) ||
      bytes > 16)
    return false;

  using Key = std::conditional_t<Depth, uint32_t, uint8_t>;
  const auto [bw, bh] = Depth ? kGfx11HtileExtent : gfx11_dcc_key_extent(bytes);
  const uint32_t columns = (width + bw - 1) / bw, rows = (height + bh - 1) / bh;
  const Gfx11MetadataAddressing addressing(bytes, swizzle, Depth, pipe_aligned);
  const uint64_t mask = addressing.block_mask();

  // GFX11 metadata equations XOR independent X and Y inputs below the
  // block boundary. Above it, the X block number adds to the row and
  // layer origin. Include all base and layer terms exactly once, in Y.
  const auto combine = [=](uint64_t x, uint64_t y) { return (y ^ (x & mask)) + (x & ~mask); };
  struct KeyAddresses {
    KeyLayout layout{};
    std::vector<uint64_t> axes;
    uint64_t begin = UINT64_MAX, last = 0;
  };
  // Retain one layout per aspect. The dimension limits above bound each
  // axis to 1024 entries. Only guest address arithmetic survives a draw.
  static thread_local KeyAddresses recent;
  KeyAddresses addresses;
  if (recent.layout == layout) {
    // VM or allocator callbacks may reenter with another layout.
    std::swap(addresses, recent);
  } else {
    addresses.layout = layout;
    addresses.axes.reserve(columns + rows);
    for (uint32_t x = 0; x < width; x += bw) {
      const auto column = addressing.address(0, x, 0, width, height);
      if (!column)
        return false;
      addresses.axes.push_back(*column);
    }
    for (uint32_t y = 0; y < height; y += bh) {
      const auto row = addressing.address(metadata, 0, y, width, height, layer);
      if (!row)
        return false;
      addresses.axes.push_back(*row);
      for (uint32_t x = 0; x < columns; ++x) {
        const uint64_t address = combine(addresses.axes[x], *row);
        addresses.begin = std::min(addresses.begin, address);
        addresses.last = std::max(addresses.last, address);
      }
    }
    if (addresses.last > UINT64_MAX - sizeof(Key))
      return false;
  }

  // Acquire a fresh lease and read only the current logical keys in draw
  // order. Prepare and destroy storage outside the lease.
  bool expanded = false;
  if (auto lease =
          memory.try_lease_ram(addresses.begin, addresses.last + sizeof(Key) - addresses.begin)) {
    const auto values = lease->bytes();
    expanded = true;
    for (uint32_t y = 0; y < rows && expanded; ++y) {
      const uint64_t row = addresses.axes[columns + y];
      for (uint32_t x = 0; x < columns; ++x) {
        const uint64_t address = combine(addresses.axes[x], row);
        Key key;
        std::memcpy(&key, values.data() + (address - addresses.begin), sizeof(key));
        if ((key & expanded_mask) != expanded_mask) {
          expanded = false;
          break;
        }
      }
    }
  }
  std::swap(addresses, recent);
  return expanded;
}

} // namespace image_metadata_detail

/// Read the current depth HTILE words without per-word VM admission.
inline bool try_gfx11_expanded_htile(const GpuVmAccess &memory, uint64_t metadata, uint32_t width,
                                     uint32_t height, uint32_t swizzle, uint32_t bytes = 4) {
  if (bytes != 2 && bytes != 4)
    return false;
  return image_metadata_detail::try_expanded<true>(
      memory, {metadata, width, height, bytes, swizzle, true, 0}, 15);
}

/// Inspect one color layer's current DCC keys without per-byte VM admission.
inline bool try_gfx11_expanded_dcc(const GpuVmAccess &memory, uint64_t metadata, uint32_t width,
                                   uint32_t height, uint32_t bytes, uint32_t swizzle,
                                   bool pipe_aligned, uint32_t layer) {
  return image_metadata_detail::try_expanded<false>(
      memory, {metadata, width, height, bytes, swizzle, pipe_aligned, layer}, 0xff);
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

/// Borrow a joint VM lease for the existing attachment and metadata routines.
/// The lease must remain acquired through the last access and any worker join.
class LeasedAttachmentMemory {
public:
  enum class Bounds { Checked, Prequalified };

  LeasedAttachmentMemory(std::span<const VmRamRange> ranges, const VmRamLease &lease,
                         Bounds bounds = Bounds::Checked)
      : count_(ranges.size()), bounds_(bounds) {
    if (count_ > regions_.size()) {
      assert(bounds_ != Bounds::Prequalified);
      count_ = 0;
      return;
    }
    for (size_t i = 0; i < count_; ++i) {
      if (ranges[i].size && ranges[i].size - 1 > UINT64_MAX - ranges[i].address) {
        assert(bounds_ != Bounds::Prequalified);
        count_ = 0;
        return;
      }
      const auto bytes = lease.bytes(i);
      regions_[i] = {ranges[i].address, bytes.first(std::min(ranges[i].size, bytes.size()))};
    }
  }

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

  // In a 32-bit GFX11 R_X or Z_X block, byte address bits 2..7
  // interleave x0, y0, x1, y1, x2 and y2. No higher selector uses
  // these six bits. Keep the original y-then-x order within the block.
  bool try_clear_gfx11_microtile(uint64_t address, std::span<const std::byte, 4> value) const {
    auto *tile = pointer(address, 256);
    if (!tile)
      return false;
    constexpr std::array<uint32_t, 8> offset{0, 4, 16, 20, 64, 68, 80, 84};
    for (uint32_t y : offset)
      for (uint32_t x : offset)
        std::memcpy(tile + 2 * y + x, value.data(), 4);
    return true;
  }

private:
  std::byte *pointer(uint64_t address, size_t size) const {
    for (size_t i = 0; i < count_; ++i) {
      const auto &[base, bytes] = regions_[i];
      if (address < base)
        continue;
      const uint64_t offset = address - base;
      if (offset <= bytes.size() && size <= bytes.size() - offset)
        return bytes.data() + offset;
    }
    assert(bounds_ != Bounds::Prequalified && "output address was not prequalified");
    return nullptr;
  }

  struct Region {
    uint64_t address;
    std::span<std::byte> bytes;
  };
  std::array<Region, VmRamLease::kMaxRanges> regions_{};
  size_t count_;
  [[maybe_unused]] Bounds bounds_;
};

namespace image_metadata_detail {

template <bool Depth, typename Materialize>
util::FailureOr<bool> try_materialize_layer(const GpuVmAccess &memory, KeyLayout keys,
                                            uint64_t base, uint32_t bytes, uint32_t swizzle,
                                            uint64_t slice_size, Materialize materialize) {
  const auto [metadata, width, height, metadata_bytes, metadata_swizzle, pipe_aligned, layer] =
      keys;
  // A negative immutable capability avoids new prepare callbacks on default
  // custom transports; positive eligibility still requires the live joint
  // lease.
  if ((!memory.supports_ram_word_reads() && !memory.supports_granted_ram_leases()) || !width ||
      !height || width > 4096 || height > 4096 ||
      (Depth ? ((metadata_bytes != 2 && metadata_bytes != 4) || (swizzle != 24 && swizzle != 28))
             : (!std::has_single_bit(bytes) || bytes > 16 || (swizzle != 27 && swizzle != 31))))
    return false;
  const auto mip = image_mip_layout(false, swizzle, bytes, width, height, 1, 0);
  if (!mip || (layer && (!slice_size || slice_size > (UINT64_MAX - base) / layer)))
    return false;
  const uint32_t pixel_block_log2 = image_block_log2(false, swizzle);
  const uint64_t layer_base = image_layer_base(false, base, slice_size, layer, bytes, swizzle);
  // Base XOR must leave the low texel bits clear, or a write could extend
  // past the padded block into a mapping outside the lease.
  if (layer_base & (bytes - 1))
    return false;
  const uint64_t pixel_base = layer_base & ~((uint64_t{1} << pixel_block_log2) - 1);
  if (mip->slice_size > UINT64_MAX - pixel_base)
    return false;
  // The image equation permutes bytes within each padded block; layer XOR is
  // confined to that block too. The single-level padded slice bounds all
  // pixels.
  const auto metadata_range = gfx11_metadata_range(metadata, width, height, metadata_bytes, Depth,
                                                   pipe_aligned, layer, layer);
  if (!metadata_range)
    return false;
  const uint64_t metadata_layer = metadata_range->address;
  const uint64_t metadata_slice = metadata_range->size;
  const auto [bw, bh] = Depth ? kGfx11HtileExtent : gfx11_dcc_key_extent(bytes);
  constexpr uint32_t key_bytes = Depth ? 4 : 1;
  const Gfx11MetadataAddressing addressing(metadata_bytes, metadata_swizzle, Depth, pipe_aligned);
  uint64_t begin = UINT64_MAX, end = 0;
  for (uint32_t y = 0; y < height; y += bh) {
    for (uint32_t x = 0; x < width; x += bw) {
      const auto address = addressing.address(metadata, x, y, width, height, layer);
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
  const LeasedAttachmentMemory ram(ranges, *lease);
  auto result = util::Result::success();
  for (uint32_t y = 0; y < height && result.succeeded(); y += bh) {
    for (uint32_t x = 0; x < width && result.succeeded(); x += bw) {
      result = materialize(ram, x, y);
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
      memory, {metadata, width, height, bytes, swizzle, pipe_aligned, layer}, base, bytes, swizzle,
      slice_size, [&](const auto &ram, uint32_t x, uint32_t y) {
        return materialize_gfx11_dcc(ram, base, metadata, x, y, width, height, bytes, swizzle,
                                     pipe_aligned, layer, slice_size);
      });
}

/// Materialize depth while preserving shared stencil metadata bits.
inline util::FailureOr<bool> try_materialize_gfx11_htile_layer(
    const GpuVmAccess &memory, uint64_t base, uint64_t metadata, uint32_t width, uint32_t height,
    uint32_t swizzle, uint32_t clear_bits, bool has_stencil = false, uint32_t bytes = 4) {
  return image_metadata_detail::try_materialize_layer<true>(
      memory, {metadata, width, height, bytes, swizzle, true, 0}, base, bytes, swizzle, 0,
      [&](const auto &ram, uint32_t x, uint32_t y) {
        return materialize_gfx11_htile(ram, base, metadata, x, y, width, height, bytes, swizzle,
                                       clear_bits, has_stencil);
      });
}

/// Expand a fast stencil clear while preserving the shared depth metadata.
template <typename Memory>
util::Result
materialize_gfx11_stencil_htile(const Memory &memory, uint64_t base, uint64_t metadata, uint32_t x,
                                uint32_t y, uint32_t width, uint32_t height, uint32_t depth_bytes,
                                uint32_t depth_swizzle, uint32_t stencil_swizzle, uint8_t clear) {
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
  const auto [bw, bh] = kGfx11HtileExtent;
  x &= ~(bw - 1);
  y &= ~(bh - 1);
  for (uint32_t py = y; py < std::min(y + bh, height); ++py)
    for (uint32_t px = x; px < std::min(x + bw, width); ++px) {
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

/// Probe stencil only after all depth stores finish. The shared key uses the
/// depth layout, while stencil pixels have their own swizzle and byte width.
inline util::FailureOr<bool> try_materialize_gfx11_stencil_layer(
    const GpuVmAccess &memory, uint64_t base, uint64_t metadata, uint32_t width, uint32_t height,
    uint32_t depth_bytes, uint32_t depth_swizzle, uint32_t stencil_swizzle, uint8_t clear) {
  if ((!memory.supports_ram_word_reads() && !memory.supports_granted_ram_leases()) ||
      (depth_bytes != 2 && depth_bytes != 4))
    return false;
  const image_metadata_detail::KeyLayout keys{metadata,      width, height, depth_bytes,
                                              depth_swizzle, true,  0};
  if (image_metadata_detail::try_expanded<true>(memory, keys, 0x300u))
    return true;
  return image_metadata_detail::try_materialize_layer<true>(
      memory, keys, base, 1, stencil_swizzle, 0, [&](const auto &ram, uint32_t x, uint32_t y) {
        return materialize_gfx11_stencil_htile(ram, base, metadata, x, y, width, height,
                                               depth_bytes, depth_swizzle, stencil_swizzle, clear);
      });
}

} // namespace rocjitsu::amdgpu
